#include "mul.h"
#include "internal.h"
#include "parallel.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if MAT2_HAVE_NEON
#include <arm_neon.h>
#elif MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#endif

// ============================================================================
// Mat2: two-dimensional matrix kernels
// BLIS-style 5-loop cache blocking with hand-written SIMD register
// microkernels (ARM64 NEON 8x12, x86-64 AVX2+FMA 6x16, portable 4x8 fallback).
// Higher-dimensional implementations (Mat3, MatN) should live in their own
// section or source file to keep this one readable.
// ============================================================================

// Blocking dimensions:
// - KC * NC * 4 bytes = 384 KB fits cleanly in shared L2/SLC across threads
//   (including smaller E-core clusters on heterogeneous ARM CPUs).
// - Each thread packs one MR x KC micro-panel of A on its own stack
//   (8 * 256 * 4 = 8 KB on NEON, 6 * 256 * 4 = 6 KB on AVX2), staying 100%
//   L1D-resident and safe under macOS's 512 KB worker thread stacks.
#ifndef MATMUL_KC
#define MATMUL_KC 256u
#endif
#ifndef MATMUL_NC
#define MATMUL_NC 384u
#endif

// Multiply-adds per macro-panel before dispatching to the thread pool.
#ifndef MATMUL_THREAD_MIN_WORK
#define MATMUL_THREAD_MIN_WORK (1u << 19)
#endif
// Elements before threading the standalone epilogue (clear / beta*D) pass.
#ifndef MATMUL_EPILOGUE_THREAD_MIN_WORK
#define MATMUL_EPILOGUE_THREAD_MIN_WORK (1u << 19)
#endif
// Elements before threading packB panel packing.
#ifndef MATMUL_PACKB_THREAD_MIN_WORK
#define MATMUL_PACKB_THREAD_MIN_WORK (1u << 16)
#endif

// Stack buffer size for small matrices so tiny GEMMs avoid heap allocation.
#define MATMUL_STACK_PACKB_FLOATS 4096u

// =============================== tile epilogue ==============================

// Generic edge / strided tile write-back from a contiguous MR x NR scratch.
static inline void
store_tile_generic(const float *tmp, uint32_t tmp_stride, float *c,
                   uint32_t c_row_stride, uint32_t c_col_stride, const float *d,
                   uint32_t d_row_stride, uint32_t d_col_stride, uint32_t mr,
                   uint32_t nr, float beta, int has_d, int accumulate) {
  if (accumulate) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] += src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] += src[j];
      }
    }
  } else if (has_d) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      const float *d_row = d + (size_t)i * d_row_stride;
      if (c_col_stride == 1 && d_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j] + beta * d_row[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] =
              src[j] + beta * d_row[(size_t)j * d_col_stride];
      }
    }
  } else {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] = src[j];
      }
    }
  }
}

// =============================== A/B packing ================================

#if MAT2_HAVE_NEON
// In-register 4x4 float transpose helper for NEON packing.
static inline void neon_transpose_4x4(float32x4_t *r0, float32x4_t *r1,
                                      float32x4_t *r2, float32x4_t *r3) {
  float32x4_t t0 = vtrn1q_f32(*r0, *r1);
  float32x4_t t1 = vtrn2q_f32(*r0, *r1);
  float32x4_t t2 = vtrn1q_f32(*r2, *r3);
  float32x4_t t3 = vtrn2q_f32(*r2, *r3);
  *r0 = vreinterpretq_f32_f64(
      vzip1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  *r1 = vreinterpretq_f32_f64(
      vzip1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  *r2 = vreinterpretq_f32_f64(
      vzip2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  *r3 = vreinterpretq_f32_f64(
      vzip2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

// Pack an MR=8 micro-panel of A into column-major kc x 8 layout, folding alpha.
static void pack_a_neon_8(const float *a, uint32_t mr, uint32_t kc,
                          uint32_t a_row_stride, uint32_t a_col_stride,
                          float alpha, float *restrict dst) {
  if (mr == 8 && a_col_stride == 1) {
    const float *r0 = a + (size_t)0 * a_row_stride;
    const float *r1 = a + (size_t)1 * a_row_stride;
    const float *r2 = a + (size_t)2 * a_row_stride;
    const float *r3 = a + (size_t)3 * a_row_stride;
    const float *r4 = a + (size_t)4 * a_row_stride;
    const float *r5 = a + (size_t)5 * a_row_stride;
    const float *r6 = a + (size_t)6 * a_row_stride;
    const float *r7 = a + (size_t)7 * a_row_stride;
    uint32_t k = 0;
    if (alpha == 1.0f) {
      for (; k + 4 <= kc; k += 4) {
        float32x4_t a0 = vld1q_f32(r0 + k);
        float32x4_t a1 = vld1q_f32(r1 + k);
        float32x4_t a2 = vld1q_f32(r2 + k);
        float32x4_t a3 = vld1q_f32(r3 + k);
        neon_transpose_4x4(&a0, &a1, &a2, &a3);

        float32x4_t a4 = vld1q_f32(r4 + k);
        float32x4_t a5 = vld1q_f32(r5 + k);
        float32x4_t a6 = vld1q_f32(r6 + k);
        float32x4_t a7 = vld1q_f32(r7 + k);
        neon_transpose_4x4(&a4, &a5, &a6, &a7);

        vst1q_f32(dst + 0, a0);
        vst1q_f32(dst + 4, a4);
        vst1q_f32(dst + 8, a1);
        vst1q_f32(dst + 12, a5);
        vst1q_f32(dst + 16, a2);
        vst1q_f32(dst + 20, a6);
        vst1q_f32(dst + 24, a3);
        vst1q_f32(dst + 28, a7);
        dst += 32;
      }
      for (; k < kc; ++k) {
        dst[0] = r0[k];
        dst[1] = r1[k];
        dst[2] = r2[k];
        dst[3] = r3[k];
        dst[4] = r4[k];
        dst[5] = r5[k];
        dst[6] = r6[k];
        dst[7] = r7[k];
        dst += 8;
      }
    } else {
      float32x4_t va = vdupq_n_f32(alpha);
      for (; k + 4 <= kc; k += 4) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(r0 + k), va);
        float32x4_t a1 = vmulq_f32(vld1q_f32(r1 + k), va);
        float32x4_t a2 = vmulq_f32(vld1q_f32(r2 + k), va);
        float32x4_t a3 = vmulq_f32(vld1q_f32(r3 + k), va);
        neon_transpose_4x4(&a0, &a1, &a2, &a3);

        float32x4_t a4 = vmulq_f32(vld1q_f32(r4 + k), va);
        float32x4_t a5 = vmulq_f32(vld1q_f32(r5 + k), va);
        float32x4_t a6 = vmulq_f32(vld1q_f32(r6 + k), va);
        float32x4_t a7 = vmulq_f32(vld1q_f32(r7 + k), va);
        neon_transpose_4x4(&a4, &a5, &a6, &a7);

        vst1q_f32(dst + 0, a0);
        vst1q_f32(dst + 4, a4);
        vst1q_f32(dst + 8, a1);
        vst1q_f32(dst + 12, a5);
        vst1q_f32(dst + 16, a2);
        vst1q_f32(dst + 20, a6);
        vst1q_f32(dst + 24, a3);
        vst1q_f32(dst + 28, a7);
        dst += 32;
      }
      for (; k < kc; ++k) {
        dst[0] = alpha * r0[k];
        dst[1] = alpha * r1[k];
        dst[2] = alpha * r2[k];
        dst[3] = alpha * r3[k];
        dst[4] = alpha * r4[k];
        dst[5] = alpha * r5[k];
        dst[6] = alpha * r6[k];
        dst[7] = alpha * r7[k];
        dst += 8;
      }
    }
    return;
  }

  if (mr == 8 && a_row_stride == 1) {
    if (alpha == 1.0f) {
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        vst1q_f32(dst + 0, vld1q_f32(col + 0));
        vst1q_f32(dst + 4, vld1q_f32(col + 4));
        dst += 8;
      }
    } else {
      float32x4_t va = vdupq_n_f32(alpha);
      for (uint32_t k = 0; k < kc; ++k) {
        const float *col = a + (size_t)k * a_col_stride;
        vst1q_f32(dst + 0, vmulq_f32(vld1q_f32(col + 0), va));
        vst1q_f32(dst + 4, vmulq_f32(vld1q_f32(col + 4), va));
        dst += 8;
      }
    }
    return;
  }

  // Partial mr < 8 edge panel: zero-pad unused rows.
  for (uint32_t k = 0; k < kc; ++k) {
    const float *ak = a + (size_t)k * a_col_stride;
    for (uint32_t r = 0; r < mr; ++r)
      dst[r] = alpha * ak[(size_t)r * a_row_stride];
    for (uint32_t r = mr; r < 8; ++r)
      dst[r] = 0.0f;
    dst += 8;
  }
}

// Pack an NR=12 panel of B into row-major kc x 12 layout.
static void pack_b_neon_12(const float *b, uint32_t kc, uint32_t nr,
                           uint32_t b_row_stride, uint32_t b_col_stride,
                           float *restrict dst) {
  if (nr == 12 && b_col_stride == 1) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *row = b + (size_t)k * b_row_stride;
      vst1q_f32(dst + 0, vld1q_f32(row + 0));
      vst1q_f32(dst + 4, vld1q_f32(row + 4));
      vst1q_f32(dst + 8, vld1q_f32(row + 8));
      dst += 12;
    }
    return;
  }

  if (nr == 12 && b_row_stride == 1) {
    // B^T view: columns are contiguous along k. Transpose 4x4 blocks in NEON.
    const float *c0 = b + (size_t)0 * b_col_stride;
    const float *c1 = b + (size_t)1 * b_col_stride;
    const float *c2 = b + (size_t)2 * b_col_stride;
    const float *c3 = b + (size_t)3 * b_col_stride;
    const float *c4 = b + (size_t)4 * b_col_stride;
    const float *c5 = b + (size_t)5 * b_col_stride;
    const float *c6 = b + (size_t)6 * b_col_stride;
    const float *c7 = b + (size_t)7 * b_col_stride;
    const float *c8 = b + (size_t)8 * b_col_stride;
    const float *c9 = b + (size_t)9 * b_col_stride;
    const float *c10 = b + (size_t)10 * b_col_stride;
    const float *c11 = b + (size_t)11 * b_col_stride;
    uint32_t k = 0;
    for (; k + 4 <= kc; k += 4) {
      float32x4_t v0 = vld1q_f32(c0 + k);
      float32x4_t v1 = vld1q_f32(c1 + k);
      float32x4_t v2 = vld1q_f32(c2 + k);
      float32x4_t v3 = vld1q_f32(c3 + k);
      neon_transpose_4x4(&v0, &v1, &v2, &v3);

      float32x4_t v4 = vld1q_f32(c4 + k);
      float32x4_t v5 = vld1q_f32(c5 + k);
      float32x4_t v6 = vld1q_f32(c6 + k);
      float32x4_t v7 = vld1q_f32(c7 + k);
      neon_transpose_4x4(&v4, &v5, &v6, &v7);

      float32x4_t v8 = vld1q_f32(c8 + k);
      float32x4_t v9 = vld1q_f32(c9 + k);
      float32x4_t v10 = vld1q_f32(c10 + k);
      float32x4_t v11 = vld1q_f32(c11 + k);
      neon_transpose_4x4(&v8, &v9, &v10, &v11);

      vst1q_f32(dst + 0, v0);
      vst1q_f32(dst + 4, v4);
      vst1q_f32(dst + 8, v8);
      vst1q_f32(dst + 12, v1);
      vst1q_f32(dst + 16, v5);
      vst1q_f32(dst + 20, v9);
      vst1q_f32(dst + 24, v2);
      vst1q_f32(dst + 28, v6);
      vst1q_f32(dst + 32, v10);
      vst1q_f32(dst + 36, v3);
      vst1q_f32(dst + 40, v7);
      vst1q_f32(dst + 44, v11);
      dst += 48;
    }
    for (; k < kc; ++k) {
      dst[0] = c0[k];
      dst[1] = c1[k];
      dst[2] = c2[k];
      dst[3] = c3[k];
      dst[4] = c4[k];
      dst[5] = c5[k];
      dst[6] = c6[k];
      dst[7] = c7[k];
      dst[8] = c8[k];
      dst[9] = c9[k];
      dst[10] = c10[k];
      dst[11] = c11[k];
      dst += 12;
    }
    return;
  }

  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < nr; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = nr; j < 12; ++j)
      dst[j] = 0.0f;
    dst += 12;
  }
}

// =============================== NEON 8x12 ==================================
// 24 float32x4_t accumulators (v0..v23) + 2 A vectors + 3 B vectors = 29/32
// architectural registers: zero spills and minimal load port pressure
// (just 2.5 ldp q instructions per k step).
#define NEON_8X12_K_STEP(ap, bp)                                               \
  do {                                                                         \
    float32x4_t a0 = vld1q_f32((ap) + 0);                                      \
    float32x4_t a1 = vld1q_f32((ap) + 4);                                      \
    float32x4_t b0 = vld1q_f32((bp) + 0);                                      \
    float32x4_t b1 = vld1q_f32((bp) + 4);                                      \
    float32x4_t b2 = vld1q_f32((bp) + 8);                                      \
    c00 = vfmaq_laneq_f32(c00, b0, a0, 0);                                     \
    c01 = vfmaq_laneq_f32(c01, b1, a0, 0);                                     \
    c02 = vfmaq_laneq_f32(c02, b2, a0, 0);                                     \
    c10 = vfmaq_laneq_f32(c10, b0, a0, 1);                                     \
    c11 = vfmaq_laneq_f32(c11, b1, a0, 1);                                     \
    c12 = vfmaq_laneq_f32(c12, b2, a0, 1);                                     \
    c20 = vfmaq_laneq_f32(c20, b0, a0, 2);                                     \
    c21 = vfmaq_laneq_f32(c21, b1, a0, 2);                                     \
    c22 = vfmaq_laneq_f32(c22, b2, a0, 2);                                     \
    c30 = vfmaq_laneq_f32(c30, b0, a0, 3);                                     \
    c31 = vfmaq_laneq_f32(c31, b1, a0, 3);                                     \
    c32 = vfmaq_laneq_f32(c32, b2, a0, 3);                                     \
    c40 = vfmaq_laneq_f32(c40, b0, a1, 0);                                     \
    c41 = vfmaq_laneq_f32(c41, b1, a1, 0);                                     \
    c42 = vfmaq_laneq_f32(c42, b2, a1, 0);                                     \
    c50 = vfmaq_laneq_f32(c50, b0, a1, 1);                                     \
    c51 = vfmaq_laneq_f32(c51, b1, a1, 1);                                     \
    c52 = vfmaq_laneq_f32(c52, b2, a1, 1);                                     \
    c60 = vfmaq_laneq_f32(c60, b0, a1, 2);                                     \
    c61 = vfmaq_laneq_f32(c61, b1, a1, 2);                                     \
    c62 = vfmaq_laneq_f32(c62, b2, a1, 2);                                     \
    c70 = vfmaq_laneq_f32(c70, b0, a1, 3);                                     \
    c71 = vfmaq_laneq_f32(c71, b1, a1, 3);                                     \
    c72 = vfmaq_laneq_f32(c72, b2, a1, 3);                                     \
  } while (0)

#define NEON_STORE_ROW_OVERWRITE(row_ptr, v0, v1, v2)                          \
  do {                                                                         \
    vst1q_f32((row_ptr) + 0, (v0));                                            \
    vst1q_f32((row_ptr) + 4, (v1));                                            \
    vst1q_f32((row_ptr) + 8, (v2));                                            \
  } while (0)

#define NEON_STORE_ROW_ACCUM(row_ptr, v0, v1, v2)                              \
  do {                                                                         \
    vst1q_f32((row_ptr) + 0, vaddq_f32(vld1q_f32((row_ptr) + 0), (v0)));       \
    vst1q_f32((row_ptr) + 4, vaddq_f32(vld1q_f32((row_ptr) + 4), (v1)));       \
    vst1q_f32((row_ptr) + 8, vaddq_f32(vld1q_f32((row_ptr) + 8), (v2)));       \
  } while (0)

#define NEON_STORE_ROW_FUSED_D(c_ptr, d_ptr, v0, v1, v2, vbeta)                \
  do {                                                                         \
    vst1q_f32((c_ptr) + 0, vfmaq_f32((v0), vld1q_f32((d_ptr) + 0), (vbeta)));  \
    vst1q_f32((c_ptr) + 4, vfmaq_f32((v1), vld1q_f32((d_ptr) + 4), (vbeta)));  \
    vst1q_f32((c_ptr) + 8, vfmaq_f32((v2), vld1q_f32((d_ptr) + 8), (vbeta)));  \
  } while (0)

// Fast full-tile NEON 8x12 microkernel: no local array -> no stack canary
// or large stack frame on the hot path.
static void ukernel_neon_8x12_full(uint32_t kc, const float *restrict pa,
                                   const float *restrict pb, float *restrict c,
                                   uint32_t c_row_stride,
                                   const float *restrict d,
                                   uint32_t d_row_stride, float beta, int has_d,
                                   int accumulate) {
  float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f),
              c02 = vdupq_n_f32(0.0f);
  float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f),
              c12 = vdupq_n_f32(0.0f);
  float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f),
              c22 = vdupq_n_f32(0.0f);
  float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f),
              c32 = vdupq_n_f32(0.0f);
  float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f),
              c42 = vdupq_n_f32(0.0f);
  float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f),
              c52 = vdupq_n_f32(0.0f);
  float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f),
              c62 = vdupq_n_f32(0.0f);
  float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f),
              c72 = vdupq_n_f32(0.0f);

  uint32_t k = 0;
  for (; k + 4 <= kc; k += 4) {
    NEON_8X12_K_STEP(pa + 0, pb + 0);
    NEON_8X12_K_STEP(pa + 8, pb + 12);
    NEON_8X12_K_STEP(pa + 16, pb + 24);
    NEON_8X12_K_STEP(pa + 24, pb + 36);
    pa += 32;
    pb += 48;
  }
  for (; k < kc; ++k) {
    NEON_8X12_K_STEP(pa, pb);
    pa += 8;
    pb += 12;
  }

  if (accumulate) {
    NEON_STORE_ROW_ACCUM(c + (size_t)0 * c_row_stride, c00, c01, c02);
    NEON_STORE_ROW_ACCUM(c + (size_t)1 * c_row_stride, c10, c11, c12);
    NEON_STORE_ROW_ACCUM(c + (size_t)2 * c_row_stride, c20, c21, c22);
    NEON_STORE_ROW_ACCUM(c + (size_t)3 * c_row_stride, c30, c31, c32);
    NEON_STORE_ROW_ACCUM(c + (size_t)4 * c_row_stride, c40, c41, c42);
    NEON_STORE_ROW_ACCUM(c + (size_t)5 * c_row_stride, c50, c51, c52);
    NEON_STORE_ROW_ACCUM(c + (size_t)6 * c_row_stride, c60, c61, c62);
    NEON_STORE_ROW_ACCUM(c + (size_t)7 * c_row_stride, c70, c71, c72);
  } else if (has_d) {
    float32x4_t vbeta = vdupq_n_f32(beta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)0 * c_row_stride,
                           d + (size_t)0 * d_row_stride, c00, c01, c02, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)1 * c_row_stride,
                           d + (size_t)1 * d_row_stride, c10, c11, c12, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)2 * c_row_stride,
                           d + (size_t)2 * d_row_stride, c20, c21, c22, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)3 * c_row_stride,
                           d + (size_t)3 * d_row_stride, c30, c31, c32, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)4 * c_row_stride,
                           d + (size_t)4 * d_row_stride, c40, c41, c42, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)5 * c_row_stride,
                           d + (size_t)5 * d_row_stride, c50, c51, c52, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)6 * c_row_stride,
                           d + (size_t)6 * d_row_stride, c60, c61, c62, vbeta);
    NEON_STORE_ROW_FUSED_D(c + (size_t)7 * c_row_stride,
                           d + (size_t)7 * d_row_stride, c70, c71, c72, vbeta);
  } else {
    NEON_STORE_ROW_OVERWRITE(c + (size_t)0 * c_row_stride, c00, c01, c02);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)1 * c_row_stride, c10, c11, c12);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)2 * c_row_stride, c20, c21, c22);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)3 * c_row_stride, c30, c31, c32);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)4 * c_row_stride, c40, c41, c42);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)5 * c_row_stride, c50, c51, c52);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)6 * c_row_stride, c60, c61, c62);
    NEON_STORE_ROW_OVERWRITE(c + (size_t)7 * c_row_stride, c70, c71, c72);
  }
}

static void ukernel_neon_8x12(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  if (mr == 8 && nr == 12 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    ukernel_neon_8x12_full(kc, pa, pb, c, c_row_stride, d, d_row_stride, beta,
                           has_d, accumulate);
    return;
  }

  MAT2_ALIGN(16) float tmp[8 * 12];
  ukernel_neon_8x12_full(kc, pa, pb, tmp, 12, NULL, 0, 0.0f, 0, 0);
  store_tile_generic(tmp, 12, c, c_row_stride, c_col_stride, d, d_row_stride,
                     d_col_stride, mr, nr, beta, has_d, accumulate);
}

#undef NEON_8X12_K_STEP
#undef NEON_STORE_ROW_OVERWRITE
#undef NEON_STORE_ROW_ACCUM
#undef NEON_STORE_ROW_FUSED_D
#endif // MAT2_HAVE_NEON

// ============================== generic packing =============================

#if !MAT2_HAVE_NEON
static void pack_a_generic(const float *a, uint32_t mr, uint32_t kc,
                           uint32_t a_row_stride, uint32_t a_col_stride,
                           float alpha, uint32_t MR, float *restrict dst) {
  if (alpha == 1.0f) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  } else {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = alpha * ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  }
}

static void pack_b_generic(const float *b, uint32_t kc, uint32_t nr,
                           uint32_t b_row_stride, uint32_t b_col_stride,
                           uint32_t NR, float *restrict dst) {
  if (b_col_stride == 1 && nr == NR) {
    for (uint32_t k = 0; k < kc; ++k) {
      memcpy(dst, b + (size_t)k * b_row_stride, (size_t)NR * sizeof(float));
      dst += NR;
    }
    return;
  }
  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < nr; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = nr; j < NR; ++j)
      dst[j] = 0.0f;
    dst += NR;
  }
}
#endif

// ============================ x86-64 AVX2 6x16 ==============================

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME

#if MAT2_HAVE_AVX2_RUNTIME
#define MAT2_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MAT2_AVX2_ATTR
#endif

// 12 __m256 accumulators + 2 B vectors + 1 broadcast A = 15/16 YMM registers.
#define AVX2_6X16_K_STEP(ap, bp)                                               \
  do {                                                                         \
    __m256 b0 = _mm256_loadu_ps((bp) + 0);                                     \
    __m256 b1 = _mm256_loadu_ps((bp) + 8);                                     \
    __m256 a;                                                                  \
    a = _mm256_broadcast_ss((ap) + 0);                                         \
    c00 = _mm256_fmadd_ps(a, b0, c00);                                         \
    c01 = _mm256_fmadd_ps(a, b1, c01);                                         \
    a = _mm256_broadcast_ss((ap) + 1);                                         \
    c10 = _mm256_fmadd_ps(a, b0, c10);                                         \
    c11 = _mm256_fmadd_ps(a, b1, c11);                                         \
    a = _mm256_broadcast_ss((ap) + 2);                                         \
    c20 = _mm256_fmadd_ps(a, b0, c20);                                         \
    c21 = _mm256_fmadd_ps(a, b1, c21);                                         \
    a = _mm256_broadcast_ss((ap) + 3);                                         \
    c30 = _mm256_fmadd_ps(a, b0, c30);                                         \
    c31 = _mm256_fmadd_ps(a, b1, c31);                                         \
    a = _mm256_broadcast_ss((ap) + 4);                                         \
    c40 = _mm256_fmadd_ps(a, b0, c40);                                         \
    c41 = _mm256_fmadd_ps(a, b1, c41);                                         \
    a = _mm256_broadcast_ss((ap) + 5);                                         \
    c50 = _mm256_fmadd_ps(a, b0, c50);                                         \
    c51 = _mm256_fmadd_ps(a, b1, c51);                                         \
  } while (0)

#define AVX2_STORE_ROW_OVERWRITE(row_ptr, v0, v1)                              \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0, (v0));                                     \
    _mm256_storeu_ps((row_ptr) + 8, (v1));                                     \
  } while (0)

#define AVX2_STORE_ROW_ACCUM(row_ptr, v0, v1)                                  \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 0), (v0)));     \
    _mm256_storeu_ps((row_ptr) + 8,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 8), (v1)));     \
  } while (0)

#define AVX2_STORE_ROW_FUSED_D(c_ptr, d_ptr, v0, v1, vbeta)                    \
  do {                                                                         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 0,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 0), (vbeta), (v0)));         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 8,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 8), (vbeta), (v1)));         \
  } while (0)

MAT2_AVX2_ATTR
static void ukernel_avx2_6x16(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
  __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

  uint32_t k = 0;
  for (; k + 4 <= kc; k += 4) {
    AVX2_6X16_K_STEP(pa + 0, pb + 0);
    AVX2_6X16_K_STEP(pa + 6, pb + 16);
    AVX2_6X16_K_STEP(pa + 12, pb + 32);
    AVX2_6X16_K_STEP(pa + 18, pb + 48);
    pa += 24;
    pb += 64;
  }
  for (; k < kc; ++k) {
    AVX2_6X16_K_STEP(pa, pb);
    pa += 6;
    pb += 16;
  }

  if (mr == 6 && nr == 16 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    if (accumulate) {
      AVX2_STORE_ROW_ACCUM(c + (size_t)0 * c_row_stride, c00, c01);
      AVX2_STORE_ROW_ACCUM(c + (size_t)1 * c_row_stride, c10, c11);
      AVX2_STORE_ROW_ACCUM(c + (size_t)2 * c_row_stride, c20, c21);
      AVX2_STORE_ROW_ACCUM(c + (size_t)3 * c_row_stride, c30, c31);
      AVX2_STORE_ROW_ACCUM(c + (size_t)4 * c_row_stride, c40, c41);
      AVX2_STORE_ROW_ACCUM(c + (size_t)5 * c_row_stride, c50, c51);
    } else if (has_d) {
      __m256 vbeta = _mm256_set1_ps(beta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)0 * c_row_stride,
                             d + (size_t)0 * d_row_stride, c00, c01, vbeta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)1 * c_row_stride,
                             d + (size_t)1 * d_row_stride, c10, c11, vbeta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)2 * c_row_stride,
                             d + (size_t)2 * d_row_stride, c20, c21, vbeta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)3 * c_row_stride,
                             d + (size_t)3 * d_row_stride, c30, c31, vbeta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)4 * c_row_stride,
                             d + (size_t)4 * d_row_stride, c40, c41, vbeta);
      AVX2_STORE_ROW_FUSED_D(c + (size_t)5 * c_row_stride,
                             d + (size_t)5 * d_row_stride, c50, c51, vbeta);
    } else {
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)0 * c_row_stride, c00, c01);
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)1 * c_row_stride, c10, c11);
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)2 * c_row_stride, c20, c21);
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)3 * c_row_stride, c30, c31);
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)4 * c_row_stride, c40, c41);
      AVX2_STORE_ROW_OVERWRITE(c + (size_t)5 * c_row_stride, c50, c51);
    }
    return;
  }

  MAT2_ALIGN(32) float tmp[6 * 16];
  AVX2_STORE_ROW_OVERWRITE(tmp + 0 * 16, c00, c01);
  AVX2_STORE_ROW_OVERWRITE(tmp + 1 * 16, c10, c11);
  AVX2_STORE_ROW_OVERWRITE(tmp + 2 * 16, c20, c21);
  AVX2_STORE_ROW_OVERWRITE(tmp + 3 * 16, c30, c31);
  AVX2_STORE_ROW_OVERWRITE(tmp + 4 * 16, c40, c41);
  AVX2_STORE_ROW_OVERWRITE(tmp + 5 * 16, c50, c51);
  store_tile_generic(tmp, 16, c, c_row_stride, c_col_stride, d, d_row_stride,
                     d_col_stride, mr, nr, beta, has_d, accumulate);
}

#undef AVX2_6X16_K_STEP
#undef AVX2_STORE_ROW_OVERWRITE
#undef AVX2_STORE_ROW_ACCUM
#undef AVX2_STORE_ROW_FUSED_D
#undef MAT2_AVX2_ATTR
#endif // AVX2

// =========================== portable scalar 4x8 ============================

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
static void ukernel_scalar_4x8(uint32_t kc, const float *restrict pa,
                               const float *restrict pb, float *c,
                               uint32_t c_row_stride, uint32_t c_col_stride,
                               const float *d, uint32_t d_row_stride,
                               uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                               float beta, int has_d, int accumulate) {
  MAT2_ALIGN(32) float acc[4 * 8] = {0};

  for (uint32_t k = 0; k < kc; ++k) {
    float a0 = pa[0], a1 = pa[1], a2 = pa[2], a3 = pa[3];
    for (uint32_t j = 0; j < 8; ++j) {
      float bj = pb[j];
      acc[0 * 8 + j] += a0 * bj;
      acc[1 * 8 + j] += a1 * bj;
      acc[2 * 8 + j] += a2 * bj;
      acc[3 * 8 + j] += a3 * bj;
    }
    pa += 4;
    pb += 8;
  }

  store_tile_generic(acc, 8, c, c_row_stride, c_col_stride, d, d_row_stride,
                     d_col_stride, mr, nr, beta, has_d, accumulate);
}
#endif

// ========================== BLIS macro-kernel ===============================

typedef void (*Mat2MicroKernelFn)(uint32_t kc, const float *restrict pa,
                                  const float *restrict pb, float *c,
                                  uint32_t c_row_stride, uint32_t c_col_stride,
                                  const float *d, uint32_t d_row_stride,
                                  uint32_t d_col_stride, uint32_t mr,
                                  uint32_t nr, float beta, int has_d,
                                  int accumulate);

typedef struct {
  uint32_t mr;
  uint32_t nr;
  Mat2MicroKernelFn ukernel;
} Mat2GemmArch;

static Mat2GemmArch select_gemm_arch(void) {
#if MAT2_HAVE_NEON
  Mat2GemmArch arch = {8u, 12u, ukernel_neon_8x12};
  return arch;
#elif MAT2_HAVE_AVX2_STATIC
  Mat2GemmArch arch = {6u, 16u, ukernel_avx2_6x16};
  return arch;
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    Mat2GemmArch arch = {6u, 16u, ukernel_avx2_6x16};
    return arch;
  }
  Mat2GemmArch arch = {4u, 8u, ukernel_scalar_4x8};
  return arch;
#else
  Mat2GemmArch arch = {4u, 8u, ukernel_scalar_4x8};
  return arch;
#endif
}

typedef struct {
  const float *b;
  float *pack_b;
  uint32_t kc;
  uint32_t nc;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t nr;
} PackBContext;

static void pack_b_panels_range(void *context, uint32_t p0, uint32_t p1) {
  const PackBContext *ctx = (const PackBContext *)context;
  const uint32_t nr_step = ctx->nr;
  for (uint32_t p = p0; p < p1; ++p) {
    uint32_t j = p * nr_step;
    uint32_t nr = (ctx->nc - j < nr_step) ? (ctx->nc - j) : nr_step;
    const float *b_src = ctx->b + (size_t)j * ctx->b_col_stride;
    float *b_dst = ctx->pack_b + (size_t)p * ctx->kc * nr_step;
#if MAT2_HAVE_NEON
    pack_b_neon_12(b_src, ctx->kc, nr, ctx->b_row_stride, ctx->b_col_stride,
                   b_dst);
#else
    pack_b_generic(b_src, ctx->kc, nr, ctx->b_row_stride, ctx->b_col_stride,
                   nr_step, b_dst);
#endif
  }
}

typedef struct {
  const Mat2 *A;
  Mat2 *C;
  const Mat2 *D;
  const float *pack_b;
  uint32_t jc;
  uint32_t pc;
  uint32_t nc;
  uint32_t kc;
  float alpha;
  float beta;
  int has_d;
  int accumulate;
  Mat2GemmArch arch;
} MacroPanelContext;

#define MATMUL_MAX_MR 8u

static void gemm_macro_rows_range(void *context, uint32_t m0, uint32_t m1) {
  const MacroPanelContext *ctx = (const MacroPanelContext *)context;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;
  const uint32_t kc = ctx->kc;
  const uint32_t nc = ctx->nc;
  const uint32_t jc = ctx->jc;
  const uint32_t pc = ctx->pc;
  const Mat2 *A = ctx->A;
  Mat2 *C = ctx->C;
  const Mat2 *D = ctx->D;
#if !MAT2_HAVE_NEON
  const Mat2MicroKernelFn ukernel = ctx->arch.ukernel;
#endif

  // Stack-local MR x KC micro-panel of A (<= 16 KB): stays 100% L1D-resident
  // on both P-cores and smaller E-cores while streaming contiguous C rows.
  MAT2_ALIGN(64) float pack_a[MATMUL_MAX_MR * MATMUL_KC];

  for (uint32_t i = m0; i < m1; i += MR) {
    uint32_t mr = (m1 - i < MR) ? (m1 - i) : MR;
    const float *a_src =
        A->data + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
#if MAT2_HAVE_NEON
    pack_a_neon_8(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                  pack_a);
#else
    pack_a_generic(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha, MR,
                   pack_a);
#endif

    const float *pb = ctx->pack_b;
    for (uint32_t j = 0; j < nc; j += NR) {
      uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
      float *c_dst = C->data + (size_t)i * C->row_stride +
                     (size_t)(jc + j) * C->col_stride;
      const float *d_src = ctx->has_d ? (D->data + (size_t)i * D->row_stride +
                                         (size_t)(jc + j) * D->col_stride)
                                      : NULL;
#if MAT2_HAVE_NEON
      if (mr == 8 && nr == 12 && C->col_stride == 1 &&
          (ctx->accumulate || !ctx->has_d || D->col_stride == 1)) {
        ukernel_neon_8x12_full(kc, pack_a, pb, c_dst, C->row_stride, d_src,
                               ctx->has_d ? D->row_stride : 0, ctx->beta,
                               ctx->has_d, ctx->accumulate);
      } else {
        ukernel_neon_8x12(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride,
                          d_src, ctx->has_d ? D->row_stride : 0,
                          ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta,
                          ctx->has_d, ctx->accumulate);
      }
#else
      ukernel(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride, d_src,
              ctx->has_d ? D->row_stride : 0, ctx->has_d ? D->col_stride : 0,
              mr, nr, ctx->beta, ctx->has_d, ctx->accumulate);
#endif
      pb += (size_t)kc * NR;
    }
  }
}

// ============================== epilogue helpers ============================

static int mat2SameView(const Mat2 *x, const Mat2 *y) {
  return x->data == y->data && x->rows == y->rows && x->cols == y->cols &&
         x->row_stride == y->row_stride && x->col_stride == y->col_stride;
}

MAT2_SIMD
static void scaleRowsContiguous(float *restrict c, const float *restrict d,
                                float beta, uint32_t N, uint32_t m0,
                                uint32_t m1, uint32_t c_row_stride,
                                uint32_t d_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *d_row = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] = beta * d_row[j];
  }
}

MAT2_SIMD
static void scaleInPlaceRowsContiguous(float *c, float beta, uint32_t N,
                                       uint32_t m0, uint32_t m1,
                                       uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] *= beta;
  }
}

static void scaleRowsStrided(float *c, const float *d, float beta, uint32_t N,
                             uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                             uint32_t c_col_stride, uint32_t d_row_stride,
                             uint32_t d_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    const float *d_row = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] = beta * d_row[(size_t)j * d_col_stride];
  }
}

static void scaleInPlaceRowsStrided(float *c, float beta, uint32_t N,
                                    uint32_t m0, uint32_t m1,
                                    uint32_t c_row_stride,
                                    uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] *= beta;
  }
}

typedef struct {
  Mat2 *C;
  const Mat2 *D;
  float beta;
  uint32_t N;
  int in_place;
} Mat2ScaleRange;

static void mat2ScaleApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ScaleRange *range = (const Mat2ScaleRange *)context;
  const Mat2 *C = range->C;
  if (range->in_place) {
    if (C->col_stride == 1)
      scaleInPlaceRowsContiguous(C->data, range->beta, range->N, m0, m1,
                                 C->row_stride);
    else
      scaleInPlaceRowsStrided(C->data, range->beta, range->N, m0, m1,
                              C->row_stride, C->col_stride);
  } else {
    const Mat2 *D = range->D;
    if (C->col_stride == 1 && D->col_stride == 1)
      scaleRowsContiguous(C->data, D->data, range->beta, range->N, m0, m1,
                          C->row_stride, D->row_stride);
    else
      scaleRowsStrided(C->data, D->data, range->beta, range->N, m0, m1,
                       C->row_stride, C->col_stride, D->row_stride,
                       D->col_stride);
  }
}

static void clearRowsContiguous(float *c, uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i)
    memset(c + (size_t)i * c_row_stride, 0, (size_t)N * sizeof(*c));
}

static void clearRowsStrided(float *c, uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t c_row_stride, uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] = 0.0f;
  }
}

typedef struct {
  Mat2 *C;
  uint32_t N;
} Mat2ClearRange;

static void mat2ClearApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ClearRange *range = (const Mat2ClearRange *)context;
  const Mat2 *C = range->C;
  if (C->col_stride == 1)
    clearRowsContiguous(C->data, range->N, m0, m1, C->row_stride);
  else
    clearRowsStrided(C->data, range->N, m0, m1, C->row_stride, C->col_stride);
}

static void clearMat2(Mat2 *C) {
  if (C->rows == 0 || C->cols == 0)
    return;
  Mat2ClearRange range = {C, C->cols};
  mat2ParallelRowsChunked(C->rows, 16, (uint64_t)C->rows * C->cols,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ClearApply,
                          &range);
}

static void scaleMat2(Mat2 *C, const Mat2 *D, float beta) {
  if (C->rows == 0 || C->cols == 0)
    return;
  if (!D) {
    clearMat2(C);
    return;
  }
  int in_place = mat2SameView(C, D);
  if (in_place && beta == 1.0f)
    return;
  Mat2ScaleRange range = {C, D, beta, C->cols, in_place};
  mat2ParallelRowsChunked(C->rows, 16, (uint64_t)C->rows * C->cols,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ScaleApply,
                          &range);
}

// ============================== GEMM driver =================================

static void gemmMat2Impl(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha,
                         const Mat2 *D, float beta) {
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (M == 0 || N == 0)
    return;
  if (alpha == 0.0f || K == 0) {
    if (beta == 0.0f || !D)
      clearMat2(C);
    else
      scaleMat2(C, D, beta);
    return;
  }

  const int has_d = (D != NULL && beta != 0.0f);
  const Mat2GemmArch arch = select_gemm_arch();
  const uint32_t MR = arch.mr;
  const uint32_t NR = arch.nr;

  // Determine effective NC/KC block sizes and allocate a single reusable
  // packB buffer (stack buffer for small problems, aligned heap for large).
  uint32_t nc_block = MATMUL_NC;
  nc_block = (nc_block / NR) * NR;
  if (nc_block == 0)
    nc_block = NR;
  uint32_t kc_block = MATMUL_KC;

  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint32_t max_nc_padded = ((max_nc + NR - 1u) / NR) * NR;
  uint32_t max_kc = K < kc_block ? K : kc_block;
  size_t pack_b_floats = (size_t)max_nc_padded * max_kc;

  MAT2_ALIGN(64) float stack_pack_b[MATMUL_STACK_PACKB_FLOATS];
  float *heap_pack_b = NULL;
  float *pack_b = stack_pack_b;

  if (pack_b_floats > MATMUL_STACK_PACKB_FLOATS) {
    heap_pack_b =
        (float *)mat2_aligned_alloc(64, pack_b_floats * sizeof(float));
    if (heap_pack_b) {
      pack_b = heap_pack_b;
    } else {
      // OOM fallback: shrink blocks to fit in the stack buffer, still using
      // the full SIMD microkernel.
      kc_block = 64u;
      nc_block = (MATMUL_STACK_PACKB_FLOATS / kc_block / NR) * NR;
      if (nc_block < NR) {
        nc_block = NR;
        kc_block = MATMUL_STACK_PACKB_FLOATS / NR;
      }
    }
  }

  const uint32_t row_chunk_align = MR * 2u;

  for (uint32_t jc = 0; jc < N; jc += nc_block) {
    uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
    uint32_t n_panels = (nc + NR - 1u) / NR;

    for (uint32_t pc = 0; pc < K; pc += kc_block) {
      uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

      PackBContext pb_ctx = {
          B->data + (size_t)pc * B->row_stride + (size_t)jc * B->col_stride,
          pack_b,
          kc,
          nc,
          B->row_stride,
          B->col_stride,
          NR,
      };
      mat2ParallelRowsChunked(n_panels, 2, (uint64_t)kc * nc,
                              MATMUL_PACKB_THREAD_MIN_WORK, pack_b_panels_range,
                              &pb_ctx);

      MacroPanelContext m_ctx = {
          A, C, D, pack_b, jc, pc, nc, kc, alpha, beta, has_d, pc > 0, arch,
      };
      mat2ParallelRowsChunked(M, row_chunk_align, (uint64_t)M * nc * kc,
                              MATMUL_THREAD_MIN_WORK, gemm_macro_rows_range,
                              &m_ctx);
    }
  }

  if (heap_pack_b)
    mat2_aligned_free(heap_pack_b);
}

// ============================== public API ==================================

void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  gemmMat2Impl(C, A, B, 1.0f, NULL, 0.0f);
}

void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta) {
  gemmMat2Impl(C, A, B, alpha, D, beta);
}

// ============================== end of Mat2 =================================
