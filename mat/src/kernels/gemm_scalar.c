#include "kernels/gemm_kernel.h"
#include <stddef.h>
#include <string.h>

void mat2GemmStoreTileGeneric(const float *tmp, uint32_t tmp_stride, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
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

void mat2GemmPackAGeneric(const float *a, uint32_t mr, uint32_t kc,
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

void mat2GemmPackBGeneric(const float *b, uint32_t kc, uint32_t nr,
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

void mat2GemmPackBPanelsRange(void *context, uint32_t p0, uint32_t p1) {
  const Mat2PackBContext *ctx = (const Mat2PackBContext *)context;
  const uint32_t nr_step = ctx->nr;
  for (uint32_t p = p0; p < p1; ++p) {
    uint32_t j = p * nr_step;
    uint32_t nr = (ctx->nc - j < nr_step) ? (ctx->nc - j) : nr_step;
    const float *b_src = ctx->b + (size_t)j * ctx->b_col_stride;
    float *b_dst = ctx->pack_b + (size_t)p * ctx->kc * nr_step;
    ctx->pack_b_fn(b_src, ctx->kc, nr, ctx->b_row_stride, ctx->b_col_stride,
                   nr_step, b_dst);
  }
}

Mat2PackBScratch mat2GemmAcquirePackB(uint32_t N, uint32_t K, uint32_t NR,
                                      uint32_t max_kc_cap, uint32_t max_nc_cap,
                                      float *stack_buf, size_t stack_cap) {
  if (NR == 0)
    NR = 1u;
  uint32_t kc_block = max_kc_cap > 0 ? max_kc_cap : 1u;
  uint32_t max_kc = (K > 0 && K < kc_block) ? K : kc_block;
  if (K == 0)
    max_kc = 1u;
  uint32_t nc_block;
  if (max_nc_cap > 0) {
    nc_block = (max_nc_cap / NR) * NR;
  } else {
    size_t cap_floats = (size_t)MATMUL_PACKB_MAX_BYTES / sizeof(float);
    size_t cap_nc = (cap_floats / max_kc / NR) * NR;
    nc_block = (cap_nc > (size_t)UINT32_MAX) ? ((UINT32_MAX / NR) * NR)
                                             : (uint32_t)cap_nc;
  }
  if (nc_block < NR)
    nc_block = NR;

  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint64_t max_nc_padded = mat2_round_up_u64(max_nc, NR);

  Mat2PackBScratch scratch = {stack_buf, NULL, kc_block, nc_block};
  size_t max_alloc_floats = SIZE_MAX / sizeof(float);
  if (max_nc_padded <= (uint64_t)(max_alloc_floats / max_kc)) {
    size_t pack_b_floats = (size_t)max_nc_padded * (size_t)max_kc;
    if (pack_b_floats <= stack_cap)
      return scratch;
    float *heap =
        (float *)mat2_aligned_alloc(64, pack_b_floats * sizeof(float));
    if (heap) {
      scratch.data = heap;
      scratch.heap = heap;
      return scratch;
    }
  }

  // OOM fallback into stack_buf: clamp kc_block <= max_kc_cap so stack-local
  // packA[MAT2_GEMM_MAX_MR * max_kc_cap] can never overflow, and respect
  // max_nc_cap when set. Caller guarantees stack_cap >= NR.
  uint32_t fallback_kc = kc_block < 64u ? kc_block : 64u;
  uint32_t fallback_nc = (uint32_t)((stack_cap / fallback_kc / NR) * NR);
  if (fallback_nc < NR) {
    fallback_nc = NR;
    uint32_t fit_kc = (uint32_t)(stack_cap / NR);
    if (fit_kc == 0)
      fit_kc = 1u;
    if (fit_kc < fallback_kc)
      fallback_kc = fit_kc;
  }
  if (max_nc_cap > 0 && fallback_nc > nc_block)
    fallback_nc = nc_block;
  scratch.kc_block = fallback_kc;
  scratch.nc_block = fallback_nc;
  return scratch;
}

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
void mat2GemmUkernelScalar4x8(uint32_t kc, const float *restrict pa,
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

  mat2GemmStoreTileGeneric(acc, 8, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}
#endif

Mat2GemmArch mat2GemmSelectArch(void) {
#if MAT2_HAVE_NEON
  Mat2GemmArch arch = {8u, 12u, mat2GemmPackANeon8, mat2GemmPackBNeon12,
                       mat2GemmUkernelNeon8x12};
  return arch;
#elif MAT2_HAVE_AVX2_STATIC
  Mat2GemmArch arch = {6u, 16u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelAvx2_6x16};
  return arch;
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    Mat2GemmArch arch = {6u, 16u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                         mat2GemmUkernelAvx2_6x16};
    return arch;
  }
  Mat2GemmArch arch = {4u, 8u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8};
  return arch;
#else
  Mat2GemmArch arch = {4u, 8u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8};
  return arch;
#endif
}
