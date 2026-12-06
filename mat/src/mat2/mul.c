#include "mul.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "runtime/parallel.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// Blocking parameters:
// - KC = 384 keeps stack-local packA (<= 8 * 384 * 4 = 12 KB) 100% L1D-resident
//   on both P-cores and smaller E-cores while cutting C write-back traffic and
//   thread-pool barriers by 33% vs KC = 256.
// - Adaptive NC expands up to MATMUL_PACKB_MAX_BYTES (4 MB) so matrices up to
//   N ~ 2700 fit in a single jc pass (packing A only once and slashing outer
//   barriers), while huge matrices stream with bounded 4 MB scratch memory.
#ifndef MATMUL_KC
#define MATMUL_KC 384u
#endif
#ifndef MATMUL_PACKB_MAX_BYTES
#define MATMUL_PACKB_MAX_BYTES (4u * 1024u * 1024u)
#endif

#ifndef MATMUL_THREAD_MIN_WORK
#define MATMUL_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_EPILOGUE_THREAD_MIN_WORK
#define MATMUL_EPILOGUE_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_PACKB_THREAD_MIN_WORK
#define MATMUL_PACKB_THREAD_MIN_WORK (1u << 16)
#endif

// Small GEMMs fit packB on the stack and avoid heap allocation entirely.
#define MATMUL_STACK_PACKB_FLOATS 4096u

// ============================== packB / macro ===============================

typedef struct {
  const float *b;
  float *pack_b;
  uint32_t kc;
  uint32_t nc;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t nr;
  Mat2PackBFn pack_b_fn;
} PackBContext;

static void pack_b_panels_range(void *context, uint32_t p0, uint32_t p1) {
  const PackBContext *ctx = (const PackBContext *)context;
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

  // Stack-local MR x KC micro-panel of A (<= 12 KB): stays L1D-resident while
  // streaming across all NR panels in packB.
  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MATMUL_KC];

  for (uint32_t i = m0; i < m1; i += MR) {
    uint32_t mr = (m1 - i < MR) ? (m1 - i) : MR;
    const float *a_src =
        A->data + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
    ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                     MR, pack_a);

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
        mat2GemmUkernelNeon8x12Full(kc, pack_a, pb, c_dst, C->row_stride, d_src,
                                    ctx->has_d ? D->row_stride : 0, ctx->beta,
                                    ctx->has_d, ctx->accumulate);
      } else {
        mat2GemmUkernelNeon8x12(
            kc, pack_a, pb, c_dst, C->row_stride, C->col_stride, d_src,
            ctx->has_d ? D->row_stride : 0, ctx->has_d ? D->col_stride : 0, mr,
            nr, ctx->beta, ctx->has_d, ctx->accumulate);
      }
#else
      ctx->arch.ukernel(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride,
                        d_src, ctx->has_d ? D->row_stride : 0,
                        ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta,
                        ctx->has_d, ctx->accumulate);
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
      mat2EwScaleInPlaceContiguous(C->data, range->beta, range->N, m0, m1,
                                   C->row_stride);
    else
      scaleInPlaceRowsStrided(C->data, range->beta, range->N, m0, m1,
                              C->row_stride, C->col_stride);
  } else {
    const Mat2 *D = range->D;
    if (C->col_stride == 1 && D->col_stride == 1)
      mat2EwScaleContiguous(C->data, D->data, range->beta, range->N, m0, m1,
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
  const Mat2GemmArch arch = mat2GemmSelectArch();
  const uint32_t MR = arch.mr;
  const uint32_t NR = arch.nr;

  uint32_t kc_block = MATMUL_KC;
  uint32_t max_kc = K < kc_block ? K : kc_block;
  size_t pack_b_cap_floats = MATMUL_PACKB_MAX_BYTES / sizeof(float);
  uint32_t nc_block = (uint32_t)((pack_b_cap_floats / max_kc / NR) * NR);
  if (nc_block < NR)
    nc_block = NR;

  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint32_t max_nc_padded = ((max_nc + NR - 1u) / NR) * NR;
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
          arch.pack_b,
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
