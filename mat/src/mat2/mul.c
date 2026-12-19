#include "mul.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "mat2/mul_internal.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>

// ============================== macro panel =================================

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

  for (uint32_t i = m0; i < m1;) {
    uint32_t mr = (m1 - i < MR) ? (m1 - i) : MR;
    const float *a_src =
        A->data + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
    ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                     MR, pack_a);

    const float *pb = ctx->pack_b;
    for (uint32_t j = 0; j < nc;) {
      uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
      float *c_dst = C->data + (size_t)i * C->row_stride +
                     (size_t)(jc + j) * C->col_stride;
      const float *d_src = ctx->has_d ? (D->data + (size_t)i * D->row_stride +
                                         (size_t)(jc + j) * D->col_stride)
                                      : NULL;
      ctx->arch.ukernel(kc, pack_a, pb, c_dst, C->row_stride, C->col_stride,
                        d_src, ctx->has_d ? D->row_stride : 0,
                        ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta,
                        ctx->has_d, ctx->accumulate);
      pb += (size_t)kc * NR;
      j += nr;
    }
    i += mr;
  }
}

// ============================== epilogue helpers ============================

static int mat2SameView(const Mat2 *x, const Mat2 *y) {
  return x->data == y->data && x->rows == y->rows && x->cols == y->cols &&
         x->row_stride == y->row_stride && x->col_stride == y->col_stride;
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
      mat2EwScaleInPlaceStrided(C->data, range->beta, range->N, m0, m1,
                                C->row_stride, C->col_stride);
  } else {
    const Mat2 *D = range->D;
    if (C->col_stride == 1 && D->col_stride == 1)
      mat2EwScaleContiguous(C->data, D->data, range->beta, range->N, m0, m1,
                            C->row_stride, D->row_stride);
    else
      mat2EwScaleStrided(C->data, D->data, range->beta, range->N, m0, m1,
                         C->row_stride, C->col_stride, D->row_stride,
                         D->col_stride);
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
    mat2EwClearContiguous(C->data, range->N, m0, m1, C->row_stride);
  else
    mat2EwClearStrided(C->data, range->N, m0, m1, C->row_stride, C->col_stride);
}

void mat2Clear(Mat2 *C) {
  if (C->rows == 0 || C->cols == 0)
    return;
  Mat2ClearRange range = {C, C->cols};
  mat2ParallelRowsChunked(C->rows, 16, (uint64_t)C->rows * C->cols,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ClearApply,
                          &range);
}

void mat2Scale(Mat2 *C, const Mat2 *D, float beta) {
  if (C->rows == 0 || C->cols == 0)
    return;
  if (!D) {
    mat2Clear(C);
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
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && B->cols == C->cols && A->cols == B->rows);
  assert(D == NULL || beta == 0.0f ||
         (D->rows == C->rows && D->cols == C->cols));

  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (M == 0 || N == 0)
    return;
  if (alpha == 0.0f || K == 0) {
    if (beta == 0.0f || !D)
      mat2Clear(C);
    else
      mat2Scale(C, D, beta);
    return;
  }

  const int has_d = (D != NULL && beta != 0.0f);
  const Mat2GemmArch arch = mat2GemmSelectArch();
  const uint32_t MR = arch.mr;
  const uint32_t NR = arch.nr;

  MAT2_ALIGN(64) float stack_pack_b[MATMUL_STACK_PACKB_FLOATS];
  Mat2PackBScratch pb_scratch = mat2GemmAcquirePackB(
      N, K, NR, MATMUL_KC, 0, stack_pack_b, MATMUL_STACK_PACKB_FLOATS);
  const uint32_t kc_block = pb_scratch.kc_block;
  const uint32_t nc_block = pb_scratch.nc_block;
  float *const pack_b = pb_scratch.data;

  const uint32_t row_chunk_align = MR * 2u;

  for (uint32_t jc = 0; jc < N;) {
    uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
    uint32_t n_panels = mat2_ceil_div_u32(nc, NR);

    for (uint32_t pc = 0; pc < K;) {
      uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

      Mat2PackBContext pb_ctx = {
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
                              MATMUL_PACKB_THREAD_MIN_WORK,
                              mat2GemmPackBPanelsRange, &pb_ctx);

      MacroPanelContext m_ctx = {
          A, C, D, pack_b, jc, pc, nc, kc, alpha, beta, has_d, pc > 0, arch,
      };
      mat2ParallelRowsChunked(M, row_chunk_align, (uint64_t)M * nc * kc,
                              MATMUL_THREAD_MIN_WORK, gemm_macro_rows_range,
                              &m_ctx);
      pc += kc;
    }
    jc += nc;
  }

  mat2GemmReleasePackB(&pb_scratch);
}

// ============================== public API ==================================

void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  gemmMat2Impl(C, A, B, 1.0f, NULL, 0.0f);
}

void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta) {
  gemmMat2Impl(C, A, B, alpha, D, beta);
}
