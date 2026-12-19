#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

// =============================== C = A + B ==================================

typedef struct {
  Mat2 *C;
  const Mat2 *A;
  const Mat2 *B;
  uint32_t N;
} AddContext;

static void addRows(void *context, uint32_t m0, uint32_t m1) {
  const AddContext *ctx = (const AddContext *)context;
  if (ctx->C->col_stride == 1 && ctx->A->col_stride == 1 &&
      ctx->B->col_stride == 1) {
    mat2EwAddContiguous(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0,
                        m1, ctx->C->row_stride, ctx->A->row_stride,
                        ctx->B->row_stride);
  } else {
    mat2EwAddStrided(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                     ctx->C->row_stride, ctx->C->col_stride, ctx->A->row_stride,
                     ctx->A->col_stride, ctx->B->row_stride,
                     ctx->B->col_stride);
  }
}

void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  if (C->rows == 0 || C->cols == 0)
    return;
  AddContext ctx = {C, A, B, C->cols};
  mat2ParallelRowsChunked(C->rows, 16, (uint64_t)C->rows * C->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  Mat2 *A;
  const Mat2 *B;
  uint32_t N;
} AddInPlaceContext;

static void addInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const AddInPlaceContext *ctx = (const AddInPlaceContext *)context;
  if (ctx->A->col_stride == 1 && ctx->B->col_stride == 1) {
    mat2EwAddInPlaceContiguous(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                               ctx->A->row_stride, ctx->B->row_stride);
  } else {
    mat2EwAddInPlaceStrided(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                            ctx->A->row_stride, ctx->A->col_stride,
                            ctx->B->row_stride, ctx->B->col_stride);
  }
}

void addMat2InPlace(Mat2 *A, const Mat2 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  if (A->rows == 0 || A->cols == 0)
    return;
  AddInPlaceContext ctx = {A, B, A->cols};
  mat2ParallelRowsChunked(A->rows, 16, (uint64_t)A->rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addInPlaceRows,
                          &ctx);
}

// ============================= Y += alpha * X ===============================

typedef struct {
  Mat2 *Y;
  const Mat2 *X;
  float alpha;
  uint32_t N;
} AxpyContext;

static void axpyRows(void *context, uint32_t m0, uint32_t m1) {
  const AxpyContext *ctx = (const AxpyContext *)context;
  if (ctx->Y->col_stride == 1 && ctx->X->col_stride == 1) {
    mat2EwAxpyContiguous(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                         ctx->Y->row_stride, ctx->X->row_stride);
  } else {
    mat2EwAxpyStrided(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                      ctx->Y->row_stride, ctx->Y->col_stride,
                      ctx->X->row_stride, ctx->X->col_stride);
  }
}

void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X) {
  assert(Y != NULL && X != NULL);
  assert(Y->rows == X->rows && Y->cols == X->cols);
  if (Y->rows == 0 || Y->cols == 0)
    return;
  AxpyContext ctx = {Y, X, alpha, Y->cols};
  mat2ParallelRowsChunked(Y->rows, 16, (uint64_t)Y->rows * Y->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpyRows, &ctx);
}
