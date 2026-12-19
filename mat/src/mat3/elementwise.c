#include "elementwise.h"
#include "kernels/ew_kernel.h"
#include "runtime/parallel.h"
#include <assert.h>
#include <stddef.h>

// =============================== C = A + B ==================================

typedef struct {
  Mat3 *C;
  const Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
} Add3Context;

static void add3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3Context *ctx = (const Add3Context *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;
  const int contig =
      (C->col_stride == 1 && A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwAddContiguous(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                          A->row_stride, B->row_stride);
    } else {
      mat2EwAddStrided(c_base, a_base, b_base, N, i0, i1, C->row_stride,
                       C->col_stride, A->row_stride, A->col_stride,
                       B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  assert(C != NULL && A != NULL && B != NULL);
  assert(A->rows == C->rows && A->cols == C->cols);
  assert(B->rows == C->rows && B->cols == C->cols);
  assert(A->batch == C->batch || A->batch == 1u);
  assert(B->batch == C->batch || B->batch == 1u);
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      addMat2(&cs, &as, &bs);
    }
    return;
  }
  Add3Context ctx = {C, A, B, C->rows, C->cols};
  mat2ParallelRowsChunked((uint32_t)total_rows, 16, total_rows * C->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3FlatRows, &ctx);
}

// ================================ A += B ====================================

typedef struct {
  Mat3 *A;
  const Mat3 *B;
  uint32_t M;
  uint32_t N;
} Add3InPlaceContext;

static void add3InPlaceFlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Add3InPlaceContext *ctx = (const Add3InPlaceContext *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;
  const int contig = (A->col_stride == 1 && B->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *a_base = A->data + (size_t)b * A->batch_stride;
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);

    if (contig) {
      mat2EwAddInPlaceContiguous(a_base, b_base, N, i0, i1, A->row_stride,
                                 B->row_stride);
    } else {
      mat2EwAddInPlaceStrided(a_base, b_base, N, i0, i1, A->row_stride,
                              A->col_stride, B->row_stride, B->col_stride);
    }
    r += (i1 - i0);
  }
}

void addMat3InPlace(Mat3 *A, const Mat3 *B) {
  assert(A != NULL && B != NULL);
  assert(A->rows == B->rows && A->cols == B->cols);
  assert(B->batch == A->batch || B->batch == 1u);
  if (A->batch == 0 || A->rows == 0 || A->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)A->batch * A->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < A->batch; ++b) {
      Mat2 as = sliceMat3(A, b);
      Mat2 bs = sliceMat3(B, B->batch == 1 ? 0 : b);
      addMat2InPlace(&as, &bs);
    }
    return;
  }
  Add3InPlaceContext ctx = {A, B, A->rows, A->cols};
  mat2ParallelRowsChunked((uint32_t)total_rows, 16, total_rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, add3InPlaceFlatRows,
                          &ctx);
}

// ============================= Y += alpha * X ===============================

typedef struct {
  Mat3 *Y;
  const Mat3 *X;
  float alpha;
  uint32_t M;
  uint32_t N;
} Axpy3Context;

static void axpy3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Axpy3Context *ctx = (const Axpy3Context *)context;
  const Mat3 *Y = ctx->Y;
  const Mat3 *X = ctx->X;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;
  const int contig = (Y->col_stride == 1 && X->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *y_base = Y->data + (size_t)b * Y->batch_stride;
    const float *x_base =
        X->data + (X->batch == 1 ? 0 : (size_t)b * X->batch_stride);

    if (contig) {
      mat2EwAxpyContiguous(y_base, x_base, ctx->alpha, N, i0, i1, Y->row_stride,
                           X->row_stride);
    } else {
      mat2EwAxpyStrided(y_base, x_base, ctx->alpha, N, i0, i1, Y->row_stride,
                        Y->col_stride, X->row_stride, X->col_stride);
    }
    r += (i1 - i0);
  }
}

void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X) {
  assert(Y != NULL && X != NULL);
  assert(Y->rows == X->rows && Y->cols == X->cols);
  assert(X->batch == Y->batch || X->batch == 1u);
  if (Y->batch == 0 || Y->rows == 0 || Y->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)Y->batch * Y->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < Y->batch; ++b) {
      Mat2 ys = sliceMat3(Y, b);
      Mat2 xs = sliceMat3(X, X->batch == 1 ? 0 : b);
      axpyMat2(&ys, alpha, &xs);
    }
    return;
  }
  Axpy3Context ctx = {Y, X, alpha, Y->rows, Y->cols};
  mat2ParallelRowsChunked((uint32_t)total_rows, 16, total_rows * Y->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpy3FlatRows,
                          &ctx);
}
