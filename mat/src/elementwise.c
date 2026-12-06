#include "elementwise.h"
#include "internal.h"
#include "parallel.h"
#include <stddef.h>

// Elementwise ops are bandwidth-bound: the only kernel-level levers are SIMD,
// threading, and the row/kernel layout. With the reusable thread pool the
// per-call cost is just a wakeup, so the crossover measured on a 16-vCPU WSL2
// host is around 1.3-1.6M elements: 1024^2/1152^2 run inline, 1280^2 and up
// benefit from threads.
#ifndef MAT2_ELEMENTWISE_THREAD_MIN_WORK
#define MAT2_ELEMENTWISE_THREAD_MIN_WORK (3u << 19)
#endif

// =============================== C = A + B ==================================

MAT2_SIMD
static void addRowsContiguous(float *restrict c, const float *restrict a,
                              const float *restrict b, uint32_t N, uint32_t m0,
                              uint32_t m1, uint32_t c_row_stride,
                              uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] = a_row[j] + b_row[j];
  }
}

static void addRowsStrided(float *c, const float *a, const float *b, uint32_t N,
                           uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                           uint32_t c_col_stride, uint32_t a_row_stride,
                           uint32_t a_col_stride, uint32_t b_row_stride,
                           uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    const float *a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] =
          a_row[(size_t)j * a_col_stride] + b_row[(size_t)j * b_col_stride];
  }
}

typedef struct {
  Mat2 *C;
  const Mat2 *A;
  const Mat2 *B;
  uint32_t N;
} AddContext;

static void addRows(void *context, uint32_t m0, uint32_t m1) {
  const AddContext *ctx = context;
  if (ctx->C->col_stride == 1 && ctx->A->col_stride == 1 &&
      ctx->B->col_stride == 1) {
    addRowsContiguous(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                      ctx->C->row_stride, ctx->A->row_stride,
                      ctx->B->row_stride);
  } else {
    addRowsStrided(ctx->C->data, ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                   ctx->C->row_stride, ctx->C->col_stride, ctx->A->row_stride,
                   ctx->A->col_stride, ctx->B->row_stride, ctx->B->col_stride);
  }
}

void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  if (C->rows == 0 || C->cols == 0)
    return;
  AddContext ctx = {C, A, B, C->cols};
  mat2ParallelRows(C->rows, (uint64_t)C->rows * C->cols,
                   MAT2_ELEMENTWISE_THREAD_MIN_WORK, addRows, &ctx);
}

// ================================ A += B ====================================

MAT2_SIMD
static void addInPlaceRowsContiguous(float *restrict a, const float *restrict b,
                                     uint32_t N, uint32_t m0, uint32_t m1,
                                     uint32_t a_row_stride,
                                     uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      a_row[j] += b_row[j];
  }
}

static void addInPlaceRowsStrided(float *a, const float *b, uint32_t N,
                                  uint32_t m0, uint32_t m1,
                                  uint32_t a_row_stride, uint32_t a_col_stride,
                                  uint32_t b_row_stride,
                                  uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      a_row[(size_t)j * a_col_stride] += b_row[(size_t)j * b_col_stride];
  }
}

typedef struct {
  Mat2 *A;
  const Mat2 *B;
  uint32_t N;
} AddInPlaceContext;

static void addInPlaceRows(void *context, uint32_t m0, uint32_t m1) {
  const AddInPlaceContext *ctx = context;
  if (ctx->A->col_stride == 1 && ctx->B->col_stride == 1) {
    addInPlaceRowsContiguous(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                             ctx->A->row_stride, ctx->B->row_stride);
  } else {
    addInPlaceRowsStrided(ctx->A->data, ctx->B->data, ctx->N, m0, m1,
                          ctx->A->row_stride, ctx->A->col_stride,
                          ctx->B->row_stride, ctx->B->col_stride);
  }
}

void addMat2InPlace(Mat2 *A, const Mat2 *B) {
  if (A->rows == 0 || A->cols == 0)
    return;
  AddInPlaceContext ctx = {A, B, A->cols};
  mat2ParallelRows(A->rows, (uint64_t)A->rows * A->cols,
                   MAT2_ELEMENTWISE_THREAD_MIN_WORK, addInPlaceRows, &ctx);
}

// ============================= Y += alpha * X ===============================

MAT2_SIMD
static void axpyRowsContiguous(float *restrict y, const float *restrict x,
                               float alpha, uint32_t N, uint32_t m0,
                               uint32_t m1, uint32_t y_row_stride,
                               uint32_t x_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict y_row = y + (size_t)i * y_row_stride;
    const float *x_row = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      y_row[j] += alpha * x_row[j];
  }
}

static void axpyRowsStrided(float *y, const float *x, float alpha, uint32_t N,
                            uint32_t m0, uint32_t m1, uint32_t y_row_stride,
                            uint32_t y_col_stride, uint32_t x_row_stride,
                            uint32_t x_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *y_row = y + (size_t)i * y_row_stride;
    const float *x_row = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      y_row[(size_t)j * y_col_stride] +=
          alpha * x_row[(size_t)j * x_col_stride];
  }
}

typedef struct {
  Mat2 *Y;
  const Mat2 *X;
  float alpha;
  uint32_t N;
} AxpyContext;

static void axpyRows(void *context, uint32_t m0, uint32_t m1) {
  const AxpyContext *ctx = context;
  if (ctx->Y->col_stride == 1 && ctx->X->col_stride == 1) {
    axpyRowsContiguous(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                       ctx->Y->row_stride, ctx->X->row_stride);
  } else {
    axpyRowsStrided(ctx->Y->data, ctx->X->data, ctx->alpha, ctx->N, m0, m1,
                    ctx->Y->row_stride, ctx->Y->col_stride, ctx->X->row_stride,
                    ctx->X->col_stride);
  }
}

void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X) {
  if (Y->rows == 0 || Y->cols == 0)
    return;
  AxpyContext ctx = {Y, X, alpha, Y->cols};
  mat2ParallelRows(Y->rows, (uint64_t)Y->rows * Y->cols,
                   MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpyRows, &ctx);
}
