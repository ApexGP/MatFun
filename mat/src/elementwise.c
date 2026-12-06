#include "elementwise.h"
#include "internal.h"
#include "parallel.h"
#include <stddef.h>

#if MAT2_HAVE_NEON
#include <arm_neon.h>
#elif MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#endif

// Elementwise ops are memory-bandwidth bound. With the spin-assisted shared
// thread pool (sub-microsecond wakeup), threading becomes profitable starting
// around 512K elements (~6 MB total traffic).
#ifndef MAT2_ELEMENTWISE_THREAD_MIN_WORK
#define MAT2_ELEMENTWISE_THREAD_MIN_WORK (1u << 19)
#endif

// =============================== C = A + B ==================================

#if MAT2_HAVE_NEON
static void addRowsContiguous(float *restrict c, const float *restrict a,
                              const float *restrict b, uint32_t N, uint32_t m0,
                              uint32_t m1, uint32_t c_row_stride,
                              uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    uint32_t j = 0;
    for (; j + 16 <= N; j += 16) {
      vst1q_f32(cr + j + 0,
                vaddq_f32(vld1q_f32(ar + j + 0), vld1q_f32(br + j + 0)));
      vst1q_f32(cr + j + 4,
                vaddq_f32(vld1q_f32(ar + j + 4), vld1q_f32(br + j + 4)));
      vst1q_f32(cr + j + 8,
                vaddq_f32(vld1q_f32(ar + j + 8), vld1q_f32(br + j + 8)));
      vst1q_f32(cr + j + 12,
                vaddq_f32(vld1q_f32(ar + j + 12), vld1q_f32(br + j + 12)));
    }
    for (; j + 4 <= N; j += 4)
      vst1q_f32(cr + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
    for (; j < N; ++j)
      cr[j] = ar[j] + br[j];
  }
}
#else
#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#if MAT2_HAVE_AVX2_RUNTIME
__attribute__((target("avx2,fma")))
#endif
static void addRowsContiguousAvx2(float *restrict c, const float *restrict a,
                                  const float *restrict b, uint32_t N,
                                  uint32_t m0, uint32_t m1,
                                  uint32_t c_row_stride, uint32_t a_row_stride,
                                  uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    uint32_t j = 0;
    for (; j + 32 <= N; j += 32) {
      _mm256_storeu_ps(cr + j + 0, _mm256_add_ps(_mm256_loadu_ps(ar + j + 0),
                                                 _mm256_loadu_ps(br + j + 0)));
      _mm256_storeu_ps(cr + j + 8, _mm256_add_ps(_mm256_loadu_ps(ar + j + 8),
                                                 _mm256_loadu_ps(br + j + 8)));
      _mm256_storeu_ps(cr + j + 16,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 16),
                                     _mm256_loadu_ps(br + j + 16)));
      _mm256_storeu_ps(cr + j + 24,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 24),
                                     _mm256_loadu_ps(br + j + 24)));
    }
    for (; j + 8 <= N; j += 8) {
      _mm256_storeu_ps(cr + j, _mm256_add_ps(_mm256_loadu_ps(ar + j),
                                             _mm256_loadu_ps(br + j)));
    }
    for (; j < N; ++j)
      cr[j] = ar[j] + br[j];
  }
}
#endif

#if !MAT2_HAVE_AVX2_STATIC
MAT2_SIMD
static void addRowsContiguousScalar(float *restrict c, const float *restrict a,
                                    const float *restrict b, uint32_t N,
                                    uint32_t m0, uint32_t m1,
                                    uint32_t c_row_stride,
                                    uint32_t a_row_stride,
                                    uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] = a_row[j] + b_row[j];
  }
}
#endif

static void addRowsContiguous(float *restrict c, const float *restrict a,
                              const float *restrict b, uint32_t N, uint32_t m0,
                              uint32_t m1, uint32_t c_row_stride,
                              uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_STATIC
  addRowsContiguousAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride,
                        b_row_stride);
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    addRowsContiguousAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride,
                          b_row_stride);
    return;
  }
  addRowsContiguousScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride,
                          b_row_stride);
#else
  addRowsContiguousScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride,
                          b_row_stride);
#endif
}
#endif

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
  const AddContext *ctx = (const AddContext *)context;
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
  mat2ParallelRowsChunked(C->rows, 16, (uint64_t)C->rows * C->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addRows, &ctx);
}

// ================================ A += B ====================================

#if MAT2_HAVE_NEON
static void addInPlaceRowsContiguous(float *restrict a, const float *restrict b,
                                     uint32_t N, uint32_t m0, uint32_t m1,
                                     uint32_t a_row_stride,
                                     uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    uint32_t j = 0;
    for (; j + 16 <= N; j += 16) {
      vst1q_f32(ar + j + 0,
                vaddq_f32(vld1q_f32(ar + j + 0), vld1q_f32(br + j + 0)));
      vst1q_f32(ar + j + 4,
                vaddq_f32(vld1q_f32(ar + j + 4), vld1q_f32(br + j + 4)));
      vst1q_f32(ar + j + 8,
                vaddq_f32(vld1q_f32(ar + j + 8), vld1q_f32(br + j + 8)));
      vst1q_f32(ar + j + 12,
                vaddq_f32(vld1q_f32(ar + j + 12), vld1q_f32(br + j + 12)));
    }
    for (; j + 4 <= N; j += 4)
      vst1q_f32(ar + j, vaddq_f32(vld1q_f32(ar + j), vld1q_f32(br + j)));
    for (; j < N; ++j)
      ar[j] += br[j];
  }
}
#else
#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#if MAT2_HAVE_AVX2_RUNTIME
__attribute__((target("avx2,fma")))
#endif
static void
addInPlaceRowsContiguousAvx2(float *restrict a, const float *restrict b,
                             uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    uint32_t j = 0;
    for (; j + 32 <= N; j += 32) {
      _mm256_storeu_ps(ar + j + 0, _mm256_add_ps(_mm256_loadu_ps(ar + j + 0),
                                                 _mm256_loadu_ps(br + j + 0)));
      _mm256_storeu_ps(ar + j + 8, _mm256_add_ps(_mm256_loadu_ps(ar + j + 8),
                                                 _mm256_loadu_ps(br + j + 8)));
      _mm256_storeu_ps(ar + j + 16,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 16),
                                     _mm256_loadu_ps(br + j + 16)));
      _mm256_storeu_ps(ar + j + 24,
                       _mm256_add_ps(_mm256_loadu_ps(ar + j + 24),
                                     _mm256_loadu_ps(br + j + 24)));
    }
    for (; j + 8 <= N; j += 8) {
      _mm256_storeu_ps(ar + j, _mm256_add_ps(_mm256_loadu_ps(ar + j),
                                             _mm256_loadu_ps(br + j)));
    }
    for (; j < N; ++j)
      ar[j] += br[j];
  }
}
#endif

#if !MAT2_HAVE_AVX2_STATIC
MAT2_SIMD
static void addInPlaceRowsContiguousScalar(float *restrict a,
                                           const float *restrict b, uint32_t N,
                                           uint32_t m0, uint32_t m1,
                                           uint32_t a_row_stride,
                                           uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict a_row = a + (size_t)i * a_row_stride;
    const float *b_row = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      a_row[j] += b_row[j];
  }
}
#endif

static void addInPlaceRowsContiguous(float *restrict a, const float *restrict b,
                                     uint32_t N, uint32_t m0, uint32_t m1,
                                     uint32_t a_row_stride,
                                     uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_STATIC
  addInPlaceRowsContiguousAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    addInPlaceRowsContiguousAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
    return;
  }
  addInPlaceRowsContiguousScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
#else
  addInPlaceRowsContiguousScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
#endif
}
#endif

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
  const AddInPlaceContext *ctx = (const AddInPlaceContext *)context;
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
  mat2ParallelRowsChunked(A->rows, 16, (uint64_t)A->rows * A->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, addInPlaceRows,
                          &ctx);
}

// ============================= Y += alpha * X ===============================

#if MAT2_HAVE_NEON
static void axpyRowsContiguous(float *restrict y, const float *restrict x,
                               float alpha, uint32_t N, uint32_t m0,
                               uint32_t m1, uint32_t y_row_stride,
                               uint32_t x_row_stride) {
  float32x4_t va = vdupq_n_f32(alpha);
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    uint32_t j = 0;
    for (; j + 16 <= N; j += 16) {
      vst1q_f32(yr + j + 0,
                vfmaq_f32(vld1q_f32(yr + j + 0), vld1q_f32(xr + j + 0), va));
      vst1q_f32(yr + j + 4,
                vfmaq_f32(vld1q_f32(yr + j + 4), vld1q_f32(xr + j + 4), va));
      vst1q_f32(yr + j + 8,
                vfmaq_f32(vld1q_f32(yr + j + 8), vld1q_f32(xr + j + 8), va));
      vst1q_f32(yr + j + 12,
                vfmaq_f32(vld1q_f32(yr + j + 12), vld1q_f32(xr + j + 12), va));
    }
    for (; j + 4 <= N; j += 4)
      vst1q_f32(yr + j, vfmaq_f32(vld1q_f32(yr + j), vld1q_f32(xr + j), va));
    for (; j < N; ++j)
      yr[j] += alpha * xr[j];
  }
}
#else
#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#if MAT2_HAVE_AVX2_RUNTIME
__attribute__((target("avx2,fma")))
#endif
static void axpyRowsContiguousAvx2(float *restrict y, const float *restrict x,
                                   float alpha, uint32_t N, uint32_t m0,
                                   uint32_t m1, uint32_t y_row_stride,
                                   uint32_t x_row_stride) {
  __m256 va = _mm256_set1_ps(alpha);
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    uint32_t j = 0;
    for (; j + 32 <= N; j += 32) {
      _mm256_storeu_ps(yr + j + 0,
                       _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 0),
                                       _mm256_loadu_ps(yr + j + 0)));
      _mm256_storeu_ps(yr + j + 8,
                       _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 8),
                                       _mm256_loadu_ps(yr + j + 8)));
      _mm256_storeu_ps(yr + j + 16,
                       _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 16),
                                       _mm256_loadu_ps(yr + j + 16)));
      _mm256_storeu_ps(yr + j + 24,
                       _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j + 24),
                                       _mm256_loadu_ps(yr + j + 24)));
    }
    for (; j + 8 <= N; j += 8) {
      _mm256_storeu_ps(yr + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(xr + j),
                                               _mm256_loadu_ps(yr + j)));
    }
    for (; j < N; ++j)
      yr[j] += alpha * xr[j];
  }
}
#endif

#if !MAT2_HAVE_AVX2_STATIC
MAT2_SIMD
static void axpyRowsContiguousScalar(float *restrict y, const float *restrict x,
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
#endif

static void axpyRowsContiguous(float *restrict y, const float *restrict x,
                               float alpha, uint32_t N, uint32_t m0,
                               uint32_t m1, uint32_t y_row_stride,
                               uint32_t x_row_stride) {
#if MAT2_HAVE_AVX2_STATIC
  axpyRowsContiguousAvx2(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    axpyRowsContiguousAvx2(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
    return;
  }
  axpyRowsContiguousScalar(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
#else
  axpyRowsContiguousScalar(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
#endif
}
#endif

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
  const AxpyContext *ctx = (const AxpyContext *)context;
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
  mat2ParallelRowsChunked(Y->rows, 16, (uint64_t)Y->rows * Y->cols,
                          MAT2_ELEMENTWISE_THREAD_MIN_WORK, axpyRows, &ctx);
}
