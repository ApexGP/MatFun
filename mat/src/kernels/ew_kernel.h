#ifndef MAT2_KERNELS_EW_KERNEL_H
#define MAT2_KERNELS_EW_KERNEL_H

#include "internal.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Elementwise ops are memory-bandwidth bound. With the spin-assisted shared
// thread pool (sub-microsecond wakeup), threading becomes profitable starting
// around 512K elements (~6 MB total traffic).
#ifndef MAT2_ELEMENTWISE_THREAD_MIN_WORK
#define MAT2_ELEMENTWISE_THREAD_MIN_WORK (1u << 19)
#endif

// Contiguous 1D SIMD row kernels shared across Mat2, Mat3, and MatN.
void mat2EwAddContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride);

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride);

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride);

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride);

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride);

#if MAT2_HAVE_AVX2_RUNTIME
void mat2EwAddAvx2(float *restrict c, const float *restrict a,
                   const float *restrict b, uint32_t N, uint32_t m0,
                   uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
                   uint32_t b_row_stride);
void mat2EwAddInPlaceAvx2(float *restrict a, const float *restrict b,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t a_row_stride, uint32_t b_row_stride);
void mat2EwAxpyAvx2(float *restrict y, const float *restrict x, float alpha,
                    uint32_t N, uint32_t m0, uint32_t m1, uint32_t y_row_stride,
                    uint32_t x_row_stride);
void mat2EwScaleAvx2(float *restrict c, const float *restrict d, float beta,
                     uint32_t N, uint32_t m0, uint32_t m1,
                     uint32_t c_row_stride, uint32_t d_row_stride);
void mat2EwScaleInPlaceAvx2(float *c, float beta, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_row_stride);
#endif

// Generic strided / clear row helpers shared across Mat2, Mat3, and MatN.
static inline void
mat2EwAddStrided(float *c, const float *a, const float *b, uint32_t N,
                 uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                 uint32_t c_col_stride, uint32_t a_row_stride,
                 uint32_t a_col_stride, uint32_t b_row_stride,
                 uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] =
          ar[(size_t)j * a_col_stride] + br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwAddInPlaceStrided(float *a, const float *b, uint32_t N,
                                           uint32_t m0, uint32_t m1,
                                           uint32_t a_row_stride,
                                           uint32_t a_col_stride,
                                           uint32_t b_row_stride,
                                           uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[(size_t)j * a_col_stride] += br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwAxpyStrided(float *y, const float *x, float alpha,
                                     uint32_t N, uint32_t m0, uint32_t m1,
                                     uint32_t y_row_stride,
                                     uint32_t y_col_stride,
                                     uint32_t x_row_stride,
                                     uint32_t x_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      yr[(size_t)j * y_col_stride] += alpha * xr[(size_t)j * x_col_stride];
  }
}

static inline void mat2EwScaleStrided(float *c, const float *d, float beta,
                                      uint32_t N, uint32_t m0, uint32_t m1,
                                      uint32_t c_row_stride,
                                      uint32_t c_col_stride,
                                      uint32_t d_row_stride,
                                      uint32_t d_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] = beta * dr[(size_t)j * d_col_stride];
  }
}

static inline void mat2EwScaleInPlaceStrided(float *c, float beta, uint32_t N,
                                             uint32_t m0, uint32_t m1,
                                             uint32_t c_row_stride,
                                             uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] *= beta;
  }
}

static inline void mat2EwClearContiguous(float *c, uint32_t N, uint32_t m0,
                                         uint32_t m1, uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i)
    memset(c + (size_t)i * c_row_stride, 0, (size_t)N * sizeof(*c));
}

static inline void mat2EwClearStrided(float *c, uint32_t N, uint32_t m0,
                                      uint32_t m1, uint32_t c_row_stride,
                                      uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] = 0.0f;
  }
}

#endif // MAT2_KERNELS_EW_KERNEL_H
