#include "kernels/ew_kernel.h"

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
#include <stddef.h>

MAT2_SIMD
static void ewAddScalar(float *restrict c, const float *restrict a,
                        const float *restrict b, uint32_t N, uint32_t m0,
                        uint32_t m1, uint32_t c_row_stride,
                        uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = ar[j] + br[j];
  }
}

MAT2_SIMD
static void ewAddInPlaceScalar(float *restrict a, const float *restrict b,
                               uint32_t N, uint32_t m0, uint32_t m1,
                               uint32_t a_row_stride, uint32_t b_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[j] += br[j];
  }
}

MAT2_SIMD
static void ewAxpyScalar(float *restrict y, const float *restrict x,
                         float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                         uint32_t y_row_stride, uint32_t x_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      yr[j] += alpha * xr[j];
  }
}

MAT2_SIMD
static void ewScaleScalar(float *restrict c, const float *restrict d,
                          float beta, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t c_row_stride, uint32_t d_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] = beta * dr[j];
  }
}

MAT2_SIMD
static void ewScaleInPlaceScalar(float *c, float beta, uint32_t N, uint32_t m0,
                                 uint32_t m1, uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[j] *= beta;
  }
}

void mat2EwAddContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddAvx2(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride);
    return;
  }
#endif
  ewAddScalar(c, a, b, N, m0, m1, c_row_stride, a_row_stride, b_row_stride);
}

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAddInPlaceAvx2(a, b, N, m0, m1, a_row_stride, b_row_stride);
    return;
  }
#endif
  ewAddInPlaceScalar(a, b, N, m0, m1, a_row_stride, b_row_stride);
}

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwAxpyAvx2(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
    return;
  }
#endif
  ewAxpyScalar(y, x, alpha, N, m0, m1, y_row_stride, x_row_stride);
}

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwScaleAvx2(c, d, beta, N, m0, m1, c_row_stride, d_row_stride);
    return;
  }
#endif
  ewScaleScalar(c, d, beta, N, m0, m1, c_row_stride, d_row_stride);
}

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride) {
#if MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    mat2EwScaleInPlaceAvx2(c, beta, N, m0, m1, c_row_stride);
    return;
  }
#endif
  ewScaleInPlaceScalar(c, beta, N, m0, m1, c_row_stride);
}

#else
typedef int mat2_ew_scalar_unused_tu;
#endif
