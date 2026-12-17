#include "kernels/ew_kernel.h"

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#include <stddef.h>

#if MAT2_HAVE_AVX2_RUNTIME
#if defined(__GNUC__) || defined(__clang__)
#define MAT2_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MAT2_AVX2_ATTR
#endif
#define MAT2_EW_ADD_NAME mat2EwAddAvx2
#define MAT2_EW_ADD_IP_NAME mat2EwAddInPlaceAvx2
#define MAT2_EW_AXPY_NAME mat2EwAxpyAvx2
#define MAT2_EW_SCALE_NAME mat2EwScaleAvx2
#define MAT2_EW_SCALE_IP_NAME mat2EwScaleInPlaceAvx2
#else
#define MAT2_AVX2_ATTR
#define MAT2_EW_ADD_NAME mat2EwAddContiguous
#define MAT2_EW_ADD_IP_NAME mat2EwAddInPlaceContiguous
#define MAT2_EW_AXPY_NAME mat2EwAxpyContiguous
#define MAT2_EW_SCALE_NAME mat2EwScaleContiguous
#define MAT2_EW_SCALE_IP_NAME mat2EwScaleInPlaceContiguous
#endif

#if MAT2_HAVE_AVX2_RUNTIME && defined(_MSC_VER) && !defined(__clang__)
#define MAT2_AVX2_EXIT() _mm256_zeroupper()
#else
#define MAT2_AVX2_EXIT() ((void)0)
#endif

MAT2_AVX2_ATTR
void MAT2_EW_ADD_NAME(float *restrict c, const float *restrict a,
                      const float *restrict b, uint32_t N, uint32_t m0,
                      uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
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
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void MAT2_EW_ADD_IP_NAME(float *restrict a, const float *restrict b, uint32_t N,
                         uint32_t m0, uint32_t m1, uint32_t a_row_stride,
                         uint32_t b_row_stride) {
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
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void MAT2_EW_AXPY_NAME(float *restrict y, const float *restrict x, float alpha,
                       uint32_t N, uint32_t m0, uint32_t m1,
                       uint32_t y_row_stride, uint32_t x_row_stride) {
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
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void MAT2_EW_SCALE_NAME(float *restrict c, const float *restrict d, float beta,
                        uint32_t N, uint32_t m0, uint32_t m1,
                        uint32_t c_row_stride, uint32_t d_row_stride) {
  __m256 vb = _mm256_set1_ps(beta);
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    uint32_t j = 0;
    for (; j + 32 <= N; j += 32) {
      _mm256_storeu_ps(cr + j + 0,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 0), vb));
      _mm256_storeu_ps(cr + j + 8,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 8), vb));
      _mm256_storeu_ps(cr + j + 16,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 16), vb));
      _mm256_storeu_ps(cr + j + 24,
                       _mm256_mul_ps(_mm256_loadu_ps(dr + j + 24), vb));
    }
    for (; j + 8 <= N; j += 8)
      _mm256_storeu_ps(cr + j, _mm256_mul_ps(_mm256_loadu_ps(dr + j), vb));
    for (; j < N; ++j)
      cr[j] = beta * dr[j];
  }
  MAT2_AVX2_EXIT();
}

MAT2_AVX2_ATTR
void MAT2_EW_SCALE_IP_NAME(float *c, float beta, uint32_t N, uint32_t m0,
                           uint32_t m1, uint32_t c_row_stride) {
  __m256 vb = _mm256_set1_ps(beta);
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    uint32_t j = 0;
    for (; j + 32 <= N; j += 32) {
      _mm256_storeu_ps(cr + j + 0,
                       _mm256_mul_ps(_mm256_loadu_ps(cr + j + 0), vb));
      _mm256_storeu_ps(cr + j + 8,
                       _mm256_mul_ps(_mm256_loadu_ps(cr + j + 8), vb));
      _mm256_storeu_ps(cr + j + 16,
                       _mm256_mul_ps(_mm256_loadu_ps(cr + j + 16), vb));
      _mm256_storeu_ps(cr + j + 24,
                       _mm256_mul_ps(_mm256_loadu_ps(cr + j + 24), vb));
    }
    for (; j + 8 <= N; j += 8)
      _mm256_storeu_ps(cr + j, _mm256_mul_ps(_mm256_loadu_ps(cr + j), vb));
    for (; j < N; ++j)
      cr[j] *= beta;
  }
  MAT2_AVX2_EXIT();
}

#else
typedef int mat2_ew_avx2_unused_tu;
#endif
