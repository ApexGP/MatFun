#include "kernels/gemm_kernel.h"

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
#include <immintrin.h>
#include <stddef.h>

#if MAT2_HAVE_AVX2_RUNTIME && (defined(__GNUC__) || defined(__clang__))
#define MAT2_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MAT2_AVX2_ATTR
#endif

// 12 __m256 accumulators + 2 B vectors + 1 broadcast A = 15/16 YMM registers.
#define AVX2_6X16_K_STEP(ap, bp)                                               \
  do {                                                                         \
    __m256 b0 = _mm256_loadu_ps((bp) + 0);                                     \
    __m256 b1 = _mm256_loadu_ps((bp) + 8);                                     \
    __m256 a;                                                                  \
    a = _mm256_broadcast_ss((ap) + 0);                                         \
    c00 = _mm256_fmadd_ps(a, b0, c00);                                         \
    c01 = _mm256_fmadd_ps(a, b1, c01);                                         \
    a = _mm256_broadcast_ss((ap) + 1);                                         \
    c10 = _mm256_fmadd_ps(a, b0, c10);                                         \
    c11 = _mm256_fmadd_ps(a, b1, c11);                                         \
    a = _mm256_broadcast_ss((ap) + 2);                                         \
    c20 = _mm256_fmadd_ps(a, b0, c20);                                         \
    c21 = _mm256_fmadd_ps(a, b1, c21);                                         \
    a = _mm256_broadcast_ss((ap) + 3);                                         \
    c30 = _mm256_fmadd_ps(a, b0, c30);                                         \
    c31 = _mm256_fmadd_ps(a, b1, c31);                                         \
    a = _mm256_broadcast_ss((ap) + 4);                                         \
    c40 = _mm256_fmadd_ps(a, b0, c40);                                         \
    c41 = _mm256_fmadd_ps(a, b1, c41);                                         \
    a = _mm256_broadcast_ss((ap) + 5);                                         \
    c50 = _mm256_fmadd_ps(a, b0, c50);                                         \
    c51 = _mm256_fmadd_ps(a, b1, c51);                                         \
  } while (0)

#define AVX2_STORE_ROW_OVERWRITE(row_ptr, v0, v1)                              \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0, (v0));                                     \
    _mm256_storeu_ps((row_ptr) + 8, (v1));                                     \
  } while (0)

#define AVX2_STORE_ROW_ACCUM(row_ptr, v0, v1)                                  \
  do {                                                                         \
    _mm256_storeu_ps((row_ptr) + 0,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 0), (v0)));     \
    _mm256_storeu_ps((row_ptr) + 8,                                            \
                     _mm256_add_ps(_mm256_loadu_ps((row_ptr) + 8), (v1)));     \
  } while (0)

#define AVX2_STORE_ROW_FUSED_D(c_ptr, d_ptr, v0, v1, vbeta)                    \
  do {                                                                         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 0,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 0), (vbeta), (v0)));         \
    _mm256_storeu_ps(                                                          \
        (c_ptr) + 8,                                                           \
        _mm256_fmadd_ps(_mm256_loadu_ps((d_ptr) + 8), (vbeta), (v1)));         \
  } while (0)

MAT2_AVX2_ATTR
static void gemmUkernelAvx2_6x16Full(uint32_t kc, const float *restrict pa,
                                     const float *restrict pb, float *c,
                                     uint32_t c_row_stride, const float *d,
                                     uint32_t d_row_stride, float beta,
                                     int has_d, int accumulate) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
  __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

  uint32_t k = 0;
  for (; k + 4 <= kc; k += 4) {
    AVX2_6X16_K_STEP(pa + 0, pb + 0);
    AVX2_6X16_K_STEP(pa + 6, pb + 16);
    AVX2_6X16_K_STEP(pa + 12, pb + 32);
    AVX2_6X16_K_STEP(pa + 18, pb + 48);
    pa += 24;
    pb += 64;
  }
  for (; k < kc; ++k) {
    AVX2_6X16_K_STEP(pa, pb);
    pa += 6;
    pb += 16;
  }

  if (accumulate) {
    AVX2_STORE_ROW_ACCUM(c + (size_t)0 * c_row_stride, c00, c01);
    AVX2_STORE_ROW_ACCUM(c + (size_t)1 * c_row_stride, c10, c11);
    AVX2_STORE_ROW_ACCUM(c + (size_t)2 * c_row_stride, c20, c21);
    AVX2_STORE_ROW_ACCUM(c + (size_t)3 * c_row_stride, c30, c31);
    AVX2_STORE_ROW_ACCUM(c + (size_t)4 * c_row_stride, c40, c41);
    AVX2_STORE_ROW_ACCUM(c + (size_t)5 * c_row_stride, c50, c51);
  } else if (has_d) {
    __m256 vbeta = _mm256_set1_ps(beta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)0 * c_row_stride,
                           d + (size_t)0 * d_row_stride, c00, c01, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)1 * c_row_stride,
                           d + (size_t)1 * d_row_stride, c10, c11, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)2 * c_row_stride,
                           d + (size_t)2 * d_row_stride, c20, c21, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)3 * c_row_stride,
                           d + (size_t)3 * d_row_stride, c30, c31, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)4 * c_row_stride,
                           d + (size_t)4 * d_row_stride, c40, c41, vbeta);
    AVX2_STORE_ROW_FUSED_D(c + (size_t)5 * c_row_stride,
                           d + (size_t)5 * d_row_stride, c50, c51, vbeta);
  } else {
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)0 * c_row_stride, c00, c01);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)1 * c_row_stride, c10, c11);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)2 * c_row_stride, c20, c21);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)3 * c_row_stride, c30, c31);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)4 * c_row_stride, c40, c41);
    AVX2_STORE_ROW_OVERWRITE(c + (size_t)5 * c_row_stride, c50, c51);
  }
}

static MAT2_NOINLINE MAT2_AVX2_ATTR void gemmUkernelAvx2_6x16Edge(
    uint32_t kc, const float *restrict pa, const float *restrict pb, float *c,
    uint32_t c_row_stride, uint32_t c_col_stride, const float *d,
    uint32_t d_row_stride, uint32_t d_col_stride, uint32_t mr, uint32_t nr,
    float beta, int has_d, int accumulate) {
  MAT2_ALIGN(32) float tmp[6 * 16];
  gemmUkernelAvx2_6x16Full(kc, pa, pb, tmp, 16, NULL, 0, 0.0f, 0, 0);
  mat2GemmStoreTileGeneric(tmp, 16, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}

MAT2_AVX2_ATTR
void mat2GemmUkernelAvx2_6x16(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  if (mr == 6 && nr == 16 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    gemmUkernelAvx2_6x16Full(kc, pa, pb, c, c_row_stride, d, d_row_stride, beta,
                             has_d, accumulate);
  } else {
    gemmUkernelAvx2_6x16Edge(kc, pa, pb, c, c_row_stride, c_col_stride, d,
                             d_row_stride, d_col_stride, mr, nr, beta, has_d,
                             accumulate);
  }
#if MAT2_HAVE_AVX2_RUNTIME && defined(_MSC_VER) && !defined(__clang__)
  _mm256_zeroupper();
#endif
}

#else
typedef int mat2_gemm_avx2_unused_tu;
#endif
