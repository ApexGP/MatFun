#include "kernels/gemm_kernel.h"
#include <stddef.h>
#include <string.h>

void mat2GemmStoreTileGeneric(const float *tmp, uint32_t tmp_stride, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  if (accumulate) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] += src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] += src[j];
      }
    }
  } else if (has_d) {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      const float *d_row = d + (size_t)i * d_row_stride;
      if (c_col_stride == 1 && d_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j] + beta * d_row[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] =
              src[j] + beta * d_row[(size_t)j * d_col_stride];
      }
    }
  } else {
    for (uint32_t i = 0; i < mr; ++i) {
      const float *src = tmp + (size_t)i * tmp_stride;
      float *c_row = c + (size_t)i * c_row_stride;
      if (c_col_stride == 1) {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[j] = src[j];
      } else {
        for (uint32_t j = 0; j < nr; ++j)
          c_row[(size_t)j * c_col_stride] = src[j];
      }
    }
  }
}

void mat2GemmPackAGeneric(const float *a, uint32_t mr, uint32_t kc,
                          uint32_t a_row_stride, uint32_t a_col_stride,
                          float alpha, uint32_t MR, float *restrict dst) {
  if (alpha == 1.0f) {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  } else {
    for (uint32_t k = 0; k < kc; ++k) {
      const float *ak = a + (size_t)k * a_col_stride;
      for (uint32_t r = 0; r < mr; ++r)
        dst[r] = alpha * ak[(size_t)r * a_row_stride];
      for (uint32_t r = mr; r < MR; ++r)
        dst[r] = 0.0f;
      dst += MR;
    }
  }
}

void mat2GemmPackBGeneric(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst) {
  if (b_col_stride == 1 && nr == NR) {
    for (uint32_t k = 0; k < kc; ++k) {
      memcpy(dst, b + (size_t)k * b_row_stride, (size_t)NR * sizeof(float));
      dst += NR;
    }
    return;
  }
  for (uint32_t k = 0; k < kc; ++k) {
    const float *row = b + (size_t)k * b_row_stride;
    for (uint32_t j = 0; j < nr; ++j)
      dst[j] = row[(size_t)j * b_col_stride];
    for (uint32_t j = nr; j < NR; ++j)
      dst[j] = 0.0f;
    dst += NR;
  }
}

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
void mat2GemmUkernelScalar4x8(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate) {
  MAT2_ALIGN(32) float acc[4 * 8] = {0};

  for (uint32_t k = 0; k < kc; ++k) {
    float a0 = pa[0], a1 = pa[1], a2 = pa[2], a3 = pa[3];
    for (uint32_t j = 0; j < 8; ++j) {
      float bj = pb[j];
      acc[0 * 8 + j] += a0 * bj;
      acc[1 * 8 + j] += a1 * bj;
      acc[2 * 8 + j] += a2 * bj;
      acc[3 * 8 + j] += a3 * bj;
    }
    pa += 4;
    pb += 8;
  }

  mat2GemmStoreTileGeneric(acc, 8, c, c_row_stride, c_col_stride, d,
                           d_row_stride, d_col_stride, mr, nr, beta, has_d,
                           accumulate);
}
#endif

Mat2GemmArch mat2GemmSelectArch(void) {
#if MAT2_HAVE_NEON
  Mat2GemmArch arch = {8u, 12u, mat2GemmPackANeon8, mat2GemmPackBNeon12,
                       mat2GemmUkernelNeon8x12};
  return arch;
#elif MAT2_HAVE_AVX2_STATIC
  Mat2GemmArch arch = {6u, 16u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelAvx2_6x16};
  return arch;
#elif MAT2_HAVE_AVX2_RUNTIME
  if (mat2_cpu_has_avx2_fma()) {
    Mat2GemmArch arch = {6u, 16u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                         mat2GemmUkernelAvx2_6x16};
    return arch;
  }
  Mat2GemmArch arch = {4u, 8u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8};
  return arch;
#else
  Mat2GemmArch arch = {4u, 8u, mat2GemmPackAGeneric, mat2GemmPackBGeneric,
                       mat2GemmUkernelScalar4x8};
  return arch;
#endif
}
