#include "kernels/ew_kernel.h"

#if MAT2_HAVE_NEON
#include <arm_neon.h>
#include <stddef.h>

void mat2EwAddContiguous(float *restrict c, const float *restrict a,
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

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride) {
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

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride) {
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

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride) {
  float32x4_t vb = vdupq_n_f32(beta);
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    uint32_t j = 0;
    for (; j + 16 <= N; j += 16) {
      vst1q_f32(cr + j + 0, vmulq_f32(vld1q_f32(dr + j + 0), vb));
      vst1q_f32(cr + j + 4, vmulq_f32(vld1q_f32(dr + j + 4), vb));
      vst1q_f32(cr + j + 8, vmulq_f32(vld1q_f32(dr + j + 8), vb));
      vst1q_f32(cr + j + 12, vmulq_f32(vld1q_f32(dr + j + 12), vb));
    }
    for (; j + 4 <= N; j += 4)
      vst1q_f32(cr + j, vmulq_f32(vld1q_f32(dr + j), vb));
    for (; j < N; ++j)
      cr[j] = beta * dr[j];
  }
}

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride) {
  float32x4_t vb = vdupq_n_f32(beta);
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    uint32_t j = 0;
    for (; j + 16 <= N; j += 16) {
      vst1q_f32(cr + j + 0, vmulq_f32(vld1q_f32(cr + j + 0), vb));
      vst1q_f32(cr + j + 4, vmulq_f32(vld1q_f32(cr + j + 4), vb));
      vst1q_f32(cr + j + 8, vmulq_f32(vld1q_f32(cr + j + 8), vb));
      vst1q_f32(cr + j + 12, vmulq_f32(vld1q_f32(cr + j + 12), vb));
    }
    for (; j + 4 <= N; j += 4)
      vst1q_f32(cr + j, vmulq_f32(vld1q_f32(cr + j), vb));
    for (; j < N; ++j)
      cr[j] *= beta;
  }
}

#else
typedef int mat2_ew_neon_unused_tu;
#endif
