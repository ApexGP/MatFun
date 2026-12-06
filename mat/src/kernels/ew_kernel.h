#ifndef MAT2_KERNELS_EW_KERNEL_H
#define MAT2_KERNELS_EW_KERNEL_H

#include "internal.h"
#include <stdint.h>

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

#endif // MAT2_KERNELS_EW_KERNEL_H
