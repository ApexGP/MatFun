#ifndef MAT2_KERNELS_GEMM_KERNEL_H
#define MAT2_KERNELS_GEMM_KERNEL_H

#include "internal.h"
#include <stdint.h>

// Maximum MR across all supported GEMM microkernels (8 on NEON, 6 on AVX2,
// 4 on scalar fallback). Used to size stack-local packA micro-panels.
#define MAT2_GEMM_MAX_MR 8u

typedef void (*Mat2PackAFn)(const float *a, uint32_t mr, uint32_t kc,
                            uint32_t a_row_stride, uint32_t a_col_stride,
                            float alpha, uint32_t MR, float *restrict dst);

typedef void (*Mat2PackBFn)(const float *b, uint32_t kc, uint32_t nr,
                            uint32_t b_row_stride, uint32_t b_col_stride,
                            uint32_t NR, float *restrict dst);

typedef void (*Mat2MicroKernelFn)(uint32_t kc, const float *restrict pa,
                                  const float *restrict pb, float *c,
                                  uint32_t c_row_stride, uint32_t c_col_stride,
                                  const float *d, uint32_t d_row_stride,
                                  uint32_t d_col_stride, uint32_t mr,
                                  uint32_t nr, float beta, int has_d,
                                  int accumulate);

typedef struct {
  uint32_t mr;
  uint32_t nr;
  Mat2PackAFn pack_a;
  Mat2PackBFn pack_b;
  Mat2MicroKernelFn ukernel;
} Mat2GemmArch;

// Select the best GEMM microkernel architecture for the current CPU.
Mat2GemmArch mat2GemmSelectArch(void);

// Generic edge / strided tile write-back shared across all microkernels.
void mat2GemmStoreTileGeneric(const float *tmp, uint32_t tmp_stride, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);

// Generic packing helpers (used by AVX2 and scalar backends).
void mat2GemmPackAGeneric(const float *a, uint32_t mr, uint32_t kc,
                          uint32_t a_row_stride, uint32_t a_col_stride,
                          float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBGeneric(const float *b, uint32_t kc, uint32_t nr,
                          uint32_t b_row_stride, uint32_t b_col_stride,
                          uint32_t NR, float *restrict dst);

#if MAT2_HAVE_NEON
void mat2GemmPackANeon8(const float *a, uint32_t mr, uint32_t kc,
                        uint32_t a_row_stride, uint32_t a_col_stride,
                        float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBNeon12(const float *b, uint32_t kc, uint32_t nr,
                         uint32_t b_row_stride, uint32_t b_col_stride,
                         uint32_t NR, float *restrict dst);
void mat2GemmUkernelNeon8x12Full(uint32_t kc, const float *restrict pa,
                                 const float *restrict pb, float *restrict c,
                                 uint32_t c_row_stride, const float *restrict d,
                                 uint32_t d_row_stride, float beta, int has_d,
                                 int accumulate);
void mat2GemmUkernelNeon8x12(uint32_t kc, const float *restrict pa,
                             const float *restrict pb, float *c,
                             uint32_t c_row_stride, uint32_t c_col_stride,
                             const float *d, uint32_t d_row_stride,
                             uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                             float beta, int has_d, int accumulate);
#endif

#if MAT2_HAVE_AVX2_STATIC || MAT2_HAVE_AVX2_RUNTIME
void mat2GemmUkernelAvx2_6x16(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);
#endif

#if !MAT2_HAVE_NEON && !MAT2_HAVE_AVX2_STATIC
void mat2GemmUkernelScalar4x8(uint32_t kc, const float *restrict pa,
                              const float *restrict pb, float *c,
                              uint32_t c_row_stride, uint32_t c_col_stride,
                              const float *d, uint32_t d_row_stride,
                              uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                              float beta, int has_d, int accumulate);
#endif

#endif // MAT2_KERNELS_GEMM_KERNEL_H
