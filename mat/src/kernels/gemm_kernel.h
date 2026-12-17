#ifndef MAT2_KERNELS_GEMM_KERNEL_H
#define MAT2_KERNELS_GEMM_KERNEL_H

#include "internal.h"
#include <stdint.h>

// Maximum MR across all supported GEMM microkernels (8 on NEON, 6 on AVX2,
// 4 on scalar fallback). Used to size stack-local packA micro-panels.
#define MAT2_GEMM_MAX_MR 8u

// Shared GEMM blocking & threading tuning parameters across Mat2 / Mat3 / MatN:
// - KC = 384 keeps stack-local packA (<= 8 * 384 * 4 = 12 KB) 100% L1D-resident
//   on both P-cores and smaller E-cores while cutting C write-back traffic and
//   thread-pool barriers by 33% vs KC = 256.
// - Adaptive NC expands up to MATMUL_PACKB_MAX_BYTES (4 MB) so matrices up to
//   N ~ 2700 fit in a single jc pass (packing A only once and slashing outer
//   barriers), while huge matrices stream with bounded 4 MB scratch memory.
#ifndef MATMUL_KC
#define MATMUL_KC 384u
#endif
#ifndef MATMUL_PACKB_MAX_BYTES
#define MATMUL_PACKB_MAX_BYTES (4u * 1024u * 1024u)
#endif
#ifndef MATMUL_THREAD_MIN_WORK
#define MATMUL_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_EPILOGUE_THREAD_MIN_WORK
#define MATMUL_EPILOGUE_THREAD_MIN_WORK (1u << 19)
#endif
#ifndef MATMUL_PACKB_THREAD_MIN_WORK
#define MATMUL_PACKB_THREAD_MIN_WORK (1u << 16)
#endif

// Small GEMMs fit packB on the stack and avoid heap allocation entirely.
#define MATMUL_STACK_PACKB_FLOATS 4096u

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

// Shared packB parallel panel packer and scratch-buffer acquisition helper.
typedef struct {
  const float *b;
  float *pack_b;
  uint32_t kc;
  uint32_t nc;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t nr;
  Mat2PackBFn pack_b_fn;
} Mat2PackBContext;

void mat2GemmPackBPanelsRange(void *context, uint32_t p0, uint32_t p1);

typedef struct {
  float *data;
  float *heap;
  uint32_t kc_block;
  uint32_t nc_block;
} Mat2PackBScratch;

// Size and allocate packB scratch (using stack_buf for small GEMMs or on OOM).
// Preconditions: N > 0, K > 0, NR > 0, stack_cap >= NR (typically
// MATMUL_STACK_PACKB_FLOATS). If max_nc_cap == 0, nc_block adapts up to
// MATMUL_PACKB_MAX_BYTES. Guarantees kc_block <= max_kc_cap so stack-local
// packA never overflows.
Mat2PackBScratch mat2GemmAcquirePackB(uint32_t N, uint32_t K, uint32_t NR,
                                      uint32_t max_kc_cap, uint32_t max_nc_cap,
                                      float *stack_buf, size_t stack_cap);

static inline void mat2GemmReleasePackB(Mat2PackBScratch *scratch) {
  if (scratch->heap) {
    mat2_aligned_free(scratch->heap);
    scratch->heap = NULL;
  }
}

#if MAT2_HAVE_NEON
void mat2GemmPackANeon8(const float *a, uint32_t mr, uint32_t kc,
                        uint32_t a_row_stride, uint32_t a_col_stride,
                        float alpha, uint32_t MR, float *restrict dst);
void mat2GemmPackBNeon12(const float *b, uint32_t kc, uint32_t nr,
                         uint32_t b_row_stride, uint32_t b_col_stride,
                         uint32_t NR, float *restrict dst);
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
