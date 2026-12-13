#include "mul.h"
#include "internal.h"
#include "kernels/ew_kernel.h"
#include "kernels/gemm_kernel.h"
#include "runtime/parallel.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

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

// Per-thread scratch caps for batch-parallel mode.
#define MAT3_BATCH_KC 256u
#define MAT3_BATCH_NC 384u
#define MAT3_STACK_PACKB_FLOATS 4096u

// Above this many multiply-adds per slice (e.g. 512^3), running all cores on
// one slice at a time keeps the shared L2/SLC working set small and prevents
// coarse-grained E-core tail stragglers on heterogeneous ARM CPUs.
#ifndef MAT3_INTRA_SLICE_MIN_WORK
#define MAT3_INTRA_SLICE_MIN_WORK (1ULL << 27)
#endif

// ============================ microkernel call ==============================

static inline void run_ukernel(const Mat2GemmArch *arch, uint32_t kc,
                               const float *restrict pa,
                               const float *restrict pb, float *c,
                               uint32_t c_row_stride, uint32_t c_col_stride,
                               const float *d, uint32_t d_row_stride,
                               uint32_t d_col_stride, uint32_t mr, uint32_t nr,
                               float beta, int has_d, int accumulate) {
#if MAT2_HAVE_NEON
  (void)arch;
  if (mr == 8 && nr == 12 && c_col_stride == 1 &&
      (accumulate || !has_d || d_col_stride == 1)) {
    mat2GemmUkernelNeon8x12Full(kc, pa, pb, c, c_row_stride, d, d_row_stride,
                                beta, has_d, accumulate);
  } else {
    mat2GemmUkernelNeon8x12(kc, pa, pb, c, c_row_stride, c_col_stride, d,
                            d_row_stride, d_col_stride, mr, nr, beta, has_d,
                            accumulate);
  }
#else
  arch->ukernel(kc, pa, pb, c, c_row_stride, c_col_stride, d, d_row_stride,
                d_col_stride, mr, nr, beta, has_d, accumulate);
#endif
}

// ============================== 3D epilogue =================================

static int mat3SameView(const Mat3 *x, const Mat3 *y) {
  return x->data == y->data && x->batch == y->batch && x->rows == y->rows &&
         x->cols == y->cols && x->batch_stride == y->batch_stride &&
         x->row_stride == y->row_stride && x->col_stride == y->col_stride;
}

typedef struct {
  Mat3 *C;
  uint32_t M;
  uint32_t N;
} Mat3ClearCtx;

static void clear3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Mat3ClearCtx *ctx = (const Mat3ClearCtx *)context;
  const Mat3 *C = ctx->C;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;
  const int contig = (C->col_stride == 1);

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    if (contig) {
      for (uint32_t i = i0; i < i1; ++i)
        memset(c_base + (size_t)i * C->row_stride, 0,
               (size_t)N * sizeof(*c_base));
    } else {
      for (uint32_t i = i0; i < i1; ++i) {
        float *cr = c_base + (size_t)i * C->row_stride;
        for (uint32_t j = 0; j < N; ++j)
          cr[(size_t)j * C->col_stride] = 0.0f;
      }
    }
    r += (i1 - i0);
  }
}

static void clearMat3(Mat3 *C) {
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      gemmMat2(&cs, &cs, &cs, 0.0f, NULL, 0.0f);
    }
    return;
  }
  Mat3ClearCtx ctx = {C, C->rows, C->cols};
  mat2ParallelRowsChunked((uint32_t)total_rows, 16, total_rows * C->cols,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, clear3FlatRows,
                          &ctx);
}

typedef struct {
  Mat3 *C;
  const Mat3 *D;
  float beta;
  uint32_t M;
  uint32_t N;
  int in_place;
} Mat3ScaleCtx;

static void scale3FlatRows(void *context, uint32_t r0, uint32_t r1) {
  const Mat3ScaleCtx *ctx = (const Mat3ScaleCtx *)context;
  const Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t M = ctx->M;
  const uint32_t N = ctx->N;

  uint32_t r = r0;
  while (r < r1) {
    uint32_t b = r / M;
    uint32_t i0 = r % M;
    uint32_t i1 = i0 + (r1 - r);
    if (i1 > M)
      i1 = M;

    float *c_base = C->data + (size_t)b * C->batch_stride;
    if (ctx->in_place) {
      if (C->col_stride == 1) {
        mat2EwScaleInPlaceContiguous(c_base, ctx->beta, N, i0, i1,
                                     C->row_stride);
      } else {
        for (uint32_t i = i0; i < i1; ++i) {
          float *cr = c_base + (size_t)i * C->row_stride;
          for (uint32_t j = 0; j < N; ++j)
            cr[(size_t)j * C->col_stride] *= ctx->beta;
        }
      }
    } else {
      const float *d_base =
          D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride);
      if (C->col_stride == 1 && D->col_stride == 1) {
        mat2EwScaleContiguous(c_base, d_base, ctx->beta, N, i0, i1,
                              C->row_stride, D->row_stride);
      } else {
        for (uint32_t i = i0; i < i1; ++i) {
          float *cr = c_base + (size_t)i * C->row_stride;
          const float *dr = d_base + (size_t)i * D->row_stride;
          for (uint32_t j = 0; j < N; ++j)
            cr[(size_t)j * C->col_stride] =
                ctx->beta * dr[(size_t)j * D->col_stride];
        }
      }
    }
    r += (i1 - i0);
  }
}

static void scaleMat3(Mat3 *C, const Mat3 *D, float beta) {
  if (C->batch == 0 || C->rows == 0 || C->cols == 0)
    return;
  if (!D) {
    clearMat3(C);
    return;
  }
  int in_place = mat3SameView(C, D);
  if (in_place && beta == 1.0f)
    return;
  uint64_t total_rows = (uint64_t)C->batch * C->rows;
  if (total_rows > UINT32_MAX) {
    for (uint32_t b = 0; b < C->batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 ds = sliceMat3(D, D->batch == 1 ? 0 : b);
      gemmMat2(&cs, &cs, &cs, 0.0f, &ds, beta);
    }
    return;
  }
  Mat3ScaleCtx ctx = {C, D, beta, C->rows, C->cols, in_place};
  mat2ParallelRowsChunked((uint32_t)total_rows, 16, total_rows * C->cols,
                          MATMUL_EPILOGUE_THREAD_MIN_WORK, scale3FlatRows,
                          &ctx);
}

// ================== Mode 1: Broadcast B (shared packB) ======================
// When B->batch == 1 and C->batch > 1 (e.g. batched linear X[B,M,K] @
// W[1,K,N]), pack W once per (jc, pc) block and parallelize across all (batch,
// row_strip) pairs so W is never repacked and every core stays busy even for
// small M.

typedef struct {
  const float *b;
  float *pack_b;
  uint32_t kc;
  uint32_t nc;
  uint32_t b_row_stride;
  uint32_t b_col_stride;
  uint32_t nr;
  Mat2PackBFn pack_b_fn;
} PackB3Ctx;

static void pack_b3_panels_range(void *context, uint32_t p0, uint32_t p1) {
  const PackB3Ctx *ctx = (const PackB3Ctx *)context;
  const uint32_t nr_step = ctx->nr;
  for (uint32_t p = p0; p < p1; ++p) {
    uint32_t j = p * nr_step;
    uint32_t nr = (ctx->nc - j < nr_step) ? (ctx->nc - j) : nr_step;
    const float *b_src = ctx->b + (size_t)j * ctx->b_col_stride;
    float *b_dst = ctx->pack_b + (size_t)p * ctx->kc * nr_step;
    ctx->pack_b_fn(b_src, ctx->kc, nr, ctx->b_row_stride, ctx->b_col_stride,
                   nr_step, b_dst);
  }
}

typedef struct {
  const Mat3 *A;
  Mat3 *C;
  const Mat3 *D;
  const float *pack_b;
  uint32_t M;
  uint32_t m_strips;
  uint32_t jc;
  uint32_t pc;
  uint32_t nc;
  uint32_t kc;
  float alpha;
  float beta;
  int has_d;
  int accumulate;
  Mat2GemmArch arch;
} BroadcastBCtx;

static void broadcast_b_strips_range(void *context, uint32_t s0, uint32_t s1) {
  const BroadcastBCtx *ctx = (const BroadcastBCtx *)context;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;
  const uint32_t M = ctx->M;
  const uint32_t m_strips = ctx->m_strips;
  const uint32_t kc = ctx->kc;
  const uint32_t nc = ctx->nc;
  const uint32_t jc = ctx->jc;
  const uint32_t pc = ctx->pc;
  const Mat3 *A = ctx->A;
  Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;

  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MATMUL_KC];

  for (uint32_t s = s0; s < s1; ++s) {
    uint32_t b = s / m_strips;
    uint32_t i = (s % m_strips) * MR;
    uint32_t mr = (M - i < MR) ? (M - i) : MR;

    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *a_src =
        a_base + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
    ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride, ctx->alpha,
                     MR, pack_a);

    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *d_base =
        ctx->has_d
            ? (D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride))
            : NULL;

    const float *pb = ctx->pack_b;
    for (uint32_t j = 0; j < nc; j += NR) {
      uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
      float *c_dst =
          c_base + (size_t)i * C->row_stride + (size_t)(jc + j) * C->col_stride;
      const float *d_src = ctx->has_d ? (d_base + (size_t)i * D->row_stride +
                                         (size_t)(jc + j) * D->col_stride)
                                      : NULL;
      run_ukernel(&ctx->arch, kc, pack_a, pb, c_dst, C->row_stride,
                  C->col_stride, d_src, ctx->has_d ? D->row_stride : 0,
                  ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta, ctx->has_d,
                  ctx->accumulate);
      pb += (size_t)kc * NR;
    }
  }
}

static void gemm_mat3_broadcast_b(Mat3 *C, const Mat3 *A, const Mat3 *B,
                                  float alpha, const Mat3 *D, float beta,
                                  int has_d, const Mat2GemmArch *arch) {
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t MR = arch->mr;
  const uint32_t NR = arch->nr;

  uint32_t m_strips = (M + MR - 1u) / MR;
  uint64_t total_strips = (uint64_t)batch * m_strips;
  if (total_strips > UINT32_MAX) {
    for (uint32_t b = 0; b < batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, 0);
      Mat2 ds = has_d ? sliceMat3(D, D->batch == 1 ? 0 : b) : cs;
      gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    }
    return;
  }

  uint32_t kc_block = MATMUL_KC;
  uint32_t max_kc = K < kc_block ? K : kc_block;
  size_t pack_b_cap_floats = MATMUL_PACKB_MAX_BYTES / sizeof(float);
  uint32_t nc_block = (uint32_t)((pack_b_cap_floats / max_kc / NR) * NR);
  if (nc_block < NR)
    nc_block = NR;

  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint32_t max_nc_padded = ((max_nc + NR - 1u) / NR) * NR;
  size_t pack_b_floats = (size_t)max_nc_padded * max_kc;

  MAT2_ALIGN(64) float stack_pack_b[MAT3_STACK_PACKB_FLOATS];
  float *heap_pack_b = NULL;
  float *pack_b = stack_pack_b;

  if (pack_b_floats > MAT3_STACK_PACKB_FLOATS) {
    heap_pack_b =
        (float *)mat2_aligned_alloc(64, pack_b_floats * sizeof(float));
    if (heap_pack_b) {
      pack_b = heap_pack_b;
    } else {
      kc_block = 64u;
      nc_block = (MAT3_STACK_PACKB_FLOATS / kc_block / NR) * NR;
      if (nc_block < NR) {
        nc_block = NR;
        kc_block = MAT3_STACK_PACKB_FLOATS / NR;
      }
    }
  }

  for (uint32_t jc = 0; jc < N; jc += nc_block) {
    uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
    uint32_t n_panels = (nc + NR - 1u) / NR;

    for (uint32_t pc = 0; pc < K; pc += kc_block) {
      uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

      PackB3Ctx pb_ctx = {
          B->data + (size_t)pc * B->row_stride + (size_t)jc * B->col_stride,
          pack_b,
          kc,
          nc,
          B->row_stride,
          B->col_stride,
          NR,
          arch->pack_b,
      };
      mat2ParallelRowsChunked(n_panels, 2, (uint64_t)kc * nc,
                              MATMUL_PACKB_THREAD_MIN_WORK,
                              pack_b3_panels_range, &pb_ctx);

      BroadcastBCtx b_ctx = {
          A,  C,  D,     pack_b, M,     m_strips, jc,    pc,
          nc, kc, alpha, beta,   has_d, pc > 0,   *arch,
      };
      mat2ParallelRowsChunked(
          (uint32_t)total_strips, 2, (uint64_t)batch * M * nc * kc,
          MATMUL_THREAD_MIN_WORK, broadcast_b_strips_range, &b_ctx);
    }
  }

  if (heap_pack_b)
    mat2_aligned_free(heap_pack_b);
}

// ==================== Mode 2: Batch-parallel GEMM ===========================
// For many independent slices (e.g. Multi-Head Attention [B,M,K] x [B,K,N]),
// distribute batches across threads with zero intra-slice barriers and a
// small per-chunk reusable packB buffer.

typedef struct {
  Mat3 *C;
  const Mat3 *A;
  const Mat3 *B;
  const Mat3 *D;
  float alpha;
  float beta;
  int has_d;
  Mat2GemmArch arch;
} BatchGemmCtx;

static void batch_gemm_range(void *context, uint32_t b0, uint32_t b1) {
  const BatchGemmCtx *ctx = (const BatchGemmCtx *)context;
  const Mat3 *A = ctx->A;
  const Mat3 *B = ctx->B;
  Mat3 *C = ctx->C;
  const Mat3 *D = ctx->D;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;
  const uint32_t MR = ctx->arch.mr;
  const uint32_t NR = ctx->arch.nr;

  uint32_t kc_block = MAT3_BATCH_KC;
  uint32_t nc_block = (MAT3_BATCH_NC / NR) * NR;
  if (nc_block < NR)
    nc_block = NR;

  uint32_t max_kc = K < kc_block ? K : kc_block;
  uint32_t max_nc = N < nc_block ? N : nc_block;
  uint32_t max_nc_padded = ((max_nc + NR - 1u) / NR) * NR;
  size_t pack_b_floats = (size_t)max_nc_padded * max_kc;

  MAT2_ALIGN(64) float stack_pack_b[MAT3_STACK_PACKB_FLOATS];
  MAT2_ALIGN(64) float pack_a[MAT2_GEMM_MAX_MR * MAT3_BATCH_KC];
  float *heap_pack_b = NULL;
  float *pack_b = stack_pack_b;

  if (pack_b_floats > MAT3_STACK_PACKB_FLOATS) {
    heap_pack_b =
        (float *)mat2_aligned_alloc(64, pack_b_floats * sizeof(float));
    if (heap_pack_b) {
      pack_b = heap_pack_b;
    } else {
      kc_block = 64u;
      nc_block = (MAT3_STACK_PACKB_FLOATS / kc_block / NR) * NR;
      if (nc_block < NR) {
        nc_block = NR;
        kc_block = MAT3_STACK_PACKB_FLOATS / NR;
      }
    }
  }

  for (uint32_t b = b0; b < b1; ++b) {
    const float *a_base =
        A->data + (A->batch == 1 ? 0 : (size_t)b * A->batch_stride);
    const float *b_base =
        B->data + (B->batch == 1 ? 0 : (size_t)b * B->batch_stride);
    float *c_base = C->data + (size_t)b * C->batch_stride;
    const float *d_base =
        ctx->has_d
            ? (D->data + (D->batch == 1 ? 0 : (size_t)b * D->batch_stride))
            : NULL;

    for (uint32_t jc = 0; jc < N; jc += nc_block) {
      uint32_t nc = (N - jc < nc_block) ? (N - jc) : nc_block;
      uint32_t n_panels = (nc + NR - 1u) / NR;

      for (uint32_t pc = 0; pc < K; pc += kc_block) {
        uint32_t kc = (K - pc < kc_block) ? (K - pc) : kc_block;

        for (uint32_t p = 0; p < n_panels; ++p) {
          uint32_t j = p * NR;
          uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
          const float *b_src = b_base + (size_t)pc * B->row_stride +
                               (size_t)(jc + j) * B->col_stride;
          ctx->arch.pack_b(b_src, kc, nr, B->row_stride, B->col_stride, NR,
                           pack_b + (size_t)p * kc * NR);
        }

        for (uint32_t i = 0; i < M; i += MR) {
          uint32_t mr = (M - i < MR) ? (M - i) : MR;
          const float *a_src =
              a_base + (size_t)i * A->row_stride + (size_t)pc * A->col_stride;
          ctx->arch.pack_a(a_src, mr, kc, A->row_stride, A->col_stride,
                           ctx->alpha, MR, pack_a);

          const float *pb = pack_b;
          for (uint32_t j = 0; j < nc; j += NR) {
            uint32_t nr = (nc - j < NR) ? (nc - j) : NR;
            float *c_dst = c_base + (size_t)i * C->row_stride +
                           (size_t)(jc + j) * C->col_stride;
            const float *d_src = ctx->has_d
                                     ? (d_base + (size_t)i * D->row_stride +
                                        (size_t)(jc + j) * D->col_stride)
                                     : NULL;
            run_ukernel(&ctx->arch, kc, pack_a, pb, c_dst, C->row_stride,
                        C->col_stride, d_src, ctx->has_d ? D->row_stride : 0,
                        ctx->has_d ? D->col_stride : 0, mr, nr, ctx->beta,
                        ctx->has_d, pc > 0);
            pb += (size_t)kc * NR;
          }
        }
      }
    }
  }

  if (heap_pack_b)
    mat2_aligned_free(heap_pack_b);
}

// ============================== public API ==================================

void gemmMat3(Mat3 *C, const Mat3 *A, const Mat3 *B, float alpha, const Mat3 *D,
              float beta) {
  const uint32_t batch = C->batch;
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (batch == 0 || M == 0 || N == 0)
    return;
  if (alpha == 0.0f || K == 0) {
    if (beta == 0.0f || !D)
      clearMat3(C);
    else
      scaleMat3(C, D, beta);
    return;
  }

  const int has_d = (D != NULL && beta != 0.0f);

  // Single-batch fast path: delegate straight to Mat2 GEMM.
  if (batch == 1) {
    Mat2 cs = sliceMat3(C, 0);
    Mat2 as = sliceMat3(A, 0);
    Mat2 bs = sliceMat3(B, 0);
    Mat2 ds = has_d ? sliceMat3(D, 0) : cs;
    gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    return;
  }

  const Mat2GemmArch arch = mat2GemmSelectArch();

  // Mode 1: B broadcasts across batches -> pack B once and share across all
  // (batch, row_strip) tasks.
  if (B->batch == 1) {
    gemm_mat3_broadcast_b(C, A, B, alpha, D, beta, has_d, &arch);
    return;
  }

  const uint64_t slice_work = (uint64_t)M * N * K;
  const uint64_t total_work = (uint64_t)batch * slice_work;
  const uint32_t threads = mat2ActiveThreads();

  // Mode 3: Large slices (e.g. >= 512^3) or few batches of medium/large slices
  // -> put all cores on each slice to keep the L2/SLC working set bounded and
  // prevent coarse-grained E-core tail stragglers.
  int slice_saturates =
      (slice_work >= MAT3_INTRA_SLICE_MIN_WORK && M >= arch.mr * 4u);
  int few_large_batches =
      (batch < threads && slice_work >= (uint64_t)MATMUL_THREAD_MIN_WORK * 4u &&
       M >= arch.mr * 2u);
  if (slice_saturates || few_large_batches) {
    for (uint32_t b = 0; b < batch; ++b) {
      Mat2 cs = sliceMat3(C, b);
      Mat2 as = sliceMat3(A, A->batch == 1 ? 0 : b);
      Mat2 bs = sliceMat3(B, b);
      Mat2 ds = has_d ? sliceMat3(D, D->batch == 1 ? 0 : b) : cs;
      gemmMat2(&cs, &as, &bs, alpha, has_d ? &ds : NULL, beta);
    }
    return;
  }

  // Mode 2: Smaller slices with multiple batches -> parallelize across batches
  // with zero intra-slice synchronization.
  BatchGemmCtx ctx = {C, A, B, D, alpha, beta, has_d, arch};
  mat2ParallelRowsChunked(batch, 1, total_work, MATMUL_THREAD_MIN_WORK,
                          batch_gemm_range, &ctx);
}

void mulMat3(Mat3 *C, const Mat3 *A, const Mat3 *B) {
  gemmMat3(C, A, B, 1.0f, NULL, 0.0f);
}
