#include "mul.h"
#include "internal.h"
#include "parallel.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Mat2: two-dimensional matrix kernels
// Higher-dimensional implementations (Mat3, MatN) should live in their own
// section or source file to keep this one readable.
// ============================================================================

// Empirical tuning: smaller blocks fit L1 better but add loop overhead.
// Sizes below the threshold use the row-order kernel.
#ifndef MATMUL_BLOCK_SIZE
#define MATMUL_BLOCK_SIZE 128
#endif
#ifndef MATMUL_BLOCK_THRESHOLD
#define MATMUL_BLOCK_THRESHOLD 256
#endif
#ifndef MATMUL_DOT_BLOCK
#define MATMUL_DOT_BLOCK 256
#endif
// Streaming cap for a packed B^T panel, and for the temporary row-major C used
// when the output is a transposed view.
#ifndef MATMUL_PACK_LIMIT_BYTES
#define MATMUL_PACK_LIMIT_BYTES (32u * 1024u * 1024u)
#endif
#ifndef MATMUL_SCATTER_LIMIT_BYTES
#define MATMUL_SCATTER_LIMIT_BYTES (32u * 1024u * 1024u)
#endif
// Below this many multiply-adds, threading costs more than it saves.
#ifndef MATMUL_THREAD_MIN_WORK
#define MATMUL_THREAD_MIN_WORK (1u << 25)
#endif
// The epilogue (clear / beta*D) pass and elementwise-style passes switch to
// threads earlier because they are bandwidth-bound.
#ifndef MATMUL_EPILOGUE_THREAD_MIN_WORK
#define MATMUL_EPILOGUE_THREAD_MIN_WORK (2u << 20)
#endif

// NOTE: the fast kernels must take raw `restrict` pointers as parameters.
// Addressing through a `Mat2 *` instead makes GCC drop auto-vectorization
// (measured: no SIMD in the inner loop, ~3x slowdown).
// View contract: every Mat2 has row_stride == 1 (transposed view) or
// col_stride == 1 (row-major view).

// How a row kernel initializes C before accumulating alpha * A * B:
//   mode 0: C = 0
//   mode 1: C = beta * D (D must be a distinct, row-major view)
//   mode 2: leave C untouched (it already holds beta * D)
typedef struct {
  const float *d;
  uint32_t d_row_stride;
  uint32_t d_col_stride;
  float beta;
  int mode;
} Mat2Init;

static const Mat2Init MAT2_INIT_CLEAR = {NULL, 0, 0, 0.0f, 0};

static void zeroMat2Rows(float *c, uint32_t m0, uint32_t m1, uint32_t N,
                         uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i)
    memset(c + (size_t)i * c_row_stride, 0, (size_t)N * sizeof(*c));
}

MAT2_SIMD
static void initRowsFromD(float *restrict c, const float *restrict d,
                          float beta, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t c_row_stride, uint32_t d_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *d_row = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] = beta * d_row[j];
  }
}

static void initMat2RowsRange(float *c, uint32_t m0, uint32_t m1, uint32_t N,
                              uint32_t c_row_stride, const Mat2Init *init) {
  if (init->mode == 0) {
    zeroMat2Rows(c, m0, m1, N, c_row_stride);
  } else if (init->mode == 1) {
    if (init->d_col_stride == 1) {
      initRowsFromD(c, init->d, init->beta, N, m0, m1, c_row_stride,
                    init->d_row_stride);
    } else {
      for (uint32_t i = m0; i < m1; ++i) {
        float *c_row = c + (size_t)i * c_row_stride;
        const float *d_row = init->d + (size_t)i * init->d_row_stride;
        for (uint32_t j = 0; j < N; ++j)
          c_row[j] = init->beta * d_row[(size_t)j * init->d_col_stride];
      }
    }
  }
}

// B and C row-major: i-k-j row updates. A may have any column stride
// (a_col_stride > 1 for an A^T view); a_ik is a scalar load, so the inner
// j loop still vectorizes. alpha is folded into a_ik once per (i, k).
MAT2_SIMD
static void mulMat2RowOrder(float *restrict c, const float *restrict a,
                            const float *restrict b, uint32_t m0, uint32_t m1,
                            uint32_t N, uint32_t K, uint32_t c_row_stride,
                            uint32_t a_row_stride, uint32_t a_col_stride,
                            uint32_t b_row_stride, float alpha,
                            const Mat2Init *init) {
  initMat2RowsRange(c, m0, m1, N, c_row_stride, init);
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *a_row = a + (size_t)i * a_row_stride;
    for (uint32_t k = 0; k < K; ++k) {
      const float a_ik = alpha * a_row[(size_t)k * a_col_stride];
      const float *restrict b_row = b + (size_t)k * b_row_stride;
      for (uint32_t j = 0; j < N; ++j) {
        c_row[j] += a_ik * b_row[j];
      }
    }
  }
}

// Three-level i-k-j blocking: B/C blocks stay cache-resident and each
// B block is reused across the whole row block.
MAT2_SIMD
static void mulMat2Blocked(float *restrict c, const float *restrict a,
                           const float *restrict b, uint32_t m0, uint32_t m1,
                           uint32_t N, uint32_t K, uint32_t c_row_stride,
                           uint32_t a_row_stride, uint32_t a_col_stride,
                           uint32_t b_row_stride, float alpha,
                           const Mat2Init *init) {
  initMat2RowsRange(c, m0, m1, N, c_row_stride, init);
  for (uint32_t i0 = m0; i0 < m1; i0 += MATMUL_BLOCK_SIZE) {
    uint32_t i1 = i0 + MATMUL_BLOCK_SIZE;
    if (i1 > m1)
      i1 = m1;
    for (uint32_t k0 = 0; k0 < K; k0 += MATMUL_BLOCK_SIZE) {
      uint32_t k1 = k0 + MATMUL_BLOCK_SIZE;
      if (k1 > K)
        k1 = K;
      for (uint32_t j0 = 0; j0 < N; j0 += MATMUL_BLOCK_SIZE) {
        uint32_t j1 = j0 + MATMUL_BLOCK_SIZE;
        if (j1 > N)
          j1 = N;
        for (uint32_t i = i0; i < i1; ++i) {
          float *restrict c_row = c + (size_t)i * c_row_stride;
          const float *a_row = a + (size_t)i * a_row_stride;
          for (uint32_t k = k0; k < k1; ++k) {
            const float a_ik = alpha * a_row[(size_t)k * a_col_stride];
            const float *restrict b_row = b + (size_t)k * b_row_stride;
            for (uint32_t j = j0; j < j1; ++j) {
              c_row[j] += a_ik * b_row[j];
            }
          }
        }
      }
    }
  }
}

// B is contiguous along k (B^T view) and the packed panel could not be
// allocated. Pack A's k-slices into a contiguous buffer in k-blocks (a plain
// copy when A is row-major) and dot-product over contiguous arrays.
// C is written scalarly, so any C layout works.
static void mulMat2DotPacked(float *c, const float *a, const float *b,
                             uint32_t M, uint32_t N, uint32_t K,
                             uint32_t c_row_stride, uint32_t c_col_stride,
                             uint32_t a_row_stride, uint32_t a_col_stride,
                             uint32_t b_col_stride, float alpha,
                             const Mat2Init *init) {
  for (uint32_t i = 0; i < M; ++i) {
    const float *a_row = a + (size_t)i * a_row_stride;
    float *c_row = c + (size_t)i * c_row_stride;
    if (init->mode == 0) {
      for (uint32_t j = 0; j < N; ++j)
        c_row[(size_t)j * c_col_stride] = 0.0f;
    } else if (init->mode == 1) {
      const float *d_row = init->d + (size_t)i * init->d_row_stride;
      for (uint32_t j = 0; j < N; ++j)
        c_row[(size_t)j * c_col_stride] =
            init->beta * d_row[(size_t)j * init->d_col_stride];
    }

    for (uint32_t k0 = 0; k0 < K; k0 += MATMUL_DOT_BLOCK) {
      uint32_t k_len = K - k0;
      if (k_len > MATMUL_DOT_BLOCK)
        k_len = MATMUL_DOT_BLOCK;

      float packed[MATMUL_DOT_BLOCK];
      for (uint32_t t = 0; t < k_len; ++t)
        packed[t] = alpha * a_row[(size_t)(k0 + t) * a_col_stride];

      for (uint32_t j = 0; j < N; ++j) {
        // B(k0+t, j) = b[(k0+t) + j*b_col_stride]: unit stride.
        const float *b_col = b + (size_t)j * b_col_stride + k0;
        float scalar_sum = 0.0f;
        for (uint32_t t = 0; t < k_len; ++t)
          scalar_sum += packed[t] * b_col[t];
        c_row[(size_t)j * c_col_stride] += scalar_sum;
      }
    }
  }
}

// Choose the row kernel for a row range: row order for small shapes, blocked
// for large ones.
static void mulMat2RowsRange(float *restrict c, const float *restrict a,
                             const float *restrict b, uint32_t m0, uint32_t m1,
                             uint32_t N, uint32_t K, uint32_t c_row_stride,
                             uint32_t a_row_stride, uint32_t a_col_stride,
                             uint32_t b_row_stride, float alpha,
                             const Mat2Init *init) {
  if (N < MATMUL_BLOCK_THRESHOLD || K < MATMUL_BLOCK_THRESHOLD) {
    mulMat2RowOrder(c, a, b, m0, m1, N, K, c_row_stride, a_row_stride,
                    a_col_stride, b_row_stride, alpha, init);
  } else {
    mulMat2Blocked(c, a, b, m0, m1, N, K, c_row_stride, a_row_stride,
                   a_col_stride, b_row_stride, alpha, init);
  }
}

typedef struct {
  float *c;
  const float *a;
  const float *b;
  uint32_t N;
  uint32_t K;
  uint32_t c_row_stride;
  uint32_t a_row_stride;
  uint32_t a_col_stride;
  uint32_t b_row_stride;
  float alpha;
  const Mat2Init *init;
} Mat2MulRange;

static void mulMat2ApplyRange(void *context, uint32_t m0, uint32_t m1) {
  const Mat2MulRange *range = context;
  mulMat2RowsRange(range->c, range->a, range->b, m0, m1, range->N, range->K,
                   range->c_row_stride, range->a_row_stride,
                   range->a_col_stride, range->b_row_stride, range->alpha,
                   range->init);
}

// Run a row kernel into a row-major C, splitting rows across threads for large
// problems.
static void mulMat2Run(float *c, const float *a, const float *b, uint32_t M,
                       uint32_t N, uint32_t K, uint32_t c_row_stride,
                       uint32_t a_row_stride, uint32_t a_col_stride,
                       uint32_t b_row_stride, float alpha,
                       const Mat2Init *init) {
  Mat2MulRange range = {c,
                        a,
                        b,
                        N,
                        K,
                        c_row_stride,
                        a_row_stride,
                        a_col_stride,
                        b_row_stride,
                        alpha,
                        init};
  mat2ParallelRows(M, (uint64_t)M * N * K, MATMUL_THREAD_MIN_WORK,
                   mulMat2ApplyRange, &range);
}

// C is not column-contiguous (e.g. a transposed output view). Computing into
// it directly would read-modify-write C's strided elements once per k, which
// thrashes the cache. Instead compute panels into a row-major temporary using
// the fast kernels, then scatter each element into C exactly once.
// `accumulate` adds the result to the pre-scaled C; otherwise it overwrites.
static void mulMat2StridedOutput(Mat2 *C, const Mat2 *A, const float *b,
                                 uint32_t b_row_stride, uint32_t M, uint32_t N,
                                 uint32_t K, float alpha, int accumulate) {
  if (M == 0 || N == 0)
    return;

  const size_t limit_elems = MATMUL_SCATTER_LIMIT_BYTES / sizeof(float);
  uint32_t panel_width = N;
  if ((size_t)M * panel_width > limit_elems) {
    panel_width = (uint32_t)(limit_elems / M);
    if (panel_width == 0)
      panel_width = 1;
  }

  float *temp = malloc((size_t)M * panel_width * sizeof(*temp));
  if (!temp) {
    // Out-of-memory fallback: compute each output element exactly once.
    for (uint32_t i = 0; i < M; ++i) {
      const float *a_row = A->data + (size_t)i * A->row_stride;
      float *c_row = C->data + (size_t)i * C->row_stride;
      for (uint32_t j = 0; j < N; ++j) {
        float scalar_sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k)
          scalar_sum += a_row[(size_t)k * A->col_stride] *
                        b[(size_t)k * b_row_stride + j];
        float *dst = c_row + (size_t)j * C->col_stride;
        float value = alpha * scalar_sum;
        *dst = accumulate ? *dst + value : value;
      }
    }
    return;
  }

  for (uint32_t j0 = 0; j0 < N; j0 += panel_width) {
    uint32_t width = N - j0 < panel_width ? N - j0 : panel_width;
    mulMat2Run(temp, A->data, b + j0, M, width, K, panel_width, A->row_stride,
               A->col_stride, b_row_stride, alpha, &MAT2_INIT_CLEAR);
    for (uint32_t i = 0; i < M; ++i) {
      const float *src = temp + (size_t)i * panel_width;
      float *dst =
          C->data + (size_t)i * C->row_stride + (size_t)j0 * C->col_stride;
      if (accumulate) {
        for (uint32_t j = 0; j < width; ++j)
          dst[(size_t)j * C->col_stride] += src[j];
      } else {
        for (uint32_t j = 0; j < width; ++j)
          dst[(size_t)j * C->col_stride] = src[j];
      }
    }
  }
  free(temp);
}

// Transpose a column panel of the B^T view into a row-major matrix:
// packed[k*N + j] = b[k + (j0+j)*b_col_stride].
// The 16x16 blocked transpose avoids read amplification on the strided source
// (each source cache line is loaded once).
static void transposeMat2ToRowMajor(const float *b, uint32_t K, uint32_t N,
                                    uint32_t b_col_stride, uint32_t j0,
                                    float *packed) {
  const uint32_t TILE = 16;
  for (uint32_t k0 = 0; k0 < K; k0 += TILE) {
    uint32_t k1 = k0 + TILE < K ? k0 + TILE : K;
    for (uint32_t jt = 0; jt < N; jt += TILE) {
      uint32_t jt_end = jt + TILE < N ? jt + TILE : N;
      for (uint32_t k = k0; k < k1; ++k) {
        float *dst = packed + (size_t)k * N + jt;
        for (uint32_t j = jt; j < jt_end; ++j)
          dst[j - jt] = b[(size_t)k + (size_t)(j0 + j) * b_col_stride];
      }
    }
  }
}

// Width of one streamed B^T panel, bounded by the pack and scatter caps.
static uint32_t mat2BTPanelWidth(uint32_t M, uint32_t N, uint32_t K,
                                 int c_strided) {
  const uint64_t pack_elems = MATMUL_PACK_LIMIT_BYTES / sizeof(float);
  uint64_t cap = K ? pack_elems / K : (uint64_t)N;
  if (c_strided && M) {
    uint64_t scatter_cap = (MATMUL_SCATTER_LIMIT_BYTES / sizeof(float)) / M;
    if (scatter_cap < cap)
      cap = scatter_cap;
  }
  if (cap == 0)
    cap = 1;
  if (cap > N)
    cap = N;
  return (uint32_t)cap;
}

// Core: C = alpha * A * B, with the epilogue described by `init`.
static void mulMat2Impl(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha,
                        const Mat2Init *init) {
  // C must not overlap A/B.
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  if (M == 0 || N == 0)
    return;
  if (K == 0) { // no products: only the epilogue remains
    mulMat2DotPacked(C->data, A->data, B->data, M, N, K, C->row_stride,
                     C->col_stride, A->row_stride, A->col_stride, B->col_stride,
                     alpha, init);
    return;
  }

  // B contiguous along k (B^T view): stream packed column panels and reuse the
  // row kernels. A full transpose is just the single-panel case.
  if (B->row_stride == 1) {
    uint32_t width = mat2BTPanelWidth(M, N, K, C->col_stride != 1);
    float *panel = malloc((size_t)K * width * sizeof(*panel));
    if (!panel) {
      mulMat2DotPacked(C->data, A->data, B->data, M, N, K, C->row_stride,
                       C->col_stride, A->row_stride, A->col_stride,
                       B->col_stride, alpha, init);
      return;
    }
    for (uint32_t j0 = 0; j0 < N; j0 += width) {
      uint32_t panel_n = N - j0 < width ? N - j0 : width;
      transposeMat2ToRowMajor(B->data, K, panel_n, B->col_stride, j0, panel);
      if (C->col_stride == 1) {
        Mat2Init panel_init = *init;
        if (panel_init.mode == 1)
          panel_init.d = init->d + (size_t)j0;
        mulMat2Run(C->data + j0, A->data, panel, M, panel_n, K, C->row_stride,
                   A->row_stride, A->col_stride, panel_n, alpha, &panel_init);
      } else {
        Mat2 cpanel = {M, panel_n, C->row_stride, C->col_stride,
                       C->data + (size_t)j0 * C->col_stride};
        mulMat2StridedOutput(&cpanel, A, panel, panel_n, M, panel_n, K, alpha,
                             init->mode == 2);
      }
    }
    free(panel);
    return;
  }

  // B row-major: row-update kernels; A's transposed layout is handled by
  // a_col_stride. A transposed C view goes through the temp+scatter path.
  if (B->col_stride == 1) {
    if (C->col_stride == 1) {
      mulMat2Run(C->data, A->data, B->data, M, N, K, C->row_stride,
                 A->row_stride, A->col_stride, B->row_stride, alpha, init);
    } else {
      mulMat2StridedOutput(C, A, B->data, B->row_stride, M, N, K, alpha,
                           init->mode == 2);
    }
  }
  // Any other case violates the view contract (neither stride is 1); the
  // in-library API never produces it.
}

// ============================ epilogue helpers ==============================

static int mat2SameView(const Mat2 *x, const Mat2 *y) {
  return x->data == y->data && x->rows == y->rows && x->cols == y->cols &&
         x->row_stride == y->row_stride && x->col_stride == y->col_stride;
}

MAT2_SIMD
static void scaleRowsContiguous(float *restrict c, const float *restrict d,
                                float beta, uint32_t N, uint32_t m0,
                                uint32_t m1, uint32_t c_row_stride,
                                uint32_t d_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *restrict c_row = c + (size_t)i * c_row_stride;
    const float *d_row = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] = beta * d_row[j];
  }
}

MAT2_SIMD
static void scaleInPlaceRowsContiguous(float *c, float beta, uint32_t N,
                                       uint32_t m0, uint32_t m1,
                                       uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[j] *= beta;
  }
}

static void scaleRowsStrided(float *c, const float *d, float beta, uint32_t N,
                             uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                             uint32_t c_col_stride, uint32_t d_row_stride,
                             uint32_t d_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    const float *d_row = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] = beta * d_row[(size_t)j * d_col_stride];
  }
}

static void scaleInPlaceRowsStrided(float *c, float beta, uint32_t N,
                                    uint32_t m0, uint32_t m1,
                                    uint32_t c_row_stride,
                                    uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] *= beta;
  }
}

typedef struct {
  Mat2 *C;
  const Mat2 *D;
  float beta;
  uint32_t N;
  int in_place;
} Mat2ScaleRange;

static void mat2ScaleApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ScaleRange *range = context;
  const Mat2 *C = range->C;
  if (range->in_place) {
    if (C->col_stride == 1)
      scaleInPlaceRowsContiguous(C->data, range->beta, range->N, m0, m1,
                                 C->row_stride);
    else
      scaleInPlaceRowsStrided(C->data, range->beta, range->N, m0, m1,
                              C->row_stride, C->col_stride);
  } else {
    const Mat2 *D = range->D;
    if (C->col_stride == 1 && D->col_stride == 1)
      scaleRowsContiguous(C->data, D->data, range->beta, range->N, m0, m1,
                          C->row_stride, D->row_stride);
    else
      scaleRowsStrided(C->data, D->data, range->beta, range->N, m0, m1,
                       C->row_stride, C->col_stride, D->row_stride,
                       D->col_stride);
  }
}

MAT2_SIMD
static void clearRowsContiguous(float *c, uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t c_row_stride) {
  for (uint32_t i = m0; i < m1; ++i)
    memset(c + (size_t)i * c_row_stride, 0, (size_t)N * sizeof(*c));
}

static void clearRowsStrided(float *c, uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t c_row_stride, uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *c_row = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * c_col_stride] = 0.0f;
  }
}

typedef struct {
  Mat2 *C;
  uint32_t N;
} Mat2ClearRange;

static void mat2ClearApply(void *context, uint32_t m0, uint32_t m1) {
  const Mat2ClearRange *range = context;
  const Mat2 *C = range->C;
  if (C->col_stride == 1)
    clearRowsContiguous(C->data, range->N, m0, m1, C->row_stride);
  else
    clearRowsStrided(C->data, range->N, m0, m1, C->row_stride, C->col_stride);
}

static void clearMat2(Mat2 *C) {
  if (C->rows == 0 || C->cols == 0)
    return;
  Mat2ClearRange range = {C, C->cols};
  mat2ParallelRows(C->rows, (uint64_t)C->rows * C->cols,
                   MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ClearApply, &range);
}

// C = beta * D. A NULL D is treated as a zero matrix.
static void scaleMat2(Mat2 *C, const Mat2 *D, float beta) {
  if (!D) {
    clearMat2(C);
    return;
  }
  int in_place = mat2SameView(C, D);
  if (in_place && beta == 1.0f)
    return;
  Mat2ScaleRange range = {C, D, beta, C->cols, in_place};
  mat2ParallelRows(C->rows, (uint64_t)C->rows * C->cols,
                   MATMUL_EPILOGUE_THREAD_MIN_WORK, mat2ScaleApply, &range);
}

// ============================== public API ==================================

void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  mulMat2Impl(C, A, B, 1.0f, &MAT2_INIT_CLEAR);
}

void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta) {
  if (alpha == 0.0f) {
    if (beta == 0.0f || !D)
      clearMat2(C);
    else
      scaleMat2(C, D, beta);
    return;
  }

  Mat2Init init = MAT2_INIT_CLEAR;
  if (beta == 0.0f || !D) {
    init.mode = 0;
  } else if (!mat2SameView(C, D) && C->data != D->data && C->col_stride == 1 &&
             D->col_stride == 1) {
    // Fused epilogue: the row kernels initialize C = beta * D themselves.
    init.mode = 1;
    init.d = D->data;
    init.d_row_stride = D->row_stride;
    init.d_col_stride = D->col_stride;
    init.beta = beta;
  } else {
    // Aliased / strided D or strided C: scale C once, then accumulate.
    scaleMat2(C, D, beta);
    init.mode = 2;
  }
  mulMat2Impl(C, A, B, alpha, &init);
}

// ============================== end of Mat2 =================================
