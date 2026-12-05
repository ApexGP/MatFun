#include "mul.h"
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
// Column width (in elements) of a packed B^T panel.
#ifndef MATMUL_PACK_N
#define MATMUL_PACK_N 256
#endif

// NOTE: the fast kernels must take raw `restrict` pointers as parameters.
// Addressing through a `Mat2 *` instead makes GCC drop auto-vectorization
// (measured: no SIMD in the inner loop, ~3x slowdown).
// View contract: every Mat2 has row_stride == 1 (transposed view) or
// col_stride == 1 (row-major view).

static void zeroMat2Rows(float *c, uint32_t M, uint32_t N, uint32_t cs) {
  for (uint32_t i = 0; i < M; ++i)
    memset(c + (size_t)i * cs, 0, (size_t)N * sizeof(*c));
}

// B and C row-major: i-k-j row updates. A may have any column stride
// (acs > 1 for an A^T view); a_ik is a scalar load, so the inner j loop
// still vectorizes.
static void mulMat2RowOrder(float *restrict c, const float *restrict a,
                            const float *restrict b, uint32_t M, uint32_t N,
                            uint32_t K, uint32_t cs, uint32_t as, uint32_t acs,
                            uint32_t bs) {
  zeroMat2Rows(c, M, N, cs);
  for (uint32_t i = 0; i < M; ++i) {
    float *restrict c_row = c + (size_t)i * cs;
    const float *a_row = a + (size_t)i * as;
    for (uint32_t k = 0; k < K; ++k) {
      const float a_ik = a_row[(size_t)k * acs];
      const float *restrict b_row = b + (size_t)k * bs;
      for (uint32_t j = 0; j < N; ++j) {
        c_row[j] += a_ik * b_row[j];
      }
    }
  }
}

static void mulMat2Blocked(float *restrict c, const float *restrict a,
                           const float *restrict b, uint32_t M, uint32_t N,
                           uint32_t K, uint32_t cs, uint32_t as, uint32_t acs,
                           uint32_t bs) {
  zeroMat2Rows(c, M, N, cs);
  // Three-level i-k-j blocking: B/C blocks stay cache-resident and each
  // B block is reused across the whole i block.
  for (uint32_t ii = 0; ii < M; ii += MATMUL_BLOCK_SIZE) {
    uint32_t i_end = ii + MATMUL_BLOCK_SIZE;
    if (i_end > M)
      i_end = M;
    for (uint32_t kk = 0; kk < K; kk += MATMUL_BLOCK_SIZE) {
      uint32_t k_end = kk + MATMUL_BLOCK_SIZE;
      if (k_end > K)
        k_end = K;
      for (uint32_t jj = 0; jj < N; jj += MATMUL_BLOCK_SIZE) {
        uint32_t j_end = jj + MATMUL_BLOCK_SIZE;
        if (j_end > N)
          j_end = N;
        for (uint32_t i = ii; i < i_end; ++i) {
          float *restrict c_row = c + (size_t)i * cs;
          const float *a_row = a + (size_t)i * as;
          for (uint32_t k = kk; k < k_end; ++k) {
            const float a_ik = a_row[(size_t)k * acs];
            const float *restrict b_row = b + (size_t)k * bs;
            for (uint32_t j = jj; j < j_end; ++j) {
              c_row[j] += a_ik * b_row[j];
            }
          }
        }
      }
    }
  }
}

// B is contiguous along k (B^T view). Pack A's k-slices into a contiguous
// buffer in k-blocks (a plain copy when A is row-major) and dot-product over
// contiguous arrays so the inner loop vectorizes.
// Covers A*B^T and A^T*B^T; C is written scalarly, so any C layout works.
static void mulMat2DotPacked(float *c, const float *a, const float *b,
                             uint32_t M, uint32_t N, uint32_t K, uint32_t cs,
                             uint32_t ccs, uint32_t as, uint32_t acs,
                             uint32_t bcs) {
  for (uint32_t i = 0; i < M; ++i) {
    const float *a_row = a + (size_t)i * as;
    float *c_row = c + (size_t)i * cs;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * ccs] = 0.0f;

    for (uint32_t kk = 0; kk < K; kk += MATMUL_DOT_BLOCK) {
      uint32_t k_len = K - kk;
      if (k_len > MATMUL_DOT_BLOCK)
        k_len = MATMUL_DOT_BLOCK;

      float packed[MATMUL_DOT_BLOCK];
      for (uint32_t t = 0; t < k_len; ++t)
        packed[t] = a_row[(size_t)(kk + t) * acs];

      for (uint32_t j = 0; j < N; ++j) {
        // B(kk+t, j) = b[(kk+t) + j*bcs]: unit stride along k.
        const float *b_col = b + (size_t)j * bcs + kk;
        float sum = 0.0f;
        for (uint32_t t = 0; t < k_len; ++t)
          sum += packed[t] * b_col[t];
        c_row[(size_t)j * ccs] += sum;
      }
    }
  }
}

// B row-major, C not column-contiguous (e.g. transposed output view):
// still row updates, but C must be written element by element.
static void mulMat2RowStrided(float *c, const float *a, const float *b,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t cs,
                              uint32_t ccs, uint32_t as, uint32_t acs,
                              uint32_t bs) {
  for (uint32_t i = 0; i < M; ++i) {
    float *c_row = c + (size_t)i * cs;
    const float *a_row = a + (size_t)i * as;
    for (uint32_t j = 0; j < N; ++j)
      c_row[(size_t)j * ccs] = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
      const float a_ik = a_row[(size_t)k * acs];
      const float *b_row = b + (size_t)k * bs;
      for (uint32_t j = 0; j < N; ++j)
        c_row[(size_t)j * ccs] += a_ik * b_row[j];
    }
  }
}

// Row-update dispatch: row order for small matrices, blocked for large ones.
static void mulMat2Rows(float *restrict c, const float *restrict a,
                        const float *restrict b, uint32_t M, uint32_t N,
                        uint32_t K, uint32_t cs, uint32_t as, uint32_t acs,
                        uint32_t bs) {
  if (M < MATMUL_BLOCK_THRESHOLD || N < MATMUL_BLOCK_THRESHOLD ||
      K < MATMUL_BLOCK_THRESHOLD) {
    mulMat2RowOrder(c, a, b, M, N, K, cs, as, acs, bs);
  } else {
    mulMat2Blocked(c, a, b, M, N, K, cs, as, acs, bs);
  }
}

// Pack the B^T column panel [j0, j0+nb) into a K×nb row-major matrix:
// P[k*nb + jj] = b[k + (j0+jj)*bcs]. The 16×16 blocked transpose avoids read
// amplification on the strided source (each source cache line is loaded once).
static void packMat2BTransposed(const float *b, uint32_t K, uint32_t nb,
                                uint32_t bcs, uint32_t j0, float *p) {
  const uint32_t T = 16;
  for (uint32_t k0 = 0; k0 < K; k0 += T) {
    uint32_t k_end = k0 + T < K ? k0 + T : K;
    for (uint32_t jt = 0; jt < nb; jt += T) {
      uint32_t j_end = jt + T < nb ? jt + T : nb;
      for (uint32_t k = k0; k < k_end; ++k) {
        float *dst = p + (size_t)k * nb + jt;
        for (uint32_t jj = jt; jj < j_end; ++jj)
          dst[jj - jt] = b[(size_t)k + (size_t)(j0 + jj) * bcs];
      }
    }
  }
}

void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B) {
  // C must not overlap A/B.
  const uint32_t M = C->rows;
  const uint32_t N = C->cols;
  const uint32_t K = A->cols;

  // B contiguous along k (B^T view): pack B^T column panels as row-major and
  // reuse the row-update kernels. If C is not column-contiguous (transposed
  // output view), panels cannot be written directly; use the dot fallback.
  if (B->row_stride == 1) {
    if (C->col_stride == 1) {
      uint32_t nb = N < MATMUL_PACK_N ? N : MATMUL_PACK_N;
      if (K) { // cap the packing buffer at ~2 MB to avoid large hidden allocations
        uint32_t cap = (uint32_t)((2u << 20) / ((size_t)K * sizeof(float)));
        if (cap == 0)
          cap = 1;
        if (nb > cap)
          nb = cap;
      }
      float *packed = nb ? malloc((size_t)K * nb * sizeof(*packed)) : NULL;
      if (packed) {
        for (uint32_t j0 = 0; j0 < N; j0 += nb) {
          uint32_t width = N - j0 < nb ? N - j0 : nb;
          packMat2BTransposed(B->data, K, width, B->col_stride, j0, packed);
          mulMat2Rows(C->data + j0, A->data, packed, M, width, K,
                      C->row_stride, A->row_stride, A->col_stride, width);
        }
        free(packed);
        return;
      }
    }
    mulMat2DotPacked(C->data, A->data, B->data, M, N, K, C->row_stride,
                     C->col_stride, A->row_stride, A->col_stride,
                     B->col_stride);
    return;
  }

  // B row-major: row-update kernels; A's transposed layout is handled by acs.
  if (B->col_stride == 1) {
    if (C->col_stride == 1) {
      if (M < MATMUL_BLOCK_THRESHOLD || N < MATMUL_BLOCK_THRESHOLD ||
          K < MATMUL_BLOCK_THRESHOLD) {
        mulMat2RowOrder(C->data, A->data, B->data, M, N, K, C->row_stride,
                        A->row_stride, A->col_stride, B->row_stride);
      } else {
        mulMat2Blocked(C->data, A->data, B->data, M, N, K, C->row_stride,
                       A->row_stride, A->col_stride, B->row_stride);
      }
    } else {
      mulMat2RowStrided(C->data, A->data, B->data, M, N, K, C->row_stride,
                        C->col_stride, A->row_stride, A->col_stride,
                        B->row_stride);
    }
  }
  // Any other case violates the view contract (neither stride is 1); the
  // in-library API never produces it.
}

// ============================== end of Mat2 =================================

