#ifndef MAT2_UTILS_H
#define MAT2_UTILS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// =================================== Mat2 ===================================

// 2-D matrix view (no memory ownership).
// Element (i, j) is at data[i * row_stride + j * col_stride].
// Arbitrary positive strides are supported (including slices of permuted Mat3
// views); unit col_stride (row-major) and unit row_stride (transposed) take
// vectorized fast paths. Output views must not have overlapping elements.
typedef struct {
  uint32_t rows, cols;
  uint32_t row_stride; // row stride in elements
  uint32_t col_stride; // column stride in elements; 1 for a contiguous
                       // row-major matrix
  float *data;
} Mat2;

void printMat2(const Mat2 *m);

// Transposed view: shares `data` with m (no copy); swaps dims and both strides.
Mat2 transposeMat2(const Mat2 *m);

// =================================== Mat3 ===================================

// 3-D view (rank-3 tensor / batched 2-D matrix).
// Element (b, i, j) is at:
//   data[b * batch_stride + i * row_stride + j * col_stride].
// Supports contiguous, padded, sliced, transposed, and arbitrarily permuted
// views (no memory ownership). Output views must not have overlapping elements.
typedef struct {
  uint32_t batch, rows, cols;
  uint32_t batch_stride; // batch stride in elements
  uint32_t row_stride;   // row stride in elements
  uint32_t col_stride;   // column stride in elements; 1 for row-major
  float *data;
} Mat3;

void printMat3(const Mat3 *m);

// Zero-copy 2-D slice at batch index `b` (0 <= b < m->batch).
Mat2 sliceMat3(const Mat3 *m, uint32_t b);

// Zero-copy transpose of the last two dimensions (rows <-> cols).
// Equivalent to permuteMat3(m, 0, 2, 1).
Mat3 transposeMat3(const Mat3 *m);

// Zero-copy axis permutation. (d0, d1, d2) must be a permutation of {0, 1, 2},
// where 0 = batch, 1 = rows, 2 = cols.
Mat3 permuteMat3(const Mat3 *m, uint32_t d0, uint32_t d1, uint32_t d2);

// ================================= Runtime ==================================

// Configure or query the maximum thread count used by the shared thread pool
// (including the calling thread). Passing 0 resets to the platform default
// (MAT2_NUM_THREADS env var if set, otherwise detected CPU cores — physical
// cores on Windows 7+ when available — capped by MAT2_MAX_THREADS). Must not
// be called concurrently with matrix operations.
void mat2SetNumThreads(uint32_t num_threads);
uint32_t mat2GetNumThreads(void);

#ifdef __cplusplus
}
#endif

#endif // MAT2_UTILS_H
