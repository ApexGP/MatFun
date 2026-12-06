#ifndef _UTILS_H
#define _UTILS_H

#include <stdint.h>

// View contract: row_stride == 1 (transposed view) or col_stride == 1
// (row-major view). All views built by this library satisfy it.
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

#endif // !_UTILS_H
