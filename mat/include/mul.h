#ifndef _MUL_H
#define _MUL_H

#include "utils.h"

// Matrix API contract
// -------------------
// Every Mat2 view must satisfy row_stride == 1 (transposed view) or
// col_stride == 1 (row-major view); every view built by this library does.
// Shapes: A is M x K, B is K x N, C is M x N.
//
// mulMat2: C = A * B
//   - C must not overlap A or B.
//   - Every element of C is overwritten.
//   - Results may differ from a naive triple loop in the last bits: FMA,
//     blocked accumulation order, and multithreading can change rounding.
//
// gemmMat2: C = alpha * A * B + beta * D
//   - alpha == 0 returns C = beta * D without reading A or B.
//   - beta == 0 or D == NULL drops the D term; C is zero-initialized.
//   - D may be the same view as C (in-place accumulate:
//     C = alpha * A * B + beta * C).
//   - C and D must not overlap A or B; D must be M x N when used.
//   - Same last-bit rounding caveat as mulMat2.
void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha, const Mat2 *D,
              float beta);

#endif // !_MUL_H
