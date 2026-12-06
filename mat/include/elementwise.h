#ifndef MAT2_ELEMENTWISE_H
#define MAT2_ELEMENTWISE_H

#include "utils.h"

// Elementwise operations. Operands must have identical shapes.

// C = A + B. C must not overlap A or B.
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A += B. A must not overlap B.
void addMat2InPlace(Mat2 *A, const Mat2 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);

#endif // MAT2_ELEMENTWISE_H
