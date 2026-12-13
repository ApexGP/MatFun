#ifndef MAT2_ELEMENTWISE_H
#define MAT2_ELEMENTWISE_H

#include "utils.h"

// =================================== Mat2 ===================================

// 2-D elementwise operations. Operands must have identical shapes.

// C = A + B. C must not overlap A or B.
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A += B. A must not overlap B.
void addMat2InPlace(Mat2 *A, const Mat2 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);

// =================================== Mat3 ===================================

// 3-D elementwise operations. rows and cols must match across operands;
// input batch may equal output batch or 1 (batch=1 broadcasts across output).

// C = A + B. C must not overlap A or B.
void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A += B. A must not overlap B.
void addMat3InPlace(Mat3 *A, const Mat3 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X);

#endif // MAT2_ELEMENTWISE_H
