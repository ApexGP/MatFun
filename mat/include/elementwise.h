#ifndef MAT2_ELEMENTWISE_H
#define MAT2_ELEMENTWISE_H

#include "utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// =================================== Mat2 ===================================

// 2-D elementwise operations. Operands must have identical shapes.
// Arbitrary positive strides are supported (col_stride == 1 takes the SIMD
// fast path). Output views must not have overlapping elements.

// C = A + B. C must not overlap A or B.
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);

// A += B. A must not overlap B.
void addMat2InPlace(Mat2 *A, const Mat2 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);

// =================================== Mat3 ===================================

// 3-D elementwise operations. rows and cols must match across operands;
// input batch may equal output batch or 1 (batch=1 broadcasts across output).
// Arbitrary positive strides are supported; output views must not self-overlap.

// C = A + B. C must not overlap A or B.
void addMat3(Mat3 *C, const Mat3 *A, const Mat3 *B);

// A += B. A must not overlap B.
void addMat3InPlace(Mat3 *A, const Mat3 *B);

// Y += alpha * X. Y must not overlap X.
void axpyMat3(Mat3 *Y, float alpha, const Mat3 *X);

#ifdef __cplusplus
}
#endif

#endif // MAT2_ELEMENTWISE_H
