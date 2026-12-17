#ifndef MAT2_MAT2_MUL_INTERNAL_H
#define MAT2_MAT2_MUL_INTERNAL_H

#include "utils.h"

// Internal Mat2 epilogue helpers reused by Mat3/MatN fallback paths.
void mat2Clear(Mat2 *C);
void mat2Scale(Mat2 *C, const Mat2 *D, float beta);

#endif // MAT2_MAT2_MUL_INTERNAL_H
