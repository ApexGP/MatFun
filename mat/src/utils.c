#include "utils.h"
#include <stddef.h>
#include <stdio.h>

void printMat2(const Mat2 *m) {
  for (uint32_t i = 0; i < m->rows; ++i) {
    const float *row = m->data + (size_t)i * m->row_stride;
    for (uint32_t j = 0; j < m->cols; ++j) {
      printf(" %6.4f", row[(size_t)j * m->col_stride]);
    }
    printf("\n");
  }
}

Mat2 transposeMat2(const Mat2 *m) {
  Mat2 t = {
      .rows = m->cols,
      .cols = m->rows,
      .row_stride = m->col_stride,
      .col_stride = m->row_stride,
      .data = m->data,
  };
  return t;
}
