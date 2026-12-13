#include "utils.h"
#include <stddef.h>
#include <stdio.h>

void printMat3(const Mat3 *m) {
  for (uint32_t b = 0; b < m->batch; ++b) {
    printf("[batch %u]\n", b);
    Mat2 slice = sliceMat3(m, b);
    printMat2(&slice);
  }
}

Mat2 sliceMat3(const Mat3 *m, uint32_t b) {
  Mat2 s = {
      .rows = m->rows,
      .cols = m->cols,
      .row_stride = m->row_stride,
      .col_stride = m->col_stride,
      .data = m->data + (size_t)b * m->batch_stride,
  };
  return s;
}

Mat3 transposeMat3(const Mat3 *m) {
  Mat3 t = {
      .batch = m->batch,
      .rows = m->cols,
      .cols = m->rows,
      .batch_stride = m->batch_stride,
      .row_stride = m->col_stride,
      .col_stride = m->row_stride,
      .data = m->data,
  };
  return t;
}

Mat3 permuteMat3(const Mat3 *m, uint32_t d0, uint32_t d1, uint32_t d2) {
  const uint32_t dims[3] = {m->batch, m->rows, m->cols};
  const uint32_t strides[3] = {m->batch_stride, m->row_stride, m->col_stride};
  Mat3 p = {
      .batch = dims[d0],
      .rows = dims[d1],
      .cols = dims[d2],
      .batch_stride = strides[d0],
      .row_stride = strides[d1],
      .col_stride = strides[d2],
      .data = m->data,
  };
  return p;
}
