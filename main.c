#include "mul.h"
#include "rng.h"
#include "utils.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MAT2_SIZE 1024
#define MAT3_SIZE 512
#define MAT3_BATCH 32

#define RUNS 32

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

// App-level adapter: the mat library stays independent of vendor/rng.
static void rngMat2(Mat2 *m, Rng *rng) {
  for (uint32_t i = 0; i < m->rows; ++i) {
    float *row = m->data + (size_t)i * m->row_stride;
    for (uint32_t j = 0; j < m->cols; ++j)
      row[(size_t)j * m->col_stride] = rng_f(rng);
  }
}

static void rngMat3(Mat3 *m, Rng *rng) {
  for (uint32_t b = 0; b < m->batch; ++b) {
    Mat2 slice = sliceMat3(m, b);
    rngMat2(&slice, rng);
  }
}

int main(void) {
  // =============================== Mat2 Test ================================

  float *mat2 = malloc((size_t)MAT2_SIZE * MAT2_SIZE * 3 * sizeof(*mat2));
  if (!mat2)
    return 1;

  Mat2 A = {
      .rows = MAT2_SIZE,
      .cols = MAT2_SIZE,
      .row_stride = MAT2_SIZE,
      .col_stride = 1,
      .data = mat2 + 0 * MAT2_SIZE * MAT2_SIZE,
  };

  Mat2 B = {
      .rows = MAT2_SIZE,
      .cols = MAT2_SIZE,
      .row_stride = MAT2_SIZE,
      .col_stride = 1,
      .data = mat2 + 1 * MAT2_SIZE * MAT2_SIZE,
  };

  Mat2 C = {
      .rows = MAT2_SIZE,
      .cols = MAT2_SIZE,
      .row_stride = MAT2_SIZE,
      .col_stride = 1,
      .data = mat2 + 2 * MAT2_SIZE * MAT2_SIZE,
  };

  Rng rng = {0};
  rngMat2(&A, &rng);
  rngMat2(&B, &rng);

  double best = UINT32_MAX;
  for (int b = 0; b < RUNS; ++b) {
    double start_ms = now_ms();
    mulMat2(&C, &A, &B);
    double dur_ms = now_ms() - start_ms;
    if (dur_ms < best)
      best = dur_ms;
  }

  printf("mulMat2 %u x %u: %.4f ms (best of %d)\n", A.rows, A.cols, best, RUNS);

  free(mat2);

  // =============================== Mat3 Test ================================

  size_t mat3_elems = (size_t)MAT3_BATCH * MAT3_SIZE * MAT3_SIZE;
  float *mat3 = malloc(mat3_elems * 3 * sizeof(*mat3));
  if (!mat3)
    return 1;

  Mat3 A3 = {
      .batch = MAT3_BATCH,
      .rows = MAT3_SIZE,
      .cols = MAT3_SIZE,
      .batch_stride = MAT3_SIZE * MAT3_SIZE,
      .row_stride = MAT3_SIZE,
      .col_stride = 1,
      .data = mat3 + 0 * mat3_elems,
  };

  Mat3 B3 = {
      .batch = MAT3_BATCH,
      .rows = MAT3_SIZE,
      .cols = MAT3_SIZE,
      .batch_stride = MAT3_SIZE * MAT3_SIZE,
      .row_stride = MAT3_SIZE,
      .col_stride = 1,
      .data = mat3 + 1 * mat3_elems,
  };

  Mat3 C3 = {
      .batch = MAT3_BATCH,
      .rows = MAT3_SIZE,
      .cols = MAT3_SIZE,
      .batch_stride = MAT3_SIZE * MAT3_SIZE,
      .row_stride = MAT3_SIZE,
      .col_stride = 1,
      .data = mat3 + 2 * mat3_elems,
  };

  rngMat3(&A3, &rng);
  rngMat3(&B3, &rng);

  double best3 = UINT32_MAX;
  for (int b = 0; b < RUNS; ++b) {
    double start_ms = now_ms();
    mulMat3(&C3, &A3, &B3);
    double dur_ms = now_ms() - start_ms;
    if (dur_ms < best3)
      best3 = dur_ms;
  }

  printf("mulMat3 %u x %u x %u: %.4f ms (best of %d)\n", A3.batch, A3.rows,
         A3.cols, best3, RUNS);

  free(mat3);

  return 0;
}
