#include "mul.h"
#include "rng.h"
#include "utils.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MAT_SIZE 1024
#define BATCH 32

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

int main(void) {
  float *mat = malloc((size_t)MAT_SIZE * MAT_SIZE * 3 * sizeof(*mat));
  if (!mat)
    return 1;

  Mat2 A = {
      .rows = MAT_SIZE,
      .cols = MAT_SIZE,
      .row_stride = MAT_SIZE,
      .col_stride = 1,
      .data = mat + 0 * MAT_SIZE * MAT_SIZE,
  };

  Mat2 B = {
      .rows = MAT_SIZE,
      .cols = MAT_SIZE,
      .row_stride = MAT_SIZE,
      .col_stride = 1,
      .data = mat + 1 * MAT_SIZE * MAT_SIZE,
  };

  Mat2 C = {
      .rows = MAT_SIZE,
      .cols = MAT_SIZE,
      .row_stride = MAT_SIZE,
      .col_stride = 1,
      .data = mat + 2 * MAT_SIZE * MAT_SIZE,
  };

  Rng rng = {0};
  rngMat2(&A, &rng);
  rngMat2(&B, &rng);

  double best = UINT64_MAX;
  for (int b = 0; b < BATCH; ++b) {
    double start_ms = now_ms();
    mulMat2(&C, &A, &B);
    double dur_ms = now_ms() - start_ms;
    if (dur_ms < best)
      best = dur_ms;
  }

  printf("mulMat2 %u x %u: %.4f ms (best of %d)\n", A.rows, A.cols, best,
         BATCH);

  free(mat);
  return 0;
}
