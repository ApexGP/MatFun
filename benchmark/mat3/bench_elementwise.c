// Mat3 elementwise benchmark: add, in-place add, axpy, and batch=1 broadcast.
//
// Usage: bin/benchmark/mat3/bench_elementwise [batch] [n] [iters]
#include "elementwise.h"
#include "rng.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void fill3(Mat3 *m, Rng *rng) {
  for (uint32_t b = 0; b < m->batch; ++b) {
    float *slice = m->data + (size_t)b * m->batch_stride;
    for (uint32_t i = 0; i < m->rows; ++i) {
      float *row = slice + (size_t)i * m->row_stride;
      for (uint32_t j = 0; j < m->cols; ++j)
        row[(size_t)j * m->col_stride] = rng_f(rng);
    }
  }
}

int main(int argc, char **argv) {
  uint32_t B = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 64;
  uint32_t n = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 10) : 512;
  int iters = argc > 3 ? atoi(argv[3]) : 5;
  size_t elems = (size_t)B * n * n;

  float *a = (float *)malloc(elems * sizeof(float));
  float *b = (float *)malloc(elems * sizeof(float));
  float *b1 = (float *)malloc((size_t)n * n * sizeof(float));
  float *c = (float *)malloc(elems * sizeof(float));
  if (!a || !b || !b1 || !c)
    return 1;

  Rng rng = {0};
  Mat3 A = {B, n, n, n * n, n, 1, a};
  Mat3 Bm = {B, n, n, n * n, n, 1, b};
  Mat3 B1 = {1, n, n, n * n, n, 1, b1};
  Mat3 C = {B, n, n, n * n, n, 1, c};
  fill3(&A, &rng);
  fill3(&Bm, &rng);
  fill3(&B1, &rng);

#define RUN_EW(name, bytes_per_elem, expr)                                     \
  do {                                                                         \
    expr;                                                                      \
    double best = 1e30;                                                        \
    for (int r = 0; r < iters; ++r) {                                          \
      double t0 = now_ms();                                                    \
      expr;                                                                    \
      double dt = now_ms() - t0;                                               \
      if (dt < best)                                                           \
        best = dt;                                                             \
    }                                                                          \
    printf("%-18s %8.3f ms %7.2f GB/s\n", name, best,                          \
           (double)(bytes_per_elem) * elems / best / 1e6);                     \
  } while (0)

  printf("libmat Mat3 elementwise shape=[%u,%u,%u] iters=%d threads=%u\n", B, n,
         n, iters, mat2GetNumThreads());
  RUN_EW("add", 12, addMat3(&C, &A, &Bm));
  RUN_EW("add inplace", 12, addMat3InPlace(&A, &Bm));
  RUN_EW("axpy", 12, axpyMat3(&A, 1.25f, &Bm));
  RUN_EW("add bcast B[1]", 8, addMat3(&C, &A, &B1));

#undef RUN_EW

  free(a);
  free(b);
  free(b1);
  free(c);
  return 0;
}
