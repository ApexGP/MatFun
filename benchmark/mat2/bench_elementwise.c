// Elementwise benchmark: add, in-place add, and axpy. All three move about
// 12 bytes per element (two reads + one write), so the reported throughput is
// a practical DRAM-bandwidth check.
//
// Usage: bin/benchmark/mat2/bench_elementwise [n] [iters]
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

static void fill(Mat2 *m, Rng *rng) {
  for (uint32_t i = 0; i < m->rows; ++i) {
    float *row = m->data + (size_t)i * m->row_stride;
    for (uint32_t j = 0; j < m->cols; ++j)
      row[(size_t)j * m->col_stride] = rng_f(rng);
  }
}

int main(int argc, char **argv) {
  uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 2048;
  int iters = argc > 2 ? atoi(argv[2]) : 5;
  size_t elems = (size_t)n * n;

  float *a = malloc(elems * sizeof(float));
  float *b = malloc(elems * sizeof(float));
  float *c = malloc(elems * sizeof(float));
  if (!a || !b || !c)
    return 1;

  Rng rng = {0};
  Mat2 A = {n, n, n, 1, a};
  Mat2 B = {n, n, n, 1, b};
  Mat2 C = {n, n, n, 1, c};
  fill(&A, &rng);
  fill(&B, &rng);
  fill(&C, &rng);

#define RUN(name, expr)                                                        \
  do {                                                                         \
    expr; /* warmup */                                                         \
    double best = 1e30;                                                        \
    for (int r = 0; r < iters; ++r) {                                          \
      double t0 = now_ms();                                                    \
      expr;                                                                    \
      double dt = now_ms() - t0;                                               \
      if (dt < best)                                                           \
        best = dt;                                                             \
    }                                                                          \
    printf("%-12s %9.3f ms %7.2f GB/s\n", name, best,                          \
           12.0 * elems / best / 1e6);                                         \
  } while (0)

  printf("libmat elementwise n=%u iters=%d\n", n, iters);
  RUN("add", addMat2(&C, &A, &B));
  RUN("add inplace", addMat2InPlace(&A, &B));
  RUN("axpy", axpyMat2(&A, 1.25f, &B));

#undef RUN

  free(a);
  free(b);
  free(c);
  return 0;
}
