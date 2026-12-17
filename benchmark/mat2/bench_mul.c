// GEMM shape benchmark. Measures the kernel paths of libmat for a square
// problem: row-major, transposed layouts, and the fused epilogue.
//
// Usage: bin/benchmark/mat2/bench_mul [n] [iters]
#include "mul.h"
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
  uint32_t n = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 1024;
  int iters = argc > 2 ? atoi(argv[2]) : 5;
  size_t elems = (size_t)n * n;

  float *a = malloc(elems * sizeof(float));
  float *b = malloc(elems * sizeof(float));
  float *bt_store = malloc(elems * sizeof(float));
  float *at_store = malloc(elems * sizeof(float));
  float *c = malloc(elems * sizeof(float));
  float *d = malloc(elems * sizeof(float));
  if (!a || !b || !bt_store || !at_store || !c || !d)
    return 1;

  Rng rng = {0};
  Mat2 A = {n, n, n, 1, a};
  Mat2 B = {n, n, n, 1, b};
  Mat2 BtStore = {n, n, n, 1, bt_store};
  Mat2 AtStore = {n, n, n, 1, at_store};
  Mat2 C = {n, n, n, 1, c};
  Mat2 D = {n, n, n, 1, d};
  fill(&A, &rng);
  fill(&B, &rng);
  fill(&BtStore, &rng);
  fill(&AtStore, &rng);
  fill(&D, &rng);
  Mat2 BT = transposeMat2(&BtStore);
  Mat2 AT = transposeMat2(&AtStore);

  double flop = 2.0 * n * n * n;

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
    printf("%-22s %9.3f ms %7.2f GFLOP/s\n", name, best, flop / best / 1e6);   \
  } while (0)

  printf("libmat GEMM n=%u iters=%d\n", n, iters);
  RUN("A * B", mulMat2(&C, &A, &B));
  RUN("A * B^T", mulMat2(&C, &A, &BT));
  RUN("A^T * B", mulMat2(&C, &AT, &B));
  RUN("A^T * B^T", mulMat2(&C, &AT, &BT));
  RUN("gemm fused beta=1", gemmMat2(&C, &A, &B, 1.0f, &D, 1.0f));

#undef RUN

  free(a);
  free(b);
  free(bt_store);
  free(at_store);
  free(c);
  free(d);
  return 0;
}
