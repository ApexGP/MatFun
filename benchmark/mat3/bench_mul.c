// Mat3 batched GEMM benchmark: covers all three adaptive parallel regimes
// (multi-head attention, broadcast-weight batched linear, few-batch / large
// slice GEMM).
//
// Usage: bin/benchmark/mat3/bench_mul [iters]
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

static void bench_bmm(const char *label, uint32_t B, uint32_t M, uint32_t N,
                      uint32_t K, int bcast_b, int iters, Rng *rng) {
  uint32_t bb = bcast_b ? 1 : B;
  float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
  float *b = (float *)malloc((size_t)bb * K * N * sizeof(float));
  float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
  if (!a || !b || !c)
    exit(1);

  Mat3 A = {B, M, K, M * K, K, 1, a};
  Mat3 Bm = {bb, K, N, K * N, N, 1, b};
  Mat3 C = {B, M, N, M * N, N, 1, c};
  fill3(&A, rng);
  fill3(&Bm, rng);

  // Warmup
  mulMat3(&C, &A, &Bm);

  double best = 1e30;
  for (int r = 0; r < iters; ++r) {
    double t0 = now_ms();
    mulMat3(&C, &A, &Bm);
    double dt = now_ms() - t0;
    if (dt < best)
      best = dt;
  }
  double flop = 2.0 * (double)B * M * N * K;
  printf("%-32s %8.3f ms %7.2f GFLOP/s\n", label, best, flop / best / 1e6);

  free(a);
  free(b);
  free(c);
}

int main(int argc, char **argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 5;
  Rng rng = {0};

  printf("libmat Mat3 GEMM iters=%d threads=%u\n", iters, mat2GetNumThreads());
  bench_bmm("BMM [64, 128, 128] x [64,64]", 64, 128, 128, 64, 0, iters, &rng);
  bench_bmm("BMM [32, 256, 256] x [32,64]", 32, 256, 256, 64, 0, iters, &rng);
  bench_bmm("Linear [32, 64, 1024] x W[1]", 32, 64, 1024, 1024, 1, iters, &rng);
  bench_bmm("Large [3, 1024, 1024] x [3]", 3, 1024, 1024, 1024, 0, iters, &rng);
  return 0;
}
