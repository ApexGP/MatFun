#include "elementwise.h"
#include "mul.h"
#include "rng.h"
#include "utils.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
typedef HANDLE test_thread_t;
#define TEST_THREAD_RET unsigned __stdcall
#define TEST_THREAD_RETURN return 0
static int test_thread_create(test_thread_t *t, unsigned(__stdcall *fn)(void *),
                              void *arg) {
  uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
  if (h == 0)
    return -1;
  *t = (HANDLE)h;
  return 0;
}
static void test_thread_join(test_thread_t t) {
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
}
#else
#include <pthread.h>
typedef pthread_t test_thread_t;
#define TEST_THREAD_RET void *
#define TEST_THREAD_RETURN return NULL
static int test_thread_create(test_thread_t *t, void *(*fn)(void *),
                              void *arg) {
  return pthread_create(t, NULL, fn, arg);
}
static void test_thread_join(test_thread_t t) {
  pthread_join(t, NULL);
}
#endif

static int g_failures = 0;

static void check_fail(const char *msg, float got, float exp, uint32_t b,
                       uint32_t i, uint32_t j) {
  fprintf(stderr, "FAIL [%s] at (%u,%u,%u): got=%.6f exp=%.6f diff=%.6e\n", msg,
          b, i, j, got, exp, fabsf(got - exp));
  ++g_failures;
}

static float get3(const Mat3 *m, uint32_t b, uint32_t i, uint32_t j) {
  return m->data[(size_t)b * m->batch_stride + (size_t)i * m->row_stride +
                 (size_t)j * m->col_stride];
}

static void set3(Mat3 *m, uint32_t b, uint32_t i, uint32_t j, float v) {
  m->data[(size_t)b * m->batch_stride + (size_t)i * m->row_stride +
          (size_t)j * m->col_stride] = v;
}

static void fill_rand3(Mat3 *m, Rng *rng) {
  for (uint32_t b = 0; b < m->batch; ++b)
    for (uint32_t i = 0; i < m->rows; ++i)
      for (uint32_t j = 0; j < m->cols; ++j)
        set3(m, b, i, j, rng_f(rng) * 2.0f - 1.0f);
}

static void ref_gemm3(double *ref, const Mat3 *A, const Mat3 *B, float alpha,
                      const Mat3 *D, float beta, uint32_t batch, uint32_t M,
                      uint32_t N, uint32_t K) {
  for (uint32_t b = 0; b < batch; ++b) {
    uint32_t ba = A->batch == 1 ? 0 : b;
    uint32_t bb = B->batch == 1 ? 0 : b;
    uint32_t bd = (D && D->batch == 1) ? 0 : b;
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        double acc = 0.0;
        if (alpha != 0.0f) {
          for (uint32_t k = 0; k < K; ++k)
            acc += (double)get3(A, ba, i, k) * (double)get3(B, bb, k, j);
          acc *= (double)alpha;
        }
        if (D && beta != 0.0f)
          acc += (double)beta * (double)get3(D, bd, i, j);
        ref[((size_t)b * M + i) * N + j] = acc;
      }
    }
  }
}

static void test_views(void) {
  const uint32_t B = 3, M = 4, N = 5;
  float buf[3 * 4 * 5];
  for (uint32_t idx = 0; idx < B * M * N; ++idx)
    buf[idx] = (float)idx;

  Mat3 X = {B, M, N, M * N, N, 1, buf};

  // sliceMat3
  for (uint32_t b = 0; b < B; ++b) {
    Mat2 s = sliceMat3(&X, b);
    if (s.rows != M || s.cols != N || s.row_stride != N || s.col_stride != 1) {
      check_fail("sliceMat3_meta", (float)s.rows, (float)M, b, 0, 0);
      return;
    }
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = s.data[(size_t)i * s.row_stride + (size_t)j * s.col_stride];
        float exp = get3(&X, b, i, j);
        if (got != exp)
          check_fail("sliceMat3_val", got, exp, b, i, j);
      }
    }
  }

  // transposeMat3
  Mat3 XT = transposeMat3(&X);
  for (uint32_t b = 0; b < B; ++b)
    for (uint32_t i = 0; i < N; ++i)
      for (uint32_t j = 0; j < M; ++j)
        if (get3(&XT, b, i, j) != get3(&X, b, j, i))
          check_fail("transposeMat3", get3(&XT, b, i, j), get3(&X, b, j, i), b,
                     i, j);

  // All 6 axis permutations
  const uint32_t perms[6][3] = {
      {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
  };
  for (int p = 0; p < 6; ++p) {
    uint32_t d0 = perms[p][0], d1 = perms[p][1], d2 = perms[p][2];
    Mat3 P = permuteMat3(&X, d0, d1, d2);
    for (uint32_t i0 = 0; i0 < P.batch; ++i0) {
      for (uint32_t i1 = 0; i1 < P.rows; ++i1) {
        for (uint32_t i2 = 0; i2 < P.cols; ++i2) {
          uint32_t src[3];
          src[d0] = i0;
          src[d1] = i1;
          src[d2] = i2;
          float got = get3(&P, i0, i1, i2);
          float exp = get3(&X, src[0], src[1], src[2]);
          if (got != exp)
            check_fail("permuteMat3", got, exp, i0, i1, i2);
        }
      }
    }
  }
}

static void verify_gemm3_case(const char *name, uint32_t batch, uint32_t M,
                              uint32_t N, uint32_t K, uint32_t ba, uint32_t bb,
                              uint32_t bd, int transA, int transB, int transC,
                              int transD, int d_mode, float alpha, float beta,
                              Rng *rng) {
  const uint32_t row_pad = 5;
  const uint32_t batch_pad = 13;

  uint32_t a_rows = transA ? K : M;
  uint32_t a_cols = transA ? M : K;
  uint32_t a_rs = a_cols + row_pad;
  uint32_t a_bs = a_rows * a_rs + batch_pad;
  float *a_buf = (float *)calloc((size_t)(ba + 1) * a_bs + 1, sizeof(float));

  uint32_t b_rows = transB ? N : K;
  uint32_t b_cols = transB ? K : N;
  uint32_t b_rs = b_cols + row_pad;
  uint32_t b_bs = b_rows * b_rs + batch_pad;
  float *b_buf = (float *)calloc((size_t)(bb + 1) * b_bs + 1, sizeof(float));

  uint32_t c_rows = transC ? N : M;
  uint32_t c_cols = transC ? M : N;
  uint32_t c_rs = c_cols + row_pad;
  uint32_t c_bs = c_rows * c_rs + batch_pad;
  size_t c_total = (size_t)(batch + 1) * c_bs + 1;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  const float SENTINEL = 54321.125f;
  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  uint32_t d_rows = transD ? N : M;
  uint32_t d_cols = transD ? M : N;
  uint32_t d_rs = d_cols + row_pad;
  uint32_t d_bs = d_rows * d_rs + batch_pad;
  float *d_buf = (float *)calloc((size_t)(bd + 1) * d_bs + 1, sizeof(float));

  Mat3 A_base = {ba, a_rows, a_cols, a_bs, a_rs, 1, a_buf};
  Mat3 B_base = {bb, b_rows, b_cols, b_bs, b_rs, 1, b_buf};
  Mat3 C_base = {batch, c_rows, c_cols, c_bs, c_rs, 1, c_buf};
  Mat3 D_base = {bd, d_rows, d_cols, d_bs, d_rs, 1, d_buf};

  fill_rand3(&A_base, rng);
  fill_rand3(&B_base, rng);
  fill_rand3(&D_base, rng);

  Mat3 A = transA ? transposeMat3(&A_base) : A_base;
  Mat3 B = transB ? transposeMat3(&B_base) : B_base;
  Mat3 C = transC ? transposeMat3(&C_base) : C_base;
  Mat3 D = transD ? transposeMat3(&D_base) : D_base;

  if (d_mode == 2) {
    fill_rand3(&C, rng);
  } else if (beta == 0.0f) {
    for (uint32_t b = 0; b < batch; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          set3(&C, b, i, j, NAN);
  }

  if (alpha == 0.0f) {
    for (uint32_t b = 0; b < ba; ++b)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t k = 0; k < K; ++k)
          set3(&A, b, i, k, NAN);
    for (uint32_t b = 0; b < bb; ++b)
      for (uint32_t k = 0; k < K; ++k)
        for (uint32_t j = 0; j < N; ++j)
          set3(&B, b, k, j, NAN);
  }

  const Mat3 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  double *ref = (double *)calloc((size_t)batch * M * N + 1, sizeof(double));
  ref_gemm3(ref, &A, &B, alpha, D_ptr, beta, batch, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat3(&C, &A, &B);
  else
    gemmMat3(&C, &A, &B, alpha, D_ptr, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f));
  int local_err = 0;
  for (uint32_t b = 0; b < batch && local_err < 3; ++b) {
    for (uint32_t i = 0; i < M && local_err < 3; ++i) {
      for (uint32_t j = 0; j < N && local_err < 3; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (isnan(got) || fabsf(got - exp) > tol) {
          check_fail(name, got, exp, b, i, j);
          ++local_err;
        }
      }
    }
  }

  // Verify row and batch padding sentinels remain untouched.
  for (uint32_t b = 0; b < batch; ++b) {
    for (uint32_t i = 0; i < c_rows; ++i) {
      for (uint32_t j = c_cols; j < c_rs; ++j) {
        if (c_buf[(size_t)b * c_bs + (size_t)i * c_rs + j] != SENTINEL) {
          check_fail("row_pad_corrupt",
                     c_buf[(size_t)b * c_bs + (size_t)i * c_rs + j], SENTINEL,
                     b, i, j);
          goto done;
        }
      }
    }
    for (uint32_t p = c_rows * c_rs; p < c_bs; ++p) {
      if (c_buf[(size_t)b * c_bs + p] != SENTINEL) {
        check_fail("batch_pad_corrupt", c_buf[(size_t)b * c_bs + p], SENTINEL,
                   b, p, 0);
        goto done;
      }
    }
  }

done:
  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_permuted_gemm3(Rng *rng) {
  // Test GEMM where row_stride != 1 AND col_stride != 1 (batch axis is
  // innermost after permuteMat3(2, 0, 1)).
  const uint32_t B = 7, M = 17, N = 19, K = 23;
  float *a_buf = (float *)malloc((size_t)M * K * B * sizeof(float));
  float *b_buf = (float *)malloc((size_t)K * N * B * sizeof(float));
  float *c_buf = (float *)calloc((size_t)M * N * B, sizeof(float));
  float *d_buf = (float *)malloc((size_t)M * N * B * sizeof(float));

  Mat3 A_raw = {M, K, B, K * B, B, 1, a_buf};
  Mat3 B_raw = {K, N, B, N * B, B, 1, b_buf};
  Mat3 C_raw = {M, N, B, N * B, B, 1, c_buf};
  Mat3 D_raw = {M, N, B, N * B, B, 1, d_buf};
  fill_rand3(&A_raw, rng);
  fill_rand3(&B_raw, rng);
  fill_rand3(&D_raw, rng);

  // Permute (2, 0, 1): [M, K, B] -> [B, M, K] with strides [1, K*B, B].
  Mat3 A = permuteMat3(&A_raw, 2, 0, 1);
  Mat3 Bv = permuteMat3(&B_raw, 2, 0, 1);
  Mat3 C = permuteMat3(&C_raw, 2, 0, 1);
  Mat3 D = permuteMat3(&D_raw, 2, 0, 1);

  double *ref = (double *)calloc((size_t)B * M * N, sizeof(double));
  ref_gemm3(ref, &A, &Bv, 1.25f, &D, -0.5f, B, M, N, K);
  gemmMat3(&C, &A, &Bv, 1.25f, &D, -0.5f);

  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float got = get3(&C, b, i, j);
        float exp = (float)ref[((size_t)b * M + i) * N + j];
        if (fabsf(got - exp) > 1e-3f)
          check_fail("permuted_gemm3", got, exp, b, i, j);
      }
    }
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_elementwise3(Rng *rng) {
  uint32_t dims[][3] = {
      {0, 5, 5},  {3, 0, 5},    {3, 5, 0},      {1, 1, 1},
      {5, 7, 19}, {17, 13, 35}, {32, 129, 131},
  };
  for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
    uint32_t B = dims[t][0], M = dims[t][1], N = dims[t][2];
    uint32_t rs = N + 3;
    uint32_t bs = M * rs + 7;
    size_t sz = (size_t)(B + 1) * bs + 1;

    float *a = (float *)calloc(sz, sizeof(float));
    float *b = (float *)calloc(sz, sizeof(float));
    float *b1 = (float *)calloc((size_t)bs + 1, sizeof(float));
    float *c = (float *)calloc(sz, sizeof(float));
    Mat3 A = {B, M, N, bs, rs, 1, a};
    Mat3 Bm = {B, M, N, bs, rs, 1, b};
    Mat3 B1 = {1, M, N, bs, rs, 1, b1};
    Mat3 C = {B, M, N, bs, rs, 1, c};
    fill_rand3(&A, rng);
    fill_rand3(&Bm, rng);
    fill_rand3(&B1, rng);

    // C = A + Bm
    addMat3(&C, &A, &Bm);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (fabsf(get3(&C, k, i, j) -
                    (get3(&A, k, i, j) + get3(&Bm, k, i, j))) > 1e-6f) {
            check_fail("addMat3", get3(&C, k, i, j),
                       get3(&A, k, i, j) + get3(&Bm, k, i, j), k, i, j);
            goto next_case;
          }

    // Broadcast C = A + B1 (B1.batch == 1)
    addMat3(&C, &A, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j)
          if (fabsf(get3(&C, k, i, j) -
                    (get3(&A, k, i, j) + get3(&B1, 0, i, j))) > 1e-6f) {
            check_fail("addMat3_bcast", get3(&C, k, i, j),
                       get3(&A, k, i, j) + get3(&B1, 0, i, j), k, i, j);
            goto next_case;
          }

    // In-place A += B1 (broadcast)
    float *a_copy = (float *)malloc(sz * sizeof(float));
    memcpy(a_copy, a, sz * sizeof(float));
    addMat3InPlace(&A, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp =
              a_copy[(size_t)k * bs + (size_t)i * rs + j] + get3(&B1, 0, i, j);
          if (fabsf(get3(&A, k, i, j) - exp) > 1e-6f) {
            check_fail("addMat3InPlace_bcast", get3(&A, k, i, j), exp, k, i, j);
            free(a_copy);
            goto next_case;
          }
        }

    // axpyMat3 with broadcast
    memcpy(a_copy, a, sz * sizeof(float));
    axpyMat3(&A, -1.25f, &B1);
    for (uint32_t k = 0; k < B; ++k)
      for (uint32_t i = 0; i < M; ++i)
        for (uint32_t j = 0; j < N; ++j) {
          float exp = a_copy[(size_t)k * bs + (size_t)i * rs + j] -
                      1.25f * get3(&B1, 0, i, j);
          if (fabsf(get3(&A, k, i, j) - exp) > 1e-5f) {
            check_fail("axpyMat3_bcast", get3(&A, k, i, j), exp, k, i, j);
            free(a_copy);
            goto next_case;
          }
        }
    free(a_copy);

    // Transposed / permuted elementwise
    if (B > 0 && M > 0 && N > 0 && B * M * N <= 8192) {
      Mat3 AP = permuteMat3(&A, 2, 0, 1);
      Mat3 BP = permuteMat3(&Bm, 2, 0, 1);
      Mat3 CP = permuteMat3(&C, 2, 0, 1);
      addMat3(&CP, &AP, &BP);
      for (uint32_t k = 0; k < CP.batch; ++k)
        for (uint32_t i = 0; i < CP.rows; ++i)
          for (uint32_t j = 0; j < CP.cols; ++j)
            if (fabsf(get3(&CP, k, i, j) -
                      (get3(&AP, k, i, j) + get3(&BP, k, i, j))) > 1e-6f) {
              check_fail("addMat3_perm", get3(&CP, k, i, j),
                         get3(&AP, k, i, j) + get3(&BP, k, i, j), k, i, j);
              goto next_case;
            }
    }

  next_case:
    free(a);
    free(b);
    free(b1);
    free(c);
  }
}

typedef struct {
  int tid;
  int errors;
} Concurrent3Arg;

static TEST_THREAD_RET concurrent3_worker(void *arg) {
  Concurrent3Arg *ca = (Concurrent3Arg *)arg;
  Rng rng;
  rng_seed(&rng, 0xCAFEBABEULL + (uint64_t)ca->tid * 313ULL);
  const uint32_t B = 12, M = 33, N = 37, K = 41;
  float *a = (float *)malloc((size_t)B * M * K * sizeof(float));
  float *b = (float *)malloc((size_t)B * K * N * sizeof(float));
  float *b1 = (float *)malloc((size_t)K * N * sizeof(float));
  float *c = (float *)malloc((size_t)B * M * N * sizeof(float));
  float *d = (float *)malloc((size_t)M * N * sizeof(float));

  Mat3 A = {B, M, K, M * K, K, 1, a};
  Mat3 Bm = {B, K, N, K * N, N, 1, b};
  Mat3 B1 = {1, K, N, K * N, N, 1, b1};
  Mat3 C = {B, M, N, M * N, N, 1, c};
  Mat3 D1 = {1, M, N, M * N, N, 1, d};
  fill_rand3(&A, &rng);
  fill_rand3(&Bm, &rng);
  fill_rand3(&B1, &rng);
  fill_rand3(&D1, &rng);

  const Mat3 *B_use = (ca->tid % 2 == 0) ? &B1 : &Bm;
  double *ref = (double *)malloc((size_t)B * M * N * sizeof(double));
  ref_gemm3(ref, &A, B_use, 1.5f, &D1, -0.25f, B, M, N, K);

  for (int iter = 0; iter < 12; ++iter) {
    gemmMat3(&C, &A, B_use, 1.5f, &D1, -0.25f);
    for (uint32_t k = 0; k < B; k += 3)
      for (uint32_t i = 0; i < M; i += 5)
        for (uint32_t j = 0; j < N; j += 7) {
          float got = get3(&C, k, i, j);
          float exp = (float)ref[((size_t)k * M + i) * N + j];
          if (fabsf(got - exp) > 1e-3f)
            ++ca->errors;
        }
  }

  free(a);
  free(b);
  free(b1);
  free(c);
  free(d);
  free(ref);
  TEST_THREAD_RETURN;
}

int main(void) {
  Rng rng;
  rng_seed(&rng, 2026);

  // 1. Views & axis permutations
  test_views();

  // 2. Zero dims & single-batch delegation
  verify_gemm3_case("zero_B", 0, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_M", 3, 0, 5, 5, 3, 3, 3, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_N", 3, 5, 0, 5, 3, 3, 3, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                    &rng);
  verify_gemm3_case("zero_K", 4, 9, 11, 0, 4, 4, 1, 0, 0, 0, 0, 1, 1.0f, 2.0f,
                    &rng);
  verify_gemm3_case("batch_1", 1, 17, 25, 19, 1, 1, 1, 0, 1, 0, 0, 1, 1.25f,
                    -0.5f, &rng);

  // 3. Mode 1: broadcast B (B->batch == 1)
  verify_gemm3_case("bcastB_NN", 24, 17, 131, 97, 24, 1, 1, 0, 0, 0, 0, 1, 1.0f,
                    0.5f, &rng);
  verify_gemm3_case("bcastB_NT_transC", 16, 13, 29, 31, 16, 1, 16, 0, 1, 1, 0,
                    2, -1.5f, 0.75f, &rng);
  verify_gemm3_case("bcastAB", 12, 11, 15, 19, 1, 1, 12, 1, 1, 0, 1, 1, 0.75f,
                    1.25f, &rng);

  // 4. Mode 2: batch-parallel (many slices)
  verify_gemm3_case("batchPar_NN", 28, 65, 53, 47, 28, 28, 28, 0, 0, 0, 0, 0,
                    1.0f, 0.0f, &rng);
  verify_gemm3_case("batchPar_TT_bcastA_D", 20, 37, 41, 33, 1, 20, 1, 1, 1, 0,
                    1, 1, 1.5f, -0.5f, &rng);
  verify_gemm3_case("batchPar_inplace_transC", 18, 25, 29, 27, 18, 18, 18, 0, 1,
                    1, 1, 2, 0.5f, 1.5f, &rng);

  // 5. Mode 3: few batches of large matrices (intra-slice parallel)
  verify_gemm3_case("largeSlice_2", 2, 265, 277, 263, 2, 2, 1, 0, 1, 0, 0, 1,
                    1.0f, -0.5f, &rng);

  // 6. alpha == 0 & NaN protection
  verify_gemm3_case("alpha0_bcastD", 16, 21, 23, 19, 16, 16, 1, 0, 0, 0, 1, 1,
                    0.0f, 2.5f, &rng);
  verify_gemm3_case("alpha0_inplace", 16, 21, 23, 19, 16, 16, 16, 0, 0, 1, 1, 2,
                    0.0f, -1.5f, &rng);
  verify_gemm3_case("alpha0_beta0", 12, 19, 23, 17, 12, 12, 12, 0, 0, 1, 0, 0,
                    0.0f, 0.0f, &rng);

  // 7. Arbitrary axis permutation GEMM (row_stride != 1 && col_stride != 1)
  test_permuted_gemm3(&rng);

  // 8. 3D elementwise
  test_elementwise3(&rng);

  // 9. Concurrent multi-caller reentrancy
  test_thread_t tids[6];
  int created[6] = {0};
  Concurrent3Arg args[6];
  for (int i = 0; i < 6; ++i) {
    args[i].tid = i;
    args[i].errors = 0;
    if (test_thread_create(&tids[i], concurrent3_worker, &args[i]) == 0) {
      created[i] = 1;
    } else {
      fprintf(stderr, "FAIL [concurrent3_worker]: thread %d create failed\n",
              i);
      ++g_failures;
    }
  }
  for (int i = 0; i < 6; ++i) {
    if (created[i])
      test_thread_join(tids[i]);
    g_failures += args[i].errors;
  }

  if (g_failures == 0) {
    printf("ALL MAT3 TESTS PASSED (default threads=%u)\n", mat2GetNumThreads());
    return 0;
  }
  fprintf(stderr, "MAT3 TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
