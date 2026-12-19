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

static void test_set_env(const char *name, const char *val) {
#if defined(_WIN32)
  _putenv_s(name, val ? val : "");
#else
  if (val)
    setenv(name, val, 1);
  else
    unsetenv(name);
#endif
}

static int g_failures = 0;

static void check_fail(const char *msg, float got, float exp, uint32_t i,
                       uint32_t j) {
  fprintf(stderr, "FAIL [%s] at (%u,%u): got=%.6f exp=%.6f diff=%.6e\n", msg, i,
          j, got, exp, fabsf(got - exp));
  ++g_failures;
}

static float get_elem(const Mat2 *m, uint32_t i, uint32_t j) {
  return m->data[(size_t)i * m->row_stride + (size_t)j * m->col_stride];
}

static void set_elem(Mat2 *m, uint32_t i, uint32_t j, float v) {
  m->data[(size_t)i * m->row_stride + (size_t)j * m->col_stride] = v;
}

static void fill_rand(Mat2 *m, Rng *rng) {
  for (uint32_t i = 0; i < m->rows; ++i)
    for (uint32_t j = 0; j < m->cols; ++j)
      set_elem(m, i, j, rng_f(rng) * 2.0f - 1.0f);
}

static void ref_gemm(double *ref, const Mat2 *A, const Mat2 *B, float alpha,
                     const Mat2 *D, float beta, uint32_t M, uint32_t N,
                     uint32_t K) {
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      double acc = 0.0;
      if (alpha != 0.0f) {
        for (uint32_t k = 0; k < K; ++k)
          acc += (double)get_elem(A, i, k) * (double)get_elem(B, k, j);
        acc *= (double)alpha;
      }
      if (D && beta != 0.0f)
        acc += (double)beta * (double)get_elem(D, i, j);
      ref[(size_t)i * N + j] = acc;
    }
  }
}

static void verify_gemm_case(const char *name, uint32_t M, uint32_t N,
                             uint32_t K, int transA, int transB, int transC,
                             int transD, int d_mode, float alpha, float beta,
                             Rng *rng) {
  const uint32_t pad = 7;

  uint32_t a_s_rows = transA ? K : M;
  uint32_t a_s_cols = transA ? M : K;
  uint32_t a_stride = a_s_cols + pad;
  float *a_buf =
      (float *)calloc((size_t)(a_s_rows + 1) * a_stride + 1, sizeof(float));

  uint32_t b_s_rows = transB ? N : K;
  uint32_t b_s_cols = transB ? K : N;
  uint32_t b_stride = b_s_cols + pad;
  float *b_buf =
      (float *)calloc((size_t)(b_s_rows + 1) * b_stride + 1, sizeof(float));

  uint32_t c_s_rows = transC ? N : M;
  uint32_t c_s_cols = transC ? M : N;
  uint32_t c_stride = c_s_cols + pad;
  size_t c_total = (size_t)(c_s_rows + 1) * c_stride + 1;
  float *c_buf = (float *)malloc(c_total * sizeof(float));
  const float SENTINEL = 12345.625f;
  for (size_t idx = 0; idx < c_total; ++idx)
    c_buf[idx] = SENTINEL;

  uint32_t d_s_rows = transD ? N : M;
  uint32_t d_s_cols = transD ? M : N;
  uint32_t d_stride = d_s_cols + pad;
  float *d_buf =
      (float *)calloc((size_t)(d_s_rows + 1) * d_stride + 1, sizeof(float));

  Mat2 A_base = {a_s_rows, a_s_cols, a_stride, 1, a_buf};
  Mat2 B_base = {b_s_rows, b_s_cols, b_stride, 1, b_buf};
  Mat2 C_base = {c_s_rows, c_s_cols, c_stride, 1, c_buf};
  Mat2 D_base = {d_s_rows, d_s_cols, d_stride, 1, d_buf};

  fill_rand(&A_base, rng);
  fill_rand(&B_base, rng);
  fill_rand(&D_base, rng);

  Mat2 A = transA ? transposeMat2(&A_base) : A_base;
  Mat2 B = transB ? transposeMat2(&B_base) : B_base;
  Mat2 C = transC ? transposeMat2(&C_base) : C_base;
  Mat2 D = transD ? transposeMat2(&D_base) : D_base;

  if (d_mode == 2) {
    fill_rand(&C, rng);
  } else if (beta == 0.0f) {
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        set_elem(&C, i, j, NAN);
  }

  if (alpha == 0.0f) {
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t k = 0; k < K; ++k)
        set_elem(&A, i, k, NAN);
    for (uint32_t k = 0; k < K; ++k)
      for (uint32_t j = 0; j < N; ++j)
        set_elem(&B, k, j, NAN);
  }

  const Mat2 *D_ptr = (d_mode == 0) ? NULL : (d_mode == 2 ? &C : &D);

  double *ref = (double *)calloc((size_t)M * N + 1, sizeof(double));
  ref_gemm(ref, &A, &B, alpha, D_ptr, beta, M, N, K);

  if (alpha == 1.0f && d_mode == 0 && beta == 0.0f)
    mulMat2(&C, &A, &B);
  else
    gemmMat2(&C, &A, &B, alpha, D_ptr, beta);

  float tol = 1e-4f * (1.0f + sqrtf((float)K) * (fabsf(alpha) + 1.0f));
  int local_err = 0;
  for (uint32_t i = 0; i < M && local_err < 3; ++i) {
    for (uint32_t j = 0; j < N && local_err < 3; ++j) {
      float got = get_elem(&C, i, j);
      float exp = (float)ref[(size_t)i * N + j];
      if (isnan(got) || fabsf(got - exp) > tol) {
        check_fail(name, got, exp, i, j);
        ++local_err;
      }
    }
  }

  for (uint32_t i = 0; i < c_s_rows; ++i) {
    for (uint32_t j = c_s_cols; j < c_stride; ++j) {
      if (c_buf[(size_t)i * c_stride + j] != SENTINEL) {
        check_fail("padding_corrupt", c_buf[(size_t)i * c_stride + j], SENTINEL,
                   i, j);
        break;
      }
    }
  }

  free(a_buf);
  free(b_buf);
  free(c_buf);
  free(d_buf);
  free(ref);
}

static void test_elementwise(Rng *rng) {
  uint32_t dims[][2] = {
      {0, 5}, {5, 0}, {1, 1}, {3, 17}, {19, 33}, {64, 65}, {1025, 1025},
  };
  for (size_t t = 0; t < sizeof(dims) / sizeof(dims[0]); ++t) {
    uint32_t M = dims[t][0], N = dims[t][1];
    uint32_t stride = N + 5;
    size_t sz = (size_t)(M + 1) * stride + 1;
    float *a = (float *)calloc(sz, sizeof(float));
    float *b = (float *)calloc(sz, sizeof(float));
    float *c = (float *)calloc(sz, sizeof(float));
    Mat2 A = {M, N, stride, 1, a};
    Mat2 B = {M, N, stride, 1, b};
    Mat2 C = {M, N, stride, 1, c};
    fill_rand(&A, rng);
    fill_rand(&B, rng);

    addMat2(&C, &A, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = get_elem(&A, i, j) + get_elem(&B, i, j);
        if (fabsf(get_elem(&C, i, j) - exp) > 1e-6f) {
          check_fail("addMat2", get_elem(&C, i, j), exp, i, j);
          goto next_dim;
        }
      }
    }

    float *a_copy = (float *)malloc(sz * sizeof(float));
    memcpy(a_copy, a, sz * sizeof(float));
    addMat2InPlace(&A, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp = a_copy[(size_t)i * stride + j] + get_elem(&B, i, j);
        if (fabsf(get_elem(&A, i, j) - exp) > 1e-6f) {
          check_fail("addMat2InPlace", get_elem(&A, i, j), exp, i, j);
          free(a_copy);
          goto next_dim;
        }
      }
    }

    memcpy(a_copy, a, sz * sizeof(float));
    axpyMat2(&A, -1.75f, &B);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float exp =
            a_copy[(size_t)i * stride + j] + (-1.75f) * get_elem(&B, i, j);
        if (fabsf(get_elem(&A, i, j) - exp) > 1e-5f) {
          check_fail("axpyMat2", get_elem(&A, i, j), exp, i, j);
          free(a_copy);
          goto next_dim;
        }
      }
    }
    free(a_copy);

    if (M > 0 && N > 0 && M <= 100) {
      Mat2 AT = transposeMat2(&A);
      Mat2 BT = transposeMat2(&B);
      Mat2 CT = transposeMat2(&C);
      addMat2(&CT, &AT, &BT);
      for (uint32_t i = 0; i < CT.rows; ++i) {
        for (uint32_t j = 0; j < CT.cols; ++j) {
          float exp = get_elem(&AT, i, j) + get_elem(&BT, i, j);
          if (fabsf(get_elem(&CT, i, j) - exp) > 1e-6f) {
            check_fail("addMat2_trans", get_elem(&CT, i, j), exp, i, j);
            goto next_dim;
          }
        }
      }
    }
  next_dim:
    free(a);
    free(b);
    free(c);
  }
}

typedef struct {
  int tid;
  int errors;
} ConcurrentArg;

static TEST_THREAD_RET concurrent_worker(void *arg) {
  ConcurrentArg *ca = (ConcurrentArg *)arg;
  Rng rng;
  rng_seed(&rng, 0x12345678ULL + (uint64_t)ca->tid * 997ULL);
  const uint32_t N = 140;
  float *a = (float *)malloc((size_t)N * N * sizeof(float));
  float *b = (float *)malloc((size_t)N * N * sizeof(float));
  float *c = (float *)malloc((size_t)N * N * sizeof(float));
  float *d = (float *)malloc((size_t)N * N * sizeof(float));
  Mat2 A = {N, N, N, 1, a};
  Mat2 B = {N, N, N, 1, b};
  Mat2 C = {N, N, N, 1, c};
  Mat2 D = {N, N, N, 1, d};
  fill_rand(&A, &rng);
  fill_rand(&B, &rng);
  fill_rand(&D, &rng);

  double *ref = (double *)malloc((size_t)N * N * sizeof(double));
  ref_gemm(ref, &A, &B, 1.5f, &D, -0.5f, N, N, N);

  for (int iter = 0; iter < 15; ++iter) {
    gemmMat2(&C, &A, &B, 1.5f, &D, -0.5f);
    for (uint32_t i = 0; i < N; i += 7) {
      for (uint32_t j = 0; j < N; j += 11) {
        float got = get_elem(&C, i, j);
        float exp = (float)ref[(size_t)i * N + j];
        if (fabsf(got - exp) > 1e-3f)
          ++ca->errors;
      }
    }
  }
  free(a);
  free(b);
  free(c);
  free(d);
  free(ref);
  TEST_THREAD_RETURN;
}

int main(void) {
  Rng rng;
  rng_seed(&rng, 42);

  uint32_t shapes[][3] = {
      {0, 0, 0},    {0, 10, 5},   {10, 0, 5},      {5, 7, 0},       {1, 1, 1},
      {1, 13, 1},   {13, 1, 17},  {7, 11, 5},      {8, 12, 4},      {9, 13, 7},
      {15, 25, 17}, {33, 49, 65}, {129, 257, 259}, {391, 403, 275},
  };
  for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
    uint32_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
    verify_gemm_case("mul_NN", M, N, K, 0, 0, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_NT", M, N, K, 0, 1, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_TN", M, N, K, 1, 0, 0, 0, 0, 1.0f, 0.0f, &rng);
    verify_gemm_case("mul_TT", M, N, K, 1, 1, 0, 0, 0, 1.0f, 0.0f, &rng);
  }

  verify_gemm_case("transC_NT", 67, 83, 261, 0, 1, 1, 0, 0, 1.0f, 0.0f, &rng);
  verify_gemm_case("gemm_fused_D", 73, 97, 270, 0, 0, 0, 0, 1, 1.25f, -0.75f,
                   &rng);
  verify_gemm_case("gemm_fused_DT", 73, 97, 270, 1, 1, 0, 1, 1, -2.0f, 0.5f,
                   &rng);
  verify_gemm_case("gemm_inplace_DC", 73, 97, 270, 0, 1, 0, 0, 2, 0.5f, 1.5f,
                   &rng);
  verify_gemm_case("gemm_inplace_DC_transC", 45, 53, 260, 1, 0, 1, 1, 2, 1.5f,
                   0.25f, &rng);
  verify_gemm_case("gemm_alpha0_D", 50, 60, 40, 0, 0, 0, 1, 1, 0.0f, 2.0f,
                   &rng);
  verify_gemm_case("gemm_alpha0_DC", 50, 60, 40, 0, 0, 0, 0, 2, 0.0f, 2.0f,
                   &rng);
  verify_gemm_case("gemm_alpha0_beta0", 50, 60, 40, 0, 0, 1, 0, 0, 0.0f, 0.0f,
                   &rng);
  verify_gemm_case("gemm_beta0_nanC", 37, 43, 29, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                   &rng);

  mat2SetNumThreads(1);
  verify_gemm_case("threads_1", 131, 145, 263, 0, 1, 0, 0, 1, 1.0f, 1.0f, &rng);
  mat2SetNumThreads(4);
  verify_gemm_case("threads_4", 265, 277, 263, 1, 1, 1, 0, 1, 1.5f, -0.5f,
                   &rng);
  mat2SetNumThreads(0);
  verify_gemm_case("threads_auto", 397, 401, 271, 0, 0, 0, 0, 2, 1.0f, 1.0f,
                   &rng);

  test_elementwise(&rng);

  // Arbitrary double-non-1 strides (both inline and multi-threaded paths).
  {
    const float SENTINEL = 12345.625f;
    // 1) Multi-threaded arbitrary-stride GEMM: 96*112*96 = 1.03M > 512K.
    const uint32_t M = 96, N = 112, K = 96;
    const uint32_t rs = 3, cs = M * rs + 5;
    size_t cap_a = (size_t)M * rs + (size_t)K * (M * rs + 2) + 8;
    size_t cap_b = (size_t)K * 2 + (size_t)N * (K * 2 + 3) + 8;
    size_t cap_c = (size_t)M * rs + (size_t)N * cs + 8;
    float *ab = (float *)calloc(cap_a, sizeof(float));
    float *bb = (float *)calloc(cap_b, sizeof(float));
    float *cb = (float *)malloc(cap_c * sizeof(float));
    float *db = (float *)calloc(cap_c, sizeof(float));
    float *ref = (float *)calloc((size_t)M * N, sizeof(float));
    unsigned char *in_view = (unsigned char *)calloc(cap_c, 1);
    for (size_t idx = 0; idx < cap_c; ++idx)
      cb[idx] = SENTINEL;
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        in_view[(size_t)i * rs + (size_t)j * cs] = 1;

    Mat2 A = {M, K, rs, M * rs + 2, ab};
    Mat2 B = {K, N, 2, K * 2 + 3, bb};
    Mat2 C = {M, N, rs, cs, cb};
    Mat2 D = {M, N, rs, cs, db};
    fill_rand(&A, &rng);
    fill_rand(&B, &rng);
    fill_rand(&D, &rng);
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += (double)get_elem(&A, i, k) * (double)get_elem(&B, k, j);
        ref[(size_t)i * N + j] = (float)(1.25 * acc - 0.5 * get_elem(&D, i, j));
      }
    }
    gemmMat2(&C, &A, &B, 1.25f, &D, -0.5f);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        if (fabsf(get_elem(&C, i, j) - ref[(size_t)i * N + j]) > 1e-4f)
          check_fail("arbitrary_stride_gemm2_mt", get_elem(&C, i, j),
                     ref[(size_t)i * N + j], i, j);
    for (size_t idx = 0; idx < cap_c; ++idx)
      if (!in_view[idx] && cb[idx] != SENTINEL)
        check_fail("arbitrary_stride_gemm2_sentinel", cb[idx], SENTINEL,
                   (uint32_t)idx, 0);

    addMat2(&C, &D, &D);
    addMat2InPlace(&C, &D);
    axpyMat2(&C, -0.5f, &D);
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j)
        if (fabsf(get_elem(&C, i, j) - 2.5f * get_elem(&D, i, j)) > 1e-5f)
          check_fail("arbitrary_stride_ew2", get_elem(&C, i, j),
                     2.5f * get_elem(&D, i, j), i, j);
    for (size_t idx = 0; idx < cap_c; ++idx)
      if (!in_view[idx] && cb[idx] != SENTINEL)
        check_fail("arbitrary_stride_ew2_sentinel", cb[idx], SENTINEL,
                   (uint32_t)idx, 0);

    free(in_view);
    free(ab);
    free(bb);
    free(cb);
    free(db);
    free(ref);

    // 2) Multi-threaded arbitrary-stride EW: 768*768 = 589K > 512K.
    const uint32_t EM = 768, EN = 768;
    const uint32_t ers = 2, ecs = EM * ers + 3;
    size_t ecap = (size_t)EM * ers + (size_t)EN * ecs + 8;
    float *ec = (float *)malloc(ecap * sizeof(float));
    float *ed = (float *)calloc(ecap, sizeof(float));
    unsigned char *ein = (unsigned char *)calloc(ecap, 1);
    for (size_t idx = 0; idx < ecap; ++idx)
      ec[idx] = SENTINEL;
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j)
        ein[(size_t)i * ers + (size_t)j * ecs] = 1;
    Mat2 EC = {EM, EN, ers, ecs, ec};
    Mat2 ED = {EM, EN, ers, ecs, ed};
    fill_rand(&ED, &rng);
    addMat2(&EC, &ED, &ED);
    axpyMat2(&EC, 0.5f, &ED);
    for (uint32_t i = 0; i < EM; ++i)
      for (uint32_t j = 0; j < EN; ++j)
        if (fabsf(get_elem(&EC, i, j) - 2.5f * get_elem(&ED, i, j)) > 1e-5f)
          check_fail("arbitrary_stride_ew2_mt", get_elem(&EC, i, j),
                     2.5f * get_elem(&ED, i, j), i, j);
    for (size_t idx = 0; idx < ecap; ++idx)
      if (!ein[idx] && ec[idx] != SENTINEL)
        check_fail("arbitrary_stride_ew2_mt_sentinel", ec[idx], SENTINEL,
                   (uint32_t)idx, 0);
    free(ein);
    free(ec);
    free(ed);
  }

  // MAT2_NUM_THREADS env var + repeated thread-pool teardown/rebuild.
  {
    const char *prev_env = getenv("MAT2_NUM_THREADS");
    char *saved_env = NULL;
    if (prev_env) {
      size_t len = strlen(prev_env) + 1;
      saved_env = (char *)malloc(len);
      if (saved_env)
        memcpy(saved_env, prev_env, len);
    }

    test_set_env("MAT2_NUM_THREADS", "3");
    mat2SetNumThreads(0);
    if (mat2GetNumThreads() != 3u) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=3]: got=%u exp=3\n",
              mat2GetNumThreads());
      ++g_failures;
    }
    verify_gemm_case("env_threads_3", 128, 128, 128, 0, 0, 0, 0, 0, 1.0f, 0.0f,
                     &rng);
    if (mat2GetNumThreads() != 3u) {
      fprintf(stderr, "FAIL [env MAT2_NUM_THREADS=3 post-init]: got=%u exp=3\n",
              mat2GetNumThreads());
      ++g_failures;
    }

    const uint32_t seq[] = {2u, 4u, 1u, 3u};
    for (size_t s = 0; s < sizeof(seq) / sizeof(seq[0]); ++s) {
      mat2SetNumThreads(seq[s]);
      if (mat2GetNumThreads() != seq[s]) {
        fprintf(stderr, "FAIL [pool_rebuild pre]: got=%u exp=%u\n",
                mat2GetNumThreads(), seq[s]);
        ++g_failures;
      }
      verify_gemm_case("pool_rebuild", 104, 112, 96, 0, 1, 0, 0, 1, 1.0f, 0.5f,
                       &rng);
      if (mat2GetNumThreads() != seq[s]) {
        fprintf(stderr, "FAIL [pool_rebuild post]: got=%u exp=%u\n",
                mat2GetNumThreads(), seq[s]);
        ++g_failures;
      }
    }

    test_set_env("MAT2_NUM_THREADS", saved_env);
    free(saved_env);
    mat2SetNumThreads(0);
  }

  test_thread_t tids[6];
  int created[6] = {0};
  ConcurrentArg args[6];
  for (int i = 0; i < 6; ++i) {
    args[i].tid = i;
    args[i].errors = 0;
    if (test_thread_create(&tids[i], concurrent_worker, &args[i]) == 0) {
      created[i] = 1;
    } else {
      fprintf(stderr, "FAIL [concurrent_worker]: thread %d create failed\n", i);
      ++g_failures;
    }
  }
  for (int i = 0; i < 6; ++i) {
    if (created[i])
      test_thread_join(tids[i]);
    g_failures += args[i].errors;
  }

  if (g_failures == 0) {
    printf("ALL TESTS PASSED (default threads=%u)\n", mat2GetNumThreads());
    return 0;
  }
  fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
