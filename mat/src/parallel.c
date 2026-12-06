#include "parallel.h"
#include "utils.h"
#include <stddef.h>
#include <stdlib.h>

#ifndef MAT2_MAX_THREADS
#define MAT2_MAX_THREADS 16
#endif

// Short spin before sleeping on the condvar keeps back-to-back calls (e.g.
// multi-panel GEMM or iterative workloads) in user space with sub-microsecond
// wakeup latency while dropping to 0% CPU when idle.
#ifndef MAT2_POOL_SPIN_ITERS
#define MAT2_POOL_SPIN_ITERS 4096
#endif

// ========================= platform abstractions ============================

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>

typedef HANDLE mat2_thread_t;
typedef SRWLOCK mat2_mutex_t;
typedef CONDITION_VARIABLE mat2_cond_t;

static void mat2_mutex_init(mat2_mutex_t *m) {
  InitializeSRWLock(m);
}
static void mat2_mutex_destroy(mat2_mutex_t *m) {
  (void)m;
}
static void mat2_mutex_lock(mat2_mutex_t *m) {
  AcquireSRWLockExclusive(m);
}
static void mat2_mutex_unlock(mat2_mutex_t *m) {
  ReleaseSRWLockExclusive(m);
}
static void mat2_cond_init(mat2_cond_t *c) {
  InitializeConditionVariable(c);
}
static void mat2_cond_destroy(mat2_cond_t *c) {
  (void)c;
}
static void mat2_cond_wait(mat2_cond_t *c, mat2_mutex_t *m) {
  SleepConditionVariableSRW(c, m, INFINITE, 0);
}
static void mat2_cond_signal(mat2_cond_t *c) {
  WakeConditionVariable(c);
}
static void mat2_cond_broadcast(mat2_cond_t *c) {
  WakeAllConditionVariable(c);
}

static uint32_t mat2_detect_cores(void) {
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwNumberOfProcessors > 0 ? (uint32_t)info.dwNumberOfProcessors
                                       : 1u;
}

typedef unsigned(__stdcall *mat2_thread_fn)(void *);
#define MAT2_THREAD_RET unsigned __stdcall
#define MAT2_THREAD_RETURN return 0

static int mat2_thread_create(mat2_thread_t *t, mat2_thread_fn fn, void *arg) {
  uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
  if (h == 0)
    return -1;
  *t = (HANDLE)h;
  return 0;
}

static void mat2_thread_join(mat2_thread_t t) {
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
}

static SRWLOCK g_global_lock = SRWLOCK_INIT;
static void mat2_global_lock(void) {
  AcquireSRWLockExclusive(&g_global_lock);
}
static void mat2_global_unlock(void) {
  ReleaseSRWLockExclusive(&g_global_lock);
}

#else // POSIX (macOS, Linux, BSD)

#include <pthread.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/qos.h>
#endif

typedef pthread_t mat2_thread_t;
typedef pthread_mutex_t mat2_mutex_t;
typedef pthread_cond_t mat2_cond_t;

static void mat2_mutex_init(mat2_mutex_t *m) {
  pthread_mutex_init(m, NULL);
}
static void mat2_mutex_destroy(mat2_mutex_t *m) {
  pthread_mutex_destroy(m);
}
static void mat2_mutex_lock(mat2_mutex_t *m) {
  pthread_mutex_lock(m);
}
static void mat2_mutex_unlock(mat2_mutex_t *m) {
  pthread_mutex_unlock(m);
}
static void mat2_cond_init(mat2_cond_t *c) {
  pthread_cond_init(c, NULL);
}
static void mat2_cond_destroy(mat2_cond_t *c) {
  pthread_cond_destroy(c);
}
static void mat2_cond_wait(mat2_cond_t *c, mat2_mutex_t *m) {
  pthread_cond_wait(c, m);
}
static void mat2_cond_signal(mat2_cond_t *c) {
  pthread_cond_signal(c);
}
static void mat2_cond_broadcast(mat2_cond_t *c) {
  pthread_cond_broadcast(c);
}

static uint32_t mat2_detect_cores(void) {
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (uint32_t)n : 1u;
}

typedef void *(*mat2_thread_fn)(void *);
#define MAT2_THREAD_RET void *
#define MAT2_THREAD_RETURN return NULL

static int mat2_thread_create(mat2_thread_t *t, mat2_thread_fn fn, void *arg) {
  return pthread_create(t, NULL, fn, arg);
}

static void mat2_thread_join(mat2_thread_t t) {
  pthread_join(t, NULL);
}

static pthread_mutex_t g_global_lock = PTHREAD_MUTEX_INITIALIZER;
static void mat2_global_lock(void) {
  pthread_mutex_lock(&g_global_lock);
}
static void mat2_global_unlock(void) {
  pthread_mutex_unlock(&g_global_lock);
}
#endif

// ============================ atomic helpers ================================

#if defined(_MSC_VER)
#include <intrin.h>

typedef volatile long mat2_atomic_u32;

static inline uint32_t mat2_load_sc(mat2_atomic_u32 *p) {
  return (uint32_t)_InterlockedOr(p, 0);
}
static inline uint32_t mat2_load_acq(mat2_atomic_u32 *p) {
  return (uint32_t)_InterlockedOr(p, 0);
}
static inline void mat2_store_sc(mat2_atomic_u32 *p, uint32_t v) {
  _InterlockedExchange(p, (long)v);
}
static inline void mat2_store_rel(mat2_atomic_u32 *p, uint32_t v) {
  _InterlockedExchange(p, (long)v);
}
static inline uint32_t mat2_fetch_add_rlx(mat2_atomic_u32 *p, uint32_t v) {
  return (uint32_t)_InterlockedExchangeAdd(p, (long)v);
}
static inline uint32_t mat2_fetch_add_sc(mat2_atomic_u32 *p, uint32_t v) {
  return (uint32_t)_InterlockedExchangeAdd(p, (long)v);
}
static inline uint32_t mat2_exchange_sc(mat2_atomic_u32 *p, uint32_t v) {
  return (uint32_t)_InterlockedExchange(p, (long)v);
}
static inline void mat2_cpu_pause(void) {
#if defined(_M_ARM64)
  __yield();
#elif defined(_M_IX86) || defined(_M_X64)
  _mm_pause();
#endif
}

#else // GCC / Clang

typedef uint32_t mat2_atomic_u32;

static inline uint32_t mat2_load_sc(mat2_atomic_u32 *p) {
  return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static inline uint32_t mat2_load_acq(mat2_atomic_u32 *p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void mat2_store_sc(mat2_atomic_u32 *p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static inline void mat2_store_rel(mat2_atomic_u32 *p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline uint32_t mat2_fetch_add_rlx(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
static inline uint32_t mat2_fetch_add_sc(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
static inline uint32_t mat2_exchange_sc(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}
static inline void mat2_cpu_pause(void) {
#if defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}
#endif

// ========================== shared thread pool ==============================
//
// Design:
// - Single shared pool with (total_threads - 1) persistent workers; the
//   calling thread always participates as worker 0, eliminating one thread and
//   one wakeup round-trip.
// - Dynamic atomic chunking: workers and the caller pull fixed-aligned row
//   chunks via `next_chunk`. Fast P-cores naturally take more work than slower
//   E-cores, eliminating heterogeneous straggler tails.
// - Concurrent callers: `g_pool_busy` claims the pool without blocking; a
//   second concurrent caller runs inline instead of oversubscribing the CPU
//   or spawning an extra pool.
// - Seq-cst handshakes on `generation`/`sleeping_workers` and
//   `done_workers`/`caller_waiting` prevent Store-Load lost wakeups on weakly
//   ordered architectures (ARM64).

typedef struct Mat2Pool Mat2Pool;

typedef struct {
  Mat2Pool *pool;
  uint32_t index;
} Mat2Worker;

struct Mat2Pool {
  // Job metadata (written before publishing `generation`, read-only during job)
  Mat2RowFn fn;
  void *context;
  uint32_t M;
  uint32_t chunk_size;
  uint32_t num_chunks;

  // Cache-line isolated hot atomics to prevent false sharing
  char pad0[64];
  mat2_atomic_u32 next_chunk;
  char pad1[64];
  mat2_atomic_u32 generation;
  char pad2[64];
  mat2_atomic_u32 done_workers;
  char pad3[64];
  mat2_atomic_u32 sleeping_workers;
  mat2_atomic_u32 caller_waiting;
  mat2_atomic_u32 stop;
  char pad4[64];

  mat2_mutex_t mutex;
  mat2_cond_t work_ready;
  mat2_cond_t job_done;

  uint32_t worker_count; // actual spawned background workers
  mat2_thread_t thread_ids[MAT2_MAX_THREADS];
  Mat2Worker workers[MAT2_MAX_THREADS];
};

static Mat2Pool *g_pool = NULL;
static mat2_atomic_u32 g_pool_initialized = 0;
static int g_atexit_registered = 0;
static uint32_t g_configured_threads = 0; // 0 = auto
static mat2_atomic_u32 g_pool_busy = 0;

static void pool_execute_chunks(Mat2Pool *pool) {
  const Mat2RowFn fn = pool->fn;
  void *const context = pool->context;
  const uint32_t M = pool->M;
  const uint32_t chunk_size = pool->chunk_size;
  const uint32_t num_chunks = pool->num_chunks;

  for (;;) {
    uint32_t c = mat2_fetch_add_rlx(&pool->next_chunk, 1);
    if (c >= num_chunks)
      break;
    uint32_t m0 = c * chunk_size;
    uint32_t m1 = m0 + chunk_size;
    if (m1 > M)
      m1 = M;
    fn(context, m0, m1);
  }
}

static MAT2_THREAD_RET pool_worker_main(void *arg) {
#if defined(__APPLE__)
  // Hint the macOS scheduler that workers perform foreground compute so they
  // are eligible for performance cores rather than throttled background queues.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

  Mat2Worker *worker = (Mat2Worker *)arg;
  Mat2Pool *pool = worker->pool;
  uint32_t seen_gen = 0;

  for (;;) {
    uint32_t gen = mat2_load_acq(&pool->generation);
    if (gen == seen_gen && !mat2_load_acq(&pool->stop)) {
      for (int spin = 0; spin < MAT2_POOL_SPIN_ITERS; ++spin) {
        mat2_cpu_pause();
        gen = mat2_load_acq(&pool->generation);
        if (gen != seen_gen || mat2_load_acq(&pool->stop))
          break;
      }
    }

    if (gen == seen_gen && !mat2_load_acq(&pool->stop)) {
      mat2_mutex_lock(&pool->mutex);
      mat2_fetch_add_sc(&pool->sleeping_workers, 1);
      while ((gen = mat2_load_sc(&pool->generation)) == seen_gen &&
             !mat2_load_sc(&pool->stop)) {
        mat2_cond_wait(&pool->work_ready, &pool->mutex);
      }
      mat2_fetch_add_sc(&pool->sleeping_workers, (uint32_t)-1);
      mat2_mutex_unlock(&pool->mutex);
    }

    if (mat2_load_acq(&pool->stop))
      break;
    seen_gen = gen;

    pool_execute_chunks(pool);

    uint32_t done = mat2_fetch_add_sc(&pool->done_workers, 1) + 1;
    if (done == pool->worker_count && mat2_load_sc(&pool->caller_waiting)) {
      mat2_mutex_lock(&pool->mutex);
      mat2_cond_signal(&pool->job_done);
      mat2_mutex_unlock(&pool->mutex);
    }
  }

  MAT2_THREAD_RETURN;
}

static void pool_destroy(Mat2Pool *pool) {
  if (!pool)
    return;
  mat2_mutex_lock(&pool->mutex);
  mat2_store_sc(&pool->stop, 1);
  mat2_cond_broadcast(&pool->work_ready);
  mat2_mutex_unlock(&pool->mutex);

  for (uint32_t i = 0; i < pool->worker_count; ++i)
    mat2_thread_join(pool->thread_ids[i]);

  mat2_mutex_destroy(&pool->mutex);
  mat2_cond_destroy(&pool->work_ready);
  mat2_cond_destroy(&pool->job_done);
  free(pool);
}

static void pool_atexit_cleanup(void) {
  if (mat2_load_sc(&g_pool_busy) != 0)
    return;
  mat2_global_lock();
  Mat2Pool *pool = g_pool;
  g_pool = NULL;
  mat2_store_rel(&g_pool_initialized, 0);
  mat2_global_unlock();
  pool_destroy(pool);
}

static uint32_t resolve_target_threads(void) {
  uint32_t threads = g_configured_threads;
  if (threads == 0) {
    const char *env = getenv("MAT2_NUM_THREADS");
    if (env && env[0] != '\0') {
      unsigned long parsed = strtoul(env, NULL, 10);
      if (parsed > 0)
        threads = (uint32_t)parsed;
    }
  }
  if (threads == 0)
    threads = mat2_detect_cores();
  if (threads < 1)
    threads = 1;
  if (threads > MAT2_MAX_THREADS)
    threads = MAT2_MAX_THREADS;
  return threads;
}

static Mat2Pool *pool_create(uint32_t total_threads) {
  if (total_threads < 2)
    return NULL;
  uint32_t worker_count = total_threads - 1;
  if (worker_count > MAT2_MAX_THREADS)
    worker_count = MAT2_MAX_THREADS;

  Mat2Pool *pool = (Mat2Pool *)calloc(1, sizeof(*pool));
  if (!pool)
    return NULL;
  mat2_mutex_init(&pool->mutex);
  mat2_cond_init(&pool->work_ready);
  mat2_cond_init(&pool->job_done);

  for (uint32_t i = 0; i < worker_count; ++i) {
    pool->workers[i].pool = pool;
    pool->workers[i].index = i;
    if (mat2_thread_create(&pool->thread_ids[i], pool_worker_main,
                           &pool->workers[i]) != 0)
      break;
    ++pool->worker_count;
  }

  if (pool->worker_count == 0) {
    mat2_mutex_destroy(&pool->mutex);
    mat2_cond_destroy(&pool->work_ready);
    mat2_cond_destroy(&pool->job_done);
    free(pool);
    return NULL;
  }
  return pool;
}

static Mat2Pool *pool_get_or_init(void) {
  if (mat2_load_acq(&g_pool_initialized) != 0)
    return g_pool;

  mat2_global_lock();
  if (mat2_load_acq(&g_pool_initialized) == 0) {
    uint32_t total_threads = resolve_target_threads();
    g_pool = pool_create(total_threads);
    if (!g_atexit_registered) {
      atexit(pool_atexit_cleanup);
      g_atexit_registered = 1;
    }
    mat2_store_rel(&g_pool_initialized, 1);
  }
  Mat2Pool *pool = g_pool;
  mat2_global_unlock();
  return pool;
}

static void pool_run_chunked(Mat2Pool *pool, Mat2RowFn fn, void *context,
                             uint32_t M, uint32_t min_chunk) {
  if (min_chunk == 0)
    min_chunk = 1;

  uint32_t total_threads = pool->worker_count + 1;
  uint32_t target_chunks = total_threads * 4u;
  uint32_t chunk_size = (M + target_chunks - 1u) / target_chunks;
  // Round chunk_size up to a multiple of min_chunk so microkernels stay full.
  chunk_size = ((chunk_size + min_chunk - 1u) / min_chunk) * min_chunk;
  if (chunk_size == 0)
    chunk_size = min_chunk;

  uint32_t num_chunks = (M + chunk_size - 1u) / chunk_size;
  if (num_chunks <= 1) {
    fn(context, 0, M);
    return;
  }

  pool->fn = fn;
  pool->context = context;
  pool->M = M;
  pool->chunk_size = chunk_size;
  pool->num_chunks = num_chunks;
  mat2_store_rel(&pool->next_chunk, 0);
  mat2_store_rel(&pool->done_workers, 0);
  mat2_store_rel(&pool->caller_waiting, 0);

  // Publish the new job with seq-cst before checking `sleeping_workers`.
  uint32_t next_gen = mat2_load_acq(&pool->generation) + 1u;
  mat2_store_sc(&pool->generation, next_gen);

  if (mat2_load_sc(&pool->sleeping_workers) > 0) {
    mat2_mutex_lock(&pool->mutex);
    mat2_cond_broadcast(&pool->work_ready);
    mat2_mutex_unlock(&pool->mutex);
  }

  // Calling thread participates directly alongside workers.
  pool_execute_chunks(pool);

  // Wait for all workers to finish their last chunk.
  if (mat2_load_acq(&pool->done_workers) < pool->worker_count) {
    for (int spin = 0; spin < MAT2_POOL_SPIN_ITERS; ++spin) {
      if (mat2_load_acq(&pool->done_workers) >= pool->worker_count)
        return;
      mat2_cpu_pause();
    }
    mat2_mutex_lock(&pool->mutex);
    mat2_store_sc(&pool->caller_waiting, 1);
    while (mat2_load_sc(&pool->done_workers) < pool->worker_count)
      mat2_cond_wait(&pool->job_done, &pool->mutex);
    mat2_store_rel(&pool->caller_waiting, 0);
    mat2_mutex_unlock(&pool->mutex);
  }
}

// ============================== public/internal API =========================

void mat2SetNumThreads(uint32_t num_threads) {
  mat2_global_lock();
  g_configured_threads = num_threads;
  Mat2Pool *old = g_pool;
  g_pool = NULL;
  mat2_store_rel(&g_pool_initialized, 0);
  mat2_global_unlock();
  pool_destroy(old);
}

uint32_t mat2GetNumThreads(void) {
  mat2_global_lock();
  uint32_t n = resolve_target_threads();
  mat2_global_unlock();
  return n;
}

uint32_t mat2ActiveThreads(void) {
  return mat2GetNumThreads();
}

void mat2ParallelRowsChunked(uint32_t M, uint32_t min_chunk, uint64_t work,
                             uint64_t min_work, Mat2RowFn fn, void *context) {
  if (M == 0)
    return;
  if (work < min_work || M < 2) {
    fn(context, 0, M);
    return;
  }

  // Claim the shared pool without blocking; concurrent callers fall back to
  // running inline so we never deadlock or oversubscribe the CPU.
  if (mat2_exchange_sc(&g_pool_busy, 1) != 0) {
    fn(context, 0, M);
    return;
  }

  Mat2Pool *pool = pool_get_or_init();
  if (!pool) {
    mat2_store_rel(&g_pool_busy, 0);
    fn(context, 0, M);
    return;
  }

  pool_run_chunked(pool, fn, context, M, min_chunk);
  mat2_store_rel(&g_pool_busy, 0);
}

void mat2ParallelRows(uint32_t M, uint64_t work, uint64_t min_work,
                      Mat2RowFn fn, void *context) {
  mat2ParallelRowsChunked(M, 1, work, min_work, fn, context);
}
