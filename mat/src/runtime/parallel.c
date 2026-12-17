#include "runtime/parallel.h"
#include "internal.h"
#include "runtime/platform.h"
#include "utils.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifndef MAT2_MAX_THREADS
#define MAT2_MAX_THREADS 16
#endif

// Short spin before sleeping on the condvar keeps back-to-back calls in user
// space with sub-microsecond wakeup latency while dropping to 0% CPU when idle.
#ifndef MAT2_POOL_SPIN_ITERS
#define MAT2_POOL_SPIN_ITERS 4096
#endif

// Apple Silicon and several server ARM64 CPUs use 128-byte coherence lines;
// 64 bytes suffices on x86 and 32-bit targets.
#ifndef MAT2_CACHELINE
#if defined(__aarch64__) || defined(_M_ARM64)
#define MAT2_CACHELINE 128
#else
#define MAT2_CACHELINE 64
#endif
#endif

// Shared thread pool with (total_threads - 1) background workers; the calling
// thread participates directly. Seq-cst handshakes on generation/sleeping and
// done_workers/caller_waiting prevent Store-Load lost wakeups on ARM64.
typedef struct Mat2Pool Mat2Pool;

typedef struct {
  Mat2Pool *pool;
  uint32_t index;
} Mat2Worker;

struct Mat2Pool {
  Mat2RowFn fn;
  void *context;
  uint32_t M;
  uint32_t chunk_size;
  uint32_t num_chunks;

  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 next_chunk;
  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 generation;
  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 done_workers;
  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 sleeping_workers;
  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 caller_waiting;
  MAT2_ALIGN(MAT2_CACHELINE) mat2_atomic_u32 stop;

  MAT2_ALIGN(MAT2_CACHELINE) mat2_mutex_t mutex;
  mat2_cond_t work_ready;
  mat2_cond_t job_done;

  uint32_t worker_count;
  mat2_thread_t thread_ids[MAT2_MAX_THREADS];
  Mat2Worker workers[MAT2_MAX_THREADS];
};

static mat2_mutex_t g_global_lock = MAT2_STATIC_MUTEX_INIT;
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
    uint32_t m1 = (M - m0 < chunk_size) ? M : (m0 + chunk_size);
    fn(context, m0, m1);
  }
}

static MAT2_THREAD_RET pool_worker_main(void *arg) {
  mat2_worker_qos_hint();

  Mat2Worker *worker = (Mat2Worker *)arg;
  Mat2Pool *pool = worker->pool;
  uint32_t seen_gen = 0;

  for (;;) {
    uint32_t gen = mat2_load_acq(&pool->generation);
    if (gen == seen_gen && !mat2_load_acq(&pool->stop)) {
      for (int spin = 0; spin < MAT2_POOL_SPIN_ITERS; ++spin) {
        mat2_cpu_pause();
        if (mat2_load_rlx(&pool->generation) != seen_gen ||
            mat2_load_rlx(&pool->stop)) {
          gen = mat2_load_acq(&pool->generation);
          break;
        }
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
  mat2_aligned_free(pool);
}

static void pool_atexit_cleanup(void) {
  if (mat2_load_sc(&g_pool_busy) != 0)
    return;
  mat2_mutex_lock(&g_global_lock);
  Mat2Pool *pool = g_pool;
  g_pool = NULL;
  mat2_store_rel(&g_pool_initialized, 0);
  mat2_mutex_unlock(&g_global_lock);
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

  Mat2Pool *pool =
      (Mat2Pool *)mat2_aligned_alloc(MAT2_CACHELINE, sizeof(*pool));
  if (!pool)
    return NULL;
  memset(pool, 0, sizeof(*pool));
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
    mat2_aligned_free(pool);
    return NULL;
  }
  return pool;
}

static Mat2Pool *pool_get_or_init(void) {
  if (mat2_load_acq(&g_pool_initialized) != 0)
    return g_pool;

  mat2_mutex_lock(&g_global_lock);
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
  mat2_mutex_unlock(&g_global_lock);
  return pool;
}

static void pool_run_chunked(Mat2Pool *pool, Mat2RowFn fn, void *context,
                             uint32_t M, uint32_t min_chunk) {
  if (min_chunk == 0)
    min_chunk = 1;

  uint32_t total_threads = pool->worker_count + 1;
  uint64_t target_chunks = (uint64_t)total_threads * 4u;
  uint64_t chunk64 = ((uint64_t)M + target_chunks - 1u) / target_chunks;
  chunk64 = ((chunk64 + (uint64_t)min_chunk - 1u) / (uint64_t)min_chunk) *
            (uint64_t)min_chunk;
  if (chunk64 == 0)
    chunk64 = min_chunk;
  if (chunk64 >= (uint64_t)M) {
    fn(context, 0, M);
    return;
  }

  uint32_t chunk_size = (uint32_t)chunk64;
  uint32_t num_chunks = (uint32_t)(((uint64_t)M + chunk64 - 1u) / chunk64);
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

  uint32_t next_gen = mat2_load_acq(&pool->generation) + 1u;
  mat2_store_sc(&pool->generation, next_gen);

  if (mat2_load_sc(&pool->sleeping_workers) > 0) {
    mat2_mutex_lock(&pool->mutex);
    mat2_cond_broadcast(&pool->work_ready);
    mat2_mutex_unlock(&pool->mutex);
  }

  pool_execute_chunks(pool);

  if (mat2_load_acq(&pool->done_workers) < pool->worker_count) {
    for (int spin = 0; spin < MAT2_POOL_SPIN_ITERS; ++spin) {
      if (mat2_load_rlx(&pool->done_workers) >= pool->worker_count) {
        (void)mat2_load_acq(&pool->done_workers);
        return;
      }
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

void mat2SetNumThreads(uint32_t num_threads) {
  mat2_mutex_lock(&g_global_lock);
  g_configured_threads = num_threads;
  Mat2Pool *old = g_pool;
  g_pool = NULL;
  mat2_store_rel(&g_pool_initialized, 0);
  mat2_mutex_unlock(&g_global_lock);
  pool_destroy(old);
}

uint32_t mat2GetNumThreads(void) {
  mat2_mutex_lock(&g_global_lock);
  uint32_t n;
  if (mat2_load_acq(&g_pool_initialized) != 0)
    n = g_pool ? (g_pool->worker_count + 1u) : 1u;
  else
    n = resolve_target_threads();
  mat2_mutex_unlock(&g_global_lock);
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
