#include "parallel.h"
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

#ifndef MAT2_MAX_THREADS
#define MAT2_MAX_THREADS 16
#endif

// Thread pool, one per calling thread (thread-local), so concurrent callers
// never share job state. Jobs are synchronous: mat2ParallelRows does not
// return until every worker has finished its row range.
typedef struct Mat2Pool Mat2Pool;

typedef struct {
  Mat2Pool *pool;
  uint32_t index;
} Mat2Worker;

struct Mat2Pool {
  pthread_mutex_t mutex;
  pthread_cond_t work_ready;
  pthread_cond_t job_done;
  uint32_t worker_count;
  uint32_t done_count;
  uint32_t generation;
  int stop;
  Mat2RowFn fn;
  void *context;
  uint32_t M;
  uint32_t rows_per_thread;
  pthread_t thread_ids[MAT2_MAX_THREADS];
  Mat2Worker workers[MAT2_MAX_THREADS];
};

static pthread_key_t pool_key;
static pthread_once_t pool_once = PTHREAD_ONCE_INIT;

static void pool_destroy(void *ptr);

static void create_pool_key(void) {
  pthread_key_create(&pool_key, pool_destroy);
}

static void *pool_worker_main(void *arg) {
  Mat2Worker *worker = arg;
  Mat2Pool *pool = worker->pool;
  uint32_t seen_generation = 0;

  pthread_mutex_lock(&pool->mutex);
  for (;;) {
    while (!pool->stop && pool->generation == seen_generation)
      pthread_cond_wait(&pool->work_ready, &pool->mutex);
    if (pool->stop)
      break;
    seen_generation = pool->generation;

    Mat2RowFn fn = pool->fn;
    void *context = pool->context;
    uint32_t M = pool->M;
    uint32_t m0 = worker->index * pool->rows_per_thread;
    uint32_t m1 = m0 + pool->rows_per_thread;
    pthread_mutex_unlock(&pool->mutex);

    if (m0 < M) {
      if (m1 > M)
        m1 = M;
      fn(context, m0, m1);
    }

    pthread_mutex_lock(&pool->mutex);
    if (++pool->done_count == pool->worker_count)
      pthread_cond_signal(&pool->job_done);
  }
  pthread_mutex_unlock(&pool->mutex);
  return NULL;
}

static Mat2Pool *pool_create(uint32_t worker_count) {
  Mat2Pool *pool = calloc(1, sizeof(*pool));
  if (!pool)
    return NULL;
  pthread_mutex_init(&pool->mutex, NULL);
  pthread_cond_init(&pool->work_ready, NULL);
  pthread_cond_init(&pool->job_done, NULL);

  for (uint32_t i = 0; i < worker_count; ++i) {
    pool->workers[i].pool = pool;
    pool->workers[i].index = i;
    if (pthread_create(&pool->thread_ids[i], NULL, pool_worker_main,
                       &pool->workers[i]) != 0)
      break;
    ++pool->worker_count;
  }
  if (pool->worker_count == 0) {
    pthread_mutex_destroy(&pool->mutex);
    pthread_cond_destroy(&pool->work_ready);
    pthread_cond_destroy(&pool->job_done);
    free(pool);
    return NULL;
  }
  return pool;
}

static void pool_destroy(void *ptr) {
  Mat2Pool *pool = ptr;
  if (!pool)
    return;
  pthread_mutex_lock(&pool->mutex);
  pool->stop = 1;
  pthread_cond_broadcast(&pool->work_ready);
  pthread_mutex_unlock(&pool->mutex);
  for (uint32_t i = 0; i < pool->worker_count; ++i)
    pthread_join(pool->thread_ids[i], NULL);
  pthread_mutex_destroy(&pool->mutex);
  pthread_cond_destroy(&pool->work_ready);
  pthread_cond_destroy(&pool->job_done);
  free(pool);
}

static uint32_t pool_worker_count(void) {
  long core_count = sysconf(_SC_NPROCESSORS_ONLN);
  if (core_count < 2)
    return 0;
  uint32_t workers = (uint32_t)core_count;
  if (workers > MAT2_MAX_THREADS)
    workers = MAT2_MAX_THREADS;
  return workers;
}

static Mat2Pool *pool_get(void) {
  pthread_once(&pool_once, create_pool_key);
  Mat2Pool *pool = pthread_getspecific(pool_key);
  if (pool)
    return pool;
  uint32_t workers = pool_worker_count();
  if (workers < 2)
    return NULL;
  pool = pool_create(workers);
  if (pool)
    pthread_setspecific(pool_key, pool);
  return pool;
}

static void pool_run(Mat2Pool *pool, Mat2RowFn fn, void *context, uint32_t M) {
  pthread_mutex_lock(&pool->mutex);
  pool->fn = fn;
  pool->context = context;
  pool->M = M;
  pool->rows_per_thread = (M + pool->worker_count - 1) / pool->worker_count;
  pool->done_count = 0;
  ++pool->generation;
  pthread_cond_broadcast(&pool->work_ready);
  while (pool->done_count < pool->worker_count)
    pthread_cond_wait(&pool->job_done, &pool->mutex);
  pthread_mutex_unlock(&pool->mutex);
}

void mat2ParallelRows(uint32_t M, uint64_t work, uint64_t min_work,
                      Mat2RowFn fn, void *context) {
  if (work < min_work || M < 2) {
    fn(context, 0, M);
    return;
  }
  Mat2Pool *pool = pool_get();
  if (!pool) {
    fn(context, 0, M);
    return;
  }
  pool_run(pool, fn, context, M);
}
