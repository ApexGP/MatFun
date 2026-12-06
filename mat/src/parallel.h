#ifndef MAT2_PARALLEL_H
#define MAT2_PARALLEL_H

#include <stdint.h>

// Runs `fn(context, m0, m1)` over disjoint row ranges of [0, M), using up to
// MAT2_MAX_THREADS pthreads. `work` is the problem size in elementary
// operations (e.g. multiply-adds or elements); below `min_work` the call runs
// inline on the caller thread. If pthread_create fails for a range, that range
// runs on the caller thread instead.
typedef void (*Mat2RowFn)(void *context, uint32_t m0, uint32_t m1);

void mat2ParallelRows(uint32_t M, uint64_t work, uint64_t min_work,
                      Mat2RowFn fn, void *context);

#endif // MAT2_PARALLEL_H
