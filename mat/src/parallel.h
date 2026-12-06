#ifndef MAT2_PARALLEL_H
#define MAT2_PARALLEL_H

#include <stdint.h>

// Runs `fn(context, m0, m1)` over disjoint row ranges of [0, M), using the
// shared cross-platform thread pool (caller thread participates as worker 0).
// `work` is the problem size in elementary operations (e.g. multiply-adds or
// elements); below `min_work` the call runs inline on the caller thread.
// Dynamic atomic chunking balances load across heterogeneous (e.g. big.LITTLE
// / Apple Silicon P+E) cores.
typedef void (*Mat2RowFn)(void *context, uint32_t m0, uint32_t m1);

void mat2ParallelRows(uint32_t M, uint64_t work, uint64_t min_work,
                      Mat2RowFn fn, void *context);

// Same as mat2ParallelRows, aligning dynamic work chunks to multiples of
// `min_chunk` rows (except possibly the final chunk) to keep SIMD microkernels
// full and minimize cache-line false sharing.
void mat2ParallelRowsChunked(uint32_t M, uint32_t min_chunk, uint64_t work,
                             uint64_t min_work, Mat2RowFn fn, void *context);

// Effective maximum thread count (including the calling thread).
uint32_t mat2ActiveThreads(void);

#endif // MAT2_PARALLEL_H
