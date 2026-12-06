#ifndef MAT2_RUNTIME_PARALLEL_H
#define MAT2_RUNTIME_PARALLEL_H

#include <stdint.h>

// Runs `fn(context, m0, m1)` over disjoint ranges of [0, M) on the shared
// cross-platform thread pool (caller thread participates as worker 0).
// Dynamic atomic chunking balances heterogeneous (e.g. big.LITTLE / Apple P+E)
// cores. Designed to be shared across Mat2, Mat3, and MatN operators.
typedef void (*Mat2RowFn)(void *context, uint32_t m0, uint32_t m1);

void mat2ParallelRows(uint32_t M, uint64_t work, uint64_t min_work,
                      Mat2RowFn fn, void *context);

void mat2ParallelRowsChunked(uint32_t M, uint32_t min_chunk, uint64_t work,
                             uint64_t min_work, Mat2RowFn fn, void *context);

uint32_t mat2ActiveThreads(void);

#endif // MAT2_RUNTIME_PARALLEL_H
