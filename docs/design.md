# Design notes

## Goals

Small dependency surface, predictable performance, and a single set of kernels
that work on row-major, padded, sub-matrix, and transposed views. Memory is
owned by the caller; the library only provides views and operations.

## Modules

```
mat/include/utils.h        Mat2, printMat2, transposeMat2, mat2SetNumThreads
mat/include/mul.h          mulMat2, gemmMat2 (documented contract)
mat/include/elementwise.h  addMat2, addMat2InPlace, axpyMat2
mat/src/mul.c              BLIS GEMM packing, SIMD microkernels, fused epilogue
mat/src/elementwise.c      NEON/AVX2/scalar elementwise kernels
mat/src/parallel.c         cross-platform shared thread pool (dynamic chunking)
mat/src/internal.h         architecture detection, runtime AVX2 probe, aligned alloc
mat/src/utils.c            view helpers
```

`internal.h` and `parallel.h` are private to `mat/src`; public headers never
include them.

## Views and strides

With `data[i*row_stride + j*col_stride]`, the library distinguishes two shapes:

- **row-major**: `col_stride == 1`, optional padding via `row_stride >= cols`.
- **transposed**: `row_stride == 1`, `col_stride` is the original row stride.

This supports padding, sub-matrices (offset `data`), and zero-copy transposes.
Kernels assume the fast kernels receive raw `restrict` pointers; addressing
through `Mat2 *` inside a hot loop makes GCC drop auto-vectorization.

## GEMM architecture (BLIS 5-loop + hand-written microkernels)

```
mulMat2 / gemmMat2
  |
  +-- alpha == 0 or K == 0 ...... standalone clearMat2 / scaleMat2
  |
  +-- for jc in [0, N) step NC (384)
        for pc in [0, K) step KC (256)
          1. packB (parallel): pack B[pc..pc+kc, jc..jc+nc] into contiguous
             NR-wide panels (4x4 NEON transpose for B^T)
          2. parallel over M (dynamic atomic chunks aligned to 2*MR):
             for each MR strip:
               packA into stack-local MR x KC buffer (<= 8 KB, L1D-resident,
               alpha folded in, 4x4 NEON transpose for row-major A)
               for each NR panel in packB:
                 run SIMD microkernel + fused epilogue into C
```

Because both `A` and `B` are packed into small contiguous panels, row-major,
padded, sub-matrix, and transposed (`A^T`, `B^T`, `C^T`, `D^T`) views all go
through the exact same high-throughput microkernel with bounded scratch memory
(384 KB for `packB`, <= 8 KB stack for `packA`; OOM gracefully shrinks block
sizes into a stack `packB` fallback).

## Epilogue fusion

Epilogue handling is fully fused inside the microkernel on the first `pc == 0`
pass:

- `beta == 0` or `D == NULL`: overwrites `C` without reading `C` (safe against
  pre-existing NaNs).
- `D != NULL` and `beta != 0` (including aliased `D == C` and transposed
  `D`/`C`): adds `beta * D` directly during tile write-back on `pc == 0`, with
  no separate pass over `C`.
- Subsequent `pc > 0` passes accumulate into `C`.

## Hand-written SIMD microkernels

- **ARM64 NEON (`MR=8, NR=12`)**: 24 `float32x4_t` accumulators + 2 A + 3 B
  vectors (29/32 architectural registers, zero spills), 4x K-unrolled with
  `vfmaq_laneq_f32`; dedicated full-tile fast path avoids stack frame/canary
  overhead.
- **x86-64 AVX2+FMA (`MR=6, NR=16`)**: 12 `__m256` accumulators + 2 B + 1 A
  broadcast (15/16 YMM registers), 4x K-unrolled with `_mm256_fmadd_ps`.
  Dispatched statically when built with `-mavx2 -mfma`, or at runtime via
  `__attribute__((target("avx2,fma")))` + `__builtin_cpu_supports`.
- **Portable fallback (`MR=4, NR=8`)**: register-blocked scalar microkernel
  for other architectures.
- **Elementwise**: 4x unrolled NEON (16 floats/iter) and AVX2+FMA (32
  floats/iter) kernels for contiguous rows.

## Cross-platform shared thread pool

`mat2ParallelRows` / `mat2ParallelRowsChunked` run callbacks over disjoint row
ranges on a single shared thread pool:

- **Cross-platform**: POSIX (`pthread_t`, `pthread_mutex_t`, `pthread_cond_t`,
  `sysconf`, plus macOS `QOS_CLASS_USER_INITIATED` hint for workers) and
  Windows native (`_beginthreadex`, `SRWLOCK`, `CONDITION_VARIABLE`,
  `GetSystemInfo`).
- **Caller participates**: for `N` threads, only `N - 1` background workers are
  created; the calling thread executes chunks directly alongside workers.
- **Dynamic atomic chunking**: threads pull aligned row chunks via atomic
  `next_chunk`. On heterogeneous ARM CPUs (e.g. Apple Silicon P+E cores), fast
  P-cores automatically process more chunks than E-cores, eliminating tail
  stragglers.
- **Spin + condvar wakeup**: workers briefly spin (`MAT2_POOL_SPIN_ITERS`)
  using `yield`/`pause` before sleeping on the condvar, with `seq_cst`
  handshakes preventing Store-Load lost wakeups on weakly ordered ARM64.
- **Reentrancy & lifecycle**: concurrent callers claim the pool with a
  non-blocking atomic flag; secondary callers run inline without deadlocking or
  oversubscribing. `mat2SetNumThreads` / `MAT2_NUM_THREADS` configure pool size,
  and an `atexit` handler cleans up workers on process exit.

## Tuning constants

| Constant | Default | Meaning |
|---|---|---|
| `MATMUL_KC` | 256 | K blocking depth |
| `MATMUL_NC` | 384 | N macro-panel width (`packB` = 384 KB) |
| `MATMUL_THREAD_MIN_WORK` | 2^19 | multiply-adds per panel before threading |
| `MATMUL_PACKB_THREAD_MIN_WORK` | 2^16 | elements before parallelizing `packB` |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | 2^19 | elements before threading standalone epilogue |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | 2^19 | elements before threading elementwise ops |
| `MAT2_MAX_THREADS` | 16 | upper cap on pool concurrency |
| `MAT2_POOL_SPIN_ITERS` | 4096 | spin iterations before condvar sleep |

## Performance snapshot

Measured on Apple M5 (10 cores: 4P + 6E, macOS arm64, Apple clang `-O2`):

| Case | Before | After |
|---|---|---|
| `mulMat2` 1024^2 (`A*B`) | ~17.9 ms (120 GFLOP/s) | ~4.4 ms (~485 GFLOP/s) |
| `mulMat2` 1024^2 (`A*B^T`) | ~25.4 ms (85 GFLOP/s) | ~4.3 ms (~498 GFLOP/s) |
| `mulMat2` 1024^2 (`A^T*B`) | ~46.0 ms (47 GFLOP/s) | ~4.5 ms (~476 GFLOP/s) |
| `gemmMat2` 1024^2 fused | ~59.5 ms (36 GFLOP/s) | ~5.7 ms (~380 GFLOP/s) |
| `mulMat2` 2048^2 (`A*B`) | ~390 ms (44 GFLOP/s) | ~43–74 ms (~230–400 GFLOP/s) |
| `axpyMat2` 4096^2 | ~2.2 ms (90 GB/s) | ~1.64 ms (~122.5 GB/s) |

## Limitations

- Results may differ from a naive loop in the last bits because of FMA and
  blocked/threaded accumulation.
- `mat2SetNumThreads` must not be called concurrently with in-flight matrix
  operations.
