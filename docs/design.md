# Design notes

## Goals

Small dependency surface, predictable performance, and a single set of kernels
that work on row-major, padded, sub-matrix, and transposed views. Memory is
owned by the caller; the library only provides views and operations.

## Modules

``` bash
mat/include/utils.h                        # Mat2/Mat3 views, slice/transpose/permute, thread config
mat/include/mul.h                          # mulMat2/gemmMat2, mulMat3/gemmMat3
mat/include/elementwise.h                  # add/addInPlace/axpy for Mat2 and Mat3
mat/src/internal.h                         # architecture detection, runtime AVX2 probe, aligned alloc, safe ceil-div
mat/src/runtime/platform.h                 # POSIX / Windows thread, lock, condvar, atomic helpers
mat/src/runtime/parallel.{h,c}             # shared thread pool with dynamic atomic chunking
mat/src/kernels/gemm_kernel.h              # shared GEMM config, packB helpers & microkernel dispatch
mat/src/kernels/gemm_{neon,avx2,scalar}.c  # ISA-specific microkernels, packing & shared packB
mat/src/kernels/ew_kernel.h                # shared 1D elementwise config, contiguous SIMD & strided helpers
mat/src/kernels/ew_{neon,avx2,scalar}.c    # ISA-specific 1D elementwise kernels
mat/src/mat2/mul_internal.h                # internal Mat2 clear/scale helpers reused by Mat3/MatN
mat/src/mat2/{utils,mul,elementwise}.c     # Mat2 drivers
mat/src/mat3/{utils,mul,elementwise}.c     # Mat3 batched drivers (reuses runtime/ & kernels/)
```

`mat/src/` headers are private to the library; public headers in `mat/include/`
never include them. `runtime/` and `kernels/` are dimension-agnostic so future
`mat3/` or `matn/` modules reuse them without duplicating ISA or threading code.

## Views and strides

With `data[i*row_stride + j*col_stride]`, arbitrary positive strides are
supported across all `Mat2` and `Mat3` operations (output views must not have
overlapping elements), with fast paths for:

- **row-major**: `col_stride == 1`, optional padding via `row_stride >= cols`.
- **transposed**: `row_stride == 1`, `col_stride` is the original row stride.
- **arbitrary strided** (e.g., `sliceMat3(permuteMat3(...))`): handled via
  generic packing and tile write-back fallbacks.

This supports padding, sub-matrices (offset `data`), zero-copy transposes, and
permuted tensor slices. Kernels assume the fast kernels receive raw `restrict`
pointers; addressing through `Mat2 *` inside a hot loop makes GCC drop
auto-vectorization.

## GEMM architecture (BLIS 5-loop + hand-written microkernels)

```
mulMat2 / gemmMat2
  |
  +-- alpha == 0 or K == 0 ...... standalone clearMat2 / scaleMat2
  |
  +-- for jc in [0, N) step nc_block (adaptive up to 4 MB packB cap)
        for pc in [0, K) step KC (384)
          1. packB (parallel): pack B[pc..pc+kc, jc..jc+nc] into contiguous
             NR-wide panels (4x4 NEON transpose for B^T)
          2. parallel over M (dynamic atomic chunks aligned to 2*MR):
             for each MR strip:
               packA into stack-local MR x KC buffer (<= 12 KB, L1D-resident,
               alpha folded in, 4x4 NEON transpose for row-major A)
               for each NR panel in packB:
                 run SIMD microkernel + fused epilogue into C
```

Because both `A` and `B` are packed into contiguous panels, row-major, padded,
sub-matrix, and transposed (`A^T`, `B^T`, `C^T`, `D^T`) views all go through the
same high-throughput microkernel. Adaptive `nc_block` fits matrices up to
`N ~ 2700` in a single `jc` pass (packing `A` only once and cutting outer
barriers) while bounding `packB` scratch to 4 MB (<= 12 KB stack for `packA`;
OOM shrinks block sizes into a stack `packB` fallback).

## Mat3 batched GEMM & elementwise

`mat/src/mat3/mul.c` reuses the exact same `kernels/` microkernels and selects
among three parallel regimes automatically:

1. **Broadcast `B` (`B->batch == 1, C->batch > 1`)**: packs the shared weight
   matrix `B` once per `(jc, pc)` block and dynamically parallelizes across all
   `(batch, row_strip)` pairs — eliminating `B - 1` redundant packs for batched
   linear / projection layers.
2. **Batch-parallel (small/medium slices `< MAT3_INTRA_SLICE_MIN_WORK`)**:
   distributes `[0, B)` batches across workers with per-chunk reusable `packB`
   scratch (`MAT3_BATCH_NC = 384`) and zero intra-slice barriers (ideal for
   Multi-Head Attention and shapes up to ~384³).
3. **Intra-slice parallel (large slices `>= 2^27` MACs / ~512³, or few
   medium/large batches)**: delegates each slice to `gemmMat2` so every core
   cooperates on one slice at a time — keeping the L2/SLC working set bounded
   and eliminating coarse-grained E-core tail stragglers on heterogeneous ARM
   CPUs.

`mat/src/mat3/elementwise.c` flattens `[B, M]` into `B * M` logical rows for a
single `mat2ParallelRowsChunked` dispatch, handling `batch == 1` broadcasts and
arbitrary `permuteMat3` views.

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
| `MATMUL_KC` | 384 | K blocking depth (`packA` <= 12 KB on stack) |
| `MATMUL_PACKB_MAX_BYTES` | 4 MB | adaptive `packB` cap (`nc_block` up to ~2724 cols) |
| `MATMUL_THREAD_MIN_WORK` | 2^19 | multiply-adds per panel before threading |
| `MAT3_INTRA_SLICE_MIN_WORK` | 2^27 | per-slice MACs (~512³) above which Mat3 switches from batch-parallel to intra-slice parallel |
| `MATMUL_PACKB_THREAD_MIN_WORK` | 2^16 | elements before parallelizing `packB` |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | 2^19 | elements before threading standalone epilogue |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | 2^19 | elements before threading elementwise ops |
| `MAT2_MAX_THREADS` | 16 | upper cap on pool concurrency |
| `MAT2_POOL_SPIN_ITERS` | 4096 | spin iterations before condvar sleep |

## Performance snapshot

Measured on Apple M5 (10 cores: 4P + 6E, macOS arm64, Apple clang `-O3`):

| Case | Before (`-O2`) | After (`-O3` + NEON + pool) |
|---|---|---|
| `mulMat2` 1024^2 (`main`, `A*B`) | ~17.9 ms (120 GFLOP/s) | ~3.45 ms (~622 GFLOP/s) |
| `mulMat2` 1024^2 (`A^T*B^T`) | ~43.1 ms (50 GFLOP/s) | ~4.16 ms (~517 GFLOP/s) |
| `gemmMat2` 1024^2 fused | ~59.5 ms (36 GFLOP/s) | ~4.18 ms (~514 GFLOP/s) |
| `mulMat2` 1536x1152x1344 (10T) | — | ~6.77 ms (~702 GFLOP/s) |
| `mulMat3` BMM `[64,128,128]x[64,64]` | — | ~0.265 ms (~506 GFLOP/s) |
| `mulMat3` Linear `[32,64,1024]xW[1]` | — | ~6.81 ms (~631 GFLOP/s) |
| `mulMat3` Large `[3,1024,1024]` | — | ~10.39 ms (~620 GFLOP/s) |
| `axpyMat2` 4096^2 | ~2.2 ms (90 GB/s) | ~1.76 ms (~114 GB/s) |
| `addMat3InPlace` `[64,512,512]` | — | ~1.52 ms (~133 GB/s) |

## Limitations

- Results may differ from a naive loop in the last bits because of FMA and
  blocked/threaded accumulation.
- `mat2SetNumThreads` must not be called concurrently with in-flight matrix
  operations.
