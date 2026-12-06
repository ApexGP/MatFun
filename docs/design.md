# Design notes

## Goals

Small dependency surface, predictable performance, and a single set of kernels
that work on row-major, padded, sub-matrix, and transposed views. Memory is
owned by the caller; the library only provides views and operations.

## Modules

```
mat/include/utils.h        Mat2, printMat2, transposeMat2
mat/include/mul.h          mulMat2, gemmMat2 (documented contract)
mat/include/elementwise.h  addMat2, addMat2InPlace, axpyMat2
mat/src/mul.c              GEMM kernels and epilogue
mat/src/elementwise.c      elementwise kernels
mat/src/parallel.c         reusable per-caller thread pool
mat/src/internal.h         shared SIMD multiversioning macro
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

## GEMM path selection

```
mulMat2 / gemmMat2
  |
  +-- K == 0 ............... epilogue only (dot kernel)
  |
  +-- B is transposed ------ stream packed B^T panels (see below)
  |     row-major C ........ row kernels on each panel
  |     transposed C ....... temp + scatter for each panel
  |
  +-- B row-major
        row-major C ........ row kernels (blocked or row-order)
        transposed C ....... temp + scatter (mulMat2StridedOutput)
```

Row kernels (`mulMat2RowsRange`): small shapes use i-k-j row updates; larger
shapes use three-level i-k-j blocking. `A` may itself be transposed; its scalar
loads are folded into `a_ik = alpha * a[i*row_stride + k*col_stride]` so the
inner `j` loop still vectorizes.

### Streaming packed B^T

A transposed `B` is contiguous along `k`. The library copies column panels of
B^T into a row-major scratch buffer with a 16x16 blocked transpose, then reuses
the row kernels on that panel. Panel width is bounded by
`MATMUL_PACK_LIMIT_BYTES` (32 MB) and, for a transposed `C`, by
`MATMUL_SCATTER_LIMIT_BYTES` (32 MB). A full transpose is simply the
single-panel case, so oversized operands stream instead of failing.

If the panel allocation fails, the code falls back to
`mulMat2DotPacked`, a blocked dot-product kernel that keeps `A` slices in
contiguous scratch and writes `C` element by element.

### Transposed output

Writing `C` through a transposed view once per `k` would thrash the cache.
Instead the library computes a row-major temporary panel with the fastest
kernel, then scatters each element into `C` exactly once. When the epilogue
runs in accumulate mode, the scatter adds into the already scaled `C`.

## Epilogue fusion

`gemmMat2` folds `beta * D` into the multiply path when `D` is a distinct
row-major view (`Mat2Init` mode 1): the row kernel initializes `C` from `D`
before accumulating, so there is no separate pass over `C`. Aliased `D == C`,
strided `D`, or a transposed `C` use a threaded scaling pass (mode 2) followed
by accumulation. `alpha == 0` returns `beta * D` without reading `A` or `B`;
`beta == 0` or a `NULL` `D` clears `C`.

## SIMD

Hot row kernels carry
`__attribute__((target_clones("arch=x86-64-v3", "default")))`. The loader picks
the AVX2+FMA clone when the CPU supports it and keeps a portable clone
otherwise. The elementwise and epilogue kernels use the same macro.

## Thread pool

`mat2ParallelRows` runs a callback over disjoint row ranges. Each calling
thread keeps its own pool (thread-local key) with up to 16 persistent workers;
a job is submitted under a mutex with a condition variable and the caller waits
for all workers to finish. Reusing the pool removes the per-call thread
creation cost, and separate callers never share job state. If the pool cannot
be created, or a worker cannot start, the affected ranges run inline. Pool
state is released by the TLS destructor when a non-main thread exits.

## Tuning constants

| Constant | Default | Meaning |
|---|---|---|
| `MATMUL_BLOCK_THRESHOLD` | 256 | row-order vs blocked kernels |
| `MATMUL_BLOCK_SIZE` | 128 | blocking tile |
| `MATMUL_PACK_LIMIT_BYTES` | 32 MB | B^T panel / full copy cap |
| `MATMUL_SCATTER_LIMIT_BYTES` | 32 MB | temporary row-major C cap |
| `MATMUL_THREAD_MIN_WORK` | 2^25 | multiply-adds before threading |
| `MATMUL_EPILOGUE_THREAD_MIN_WORK` | 2^21 | elements before threading the epilogue |
| `MAT2_ELEMENTWISE_THREAD_MIN_WORK` | 3*2^19 | elements before threading elementwise ops |
| `MAT2_MAX_THREADS` | 16 | worker count per pool |

## Performance snapshot

Measured on a 16-vCPU WSL2 host; absolute numbers vary with CPU frequency and
load, so compare ratios rather than single runs.

| Case | Time |
|---|---|
| `mulMat2` 1024^2 | ~11.5-12 ms |
| `A*B^T` 1024^2 | ~12-14 ms |
| `A^T*B` / `A^T*B^T` 1024^2 | ~12-14 ms |
| `A*B^T` into transposed `C` | ~19 ms |
| `addMat2` 4096^2 | ~5 ms |
| Streamed B^T (36.6 MB pack) | ~33 ms vs ~279 ms forced dot fallback |

## Limitations

- POSIX only: pthreads, `sysconf`, and GCC x86 `target_clones`.
- Results may differ from a naive loop in the last bits because of FMA and
  blocked/threaded accumulation.
- The main thread's pool lives until process exit (the TLS destructor does not
  run for `main` on normal return); worker-thread pools are freed on exit.
- Extreme geometries (`K` or `M` above the 32 MB element cap) still allocate a
  panel proportional to `K` or a scatter temporary proportional to `M`;
  further K-blocking is future work (see `TODO.md`).
