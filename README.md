# MatFun

A small, self-contained 2-D and 3-D (batched) matrix library in C with
hand-written SIMD microkernels for ARM64 (NEON) and x86-64 (AVX2+FMA).

This project was inspired by the video below.

<div align="center">

[![Bilibili](https://img.shields.io/badge/Bilibili-video-FB7299?logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1iPnM6NEN1)

[<img src="assets/bv.png" alt="Bilibili video cover" width="480">](https://www.bilibili.com/video/BV1iPnM6NEN1)

</div>

## Features

- **Views, not ownership.** `Mat2` (2-D) and `Mat3` (3-D batched) are explicit-
  stride descriptors. Contiguous, padded, sub-matrix, zero-copy sliced
  (`sliceMat3`), transposed (`transposeMat2`/`transposeMat3`), and arbitrarily
  permuted (`permuteMat3`) views share the same kernels.
- **Optimized GEMM & Batched GEMM.** `mulMat2`/`gemmMat2` and
  `mulMat3`/`gemmMat3` (`C = alpha*A*B + beta*D`, with `batch=1` broadcast) use
  BLIS-style cache blocking, hand-written SIMD microkernels (ARM64 NEON 8x12,
  x86-64 AVX2+FMA 6x16, portable 4x8 fallback), fused epilogues, and a
  cross-platform shared thread pool with dynamic chunking.
- **Elementwise ops.** `addMat2`/`addMat3`, `addMat2InPlace`/`addMat3InPlace`,
  and `axpyMat2`/`axpyMat3` (with `batch=1` broadcast) with hand-written NEON
  and AVX2 fast paths.
- **Small dependencies.** `lib/libmat.a` needs only libc and platform threads
  (POSIX pthreads or Windows Win32 threads). The SplitMix64 RNG in `vendor/rng`
  is separate.

## Build

```sh
make        # bin/main (built-in smoke benchmark)
make lib    # lib/libmat.a
make test   # build and run tests/ (bin/test_mat, bin/test_mat3)
make bench  # bin/benchmark/{mat2,mat3}/bench_{mul,elementwise}
make run    # run bin/main
make clean
```

The library supports POSIX (link with `-pthread`) and Windows native threads.

## Quick start

```c
#include "elementwise.h"
#include "mul.h"

int main(void) {
  float a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8}, c[4];
  Mat2 A = {2, 2, 2, 1, a}; // rows, cols, row_stride, col_stride, data
  Mat2 B = {2, 2, 2, 1, b};
  Mat2 C = {2, 2, 2, 1, c};

  mulMat2(&C, &A, &B);                     // C = A * B
  gemmMat2(&C, &A, &B, 2.0f, NULL, 0.0f);  // C = 2 * A * B
  addMat2InPlace(&C, &A);                  // C += A
  return 0;
}
```

`mat/include/mul.h` documents the shape/aliasing contract; `docs/` has usage
examples and design notes.

## Layout

``` bash
mat/include/          # public headers: utils.h, mul.h, elementwise.h
mat/src/runtime/      # cross-platform OS primitives & shared thread pool
mat/src/kernels/      # reusable GEMM & 1D elementwise SIMD kernels (NEON/AVX2/scalar)
mat/src/mat2/         # Mat2 view helpers, GEMM driver, elementwise driver
mat/src/mat3/         # Mat3 view helpers, batched GEMM driver, elementwise driver
vendor/rng/           # SplitMix64 RNG (not part of libmat)
tests/                # correctness and concurrency test suite (`make test`)
benchmark/mat2/       # Mat2 benchmarks (`make bench`)
benchmark/mat3/       # Mat3 benchmarks (`make bench`)
docs/                 # usage examples and design notes
main.c                # small benchmark / smoke test
```

## Documentation

- [docs/usage.md](docs/usage.md) - building, views, GEMM, elementwise ops.
- [docs/design.md](docs/design.md) - kernel selection, streaming, epilogue
  fusion, thread pool, performance.

## Notes

- Hand-written NEON (ARM64) and AVX2+FMA (x86-64, selected at compile or
  runtime) microkernels are used automatically, with a portable 4x8 fallback.
- FMA, blocking, and multithreading can change the last bits of a result
  compared with a naive triple loop.
- Formatting is enforced by `.clang-format`.
