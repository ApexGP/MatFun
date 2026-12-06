# MatFun

A small, self-contained 2-D matrix library in C with optimized kernels for
x86-64.

## Features

- **Views, not ownership.** `Mat2` is a 24-byte descriptor with explicit row and
  column strides. Contiguous, padded, sub-matrix, and zero-copy transposed
  views all share the same kernels.
- **Optimized GEMM.** `mulMat2` and `gemmMat2` (`C = alpha*A*B + beta*D`) use
  cache blocking, AVX2/FMA multi-versioning, a reusable thread pool, and
  streaming packed B^T panels for transposed operands.
- **Elementwise ops.** `addMat2`, `addMat2InPlace`, and `axpyMat2` with SIMD
  fast paths.
- **Small dependencies.** `lib/libmat.a` needs only libc and pthreads. The
  SplitMix64 RNG in `vendor/rng` is separate.

## Build

```sh
make        # bin/main (built-in smoke benchmark)
make lib    # lib/libmat.a
make bench  # bin/bench_matmul, bin/bench_elementwise
make run    # run bin/main
make clean
```

The library targets POSIX; link consumers with `-pthread`.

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

```
mat/include/   public headers: utils.h (Mat2/views), mul.h, elementwise.h
mat/src/       view helpers, GEMM kernels, elementwise kernels, thread pool
vendor/rng/    SplitMix64 RNG (not part of libmat)
benchmark/     standalone benchmark programs
docs/          usage examples and design notes
main.c         small benchmark / smoke test
```

## Documentation

- [docs/usage.md](docs/usage.md) - building, views, GEMM, elementwise ops.
- [docs/design.md](docs/design.md) - kernel selection, streaming, epilogue
  fusion, thread pool, performance.

## Notes

- GCC `target_clones("arch=x86-64-v3")` picks AVX2+FMA at load time; a portable
  clone is always present.
- FMA, blocking, and multithreading can change the last bits of a result
  compared with a naive triple loop.
- Formatting is enforced by `.clang-format`.
