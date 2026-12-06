# Usage

## Building and linking

```sh
make lib
cc -O2 -Imat/include app.c -Llib -lmat -pthread -o app
```

`libmat.a` depends only on libc and pthreads. The RNG lives in `vendor/rng` and
is linked separately when needed.

## The `Mat2` view

`Mat2` describes a two-dimensional view; it never owns memory.

```c
typedef struct {
  uint32_t rows, cols;
  uint32_t row_stride; // in elements
  uint32_t col_stride; // 1 for a contiguous row-major matrix
  float *data;
} Mat2;
```

Element `(i, j)` is `data[i*row_stride + j*col_stride]`. Every view must have
`row_stride == 1` (transposed) or `col_stride == 1` (row-major); all views built
by this library satisfy that contract.

```c
float buf[6] = {1, 2, 3, 4, 5, 6};
Mat2 m = {2, 3, 3, 1, buf};      // 2x3 row-major
Mat2 t = transposeMat2(&m);      // 3x2 transposed view, shares buf

/* Padded row-major matrix: 2 rows of 10 elements, 3 used. */
float padded[20];
Mat2 p = {2, 3, 10, 1, padded};

/* Sub-matrix view starting at (row 1, column 2). */
Mat2 sub = {2, 2, 10, 1, padded + 1 * 10 + 2};
```

## Multiplication

```c
void mulMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);
void gemmMat2(Mat2 *C, const Mat2 *A, const Mat2 *B, float alpha,
              const Mat2 *D, float beta);
```

Shapes: `A` is M x K, `B` is K x N, `C` is M x N.

- `mulMat2` overwrites every element of `C`; `C` must not overlap `A` or `B`.
- `gemmMat2` computes `C = alpha * A * B + beta * D`:
  - `alpha == 0` returns `C = beta * D` without reading `A` or `B`.
  - `beta == 0` or `D == NULL` drops the `D` term and zero-initializes `C`.
  - `D` may be the same view as `C`, e.g. `gemmMat2(&C, &A, &B, 1, &C, 0.5)`.
  - Otherwise `C` and `D` must not overlap `A` or `B`.

Results can differ from a naive triple loop in the last bits: FMA, blocked
summation, and multithreading change the rounding order. See `mat/include/mul.h`
for the authoritative contract.

## Elementwise operations

```c
void addMat2(Mat2 *C, const Mat2 *A, const Mat2 *B);      // C = A + B
void addMat2InPlace(Mat2 *A, const Mat2 *B);              // A += B
void axpyMat2(Mat2 *Y, float alpha, const Mat2 *X);       // Y += alpha * X
```

All operands must have matching shapes. `addMat2` requires `C` to be disjoint
from `A`/`B`; `addMat2InPlace` requires `A` and `B` to be disjoint; `axpyMat2`
requires `Y` and `X` to be disjoint. Column-contiguous views use SIMD fast
paths; transposed/strided views fall back to scalar paths.

## Runtime behaviour

- Large problems run on a shared cross-platform thread pool (POSIX pthreads /
  Windows native threads) using dynamic atomic chunking so heterogeneous P+E
  cores stay balanced. The calling thread participates directly in execution.
- Configure the thread count with `mat2SetNumThreads(n)` (`0` restores the
  default), `mat2GetNumThreads()`, or the `MAT2_NUM_THREADS` environment
  variable.
- Hand-written SIMD microkernels are selected automatically: ARM64 NEON 8x12,
  x86-64 AVX2+FMA 6x16 (compile-time or runtime dispatch), and a portable 4x8
  fallback.
- Override tuning constants at build time, e.g.
  `make CFLAGS='-O2 -Wall -Wextra -pthread -Imat/include -Ivendor/rng
  -DMAT2_MAX_THREADS=4'`.

## Benchmarks

```sh
make bench
bin/bench_matmul 1024 5
bin/bench_elementwise 4096 5
```
