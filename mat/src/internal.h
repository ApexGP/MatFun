#ifndef MAT2_INTERNAL_H
#define MAT2_INTERNAL_H

// Multi-version the hot kernels: an x86-64-v3 (AVX2+FMA) clone is selected at
// load time when the CPU supports it, otherwise the portable default is used.
#if defined(__GNUC__) && !defined(__clang__) &&                                 \
    (defined(__x86_64__) || defined(__i386__))
#define MAT2_SIMD __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define MAT2_SIMD
#endif

// Hot kernels must take raw `restrict` pointers as parameters. Addressing
// through a `Mat2 *` instead makes GCC drop auto-vectorization.

#endif // MAT2_INTERNAL_H
