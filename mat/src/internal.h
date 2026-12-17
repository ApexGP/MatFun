#ifndef MAT2_INTERNAL_H
#define MAT2_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

// Architecture feature detection for hand-written SIMD microkernels.
#if defined(__aarch64__) || defined(_M_ARM64)
#define MAT2_HAVE_NEON 1
#else
#define MAT2_HAVE_NEON 0
#endif

#if defined(__AVX2__) && defined(__FMA__)
#define MAT2_HAVE_AVX2_STATIC 1
#else
#define MAT2_HAVE_AVX2_STATIC 0
#endif

#if !MAT2_HAVE_AVX2_STATIC && (defined(__x86_64__) || defined(_M_X64)) &&      \
    (defined(__GNUC__) || defined(__clang__))
#define MAT2_HAVE_AVX2_RUNTIME 1
#else
#define MAT2_HAVE_AVX2_RUNTIME 0
#endif

// Multi-version fallback for auto-vectorized kernels on GCC x86 builds.
#if defined(__GNUC__) && !defined(__clang__) &&                                \
    (defined(__x86_64__) || defined(__i386__))
#define MAT2_SIMD __attribute__((target_clones("arch=x86-64-v3", "default")))
#else
#define MAT2_SIMD
#endif

#if defined(_MSC_VER)
#define MAT2_ALIGN(n) __declspec(align(n))
#define MAT2_NOINLINE __declspec(noinline)
#include <malloc.h>
static inline void *mat2_aligned_alloc(size_t alignment, size_t size) {
  return _aligned_malloc(size, alignment);
}
static inline void mat2_aligned_free(void *ptr) {
  _aligned_free(ptr);
}
#else
#define MAT2_ALIGN(n) __attribute__((aligned(n)))
#if defined(__GNUC__) || defined(__clang__)
#define MAT2_NOINLINE __attribute__((noinline))
#else
#define MAT2_NOINLINE
#endif
static inline void *mat2_aligned_alloc(size_t alignment, size_t size) {
  void *ptr = NULL;
  if (posix_memalign(&ptr, alignment, size) != 0)
    return NULL;
  return ptr;
}
static inline void mat2_aligned_free(void *ptr) {
  free(ptr);
}
#endif

// Widened integer helpers (b must be > 0).
// mat2_ceil_div_u32 never overflows for any uint32_t a, b > 0.
// mat2_round_up_u64 is intended for uint32_t-scale dimensions widened to
// uint64_t (caller ensures the rounded multiple fits in uint64_t).
static inline uint32_t mat2_ceil_div_u32(uint32_t a, uint32_t b) {
  return (uint32_t)(((uint64_t)a + (uint64_t)b - 1u) / (uint64_t)b);
}

static inline uint64_t mat2_round_up_u64(uint64_t a, uint64_t b) {
  uint64_t rem = a % b;
  return rem == 0 ? a : a + (b - rem);
}

#if MAT2_HAVE_AVX2_RUNTIME
static inline int mat2_cpu_has_avx2_fma(void) {
  static int cached = -1;
  int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (v < 0) {
    v = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1
                                                                          : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
  }
  return v;
}
#endif

#endif // MAT2_INTERNAL_H
