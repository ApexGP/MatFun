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

// MSVC /arch:AVX2 enables both AVX2 and FMA3 without defining __FMA__.
// Define MAT2_FORCE_RUNTIME_AVX2 when compiling only the AVX2 kernel TUs with
// /arch:AVX2 so they keep exporting the runtime-dispatch symbol names instead
// of colliding with ew_scalar.c / gemm_scalar.c.
#if !defined(MAT2_FORCE_RUNTIME_AVX2) && defined(__AVX2__) &&                  \
    (defined(__FMA__) || (defined(_MSC_VER) && !defined(__clang__)))
#define MAT2_HAVE_AVX2_STATIC 1
#else
#define MAT2_HAVE_AVX2_STATIC 0
#endif

#if !MAT2_HAVE_AVX2_STATIC && (defined(__x86_64__) || defined(_M_X64)) &&      \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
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

#if defined(_MSC_VER) && !defined(__clang__)
#define MAT2_ALIGN(n) __declspec(align(n))
#define MAT2_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define MAT2_ALIGN(n) __attribute__((aligned(n)))
#define MAT2_NOINLINE __attribute__((noinline))
#else
#define MAT2_ALIGN(n)
#define MAT2_NOINLINE
#endif

#if defined(_WIN32)
#include <malloc.h>
static inline void *mat2_aligned_alloc(size_t alignment, size_t size) {
  return _aligned_malloc(size, alignment);
}
static inline void mat2_aligned_free(void *ptr) {
  _aligned_free(ptr);
}
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L &&              \
    (!defined(__APPLE__) ||                                                    \
     (defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) &&                \
      __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 101500))
// Standard ISO C11 aligned_alloc avoids needing _POSIX_C_SOURCE under -std=c11;
// C11 requires size to be a multiple of alignment.
static inline void *mat2_aligned_alloc(size_t alignment, size_t size) {
  if (alignment == 0)
    return NULL;
  if (size == 0)
    size = alignment;
  size_t rem = size % alignment;
  if (rem != 0) {
    if (size > SIZE_MAX - (alignment - rem))
      return NULL;
    size += alignment - rem;
  }
  return aligned_alloc(alignment, size);
}
static inline void mat2_aligned_free(void *ptr) {
  free(ptr);
}
#else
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
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
static inline int mat2_cpu_has_avx2_fma(void) {
  static volatile long cached = -1;
  long v = cached;
  if (v < 0) {
    int regs[4] = {0, 0, 0, 0};
    int ok = 0;
    __cpuid(regs, 0);
    if (regs[0] >= 7) {
      __cpuid(regs, 1);
      int osxsave = (regs[2] & (1 << 27)) != 0;
      int avx = (regs[2] & (1 << 28)) != 0;
      int fma = (regs[2] & (1 << 12)) != 0;
      if (osxsave && avx && fma && ((_xgetbv(0) & 0x6) == 0x6)) {
        __cpuidex(regs, 7, 0);
        ok = (regs[1] & (1 << 5)) != 0;
      }
    }
    v = ok ? 1 : 0;
    _InterlockedExchange(&cached, v);
  }
  return (int)v;
}
#else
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
#endif

#endif // MAT2_INTERNAL_H
