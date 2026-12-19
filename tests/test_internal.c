#include "internal.h"
#include "kernels/gemm_kernel.h"
#include <stdint.h>
#include <stdio.h>

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL [%s]\n", msg);                                     \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

int main(void) {
  // 1. Overflow-safe integer helpers at uint32_t extremes.
  CHECK(mat2_ceil_div_u32(UINT32_MAX, 1u) == UINT32_MAX, "ceil_div max/1");
  CHECK(mat2_ceil_div_u32(UINT32_MAX, 8u) == 536870912u, "ceil_div max/8");
  CHECK(mat2_ceil_div_u32(0u, 12u) == 0u, "ceil_div 0/12");
  CHECK(mat2_round_up_u64((uint64_t)UINT32_MAX, 16u) == 4294967296ULL,
        "round_up_u64 max");
  CHECK(mat2_round_up_u64(32u, 16u) == 32u, "round_up_u64 exact");

  // 2. Small GEMM stays on stack without heap allocation.
  MAT2_ALIGN(64) float stack_buf[MATMUL_STACK_PACKB_FLOATS];
  Mat2PackBScratch s_small = mat2GemmAcquirePackB(
      32u, 64u, 12u, MATMUL_KC, 0u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_small.data == stack_buf && s_small.heap == NULL, "small uses stack");
  CHECK(s_small.kc_block == MATMUL_KC, "small kc_block");
  mat2GemmReleasePackB(&s_small);

  // 3. Large GEMM allocates 64-byte aligned heap buffer and releases cleanly.
  Mat2PackBScratch s_large = mat2GemmAcquirePackB(
      1024u, 384u, 12u, MATMUL_KC, 0u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_large.heap != NULL && s_large.data == s_large.heap,
        "large uses heap");
  CHECK(((uintptr_t)s_large.data & 63u) == 0u, "large 64B aligned");
  mat2GemmReleasePackB(&s_large);
  CHECK(s_large.heap == NULL, "release nulls heap");

  // 4. OOM / overflow fallback into stack_buf:
  // Passing max_kc_cap = UINT32_MAX and max_nc_cap = UINT32_MAX exceeds
  // SIZE_MAX / sizeof(float), exercising the stack fallback deterministically
  // without triggering allocator aborts under ASan.
  Mat2PackBScratch s_oom =
      mat2GemmAcquirePackB(UINT32_MAX, UINT32_MAX, 12u, UINT32_MAX, UINT32_MAX,
                           stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_oom.data == stack_buf && s_oom.heap == NULL, "oom uses stack_buf");
  CHECK(s_oom.kc_block > 0u && s_oom.kc_block <= 64u, "oom kc_block <= 64");
  CHECK(s_oom.nc_block >= 12u && (s_oom.nc_block % 12u) == 0u,
        "oom nc_block aligned to NR");
  CHECK((size_t)s_oom.kc_block * s_oom.nc_block <= MATMUL_STACK_PACKB_FLOATS,
        "oom fits in stack_buf");
  mat2GemmReleasePackB(&s_oom);

  // 5. Tiny stack_cap OOM fallback clamps kc_block <= max_kc_cap and respects
  // max_nc_cap.
  Mat2PackBScratch s_tiny = mat2GemmAcquirePackB(
      UINT32_MAX, UINT32_MAX, 16u, UINT32_MAX, UINT32_MAX, stack_buf, 128u);
  CHECK(s_tiny.data == stack_buf && s_tiny.heap == NULL, "tiny oom stack");
  CHECK(s_tiny.nc_block == 16u && s_tiny.kc_block == 8u, "tiny oom 16x8");
  CHECK((size_t)s_tiny.kc_block * s_tiny.nc_block <= 128u, "tiny oom fits");
  mat2GemmReleasePackB(&s_tiny);

  // 6. Degenerate K == 0 / NR == 0 preconditions do not divide by zero.
  Mat2PackBScratch s_deg = mat2GemmAcquirePackB(
      64u, 0u, 0u, 32u, 48u, stack_buf, MATMUL_STACK_PACKB_FLOATS);
  CHECK(s_deg.data == stack_buf && s_deg.kc_block == 32u, "degenerate safe");
  mat2GemmReleasePackB(&s_deg);

  if (g_failures == 0) {
    printf("ALL INTERNAL TESTS PASSED\n");
    return 0;
  }
  fprintf(stderr, "INTERNAL TOTAL FAILURES: %d\n", g_failures);
  return 1;
}
