#include "rng.h"

// Output mixer (Stafford's mix13): xor-shift right spreads high bits into low
// bits, and odd-constant multiplication spreads low bits back up. Both steps
// are bijections, so the 2^64 period of the state sequence is preserved.
static uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void rng_seed(Rng *rng, uint64_t seed) {
  rng->state = seed;
}

uint64_t rng_u(Rng *rng) {
  // 0x9E3779B97F4A7C15 is the 64-bit golden-ratio constant; an odd increment
  // makes the state visit all 2^64 values.
  rng->state += 0x9E3779B97F4A7C15ULL;
  return mix64(rng->state);
}

float rng_f(Rng *rng) {
  // A float has a 24-bit mantissa: take the top 24 bits and scale by 2^-24.
  // The result is exact and uniform over [0, 1).
  return (float)(rng_u(rng) >> 40) * 0x1p-24f;
}
