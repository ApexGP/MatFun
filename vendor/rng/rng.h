#ifndef RNG_H
#define RNG_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// SplitMix64 generator: the state is owned by the caller, so it is reentrant
// and can drive multiple independent streams.
typedef struct Rng {
  uint64_t state;
} Rng;

void rng_seed(Rng *rng, uint64_t seed);
uint64_t rng_u(Rng *rng);
float rng_f(Rng *rng);

#ifdef __cplusplus
}
#endif

#endif // RNG_H
