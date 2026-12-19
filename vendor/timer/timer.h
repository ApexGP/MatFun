#ifndef VENDOR_TIMER_H
#define VENDOR_TIMER_H

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static inline double timer_now_ms(void) {
  LARGE_INTEGER freq, now;
  if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0)
    return 0.0;
  QueryPerformanceCounter(&now);
  return (double)now.QuadPart * 1e3 / (double)freq.QuadPart;
}
#else
#include <time.h>

static inline double timer_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}
#endif

#endif // VENDOR_TIMER_H
