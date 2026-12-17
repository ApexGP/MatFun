#ifndef MAT2_RUNTIME_PLATFORM_H
#define MAT2_RUNTIME_PLATFORM_H

#include <stdint.h>

// ======================= threads / mutex / condvar ==========================

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

typedef HANDLE mat2_thread_t;
typedef SRWLOCK mat2_mutex_t;
typedef CONDITION_VARIABLE mat2_cond_t;

static inline void mat2_mutex_init(mat2_mutex_t *m) {
  InitializeSRWLock(m);
}
static inline void mat2_mutex_destroy(mat2_mutex_t *m) {
  (void)m;
}
static inline void mat2_mutex_lock(mat2_mutex_t *m) {
  AcquireSRWLockExclusive(m);
}
static inline void mat2_mutex_unlock(mat2_mutex_t *m) {
  ReleaseSRWLockExclusive(m);
}
static inline void mat2_cond_init(mat2_cond_t *c) {
  InitializeConditionVariable(c);
}
static inline void mat2_cond_destroy(mat2_cond_t *c) {
  (void)c;
}
static inline void mat2_cond_wait(mat2_cond_t *c, mat2_mutex_t *m) {
  SleepConditionVariableSRW(c, m, INFINITE, 0);
}
static inline void mat2_cond_signal(mat2_cond_t *c) {
  WakeConditionVariable(c);
}
static inline void mat2_cond_broadcast(mat2_cond_t *c) {
  WakeAllConditionVariable(c);
}

static inline uint32_t mat2_detect_cores(void) {
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0601
  // Count physical cores across all processor groups (avoids SMT contention on
  // FMA execution ports and the 64-logical-CPU single-group limit of
  // GetSystemInfo).
  DWORD len = 0;
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len) &&
      GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0) {
    BYTE *buf = (BYTE *)malloc(len);
    if (buf) {
      uint32_t cores = 0;
      if (GetLogicalProcessorInformationEx(
              RelationProcessorCore,
              (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        DWORD offset = 0;
        while (offset + sizeof(DWORD) * 2 <= len) {
          const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *entry =
              (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + offset);
          if (entry->Size == 0 || entry->Size > len - offset)
            break;
          if (entry->Relationship == RelationProcessorCore)
            ++cores;
          offset += entry->Size;
        }
      }
      free(buf);
      if (cores > 0)
        return cores;
    }
  }
#endif
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwNumberOfProcessors > 0 ? (uint32_t)info.dwNumberOfProcessors
                                       : 1u;
}

typedef unsigned(__stdcall *mat2_thread_fn)(void *);
#define MAT2_THREAD_RET unsigned __stdcall
#define MAT2_THREAD_RETURN return 0

static inline int mat2_thread_create(mat2_thread_t *t, mat2_thread_fn fn,
                                     void *arg) {
  uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
  if (h == 0)
    return -1;
  *t = (HANDLE)h;
  return 0;
}

static inline void mat2_thread_join(mat2_thread_t t) {
  WaitForSingleObject(t, INFINITE);
  CloseHandle(t);
}

static inline void mat2_worker_qos_hint(void) {
  // Opt out of Windows 11 EcoQoS throttling on hybrid P/E cores. Loaded
  // dynamically so binaries remain compatible with older Windows versions
  // and SDK/MinGW headers.
  typedef BOOL(WINAPI * SetThreadInformationFn)(HANDLE, int, LPVOID, DWORD);
  struct {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
  } throttling = {1u, 1u, 0u}; // CURRENT_VERSION=1, EXECUTION_SPEED=1, off=0
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  if (!k32)
    return;
  FARPROC proc = GetProcAddress(k32, "SetThreadInformation");
  if (!proc)
    return;
  SetThreadInformationFn fn = NULL;
  memcpy(&fn, &proc, sizeof(fn));
  // ThreadPowerThrottling == 3 in THREAD_INFORMATION_CLASS.
  fn(GetCurrentThread(), 3, &throttling, (DWORD)sizeof(throttling));
}

#define MAT2_STATIC_MUTEX_INIT SRWLOCK_INIT

#else // POSIX (macOS, Linux, BSD)

#include <pthread.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/qos.h>
#endif

typedef pthread_t mat2_thread_t;
typedef pthread_mutex_t mat2_mutex_t;
typedef pthread_cond_t mat2_cond_t;

static inline void mat2_mutex_init(mat2_mutex_t *m) {
  pthread_mutex_init(m, NULL);
}
static inline void mat2_mutex_destroy(mat2_mutex_t *m) {
  pthread_mutex_destroy(m);
}
static inline void mat2_mutex_lock(mat2_mutex_t *m) {
  pthread_mutex_lock(m);
}
static inline void mat2_mutex_unlock(mat2_mutex_t *m) {
  pthread_mutex_unlock(m);
}
static inline void mat2_cond_init(mat2_cond_t *c) {
  pthread_cond_init(c, NULL);
}
static inline void mat2_cond_destroy(mat2_cond_t *c) {
  pthread_cond_destroy(c);
}
static inline void mat2_cond_wait(mat2_cond_t *c, mat2_mutex_t *m) {
  pthread_cond_wait(c, m);
}
static inline void mat2_cond_signal(mat2_cond_t *c) {
  pthread_cond_signal(c);
}
static inline void mat2_cond_broadcast(mat2_cond_t *c) {
  pthread_cond_broadcast(c);
}

static inline uint32_t mat2_detect_cores(void) {
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? (uint32_t)n : 1u;
}

typedef void *(*mat2_thread_fn)(void *);
#define MAT2_THREAD_RET void *
#define MAT2_THREAD_RETURN return NULL

static inline int mat2_thread_create(mat2_thread_t *t, mat2_thread_fn fn,
                                     void *arg) {
  return pthread_create(t, NULL, fn, arg);
}

static inline void mat2_thread_join(mat2_thread_t t) {
  pthread_join(t, NULL);
}

static inline void mat2_worker_qos_hint(void) {
#if defined(__APPLE__)
  // Hint macOS scheduler to schedule workers on performance cores rather than
  // throttling them in background queues.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
}

#define MAT2_STATIC_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#endif

// ============================ atomic helpers ================================

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>

typedef volatile long mat2_atomic_u32;

// Plain non-locking loads avoid locked-RMW cache-line bouncing during worker
// spin waits. On x86/x64 TSO, aligned 32-bit volatile loads are acquire and
// paired with full-barrier _InterlockedExchange stores for seq_cst; on
// ARM64/ARM32, explicit inner-shareable DMB fences provide acquire/release/
// seq_cst without dirtying shared cache lines.
static inline uint32_t mat2_load_rlx(mat2_atomic_u32 *p) {
#if defined(_M_ARM64) || defined(_M_ARM)
  return (uint32_t)__iso_volatile_load32((const volatile int *)p);
#else
  return (uint32_t)(*p);
#endif
}
static inline uint32_t mat2_load_acq(mat2_atomic_u32 *p) {
#if defined(_M_ARM64)
  uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
  __dmb(_ARM64_BARRIER_ISH);
  return v;
#elif defined(_M_ARM)
  uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
  __dmb(_ARM_BARRIER_ISH);
  return v;
#elif defined(_M_IX86) || defined(_M_X64)
  uint32_t v = (uint32_t)(*p);
  _ReadWriteBarrier();
  return v;
#else
  uint32_t v = (uint32_t)(*p);
  MemoryBarrier();
  return v;
#endif
}
static inline uint32_t mat2_load_sc(mat2_atomic_u32 *p) {
#if defined(_M_ARM64)
  __dmb(_ARM64_BARRIER_ISH);
  uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
  __dmb(_ARM64_BARRIER_ISH);
  return v;
#elif defined(_M_ARM)
  __dmb(_ARM_BARRIER_ISH);
  uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int *)p);
  __dmb(_ARM_BARRIER_ISH);
  return v;
#elif defined(_M_IX86) || defined(_M_X64)
  uint32_t v = (uint32_t)(*p);
  _ReadWriteBarrier();
  return v;
#else
  MemoryBarrier();
  uint32_t v = (uint32_t)(*p);
  MemoryBarrier();
  return v;
#endif
}
static inline void mat2_store_rel(mat2_atomic_u32 *p, uint32_t v) {
#if defined(_M_ARM64)
  __dmb(_ARM64_BARRIER_ISH);
  __iso_volatile_store32((volatile int *)p, (int)v);
#elif defined(_M_ARM)
  __dmb(_ARM_BARRIER_ISH);
  __iso_volatile_store32((volatile int *)p, (int)v);
#elif defined(_M_IX86) || defined(_M_X64)
  _ReadWriteBarrier();
  *p = (long)v;
#else
  MemoryBarrier();
  *p = (long)v;
#endif
}
static inline void mat2_store_sc(mat2_atomic_u32 *p, uint32_t v) {
  _InterlockedExchange(p, (long)v);
}
static inline uint32_t mat2_fetch_add_rlx(mat2_atomic_u32 *p, uint32_t v) {
#if defined(_M_ARM64) || defined(_M_ARM)
  return (uint32_t)_InterlockedExchangeAdd_nf(p, (long)v);
#else
  return (uint32_t)_InterlockedExchangeAdd(p, (long)v);
#endif
}
static inline uint32_t mat2_fetch_add_sc(mat2_atomic_u32 *p, uint32_t v) {
  return (uint32_t)_InterlockedExchangeAdd(p, (long)v);
}
static inline uint32_t mat2_exchange_sc(mat2_atomic_u32 *p, uint32_t v) {
  return (uint32_t)_InterlockedExchange(p, (long)v);
}
static inline void mat2_cpu_pause(void) {
#if defined(_M_ARM64) || defined(_M_ARM)
  __yield();
#elif defined(_M_IX86) || defined(_M_X64)
  _mm_pause();
#endif
}

#else // GCC / Clang (including clang-cl and MinGW)

typedef uint32_t mat2_atomic_u32;

static inline uint32_t mat2_load_rlx(mat2_atomic_u32 *p) {
  return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline uint32_t mat2_load_sc(mat2_atomic_u32 *p) {
  return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static inline uint32_t mat2_load_acq(mat2_atomic_u32 *p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void mat2_store_sc(mat2_atomic_u32 *p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static inline void mat2_store_rel(mat2_atomic_u32 *p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline uint32_t mat2_fetch_add_rlx(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
static inline uint32_t mat2_fetch_add_sc(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
static inline uint32_t mat2_exchange_sc(mat2_atomic_u32 *p, uint32_t v) {
  return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}
static inline void mat2_cpu_pause(void) {
#if defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}
#endif

#endif // MAT2_RUNTIME_PLATFORM_H
