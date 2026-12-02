#ifndef VELRI_LIB_PLATFORM_H
#define VELRI_LIB_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

/*
 * Portable OS-agnostic primitives implemented by Velri-lib's platform layer.
 * Safe for upper layers (e.g. Velri engine) to reuse directly without duplicating
 * POSIX/Win32 alignment, CPU pause, thread, mutex, or condition-variable wrappers.
 */

/* ---- Aligned Host Memory ---- */
void *velri_os_aligned_alloc(size_t align, size_t bytes);
void velri_os_aligned_free(void *ptr);

/* ---- CPU Pause Hint & Monotonic Clock ---- */
void velri_os_cpu_relax(void);
uint64_t velri_os_monotonic_ns(void);

/* ---- Threads, Mutex, Condition Variable ---- */
typedef struct velri_os_thread velri_os_thread;
typedef struct velri_os_mutex velri_os_mutex;
typedef struct velri_os_cond velri_os_cond;

typedef void (*velri_os_thread_fn)(void *arg);

bool velri_os_thread_spawn(velri_os_thread **out_thread, velri_os_thread_fn fn, void *arg);
void velri_os_thread_join(velri_os_thread *thread);

bool velri_os_mutex_create(velri_os_mutex **out_mtx);
void velri_os_mutex_destroy(velri_os_mutex *mtx);
void velri_os_mutex_lock(velri_os_mutex *mtx);
void velri_os_mutex_unlock(velri_os_mutex *mtx);

bool velri_os_cond_create(velri_os_cond **out_cv);
void velri_os_cond_destroy(velri_os_cond *cv);
void velri_os_cond_wait(velri_os_cond *cv, velri_os_mutex *mtx);
void velri_os_cond_signal(velri_os_cond *cv);
void velri_os_cond_broadcast(velri_os_cond *cv);

#endif /* VELRI_LIB_PLATFORM_H */
