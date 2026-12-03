#ifndef VELRI_PLATFORM_OS_H
#define VELRI_PLATFORM_OS_H

#include <velri_lib/platform.h>

#include <stddef.h>
#include <stdint.h>

/*
 * Single OS abstraction boundary for Velri-lib.
 *
 * All OS-specific headers (<pthread.h>, <windows.h>, <dlfcn.h>, <unistd.h>,
 * <time.h>) live strictly in `os_posix.c` and `os_win32.c`.
 * Aligned memory, `velri_os_cpu_relax`, and thread/mutex/cond primitives are
 * declared in public `<velri_lib/platform.h>`.
 */

/* Shared alignment/size validation helper for `velri_os_aligned_alloc` implementations. */
static inline bool velri_os_aligned_size(size_t align, size_t bytes, size_t *out_align,
                                         size_t *out_sz) {
    size_t eff = (align < sizeof(void *)) ? sizeof(void *) : align;
    if ((eff & (eff - 1U)) != 0U) {
        return false;
    }
    size_t req = bytes ? bytes : 1U;
    if (req > SIZE_MAX - (eff - 1U)) {
        return false;
    }
    *out_align = eff;
    *out_sz = (req + (eff - 1U)) & ~(eff - 1U);
    return true;
}

/* ---- Static Process-Global Blocking Locks (Zero Heap Allocation) ---- */
typedef enum {
    VELRI_OS_STATIC_LOCK_LOADER = 0,
    VELRI_OS_STATIC_LOCK_COUNT
} velri_os_static_lock_id;
void velri_os_static_lock_acquire(velri_os_static_lock_id id);
void velri_os_static_lock_release(velri_os_static_lock_id id);

/* ---- Sleep ---- */
void velri_os_sleep_ms(uint32_t ms);

/* ---- Dynamic Shared Library Loading ---- */
typedef struct velri_os_lib velri_os_lib;
/* Try loading each library name in a nullptr-terminated candidate list in order. */
velri_os_lib *velri_os_dlopen(const char *const *candidates);
void *velri_os_dlsym(velri_os_lib *lib, const char *symbol);
void velri_os_dlclose(velri_os_lib *lib);

/* ---- CPU Hints ---- */
int velri_os_hardware_threads(void);
/* Count accessible physical cores. Zero means the platform could not identify them. */
uint32_t velri_os_available_physical_cores(void);

/* Process-coordinated 1-to-1 physical-core pinning plan for a worker pool.
 * Returns nullptr when pinning is unsupported, topology is untrusted,
 * or concurrent pools oversubscribe available physical cores. */
typedef struct velri_os_pin_plan velri_os_pin_plan;
bool velri_os_pin_supported(void);
velri_os_pin_plan *velri_os_pin_acquire(size_t num_workers);
void velri_os_pin_release(velri_os_pin_plan *plan);
/* Pin worker thread `worker_id` (1..num_workers-1) to its reserved physical core.
 * Returns true if the OS applied the requested affinity mask. */
bool velri_os_pin_worker(const velri_os_pin_plan *plan, size_t worker_id);
/* Temporarily exclude all pinned worker cores (and their SMT siblings) from the
 * caller thread's affinity mask during a parallel section, restoring the caller's
 * exact prior mask on leave (zero heap allocations on the hot path). */
typedef struct {
    const velri_os_pin_plan *plan;
    size_t mask_bytes;
    uint64_t saved_words[16]; /* Inline thread-private cpu_set storage (up to 1024 CPUs, 0 alloc). */
    bool active;
} velri_os_affinity_guard;
void velri_os_caller_guard_enter(const velri_os_pin_plan *plan, velri_os_affinity_guard *guard);
void velri_os_caller_guard_leave(const velri_os_affinity_guard *guard);
size_t velri_os_ctz64(uint64_t x);

/* ---- Persistent Per-User Binary Cache Files (Pipeline / Kernel Caches) ---- */
/* Read `<cache_dir>/velri/<filename>` (capped at `max_bytes`). Caller frees `*out_data` via `free`. */
bool velri_os_cache_read(const char *filename, size_t max_bytes, void **out_data,
                         size_t *out_bytes);
/* Atomically write `<cache_dir>/velri/<filename>` via temp file + rename. */
bool velri_os_cache_write_atomic(const char *filename, const void *data, size_t bytes);

#endif /* VELRI_PLATFORM_OS_H */
