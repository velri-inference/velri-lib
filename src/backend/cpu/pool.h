#ifndef VELRI_PLATFORM_POOL_H
#define VELRI_PLATFORM_POOL_H

#include "cpu_constants.h"
#include "os.h"
#include "velri_lib/types.h"

/*
 * Internal persistent multi-tenant low-latency worker pool owned by the CPU backend.
 * Multiple concurrent callers may submit parallel jobs simultaneously without falling back
 * to single-threaded execution; workers dynamically claim tasks, briefly spin (~200 us)
 * for back-to-back ops, and park on a single shared condition variable when idle.
 */
enum {
    VELRI_POOL_MAX_WORKERS = 256,
    VELRI_POOL_MAX_JOBS    = 16
};

#define VELRI_POOL_SCRATCH_BYTES ((size_t)VELRI_CPU_SCRATCH_BYTES)

typedef enum {
    VELRI_POOL_AFFINITY_AUTO     = 0,
    VELRI_POOL_AFFINITY_NONE     = 1,
    VELRI_POOL_AFFINITY_REQUIRED = 2
} velri_pool_affinity;

typedef struct velri_pool velri_pool;

typedef void (*velri_parallel_fn)(void *ctx, size_t task_id, size_t num_tasks);

velri_status velri_pool_create(size_t num_workers, velri_pool **out_pool);
velri_status velri_pool_create_ex(size_t num_workers, velri_pool_affinity affinity,
                                  velri_pool **out_pool);
void velri_pool_destroy(velri_pool *pool);

bool velri_pool_is_pinned(const velri_pool *pool);

/* Acquire/release caller affinity guard once per batch (eliminating per-op affinity syscalls). */
void velri_pool_batch_begin(velri_pool *pool, velri_os_affinity_guard *guard);
void velri_pool_batch_end(const velri_os_affinity_guard *guard);

/* 64-byte-aligned 256 KiB per-worker / per-caller heap scratch (0 hot-path allocs). */
void *velri_pool_tls_scratch(void);

/* Dispatch `fn` synchronously across `min(active_workers, pool->num_workers)` tasks. */
void velri_pool_parallel(velri_pool *pool, size_t active_workers, velri_parallel_fn fn, void *ctx);

/* Dispatch `fn` across `num_tasks` tasks with dynamic chunk stealing across all pool workers. */
void velri_pool_parallel_for(velri_pool *pool, size_t num_tasks, velri_parallel_fn fn, void *ctx);

#endif /* VELRI_PLATFORM_POOL_H */
