#include "os.h"
#include "pool.h"
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

/*
 * Persistent multi-tenant low-latency worker pool (100% OS-agnostic C23; all OS
 * primitives live in `os.h`).
 *
 * Concurrency & Memory Model:
 *   - Up to `VELRI_POOL_MAX_JOBS` callers submit concurrently into independent job slots.
 *   - Workers and callers claim tasks dynamically via `job->next_task`, eliminating both
 *     multi-slot single-thread collapse and hybrid P+E core stragglers.
 *   - `job->readers` refcounts workers inspecting a slot; callers drain `readers == 0`
 *     after clearing `job->active` before releasing the slot (zero ABA / reuse races).
 *   - `pool->runnable_mask` + `pool->parked_count` uphold Dekker's invariant with a single
 *     shared `wake_mtx`/`wake_cv` and a 200 us spin window (zero lost wakeups).
 */

static_assert(VELRI_POOL_MAX_WORKERS > 0 && VELRI_POOL_MAX_WORKERS <= 65535,
              "VELRI_POOL_MAX_WORKERS must fit in 16 bits");
static_assert(VELRI_POOL_MAX_JOBS > 0 && VELRI_POOL_MAX_JOBS <= 64 &&
                  (VELRI_POOL_MAX_JOBS & (VELRI_POOL_MAX_JOBS - 1)) == 0,
              "VELRI_POOL_MAX_JOBS must be a power of two <= 64");

static const uint64_t kPoolSpinNs = UINT64_C(200000); /* 200 us fast back-to-back spin */

static thread_local void *g_tls_worker_scratch = nullptr;
static thread_local uint32_t g_tls_batch_guard_depth = 0U;

typedef struct {
    alignas(64) atomic_flag slot_taken;
    atomic_bool active;
    size_t num_tasks;
    velri_parallel_fn fn;
    void *ctx;
    void *caller_scratch;
    alignas(64) _Atomic int readers;
    alignas(64) _Atomic uint64_t remaining_mask;
    alignas(64) _Atomic size_t next_task;
    alignas(64) _Atomic size_t done_tasks;
} velri_pool_job;

typedef struct {
    alignas(64) atomic_bool started;
    atomic_bool pin_ok;
    size_t worker_id;
    velri_pool *pool;
    velri_os_thread *thread;
    void *scratch;
} velri_worker_slot;

struct velri_pool {
    size_t num_workers;
    velri_os_pin_plan *pin_plan;
    velri_os_mutex *wake_mtx;
    velri_os_cond *wake_cv;
    velri_os_mutex *overflow_mtx;
    void *overflow_scratch;
    velri_worker_slot *slots;

    alignas(64) atomic_bool stopping;
    alignas(64) _Atomic uint64_t runnable_mask;
    alignas(64) _Atomic uint32_t parked_count;
    alignas(64) velri_pool_job jobs[VELRI_POOL_MAX_JOBS];
};

static inline uint32_t pool_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t n = 0U;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1U;
        ++n;
    }
    return n;
#endif
}

static bool claim_and_run_tasks(velri_pool *pool, uint32_t job_idx, velri_pool_job *job, size_t nt,
                                size_t pref_wid, velri_parallel_fn fn, void *ctx) {
    const uint64_t job_bit = UINT64_C(1) << job_idx;
    bool ran_any = false;
    if (nt <= 64U) {
        /* Claim this worker's home task first to preserve per-CCD L3 cache affinity across calls,
         * then steal any remaining tasks (preferring same-CCD neighbors) for full work-stealing. */
        if (pref_wid < nt) {
            const uint64_t my_bit = UINT64_C(1) << pref_wid;
            if ((atomic_load_explicit(&job->remaining_mask, memory_order_relaxed) & my_bit) != 0U) {
                uint64_t prev = atomic_fetch_and_explicit(&job->remaining_mask, ~my_bit,
                                                          memory_order_relaxed);
                if ((prev & my_bit) != 0U) {
                    if ((prev & ~my_bit) == 0U) {
                        atomic_fetch_and_explicit(&pool->runnable_mask, ~job_bit,
                                                  memory_order_release);
                    }
                    fn(ctx, pref_wid, nt);
                    atomic_fetch_add_explicit(&job->done_tasks, 1U, memory_order_release);
                    ran_any = true;
                    if ((prev & ~my_bit) == 0U) {
                        return true;
                    }
                }
            }
        }
        const uint32_t shift = (uint32_t)(pref_wid & 63U);
        for (;;) {
            uint64_t rem = atomic_load_explicit(&job->remaining_mask, memory_order_relaxed);
            if (rem == 0U) break;
            uint64_t hi = rem >> shift;
            uint32_t bit = hi ? (shift + pool_ctz64(hi)) : pool_ctz64(rem);
            uint64_t mask = UINT64_C(1) << bit;
            uint64_t prev =
                atomic_fetch_and_explicit(&job->remaining_mask, ~mask, memory_order_relaxed);
            if ((prev & mask) == 0U) continue;
            if ((prev & ~mask) == 0U) {
                atomic_fetch_and_explicit(&pool->runnable_mask, ~job_bit, memory_order_release);
            }
            fn(ctx, (size_t)bit, nt);
            atomic_fetch_add_explicit(&job->done_tasks, 1U, memory_order_release);
            ran_any = true;
            if ((prev & ~mask) == 0U) break;
        }
        return ran_any;
    }
    for (;;) {
        if (atomic_load_explicit(&job->next_task, memory_order_relaxed) >= nt) break;
        size_t t = atomic_fetch_add_explicit(&job->next_task, 1U, memory_order_relaxed);
        if (t >= nt) break;
        if (t + 1U == nt) {
            atomic_fetch_and_explicit(&pool->runnable_mask, ~job_bit, memory_order_release);
        }
        fn(ctx, t, nt);
        atomic_fetch_add_explicit(&job->done_tasks, 1U, memory_order_release);
        ran_any = true;
        if (t + 1U == nt) break;
    }
    return ran_any;
}

static bool run_job_tasks(velri_pool *pool, uint32_t job_idx, size_t wid) {
    velri_pool_job *job = &pool->jobs[job_idx];
    atomic_fetch_add_explicit(&job->readers, 1, memory_order_seq_cst);
    bool ran_any = false;
    if (atomic_load_explicit(&job->active, memory_order_seq_cst)) {
        ran_any = claim_and_run_tasks(pool, job_idx, job, job->num_tasks, wid, job->fn, job->ctx);
    }
    atomic_fetch_sub_explicit(&job->readers, 1, memory_order_release);
    return ran_any;
}

static bool spin_wait_work(velri_pool *pool, int iters) {
    for (int spin = 0; spin < iters; ++spin) {
        velri_os_cpu_relax();
        if (atomic_load_explicit(&pool->runnable_mask, memory_order_acquire) != 0U ||
            atomic_load_explicit(&pool->stopping, memory_order_relaxed)) {
            return true;
        }
    }
    return false;
}

static bool worker_try_steal(velri_pool *pool, size_t wid, uint32_t *rot) {
    uint64_t mask = atomic_load_explicit(&pool->runnable_mask, memory_order_acquire);
    if (mask == 0U) {
        return false;
    }
    const uint32_t start = (uint32_t)((wid + (size_t)(*rot)) & (VELRI_POOL_MAX_JOBS - 1U));
    *rot = (*rot + 1U) & (VELRI_POOL_MAX_JOBS - 1U);
    for (uint32_t k = 0U; k < VELRI_POOL_MAX_JOBS; ++k) {
        uint32_t j = (start + k) & (VELRI_POOL_MAX_JOBS - 1U);
        if ((mask & (UINT64_C(1) << j)) != 0U) {
            if (run_job_tasks(pool, j, wid)) {
                return true;
            }
            mask = atomic_load_explicit(&pool->runnable_mask, memory_order_acquire);
            if (mask == 0U) {
                break;
            }
        }
    }
    return false;
}

static void worker_loop(void *arg) {
    velri_worker_slot *slot = (velri_worker_slot *)arg;
    velri_pool *pool = slot->pool;
    const size_t wid = slot->worker_id;

    bool pinned = pool->pin_plan ? velri_os_pin_worker(pool->pin_plan, wid) : false;
    /* NUMA first-touch after pinning so worker scratch pages fault on this core's local node. */
    if (slot->scratch) {
        memset(slot->scratch, 0, VELRI_POOL_SCRATCH_BYTES);
    }
    g_tls_worker_scratch = slot->scratch;
    atomic_store_explicit(&slot->pin_ok, pinned, memory_order_relaxed);
    atomic_store_explicit(&slot->started, true, memory_order_release);

    uint32_t rot = 0U;
    for (;;) {
        if (worker_try_steal(pool, wid, &rot)) {
            continue;
        }
        if (atomic_load_explicit(&pool->stopping, memory_order_acquire)) {
            g_tls_worker_scratch = nullptr;
            return;
        }

        /* Fast pause spin before reading monotonic clock (avoids vDSO on back-to-back ops). */
        if (spin_wait_work(pool, 512)) continue;

        /* Short bounded spin (~200 us) before parking to avoid 100%-CPU idle burn. */
        const uint64_t deadline = velri_os_monotonic_ns() + kPoolSpinNs;
        bool woke = false;
        do {
            if (spin_wait_work(pool, 256)) {
                woke = true;
                break;
            }
        } while (velri_os_monotonic_ns() < deadline);
        if (woke) continue;

        /* Park on shared condition variable using Dekker check against runnable_mask/stopping. */
        velri_os_mutex_lock(pool->wake_mtx);
        atomic_fetch_add_explicit(&pool->parked_count, 1U, memory_order_seq_cst);
        while (!atomic_load_explicit(&pool->stopping, memory_order_seq_cst) &&
               atomic_load_explicit(&pool->runnable_mask, memory_order_seq_cst) == 0U) {
            velri_os_cond_wait(pool->wake_cv, pool->wake_mtx);
        }
        atomic_fetch_sub_explicit(&pool->parked_count, 1U, memory_order_relaxed);
        velri_os_mutex_unlock(pool->wake_mtx);

        if (atomic_load_explicit(&pool->stopping, memory_order_acquire)) {
            g_tls_worker_scratch = nullptr;
            return;
        }
    }
}

static void stop_and_join_workers(velri_pool *pool, size_t spawned_count) {
    if (spawned_count <= 1U) {
        return;
    }
    atomic_store_explicit(&pool->stopping, true, memory_order_seq_cst);
    velri_os_mutex_lock(pool->wake_mtx);
    velri_os_cond_broadcast(pool->wake_cv);
    velri_os_mutex_unlock(pool->wake_mtx);
    for (size_t j = 1U; j < spawned_count; ++j) {
        velri_os_thread_join(pool->slots[j].thread);
    }
}

static void free_pool_resources(velri_pool *pool) {
    if (!pool) {
        return;
    }
    if (pool->slots) {
        for (size_t j = 0U; j < pool->num_workers; ++j) {
            velri_os_aligned_free(pool->slots[j].scratch);
        }
        velri_os_aligned_free(pool->slots);
    }
    for (uint32_t j = 0U; j < VELRI_POOL_MAX_JOBS; ++j) {
        velri_os_aligned_free(pool->jobs[j].caller_scratch);
    }
    velri_os_aligned_free(pool->overflow_scratch);
    velri_os_mutex_destroy(pool->overflow_mtx);
    velri_os_cond_destroy(pool->wake_cv);
    velri_os_mutex_destroy(pool->wake_mtx);
    velri_os_pin_release(pool->pin_plan);
    velri_os_aligned_free(pool);
}

velri_status velri_pool_create_ex(size_t num_workers, velri_pool_affinity affinity,
                                  velri_pool **out_pool) {
    if (!out_pool || num_workers == 0U || num_workers > VELRI_POOL_MAX_WORKERS) {
        return VELRI_ERR_INVALID;
    }
    *out_pool = nullptr;

    velri_pool *pool = (velri_pool *)velri_os_aligned_alloc(64U, sizeof(velri_pool));
    if (!pool) {
        return VELRI_ERR_NOMEM;
    }
    memset(pool, 0, sizeof(*pool));
    pool->num_workers = num_workers;
    atomic_init(&pool->stopping, false);
    atomic_init(&pool->runnable_mask, UINT64_C(0));
    atomic_init(&pool->parked_count, 0U);

    for (uint32_t j = 0U; j < VELRI_POOL_MAX_JOBS; ++j) {
        atomic_flag_clear(&pool->jobs[j].slot_taken);
        atomic_init(&pool->jobs[j].active, false);
        atomic_init(&pool->jobs[j].readers, 0);
        atomic_init(&pool->jobs[j].remaining_mask, UINT64_C(0));
        atomic_init(&pool->jobs[j].next_task, 0U);
        atomic_init(&pool->jobs[j].done_tasks, 0U);
        pool->jobs[j].caller_scratch = velri_os_aligned_alloc(64U, VELRI_POOL_SCRATCH_BYTES);
        if (!pool->jobs[j].caller_scratch) {
            free_pool_resources(pool);
            return VELRI_ERR_NOMEM;
        }
    }

    if (!velri_os_mutex_create(&pool->wake_mtx) || !velri_os_cond_create(&pool->wake_cv) ||
        !velri_os_mutex_create(&pool->overflow_mtx)) {
        free_pool_resources(pool);
        return VELRI_ERR_NOMEM;
    }
    pool->overflow_scratch = velri_os_aligned_alloc(64U, VELRI_POOL_SCRATCH_BYTES);
    if (!pool->overflow_scratch) {
        free_pool_resources(pool);
        return VELRI_ERR_NOMEM;
    }

    pool->slots = (velri_worker_slot *)velri_os_aligned_alloc(
        64U, num_workers * sizeof(velri_worker_slot));
    if (!pool->slots) {
        free_pool_resources(pool);
        return VELRI_ERR_NOMEM;
    }
    memset(pool->slots, 0, num_workers * sizeof(velri_worker_slot));

    if (num_workers > 1U && affinity != VELRI_POOL_AFFINITY_NONE) {
        pool->pin_plan = velri_os_pin_acquire(num_workers);
        if (affinity == VELRI_POOL_AFFINITY_REQUIRED && !pool->pin_plan) {
            free_pool_resources(pool);
            return VELRI_ERR_UNSUPPORTED;
        }
    }

    for (size_t i = 0U; i < num_workers; ++i) {
        pool->slots[i].worker_id = i;
        pool->slots[i].pool = pool;
        atomic_init(&pool->slots[i].started, false);
        atomic_init(&pool->slots[i].pin_ok, false);
        if (i > 0U) {
            /* Do not memset here: worker thread first-touches its own scratch after pinning. */
            pool->slots[i].scratch = velri_os_aligned_alloc(64U, VELRI_POOL_SCRATCH_BYTES);
            if (!pool->slots[i].scratch) {
                free_pool_resources(pool);
                return VELRI_ERR_NOMEM;
            }
        }
    }

    for (size_t i = 1U; i < num_workers; ++i) {
        if (!velri_os_thread_spawn(&pool->slots[i].thread, worker_loop, &pool->slots[i])) {
            stop_and_join_workers(pool, i);
            free_pool_resources(pool);
            return VELRI_ERR_NOMEM;
        }
    }

    bool all_pinned = true;
    for (size_t i = 1U; i < num_workers; ++i) {
        while (!atomic_load_explicit(&pool->slots[i].started, memory_order_acquire)) {
            velri_os_cpu_relax();
        }
        if (!atomic_load_explicit(&pool->slots[i].pin_ok, memory_order_relaxed)) {
            all_pinned = false;
        }
    }
    if (affinity == VELRI_POOL_AFFINITY_REQUIRED && num_workers > 1U && !all_pinned) {
        stop_and_join_workers(pool, num_workers);
        free_pool_resources(pool);
        return VELRI_ERR_UNSUPPORTED;
    }

    *out_pool = pool;
    return VELRI_OK;
}

velri_status velri_pool_create(size_t num_workers, velri_pool **out_pool) {
    return velri_pool_create_ex(num_workers, VELRI_POOL_AFFINITY_AUTO, out_pool);
}

void velri_pool_destroy(velri_pool *pool) {
    if (!pool) {
        return;
    }
    stop_and_join_workers(pool, pool->num_workers);
    free_pool_resources(pool);
}

bool velri_pool_is_pinned(const velri_pool *pool) {
    return pool != nullptr && pool->pin_plan != nullptr;
}

void velri_pool_batch_begin(velri_pool *pool, velri_os_affinity_guard *guard) {
    guard->plan = nullptr;
    guard->mask_bytes = 0U;
    guard->active = false;
    if (pool && pool->pin_plan && g_tls_batch_guard_depth == 0U) {
        velri_os_caller_guard_enter(pool->pin_plan, guard);
    }
    g_tls_batch_guard_depth++;
}

void velri_pool_batch_end(const velri_os_affinity_guard *guard) {
    if (g_tls_batch_guard_depth > 0U) {
        g_tls_batch_guard_depth--;
    }
    if (guard && guard->active) {
        velri_os_caller_guard_leave(guard);
    }
}

void *velri_pool_tls_scratch(void) { return g_tls_worker_scratch; }

static void pool_dispatch_tasks(velri_pool *pool, size_t num_tasks, velri_parallel_fn fn,
                                void *ctx) {
    if (!fn) {
        return;
    }
    if (!pool || num_tasks <= 1U || pool->num_workers <= 1U) {
        void *prev_scratch = g_tls_worker_scratch;
        uint32_t borrowed = UINT32_MAX;
        bool locked_overflow = false;
        if (pool && !prev_scratch) {
            for (uint32_t j = 0U; j < VELRI_POOL_MAX_JOBS; ++j) {
                if (!atomic_flag_test_and_set_explicit(&pool->jobs[j].slot_taken,
                                                       memory_order_acquire)) {
                    borrowed = j;
                    g_tls_worker_scratch = pool->jobs[j].caller_scratch;
                    break;
                }
            }
            if (borrowed == UINT32_MAX) {
                velri_os_mutex_lock(pool->overflow_mtx);
                locked_overflow = true;
                g_tls_worker_scratch = pool->overflow_scratch;
            }
        }
        fn(ctx, 0U, 1U);
        g_tls_worker_scratch = prev_scratch;
        if (locked_overflow) {
            velri_os_mutex_unlock(pool->overflow_mtx);
        } else if (borrowed != UINT32_MAX) {
            atomic_flag_clear_explicit(&pool->jobs[borrowed].slot_taken, memory_order_release);
        }
        return;
    }

    /* Acquire a free concurrent job slot; if >VELRI_POOL_MAX_JOBS callers contend simultaneously,
     * execute inline without blocking or collapsing earlier tenants. */
    uint32_t job_idx = UINT32_MAX;
    for (uint32_t j = 0U; j < VELRI_POOL_MAX_JOBS; ++j) {
        if (!atomic_flag_test_and_set_explicit(&pool->jobs[j].slot_taken, memory_order_acquire)) {
            job_idx = j;
            break;
        }
    }
    if (job_idx == UINT32_MAX) {
        void *prev_scratch = g_tls_worker_scratch;
        bool locked_overflow = false;
        if (!prev_scratch) {
            velri_os_mutex_lock(pool->overflow_mtx);
            locked_overflow = true;
            g_tls_worker_scratch = pool->overflow_scratch;
        }
        for (size_t t = 0U; t < num_tasks; ++t) {
            fn(ctx, t, num_tasks);
        }
        g_tls_worker_scratch = prev_scratch;
        if (locked_overflow) {
            velri_os_mutex_unlock(pool->overflow_mtx);
        }
        return;
    }

    velri_os_affinity_guard local_guard = {0};
    bool entered_guard = false;
    if (pool->pin_plan && g_tls_batch_guard_depth == 0U) {
        velri_os_caller_guard_enter(pool->pin_plan, &local_guard);
        entered_guard = local_guard.active;
    }

    velri_pool_job *job = &pool->jobs[job_idx];
    job->fn = fn;
    job->ctx = ctx;
    job->num_tasks = num_tasks;
    if (num_tasks <= 64U) {
        uint64_t init_mask =
            (num_tasks == 64U) ? UINT64_MAX : ((UINT64_C(1) << num_tasks) - UINT64_C(1));
        atomic_store_explicit(&job->remaining_mask, init_mask, memory_order_relaxed);
    }
    atomic_store_explicit(&job->next_task, 0U, memory_order_relaxed);
    atomic_store_explicit(&job->done_tasks, 0U, memory_order_relaxed);
    atomic_store_explicit(&job->active, true, memory_order_release);
    atomic_fetch_or_explicit(&pool->runnable_mask, UINT64_C(1) << job_idx, memory_order_seq_cst);

    uint32_t parked = atomic_load_explicit(&pool->parked_count, memory_order_seq_cst);
    if (parked > 0U) {
        velri_os_mutex_lock(pool->wake_mtx);
        size_t want_wake = num_tasks - 1U;
        if (want_wake >= pool->num_workers / 2U || want_wake >= (size_t)parked) {
            velri_os_cond_broadcast(pool->wake_cv);
        } else {
            for (size_t w = 0U; w < want_wake; ++w) {
                velri_os_cond_signal(pool->wake_cv);
            }
        }
        velri_os_mutex_unlock(pool->wake_mtx);
    }

    void *prev_scratch = g_tls_worker_scratch;
    g_tls_worker_scratch = job->caller_scratch;

    const uint64_t job_bit = UINT64_C(1) << job_idx;
    (void)claim_and_run_tasks(pool, job_idx, job, num_tasks, 0U, fn, ctx);

    while (atomic_load_explicit(&job->done_tasks, memory_order_acquire) < num_tasks) {
        velri_os_cpu_relax();
    }

    g_tls_worker_scratch = prev_scratch;

    /* Clear active before waiting for readers == 0 so slot reuse is strictly ABA-free. */
    if ((atomic_load_explicit(&pool->runnable_mask, memory_order_relaxed) & job_bit) != 0U) {
        atomic_fetch_and_explicit(&pool->runnable_mask, ~job_bit, memory_order_relaxed);
    }
    atomic_store_explicit(&job->active, false, memory_order_seq_cst);
    while (atomic_load_explicit(&job->readers, memory_order_seq_cst) != 0) {
        velri_os_cpu_relax();
    }
    atomic_flag_clear_explicit(&job->slot_taken, memory_order_release);

    if (entered_guard) {
        velri_os_caller_guard_leave(&local_guard);
    }
}

void velri_pool_parallel(velri_pool *pool, size_t active_workers, velri_parallel_fn fn, void *ctx) {
    if (!fn) {
        return;
    }
    size_t nt = active_workers;
    if (pool && nt > pool->num_workers) {
        nt = pool->num_workers;
    }
    pool_dispatch_tasks(pool, nt, fn, ctx);
}

void velri_pool_parallel_for(velri_pool *pool, size_t num_tasks, velri_parallel_fn fn, void *ctx) {
    pool_dispatch_tasks(pool, num_tasks, fn, ctx);
}
