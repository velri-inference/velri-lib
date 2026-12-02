#include "os.h"
#include "pool.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _s = (st);                                                                    \
        if (_s != VELRI_OK) {                                                                      \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg), (int)_s); \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

typedef struct {
    atomic_uint *counts;
    atomic_bool *scratch_ok;
    uint32_t tag;
} pfor_ctx;

static void pfor_task(void *vctx, size_t task_id, size_t num_tasks) {
    (void)num_tasks;
    pfor_ctx *c = (pfor_ctx *)vctx;
    uint8_t *sc = (uint8_t *)velri_pool_tls_scratch();
    if (!sc || (((uintptr_t)sc) & 63U) != 0U) {
        atomic_store_explicit(c->scratch_ok, false, memory_order_relaxed);
    } else {
        uint32_t pat = (c->tag << 16U) ^ (uint32_t)task_id ^ 0xA5A5U;
        uint32_t *w = (uint32_t *)sc;
        w[0] = pat;
        w[63] = ~pat;
        if (w[0] != pat || w[63] != ~pat) {
            atomic_store_explicit(c->scratch_ok, false, memory_order_relaxed);
        }
    }
    atomic_fetch_add_explicit(&c->counts[task_id], 1U, memory_order_relaxed);
}

typedef struct {
    velri_pool *pool;
    uint32_t tid;
    bool ok;
} mt_pool_arg;

static void mt_pool_thread(void *varg) {
    mt_pool_arg *a = (mt_pool_arg *)varg;
    enum { NTASKS = 37U };
    atomic_uint counts[NTASKS];
    atomic_bool scratch_ok = true;
    a->ok = true;
    velri_os_affinity_guard guard = {0};
    velri_pool_batch_begin(a->pool, &guard);
    for (uint32_t iter = 0U; iter < 25U; ++iter) {
        for (uint32_t i = 0U; i < NTASKS; ++i) {
            atomic_init(&counts[i], 0U);
        }
        pfor_ctx pctx = {
            .counts = counts,
            .scratch_ok = &scratch_ok,
            .tag = (a->tid << 8U) | iter,
        };
        velri_pool_parallel_for(a->pool, NTASKS, pfor_task, &pctx);
        for (uint32_t i = 0U; i < NTASKS; ++i) {
            if (atomic_load_explicit(&counts[i], memory_order_relaxed) != 1U) {
                a->ok = false;
            }
        }
    }
    velri_pool_batch_end(&guard);
    if (!atomic_load_explicit(&scratch_ok, memory_order_relaxed)) {
        a->ok = false;
    }
}

int main(void) {
    printf("=== CPU Worker Pool & Affinity Contract Suite ===\n");

    velri_pool *p_none = nullptr;
    CHECK_OK(velri_pool_create_ex(2U, VELRI_POOL_AFFINITY_NONE, &p_none), "pool none");
    CHECK(!velri_pool_is_pinned(p_none), "affinity=none must not pin workers");
    velri_pool_destroy(p_none);

    velri_pool *p_bad = nullptr;
    CHECK(velri_pool_create_ex(256U, VELRI_POOL_AFFINITY_REQUIRED, &p_bad) ==
              VELRI_ERR_UNSUPPORTED && !p_bad,
          "oversubscribed affinity=required rejected");

    if (velri_os_pin_supported() && velri_os_available_physical_cores() >= 2U) {
        velri_pool *p_req = nullptr;
        CHECK_OK(velri_pool_create_ex(2U, VELRI_POOL_AFFINITY_REQUIRED, &p_req),
                 "affinity=required succeeds when physical cores >= 2");
        CHECK(velri_pool_is_pinned(p_req), "affinity=required pins workers");
        velri_pool_destroy(p_req);
    }

    velri_pool *p_mt = nullptr;
    CHECK_OK(velri_pool_create_ex(4U, VELRI_POOL_AFFINITY_AUTO, &p_mt), "mt pool");
    velri_os_thread *ths[4] = {0};
    mt_pool_arg args[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
        args[i] = (mt_pool_arg){.pool = p_mt, .tid = i, .ok = false};
        CHECK(velri_os_thread_spawn(&ths[i], mt_pool_thread, &args[i]), "spawn pool th");
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
        velri_os_thread_join(ths[i]);
        CHECK(args[i].ok, "multi-tenant pool_parallel_for + TLS scratch exact");
    }
    velri_pool_destroy(p_mt);

    printf("  [PASS] multi-tenant velri_pool & affinity contract\n");
    return 0;
}
