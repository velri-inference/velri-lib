#ifndef VELRI_CORE_UTIL_INTERNAL_H
#define VELRI_CORE_UTIL_INTERNAL_H

#include "velri_lib/backend_util.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Private core/plan dynamic-vector and atomic-refcount utilities.
 * Overflow-checked math, alignment, and alloc sizing live in `velri_lib/backend_util.h`.
 */

/* Strict-aliasing-safe dynamic array growth (never casts &typed_ptr to void **).
 * Returns the (possibly moved) buffer on success, or nullptr on failure (leaving `ptr` intact). */
static inline void *velri_vec_grow(void *ptr, uint32_t *cap, uint32_t need, size_t elem_size) {
    if (need <= *cap) {
        return ptr;
    }
    uint32_t next = (*cap == 0U) ? 16U : *cap;
    while (next < need) {
        if (next > UINT32_MAX / 2U) {
            next = need;
            break;
        }
        next *= 2U;
    }
    size_t bytes = 0U;
    if (velri_mul_overflow_size((size_t)next, elem_size, &bytes)) {
        return nullptr;
    }
    void *p = realloc(ptr, bytes);
    if (!p) {
        return nullptr;
    }
    *cap = next;
    return p;
}

/* Portable strict-ISO-C23 reserve helper: checks u32 overflow and preserves `old_ptr` on OOM. */
static inline bool velri_vec_ensure(void *old_ptr, void **out_new_ptr, uint32_t *cap,
                                    uint32_t count, uint32_t add, size_t elem_size) {
    if (count > UINT32_MAX - add) {
        return false;
    }
    uint32_t need = count + add;
    if (need <= *cap) {
        *out_new_ptr = old_ptr;
        return true;
    }
    void *next = velri_vec_grow(old_ptr, cap, need, elem_size);
    if (!next) {
        return false;
    }
    *out_new_ptr = next;
    return true;
}

static inline void velri_ref_inc(_Atomic uint32_t *rc) {
    (void)atomic_fetch_add_explicit(rc, 1U, memory_order_relaxed);
}

static inline bool velri_ref_dec(_Atomic uint32_t *rc) {
    if (atomic_fetch_sub_explicit(rc, 1U, memory_order_release) == 1U) {
        atomic_thread_fence(memory_order_acquire);
        return true;
    }
    return false;
}

#endif /* VELRI_CORE_UTIL_INTERNAL_H */
