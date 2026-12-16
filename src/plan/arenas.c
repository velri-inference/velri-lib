#include "plan_internal.h"
#include <stdlib.h>
#include <string.h>

/*
 * Dynamic Device Slab Packing (Best-Fit Decreasing for WEIGHT & STATE Slabs),
 * INPUT-before-OUTPUT IO Packing, Explicit Logical-ID Shared Layout Verification,
 * O(1) Hot-Path Lookup Table Construction, and Memory Budget Reporting.
 */

typedef struct {
    size_t offset;
    size_t max_align;
} arena_cursor;

typedef struct {
    uint32_t sid;
    size_t byte_size;
    size_t align;
    uint64_t logical_id;
} slab_item;

void velri_slab_list_free_meta(velri_slab_list *sl) {
    if (!sl) {
        return;
    }
    free(sl->entries);
    memset(sl, 0, sizeof(*sl));
}

static velri_status slab_list_push(velri_slab_list *sl, velri_device_id owner_dev,
                                   bool need_zero_flag, uint32_t *out_idx) {
    void *ne = nullptr;
    if (!velri_vec_ensure(sl->entries, &ne, &sl->cap, sl->count, 1U, sizeof(*sl->entries))) {
        return VELRI_ERR_NOMEM;
    }
    sl->entries = (velri_slab_entry *)ne;
    uint32_t idx = sl->count++;
    sl->entries[idx] = (velri_slab_entry){
        .owner_dev = owner_dev,
        .needs_zero = need_zero_flag,
    };
    *out_idx = idx;
    return VELRI_OK;
}

static velri_status append_slab_item(slab_item **arr, uint32_t *cnt, uint32_t *cap,
                                     slab_item item) {
    void *na = nullptr;
    if (!velri_vec_ensure(*arr, &na, cap, *cnt, 1U, sizeof(**arr))) {
        return VELRI_ERR_NOMEM;
    }
    *arr = (slab_item *)na;
    (*arr)[(*cnt)++] = item;
    return VELRI_OK;
}

size_t velri_plan_effective_align(const velri_context *ctx, velri_device_id d, size_t req_align) {
    size_t min_a = ctx->devices[d].caps.min_align_bytes;
    if (min_a < 64U) {
        min_a = 64U;
    }
    return req_align < min_a ? min_a : req_align;
}

size_t velri_plan_device_hard_limit(const velri_device_caps *caps) {
    size_t lim = SIZE_MAX;
    if (caps->max_alloc_bytes > 0U && caps->max_alloc_bytes < lim) {
        lim = caps->max_alloc_bytes;
    }
    if (caps->max_buffer_bytes > 0U && caps->max_buffer_bytes < lim) {
        lim = caps->max_buffer_bytes;
    }
    return lim;
}

static velri_status bump_arena(arena_cursor *cur, size_t byte_size, size_t align,
                               size_t *out_offset) {
    size_t aligned_off = 0U;
    size_t next_off = 0U;
    if (velri_align_up_overflow(cur->offset, align, &aligned_off) ||
        velri_add_overflow_size(aligned_off, byte_size, &next_off)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (align > cur->max_align) {
        cur->max_align = align;
    }
    cur->offset = next_off;
    *out_offset = aligned_off;
    return VELRI_OK;
}

static velri_status finalize_arena(const arena_cursor *cur, size_t *out_bytes, size_t *out_align) {
    size_t total = 0U;
    if (cur->offset > 0U && velri_align_up_overflow(cur->offset, cur->max_align, &total)) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_bytes = total;
    *out_align = cur->max_align;
    return VELRI_OK;
}

static int cmp_slab_item_desc(const void *pa, const void *pb) {
    const slab_item *a = (const slab_item *)pa;
    const slab_item *b = (const slab_item *)pb;
    if (a->byte_size != b->byte_size) {
        return (a->byte_size > b->byte_size) ? -1 : 1;
    }
    if (a->logical_id != b->logical_id) {
        return (a->logical_id < b->logical_id) ? -1 : 1;
    }
    return (a->sid < b->sid) ? -1 : (a->sid > b->sid ? 1 : 0);
}

/* Best-Fit Decreasing slab packer bounded by `min(preferred_limit, max_alloc, max_buffer)`.
 * Items in a single call share `(owner_dev, need_zero_flag)` so zero-init, NO_ZERO_INIT, and
 * UVA-shared states are never mixed into the same slab. */
static velri_status pack_group_into_slabs(velri_plan *plan, velri_device_id d,
                                          velri_device_id owner_dev, velri_slab_list *sl,
                                          velri_arena_kind arena_kind, slab_item *items,
                                          uint32_t n_items, size_t preferred_limit,
                                          size_t min_base_align, bool need_zero_flag) {
    if (n_items == 0U) {
        return VELRI_OK;
    }
    const velri_device_caps *caps = &plan->ctx->devices[d].caps;
    size_t hard_limit = velri_plan_device_hard_limit(caps);
    if (owner_dev != d) {
        size_t owner_lim = velri_plan_device_hard_limit(&plan->ctx->devices[owner_dev].caps);
        if (owner_lim < hard_limit) {
            hard_limit = owner_lim;
        }
    }
    const size_t slab_limit =
        (preferred_limit > 0U && preferred_limit < hard_limit) ? preferred_limit : hard_limit;
    size_t base_align = velri_plan_effective_align(plan->ctx, d, 0U);
    if (owner_dev != d) {
        size_t owner_align = velri_plan_effective_align(plan->ctx, owner_dev, 0U);
        if (owner_align > base_align) {
            base_align = owner_align;
        }
    }
    if (min_base_align > base_align) {
        base_align = min_base_align;
    }

    qsort(items, n_items, sizeof(*items), cmp_slab_item_desc);

    uint32_t group_start = sl->count;
    arena_cursor *cursors = nullptr;
    uint32_t cur_cap = 0U;
    velri_status st = VELRI_OK;

    for (uint32_t i = 0U; i < n_items; ++i) {
        velri_plan_storage *ps = &plan->storages[items[i].sid];
        size_t align = items[i].align < base_align ? base_align : items[i].align;
        size_t final_single = 0U;
        if (velri_align_up_overflow(ps->byte_size, align, &final_single)) {
            st = VELRI_ERR_OVERFLOW;
            goto done;
        }
        if (final_single > hard_limit) {
            st = VELRI_ERR_NOMEM;
            goto done;
        }

        uint32_t best_local = UINT32_MAX;
        size_t best_rem = SIZE_MAX;
        uint32_t n_open = sl->count - group_start;
        if (final_single <= slab_limit) {
            for (uint32_t s = 0U; s < n_open; ++s) {
                size_t cand_off = 0U, cand_end = 0U, cand_final = 0U;
                size_t cand_align =
                    (align > cursors[s].max_align) ? align : cursors[s].max_align;
                if (velri_align_up_overflow(cursors[s].offset, align, &cand_off) ||
                    velri_add_overflow_size(cand_off, ps->byte_size, &cand_end) ||
                    velri_align_up_overflow(cand_end, cand_align, &cand_final)) {
                    continue;
                }
                if (cand_final <= slab_limit) {
                    size_t rem = slab_limit - cand_final;
                    if (rem < best_rem) {
                        best_rem = rem;
                        best_local = s;
                    }
                }
            }
        }

        if (best_local == UINT32_MAX) {
            uint32_t new_slab_idx = 0U;
            st = slab_list_push(sl, owner_dev, need_zero_flag, &new_slab_idx);
            if (st != VELRI_OK) {
                goto done;
            }
            best_local = new_slab_idx - group_start;
            void *nc = nullptr;
            if (!velri_vec_ensure(cursors, &nc, &cur_cap, best_local, 1U, sizeof(*cursors))) {
                st = VELRI_ERR_NOMEM;
                goto done;
            }
            cursors = (arena_cursor *)nc;
            cursors[best_local] = (arena_cursor){.offset = 0U, .max_align = base_align};
        }

        size_t placed_off = 0U;
        st = bump_arena(&cursors[best_local], ps->byte_size, align, &placed_off);
        if (st != VELRI_OK) {
            goto done;
        }
        ps->arena_kind = arena_kind;
        ps->slab_idx = group_start + best_local;
        ps->arena_offset = placed_off;
    }

    uint32_t n_open = sl->count - group_start;
    for (uint32_t s = 0U; s < n_open; ++s) {
        velri_slab_entry *e = &sl->entries[group_start + s];
        st = finalize_arena(&cursors[s], &e->bytes, &e->align);
        if (st != VELRI_OK) {
            goto done;
        }
    }

done:
    free(cursors);
    return st;
}

velri_status velri_plan_pack_weight_slabs(velri_plan *plan, bool allocate_slabs) {
    velri_context *ctx = plan->ctx;
    slab_item *items = nullptr;
    uint32_t item_cap = 0U;
    velri_status st = VELRI_OK;

    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        if (ctx->devices[d].caps.is_host_memory) {
            continue;
        }
        uint32_t n_items = 0U;
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            const velri_plan_storage *ps = &plan->storages[i];
            if (ps->kind != VELRI_STORAGE_WEIGHT || ps->device_id != d) {
                continue;
            }
            st = append_slab_item(&items, &n_items, &item_cap, (slab_item){
                .sid = i,
                .byte_size = ps->byte_size,
                .align = velri_plan_effective_align(ctx, d, ps->align),
                .logical_id = ps->logical_id,
            });
            if (st != VELRI_OK) {
                goto done;
            }
        }

        st = pack_group_into_slabs(plan, d, d, &plan->weight_slabs[d], VELRI_ARENA_WEIGHT, items,
                                   n_items, VELRI_WEIGHT_SLAB_LIMIT, 0U, false);
        if (st != VELRI_OK) {
            goto done;
        }

        if (allocate_slabs) {
            velri_slab_list *sl = &plan->weight_slabs[d];
            for (uint32_t s = 0U; s < sl->count; ++s) {
                st = velri_device_alloc_tracked(ctx, d, sl->entries[s].bytes, sl->entries[s].align,
                                                VELRI_ARENA_WEIGHT, &sl->entries[s].handle);
                if (st != VELRI_OK) {
                    goto done;
                }
            }
        }
    }

done:
    free(items);
    return st;
}

typedef struct {
    uint64_t logical_id;
    uint32_t sid;
} lid_pair;

static int cmp_lid_pair(const void *pa, const void *pb) {
    const lid_pair *a = (const lid_pair *)pa;
    const lid_pair *b = (const lid_pair *)pb;
    if (a->logical_id != b->logical_id) {
        return (a->logical_id < b->logical_id) ? -1 : 1;
    }
    return (a->sid < b->sid) ? -1 : (a->sid > b->sid ? 1 : 0);
}

static bool match_storage_entry(const velri_plan *plan, const velri_plan *owner,
                                velri_device_id d, velri_storage_kind kind, uint32_t psid,
                                uint32_t osid) {
    const velri_plan_storage *ps = &plan->storages[psid];
    const velri_plan_storage *ops = &owner->storages[osid];
    return ps->dtype == ops->dtype && ps->byte_size == ops->byte_size &&
           ps->arena_kind == ops->arena_kind && ps->slab_idx == ops->slab_idx &&
           ps->arena_offset == ops->arena_offset &&
           !(kind == VELRI_STORAGE_WEIGHT && ps->arena_kind == VELRI_ARENA_NONE &&
             velri_plan_effective_align(plan->ctx, d, ps->align) >
                 velri_plan_effective_align(owner->ctx, d, ops->align));
}

static uint32_t count_tagged_storages(const velri_plan *p, velri_device_id d,
                                      velri_storage_kind kind) {
    uint32_t n = 0U;
    for (uint32_t i = 0U; i < p->num_user_storages; ++i) {
        const velri_plan_storage *ps = &p->storages[i];
        if (ps->kind == kind && ps->device_id == d && ps->logical_id != 0U) {
            n++;
        }
    }
    return n;
}

static void fill_sorted_lids(const velri_plan *p, velri_device_id d, velri_storage_kind kind,
                             lid_pair *out, uint32_t n) {
    uint32_t k = 0U;
    for (uint32_t i = 0U; i < p->num_user_storages; ++i) {
        const velri_plan_storage *ps = &p->storages[i];
        if (ps->kind == kind && ps->device_id == d && ps->logical_id != 0U) {
            out[k++] = (lid_pair){.logical_id = ps->logical_id, .sid = i};
        }
    }
    qsort(out, n, sizeof(*out), cmp_lid_pair);
}

velri_status velri_plan_layout_match(const velri_plan *plan, const velri_plan *owner,
                                     velri_storage_kind kind, uint32_t *out_peer_sid) {
    if (!plan || !owner || plan->ctx != owner->ctx) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        const velri_slab_list *psl = (kind == VELRI_STORAGE_WEIGHT) ? &plan->weight_slabs[d]
                                     : (kind == VELRI_STORAGE_STATE) ? &plan->state_slabs[d]
                                                                     : nullptr;
        const velri_slab_list *osl = (kind == VELRI_STORAGE_WEIGHT) ? &owner->weight_slabs[d]
                                     : (kind == VELRI_STORAGE_STATE) ? &owner->state_slabs[d]
                                                                     : nullptr;
        if (psl && osl) {
            if (psl->count != osl->count) {
                return VELRI_ERR_INVALID;
            }
            for (uint32_t s = 0U; s < psl->count; ++s) {
                const velri_slab_entry *pe = &psl->entries[s];
                const velri_slab_entry *oe = &osl->entries[s];
                if (pe->bytes != oe->bytes || pe->align > oe->align) {
                    return VELRI_ERR_INVALID;
                }
                if (kind == VELRI_STORAGE_STATE) {
                    if (pe->needs_zero != oe->needs_zero) {
                        return VELRI_ERR_INVALID;
                    }
                    if (pe->owner_dev != oe->owner_dev) {
                        bool ok_cross = false;
                        if (plan->ctx->devices[d].caps.is_host_memory) {
                            /* Owner UVA slab already exposes a coherent host pointer for CPU peer. */
                            if (oe->owner_dev != d && pe->owner_dev == d) {
                                ok_cross = true;
                            }
                            /* Owner CPU slab can be zero-copy imported by UVA peer if supported. */
                            if (oe->owner_dev == d && pe->owner_dev != d &&
                                plan->ctx->devices[pe->owner_dev].caps.supports_host_ptr_import &&
                                plan->ctx->devices[pe->owner_dev].vt->import_host_ptr != nullptr) {
                                ok_cross = true;
                            }
                        }
                        if (!ok_cross) {
                            return VELRI_ERR_INVALID;
                        }
                    }
                }
            }
        }

        /* Explicit logical_id matching (order-independent across dual prefill/decode graphs). */
        uint32_t n_tagged = count_tagged_storages(plan, d, kind);
        if (n_tagged != count_tagged_storages(owner, d, kind)) {
            return VELRI_ERR_INVALID;
        }
        if (n_tagged > 0U) {
            lid_pair *pl = (lid_pair *)malloc((size_t)n_tagged * sizeof(*pl));
            lid_pair *ol = (lid_pair *)malloc((size_t)n_tagged * sizeof(*ol));
            if (!pl || !ol) {
                free(pl);
                free(ol);
                return VELRI_ERR_NOMEM;
            }
            fill_sorted_lids(plan, d, kind, pl, n_tagged);
            fill_sorted_lids(owner, d, kind, ol, n_tagged);
            bool ok_match = true;
            for (uint32_t k = 0U; k < n_tagged; ++k) {
                if (pl[k].logical_id != ol[k].logical_id ||
                    !match_storage_entry(plan, owner, d, kind, pl[k].sid, ol[k].sid)) {
                    ok_match = false;
                    break;
                }
                if (out_peer_sid) {
                    out_peer_sid[pl[k].sid] = ol[k].sid;
                }
            }
            free(pl);
            free(ol);
            if (!ok_match) {
                return VELRI_ERR_INVALID;
            }
        }

        /* Positional matching for anonymous (logical_id == 0) storages. */
        uint32_t j = 0U;
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            const velri_plan_storage *ps = &plan->storages[i];
            if (ps->kind != kind || ps->device_id != d || ps->logical_id != 0U) {
                continue;
            }
            while (j < owner->num_user_storages &&
                   (owner->storages[j].kind != kind || owner->storages[j].device_id != d ||
                    owner->storages[j].logical_id != 0U)) {
                j++;
            }
            if (j >= owner->num_user_storages ||
                !match_storage_entry(plan, owner, d, kind, i, j)) {
                return VELRI_ERR_INVALID;
            }
            if (out_peer_sid) {
                out_peer_sid[i] = j;
            }
            j++;
        }
        while (j < owner->num_user_storages) {
            if (owner->storages[j].kind == kind && owner->storages[j].device_id == d &&
                owner->storages[j].logical_id == 0U) {
                return VELRI_ERR_INVALID;
            }
            j++;
        }
    }
    return VELRI_OK;
}

velri_status velri_plan_bind_shared_weights(velri_plan *plan, velri_plan *owner) {
    if (!plan || !owner || plan->ctx != owner->ctx) {
        return VELRI_ERR_INVALID;
    }
    if (plan->num_user_storages > 0U) {
        size_t map_bytes = 0U;
        if (velri_mul_overflow_size((size_t)plan->num_user_storages, sizeof(uint32_t),
                                    &map_bytes)) {
            return VELRI_ERR_OVERFLOW;
        }
        plan->weight_peer_sid = (uint32_t *)malloc(map_bytes);
        if (!plan->weight_peer_sid) {
            return VELRI_ERR_NOMEM;
        }
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            plan->weight_peer_sid[i] = UINT32_MAX;
        }
    }

    velri_status st =
        velri_plan_layout_match(plan, owner, VELRI_STORAGE_WEIGHT, plan->weight_peer_sid);
    if (st != VELRI_OK) {
        return st;
    }

    velri_plan_retain(owner);
    plan->weight_owner = owner;
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        velri_slab_list *psl = &plan->weight_slabs[d];
        const velri_slab_list *osl = &owner->weight_slabs[d];
        for (uint32_t s = 0U; s < psl->count; ++s) {
            psl->entries[s].handle = osl->entries[s].handle;
        }
    }
    return VELRI_OK;
}

typedef struct {
    uint32_t widx;
    uint32_t prev_handles_mask;
    const void *prev_host_ptr;
    bool had_promoted;
} shared_uva_undo;

/* Propagate peer host-weight UVA & zero-copy DMA import requirements onto `owner` ONLY after
 * the peer plan has passed all validation/packing/scheduling stages. Any partial failure rolls
 * back newly attached handles, promoted host copies, and leaves owner masks untouched. */
velri_status velri_plan_propagate_shared_weight_uva(velri_plan *plan, velri_plan *owner) {
    if (!plan || !owner || plan->dry_run || !plan->weight_peer_sid || !owner->weight_bindings) {
        return VELRI_OK;
    }

    uint32_t n_uva = 0U;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        if (ps->kind == VELRI_STORAGE_WEIGHT && ps->uva_peer_mask != 0U &&
            plan->weight_peer_sid[i] < owner->num_user_storages) {
            n_uva++;
        }
    }

    if (n_uva > 0U) {
        size_t undo_bytes = 0U;
        if (velri_mul_overflow_size((size_t)n_uva, sizeof(shared_uva_undo), &undo_bytes)) {
            return VELRI_ERR_OVERFLOW;
        }
        shared_uva_undo *undo = (shared_uva_undo *)malloc(undo_bytes);
        if (!undo) {
            return VELRI_ERR_NOMEM;
        }
        uint32_t u_cnt = 0U;
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            const velri_plan_storage *ps = &plan->storages[i];
            if (ps->kind != VELRI_STORAGE_WEIGHT || ps->uva_peer_mask == 0U) {
                continue;
            }
            uint32_t widx = plan->weight_peer_sid[i];
            if (widx >= owner->num_user_storages) {
                continue;
            }
            velri_plan_weight_binding *wb = &owner->weight_bindings[widx];
            uint32_t hmask = 0U;
            for (uint32_t d = 0U; d < owner->ctx->num_devices && d < 32U; ++d) {
                if (wb->uva_handles[d] != nullptr) {
                    hmask |= (1U << d);
                }
            }
            undo[u_cnt++] = (shared_uva_undo){
                .widx = widx,
                .prev_handles_mask = hmask,
                .prev_host_ptr = wb->host_ptr,
                .had_promoted = (wb->promoted_host_mem != nullptr),
            };
            velri_status st = velri_plan_attach_weight_uva(owner, widx, ps->uva_peer_mask, true);
            if (st != VELRI_OK) {
                for (uint32_t k = u_cnt; k > 0U; --k) {
                    const shared_uva_undo *u = &undo[k - 1U];
                    velri_plan_weight_binding *rwb = &owner->weight_bindings[u->widx];
                    for (uint32_t d = 0U; d < owner->ctx->num_devices && d < 32U; ++d) {
                        if (((u->prev_handles_mask >> d) & 1U) == 0U &&
                            rwb->uva_handles[d] != nullptr) {
                            velri_device_entry *de = &owner->ctx->devices[d];
                            de->vt->free(de->dev, rwb->uva_handles[d]);
                            rwb->uva_handles[d] = nullptr;
                            rwb->uva_offsets[d] = 0U;
                            rwb->uva_imported[d] = false;
                        }
                    }
                    if (!u->had_promoted && rwb->promoted_host_mem != nullptr) {
                        velri_os_aligned_free(rwb->promoted_host_mem);
                        rwb->promoted_host_mem = nullptr;
                        rwb->host_ptr = u->prev_host_ptr;
                    }
                }
                free(undo);
                return st;
            }
        }
        free(undo);
    }

    /* All fallible attaches succeeded: commit masks and opportunistic DMA UVA imports. */
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        if (ps->kind != VELRI_STORAGE_WEIGHT ||
            (ps->uva_peer_mask == 0U && ps->dma_uva_peer_mask == 0U)) {
            continue;
        }
        uint32_t widx = plan->weight_peer_sid[i];
        if (widx < owner->num_user_storages) {
            owner->storages[widx].uva_peer_mask |= ps->uva_peer_mask;
            if (ps->dma_uva_peer_mask != 0U) {
                owner->storages[widx].dma_uva_peer_mask |= ps->dma_uva_peer_mask;
                (void)velri_plan_attach_weight_uva(owner, widx, ps->dma_uva_peer_mask, false);
            }
        }
    }
    return VELRI_OK;
}

static velri_status pack_state_owner_group(velri_plan *plan, velri_device_id d,
                                           velri_device_id owner_dev,
                                           velri_device_id match_uva_peer, size_t pref_lim,
                                           size_t host_min_align, slab_item **zero_items,
                                           uint32_t *zero_cap, slab_item **nozero_items,
                                           uint32_t *nozero_cap) {
    velri_context *ctx = plan->ctx;
    uint32_t n_zero = 0U, n_nozero = 0U;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        if (ps->device_id != d || ps->kind != VELRI_STORAGE_STATE ||
            ps->uva_peer_dev != match_uva_peer) {
            continue;
        }
        size_t a = velri_plan_effective_align(ctx, d, ps->align);
        if (owner_dev != d) {
            size_t a1 = velri_plan_effective_align(ctx, owner_dev, ps->align);
            if (a1 > a) {
                a = a1;
            }
        }
        slab_item item = {
            .sid = i,
            .byte_size = ps->byte_size,
            .align = a,
            .logical_id = ps->logical_id,
        };
        bool no_zero = (ps->flags & VELRI_STORAGE_FLAG_NO_ZERO_INIT) != 0U;
        velri_status st = no_zero ? append_slab_item(nozero_items, &n_nozero, nozero_cap, item)
                                  : append_slab_item(zero_items, &n_zero, zero_cap, item);
        if (st != VELRI_OK) {
            return st;
        }
    }
    /* Pack zero-init states and NO_ZERO_INIT (KV) states into disjoint dynamic slabs so
     * slot_create / slot_reset skip zeroing gigabytes of KV cache completely. */
    velri_status st = pack_group_into_slabs(plan, d, owner_dev, &plan->state_slabs[d],
                                            VELRI_ARENA_STATE, *zero_items, n_zero, pref_lim,
                                            host_min_align, true);
    if (st != VELRI_OK) {
        return st;
    }
    return pack_group_into_slabs(plan, d, owner_dev, &plan->state_slabs[d], VELRI_ARENA_STATE,
                                 *nozero_items, n_nozero, pref_lim, host_min_align, false);
}

velri_status velri_plan_pack_state_and_io(velri_plan *plan) {
    velri_context *ctx = plan->ctx;
    slab_item *zero_items = nullptr;
    slab_item *nozero_items = nullptr;
    uint32_t zero_cap = 0U, nozero_cap = 0U;
    velri_status st = VELRI_OK;

    /* Determine whether any accelerator supports UVA host-pointer import so host STATE slabs
     * share compatible alignment & slab cap across split CPU-prefill / GPU-decode dual plans. */
    size_t ctx_uva_align = 0U;
    size_t ctx_uva_limit = 0U;
    for (uint32_t u = 0U; u < ctx->num_devices; ++u) {
        const velri_device_caps *uc = &ctx->devices[u].caps;
        if (!uc->is_host_memory && uc->supports_direct_host_access) {
            size_t ua = uc->min_align_bytes;
            if (uc->supports_host_ptr_import && uc->host_ptr_import_align > ua) {
                ua = uc->host_ptr_import_align;
            }
            if (ua > ctx_uva_align) {
                ctx_uva_align = ua;
            }
            size_t ul = velri_plan_device_hard_limit(uc);
            if (ul > VELRI_STATE_SLAB_LIMIT) {
                ul = VELRI_STATE_SLAB_LIMIT;
            }
            if (ctx_uva_limit == 0U || ul < ctx_uva_limit) {
                ctx_uva_limit = ul;
            }
        }
    }

    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        bool is_host = ctx->devices[d].caps.is_host_memory;
        size_t host_min_align = is_host ? ctx_uva_align : 0U;
        size_t pref_lim = is_host ? ctx_uva_limit : VELRI_STATE_SLAB_LIMIT;

        /* Group 0: regular non-UVA STATE storages owned directly by `d`. */
        st = pack_state_owner_group(plan, d, d, VELRI_INVALID_ID, pref_lim, host_min_align,
                                    &zero_items, &zero_cap, &nozero_items, &nozero_cap);
        if (st != VELRI_OK) {
            goto done;
        }

        /* Group 1..N: host STATE storages shared zero-copy (UVA) with accelerator `peer`. */
        if (is_host) {
            for (uint32_t peer = 0U; peer < ctx->num_devices; ++peer) {
                if (peer == d) {
                    continue;
                }
                st = pack_state_owner_group(plan, d, peer, peer, pref_lim, host_min_align,
                                            &zero_items, &zero_cap, &nozero_items, &nozero_cap);
                if (st != VELRI_OK) {
                    goto done;
                }
            }
        }

        /* Pack non-host INPUT and OUTPUT into separate slot arenas so tiny INPUT buffers
         * (e.g. token_ids) always stay BAR-mapped even when OUTPUT logits exceed 256 KiB. */
        arena_cursor in_cur = {.offset = 0U, .max_align = velri_plan_effective_align(ctx, d, 0U)};
        arena_cursor out_cur = {.offset = 0U, .max_align = velri_plan_effective_align(ctx, d, 0U)};
        if (!is_host) {
            for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
                velri_plan_storage *ps = &plan->storages[i];
                if (ps->device_id != d ||
                    (ps->kind != VELRI_STORAGE_INPUT && ps->kind != VELRI_STORAGE_OUTPUT)) {
                    continue;
                }
                arena_cursor *cur = (ps->kind == VELRI_STORAGE_INPUT) ? &in_cur : &out_cur;
                size_t align = velri_plan_effective_align(ctx, d, ps->align);
                st = bump_arena(cur, ps->byte_size, align, &ps->arena_offset);
                if (st != VELRI_OK) {
                    goto done;
                }
                ps->arena_kind = VELRI_ARENA_IO;
            }
        }
        st = finalize_arena(&in_cur, &plan->slot_arena_bytes[VELRI_SLOT_ARENA_INPUT][d],
                            &plan->slot_arena_align[VELRI_SLOT_ARENA_INPUT][d]);
        if (st != VELRI_OK) {
            goto done;
        }
        st = finalize_arena(&out_cur, &plan->slot_arena_bytes[VELRI_SLOT_ARENA_OUTPUT][d],
                            &plan->slot_arena_align[VELRI_SLOT_ARENA_OUTPUT][d]);
        if (st != VELRI_OK) {
            goto done;
        }
    }

done:
    free(zero_items);
    free(nozero_items);
    return st;
}

static inline void min_bound(bool *has, size_t *cur, size_t val) {
    if (!*has || val < *cur) {
        *has = true;
        *cur = val;
    }
}

static void record_kv_bound(velri_plan_dyn_bounds *b, bool is_dyn, size_t static_rows,
                            size_t max_ctx) {
    size_t slack = (max_ctx >= static_rows) ? (max_ctx - static_rows) : 0U;
    if (is_dyn) {
        min_bound(&b->has_kv_dyn, &b->min_kv_dyn_limit, max_ctx);
        if (slack < b->min_kv_dyn_static_slack) {
            b->min_kv_dyn_static_slack = slack;
        }
    } else {
        min_bound(&b->has_kv_static, &b->min_kv_static_slack, slack);
    }
}

static void record_pos_tbl_bound(velri_pos_tbl_bounds *b, bool is_dyn, size_t tbl_rows,
                                 size_t srows, size_t spos) {
    size_t pos_sr_slack = (tbl_rows >= srows) ? (tbl_rows - srows) : 0U;
    size_t sp_slack = (tbl_rows >= spos) ? (tbl_rows - spos) : 0U;
    if (is_dyn) {
        min_bound(&b->has_dyn, &b->min_dyn_limit, tbl_rows);
        if (pos_sr_slack < b->min_dyn_pos_static_rows_slack) {
            b->min_dyn_pos_static_rows_slack = pos_sr_slack;
        }
        if (sp_slack < b->min_dyn_static_pos_slack) {
            b->min_dyn_static_pos_slack = sp_slack;
        }
    } else {
        min_bound(&b->has_static, &b->min_static_pos_slack, pos_sr_slack);
        if (tbl_rows < b->min_static_limit) {
            b->min_static_limit = tbl_rows;
        }
    }
}

velri_status velri_plan_build_hot_tables(velri_plan *plan) {
    uint32_t n_in = 0U, n_out = 0U, n_st = 0U, n_w = 0U;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        switch (plan->storages[i].kind) {
        case VELRI_STORAGE_INPUT:
            n_in++;
            break;
        case VELRI_STORAGE_OUTPUT:
            n_out++;
            break;
        case VELRI_STORAGE_STATE:
            n_st++;
            break;
        case VELRI_STORAGE_WEIGHT:
            n_w++;
            break;
        case VELRI_STORAGE_SCRATCH:
        default:
            break;
        }
    }
    plan->total_weight_storages = n_w;
    plan->unbound_weight_count = plan->weight_owner ? 0U : n_w;

    if (n_in > 0U) {
        plan->input_sids = (uint32_t *)malloc((size_t)n_in * sizeof(uint32_t));
        if (!plan->input_sids) return VELRI_ERR_NOMEM;
    }
    if (n_out > 0U) {
        plan->output_sids = (uint32_t *)malloc((size_t)n_out * sizeof(uint32_t));
        if (!plan->output_sids) return VELRI_ERR_NOMEM;
    }
    if (n_st > 0U) {
        plan->state_sids = (uint32_t *)malloc((size_t)n_st * sizeof(uint32_t));
        if (!plan->state_sids) return VELRI_ERR_NOMEM;
    }

    uint32_t ci = 0U, co = 0U, cs = 0U;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        switch (plan->storages[i].kind) {
        case VELRI_STORAGE_INPUT:
            plan->input_sids[ci++] = i;
            break;
        case VELRI_STORAGE_OUTPUT:
            plan->output_sids[co++] = i;
            break;
        case VELRI_STORAGE_STATE:
            plan->state_sids[cs++] = i;
            break;
        case VELRI_STORAGE_WEIGHT:
        case VELRI_STORAGE_SCRATCH:
        default:
            break;
        }
    }
    plan->num_input_sids = n_in;
    plan->num_output_sids = n_out;
    plan->num_state_sids = n_st;

    /* Pre-index VELRI_OP_CUSTOM weight bind validations (O(1) lookup in bind_weight_host). */
    if (plan->num_user_storages > 0U) {
        uint32_t *counts = (uint32_t *)calloc(plan->num_user_storages, sizeof(uint32_t));
        plan->weight_needs_snapshot = (uint8_t *)calloc(plan->num_user_storages, sizeof(uint8_t));
        if (!counts || !plan->weight_needs_snapshot) {
            free(counts);
            return VELRI_ERR_NOMEM;
        }
        uint32_t total_refs = 0U;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                if (total_refs == 0U) {
                    break;
                }
                plan->custom_bind_offsets =
                    (uint32_t *)malloc((size_t)(plan->num_user_storages + 1U) * sizeof(uint32_t));
                plan->custom_bind_refs = (velri_custom_bind_ref *)malloc(
                    (size_t)total_refs * sizeof(*plan->custom_bind_refs));
                if (!plan->custom_bind_offsets || !plan->custom_bind_refs) {
                    free(counts);
                    return VELRI_ERR_NOMEM;
                }
                uint32_t running = 0U;
                for (uint32_t sid = 0U; sid < plan->num_user_storages; ++sid) {
                    plan->custom_bind_offsets[sid] = running;
                    running += counts[sid];
                    counts[sid] = plan->custom_bind_offsets[sid];
                }
                plan->custom_bind_offsets[plan->num_user_storages] = running;
            }
            for (uint32_t s = 0U; s < plan->num_steps; ++s) {
                const velri_launch_step *st = &plan->steps[s];
                if (st->kind != VELRI_STEP_OP || st->u.op.is_region) {
                    continue;
                }
                const velri_resolved_op *op = &st->u.op.resolved;
                if (op->kind != VELRI_OP_CUSTOM || !op->ext_op || !op->ext_op->validate_bind) {
                    continue;
                }
                for (uint32_t i = 0U; i < op->num_inputs; ++i) {
                    if (!op->input_present[i] ||
                        (op->ext_op->weight_storage_mask & (1U << i)) == 0U) {
                        continue;
                    }
                    velri_storage_id sid = op->inputs[i].storage_id;
                    if (sid >= plan->num_user_storages) {
                        continue;
                    }
                    if (pass == 0) {
                        counts[sid]++;
                        total_refs++;
                        if ((op->ext_op->validate_bind_mask & (1U << i)) != 0U) {
                            plan->weight_needs_snapshot[sid] = 1U;
                        }
                    } else {
                        plan->custom_bind_refs[counts[sid]++] = (velri_custom_bind_ref){
                            .step_idx = s,
                            .input_idx = i,
                        };
                    }
                }
            }
        }
        free(counts);
    }

    /* Precompute exact O(1) dynamic step-parameter validation summary bounds. */
    velri_plan_dyn_bounds *db = &plan->dyn_bounds;
    memset(db, 0, sizeof(*db));
    db->min_kv_dyn_static_slack = SIZE_MAX;
    db->pos_tbl.min_dyn_pos_static_rows_slack = SIZE_MAX;
    db->pos_tbl.min_dyn_static_pos_slack = SIZE_MAX;
    db->pos_tbl.min_static_limit = SIZE_MAX;

    for (uint32_t s = 0U; s < plan->num_steps; ++s) {
        const velri_launch_step *step = &plan->steps[s];
        if (step->kind != VELRI_STEP_OP) {
            continue;
        }
        if (step->u.op.is_region) {
            const velri_resolved_region *reg = &step->u.op.region;
            const bool is_dyn = velri_region_is_dynamic_seq(reg);
            const size_t srows = reg->inputs[0].dims[0];
            if (is_dyn) {
                min_bound(&db->has_dyn_seq, &db->min_dyn_seq_rows, srows);
                if (reg->kind == VELRI_REGION_SDPA) {
                    size_t max_ctx = velri_region_sdpa_logical_max_ctx(reg);
                    record_kv_bound(db, true, srows, max_ctx);
                }
            }
            if (reg->kind == VELRI_REGION_ROPE_QK ||
                (reg->kind == VELRI_REGION_QKV_PROJ && reg->raw.attr.qkv_proj.has_rope)) {
                const bool fm = (reg->kind == VELRI_REGION_ROPE_QK)
                                    ? reg->raw.attr.rope_qk.freq_mode
                                    : reg->raw.attr.qkv_proj.freq_mode;
                if (!fm) {
                    const uint32_t ci = (reg->kind == VELRI_REGION_ROPE_QK) ? 2U : 11U;
                    const uint32_t si = (reg->kind == VELRI_REGION_ROPE_QK) ? 3U : 12U;
                    const size_t rdim = (reg->kind == VELRI_REGION_ROPE_QK)
                                            ? reg->raw.attr.rope_qk.rotary_dim
                                            : reg->raw.attr.qkv_proj.rotary_dim;
                    const size_t poff = (reg->kind == VELRI_REGION_ROPE_QK)
                                            ? reg->raw.attr.rope_qk.pos_offset
                                            : reg->raw.attr.qkv_proj.pos_offset;
                    size_t ct_n = 0U, st_n = 0U;
                    (void)velri_tensor_view_num_elements(&reg->inputs[ci], &ct_n);
                    (void)velri_tensor_view_num_elements(&reg->inputs[si], &st_n);
                    size_t half = rdim / 2U;
                    size_t tbl_rows = half ? ((ct_n < st_n ? ct_n : st_n) / half) : 0U;
                    record_pos_tbl_bound(&db->pos_tbl, is_dyn, tbl_rows, srows, poff);
                }
            }
            continue;
        }

        const velri_resolved_op *op = &step->u.op.resolved;
        bool is_dyn = velri_op_is_dynamic_seq(op);
        size_t srows = velri_op_static_rows(op);
        if (is_dyn) {
            min_bound(&db->has_dyn_seq, &db->min_dyn_seq_rows, srows);
        }
        switch (op->kind) {
        case VELRI_OP_ROPE: {
            if (!op->raw.attr.rope.freq_mode) {
                size_t ct_n = 0U, st_n = 0U;
                (void)velri_tensor_view_num_elements(&op->inputs[1], &ct_n);
                (void)velri_tensor_view_num_elements(&op->inputs[2], &st_n);
                size_t half = op->raw.attr.rope.rotary_dim / 2U;
                size_t tbl_rows = half ? ((ct_n < st_n ? ct_n : st_n) / half) : 0U;
                record_pos_tbl_bound(&db->pos_tbl, is_dyn, tbl_rows, srows,
                                     op->raw.attr.rope.pos_offset);
            }
            break;
        }
        case VELRI_OP_GATHER:
            if (!velri_op_gather_has_indices(op)) {
                record_pos_tbl_bound(&db->pos_tbl, is_dyn, op->inputs[0].dims[0], srows,
                                     op->raw.attr.gather.pos_offset);
            }
            break;
        case VELRI_OP_SLICE_READ:
            if (is_dyn) {
                size_t roff = op->raw.attr.slice_read.row_offset;
                if (!db->has_slice_read_dyn || roff > db->max_slice_read_row_offset) {
                    db->has_slice_read_dyn = true;
                    db->max_slice_read_row_offset = roff;
                }
            }
            break;
        case VELRI_OP_SLICE_WRITE:
        case VELRI_OP_MASK:
            record_kv_bound(db, is_dyn, srows, velri_op_kv_logical_max_ctx(op));
            break;
        case VELRI_OP_SOFTMAX:
            if (op->inputs[0].rank == 3U && op->raw.attr.softmax.dynamic_kv) {
                record_kv_bound(db, is_dyn, srows, velri_op_kv_logical_max_ctx(op));
            }
            break;
        case VELRI_OP_BATCHED_MATMUL:
            if (op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D &&
                op->raw.attr.batched_matmul.dynamic_kv) {
                record_kv_bound(db, is_dyn, srows, velri_op_kv_logical_max_ctx(op));
            }
            break;
        default:
            break;
        }
    }
    return VELRI_OK;
}

/* All OUTPUT storages of the final device occupy `VELRI_SLOT_ARENA_OUTPUT`.
 * Include their aligned byte range in the optional per-slot readback allocation. */
void velri_plan_output_readback(velri_plan *plan) {
    plan->readback = (velri_io_range){0};
    plan->readback_argmax_count = 0U;
    if (!plan->num_steps || plan->steps[plan->num_steps - 1U].kind != VELRI_STEP_OP) {
        return;
    }
    velri_device_id d = plan->steps[plan->num_steps - 1U].u.op.device_id;
    const velri_device_entry *de = &plan->ctx->devices[d];
    if (!de->vt->capture_graph || de->caps.max_readback_bytes == 0U) {
        return;
    }
    size_t first = SIZE_MAX, end = 0U;
    uint32_t dev_outputs = 0U;
    uint32_t single_sid = UINT32_MAX;
    for (uint32_t k = 0U; k < plan->num_output_sids; ++k) {
        uint32_t sid = plan->output_sids[k];
        const velri_plan_storage *ps = &plan->storages[sid];
        if (ps->device_id == d && ps->arena_kind == VELRI_ARENA_IO && ps->byte_size > 0U) {
            dev_outputs++;
            single_sid = sid;
            if (ps->arena_offset < first) {
                first = ps->arena_offset;
            }
            size_t last = ps->arena_offset + ps->byte_size;
            if (last > end) {
                end = last;
            }
        }
    }
    if (end > first) {
        size_t bytes = 0U;
        if (!velri_align_up_overflow(end - first, de->caps.min_align_bytes, &bytes) &&
            bytes <= de->caps.max_readback_bytes &&
            bytes <= plan->slot_arena_bytes[VELRI_SLOT_ARENA_OUTPUT][d] - first) {
            plan->readback = (velri_io_range){.offset = first, .bytes = bytes};
        }
    }
    if (plan->num_output_sids == 1U && dev_outputs == 1U && single_sid != UINT32_MAX &&
        de->vt->argmax_f32 != nullptr) {
        const velri_plan_storage *ps = &plan->storages[single_sid];
        if (ps->dtype == VELRI_DTYPE_F32 && ps->byte_size >= sizeof(float) &&
            (ps->byte_size % sizeof(float)) == 0U) {
            size_t n = ps->byte_size / sizeof(float);
            if (n <= (size_t)INT32_MAX && ps->arena_offset <= plan->slot_arena_bytes[VELRI_SLOT_ARENA_OUTPUT][d] &&
                ps->byte_size <= plan->slot_arena_bytes[VELRI_SLOT_ARENA_OUTPUT][d] - ps->arena_offset) {
                if (plan->readback.bytes == 0U) {
                    /* Allow greedy argmax even if full logits exceed max_readback_bytes! */
                    plan->readback = (velri_io_range){.offset = ps->arena_offset, .bytes = 0U};
                }
                plan->readback_argmax_count = (uint32_t)n;
            }
        }
    }
}

void velri_plan_compute_memory_report(velri_plan *plan) {
    velri_memory_report *rep = &plan->report;
    memset(rep, 0, sizeof(*rep));
    rep->num_devices = plan->ctx->num_devices;
    rep->ram_staging_bytes = plan->ram_staging_bytes;

    for (uint32_t d = 0U; d < rep->num_devices; ++d) {
        rep->devices[d].device_id = d;
        rep->devices[d].is_uma = plan->ctx->devices[d].caps.is_uma;
        rep->devices[d].scratch_packed_bytes =
            plan->slot_arena_bytes[VELRI_SLOT_ARENA_SCRATCH][d];
    }

    for (uint32_t i = 0U; i < plan->num_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        velri_device_memory_report *dr = &rep->devices[ps->device_id];
        switch (ps->kind) {
        case VELRI_STORAGE_WEIGHT:
            if (!plan->weight_owner) {
                size_t bytes = ps->packing.bytes ? ps->packing.bytes : ps->byte_size;
                dr->weight_bytes = velri_sat_add_size(dr->weight_bytes, bytes);
                if (ps->packing.bytes) {
                    size_t align = velri_plan_effective_align(plan->ctx, ps->device_id, ps->align);
                    size_t padding = velri_align_up(bytes, align) - bytes;
                    dr->allocator_overhead_bytes =
                        velri_sat_add_size(dr->allocator_overhead_bytes, padding);
                }
            }
            break;
        case VELRI_STORAGE_INPUT:
        case VELRI_STORAGE_OUTPUT:
            dr->input_output_bytes = velri_sat_add_size(dr->input_output_bytes, ps->byte_size);
            break;
        case VELRI_STORAGE_STATE:
            dr->state_bytes = velri_sat_add_size(dr->state_bytes, ps->byte_size);
            break;
        case VELRI_STORAGE_SCRATCH:
            if (ps->arena_kind == VELRI_ARENA_SCRATCH) {
                dr->scratch_unpacked_bytes =
                    velri_sat_add_size(dr->scratch_unpacked_bytes, ps->byte_size);
            }
            break;
        }
    }

    for (uint32_t d = 0U; d < rep->num_devices; ++d) {
        velri_device_memory_report *dr = &rep->devices[d];
        size_t ovh = dr->allocator_overhead_bytes;
        if (plan->readback.bytes && plan->steps[plan->num_steps - 1U].u.op.device_id == d) {
            ovh = velri_sat_add_size(ovh, plan->readback.bytes);
        }
        if (!plan->ctx->devices[d].caps.is_host_memory) {
            if (!plan->weight_owner) {
                size_t packed_w = 0U;
                const velri_slab_list *wsl = &plan->weight_slabs[d];
                for (uint32_t s = 0U; s < wsl->count; ++s) {
                    packed_w = velri_sat_add_size(packed_w, wsl->entries[s].bytes);
                }
                if (packed_w > dr->weight_bytes) {
                    ovh = velri_sat_add_size(ovh, packed_w - dr->weight_bytes);
                }
            }
            size_t io_bytes = velri_sat_add_size(
                plan->slot_arena_bytes[VELRI_SLOT_ARENA_INPUT][d],
                plan->slot_arena_bytes[VELRI_SLOT_ARENA_OUTPUT][d]);
            if (io_bytes > dr->input_output_bytes) {
                ovh = velri_sat_add_size(ovh, io_bytes - dr->input_output_bytes);
            }
        }
        size_t st_bytes = 0U;
        const velri_slab_list *ssl = &plan->state_slabs[d];
        for (uint32_t s = 0U; s < ssl->count; ++s) {
            st_bytes = velri_sat_add_size(st_bytes, ssl->entries[s].bytes);
        }
        size_t st_ovh = 0U;
        if (st_bytes > dr->state_bytes) {
            st_ovh = st_bytes - dr->state_bytes;
            ovh = velri_sat_add_size(ovh, st_ovh);
        }
        dr->state_overhead_bytes = st_ovh;
        dr->allocator_overhead_bytes = ovh;
    }

    for (uint32_t s = 0U; s < plan->num_steps; ++s) {
        if (plan->steps[s].kind == VELRI_STEP_RAM_TRANSFER) {
            rep->num_ram_transfers++;
        }
    }

    size_t total = rep->ram_staging_bytes;
    for (uint32_t d = 0U; d < rep->num_devices; ++d) {
        const velri_device_memory_report *dr = &rep->devices[d];
        total = velri_sat_add_size(total, dr->weight_bytes);
        total = velri_sat_add_size(total, dr->input_output_bytes);
        total = velri_sat_add_size(total, dr->state_bytes);
        total = velri_sat_add_size(total, dr->scratch_packed_bytes);
        total = velri_sat_add_size(total, dr->allocator_overhead_bytes);
    }
    rep->total_physical_bytes = total;
}
