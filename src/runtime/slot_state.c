#include "runtime_internal.h"
#include <string.h>

/*
 * Execution Slot Lifecycle, O(1) Weight & Host Binding, Slabbed Persistent Shared STATE
 * Management, Explicit Range-Based State Sync, and Selective State Reset (0 B KV/SCRATCH zeroing).
 */

static velri_status validate_host_bind(const velri_plan *plan, velri_storage_id storage_id,
                                       const void *host_ptr, size_t byte_size, bool expect_weight) {
    if (!plan || !host_ptr || storage_id >= plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps = &plan->storages[storage_id];
    if (expect_weight) {
        if (ps->kind != VELRI_STORAGE_WEIGHT) {
            return VELRI_ERR_INVALID;
        }
    } else if (ps->kind == VELRI_STORAGE_SCRATCH || ps->kind == VELRI_STORAGE_WEIGHT) {
        return VELRI_ERR_INVALID;
    }
    if (byte_size < ps->byte_size) {
        return VELRI_ERR_INVALID;
    }
    size_t req_align = velri_dtype_align(ps->dtype);
    if (((uintptr_t)host_ptr % req_align) != 0U) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status zero_device_arena(velri_context *ctx, velri_device_id d, void *handle,
                                      size_t sz) {
    if (!handle || sz == 0U) {
        return VELRI_OK;
    }
    velri_device_entry *de = &ctx->devices[d];
    if (de->caps.is_host_memory) {
        memset(handle, 0, sz);
        return VELRI_OK;
    }
    if (de->vt->zero_mem) {
        return de->vt->zero_mem(de->dev, handle, sz);
    }
    /* Portable 0-alloc fallback for non-host backends that omit optional `zero_mem`. */
    static const uint8_t k_zero_chunk[65536] = {0};
    size_t off = 0U;
    while (off < sz) {
        size_t chunk = sz - off;
        if (chunk > sizeof(k_zero_chunk)) {
            chunk = sizeof(k_zero_chunk);
        }
        velri_buffer_binding dst = {
            .mem_handle = handle,
            .byte_offset = off,
            .byte_size = sz,
            .is_host_ptr = false,
        };
        velri_status st = de->vt->copy_from_ram(de->dev, &dst, k_zero_chunk, chunk);
        if (st != VELRI_OK) {
            return st;
        }
        off += chunk;
    }
    return VELRI_OK;
}

static bool apply_view_byte_offset(const void *base_ptr, size_t base_bytes, size_t byte_offset,
                                   const void **out_ptr, size_t *out_bytes) {
    if (!base_ptr || byte_offset > base_bytes) {
        return false;
    }
    *out_ptr = (const uint8_t *)base_ptr + byte_offset;
    *out_bytes = base_bytes - byte_offset;
    return true;
}

static inline bool plan_storage_needs_bind_snapshot(const velri_plan *plan,
                                                    velri_storage_id storage_id) {
    return plan->weight_needs_snapshot && storage_id < plan->num_user_storages &&
           plan->weight_needs_snapshot[storage_id] != 0U;
}

static velri_status validate_custom_weight_bind(const velri_plan *plan,
                                                velri_storage_id storage_id,
                                                const void *host_ptr, size_t byte_size) {
    if (!plan->custom_bind_offsets || !plan->custom_bind_refs ||
        storage_id >= plan->num_user_storages) {
        return VELRI_OK;
    }
    uint32_t begin = plan->custom_bind_offsets[storage_id];
    uint32_t end = plan->custom_bind_offsets[storage_id + 1U];
    if (begin == end) {
        return VELRI_OK;
    }

    const velri_plan *owner = plan->weight_owner ? plan->weight_owner : plan;
    for (uint32_t r = begin; r < end; ++r) {
        const velri_custom_bind_ref ref = plan->custom_bind_refs[r];
        const velri_resolved_op *op = &plan->steps[ref.step_idx].u.op.resolved;
        velri_ext_bind_check_ctx bctx;
        memset(&bctx, 0, sizeof(bctx));
        bctx.op = op;
        bctx.binding_input_idx = ref.input_idx;
        bctx.user_data = op->ext_op->user_data;
        for (uint32_t i = 0U; i < op->num_inputs; ++i) {
            if (!op->input_present[i] ||
                (op->ext_op->weight_storage_mask & (1U << i)) == 0U) {
                continue;
            }
            velri_storage_id sid = op->inputs[i].storage_id;
            const void *raw_ptr = nullptr;
            size_t raw_bytes = 0U;
            if (sid == storage_id) {
                raw_ptr = host_ptr;
                raw_bytes = byte_size;
            } else {
                velri_storage_id owner_sid =
                    (plan->weight_owner && plan->weight_peer_sid && sid < plan->num_user_storages)
                        ? plan->weight_peer_sid[sid]
                        : sid;
                if (owner_sid < owner->num_user_storages &&
                    owner->weight_bindings[owner_sid].is_bound) {
                    const velri_plan_weight_binding *wb = &owner->weight_bindings[owner_sid];
                    if (wb->bind_snapshot) {
                        raw_ptr = wb->bind_snapshot;
                        raw_bytes = wb->bind_snapshot_bytes;
                    } else if (wb->host_ptr &&
                               owner->ctx->devices[owner->storages[owner_sid].device_id]
                                   .caps.is_host_memory) {
                        raw_ptr = wb->host_ptr;
                        raw_bytes = wb->bound_bytes;
                    }
                }
            }
            if (raw_ptr) {
                if (!apply_view_byte_offset(raw_ptr, raw_bytes, op->inputs[i].byte_offset,
                                            &bctx.host_ptrs[i], &bctx.byte_sizes[i])) {
                    return VELRI_ERR_INVALID;
                }
            }
        }
        velri_status vst = op->ext_op->validate_bind(&bctx);
        if (vst != VELRI_OK) {
            return vst;
        }
    }
    return VELRI_OK;
}

static inline void mark_weight_bound(velri_plan *plan, velri_plan_weight_binding *wb, bool bound) {
    if (bound && !wb->is_bound) {
        wb->is_bound = true;
        if (plan->unbound_weight_count > 0U) {
            plan->unbound_weight_count--;
        }
    } else if (!bound && wb->is_bound) {
        wb->is_bound = false;
        plan->unbound_weight_count++;
    }
}

static void release_weight_uva_handles(velri_plan *plan, velri_plan_weight_binding *wb) {
    if (!plan || !plan->ctx || !wb) {
        return;
    }
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        if (wb->uva_handles[d]) {
            velri_device_entry *de = &plan->ctx->devices[d];
            de->vt->free(de->dev, wb->uva_handles[d]);
            wb->uva_handles[d] = nullptr;
            wb->uva_offsets[d] = 0U;
            wb->uva_imported[d] = false;
        }
    }
}

velri_status velri_plan_ensure_weight_uva(velri_plan *owner, uint32_t storage_id,
                                          uint32_t dev_mask) {
    if (!owner || !owner->ctx || owner->dry_run || storage_id >= owner->num_user_storages ||
        dev_mask == 0U) {
        return VELRI_OK;
    }
    const velri_plan_storage *ps = &owner->storages[storage_id];
    velri_plan_weight_binding *wb = &owner->weight_bindings[storage_id];
    if (!wb->is_bound || !wb->host_ptr || ps->byte_size == 0U) {
        return VELRI_OK;
    }
    for (uint32_t d = 0U; d < owner->ctx->num_devices && d < 32U; ++d) {
        if (((dev_mask >> d) & 1U) == 0U || wb->uva_handles[d] != nullptr) {
            continue;
        }
        velri_device_entry *de = &owner->ctx->devices[d];
        void *handle = nullptr;
        size_t base_off = 0U;
        if (de->caps.supports_host_ptr_import && de->vt->import_host_ptr) {
            velri_status ist = de->vt->import_host_ptr(de->dev, wb->host_ptr, ps->byte_size, true,
                                                       &handle, &base_off);
            if (ist == VELRI_OK && handle) {
                wb->uva_handles[d] = handle;
                wb->uva_offsets[d] = base_off;
                wb->uva_imported[d] = true;
                continue;
            }
        }
        if (de->vt->alloc_shared_host) {
            void *shared_ptr = nullptr;
            size_t eff_a = de->caps.min_align_bytes > 64U ? de->caps.min_align_bytes : 64U;
            if (ps->align > eff_a) {
                eff_a = ps->align;
            }
            velri_status ast = de->vt->alloc_shared_host(de->dev, ps->byte_size, eff_a, &handle,
                                                         &shared_ptr);
            if (ast != VELRI_OK) {
                return ast;
            }
            memcpy(shared_ptr, wb->host_ptr, ps->byte_size);
            wb->uva_handles[d] = handle;
            wb->uva_offsets[d] = 0U;
            wb->uva_imported[d] = false;
            continue;
        }
        return VELRI_ERR_UNSUPPORTED;
    }
    return VELRI_OK;
}

void velri_plan_try_import_weight_dma_uva(velri_plan *owner, uint32_t storage_id,
                                          uint32_t dev_mask) {
    if (!owner || !owner->ctx || owner->dry_run || storage_id >= owner->num_user_storages ||
        dev_mask == 0U) {
        return;
    }
    const velri_plan_storage *ps = &owner->storages[storage_id];
    velri_plan_weight_binding *wb = &owner->weight_bindings[storage_id];
    if (!wb->is_bound || !wb->host_ptr || ps->byte_size == 0U) {
        return;
    }
    for (uint32_t d = 0U; d < owner->ctx->num_devices && d < 32U; ++d) {
        if (((dev_mask >> d) & 1U) == 0U || wb->uva_handles[d] != nullptr) {
            continue;
        }
        velri_device_entry *de = &owner->ctx->devices[d];
        if (!de->caps.supports_host_ptr_import || !de->vt->import_host_ptr) {
            continue;
        }
        void *handle = nullptr;
        size_t base_off = 0U;
        velri_status ist = de->vt->import_host_ptr(de->dev, wb->host_ptr, ps->byte_size, true,
                                                   &handle, &base_off);
        if (ist == VELRI_OK && handle) {
            wb->uva_handles[d] = handle;
            wb->uva_offsets[d] = base_off;
            wb->uva_imported[d] = true;
        }
    }
}

bool velri_plan_weight_is_uva_imported(const velri_plan *plan, velri_storage_id storage_id) {
    if (!plan || storage_id >= plan->num_user_storages) {
        return false;
    }
    const velri_plan *owner = plan->weight_owner ? plan->weight_owner : plan;
    uint32_t widx = (plan->weight_owner && plan->weight_peer_sid) ? plan->weight_peer_sid[storage_id]
                                                                  : storage_id;
    if (widx >= owner->num_user_storages || !owner->weight_bindings) {
        return false;
    }
    const velri_plan_weight_binding *wb = &owner->weight_bindings[widx];
    for (uint32_t d = 0U; d < owner->ctx->num_devices; ++d) {
        if (wb->uva_imported[d]) {
            return true;
        }
    }
    return false;
}

bool velri_plan_weight_wants_dma_uva(const velri_plan *plan, velri_storage_id storage_id) {
    if (!plan || !plan->ctx || storage_id >= plan->num_user_storages) {
        return false;
    }
    const velri_plan *owner = plan->weight_owner ? plan->weight_owner : plan;
    uint32_t widx = (plan->weight_owner && plan->weight_peer_sid) ? plan->weight_peer_sid[storage_id]
                                                                  : storage_id;
    if (widx >= owner->num_user_storages || !owner->storages) {
        return false;
    }
    uint32_t mask = owner->storages[widx].dma_uva_peer_mask | owner->storages[widx].uva_peer_mask;
    for (uint32_t d = 0U; d < owner->ctx->num_devices && d < 32U; ++d) {
        if (((mask >> d) & 1U) != 0U && owner->ctx->devices[d].caps.supports_host_ptr_import) {
            return true;
        }
    }
    return false;
}

velri_status velri_plan_bind_weight_host(velri_plan *plan, velri_storage_id storage_id,
                                         const void *host_ptr, size_t byte_size) {
    if (!plan || plan->dry_run) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = validate_host_bind(plan, storage_id, host_ptr, byte_size, true);
    if (st != VELRI_OK) {
        return st;
    }
    if (plan->weight_owner) {
        st = validate_custom_weight_bind(plan, storage_id, host_ptr, byte_size);
        if (st != VELRI_OK) {
            return st;
        }
        uint32_t peer_sid = plan->weight_peer_sid ? plan->weight_peer_sid[storage_id] : UINT32_MAX;
        if (peer_sid == UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
        return velri_plan_bind_weight_host(plan->weight_owner, peer_sid, host_ptr, byte_size);
    }

    st = validate_custom_weight_bind(plan, storage_id, host_ptr, byte_size);
    if (st != VELRI_OK) {
        return st;
    }

    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_plan_weight_binding *wb = &plan->weight_bindings[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    if (wb->packed_mem) {
        release_weight_uva_handles(plan, wb);
        de->vt->pack_weight(de->dev, &ps->packing, host_ptr, wb->packed_mem);
        wb->host_ptr = (ps->uva_peer_mask || ps->dma_uva_peer_mask) ? host_ptr : nullptr;
        wb->bound_bytes = ps->packing.bytes;
        mark_weight_bound(plan, wb, true);
        if (ps->uva_peer_mask) {
            st = velri_plan_ensure_weight_uva(plan, storage_id, ps->uva_peer_mask);
            if (st != VELRI_OK) {
                release_weight_uva_handles(plan, wb);
                mark_weight_bound(plan, wb, false);
                return st;
            }
        }
        if (ps->dma_uva_peer_mask) {
            velri_plan_try_import_weight_dma_uva(plan, storage_id, ps->dma_uva_peer_mask);
        }
        return VELRI_OK;
    }

    if (!de->caps.is_host_memory) {
        const velri_slab_list *wsl = &plan->weight_slabs[ps->device_id];
        velri_buffer_binding dst = {
            .mem_handle = wsl->handles[ps->slab_idx],
            .byte_offset = ps->arena_offset,
            .byte_size = wsl->bytes[ps->slab_idx],
            .is_host_ptr = false,
        };
        st = de->vt->copy_from_ram(de->dev, &dst, host_ptr, ps->byte_size);
        if (st != VELRI_OK) {
            mark_weight_bound(plan, wb, false);
            return st;
        }
        wb->host_ptr = nullptr;
        wb->bound_bytes = byte_size;
        free(wb->bind_snapshot);
        wb->bind_snapshot = nullptr;
        wb->bind_snapshot_bytes = 0U;
        if (plan_storage_needs_bind_snapshot(plan, storage_id)) {
            if (byte_size > (size_t)VELRI_EXT_BIND_SNAPSHOT_MAX) {
                mark_weight_bound(plan, wb, false);
                return VELRI_ERR_OVERFLOW;
            }
            uint8_t *snap = (uint8_t *)malloc(byte_size);
            if (!snap) {
                mark_weight_bound(plan, wb, false);
                return VELRI_ERR_NOMEM;
            }
            memcpy(snap, host_ptr, byte_size);
            wb->bind_snapshot = snap;
            wb->bind_snapshot_bytes = byte_size;
        }
    } else {
        release_weight_uva_handles(plan, wb);
        wb->host_ptr = host_ptr;
        wb->bound_bytes = byte_size;
        mark_weight_bound(plan, wb, true);
        if (ps->uva_peer_mask) {
            st = velri_plan_ensure_weight_uva(plan, storage_id, ps->uva_peer_mask);
            if (st != VELRI_OK) {
                release_weight_uva_handles(plan, wb);
                mark_weight_bound(plan, wb, false);
                return st;
            }
        }
        if (ps->dma_uva_peer_mask) {
            velri_plan_try_import_weight_dma_uva(plan, storage_id, ps->dma_uva_peer_mask);
        }
        return VELRI_OK;
    }
    mark_weight_bound(plan, wb, true);
    return VELRI_OK;
}

typedef struct {
    velri_device_entry *de;
    void *slab_mem;
    size_t slab_bytes;
    size_t base_offset;
    size_t total_bytes;
    size_t written;
} weight_stream_write_ctx;

static velri_status weight_stream_write_chunk(void *raw_ctx, size_t dst_offset, const void *data,
                                              size_t bytes) {
    weight_stream_write_ctx *c = (weight_stream_write_ctx *)raw_ctx;
    if (!c || (bytes > 0U && !data)) {
        return VELRI_ERR_INVALID;
    }
    if (dst_offset != c->written || dst_offset > c->total_bytes ||
        bytes > c->total_bytes - dst_offset) {
        return VELRI_ERR_INVALID;
    }
    if (bytes == 0U) {
        return VELRI_OK;
    }
    velri_buffer_binding dst = {
        .mem_handle = c->slab_mem,
        .byte_offset = c->base_offset + dst_offset,
        .byte_size = c->slab_bytes,
        .is_host_ptr = false,
    };
    velri_status st = c->de->vt->copy_from_ram(c->de->dev, &dst, data, bytes);
    if (st == VELRI_OK) {
        c->written += bytes;
    }
    return st;
}

velri_status velri_plan_bind_weight_stream(velri_plan *plan, velri_storage_id storage_id,
                                           size_t byte_size, velri_weight_stream_fn stream_fn,
                                           void *user_ctx) {
    if (!plan || plan->dry_run || !stream_fn || storage_id >= plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps0 = &plan->storages[storage_id];
    if (ps0->kind != VELRI_STORAGE_WEIGHT || byte_size != ps0->byte_size) {
        return VELRI_ERR_INVALID;
    }
    if (plan->weight_owner) {
        if (plan_storage_needs_bind_snapshot(plan, storage_id)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        velri_status st = validate_custom_weight_bind(plan, storage_id, nullptr, byte_size);
        if (st != VELRI_OK) {
            return st;
        }
        uint32_t peer_sid = plan->weight_peer_sid ? plan->weight_peer_sid[storage_id] : UINT32_MAX;
        if (peer_sid == UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
        return velri_plan_bind_weight_stream(plan->weight_owner, peer_sid, byte_size, stream_fn,
                                             user_ctx);
    }

    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_plan_weight_binding *wb = &plan->weight_bindings[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    if (wb->packed_mem || de->caps.is_host_memory ||
        plan_storage_needs_bind_snapshot(plan, storage_id)) {
        return VELRI_ERR_UNSUPPORTED;
    }

    velri_status st = validate_custom_weight_bind(plan, storage_id, nullptr, byte_size);
    if (st != VELRI_OK) {
        return st;
    }

    const velri_slab_list *wsl = &plan->weight_slabs[ps->device_id];
    weight_stream_write_ctx wctx = {
        .de = de,
        .slab_mem = wsl->handles[ps->slab_idx],
        .slab_bytes = wsl->bytes[ps->slab_idx],
        .base_offset = ps->arena_offset,
        .total_bytes = ps->byte_size,
        .written = 0U,
    };
    mark_weight_bound(plan, wb, false);
    st = stream_fn(user_ctx, ps->byte_size, weight_stream_write_chunk, &wctx);
    if (st != VELRI_OK) {
        return st;
    }
    if (wctx.written != ps->byte_size) {
        return VELRI_ERR_INVALID;
    }

    wb->host_ptr = nullptr;
    wb->bound_bytes = byte_size;
    free(wb->bind_snapshot);
    wb->bind_snapshot = nullptr;
    wb->bind_snapshot_bytes = 0U;
    mark_weight_bound(plan, wb, true);
    return VELRI_OK;
}

static void state_group_retain(velri_state_group *sg) {
    if (sg) {
        velri_ref_inc(&sg->refcount);
    }
}

static void state_group_release(velri_state_group *sg) {
    if (!sg || !velri_ref_dec(&sg->refcount)) {
        return;
    }
    if (sg->ctx) {
        for (uint32_t d = 0U; d < sg->ctx->num_devices; ++d) {
            velri_slab_list *sl = &sg->slabs[d];
            for (uint32_t s = 0U; s < sl->count; ++s) {
                if (sl->handles && sl->handles[s]) {
                    velri_device_id own = sl->owner_devs ? sl->owner_devs[s] : d;
                    velri_device_entry *ode = &sg->ctx->devices[own];
                    ode->vt->free(ode->dev, sl->handles[s]);
                }
            }
            velri_slab_list_free_meta(sl);
        }
        velri_context_release(sg->ctx);
    }
    free(sg->state_initialized);
    free(sg);
}

static velri_status state_group_create(velri_plan *plan, velri_state_group **out_sg) {
    *out_sg = nullptr;
    velri_state_group *sg = (velri_state_group *)calloc(1U, sizeof(*sg));
    if (!sg) {
        return VELRI_ERR_NOMEM;
    }
    atomic_init(&sg->refcount, 1U);
    velri_context_retain(plan->ctx);
    sg->ctx = plan->ctx;
    sg->state_clean = true;

    uint32_t n_state = plan->num_state_sids;
    sg->num_state_storages = n_state;
    if (n_state > 0U) {
        sg->state_initialized = (bool *)calloc(n_state, sizeof(bool));
        if (!sg->state_initialized) {
            state_group_release(sg);
            return VELRI_ERR_NOMEM;
        }
    }

    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        const velri_slab_list *psl = &plan->state_slabs[d];
        if (psl->count == 0U) {
            continue;
        }
        velri_slab_list *dsl = &sg->slabs[d];
        dsl->handles = (void **)calloc(psl->count, sizeof(*dsl->handles));
        dsl->host_ptrs = (void **)calloc(psl->count, sizeof(*dsl->host_ptrs));
        dsl->owner_devs = (velri_device_id *)calloc(psl->count, sizeof(*dsl->owner_devs));
        dsl->bytes = (size_t *)calloc(psl->count, sizeof(*dsl->bytes));
        dsl->aligns = (size_t *)calloc(psl->count, sizeof(*dsl->aligns));
        dsl->needs_zero = (bool *)calloc(psl->count, sizeof(*dsl->needs_zero));
        if (!dsl->handles || !dsl->host_ptrs || !dsl->owner_devs || !dsl->bytes || !dsl->aligns ||
            !dsl->needs_zero) {
            state_group_release(sg);
            return VELRI_ERR_NOMEM;
        }
        dsl->count = psl->count;
        dsl->cap = psl->count;

        for (uint32_t s = 0U; s < psl->count; ++s) {
            velri_device_id own = psl->owner_devs ? psl->owner_devs[s] : d;
            dsl->owner_devs[s] = own;
            dsl->bytes[s] = psl->bytes[s];
            dsl->aligns[s] = psl->aligns[s];
            dsl->needs_zero[s] = psl->needs_zero[s];
            if (psl->bytes[s] == 0U) {
                continue;
            }
            velri_status st = VELRI_OK;
            if (own != d) {
                velri_device_entry *ode = &plan->ctx->devices[own];
                if (!ode->vt->alloc_shared_host) {
                    state_group_release(sg);
                    return VELRI_ERR_UNSUPPORTED;
                }
                st = ode->vt->alloc_shared_host(ode->dev, psl->bytes[s], psl->aligns[s],
                                                &dsl->handles[s], &dsl->host_ptrs[s]);
                if (st != VELRI_OK) {
                    state_group_release(sg);
                    return st;
                }
                if (psl->needs_zero[s]) {
                    memset(dsl->host_ptrs[s], 0, psl->bytes[s]);
                }
            } else {
                st = velri_device_alloc_tracked(plan->ctx, d, psl->bytes[s], psl->aligns[s],
                                                VELRI_ARENA_STATE, &dsl->handles[s]);
                if (st != VELRI_OK) {
                    state_group_release(sg);
                    return st;
                }
                if (plan->ctx->devices[d].caps.is_host_memory) {
                    dsl->host_ptrs[s] = dsl->handles[s];
                }
                /* Only zero slabs containing zero-init states; skip NO_ZERO_INIT KV cache slabs! */
                if (psl->needs_zero[s]) {
                    st = zero_device_arena(plan->ctx, d, dsl->handles[s], psl->bytes[s]);
                    if (st != VELRI_OK) {
                        state_group_release(sg);
                        return st;
                    }
                }
            }
        }
    }

    *out_sg = sg;
    return VELRI_OK;
}

static velri_status populate_state_ordinals(const velri_plan *plan, uint32_t **out_ord) {
    *out_ord = nullptr;
    if (plan->num_user_storages == 0U) {
        return VELRI_OK;
    }
    size_t bytes = 0U;
    if (velri_mul_overflow_size((size_t)plan->num_user_storages, sizeof(uint32_t), &bytes)) {
        return VELRI_ERR_OVERFLOW;
    }
    uint32_t *ord = (uint32_t *)malloc(bytes);
    if (!ord) {
        return VELRI_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        ord[i] = UINT32_MAX;
    }
    uint32_t cur = 0U;
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        for (uint32_t k = 0U; k < plan->num_state_sids; ++k) {
            uint32_t sid = plan->state_sids[k];
            if (plan->storages[sid].device_id == d) {
                ord[sid] = cur++;
            }
        }
    }
    *out_ord = ord;
    return VELRI_OK;
}

static velri_status slot_create_internal(velri_plan *plan, velri_slot *state_owner, uint32_t flags,
                                         velri_slot **out_slot) {
    if (!plan || plan->dry_run || !out_slot || (flags & ~(uint32_t)VELRI_SLOT_NO_CAPTURE) != 0U) {
        return VELRI_ERR_INVALID;
    }
    *out_slot = nullptr;

    uint32_t *state_peer = nullptr;
    if (state_owner) {
        if (plan->num_user_storages > 0U) {
            state_peer = (uint32_t *)malloc((size_t)plan->num_user_storages * sizeof(uint32_t));
            if (!state_peer) {
                return VELRI_ERR_NOMEM;
            }
            for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
                state_peer[i] = UINT32_MAX;
            }
        }
        velri_status vst =
            velri_plan_layout_match(plan, state_owner->plan, VELRI_STORAGE_STATE, state_peer);
        if (vst != VELRI_OK) {
            free(state_peer);
            return vst;
        }
    }

    velri_slot *slot = (velri_slot *)calloc(1U, sizeof(*slot));
    if (!slot) {
        free(state_peer);
        return VELRI_ERR_NOMEM;
    }
    velri_plan_retain(plan);
    slot->plan = plan;
    slot->unbound_io_count = plan->num_input_sids + plan->num_output_sids;

    velri_status st = VELRI_OK;
    if (state_owner) {
        if (plan->num_user_storages > 0U) {
            slot->state_ordinal =
                (uint32_t *)malloc((size_t)plan->num_user_storages * sizeof(uint32_t));
            if (!slot->state_ordinal) {
                free(state_peer);
                velri_slot_destroy(slot);
                return VELRI_ERR_NOMEM;
            }
            for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
                uint32_t peer = state_peer[i];
                slot->state_ordinal[i] =
                    (peer != UINT32_MAX && state_owner->state_ordinal)
                        ? state_owner->state_ordinal[peer]
                        : UINT32_MAX;
            }
        }
        free(state_peer);
        state_peer = nullptr;
        state_group_retain(state_owner->state_group);
        slot->state_group = state_owner->state_group;
        slot->needs_reset = velri_slot_needs_reset(state_owner);
        /* If owner allocated a CPU-only STATE slab that this peer accesses via UVA, zero-copy import it. */
        for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
            const velri_slab_list *psl = &plan->state_slabs[d];
            const velri_slab_list *osl = &slot->state_group->slabs[d];
            bool need_import = false;
            for (uint32_t s = 0U; s < psl->count; ++s) {
                if (psl->owner_devs && osl->owner_devs && psl->owner_devs[s] != d &&
                    osl->owner_devs[s] == d && psl->bytes[s] > 0U) {
                    need_import = true;
                    break;
                }
            }
            if (!need_import) {
                continue;
            }
            slot->peer_state_uva_handles[d] = (void **)calloc(psl->count, sizeof(void *));
            slot->peer_state_uva_offsets[d] = (size_t *)calloc(psl->count, sizeof(size_t));
            slot->peer_state_uva_devs[d] =
                (velri_device_id *)calloc(psl->count, sizeof(velri_device_id));
            if (!slot->peer_state_uva_handles[d] || !slot->peer_state_uva_offsets[d] ||
                !slot->peer_state_uva_devs[d]) {
                velri_slot_destroy(slot);
                return VELRI_ERR_NOMEM;
            }
            slot->peer_state_uva_counts[d] = psl->count;
            for (uint32_t s = 0U; s < psl->count; ++s) {
                if (psl->owner_devs[s] != d && osl->owner_devs[s] == d && psl->bytes[s] > 0U) {
                    velri_device_id acc = psl->owner_devs[s];
                    velri_device_entry *ade = &plan->ctx->devices[acc];
                    void *host_p = osl->host_ptrs ? osl->host_ptrs[s] : osl->handles[s];
                    if (!ade->vt->import_host_ptr || !host_p) {
                        velri_slot_destroy(slot);
                        return VELRI_ERR_UNSUPPORTED;
                    }
                    st = ade->vt->import_host_ptr(ade->dev, host_p, psl->bytes[s], false,
                                                  &slot->peer_state_uva_handles[d][s],
                                                  &slot->peer_state_uva_offsets[d][s]);
                    if (st != VELRI_OK) {
                        velri_slot_destroy(slot);
                        return st;
                    }
                    slot->peer_state_uva_devs[d][s] = acc;
                }
            }
        }
    } else {
        st = populate_state_ordinals(plan, &slot->state_ordinal);
        if (st != VELRI_OK) {
            velri_slot_destroy(slot);
            return st;
        }
        st = state_group_create(plan, &slot->state_group);
        if (st != VELRI_OK) {
            velri_slot_destroy(slot);
            return st;
        }
    }

    if (plan->num_user_storages > 0U) {
        slot->user_bindings = (velri_slot_storage_binding *)calloc(
            plan->num_user_storages, sizeof(*slot->user_bindings));
        if (!slot->user_bindings) {
            velri_slot_destroy(slot);
            return VELRI_ERR_NOMEM;
        }
    }

    uint32_t bcap = (plan->max_batch_len > 0U) ? plan->max_batch_len : 1U;
    slot->batch_items = (velri_submit_item *)calloc(bcap, sizeof(*slot->batch_items));
    slot->batch_in = calloc(bcap, sizeof(*slot->batch_in));
    slot->batch_out = calloc(bcap, sizeof(*slot->batch_out));
    if (!slot->batch_items || !slot->batch_in || !slot->batch_out) {
        velri_slot_destroy(slot);
        return VELRI_ERR_NOMEM;
    }
    slot->batch_cap = bcap;

    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        for (uint32_t a = 0U; a < VELRI_SLOT_ARENA_COUNT; ++a) {
            size_t sz = plan->slot_arena_bytes[a][d];
            if (sz == 0U) {
                continue;
            }
            velri_arena_kind kind =
                (a == VELRI_SLOT_ARENA_SCRATCH) ? VELRI_ARENA_SCRATCH : VELRI_ARENA_IO;
            st = velri_device_alloc_tracked(plan->ctx, d, sz, plan->slot_arena_align[a][d], kind,
                                            &slot->arenas[a][d]);
            if (st != VELRI_OK) {
                velri_slot_destroy(slot);
                return st;
            }
        }
    }

    if (plan->ram_staging_bytes > 0U) {
        slot->ram_staging = velri_os_aligned_alloc(64U, plan->ram_staging_bytes);
        if (!slot->ram_staging) {
            velri_slot_destroy(slot);
            return VELRI_ERR_NOMEM;
        }
        slot->ram_staging_cap = plan->ram_staging_bytes;
        memset(slot->ram_staging, 0, plan->ram_staging_bytes);
    }

    if ((flags & VELRI_SLOT_NO_CAPTURE) == 0U) {
        velri_slot_capture_decode_graphs(slot);
    }

    *out_slot = slot;
    return VELRI_OK;
}

velri_status velri_slot_create(velri_plan *plan, velri_slot **out_slot) {
    return slot_create_internal(plan, nullptr, 0U, out_slot);
}

velri_status velri_slot_create_shared_state(velri_plan *plan, velri_slot *state_owner,
                                            velri_slot **out_slot) {
    if (!state_owner) {
        return VELRI_ERR_INVALID;
    }
    return slot_create_internal(plan, state_owner, 0U, out_slot);
}

velri_status velri_slot_create_ex(velri_plan *plan, velri_slot *state_owner, uint32_t flags,
                                  velri_slot **out_slot) {
    return slot_create_internal(plan, state_owner, flags, out_slot);
}

void velri_slot_destroy(velri_slot *slot) {
    if (!slot) {
        return;
    }
    velri_plan *plan = slot->plan;
    velri_state_group *sg = slot->state_group;
    if (plan && plan->ctx) {
        /* Destroy captured graphs BEFORE releasing `state_group` so shared STATE BDAs stay valid. */
        for (uint32_t i = 0U; slot->captured && i < plan->num_capture_batches; ++i) {
            const velri_slot_captured_batch *batch = &slot->captured[i];
            if (batch->graph) {
                velri_device_entry *de = &plan->ctx->devices[batch->device_id];
                de->vt->destroy_captured_graph(de->dev, batch->graph);
            }
        }
        for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
            if (slot->peer_state_uva_handles[d]) {
                for (uint32_t s = 0U; s < slot->peer_state_uva_counts[d]; ++s) {
                    if (slot->peer_state_uva_handles[d][s]) {
                        velri_device_id acc = slot->peer_state_uva_devs[d][s];
                        velri_device_entry *ade = &plan->ctx->devices[acc];
                        ade->vt->free(ade->dev, slot->peer_state_uva_handles[d][s]);
                    }
                }
                free(slot->peer_state_uva_handles[d]);
                free(slot->peer_state_uva_offsets[d]);
                free(slot->peer_state_uva_devs[d]);
            }
            velri_device_entry *de = &plan->ctx->devices[d];
            for (uint32_t a = VELRI_SLOT_ARENA_COUNT; a > 0U; --a) {
                uint32_t aid = a - 1U;
                if (slot->arenas[aid][d]) {
                    de->vt->free(de->dev, slot->arenas[aid][d]);
                }
            }
        }
    }
    free(slot->captured);
    free(slot->batch_items);
    free(slot->batch_in);
    free(slot->batch_out);
    velri_os_aligned_free(slot->ram_staging);
    free(slot->user_bindings);
    free(slot->state_ordinal);
    free(slot);
    if (sg) {
        state_group_release(sg);
    }
    velri_plan_release(plan);
}

velri_status velri_slot_bind_host(velri_slot *slot, velri_storage_id storage_id, void *host_ptr,
                                  size_t byte_size) {
    if (!slot) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = validate_host_bind(slot->plan, storage_id, host_ptr, byte_size, false);
    if (st != VELRI_OK) {
        return st;
    }

    velri_slot_storage_binding *sb = &slot->user_bindings[storage_id];
    const velri_storage_kind kind = slot->plan->storages[storage_id].kind;
    if (!sb->is_bound && (kind == VELRI_STORAGE_INPUT || kind == VELRI_STORAGE_OUTPUT)) {
        if (slot->unbound_io_count > 0U) {
            slot->unbound_io_count--;
        }
    }
    sb->host_ptr = host_ptr;
    sb->bound_bytes = byte_size;
    sb->is_bound = true;
    return VELRI_OK;
}

velri_status velri_slot_sync_state_range_from_host(velri_slot *slot, velri_storage_id storage_id,
                                                   size_t byte_offset, size_t byte_size) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps = &slot->plan->storages[storage_id];
    velri_slot_storage_binding *sb = &slot->user_bindings[storage_id];
    if (ps->kind != VELRI_STORAGE_STATE || !sb->is_bound || byte_offset > ps->byte_size ||
        byte_size > ps->byte_size - byte_offset) {
        return VELRI_ERR_INVALID;
    }
    const void *src = (const uint8_t *)sb->host_ptr + byte_offset;
    velri_status st =
        velri_slot_copy_host_to_storage_range(slot, storage_id, byte_offset, src, byte_size);
    if (st == VELRI_OK && slot->state_group) {
        uint32_t ord = slot->state_ordinal ? slot->state_ordinal[storage_id] : UINT32_MAX;
        if (ord < slot->state_group->num_state_storages) {
            slot->state_group->state_initialized[ord] = true;
        }
        slot->state_group->state_clean = false;
    }
    return st;
}

velri_status velri_slot_sync_state_range_to_host(velri_slot *slot, velri_storage_id storage_id,
                                                 size_t byte_offset, size_t byte_size) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps = &slot->plan->storages[storage_id];
    const velri_slot_storage_binding *sb = &slot->user_bindings[storage_id];
    if (ps->kind != VELRI_STORAGE_STATE || !sb->is_bound || byte_offset > ps->byte_size ||
        byte_size > ps->byte_size - byte_offset) {
        return VELRI_ERR_INVALID;
    }
    void *dst = (uint8_t *)sb->host_ptr + byte_offset;
    return velri_slot_copy_storage_to_host_range(slot, storage_id, byte_offset, dst, byte_size);
}

velri_status velri_slot_sync_state_from_host(velri_slot *slot, velri_storage_id storage_id) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    return velri_slot_sync_state_range_from_host(slot, storage_id, 0U,
                                                 slot->plan->storages[storage_id].byte_size);
}

velri_status velri_slot_sync_state_to_host(velri_slot *slot, velri_storage_id storage_id) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    return velri_slot_sync_state_range_to_host(slot, storage_id, 0U,
                                               slot->plan->storages[storage_id].byte_size);
}

bool velri_slot_needs_reset(const velri_slot *slot) {
    if (!slot) {
        return false;
    }
    return slot->needs_reset || (slot->state_group && slot->state_group->needs_reset);
}

velri_status velri_slot_reset(velri_slot *slot) {
    if (!slot) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan *plan = slot->plan;
    velri_state_group *sg = slot->state_group;

    /* SCRATCH is always overwritten before being read; never waste bandwidth zeroing it.
     * For STATE, zero ONLY slabs containing zero-init states (skip NO_ZERO_INIT KV slabs). */
    if (sg) {
        if (!sg->state_clean) {
            for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
                const velri_slab_list *sl = &sg->slabs[d];
                for (uint32_t s = 0U; s < sl->count; ++s) {
                    if (!sl->needs_zero[s] || !sl->handles[s] || sl->bytes[s] == 0U) {
                        continue;
                    }
                    slot->needs_reset = true;
                    sg->needs_reset = true;
                    velri_status st = VELRI_OK;
                    if (sl->host_ptrs && sl->host_ptrs[s]) {
                        memset(sl->host_ptrs[s], 0, sl->bytes[s]);
                    } else {
                        velri_device_id own = sl->owner_devs ? sl->owner_devs[s] : d;
                        st = zero_device_arena(plan->ctx, own, sl->handles[s], sl->bytes[s]);
                    }
                    if (st != VELRI_OK) {
                        return st;
                    }
                }
            }
            for (uint32_t i = 0U; i < sg->num_state_storages; ++i) {
                sg->state_initialized[i] = false;
            }
            sg->state_clean = true;
        }
        sg->needs_reset = false;
    }
    slot->needs_reset = false;
    return VELRI_OK;
}

uint64_t velri_slot_last_run_allocs(const velri_slot *slot) {
    return slot ? slot->last_run_allocs : 0U;
}

uint64_t velri_slot_last_run_graph_replays(const velri_slot *slot) {
    return slot ? slot->last_run_graph_replays : 0U;
}

uint64_t velri_slot_last_run_transfer_bytes(const velri_slot *slot) {
    return slot ? slot->last_run_transfer_bytes : 0U;
}
