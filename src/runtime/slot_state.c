#include "runtime_internal.h"
#include <string.h>

/*
 * Execution Slot Lifecycle, Weight & Host Binding, Persistent Shared STATE Management,
 * and Explicit State Synchronization / Reset.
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

velri_status velri_plan_bind_weight_host(velri_plan *plan, velri_storage_id storage_id,
                                         const void *host_ptr, size_t byte_size) {
    velri_status st = validate_host_bind(plan, storage_id, host_ptr, byte_size, true);
    if (st != VELRI_OK) {
        return st;
    }
    if (plan->weight_owner) {
        uint32_t peer_sid = plan->weight_peer_sid ? plan->weight_peer_sid[storage_id] : UINT32_MAX;
        if (peer_sid == UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
        return velri_plan_bind_weight_host(plan->weight_owner, peer_sid, host_ptr, byte_size);
    }

    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_plan_weight_binding *wb = &plan->weight_bindings[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    if (wb->packed_mem) {
        de->vt->pack_weight(de->dev, &ps->packing, host_ptr, wb->packed_mem);
        wb->bound_bytes = ps->packing.bytes;
        wb->is_bound = true;
        return VELRI_OK;
    }
    wb->host_ptr = host_ptr;
    wb->bound_bytes = byte_size;

    if (!de->caps.is_host_memory) {
        velri_buffer_binding dst = {
            .mem_handle = plan->weight_slabs[ps->device_id][ps->slab_idx],
            .byte_offset = ps->arena_offset,
            .byte_size = plan->weight_slab_bytes[ps->device_id][ps->slab_idx],
            .is_host_ptr = false,
        };
        st = de->vt->copy_from_ram(de->dev, &dst, host_ptr, ps->byte_size);
        if (st != VELRI_OK) {
            wb->is_bound = false;
            return st;
        }
    }
    wb->is_bound = true;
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
            if (sg->arenas[d]) {
                velri_device_entry *de = &sg->ctx->devices[d];
                de->vt->free(de->dev, sg->arenas[d]);
            }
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

    uint32_t n_state = 0U;
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            if (plan->storages[i].kind == VELRI_STORAGE_STATE &&
                plan->storages[i].device_id == d) {
                n_state++;
            }
        }
    }
    sg->num_state_storages = n_state;
    if (n_state > 0U) {
        sg->state_initialized = (bool *)calloc(n_state, sizeof(bool));
        if (!sg->state_initialized) {
            state_group_release(sg);
            return VELRI_ERR_NOMEM;
        }
    }

    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        size_t sz = plan->slot_arena_bytes[VELRI_SLOT_ARENA_STATE][d];
        size_t align = plan->slot_arena_align[VELRI_SLOT_ARENA_STATE][d];
        sg->arena_bytes[d] = sz;
        if (sz == 0U) {
            continue;
        }
        velri_status st = velri_device_alloc_tracked(plan->ctx, d, sz, align, VELRI_ARENA_STATE,
                                                     &sg->arenas[d]);
        if (st != VELRI_OK) {
            state_group_release(sg);
            return st;
        }
        st = zero_device_arena(plan->ctx, d, sg->arenas[d], sz);
        if (st != VELRI_OK) {
            state_group_release(sg);
            return st;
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
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            if (plan->storages[i].kind == VELRI_STORAGE_STATE &&
                plan->storages[i].device_id == d) {
                ord[i] = cur++;
            }
        }
    }
    *out_ord = ord;
    return VELRI_OK;
}

static velri_status slot_create_internal(velri_plan *plan, velri_slot *state_owner,
                                         velri_slot **out_slot) {
    if (!plan || !out_slot) {
        return VELRI_ERR_INVALID;
    }
    *out_slot = nullptr;

    if (state_owner) {
        velri_status vst =
            velri_plan_layout_match(plan, state_owner->plan, VELRI_STORAGE_STATE, nullptr);
        if (vst != VELRI_OK) {
            return vst;
        }
    }

    velri_slot *slot = (velri_slot *)calloc(1U, sizeof(*slot));
    if (!slot) {
        return VELRI_ERR_NOMEM;
    }
    velri_plan_retain(plan);
    slot->plan = plan;

    velri_status st = populate_state_ordinals(plan, &slot->state_ordinal);
    if (st != VELRI_OK) {
        velri_slot_destroy(slot);
        return st;
    }

    if (state_owner) {
        state_group_retain(state_owner->state_group);
        slot->state_group = state_owner->state_group;
        slot->needs_reset = velri_slot_needs_reset(state_owner);
    } else {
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
            if (a == VELRI_SLOT_ARENA_STATE) {
                slot->arenas[a][d] = slot->state_group->arenas[d];
                continue;
            }
            velri_arena_kind kind =
                (a == VELRI_SLOT_ARENA_IO) ? VELRI_ARENA_IO : VELRI_ARENA_SCRATCH;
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
        memset(slot->ram_staging, 0, plan->ram_staging_bytes);
    }

    velri_slot_capture_decode_graphs(slot);

    *out_slot = slot;
    return VELRI_OK;
}

velri_status velri_slot_create(velri_plan *plan, velri_slot **out_slot) {
    return slot_create_internal(plan, nullptr, out_slot);
}

velri_status velri_slot_create_shared_state(velri_plan *plan, velri_slot *state_owner,
                                            velri_slot **out_slot) {
    if (!state_owner) {
        return VELRI_ERR_INVALID;
    }
    return slot_create_internal(plan, state_owner, out_slot);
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
            velri_device_entry *de = &plan->ctx->devices[d];
            for (uint32_t a = VELRI_SLOT_ARENA_COUNT; a > 0U; --a) {
                uint32_t aid = a - 1U;
                if (aid == VELRI_SLOT_ARENA_STATE) {
                    continue;
                }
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
    sb->host_ptr = host_ptr;
    sb->bound_bytes = byte_size;
    sb->is_bound = true;
    return VELRI_OK;
}

velri_status velri_slot_sync_state_from_host(velri_slot *slot, velri_storage_id storage_id) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps = &slot->plan->storages[storage_id];
    velri_slot_storage_binding *sb = &slot->user_bindings[storage_id];
    if (ps->kind != VELRI_STORAGE_STATE || !sb->is_bound) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_slot_copy_host_to_storage(slot, storage_id, sb->host_ptr);
    if (st == VELRI_OK && slot->state_group) {
        uint32_t ord = slot->state_ordinal ? slot->state_ordinal[storage_id] : UINT32_MAX;
        if (ord < slot->state_group->num_state_storages) {
            slot->state_group->state_initialized[ord] = true;
        }
        slot->state_group->state_clean = false;
    }
    return st;
}

velri_status velri_slot_sync_state_to_host(velri_slot *slot, velri_storage_id storage_id) {
    if (!slot || storage_id >= slot->plan->num_user_storages) {
        return VELRI_ERR_INVALID;
    }
    const velri_plan_storage *ps = &slot->plan->storages[storage_id];
    const velri_slot_storage_binding *sb = &slot->user_bindings[storage_id];
    if (ps->kind != VELRI_STORAGE_STATE || !sb->is_bound) {
        return VELRI_ERR_INVALID;
    }
    return velri_slot_copy_storage_to_host(slot, storage_id, sb->host_ptr);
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

    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        size_t sz = plan->slot_arena_bytes[VELRI_SLOT_ARENA_SCRATCH][d];
        if (!slot->arenas[VELRI_SLOT_ARENA_SCRATCH][d] || sz == 0U) {
            continue;
        }
        slot->needs_reset = true;
        velri_status st =
            zero_device_arena(plan->ctx, d, slot->arenas[VELRI_SLOT_ARENA_SCRATCH][d], sz);
        if (st != VELRI_OK) {
            return st;
        }
    }

    if (sg) {
        if (!sg->state_clean) {
            for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
                if (!sg->arenas[d] || sg->arena_bytes[d] == 0U) {
                    continue;
                }
                slot->needs_reset = true;
                sg->needs_reset = true;
                velri_status st =
                    zero_device_arena(plan->ctx, d, sg->arenas[d], sg->arena_bytes[d]);
                if (st != VELRI_OK) {
                    return st;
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
