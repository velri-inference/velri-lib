#include "plan_internal.h"
#include <string.h>

/*
 * Device Arena Packing (WEIGHT Slabs, STATE, IO), Shared-Layout Verification,
 * Output Readback Window Selection, and Memory Budget Reporting.
 */

typedef struct {
    size_t offset;
    size_t max_align;
} arena_cursor;

size_t velri_plan_effective_align(const velri_context *ctx, velri_device_id d, size_t req_align) {
    size_t min_a = ctx->devices[d].caps.min_align_bytes;
    if (min_a < 64U) {
        min_a = 64U;
    }
    return req_align < min_a ? min_a : req_align;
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

velri_status velri_plan_pack_weight_slabs(velri_plan *plan, bool allocate_slabs) {
    velri_context *ctx = plan->ctx;
    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        if (ctx->devices[d].caps.is_host_memory) {
            continue;
        }
        uint32_t cur_slab = 0U;
        arena_cursor cur = {.offset = 0U, .max_align = velri_plan_effective_align(ctx, d, 0U)};

        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            velri_plan_storage *ps = &plan->storages[i];
            if (ps->kind != VELRI_STORAGE_WEIGHT || ps->device_id != d) {
                continue;
            }
            size_t align = velri_plan_effective_align(ctx, d, ps->align);
            size_t peek_off = 0U, peek_end = 0U;
            if (velri_align_up_overflow(cur.offset, align, &peek_off) ||
                velri_add_overflow_size(peek_off, ps->byte_size, &peek_end)) {
                return VELRI_ERR_OVERFLOW;
            }
            if (cur.offset > 0U && peek_end > VELRI_WEIGHT_SLAB_LIMIT) {
                velri_status st = finalize_arena(&cur, &plan->weight_slab_bytes[d][cur_slab],
                                                 &plan->weight_slab_align[d][cur_slab]);
                if (st != VELRI_OK) {
                    return st;
                }
                cur_slab++;
                if (cur_slab >= VELRI_MAX_WEIGHT_SLABS) {
                    return VELRI_ERR_NOMEM;
                }
                cur.offset = 0U;
                cur.max_align = velri_plan_effective_align(ctx, d, 0U);
            }

            size_t placed_off = 0U;
            velri_status st = bump_arena(&cur, ps->byte_size, align, &placed_off);
            if (st != VELRI_OK) {
                return st;
            }
            ps->arena_kind = VELRI_ARENA_WEIGHT;
            ps->slab_idx = cur_slab;
            ps->arena_offset = placed_off;
        }

        if (cur.offset > 0U) {
            velri_status st = finalize_arena(&cur, &plan->weight_slab_bytes[d][cur_slab],
                                             &plan->weight_slab_align[d][cur_slab]);
            if (st != VELRI_OK) {
                return st;
            }
            plan->num_weight_slabs[d] = cur_slab + 1U;
        }

        if (allocate_slabs) {
            for (uint32_t s = 0U; s < plan->num_weight_slabs[d]; ++s) {
                velri_status st = velri_device_alloc_tracked(
                    ctx, d, plan->weight_slab_bytes[d][s], plan->weight_slab_align[d][s],
                    VELRI_ARENA_WEIGHT, &plan->weight_slabs[d][s]);
                if (st != VELRI_OK) {
                    return st;
                }
            }
        }
    }
    return VELRI_OK;
}

velri_status velri_plan_layout_match(const velri_plan *plan, const velri_plan *owner,
                                     velri_storage_kind kind, uint32_t *out_peer_sid) {
    if (!plan || !owner || plan->ctx != owner->ctx) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
        if (kind == VELRI_STORAGE_WEIGHT) {
            if (plan->num_weight_slabs[d] != owner->num_weight_slabs[d]) {
                return VELRI_ERR_INVALID;
            }
            for (uint32_t s = 0U; s < plan->num_weight_slabs[d]; ++s) {
                if (plan->weight_slab_bytes[d][s] != owner->weight_slab_bytes[d][s] ||
                    plan->weight_slab_align[d][s] > owner->weight_slab_align[d][s]) {
                    return VELRI_ERR_INVALID;
                }
            }
        } else if (kind == VELRI_STORAGE_STATE) {
            size_t sz = plan->slot_arena_bytes[VELRI_SLOT_ARENA_STATE][d];
            if (sz != owner->slot_arena_bytes[VELRI_SLOT_ARENA_STATE][d]) {
                return VELRI_ERR_INVALID;
            }
            if (sz > 0U && plan->slot_arena_align[VELRI_SLOT_ARENA_STATE][d] >
                               owner->slot_arena_align[VELRI_SLOT_ARENA_STATE][d]) {
                return VELRI_ERR_INVALID;
            }
        }

        uint32_t j = 0U;
        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            const velri_plan_storage *ps = &plan->storages[i];
            if (ps->kind != kind || ps->device_id != d) {
                continue;
            }
            while (j < owner->num_user_storages &&
                   (owner->storages[j].kind != kind || owner->storages[j].device_id != d)) {
                j++;
            }
            if (j >= owner->num_user_storages) {
                return VELRI_ERR_INVALID;
            }
            const velri_plan_storage *ops = &owner->storages[j];
            if (ps->dtype != ops->dtype || ps->byte_size != ops->byte_size ||
                ps->arena_kind != ops->arena_kind || ps->slab_idx != ops->slab_idx ||
                ps->arena_offset != ops->arena_offset ||
                (kind == VELRI_STORAGE_WEIGHT && ps->arena_kind == VELRI_ARENA_NONE &&
                 velri_plan_effective_align(plan->ctx, d, ps->align) >
                     velri_plan_effective_align(owner->ctx, d, ops->align))) {
                return VELRI_ERR_INVALID;
            }
            if (out_peer_sid) {
                out_peer_sid[i] = j;
            }
            j++;
        }
        while (j < owner->num_user_storages) {
            if (owner->storages[j].kind == kind && owner->storages[j].device_id == d) {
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
        for (uint32_t s = 0U; s < plan->num_weight_slabs[d]; ++s) {
            plan->weight_slabs[d][s] = owner->weight_slabs[d][s];
        }
    }
    return VELRI_OK;
}

velri_status velri_plan_pack_state_and_io(velri_plan *plan) {
    velri_context *ctx = plan->ctx;
    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        bool is_host = ctx->devices[d].caps.is_host_memory;
        arena_cursor st_cur = {.offset = 0U, .max_align = velri_plan_effective_align(ctx, d, 0U)};
        arena_cursor io_cur = {.offset = 0U, .max_align = velri_plan_effective_align(ctx, d, 0U)};

        for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
            velri_plan_storage *ps = &plan->storages[i];
            if (ps->device_id != d) {
                continue;
            }
            if (ps->kind == VELRI_STORAGE_STATE) {
                size_t align = velri_plan_effective_align(ctx, d, ps->align);
                velri_status st = bump_arena(&st_cur, ps->byte_size, align, &ps->arena_offset);
                if (st != VELRI_OK) {
                    return st;
                }
                ps->arena_kind = VELRI_ARENA_STATE;
            } else if (!is_host &&
                       (ps->kind == VELRI_STORAGE_INPUT || ps->kind == VELRI_STORAGE_OUTPUT)) {
                size_t align = velri_plan_effective_align(ctx, d, ps->align);
                velri_status st = bump_arena(&io_cur, ps->byte_size, align, &ps->arena_offset);
                if (st != VELRI_OK) {
                    return st;
                }
                ps->arena_kind = VELRI_ARENA_IO;
            }
        }

        velri_status st = finalize_arena(&st_cur,
                                         &plan->slot_arena_bytes[VELRI_SLOT_ARENA_STATE][d],
                                         &plan->slot_arena_align[VELRI_SLOT_ARENA_STATE][d]);
        if (st != VELRI_OK) {
            return st;
        }
        st = finalize_arena(&io_cur, &plan->slot_arena_bytes[VELRI_SLOT_ARENA_IO][d],
                            &plan->slot_arena_align[VELRI_SLOT_ARENA_IO][d]);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return VELRI_OK;
}

/* All OUTPUT storages of the final device share one packed IO arena. Include only
 * their enclosing aligned byte range in the optional per-slot readback allocation. */
void velri_plan_output_readback(velri_plan *plan) {
    if (!plan->num_steps || plan->steps[plan->num_steps - 1U].kind != VELRI_STEP_OP) {
        return;
    }
    velri_device_id d = plan->steps[plan->num_steps - 1U].u.op.device_id;
    const velri_device_entry *de = &plan->ctx->devices[d];
    if (!de->vt->capture_graph || de->caps.max_readback_bytes == 0U) {
        return;
    }
    size_t first = SIZE_MAX, end = 0U;
    for (uint32_t s = 0U; s < plan->num_user_storages; ++s) {
        const velri_plan_storage *ps = &plan->storages[s];
        if (ps->device_id == d && ps->arena_kind == VELRI_ARENA_IO &&
            ps->kind == VELRI_STORAGE_OUTPUT && ps->byte_size > 0U) {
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
            bytes <= plan->slot_arena_bytes[VELRI_SLOT_ARENA_IO][d] - first) {
            plan->readback = (velri_io_range){.offset = first, .bytes = bytes};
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
                for (uint32_t s = 0U; s < plan->num_weight_slabs[d]; ++s) {
                    packed_w = velri_sat_add_size(packed_w, plan->weight_slab_bytes[d][s]);
                }
                if (packed_w > dr->weight_bytes) {
                    ovh = velri_sat_add_size(ovh, packed_w - dr->weight_bytes);
                }
            }
            size_t io_bytes = plan->slot_arena_bytes[VELRI_SLOT_ARENA_IO][d];
            if (io_bytes > dr->input_output_bytes) {
                ovh = velri_sat_add_size(ovh, io_bytes - dr->input_output_bytes);
            }
        }
        size_t st_bytes = plan->slot_arena_bytes[VELRI_SLOT_ARENA_STATE][d];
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
