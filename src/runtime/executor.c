#include "runtime_internal.h"
#include <string.h>
#include <velri_lib/platform.h>

/*
 * Runtime Launch-Graph Executor, O(1) Hot-Path Validation & Binding Resolution,
 * Demand-Driven Slice Transfers, Zero-Copy Host UVA Binding, Double-Buffered Async
 * Weight Prefetch, Persistent Graph Capture/Replay, and Real Backend Allocation Telemetry.
 * Zero hot-path heap/device allocations during `velri_slot_run`.
 */

velri_buffer_binding velri_slot_resolve_storage_binding_for_dev(const velri_slot *slot,
                                                                uint32_t plan_storage_idx,
                                                                size_t view_byte_offset,
                                                                velri_device_id consumer_dev) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[plan_storage_idx];
    const velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    velri_buffer_binding b;
    memset(&b, 0, sizeof(b));

    switch (ps->arena_kind) {
    case VELRI_ARENA_SCRATCH:
    case VELRI_ARENA_IO: {
        velri_slot_arena_id aid = VELRI_SLOT_ARENA_SCRATCH;
        if (ps->arena_kind == VELRI_ARENA_IO) {
            aid = (ps->kind == VELRI_STORAGE_INPUT) ? VELRI_SLOT_ARENA_INPUT
                                                    : VELRI_SLOT_ARENA_OUTPUT;
        }
        b.mem_handle = slot->arenas[aid][ps->device_id];
        b.byte_offset = ps->arena_offset + view_byte_offset;
        b.byte_size = plan->slot_arena_bytes[aid][ps->device_id];
        b.is_host_ptr = (ps->arena_kind == VELRI_ARENA_IO) ? false : de->caps.is_host_memory;
        return b;
    }

    case VELRI_ARENA_STATE: {
        const velri_slab_entry *se = &slot->state_group->slabs[ps->device_id].entries[ps->slab_idx];
        if (consumer_dev == ps->device_id) {
            if (de->caps.is_host_memory) {
                b.mem_handle = se->host_ptr ? se->host_ptr : se->handle;
                b.is_host_ptr = true;
            } else {
                b.mem_handle = se->handle;
                b.is_host_ptr = false;
            }
            b.byte_offset = ps->arena_offset + view_byte_offset;
            b.byte_size = se->bytes;
            return b;
        }
        /* Zero-copy UVA access to a host-memory STATE slab from a direct-access accelerator. */
        if (se->owner_dev == consumer_dev) {
            b.mem_handle = se->handle;
            b.byte_offset = ps->arena_offset + view_byte_offset;
            b.byte_size = se->bytes;
            b.is_host_ptr = false;
            return b;
        }
        if (slot->peer_state_uva[ps->device_id] &&
            ps->slab_idx < slot->peer_state_uva_counts[ps->device_id]) {
            const velri_peer_uva_entry *pu = &slot->peer_state_uva[ps->device_id][ps->slab_idx];
            if (pu->handle && pu->dev == consumer_dev) {
                b.mem_handle = pu->handle;
                b.byte_offset = pu->offset + ps->arena_offset + view_byte_offset;
                b.byte_size = pu->offset + se->bytes;
                b.is_host_ptr = false;
                return b;
            }
        }
        return b;
    }

    case VELRI_ARENA_WEIGHT: {
        const velri_slab_entry *wse = &plan->weight_slabs[ps->device_id].entries[ps->slab_idx];
        b.mem_handle = wse->handle;
        b.byte_offset = ps->arena_offset + view_byte_offset;
        b.byte_size = wse->bytes;
        b.is_host_ptr = false;
        return b;
    }

    case VELRI_ARENA_NONE:
    default:
        break;
    }

    if (ps->kind == VELRI_STORAGE_WEIGHT) {
        const velri_plan *wplan = plan->weight_owner ? plan->weight_owner : plan;
        uint32_t widx =
            plan->weight_owner ? plan->weight_peer_sid[plan_storage_idx] : plan_storage_idx;
        const velri_plan_weight_binding *wb = &wplan->weight_bindings[widx];
        if (!wb->is_bound) {
            return b;
        }
        if (consumer_dev != ps->device_id && consumer_dev < VELRI_MAX_DEVICES &&
            wb->uva_handles[consumer_dev] != nullptr) {
            size_t uoff = wb->uva_offsets[consumer_dev];
            b.mem_handle = wb->uva_handles[consumer_dev];
            b.byte_offset = uoff + view_byte_offset;
            b.byte_size = uoff + ps->byte_size;
            b.is_host_ptr = false;
            return b;
        }
        b.mem_handle = wb->packed_mem ? wb->packed_mem : (void *)wb->host_ptr;
        b.byte_offset = view_byte_offset;
        b.byte_size = wb->bound_bytes;
        b.is_host_ptr = true;
        return b;
    }

    const velri_slot_storage_binding *sb = &slot->user_bindings[plan_storage_idx];
    b.mem_handle = sb->host_ptr;
    b.byte_offset = view_byte_offset;
    b.byte_size = sb->bound_bytes;
    b.is_host_ptr = true;
    return b;
}

velri_buffer_binding velri_slot_resolve_storage_binding(const velri_slot *slot,
                                                        uint32_t plan_storage_idx,
                                                        size_t view_byte_offset) {
    return velri_slot_resolve_storage_binding_for_dev(
        slot, plan_storage_idx, view_byte_offset, slot->plan->storages[plan_storage_idx].device_id);
}

velri_status velri_slot_copy_host_to_storage_range(const velri_slot *slot, uint32_t storage_id,
                                                   size_t byte_offset, const void *src_host,
                                                   size_t byte_size) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    if (byte_size == 0U) {
        return VELRI_OK;
    }
    velri_buffer_binding dst = velri_slot_resolve_storage_binding(slot, storage_id, byte_offset);
    if (de->caps.is_host_memory) {
        memcpy(velri_binding_ptr(&dst), src_host, byte_size);
        return VELRI_OK;
    }
    return de->vt->copy_from_ram(de->dev, &dst, src_host, byte_size);
}

velri_status velri_slot_copy_storage_to_host_range(const velri_slot *slot, uint32_t storage_id,
                                                   size_t byte_offset, void *dst_host,
                                                   size_t byte_size) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    if (byte_size == 0U) {
        return VELRI_OK;
    }
    velri_buffer_binding src = velri_slot_resolve_storage_binding(slot, storage_id, byte_offset);
    if (de->caps.is_host_memory) {
        memcpy(dst_host, velri_binding_cptr(&src), byte_size);
        return VELRI_OK;
    }
    return de->vt->copy_to_ram(de->dev, dst_host, &src, byte_size);
}

velri_status velri_slot_copy_host_to_storage(const velri_slot *slot, uint32_t storage_id,
                                             const void *src_host) {
    return velri_slot_copy_host_to_storage_range(slot, storage_id, 0U, src_host,
                                                 slot->plan->storages[storage_id].byte_size);
}

velri_status velri_slot_copy_storage_to_host(const velri_slot *slot, uint32_t storage_id,
                                             void *dst_host) {
    return velri_slot_copy_storage_to_host_range(slot, storage_id, 0U, dst_host,
                                                 slot->plan->storages[storage_id].byte_size);
}

/* Exact O(1) dynamic step-parameter validation using bounds precomputed at plan prepare. */
static velri_status validate_dynamic_params(const velri_plan *plan,
                                            const velri_step_params *params) {
    velri_status st = velri_validate_step_params_header(params);
    if (st != VELRI_OK || !params) {
        return st;
    }
    const velri_plan_dyn_bounds *b = &plan->dyn_bounds;

    if (params->has_seq_len) {
        if (b->has_dyn_seq && params->seq_len_override > b->min_dyn_seq_rows) {
            return VELRI_ERR_INVALID;
        }
        if (b->has_slice_read_dyn && params->seq_len_override <= b->max_slice_read_row_offset) {
            return VELRI_ERR_INVALID;
        }
    }

    if (velri_step_is_paged_batch(params)) {
        if (b->has_kv_dyn || b->has_kv_static) {
            size_t max_phys = 0U;
            st = velri_step_paged_max_phys_kv_end(params, &max_phys);
            if (st != VELRI_OK) {
                return st;
            }
            if (b->has_kv_dyn && max_phys > b->min_kv_dyn_limit) {
                return VELRI_ERR_INVALID;
            }
            if (b->has_kv_static && max_phys > b->min_kv_static_slack) {
                return VELRI_ERR_INVALID;
            }
        }
        if (b->pos_tbl.has_dyn || b->pos_tbl.has_static) {
            size_t max_pos = 0U;
            st = velri_step_paged_max_pos_end(params, &max_pos);
            if (st != VELRI_OK) {
                return st;
            }
            if (b->pos_tbl.has_dyn && max_pos > b->pos_tbl.min_dyn_limit) {
                return VELRI_ERR_INVALID;
            }
            if (b->pos_tbl.has_static && max_pos > b->pos_tbl.min_static_limit) {
                return VELRI_ERR_INVALID;
            }
        }
        return VELRI_OK;
    }

    if (b->has_kv_dyn || b->has_kv_static) {
        uint32_t kv_pos = 0U;
        st = velri_op_resolve_kv_pos(params, &kv_pos);
        if (st != VELRI_OK) {
            return st;
        }
        if (b->has_kv_dyn) {
            if (params->has_seq_len) {
                size_t kv_end = 0U;
                if (velri_add_overflow_size((size_t)kv_pos, params->seq_len_override, &kv_end)) {
                    return VELRI_ERR_OVERFLOW;
                }
                if (kv_end > b->min_kv_dyn_limit) {
                    return VELRI_ERR_INVALID;
                }
            } else if ((size_t)kv_pos > b->min_kv_dyn_static_slack) {
                return VELRI_ERR_INVALID;
            }
        }
        if (b->has_kv_static && (size_t)kv_pos > b->min_kv_static_slack) {
            return VELRI_ERR_INVALID;
        }
    }

    const velri_pos_tbl_bounds *pt = &b->pos_tbl;
    if (pt->has_dyn) {
        if (params->has_pos_offset && params->has_seq_len) {
            size_t end_pos = 0U;
            if (velri_add_overflow_size(params->pos_offset_override, params->seq_len_override,
                                        &end_pos)) {
                return VELRI_ERR_OVERFLOW;
            }
            if (end_pos > pt->min_dyn_limit) {
                return VELRI_ERR_INVALID;
            }
        } else if (params->has_pos_offset) {
            if (params->pos_offset_override > pt->min_dyn_pos_static_rows_slack) {
                return VELRI_ERR_INVALID;
            }
        } else if (params->has_seq_len) {
            if (params->seq_len_override > pt->min_dyn_static_pos_slack) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    if (pt->has_static && params->has_pos_offset &&
        params->pos_offset_override > pt->min_static_pos_slack) {
        return VELRI_ERR_INVALID;
    }

    return VELRI_OK;
}

static bool populate_batch_items(velri_slot *slot, uint32_t first_step, uint32_t count,
                                 const velri_step_params *params) {
    const velri_plan *plan = slot->plan;
    for (uint32_t k = 0U; k < count; ++k) {
        const velri_launch_step *step = &plan->steps[first_step + k];
        const velri_device_id dev_id = step->u.op.device_id;
        const bool is_reg = step->u.op.is_region;
        const velri_resolved_op *op = is_reg ? nullptr : &step->u.op.resolved;
        const velri_resolved_region *reg = is_reg ? &step->u.op.region : nullptr;
        const uint32_t n_in = is_reg ? reg->num_inputs : op->num_inputs;
        const uint32_t n_out = is_reg ? reg->num_outputs : op->num_outputs;
        const bool *in_present = is_reg ? reg->input_present : op->input_present;
        const velri_tensor_view *in_views = is_reg ? reg->inputs : op->inputs;
        const velri_tensor_view *out_views = is_reg ? reg->outputs : op->outputs;
        memset(slot->batch_in[k], 0, sizeof(slot->batch_in[k]));
        memset(slot->batch_out[k], 0, sizeof(slot->batch_out[k]));
        for (uint32_t i = 0U; i < n_in; ++i) {
            if (in_present[i]) {
                slot->batch_in[k][i] = velri_slot_resolve_storage_binding_for_dev(
                    slot, step->u.op.in_storage_idx[i], in_views[i].byte_offset, dev_id);
                if (!slot->batch_in[k][i].mem_handle) {
                    return false;
                }
            }
        }
        for (uint32_t o = 0U; o < n_out; ++o) {
            slot->batch_out[k][o] = velri_slot_resolve_storage_binding_for_dev(
                slot, step->u.op.out_storage_idx[o], out_views[o].byte_offset, dev_id);
            if (!slot->batch_out[k][o].mem_handle) {
                return false;
            }
        }
        slot->batch_items[k] = (velri_submit_item){
            .op = op,
            .region = reg,
            .prepared = step->u.op.prepared,
            .inputs = slot->batch_in[k],
            .num_inputs = n_in,
            .outputs = slot->batch_out[k],
            .num_outputs = n_out,
            .params = params,
            .no_barrier_before = (k > 0U) ? step->u.op.no_barrier_before : true,
            .uses_packed_weight = step->u.op.uses_packed_weight,
            .packed_inputs_mask = step->u.op.packed_inputs_mask,
            .dead_outputs_mask = step->u.op.dead_outputs_mask,
        };
    }
    return true;
}

void velri_slot_capture_decode_graphs(velri_slot *slot) {
    const velri_plan *plan = slot->plan;
    if (plan->num_capture_batches == 0U) {
        return;
    }

    const velri_step_params cap_params = {
        .pos_offset_override = 0U,
        .has_pos_offset = true,
        .seq_len_override = 1U,
        .has_seq_len = true,
        .kv_len_override = 0U,
        .has_kv_len = true,
    };
    if (validate_dynamic_params(plan, &cap_params) != VELRI_OK) {
        return;
    }

    slot->captured = calloc(plan->num_capture_batches, sizeof(*slot->captured));
    if (!slot->captured) {
        return;
    }

    for (uint32_t s = 0U; s < plan->num_steps;) {
        const velri_launch_step *step = &plan->steps[s];
        if (step->kind == VELRI_STEP_RAM_TRANSFER) {
            s++;
            continue;
        }
        const velri_launch_batch *batch = &step->u.op.batch;
        velri_device_id dev_id = step->u.op.device_id;
        velri_device_entry *de = &plan->ctx->devices[dev_id];
        if (de->vt->capture_graph && populate_batch_items(slot, s, batch->count, &cap_params)) {
            velri_slot_captured_batch cb = {.device_id = dev_id};
            velri_status st;
            if ((plan->readback.bytes > 0U || plan->readback_argmax_count > 0U) &&
                s + batch->count == plan->num_steps) {
                const velri_capture_readback rb = {
                    .io_arena = slot->arenas[VELRI_SLOT_ARENA_OUTPUT][dev_id],
                    .range = plan->readback,
                    .argmax_count = plan->readback_argmax_count,
                };
                st = de->vt->capture_graph(de->dev, slot->batch_items, batch->count, &rb,
                                           &cb.readback, &cb.graph);
            } else {
                st = de->vt->capture_graph(de->dev, slot->batch_items, batch->count, nullptr,
                                           nullptr, &cb.graph);
            }
            if (st == VELRI_OK) {
                slot->captured[batch->capture_index] = cb;
            }
        }
        s += batch->count;
    }
}

/* Copy `[offset .. offset + bytes)` between two resolved device bindings using bounded chunked
 * RAM staging (<= 16 MiB) for device-to-device transfers and optional async DMA for uploads. */
static velri_status copy_binding_range(velri_slot *slot, velri_device_entry *src_de,
                                       const velri_buffer_binding *src_base,
                                       velri_device_entry *dst_de,
                                       const velri_buffer_binding *dst_base, size_t offset,
                                       size_t bytes, bool async_upload) {
    if (bytes == 0U) {
        return VELRI_OK;
    }
    velri_buffer_binding src_b = *src_base;
    velri_buffer_binding dst_b = *dst_base;
    src_b.byte_offset += offset;
    dst_b.byte_offset += offset;

    slot->last_run_transfer_bytes += (uint64_t)bytes;

    if (src_b.is_host_ptr && dst_b.is_host_ptr) {
        memcpy(velri_binding_ptr(&dst_b), velri_binding_cptr(&src_b), bytes);
        return VELRI_OK;
    }
    if (src_b.is_host_ptr) {
        if (async_upload && dst_de->vt->copy_from_ram_async) {
            return dst_de->vt->copy_from_ram_async(dst_de->dev, &dst_b, velri_binding_cptr(&src_b),
                                                   bytes);
        }
        return dst_de->vt->copy_from_ram(dst_de->dev, &dst_b, velri_binding_cptr(&src_b), bytes);
    }
    if (dst_b.is_host_ptr) {
        return src_de->vt->copy_to_ram(src_de->dev, velri_binding_ptr(&dst_b), &src_b, bytes);
    }

    size_t cap = slot->ram_staging_cap;
    if (!slot->ram_staging || cap == 0U) {
        return VELRI_ERR_INVALID;
    }
    size_t done = 0U;
    while (done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > cap) {
            chunk = cap;
        }
        velri_buffer_binding s_chunk = src_b;
        velri_buffer_binding d_chunk = dst_b;
        s_chunk.byte_offset += done;
        d_chunk.byte_offset += done;
        velri_status st = src_de->vt->copy_to_ram(src_de->dev, slot->ram_staging, &s_chunk, chunk);
        if (st != VELRI_OK) {
            return st;
        }
        st = dst_de->vt->copy_from_ram(dst_de->dev, &d_chunk, slot->ram_staging, chunk);
        if (st != VELRI_OK) {
            return st;
        }
        done += chunk;
    }
    return VELRI_OK;
}

static velri_status copy_ring_token_span(velri_slot *slot, velri_device_entry *src_de,
                                         const velri_buffer_binding *src_b,
                                         velri_device_entry *dst_de,
                                         const velri_buffer_binding *dst_b, size_t start_tok,
                                         size_t count_tok, size_t cap_tok, size_t tok_bytes,
                                         bool ring_wrap) {
    if (count_tok == 0U || cap_tok == 0U || tok_bytes == 0U) {
        return VELRI_OK;
    }
    if (count_tok > cap_tok) {
        count_tok = cap_tok;
    }
    if (!ring_wrap) {
        if (start_tok >= cap_tok) {
            return VELRI_OK;
        }
        if (count_tok > cap_tok - start_tok) {
            count_tok = cap_tok - start_tok;
        }
        return copy_binding_range(slot, src_de, src_b, dst_de, dst_b, start_tok * tok_bytes,
                                  count_tok * tok_bytes, false);
    }
    size_t s0 = start_tok % cap_tok;
    size_t n0 = cap_tok - s0;
    if (n0 > count_tok) {
        n0 = count_tok;
    }
    velri_status st = copy_binding_range(slot, src_de, src_b, dst_de, dst_b, s0 * tok_bytes,
                                         n0 * tok_bytes, false);
    if (st != VELRI_OK) {
        return st;
    }
    size_t n1 = count_tok - n0;
    if (n1 > 0U) {
        st = copy_binding_range(slot, src_de, src_b, dst_de, dst_b, 0U, n1 * tok_bytes, false);
    }
    return st;
}

static velri_status run_ram_transfer(velri_slot *slot, const velri_launch_step *step,
                                     const velri_step_params *eff_params) {
    const velri_plan *plan = slot->plan;
    velri_device_entry *src_de = &plan->ctx->devices[step->u.transfer.src_device_id];
    velri_device_entry *dst_de = &plan->ctx->devices[step->u.transfer.dst_device_id];

    velri_buffer_binding src_b = velri_slot_resolve_storage_binding_for_dev(
        slot, step->u.transfer.src_plan_storage_idx, 0U, step->u.transfer.src_device_id);
    velri_buffer_binding dst_b = velri_slot_resolve_storage_binding_for_dev(
        slot, step->u.transfer.dst_plan_storage_idx, 0U, step->u.transfer.dst_device_id);
    size_t full_bytes = step->u.transfer.byte_size;

    switch (step->u.transfer.slice_kind) {
    case VELRI_XFER_DYNAMIC_ROWS: {
        size_t rows = (step->u.transfer.is_dynamic_seq && eff_params && eff_params->has_seq_len)
                          ? eff_params->seq_len_override
                          : step->u.transfer.max_rows;
        size_t bytes = rows * step->u.transfer.row_bytes;
        if (bytes > full_bytes) {
            bytes = full_bytes;
        }
        return copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b, 0U, bytes, false);
    }

    case VELRI_XFER_KV_ACTIVE_READ: {
        if (velri_step_is_paged_batch(eff_params)) {
            const size_t bsz = (size_t)eff_params->kv_block_size;
            const size_t row_bytes = step->u.transfer.row_bytes;
            for (uint32_t s = 0U; s < eff_params->num_seqs; ++s) {
                const velri_batch_seq_desc *sd = &eff_params->seqs[s];
                if (sd->kv_len == 0U) continue;
                uint32_t active_blks = (sd->kv_len + eff_params->kv_block_size - 1U) /
                                       eff_params->kv_block_size;
                if (active_blks > sd->num_blocks) active_blks = sd->num_blocks;
                for (uint32_t j = 0U; j < active_blks; ++j) {
                    uint32_t blk_id = eff_params->block_table[sd->block_table_off + j];
                    size_t blk_start_row = (size_t)blk_id * bsz;
                    size_t rows_in_blk = bsz;
                    if ((size_t)(j + 1U) * bsz > (size_t)sd->kv_len) {
                        rows_in_blk = (size_t)sd->kv_len - (size_t)j * bsz;
                    }
                    velri_status cst = copy_binding_range(
                        slot, src_de, &src_b, dst_de, &dst_b, blk_start_row * row_bytes,
                        rows_in_blk * row_bytes, false);
                    if (cst != VELRI_OK) return cst;
                }
            }
            return VELRI_OK;
        }
        uint32_t kv_pos = 0U;
        (void)velri_op_resolve_kv_pos(eff_params, &kv_pos);
        if (kv_pos == 0U) {
            return VELRI_OK; /* Fresh sequence: 0 historical tokens to transfer! */
        }
        size_t sw = (size_t)step->u.transfer.sliding_window;
        size_t hist_start = (sw > 0U && (size_t)kv_pos + 1U > sw) ? ((size_t)kv_pos + 1U - sw) : 0U;
        if (hist_start >= (size_t)kv_pos) {
            return VELRI_OK;
        }
        size_t count = (size_t)kv_pos - hist_start;
        return copy_ring_token_span(slot, src_de, &src_b, dst_de, &dst_b, hist_start, count,
                                    step->u.transfer.max_rows, step->u.transfer.row_bytes,
                                    step->u.transfer.ring_kv);
    }

    case VELRI_XFER_KV_APPEND_WRITE: {
        if (velri_step_is_paged_batch(eff_params)) {
            const size_t bsz = (size_t)eff_params->kv_block_size;
            const uint32_t shift = velri_u32_log2_pow2(eff_params->kv_block_size);
            const uint32_t mask = eff_params->kv_block_size - 1U;
            const size_t row_bytes = step->u.transfer.row_bytes;
            for (uint32_t s = 0U; s < eff_params->num_seqs; ++s) {
                const velri_batch_seq_desc *sd = &eff_params->seqs[s];
                uint32_t pos = sd->kv_len;
                uint32_t rem = sd->seq_len;
                while (rem > 0U) {
                    uint32_t blk_idx = pos >> shift;
                    uint32_t off = pos & mask;
                    uint32_t take = eff_params->kv_block_size - off;
                    if (take > rem) take = rem;
                    uint32_t blk_id = eff_params->block_table[sd->block_table_off + blk_idx];
                    size_t phys_row = (size_t)blk_id * bsz + (size_t)off;
                    velri_status cst = copy_binding_range(
                        slot, src_de, &src_b, dst_de, &dst_b, phys_row * row_bytes,
                        (size_t)take * row_bytes, false);
                    if (cst != VELRI_OK) return cst;
                    pos += take;
                    rem -= take;
                }
            }
            return VELRI_OK;
        }
        uint32_t kv_pos = 0U;
        (void)velri_op_resolve_kv_pos(eff_params, &kv_pos);
        size_t active_t =
            (step->u.transfer.is_dynamic_seq && eff_params && eff_params->has_seq_len)
                ? eff_params->seq_len_override
                : (size_t)step->u.transfer.kv_static_rows;
        return copy_ring_token_span(slot, src_de, &src_b, dst_de, &dst_b, (size_t)kv_pos, active_t,
                                    step->u.transfer.max_rows, step->u.transfer.row_bytes,
                                    step->u.transfer.ring_kv);
    }

    case VELRI_XFER_POS_SLICE_GATHER: {
        if (velri_step_is_paged_batch(eff_params)) {
            const size_t row_bytes = step->u.transfer.row_bytes;
            for (uint32_t s = 0U; s < eff_params->num_seqs; ++s) {
                const velri_batch_seq_desc *sd = &eff_params->seqs[s];
                size_t p0 = (size_t)sd->pos_offset;
                size_t cnt = (size_t)sd->seq_len;
                if (p0 < step->u.transfer.max_rows) {
                    if (cnt > step->u.transfer.max_rows - p0) {
                        cnt = step->u.transfer.max_rows - p0;
                    }
                    velri_status cst = copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b,
                                                          p0 * row_bytes, cnt * row_bytes, false);
                    if (cst != VELRI_OK) return cst;
                }
            }
            return VELRI_OK;
        }
        size_t pos = (eff_params && eff_params->has_pos_offset)
                         ? eff_params->pos_offset_override
                         : step->u.transfer.static_pos_offset;
        size_t active_t =
            (step->u.transfer.is_dynamic_seq && eff_params && eff_params->has_seq_len)
                ? eff_params->seq_len_override
                : (size_t)step->u.transfer.kv_static_rows;
        if (pos < step->u.transfer.max_rows) {
            if (active_t > step->u.transfer.max_rows - pos) {
                active_t = step->u.transfer.max_rows - pos;
            }
            return copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b,
                                      pos * step->u.transfer.row_bytes,
                                      active_t * step->u.transfer.row_bytes, false);
        }
        return VELRI_OK;
    }

    case VELRI_XFER_INDEXED_GATHER: {
        uint32_t ids_sid = step->u.transfer.indices_storage_idx;
        const int32_t *ids_host = nullptr;
        if (ids_sid < plan->num_user_storages) {
            const velri_plan_storage *ips = &plan->storages[ids_sid];
            if (slot->user_bindings && slot->user_bindings[ids_sid].is_bound &&
                slot->user_bindings[ids_sid].host_ptr) {
                ids_host = (const int32_t *)((const uint8_t *)slot->user_bindings[ids_sid].host_ptr +
                                             step->u.transfer.indices_byte_offset);
            } else if (plan->ctx->devices[ips->device_id].caps.is_host_memory) {
                velri_buffer_binding ib = velri_slot_resolve_storage_binding(
                    slot, ids_sid, step->u.transfer.indices_byte_offset);
                if (ib.is_host_ptr && ib.mem_handle) {
                    ids_host = (const int32_t *)velri_binding_cptr(&ib);
                }
            }
        }
        if (ids_host) {
            size_t active_t =
                (step->u.transfer.is_dynamic_seq && eff_params && eff_params->has_seq_len)
                    ? eff_params->seq_len_override
                    : (size_t)step->u.transfer.kv_static_rows;
            size_t row_bytes = step->u.transfer.row_bytes;
            size_t vocab = step->u.transfer.max_rows;
            for (size_t r = 0U; r < active_t; ++r) {
                int32_t idx = ids_host[r];
                if (idx < 0 || (size_t)idx >= vocab) {
                    continue;
                }
                bool dup = false;
                for (size_t prev = 0U; prev < r; ++prev) {
                    if (ids_host[prev] == idx) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
                velri_status st = copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b,
                                                     (size_t)idx * row_bytes, row_bytes, false);
                if (st != VELRI_OK) {
                    return st;
                }
            }
            return VELRI_OK;
        }
        /* Fallback when indices reside exclusively on a remote device. */
        return copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b, 0U, full_bytes, false);
    }

    case VELRI_XFER_FULL:
    default:
        if (step->u.transfer.async_prefetch && full_bytes > 0U && src_de->caps.is_host_memory &&
            !dst_de->caps.is_host_memory && dst_de->vt->copy_uva_to_device_async != nullptr) {
            velri_buffer_binding src_uva = velri_slot_resolve_storage_binding_for_dev(
                slot, step->u.transfer.src_plan_storage_idx, 0U, step->u.transfer.dst_device_id);
            if (!src_uva.is_host_ptr && src_uva.mem_handle != nullptr) {
                slot->last_run_transfer_bytes += (uint64_t)full_bytes;
                return dst_de->vt->copy_uva_to_device_async(dst_de->dev, &dst_b, &src_uva,
                                                            full_bytes);
            }
        }
        return copy_binding_range(slot, src_de, &src_b, dst_de, &dst_b, 0U, full_bytes,
                                  step->u.transfer.async_prefetch);
    }
}

static velri_status finish_device_submission(velri_slot *slot, velri_device_entry *de,
                                             velri_status submit_st,
                                             velri_completion *comp, bool *out_accepted) {
    if (de->vt->wait) {
        if (!comp) {
            return submit_st;
        }
        *out_accepted = true;
        const uint64_t start = velri_os_monotonic_ns();
        velri_status wait_st = de->vt->wait(de->dev, comp);
        slot->last_run_wait_ns += velri_os_monotonic_ns() - start;
        de->vt->destroy_completion(de->dev, comp);
        return (submit_st != VELRI_OK) ? submit_st : wait_st;
    }
    if (submit_st == VELRI_OK || submit_st == VELRI_ERR_EXEC) {
        *out_accepted = true;
    }
    return submit_st;
}

typedef struct {
    velri_device_entry *de;
    velri_completion *comp;
    velri_status submit_st;
    const velri_slot_captured_batch *replayed_cb;
    bool used_replay;
} pending_batch_submit;

static velri_status submit_compute_batch(velri_slot *slot, uint32_t first_step, uint32_t count,
                                         const velri_step_params *params,
                                         pending_batch_submit *out) {
    memset(out, 0, sizeof(*out));
    const velri_plan *plan = slot->plan;
    const velri_launch_batch *batch = &plan->steps[first_step].u.op.batch;
    velri_device_id dev_id = plan->steps[first_step].u.op.device_id;
    velri_device_entry *de = &plan->ctx->devices[dev_id];
    out->de = de;

    /* Fast path: replay pre-recorded T=1 decode launch graph if captured and full batch runs. */
    if (!velri_step_is_paged_batch(params) && count == batch->count && de->vt->replay_graph &&
        slot->captured) {
        const velri_slot_captured_batch *cb = &slot->captured[batch->capture_index];
        bool is_t1 =
            (params && params->has_seq_len) ? (params->seq_len_override == 1U) : batch->static_t1;
        if (cb->graph && is_t1) {
            velri_completion *comp = nullptr;
            velri_status r_st = de->vt->replay_graph(de->dev, cb->graph, params, &comp);
            if (r_st != VELRI_ERR_UNSUPPORTED || comp != nullptr) {
                out->comp = comp;
                out->submit_st = r_st;
                out->replayed_cb = cb;
                out->used_replay = true;
                return VELRI_OK;
            }
        }
    }

    if (count > slot->batch_cap || !populate_batch_items(slot, first_step, count, params)) {
        return VELRI_ERR_INVALID;
    }

    velri_completion *comp = nullptr;
    velri_status submit_st = (count > 1U && de->vt->submit_batch)
                                 ? de->vt->submit_batch(de->dev, slot->batch_items, count, &comp)
                                 : de->vt->submit(de->dev, &slot->batch_items[0], &comp);
    out->comp = comp;
    out->submit_st = submit_st;
    return VELRI_OK;
}

/* O(1) binding check using incrementally maintained unbound counts. */
static inline velri_status slot_check_bindings(const velri_slot *slot) {
    const velri_plan *plan = slot->plan;
    const velri_plan *wplan = plan->weight_owner ? plan->weight_owner : plan;
    return (wplan->unbound_weight_count == 0U && slot->unbound_io_count == 0U) ? VELRI_OK
                                                                              : VELRI_ERR_INVALID;
}

static size_t effective_io_copy_bytes(const velri_plan_storage *ps,
                                      const velri_step_params *eff_params) {
    size_t bytes = ps->byte_size;
    if (eff_params && eff_params->has_seq_len && ps->dyn_row_bytes > 0U) {
        size_t active_bytes = 0U;
        if (!velri_mul_overflow_size(eff_params->seq_len_override, ps->dyn_row_bytes,
                                     &active_bytes) &&
            active_bytes < bytes) {
            bytes = active_bytes;
        }
    }
    return bytes;
}

static velri_status start_streams(velri_slot *slot, const velri_step_params *params,
                                  velri_sys_row_reader **pending) {
    size_t urgent = 0;
    for (uint32_t i = 0; i < slot->num_streams; ++i) {
        velri_sys_row_request *q = &slot->reads[i];
        uint32_t sid = slot->streams[i].sid;
        const velri_plan_storage *ps = &slot->plan->storages[sid];
        q->dst = slot->user_bindings[sid].host_ptr;
        size_t rows = ps->byte_size / q->stride;
        if (params->has_seq_len) {
            if (params->seq_len_override > rows / slot->streams[i].rows_per_item)
                return VELRI_ERR_INVALID;
            rows = params->seq_len_override * slot->streams[i].rows_per_item;
        }
        q->count = rows;
        if (!ps->deferred_input) {
            if (urgent > SIZE_MAX - rows) return VELRI_ERR_OVERFLOW;
            urgent += rows;
        }
    }
    velri_sys_io_status io = velri_rows_begin(slot->reads, slot->num_streams, urgent, pending);
    if (io == VELRI_SYS_IO_ERR_INVALID) return VELRI_ERR_INVALID;
    return io == VELRI_SYS_IO_OK ? VELRI_OK : VELRI_ERR_IO;
}

static velri_status slot_upload_inputs(velri_slot *slot, const velri_step_params *eff_params,
                                       velri_cancel_token *cancel, bool *out_state_mutated,
                                       bool late) {
    const velri_plan *plan = slot->plan;
    velri_state_group *sg = slot->state_group;

    for (uint32_t k = 0U; k < plan->num_input_sids; ++k) {
        uint32_t sid = plan->input_sids[k];
        const velri_plan_storage *ps = &plan->storages[sid];
        if (ps->deferred_input != late || plan->ctx->devices[ps->device_id].caps.is_host_memory) {
            continue;
        }
        if (velri_cancel_is_requested(cancel)) {
            return VELRI_ERR_CANCELLED;
        }
        size_t copy_bytes = effective_io_copy_bytes(ps, eff_params);
        velri_status st = velri_slot_copy_host_to_storage_range(
            slot, sid, 0U, slot->user_bindings[sid].host_ptr, copy_bytes);
        if (st != VELRI_OK) {
            return st;
        }
    }

    if (sg && !late) {
        for (uint32_t k = 0U; k < plan->num_state_sids; ++k) {
            uint32_t sid = plan->state_sids[k];
            if (!slot->user_bindings[sid].is_bound) {
                continue;
            }
            uint32_t ord = slot->state_ordinal ? slot->state_ordinal[sid] : UINT32_MAX;
            if (ord >= sg->num_state_storages || sg->state_initialized[ord]) {
                continue;
            }
            if (velri_cancel_is_requested(cancel)) {
                return VELRI_ERR_CANCELLED;
            }
            *out_state_mutated = true;
            sg->state_clean = false;
            velri_status st =
                velri_slot_copy_host_to_storage(slot, sid, slot->user_bindings[sid].host_ptr);
            if (st != VELRI_OK) {
                return st;
            }
            sg->state_initialized[ord] = true;
        }
    }
    return VELRI_OK;
}

static velri_status slot_download_outputs(const velri_slot *slot,
                                          const velri_step_params *eff_params,
                                          const velri_slot_captured_batch *outputs) {
    const velri_plan *plan = slot->plan;
    for (uint32_t k = 0U; k < plan->num_output_sids; ++k) {
        uint32_t sid = plan->output_sids[k];
        const velri_plan_storage *ps = &plan->storages[sid];
        if (plan->ctx->devices[ps->device_id].caps.is_host_memory) {
            continue;
        }
        size_t copy_bytes = effective_io_copy_bytes(ps, eff_params);
        if (outputs && outputs->readback && outputs->device_id == ps->device_id &&
            ps->arena_kind == VELRI_ARENA_IO) {
            if (copy_bytes > 0U) {
                size_t offset = ps->arena_offset - plan->readback.offset;
                const uint8_t *src = (const uint8_t *)outputs->readback + offset;
                if (eff_params->output_borrow_out && plan->num_output_sids == 1U) {
                    *eff_params->output_borrow_out = src;
                } else {
                    memcpy(slot->user_bindings[sid].host_ptr, src, copy_bytes);
                }
            }
            continue;
        }
        velri_status st = velri_slot_copy_storage_to_host_range(
            slot, sid, 0U, slot->user_bindings[sid].host_ptr, copy_bytes);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return VELRI_OK;
}

enum { VELRI_MAX_INFLIGHT_BATCHES = 4U };

static velri_status drain_inflight_one(velri_slot *slot, pending_batch_submit *ring,
                                       uint32_t *head, uint32_t *count,
                                       const velri_step_params *eff_params,
                                       bool *any_work_accepted, bool *mark_needs_reset,
                                       const velri_slot_captured_batch **outputs) {
    pending_batch_submit p = ring[*head];
    *head = (*head + 1U) % VELRI_MAX_INFLIGHT_BATCHES;
    (*count)--;
    bool accepted = false;
    velri_status st = finish_device_submission(slot, p.de, p.submit_st, p.comp, &accepted);
    if (accepted) {
        *any_work_accepted = true;
        *mark_needs_reset = true;
    }
    if (st == VELRI_OK) {
        if (p.used_replay) {
            slot->last_run_graph_replays++;
            *outputs = (eff_params->output_argmax_out != nullptr) ? nullptr : p.replayed_cb;
        } else {
            *outputs = nullptr;
        }
    }
    return st;
}

static velri_status drain_inflight_all(velri_slot *slot, pending_batch_submit *ring,
                                       uint32_t *head, uint32_t *count,
                                       const velri_step_params *eff_params,
                                       bool *any_work_accepted, bool *mark_needs_reset,
                                       const velri_slot_captured_batch **outputs) {
    velri_status first_err = VELRI_OK;
    while (*count > 0U) {
        velri_status dst = drain_inflight_one(slot, ring, head, count, eff_params,
                                              any_work_accepted, mark_needs_reset, outputs);
        if (first_err == VELRI_OK && dst != VELRI_OK) {
            first_err = dst;
        }
    }
    return first_err;
}

velri_status velri_slot_run(velri_slot *slot, const velri_step_params *params,
                            velri_cancel_token *cancel) {
    if (!slot) {
        return VELRI_ERR_INVALID;
    }
    if (velri_slot_needs_reset(slot)) {
        return VELRI_ERR_BUSY;
    }

    const velri_plan *plan = slot->plan;
    uint64_t dev_allocs_before = velri_context_sum_backend_allocs(plan->ctx);
    slot->last_run_allocs = 0U;
    slot->last_run_graph_replays = 0U;
    slot->last_run_transfer_bytes = 0U;
    slot->last_run_wait_ns = 0U;

    velri_sys_row_reader *pending = nullptr;
    bool any_work_accepted = false;
    bool state_mutated = false;
    bool mark_needs_reset = false;
    pending_batch_submit inflight[VELRI_MAX_INFLIGHT_BATCHES];
    uint32_t inflight_head = 0U;
    uint32_t inflight_count = 0U;
    const velri_slot_captured_batch *outputs = nullptr;
    velri_step_params default_params = {0};
    const velri_step_params *eff_params = params ? params : &default_params;

    if (slot->num_streams) velri_stream_enter();
    velri_status st = slot_check_bindings(slot);
    if (st != VELRI_OK) {
        goto finish;
    }

    if (eff_params->output_argmax_out) {
        *eff_params->output_argmax_out = -1;
    }
    if (eff_params->output_borrow_out) {
        *eff_params->output_borrow_out = nullptr;
    }
    st = validate_dynamic_params(plan, eff_params);
    if (st != VELRI_OK) {
        goto finish;
    }

    if (velri_cancel_is_requested(cancel)) {
        st = VELRI_ERR_CANCELLED;
        goto finish;
    }

    if (slot->num_streams) {
        st = start_streams(slot, eff_params, &pending);
        if (st != VELRI_OK) goto finish;
    }
    st = slot_upload_inputs(slot, eff_params, cancel, &state_mutated, false);
    if (st != VELRI_OK) {
        goto finish;
    }

    const uint32_t step_limit =
        (eff_params->skip_outputs && plan->state_end_step < plan->num_steps) ? plan->state_end_step
                                                                             : plan->num_steps;
    uint32_t s = 0U;
    while (s < step_limit) {
        if (velri_cancel_is_requested(cancel)) {
            st = VELRI_ERR_CANCELLED;
            goto finish;
        }

        const velri_launch_step *step = &plan->steps[s];
        if (step->kind == VELRI_STEP_RAM_TRANSFER) {
            if (!step->u.transfer.overlap_prev_batch && inflight_count > 0U) {
                st = drain_inflight_all(slot, inflight, &inflight_head, &inflight_count, eff_params,
                                        &any_work_accepted, &mark_needs_reset, &outputs);
                if (st != VELRI_OK) {
                    goto finish;
                }
            }
            st = run_ram_transfer(slot, step, eff_params);
            if (st != VELRI_OK) {
                goto finish;
            }
            s++;
            continue;
        }

        if (s == plan->stream_wait_step) {
            if (pending) {
                velri_sys_io_status io = velri_rows_join(pending);
                pending = nullptr;
                if (io != VELRI_SYS_IO_OK) {
                    st = VELRI_ERR_IO;
                    goto finish;
                }
            }
            st = slot_upload_inputs(slot, eff_params, cancel, &state_mutated, true);
            if (st != VELRI_OK) goto finish;
        }
        uint32_t batch_count = step->u.op.batch.count;
        if (s + batch_count > step_limit) {
            batch_count = step_limit - s;
        }

        velri_device_entry *cur_de = &plan->ctx->devices[step->u.op.device_id];
        if (inflight_count > 0U) {
            if (inflight[inflight_head].de != cur_de) {
                st = drain_inflight_all(slot, inflight, &inflight_head, &inflight_count, eff_params,
                                        &any_work_accepted, &mark_needs_reset, &outputs);
            } else if (inflight_count >= VELRI_MAX_INFLIGHT_BATCHES) {
                st = drain_inflight_one(slot, inflight, &inflight_head, &inflight_count, eff_params,
                                        &any_work_accepted, &mark_needs_reset, &outputs);
            }
            if (st != VELRI_OK) {
                goto finish;
            }
        }

        pending_batch_submit psub;
        st = submit_compute_batch(slot, s, batch_count, eff_params, &psub);
        if (st != VELRI_OK) {
            goto finish;
        }
        uint32_t next_s = s + batch_count;

        if (psub.comp == nullptr) {
            bool accepted = false;
            st = finish_device_submission(slot, psub.de, psub.submit_st, psub.comp, &accepted);
            if (accepted) {
                any_work_accepted = true;
                mark_needs_reset = true;
            }
            if (st == VELRI_OK) {
                if (psub.used_replay) {
                    slot->last_run_graph_replays++;
                    outputs =
                        (eff_params->output_argmax_out != nullptr) ? nullptr : psub.replayed_cb;
                } else {
                    outputs = nullptr;
                }
            } else {
                goto finish;
            }
            s = next_s;
            continue;
        }

        uint32_t tail = (inflight_head + inflight_count) % VELRI_MAX_INFLIGHT_BATCHES;
        inflight[tail] = psub;
        inflight_count++;

        /* Keep batch pipelined ONLY when an overlapped async DMA transfer follows on a
         * device supporting async transfer; otherwise drain immediately to preserve strict
         * per-op error/cancellation boundaries on non-pipelined async backends. */
        const bool has_overlap_xfer =
            (psub.submit_st == VELRI_OK && cur_de->caps.supports_async_transfer &&
             next_s < step_limit && plan->steps[next_s].kind == VELRI_STEP_RAM_TRANSFER &&
             plan->steps[next_s].u.transfer.overlap_prev_batch);
        if (has_overlap_xfer) {
            while (next_s < step_limit && plan->steps[next_s].kind == VELRI_STEP_RAM_TRANSFER &&
                   plan->steps[next_s].u.transfer.overlap_prev_batch &&
                   !velri_cancel_is_requested(cancel)) {
                st = run_ram_transfer(slot, &plan->steps[next_s], eff_params);
                if (st != VELRI_OK) {
                    goto finish;
                }
                next_s++;
            }
        } else {
            st = drain_inflight_all(slot, inflight, &inflight_head, &inflight_count, eff_params,
                                    &any_work_accepted, &mark_needs_reset, &outputs);
            if (st != VELRI_OK) {
                goto finish;
            }
        }
        s = next_s;
    }

    if (inflight_count > 0U) {
        st = drain_inflight_all(slot, inflight, &inflight_head, &inflight_count, eff_params,
                                &any_work_accepted, &mark_needs_reset, &outputs);
        if (st != VELRI_OK) {
            goto finish;
        }
    }

    if (!eff_params->skip_outputs) {
        bool argmax_done =
            (eff_params->output_argmax_out != nullptr && *eff_params->output_argmax_out >= 0);
        bool single_row_argmax_ok =
            !velri_step_is_paged_batch(eff_params) ||
            (eff_params->num_seqs == 1U && eff_params->has_seq_len &&
             eff_params->seq_len_override == 1U);
        if (!argmax_done && single_row_argmax_ok &&
            eff_params->output_argmax_out != nullptr && plan->num_output_sids == 1U) {
            uint32_t out_sid = plan->output_sids[0];
            const velri_plan_storage *ops = &plan->storages[out_sid];
            velri_device_entry *ode = &plan->ctx->devices[ops->device_id];
            size_t out_bytes = effective_io_copy_bytes(ops, eff_params);
            if (!ode->caps.is_host_memory && ode->vt->argmax_f32 && ops->dtype == VELRI_DTYPE_F32 &&
                out_bytes >= sizeof(float) && (out_bytes % sizeof(float)) == 0U &&
                (out_bytes / sizeof(float)) <= (size_t)INT32_MAX) {
                velri_buffer_binding src_b = velri_slot_resolve_storage_binding(slot, out_sid, 0U);
                velri_status ast = ode->vt->argmax_f32(
                    ode->dev, &src_b, (uint32_t)(out_bytes / sizeof(float)),
                    eff_params->output_argmax_out);
                if (ast == VELRI_OK && *eff_params->output_argmax_out >= 0) {
                    argmax_done = true;
                } else if (ast != VELRI_OK && ast != VELRI_ERR_UNSUPPORTED) {
                    st = ast;
                    mark_needs_reset = true;
                    argmax_done = true;
                }
            }
        }
        if (!argmax_done) {
            st = slot_download_outputs(slot, eff_params, outputs);
            if (st != VELRI_OK) {
                mark_needs_reset = true;
            }
        }
    }

finish:
    /* Cancellation, a failed submit or a skipped tail must not leave the
     * worker pool writing to buffers after the caller regains ownership. */
    if (pending && velri_rows_join(pending) != VELRI_SYS_IO_OK && st == VELRI_OK) st = VELRI_ERR_IO;
    if (inflight_count > 0U) {
        velri_status drain_st = drain_inflight_all(slot, inflight, &inflight_head, &inflight_count,
                                                   eff_params, &any_work_accepted,
                                                   &mark_needs_reset, &outputs);
        if (st == VELRI_OK && drain_st != VELRI_OK) {
            st = drain_st;
        }
    }
    if (any_work_accepted && slot->state_group) {
        slot->state_group->state_clean = false;
        for (uint32_t i = 0U; i < slot->state_group->num_state_storages; ++i) {
            slot->state_group->state_initialized[i] = true;
        }
    }
    if (st != VELRI_OK && (mark_needs_reset || state_mutated)) {
        slot->needs_reset = true;
        if ((any_work_accepted || state_mutated) && slot->state_group) {
            slot->state_group->needs_reset = true;
            slot->state_group->state_clean = false;
        }
    }
    if (slot->num_streams) velri_stream_leave();
    slot->last_run_allocs = velri_context_sum_backend_allocs(plan->ctx) - dev_allocs_before;
    return st;
}
