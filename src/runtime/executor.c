#include "runtime_internal.h"
#include <string.h>

/*
 * Runtime Launch-Graph Executor, Binding Resolution, and Persistent Graph Capture/Replay.
 * Zero hot-path heap/device allocations during `velri_slot_run`.
 */

velri_buffer_binding velri_slot_resolve_storage_binding(const velri_slot *slot,
                                                        uint32_t plan_storage_idx,
                                                        size_t view_byte_offset) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[plan_storage_idx];
    const velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    velri_buffer_binding b;
    memset(&b, 0, sizeof(b));

    switch (ps->arena_kind) {
    case VELRI_ARENA_SCRATCH:
    case VELRI_ARENA_STATE:
    case VELRI_ARENA_IO: {
        velri_slot_arena_id aid = (ps->arena_kind == VELRI_ARENA_SCRATCH)
                                      ? VELRI_SLOT_ARENA_SCRATCH
                                      : (ps->arena_kind == VELRI_ARENA_STATE)
                                            ? VELRI_SLOT_ARENA_STATE
                                            : VELRI_SLOT_ARENA_IO;
        b.mem_handle = slot->arenas[aid][ps->device_id];
        b.byte_offset = ps->arena_offset + view_byte_offset;
        b.byte_size = plan->slot_arena_bytes[aid][ps->device_id];
        b.is_host_ptr = (ps->arena_kind == VELRI_ARENA_IO) ? false : de->caps.is_host_memory;
        return b;
    }

    case VELRI_ARENA_WEIGHT:
        b.mem_handle = plan->weight_slabs[ps->device_id][ps->slab_idx];
        b.byte_offset = ps->arena_offset + view_byte_offset;
        b.byte_size = plan->weight_slab_bytes[ps->device_id][ps->slab_idx];
        b.is_host_ptr = false;
        return b;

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

velri_status velri_slot_copy_host_to_storage(const velri_slot *slot, uint32_t storage_id,
                                             const void *src_host) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    velri_buffer_binding dst = velri_slot_resolve_storage_binding(slot, storage_id, 0U);
    if (de->caps.is_host_memory) {
        if (ps->byte_size > 0U) {
            memcpy(velri_binding_ptr(&dst), src_host, ps->byte_size);
        }
        return VELRI_OK;
    }
    return de->vt->copy_from_ram(de->dev, &dst, src_host, ps->byte_size);
}

velri_status velri_slot_copy_storage_to_host(const velri_slot *slot, uint32_t storage_id,
                                             void *dst_host) {
    const velri_plan *plan = slot->plan;
    const velri_plan_storage *ps = &plan->storages[storage_id];
    velri_device_entry *de = &plan->ctx->devices[ps->device_id];
    velri_buffer_binding src = velri_slot_resolve_storage_binding(slot, storage_id, 0U);
    if (de->caps.is_host_memory) {
        if (ps->byte_size > 0U) {
            memcpy(dst_host, velri_binding_cptr(&src), ps->byte_size);
        }
        return VELRI_OK;
    }
    return de->vt->copy_to_ram(de->dev, dst_host, &src, ps->byte_size);
}

static velri_status validate_dynamic_params(const velri_plan *plan,
                                            const velri_step_params *params) {
    velri_status st = velri_validate_step_params_header(params);
    if (st != VELRI_OK || !params) {
        return st;
    }
    for (uint32_t s = 0U; s < plan->num_steps; ++s) {
        const velri_launch_step *step = &plan->steps[s];
        if (step->kind != VELRI_STEP_OP) {
            continue;
        }
        st = step->u.op.is_region
                 ? velri_region_validate_step_params(&step->u.op.region, params)
                 : velri_op_validate_step_params(&step->u.op.resolved, params);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return VELRI_OK;
}

static bool populate_batch_items(velri_slot *slot, uint32_t first_step, uint32_t count,
                                 const velri_step_params *params) {
    const velri_plan *plan = slot->plan;
    for (uint32_t k = 0U; k < count; ++k) {
        const velri_launch_step *step = &plan->steps[first_step + k];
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
                slot->batch_in[k][i] = velri_slot_resolve_storage_binding(
                    slot, step->u.op.in_storage_idx[i], in_views[i].byte_offset);
                if (!slot->batch_in[k][i].mem_handle) {
                    return false;
                }
            }
        }
        for (uint32_t o = 0U; o < n_out; ++o) {
            slot->batch_out[k][o] = velri_slot_resolve_storage_binding(
                slot, step->u.op.out_storage_idx[o], out_views[o].byte_offset);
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
            if (plan->readback.bytes && s + batch->count == plan->num_steps) {
                const velri_capture_readback rb = {
                    .io_arena = slot->arenas[VELRI_SLOT_ARENA_IO][dev_id],
                    .range = plan->readback,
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

static velri_status run_ram_transfer(velri_slot *slot, const velri_launch_step *step) {
    const velri_plan *plan = slot->plan;
    velri_device_entry *src_de = &plan->ctx->devices[step->u.transfer.src_device_id];
    velri_device_entry *dst_de = &plan->ctx->devices[step->u.transfer.dst_device_id];

    velri_buffer_binding src_b =
        velri_slot_resolve_storage_binding(slot, step->u.transfer.src_plan_storage_idx, 0U);
    velri_buffer_binding dst_b =
        velri_slot_resolve_storage_binding(slot, step->u.transfer.dst_plan_storage_idx, 0U);
    size_t n = step->u.transfer.byte_size;

    if (src_b.is_host_ptr && dst_b.is_host_ptr) {
        if (n > 0U) {
            memcpy(velri_binding_ptr(&dst_b), velri_binding_cptr(&src_b), n);
        }
        return VELRI_OK;
    }
    if (src_b.is_host_ptr) {
        return dst_de->vt->copy_from_ram(dst_de->dev, &dst_b, velri_binding_cptr(&src_b), n);
    }
    if (dst_b.is_host_ptr) {
        return src_de->vt->copy_to_ram(src_de->dev, velri_binding_ptr(&dst_b), &src_b, n);
    }

    velri_status st = src_de->vt->copy_to_ram(src_de->dev, slot->ram_staging, &src_b, n);
    if (st != VELRI_OK) {
        return st;
    }
    return dst_de->vt->copy_from_ram(dst_de->dev, &dst_b, slot->ram_staging, n);
}

static velri_status finish_device_submission(velri_device_entry *de, velri_status submit_st,
                                             velri_completion *comp, bool *out_accepted) {
    if (de->vt->wait) {
        if (!comp) {
            return submit_st;
        }
        *out_accepted = true;
        velri_status wait_st = de->vt->wait(de->dev, comp);
        de->vt->destroy_completion(de->dev, comp);
        return (submit_st != VELRI_OK) ? submit_st : wait_st;
    }
    if (submit_st == VELRI_OK || submit_st == VELRI_ERR_EXEC) {
        *out_accepted = true;
    }
    return submit_st;
}

static velri_status run_compute_batch(velri_slot *slot, uint32_t first_step,
                                      const velri_step_params *params, bool *out_accepted,
                                      const velri_slot_captured_batch **outputs) {
    *out_accepted = false;
    *outputs = nullptr;
    const velri_plan *plan = slot->plan;
    const velri_launch_batch *batch = &plan->steps[first_step].u.op.batch;
    uint32_t count = batch->count;
    velri_device_id dev_id = plan->steps[first_step].u.op.device_id;
    velri_device_entry *de = &plan->ctx->devices[dev_id];

    /* Fast path: replay pre-recorded T=1 decode launch graph if captured and accepted. */
    if (de->vt->replay_graph && slot->captured) {
        const velri_slot_captured_batch *cb = &slot->captured[batch->capture_index];
        bool is_t1 =
            (params && params->has_seq_len) ? (params->seq_len_override == 1U) : batch->static_t1;
        if (cb->graph && is_t1) {
            velri_completion *comp = nullptr;
            velri_status r_st = de->vt->replay_graph(de->dev, cb->graph, params, &comp);
            if (r_st != VELRI_ERR_UNSUPPORTED || comp != nullptr) {
                velri_status fin = finish_device_submission(de, r_st, comp, out_accepted);
                if (fin == VELRI_OK) {
                    slot->last_run_graph_replays++;
                    *outputs = cb;
                }
                return fin;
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
    return finish_device_submission(de, submit_st, comp, out_accepted);
}

static velri_status slot_check_bindings(const velri_slot *slot) {
    const velri_plan *plan = slot->plan;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        velri_storage_kind kind = plan->storages[i].kind;
        if (kind == VELRI_STORAGE_SCRATCH || kind == VELRI_STORAGE_STATE) {
            continue;
        }
        if (kind == VELRI_STORAGE_WEIGHT) {
            const velri_plan *wplan = plan->weight_owner ? plan->weight_owner : plan;
            uint32_t widx = plan->weight_owner ? plan->weight_peer_sid[i] : i;
            if (!wplan->weight_bindings[widx].is_bound) {
                return VELRI_ERR_INVALID;
            }
        } else if (!slot->user_bindings[i].is_bound) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static velri_status slot_upload_inputs(velri_slot *slot, velri_cancel_token *cancel,
                                       bool *out_state_mutated) {
    const velri_plan *plan = slot->plan;
    velri_state_group *sg = slot->state_group;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        const velri_device_entry *de = &plan->ctx->devices[ps->device_id];
        uint32_t ord = (ps->kind == VELRI_STORAGE_STATE && slot->state_ordinal)
                           ? slot->state_ordinal[i]
                           : UINT32_MAX;
        bool need_state_up = (ps->kind == VELRI_STORAGE_STATE && slot->user_bindings[i].is_bound &&
                              sg && ord < sg->num_state_storages && !sg->state_initialized[ord]);
        bool need_input_up = (!de->caps.is_host_memory && ps->kind == VELRI_STORAGE_INPUT);
        if (!need_input_up && !need_state_up) {
            continue;
        }
        if (velri_cancel_is_requested(cancel)) {
            return VELRI_ERR_CANCELLED;
        }
        if (need_state_up) {
            *out_state_mutated = true;
            sg->state_clean = false;
        }
        velri_status st = velri_slot_copy_host_to_storage(slot, i, slot->user_bindings[i].host_ptr);
        if (st != VELRI_OK) {
            return st;
        }
        if (need_state_up) {
            sg->state_initialized[ord] = true;
        }
    }
    return VELRI_OK;
}

static velri_status slot_download_outputs(const velri_slot *slot,
                                          const velri_slot_captured_batch *outputs) {
    const velri_plan *plan = slot->plan;
    for (uint32_t i = 0U; i < plan->num_user_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        const velri_device_entry *de = &plan->ctx->devices[ps->device_id];
        if (de->caps.is_host_memory || ps->kind != VELRI_STORAGE_OUTPUT) {
            continue;
        }
        if (outputs && outputs->readback && outputs->device_id == ps->device_id &&
            ps->arena_kind == VELRI_ARENA_IO) {
            if (ps->byte_size > 0U) {
                size_t offset = ps->arena_offset - plan->readback.offset;
                const uint8_t *src = (const uint8_t *)outputs->readback + offset;
                memcpy(slot->user_bindings[i].host_ptr, src, ps->byte_size);
            }
            continue;
        }
        velri_status st = velri_slot_copy_storage_to_host(slot, i, slot->user_bindings[i].host_ptr);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return VELRI_OK;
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
    uint64_t allocs_before = velri_thread_device_allocs();
    slot->last_run_allocs = 0U;
    slot->last_run_graph_replays = 0U;

    bool any_work_accepted = false;
    bool state_mutated = false;
    bool mark_needs_reset = false;
    velri_status st = slot_check_bindings(slot);
    if (st != VELRI_OK) {
        goto finish;
    }

    velri_step_params default_params = {0};
    const velri_step_params *eff_params = params ? params : &default_params;
    st = validate_dynamic_params(plan, eff_params);
    if (st != VELRI_OK) {
        goto finish;
    }

    if (velri_cancel_is_requested(cancel)) {
        st = VELRI_ERR_CANCELLED;
        goto finish;
    }

    st = slot_upload_inputs(slot, cancel, &state_mutated);
    if (st != VELRI_OK) {
        goto finish;
    }

    const velri_slot_captured_batch *outputs = nullptr;
    uint32_t s = 0U;
    while (s < plan->num_steps) {
        if (velri_cancel_is_requested(cancel)) {
            st = VELRI_ERR_CANCELLED;
            goto finish;
        }

        const velri_launch_step *step = &plan->steps[s];
        if (step->kind == VELRI_STEP_RAM_TRANSFER) {
            st = run_ram_transfer(slot, step);
            if (st != VELRI_OK) {
                goto finish;
            }
            s++;
            continue;
        }

        bool accepted = false;
        st = run_compute_batch(slot, s, eff_params, &accepted, &outputs);
        if (accepted) {
            any_work_accepted = true;
            mark_needs_reset = true;
        }
        if (st != VELRI_OK) {
            goto finish;
        }
        s += step->u.op.batch.count;
    }

    st = slot_download_outputs(slot, outputs);
    if (st != VELRI_OK) {
        mark_needs_reset = true;
    }

finish:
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
    slot->last_run_allocs = velri_thread_device_allocs() - allocs_before;
    return st;
}
