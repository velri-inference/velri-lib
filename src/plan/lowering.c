#include "plan_internal.h"
#include <string.h>

/*
 * Graph-to-Launch-Step Lowering, Cross-Device Coherence Tracking,
 * Short-Horizon Offloaded Weight Shadow Cache, and Pre-Scratch Region Collapsing.
 */

typedef struct {
    uint32_t *owner_idx;
    velri_device_id *owner_dev;
    uint32_t *valid_copy; /* [num_user_storages * VELRI_MAX_DEVICES] */
} coherence_state;

/* Short-horizon offloaded WEIGHT shadow cache: deduplicates intra-op subviews and consecutive
 * weighted ops on the same device (bridging at most 1 weightless op such as SDPA between
 * q_abs and v_proj on fused qkv_w), without pinning non-adjacent tied weights (wte / lm_head). */
typedef struct {
    velri_device_id prev_dev;
    uint32_t prev_cnt;
    uint32_t prev_skip;
    velri_storage_id prev_sids[VELRI_OP_MAX_INPUTS];
    uint32_t prev_idxs[VELRI_OP_MAX_INPUTS];
} weight_shadow_cache;

typedef struct {
    uint32_t cnt;
    velri_storage_id sids[VELRI_OP_MAX_INPUTS];
    uint32_t idxs[VELRI_OP_MAX_INPUTS];
} op_weight_shadows;

static inline uint32_t *coherence_slot(coherence_state *cs, velri_storage_id sid,
                                       velri_device_id dev) {
    return &cs->valid_copy[(size_t)sid * VELRI_MAX_DEVICES + dev];
}

static velri_status coherence_state_init(coherence_state *cs, const velri_graph *graph,
                                         velri_plan *plan) {
    memset(cs, 0, sizeof(*cs));
    size_t n_user = graph->num_storages ? (size_t)graph->num_storages : 1U;
    size_t owner_idx_bytes = 0U, owner_dev_bytes = 0U, vc_count = 0U, vc_bytes = 0U;
    if (velri_mul_overflow_size(n_user, sizeof(uint32_t), &owner_idx_bytes) ||
        velri_mul_overflow_size(n_user, sizeof(velri_device_id), &owner_dev_bytes) ||
        velri_mul_overflow_size(n_user, (size_t)VELRI_MAX_DEVICES, &vc_count) ||
        velri_mul_overflow_size(vc_count, sizeof(uint32_t), &vc_bytes)) {
        return VELRI_ERR_OVERFLOW;
    }

    cs->owner_idx = (uint32_t *)malloc(owner_idx_bytes);
    cs->owner_dev = (velri_device_id *)malloc(owner_dev_bytes);
    cs->valid_copy = (uint32_t *)malloc(vc_bytes);
    if (!cs->owner_idx || !cs->owner_dev || !cs->valid_copy) {
        free(cs->owner_idx);
        free(cs->owner_dev);
        free(cs->valid_copy);
        memset(cs, 0, sizeof(*cs));
        return VELRI_ERR_NOMEM;
    }

    for (uint32_t i = 0U; i < graph->num_storages; ++i) {
        const velri_storage_desc *sd = &graph->storages[i];
        velri_plan_storage *ps = &plan->storages[i];
        cs->owner_idx[i] = i;
        cs->owner_dev[i] = sd->device_id;
        for (uint32_t d = 0U; d < VELRI_MAX_DEVICES; ++d) {
            *coherence_slot(cs, i, d) = UINT32_MAX;
        }
        *coherence_slot(cs, i, sd->device_id) = i;
        (void)ps;
    }
    return VELRI_OK;
}

static void coherence_state_destroy(coherence_state *cs) {
    free(cs->owner_idx);
    free(cs->owner_dev);
    free(cs->valid_copy);
    memset(cs, 0, sizeof(*cs));
}

static velri_status add_shadow_storage(velri_plan_builder *pb, velri_device_id dst_dev,
                                       velri_dtype dtype, size_t byte_size, size_t align,
                                       uint32_t *out_idx) {
    void *buf = nullptr;
    if (!velri_vec_ensure(pb->plan->storages, &buf, &pb->storage_cap, pb->plan->num_storages, 1U,
                          sizeof(velri_plan_storage))) {
        return VELRI_ERR_NOMEM;
    }
    pb->plan->storages = (velri_plan_storage *)buf;

    uint32_t idx = pb->plan->num_storages++;
    velri_plan_storage *ps = &pb->plan->storages[idx];
    memset(ps, 0, sizeof(*ps));
    ps->kind = VELRI_STORAGE_SCRATCH;
    ps->dtype = dtype;
    ps->device_id = dst_dev;
    ps->byte_size = byte_size;
    ps->align = align;
    *out_idx = idx;
    return VELRI_OK;
}

static velri_status emit_ram_transfer(velri_plan_builder *pb, velri_device_id src_dev,
                                      uint32_t src_idx, velri_device_id dst_dev, uint32_t dst_idx,
                                      size_t byte_size) {
    void *buf = nullptr;
    if (!velri_vec_ensure(pb->plan->steps, &buf, &pb->step_cap, pb->plan->num_steps, 1U,
                          sizeof(velri_launch_step))) {
        return VELRI_ERR_NOMEM;
    }
    pb->plan->steps = (velri_launch_step *)buf;

    velri_launch_step *step = &pb->plan->steps[pb->plan->num_steps++];
    memset(step, 0, sizeof(*step));
    step->kind = VELRI_STEP_RAM_TRANSFER;
    step->u.transfer.src_device_id = src_dev;
    step->u.transfer.dst_device_id = dst_dev;
    step->u.transfer.src_plan_storage_idx = src_idx;
    step->u.transfer.dst_plan_storage_idx = dst_idx;
    step->u.transfer.byte_size = byte_size;

    const velri_context *ctx = pb->plan->ctx;
    bool src_host = ctx->devices[src_dev].caps.is_host_memory;
    bool dst_host = ctx->devices[dst_dev].caps.is_host_memory;
    if (!src_host && !dst_host && byte_size > pb->plan->ram_staging_bytes) {
        pb->plan->ram_staging_bytes = byte_size;
    }
    return VELRI_OK;
}

static velri_status select_node_device(velri_context *ctx, const velri_resolved_op *resolved,
                                       velri_device_id preferred_dev, bool allow_cpu_fallback,
                                       velri_device_id *out_dev) {
    if (preferred_dev >= ctx->num_devices) {
        return VELRI_ERR_NOT_FOUND;
    }
    const velri_device_entry *entry = &ctx->devices[preferred_dev];
    if (entry->vt->query_operation(entry->dev, resolved) == VELRI_OK) {
        *out_dev = preferred_dev;
        return VELRI_OK;
    }
    if (!allow_cpu_fallback) {
        return VELRI_ERR_UNSUPPORTED;
    }
    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        if (d == preferred_dev || !ctx->devices[d].caps.is_host_memory) {
            continue;
        }
        const velri_device_entry *he = &ctx->devices[d];
        if (he->vt->query_operation(he->dev, resolved) == VELRI_OK) {
            *out_dev = d;
            return VELRI_OK;
        }
    }
    return VELRI_ERR_UNSUPPORTED;
}

static velri_status lower_resolve_inputs(velri_plan_builder *pb, coherence_state *cs,
                                         const weight_shadow_cache *wcache, uint32_t num_inputs,
                                         const bool *input_present, const velri_tensor_view *inputs,
                                         velri_device_id chosen_dev,
                                         uint32_t out_in_idx[VELRI_OP_MAX_INPUTS],
                                         op_weight_shadows *cur_w) {
    memset(cur_w, 0, sizeof(*cur_w));
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) {
        out_in_idx[i] = UINT32_MAX;
    }

    velri_plan *plan = pb->plan;
    for (uint32_t i = 0U; i < num_inputs; ++i) {
        if (!input_present[i]) {
            continue;
        }
        velri_storage_id sid = inputs[i].storage_id;
        uint32_t use_idx = *coherence_slot(cs, sid, chosen_dev);
        if (use_idx == UINT32_MAX && plan->storages[sid].kind == VELRI_STORAGE_WEIGHT) {
            for (uint32_t k = 0U; k < cur_w->cnt; ++k) {
                if (cur_w->sids[k] == sid) {
                    use_idx = cur_w->idxs[k];
                    break;
                }
            }
            if (use_idx == UINT32_MAX && wcache->prev_dev == chosen_dev) {
                for (uint32_t k = 0U; k < wcache->prev_cnt; ++k) {
                    if (wcache->prev_sids[k] == sid) {
                        use_idx = wcache->prev_idxs[k];
                        cur_w->sids[cur_w->cnt] = sid;
                        cur_w->idxs[cur_w->cnt] = use_idx;
                        cur_w->cnt++;
                        break;
                    }
                }
            }
        }
        if (use_idx == UINT32_MAX) {
            const velri_storage_kind sk = plan->storages[sid].kind;
            const bool return_home =
                (plan->storages[sid].device_id == chosen_dev) &&
                (sk == VELRI_STORAGE_STATE || sk == VELRI_STORAGE_OUTPUT);
            velri_status st = VELRI_OK;
            if (return_home) {
                use_idx = sid;
            } else {
                st = add_shadow_storage(pb, chosen_dev, plan->storages[sid].dtype,
                                        plan->storages[sid].byte_size,
                                        plan->storages[sid].align, &use_idx);
                if (st != VELRI_OK) {
                    return st;
                }
            }
            st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid], chosen_dev, use_idx,
                                   plan->storages[sid].byte_size);
            if (st != VELRI_OK) {
                return st;
            }
            if (return_home) {
                *coherence_slot(cs, sid, chosen_dev) = sid;
                cs->owner_dev[sid] = chosen_dev;
                cs->owner_idx[sid] = sid;
            } else if (sk != VELRI_STORAGE_WEIGHT) {
                *coherence_slot(cs, sid, chosen_dev) = use_idx;
            } else {
                cur_w->sids[cur_w->cnt] = sid;
                cur_w->idxs[cur_w->cnt] = use_idx;
                cur_w->cnt++;
            }
        }
        out_in_idx[i] = use_idx;
    }
    return VELRI_OK;
}

/*
 * Prepare output targets on `chosen_dev` (preserving untouched bytes on RMW/subviews).
 * Multiple output views aliasing one `storage_id` (e.g. shared latent KV cache) resolve
 * to the identical `plan_storage_idx` on `chosen_dev`.
 */
static velri_status lower_resolve_outputs(velri_plan_builder *pb, coherence_state *cs,
                                          uint32_t num_outputs, const velri_tensor_view *outputs,
                                          bool is_region, bool is_dynamic_seq,
                                          velri_op_kind op_kind, velri_region_kind region_kind,
                                          velri_device_id chosen_dev,
                                          velri_storage_id out_sids[VELRI_OP_MAX_OUTPUTS],
                                          uint32_t out_dsts[VELRI_OP_MAX_OUTPUTS]) {
    velri_plan *plan = pb->plan;
    for (uint32_t o = 0U; o < VELRI_OP_MAX_OUTPUTS; ++o) {
        out_sids[o] = VELRI_INVALID_ID;
        out_dsts[o] = UINT32_MAX;
    }

    for (uint32_t o = 0U; o < num_outputs; ++o) {
        velri_storage_id sid = outputs[o].storage_id;
        out_sids[o] = sid;

        uint32_t dst_idx = UINT32_MAX;
        for (uint32_t prev = 0U; prev < o; ++prev) {
            if (out_sids[prev] == sid) {
                dst_idx = out_dsts[prev];
                break;
            }
        }

        if (dst_idx == UINT32_MAX) {
            bool need_preserve = false;
            const velri_storage_kind sk = plan->storages[sid].kind;
            const bool persist_kind =
                (sk == VELRI_STORAGE_STATE || sk == VELRI_STORAGE_OUTPUT);
            for (uint32_t k = o; k < num_outputs; ++k) {
                bool is_rmw = is_region ? velri_region_output_is_rmw(region_kind, k)
                                        : velri_op_output_is_rmw(op_kind, k);
                bool dynamic_partial = is_dynamic_seq && persist_kind && outputs[k].rank >= 1U &&
                                       outputs[k].dims[0] > 1U;
                if (outputs[k].storage_id == sid &&
                    (is_rmw || dynamic_partial ||
                     !velri_tensor_view_covers_storage(&outputs[k],
                                                       plan->storages[sid].byte_size))) {
                    need_preserve = true;
                    break;
                }
            }
            velri_device_id home_dev = plan->storages[sid].device_id;
            uint32_t existing = *coherence_slot(cs, sid, chosen_dev);

            if (existing != UINT32_MAX) {
                dst_idx = existing;
            } else {
                if (home_dev == chosen_dev) {
                    dst_idx = sid;
                } else {
                    velri_status st = add_shadow_storage(pb, chosen_dev, plan->storages[sid].dtype,
                                                         plan->storages[sid].byte_size,
                                                         plan->storages[sid].align, &dst_idx);
                    if (st != VELRI_OK) {
                        return st;
                    }
                }
                if (need_preserve) {
                    velri_status st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid],
                                                        chosen_dev, dst_idx,
                                                        plan->storages[sid].byte_size);
                    if (st != VELRI_OK) {
                        return st;
                    }
                }
            }
        }

        out_dsts[o] = dst_idx;
    }
    return VELRI_OK;
}

static void weight_shadow_cache_advance(weight_shadow_cache *wcache, velri_device_id chosen_dev,
                                        const op_weight_shadows *cur_w) {
    if (cur_w->cnt > 0U) {
        wcache->prev_dev = chosen_dev;
        wcache->prev_cnt = cur_w->cnt;
        wcache->prev_skip = 0U;
        for (uint32_t k = 0U; k < cur_w->cnt; ++k) {
            wcache->prev_sids[k] = cur_w->sids[k];
            wcache->prev_idxs[k] = cur_w->idxs[k];
        }
    } else if (wcache->prev_dev == chosen_dev && wcache->prev_cnt > 0U && wcache->prev_skip == 0U) {
        wcache->prev_skip = 1U;
    } else {
        wcache->prev_dev = VELRI_INVALID_ID;
        wcache->prev_cnt = 0U;
        wcache->prev_skip = 0U;
    }
}

static velri_status maybe_flush_offloaded_storage(velri_plan_builder *pb, coherence_state *cs,
                                                  velri_storage_id sid, uint32_t first_node,
                                                  uint32_t last_node,
                                                  const uint32_t *last_node_for_storage) {
    velri_plan *plan = pb->plan;
    if (!last_node_for_storage || sid >= plan->num_user_storages ||
        last_node_for_storage[sid] < first_node || last_node_for_storage[sid] > last_node) {
        return VELRI_OK;
    }
    velri_storage_kind kind = plan->storages[sid].kind;
    if (kind != VELRI_STORAGE_STATE && kind != VELRI_STORAGE_OUTPUT) {
        return VELRI_OK;
    }
    velri_device_id home_dev = plan->storages[sid].device_id;
    if (cs->owner_dev[sid] == home_dev) {
        return VELRI_OK;
    }
    velri_status st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid], home_dev, sid,
                                        plan->storages[sid].byte_size);
    if (st != VELRI_OK) {
        return st;
    }
    for (uint32_t d = 0U; d < VELRI_MAX_DEVICES; ++d) {
        *coherence_slot(cs, sid, d) = UINT32_MAX;
    }
    *coherence_slot(cs, sid, home_dev) = sid;
    cs->owner_dev[sid] = home_dev;
    cs->owner_idx[sid] = sid;
    return VELRI_OK;
}

/* Unified lowering tail shared by single MatOp nodes and collapsed semantic regions. */
static velri_status lower_step_common(velri_plan_builder *pb, coherence_state *cs,
                                      weight_shadow_cache *wcache, velri_device_id chosen_dev,
                                      const velri_resolved_op *op,
                                      const velri_resolved_region *reg,
                                      velri_prepared_op *prepared, uint32_t first_node,
                                      uint32_t last_node, const uint32_t *last_node_for_storage) {
    velri_plan *plan = pb->plan;
    velri_device_entry *de = &plan->ctx->devices[chosen_dev];
    const bool is_reg = (reg != nullptr);
    const uint32_t n_in = is_reg ? reg->num_inputs : op->num_inputs;
    const uint32_t n_out = is_reg ? reg->num_outputs : op->num_outputs;
    const bool *in_present = is_reg ? reg->input_present : op->input_present;
    const velri_tensor_view *in_views = is_reg ? reg->inputs : op->inputs;
    const velri_tensor_view *out_views = is_reg ? reg->outputs : op->outputs;

    uint32_t in_storage_idx[VELRI_OP_MAX_INPUTS];
    velri_storage_id out_sids[VELRI_OP_MAX_OUTPUTS];
    uint32_t out_storage_idx[VELRI_OP_MAX_OUTPUTS];
    op_weight_shadows cur_w;

    velri_status st = lower_resolve_inputs(pb, cs, wcache, n_in, in_present, in_views, chosen_dev,
                                           in_storage_idx, &cur_w);
    if (st == VELRI_OK) {
        const bool is_dynamic_seq = is_reg ? true : velri_op_is_dynamic_seq(op);
        st = lower_resolve_outputs(pb, cs, n_out, out_views, is_reg, is_dynamic_seq,
                                   is_reg ? VELRI_OP_LINEAR : op->kind,
                                   is_reg ? reg->kind : VELRI_REGION_SDPA, chosen_dev, out_sids,
                                   out_storage_idx);
    }
    if (st != VELRI_OK) {
        if (prepared && de->vt->destroy_prepared_op) {
            de->vt->destroy_prepared_op(de->dev, prepared);
        }
        return st;
    }

    for (uint32_t o = 0U; o < n_out; ++o) {
        velri_storage_id sid = out_sids[o];
        for (uint32_t d = 0U; d < VELRI_MAX_DEVICES; ++d) {
            *coherence_slot(cs, sid, d) = UINT32_MAX;
        }
        *coherence_slot(cs, sid, chosen_dev) = out_storage_idx[o];
        cs->owner_dev[sid] = chosen_dev;
        cs->owner_idx[sid] = out_storage_idx[o];
    }

    weight_shadow_cache_advance(wcache, chosen_dev, &cur_w);

    void *buf = nullptr;
    if (!velri_vec_ensure(plan->steps, &buf, &pb->step_cap, plan->num_steps, 1U,
                          sizeof(velri_launch_step))) {
        if (prepared && de->vt->destroy_prepared_op) {
            de->vt->destroy_prepared_op(de->dev, prepared);
        }
        return VELRI_ERR_NOMEM;
    }
    plan->steps = (velri_launch_step *)buf;

    velri_launch_step *step = &plan->steps[plan->num_steps++];
    memset(step, 0, sizeof(*step));
    step->kind = VELRI_STEP_OP;
    step->u.op.device_id = chosen_dev;
    step->u.op.is_region = is_reg;
    if (is_reg) {
        step->u.op.region = *reg;
    } else {
        step->u.op.resolved = *op;
    }
    step->u.op.prepared = prepared;
    memcpy(step->u.op.in_storage_idx, in_storage_idx, sizeof(in_storage_idx));
    memcpy(step->u.op.out_storage_idx, out_storage_idx, sizeof(out_storage_idx));

    /* Flush offloaded STATE/OUTPUT immediately on their last graph use so shadows can be reused. */
    for (uint32_t o = 0U; o < n_out; ++o) {
        st = maybe_flush_offloaded_storage(pb, cs, out_sids[o], first_node, last_node,
                                           last_node_for_storage);
        if (st != VELRI_OK) {
            return st;
        }
    }
    for (uint32_t i = 0U; i < n_in; ++i) {
        if (!in_present[i]) {
            continue;
        }
        st = maybe_flush_offloaded_storage(pb, cs, in_views[i].storage_id, first_node, last_node,
                                           last_node_for_storage);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return VELRI_OK;
}

static velri_status lower_graph_node(velri_plan_builder *pb, const velri_graph *graph,
                                     const velri_graph_node *node, uint32_t node_idx,
                                     const uint32_t *last_node_for_storage,
                                     bool allow_cpu_fallback, coherence_state *cs,
                                     weight_shadow_cache *wcache) {
    velri_resolved_op resolved;
    velri_graph_resolve_node(graph, &node->desc, &resolved);
    if (resolved.kind == VELRI_OP_CUSTOM) {
        const velri_ext_op_desc *ext =
            velri_context_get_ext_op(pb->plan->ctx, resolved.raw.attr.custom.ext_op_id);
        if (!ext) {
            return VELRI_ERR_NOT_FOUND;
        }
        resolved.ext_op = ext;
        for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) {
            if ((ext->weight_storage_mask & (1U << i)) != 0U) {
                if (i >= resolved.num_inputs || !resolved.input_present[i] ||
                    graph->storages[resolved.inputs[i].storage_id].kind != VELRI_STORAGE_WEIGHT) {
                    return VELRI_ERR_INVALID;
                }
            }
        }
        velri_status vst = velri_op_validate(&resolved);
        if (vst != VELRI_OK) {
            return vst;
        }
    }

    velri_device_id chosen_dev = 0U;
    velri_status st = select_node_device(pb->plan->ctx, &resolved, node->device_id,
                                         allow_cpu_fallback, &chosen_dev);
    if (st != VELRI_OK) {
        return st;
    }

    velri_device_entry *de = &pb->plan->ctx->devices[chosen_dev];
    velri_prepared_op *prepared = nullptr;
    if (de->vt->prepare_op) {
        st = de->vt->prepare_op(de->dev, &resolved, &prepared);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return lower_step_common(pb, cs, wcache, chosen_dev, &resolved, nullptr, prepared, node_idx,
                             node_idx, last_node_for_storage);
}

static velri_status try_lower_graph_region(velri_plan_builder *pb, const velri_graph *graph,
                                           const velri_graph_region *reg,
                                           const uint32_t *last_node_for_storage,
                                           coherence_state *cs, weight_shadow_cache *wcache,
                                           bool *out_consumed) {
    *out_consumed = false;
    velri_context *ctx = pb->plan->ctx;

    velri_device_id dev = graph->nodes[reg->first_node].device_id;
    if (dev >= ctx->num_devices) {
        return VELRI_ERR_NOT_FOUND;
    }
    for (uint32_t k = reg->first_node + 1U; k <= reg->last_node; ++k) {
        if (graph->nodes[k].device_id != dev) {
            return VELRI_OK;
        }
    }

    velri_device_entry *de = &ctx->devices[dev];
    if (!de->vt->prepare_region) {
        return VELRI_OK;
    }

    velri_resolved_region resolved;
    velri_graph_resolve_region(graph, reg, &resolved);

    velri_prepared_op *prepared = nullptr;
    velri_status st = de->vt->prepare_region(de->dev, &resolved, &prepared);
    if (st == VELRI_ERR_UNSUPPORTED) {
        return VELRI_OK;
    }
    if (st != VELRI_OK) {
        return st;
    }

    st = lower_step_common(pb, cs, wcache, dev, nullptr, &resolved, prepared, reg->first_node,
                           reg->last_node, last_node_for_storage);
    if (st == VELRI_OK) {
        *out_consumed = true;
    }
    return st;
}

static velri_status compute_last_storage_nodes(const velri_graph *graph, uint32_t **out_last) {
    *out_last = nullptr;
    if (graph->num_storages == 0U) {
        return VELRI_OK;
    }
    size_t ln_bytes = 0U;
    if (velri_mul_overflow_size((size_t)graph->num_storages, sizeof(uint32_t), &ln_bytes)) {
        return VELRI_ERR_OVERFLOW;
    }
    uint32_t *last = (uint32_t *)malloc(ln_bytes);
    if (!last) {
        return VELRI_ERR_NOMEM;
    }
    for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
        last[sid] = UINT32_MAX;
    }
    for (uint32_t n = 0U; n < graph->num_nodes; ++n) {
        const velri_op_desc *d = &graph->nodes[n].desc;
        for (uint32_t i = 0U; i < d->num_inputs; ++i) {
            velri_view_id vid = d->inputs[i];
            if (vid != VELRI_INVALID_ID) {
                last[graph->views[vid].storage_id] = n;
            }
        }
        for (uint32_t o = 0U; o < d->num_outputs; ++o) {
            velri_view_id vid = d->outputs[o];
            if (vid != VELRI_INVALID_ID) {
                last[graph->views[vid].storage_id] = n;
            }
        }
    }
    *out_last = last;
    return VELRI_OK;
}

velri_status velri_plan_lower_graph(velri_plan_builder *pb, const velri_graph *graph,
                                    bool allow_cpu_fallback) {
    velri_plan *plan = pb->plan;
    coherence_state cs;
    velri_status st = coherence_state_init(&cs, graph, plan);
    if (st != VELRI_OK) {
        return st;
    }

    uint32_t *last_node_for_storage = nullptr;
    st = compute_last_storage_nodes(graph, &last_node_for_storage);

    weight_shadow_cache wcache;
    memset(&wcache, 0, sizeof(wcache));
    wcache.prev_dev = VELRI_INVALID_ID;

    /* Collapse backend-supported semantic regions BEFORE scratch packing so dead
     * region-internal scratch (e.g. SDPA score matrices) receives 0 B. */
    uint32_t reg_idx = 0U;
    for (uint32_t n = 0U; n < graph->num_nodes && st == VELRI_OK; ++n) {
        while (reg_idx < graph->num_regions && graph->regions[reg_idx].last_node < n) {
            reg_idx++;
        }
        if (reg_idx < graph->num_regions && graph->regions[reg_idx].first_node == n) {
            bool consumed = false;
            st = try_lower_graph_region(pb, graph, &graph->regions[reg_idx], last_node_for_storage,
                                        &cs, &wcache, &consumed);
            if (st != VELRI_OK) {
                break;
            }
            if (consumed) {
                n = graph->regions[reg_idx].last_node;
                reg_idx++;
                continue;
            }
        }
        st = lower_graph_node(pb, graph, &graph->nodes[n], n, last_node_for_storage,
                              allow_cpu_fallback, &cs, &wcache);
    }

    /* Safety net: transfer any remaining offloaded OUTPUT or STATE back to home device. */
    if (st == VELRI_OK) {
        for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
            velri_storage_kind kind = plan->storages[sid].kind;
            if ((kind == VELRI_STORAGE_OUTPUT || kind == VELRI_STORAGE_STATE) &&
                cs.owner_dev[sid] != plan->storages[sid].device_id) {
                st = emit_ram_transfer(pb, cs.owner_dev[sid], cs.owner_idx[sid],
                                       plan->storages[sid].device_id, sid,
                                       plan->storages[sid].byte_size);
                if (st != VELRI_OK) {
                    break;
                }
            }
        }
    }

    free(last_node_for_storage);
    coherence_state_destroy(&cs);
    return st;
}
