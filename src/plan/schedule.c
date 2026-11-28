#include "plan_internal.h"
#include <string.h>

/*
 * Scratch Lifetime Analysis, Liveness-Packed Arena Allocation,
 * and Post-Packing DAG Hazard / Barrier-Elision Analysis.
 */

typedef struct {
    size_t start;
    size_t end;
    uint32_t first_step;
    uint32_t last_step;
} placed_interval;

typedef struct {
    velri_device_id device_id;
    velri_arena_kind arena_kind;
    uint32_t owner_key; /* 0 for shared slot arenas; storage_idx for VELRI_ARENA_NONE */
    size_t start;
    size_t end;
} phys_span;

static inline void touch_lifetime(uint32_t idx, uint32_t step, uint32_t *first_use,
                                  uint32_t *last_use) {
    if (step < first_use[idx]) first_use[idx] = step;
    if (step > last_use[idx]) last_use[idx] = step;
}

static bool match_same_dev_op_kinds(const velri_plan *plan, uint32_t start, velri_device_id dev,
                                    const velri_op_kind *kinds, uint32_t count) {
    if (start + count > plan->num_steps) {
        return false;
    }
    for (uint32_t k = 0U; k < count; ++k) {
        const velri_launch_step *st = &plan->steps[start + k];
        if (st->kind != VELRI_STEP_OP || st->u.op.is_region || st->u.op.device_id != dev ||
            st->u.op.resolved.kind != kinds[k]) {
            return false;
        }
    }
    return true;
}

static void apply_fusion_lifetime_guards(const velri_plan *plan, uint32_t *first_use,
                                         uint32_t *last_use) {
    static const velri_op_kind k_act_mul_q[3] = {VELRI_OP_ACTIVATION, VELRI_OP_VEC_MUL,
                                                 VELRI_OP_QUANTIZE_ROW};
    static const velri_op_kind k_rms_gated[6] = {
        VELRI_OP_RMSNORM, VELRI_OP_QUANTIZE_ROW, VELRI_OP_LINEAR,
        VELRI_OP_LINEAR,  VELRI_OP_ACTIVATION,   VELRI_OP_VEC_MUL,
    };
    static const velri_op_kind k_rms_qkv[7] = {
        VELRI_OP_RMSNORM, VELRI_OP_QUANTIZE_ROW, VELRI_OP_LINEAR, VELRI_OP_LINEAR,
        VELRI_OP_LINEAR,  VELRI_OP_ROPE,         VELRI_OP_ROPE,
    };

    for (uint32_t s = 0U; s + 1U < plan->num_steps; ++s) {
        const velri_launch_step *a = &plan->steps[s];
        const velri_launch_step *b = &plan->steps[s + 1U];
        if (a->kind != VELRI_STEP_OP || b->kind != VELRI_STEP_OP ||
            a->u.op.is_region || b->u.op.is_region ||
            a->u.op.device_id != b->u.op.device_id) {
            continue;
        }
        velri_device_id dev = a->u.op.device_id;

        /* Keep gated MLP's `up` input disjoint from the following QuantizeRow output so
         * multi-row act+mul+quant fusion has no cross-worker F32/I8 row-stride overlap. */
        if (match_same_dev_op_kinds(plan, s, dev, k_act_mul_q, 3U)) {
            const velri_launch_step *q = &plan->steps[s + 2U];
            if (a->u.op.out_storage_idx[0] == b->u.op.in_storage_idx[0] &&
                b->u.op.out_storage_idx[0] == q->u.op.in_storage_idx[0] &&
                b->u.op.resolved.input_present[1]) {
                touch_lifetime(b->u.op.in_storage_idx[1], s + 2U, first_use, last_use);
            }
        }

        /* Non-host decode-fusion lifetime guards (skipped on host-memory devices so
         * intermediate F32 buffers pack tightly for cache residency). */
        if (plan->ctx->devices[dev].caps.is_host_memory) {
            continue;
        }
        if (a->u.op.resolved.kind == VELRI_OP_QUANTIZE_ROW &&
            b->u.op.resolved.kind == VELRI_OP_LINEAR &&
            b->u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            a->u.op.out_storage_idx[0] == b->u.op.in_storage_idx[0]) {
            touch_lifetime(a->u.op.in_storage_idx[0], s + 1U, first_use, last_use);
        }
        if (match_same_dev_op_kinds(plan, s, dev, k_rms_gated, 6U) &&
            a->u.op.out_storage_idx[0] == b->u.op.in_storage_idx[0] &&
            plan->steps[s + 2U].u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            plan->steps[s + 3U].u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            plan->steps[s + 2U].u.op.in_storage_idx[0] == b->u.op.out_storage_idx[0] &&
            plan->steps[s + 3U].u.op.in_storage_idx[0] == b->u.op.out_storage_idx[0]) {
            touch_lifetime(a->u.op.in_storage_idx[0], s + 5U, first_use, last_use);
            touch_lifetime(a->u.op.out_storage_idx[0], s + 5U, first_use, last_use);
        }
        if (match_same_dev_op_kinds(plan, s, dev, k_rms_qkv, 7U) &&
            a->u.op.out_storage_idx[0] == b->u.op.in_storage_idx[0] &&
            plan->steps[s + 2U].u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            plan->steps[s + 3U].u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            plan->steps[s + 4U].u.op.resolved.inputs[1].dtype == VELRI_DTYPE_I8 &&
            plan->steps[s + 2U].u.op.in_storage_idx[0] == b->u.op.out_storage_idx[0] &&
            plan->steps[s + 3U].u.op.in_storage_idx[0] == b->u.op.out_storage_idx[0] &&
            plan->steps[s + 4U].u.op.in_storage_idx[0] == b->u.op.out_storage_idx[0]) {
            touch_lifetime(a->u.op.in_storage_idx[0], s + 6U, first_use, last_use);
            touch_lifetime(a->u.op.out_storage_idx[0], s + 6U, first_use, last_use);
        }
    }
}

static void compute_storage_lifetimes(const velri_plan *plan, uint32_t *first_use,
                                      uint32_t *last_use) {
    for (uint32_t i = 0U; i < plan->num_storages; ++i) {
        first_use[i] = UINT32_MAX;
        last_use[i] = 0U;
    }
    for (uint32_t s = 0U; s < plan->num_steps; ++s) {
        const velri_launch_step *step = &plan->steps[s];
        if (step->kind == VELRI_STEP_OP) {
            const uint32_t n_in = step->u.op.is_region ? step->u.op.region.num_inputs
                                                       : step->u.op.resolved.num_inputs;
            const uint32_t n_out = step->u.op.is_region ? step->u.op.region.num_outputs
                                                        : step->u.op.resolved.num_outputs;
            const bool *in_p = step->u.op.is_region ? step->u.op.region.input_present
                                                    : step->u.op.resolved.input_present;
            for (uint32_t i = 0U; i < n_in; ++i) {
                if (in_p[i]) {
                    touch_lifetime(step->u.op.in_storage_idx[i], s, first_use, last_use);
                }
            }
            for (uint32_t o = 0U; o < n_out; ++o) {
                touch_lifetime(step->u.op.out_storage_idx[o], s, first_use, last_use);
            }
        } else {
            touch_lifetime(step->u.transfer.src_plan_storage_idx, s, first_use, last_use);
            touch_lifetime(step->u.transfer.dst_plan_storage_idx, s, first_use, last_use);
        }
    }
    apply_fusion_lifetime_guards(plan, first_use, last_use);
}

/* Sort descending by byte_size, then descending by lifetime span for tighter packing. */
static void sort_scratch_candidates(const velri_plan *plan, const uint32_t *first_use,
                                    const uint32_t *last_use, uint32_t *order, uint32_t n_cand) {
    for (uint32_t a = 1U; a < n_cand; ++a) {
        uint32_t key = order[a];
        size_t key_sz = plan->storages[key].byte_size;
        uint32_t key_span = last_use[key] - first_use[key];
        uint32_t b = a;
        while (b > 0U) {
            uint32_t prev = order[b - 1U];
            size_t prev_sz = plan->storages[prev].byte_size;
            uint32_t prev_span = last_use[prev] - first_use[prev];
            if (prev_sz > key_sz || (prev_sz == key_sz && prev_span >= key_span)) {
                break;
            }
            order[b] = prev;
            b--;
        }
        order[b] = key;
    }
}

static velri_status pack_device_scratch_arena(velri_plan *plan, velri_device_id d,
                                              const uint32_t *first_use, const uint32_t *last_use,
                                              uint32_t *order, placed_interval *placed) {
    uint32_t n_cand = 0U;
    for (uint32_t i = 0U; i < plan->num_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        if (ps->kind == VELRI_STORAGE_SCRATCH && ps->device_id == d &&
            first_use[i] != UINT32_MAX) {
            order[n_cand++] = i;
        }
    }

    sort_scratch_candidates(plan, first_use, last_use, order, n_cand);

    uint32_t n_placed = 0U;
    size_t base_align = velri_plan_effective_align(plan->ctx, d, 0U);
    size_t max_align = base_align;
    size_t arena_size = 0U;

    for (uint32_t c = 0U; c < n_cand; ++c) {
        uint32_t i = order[c];
        velri_plan_storage *ps = &plan->storages[i];

        size_t align = ps->align < base_align ? base_align : ps->align;
        if (align > max_align) {
            max_align = align;
        }
        size_t sz = 0U;
        if (velri_align_up_overflow(ps->byte_size, align, &sz)) {
            return VELRI_ERR_OVERFLOW;
        }

        size_t cand = 0U;
        size_t cand_end = 0U;
        bool conflict = true;
        while (conflict) {
            if (velri_add_overflow_size(cand, sz, &cand_end)) {
                return VELRI_ERR_OVERFLOW;
            }
            conflict = false;
            for (uint32_t p = 0U; p < n_placed; ++p) {
                bool time_overlap =
                    !(last_use[i] < placed[p].first_step || first_use[i] > placed[p].last_step);
                bool addr_overlap = (cand < placed[p].end) && (cand_end > placed[p].start);
                if (time_overlap && addr_overlap) {
                    if (velri_align_up_overflow(placed[p].end, align, &cand)) {
                        return VELRI_ERR_OVERFLOW;
                    }
                    conflict = true;
                    break;
                }
            }
        }

        ps->arena_kind = VELRI_ARENA_SCRATCH;
        ps->arena_offset = cand;
        placed[n_placed++] = (placed_interval){
            .start = cand,
            .end = cand_end,
            .first_step = first_use[i],
            .last_step = last_use[i],
        };
        if (cand_end > arena_size) {
            arena_size = cand_end;
        }
    }

    if (arena_size > 0U && velri_align_up_overflow(arena_size, max_align, &arena_size)) {
        return VELRI_ERR_OVERFLOW;
    }
    plan->slot_arena_bytes[VELRI_SLOT_ARENA_SCRATCH][d] = arena_size;
    plan->slot_arena_align[VELRI_SLOT_ARENA_SCRATCH][d] = max_align;
    return VELRI_OK;
}

velri_status velri_plan_pack_scratch_arenas(velri_plan *plan) {
    uint32_t ns = plan->num_storages;
    if (ns == 0U) {
        return VELRI_OK;
    }

    size_t u32_bytes = 0U, pi_bytes = 0U;
    if (velri_mul_overflow_size((size_t)ns, sizeof(uint32_t), &u32_bytes) ||
        velri_mul_overflow_size((size_t)ns, sizeof(placed_interval), &pi_bytes)) {
        return VELRI_ERR_OVERFLOW;
    }

    uint32_t *first_use = (uint32_t *)malloc(u32_bytes);
    uint32_t *last_use = (uint32_t *)malloc(u32_bytes);
    uint32_t *order = (uint32_t *)malloc(u32_bytes);
    placed_interval *placed = (placed_interval *)malloc(pi_bytes);
    if (!first_use || !last_use || !order || !placed) {
        free(first_use);
        free(last_use);
        free(order);
        free(placed);
        return VELRI_ERR_NOMEM;
    }

    compute_storage_lifetimes(plan, first_use, last_use);

    velri_status st = VELRI_OK;
    for (uint32_t d = 0U; d < plan->ctx->num_devices && st == VELRI_OK; ++d) {
        st = pack_device_scratch_arena(plan, d, first_use, last_use, order, placed);
    }

    free(first_use);
    free(last_use);
    free(order);
    free(placed);
    return st;
}

static bool phys_span_overlaps(const phys_span *a, const phys_span *b) {
    return a->device_id == b->device_id && a->arena_kind == b->arena_kind &&
           a->owner_key == b->owner_key && a->start < b->end && b->start < a->end;
}

static velri_status compute_operand_span(const velri_plan *plan, uint32_t storage_idx,
                                         const velri_tensor_view *view, phys_span *out,
                                         bool *out_valid) {
    *out_valid = false;
    const velri_plan_storage *ps = &plan->storages[storage_idx];
    if (ps->kind == VELRI_STORAGE_WEIGHT) {
        return VELRI_OK;
    }
    size_t vs = 0U, ve = ps->byte_size;
    if (velri_tensor_view_byte_span(view, &vs, &ve) != VELRI_OK) {
        vs = 0U;
        ve = ps->byte_size;
    }
    size_t base = (ps->arena_kind != VELRI_ARENA_NONE) ? ps->arena_offset : 0U;
    size_t s0 = 0U, s1 = 0U;
    if (velri_add_overflow_size(base, vs, &s0) || velri_add_overflow_size(base, ve, &s1)) {
        return VELRI_ERR_OVERFLOW;
    }
    out->device_id = ps->device_id;
    out->arena_kind = ps->arena_kind;
    out->owner_key = (ps->arena_kind == VELRI_ARENA_NONE) ? storage_idx : 0U;
    out->start = s0;
    out->end = s1;
    *out_valid = (s0 < s1);
    return VELRI_OK;
}

static bool span_conflicts_list(const phys_span *sp, const phys_span *list, uint32_t count) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (phys_span_overlaps(sp, &list[i])) {
            return true;
        }
    }
    return false;
}

velri_status velri_plan_analyze_dag(velri_plan *plan) {
    plan->max_batch_len = 0U;
    plan->dag_total_ops = 0U;
    plan->dag_elided_barriers = 0U;
    if (plan->num_steps == 0U) {
        return VELRI_OK;
    }

    phys_span *reads = nullptr;
    phys_span *writes = nullptr;
    uint32_t r_cnt = 0U, r_cap = 0U;
    uint32_t w_cnt = 0U, w_cap = 0U;
    velri_status st = VELRI_OK;

    uint32_t s = 0U;
    while (s < plan->num_steps) {
        if (plan->steps[s].kind != VELRI_STEP_OP) {
            s++;
            continue;
        }
        velri_device_id dev = plan->steps[s].u.op.device_id;
        uint32_t run_end = s + 1U;
        while (run_end < plan->num_steps && plan->steps[run_end].kind == VELRI_STEP_OP &&
               plan->steps[run_end].u.op.device_id == dev) {
            run_end++;
        }
        const velri_backend_vtable *vt = plan->ctx->devices[dev].vt;
        const bool batched = (vt->submit_batch != nullptr);
        uint32_t batch_len = batched ? run_end - s : 1U;
        if (batch_len > plan->max_batch_len) {
            plan->max_batch_len = batch_len;
        }

        r_cnt = 0U;
        w_cnt = 0U;
        velri_launch_batch *batch = nullptr;
        for (uint32_t idx = s; idx < run_end; ++idx) {
            velri_launch_step *step = &plan->steps[idx];
            const bool is_reg = step->u.op.is_region;
            const velri_resolved_op *op = is_reg ? nullptr : &step->u.op.resolved;
            const velri_resolved_region *reg = is_reg ? &step->u.op.region : nullptr;
            const uint32_t n_in = is_reg ? reg->num_inputs : op->num_inputs;
            const uint32_t n_out = is_reg ? reg->num_outputs : op->num_outputs;
            const bool *in_p = is_reg ? reg->input_present : op->input_present;
            const velri_tensor_view *in_v = is_reg ? reg->inputs : op->inputs;
            const velri_tensor_view *out_v = is_reg ? reg->outputs : op->outputs;
            plan->dag_total_ops++;

            bool batch_head = (idx == s || !batched);
            if (batch_head) {
                batch = &step->u.op.batch;
                batch->count = batch_len;
                batch->static_t1 = true;
                if (vt->capture_graph) {
                    batch->capture_index = plan->num_capture_batches++;
                }
                r_cnt = 0U;
                w_cnt = 0U;
            }
            if (is_reg) {
                if (reg->inputs[0].dims[0] != 1U) {
                    batch->static_t1 = false;
                }
            } else if (velri_op_is_dynamic_seq(op) && velri_op_static_rows(op) != 1U) {
                batch->static_t1 = false;
            }

            if (!batched) {
                step->u.op.no_barrier_before = true;
                continue;
            }

            phys_span op_r[VELRI_OP_MAX_INPUTS];
            phys_span op_w[VELRI_OP_MAX_OUTPUTS];
            uint32_t op_rc = 0U, op_wc = 0U;
            for (uint32_t i = 0U; i < n_in; ++i) {
                if (!in_p[i]) {
                    continue;
                }
                bool valid_span = false;
                st = compute_operand_span(plan, step->u.op.in_storage_idx[i], &in_v[i],
                                          &op_r[op_rc], &valid_span);
                if (st != VELRI_OK) {
                    goto done;
                }
                if (valid_span) {
                    op_rc++;
                }
            }
            for (uint32_t o = 0U; o < n_out; ++o) {
                bool valid_span = false;
                st = compute_operand_span(plan, step->u.op.out_storage_idx[o], &out_v[o],
                                          &op_w[op_wc], &valid_span);
                if (st != VELRI_OK) {
                    goto done;
                }
                if (valid_span) {
                    op_wc++;
                }
            }

            if (batch_head) {
                step->u.op.no_barrier_before = true;
            } else {
                bool hazard = false;
                for (uint32_t i = 0U; i < op_rc && !hazard; ++i) {
                    if (span_conflicts_list(&op_r[i], writes, w_cnt)) {
                        hazard = true;
                    }
                }
                for (uint32_t o = 0U; o < op_wc && !hazard; ++o) {
                    if (span_conflicts_list(&op_w[o], writes, w_cnt) ||
                        span_conflicts_list(&op_w[o], reads, r_cnt)) {
                        hazard = true;
                    }
                }
                if (hazard) {
                    step->u.op.no_barrier_before = false;
                    r_cnt = 0U;
                    w_cnt = 0U;
                } else {
                    step->u.op.no_barrier_before = true;
                    plan->dag_elided_barriers++;
                }
            }

            if (op_rc > 0U) {
                void *nb = nullptr;
                if (!velri_vec_ensure(reads, &nb, &r_cap, r_cnt, op_rc, sizeof(phys_span))) {
                    st = VELRI_ERR_NOMEM;
                    goto done;
                }
                reads = (phys_span *)nb;
                memcpy(&reads[r_cnt], op_r, (size_t)op_rc * sizeof(phys_span));
                r_cnt += op_rc;
            }
            if (op_wc > 0U) {
                void *nb = nullptr;
                if (!velri_vec_ensure(writes, &nb, &w_cap, w_cnt, op_wc, sizeof(phys_span))) {
                    st = VELRI_ERR_NOMEM;
                    goto done;
                }
                writes = (phys_span *)nb;
                memcpy(&writes[w_cnt], op_w, (size_t)op_wc * sizeof(phys_span));
                w_cnt += op_wc;
            }
        }
        s = run_end;
    }

done:
    free(reads);
    free(writes);
    return st;
}
