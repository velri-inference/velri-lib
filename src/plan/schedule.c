#include "plan_internal.h"
#include <stdlib.h>
#include <string.h>

/*
 * Scratch Lifetime Analysis, O(N log N) Liveness-Packed Arena Allocation,
 * Async-Prefetch Lifetime Extension, and Post-Packing DAG Hazard Analysis.
 * Zero hardcoded backend fusion rules live here.
 */

typedef struct {
    size_t start;
    size_t end;
    uint32_t first_step;
    uint32_t last_step;
} placed_interval;

typedef struct {
    uint32_t idx;
    size_t byte_size;
    uint32_t span;
} scratch_cand;

typedef struct {
    velri_device_id device_id;
    velri_arena_kind arena_kind;
    uint32_t owner_key;   /* slab_idx for STATE/WEIGHT; storage_idx for ARENA_NONE; 0 for SCRATCH/IO */
    uint32_t storage_idx; /* Plan storage index for stride-aware subview disjointness */
    const velri_tensor_view *view;
    size_t start;
    size_t end;
} phys_span;

static inline void touch_lifetime(uint32_t idx, uint32_t step, uint32_t *first_use,
                                  uint32_t *last_use) {
    if (step < first_use[idx]) first_use[idx] = step;
    if (step > last_use[idx]) last_use[idx] = step;
}

static void compute_raw_storage_lifetimes(const velri_plan *plan, uint32_t *first_use,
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
            if (step->u.transfer.indices_storage_idx != VELRI_INVALID_ID &&
                step->u.transfer.indices_storage_idx < plan->num_storages) {
                touch_lifetime(step->u.transfer.indices_storage_idx, s, first_use, last_use);
            }
        }
    }
}

typedef struct {
    uint32_t storage_idx;
    const velri_tensor_view *view;
} logical_ref;

static bool logical_ref_conflicts(const logical_ref *a, const logical_ref *b) {
    if (a->storage_idx != b->storage_idx) {
        return false;
    }
    if (a->view && b->view && !velri_tensor_view_overlaps(a->view, b->view)) {
        return false;
    }
    return true;
}

static bool logical_ref_conflicts_list(const logical_ref *ref, const logical_ref *list,
                                       uint32_t count) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (logical_ref_conflicts(ref, &list[i])) {
            return true;
        }
    }
    return false;
}

static void extend_wave_scratch_last_use(const velri_plan *plan, uint32_t w_start, uint32_t w_end,
                                         uint32_t *last_use) {
    for (uint32_t k = w_start; k <= w_end; ++k) {
        const velri_launch_step *step = &plan->steps[k];
        const bool is_reg = step->u.op.is_region;
        const uint32_t n_in =
            is_reg ? step->u.op.region.num_inputs : step->u.op.resolved.num_inputs;
        const uint32_t n_out =
            is_reg ? step->u.op.region.num_outputs : step->u.op.resolved.num_outputs;
        const bool *in_p =
            is_reg ? step->u.op.region.input_present : step->u.op.resolved.input_present;
        for (uint32_t i = 0U; i < n_in; ++i) {
            if (!in_p[i]) {
                continue;
            }
            uint32_t sid = step->u.op.in_storage_idx[i];
            if (sid < plan->num_storages &&
                plan->storages[sid].kind == VELRI_STORAGE_SCRATCH && w_end > last_use[sid]) {
                last_use[sid] = w_end;
            }
        }
        for (uint32_t o = 0U; o < n_out; ++o) {
            uint32_t sid = step->u.op.out_storage_idx[o];
            if (sid < plan->num_storages &&
                plan->storages[sid].kind == VELRI_STORAGE_SCRATCH && w_end > last_use[sid]) {
                last_use[sid] = w_end;
            }
        }
    }
}

/* Partition batched op runs into logical (storage-ID) barrier-free waves and extend each scratch
 * storage's `last_use` to the end of every wave that touches it. Because every storage touched in
 * wave `[w_start..w_end]` then contains `w_end` in `[first_use, last_use]`, arena packing assigns
 * disjoint offsets within the wave and never injects false physical WAR/WAW barriers. */
static velri_status extend_logical_wave_lifetimes(const velri_plan *plan, uint32_t *last_use) {
    logical_ref *reads = nullptr;
    logical_ref *writes = nullptr;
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
        if (plan->ctx->devices[dev].vt->submit_batch == nullptr || run_end - s <= 1U) {
            s = run_end;
            continue;
        }

        uint32_t w_start = s;
        r_cnt = 0U;
        w_cnt = 0U;
        for (uint32_t idx = s; idx < run_end; ++idx) {
            const velri_launch_step *step = &plan->steps[idx];
            const bool is_reg = step->u.op.is_region;
            const velri_resolved_op *op = is_reg ? nullptr : &step->u.op.resolved;
            const velri_resolved_region *reg = is_reg ? &step->u.op.region : nullptr;
            const uint32_t n_in = is_reg ? reg->num_inputs : op->num_inputs;
            const uint32_t n_out = is_reg ? reg->num_outputs : op->num_outputs;
            const bool *in_p = is_reg ? reg->input_present : op->input_present;
            const velri_tensor_view *in_v = is_reg ? reg->inputs : op->inputs;
            const velri_tensor_view *out_v = is_reg ? reg->outputs : op->outputs;

            logical_ref op_r[VELRI_REGION_MAX_INPUTS];
            logical_ref op_w[VELRI_REGION_MAX_OUTPUTS];
            uint32_t op_rc = 0U, op_wc = 0U;
            for (uint32_t i = 0U; i < n_in; ++i) {
                if (!in_p[i]) {
                    continue;
                }
                uint32_t sid = step->u.op.in_storage_idx[i];
                if (sid < plan->num_storages &&
                    plan->storages[sid].kind != VELRI_STORAGE_WEIGHT &&
                    plan->storages[sid].byte_size > 0U) {
                    op_r[op_rc++] = (logical_ref){.storage_idx = sid, .view = &in_v[i]};
                }
            }
            for (uint32_t o = 0U; o < n_out; ++o) {
                uint32_t sid = step->u.op.out_storage_idx[o];
                if (sid < plan->num_storages &&
                    plan->storages[sid].kind != VELRI_STORAGE_WEIGHT &&
                    plan->storages[sid].byte_size > 0U) {
                    op_w[op_wc++] = (logical_ref){.storage_idx = sid, .view = &out_v[o]};
                }
            }

            if (idx > w_start) {
                bool hazard = false;
                for (uint32_t i = 0U; i < op_rc && !hazard; ++i) {
                    if (logical_ref_conflicts_list(&op_r[i], writes, w_cnt)) {
                        hazard = true;
                    }
                }
                for (uint32_t o = 0U; o < op_wc && !hazard; ++o) {
                    if (logical_ref_conflicts_list(&op_w[o], writes, w_cnt) ||
                        logical_ref_conflicts_list(&op_w[o], reads, r_cnt)) {
                        hazard = true;
                    }
                }
                if (hazard) {
                    if (idx - 1U > w_start) {
                        extend_wave_scratch_last_use(plan, w_start, idx - 1U, last_use);
                    }
                    w_start = idx;
                    r_cnt = 0U;
                    w_cnt = 0U;
                }
            }

            if (op_rc > 0U) {
                void *nb = nullptr;
                if (!velri_vec_ensure(reads, &nb, &r_cap, r_cnt, op_rc, sizeof(logical_ref))) {
                    st = VELRI_ERR_NOMEM;
                    goto done;
                }
                reads = (logical_ref *)nb;
                memcpy(&reads[r_cnt], op_r, (size_t)op_rc * sizeof(logical_ref));
                r_cnt += op_rc;
            }
            if (op_wc > 0U) {
                void *nb = nullptr;
                if (!velri_vec_ensure(writes, &nb, &w_cap, w_cnt, op_wc, sizeof(logical_ref))) {
                    st = VELRI_ERR_NOMEM;
                    goto done;
                }
                writes = (logical_ref *)nb;
                memcpy(&writes[w_cnt], op_w, (size_t)op_wc * sizeof(logical_ref));
                w_cnt += op_wc;
            }
        }
        if (run_end - 1U > w_start) {
            extend_wave_scratch_last_use(plan, w_start, run_end - 1U, last_use);
        }
        s = run_end;
    }

done:
    free(reads);
    free(writes);
    return st;
}

static velri_status compute_storage_lifetimes(velri_plan *plan, uint32_t *first_use,
                                              uint32_t *last_use) {
    compute_raw_storage_lifetimes(plan, first_use, last_use);
    velri_status st = extend_logical_wave_lifetimes(plan, last_use);
    if (st != VELRI_OK) {
        return st;
    }
    for (uint32_t s = 0U; s < plan->num_steps; ++s) {
        velri_launch_step *step = &plan->steps[s];
        if (step->kind != VELRI_STEP_OP) {
            /* Double-buffered async weight prefetch: extend next weight shadow lifetime back
             * over the preceding compute batch on `dst_device_id` (walking across consecutive
             * async_prefetch transfers for the same batch) so scratch packing assigns disjoint
             * ping-pong offsets and DMA can overlap compute safely. */
            if (step->u.transfer.async_prefetch && s > 0U) {
                velri_device_id dst_dev = step->u.transfer.dst_device_id;
                const velri_device_entry *dde = &plan->ctx->devices[dst_dev];
                if (dde->vt->wait != nullptr) {
                    uint32_t prev = s;
                    while (prev > 0U && plan->steps[prev - 1U].kind == VELRI_STEP_RAM_TRANSFER &&
                           plan->steps[prev - 1U].u.transfer.async_prefetch &&
                           plan->steps[prev - 1U].u.transfer.dst_device_id == dst_dev) {
                        prev--;
                    }
                    if (prev > 0U && plan->steps[prev - 1U].kind == VELRI_STEP_OP &&
                        plan->steps[prev - 1U].u.op.device_id == dst_dev) {
                        uint32_t bstart = prev - 1U;
                        if (dde->vt->submit_batch != nullptr) {
                            while (bstart > 0U && plan->steps[bstart - 1U].kind == VELRI_STEP_OP &&
                                   plan->steps[bstart - 1U].u.op.device_id == dst_dev) {
                                bstart--;
                            }
                        }
                        uint32_t dst_idx = step->u.transfer.dst_plan_storage_idx;
                        if (plan->storages[dst_idx].kind == VELRI_STORAGE_SCRATCH) {
                            touch_lifetime(dst_idx, bstart, first_use, last_use);
                            step->u.transfer.overlap_prev_batch = true;
                        }
                    }
                }
            }
        }
    }
    return VELRI_OK;
}

static int cmp_scratch_cand_desc(const void *pa, const void *pb) {
    const scratch_cand *a = (const scratch_cand *)pa;
    const scratch_cand *b = (const scratch_cand *)pb;
    if (a->byte_size != b->byte_size) {
        return (a->byte_size > b->byte_size) ? -1 : 1;
    }
    if (a->span != b->span) {
        return (a->span > b->span) ? -1 : 1;
    }
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

static velri_status pack_device_scratch_arena(velri_plan *plan, velri_device_id d,
                                              const uint32_t *first_use, const uint32_t *last_use,
                                              scratch_cand *cands, placed_interval *placed) {
    uint32_t n_cand = 0U;
    for (uint32_t i = 0U; i < plan->num_storages; ++i) {
        const velri_plan_storage *ps = &plan->storages[i];
        if (ps->kind == VELRI_STORAGE_SCRATCH && ps->device_id == d &&
            first_use[i] != UINT32_MAX) {
            cands[n_cand++] = (scratch_cand){
                .idx = i,
                .byte_size = ps->byte_size,
                .span = last_use[i] - first_use[i],
            };
        }
    }

    if (n_cand > 1U) {
        qsort(cands, n_cand, sizeof(*cands), cmp_scratch_cand_desc);
    }

    uint32_t n_placed = 0U;
    size_t base_align = velri_plan_effective_align(plan->ctx, d, 0U);
    size_t max_align = base_align;
    size_t arena_size = 0U;

    /* Maintain `placed[0..n_placed-1]` sorted ascending by `start`. A single forward scan
     * finds the exact lowest conflict-free offset with zero restarts: whenever a time-overlapping
     * interval has `start < cand_end`, advancing `cand = max(cand, align_up(end, align))` keeps
     * `cand >= end` for all earlier time-overlapping intervals, and stopping at the first
     * `cand_end <= placed[p].start` guarantees disjointness from all remaining intervals. */
    for (uint32_t c = 0U; c < n_cand; ++c) {
        uint32_t i = cands[c].idx;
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
        size_t cand_end = sz;
        uint32_t fi = first_use[i];
        uint32_t li = last_use[i];

        for (uint32_t p = 0U; p < n_placed; ++p) {
            if (cand_end <= placed[p].start) {
                break;
            }
            if (li < placed[p].first_step || fi > placed[p].last_step) {
                continue;
            }
            if (placed[p].end > cand) {
                if (velri_align_up_overflow(placed[p].end, align, &cand) ||
                    velri_add_overflow_size(cand, sz, &cand_end)) {
                    return VELRI_ERR_OVERFLOW;
                }
            }
        }

        ps->arena_kind = VELRI_ARENA_SCRATCH;
        ps->arena_offset = cand;

        /* Binary-search sorted insertion position by `start`. */
        uint32_t lo = 0U, hi = n_placed;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1U);
            if (placed[mid].start <= cand) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        if (lo < n_placed) {
            memmove(&placed[lo + 1U], &placed[lo], (size_t)(n_placed - lo) * sizeof(*placed));
        }
        placed[lo] = (placed_interval){
            .start = cand,
            .end = cand_end,
            .first_step = fi,
            .last_step = li,
        };
        n_placed++;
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

    size_t u32_bytes = 0U, cand_bytes = 0U, pi_bytes = 0U;
    if (velri_mul_overflow_size((size_t)ns, sizeof(uint32_t), &u32_bytes) ||
        velri_mul_overflow_size((size_t)ns, sizeof(scratch_cand), &cand_bytes) ||
        velri_mul_overflow_size((size_t)ns, sizeof(placed_interval), &pi_bytes)) {
        return VELRI_ERR_OVERFLOW;
    }

    uint32_t *first_use = (uint32_t *)malloc(u32_bytes);
    uint32_t *last_use = (uint32_t *)malloc(u32_bytes);
    scratch_cand *cands = (scratch_cand *)malloc(cand_bytes);
    placed_interval *placed = (placed_interval *)malloc(pi_bytes);
    if (!first_use || !last_use || !cands || !placed) {
        free(first_use);
        free(last_use);
        free(cands);
        free(placed);
        return VELRI_ERR_NOMEM;
    }

    velri_status st = compute_storage_lifetimes(plan, first_use, last_use);
    for (uint32_t d = 0U; d < plan->ctx->num_devices && st == VELRI_OK; ++d) {
        st = pack_device_scratch_arena(plan, d, first_use, last_use, cands, placed);
    }

    free(first_use);
    free(last_use);
    free(cands);
    free(placed);
    return st;
}

static bool phys_span_overlaps(const phys_span *a, const phys_span *b) {
    if (a->device_id != b->device_id || a->arena_kind != b->arena_kind ||
        a->owner_key != b->owner_key || !(a->start < b->end && b->start < a->end)) {
        return false;
    }
    /* Refine same-storage subviews with stride-aware 2D/3D column disjointness (e.g. RoPE Q & K). */
    if (a->storage_idx == b->storage_idx && a->view && b->view &&
        !velri_tensor_view_overlaps(a->view, b->view)) {
        return false;
    }
    return true;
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
    if (ps->arena_kind == VELRI_ARENA_NONE) {
        out->owner_key = storage_idx;
    } else if (ps->arena_kind == VELRI_ARENA_STATE || ps->arena_kind == VELRI_ARENA_WEIGHT) {
        out->owner_key = ps->slab_idx;
    } else {
        out->owner_key = 0U;
    }
    out->storage_idx = storage_idx;
    out->view = view;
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

    uint32_t *first_use = nullptr;
    uint32_t *last_use = nullptr;
    if (plan->num_storages > 0U) {
        size_t u32_bytes = 0U;
        if (velri_mul_overflow_size((size_t)plan->num_storages, sizeof(uint32_t), &u32_bytes)) {
            return VELRI_ERR_OVERFLOW;
        }
        first_use = (uint32_t *)malloc(u32_bytes);
        last_use = (uint32_t *)malloc(u32_bytes);
        if (!first_use || !last_use) {
            free(first_use);
            free(last_use);
            return VELRI_ERR_NOMEM;
        }
        compute_raw_storage_lifetimes(plan, first_use, last_use);
    }

    /* One reader job per run. Fence its late inputs at the earliest use,
     * before capture and dead-output analysis. A transfer may be hoisted
     * into the preceding submit, so transfer-first inputs stay eager. */
    plan->transfer_staging_bytes = plan->ram_staging_bytes;
    plan->stream_wait_step = UINT32_MAX;
    for (uint32_t i = 0; i < plan->num_user_storages; ++i) {
        velri_plan_storage *ps = &plan->storages[i];
        if (!(ps->flags & VELRI_STORAGE_FLAG_STREAM_INPUT)) continue;
        /* Streamed input destinations stay live during DMA staging. */
        if (velri_align_up_overflow(plan->ram_staging_bytes, 64U, &ps->stream_offset) ||
            velri_add_overflow_size(ps->stream_offset, ps->byte_size, &plan->ram_staging_bytes)) {
            free(first_use);
            free(last_use);
            return VELRI_ERR_OVERFLOW;
        }
        ++plan->stream_count;
        uint32_t at = first_use[i];
        if (at && at < plan->num_steps && plan->steps[at].kind == VELRI_STEP_OP) {
            ps->deferred_input = true;
            if (at < plan->stream_wait_step) plan->stream_wait_step = at;
        }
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
        while (run_end < plan->num_steps && run_end != plan->stream_wait_step &&
               plan->steps[run_end].kind == VELRI_STEP_OP &&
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
        uint32_t bstart = s;
        uint32_t bend = run_end;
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
                bstart = idx;
                bend = idx + batch_len;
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
                if (velri_region_is_dynamic_seq(reg) && reg->inputs[0].dims[0] != 1U) {
                    batch->static_t1 = false;
                }
            } else if (velri_op_is_dynamic_seq(op) && velri_op_static_rows(op) != 1U) {
                batch->static_t1 = false;
            }

            uint32_t dead_mask = 0U;
            if (first_use && last_use) {
                for (uint32_t o = 0U; o < n_out && o < 32U; ++o) {
                    uint32_t sid = step->u.op.out_storage_idx[o];
                    if (sid < plan->num_storages &&
                        plan->storages[sid].kind == VELRI_STORAGE_SCRATCH &&
                        first_use[sid] >= bstart && last_use[sid] < bend) {
                        dead_mask |= (1U << o);
                    }
                }
            }
            step->u.op.dead_outputs_mask = dead_mask;

            if (!batched) {
                step->u.op.no_barrier_before = true;
                continue;
            }

            phys_span op_r[VELRI_REGION_MAX_INPUTS];
            phys_span op_w[VELRI_REGION_MAX_OUTPUTS];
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

    /* Record the step cutoff right after the final VELRI_STORAGE_STATE write/transfer so
     * callers passing `skip_outputs = true` (e.g. intermediate prefill chunks) skip the
     * post-state output tail (last-layer post-attn MLP, final norm, LM head, D2H logits). */
    bool has_state_write = false;
    uint32_t last_state_step = 0U;
    for (uint32_t idx = 0U; idx < plan->num_steps; ++idx) {
        const velri_launch_step *step = &plan->steps[idx];
        if (step->kind == VELRI_STEP_RAM_TRANSFER) {
            uint32_t dst_idx = step->u.transfer.dst_plan_storage_idx;
            if (dst_idx < plan->num_storages &&
                plan->storages[dst_idx].kind == VELRI_STORAGE_STATE) {
                has_state_write = true;
                last_state_step = idx;
            }
            continue;
        }
        uint32_t n_out = step->u.op.is_region ? step->u.op.region.num_outputs
                                              : step->u.op.resolved.num_outputs;
        for (uint32_t o = 0U; o < n_out; ++o) {
            uint32_t dst_idx = step->u.op.out_storage_idx[o];
            if (dst_idx < plan->num_storages &&
                plan->storages[dst_idx].kind == VELRI_STORAGE_STATE) {
                has_state_write = true;
                last_state_step = idx;
            }
        }
    }
    plan->state_end_step = has_state_write ? (last_state_step + 1U) : plan->num_steps;

done:
    free(first_use);
    free(last_use);
    free(reads);
    free(writes);
    return st;
}
