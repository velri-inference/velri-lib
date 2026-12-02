#include "plan_internal.h"
#include <stdlib.h>
#include <string.h>

/*
 * Graph-to-Launch-Step Lowering, Access-Aware Slice Transfers, Zero-Copy Host UVA Selection,
 * Cross-Device Coherence Tracking, Short-Horizon Offloaded Weight Shadow Cache, and
 * Pre-Scratch Region Collapsing.
 */

typedef struct {
    uint32_t *owner_idx;
    velri_device_id *owner_dev;
    uint32_t *valid_copy; /* [num_user_storages * VELRI_MAX_DEVICES] */
} coherence_state;

/* Per-user-storage static access summary computed once before lowering. */
typedef struct {
    /* Dynamic axis-0 row slicing (INPUT / OUTPUT / SCRATCH). */
    bool dyn_touched;
    bool dyn_eligible;
    size_t dyn_row_bytes;
    size_t dyn_max_rows;

    /* Token-major KV cache state slicing (VELRI_STORAGE_STATE). */
    bool kv_written;
    bool kv_eligible;
    size_t kv_token_bytes;
    size_t kv_phys_cap;
    uint32_t kv_logical_max_ctx;
    uint32_t kv_static_rows;
    bool kv_ring;
    bool kv_is_dyn;

    /* Cross-device non-host accelerator consumers for zero-copy UVA selection. */
    uint32_t acc_mask;
    uint32_t high_reuse_acc_mask;
    uint32_t dense_scan_acc_mask;
} storage_access_meta;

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

static size_t device_hard_limit(const velri_device_caps *caps) {
    size_t lim = SIZE_MAX;
    if (caps->max_alloc_bytes > 0U && caps->max_alloc_bytes < lim) {
        lim = caps->max_alloc_bytes;
    }
    if (caps->max_buffer_bytes > 0U && caps->max_buffer_bytes < lim) {
        lim = caps->max_buffer_bytes;
    }
    return lim;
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

static void record_dyn_row_view(const velri_plan *plan, storage_access_meta *meta,
                                const velri_tensor_view *v, bool is_dyn_op, size_t op_static_rows) {
    velri_storage_id sid = v->storage_id;
    if (sid >= plan->num_user_storages) {
        return;
    }
    const velri_plan_storage *ps = &plan->storages[sid];
    if (ps->kind != VELRI_STORAGE_INPUT && ps->kind != VELRI_STORAGE_OUTPUT &&
        ps->kind != VELRI_STORAGE_SCRATCH) {
        return;
    }
    storage_access_meta *m = &meta[sid];
    if (!m->dyn_touched) {
        m->dyn_touched = true;
        m->dyn_eligible = true;
    }
    if (!m->dyn_eligible) {
        return;
    }
    size_t elem_bytes = velri_dtype_bytes(v->dtype);
    size_t row_bytes = 0U, total_bytes = 0U;
    if (!is_dyn_op || elem_bytes == 0U || v->rank == 0U || v->dims[0] <= 1U ||
        v->dims[0] != op_static_rows ||
        velri_mul_overflow_size(elem_bytes, v->strides[0], &row_bytes) || row_bytes == 0U ||
        v->byte_offset >= row_bytes ||
        velri_mul_overflow_size(v->dims[0], row_bytes, &total_bytes) ||
        total_bytes != ps->byte_size) {
        m->dyn_eligible = false;
        return;
    }
    if (m->dyn_row_bytes == 0U) {
        m->dyn_row_bytes = row_bytes;
        m->dyn_max_rows = v->dims[0];
    } else if (m->dyn_row_bytes != row_bytes || m->dyn_max_rows != v->dims[0]) {
        m->dyn_eligible = false;
    }
}

static void record_kv_state_view(const velri_plan *plan, storage_access_meta *meta,
                                 const velri_tensor_view *v, bool is_kv_op, bool is_kv_write,
                                 uint32_t logical_max_ctx, bool ring_kv, uint32_t static_rows,
                                 bool is_dyn) {
    velri_storage_id sid = v->storage_id;
    if (sid >= plan->num_user_storages) {
        return;
    }
    const velri_plan_storage *ps = &plan->storages[sid];
    if (ps->kind != VELRI_STORAGE_STATE) {
        return;
    }
    storage_access_meta *m = &meta[sid];
    if (!is_kv_op) {
        m->kv_eligible = false;
        return;
    }
    size_t elem_bytes = velri_dtype_bytes(v->dtype);
    size_t tok_bytes = 0U, total_bytes = 0U;
    if (elem_bytes == 0U || v->rank != 3U || v->byte_offset != 0U || v->dims[0] == 0U ||
        velri_mul_overflow_size(elem_bytes, v->strides[0], &tok_bytes) || tok_bytes == 0U ||
        velri_mul_overflow_size(v->dims[0], tok_bytes, &total_bytes) ||
        total_bytes != ps->byte_size) {
        m->kv_eligible = false;
        return;
    }
    if (m->kv_token_bytes == 0U) {
        m->kv_token_bytes = tok_bytes;
        m->kv_phys_cap = v->dims[0];
        m->kv_logical_max_ctx = logical_max_ctx ? logical_max_ctx : (uint32_t)v->dims[0];
        m->kv_ring = ring_kv;
        m->kv_static_rows = static_rows;
        m->kv_is_dyn = is_dyn;
    } else if (m->kv_token_bytes != tok_bytes || m->kv_phys_cap != v->dims[0] ||
               m->kv_ring != ring_kv || m->kv_static_rows != static_rows ||
               m->kv_is_dyn != is_dyn) {
        m->kv_eligible = false;
        return;
    }
    if (is_kv_write) {
        m->kv_written = true;
    }
}

static void record_acc_use(const velri_plan *plan, storage_access_meta *meta, velri_storage_id sid,
                           velri_device_id exec_dev, bool high_reuse, bool dense_scan) {
    if (sid >= plan->num_user_storages || exec_dev >= plan->ctx->num_devices) {
        return;
    }
    const velri_plan_storage *ps = &plan->storages[sid];
    if (ps->device_id == exec_dev) {
        return;
    }
    if (!plan->ctx->devices[ps->device_id].caps.is_host_memory ||
        plan->ctx->devices[exec_dev].caps.is_host_memory) {
        return;
    }
    if (exec_dev < 32U) {
        meta[sid].acc_mask |= (1U << exec_dev);
        if (high_reuse) {
            meta[sid].high_reuse_acc_mask |= (1U << exec_dev);
        }
        if (dense_scan) {
            meta[sid].dense_scan_acc_mask |= (1U << exec_dev);
        }
    }
}

/* Pre-analyze storage access patterns to classify dynamic-row IO/scratch, token-major KV caches,
 * and zero-copy UVA host STATE / WEIGHT eligibility before lowering emits transfers. */
static velri_status analyze_storage_accesses(velri_plan *plan, const velri_graph *graph,
                                             bool allow_cpu_fallback,
                                             storage_access_meta **out_meta) {
    *out_meta = nullptr;
    if (graph->num_storages == 0U) {
        return VELRI_OK;
    }
    storage_access_meta *meta =
        (storage_access_meta *)calloc(graph->num_storages, sizeof(*meta));
    if (!meta) {
        return VELRI_ERR_NOMEM;
    }
    for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
        if (plan->storages[sid].kind == VELRI_STORAGE_STATE) {
            meta[sid].kv_eligible = true;
        }
    }

    velri_context *ctx = plan->ctx;
    uint32_t reg_idx = 0U;
    for (uint32_t n = 0U; n < graph->num_nodes; ++n) {
        while (reg_idx < graph->num_regions && graph->regions[reg_idx].last_node < n) {
            reg_idx++;
        }
        if (reg_idx < graph->num_regions && graph->regions[reg_idx].first_node == n) {
            const velri_graph_region *reg = &graph->regions[reg_idx];
            velri_device_id rdev = graph->nodes[reg->first_node].device_id;
            bool same_dev = (rdev < ctx->num_devices);
            for (uint32_t k = reg->first_node + 1U; same_dev && k <= reg->last_node; ++k) {
                if (graph->nodes[k].device_id != rdev) {
                    same_dev = false;
                }
            }
            if (same_dev && ctx->devices[rdev].vt->prepare_region != nullptr) {
                velri_resolved_region rr;
                velri_graph_resolve_region(graph, reg, &rr);
                velri_status qst = ctx->devices[rdev].vt->query_region
                                       ? ctx->devices[rdev].vt->query_region(ctx->devices[rdev].dev,
                                                                             &rr)
                                       : velri_region_validate(&rr);
                if (qst == VELRI_OK && rr.kind == VELRI_REGION_SDPA) {
                    size_t static_rows = rr.inputs[0].dims[0];
                    uint32_t lmax = (uint32_t)velri_region_sdpa_logical_max_ctx(&rr);
                    bool ring = rr.raw.attr.sdpa.ring_kv;
                    for (uint32_t i = 0U; i < rr.num_inputs; ++i) {
                        if (rr.input_present[i]) {
                            record_dyn_row_view(plan, meta, &rr.inputs[i], true, static_rows);
                            record_acc_use(plan, meta, rr.inputs[i].storage_id, rdev, false, false);
                        }
                    }
                    record_dyn_row_view(plan, meta, &rr.outputs[0], true, static_rows);
                    record_acc_use(plan, meta, rr.outputs[0].storage_id, rdev, false, false);
                    for (uint32_t o = 1U; o < rr.num_outputs; ++o) {
                        record_kv_state_view(plan, meta, &rr.outputs[o], true, true, lmax, ring,
                                             (uint32_t)static_rows, true);
                        record_acc_use(plan, meta, rr.outputs[o].storage_id, rdev, false, false);
                    }
                    n = reg->last_node;
                    reg_idx++;
                    continue;
                }
            }
        }

        const velri_graph_node *node = &graph->nodes[n];
        velri_resolved_op op;
        velri_graph_resolve_node(graph, &node->desc, &op);
        if (op.kind == VELRI_OP_CUSTOM) {
            op.ext_op = velri_context_get_ext_op(ctx, op.raw.attr.custom.ext_op_id);
        }
        velri_device_id exec_dev = node->device_id;
        if (exec_dev < ctx->num_devices) {
            velri_device_id sel = exec_dev;
            if (select_node_device(ctx, &op, exec_dev, allow_cpu_fallback, &sel) == VELRI_OK) {
                exec_dev = sel;
            }
        }
        bool is_dyn = velri_op_is_dynamic_seq(&op);
        size_t srows = velri_op_static_rows(&op);
        bool dense_w_op = (op.kind == VELRI_OP_LINEAR || op.kind == VELRI_OP_BATCHED_MATMUL ||
                           op.kind == VELRI_OP_CUSTOM);
        bool high_reuse_w = (srows > 1U) && dense_w_op;

        for (uint32_t i = 0U; i < op.num_inputs; ++i) {
            if (!op.input_present[i]) {
                continue;
            }
            const velri_tensor_view *iv = &op.inputs[i];
            record_dyn_row_view(plan, meta, iv, is_dyn, srows);
            bool is_kv_read = (op.kind == VELRI_OP_BATCHED_MATMUL && i == 1U &&
                               op.raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D &&
                               op.raw.attr.batched_matmul.dynamic_kv);
            record_kv_state_view(plan, meta, iv, is_kv_read, false,
                                 is_kv_read ? (uint32_t)velri_op_kv_logical_max_ctx(&op) : 0U,
                                 is_kv_read ? op.raw.attr.batched_matmul.ring_kv : false,
                                 (uint32_t)srows, is_dyn);
            bool is_weight_mat = (op.kind == VELRI_OP_LINEAR && i == 1U) ||
                                 (op.kind == VELRI_OP_BATCHED_MATMUL && i == 1U) ||
                                 (op.kind == VELRI_OP_CUSTOM);
            record_acc_use(plan, meta, iv->storage_id, exec_dev, high_reuse_w && is_weight_mat,
                           dense_w_op && is_weight_mat);
        }
        for (uint32_t o = 0U; o < op.num_outputs; ++o) {
            const velri_tensor_view *ov = &op.outputs[o];
            record_dyn_row_view(plan, meta, ov, is_dyn, srows);
            bool is_kv_wr = (op.kind == VELRI_OP_SLICE_WRITE && o == 0U);
            record_kv_state_view(plan, meta, ov, is_kv_wr, is_kv_wr,
                                 is_kv_wr ? (uint32_t)velri_op_kv_logical_max_ctx(&op) : 0U,
                                 is_kv_wr ? op.raw.attr.slice_write.ring_wrap : false,
                                 (uint32_t)srows, is_dyn);
            record_acc_use(plan, meta, ov->storage_id, exec_dev, false, false);
        }
    }

    /* Commit dynamic-row metadata & select zero-copy UVA peers within accelerator budgets. */
    size_t uva_used[VELRI_MAX_DEVICES];
    memset(uva_used, 0, sizeof(uva_used));

    for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
        velri_plan_storage *ps = &plan->storages[sid];
        storage_access_meta *m = &meta[sid];
        if (m->dyn_touched && m->dyn_eligible && m->dyn_row_bytes > 0U) {
            ps->dyn_row_bytes = m->dyn_row_bytes;
            ps->dyn_max_rows = m->dyn_max_rows;
        }
        if (!m->kv_written) {
            m->kv_eligible = false;
        }

        /* Pass 1: Host STATE storages shared with a single direct-host-access accelerator. */
        if (ps->kind == VELRI_STORAGE_STATE && ps->byte_size > 0U &&
            ctx->devices[ps->device_id].caps.is_host_memory && m->acc_mask != 0U &&
            (m->acc_mask & (m->acc_mask - 1U)) == 0U) {
            velri_device_id acc = 0U;
            while (((m->acc_mask >> acc) & 1U) == 0U) {
                acc++;
            }
            const velri_device_entry *ade = &ctx->devices[acc];
            if (ade->caps.supports_direct_host_access && ade->vt->alloc_shared_host != nullptr) {
                size_t align = velri_plan_effective_align(ctx, acc, ps->align);
                size_t aligned_sz = 0U, next_used = 0U;
                size_t hlim = device_hard_limit(&ade->caps);
                size_t budget = ade->caps.direct_host_budget_bytes;
                if (!velri_align_up_overflow(ps->byte_size, align, &aligned_sz) &&
                    aligned_sz <= hlim &&
                    !velri_add_overflow_size(uva_used[acc], aligned_sz, &next_used) &&
                    (budget == 0U || next_used <= budget)) {
                    ps->uva_peer_dev = acc;
                    uva_used[acc] = next_used;
                }
            }
        }
    }

    /* Pass 2a: Direct-shader UVA for UMA, sparse (GATHER/ROPE/NORM), or small (<= 256 KiB)
     * low-reuse host WEIGHTs. Large dense weights (> 256 KiB) on discrete async-DMA devices
     * stream via hardware copy-engine DMA into VRAM scratch (Pass 2b) to achieve full PCIe
     * bandwidth instead of SM PCIe read-tag saturation. */
    const size_t k_discrete_dma_min_bytes = 256U * 1024U;
    for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
        velri_plan_storage *ps = &plan->storages[sid];
        const storage_access_meta *m = &meta[sid];
        if (ps->kind != VELRI_STORAGE_WEIGHT || ps->byte_size == 0U ||
            !ctx->devices[ps->device_id].caps.is_host_memory || m->acc_mask == 0U) {
            continue;
        }
        for (uint32_t acc = 0U; acc < ctx->num_devices && acc < 32U; ++acc) {
            if (((m->acc_mask >> acc) & 1U) == 0U ||
                ((m->high_reuse_acc_mask >> acc) & 1U) != 0U) {
                continue;
            }
            const velri_device_entry *ade = &ctx->devices[acc];
            bool is_dense_scan = ((m->dense_scan_acc_mask >> acc) & 1U) != 0U;
            if (!ade->caps.is_uma && ade->caps.supports_async_transfer && is_dense_scan &&
                ps->byte_size > k_discrete_dma_min_bytes) {
                continue;
            }
            if (!ade->caps.supports_direct_host_access ||
                (!ade->vt->import_host_ptr && !ade->vt->alloc_shared_host)) {
                continue;
            }
            size_t page_a = (ade->caps.supports_host_ptr_import && ade->caps.host_ptr_import_align)
                                ? ade->caps.host_ptr_import_align
                                : velri_plan_effective_align(ctx, acc, ps->align);
            size_t padded = 0U, need_sz = 0U, next_used = 0U;
            size_t hlim = device_hard_limit(&ade->caps);
            size_t budget = ade->caps.direct_host_budget_bytes;
            if (!velri_add_overflow_size(ps->byte_size, page_a, &padded) &&
                !velri_align_up_overflow(padded, page_a, &need_sz) && need_sz <= hlim &&
                !velri_add_overflow_size(uva_used[acc], need_sz, &next_used) &&
                (budget == 0U || next_used <= budget)) {
                ps->uva_peer_mask |= (1U << acc);
                uva_used[acc] = next_used;
            }
        }
    }

    /* Pass 2b: Opportunistic zero-copy UVA host-pointer import for streamed dense WEIGHTs on
     * discrete async-DMA accelerators (avoids CPU staging memcpy without duplicating RAM). */
    for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
        velri_plan_storage *ps = &plan->storages[sid];
        const storage_access_meta *m = &meta[sid];
        if (ps->kind != VELRI_STORAGE_WEIGHT || ps->byte_size == 0U ||
            !ctx->devices[ps->device_id].caps.is_host_memory || m->acc_mask == 0U) {
            continue;
        }
        for (uint32_t acc = 0U; acc < ctx->num_devices && acc < 32U; ++acc) {
            if (((m->acc_mask >> acc) & 1U) == 0U || ((ps->uva_peer_mask >> acc) & 1U) != 0U) {
                continue;
            }
            const velri_device_entry *ade = &ctx->devices[acc];
            if (ade->caps.is_uma || !ade->caps.supports_async_transfer ||
                !ade->caps.supports_host_ptr_import || !ade->vt->import_host_ptr ||
                !ade->vt->copy_uva_to_device_async) {
                continue;
            }
            size_t page_a = ade->caps.host_ptr_import_align
                                ? ade->caps.host_ptr_import_align
                                : velri_plan_effective_align(ctx, acc, ps->align);
            size_t padded = 0U, need_sz = 0U, next_used = 0U;
            size_t hlim = device_hard_limit(&ade->caps);
            size_t budget = ade->caps.direct_host_budget_bytes;
            if (!velri_add_overflow_size(ps->byte_size, page_a, &padded) &&
                !velri_align_up_overflow(padded, page_a, &need_sz) && need_sz <= hlim &&
                !velri_add_overflow_size(uva_used[acc], need_sz, &next_used) &&
                (budget == 0U || next_used <= budget)) {
                ps->dma_uva_peer_mask |= (1U << acc);
                uva_used[acc] = next_used;
            }
        }
    }

    *out_meta = meta;
    return VELRI_OK;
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
        const velri_plan_storage *ps = &plan->storages[i];
        cs->owner_idx[i] = i;
        cs->owner_dev[i] = sd->device_id;
        for (uint32_t d = 0U; d < VELRI_MAX_DEVICES; ++d) {
            *coherence_slot(cs, i, d) = UINT32_MAX;
        }
        *coherence_slot(cs, i, sd->device_id) = i;
        if (ps->kind == VELRI_STORAGE_STATE && ps->uva_peer_dev != VELRI_INVALID_ID) {
            *coherence_slot(cs, i, ps->uva_peer_dev) = i;
        }
        if (ps->kind == VELRI_STORAGE_WEIGHT && ps->uva_peer_mask != 0U) {
            for (uint32_t d = 0U; d < plan->ctx->num_devices && d < 32U; ++d) {
                if ((ps->uva_peer_mask & (1U << d)) != 0U) {
                    *coherence_slot(cs, i, d) = i;
                }
            }
        }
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
    ps->uva_peer_dev = VELRI_INVALID_ID;
    *out_idx = idx;
    return VELRI_OK;
}

typedef struct {
    velri_transfer_slice_kind slice_kind;
    size_t row_bytes;
    size_t max_rows;
    uint32_t sliding_window;
    uint32_t logical_max_ctx;
    uint32_t kv_static_rows;
    uint32_t indices_storage_idx;
    size_t indices_byte_offset;
    size_t static_pos_offset;
    bool ring_kv;
    bool is_dynamic_seq;
    bool async_prefetch;
} transfer_slice_spec;

static velri_status emit_ram_transfer(velri_plan_builder *pb, velri_device_id src_dev,
                                      uint32_t src_idx, velri_device_id dst_dev, uint32_t dst_idx,
                                      size_t byte_size, const transfer_slice_spec *spec) {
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
    step->u.transfer.indices_storage_idx = VELRI_INVALID_ID;
    if (spec) {
        step->u.transfer.slice_kind = spec->slice_kind;
        step->u.transfer.row_bytes = spec->row_bytes;
        step->u.transfer.max_rows = spec->max_rows;
        step->u.transfer.sliding_window = spec->sliding_window;
        step->u.transfer.logical_max_ctx = spec->logical_max_ctx;
        step->u.transfer.kv_static_rows = spec->kv_static_rows;
        step->u.transfer.indices_storage_idx = spec->indices_storage_idx;
        step->u.transfer.indices_byte_offset = spec->indices_byte_offset;
        step->u.transfer.static_pos_offset = spec->static_pos_offset;
        step->u.transfer.ring_kv = spec->ring_kv;
        step->u.transfer.is_dynamic_seq = spec->is_dynamic_seq;
        step->u.transfer.async_prefetch = spec->async_prefetch;
    }

    const velri_context *ctx = pb->plan->ctx;
    bool src_host = ctx->devices[src_dev].caps.is_host_memory;
    bool dst_host = ctx->devices[dst_dev].caps.is_host_memory;
    if (!src_host && !dst_host && byte_size > 0U) {
        size_t need = (byte_size > VELRI_RAM_STAGING_CAP_BYTES) ? VELRI_RAM_STAGING_CAP_BYTES
                                                                : byte_size;
        if (need > pb->plan->ram_staging_bytes) {
            pb->plan->ram_staging_bytes = need;
        }
    }
    return VELRI_OK;
}

static transfer_slice_spec make_default_slice_spec(const velri_plan *plan, velri_storage_id sid,
                                                   velri_device_id src_dev,
                                                   velri_device_id dst_dev) {
    transfer_slice_spec sp;
    memset(&sp, 0, sizeof(sp));
    sp.indices_storage_idx = VELRI_INVALID_ID;
    const velri_plan_storage *ps = &plan->storages[sid];
    if (ps->dyn_row_bytes > 0U && ps->dyn_max_rows > 1U) {
        sp.slice_kind = VELRI_XFER_DYNAMIC_ROWS;
        sp.row_bytes = ps->dyn_row_bytes;
        sp.max_rows = ps->dyn_max_rows;
        sp.is_dynamic_seq = true;
    } else if (ps->kind == VELRI_STORAGE_WEIGHT &&
               plan->ctx->devices[src_dev].caps.is_host_memory &&
               plan->ctx->devices[dst_dev].caps.supports_async_transfer &&
               (plan->ctx->devices[dst_dev].vt->copy_from_ram_async != nullptr ||
                plan->ctx->devices[dst_dev].vt->copy_uva_to_device_async != nullptr)) {
        sp.async_prefetch = true;
    }
    return sp;
}

static velri_status lower_resolve_inputs(velri_plan_builder *pb, coherence_state *cs,
                                         const weight_shadow_cache *wcache,
                                         const velri_resolved_op *op, uint32_t num_inputs,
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
        const bool is_gather_table = (op != nullptr && op->kind == VELRI_OP_GATHER && i == 0U &&
                                      plan->storages[sid].kind == VELRI_STORAGE_WEIGHT);
        if (use_idx == UINT32_MAX && plan->storages[sid].kind == VELRI_STORAGE_WEIGHT &&
            !is_gather_table) {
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
            transfer_slice_spec sp =
                make_default_slice_spec(plan, sid, cs->owner_dev[sid], chosen_dev);
            if (is_gather_table && inputs[0].rank == 2U && inputs[0].byte_offset == 0U) {
                size_t eb = velri_dtype_bytes(inputs[0].dtype);
                size_t rb = 0U;
                if (eb > 0U && !velri_mul_overflow_size(eb, inputs[0].strides[0], &rb) &&
                    rb > 0U) {
                    sp.row_bytes = rb;
                    sp.max_rows = inputs[0].dims[0];
                    sp.kv_static_rows = (uint32_t)op->outputs[0].dims[0];
                    sp.is_dynamic_seq = velri_op_is_dynamic_seq(op);
                    sp.async_prefetch = false;
                    if (velri_op_gather_has_indices(op)) {
                        sp.slice_kind = VELRI_XFER_INDEXED_GATHER;
                        sp.indices_storage_idx = op->inputs[1].storage_id;
                        sp.indices_byte_offset = op->inputs[1].byte_offset;
                    } else {
                        sp.slice_kind = VELRI_XFER_POS_SLICE_GATHER;
                        sp.static_pos_offset = op->raw.attr.gather.pos_offset;
                    }
                }
            }
            st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid], chosen_dev, use_idx,
                                   plan->storages[sid].byte_size, &sp);
            if (st != VELRI_OK) {
                return st;
            }
            if (return_home) {
                *coherence_slot(cs, sid, chosen_dev) = sid;
                cs->owner_dev[sid] = chosen_dev;
                cs->owner_idx[sid] = sid;
            } else if (sk != VELRI_STORAGE_WEIGHT) {
                *coherence_slot(cs, sid, chosen_dev) = use_idx;
            } else if (!is_gather_table) {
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
                                          const storage_access_meta *meta, uint32_t num_outputs,
                                          const velri_tensor_view *outputs, bool is_region,
                                          bool is_dynamic_seq, velri_op_kind op_kind,
                                          velri_region_kind region_kind, uint32_t sdpa_sw,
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
                    transfer_slice_spec sp =
                        make_default_slice_spec(plan, sid, cs->owner_dev[sid], chosen_dev);
                    if (meta && sid < plan->num_user_storages && meta[sid].kv_eligible) {
                        sp.slice_kind = VELRI_XFER_KV_ACTIVE_READ;
                        sp.row_bytes = meta[sid].kv_token_bytes;
                        sp.max_rows = meta[sid].kv_phys_cap;
                        sp.logical_max_ctx = meta[sid].kv_logical_max_ctx;
                        sp.kv_static_rows = meta[sid].kv_static_rows;
                        sp.ring_kv = meta[sid].kv_ring;
                        sp.is_dynamic_seq = meta[sid].kv_is_dyn;
                        /* Only prune pre-window history for lowered SDPA regions (un-lowered
                         * BMM_SEQ_NN multiplies 0.0 * V_cache[j], unsafe if shadow holds NaN). */
                        sp.sliding_window = is_region ? sdpa_sw : 0U;
                    }
                    velri_status st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid],
                                                        chosen_dev, dst_idx,
                                                        plan->storages[sid].byte_size, &sp);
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

static velri_status emit_flush_storage(velri_plan_builder *pb, coherence_state *cs,
                                       const storage_access_meta *meta, velri_storage_id sid) {
    velri_plan *plan = pb->plan;
    velri_device_id home_dev = plan->storages[sid].device_id;
    transfer_slice_spec sp =
        make_default_slice_spec(plan, sid, cs->owner_dev[sid], home_dev);
    if (meta && sid < plan->num_user_storages && meta[sid].kv_eligible) {
        sp.slice_kind = VELRI_XFER_KV_APPEND_WRITE;
        sp.row_bytes = meta[sid].kv_token_bytes;
        sp.max_rows = meta[sid].kv_phys_cap;
        sp.logical_max_ctx = meta[sid].kv_logical_max_ctx;
        sp.kv_static_rows = meta[sid].kv_static_rows;
        sp.ring_kv = meta[sid].kv_ring;
        sp.is_dynamic_seq = meta[sid].kv_is_dyn;
    }
    velri_status st = emit_ram_transfer(pb, cs->owner_dev[sid], cs->owner_idx[sid], home_dev, sid,
                                        plan->storages[sid].byte_size, &sp);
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

static velri_status maybe_flush_offloaded_storage(velri_plan_builder *pb, coherence_state *cs,
                                                  const storage_access_meta *meta,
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
    return emit_flush_storage(pb, cs, meta, sid);
}

/* Unified lowering tail shared by single MatOp nodes and collapsed semantic regions. */
static velri_status lower_step_common(velri_plan_builder *pb, coherence_state *cs,
                                      const storage_access_meta *meta, weight_shadow_cache *wcache,
                                      velri_device_id chosen_dev, const velri_resolved_op *op,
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

    velri_status st = lower_resolve_inputs(pb, cs, wcache, op, n_in, in_present, in_views,
                                           chosen_dev, in_storage_idx, &cur_w);
    if (st == VELRI_OK) {
        const bool is_dynamic_seq = is_reg ? true : velri_op_is_dynamic_seq(op);
        const uint32_t sdpa_sw =
            (is_reg && reg->kind == VELRI_REGION_SDPA) ? reg->raw.attr.sdpa.sliding_window : 0U;
        st = lower_resolve_outputs(pb, cs, meta, n_out, out_views, is_reg, is_dynamic_seq,
                                   is_reg ? VELRI_OP_LINEAR : op->kind,
                                   is_reg ? reg->kind : VELRI_REGION_SDPA, sdpa_sw, chosen_dev,
                                   out_sids, out_storage_idx);
    }
    if (st != VELRI_OK) {
        if (prepared && de->vt->destroy_prepared_op) {
            de->vt->destroy_prepared_op(de->dev, prepared);
        }
        return st;
    }

    for (uint32_t o = 0U; o < n_out; ++o) {
        velri_storage_id sid = out_sids[o];
        const velri_plan_storage *ps = &plan->storages[sid];
        if (ps->kind == VELRI_STORAGE_STATE && ps->uva_peer_dev != VELRI_INVALID_ID &&
            (chosen_dev == ps->device_id || chosen_dev == ps->uva_peer_dev)) {
            for (uint32_t d = 0U; d < VELRI_MAX_DEVICES; ++d) {
                *coherence_slot(cs, sid, d) = UINT32_MAX;
            }
            *coherence_slot(cs, sid, ps->device_id) = sid;
            *coherence_slot(cs, sid, ps->uva_peer_dev) = sid;
            cs->owner_dev[sid] = ps->device_id;
            cs->owner_idx[sid] = sid;
            continue;
        }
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
        st = maybe_flush_offloaded_storage(pb, cs, meta, out_sids[o], first_node, last_node,
                                           last_node_for_storage);
        if (st != VELRI_OK) {
            return st;
        }
    }
    for (uint32_t i = 0U; i < n_in; ++i) {
        if (!in_present[i]) {
            continue;
        }
        st = maybe_flush_offloaded_storage(pb, cs, meta, in_views[i].storage_id, first_node,
                                           last_node, last_node_for_storage);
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
                                     const storage_access_meta *meta,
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
    if (!pb->plan->dry_run && de->vt->prepare_op) {
        st = de->vt->prepare_op(de->dev, &resolved, &prepared);
        if (st != VELRI_OK) {
            return st;
        }
    }
    return lower_step_common(pb, cs, meta, wcache, chosen_dev, &resolved, nullptr, prepared,
                             node_idx, node_idx, last_node_for_storage);
}

static velri_status try_lower_graph_region(velri_plan_builder *pb, const velri_graph *graph,
                                           const velri_graph_region *reg,
                                           const uint32_t *last_node_for_storage,
                                           coherence_state *cs, const storage_access_meta *meta,
                                           weight_shadow_cache *wcache, bool *out_consumed) {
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
    velri_status st = VELRI_OK;
    if (pb->plan->dry_run) {
        if (de->vt->query_region) {
            st = de->vt->query_region(de->dev, &resolved);
        } else {
            st = velri_region_validate(&resolved);
        }
    } else {
        st = de->vt->prepare_region(de->dev, &resolved, &prepared);
    }
    if (st == VELRI_ERR_UNSUPPORTED) {
        return VELRI_OK;
    }
    if (st != VELRI_OK) {
        return st;
    }

    st = lower_step_common(pb, cs, meta, wcache, dev, nullptr, &resolved, prepared, reg->first_node,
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
    storage_access_meta *meta = nullptr;
    velri_status st = analyze_storage_accesses(plan, graph, allow_cpu_fallback, &meta);
    if (st != VELRI_OK) {
        return st;
    }

    coherence_state cs;
    st = coherence_state_init(&cs, graph, plan);
    if (st != VELRI_OK) {
        free(meta);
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
                                        &cs, meta, &wcache, &consumed);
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
                              allow_cpu_fallback, &cs, meta, &wcache);
    }

    /* Safety net: transfer any remaining offloaded OUTPUT or STATE back to home device. */
    if (st == VELRI_OK) {
        for (uint32_t sid = 0U; sid < graph->num_storages; ++sid) {
            velri_storage_kind kind = plan->storages[sid].kind;
            if ((kind == VELRI_STORAGE_OUTPUT || kind == VELRI_STORAGE_STATE) &&
                cs.owner_dev[sid] != plan->storages[sid].device_id) {
                st = emit_flush_storage(pb, &cs, meta, sid);
                if (st != VELRI_OK) {
                    break;
                }
            }
        }
    }

    free(last_node_for_storage);
    coherence_state_destroy(&cs);
    free(meta);
    return st;
}
