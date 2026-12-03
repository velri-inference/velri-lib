#include "blocks_internal.h"

/* ---- Semantic Region Emitters (Pure MatOps + Region Tags) ---- */

static bool validate_sdpa_dims_scale(velri_builder *b, uint32_t n_heads, uint32_t n_kv_heads,
                                     uint32_t head_dim_k, uint32_t head_dim_v, float scale) {
    if (n_heads == 0U || n_kv_heads == 0U || head_dim_k == 0U ||
        head_dim_k > VELRI_ATTN_MAX_HEAD_DIM || head_dim_v > VELRI_ATTN_MAX_HEAD_DIM ||
        (n_heads % n_kv_heads) != 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    if (scale != 0.0f && (!(scale > 0.0f) || !isfinite(scale))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    return true;
}

static bool emit_kv_slice_write(velri_builder *b, velri_device_id dev, velri_tensor src,
                                velri_tensor cache, uint32_t max_ctx, bool ring_kv,
                                velri_node_id *out_nid) {
    velri_op_desc wr = velri_blocks_init_op_desc(VELRI_OP_SLICE_WRITE, 1U, 1U);
    wr.dynamic_seq = true;
    wr.inputs[0] = src.view_id;
    wr.outputs[0] = cache.view_id;
    wr.attr.slice_write.max_ctx = max_ctx;
    wr.attr.slice_write.ring_wrap = ring_kv;
    velri_status st = velri_graph_add_op(b->graph, &wr, dev, out_nid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    return true;
}

static bool emit_sdpa_bmm(velri_builder *b, velri_device_id dev, velri_bmm_layout layout,
                          velri_tensor a, velri_tensor b_in, velri_tensor out, uint32_t n_heads,
                          uint32_t n_groups, uint32_t in_dim, uint32_t out_dim, float scale,
                          uint32_t max_ctx, bool ring_kv, velri_node_id *out_nid) {
    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = a.view_id;
    op.inputs[1] = b_in.view_id;
    op.outputs[0] = out.view_id;
    op.attr.batched_matmul.layout = layout;
    op.attr.batched_matmul.n_heads = n_heads;
    op.attr.batched_matmul.n_groups = n_groups;
    op.attr.batched_matmul.in_dim = in_dim;
    op.attr.batched_matmul.out_dim = out_dim;
    op.attr.batched_matmul.scale = scale;
    op.attr.batched_matmul.dynamic_kv = true;
    op.attr.batched_matmul.max_ctx = max_ctx;
    op.attr.batched_matmul.ring_kv = ring_kv;
    velri_status st = velri_graph_add_op(b->graph, &op, dev, out_nid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    return true;
}

velri_tensor velri_region_sdpa(velri_builder *b, velri_tensor q, velri_tensor k_in,
                               velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                               const velri_sdpa_params *params) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const uint32_t n_heads = params->n_heads;
    const uint32_t n_kv_heads = params->n_kv_heads;
    const uint32_t head_dim_k = params->head_dim_k;
    const uint32_t dv = params->head_dim_v ? params->head_dim_v : head_dim_k;
    const float scale = params->scale;
    const uint32_t sliding_window = params->sliding_window;
    const bool causal = params->causal;
    const uint32_t logical_max_ctx = params->max_ctx;
    const bool ring_kv = params->ring_kv;
    const bool inplace = params->inplace_q && dv == head_dim_k;

    if (!q.valid || !k_in.valid || !v_in.valid || !k_cache.valid || !v_cache.valid ||
        q.rank != 2U || k_cache.rank != 3U || v_cache.rank != 3U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!validate_sdpa_dims_scale(b, n_heads, n_kv_heads, head_dim_k, dv, scale)) {
        return VELRI_TENSOR_NONE;
    }
    size_t attn_dim = 0U;
    const size_t cache_len = k_cache.dims[0];
    if (velri_mul_overflow_size((size_t)n_heads, (size_t)dv, &attn_dim) ||
        cache_len > (size_t)UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }
    const uint32_t eff_max_ctx = ring_kv ? (logical_max_ctx ? logical_max_ctx : (uint32_t)cache_len)
                                         : 0U;

    velri_device_id compute_dev = 0U;
    if (velri_b_resolve_devices(b, nullptr, &compute_dev) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor out = q;
    bool can_inplace = inplace && dv == head_dim_k && q.device_id == compute_dev &&
                       q.dims[1] == attn_dim && q.strides[1] == 1U && q.strides[0] == q.dims[1];
    if (!can_inplace) {
        const size_t out_dims[2] = {q.dims[0], attn_dim};
        out = velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, q.dtype, 2U,
                                        out_dims);
        if (!out.valid) {
            return VELRI_TENSOR_NONE;
        }
    }
    out.is_seq_dynamic = true;

    /* Express SDPA purely via MatOps, wrapped in a semantic VELRI_REGION_SDPA hint:
     *   1. SLICE_WRITE(k_in -> k_cache)
     *   2. [optional] SLICE_WRITE(v_in -> v_cache) unless k_cache & v_cache share/prefix-alias
     *   3. scores [max_t, n_heads, cache_len] = BATCHED_MATMUL(SEQ_NT, Q, K_cache, scale)
     *   4. [if causal || sliding_window > 0] MASK(scores -> scores)
     *   5. SOFTMAX(scores -> scores, dynamic_kv=true)
     *   6. out = BATCHED_MATMUL(SEQ_NN, scores, V_cache)
     *
     * Backends implementing `prepare_region` (e.g. FlashAttention / Split-KV) collapse
     * [first_node..last_node] BEFORE scratch packing, allocating 0 B for `scores`. Backends
     * implementing the 15 pure MatOps execute the graph directly with zero extra code
     * (`VELRI_OP_CUSTOM` is only needed for registered extension ops). */
    const size_t max_t = q.dims[0];
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)head_dim_k));

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    if (!emit_kv_slice_write(b, compute_dev, k_in, k_cache, eff_max_ctx, ring_kv, &first_node)) {
        return VELRI_TENSOR_NONE;
    }

    bool shared_prefix_kv = velri_kv_views_share_prefix(
        k_in.storage_id, k_in.byte_offset, k_in.strides[0], v_in.storage_id, v_in.byte_offset,
        v_in.strides[0], k_cache.storage_id, k_cache.byte_offset, k_cache.strides[0],
        k_cache.strides[1], v_cache.storage_id, v_cache.byte_offset, v_cache.strides[0],
        v_cache.strides[1], n_kv_heads, head_dim_k, dv);
    if (!shared_prefix_kv &&
        !emit_kv_slice_write(b, compute_dev, v_in, v_cache, eff_max_ctx, ring_kv, nullptr)) {
        return VELRI_TENSOR_NONE;
    }

    const size_t score_dims[3] = {max_t, (size_t)n_heads, cache_len};
    velri_tensor scores = velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                    VELRI_DTYPE_F32, 3U, score_dims);
    if (!scores.valid) {
        return VELRI_TENSOR_NONE;
    }
    scores.is_seq_dynamic = true;

    if (!emit_sdpa_bmm(b, compute_dev, VELRI_BMM_SEQ_NT, q, k_cache, scores, n_heads, n_kv_heads,
                       head_dim_k, (uint32_t)cache_len, eff_scale, eff_max_ctx, ring_kv,
                       nullptr)) {
        return VELRI_TENSOR_NONE;
    }

    if (causal || sliding_window > 0U) {
        velri_op_desc mask_op = velri_blocks_init_op_desc(VELRI_OP_MASK, 1U, 1U);
        mask_op.dynamic_seq = true;
        mask_op.inputs[0] = scores.view_id;
        mask_op.outputs[0] = scores.view_id;
        mask_op.attr.mask.causal = causal;
        mask_op.attr.mask.sliding_window = sliding_window;
        mask_op.attr.mask.max_ctx = eff_max_ctx;
        mask_op.attr.mask.ring_kv = ring_kv;
        if (!velri_blocks_emit_op_on(b, &mask_op, compute_dev)) {
            return VELRI_TENSOR_NONE;
        }
    }

    velri_op_desc sm_op = velri_blocks_init_op_desc(VELRI_OP_SOFTMAX, 1U, 1U);
    sm_op.dynamic_seq = true;
    sm_op.inputs[0] = scores.view_id;
    sm_op.outputs[0] = scores.view_id;
    sm_op.attr.softmax.dynamic_kv = true;
    sm_op.attr.softmax.max_ctx = eff_max_ctx;
    sm_op.attr.softmax.ring_kv = ring_kv;
    if (!velri_blocks_emit_op_on(b, &sm_op, compute_dev)) {
        return VELRI_TENSOR_NONE;
    }

    if (!emit_sdpa_bmm(b, compute_dev, VELRI_BMM_SEQ_NN, scores, v_cache, out, n_heads, n_kv_heads,
                       (uint32_t)cache_len, dv, 1.0f, eff_max_ctx, ring_kv, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg;
    memset(&reg, 0, sizeof(reg));
    reg.kind = VELRI_REGION_SDPA;
    reg.first_node = first_node;
    reg.last_node = last_node;
    reg.num_inputs = 3U;
    reg.num_outputs = 3U;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) reg.inputs[i] = VELRI_INVALID_ID;
    for (uint32_t o = 0U; o < VELRI_OP_MAX_OUTPUTS; ++o) reg.outputs[o] = VELRI_INVALID_ID;
    reg.inputs[0] = q.view_id;
    reg.inputs[1] = k_in.view_id;
    reg.inputs[2] = v_in.view_id;
    reg.outputs[0] = out.view_id;
    reg.outputs[1] = k_cache.view_id;
    reg.outputs[2] = v_cache.view_id;
    reg.attr.sdpa.n_heads = n_heads;
    reg.attr.sdpa.n_kv_heads = n_kv_heads;
    reg.attr.sdpa.head_dim_k = head_dim_k;
    reg.attr.sdpa.head_dim_v = dv;
    reg.attr.sdpa.scale = scale;
    reg.attr.sdpa.sliding_window = sliding_window;
    reg.attr.sdpa.causal = causal;
    reg.attr.sdpa.max_ctx = eff_max_ctx;
    reg.attr.sdpa.ring_kv = ring_kv;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    return out;
}
