#include "builder_internal.h"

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
    velri_op_desc wr = velri_b_int_init_op_desc(VELRI_OP_SLICE_WRITE, 1U, 1U);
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
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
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

    velri_device_id compute_dev = b->compute_dev;
    velri_tensor out = q;
    bool can_inplace = inplace && dv == head_dim_k && q.device_id == compute_dev &&
                       q.dims[1] == attn_dim && q.strides[1] == 1U && q.strides[0] == q.dims[1];
    if (!can_inplace) {
        const size_t out_dims[2] = {q.dims[0], attn_dim};
        out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, q.dtype, 2U,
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
    velri_tensor scores = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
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
        velri_op_desc mask_op = velri_b_int_init_op_desc(VELRI_OP_MASK, 1U, 1U);
        mask_op.dynamic_seq = true;
        mask_op.inputs[0] = scores.view_id;
        mask_op.outputs[0] = scores.view_id;
        mask_op.attr.mask.causal = causal;
        mask_op.attr.mask.sliding_window = sliding_window;
        mask_op.attr.mask.max_ctx = eff_max_ctx;
        mask_op.attr.mask.ring_kv = ring_kv;
        if (!velri_b_int_emit_op_on(b, &mask_op, compute_dev)) {
            return VELRI_TENSOR_NONE;
        }
    }

    velri_op_desc sm_op = velri_b_int_init_op_desc(VELRI_OP_SOFTMAX, 1U, 1U);
    sm_op.dynamic_seq = true;
    sm_op.inputs[0] = scores.view_id;
    sm_op.outputs[0] = scores.view_id;
    sm_op.attr.softmax.dynamic_kv = true;
    sm_op.attr.softmax.max_ctx = eff_max_ctx;
    sm_op.attr.softmax.ring_kv = ring_kv;
    if (!velri_b_int_emit_op_on(b, &sm_op, compute_dev)) {
        return VELRI_TENSOR_NONE;
    }

    if (!emit_sdpa_bmm(b, compute_dev, VELRI_BMM_SEQ_NN, scores, v_cache, out, n_heads, n_kv_heads,
                       (uint32_t)cache_len, dv, 1.0f, eff_max_ctx, ring_kv, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_SDPA, first_node, last_node,
                                                          3U, 3U, true);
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

static bool emit_region_op(velri_builder *b, const velri_op_desc *op, velri_device_id dev,
                           velri_node_id *out_nid) {
    velri_status st = velri_graph_add_op(b->graph, op, dev, out_nid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    return true;
}

static bool emit_region_quant_epilogue(velri_builder *b, velri_device_id compute_dev,
                                       velri_tensor src, bool dyn, velri_tensor *out_q,
                                       velri_tensor *out_scale, velri_node_id *out_nid) {
    const size_t q_dims[2] = {src.dims[0], src.dims[1]};
    const size_t s_dims[1] = {src.dims[0]};
    velri_tensor q = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_I8,
                                              2U, q_dims);
    velri_tensor s = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                              VELRI_DTYPE_F32, 1U, s_dims);
    if (!q.valid || !s.valid) {
        return false;
    }
    q.is_seq_dynamic = dyn;
    s.is_seq_dynamic = dyn;

    velri_op_desc qop = velri_b_int_init_op_desc(VELRI_OP_QUANTIZE_ROW, 1U, 2U);
    qop.dynamic_seq = dyn;
    qop.inputs[0] = src.view_id;
    qop.outputs[0] = q.view_id;
    qop.outputs[1] = s.view_id;
    if (!emit_region_op(b, &qop, compute_dev, out_nid)) {
        return false;
    }
    *out_q = q;
    *out_scale = s;
    return true;
}

velri_tensor velri_region_add_rmsnorm(velri_builder *b, velri_tensor residual, velri_tensor delta,
                                      velri_tensor weight_or_none,
                                      const velri_add_rmsnorm_params *params,
                                      velri_tensor *out_residual, velri_tensor *out_q,
                                      velri_tensor *out_scale) {
    if (out_residual) *out_residual = VELRI_TENSOR_NONE;
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_scale) *out_scale = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params || !residual.valid || !delta.valid || residual.rank != 2U || delta.rank != 2U ||
        residual.dtype != VELRI_DTYPE_F32 || delta.dtype != VELRI_DTYPE_F32 ||
        residual.device_id != b->compute_dev ||
        residual.dims[0] != delta.dims[0] || residual.dims[1] != delta.dims[1] ||
        !(params->eps > 0.0f) || !isfinite(params->eps) ||
        (params->quantize_out && (!out_q || !out_scale))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = residual.is_seq_dynamic || delta.is_seq_dynamic;
    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc add_op = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 2U, 1U);
    add_op.dynamic_seq = dyn;
    add_op.inputs[0] = residual.view_id;
    add_op.inputs[1] = delta.view_id;
    add_op.outputs[0] = residual.view_id;
    add_op.attr.axpby.alpha = 1.0f;
    add_op.attr.axpby.beta = 1.0f;
    if (!emit_region_op(b, &add_op, compute_dev, &first_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor norm_out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                     VELRI_DTYPE_F32, 2U, residual.dims);
    if (!norm_out.valid) {
        return VELRI_TENSOR_NONE;
    }
    norm_out.is_seq_dynamic = dyn;

    velri_op_desc rms_op =
        velri_b_int_init_op_desc(VELRI_OP_RMSNORM, weight_or_none.valid ? 2U : 1U, 1U);
    rms_op.dynamic_seq = dyn;
    rms_op.inputs[0] = residual.view_id;
    if (weight_or_none.valid) {
        rms_op.inputs[1] = weight_or_none.view_id;
    }
    rms_op.outputs[0] = norm_out.view_id;
    rms_op.attr.rmsnorm.eps = params->eps;
    rms_op.attr.rmsnorm.unit_offset = params->unit_offset;
    if (!emit_region_op(b, &rms_op, compute_dev, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor q_out = VELRI_TENSOR_NONE;
    velri_tensor s_out = VELRI_TENSOR_NONE;
    if (params->quantize_out &&
        !emit_region_quant_epilogue(b, compute_dev, norm_out, dyn, &q_out, &s_out, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_ADD_RMSNORM, first_node, last_node, weight_or_none.valid ? 3U : 2U,
        params->quantize_out ? 4U : 2U, dyn);
    reg.inputs[0] = residual.view_id;
    reg.inputs[1] = delta.view_id;
    if (weight_or_none.valid) {
        reg.inputs[2] = weight_or_none.view_id;
    }
    reg.outputs[0] = residual.view_id;
    reg.outputs[1] = norm_out.view_id;
    if (params->quantize_out) {
        reg.outputs[2] = q_out.view_id;
        reg.outputs[3] = s_out.view_id;
    }
    reg.attr.add_rmsnorm.eps = params->eps;
    reg.attr.add_rmsnorm.unit_offset = params->unit_offset;
    reg.attr.add_rmsnorm.quantize_out = params->quantize_out;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    if (out_residual) {
        residual.is_seq_dynamic = dyn;
        *out_residual = residual;
    }
    if (params->quantize_out) {
        *out_q = q_out;
        *out_scale = s_out;
    }
    return norm_out;
}

velri_tensor velri_region_norm_quant(velri_builder *b, velri_tensor x,
                                     velri_tensor weight_or_none, velri_tensor bias_or_none,
                                     const velri_norm_quant_params *params,
                                     velri_tensor *out_q, velri_tensor *out_scale) {
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_scale) *out_scale = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params || !x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || !out_q || !out_scale ||
        !(params->eps > 0.0f) || !isfinite(params->eps) ||
        (!params->is_layernorm && bias_or_none.valid) ||
        (params->is_layernorm && params->unit_offset)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic;
    velri_tensor norm_out = x;
    if (!params->inplace || x.device_id != compute_dev) {
        norm_out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32,
                                            2U, x.dims);
        if (!norm_out.valid) {
            return VELRI_TENSOR_NONE;
        }
    }
    norm_out.is_seq_dynamic = dyn;

    const uint32_t num_in =
        (params->is_layernorm && bias_or_none.valid) ? 3U : (weight_or_none.valid ? 2U : 1U);
    velri_op_desc norm_op = velri_b_int_init_op_desc(
        params->is_layernorm ? VELRI_OP_LAYERNORM : VELRI_OP_RMSNORM, num_in, 1U);
    norm_op.dynamic_seq = dyn;
    norm_op.inputs[0] = x.view_id;
    if (weight_or_none.valid) {
        norm_op.inputs[1] = weight_or_none.view_id;
    }
    if (params->is_layernorm && bias_or_none.valid) {
        norm_op.inputs[2] = bias_or_none.view_id;
    }
    norm_op.outputs[0] = norm_out.view_id;
    if (params->is_layernorm) {
        norm_op.attr.layernorm.eps = params->eps;
    } else {
        norm_op.attr.rmsnorm.eps = params->eps;
        norm_op.attr.rmsnorm.unit_offset = params->unit_offset;
    }

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;
    if (!emit_region_op(b, &norm_op, compute_dev, &first_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor q_out = VELRI_TENSOR_NONE;
    velri_tensor s_out = VELRI_TENSOR_NONE;
    if (!emit_region_quant_epilogue(b, compute_dev, norm_out, dyn, &q_out, &s_out, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_NORM_QUANT, first_node,
                                                          last_node, num_in, 3U, dyn);
    reg.inputs[0] = x.view_id;
    if (weight_or_none.valid) {
        reg.inputs[1] = weight_or_none.view_id;
    }
    if (params->is_layernorm && bias_or_none.valid) {
        reg.inputs[2] = bias_or_none.view_id;
    }
    reg.outputs[0] = norm_out.view_id;
    reg.outputs[1] = q_out.view_id;
    reg.outputs[2] = s_out.view_id;
    reg.attr.norm_quant.is_layernorm = params->is_layernorm;
    reg.attr.norm_quant.eps = params->eps;
    reg.attr.norm_quant.unit_offset = params->unit_offset;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    *out_q = q_out;
    *out_scale = s_out;
    return norm_out;
}

velri_tensor velri_region_gated_act(velri_builder *b, velri_tensor gate, velri_tensor up,
                                    const velri_gated_act_params *params,
                                    velri_tensor *out_q, velri_tensor *out_scale) {
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_scale) *out_scale = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params || !gate.valid || !up.valid || gate.rank == 0U || gate.rank > VELRI_MAX_RANK ||
        gate.rank != up.rank || gate.dtype != VELRI_DTYPE_F32 || up.dtype != VELRI_DTYPE_F32 ||
        !isfinite(params->clamp_limit) || params->clamp_limit < 0.0f ||
        (params->quantize_out && (gate.rank != 2U || !out_q || !out_scale))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    for (uint32_t d = 0U; d < gate.rank; ++d) {
        if (gate.dims[d] != up.dims[d]) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = gate.is_seq_dynamic || up.is_seq_dynamic;
    velri_tensor out = gate;
    if (!params->inplace_gate || gate.device_id != compute_dev ||
        gate.storage_id == up.storage_id) {
        out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32,
                                       gate.rank, gate.dims);
        if (!out.valid) {
            return VELRI_TENSOR_NONE;
        }
    }
    out.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc act_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    act_op.dynamic_seq = dyn;
    act_op.inputs[0] = gate.view_id;
    act_op.outputs[0] = out.view_id;
    act_op.attr.activation.kind = params->act_kind;
    act_op.attr.activation.clamp_limit = params->clamp_limit;
    if (!emit_region_op(b, &act_op, compute_dev, &first_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor up_eff = up;
    if (params->clamp_limit > 0.0f) {
        up_eff = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32,
                                          up.rank, up.dims);
        if (!up_eff.valid) {
            return VELRI_TENSOR_NONE;
        }
        up_eff.is_seq_dynamic = dyn;
        velri_op_desc clamp_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
        clamp_op.dynamic_seq = dyn;
        clamp_op.inputs[0] = up.view_id;
        clamp_op.outputs[0] = up_eff.view_id;
        clamp_op.attr.activation.kind = VELRI_ACT_IDENTITY;
        clamp_op.attr.activation.clamp_limit = params->clamp_limit;
        if (!emit_region_op(b, &clamp_op, compute_dev, nullptr)) {
            return VELRI_TENSOR_NONE;
        }
    }

    velri_op_desc mul_op = velri_b_int_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
    mul_op.dynamic_seq = dyn;
    mul_op.inputs[0] = out.view_id;
    mul_op.inputs[1] = up_eff.view_id;
    mul_op.outputs[0] = out.view_id;
    if (!emit_region_op(b, &mul_op, compute_dev, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor q_out = VELRI_TENSOR_NONE;
    velri_tensor s_out = VELRI_TENSOR_NONE;
    if (params->quantize_out &&
        !emit_region_quant_epilogue(b, compute_dev, out, dyn, &q_out, &s_out, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_GATED_ACT, first_node,
                                                          last_node, 2U,
                                                          params->quantize_out ? 3U : 1U, dyn);
    reg.inputs[0] = gate.view_id;
    reg.inputs[1] = up.view_id;
    reg.outputs[0] = out.view_id;
    if (params->quantize_out) {
        reg.outputs[1] = q_out.view_id;
        reg.outputs[2] = s_out.view_id;
    }
    reg.attr.gated_act.act_kind = params->act_kind;
    reg.attr.gated_act.clamp_limit = params->clamp_limit;
    reg.attr.gated_act.quantize_out = params->quantize_out;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    if (params->quantize_out) {
        *out_q = q_out;
        *out_scale = s_out;
    }
    return out;
}
