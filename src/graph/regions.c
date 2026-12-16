#include "builder_internal.h"
#include "core_internal.h"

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

static velri_tensor emit_region_sdpa_impl(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                          velri_tensor v_in, velri_tensor k_cache,
                                          velri_tensor v_cache, velri_tensor sparse_blocks,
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
    const uint32_t sparse_block_size = params->sparse_block_size;
    const bool sparse_keep_tail = params->sparse_keep_tail;

    if (!q.valid || !k_in.valid || !v_in.valid || !k_cache.valid || !v_cache.valid ||
        q.rank != 2U || k_cache.rank != 3U || v_cache.rank != 3U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if ((sparse_block_size > 0U && (!sparse_blocks.valid || sparse_blocks.rank != 2U || ring_kv)) ||
        (sparse_block_size == 0U && sparse_blocks.valid)) {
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

    if (causal || sliding_window > 0U || sparse_block_size > 0U) {
        velri_op_desc mask_op =
            velri_b_int_init_op_desc(VELRI_OP_MASK, sparse_block_size > 0U ? 2U : 1U, 1U);
        mask_op.dynamic_seq = true;
        mask_op.inputs[0] = scores.view_id;
        if (sparse_block_size > 0U) {
            mask_op.inputs[1] = sparse_blocks.view_id;
        }
        mask_op.outputs[0] = scores.view_id;
        mask_op.attr.mask.causal = causal;
        mask_op.attr.mask.sliding_window = sliding_window;
        mask_op.attr.mask.max_ctx = eff_max_ctx;
        mask_op.attr.mask.ring_kv = ring_kv;
        mask_op.attr.mask.sparse_block_size = sparse_block_size;
        mask_op.attr.mask.sparse_keep_tail = sparse_keep_tail;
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

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_SDPA, first_node, last_node, sparse_block_size > 0U ? 6U : 3U, 3U, true);
    reg.inputs[0] = q.view_id;
    reg.inputs[1] = k_in.view_id;
    reg.inputs[2] = v_in.view_id;
    if (sparse_block_size > 0U) {
        reg.inputs[5] = sparse_blocks.view_id;
    }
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
    reg.attr.sdpa.sparse_block_size = sparse_block_size;
    reg.attr.sdpa.sparse_keep_tail = sparse_keep_tail;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    return out;
}

velri_tensor velri_region_sdpa(velri_builder *b, velri_tensor q, velri_tensor k_in,
                               velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                               const velri_sdpa_params *params) {
    return emit_region_sdpa_impl(b, q, k_in, v_in, k_cache, v_cache, VELRI_TENSOR_NONE, params);
}

velri_tensor velri_region_sdpa_sparse(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                      velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                                      velri_tensor sparse_blocks, const velri_sdpa_params *params) {
    return emit_region_sdpa_impl(b, q, k_in, v_in, k_cache, v_cache, sparse_blocks, params);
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
    const bool is_strided_3d =
        gate.rank == 3U &&
        (gate.strides[1] != gate.dims[2] || gate.strides[0] != gate.dims[1] * gate.dims[2] ||
         up.strides[1] != up.dims[2] || up.strides[0] != up.dims[1] * up.dims[2]);

    velri_tensor out = gate;
    if (is_strided_3d) {
        if (params->quantize_out || gate.strides[2] != 1U || up.strides[2] != 1U ||
            gate.strides[1] < gate.dims[2] || up.strides[1] < up.dims[2] ||
            gate.strides[0] != gate.dims[1] * gate.strides[1] ||
            up.strides[0] != up.dims[1] * up.strides[1]) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 3U,
                                       gate.dims);
        if (!out.valid) {
            return VELRI_TENSOR_NONE;
        }
    } else if (!params->inplace_gate || gate.device_id != compute_dev ||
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

    if (is_strided_3d) {
        velri_op_desc cp_g = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 1U, 1U);
        cp_g.dynamic_seq = dyn;
        cp_g.inputs[0] = gate.view_id;
        cp_g.outputs[0] = out.view_id;
        cp_g.attr.axis_op.op = VELRI_AXIS_REPEAT_G;
        cp_g.attr.axis_op.scale = 1.0f;
        if (!emit_region_op(b, &cp_g, compute_dev, &first_node)) {
            return VELRI_TENSOR_NONE;
        }

        velri_op_desc act_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
        act_op.dynamic_seq = dyn;
        act_op.inputs[0] = out.view_id;
        act_op.outputs[0] = out.view_id;
        act_op.attr.activation.kind = params->act_kind;
        act_op.attr.activation.clamp_limit = params->clamp_limit;
        if (!emit_region_op(b, &act_op, compute_dev, nullptr)) {
            return VELRI_TENSOR_NONE;
        }

        if (params->clamp_limit > 0.0f) {
            velri_tensor up_c = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                         VELRI_DTYPE_F32, 3U, up.dims);
            if (!up_c.valid) {
                return VELRI_TENSOR_NONE;
            }
            up_c.is_seq_dynamic = dyn;
            velri_op_desc cp_u = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 1U, 1U);
            cp_u.dynamic_seq = dyn;
            cp_u.inputs[0] = up.view_id;
            cp_u.outputs[0] = up_c.view_id;
            cp_u.attr.axis_op.op = VELRI_AXIS_REPEAT_G;
            cp_u.attr.axis_op.scale = 1.0f;
            if (!emit_region_op(b, &cp_u, compute_dev, nullptr)) {
                return VELRI_TENSOR_NONE;
            }
            velri_op_desc cl_u = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
            cl_u.dynamic_seq = dyn;
            cl_u.inputs[0] = up_c.view_id;
            cl_u.outputs[0] = up_c.view_id;
            cl_u.attr.activation.kind = VELRI_ACT_IDENTITY;
            cl_u.attr.activation.clamp_limit = params->clamp_limit;
            if (!emit_region_op(b, &cl_u, compute_dev, nullptr)) {
                return VELRI_TENSOR_NONE;
            }
            velri_op_desc mul_op = velri_b_int_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
            mul_op.dynamic_seq = dyn;
            mul_op.inputs[0] = out.view_id;
            mul_op.inputs[1] = up_c.view_id;
            mul_op.outputs[0] = out.view_id;
            if (!emit_region_op(b, &mul_op, compute_dev, &last_node)) {
                return VELRI_TENSOR_NONE;
            }
        } else {
            velri_op_desc mul_op = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 2U, 1U);
            mul_op.dynamic_seq = dyn;
            mul_op.inputs[0] = out.view_id;
            mul_op.inputs[1] = up.view_id;
            mul_op.outputs[0] = out.view_id;
            mul_op.attr.axis_op.op = VELRI_AXIS_BCAST_MUL;
            mul_op.attr.axis_op.scale = 1.0f;
            if (!emit_region_op(b, &mul_op, compute_dev, &last_node)) {
                return VELRI_TENSOR_NONE;
            }
        }
    } else {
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
            up_eff = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                              VELRI_DTYPE_F32, up.rank, up.dims);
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

static bool infer_linear_desc(velri_tensor x, velri_tensor x_scale, const velri_linear_proj_arg *p,
                              velri_linear_desc *out_desc, velri_dtype *out_y_dtype) {
    if (!x.valid || !p || !p->w.valid || x.rank != 2U || p->w.rank != 2U ||
        x.dims[1] != p->w.dims[1]) {
        return false;
    }
    velri_dtype y_dt = (x.dtype == VELRI_DTYPE_F64 && p->w.dtype == VELRI_DTYPE_F64)
                           ? VELRI_DTYPE_F64
                           : VELRI_DTYPE_F32;
    velri_linear_desc d = {
        .x_dtype = x.dtype,
        .w_dtype = p->w.dtype,
        .y_dtype = y_dt,
        .has_x_scale = x_scale.valid,
        .has_w_scale = p->w_scale_or_none.valid,
    };
    if (velri_linear_classify(&d) == VELRI_LIN_UNSUPPORTED) {
        return false;
    }
    *out_desc = d;
    *out_y_dtype = y_dt;
    return true;
}

static bool emit_linear_node(velri_builder *b, velri_device_id dev, velri_tensor x,
                             velri_tensor x_scale, const velri_linear_proj_arg *proj,
                             const velri_linear_desc *desc, velri_tensor out, bool dyn,
                             velri_node_id *out_nid) {
    uint32_t n_in = 2U;
    if (proj->w_scale_or_none.valid) {
        n_in = 5U;
    } else if (x_scale.valid) {
        n_in = 4U;
    } else if (proj->bias_or_none.valid) {
        n_in = 3U;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_LINEAR, n_in, 1U);
    op.dynamic_seq = dyn;
    op.inputs[0] = x.view_id;
    op.inputs[1] = proj->w.view_id;
    if (proj->bias_or_none.valid) {
        op.inputs[2] = proj->bias_or_none.view_id;
    }
    if (x_scale.valid) {
        op.inputs[3] = x_scale.view_id;
    }
    if (proj->w_scale_or_none.valid) {
        op.inputs[4] = proj->w_scale_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.linear.desc = *desc;
    return emit_region_op(b, &op, dev, out_nid);
}

static bool emit_multi_linear_internal(velri_builder *b, velri_tensor x,
                                       velri_tensor x_scale_or_none,
                                       const velri_linear_proj_arg *projs, uint32_t num_projs,
                                       bool emit_tag, velri_tensor *out_ys,
                                       velri_linear_desc *out_desc, velri_node_id *out_first,
                                       velri_node_id *out_last) {
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!projs || !out_ys || (num_projs != 2U && num_projs != 3U)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    velri_linear_desc desc;
    velri_dtype y_dt = VELRI_DTYPE_F32;
    if (!infer_linear_desc(x, x_scale_or_none, &projs[0], &desc, &y_dt)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    for (uint32_t p = 1U; p < num_projs; ++p) {
        velri_linear_desc dp;
        velri_dtype y_p = VELRI_DTYPE_F32;
        if (!infer_linear_desc(x, x_scale_or_none, &projs[p], &dp, &y_p) ||
            dp.x_dtype != desc.x_dtype || dp.w_dtype != desc.w_dtype ||
            dp.y_dtype != desc.y_dtype || dp.has_x_scale != desc.has_x_scale ||
            dp.has_w_scale != desc.has_w_scale) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return false;
        }
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic || (x_scale_or_none.valid && x_scale_or_none.is_seq_dynamic);
    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    for (uint32_t p = 0U; p < num_projs; ++p) {
        const size_t y_dims[2] = {x.dims[0], projs[p].w.dims[0]};
        out_ys[p] = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, y_dt, 2U, y_dims);
        if (!out_ys[p].valid) {
            return false;
        }
        out_ys[p].is_seq_dynamic = dyn;
        velri_node_id nid = VELRI_INVALID_ID;
        if (!emit_linear_node(b, compute_dev, x, x_scale_or_none, &projs[p], &desc, out_ys[p], dyn,
                              &nid)) {
            return false;
        }
        if (p == 0U) {
            first_node = nid;
        }
        last_node = nid;
    }

    if (emit_tag) {
        velri_graph_region reg = velri_b_int_init_region_desc(
            VELRI_REGION_MULTI_LINEAR, first_node, last_node, 2U + 3U * num_projs, num_projs, dyn);
        reg.inputs[0] = x.view_id;
        if (x_scale_or_none.valid) {
            reg.inputs[1] = x_scale_or_none.view_id;
        }
        for (uint32_t p = 0U; p < num_projs; ++p) {
            reg.inputs[2U + 3U * p] = projs[p].w.view_id;
            if (projs[p].bias_or_none.valid) {
                reg.inputs[3U + 3U * p] = projs[p].bias_or_none.view_id;
            }
            if (projs[p].w_scale_or_none.valid) {
                reg.inputs[4U + 3U * p] = projs[p].w_scale_or_none.view_id;
            }
            reg.outputs[p] = out_ys[p].view_id;
        }
        reg.attr.multi_linear.desc = desc;
        reg.attr.multi_linear.num_projs = num_projs;
        velri_status st = velri_graph_add_region(b->graph, &reg);
        if (st != VELRI_OK) {
            velri_b_set_error(b, st);
            return false;
        }
    }
    if (out_desc) *out_desc = desc;
    if (out_first) *out_first = first_node;
    if (out_last) *out_last = last_node;
    return true;
}

bool velri_region_multi_linear(velri_builder *b, velri_tensor x, velri_tensor x_scale_or_none,
                               const velri_linear_proj_arg *projs, uint32_t num_projs,
                               velri_tensor *out_ys) {
    if (out_ys && (num_projs == 2U || num_projs == 3U)) {
        for (uint32_t p = 0U; p < num_projs; ++p) {
            out_ys[p] = VELRI_TENSOR_NONE;
        }
    }
    return emit_multi_linear_internal(b, x, x_scale_or_none, projs, num_projs, true, out_ys,
                                      nullptr, nullptr, nullptr);
}

static bool emit_rope_qk_internal(velri_builder *b, velri_tensor q, velri_tensor k,
                                  velri_tensor cos_tbl, velri_tensor sin_tbl,
                                  const velri_rope_qk_params *params, velri_tensor *out_q,
                                  velri_tensor *out_k, velri_node_id *out_first,
                                  velri_node_id *out_last) {
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_k) *out_k = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!params || !out_q || !out_k || !q.valid || !k.valid || !cos_tbl.valid || !sin_tbl.valid ||
        q.rank != 3U || k.rank != 3U || q.dtype != VELRI_DTYPE_F32 || k.dtype != VELRI_DTYPE_F32 ||
        q.dims[0] != k.dims[0] || q.dims[2] != k.dims[2] || params->rotary_dim == 0U ||
        (params->rotary_dim & 1U) != 0U || params->rotary_dim > q.dims[2]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = q.is_seq_dynamic || k.is_seq_dynamic;

    const bool qk_overlaps =
        (q.view_id < b->graph->num_views && k.view_id < b->graph->num_views)
            ? velri_tensor_view_overlaps(&b->graph->views[q.view_id], &b->graph->views[k.view_id])
            : (q.storage_id == k.storage_id);

    velri_tensor qo = q;
    if (!params->inplace || q.device_id != compute_dev || qk_overlaps) {
        qo = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 3U,
                                      q.dims);
        if (!qo.valid) {
            return false;
        }
    }
    qo.is_seq_dynamic = dyn;

    velri_tensor ko = k;
    if (!params->inplace || k.device_id != compute_dev || qk_overlaps) {
        ko = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 3U,
                                      k.dims);
        if (!ko.valid) {
            return false;
        }
    }
    ko.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc rq = velri_b_int_init_op_desc(VELRI_OP_ROPE, 3U, 1U);
    rq.dynamic_seq = dyn;
    rq.inputs[0] = q.view_id;
    rq.inputs[1] = cos_tbl.view_id;
    rq.inputs[2] = sin_tbl.view_id;
    rq.outputs[0] = qo.view_id;
    rq.attr.rope.rotary_dim = params->rotary_dim;
    rq.attr.rope.pos_offset = params->pos_offset;
    rq.attr.rope.mode = params->mode;
    rq.attr.rope.freq_mode = params->freq_mode;
    if (!emit_region_op(b, &rq, compute_dev, &first_node)) {
        return false;
    }

    velri_op_desc rk = rq;
    rk.inputs[0] = k.view_id;
    rk.outputs[0] = ko.view_id;
    if (!emit_region_op(b, &rk, compute_dev, &last_node)) {
        return false;
    }

    velri_graph_region reg =
        velri_b_int_init_region_desc(VELRI_REGION_ROPE_QK, first_node, last_node, 4U, 2U, dyn);
    reg.inputs[0] = q.view_id;
    reg.inputs[1] = k.view_id;
    reg.inputs[2] = cos_tbl.view_id;
    reg.inputs[3] = sin_tbl.view_id;
    reg.outputs[0] = qo.view_id;
    reg.outputs[1] = ko.view_id;
    reg.attr.rope_qk.rotary_dim = params->rotary_dim;
    reg.attr.rope_qk.pos_offset = params->pos_offset;
    reg.attr.rope_qk.mode = params->mode;
    reg.attr.rope_qk.freq_mode = params->freq_mode;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    *out_q = qo;
    *out_k = ko;
    if (out_first) *out_first = first_node;
    if (out_last) *out_last = last_node;
    return true;
}

bool velri_region_rope_qk(velri_builder *b, velri_tensor q, velri_tensor k,
                          velri_tensor cos_tbl, velri_tensor sin_tbl,
                          const velri_rope_qk_params *params, velri_tensor *out_q,
                          velri_tensor *out_k) {
    return emit_rope_qk_internal(b, q, k, cos_tbl, sin_tbl, params, out_q, out_k, nullptr,
                                 nullptr);
}

bool velri_region_qkv_proj(velri_builder *b, velri_tensor x, velri_tensor x_scale_or_none,
                           const velri_linear_proj_arg projs[3], velri_tensor cos_or_none,
                           velri_tensor sin_or_none, const velri_qkv_proj_params *params,
                           velri_tensor *out_q, velri_tensor *out_k, velri_tensor *out_v) {
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_k) *out_k = VELRI_TENSOR_NONE;
    if (out_v) *out_v = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!params || !projs || !out_q || !out_k || !out_v || params->n_heads == 0U ||
        params->n_kv_heads == 0U || params->head_dim == 0U ||
        (params->n_heads % params->n_kv_heads) != 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    size_t q_dim = 0U, kv_dim = 0U;
    if (velri_mul_overflow_size((size_t)params->n_heads, (size_t)params->head_dim, &q_dim) ||
        velri_mul_overflow_size((size_t)params->n_kv_heads, (size_t)params->head_dim, &kv_dim)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return false;
    }
    if (!projs[0].w.valid || !projs[1].w.valid || !projs[2].w.valid ||
        projs[0].w.dims[0] != q_dim || projs[1].w.dims[0] != kv_dim ||
        projs[2].w.dims[0] != kv_dim) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    if (params->has_rope && (!cos_or_none.valid || !sin_or_none.valid)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }

    velri_tensor ys[3] = {VELRI_TENSOR_NONE, VELRI_TENSOR_NONE, VELRI_TENSOR_NONE};
    velri_linear_desc desc;
    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;
    /* Emit inner MULTI_LINEAR tag only when outer QKV_PROJ spans strictly more nodes (has_rope). */
    if (!emit_multi_linear_internal(b, x, x_scale_or_none, projs, 3U, params->has_rope, ys, &desc,
                                    &first_node, &last_node)) {
        return false;
    }

    velri_tensor q = ys[0];
    velri_tensor k = ys[1];
    velri_tensor v = ys[2];
    if (params->has_rope) {
        velri_tensor q3 = velri_b_reshape_2d_to_3d(b, q, params->n_heads, params->head_dim);
        velri_tensor k3 = velri_b_reshape_2d_to_3d(b, k, params->n_kv_heads, params->head_dim);
        if (!q3.valid || !k3.valid) {
            return false;
        }
        const velri_rope_qk_params rp = {
            .rotary_dim = params->rotary_dim ? params->rotary_dim : params->head_dim,
            .pos_offset = params->pos_offset,
            .mode = params->rope_mode,
            .inplace = true,
            .freq_mode = params->freq_mode,
        };
        velri_tensor q3_out = VELRI_TENSOR_NONE;
        velri_tensor k3_out = VELRI_TENSOR_NONE;
        if (!emit_rope_qk_internal(b, q3, k3, cos_or_none, sin_or_none, &rp, &q3_out, &k3_out,
                                   nullptr, &last_node)) {
            return false;
        }
        if (q3_out.storage_id != q.storage_id || q3_out.view_id != q3.view_id) {
            q = velri_b_reshape_3d_to_2d(b, q3_out);
        }
        if (k3_out.storage_id != k.storage_id || k3_out.view_id != k3.view_id) {
            k = velri_b_reshape_3d_to_2d(b, k3_out);
        }
        if (!q.valid || !k.valid) {
            return false;
        }
    }

    const bool dyn = x.is_seq_dynamic || (x_scale_or_none.valid && x_scale_or_none.is_seq_dynamic);
    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_QKV_PROJ, first_node, last_node, params->has_rope ? 13U : 11U, 3U, dyn);
    reg.inputs[0] = x.view_id;
    if (x_scale_or_none.valid) {
        reg.inputs[1] = x_scale_or_none.view_id;
    }
    for (uint32_t p = 0U; p < 3U; ++p) {
        reg.inputs[2U + 3U * p] = projs[p].w.view_id;
        if (projs[p].bias_or_none.valid) {
            reg.inputs[3U + 3U * p] = projs[p].bias_or_none.view_id;
        }
        if (projs[p].w_scale_or_none.valid) {
            reg.inputs[4U + 3U * p] = projs[p].w_scale_or_none.view_id;
        }
    }
    if (params->has_rope) {
        reg.inputs[11] = cos_or_none.view_id;
        reg.inputs[12] = sin_or_none.view_id;
    }
    reg.outputs[0] = q.view_id;
    reg.outputs[1] = k.view_id;
    reg.outputs[2] = v.view_id;
    reg.attr.qkv_proj.desc = desc;
    reg.attr.qkv_proj.n_heads = params->n_heads;
    reg.attr.qkv_proj.n_kv_heads = params->n_kv_heads;
    reg.attr.qkv_proj.head_dim = params->head_dim;
    reg.attr.qkv_proj.has_rope = params->has_rope;
    reg.attr.qkv_proj.rotary_dim =
        params->has_rope ? (params->rotary_dim ? params->rotary_dim : params->head_dim) : 0U;
    reg.attr.qkv_proj.pos_offset = params->pos_offset;
    reg.attr.qkv_proj.rope_mode = params->rope_mode;
    reg.attr.qkv_proj.freq_mode = params->freq_mode;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    *out_q = q;
    *out_k = k;
    *out_v = v;
    return true;
}

velri_tensor velri_region_gated_mlp(velri_builder *b, velri_tensor x,
                                    velri_tensor x_scale_or_none,
                                    const velri_linear_proj_arg *gate_proj,
                                    const velri_linear_proj_arg *up_proj,
                                    const velri_gated_mlp_params *params,
                                    velri_tensor *out_q, velri_tensor *out_scale) {
    if (out_q) *out_q = VELRI_TENSOR_NONE;
    if (out_scale) *out_scale = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!gate_proj || !up_proj || !params ||
        (params->quantize_out && (!out_q || !out_scale))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const velri_linear_proj_arg projs[2] = {*gate_proj, *up_proj};
    velri_tensor ys[2] = {VELRI_TENSOR_NONE, VELRI_TENSOR_NONE};
    velri_linear_desc desc;
    velri_node_id first_node = VELRI_INVALID_ID;
    if (!emit_multi_linear_internal(b, x, x_scale_or_none, projs, 2U, true, ys, &desc, &first_node,
                                    nullptr)) {
        return VELRI_TENSOR_NONE;
    }
    if (desc.y_dtype != VELRI_DTYPE_F32 || ys[0].dims[1] != ys[1].dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_gated_act_params gp = {
        .act_kind = params->act_kind,
        .clamp_limit = params->clamp_limit,
        .inplace_gate = true,
        .quantize_out = params->quantize_out,
    };
    velri_tensor q_out = VELRI_TENSOR_NONE;
    velri_tensor s_out = VELRI_TENSOR_NONE;
    velri_tensor out = velri_region_gated_act(b, ys[0], ys[1], &gp,
                                              params->quantize_out ? &q_out : nullptr,
                                              params->quantize_out ? &s_out : nullptr);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    const velri_node_id last_node = velri_graph_node_count(b->graph) - 1U;
    const bool dyn = out.is_seq_dynamic;
    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_GATED_MLP, first_node, last_node, 8U, params->quantize_out ? 3U : 1U, dyn);
    reg.inputs[0] = x.view_id;
    if (x_scale_or_none.valid) {
        reg.inputs[1] = x_scale_or_none.view_id;
    }
    for (uint32_t p = 0U; p < 2U; ++p) {
        reg.inputs[2U + 3U * p] = projs[p].w.view_id;
        if (projs[p].bias_or_none.valid) {
            reg.inputs[3U + 3U * p] = projs[p].bias_or_none.view_id;
        }
        if (projs[p].w_scale_or_none.valid) {
            reg.inputs[4U + 3U * p] = projs[p].w_scale_or_none.view_id;
        }
    }
    reg.outputs[0] = out.view_id;
    if (params->quantize_out) {
        reg.outputs[1] = q_out.view_id;
        reg.outputs[2] = s_out.view_id;
    }
    reg.attr.gated_mlp.desc = desc;
    reg.attr.gated_mlp.act_kind = params->act_kind;
    reg.attr.gated_mlp.clamp_limit = params->clamp_limit;
    reg.attr.gated_mlp.quantize_out = params->quantize_out;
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

velri_tensor velri_region_linear_residual(velri_builder *b, velri_tensor x,
                                          velri_tensor x_scale_or_none,
                                          const velri_linear_proj_arg *proj,
                                          velri_tensor residual) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_linear_desc desc;
    velri_dtype y_dt = VELRI_DTYPE_F32;
    if (!infer_linear_desc(x, x_scale_or_none, proj, &desc, &y_dt) || y_dt != VELRI_DTYPE_F32 ||
        !residual.valid || residual.rank != 2U || residual.dtype != VELRI_DTYPE_F32 ||
        residual.device_id != b->compute_dev || residual.dims[0] != x.dims[0] ||
        residual.dims[1] != proj->w.dims[0]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic || residual.is_seq_dynamic ||
                     (x_scale_or_none.valid && x_scale_or_none.is_seq_dynamic);
    const size_t y_dims[2] = {x.dims[0], proj->w.dims[0]};
    velri_tensor tmp =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 2U, y_dims);
    if (!tmp.valid) {
        return VELRI_TENSOR_NONE;
    }
    tmp.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;
    if (!emit_linear_node(b, compute_dev, x, x_scale_or_none, proj, &desc, tmp, dyn, &first_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_op_desc add_op = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 2U, 1U);
    add_op.dynamic_seq = dyn;
    add_op.inputs[0] = residual.view_id;
    add_op.inputs[1] = tmp.view_id;
    add_op.outputs[0] = residual.view_id;
    add_op.attr.axpby.alpha = 1.0f;
    add_op.attr.axpby.beta = 1.0f;
    if (!emit_region_op(b, &add_op, compute_dev, &last_node)) {
        return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_LINEAR_RESIDUAL, first_node,
                                                          last_node, 6U, 1U, dyn);
    reg.inputs[0] = x.view_id;
    reg.inputs[1] = proj->w.view_id;
    if (proj->bias_or_none.valid) {
        reg.inputs[2] = proj->bias_or_none.view_id;
    }
    if (x_scale_or_none.valid) {
        reg.inputs[3] = x_scale_or_none.view_id;
    }
    if (proj->w_scale_or_none.valid) {
        reg.inputs[4] = proj->w_scale_or_none.view_id;
    }
    reg.inputs[5] = residual.view_id;
    reg.outputs[0] = residual.view_id;
    reg.attr.linear_residual.desc = desc;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    residual.is_seq_dynamic = dyn;
    return residual;
}

static bool is_dense_fp_weight(velri_dtype dt) {
    return dt == VELRI_DTYPE_F32 || dt == VELRI_DTYPE_F16 || dt == VELRI_DTYPE_BF16;
}

static velri_tensor view_1d_as_3d_head(velri_builder *b, velri_tensor t) {
    if (t.rank == 3U) {
        return t;
    }
    if (t.rank != 1U || t.strides[0] != 1U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_tensor_view tv;
    memset(&tv, 0, sizeof(tv));
    tv.storage_id = t.storage_id;
    tv.dtype = t.dtype;
    tv.rank = 3U;
    tv.dims[0] = 1U;
    tv.dims[1] = 1U;
    tv.dims[2] = t.dims[0];
    tv.strides[0] = t.dims[0];
    tv.strides[1] = t.dims[0];
    tv.strides[2] = 1U;
    tv.byte_offset = t.byte_offset;

    velri_view_id vid = VELRI_INVALID_ID;
    velri_status st = velri_graph_add_view(b->graph, &tv, &vid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    velri_tensor out = {0};
    out.storage_id = tv.storage_id;
    out.view_id = vid;
    out.device_id = t.device_id;
    out.dtype = tv.dtype;
    out.rank = 3U;
    for (uint32_t d = 0U; d < 3U; ++d) {
        out.dims[d] = tv.dims[d];
        out.strides[d] = tv.strides[d];
    }
    out.byte_offset = tv.byte_offset;
    out.is_seq_dynamic = false;
    out.valid = true;
    return out;
}

velri_tensor velri_region_stream_mix(velri_builder *b, velri_tensor x, velri_tensor norm_w,
                                     velri_tensor w_down, velri_tensor w_up,
                                     velri_tensor w_inject_or_none,
                                     const velri_stream_mix_params *params,
                                     velri_tensor *out_inject_or_null) {
    if (out_inject_or_null) *out_inject_or_null = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params || !x.valid || !norm_w.valid || !w_down.valid || !w_up.valid ||
        x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || norm_w.rank != 1U ||
        norm_w.dtype != VELRI_DTYPE_F32 || w_down.rank != 2U || w_up.rank != 2U ||
        params->num_streams == 0U || (x.dims[1] % (size_t)params->num_streams) != 0U ||
        !(params->eps > 0.0f) || !isfinite(params->eps) || !isfinite(params->down_scale) ||
        !isfinite(params->inject_in_scale) || !isfinite(params->inject_out_scale) ||
        !is_dense_fp_weight(w_down.dtype) || w_up.dtype != w_down.dtype ||
        norm_w.dims[0] != x.dims[1] || w_down.dims[1] != x.dims[1] ||
        w_up.dims[0] != x.dims[1] || w_up.dims[1] != w_down.dims[0] ||
        (params->has_inject &&
         (!w_inject_or_none.valid || !out_inject_or_null || w_inject_or_none.rank != 2U ||
          w_inject_or_none.dtype != w_down.dtype ||
          w_inject_or_none.dims[0] != (size_t)params->num_streams ||
          w_inject_or_none.dims[1] != x.dims[1])) ||
        (!params->has_inject && w_inject_or_none.valid)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic;
    const size_t max_t = x.dims[0];
    const size_t gd = x.dims[1];
    const size_t d_dim = gd / (size_t)params->num_streams;
    const size_t r_dim = w_down.dims[0];
    const velri_linear_desc lin_desc = {
        .x_dtype = VELRI_DTYPE_F32,
        .w_dtype = w_down.dtype,
        .y_dtype = VELRI_DTYPE_F32,
        .has_x_scale = false,
        .has_w_scale = false,
    };

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    /* 1. Grouped RMSNorm across `num_streams` streams -> `xn [T, G*D]`. */
    const size_t gd_dims[2] = {max_t, gd};
    velri_tensor xn = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                               VELRI_DTYPE_F32, 2U, gd_dims);
    if (!xn.valid) return VELRI_TENSOR_NONE;
    xn.is_seq_dynamic = dyn;

    velri_op_desc rms_op = velri_b_int_init_op_desc(VELRI_OP_RMSNORM, 2U, 1U);
    rms_op.dynamic_seq = dyn;
    rms_op.inputs[0] = x.view_id;
    rms_op.inputs[1] = norm_w.view_id;
    rms_op.outputs[0] = xn.view_id;
    rms_op.attr.rmsnorm.eps = params->eps;
    rms_op.attr.rmsnorm.unit_offset = params->unit_offset;
    rms_op.attr.rmsnorm.num_groups = params->num_streams;
    if (!emit_region_op(b, &rms_op, compute_dev, &first_node)) return VELRI_TENSOR_NONE;

    /* 2. Low-rank projection + scale + SiLU -> `lo [T, R]`. */
    const size_t lo_dims[2] = {max_t, r_dim};
    velri_tensor lo = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                               VELRI_DTYPE_F32, 2U, lo_dims);
    if (!lo.valid) return VELRI_TENSOR_NONE;
    lo.is_seq_dynamic = dyn;
    const velri_linear_proj_arg pd = {
        .w = w_down, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE};
    if (!emit_linear_node(b, compute_dev, xn, VELRI_TENSOR_NONE, &pd, &lin_desc, lo, dyn,
                          nullptr)) {
        return VELRI_TENSOR_NONE;
    }

    velri_op_desc sc_lo = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 1U, 1U);
    sc_lo.dynamic_seq = dyn;
    sc_lo.inputs[0] = lo.view_id;
    sc_lo.outputs[0] = lo.view_id;
    sc_lo.attr.axpby.alpha = params->down_scale;
    sc_lo.attr.axpby.beta = 0.0f;
    if (!emit_region_op(b, &sc_lo, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

    velri_op_desc silu_lo = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    silu_lo.dynamic_seq = dyn;
    silu_lo.inputs[0] = lo.view_id;
    silu_lo.outputs[0] = lo.view_id;
    silu_lo.attr.activation.kind = VELRI_ACT_SILU;
    if (!emit_region_op(b, &silu_lo, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

    /* 3. Up projection + sigmoid -> `gate [T, G*D]`. */
    velri_tensor gate = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                 VELRI_DTYPE_F32, 2U, gd_dims);
    if (!gate.valid) return VELRI_TENSOR_NONE;
    gate.is_seq_dynamic = dyn;
    const velri_linear_proj_arg pu = {
        .w = w_up, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE};
    if (!emit_linear_node(b, compute_dev, lo, VELRI_TENSOR_NONE, &pu, &lin_desc, gate, dyn,
                          nullptr)) {
        return VELRI_TENSOR_NONE;
    }

    velri_op_desc sig_g = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    sig_g.dynamic_seq = dyn;
    sig_g.inputs[0] = gate.view_id;
    sig_g.outputs[0] = gate.view_id;
    sig_g.attr.activation.kind = VELRI_ACT_SIGMOID;
    if (!emit_region_op(b, &sig_g, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

    /* 4. Weighted stream mean: mean_g(gate * xn) -> `out [T, D]`. */
    velri_op_desc mul_g = velri_b_int_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
    mul_g.dynamic_seq = dyn;
    mul_g.inputs[0] = gate.view_id;
    mul_g.inputs[1] = xn.view_id;
    mul_g.outputs[0] = gate.view_id;
    if (!emit_region_op(b, &mul_g, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

    velri_tensor prod3 = velri_b_reshape_2d_to_3d(b, gate, params->num_streams, d_dim);
    if (!prod3.valid) return VELRI_TENSOR_NONE;
    const size_t mean3_dims[3] = {max_t, 1U, d_dim};
    velri_tensor mean3 = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                  VELRI_DTYPE_F32, 3U, mean3_dims);
    if (!mean3.valid) return VELRI_TENSOR_NONE;
    mean3.is_seq_dynamic = dyn;

    velri_op_desc mean_op = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 1U, 1U);
    mean_op.dynamic_seq = dyn;
    mean_op.inputs[0] = prod3.view_id;
    mean_op.outputs[0] = mean3.view_id;
    mean_op.attr.axis_op.op = VELRI_AXIS_MEAN_G;
    mean_op.attr.axis_op.scale = 1.0f;
    if (!emit_region_op(b, &mean_op, compute_dev, &last_node)) return VELRI_TENSOR_NONE;

    velri_tensor out = velri_b_reshape_3d_to_2d(b, mean3);
    if (!out.valid) return VELRI_TENSOR_NONE;
    out.is_seq_dynamic = dyn;

    /* 5. Optional injection gate: inject_out_scale * sigmoid(inject_in_scale * (w_inject @ xn)). */
    velri_tensor inj = VELRI_TENSOR_NONE;
    if (params->has_inject) {
        const size_t inj_dims[2] = {max_t, (size_t)params->num_streams};
        inj = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 2U,
                                       inj_dims);
        if (!inj.valid) return VELRI_TENSOR_NONE;
        inj.is_seq_dynamic = dyn;
        const velri_linear_proj_arg pi = {.w = w_inject_or_none,
                                          .bias_or_none = VELRI_TENSOR_NONE,
                                          .w_scale_or_none = VELRI_TENSOR_NONE};
        if (!emit_linear_node(b, compute_dev, xn, VELRI_TENSOR_NONE, &pi, &lin_desc, inj, dyn,
                              nullptr)) {
            return VELRI_TENSOR_NONE;
        }
        velri_op_desc sc_in = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 1U, 1U);
        sc_in.dynamic_seq = dyn;
        sc_in.inputs[0] = inj.view_id;
        sc_in.outputs[0] = inj.view_id;
        sc_in.attr.axpby.alpha = params->inject_in_scale;
        sc_in.attr.axpby.beta = 0.0f;
        if (!emit_region_op(b, &sc_in, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

        velri_op_desc sig_i = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
        sig_i.dynamic_seq = dyn;
        sig_i.inputs[0] = inj.view_id;
        sig_i.outputs[0] = inj.view_id;
        sig_i.attr.activation.kind = VELRI_ACT_SIGMOID;
        if (!emit_region_op(b, &sig_i, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

        velri_op_desc sc_out = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 1U, 1U);
        sc_out.dynamic_seq = dyn;
        sc_out.inputs[0] = inj.view_id;
        sc_out.outputs[0] = inj.view_id;
        sc_out.attr.axpby.alpha = params->inject_out_scale;
        sc_out.attr.axpby.beta = 0.0f;
        if (!emit_region_op(b, &sc_out, compute_dev, &last_node)) return VELRI_TENSOR_NONE;
    }

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_STREAM_MIX, first_node, last_node, params->has_inject ? 5U : 4U,
        params->has_inject ? 2U : 1U, dyn);
    reg.inputs[0] = x.view_id;
    reg.inputs[1] = norm_w.view_id;
    reg.inputs[2] = w_down.view_id;
    reg.inputs[3] = w_up.view_id;
    if (params->has_inject) {
        reg.inputs[4] = w_inject_or_none.view_id;
    }
    reg.outputs[0] = out.view_id;
    if (params->has_inject) {
        reg.outputs[1] = inj.view_id;
    }
    reg.attr.stream_mix.num_streams = params->num_streams;
    reg.attr.stream_mix.eps = params->eps;
    reg.attr.stream_mix.unit_offset = params->unit_offset;
    reg.attr.stream_mix.down_scale = params->down_scale;
    reg.attr.stream_mix.inject_in_scale = params->inject_in_scale;
    reg.attr.stream_mix.inject_out_scale = params->inject_out_scale;
    reg.attr.stream_mix.has_inject = params->has_inject;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    if (params->has_inject) {
        *out_inject_or_null = inj;
    }
    return out;
}

velri_tensor velri_region_stream_combine(velri_builder *b, velri_tensor res_streams,
                                         velri_tensor block_out, velri_tensor inject,
                                         uint32_t num_streams) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    size_t gd = 0U;
    if (!res_streams.valid || !block_out.valid || !inject.valid || res_streams.rank != 2U ||
        block_out.rank != 2U || inject.rank != 2U || res_streams.dtype != VELRI_DTYPE_F32 ||
        block_out.dtype != VELRI_DTYPE_F32 || inject.dtype != VELRI_DTYPE_F32 ||
        res_streams.device_id != b->compute_dev || num_streams == 0U ||
        inject.dims[1] != (size_t)num_streams || res_streams.dims[0] != block_out.dims[0] ||
        res_streams.dims[0] != inject.dims[0] ||
        velri_mul_overflow_size((size_t)num_streams, block_out.dims[1], &gd) ||
        res_streams.dims[1] != gd) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn =
        res_streams.is_seq_dynamic || block_out.is_seq_dynamic || inject.is_seq_dynamic;

    velri_tensor out3 = velri_b_reshape_2d_to_3d(b, block_out, 1U, block_out.dims[1]);
    velri_tensor inj3 = velri_b_reshape_2d_to_3d(b, inject, num_streams, 1U);
    if (!out3.valid || !inj3.valid) return VELRI_TENSOR_NONE;

    const size_t sc_dims[3] = {res_streams.dims[0], (size_t)num_streams, block_out.dims[1]};
    velri_tensor scaled3 = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                    VELRI_DTYPE_F32, 3U, sc_dims);
    if (!scaled3.valid) return VELRI_TENSOR_NONE;
    scaled3.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc bm_op = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 2U, 1U);
    bm_op.dynamic_seq = dyn;
    bm_op.inputs[0] = out3.view_id;
    bm_op.inputs[1] = inj3.view_id;
    bm_op.outputs[0] = scaled3.view_id;
    bm_op.attr.axis_op.op = VELRI_AXIS_BCAST_MUL;
    bm_op.attr.axis_op.scale = 1.0f;
    if (!emit_region_op(b, &bm_op, compute_dev, &first_node)) return VELRI_TENSOR_NONE;

    velri_tensor scaled2 = velri_b_reshape_3d_to_2d(b, scaled3);
    if (!scaled2.valid) return VELRI_TENSOR_NONE;

    const bool out_of_place =
        (res_streams.dims[0] == 1U && res_streams.storage_id < b->graph->num_storages &&
         b->graph->storages[res_streams.storage_id].kind != VELRI_STORAGE_STATE);
    velri_tensor out_streams = res_streams;
    if (out_of_place) {
        out_streams = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                               VELRI_DTYPE_F32, 2U, res_streams.dims);
        if (!out_streams.valid) return VELRI_TENSOR_NONE;
    }

    velri_op_desc add_op = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 2U, 1U);
    add_op.dynamic_seq = dyn;
    add_op.inputs[0] = res_streams.view_id;
    add_op.inputs[1] = scaled2.view_id;
    add_op.outputs[0] = out_streams.view_id;
    add_op.attr.axpby.alpha = 1.0f;
    add_op.attr.axpby.beta = 1.0f;
    if (!emit_region_op(b, &add_op, compute_dev, &last_node)) return VELRI_TENSOR_NONE;

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_STREAM_COMBINE, first_node,
                                                          last_node, 3U, 1U, dyn);
    reg.inputs[0] = res_streams.view_id;
    reg.inputs[1] = block_out.view_id;
    reg.inputs[2] = inject.view_id;
    reg.outputs[0] = out_streams.view_id;
    reg.attr.stream_combine.num_streams = num_streams;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    out_streams.is_seq_dynamic = dyn;
    return out_streams;
}

bool velri_region_recurrent_gate(velri_builder *b, velri_tensor x, velri_tensor w_b,
                                 velri_tensor w_a, velri_tensor dt_bias, velri_tensor a_log,
                                 velri_tensor *out_beta, velri_tensor *out_g) {
    if (out_beta) *out_beta = VELRI_TENSOR_NONE;
    if (out_g) *out_g = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!out_beta || !out_g || !x.valid || !w_b.valid || !w_a.valid || !dt_bias.valid ||
        !a_log.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32 || w_b.rank != 2U ||
        w_a.rank != 2U || !is_dense_fp_weight(w_b.dtype) || w_a.dtype != w_b.dtype ||
        w_b.dims[1] != x.dims[1] || w_a.dims[1] != x.dims[1] || w_a.dims[0] != w_b.dims[0] ||
        dt_bias.dtype != VELRI_DTYPE_F32 || a_log.dtype != VELRI_DTYPE_F32) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    const size_t max_t = x.dims[0];
    const size_t nh = w_b.dims[0];
    velri_tensor dt3 = view_1d_as_3d_head(b, dt_bias);
    velri_tensor al3 = view_1d_as_3d_head(b, a_log);
    if (!dt3.valid || !al3.valid || dt3.dims[0] != 1U || dt3.dims[1] != 1U || dt3.dims[2] != nh ||
        al3.dims[0] != 1U || al3.dims[1] != 1U || al3.dims[2] != nh) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic;
    const velri_linear_desc lin_desc = {
        .x_dtype = VELRI_DTYPE_F32,
        .w_dtype = w_b.dtype,
        .y_dtype = VELRI_DTYPE_F32,
        .has_x_scale = false,
        .has_w_scale = false,
    };

    const size_t h_dims[2] = {max_t, nh};
    velri_tensor beta = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                 VELRI_DTYPE_F32, 2U, h_dims);
    velri_tensor a_lin = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                  VELRI_DTYPE_F32, 2U, h_dims);
    if (!beta.valid || !a_lin.valid) return false;
    beta.is_seq_dynamic = dyn;
    a_lin.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    const velri_linear_proj_arg pb = {
        .w = w_b, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE};
    const velri_linear_proj_arg pa = {
        .w = w_a, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE};
    if (!emit_linear_node(b, compute_dev, x, VELRI_TENSOR_NONE, &pb, &lin_desc, beta, dyn,
                          &first_node) ||
        !emit_linear_node(b, compute_dev, x, VELRI_TENSOR_NONE, &pa, &lin_desc, a_lin, dyn,
                          nullptr)) {
        return false;
    }

    velri_op_desc sig_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    sig_op.dynamic_seq = dyn;
    sig_op.inputs[0] = beta.view_id;
    sig_op.outputs[0] = beta.view_id;
    sig_op.attr.activation.kind = VELRI_ACT_SIGMOID;
    if (!emit_region_op(b, &sig_op, compute_dev, nullptr)) return false;

    velri_tensor a3 = velri_b_reshape_2d_to_3d(b, a_lin, 1U, nh);
    if (!a3.valid) return false;
    const size_t h3_dims[3] = {max_t, 1U, nh};
    velri_tensor a_biased = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                     VELRI_DTYPE_F32, 3U, h3_dims);
    velri_tensor exp_a = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                  VELRI_DTYPE_F32, 3U, al3.dims);
    velri_tensor g3 = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                               VELRI_DTYPE_F32, 3U, h3_dims);
    if (!a_biased.valid || !exp_a.valid || !g3.valid) return false;
    a_biased.is_seq_dynamic = dyn;
    g3.is_seq_dynamic = dyn;

    velri_op_desc add_b = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 2U, 1U);
    add_b.dynamic_seq = dyn;
    add_b.inputs[0] = a3.view_id;
    add_b.inputs[1] = dt3.view_id;
    add_b.outputs[0] = a_biased.view_id;
    add_b.attr.axis_op.op = VELRI_AXIS_BCAST_ADD;
    add_b.attr.axis_op.scale = 1.0f;
    if (!emit_region_op(b, &add_b, compute_dev, nullptr)) return false;

    velri_op_desc sp_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    sp_op.dynamic_seq = dyn;
    sp_op.inputs[0] = a_biased.view_id;
    sp_op.outputs[0] = a_biased.view_id;
    sp_op.attr.activation.kind = VELRI_ACT_SOFTPLUS;
    if (!emit_region_op(b, &sp_op, compute_dev, nullptr)) return false;

    velri_op_desc exp_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    exp_op.dynamic_seq = false;
    exp_op.inputs[0] = al3.view_id;
    exp_op.outputs[0] = exp_a.view_id;
    exp_op.attr.activation.kind = VELRI_ACT_EXP;
    if (!emit_region_op(b, &exp_op, compute_dev, nullptr)) return false;

    velri_op_desc mul_g = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 2U, 1U);
    mul_g.dynamic_seq = dyn;
    mul_g.inputs[0] = a_biased.view_id;
    mul_g.inputs[1] = exp_a.view_id;
    mul_g.outputs[0] = g3.view_id;
    mul_g.attr.axis_op.op = VELRI_AXIS_BCAST_MUL;
    mul_g.attr.axis_op.scale = -1.0f;
    if (!emit_region_op(b, &mul_g, compute_dev, &last_node)) return false;

    velri_tensor g = velri_b_reshape_3d_to_2d(b, g3);
    if (!g.valid) return false;
    g.is_seq_dynamic = dyn;

    velri_graph_region reg = velri_b_int_init_region_desc(VELRI_REGION_RECURRENT_GATE, first_node,
                                                          last_node, 5U, 2U, dyn);
    reg.inputs[0] = x.view_id;
    reg.inputs[1] = w_b.view_id;
    reg.inputs[2] = w_a.view_id;
    reg.inputs[3] = dt_bias.view_id;
    reg.inputs[4] = a_log.view_id;
    reg.outputs[0] = beta.view_id;
    reg.outputs[1] = g.view_id;
    reg.attr.recurrent_gate.w_dtype = w_b.dtype;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    *out_beta = beta;
    *out_g = g;
    return true;
}

velri_tensor velri_region_conv1d_act(velri_builder *b, velri_tensor x, velri_tensor w,
                                     velri_tensor state_or_none, uint32_t kernel_size,
                                     uint32_t dilation, velri_act_kind act_kind) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || x.rank != 2U || w.rank != 2U || x.dtype != VELRI_DTYPE_F32 ||
        !is_dense_fp_weight(w.dtype) || kernel_size == 0U || kernel_size > 16U || dilation == 0U ||
        w.dims[0] != x.dims[1] || w.dims[1] != (size_t)kernel_size) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const bool has_state = (kernel_size > 1U);
    if (has_state && (!state_or_none.valid || state_or_none.rank != 2U ||
                      state_or_none.dtype != VELRI_DTYPE_F32 ||
                      state_or_none.device_id != b->compute_dev)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!has_state && state_or_none.valid) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic;
    velri_tensor y = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                              VELRI_DTYPE_F32, 2U, x.dims);
    if (!y.valid) return VELRI_TENSOR_NONE;
    y.is_seq_dynamic = dyn;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc conv_op =
        velri_b_int_init_op_desc(VELRI_OP_CONV1D, has_state ? 3U : 2U, has_state ? 2U : 1U);
    conv_op.dynamic_seq = dyn;
    conv_op.inputs[0] = x.view_id;
    conv_op.inputs[1] = w.view_id;
    if (has_state) conv_op.inputs[2] = state_or_none.view_id;
    conv_op.outputs[0] = y.view_id;
    if (has_state) conv_op.outputs[1] = state_or_none.view_id;
    conv_op.attr.conv1d.kernel_size = kernel_size;
    conv_op.attr.conv1d.dilation = dilation;
    if (!emit_region_op(b, &conv_op, compute_dev, &first_node)) return VELRI_TENSOR_NONE;

    velri_op_desc act_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    act_op.dynamic_seq = dyn;
    act_op.inputs[0] = y.view_id;
    act_op.outputs[0] = y.view_id;
    act_op.attr.activation.kind = act_kind;
    if (!emit_region_op(b, &act_op, compute_dev, &last_node)) return VELRI_TENSOR_NONE;

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_CONV1D_ACT, first_node, last_node, has_state ? 3U : 2U, has_state ? 2U : 1U,
        dyn);
    reg.inputs[0] = x.view_id;
    reg.inputs[1] = w.view_id;
    if (has_state) reg.inputs[2] = state_or_none.view_id;
    reg.outputs[0] = y.view_id;
    if (has_state) reg.outputs[1] = state_or_none.view_id;
    reg.attr.conv1d_act.kernel_size = kernel_size;
    reg.attr.conv1d_act.dilation = dilation;
    reg.attr.conv1d_act.act_kind = act_kind;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    return y;
}

velri_tensor velri_region_gated_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor z,
                                        velri_tensor weight_or_none,
                                        const velri_gated_rmsnorm_params *params) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!params || !x.valid || !z.valid || x.rank != 2U || z.rank != 2U ||
        x.dtype != VELRI_DTYPE_F32 || z.dtype != VELRI_DTYPE_F32 ||
        x.dims[0] != z.dims[0] || x.dims[1] != z.dims[1] || params->num_groups == 0U ||
        (x.dims[1] % (size_t)params->num_groups) != 0U ||
        !(params->eps > 0.0f) || !isfinite(params->eps)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t d_dim = x.dims[1] / (size_t)params->num_groups;
    if (weight_or_none.valid &&
        (weight_or_none.rank != 1U || weight_or_none.dtype != VELRI_DTYPE_F32 ||
         weight_or_none.dims[0] != d_dim)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const bool dyn = x.is_seq_dynamic || z.is_seq_dynamic;
    velri_tensor out = x;
    if (!params->inplace_x || x.device_id != compute_dev || x.storage_id == z.storage_id ||
        x.strides[1] != 1U || x.strides[0] != x.dims[1]) {
        out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 2U,
                                       x.dims);
        if (!out.valid) return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = dyn;

    velri_tensor x3 = velri_b_reshape_2d_to_3d(b, x, params->num_groups, d_dim);
    velri_tensor out3 = velri_b_reshape_2d_to_3d(b, out, params->num_groups, d_dim);
    if (!x3.valid || !out3.valid) return VELRI_TENSOR_NONE;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc rms_op =
        velri_b_int_init_op_desc(VELRI_OP_RMSNORM, weight_or_none.valid ? 2U : 1U, 1U);
    rms_op.dynamic_seq = dyn;
    rms_op.inputs[0] = x3.view_id;
    if (weight_or_none.valid) rms_op.inputs[1] = weight_or_none.view_id;
    rms_op.outputs[0] = out3.view_id;
    rms_op.attr.rmsnorm.eps = params->eps;
    rms_op.attr.rmsnorm.unit_offset = params->unit_offset;
    if (!emit_region_op(b, &rms_op, compute_dev, &first_node)) return VELRI_TENSOR_NONE;

    velri_tensor z_act = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                  VELRI_DTYPE_F32, 2U, z.dims);
    if (!z_act.valid) return VELRI_TENSOR_NONE;
    z_act.is_seq_dynamic = dyn;

    velri_op_desc act_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    act_op.dynamic_seq = dyn;
    act_op.inputs[0] = z.view_id;
    act_op.outputs[0] = z_act.view_id;
    act_op.attr.activation.kind = params->act_kind;
    if (!emit_region_op(b, &act_op, compute_dev, nullptr)) return VELRI_TENSOR_NONE;

    velri_op_desc mul_op = velri_b_int_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
    mul_op.dynamic_seq = dyn;
    mul_op.inputs[0] = out.view_id;
    mul_op.inputs[1] = z_act.view_id;
    mul_op.outputs[0] = out.view_id;
    if (!emit_region_op(b, &mul_op, compute_dev, &last_node)) return VELRI_TENSOR_NONE;

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_GATED_RMSNORM, first_node, last_node, weight_or_none.valid ? 3U : 2U, 1U, dyn);
    reg.inputs[0] = x.view_id;
    reg.inputs[1] = z.view_id;
    if (weight_or_none.valid) reg.inputs[2] = weight_or_none.view_id;
    reg.outputs[0] = out.view_id;
    reg.attr.gated_rmsnorm.num_groups = params->num_groups;
    reg.attr.gated_rmsnorm.eps = params->eps;
    reg.attr.gated_rmsnorm.unit_offset = params->unit_offset;
    reg.attr.gated_rmsnorm.act_kind = params->act_kind;
    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    return out;
}

bool velri_region_sparse_index_topk(velri_builder *b, velri_tensor q, velri_tensor k_pool,
                                    const velri_sparse_index_topk_params *params,
                                    velri_tensor *out_indices, velri_tensor *out_values) {
    if (out_indices) *out_indices = VELRI_TENSOR_NONE;
    if (out_values) *out_values = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!params || !out_indices || !q.valid || q.rank != 2U ||
        q.dtype != VELRI_DTYPE_F32 || !k_pool.valid || k_pool.rank != 3U ||
        (k_pool.dtype != VELRI_DTYPE_F32 && k_pool.dtype != VELRI_DTYPE_F16) ||
        params->n_heads == 0U || params->head_dim == 0U || params->k == 0U ||
        params->kv_block_div == 0U || k_pool.dims[0] == 0U || k_pool.dims[1] != 1U ||
        k_pool.dims[2] != (size_t)params->head_dim || k_pool.dims[0] > (size_t)UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    size_t q_cols = 0U;
    if (velri_mul_overflow_size((size_t)params->n_heads, (size_t)params->head_dim, &q_cols) ||
        q.dims[1] != q_cols) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    const float eff_scale =
        (params->scale > 0.0f) ? params->scale : (1.0f / sqrtf((float)params->head_dim));
    const float eff_out_scale = (params->out_scale > 0.0f) ? params->out_scale : 1.0f;
    if (!isfinite(eff_scale) || eff_scale <= 0.0f || !isfinite(eff_out_scale) ||
        eff_out_scale <= 0.0f) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }

    const velri_device_id compute_dev = b->compute_dev;
    const size_t max_t = q.dims[0];
    const size_t max_blocks = k_pool.dims[0];

    /* Reference subgraph: BMM_SEQ_NT -> ReLU (in-place) -> AXIS_MEAN_G -> TOPK.
     * When a backend claims VELRI_REGION_SPARSE_INDEX_TOPK, `raw_sc` and `sum3` are elided
     * completely before scratch arena packing. */
    const size_t raw_dims[3] = {max_t, (size_t)params->n_heads, max_blocks};
    velri_tensor raw_sc =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 3U,
                                 raw_dims);
    if (!raw_sc.valid) return false;
    raw_sc.is_seq_dynamic = true;

    const size_t sum_dims[3] = {max_t, 1U, max_blocks};
    velri_tensor sum3 =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 3U,
                                 sum_dims);
    if (!sum3.valid) return false;
    sum3.is_seq_dynamic = true;
    velri_tensor sum2 = velri_b_reshape_3d_to_2d(b, sum3);
    if (!sum2.valid) return false;

    const size_t out_dims[2] = {max_t, (size_t)params->k};
    velri_tensor idx =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_I32, 2U,
                                 out_dims);
    velri_tensor val =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, VELRI_DTYPE_F32, 2U,
                                 out_dims);
    if (!idx.valid || !val.valid) return false;
    idx.is_seq_dynamic = true;
    val.is_seq_dynamic = true;

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc bmm_op = velri_b_int_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
    bmm_op.dynamic_seq = true;
    bmm_op.inputs[0] = q.view_id;
    bmm_op.inputs[1] = k_pool.view_id;
    bmm_op.outputs[0] = raw_sc.view_id;
    bmm_op.attr.batched_matmul.layout = VELRI_BMM_SEQ_NT;
    bmm_op.attr.batched_matmul.n_heads = params->n_heads;
    bmm_op.attr.batched_matmul.n_groups = 1U;
    bmm_op.attr.batched_matmul.in_dim = params->head_dim;
    bmm_op.attr.batched_matmul.out_dim = (uint32_t)max_blocks;
    bmm_op.attr.batched_matmul.scale = eff_scale;
    bmm_op.attr.batched_matmul.dynamic_kv = true;
    bmm_op.attr.batched_matmul.kv_div = params->kv_block_div;
    bmm_op.attr.batched_matmul.max_ctx = params->max_ctx;
    if (!emit_region_op(b, &bmm_op, compute_dev, &first_node)) return false;

    velri_op_desc relu_op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    relu_op.dynamic_seq = true;
    relu_op.inputs[0] = raw_sc.view_id;
    relu_op.outputs[0] = raw_sc.view_id;
    relu_op.attr.activation.kind = VELRI_ACT_RELU;
    if (!emit_region_op(b, &relu_op, compute_dev, nullptr)) return false;

    velri_op_desc mean_op = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, 1U, 1U);
    mean_op.dynamic_seq = true;
    mean_op.inputs[0] = raw_sc.view_id;
    mean_op.outputs[0] = sum3.view_id;
    mean_op.attr.axis_op.op = VELRI_AXIS_MEAN_G;
    mean_op.attr.axis_op.scale = eff_out_scale * (float)params->n_heads;
    if (!emit_region_op(b, &mean_op, compute_dev, nullptr)) return false;

    velri_op_desc topk_op = velri_b_int_init_op_desc(VELRI_OP_TOPK, 1U, 2U);
    topk_op.dynamic_seq = true;
    topk_op.inputs[0] = sum2.view_id;
    topk_op.outputs[0] = idx.view_id;
    topk_op.outputs[1] = val.view_id;
    topk_op.attr.topk.k = params->k;
    topk_op.attr.topk.pre_act = VELRI_TOPK_ACT_NONE;
    topk_op.attr.topk.renormalize = false;
    topk_op.attr.topk.dynamic_kv = true;
    topk_op.attr.topk.kv_block_div = params->kv_block_div;
    topk_op.attr.topk.kv_causal = params->kv_causal;
    if (!emit_region_op(b, &topk_op, compute_dev, &last_node)) return false;

    velri_graph_region reg = velri_b_int_init_region_desc(
        VELRI_REGION_SPARSE_INDEX_TOPK, first_node, last_node, 2U, out_values ? 2U : 1U, true);
    reg.inputs[0] = q.view_id;
    reg.inputs[1] = k_pool.view_id;
    reg.outputs[0] = idx.view_id;
    if (out_values) {
        reg.outputs[1] = val.view_id;
    }
    reg.attr.sparse_index_topk.n_heads = params->n_heads;
    reg.attr.sparse_index_topk.head_dim = params->head_dim;
    reg.attr.sparse_index_topk.k = params->k;
    reg.attr.sparse_index_topk.kv_block_div = params->kv_block_div;
    reg.attr.sparse_index_topk.max_ctx = params->max_ctx;
    reg.attr.sparse_index_topk.scale = eff_scale;
    reg.attr.sparse_index_topk.out_scale = eff_out_scale;
    reg.attr.sparse_index_topk.kv_causal = params->kv_causal;

    velri_status st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    *out_indices = idx;
    if (out_values) {
        *out_values = val;
    }
    return true;
}
