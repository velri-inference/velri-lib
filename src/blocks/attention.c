#include "blocks_internal.h"

/* ---- SDPA Core Primitive Emitter (Pure MatOps + Semantic VELRI_REGION_SDPA) ---- */

static bool validate_attention_dims_scale(velri_builder *b, uint32_t n_heads, uint32_t n_kv_heads,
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

static velri_tensor emit_sdpa(velri_builder *b, velri_tensor q, velri_tensor k_in,
                              velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                              uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim_k,
                              uint32_t head_dim_v, float scale, uint32_t sliding_window,
                              bool causal, uint32_t logical_max_ctx, bool ring_kv, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    uint32_t dv = head_dim_v ? head_dim_v : head_dim_k;
    if (!q.valid || !k_in.valid || !v_in.valid || !k_cache.valid || !v_cache.valid ||
        q.rank != 2U || k_cache.rank != 3U || v_cache.rank != 3U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!validate_attention_dims_scale(b, n_heads, n_kv_heads, head_dim_k, dv, scale)) {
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
     * implementing only the 15 pure MatOps execute the graph directly with zero extra code. */
    const size_t max_t = q.dims[0];
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)head_dim_k));

    velri_node_id first_node = VELRI_INVALID_ID;
    velri_node_id last_node = VELRI_INVALID_ID;

    velri_op_desc k_wr = velri_blocks_init_op_desc(VELRI_OP_SLICE_WRITE, 1U, 1U);
    k_wr.dynamic_seq = true;
    k_wr.inputs[0] = k_in.view_id;
    k_wr.outputs[0] = k_cache.view_id;
    k_wr.attr.slice_write.max_ctx = eff_max_ctx;
    k_wr.attr.slice_write.ring_wrap = ring_kv;
    velri_status st = velri_graph_add_op(b->graph, &k_wr, compute_dev, &first_node);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    bool shared_prefix_kv = velri_kv_views_share_prefix(
        k_in.storage_id, k_in.byte_offset, k_in.strides[0], v_in.storage_id, v_in.byte_offset,
        v_in.strides[0], k_cache.storage_id, k_cache.byte_offset, k_cache.strides[0],
        k_cache.strides[1], v_cache.storage_id, v_cache.byte_offset, v_cache.strides[0],
        v_cache.strides[1], n_kv_heads, head_dim_k, dv);
    if (!shared_prefix_kv) {
        velri_op_desc v_wr = velri_blocks_init_op_desc(VELRI_OP_SLICE_WRITE, 1U, 1U);
        v_wr.dynamic_seq = true;
        v_wr.inputs[0] = v_in.view_id;
        v_wr.outputs[0] = v_cache.view_id;
        v_wr.attr.slice_write.max_ctx = eff_max_ctx;
        v_wr.attr.slice_write.ring_wrap = ring_kv;
        if (!velri_blocks_emit_op_on(b, &v_wr, compute_dev)) {
            return VELRI_TENSOR_NONE;
        }
    }

    const size_t score_dims[3] = {max_t, (size_t)n_heads, cache_len};
    velri_tensor scores = velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev,
                                                    VELRI_DTYPE_F32, 3U, score_dims);
    if (!scores.valid) {
        return VELRI_TENSOR_NONE;
    }
    scores.is_seq_dynamic = true;

    velri_op_desc qk_op = velri_blocks_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
    qk_op.dynamic_seq = true;
    qk_op.inputs[0] = q.view_id;
    qk_op.inputs[1] = k_cache.view_id;
    qk_op.outputs[0] = scores.view_id;
    qk_op.attr.batched_matmul.layout = VELRI_BMM_SEQ_NT;
    qk_op.attr.batched_matmul.n_heads = n_heads;
    qk_op.attr.batched_matmul.n_groups = n_kv_heads;
    qk_op.attr.batched_matmul.in_dim = head_dim_k;
    qk_op.attr.batched_matmul.out_dim = (uint32_t)cache_len;
    qk_op.attr.batched_matmul.scale = eff_scale;
    qk_op.attr.batched_matmul.dynamic_kv = true;
    qk_op.attr.batched_matmul.max_ctx = eff_max_ctx;
    qk_op.attr.batched_matmul.ring_kv = ring_kv;
    if (!velri_blocks_emit_op_on(b, &qk_op, compute_dev)) {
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

    velri_op_desc pv_op = velri_blocks_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
    pv_op.dynamic_seq = true;
    pv_op.inputs[0] = scores.view_id;
    pv_op.inputs[1] = v_cache.view_id;
    pv_op.outputs[0] = out.view_id;
    pv_op.attr.batched_matmul.layout = VELRI_BMM_SEQ_NN;
    pv_op.attr.batched_matmul.n_heads = n_heads;
    pv_op.attr.batched_matmul.n_groups = n_kv_heads;
    pv_op.attr.batched_matmul.in_dim = (uint32_t)cache_len;
    pv_op.attr.batched_matmul.out_dim = dv;
    pv_op.attr.batched_matmul.scale = 1.0f;
    pv_op.attr.batched_matmul.dynamic_kv = true;
    pv_op.attr.batched_matmul.max_ctx = eff_max_ctx;
    pv_op.attr.batched_matmul.ring_kv = ring_kv;
    st = velri_graph_add_op(b->graph, &pv_op, compute_dev, &last_node);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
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

    st = velri_graph_add_region(b->graph, &reg);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }
    return out;
}

velri_tensor velri_b_attention_ex(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                  velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                                  uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim_k,
                                  uint32_t head_dim_v, float scale, uint32_t sliding_window,
                                  bool causal) {
    return emit_sdpa(b, q, k_in, v_in, k_cache, v_cache, n_heads, n_kv_heads, head_dim_k,
                     head_dim_v, scale, sliding_window, causal, 0U, false, false);
}

velri_tensor velri_b_attention_inplace(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                       velri_tensor v_in, velri_tensor k_cache,
                                       velri_tensor v_cache, uint32_t n_heads, uint32_t n_kv_heads,
                                       uint32_t head_dim, float scale, uint32_t sliding_window,
                                       bool causal) {
    return emit_sdpa(b, q, k_in, v_in, k_cache, v_cache, n_heads, n_kv_heads, head_dim, head_dim,
                     scale, sliding_window, causal, 0U, false, true);
}

velri_tensor velri_b_attention(velri_builder *b, velri_tensor q, velri_tensor k_in,
                               velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                               uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                               float scale, uint32_t sliding_window, bool causal) {
    return emit_sdpa(b, q, k_in, v_in, k_cache, v_cache, n_heads, n_kv_heads, head_dim, head_dim,
                     scale, sliding_window, causal, 0U, false, false);
}

/* ---- High-Level Attention Blocks ---- */

static bool validate_attention_common(velri_builder *b, velri_tensor x,
                                      const velri_attention_spec *spec, size_t *out_q_dim,
                                      size_t *out_kv_dim, size_t *out_qkv_dim) {
    size_t row_cap =
        (spec && spec->kv_cache_capacity > spec->max_ctx) ? (size_t)spec->kv_cache_capacity
                                                          : (spec ? (size_t)spec->max_ctx : 0U);
    if (!x.valid || x.rank != 2U || !spec || spec->max_ctx == 0U ||
        x.dims[0] > row_cap || velri_dtype_bytes(spec->dtype) == 0U ||
        !spec->o_name || spec->o_name[0] == '\0') {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    if (!validate_attention_dims_scale(b, spec->n_heads, spec->n_kv_heads, spec->head_dim,
                                       spec->head_dim, spec->scale)) {
        return false;
    }
    if (spec->fused_qkv) {
        if (!spec->qkv_name || spec->qkv_name[0] == '\0') {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return false;
        }
    } else {
        if (!spec->q_name || spec->q_name[0] == '\0' || !spec->k_name || spec->k_name[0] == '\0' ||
            !spec->v_name || spec->v_name[0] == '\0') {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return false;
        }
    }

    size_t q_dim = 0U;
    size_t kv_dim = 0U;
    if (velri_mul_overflow_size((size_t)spec->n_heads, (size_t)spec->head_dim, &q_dim) ||
        velri_mul_overflow_size((size_t)spec->n_kv_heads, (size_t)spec->head_dim, &kv_dim) ||
        q_dim > (size_t)UINT32_MAX || kv_dim > (size_t)UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return false;
    }
    size_t qkv_dim = 0U;
    if (spec->fused_qkv) {
        size_t two_kv = 0U;
        if (velri_mul_overflow_size(2U, kv_dim, &two_kv) ||
            velri_add_overflow_size(q_dim, two_kv, &qkv_dim) || qkv_dim > (size_t)UINT32_MAX) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return false;
        }
    }

    *out_q_dim = q_dim;
    *out_kv_dim = kv_dim;
    *out_qkv_dim = qkv_dim;
    return true;
}

static size_t compute_kv_cache_slots(uint32_t max_ctx, uint32_t sliding_window, size_t max_t,
                                     uint32_t step_hint, bool *out_ring_kv) {
    *out_ring_kv = false;
    if (sliding_window == 0U || sliding_window >= max_ctx) {
        return (size_t)max_ctx;
    }
    size_t step_tokens = (step_hint > 0U && (size_t)step_hint > max_t) ? (size_t)step_hint : max_t;
    size_t need = (size_t)sliding_window + step_tokens - 1U;
    size_t aligned = (need <= SIZE_MAX - 15U) ? ((need + 15U) & ~(size_t)15U) : need;
    if (aligned >= (size_t)max_ctx) {
        return (size_t)max_ctx;
    }
    *out_ring_kv = true;
    return aligned;
}

static velri_tensor alloc_cache_state(velri_builder *b, const char *prefix,
                                      const char *state_prefix, const char *suffix,
                                      const char *kv_cache_scope, velri_dtype dtype,
                                      const size_t dims[3]) {
    const char *spfx = (state_prefix && state_prefix[0] != '\0') ? state_prefix : "attn";
    char name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(b, name, prefix, spfx, suffix)) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_kv = false;
    velri_tensor state = VELRI_TENSOR_NONE;
    if (kv_cache_scope) {
        velri_b_push_scope(b, kv_cache_scope);
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
        pushed_kv = true;
    }
    /* KV cache slots are always written by SLICE_WRITE before any active position reads them. */
    state = velri_b_state_ex(b, name, dtype, 3U, dims, VELRI_STORAGE_FLAG_NO_ZERO_INIT);

cleanup:
    if (pushed_kv) {
        velri_b_pop_scope(b);
    }
    return (b->err == VELRI_OK) ? state : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_attention_core(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                        velri_tensor v_in, velri_tensor k_cache,
                                        velri_tensor v_cache,
                                        const velri_attention_core_spec *spec) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!spec) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    uint32_t dv = spec->head_dim_v ? spec->head_dim_v : spec->head_dim_k;
    return emit_sdpa(b, q, k_in, v_in, k_cache, v_cache, spec->n_heads, spec->n_kv_heads,
                     spec->head_dim_k, dv, spec->scale, spec->sliding_window, spec->causal,
                     spec->max_ctx, spec->ring_kv, spec->inplace_q && dv == spec->head_dim_k);
}

velri_tensor velri_block_latent_attention(velri_builder *b, velri_tensor x, velri_tensor h_lat,
                                          const char *prefix, const velri_attention_spec *spec) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    size_t q_dim = 0U, kv_dim = 0U, qkv_dim = 0U;
    if (!validate_attention_common(b, x, spec, &q_dim, &kv_dim, &qkv_dim)) {
        return VELRI_TENSOR_NONE;
    }
    if (spec->rope.enabled || spec->f16_kv || b->custom_linear_fn != nullptr) {
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    if (!h_lat.valid || h_lat.rank != 2U || h_lat.dims[0] != x.dims[0] || h_lat.dims[1] == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (x.dtype != VELRI_DTYPE_F32 || h_lat.dtype != VELRI_DTYPE_F32 ||
        spec->dtype != VELRI_DTYPE_F32) {
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    if (h_lat.dims[1] > VELRI_ATTN_MAX_HEAD_DIM) {
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    /* Fused [Q|K|V] projection expects a single shared input tensor (`h_lat == x`). */
    if (spec->fused_qkv && (h_lat.storage_id != x.storage_id || h_lat.view_id != x.view_id)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_b_push_scope(b, spec->scope);
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    size_t d_model = x.dims[1];
    uint32_t d_lat = (uint32_t)h_lat.dims[1];

    velri_tensor q = VELRI_TENSOR_NONE;
    velri_tensor w_k = VELRI_TENSOR_NONE;
    velri_tensor w_v = VELRI_TENSOR_NONE;
    velri_tensor b_v = VELRI_TENSOR_NONE;

    if (spec->fused_qkv) {
        velri_tensor qkv_w = VELRI_TENSOR_NONE;
        velri_tensor qkv_b = VELRI_TENSOR_NONE;
        if (!velri_blocks_make_proj_weights(b, prefix, spec->qkv_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, qkv_dim, d_model, spec->qkv_bias,
                                            &qkv_w, &qkv_b)) {
            goto cleanup;
        }
        velri_tensor w_q = velri_b_subview_2d_rows(b, qkv_w, 0U, q_dim);
        w_k = velri_b_subview_2d_rows(b, qkv_w, q_dim, kv_dim);
        w_v = velri_b_subview_2d_rows(b, qkv_w, q_dim + kv_dim, kv_dim);
        velri_tensor b_q = VELRI_TENSOR_NONE;
        if (spec->qkv_bias) {
            b_q = velri_b_subview_1d(b, qkv_b, 0U, q_dim);
            b_v = velri_b_subview_1d(b, qkv_b, q_dim + kv_dim, kv_dim);
        }
        q = velri_b_linear(b, x, w_q, b_q);
    } else {
        q = velri_block_linear(b, x, prefix, spec->q_name, VELRI_DTYPE_F32, q_dim, spec->qkv_bias);
        if (!q.valid ||
            !velri_blocks_make_proj_weights(b, prefix, spec->k_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, kv_dim, d_lat, false, &w_k, nullptr) ||
            !velri_blocks_make_proj_weights(b, prefix, spec->v_name, VELRI_DTYPE_F32,
                                            VELRI_DTYPE_F32, kv_dim, d_lat, spec->qkv_bias, &w_v,
                                            &b_v)) {
            goto cleanup;
        }
    }
    if (b->err != VELRI_OK) {
        goto cleanup;
    }

    velri_tensor q_abs = velri_b_batched_linear(b, q, w_k, VELRI_TENSOR_NONE, spec->n_heads,
                                                spec->n_kv_heads, spec->head_dim, d_lat, true);

    bool ring_kv = false;
    const size_t kv_slots =
        (spec->kv_cache_capacity > 0U)
            ? (size_t)spec->kv_cache_capacity
            : compute_kv_cache_slots(spec->max_ctx, spec->sliding_window, x.dims[0],
                                     spec->kv_ring_step_tokens, &ring_kv);
    const size_t dim_h[3] = {kv_slots, 1U, d_lat};
    velri_tensor h_cache = alloc_cache_state(b, prefix, spec->state_prefix, ".h_cache",
                                             spec->kv_cache_scope, VELRI_DTYPE_F32, dim_h);
    if (!h_cache.valid) {
        goto cleanup;
    }

    const velri_attention_core_spec core = {
        .n_heads = spec->n_heads,
        .n_kv_heads = 1U,
        .head_dim_k = d_lat,
        .head_dim_v = d_lat,
        .sliding_window = spec->sliding_window,
        .max_ctx = ring_kv ? spec->max_ctx : 0U,
        .scale = (spec->scale > 0.0f) ? spec->scale : (1.0f / sqrtf((float)spec->head_dim)),
        .causal = spec->causal,
        .ring_kv = ring_kv,
        .inplace_q = true,
    };
    velri_tensor h_bar =
        velri_block_attention_core(b, q_abs, h_lat, h_lat, h_cache, h_cache, &core);

    velri_tensor attn = velri_b_batched_linear(b, h_bar, w_v, b_v, spec->n_heads, spec->n_kv_heads,
                                               d_lat, spec->head_dim, false);
    out = velri_block_linear(b, attn, prefix, spec->o_name, VELRI_DTYPE_F32, d_model, spec->o_bias);

cleanup:
    if (pushed_scope) {
        velri_b_pop_scope(b);
    }
    return (b->err == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_dense_attention(velri_builder *b, velri_tensor x, const char *prefix,
                                         const velri_attention_spec *spec) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }

    size_t q_dim = 0U, kv_dim = 0U, qkv_dim = 0U;
    if (!validate_attention_common(b, x, spec, &q_dim, &kv_dim, &qkv_dim)) {
        return VELRI_TENSOR_NONE;
    }

    bool pushed_scope = false;
    velri_tensor out = VELRI_TENSOR_NONE;

    if (spec->scope) {
        velri_b_push_scope(b, spec->scope);
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
        pushed_scope = true;
    }

    size_t d_model = x.dims[1];
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, spec->dtype);

    velri_tensor q = VELRI_TENSOR_NONE;
    velri_tensor k = VELRI_TENSOR_NONE;
    velri_tensor v = VELRI_TENSOR_NONE;

    velri_projection_input input = velri_blocks_projection_input(b, x, spec->dtype);
    if (spec->fused_qkv) {
        velri_tensor qkv = velri_blocks_project(b, &input, prefix, spec->qkv_name, spec->dtype,
                                                qkv_dim, spec->qkv_bias);
        q = velri_b_subview_2d_cols(b, qkv, 0U, q_dim);
        k = velri_b_subview_2d_cols(b, qkv, q_dim, kv_dim);
        v = velri_b_subview_2d_cols(b, qkv, q_dim + kv_dim, kv_dim);
    } else {
        q = velri_blocks_project(b, &input, prefix, spec->q_name, spec->dtype, q_dim, spec->qkv_bias);
        k = velri_blocks_project(b, &input, prefix, spec->k_name, spec->dtype, kv_dim, spec->qkv_bias);
        v = velri_blocks_project(b, &input, prefix, spec->v_name, spec->dtype, kv_dim, spec->qkv_bias);
    }
    if (b->err != VELRI_OK) {
        goto cleanup;
    }

    const bool has_q_norm = (spec->q_norm_name && spec->q_norm_name[0] != '\0');
    const bool has_k_norm = (spec->k_norm_name && spec->k_norm_name[0] != '\0');
    if (has_q_norm || has_k_norm || spec->rope.enabled) {
        velri_tensor q3 = velri_b_reshape_2d_to_3d(b, q, spec->n_heads, spec->head_dim);
        velri_tensor k3 = velri_b_reshape_2d_to_3d(b, k, spec->n_kv_heads, spec->head_dim);
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
        velri_tensor q3_cur = q3;
        velri_tensor k3_cur = k3;
        if (has_q_norm) {
            q3_cur = velri_block_norm_inplace(b, q3_cur, prefix, spec->q_norm_name, &spec->qk_norm);
        }
        if (has_k_norm) {
            k3_cur = velri_block_norm_inplace(b, k3_cur, prefix, spec->k_norm_name, &spec->qk_norm);
        }
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
        if (spec->rope.enabled) {
            uint32_t rdim = spec->rope.rotary_dim ? spec->rope.rotary_dim : spec->head_dim;
            if (rdim == 0U || (rdim & 1U) != 0U || rdim > spec->head_dim || !spec->rope.cos_name ||
                spec->rope.cos_name[0] == '\0' || !spec->rope.sin_name ||
                spec->rope.sin_name[0] == '\0') {
                velri_b_set_error(b, VELRI_ERR_INVALID);
                goto cleanup;
            }
            const size_t tbl_dims[2] = {spec->max_ctx, (size_t)(rdim / 2U)};
            velri_tensor cos_tbl =
                velri_b_weight_shared(b, spec->rope.cos_name, VELRI_DTYPE_F32, 2U, tbl_dims);
            velri_tensor sin_tbl =
                velri_b_weight_shared(b, spec->rope.sin_name, VELRI_DTYPE_F32, 2U, tbl_dims);
            q3_cur = velri_b_rope_inplace(b, q3_cur, cos_tbl, sin_tbl, rdim, 0U, spec->rope.mode);
            k3_cur = velri_b_rope_inplace(b, k3_cur, cos_tbl, sin_tbl, rdim, 0U, spec->rope.mode);
            if (b->err != VELRI_OK) {
                goto cleanup;
            }
        }
        if (q3_cur.storage_id != q.storage_id || q3_cur.view_id != q3.view_id) {
            q = velri_b_reshape_3d_to_2d(b, q3_cur);
        }
        if (k3_cur.storage_id != k.storage_id || k3_cur.view_id != k3.view_id) {
            k = velri_b_reshape_3d_to_2d(b, k3_cur);
        }
        if (b->err != VELRI_OK) {
            goto cleanup;
        }
    }

    bool ring_kv = false;
    const size_t kv_slots =
        (spec->kv_cache_capacity > 0U)
            ? (size_t)spec->kv_cache_capacity
            : compute_kv_cache_slots(spec->max_ctx, spec->sliding_window, x.dims[0],
                                     spec->kv_ring_step_tokens, &ring_kv);
    const size_t dim_kv[3] = {kv_slots, spec->n_kv_heads, spec->head_dim};
    const velri_dtype cache_dtype = spec->f16_kv ? VELRI_DTYPE_F16 : act_dtype;
    velri_tensor k_cache = alloc_cache_state(b, prefix, spec->state_prefix, ".k_cache",
                                             spec->kv_cache_scope, cache_dtype, dim_kv);
    velri_tensor v_cache = alloc_cache_state(b, prefix, spec->state_prefix, ".v_cache",
                                             spec->kv_cache_scope, cache_dtype, dim_kv);
    if (!k_cache.valid || !v_cache.valid) {
        goto cleanup;
    }

    const velri_attention_core_spec core = {
        .n_heads = spec->n_heads,
        .n_kv_heads = spec->n_kv_heads,
        .head_dim_k = spec->head_dim,
        .head_dim_v = spec->head_dim,
        .sliding_window = spec->sliding_window,
        .max_ctx = ring_kv ? spec->max_ctx : 0U,
        .scale = spec->scale,
        .causal = spec->causal,
        .ring_kv = ring_kv,
    };
    velri_tensor attn = velri_block_attention_core(b, q, k, v, k_cache, v_cache, &core);
    out = velri_block_linear(b, attn, prefix, spec->o_name, spec->dtype, d_model, spec->o_bias);

cleanup:
    if (pushed_scope) {
        velri_b_pop_scope(b);
    }
    return (b->err == VELRI_OK) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_block_attention(velri_builder *b, velri_tensor x, const char *prefix,
                                   const velri_attention_spec *spec) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (spec && spec->latent_kv) {
        return velri_block_latent_attention(b, x, x, prefix, spec);
    }
    return velri_block_dense_attention(b, x, prefix, spec);
}
