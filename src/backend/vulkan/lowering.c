#include "velri_vk_abi.h"

typedef struct {
    uint64_t address;
    size_t bytes;
} device_span;

/* Input bindings already include their view offsets. Compare physical addresses since
 * distinct public storages can occupy overlapping regions of the same device arena. */
static device_span bound_span(const velri_buffer_binding *b, const velri_tensor_view *v) {
    const vk_buf *buf = b->mem_handle;
    size_t start, end;
    if (velri_tensor_view_byte_span(v, &start, &end) != VELRI_OK || b->byte_offset > buf->size ||
        end - start > buf->size - b->byte_offset) {
        return (device_span){0};
    }
    return (device_span){buf->bda + b->byte_offset, end - start};
}

static device_span input_span(const velri_submit_item *item, uint32_t i) {
    return bound_span(&item->inputs[i], velri_submit_item_input_view(item, i));
}

static device_span output_span(const velri_submit_item *item, uint32_t i) {
    return bound_span(&item->outputs[i], velri_submit_item_output_view(item, i));
}

static bool overlap(device_span a, device_span b) {
    return !a.bytes || !b.bytes ||
           (a.address <= b.address ? b.address - a.address < a.bytes
                                   : a.address - b.address < b.bytes);
}

/* Every fused write is observable. Reject writes overlapping the common inputs or
 * other writes, including partial aliases that would permit a cross-workgroup race. */
static bool independent(const device_span *reads, size_t nr, const device_span *writes, size_t nw) {
    for (size_t i = 0; i < nw; ++i) {
        for (size_t j = 0; j < nr; ++j) {
            if (overlap(writes[i], reads[j]))
                return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (overlap(writes[i], writes[j]))
                return false;
        }
    }
    return true;
}

static bool single_stage(const velri_backend_device *dev, const vk_encoded_dispatch *e, int pipe) {
    return e->num_stages == 1U && e->stages[0].pipe == dev->pipes[pipe];
}

/* The vectorized dot product reads contiguous float4s in one unbiased F32 row. */
static bool dense_gemv(const velri_backend_device *dev, const vk_encoded_dispatch *e,
                       vk_linear_args *a) {
    if (!single_stage(dev, e, PIPE_GEMV_F32))
        return false;
    memcpy(a, e->stages[0].pc, sizeof(*a));
    return a->rows == 1U && a->flags == 0U && a->k == a->w_stride && !(a->k & 3U) &&
           !((a->x | a->w) & 15U);
}

static bool half_rope(const velri_backend_device *dev, const vk_encoded_dispatch *e,
                      const vk_linear_args *projection, vk_rope_args *rope) {
    if (!single_stage(dev, e, PIPE_ROPE_F32))
        return false;
    memcpy(rope, e->stages[0].pc, sizeof(*rope));
    return (rope->mode & 1U) == VELRI_ROPE_HALF && rope->n_tokens == 1U &&
           rope->rotary_dim == rope->head_dim && !(rope->head_dim & 1U) &&
           rope->head_sx == rope->head_dim && rope->head_sy == rope->head_dim &&
           (uint64_t)rope->n_heads * rope->head_dim == projection->m && projection->y == rope->x &&
           rope->x == rope->y;
}

typedef struct {
    vk_rms_norm_args args;
    device_span input, weight, output;
} decode_norm;

static bool read_norm(const velri_backend_device *dev, const velri_submit_item *item,
                      const vk_encoded_dispatch *e, bool allow_multi_row, decode_norm *norm) {
    if (!single_stage(dev, e, PIPE_RMSNORM_F32))
        return false;
    memcpy(&norm->args, e->stages[0].pc, sizeof(norm->args));
    const vk_rms_norm_args *n = &norm->args;
    if ((!allow_multi_row && n->rows != 1U) || n->rows == 0U || n->rows > dev->max_wg_count[0] ||
        !n->has_weight || n->unit_offset || n->dim > 2048U ||
        ((n->dim | n->x_stride | n->y_stride) & 3U) || ((n->x | n->w | n->y) & 15U))
        return false;
    norm->input = input_span(item, 0);
    norm->weight = input_span(item, 1);
    norm->output = output_span(item, 0);
    return true;
}

static bool qkv_rope_cache(velri_backend_device *dev, const velri_submit_item *items,
                           const vk_encoded_dispatch *e, const vk_linear_args *q,
                           const decode_norm *norm, vk_encoded_dispatch *out) {
    vk_linear_args k, v;
    vk_rope_args qr, kr;
    const bool f16 = e[5].num_stages >= 2U &&
                     e[5].stages[0].pipe == dev->pipes[PIPE_KV_APPEND_F16KV];
    if (!items[1].no_barrier_before || !items[2].no_barrier_before || e[5].num_stages < 2U ||
        (!f16 && e[5].stages[0].pipe != dev->pipes[PIPE_KV_APPEND_F32]) || !dense_gemv(dev, e + 1, &k) ||
        !dense_gemv(dev, e + 2, &v) || !half_rope(dev, e + 3, q, &qr) ||
        !half_rope(dev, e + 4, &k, &kr))
        return false;

    vk_kv_append_args kv;
    memcpy(&kv, e[5].stages[0].pc, sizeof(kv));
    if (q->x != k.x || q->x != v.x || q->k != k.k || q->k != v.k || k.m != v.m ||
        qr.head_dim != kr.head_dim || qr.cos_tbl != kr.cos_tbl || qr.sin_tbl != kr.sin_tbl ||
        qr.pos_offset != kr.pos_offset || qr.step_params != kr.step_params ||
        qr.step_params != kv.step_params || kv.rows != 1U || k.y != kv.k_in || v.y != kv.v_in ||
        kv.same_kv_cache || kv.n_kv_heads != kr.n_heads || kv.d_k != kr.head_dim ||
        kv.d_v != kr.head_dim || kv.k_row_stride != kr.head_dim || kv.v_row_stride != kr.head_dim ||
        kv.k_head_stride != (uint64_t)kv.max_ctx * kr.head_dim ||
        kv.v_head_stride != kv.k_head_stride)
        return false;

    const device_span reads[] = {norm ? norm->input : input_span(items, 0),
                                 input_span(items, 1),
                                 input_span(items + 1, 1),
                                 input_span(items + 2, 1),
                                 input_span(items + 3, 1),
                                 input_span(items + 3, 2),
                                 norm ? norm->weight : (device_span){0}};
    const device_span writes[] = {
        output_span(items, 0),     output_span(items + 1, 0),
        output_span(items + 2, 0), output_span(items + 5, 1),
        output_span(items + 5, 2), norm ? norm->output : (device_span){0}};
    if (!independent(reads, norm ? 7U : 6U, writes, norm ? 6U : 5U))
        return false;
    const uint64_t pairs = ((uint64_t)q->m + k.m + v.m) / 2U;
    if (pairs > UINT32_MAX)
        return false;
    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx = velri_div_ceil_u32((uint32_t)pairs, threads / dev->subgroup_size);
    if (gx > dev->max_wg_count[0])
        return false;
    if (norm && (!kv.step_params || qr.head_dim > UINT16_MAX || qr.n_heads > UINT16_MAX ||
                 kr.n_heads > UINT16_MAX))
        return false;
    const int pipe_id = norm ? (f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32)
                             : (f16 ? PIPE_QKV_ROPE_CACHE_F16KV : PIPE_QKV_ROPE_CACHE_F32);
    VkPipeline pipe = dev->pipes[pipe_id];
    if (!pipe)
        return false;
    *out = e[5];
    if (norm) {
        const vk_rms_qkv_args normalized = {
            .x = norm->args.x,
            .qw = q->w,
            .kw = k.w,
            .vw = v.w,
            .q = q->y,
            .k = k.y,
            .v = v.y,
            .c = qr.cos_tbl,
            .s = qr.sin_tbl,
            .k_cache = kv.k_cache,
            .v_cache = kv.v_cache,
            .step = kv.step_params,
            .norm_weight = norm->args.w,
            .norm_y = norm->args.y,
            .dims = (qr.head_dim << 16U) | (q->k / 4U),
            .heads = (kr.n_heads << 16U) | qr.n_heads,
            .max_ctx = kv.max_ctx,
            .eps = norm->args.eps,
        };
        set_dispatch_stage(&out->stages[0], pipe, &normalized, sizeof(normalized), gx, 1U, 1U);
        return true;
    }
    const vk_qkv_rope_cache_args a = {
        .x = q->x,
        .qw = q->w,
        .kw = k.w,
        .vw = v.w,
        .q = q->y,
        .k = k.y,
        .v = v.y,
        .c = qr.cos_tbl,
        .s = qr.sin_tbl,
        .k_cache = kv.k_cache,
        .v_cache = kv.v_cache,
        .step = kv.step_params,
        .k4 = q->k / 4U,
        .q_heads = qr.n_heads,
        .kv_heads = kr.n_heads,
        .head_dim = kr.head_dim,
        .max_ctx = kv.max_ctx,
        .pos = qr.pos_offset,
        .kv_pos = kv.kv_pos,
    };
    /* Replace only KV append. Keep decode or Split-KV and its private scratch dependencies. */
    set_dispatch_stage(&out->stages[0], pipe, &a, sizeof(a), gx, 1U, 1U);
    return true;
}

static bool match_gated_act_pair(const velri_backend_device *dev, const vk_encoded_dispatch *e,
                                 int act_pipe, vk_gated_mlp_args *out_act,
                                 uint32_t *out_up_idx) {
    if (!single_stage(dev, e, act_pipe) || !single_stage(dev, e + 1, PIPE_VEC_MUL_F32))
        return false;
    vk_activation_args act;
    vk_vec_mul_args mul;
    memcpy(&act, e[0].stages[0].pc, sizeof(act));
    memcpy(&mul, e[1].stages[0].pc, sizeof(mul));
    if (act.clamp_limit != 0.0f || mul.count != act.count || mul.y != act.y)
        return false;
    uint64_t up_ptr = 0ULL;
    uint32_t up_idx = 0U;
    if (mul.a == act.y) {
        up_ptr = mul.b;
        up_idx = 1U;
    } else if (mul.b == act.y) {
        up_ptr = mul.a;
        up_idx = 0U;
    } else {
        return false;
    }
    *out_act = (vk_gated_mlp_args){
        .gate = act.x,
        .up = up_ptr,
        .y = mul.y,
        .count = act.count,
        .clamp_limit = 0.0f,
    };
    if (out_up_idx) *out_up_idx = up_idx;
    return true;
}

static bool gated_act_f32(const velri_backend_device *dev, const velri_submit_item *items,
                          const vk_encoded_dispatch *e, int act_pipe, int gated_pipe,
                          vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[gated_pipe];
    vk_gated_mlp_args act;
    uint32_t up_idx = 0U;
    if (!pipe || !match_gated_act_pair(dev, e, act_pipe, &act, &up_idx))
        return false;
    const device_span gate_span = input_span(items, 0);
    const device_span up_span = input_span(items + 1, up_idx);
    const device_span y_span = output_span(items + 1, 0);
    const bool inplace_gate = (act.y == act.gate);
    const device_span reads[] = {up_span, gate_span};
    if (!independent(reads, inplace_gate ? 1U : 2U, &y_span, 1U))
        return false;
    *out = e[1];
    set_dispatch_stage(&out->stages[0], pipe, &act, sizeof(act), e[0].stages[0].gx, 1U, 1U);
    return true;
}

static bool add_rms_f32(const velri_backend_device *dev, const velri_submit_item *items,
                        const vk_encoded_dispatch *e, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_FUSED_ADD_RMSNORM_F32];
    if (!pipe || !single_stage(dev, e + 1, PIPE_RMSNORM_F32))
        return false;
    vk_vec_axpby_args add;
    vk_rms_norm_args n;
    memcpy(&add, e[0].stages[0].pc, sizeof(add));
    memcpy(&n, e[1].stages[0].pc, sizeof(n));
    if (!add.has_b || add.a != add.y || add.alpha != 1.0f || add.beta != 1.0f ||
        n.rows == 0U || n.rows > dev->max_wg_count[0] ||
        (uint64_t)add.count != (uint64_t)n.rows * (uint64_t)n.dim ||
        n.x != add.y || n.x_stride != n.dim)
        return false;
    const bool alias_delta = (n.y == add.b && n.y_stride == n.dim);
    const device_span delta_span = input_span(items, 1);
    const device_span res_span = output_span(items, 0);
    const device_span y_span = output_span(items + 1, 0);
    const device_span w_span = n.has_weight ? input_span(items + 1, 1) : (device_span){0};
    if (n.has_weight && (overlap(w_span, res_span) || overlap(w_span, y_span)))
        return false;
    if (overlap(res_span, y_span) || overlap(res_span, delta_span))
        return false;
    if (!alias_delta && overlap(delta_span, y_span))
        return false;
    const vk_fused_add_rms_norm_args args = {
        .residual_inout = add.y,
        .x = add.b,
        .w = n.w,
        .y = n.y,
        .rows = n.rows,
        .dim = n.dim,
        .r_stride = n.dim,
        .x_stride = n.dim,
        .y_stride = n.y_stride,
        .eps = n.eps,
        .has_weight = n.has_weight,
        .unit_offset = n.unit_offset,
    };
    *out = e[1];
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), n.rows, 1U, 1U);
    return true;
}

static bool gated_gemv(velri_backend_device *dev, const velri_submit_item *items,
                       const vk_encoded_dispatch *e, const vk_linear_args *gate,
                       const decode_norm *norm, vk_encoded_dispatch *out) {
    vk_linear_args up;
    vk_gated_mlp_args act;
    if (!items[1].no_barrier_before || !dense_gemv(dev, e + 1, &up) ||
        !match_gated_act_pair(dev, e + 2, PIPE_ACT_SILU_F32, &act, nullptr))
        return false;
    if (gate->x != up.x || gate->m != up.m || gate->k != up.k || act.count != gate->m ||
        gate->y != act.gate || up.y != act.up || act.y != gate->y)
        return false;
    const device_span reads[] = {norm ? norm->input : input_span(items, 0), input_span(items, 1),
                                 input_span(items + 1, 1), norm ? norm->weight : (device_span){0}};
    const device_span writes[] = {output_span(items, 0), output_span(items + 1, 0),
                                  norm ? norm->output : (device_span){0}};
    if (!independent(reads, norm ? 4U : 3U, writes, norm ? 3U : 2U))
        return false;
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_GATED_GEMV_F32 : PIPE_GATED_GEMV_F32];
    if (!pipe)
        return false;
    const vk_gated_gemv_args a = {
        .x = norm ? norm->args.x : gate->x,
        .gate_w = gate->w,
        .up_w = up.w,
        .up = up.y,
        .y = gate->y,
        .m = gate->m,
        .k4 = gate->k / 4U,
        .w_stride4 = gate->w_stride / 4U,
        .clamp_limit = act.clamp_limit,
        .norm_weight = norm ? norm->args.w : 0U,
        .norm_y = norm ? norm->args.y : 0U,
        .eps = norm ? norm->args.eps : 0.0F,
    };
    *out = e[0];
    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx = velri_div_ceil_u32(gate->m, threads / dev->subgroup_size);
    set_dispatch_stage(&out->stages[0], pipe, &a, sizeof(a), gx, 1U, 1U);
    return true;
}

static bool gemv_residual(velri_backend_device *dev, const velri_submit_item *items,
                          const vk_encoded_dispatch *e, const vk_linear_args *linear,
                          vk_encoded_dispatch *out) {
    if (!single_stage(dev, e + 1, PIPE_VEC_AXPBY_F32))
        return false;
    vk_vec_axpby_args add;
    memcpy(&add, e[1].stages[0].pc, sizeof(add));
    if (add.a != add.y || add.b != linear->y || add.alpha != 1.0F || add.beta != 1.0F ||
        add.count != linear->m)
        return false;
    const device_span reads[] = {input_span(items, 0), input_span(items, 1)};
    const device_span writes[] = {output_span(items, 0), output_span(items + 1, 0)};
    if (!independent(reads, 2, writes, 2))
        return false;
    VkPipeline pipe = dev->pipes[PIPE_GEMV_RESIDUAL_F32];
    if (!pipe)
        return false;
    const vk_gemv_residual_args a = {
        .x = linear->x,
        .w = linear->w,
        .y = linear->y,
        .residual = add.a,
        .k4 = linear->k / 4U,
        .m = linear->m,
    };
    *out = e[0];
    set_dispatch_stage(&out->stages[0], pipe, &a, sizeof(a), e->stages[0].gx, 1U, 1U);
    return true;
}

/* Quantize once per workgroup. Group zero also publishes both original outputs
 * for any later consumer of the quantized row or its scale. */
static bool quantized_gemv(const velri_backend_device *dev, const velri_submit_item *items,
                           const vk_encoded_dispatch *e, vk_encoded_dispatch *out) {
    if (!single_stage(dev, e + 1, PIPE_GEMV_W8A8))
        return false;
    vk_quantize_row_args q;
    vk_linear_args linear;
    memcpy(&q, e[0].stages[0].pc, sizeof(q));
    memcpy(&linear, e[1].stages[0].pc, sizeof(linear));
    if (q.rows != 1U || linear.rows != 1U || q.k != linear.k || q.k > 8192U ||
        ((q.k | linear.w_stride) & 15U) || ((q.x | linear.w) & 15U) || (q.x_i8 & 3U) ||
        q.x_i8 != linear.x || q.scale_out != linear.x_scale || !linear.w_scale || linear.bias)
        return false;
    VkPipeline pipe = dev->pipes[q.k <= 2048U ? PIPE_QUANT_GEMV_W8A8 : PIPE_QUANT_GEMV_W8A8_8K];
    if (!pipe)
        return false;

    const device_span reads[] = {input_span(items, 0), input_span(items + 1, 1),
                                 input_span(items + 1, 4)};
    const device_span writes[] = {output_span(items, 0), output_span(items, 1),
                                  output_span(items + 1, 0)};
    if (!independent(reads, 3U, writes, 3U))
        return false;
    uint32_t gx = velri_div_ceil_u32(linear.m, 2U * (VK_ROW_WG_SIZE / dev->subgroup_size));
    if (gx > dev->max_wg_count[0]) return false;
    const vk_quant_gemv_args args = {
        .x = q.x, .x_i8 = q.x_i8, .scale_out = q.scale_out,
        .weights = linear.w, .weight_scale = linear.w_scale, .y = linear.y,
        .channels = linear.m, .k4 = q.k / 4U, .stride16 = linear.w_stride / 16U,
    };
    *out = e[1];
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    return true;
}

static bool match_quant_after_norm(const velri_backend_device *dev,
                                   const vk_encoded_dispatch *e_quant, const decode_norm *norm,
                                   bool single_row_only, vk_quantize_row_args *q) {
    if (!single_stage(dev, e_quant, PIPE_QUANTIZE_ROW_F32_I8))
        return false;
    memcpy(q, e_quant->stages[0].pc, sizeof(*q));
    const vk_rms_norm_args *n = &norm->args;
    if ((single_row_only && (n->rows != 1U || (n->dim & 15U) != 0U)) ||
        q->rows != n->rows || q->k != n->dim || q->x != n->y || q->x_stride != n->y_stride ||
        (q->x_i8 & 3U) != 0U)
        return false;
    return single_row_only || (q->xi8_stride & 3U) == 0U;
}

static bool rms_quantize(const velri_backend_device *dev, const velri_submit_item *quant,
                         const vk_encoded_dispatch *encoded, const decode_norm *norm,
                         vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_RMS_QUANT];
    vk_quantize_row_args q;
    if (!pipe || !match_quant_after_norm(dev, encoded, norm, false, &q))
        return false;
    const vk_rms_norm_args *n = &norm->args;
    /* Every lane reads its own input before writing the same elements for in-place RMS. */
    const bool inplace = (n->x == n->y && (n->rows == 1U || n->x_stride == n->y_stride));
    if (n->x == n->y && !inplace)
        return false;
    const device_span qi_span = output_span(quant, 0);
    const device_span qs_span = output_span(quant, 1);
    const device_span reads[] = {norm->weight, norm->input};
    const device_span writes[] = {norm->output, qi_span, qs_span};
    if (!independent(reads, inplace ? 1U : 2U, writes, 3U))
        return false;
    if (inplace && (overlap(norm->input, qi_span) || overlap(norm->input, qs_span)))
        return false;
    const vk_rms_quant_args args = {
        .x = n->x, .weight = n->w, .normalized = n->y, .quantized = q.x_i8, .scale = q.scale_out,
        .rows = n->rows, .dim = n->dim, .x_stride = n->x_stride, .y_stride = n->y_stride,
        .xi8_stride = q.xi8_stride, .eps = n->eps,
    };
    *out = *encoded;
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), n->rows, 1U, 1U);
    return true;
}

static bool add_rms_quantize(const velri_backend_device *dev, const velri_submit_item *items,
                             const vk_encoded_dispatch *e, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_ADD_RMS_QUANT];
    decode_norm norm;
    vk_quantize_row_args q;
    if (!pipe || !read_norm(dev, items + 1, e + 1, true, &norm) ||
        !match_quant_after_norm(dev, e + 2, &norm, false, &q))
        return false;
    vk_vec_axpby_args add;
    memcpy(&add, e[0].stages[0].pc, sizeof(add));
    const vk_rms_norm_args *n = &norm.args;
    if (!add.has_b || add.a != add.y || add.alpha != 1.0F || add.beta != 1.0F ||
        (uint64_t)add.count != (uint64_t)n->rows * (uint64_t)n->dim ||
        n->x != add.y || n->x_stride != n->dim || (add.b & 15U))
        return false;
    const bool alias_delta = (n->y == add.b && n->y_stride == n->dim);
    const device_span delta_span = input_span(items, 1);
    const device_span res_span = output_span(items, 0);
    const device_span qi_span = output_span(items + 2, 0);
    const device_span qs_span = output_span(items + 2, 1);
    const device_span reads[] = {norm.weight, delta_span};
    const device_span writes[] = {res_span, norm.output, qi_span, qs_span};
    if (!independent(reads, alias_delta ? 1U : 2U, writes, 4U))
        return false;
    if (alias_delta && (overlap(delta_span, res_span) || overlap(delta_span, qi_span) ||
                        overlap(delta_span, qs_span)))
        return false;
    const vk_add_rms_quant_args args = {
        .residual = add.y, .delta = add.b, .weight = n->w, .normalized = n->y,
        .quantized = q.x_i8, .scale = q.scale_out, .rows = n->rows, .dim = n->dim,
        .y_stride = n->y_stride, .xi8_stride = q.xi8_stride, .eps = n->eps,
    };
    *out = e[2];
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), n->rows, 1U, 1U);
    return true;
}

static bool gated_silu_quantize(const velri_backend_device *dev, const velri_submit_item *items,
                                const vk_encoded_dispatch *e, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_GATED_SILU_QUANT];
    vk_gated_mlp_args act;
    uint32_t up_idx = 0U;
    if (!pipe || !match_gated_act_pair(dev, e, PIPE_ACT_SILU_F32, &act, &up_idx) ||
        !single_stage(dev, e + 2, PIPE_QUANTIZE_ROW_F32_I8))
        return false;
    vk_quantize_row_args q;
    memcpy(&q, e[2].stages[0].pc, sizeof(q));
    if (q.rows == 0U || q.rows > dev->max_wg_count[0] ||
        (uint64_t)act.count != (uint64_t)q.rows * (uint64_t)q.k ||
        q.x != act.y || q.x_stride != q.k ||
        ((q.k | q.xi8_stride) & 3U) || ((act.gate | act.up | act.y) & 15U) || (q.x_i8 & 3U))
        return false;
    const device_span gate_span = input_span(items, 0);
    const device_span up_span = input_span(items + 1, up_idx);
    const device_span y_span = output_span(items + 1, 0);
    const device_span qi_span = output_span(items + 2, 0);
    const device_span qs_span = output_span(items + 2, 1);
    const bool inplace_gate = (act.y == act.gate);
    const device_span reads[] = {up_span, gate_span};
    const device_span writes[] = {y_span, qi_span, qs_span};
    if (!independent(reads, inplace_gate ? 1U : 2U, writes, 3U))
        return false;
    if (inplace_gate && (overlap(gate_span, qi_span) || overlap(gate_span, qs_span)))
        return false;
    const vk_gated_silu_quant_args args = {
        .gate = act.gate, .up = act.up, .y = act.y, .x_i8 = q.x_i8, .scale_out = q.scale_out,
        .rows = q.rows, .k = q.k, .xi8_stride = q.xi8_stride, .clamp_limit = act.clamp_limit,
    };
    *out = e[2];
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), q.rows, 1U, 1U);
    return true;
}

static bool quantized_projection(const velri_backend_device *dev, const vk_encoded_dispatch *e,
                                 vk_linear_args *linear) {
    if (!single_stage(dev, e, PIPE_GEMV_W8A8)) return false;
    memcpy(linear, e->stages[0].pc, sizeof(*linear));
    return linear->rows == 1U && linear->k == linear->w_stride && !(linear->k & 15U) &&
           !((linear->x | linear->w) & 15U) &&
           linear->flags == (VELRI_EP_FLAG_X_SCALE | VELRI_EP_FLAG_W_SCALE);
}

static bool rel_f32_i32(uint64_t ptr, uint64_t base, int32_t *out) {
    uint64_t d = (ptr >= base) ? (ptr - base) : (base - ptr);
    if ((d & 3ULL) != 0ULL || (d >> 2) > (uint64_t)INT32_MAX) return false;
    *out = (ptr >= base) ? (int32_t)(d >> 2) : -(int32_t)(d >> 2);
    return true;
}

static bool pack_out_offsets(const uint64_t *ptrs, size_t n, uint64_t *out_min, uint32_t *offs) {
    uint64_t lo = ptrs[0], hi = ptrs[0];
    for (size_t i = 1U; i < n; ++i) {
        if (ptrs[i] < lo) lo = ptrs[i];
        if (ptrs[i] > hi) hi = ptrs[i];
    }
    if (hi - lo > UINT32_MAX) return false;
    *out_min = lo;
    for (size_t i = 0U; i < n; ++i) offs[i] = (uint32_t)(ptrs[i] - lo);
    return true;
}

/* Match [Gate, Up, ACT_SILU, VEC_MUL] or [RMS, Quant, Gate, Up, ACT_SILU, VEC_MUL] on W8A8 decode. */
static bool fuse_w8_gated(const velri_backend_device *dev, const velri_submit_item *items,
                          const vk_encoded_dispatch *e, const decode_norm *norm,
                          vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_GATED_W8A8 : PIPE_GATED_W8A8];
    if (!pipe) return false;

    vk_quantize_row_args qrow = {0};
    const uint32_t p = norm ? 2U : 0U;
    if (norm && !match_quant_after_norm(dev, e + 1, norm, true, &qrow))
        return false;

    vk_linear_args gate, up;
    vk_gated_mlp_args act;
    if (!items[p + 1U].no_barrier_before ||
        !quantized_projection(dev, e + p, &gate) || !quantized_projection(dev, e + p + 1U, &up) ||
        !match_gated_act_pair(dev, e + p + 2U, PIPE_ACT_SILU_F32, &act, nullptr))
        return false;
    if (gate.x != up.x || gate.x_scale != up.x_scale || gate.k != up.k || gate.m != up.m ||
        act.count != gate.m || act.gate != gate.y || act.up != up.y || act.y != gate.y)
        return false;
    if (norm && (gate.x != qrow.x_i8 || gate.x_scale != qrow.scale_out || gate.k != qrow.k))
        return false;

    const device_span reads[] = {norm ? norm->input : input_span(items + p, 0),
                                 norm ? norm->weight : input_span(items + p, 3),
                                 input_span(items + p, 1),
                                 input_span(items + p, 4),
                                 input_span(items + p + 1U, 1),
                                 input_span(items + p + 1U, 4)};
    const device_span writes[] = {output_span(items + p, 0),
                                  output_span(items + p + 1U, 0),
                                  norm ? norm->output : (device_span){0},
                                  norm ? output_span(items + 1, 0) : (device_span){0},
                                  norm ? output_span(items + 1, 1) : (device_span){0}};
    if (!independent(reads, 6U, writes, norm ? 5U : 2U))
        return false;

    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx = velri_div_ceil_u32(gate.m, threads / dev->subgroup_size);
    if (gx > dev->max_wg_count[0]) return false;

    *out = e[0];
    if (norm) {
        const vk_rms_gated_w8_args args = {
            .x = norm->args.x, .norm_w = norm->args.w, .norm_y = norm->args.y,
            .x_i8 = qrow.x_i8, .x_scale = qrow.scale_out,
            .gate_w = gate.w, .up_w = up.w, .gate_scale = gate.w_scale, .up_scale = up.w_scale,
            .up = up.y, .y = gate.y, .m = gate.m, .k16 = qrow.k / 16U,
            .eps = norm->args.eps, .clamp_limit = act.clamp_limit,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    } else {
        const vk_gated_w8_args args = {
            .x = gate.x, .gate_w = gate.w, .up_w = up.w, .x_scale = gate.x_scale,
            .gate_scale = gate.w_scale, .up_scale = up.w_scale, .up = up.y, .y = gate.y,
            .m = gate.m, .k16 = gate.k / 16U, .clamp_limit = act.clamp_limit,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    }
    return true;
}

/* Match [Q, K, V, RoPE(Q), RoPE(K)] or [RMS, Quant, Q, K, V, RoPE(Q), RoPE(K)] on W8A8 decode. */
static bool fuse_w8_qkv(const velri_backend_device *dev, const velri_submit_item *items,
                        const vk_encoded_dispatch *e, const decode_norm *norm,
                        vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_QKV_W8A8 : PIPE_QKV_ROPE_W8A8];
    if (!pipe) return false;

    vk_quantize_row_args qrow = {0};
    const uint32_t p = norm ? 2U : 0U;
    if (norm && !match_quant_after_norm(dev, e + 1, norm, true, &qrow))
        return false;

    vk_linear_args q, k, v;
    if (!items[p + 1U].no_barrier_before || !items[p + 2U].no_barrier_before ||
        !quantized_projection(dev, e + p, &q) || !quantized_projection(dev, e + p + 1U, &k) ||
        !quantized_projection(dev, e + p + 2U, &v))
        return false;
    if (q.x != k.x || q.x != v.x || q.x_scale != k.x_scale || q.x_scale != v.x_scale ||
        q.k != k.k || q.k != v.k || k.m != v.m || q.k / 16U > UINT16_MAX)
        return false;
    if (norm && (q.x != qrow.x_i8 || q.x_scale != qrow.scale_out || q.k != qrow.k))
        return false;

    vk_rope_args qr, kr;
    if (!half_rope(dev, e + p + 3U, &q, &qr) || !half_rope(dev, e + p + 4U, &k, &kr) ||
        qr.head_dim != kr.head_dim || qr.head_dim / 2U > UINT16_MAX ||
        qr.cos_tbl != kr.cos_tbl || qr.sin_tbl != kr.sin_tbl ||
        qr.pos_offset != kr.pos_offset || qr.step_params != kr.step_params)
        return false;

    const device_span reads[] = {norm ? norm->input : input_span(items + p, 0),
                                 norm ? norm->weight : input_span(items + p, 3),
                                 input_span(items + p, 1),
                                 input_span(items + p, 4),
                                 input_span(items + p + 1U, 1),
                                 input_span(items + p + 1U, 4),
                                 input_span(items + p + 2U, 1),
                                 input_span(items + p + 2U, 4),
                                 input_span(items + p + 3U, 1),
                                 input_span(items + p + 3U, 2)};
    const device_span writes[] = {output_span(items + p, 0),
                                  output_span(items + p + 1U, 0),
                                  output_span(items + p + 2U, 0),
                                  norm ? norm->output : (device_span){0},
                                  norm ? output_span(items + 1, 0) : (device_span){0},
                                  norm ? output_span(items + 1, 1) : (device_span){0}};
    if (!independent(reads, 10U, writes, norm ? 6U : 3U))
        return false;

    const uint64_t total_pairs = ((uint64_t)q.m + k.m + v.m) / 2U;
    if (total_pairs > UINT32_MAX) return false;
    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx = velri_div_ceil_u32((uint32_t)total_pairs, threads / dev->subgroup_size);
    if (gx > dev->max_wg_count[0]) return false;

    *out = e[0];
    if (norm) {
        uint32_t q_pairs = q.m / 2U, kv_pairs = k.m / 2U;
        int32_t sin_off = 0, k_sc_off = 0, v_sc_off = 0;
        const uint64_t out_ptrs[6] = {norm->args.y, qrow.x_i8, qrow.scale_out, q.y, k.y, v.y};
        uint64_t out_min = 0ULL;
        uint32_t offs[6];
        if (q_pairs > UINT16_MAX || kv_pairs > UINT16_MAX ||
            !rel_f32_i32(qr.sin_tbl, qr.cos_tbl, &sin_off) ||
            !rel_f32_i32(k.w_scale, q.w_scale, &k_sc_off) ||
            !rel_f32_i32(v.w_scale, q.w_scale, &v_sc_off) ||
            !pack_out_offsets(out_ptrs, 6U, &out_min, offs))
            return false;
        const vk_rms_qkv_w8_args args = {
            .x = norm->args.x, .norm_w = norm->args.w, .qw = q.w, .kw = k.w, .vw = v.w,
            .q_scale = q.w_scale, .out_base = out_min, .cos_tbl = qr.cos_tbl, .step = qr.step_params,
            .sin_off = (uint32_t)sin_off, .k_scale_off = (uint32_t)k_sc_off,
            .v_scale_off = (uint32_t)v_sc_off, .norm_y_off = offs[0], .xi8_off = offs[1],
            .xscale_off = offs[2], .q_off = offs[3], .k_off = offs[4], .v_off = offs[5],
            .q_kv_pairs = q_pairs | (kv_pairs << 16U),
            .dims = (qrow.k / 16U) | ((qr.head_dim / 2U) << 16U),
            .pos = qr.pos_offset, .eps = norm->args.eps,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    } else {
        const vk_qkv_rope_w8_args args = {
            .x = q.x, .qw = q.w, .kw = k.w, .vw = v.w, .x_scale = q.x_scale,
            .q_scale = q.w_scale, .k_scale = k.w_scale, .v_scale = v.w_scale,
            .q = q.y, .k = k.y, .v = v.y, .q_rows = q.m, .kv_rows = k.m,
            .cos_tbl = qr.cos_tbl, .sin_tbl = qr.sin_tbl, .step = qr.step_params,
            .dims = ((qr.head_dim / 2U) << 16U) | (q.k / 16U), .pos = qr.pos_offset,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    }
    return true;
}

/* Merge a projection followed by an in-place residual addition. All original
 * outputs, including a fused quantizer's row and scale, remain observable. */
static bool add_projection_residual(const velri_backend_device *dev, const velri_submit_item *items,
                                    const vk_encoded_dispatch *e, uint32_t n, vk_encoded_dispatch *out) {
    if (!single_stage(dev, e + n, PIPE_VEC_AXPBY_F32))
        return false;
    vk_vec_axpby_args add;
    memcpy(&add, e[n].stages[0].pc, sizeof(add));
    vk_linear_args linear;
    memcpy(&linear, e[n - 1U].stages[0].pc, sizeof(linear));
    if (linear.rows != 1U || linear.bias || add.a != add.y || add.b != linear.y || !add.has_b ||
        add.count != linear.m || add.alpha != 1.0f || add.beta != 1.0f)
        return false;
    device_span residual = output_span(items + n, 0);
    for (uint32_t op = 0; op < n; ++op) {
        const velri_submit_item *item = items + op;
        for (uint32_t i = 0; i < item->num_inputs; ++i) {
            if (velri_submit_item_input_present(item, i) && overlap(residual, input_span(item, i)))
                return false;
        }
        for (uint32_t i = 0; i < item->num_outputs; ++i) {
            if (overlap(residual, output_span(item, i)))
                return false;
        }
    }
    if (n == 2U) {
        vk_quant_gemv_args args;
        memcpy(&args, out->stages[0].pc, sizeof(args));
        args.residual = add.y;
        memcpy(out->stages[0].pc, &args, sizeof(args));
    } else {
        linear.residual = add.y;
        *out = *e;
        memcpy(out->stages[0].pc, &linear, sizeof(linear));
    }
    return true;
}

uint32_t velri_vk_fuse_decode(velri_backend_device *dev, const velri_submit_item *items,
                              const vk_encoded_dispatch *e, uint32_t count,
                              vk_encoded_dispatch *out) {
    if (count < 2U)
        return 0U;
    if (single_stage(dev, e, PIPE_VEC_AXPBY_F32)) {
        if (dev->subgroup_size == 32U && count >= 3U && add_rms_quantize(dev, items, e, out))
            return 3U;
        return add_rms_f32(dev, items, e, out) ? 2U : 0U;
    }
    if (single_stage(dev, e, PIPE_ACT_SILU_F32)) {
        if (dev->subgroup_size == 32U && count >= 3U && gated_silu_quantize(dev, items, e, out))
            return 3U;
        return gated_act_f32(dev, items, e, PIPE_ACT_SILU_F32, PIPE_GATED_SILU_F32, out) ? 2U : 0U;
    }
    if (single_stage(dev, e, PIPE_ACT_GELU_F32)) {
        return gated_act_f32(dev, items, e, PIPE_ACT_GELU_F32, PIPE_GATED_GELU_F32, out) ? 2U : 0U;
    }
    if (dev->subgroup_size != 32U)
        return 0U;
    if (single_stage(dev, e, PIPE_QUANTIZE_ROW_F32_I8)) {
        if (!quantized_gemv(dev, items, e, out)) return 0U;
        return count >= 3U && add_projection_residual(dev, items, e, 2U, out) ? 3U : 2U;
    }
    if (single_stage(dev, e, PIPE_GEMV_W8A8)) {
        if (add_projection_residual(dev, items, e, 1U, out)) return 2U;
        if (count >= 4U && fuse_w8_gated(dev, items, e, nullptr, out)) return 4U;
        if (count >= 5U && fuse_w8_qkv(dev, items, e, nullptr, out)) return 5U;
        return 0U;
    }
    decode_norm previous;
    const decode_norm *norm = nullptr;
    if (read_norm(dev, items, e, true, &previous)) {
        if (count >= 7U && fuse_w8_qkv(dev, items, e, &previous, out))
            return 7U;
        if (count >= 6U && fuse_w8_gated(dev, items, e, &previous, out))
            return 6U;
        if (rms_quantize(dev, items + 1, e + 1, &previous, out))
            return 2U;
        if (previous.args.rows != 1U || count < 5U)
            return 0U;
        norm = &previous;
        ++items;
        ++e;
        --count;
    }
    vk_linear_args first;
    if (!dense_gemv(dev, e, &first) ||
        (norm && (norm->args.y != first.x || norm->args.dim != first.k)))
        return 0U;
    if (count >= 6U && qkv_rope_cache(dev, items, e, &first, norm, out))
        return norm ? 7U : 6U;
    if (count >= 4U && gated_gemv(dev, items, e, &first, norm, out))
        return norm ? 5U : 4U;
    return !norm && gemv_residual(dev, items, e, &first, out) ? 2U : 0U;
}
