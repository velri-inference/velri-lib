#include "velri_vk_abi.h"

#include <string.h>

/*
 * Typed Vulkan Batch/Decode Fusion Lowering (ZERO pc[128] mutation, ZERO 32-bit pointer packing).
 * Matches directly on typed `velri_submit_item` sequences and writes full 64-bit BDA slabs into
 * the batch's persistent host-BDA `vk_arg_writer`.
 */

typedef struct {
    uint64_t address;
    size_t bytes;
} device_span;

static device_span bound_span(const velri_buffer_binding *b, const velri_tensor_view *v) {
    if (!b || !b->mem_handle || !v) {
        return (device_span){0};
    }
    const vk_buf *buf = (const vk_buf *)b->mem_handle;
    size_t start = 0U, end = 0U;
    if (velri_tensor_view_byte_span(v, &start, &end) != VELRI_OK || b->byte_offset > buf->size ||
        end - start > buf->size - b->byte_offset) {
        return (device_span){0};
    }
    return (device_span){(uint64_t)buf->bda + b->byte_offset, end - start};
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

/* Every fused write is observable. Reject writes overlapping common inputs or other writes. */
static bool independent(const device_span *reads, size_t nr, const device_span *writes, size_t nw) {
    for (size_t i = 0U; i < nw; ++i) {
        for (size_t j = 0U; j < nr; ++j) {
            if (overlap(writes[i], reads[j])) return false;
        }
        for (size_t j = 0U; j < i; ++j) {
            if (overlap(writes[i], writes[j])) return false;
        }
    }
    return true;
}

static inline bool item_is_op(const velri_submit_item *it, velri_op_kind kind) {
    return it && !it->region && it->op && it->op->kind == kind;
}

static inline bool item_in_bda(const velri_submit_item *it, uint32_t idx, uint64_t *out) {
    if (!it || idx >= it->num_inputs || !velri_submit_item_input_present(it, idx) || !it->inputs) {
        return false;
    }
    return velri_vk_binding_bda(&it->inputs[idx], out);
}

static inline bool item_out_bda(const velri_submit_item *it, uint32_t idx, uint64_t *out) {
    if (!it || idx >= it->num_outputs || !it->outputs) {
        return false;
    }
    return velri_vk_binding_bda(&it->outputs[idx], out);
}

static inline uint32_t clamp_vec4_gx(const velri_backend_device *dev, uint32_t count) {
    uint32_t need = velri_div_ceil_u32(velri_div_ceil_u32(count, 4U), 256U);
    return velri_vk_clamp_gx(dev, need);
}

/* ---- Typed Item Extractors ---- */

typedef struct {
    uint64_t x, w, y;
    uint32_t rows, dim, x_stride, y_stride;
    float eps;
    bool has_weight, unit_offset;
    device_span sp_x, sp_w, sp_y;
} rms_info;

static bool parse_rms_f32(const velri_submit_item *it, bool single_row_only, bool require_weight,
                          rms_info *out) {
    if (!item_is_op(it, VELRI_OP_RMSNORM)) return false;
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].dtype != VELRI_DTYPE_F32) return false;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows == 0U ||
        (single_row_only && rows != 1U)) {
        return false;
    }
    bool has_w = (op->num_inputs > 1U && op->input_present[1]);
    if (require_weight && !has_w) return false;
    uint64_t xb = 0ULL, wb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &yb)) return false;
    if (has_w && !item_in_bda(it, 1U, &wb)) return false;
    uint32_t dim = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    if (dim == 0U || ((dim | xs | ys) & 3U) != 0U || ((xb | yb) & 15ULL) != 0ULL ||
        (has_w && (wb & 15ULL) != 0ULL)) {
        return false;
    }
    *out = (rms_info){
        .x = xb,
        .w = wb,
        .y = yb,
        .rows = rows,
        .dim = dim,
        .x_stride = xs,
        .y_stride = ys,
        .eps = op->raw.attr.rmsnorm.eps,
        .has_weight = has_w,
        .unit_offset = op->raw.attr.rmsnorm.unit_offset,
        .sp_x = input_span(it, 0U),
        .sp_w = has_w ? input_span(it, 1U) : (device_span){0},
        .sp_y = output_span(it, 0U),
    };
    return true;
}

typedef struct {
    uint64_t x, x_i8, scale_out;
    uint32_t rows, k, x_stride, xi8_stride;
    device_span sp_x, sp_xi8, sp_scale;
} quant_info;

static bool parse_quant_row(const velri_submit_item *it, quant_info *out) {
    if (!item_is_op(it, VELRI_OP_QUANTIZE_ROW)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows == 0U) return false;
    uint64_t xb = 0ULL, qb = 0ULL, sb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &qb) || !item_out_bda(it, 1U, &sb)) {
        return false;
    }
    *out = (quant_info){
        .x = xb,
        .x_i8 = qb,
        .scale_out = sb,
        .rows = rows,
        .k = (uint32_t)op->inputs[0].dims[1],
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .xi8_stride = (uint32_t)op->outputs[0].strides[0],
        .sp_x = input_span(it, 0U),
        .sp_xi8 = output_span(it, 0U),
        .sp_scale = output_span(it, 1U),
    };
    return true;
}

typedef struct {
    uint64_t x, w, bias, y;
    uint32_t m, k, w_stride, w_stride_bytes, w_fmt;
    bool has_bias;
    device_span sp_x, sp_w, sp_bias, sp_y;
} dense_lin_info;

static bool parse_dense_decode_linear(const velri_submit_item *it, dense_lin_info *out) {
    if (!item_is_op(it, VELRI_OP_LINEAR)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t w_fmt = 0U, elem_bytes = 4U;
    switch (velri_linear_classify(&op->raw.attr.linear.desc)) {
    case VELRI_LIN_F32:
        w_fmt = 0U;
        elem_bytes = 4U;
        break;
    case VELRI_LIN_F32X_F16W:
        w_fmt = 1U;
        elem_bytes = 2U;
        break;
    case VELRI_LIN_F32X_BF16W:
        w_fmt = 2U;
        elem_bytes = 2U;
        break;
    default:
        return false;
    }
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    if ((op->num_inputs > 3U && op->input_present[3]) ||
        (op->num_inputs > 4U && op->input_present[4])) {
        return false;
    }
    bool has_bias = (op->num_inputs > 2U && op->input_present[2]);
    uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &wb) || !item_out_bda(it, 0U, &yb)) {
        return false;
    }
    if (has_bias && !item_in_bda(it, 2U, &bb)) return false;

    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    uint32_t align_mask = (w_fmt == 0U) ? 3U : 7U;
    if (m == 0U || k == 0U || ((k | ws) & align_mask) != 0U || ((xb | wb) & 15ULL) != 0ULL) {
        return false;
    }
    uint64_t ws_bytes = (uint64_t)ws * (uint64_t)elem_bytes;
    if (ws_bytes > (uint64_t)UINT32_MAX) return false;

    *out = (dense_lin_info){
        .x = xb,
        .w = wb,
        .bias = bb,
        .y = yb,
        .m = m,
        .k = k,
        .w_stride = ws,
        .w_stride_bytes = (uint32_t)ws_bytes,
        .w_fmt = w_fmt,
        .has_bias = has_bias,
        .sp_x = input_span(it, 0U),
        .sp_w = input_span(it, 1U),
        .sp_bias = has_bias ? input_span(it, 2U) : (device_span){0},
        .sp_y = output_span(it, 0U),
    };
    return true;
}

typedef struct {
    uint64_t x, w, bias, x_scale, w_scale, y;
    uint32_t m, k, x_stride, w_stride, y_stride, flags;
    bool has_bias;
    device_span sp_x, sp_w, sp_bias, sp_xs, sp_ws, sp_y;
} w8_lin_info;

static bool parse_w8_decode_linear(const velri_submit_item *it, bool require_aligned16,
                                   bool require_packed_k, w8_lin_info *out) {
    if (!item_is_op(it, VELRI_OP_LINEAR)) return false;
    const velri_resolved_op *op = it->op;
    if (velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) return false;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    bool has_bias = (op->num_inputs > 2U && op->input_present[2]);
    uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, xsb = 0ULL, wsb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &wb) || !item_in_bda(it, 3U, &xsb) ||
        !item_in_bda(it, 4U, &wsb) || !item_out_bda(it, 0U, &yb)) {
        return false;
    }
    if (has_bias && !item_in_bda(it, 2U, &bb)) return false;
    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    if (m == 0U || k == 0U) return false;
    if (require_packed_k && ws != k) return false;
    if (require_aligned16 && (((k | ws) & 15U) != 0U || ((xb | wb) & 15ULL) != 0ULL)) {
        return false;
    }
    *out = (w8_lin_info){
        .x = xb,
        .w = wb,
        .bias = bb,
        .x_scale = xsb,
        .w_scale = wsb,
        .y = yb,
        .m = m,
        .k = k,
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .w_stride = ws,
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .flags = velri_op_linear_epilogue_flags(op),
        .has_bias = has_bias,
        .sp_x = input_span(it, 0U),
        .sp_w = input_span(it, 1U),
        .sp_bias = has_bias ? input_span(it, 2U) : (device_span){0},
        .sp_xs = input_span(it, 3U),
        .sp_ws = input_span(it, 4U),
        .sp_y = output_span(it, 0U),
    };
    return true;
}

typedef struct {
    uint64_t a, b, y;
    uint32_t count;
    float alpha, beta;
    bool has_b;
    device_span sp_a, sp_b, sp_y;
} axpby_info;

static bool parse_axpby_add_inplace(const velri_submit_item *it, axpby_info *out) {
    if (!item_is_op(it, VELRI_OP_VEC_AXPBY)) return false;
    const velri_resolved_op *op = it->op;
    if (op->raw.attr.axpby.alpha != 1.0f || op->raw.attr.axpby.beta != 1.0f ||
        op->num_inputs < 2U || !op->input_present[1]) {
        return false;
    }
    uint32_t count = 0U;
    if (velri_op_effective_elemwise_count(op, &op->inputs[0], it->params, &count) != VELRI_OK ||
        count == 0U) {
        return false;
    }
    uint64_t ab = 0ULL, bb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &ab) || !item_in_bda(it, 1U, &bb) || !item_out_bda(it, 0U, &yb) ||
        ab != yb) {
        return false;
    }
    *out = (axpby_info){
        .a = ab,
        .b = bb,
        .y = yb,
        .count = count,
        .alpha = 1.0f,
        .beta = 1.0f,
        .has_b = true,
        .sp_a = input_span(it, 0U),
        .sp_b = input_span(it, 1U),
        .sp_y = output_span(it, 0U),
    };
    return true;
}

typedef struct {
    uint64_t gate, up, y;
    uint32_t count;
    uint32_t up_idx;
    velri_act_kind act_kind;
    float clamp_limit;
    device_span sp_gate, sp_up, sp_y;
} gated_act_info;

static bool parse_gated_act_pair(const velri_submit_item *items, bool allow_gelu,
                                 gated_act_info *out) {
    if (!item_is_op(&items[0], VELRI_OP_ACTIVATION) || !item_is_op(&items[1], VELRI_OP_VEC_MUL)) {
        return false;
    }
    const velri_resolved_op *act = items[0].op;
    const velri_resolved_op *mul = items[1].op;
    velri_act_kind kind = act->raw.attr.activation.kind;
    if (kind != VELRI_ACT_SILU && (!allow_gelu || kind != VELRI_ACT_GELU_TANH)) {
        return false;
    }
    /* Match 2-op [ACT, VEC_MUL] only when unclamped (builder emits 3 ops when clamp_limit > 0). */
    if (act->raw.attr.activation.clamp_limit != 0.0f) {
        return false;
    }
    uint32_t act_n = 0U, mul_n = 0U;
    if (velri_op_effective_elemwise_count(act, &act->inputs[0], items[0].params, &act_n) != VELRI_OK ||
        velri_op_effective_elemwise_count(mul, &mul->inputs[0], items[1].params, &mul_n) != VELRI_OK ||
        act_n == 0U || mul_n != act_n) {
        return false;
    }
    uint64_t gx = 0ULL, gy = 0ULL, ma = 0ULL, mb = 0ULL, my = 0ULL;
    if (!item_in_bda(&items[0], 0U, &gx) || !item_out_bda(&items[0], 0U, &gy) ||
        !item_in_bda(&items[1], 0U, &ma) || !item_in_bda(&items[1], 1U, &mb) ||
        !item_out_bda(&items[1], 0U, &my) || my != gy) {
        return false;
    }
    uint64_t up_bda = 0ULL;
    uint32_t up_idx = 0U;
    if (ma == gy) {
        up_bda = mb;
        up_idx = 1U;
    } else if (mb == gy) {
        up_bda = ma;
        up_idx = 0U;
    } else {
        return false;
    }
    *out = (gated_act_info){
        .gate = gx,
        .up = up_bda,
        .y = my,
        .count = act_n,
        .up_idx = up_idx,
        .act_kind = kind,
        .clamp_limit = 0.0f,
        .sp_gate = input_span(&items[0], 0U),
        .sp_up = input_span(&items[1], up_idx),
        .sp_y = output_span(&items[1], 0U),
    };
    return true;
}

typedef struct {
    uint64_t cos_tbl, sin_tbl;
    uint32_t n_heads, head_dim, pos_offset;
    device_span sp_cos, sp_sin;
} rope_info;

static bool parse_half_rope_f32(const velri_submit_item *it, uint32_t proj_m, uint64_t proj_y,
                                rope_info *out) {
    if (!item_is_op(it, VELRI_OP_ROPE)) return false;
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].dtype != VELRI_DTYPE_F32 || op->raw.attr.rope.mode != VELRI_ROPE_HALF) {
        return false;
    }
    uint32_t nt = 0U, pos = 0U;
    if (velri_op_resolve_rope_step(op, it->params, &nt, &pos) != VELRI_OK || nt != 1U) {
        return false;
    }
    uint32_t nh = (uint32_t)op->inputs[0].dims[1];
    uint32_t hd = (uint32_t)op->inputs[0].dims[2];
    uint32_t rd = (uint32_t)op->raw.attr.rope.rotary_dim;
    uint32_t hsx = (uint32_t)op->inputs[0].strides[1];
    uint32_t hsy = (uint32_t)op->outputs[0].strides[1];
    uint64_t xb = 0ULL, cb = 0ULL, sb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &cb) || !item_in_bda(it, 2U, &sb) ||
        !item_out_bda(it, 0U, &yb)) {
        return false;
    }
    if (rd != hd || hd == 0U || (hd & 1U) != 0U || hsx != hd || hsy != hd ||
        (uint64_t)nh * (uint64_t)hd != (uint64_t)proj_m || xb != proj_y || yb != proj_y) {
        return false;
    }
    *out = (rope_info){
        .cos_tbl = cb,
        .sin_tbl = sb,
        .n_heads = nh,
        .head_dim = hd,
        .pos_offset = pos,
        .sp_cos = input_span(it, 1U),
        .sp_sin = input_span(it, 2U),
    };
    return true;
}

/* ---- Fusion Pattern Lowerers ---- */

static bool try_add_rms_quant(velri_backend_device *dev, const velri_submit_item *items,
                              vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_ADD_RMS_QUANT];
    if (!pipe) return false;
    axpby_info add;
    rms_info norm;
    quant_info q;
    if (!parse_axpby_add_inplace(&items[0], &add) || !parse_rms_f32(&items[1], false, true, &norm) ||
        !parse_quant_row(&items[2], &q)) {
        return false;
    }
    if ((uint64_t)add.count != (uint64_t)norm.rows * (uint64_t)norm.dim || norm.x != add.y ||
        norm.x_stride != norm.dim || (add.b & 15ULL) != 0ULL || q.rows != norm.rows ||
        q.k != norm.dim || q.x != norm.y || q.x_stride != norm.y_stride ||
        (q.x_i8 & 3ULL) != 0ULL || (q.xi8_stride & 3U) != 0ULL) {
        return false;
    }
    const bool alias_delta = (norm.y == add.b && norm.y_stride == norm.dim);
    const device_span reads[] = {norm.sp_w, add.sp_b};
    const device_span writes[] = {add.sp_y, norm.sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, alias_delta ? 1U : 2U, writes, 4U)) return false;
    if (alias_delta &&
        (overlap(add.sp_b, add.sp_y) || overlap(add.sp_b, q.sp_xi8) || overlap(add.sp_b, q.sp_scale))) {
        return false;
    }
    uint32_t gx = velri_vk_clamp_gx(dev, norm.rows);
    vk_add_rms_quant_args args = {
        .residual = add.y,
        .delta = add.b,
        .weight = norm.w,
        .normalized = norm.y,
        .quantized = q.x_i8,
        .scale = q.scale_out,
        .rows = norm.rows,
        .dim = norm.dim,
        .y_stride = norm.y_stride,
        .xi8_stride = q.xi8_stride,
        .eps = norm.eps,
        .unit_offset = norm.unit_offset ? 1U : 0U,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 3U;
    out->fused = true;
    return true;
}

static bool try_add_rms_f32(velri_backend_device *dev, const velri_submit_item *items,
                            vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_FUSED_ADD_RMSNORM_F32];
    if (!pipe || !item_is_op(&items[1], VELRI_OP_RMSNORM)) return false;
    axpby_info add;
    if (!parse_axpby_add_inplace(&items[0], &add)) return false;
    const velri_resolved_op *op = items[1].op;
    if (op->inputs[0].dtype != VELRI_DTYPE_F32) return false;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, items[1].params, &rows) != VELRI_OK || rows == 0U) return false;
    bool has_w = (op->num_inputs > 1U && op->input_present[1]);
    uint64_t nx = 0ULL, nw = 0ULL, ny = 0ULL;
    if (!item_in_bda(&items[1], 0U, &nx) || !item_out_bda(&items[1], 0U, &ny)) return false;
    if (has_w && !item_in_bda(&items[1], 1U, &nw)) return false;
    uint32_t dim = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    if ((uint64_t)add.count != (uint64_t)rows * (uint64_t)dim || nx != add.y || xs != dim) {
        return false;
    }
    const bool alias_delta = (ny == add.b && ys == dim);
    const device_span w_span = has_w ? input_span(&items[1], 1U) : (device_span){0};
    const device_span y_span = output_span(&items[1], 0U);
    if (has_w && (overlap(w_span, add.sp_y) || overlap(w_span, y_span))) return false;
    if (overlap(add.sp_y, y_span) || overlap(add.sp_y, add.sp_b)) return false;
    if (!alias_delta && overlap(add.sp_b, y_span)) return false;

    uint32_t gx = velri_vk_clamp_gx(dev, rows);
    vk_fused_add_rms_norm_args args = {
        .residual_inout = add.y,
        .x = add.b,
        .w = nw,
        .y = ny,
        .rows = rows,
        .dim = dim,
        .r_stride = dim,
        .x_stride = dim,
        .y_stride = ys,
        .eps = op->raw.attr.rmsnorm.eps,
        .has_weight = has_w ? 1U : 0U,
        .unit_offset = op->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U;
    out->fused = true;
    return true;
}

static bool try_gated_act_quant(velri_backend_device *dev, const velri_submit_item *items,
                                vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_GATED_SILU_QUANT];
    if (!pipe) return false;
    gated_act_info ga;
    quant_info q;
    if (!parse_gated_act_pair(items, true, &ga) || !parse_quant_row(&items[2], &q)) {
        return false;
    }
    if ((uint64_t)ga.count != (uint64_t)q.rows * (uint64_t)q.k || q.x != ga.y ||
        q.x_stride != q.k || ((q.k | q.xi8_stride) & 3U) != 0U ||
        ((ga.gate | ga.up | ga.y) & 15ULL) != 0ULL || (q.x_i8 & 3ULL) != 0ULL) {
        return false;
    }
    const bool inplace_gate = (ga.y == ga.gate);
    const device_span reads[] = {ga.sp_up, ga.sp_gate};
    const device_span writes[] = {ga.sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, inplace_gate ? 1U : 2U, writes, 3U)) return false;
    if (inplace_gate && (overlap(ga.sp_gate, q.sp_xi8) || overlap(ga.sp_gate, q.sp_scale))) {
        return false;
    }
    uint32_t gx = velri_vk_clamp_gx(dev, q.rows);
    vk_gated_silu_quant_args args = {
        .gate = ga.gate,
        .up = ga.up,
        .y = ga.y,
        .x_i8 = q.x_i8,
        .scale_out = q.scale_out,
        .rows = q.rows,
        .k = q.k,
        .xi8_stride = q.xi8_stride,
        .clamp_limit = ga.clamp_limit,
        .act_kind = (ga.act_kind == VELRI_ACT_GELU_TANH) ? 1U : 0U,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 3U;
    out->fused = true;
    return true;
}

static bool try_gated_act_f32(velri_backend_device *dev, const velri_submit_item *items,
                              vk_encoded_dispatch *out) {
    gated_act_info ga;
    if (!parse_gated_act_pair(items, true, &ga)) return false;
    int pid = (ga.act_kind == VELRI_ACT_GELU_TANH) ? PIPE_GATED_GELU_F32 : PIPE_GATED_SILU_F32;
    VkPipeline pipe = dev->pipes[pid];
    if (!pipe) return false;
    const bool inplace_gate = (ga.y == ga.gate);
    const device_span reads[] = {ga.sp_up, ga.sp_gate};
    if (!independent(reads, inplace_gate ? 1U : 2U, &ga.sp_y, 1U)) return false;

    uint32_t gx = clamp_vec4_gx(dev, ga.count);
    vk_gated_mlp_args args = {
        .gate = ga.gate,
        .up = ga.up,
        .y = ga.y,
        .count = ga.count,
        .clamp_limit = ga.clamp_limit,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U;
    out->fused = true;
    return true;
}

static bool residual_independent(const velri_submit_item *items, uint32_t n, device_span res) {
    for (uint32_t op = 0U; op < n; ++op) {
        const velri_submit_item *it = &items[op];
        for (uint32_t i = 0U; i < it->num_inputs; ++i) {
            if (velri_submit_item_input_present(it, i) && overlap(res, input_span(it, i))) {
                return false;
            }
        }
        for (uint32_t o = 0U; o < it->num_outputs; ++o) {
            if (overlap(res, output_span(it, o))) return false;
        }
    }
    return true;
}

/* Quantize + W8A8 GEMV [+ Residual], arbitrary K (chunked 8 KiB SMEM), optional bias. */
static bool try_quant_gemv_w8a8(velri_backend_device *dev, const velri_submit_item *items,
                                uint32_t count, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_QUANT_GEMV_W8A8];
    if (!pipe) return false;
    quant_info q;
    w8_lin_info lin;
    if (!parse_quant_row(&items[0], &q) || !parse_w8_decode_linear(&items[1], true, false, &lin)) {
        return false;
    }
    if (q.rows != 1U || q.k != lin.k || (q.x & 15ULL) != 0ULL || (q.x_i8 & 3ULL) != 0ULL ||
        q.x_i8 != lin.x || q.scale_out != lin.x_scale) {
        return false;
    }
    device_span reads[4] = {q.sp_x, lin.sp_w, lin.sp_ws, lin.sp_bias};
    size_t nr = lin.has_bias ? 4U : 3U;
    device_span writes[3] = {q.sp_xi8, q.sp_scale, lin.sp_y};
    if (!independent(reads, nr, writes, 3U)) return false;

    uint64_t residual_bda = 0ULL;
    uint32_t consumed = 2U;
    if (count >= 3U) {
        axpby_info add;
        if (parse_axpby_add_inplace(&items[2], &add) && add.b == lin.y && add.count == lin.m &&
            residual_independent(items, 2U, add.sp_y)) {
            residual_bda = add.y;
            consumed = 3U;
        }
    }

    uint32_t warps_per_wg = VK_ROW_WG_SIZE / dev->subgroup_size;
    uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(lin.m, 2U * warps_per_wg));
    vk_quant_gemv_args args = {
        .x = q.x,
        .x_i8 = q.x_i8,
        .scale_out = q.scale_out,
        .weights = lin.w,
        .weight_scale = lin.w_scale,
        .bias = lin.has_bias ? lin.bias : 0ULL,
        .y = lin.y,
        .residual = residual_bda,
        .channels = lin.m,
        .k4 = q.k / 4U,
        .stride16 = lin.w_stride / 16U,
        .grid_x = gx,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = consumed;
    out->fused = true;
    return true;
}

static bool try_w8_gemv_residual(velri_backend_device *dev, const velri_submit_item *items,
                                 vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_GEMV_W8A8];
    if (!pipe) return false;
    w8_lin_info lin;
    axpby_info add;
    if (!parse_w8_decode_linear(&items[0], false, false, &lin) ||
        !parse_axpby_add_inplace(&items[1], &add) || add.b != lin.y || add.count != lin.m ||
        !residual_independent(items, 1U, add.sp_y)) {
        return false;
    }
    uint32_t warps_per_wg = VK_GEMV_WG_SIZE / dev->subgroup_size;
    uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(lin.m, 2U * warps_per_wg));
    vk_linear_args args = {
        .x = lin.x,
        .w = lin.w,
        .bias = lin.has_bias ? lin.bias : 0ULL,
        .x_scale = lin.x_scale,
        .w_scale = lin.w_scale,
        .y = lin.y,
        .rows = 1U,
        .m = lin.m,
        .k = lin.k,
        .x_stride = lin.x_stride,
        .w_stride = lin.w_stride,
        .y_stride = lin.y_stride,
        .flags = lin.flags,
        .split_k = 1U,
        .residual = add.y,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U;
    out->fused = true;
    return true;
}

static bool try_w8_gated(velri_backend_device *dev, const velri_submit_item *items,
                         const rms_info *norm, vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_GATED_W8A8 : PIPE_GATED_W8A8];
    if (!pipe || !args_w) return false;
    quant_info qrow = {0};
    const uint32_t p = norm ? 2U : 0U;
    if (norm) {
        if (!parse_quant_row(&items[1], &qrow) || norm->rows != 1U || (norm->dim & 15U) != 0U ||
            qrow.rows != 1U || qrow.k != norm->dim || qrow.x != norm->y ||
            qrow.x_stride != norm->y_stride || (qrow.x_i8 & 3ULL) != 0ULL) {
            return false;
        }
    }
    w8_lin_info gate, up;
    gated_act_info act;
    if (!items[p + 1U].no_barrier_before ||
        !parse_w8_decode_linear(&items[p], true, true, &gate) ||
        !parse_w8_decode_linear(&items[p + 1U], true, true, &up) ||
        !parse_gated_act_pair(&items[p + 2U], true, &act)) {
        return false;
    }
    if (gate.x != up.x || gate.x_scale != up.x_scale || gate.k != up.k || gate.m != up.m ||
        act.count != gate.m || act.gate != gate.y || act.up != up.y || act.y != gate.y) {
        return false;
    }
    if (norm && (gate.x != qrow.x_i8 || gate.x_scale != qrow.scale_out || gate.k != qrow.k)) {
        return false;
    }

    device_span reads[8];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : gate.sp_x;
    if (norm) {
        if (norm->has_weight) reads[nr++] = norm->sp_w;
    } else {
        reads[nr++] = gate.sp_xs;
    }
    reads[nr++] = gate.sp_w;
    reads[nr++] = gate.sp_ws;
    reads[nr++] = up.sp_w;
    reads[nr++] = up.sp_ws;
    if (gate.has_bias) reads[nr++] = gate.sp_bias;
    if (up.has_bias) reads[nr++] = up.sp_bias;

    device_span writes[5];
    size_t nw = 0U;
    writes[nw++] = gate.sp_y;
    writes[nw++] = up.sp_y;
    if (norm) {
        writes[nw++] = norm->sp_y;
        writes[nw++] = qrow.sp_xi8;
        writes[nw++] = qrow.sp_scale;
    }
    if (!independent(reads, nr, writes, nw)) return false;

    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(gate.m, threads / dev->subgroup_size));
    uint32_t flags = (act.act_kind == VELRI_ACT_GELU_TANH) ? 2U : 0U;
    uint64_t slab_bda = 0ULL;
    if (norm) {
        if (norm->unit_offset) flags |= 1U;
        if (norm->has_weight) flags |= 4U;
        vk_rms_gated_w8_slab_args *sa = (vk_rms_gated_w8_slab_args *)velri_vk_arg_writer_alloc(
            args_w, sizeof(*sa), &slab_bda);
        if (!sa) return false;
        *sa = (vk_rms_gated_w8_slab_args){
            .x = norm->x,
            .norm_w = norm->w,
            .norm_y = norm->y,
            .x_i8 = qrow.x_i8,
            .x_scale = qrow.scale_out,
            .gate_w = gate.w,
            .up_w = up.w,
            .gate_scale = gate.w_scale,
            .up_scale = up.w_scale,
            .gate_bias = gate.has_bias ? gate.bias : 0ULL,
            .up_bias = up.has_bias ? up.bias : 0ULL,
            .up = up.y,
            .y = gate.y,
            .m = gate.m,
            .k16 = qrow.k / 16U,
            .eps = norm->eps,
            .clamp_limit = act.clamp_limit,
            .flags = flags,
            .pad = 0U,
        };
    } else {
        vk_gated_w8_slab_args *sa =
            (vk_gated_w8_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
        if (!sa) return false;
        *sa = (vk_gated_w8_slab_args){
            .x = gate.x,
            .gate_w = gate.w,
            .up_w = up.w,
            .x_scale = gate.x_scale,
            .gate_scale = gate.w_scale,
            .up_scale = up.w_scale,
            .gate_bias = gate.has_bias ? gate.bias : 0ULL,
            .up_bias = up.has_bias ? up.bias : 0ULL,
            .up = up.y,
            .y = gate.y,
            .m = gate.m,
            .k16 = gate.k / 16U,
            .clamp_limit = act.clamp_limit,
            .flags = flags,
        };
    }

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = norm ? 6U : 4U;
    out->fused = true;
    return true;
}

static bool try_w8_qkv(velri_backend_device *dev, const velri_submit_item *items,
                       const rms_info *norm, uint64_t step_params_bda, vk_arg_writer *args_w,
                       vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_QKV_W8A8 : PIPE_QKV_ROPE_W8A8];
    if (!pipe || !args_w) return false;
    quant_info qrow = {0};
    const uint32_t p = norm ? 2U : 0U;
    if (norm) {
        if (!parse_quant_row(&items[1], &qrow) || norm->rows != 1U || (norm->dim & 15U) != 0U ||
            qrow.rows != 1U || qrow.k != norm->dim || qrow.x != norm->y ||
            qrow.x_stride != norm->y_stride || (qrow.x_i8 & 3ULL) != 0ULL) {
            return false;
        }
    }
    w8_lin_info q, k, v;
    if (!items[p + 1U].no_barrier_before || !items[p + 2U].no_barrier_before ||
        !parse_w8_decode_linear(&items[p], true, true, &q) ||
        !parse_w8_decode_linear(&items[p + 1U], true, true, &k) ||
        !parse_w8_decode_linear(&items[p + 2U], true, true, &v)) {
        return false;
    }
    if (q.x != k.x || q.x != v.x || q.x_scale != k.x_scale || q.x_scale != v.x_scale ||
        q.k != k.k || q.k != v.k || k.m != v.m) {
        return false;
    }
    if (norm && (q.x != qrow.x_i8 || q.x_scale != qrow.scale_out || q.k != qrow.k)) {
        return false;
    }
    rope_info qr, kr;
    if (!parse_half_rope_f32(&items[p + 3U], q.m, q.y, &qr) ||
        !parse_half_rope_f32(&items[p + 4U], k.m, k.y, &kr) || qr.head_dim != kr.head_dim ||
        qr.cos_tbl != kr.cos_tbl || qr.sin_tbl != kr.sin_tbl || qr.pos_offset != kr.pos_offset) {
        return false;
    }

    device_span reads[13];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : q.sp_x;
    if (norm) {
        if (norm->has_weight) reads[nr++] = norm->sp_w;
    } else {
        reads[nr++] = q.sp_xs;
    }
    reads[nr++] = q.sp_w;
    reads[nr++] = q.sp_ws;
    reads[nr++] = k.sp_w;
    reads[nr++] = k.sp_ws;
    reads[nr++] = v.sp_w;
    reads[nr++] = v.sp_ws;
    reads[nr++] = qr.sp_cos;
    reads[nr++] = qr.sp_sin;
    if (q.has_bias) reads[nr++] = q.sp_bias;
    if (k.has_bias) reads[nr++] = k.sp_bias;
    if (v.has_bias) reads[nr++] = v.sp_bias;

    device_span writes[6];
    size_t nw = 0U;
    writes[nw++] = q.sp_y;
    writes[nw++] = k.sp_y;
    writes[nw++] = v.sp_y;
    if (norm) {
        writes[nw++] = norm->sp_y;
        writes[nw++] = qrow.sp_xi8;
        writes[nw++] = qrow.sp_scale;
    }
    if (!independent(reads, nr, writes, nw)) return false;

    const uint64_t total_pairs = ((uint64_t)q.m + (uint64_t)k.m + (uint64_t)v.m) / 2ULL;
    if (total_pairs == 0ULL || total_pairs > (uint64_t)UINT32_MAX) return false;
    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total_pairs, threads / dev->subgroup_size));

    uint64_t slab_bda = 0ULL;
    if (norm) {
        uint32_t flags = (norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 4U : 0U);
        vk_rms_qkv_w8_slab_args *sa = (vk_rms_qkv_w8_slab_args *)velri_vk_arg_writer_alloc(
            args_w, sizeof(*sa), &slab_bda);
        if (!sa) return false;
        *sa = (vk_rms_qkv_w8_slab_args){
            .x = norm->x,
            .norm_w = norm->w,
            .norm_y = norm->y,
            .x_i8 = qrow.x_i8,
            .x_scale = qrow.scale_out,
            .qw = q.w,
            .kw = k.w,
            .vw = v.w,
            .q_scale = q.w_scale,
            .k_scale = k.w_scale,
            .v_scale = v.w_scale,
            .q_bias = q.has_bias ? q.bias : 0ULL,
            .k_bias = k.has_bias ? k.bias : 0ULL,
            .v_bias = v.has_bias ? v.bias : 0ULL,
            .q = q.y,
            .k = k.y,
            .v = v.y,
            .cos_tbl = qr.cos_tbl,
            .sin_tbl = qr.sin_tbl,
            .step = step_params_bda,
            .q_pairs = q.m / 2U,
            .kv_pairs = k.m / 2U,
            .k16 = qrow.k / 16U,
            .half_dim = qr.head_dim / 2U,
            .pos = qr.pos_offset,
            .flags = flags,
            .eps = norm->eps,
            .pad = 0U,
        };
    } else {
        vk_qkv_rope_w8_slab_args *sa = (vk_qkv_rope_w8_slab_args *)velri_vk_arg_writer_alloc(
            args_w, sizeof(*sa), &slab_bda);
        if (!sa) return false;
        *sa = (vk_qkv_rope_w8_slab_args){
            .x = q.x,
            .qw = q.w,
            .kw = k.w,
            .vw = v.w,
            .x_scale = q.x_scale,
            .q_scale = q.w_scale,
            .k_scale = k.w_scale,
            .v_scale = v.w_scale,
            .q_bias = q.has_bias ? q.bias : 0ULL,
            .k_bias = k.has_bias ? k.bias : 0ULL,
            .v_bias = v.has_bias ? v.bias : 0ULL,
            .q = q.y,
            .k = k.y,
            .v = v.y,
            .cos_tbl = qr.cos_tbl,
            .sin_tbl = qr.sin_tbl,
            .step = step_params_bda,
            .q_rows = q.m,
            .kv_rows = k.m,
            .k16 = q.k / 16U,
            .half_dim = qr.head_dim / 2U,
            .pos = qr.pos_offset,
            .pad = 0U,
        };
    }
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = norm ? 7U : 5U;
    out->fused = true;
    return true;
}

static bool try_rms_quant(velri_backend_device *dev, const velri_submit_item *quant_it,
                          const rms_info *norm, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_RMS_QUANT];
    if (!pipe || !norm->has_weight) return false;
    quant_info q;
    if (!parse_quant_row(quant_it, &q) || q.rows != norm->rows || q.k != norm->dim ||
        q.x != norm->y || q.x_stride != norm->y_stride || (q.x_i8 & 3ULL) != 0ULL ||
        (q.xi8_stride & 3U) != 0ULL) {
        return false;
    }
    const bool inplace = (norm->x == norm->y && (norm->rows == 1U || norm->x_stride == norm->y_stride));
    if (norm->x == norm->y && !inplace) return false;
    const device_span reads[] = {norm->sp_w, norm->sp_x};
    const device_span writes[] = {norm->sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, inplace ? 1U : 2U, writes, 3U)) return false;
    if (inplace && (overlap(norm->sp_x, q.sp_xi8) || overlap(norm->sp_x, q.sp_scale))) {
        return false;
    }
    uint32_t gx = velri_vk_clamp_gx(dev, norm->rows);
    vk_rms_quant_args args = {
        .x = norm->x,
        .weight = norm->w,
        .normalized = norm->y,
        .quantized = q.x_i8,
        .scale = q.scale_out,
        .rows = norm->rows,
        .dim = norm->dim,
        .x_stride = norm->x_stride,
        .y_stride = norm->y_stride,
        .xi8_stride = q.xi8_stride,
        .eps = norm->eps,
        .unit_offset = norm->unit_offset ? 1U : 0U,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U;
    out->fused = true;
    return true;
}

/* [RMS] + Q + K + V + RoPE(Q) + RoPE(K) + KV_APPEND (does NOT consume SDPA item; sets
 * out->fused_sdpa_append = true so the following SDPA skips its stage-0 kv_append). */
static bool try_dense_qkv_rope_cache(velri_backend_device *dev, const velri_submit_item *items,
                                     const dense_lin_info *q, const rms_info *norm,
                                     uint64_t step_params_bda, vk_arg_writer *args_w,
                                     vk_encoded_dispatch *out) {
    if (!args_w || q->w_stride != q->k) return false;
    dense_lin_info k, v;
    rope_info qr, kr;
    if (!items[1].no_barrier_before || !items[2].no_barrier_before ||
        !parse_dense_decode_linear(&items[1], &k) || !parse_dense_decode_linear(&items[2], &v) ||
        !parse_half_rope_f32(&items[3], q->m, q->y, &qr) ||
        !parse_half_rope_f32(&items[4], k.m, k.y, &kr)) {
        return false;
    }
    if (q->x != k.x || q->x != v.x || q->k != k.k || q->k != v.k || k.m != v.m ||
        q->w_fmt != k.w_fmt || q->w_fmt != v.w_fmt || k.w_stride != k.k || v.w_stride != v.k ||
        qr.head_dim != kr.head_dim || qr.cos_tbl != kr.cos_tbl || qr.sin_tbl != kr.sin_tbl ||
        qr.pos_offset != kr.pos_offset) {
        return false;
    }
    /* Inspect the immediately following SDPA region to fold its KV cache append. */
    const velri_submit_item *sdpa_it = &items[5];
    if (!sdpa_it->region || sdpa_it->region->kind != VELRI_REGION_SDPA) return false;
    const velri_resolved_region *reg = sdpa_it->region;
    velri_sdpa_step_args aa;
    if (velri_region_resolve_sdpa_step(reg, sdpa_it->params, &aa) != VELRI_OK || aa.active_t != 1U) {
        return false;
    }
    uint64_t k_in_bda = 0ULL, v_in_bda = 0ULL, kc_bda = 0ULL, vc_bda = 0ULL;
    if (!item_in_bda(sdpa_it, 1U, &k_in_bda) || !item_in_bda(sdpa_it, 2U, &v_in_bda) ||
        !item_out_bda(sdpa_it, 1U, &kc_bda) || !item_out_bda(sdpa_it, 2U, &vc_bda)) {
        return false;
    }
    if (k_in_bda != k.y || v_in_bda != v.y || kc_bda == vc_bda ||
        reg->raw.attr.sdpa.n_kv_heads != kr.n_heads || aa.d_k != kr.head_dim ||
        aa.d_v != kr.head_dim || reg->outputs[1].strides[1] != kr.head_dim ||
        reg->outputs[2].strides[1] != kr.head_dim ||
        reg->outputs[1].strides[0] != (size_t)kr.n_heads * (size_t)kr.head_dim ||
        reg->outputs[2].strides[0] != (size_t)kr.n_heads * (size_t)kr.head_dim) {
        return false;
    }

    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
    const int pipe_id = norm ? (f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32)
                             : (f16 ? PIPE_QKV_ROPE_CACHE_F16KV : PIPE_QKV_ROPE_CACHE_F32);
    VkPipeline pipe = dev->pipes[pipe_id];
    if (!pipe) return false;

    device_span reads[10];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : q->sp_x;
    reads[nr++] = q->sp_w;
    reads[nr++] = k.sp_w;
    reads[nr++] = v.sp_w;
    reads[nr++] = qr.sp_cos;
    reads[nr++] = qr.sp_sin;
    if (norm && norm->has_weight) reads[nr++] = norm->sp_w;
    if (q->has_bias) reads[nr++] = q->sp_bias;
    if (k.has_bias) reads[nr++] = k.sp_bias;
    if (v.has_bias) reads[nr++] = v.sp_bias;

    device_span writes[6];
    size_t nw = 0U;
    writes[nw++] = q->sp_y;
    writes[nw++] = k.sp_y;
    writes[nw++] = v.sp_y;
    writes[nw++] = output_span(sdpa_it, 1U);
    writes[nw++] = output_span(sdpa_it, 2U);
    if (norm) writes[nw++] = norm->sp_y;
    if (!independent(reads, nr, writes, nw)) return false;

    const uint64_t pairs = ((uint64_t)q->m + (uint64_t)k.m + (uint64_t)v.m) / 2ULL;
    if (pairs == 0ULL || pairs > (uint64_t)UINT32_MAX) return false;
    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)pairs, threads / dev->subgroup_size));

    uint64_t slab_bda = 0ULL;
    vk_qkv_slab_args *sa =
        (vk_qkv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    uint32_t flags = (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
    if (norm) {
        if (norm->unit_offset) flags |= 1U;
        if (norm->has_weight) flags |= 4U;
    }
    *sa = (vk_qkv_slab_args){
        .x = norm ? norm->x : q->x,
        .qw = q->w,
        .kw = k.w,
        .vw = v.w,
        .q_bias = q->has_bias ? q->bias : 0ULL,
        .k_bias = k.has_bias ? k.bias : 0ULL,
        .v_bias = v.has_bias ? v.bias : 0ULL,
        .q = q->y,
        .k = k.y,
        .v = v.y,
        .c = qr.cos_tbl,
        .s = qr.sin_tbl,
        .k_cache = kc_bda,
        .v_cache = vc_bda,
        .step = step_params_bda,
        .norm_weight = norm ? norm->w : 0ULL,
        .norm_y = norm ? norm->y : 0ULL,
        .k4 = q->k / 4U,
        .q_heads = qr.n_heads,
        .kv_heads = kr.n_heads,
        .head_dim = kr.head_dim,
        .max_ctx = aa.max_ctx,
        .pos = qr.pos_offset,
        .kv_pos = aa.kv_pos,
        .w_fmt = q->w_fmt,
        .flags = flags,
        .eps = norm ? norm->eps : 0.0f,
        .pad = 0U,
    };

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = norm ? 6U : 5U; /* Leaves SDPA as the next item with skip_kv_append=true! */
    out->fused = true;
    out->fused_sdpa_append = true;
    return true;
}

static bool try_dense_gated_gemv(velri_backend_device *dev, const velri_submit_item *items,
                                 const dense_lin_info *gate, const rms_info *norm,
                                 vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[norm ? PIPE_RMS_GATED_GEMV_F32 : PIPE_GATED_GEMV_F32];
    if (!pipe || !args_w) return false;
    dense_lin_info up;
    gated_act_info act;
    if (!items[1].no_barrier_before || !parse_dense_decode_linear(&items[1], &up) ||
        !parse_gated_act_pair(&items[2], true, &act)) {
        return false;
    }
    if (gate->x != up.x || gate->m != up.m || gate->k != up.k || gate->w_fmt != up.w_fmt ||
        gate->w_stride_bytes != up.w_stride_bytes || act.count != gate->m ||
        act.gate != gate->y || act.up != up.y || act.y != gate->y) {
        return false;
    }

    device_span reads[6];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : gate->sp_x;
    reads[nr++] = gate->sp_w;
    reads[nr++] = up.sp_w;
    if (norm && norm->has_weight) reads[nr++] = norm->sp_w;
    if (gate->has_bias) reads[nr++] = gate->sp_bias;
    if (up.has_bias) reads[nr++] = up.sp_bias;

    device_span writes[3];
    size_t nw = 0U;
    writes[nw++] = gate->sp_y;
    writes[nw++] = up.sp_y;
    if (norm) writes[nw++] = norm->sp_y;
    if (!independent(reads, nr, writes, nw)) return false;

    const uint32_t threads = norm ? VK_ROW_WG_SIZE : VK_GEMV_WG_SIZE;
    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32(gate->m, threads / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_gated_gemv_slab_args *sa =
        (vk_gated_gemv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    uint32_t flags = (act.act_kind == VELRI_ACT_GELU_TANH) ? 2U : 0U;
    if (norm) {
        if (norm->unit_offset) flags |= 1U;
        if (norm->has_weight) flags |= 4U;
    }
    *sa = (vk_gated_gemv_slab_args){
        .x = norm ? norm->x : gate->x,
        .gate_w = gate->w,
        .up_w = up.w,
        .gate_bias = gate->has_bias ? gate->bias : 0ULL,
        .up_bias = up.has_bias ? up.bias : 0ULL,
        .up = up.y,
        .y = gate->y,
        .norm_weight = norm ? norm->w : 0ULL,
        .norm_y = norm ? norm->y : 0ULL,
        .m = gate->m,
        .k4 = gate->k / 4U,
        .w_stride_bytes = gate->w_stride_bytes,
        .w_fmt = gate->w_fmt,
        .flags = flags,
        .clamp_limit = act.clamp_limit,
        .eps = norm ? norm->eps : 0.0f,
        .pad = 0U,
    };

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = norm ? 5U : 4U;
    out->fused = true;
    return true;
}

static bool try_dense_gemv_residual(velri_backend_device *dev, const velri_submit_item *items,
                                    const dense_lin_info *lin, vk_encoded_dispatch *out) {
    VkPipeline pipe = dev->pipes[PIPE_GEMV_RESIDUAL_F32];
    if (!pipe) return false;
    axpby_info add;
    if (!parse_axpby_add_inplace(&items[1], &add) || add.b != lin->y || add.count != lin->m) {
        return false;
    }
    device_span reads[3] = {lin->sp_x, lin->sp_w, lin->sp_bias};
    size_t nr = lin->has_bias ? 3U : 2U;
    device_span writes[2] = {lin->sp_y, add.sp_y};
    if (!independent(reads, nr, writes, 2U)) return false;

    uint32_t warps_per_wg = VK_GEMV_WG_SIZE / dev->subgroup_size;
    uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(lin->m, warps_per_wg));
    vk_gemv_residual_args args = {
        .x = lin->x,
        .w = lin->w,
        .bias = lin->has_bias ? lin->bias : 0ULL,
        .y = lin->y,
        .residual = add.y,
        .k4 = lin->k / 4U,
        .m = lin->m,
        .w_stride_bytes = lin->w_stride_bytes,
        .w_fmt = lin->w_fmt,
        .grid_x = gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U;
    out->fused = true;
    return true;
}

static bool try_w8_prefill_multi(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, vk_arg_writer *args_w,
                                 vk_encoded_dispatch *out) {
    if (!args_w || count < 2U) return false;
    uint32_t n_proj = 0U;
    w8_lin_info lin[3];
    uint32_t rows0 = 0U;
    for (uint32_t p = 0U; p < 3U && p < count; ++p) {
        if (p > 0U && !items[p].no_barrier_before) break;
        if (!item_is_op(&items[p], VELRI_OP_LINEAR)) break;
        const velri_resolved_op *op = items[p].op;
        if (velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) break;
        uint32_t rows = 0U;
        if (velri_op_active_rows(op, items[p].params, &rows) != VELRI_OK || rows < 64U) break;
        if (p == 0U) rows0 = rows;
        else if (rows != rows0) break;
        bool has_bias = (op->num_inputs > 2U && op->input_present[2]);
        uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, xsb = 0ULL, wsb = 0ULL, yb = 0ULL;
        if (!item_in_bda(&items[p], 0U, &xb) || !item_in_bda(&items[p], 1U, &wb) ||
            !item_in_bda(&items[p], 3U, &xsb) || !item_in_bda(&items[p], 4U, &wsb) ||
            !item_out_bda(&items[p], 0U, &yb)) {
            break;
        }
        if (has_bias && !item_in_bda(&items[p], 2U, &bb)) break;
        uint32_t m = (uint32_t)op->inputs[1].dims[0];
        uint32_t k = (uint32_t)op->inputs[0].dims[1];
        uint32_t xs = (uint32_t)op->inputs[0].strides[0];
        uint32_t ws = (uint32_t)op->inputs[1].strides[0];
        if (m < 64U || k < 128U || (k & 127U) != 0U || ((xs | ws) & 15U) != 0U ||
            ((xb | wb) & 15ULL) != 0ULL) {
            break;
        }
        if (p > 0U && (xb != lin[0].x || xsb != lin[0].x_scale || k != lin[0].k ||
                       xs != lin[0].x_stride || ws != lin[0].w_stride)) {
            break;
        }
        lin[p] = (w8_lin_info){
            .x = xb,
            .w = wb,
            .bias = bb,
            .x_scale = xsb,
            .w_scale = wsb,
            .y = yb,
            .m = m,
            .k = k,
            .x_stride = xs,
            .w_stride = ws,
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .flags = velri_op_linear_epilogue_flags(op),
            .has_bias = has_bias,
            .sp_x = input_span(&items[p], 0U),
            .sp_w = input_span(&items[p], 1U),
            .sp_bias = has_bias ? input_span(&items[p], 2U) : (device_span){0},
            .sp_xs = input_span(&items[p], 3U),
            .sp_ws = input_span(&items[p], 4U),
            .sp_y = output_span(&items[p], 0U),
        };
        n_proj = p + 1U;
    }
    if (n_proj < 2U) return false;

    device_span reads[11];
    size_t nr = 0U;
    reads[nr++] = lin[0].sp_x;
    reads[nr++] = lin[0].sp_xs;
    device_span writes[3];
    for (uint32_t p = 0U; p < n_proj; ++p) {
        reads[nr++] = lin[p].sp_w;
        reads[nr++] = lin[p].sp_ws;
        if (lin[p].has_bias) reads[nr++] = lin[p].sp_bias;
        writes[p] = lin[p].sp_y;
    }
    if (!independent(reads, nr, writes, n_proj)) return false;

    uint32_t gx128[3] = {0U, 0U, 0U};
    uint32_t total_gx128 = 0U;
    for (uint32_t p = 0U; p < n_proj; ++p) {
        gx128[p] = velri_div_ceil_u32(lin[p].m, 128U);
        total_gx128 += gx128[p];
    }
    uint32_t gy128 = velri_div_ceil_u32(rows0, 128U);
    uint64_t tiles128 = (uint64_t)total_gx128 * (uint64_t)gy128;
    uint64_t k128_ceil = ((uint64_t)dev->target_wgs * 2ULL) / 5ULL;
    if (k128_ceil < 64ULL) k128_ceil = 64ULL;

    int pipe_id = -1;
    uint32_t gx = 0U, gy = 0U, off1 = 0U, off2 = 0U;
    if (rows0 >= 128U && tiles128 >= k128_ceil && dev->pipes[PIPE_GEMM_COOPMAT_W8A8_MULTI]) {
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI;
        gx = total_gx128;
        gy = gy128;
        off1 = gx128[0];
        off2 = gx128[0] + gx128[1];
    } else if (rows0 >= 128U && tiles128 >= 48ULL && dev->pipes[PIPE_GEMM_COOPMAT_W8A8_MULTI_K128]) {
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
        gx = total_gx128;
        gy = gy128;
        off1 = gx128[0];
        off2 = gx128[0] + gx128[1];
    } else if (dev->pipes[PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128]) {
        uint32_t gx64[3] = {0U, 0U, 0U};
        uint32_t total_gx64 = 0U;
        for (uint32_t p = 0U; p < n_proj; ++p) {
            gx64[p] = velri_div_ceil_u32(lin[p].m, 64U);
            total_gx64 += gx64[p];
        }
        uint32_t gy64 = velri_div_ceil_u32(rows0, 64U);
        if ((uint64_t)total_gx64 * (uint64_t)gy64 < 48ULL) {
            return false;
        }
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
        gx = total_gx64;
        gy = gy64;
        off1 = gx64[0];
        off2 = gx64[0] + gx64[1];
    }
    if (pipe_id < 0 || gx == 0U || gy == 0U || gx > dev->max_wg_count[0] ||
        gy > dev->max_wg_count[1]) {
        return false;
    }

    uint64_t slab_bda = 0ULL;
    vk_w8_prefill_multi_slab *sa =
        (vk_w8_prefill_multi_slab *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;
    memset(sa, 0, sizeof(*sa));
    sa->x = lin[0].x;
    sa->x_scale = lin[0].x_scale;
    for (uint32_t p = 0U; p < n_proj; ++p) {
        sa->w[p] = lin[p].w;
        sa->ws[p] = lin[p].w_scale;
        sa->b[p] = lin[p].has_bias ? lin[p].bias : 0ULL;
        sa->y[p] = lin[p].y;
        sa->m[p] = lin[p].m;
        sa->ys[p] = lin[p].y_stride;
        sa->fl[p] = lin[p].flags;
    }
    sa->rows = rows0;
    sa->k = lin[0].k;
    sa->x_stride = lin[0].x_stride;
    sa->w_stride = lin[0].w_stride;
    sa->n_proj = n_proj;
    sa->tile_off1 = off1;
    sa->tile_off2 = off2;
    sa->total_grid_x = gx;

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], dev->pipes[pipe_id], &push, sizeof(push), gx, gy, 1U);
    out->num_stages = 1U;
    out->consumed = n_proj;
    out->fused = true;
    return true;
}

static bool try_prefill_rope_kv(velri_backend_device *dev, const velri_submit_item *items,
                                uint32_t count, uint64_t step_params_bda,
                                vk_encoded_dispatch *out) {
    if (step_params_bda != 0ULL || count < 3U) return false;
    if (!item_is_op(&items[0], VELRI_OP_ROPE) || !item_is_op(&items[1], VELRI_OP_ROPE) ||
        !items[2].region || items[2].region->kind != VELRI_REGION_SDPA) {
        return false;
    }
    const velri_resolved_op *rq = items[0].op;
    const velri_resolved_op *rk = items[1].op;
    const velri_resolved_region *reg = items[2].region;
    if (rq->inputs[0].dtype != VELRI_DTYPE_F32 || rk->inputs[0].dtype != VELRI_DTYPE_F32 ||
        rq->raw.attr.rope.mode != VELRI_ROPE_HALF || rk->raw.attr.rope.mode != VELRI_ROPE_HALF) {
        return false;
    }
    uint32_t nt_q = 0U, pos_q = 0U, nt_k = 0U, pos_k = 0U;
    if (velri_op_resolve_rope_step(rq, items[0].params, &nt_q, &pos_q) != VELRI_OK ||
        velri_op_resolve_rope_step(rk, items[1].params, &nt_k, &pos_k) != VELRI_OK ||
        nt_q < 2U || nt_k != nt_q || pos_k != pos_q) {
        return false;
    }
    velri_sdpa_step_args aa;
    if (velri_region_resolve_sdpa_step(reg, items[2].params, &aa) != VELRI_OK ||
        aa.active_t != nt_q) {
        return false;
    }
    uint32_t nh = (uint32_t)rq->inputs[0].dims[1];
    uint32_t nkvh = (uint32_t)rk->inputs[0].dims[1];
    uint32_t hd = (uint32_t)rq->inputs[0].dims[2];
    uint32_t half_dim = hd >> 1U;
    if (hd == 0U || (hd & 7U) != 0U || rq->raw.attr.rope.rotary_dim != hd ||
        rk->raw.attr.rope.rotary_dim != hd || (uint32_t)rk->inputs[0].dims[2] != hd ||
        reg->raw.attr.sdpa.n_heads != nh || reg->raw.attr.sdpa.n_kv_heads != nkvh ||
        aa.d_k != hd || aa.d_v != hd || rq->inputs[0].strides[1] != hd ||
        rq->outputs[0].strides[1] != hd || rk->inputs[0].strides[1] != hd ||
        rk->outputs[0].strides[1] != hd) {
        return false;
    }
    uint64_t qx = 0ULL, qy = 0ULL, qc = 0ULL, qs = 0ULL;
    uint64_t kx = 0ULL, ky = 0ULL, kc_in = 0ULL, ks_in = 0ULL;
    uint64_t sd_q = 0ULL, sd_k = 0ULL, sd_v = 0ULL, k_cache = 0ULL, v_cache = 0ULL;
    if (!item_in_bda(&items[0], 0U, &qx) || !item_out_bda(&items[0], 0U, &qy) ||
        !item_in_bda(&items[0], 1U, &qc) || !item_in_bda(&items[0], 2U, &qs) ||
        !item_in_bda(&items[1], 0U, &kx) || !item_out_bda(&items[1], 0U, &ky) ||
        !item_in_bda(&items[1], 1U, &kc_in) || !item_in_bda(&items[1], 2U, &ks_in) ||
        !item_in_bda(&items[2], 0U, &sd_q) || !item_in_bda(&items[2], 1U, &sd_k) ||
        !item_in_bda(&items[2], 2U, &sd_v) || !item_out_bda(&items[2], 1U, &k_cache) ||
        !item_out_bda(&items[2], 2U, &v_cache)) {
        return false;
    }
    if (qx != qy || kx != ky || qc != kc_in || qs != ks_in || sd_q != qx || sd_k != kx ||
        k_cache == v_cache) {
        return false;
    }
    uint32_t q_stride = (uint32_t)rq->inputs[0].strides[0];
    uint32_t k_stride = (uint32_t)rk->inputs[0].strides[0];
    uint32_t v_stride = (uint32_t)reg->inputs[2].strides[0];
    uint32_t khs = (uint32_t)reg->outputs[1].strides[1];
    uint32_t krs = (uint32_t)reg->outputs[1].strides[0];
    uint32_t vhs = (uint32_t)reg->outputs[2].strides[1];
    uint32_t vrs = (uint32_t)reg->outputs[2].strides[0];
    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
    if (rq->outputs[0].strides[0] != q_stride || rk->outputs[0].strides[0] != k_stride ||
        ((q_stride | k_stride | v_stride | khs | krs | vhs | vrs | half_dim) & 3U) != 0U ||
        ((qx | kx | sd_v | qc | qs) & 15ULL) != 0ULL ||
        ((k_cache | v_cache) & (f16 ? 7ULL : 3ULL)) != 0ULL) {
        return false;
    }

    VkPipeline pipe = dev->pipes[f16 ? PIPE_PREFILL_ROPE_KV_F16KV : PIPE_PREFILL_ROPE_KV_F32];
    if (!pipe) return false;

    const device_span reads[] = {
        input_span(&items[0], 1U),
        input_span(&items[0], 2U),
        input_span(&items[2], 2U),
    };
    const device_span writes[] = {
        output_span(&items[0], 0U),
        output_span(&items[1], 0U),
        output_span(&items[2], 1U),
        output_span(&items[2], 2U),
    };
    if (!independent(reads, 3U, writes, 4U)) return false;

    uint64_t tok_units = ((uint64_t)nh + 2ULL * (uint64_t)nkvh) * (uint64_t)(half_dim >> 2U);
    uint64_t total_units = (uint64_t)nt_q * tok_units;
    if (total_units == 0ULL || total_units > (uint64_t)UINT32_MAX) return false;
    uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total_units, 256U));

    vk_prefill_rope_kv_args args = {
        .q = qx,
        .k = kx,
        .v = sd_v,
        .cos_tbl = qc,
        .sin_tbl = qs,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .rows = nt_q,
        .n_q_heads = nh,
        .n_kv_heads = nkvh,
        .head_dim = hd,
        .pos_offset = pos_q,
        .kv_pos = aa.kv_pos,
        .max_ctx = aa.max_ctx,
        .q_stride = q_stride,
        .k_stride = k_stride,
        .v_stride = v_stride,
        .k_head_stride = khs,
        .k_row_stride = krs,
        .v_head_stride = vhs,
        .v_row_stride = vrs,
        .flags = reg->raw.attr.sdpa.ring_kv ? 1U : 0U,
        .grid_x = gx,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    out->consumed = 2U; /* Leaves SDPA as the next item with skip_kv_append = true! */
    out->fused = true;
    out->fused_sdpa_append = true;
    return true;
}

uint32_t velri_vk_try_fuse_items(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint64_t step_params_bda, vk_arg_writer *args_w,
                                 vk_encoded_dispatch *out) {
    if (!dev || !items || count < 2U || !out || items[0].region || !items[0].op) {
        return 0U;
    }
    const velri_op_kind k0 = items[0].op->kind;

    if (k0 == VELRI_OP_ROPE && count >= 3U &&
        try_prefill_rope_kv(dev, items, count, step_params_bda, out)) {
        return out->consumed;
    }
    if (k0 == VELRI_OP_VEC_AXPBY) {
        if (dev->subgroup_size == 32U && count >= 3U && try_add_rms_quant(dev, items, out)) {
            return out->consumed;
        }
        return try_add_rms_f32(dev, items, out) ? out->consumed : 0U;
    }
    if (k0 == VELRI_OP_ACTIVATION) {
        if (dev->subgroup_size == 32U && count >= 3U && try_gated_act_quant(dev, items, out)) {
            return out->consumed;
        }
        return try_gated_act_f32(dev, items, out) ? out->consumed : 0U;
    }
    if (dev->subgroup_size != 32U) {
        return 0U;
    }
    if (k0 == VELRI_OP_QUANTIZE_ROW) {
        return try_quant_gemv_w8a8(dev, items, count, out) ? out->consumed : 0U;
    }
    if (k0 == VELRI_OP_LINEAR) {
        if (items[0].op->inputs[1].dtype == VELRI_DTYPE_I8) {
            if (try_w8_gemv_residual(dev, items, out)) return out->consumed;
            if (count >= 4U && try_w8_gated(dev, items, nullptr, args_w, out)) return out->consumed;
            if (count >= 5U && try_w8_qkv(dev, items, nullptr, step_params_bda, args_w, out)) {
                return out->consumed;
            }
            if (try_w8_prefill_multi(dev, items, count, args_w, out)) return out->consumed;
            return 0U;
        }
        dense_lin_info first;
        if (!parse_dense_decode_linear(&items[0], &first)) return 0U;
        if (count >= 6U &&
            try_dense_qkv_rope_cache(dev, items, &first, nullptr, step_params_bda, args_w, out)) {
            return out->consumed;
        }
        if (count >= 4U && try_dense_gated_gemv(dev, items, &first, nullptr, args_w, out)) {
            return out->consumed;
        }
        return try_dense_gemv_residual(dev, items, &first, out) ? out->consumed : 0U;
    }
    if (k0 == VELRI_OP_RMSNORM) {
        rms_info norm;
        if (!parse_rms_f32(&items[0], false, false, &norm)) return 0U;
        if (norm.rows == 1U) {
            if (count >= 7U && try_w8_qkv(dev, items, &norm, step_params_bda, args_w, out)) {
                return out->consumed;
            }
            if (count >= 6U && try_w8_gated(dev, items, &norm, args_w, out)) {
                return out->consumed;
            }
        }
        if (try_rms_quant(dev, &items[1], &norm, out)) {
            return out->consumed;
        }
        if (norm.rows != 1U || count < 5U) {
            return 0U;
        }
        dense_lin_info first;
        if (!parse_dense_decode_linear(&items[1], &first) || norm.y != first.x ||
            norm.dim != first.k) {
            return 0U;
        }
        if (count >= 7U && try_dense_qkv_rope_cache(dev, items + 1, &first, &norm, step_params_bda,
                                                    args_w, out)) {
            return out->consumed;
        }
        if (count >= 5U && try_dense_gated_gemv(dev, items + 1, &first, &norm, args_w, out)) {
            return out->consumed;
        }
    }
    return 0U;
}

/* ---- Planner Scratch Lifetime Extension Hook ---- */

static inline void vk_touch_lifetime(uint32_t sid, uint32_t step, uint32_t *first_use,
                                     uint32_t *last_use) {
    if (step < first_use[sid]) first_use[sid] = step;
    if (step > last_use[sid]) last_use[sid] = step;
}

static bool vk_match_op_kinds(const velri_lifetime_step *steps, uint32_t num_steps, uint32_t start,
                              const velri_op_kind *kinds, uint32_t count) {
    if (start + count > num_steps) {
        return false;
    }
    for (uint32_t k = 0U; k < count; ++k) {
        if (steps[start + k].is_region || steps[start + k].op->kind != kinds[k]) {
            return false;
        }
    }
    return true;
}

static bool is_dense_decode_weight(velri_dtype dt) {
    return dt == VELRI_DTYPE_F32 || dt == VELRI_DTYPE_F16 || dt == VELRI_DTYPE_BF16;
}

void velri_vk_plan_extend_lifetimes(const velri_backend_device *dev,
                                    const velri_lifetime_step *steps, uint32_t num_steps,
                                    uint32_t step_base, uint32_t *first_use, uint32_t *last_use) {
    (void)dev;
    if (!steps || num_steps < 2U || !first_use || !last_use) {
        return;
    }
    static const velri_op_kind k_act_mul_q[3] = {
        VELRI_OP_ACTIVATION, VELRI_OP_VEC_MUL, VELRI_OP_QUANTIZE_ROW,
    };
    static const velri_op_kind k_rms_gated_w8[6] = {
        VELRI_OP_RMSNORM, VELRI_OP_QUANTIZE_ROW, VELRI_OP_LINEAR,
        VELRI_OP_LINEAR,  VELRI_OP_ACTIVATION,   VELRI_OP_VEC_MUL,
    };
    static const velri_op_kind k_rms_qkv_w8[7] = {
        VELRI_OP_RMSNORM, VELRI_OP_QUANTIZE_ROW, VELRI_OP_LINEAR, VELRI_OP_LINEAR,
        VELRI_OP_LINEAR,  VELRI_OP_ROPE,         VELRI_OP_ROPE,
    };
    static const velri_op_kind k_rms_gated_dense[5] = {
        VELRI_OP_RMSNORM, VELRI_OP_LINEAR, VELRI_OP_LINEAR, VELRI_OP_ACTIVATION, VELRI_OP_VEC_MUL,
    };
    static const velri_op_kind k_rms_qkv_dense[6] = {
        VELRI_OP_RMSNORM, VELRI_OP_LINEAR, VELRI_OP_LINEAR,
        VELRI_OP_LINEAR,  VELRI_OP_ROPE,   VELRI_OP_ROPE,
    };

    for (uint32_t i = 0U; i + 1U < num_steps; ++i) {
        const velri_lifetime_step *a = &steps[i];
        const velri_lifetime_step *b = &steps[i + 1U];
        if (a->is_region || b->is_region) {
            continue;
        }
        if (vk_match_op_kinds(steps, num_steps, i, k_act_mul_q, 3U)) {
            const velri_lifetime_step *q = &steps[i + 2U];
            if (a->out_storage_idx[0] == b->in_storage_idx[0] &&
                b->out_storage_idx[0] == q->in_storage_idx[0] && b->op->input_present[1]) {
                vk_touch_lifetime(b->in_storage_idx[1], step_base + i + 2U, first_use, last_use);
            }
        }
        if (a->op->kind == VELRI_OP_QUANTIZE_ROW && b->op->kind == VELRI_OP_LINEAR &&
            b->op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            a->out_storage_idx[0] == b->in_storage_idx[0]) {
            vk_touch_lifetime(a->in_storage_idx[0], step_base + i + 1U, first_use, last_use);
        }
        if (vk_match_op_kinds(steps, num_steps, i, k_rms_gated_w8, 6U) &&
            a->out_storage_idx[0] == b->in_storage_idx[0] &&
            steps[i + 2U].op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            steps[i + 3U].op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            steps[i + 2U].in_storage_idx[0] == b->out_storage_idx[0] &&
            steps[i + 3U].in_storage_idx[0] == b->out_storage_idx[0]) {
            vk_touch_lifetime(a->in_storage_idx[0], step_base + i + 5U, first_use, last_use);
            vk_touch_lifetime(a->out_storage_idx[0], step_base + i + 5U, first_use, last_use);
        }
        if (vk_match_op_kinds(steps, num_steps, i, k_rms_qkv_w8, 7U) &&
            a->out_storage_idx[0] == b->in_storage_idx[0] &&
            steps[i + 2U].op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            steps[i + 3U].op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            steps[i + 4U].op->inputs[1].dtype == VELRI_DTYPE_I8 &&
            steps[i + 2U].in_storage_idx[0] == b->out_storage_idx[0] &&
            steps[i + 3U].in_storage_idx[0] == b->out_storage_idx[0] &&
            steps[i + 4U].in_storage_idx[0] == b->out_storage_idx[0]) {
            vk_touch_lifetime(a->in_storage_idx[0], step_base + i + 6U, first_use, last_use);
            vk_touch_lifetime(a->out_storage_idx[0], step_base + i + 6U, first_use, last_use);
        }
        if (vk_match_op_kinds(steps, num_steps, i, k_rms_gated_dense, 5U) &&
            is_dense_decode_weight(steps[i + 1U].op->inputs[1].dtype) &&
            is_dense_decode_weight(steps[i + 2U].op->inputs[1].dtype) &&
            steps[i + 1U].in_storage_idx[0] == a->out_storage_idx[0] &&
            steps[i + 2U].in_storage_idx[0] == a->out_storage_idx[0]) {
            vk_touch_lifetime(a->in_storage_idx[0], step_base + i + 4U, first_use, last_use);
            vk_touch_lifetime(a->out_storage_idx[0], step_base + i + 4U, first_use, last_use);
        }
        if (vk_match_op_kinds(steps, num_steps, i, k_rms_qkv_dense, 6U) &&
            is_dense_decode_weight(steps[i + 1U].op->inputs[1].dtype) &&
            is_dense_decode_weight(steps[i + 2U].op->inputs[1].dtype) &&
            is_dense_decode_weight(steps[i + 3U].op->inputs[1].dtype) &&
            steps[i + 1U].in_storage_idx[0] == a->out_storage_idx[0] &&
            steps[i + 2U].in_storage_idx[0] == a->out_storage_idx[0] &&
            steps[i + 3U].in_storage_idx[0] == a->out_storage_idx[0]) {
            vk_touch_lifetime(a->in_storage_idx[0], step_base + i + 5U, first_use, last_use);
            vk_touch_lifetime(a->out_storage_idx[0], step_base + i + 5U, first_use, last_use);
        }
    }
}
