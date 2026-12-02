#include "velri_vk_abi.h"

#include <stdlib.h>
#include <string.h>

/*
 * Typed Vulkan Batch/Decode Fusion Lowering (ZERO pc[128] mutation, ZERO 32-bit pointer packing).
 * Matches directly on typed `velri_submit_item` sequences and writes full 64-bit BDA slabs into
 * the batch's persistent host-BDA `vk_arg_writer`.
 */

static vk_device_span bound_span(const velri_buffer_binding *b, const velri_tensor_view *v) {
    if (!b || !b->mem_handle || !v) return (vk_device_span){0};
    const vk_buf *buf = (const vk_buf *)b->mem_handle;
    size_t start = 0U, end = 0U;
    if (velri_tensor_view_byte_span(v, &start, &end) != VELRI_OK || b->byte_offset > buf->size ||
        end - start > buf->size - b->byte_offset) {
        return (vk_device_span){0};
    }
    return (vk_device_span){(uint64_t)buf->bda + b->byte_offset, end - start};
}

static vk_device_span input_span(const velri_submit_item *item, uint32_t i) {
    return bound_span(&item->inputs[i], velri_submit_item_input_view(item, i));
}

static vk_device_span output_span(const velri_submit_item *item, uint32_t i) {
    return bound_span(&item->outputs[i], velri_submit_item_output_view(item, i));
}

static bool overlap(vk_device_span a, vk_device_span b) {
    return !a.bytes || !b.bytes ||
           (a.address <= b.address ? b.address - a.address < a.bytes
                                   : a.address - b.address < b.bytes);
}

/* Every fused write is observable. Reject writes overlapping common inputs or other writes. */
static bool independent(const vk_device_span *reads, size_t nr, const vk_device_span *writes,
                        size_t nw) {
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
    if (!it || idx >= it->num_outputs || !it->outputs) return false;
    return velri_vk_binding_bda(&it->outputs[idx], out);
}

static inline uint32_t clamp_vec4_gx(const velri_backend_device *dev, uint32_t count) {
    return velri_vk_clamp_gx(dev, velri_div_ceil_u32(velri_div_ceil_u32(count, 4U), 256U));
}

static inline bool finish_fused_stage(vk_encoded_dispatch *out, VkPipeline pipe, const void *pc,
                                      size_t pc_size, uint32_t gx, uint32_t gy, uint32_t consumed,
                                      bool fused_sdpa) {
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, pc, pc_size, gx, gy, 1U);
    out->num_stages = 1U;
    out->consumed = consumed;
    out->fused = true;
    out->fused_sdpa_append = fused_sdpa;
    return true;
}

/* ---- Typed Item Extractors (Shared with capture.c) ---- */

bool velri_vk_parse_rms_f32(const velri_submit_item *it, bool single_row_only, bool require_weight,
                            vk_rms_align_mode align_mode, vk_rms_info *out) {
    if (!item_is_op(it, VELRI_OP_RMSNORM)) return false;
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].rank != 2U || op->inputs[0].dtype != VELRI_DTYPE_F32 ||
        op->outputs[0].dtype != VELRI_DTYPE_F32) {
        return false;
    }
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows == 0U ||
        (single_row_only && rows != 1U)) {
        return false;
    }
    bool has_w = (op->num_inputs > 1U && op->input_present[1]);
    if (require_weight && !has_w) return false;
    if (has_w && op->inputs[1].dtype != VELRI_DTYPE_F32) return false;
    uint64_t xb = 0ULL, wb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &yb)) return false;
    if (has_w && !item_in_bda(it, 1U, &wb)) return false;
    uint32_t dim = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    if (dim == 0U) return false;
    if (align_mode == VK_RMS_ALIGN_ROW4 &&
        (((dim | xs | ys) & 3U) != 0U || ((xb | yb) & 15ULL) != 0ULL ||
         (has_w && (wb & 15ULL) != 0ULL))) {
        return false;
    }
    if (align_mode == VK_RMS_ALIGN_DIM16 &&
        ((dim & 15U) != 0U || (xb & 15ULL) != 0ULL || (has_w && (wb & 15ULL) != 0ULL))) {
        return false;
    }
    *out = (vk_rms_info){
        .x = xb, .w = wb, .y = yb,
        .rows = rows, .dim = dim, .x_stride = xs, .y_stride = ys,
        .eps = op->raw.attr.rmsnorm.eps,
        .has_weight = has_w, .unit_offset = op->raw.attr.rmsnorm.unit_offset,
        .sp_x = input_span(it, 0U),
        .sp_w = has_w ? input_span(it, 1U) : (vk_device_span){0},
        .sp_y = output_span(it, 0U),
    };
    return true;
}

bool velri_vk_parse_quant_row(const velri_submit_item *it, bool single_row_only,
                              vk_quant_info *out) {
    if (!item_is_op(it, VELRI_OP_QUANTIZE_ROW)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows == 0U ||
        (single_row_only && rows != 1U)) {
        return false;
    }
    uint64_t xb = 0ULL, qb = 0ULL, sb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &qb) || !item_out_bda(it, 1U, &sb)) {
        return false;
    }
    *out = (vk_quant_info){
        .x = xb, .x_i8 = qb, .scale_out = sb,
        .rows = rows, .k = (uint32_t)op->inputs[0].dims[1],
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .xi8_stride = (uint32_t)op->outputs[0].strides[0],
        .sp_x = input_span(it, 0U), .sp_xi8 = output_span(it, 0U), .sp_scale = output_span(it, 1U),
    };
    return true;
}

typedef struct {
    uint64_t x, w, bias, y;
    uint32_t m, k, x_stride, w_stride, y_stride, w_stride_bytes, w_fmt, flags;
    bool has_bias;
    vk_device_span sp_x, sp_w, sp_bias, sp_y;
} dense_lin_info;

static bool parse_dense_decode_linear(const velri_submit_item *it, dense_lin_info *out) {
    if (!item_is_op(it, VELRI_OP_LINEAR)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t w_fmt = 0U, elem_bytes = 4U;
    switch (velri_linear_classify(&op->raw.attr.linear.desc)) {
    case VELRI_LIN_F32:        w_fmt = 0U; elem_bytes = 4U; break;
    case VELRI_LIN_F32X_F16W:  w_fmt = 1U; elem_bytes = 2U; break;
    case VELRI_LIN_F32X_BF16W: w_fmt = 2U; elem_bytes = 2U; break;
    default:                   return false;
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
        .x = xb, .w = wb, .bias = bb, .y = yb,
        .m = m, .k = k,
        .x_stride = (uint32_t)op->inputs[0].strides[0], .w_stride = ws,
        .y_stride = (uint32_t)op->outputs[0].strides[0], .w_stride_bytes = (uint32_t)ws_bytes,
        .w_fmt = w_fmt, .flags = velri_op_linear_epilogue_flags(op), .has_bias = has_bias,
        .sp_x = input_span(it, 0U), .sp_w = input_span(it, 1U),
        .sp_bias = has_bias ? input_span(it, 2U) : (vk_device_span){0},
        .sp_y = output_span(it, 0U),
    };
    return true;
}

bool velri_vk_parse_w8_linear(const velri_submit_item *it, uint32_t min_rows, uint32_t max_rows,
                              vk_w8_lin_info *out) {
    if (!item_is_op(it, VELRI_OP_LINEAR)) return false;
    const velri_resolved_op *op = it->op;
    if (velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) return false;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows < min_rows ||
        rows > max_rows) {
        return false;
    }
    bool has_bias = (op->num_inputs > 2U && op->input_present[2]);
    uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, xsb = 0ULL, wsb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &wb) || !item_in_bda(it, 3U, &xsb) ||
        !item_in_bda(it, 4U, &wsb) || !item_out_bda(it, 0U, &yb)) {
        return false;
    }
    if (has_bias && !item_in_bda(it, 2U, &bb)) return false;
    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    if (m == 0U || k == 0U) return false;
    *out = (vk_w8_lin_info){
        .x = xb, .w = wb, .bias = bb, .x_scale = xsb, .w_scale = wsb, .y = yb,
        .rows = rows, .m = m, .k = k,
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .w_stride = (uint32_t)op->inputs[1].strides[0],
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .flags = velri_op_linear_epilogue_flags(op), .has_bias = has_bias,
        .sp_x = input_span(it, 0U), .sp_w = input_span(it, 1U),
        .sp_bias = has_bias ? input_span(it, 2U) : (vk_device_span){0},
        .sp_xs = input_span(it, 3U), .sp_ws = input_span(it, 4U), .sp_y = output_span(it, 0U),
    };
    return true;
}

bool velri_vk_parse_axpby_add_inplace(const velri_submit_item *it, bool allow_commuted,
                                      vk_axpby_info *out) {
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
    if (!item_in_bda(it, 0U, &ab) || !item_in_bda(it, 1U, &bb) || !item_out_bda(it, 0U, &yb)) {
        return false;
    }
    bool swapped = false;
    if (ab == yb) {
        swapped = false;
    } else if (allow_commuted && bb == yb) {
        swapped = true;
    } else {
        return false;
    }
    *out = (vk_axpby_info){
        .a = swapped ? bb : ab,
        .b = swapped ? ab : bb,
        .y = yb,
        .count = count,
        .alpha = 1.0f,
        .beta = 1.0f,
        .has_b = true,
        .sp_a = input_span(it, swapped ? 1U : 0U),
        .sp_b = input_span(it, swapped ? 0U : 1U),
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
    vk_device_span sp_gate, sp_up, sp_y;
} gated_act_info;

static bool parse_gated_act_pair(const velri_submit_item *items, bool allow_gelu,
                                 gated_act_info *out) {
    if (!item_is_op(&items[0], VELRI_OP_ACTIVATION) || !item_is_op(&items[1], VELRI_OP_VEC_MUL)) {
        return false;
    }
    const velri_resolved_op *act = items[0].op;
    const velri_resolved_op *mul = items[1].op;
    velri_act_kind kind = act->raw.attr.activation.kind;
    if (kind != VELRI_ACT_SILU && (!allow_gelu || kind != VELRI_ACT_GELU_TANH)) return false;
    /* Match 2-op [ACT, VEC_MUL] only when unclamped (builder emits 3 ops when clamp_limit > 0). */
    if (act->raw.attr.activation.clamp_limit != 0.0f) return false;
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
    if (ma == gy) { up_bda = mb; up_idx = 1U; }
    else if (mb == gy) { up_bda = ma; up_idx = 0U; }
    else return false;
    *out = (gated_act_info){
        .gate = gx, .up = up_bda, .y = my, .count = act_n, .up_idx = up_idx,
        .act_kind = kind, .clamp_limit = 0.0f,
        .sp_gate = input_span(&items[0], 0U), .sp_up = input_span(&items[1], up_idx),
        .sp_y = output_span(&items[1], 0U),
    };
    return true;
}

bool velri_vk_parse_half_rope_f32(const velri_submit_item *it, uint32_t min_rows, uint32_t max_rows,
                                  bool require_inplace, vk_rope_info *out) {
    if (!item_is_op(it, VELRI_OP_ROPE)) return false;
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].dtype != VELRI_DTYPE_F32 || op->outputs[0].dtype != VELRI_DTYPE_F32 ||
        op->raw.attr.rope.mode != VELRI_ROPE_HALF) {
        return false;
    }
    uint32_t nt = 0U, pos = 0U;
    if (velri_op_resolve_rope_step(op, it->params, &nt, &pos) != VELRI_OK || nt < min_rows ||
        nt > max_rows) {
        return false;
    }
    uint32_t nh = (uint32_t)op->inputs[0].dims[1];
    uint32_t hd = (uint32_t)op->inputs[0].dims[2];
    if (op->raw.attr.rope.rotary_dim != hd || hd == 0U || (hd & 1U) != 0U ||
        op->inputs[0].strides[1] != hd || op->outputs[0].strides[1] != hd) {
        return false;
    }
    uint64_t xb = 0ULL, cb = 0ULL, sb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &cb) || !item_in_bda(it, 2U, &sb) ||
        !item_out_bda(it, 0U, &yb) || (require_inplace && xb != yb)) {
        return false;
    }
    *out = (vk_rope_info){
        .x = xb, .y = yb, .cos_tbl = cb, .sin_tbl = sb,
        .rows = nt, .n_heads = nh, .head_dim = hd, .pos_offset = pos,
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .sp_cos = input_span(it, 1U), .sp_sin = input_span(it, 2U),
    };
    return true;
}

/* ---- Fusion Pattern Lowerers ---- */

static bool try_add_rms_quant(velri_backend_device *dev, const velri_submit_item *items,
                              vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_ADD_RMS_QUANT);
    if (!pipe) return false;
    vk_axpby_info add;
    vk_rms_info norm;
    vk_quant_info q;
    if (!velri_vk_parse_axpby_add_inplace(&items[0], false, &add) ||
        !velri_vk_parse_rms_f32(&items[1], false, true, VK_RMS_ALIGN_ROW4, &norm) ||
        !velri_vk_parse_quant_row(&items[2], false, &q)) {
        return false;
    }
    if ((uint64_t)add.count != (uint64_t)norm.rows * (uint64_t)norm.dim || norm.x != add.y ||
        norm.x_stride != norm.dim || (add.b & 15ULL) != 0ULL || q.rows != norm.rows ||
        q.k != norm.dim || q.x != norm.y || q.x_stride != norm.y_stride ||
        (q.x_i8 & 3ULL) != 0ULL || (q.xi8_stride & 3U) != 0ULL) {
        return false;
    }
    const bool alias_delta = (norm.y == add.b && norm.y_stride == norm.dim);
    const vk_device_span reads[] = {norm.sp_w, add.sp_b};
    const vk_device_span writes[] = {add.sp_y, norm.sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, alias_delta ? 1U : 2U, writes, 4U)) return false;
    if (alias_delta &&
        (overlap(add.sp_b, add.sp_y) || overlap(add.sp_b, q.sp_xi8) || overlap(add.sp_b, q.sp_scale))) {
        return false;
    }
    uint32_t gx = velri_vk_clamp_gx(dev, norm.rows);
    vk_add_rms_quant_args args = {
        .residual = add.y, .delta = add.b, .weight = norm.w, .normalized = norm.y,
        .quantized = q.x_i8, .scale = q.scale_out,
        .rows = norm.rows, .dim = norm.dim, .y_stride = norm.y_stride, .xi8_stride = q.xi8_stride,
        .eps = norm.eps, .unit_offset = norm.unit_offset ? 1U : 0U, .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 3U, false);
}

static bool try_add_rms_f32(velri_backend_device *dev, const velri_submit_item *items,
                            vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_FUSED_ADD_RMSNORM_F32);
    if (!pipe) return false;
    vk_axpby_info add;
    vk_rms_info norm;
    if (!velri_vk_parse_axpby_add_inplace(&items[0], false, &add) ||
        !velri_vk_parse_rms_f32(&items[1], false, false, VK_RMS_ALIGN_NONE, &norm)) {
        return false;
    }
    if ((uint64_t)add.count != (uint64_t)norm.rows * (uint64_t)norm.dim || norm.x != add.y ||
        norm.x_stride != norm.dim) {
        return false;
    }
    const bool alias_delta = (norm.y == add.b && norm.y_stride == norm.dim);
    if (norm.has_weight && (overlap(norm.sp_w, add.sp_y) || overlap(norm.sp_w, norm.sp_y))) {
        return false;
    }
    if (overlap(add.sp_y, norm.sp_y) || overlap(add.sp_y, add.sp_b)) return false;
    if (!alias_delta && overlap(add.sp_b, norm.sp_y)) return false;

    uint32_t gx = velri_vk_clamp_gx(dev, norm.rows);
    vk_fused_add_rms_norm_args args = {
        .residual_inout = add.y, .x = add.b, .w = norm.w, .y = norm.y,
        .rows = norm.rows, .dim = norm.dim, .r_stride = norm.dim, .x_stride = norm.dim,
        .y_stride = norm.y_stride, .eps = norm.eps,
        .has_weight = norm.has_weight ? 1U : 0U, .unit_offset = norm.unit_offset ? 1U : 0U,
        .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, false);
}

static bool try_gated_act_quant(velri_backend_device *dev, const velri_submit_item *items,
                                vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_GATED_SILU_QUANT);
    if (!pipe) return false;
    gated_act_info ga;
    vk_quant_info q;
    if (!parse_gated_act_pair(items, true, &ga) ||
        !velri_vk_parse_quant_row(&items[2], false, &q)) {
        return false;
    }
    if ((uint64_t)ga.count != (uint64_t)q.rows * (uint64_t)q.k || q.x != ga.y ||
        q.x_stride != q.k || ((q.k | q.xi8_stride) & 3U) != 0U ||
        ((ga.gate | ga.up | ga.y) & 15ULL) != 0ULL || (q.x_i8 & 3ULL) != 0ULL) {
        return false;
    }
    const bool inplace_gate = (ga.y == ga.gate);
    const vk_device_span reads[] = {ga.sp_up, ga.sp_gate};
    const vk_device_span writes[] = {ga.sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, inplace_gate ? 1U : 2U, writes, 3U)) return false;
    if (inplace_gate && (overlap(ga.sp_gate, q.sp_xi8) || overlap(ga.sp_gate, q.sp_scale))) {
        return false;
    }
    uint32_t gx = velri_vk_clamp_gx(dev, q.rows);
    vk_gated_silu_quant_args args = {
        .gate = ga.gate, .up = ga.up, .y = ga.y, .x_i8 = q.x_i8, .scale_out = q.scale_out,
        .rows = q.rows, .k = q.k, .xi8_stride = q.xi8_stride, .clamp_limit = ga.clamp_limit,
        .act_kind = (ga.act_kind == VELRI_ACT_GELU_TANH) ? 1U : 0U, .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 3U, false);
}

static bool try_gated_act_f32(velri_backend_device *dev, const velri_submit_item *items,
                              vk_encoded_dispatch *out) {
    gated_act_info ga;
    if (!parse_gated_act_pair(items, true, &ga)) return false;
    VkPipeline pipe = velri_vk_load_pipe(
        dev, (ga.act_kind == VELRI_ACT_GELU_TANH) ? PIPE_GATED_GELU_F32 : PIPE_GATED_SILU_F32);
    if (!pipe) return false;
    const bool inplace_gate = (ga.y == ga.gate);
    const vk_device_span reads[] = {ga.sp_up, ga.sp_gate};
    if (!independent(reads, inplace_gate ? 1U : 2U, &ga.sp_y, 1U)) return false;

    uint32_t gx = clamp_vec4_gx(dev, ga.count);
    vk_gated_mlp_args args = {
        .gate = ga.gate, .up = ga.up, .y = ga.y, .count = ga.count,
        .clamp_limit = ga.clamp_limit, .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, false);
}

static bool residual_independent(const velri_submit_item *items, uint32_t n, vk_device_span res) {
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

static bool finish_residual_gemv(const velri_backend_device *dev, VkPipeline pipe, uint64_t x,
                                 uint64_t w, uint64_t bias, uint64_t x_scale, uint64_t w_scale,
                                 uint64_t y, uint32_t m, uint32_t k, uint32_t x_stride,
                                 uint32_t w_stride, uint32_t y_stride, uint32_t flags,
                                 uint64_t residual, vk_encoded_dispatch *out) {
    uint32_t gx = velri_vk_clamp_gx(
        dev, velri_div_ceil_u32(m, 2U * (VK_GEMV_WG_SIZE / dev->subgroup_size)));
    vk_linear_args args = {
        .x = x, .w = w, .bias = bias, .x_scale = x_scale, .w_scale = w_scale, .y = y,
        .rows = 1U, .m = m, .k = k, .x_stride = x_stride, .w_stride = w_stride,
        .y_stride = y_stride, .flags = flags, .split_k = 1U, .residual = residual,
        .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, false);
}

static bool try_w8_gemv_residual(velri_backend_device *dev, const velri_submit_item *items,
                                 vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_GEMV_W8A8);
    if (!pipe) return false;
    vk_w8_lin_info lin;
    vk_axpby_info add;
    if (!velri_vk_parse_w8_linear(&items[0], 1U, 1U, &lin) ||
        !velri_vk_parse_axpby_add_inplace(&items[1], false, &add) || add.b != lin.y ||
        add.count != lin.m || !residual_independent(items, 1U, add.sp_y)) {
        return false;
    }
    return finish_residual_gemv(dev, pipe, lin.x, lin.w, lin.has_bias ? lin.bias : 0ULL,
                                lin.x_scale, lin.w_scale, lin.y, lin.m, lin.k, lin.x_stride,
                                lin.w_stride, lin.y_stride, lin.flags, add.y, out);
}

static bool try_rms_quant(velri_backend_device *dev, const velri_submit_item *quant_it,
                          const vk_rms_info *norm, vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_RMS_QUANT);
    if (!pipe || !norm->has_weight) return false;
    vk_quant_info q;
    if (!velri_vk_parse_quant_row(quant_it, false, &q) || q.rows != norm->rows ||
        q.k != norm->dim || q.x != norm->y || q.x_stride != norm->y_stride ||
        (q.x_i8 & 3ULL) != 0ULL || (q.xi8_stride & 3U) != 0ULL) {
        return false;
    }
    const bool inplace =
        (norm->x == norm->y && (norm->rows == 1U || norm->x_stride == norm->y_stride));
    if (norm->x == norm->y && !inplace) return false;
    const vk_device_span reads[] = {norm->sp_w, norm->sp_x};
    const vk_device_span writes[] = {norm->sp_y, q.sp_xi8, q.sp_scale};
    if (!independent(reads, inplace ? 1U : 2U, writes, 3U)) return false;
    if (inplace && (overlap(norm->sp_x, q.sp_xi8) || overlap(norm->sp_x, q.sp_scale))) return false;
    uint32_t gx = velri_vk_clamp_gx(dev, norm->rows);
    vk_rms_quant_args args = {
        .x = norm->x, .weight = norm->w, .normalized = norm->y, .quantized = q.x_i8,
        .scale = q.scale_out, .rows = norm->rows, .dim = norm->dim, .x_stride = norm->x_stride,
        .y_stride = norm->y_stride, .xi8_stride = q.xi8_stride, .eps = norm->eps,
        .unit_offset = norm->unit_offset ? 1U : 0U, .grid_x = gx, .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, false);
}

/* [RMS] + Q + K + V + RoPE(Q) + RoPE(K) + KV_APPEND (does NOT consume SDPA item; sets
 * out->fused_sdpa_append = true so the following SDPA skips its stage-0 kv_append). */
static bool try_dense_qkv_rope_cache(velri_backend_device *dev, const velri_submit_item *items,
                                     const dense_lin_info *q, const vk_rms_info *norm,
                                     uint64_t step_params_bda, vk_arg_writer *args_w,
                                     vk_encoded_dispatch *out) {
    if (!args_w || q->w_stride != q->k) return false;
    dense_lin_info k, v;
    vk_rope_info qr, kr;
    if (!items[1].no_barrier_before || !items[2].no_barrier_before ||
        !parse_dense_decode_linear(&items[1], &k) || !parse_dense_decode_linear(&items[2], &v) ||
        !velri_vk_parse_half_rope_f32(&items[3], 1U, 1U, true, &qr) ||
        !velri_vk_parse_half_rope_f32(&items[4], 1U, 1U, true, &kr) ||
        qr.x != q->y || (uint64_t)qr.n_heads * (uint64_t)qr.head_dim != (uint64_t)q->m ||
        kr.x != k.y || (uint64_t)kr.n_heads * (uint64_t)kr.head_dim != (uint64_t)k.m) {
        return false;
    }
    if (q->x != k.x || q->x != v.x || q->k != k.k || q->k != v.k || k.m != v.m ||
        q->w_fmt != k.w_fmt || q->w_fmt != v.w_fmt || k.w_stride != k.k || v.w_stride != v.k ||
        qr.head_dim != kr.head_dim || qr.cos_tbl != kr.cos_tbl || qr.sin_tbl != kr.sin_tbl ||
        qr.pos_offset != kr.pos_offset) {
        return false;
    }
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
    VkPipeline pipe = velri_vk_load_pipe(dev, f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32);
    if (!pipe) return false;

    vk_device_span reads[10];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : q->sp_x;
    reads[nr++] = q->sp_w; reads[nr++] = k.sp_w; reads[nr++] = v.sp_w;
    reads[nr++] = qr.sp_cos; reads[nr++] = qr.sp_sin;
    if (norm && norm->has_weight) reads[nr++] = norm->sp_w;
    if (q->has_bias) reads[nr++] = q->sp_bias;
    if (k.has_bias) reads[nr++] = k.sp_bias;
    if (v.has_bias) reads[nr++] = v.sp_bias;

    vk_device_span writes[6];
    size_t nw = 0U;
    writes[nw++] = q->sp_y; writes[nw++] = k.sp_y; writes[nw++] = v.sp_y;
    writes[nw++] = output_span(sdpa_it, 1U); writes[nw++] = output_span(sdpa_it, 2U);
    if (norm) writes[nw++] = norm->sp_y;
    if (!independent(reads, nr, writes, nw)) return false;

    const uint64_t pairs = ((uint64_t)q->m + (uint64_t)k.m + (uint64_t)v.m) / 2ULL;
    if (pairs == 0ULL || pairs > (uint64_t)UINT32_MAX) return false;
    const uint32_t gx = velri_vk_clamp_gx(
        dev, velri_div_ceil_u32((uint32_t)pairs, VK_ROW_WG_SIZE / dev->subgroup_size));

    uint64_t slab_bda = 0ULL;
    vk_qkv_slab_args *sa =
        (vk_qkv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    uint32_t flags = (reg->raw.attr.sdpa.ring_kv ? 2U : 0U) |
                     (norm ? (8U | (norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 4U : 0U))
                           : 0U);
    *sa = (vk_qkv_slab_args){
        .x = norm ? norm->x : q->x, .qw = q->w, .kw = k.w, .vw = v.w,
        .q_bias = q->has_bias ? q->bias : 0ULL, .k_bias = k.has_bias ? k.bias : 0ULL,
        .v_bias = v.has_bias ? v.bias : 0ULL,
        .q = q->y, .k = k.y, .v = v.y, .c = qr.cos_tbl, .s = qr.sin_tbl,
        .k_cache = kc_bda, .v_cache = vc_bda, .step = step_params_bda,
        .norm_weight = norm ? norm->w : 0ULL, .norm_y = norm ? norm->y : 0ULL,
        .k4 = q->k / 4U, .q_heads = qr.n_heads, .kv_heads = kr.n_heads, .head_dim = kr.head_dim,
        .max_ctx = aa.max_ctx, .pos = qr.pos_offset, .kv_pos = aa.kv_pos,
        .w_fmt = q->w_fmt, .flags = flags, .eps = norm ? norm->eps : 0.0f,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    return finish_fused_stage(out, pipe, &push, sizeof(push), gx, 1U, norm ? 6U : 5U, true);
}

static bool try_dense_gated_gemv(velri_backend_device *dev, const velri_submit_item *items,
                                 const dense_lin_info *gate, const vk_rms_info *norm,
                                 vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_RMS_GATED_GEMV_F32);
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

    vk_device_span reads[6];
    size_t nr = 0U;
    reads[nr++] = norm ? norm->sp_x : gate->sp_x;
    reads[nr++] = gate->sp_w; reads[nr++] = up.sp_w;
    if (norm && norm->has_weight) reads[nr++] = norm->sp_w;
    if (gate->has_bias) reads[nr++] = gate->sp_bias;
    if (up.has_bias) reads[nr++] = up.sp_bias;

    vk_device_span writes[3];
    size_t nw = 0U;
    writes[nw++] = gate->sp_y; writes[nw++] = up.sp_y;
    if (norm) writes[nw++] = norm->sp_y;
    if (!independent(reads, nr, writes, nw)) return false;

    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32(gate->m, VK_ROW_WG_SIZE / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_gated_gemv_slab_args *sa =
        (vk_gated_gemv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    uint32_t flags = ((act.act_kind == VELRI_ACT_GELU_TANH) ? 2U : 0U) |
                     (norm ? (8U | (norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 4U : 0U))
                           : 0U);
    *sa = (vk_gated_gemv_slab_args){
        .x = norm ? norm->x : gate->x, .gate_w = gate->w, .up_w = up.w,
        .gate_bias = gate->has_bias ? gate->bias : 0ULL,
        .up_bias = up.has_bias ? up.bias : 0ULL,
        .up = up.y, .y = gate->y,
        .norm_weight = norm ? norm->w : 0ULL, .norm_y = norm ? norm->y : 0ULL,
        .m = gate->m, .k4 = gate->k / 4U, .w_stride_bytes = gate->w_stride_bytes,
        .w_fmt = gate->w_fmt, .flags = flags, .clamp_limit = act.clamp_limit,
        .eps = norm ? norm->eps : 0.0f, .pad = 0U,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    return finish_fused_stage(out, pipe, &push, sizeof(push), gx, 1U, norm ? 5U : 4U, false);
}

static bool try_dense_gemv_residual(velri_backend_device *dev, const velri_submit_item *items,
                                    const dense_lin_info *lin, vk_encoded_dispatch *out) {
    static const int k_pipes[3] = {PIPE_GEMV_F32, PIPE_GEMV_F32X_F16W, PIPE_GEMV_F32X_BF16W};
    VkPipeline pipe = velri_vk_load_pipe(dev, k_pipes[lin->w_fmt]);
    if (!pipe) return false;
    vk_axpby_info add;
    if (!velri_vk_parse_axpby_add_inplace(&items[1], false, &add) || add.b != lin->y ||
        add.count != lin->m) {
        return false;
    }
    vk_device_span reads[3] = {lin->sp_x, lin->sp_w, lin->sp_bias};
    vk_device_span writes[2] = {lin->sp_y, add.sp_y};
    if (!independent(reads, lin->has_bias ? 3U : 2U, writes, 2U)) return false;

    return finish_residual_gemv(dev, pipe, lin->x, lin->w, lin->has_bias ? lin->bias : 0ULL, 0ULL,
                                0ULL, lin->y, lin->m, lin->k, lin->x_stride, lin->w_stride,
                                lin->y_stride, lin->flags, add.y, out);
}

static bool try_w8_prefill_multi(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, vk_arg_writer *args_w,
                                 vk_encoded_dispatch *out) {
    if (!args_w || count < 2U) return false;
    uint32_t n_proj = 0U;
    vk_w8_lin_info lin[3];
    for (uint32_t p = 0U; p < 3U && p < count; ++p) {
        if (p > 0U && !items[p].no_barrier_before) break;
        if (!velri_vk_parse_w8_linear(&items[p], 64U, UINT32_MAX, &lin[p])) break;
        if (lin[p].m < 64U || lin[p].k < 128U || (lin[p].k & 127U) != 0U ||
            ((lin[p].x_stride | lin[p].w_stride) & 15U) != 0U ||
            ((lin[p].x | lin[p].w) & 15ULL) != 0ULL) {
            break;
        }
        if (p > 0U && (lin[p].rows != lin[0].rows || lin[p].x != lin[0].x ||
                       lin[p].x_scale != lin[0].x_scale || lin[p].k != lin[0].k ||
                       lin[p].x_stride != lin[0].x_stride || lin[p].w_stride != lin[0].w_stride)) {
            break;
        }
        n_proj = p + 1U;
    }
    if (n_proj < 2U) return false;
    const uint32_t rows0 = lin[0].rows;

    vk_device_span reads[11];
    size_t nr = 0U;
    reads[nr++] = lin[0].sp_x;
    reads[nr++] = lin[0].sp_xs;
    vk_device_span writes[3];
    for (uint32_t p = 0U; p < n_proj; ++p) {
        reads[nr++] = lin[p].sp_w;
        reads[nr++] = lin[p].sp_ws;
        if (lin[p].has_bias) reads[nr++] = lin[p].sp_bias;
        writes[p] = lin[p].sp_y;
    }
    if (!independent(reads, nr, writes, n_proj)) return false;

    uint32_t gx128[3] = {0U, 0U, 0U}, total_gx128 = 0U;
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
    if (rows0 >= 128U && tiles128 >= k128_ceil &&
        velri_vk_load_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI) != VK_NULL_HANDLE) {
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI;
        gx = total_gx128; gy = gy128; off1 = gx128[0]; off2 = gx128[0] + gx128[1];
    } else if (rows0 >= 128U && tiles128 >= 48ULL &&
               velri_vk_load_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_K128) != VK_NULL_HANDLE) {
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
        gx = total_gx128; gy = gy128; off1 = gx128[0]; off2 = gx128[0] + gx128[1];
    } else if (velri_vk_load_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128) != VK_NULL_HANDLE) {
        uint32_t gx64[3] = {0U, 0U, 0U}, total_gx64 = 0U;
        for (uint32_t p = 0U; p < n_proj; ++p) {
            gx64[p] = velri_div_ceil_u32(lin[p].m, 64U);
            total_gx64 += gx64[p];
        }
        uint32_t gy64 = velri_div_ceil_u32(rows0, 64U);
        if ((uint64_t)total_gx64 * (uint64_t)gy64 < 48ULL) return false;
        pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
        gx = total_gx64; gy = gy64; off1 = gx64[0]; off2 = gx64[0] + gx64[1];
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
#define SET_MULTI_PROJ(I)                                                          \
    do {                                                                           \
        sa->w##I = lin[I].w; sa->ws##I = lin[I].w_scale;                           \
        sa->b##I = lin[I].has_bias ? lin[I].bias : 0ULL; sa->y##I = lin[I].y;      \
        sa->m##I = lin[I].m; sa->ys##I = lin[I].y_stride; sa->fl##I = lin[I].flags;\
    } while (0)
    SET_MULTI_PROJ(0);
    SET_MULTI_PROJ(1);
    if (n_proj > 2U) SET_MULTI_PROJ(2);
#undef SET_MULTI_PROJ
    sa->rows = rows0;
    sa->k = lin[0].k;
    sa->x_stride = lin[0].x_stride;
    sa->w_stride = lin[0].w_stride;
    sa->n_proj = n_proj;
    sa->tile_off1 = off1;
    sa->tile_off2 = off2;
    sa->total_grid_x = gx;

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    return finish_fused_stage(out, velri_vk_load_pipe(dev, pipe_id), &push, sizeof(push), gx, gy,
                              n_proj, false);
}

static bool try_prefill_rope_kv(velri_backend_device *dev, const velri_submit_item *items,
                                uint32_t count, uint64_t step_params_bda,
                                vk_encoded_dispatch *out) {
    if (step_params_bda != 0ULL || count < 3U || !items[2].region ||
        items[2].region->kind != VELRI_REGION_SDPA) {
        return false;
    }
    vk_rope_info qr, kr;
    if (!velri_vk_parse_half_rope_f32(&items[0], 2U, UINT32_MAX, true, &qr) ||
        !velri_vk_parse_half_rope_f32(&items[1], 2U, UINT32_MAX, true, &kr)) {
        return false;
    }
    const velri_resolved_region *reg = items[2].region;
    velri_sdpa_step_args aa;
    if (velri_region_resolve_sdpa_step(reg, items[2].params, &aa) != VELRI_OK ||
        kr.rows != qr.rows || kr.pos_offset != qr.pos_offset || aa.active_t != qr.rows) {
        return false;
    }
    const uint32_t hd = qr.head_dim;
    const uint32_t half_dim = hd >> 1U;
    if ((hd & 7U) != 0U || kr.head_dim != hd || qr.cos_tbl != kr.cos_tbl ||
        qr.sin_tbl != kr.sin_tbl || qr.y_stride != qr.x_stride || kr.y_stride != kr.x_stride ||
        reg->raw.attr.sdpa.n_heads != qr.n_heads || reg->raw.attr.sdpa.n_kv_heads != kr.n_heads ||
        aa.d_k != hd || aa.d_v != hd) {
        return false;
    }
    uint64_t sd_q = 0ULL, sd_k = 0ULL, sd_v = 0ULL, k_cache = 0ULL, v_cache = 0ULL;
    if (!item_in_bda(&items[2], 0U, &sd_q) || !item_in_bda(&items[2], 1U, &sd_k) ||
        !item_in_bda(&items[2], 2U, &sd_v) || !item_out_bda(&items[2], 1U, &k_cache) ||
        !item_out_bda(&items[2], 2U, &v_cache) || sd_q != qr.x || sd_k != kr.x ||
        k_cache == v_cache) {
        return false;
    }
    uint32_t v_stride = (uint32_t)reg->inputs[2].strides[0];
    uint32_t khs = (uint32_t)reg->outputs[1].strides[1];
    uint32_t krs = (uint32_t)reg->outputs[1].strides[0];
    uint32_t vhs = (uint32_t)reg->outputs[2].strides[1];
    uint32_t vrs = (uint32_t)reg->outputs[2].strides[0];
    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
    if (((qr.x_stride | kr.x_stride | v_stride | khs | krs | vhs | vrs | half_dim) & 3U) != 0U ||
        ((qr.x | kr.x | sd_v | qr.cos_tbl | qr.sin_tbl) & 15ULL) != 0ULL ||
        ((k_cache | v_cache) & (f16 ? 7ULL : 3ULL)) != 0ULL) {
        return false;
    }
    VkPipeline pipe = velri_vk_load_pipe(dev, f16 ? PIPE_PREFILL_ROPE_KV_F16KV : PIPE_PREFILL_ROPE_KV_F32);
    if (!pipe) return false;

    const vk_device_span reads[] = {qr.sp_cos, qr.sp_sin, input_span(&items[2], 2U)};
    const vk_device_span writes[] = {
        output_span(&items[0], 0U), output_span(&items[1], 0U),
        output_span(&items[2], 1U), output_span(&items[2], 2U),
    };
    if (!independent(reads, 3U, writes, 4U)) return false;

    uint64_t tok_units =
        ((uint64_t)qr.n_heads + 2ULL * (uint64_t)kr.n_heads) * (uint64_t)(half_dim >> 2U);
    uint64_t total_units = (uint64_t)qr.rows * tok_units;
    if (total_units == 0ULL || total_units > (uint64_t)UINT32_MAX) return false;
    uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total_units, 256U));

    vk_prefill_rope_kv_args args = {
        .q = qr.x, .k = kr.x, .v = sd_v, .cos_tbl = qr.cos_tbl, .sin_tbl = qr.sin_tbl,
        .k_cache = k_cache, .v_cache = v_cache,
        .rows = qr.rows, .n_q_heads = qr.n_heads, .n_kv_heads = kr.n_heads, .head_dim = hd,
        .pos_offset = qr.pos_offset, .kv_pos = aa.kv_pos, .max_ctx = aa.max_ctx,
        .q_stride = qr.x_stride, .k_stride = kr.x_stride, .v_stride = v_stride,
        .k_head_stride = khs, .k_row_stride = krs, .v_head_stride = vhs, .v_row_stride = vrs,
        .flags = reg->raw.attr.sdpa.ring_kv ? 1U : 0U, .grid_x = gx,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, true);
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
    if (dev->subgroup_size != 32U) return 0U;
    if (k0 == VELRI_OP_LINEAR) {
        if (items[0].op->inputs[1].dtype == VELRI_DTYPE_I8) {
            if (try_w8_gemv_residual(dev, items, out)) return out->consumed;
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
        vk_rms_info norm;
        if (!velri_vk_parse_rms_f32(&items[0], false, false, VK_RMS_ALIGN_ROW4, &norm)) return 0U;
        if (try_rms_quant(dev, &items[1], &norm, out)) return out->consumed;
        if (norm.rows != 1U || count < 5U) return 0U;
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

/* ---- Whole-Model W8A8 Pre-Norm Decode Fusion Matcher (Used by capture.c) ---- */

static inline bool fast_w8_bda_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    if (a == 0ULL || b == 0ULL || a_bytes == 0ULL || b_bytes == 0ULL) {
        return false;
    }
    uint64_t a_end = (a <= UINT64_MAX - a_bytes) ? (a + a_bytes) : UINT64_MAX;
    uint64_t b_end = (b <= UINT64_MAX - b_bytes) ? (b + b_bytes) : UINT64_MAX;
    return a < b_end && b < a_end;
}

static bool match_fast_w8_lin(const velri_submit_item *it, uint32_t exp_m, uint32_t exp_k,
                              uint64_t exp_x, uint64_t exp_xs, uint64_t *out_w, uint64_t *out_ws,
                              uint64_t *out_bias, uint64_t *out_y, uint32_t *out_m,
                              uint32_t *out_w_stride) {
    vk_w8_lin_info li;
    if (!velri_vk_parse_w8_linear(it, 1U, 1U, &li) || (li.k & 15U) != 0U ||
        (li.w_stride & 15U) != 0U || (li.w & 15ULL) != 0ULL || (exp_m && li.m != exp_m) ||
        (exp_k && li.k != exp_k) || (exp_x && li.x != exp_x) ||
        (exp_xs && li.x_scale != exp_xs)) {
        return false;
    }
    *out_w = li.w;
    *out_ws = li.w_scale;
    *out_bias = li.has_bias ? li.bias : 0ULL;
    *out_y = li.y;
    if (out_m) *out_m = li.m;
    if (out_w_stride) *out_w_stride = li.w_stride;
    return true;
}

static bool match_fast_rms(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_dim,
                           vk_rms_info *out) {
    return velri_vk_parse_rms_f32(it, true, false, VK_RMS_ALIGN_DIM16, out) &&
           (!exp_x || out->x == exp_x) && (!exp_dim || out->dim == exp_dim);
}

static bool match_fast_quant(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_k,
                             uint64_t *out_xi8, uint64_t *out_xs) {
    vk_quant_info qi;
    if (!velri_vk_parse_quant_row(it, true, &qi) || qi.x != exp_x || qi.k != exp_k) return false;
    *out_xi8 = qi.x_i8;
    *out_xs = qi.scale_out;
    return true;
}

static bool match_fast_rope(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_heads,
                            uint32_t exp_hd, uint64_t *io_cos, uint64_t *io_sin, uint64_t *out_y) {
    vk_rope_info ri;
    if (!velri_vk_parse_half_rope_f32(it, 1U, 1U, false, &ri) || ri.x != exp_x ||
        ri.n_heads != exp_heads || (exp_hd && ri.head_dim != exp_hd) ||
        (*io_cos && (*io_cos != ri.cos_tbl || *io_sin != ri.sin_tbl))) {
        return false;
    }
    *io_cos = ri.cos_tbl;
    *io_sin = ri.sin_tbl;
    *out_y = ri.y;
    return true;
}

static bool match_fast_add(const velri_submit_item *it, uint64_t exp_y, uint64_t exp_b,
                           uint32_t exp_n) {
    vk_axpby_info ai;
    return velri_vk_parse_axpby_add_inplace(it, true, &ai) && ai.y == exp_y && ai.b == exp_b &&
           ai.count == exp_n;
}

bool velri_vk_match_fast_w8a8_decode(const velri_backend_device *dev,
                                     const velri_submit_item *items, uint32_t count,
                                     vk_fast_w8_match *out) {
    memset(out, 0, sizeof(*out));
    if (dev->subgroup_size != 32U || dev->max_wg_invocations < 512U ||
        dev->max_wg_size_x < 512U || count < 20U) {
        return false;
    }

    uint32_t idx = 0U;
    vk_fast_w8_model_info md;
    memset(&md, 0, sizeof(md));

    /* 1. Optional Embedding prefix (VELRI_OP_GATHER). */
    if (items[0].op && items[0].op->kind == VELRI_OP_GATHER && items[0].num_inputs >= 2U &&
        items[0].num_outputs >= 1U && velri_op_gather_has_indices(items[0].op)) {
        const velri_resolved_op *op = items[0].op;
        uint32_t rows = 0U;
        if (velri_op_active_rows(op, items[0].params, &rows) == VELRI_OK && rows == 1U &&
            op->outputs[0].dtype == VELRI_DTYPE_F32 && op->inputs[1].dtype == VELRI_DTYPE_I32 &&
            (op->inputs[0].dtype == VELRI_DTYPE_F32 || op->inputs[0].dtype == VELRI_DTYPE_F16 ||
             op->inputs[0].dtype == VELRI_DTYPE_BF16)) {
            uint64_t ew = 0ULL, tids = 0ULL, xo = 0ULL;
            uint32_t d = (uint32_t)op->inputs[0].dims[1];
            uint32_t es = (uint32_t)op->inputs[0].strides[0];
            if (velri_vk_binding_bda(&items[0].inputs[0], &ew) &&
                velri_vk_binding_bda(&items[0].inputs[1], &tids) &&
                velri_vk_binding_bda(&items[0].outputs[0], &xo) && (xo & 15ULL) == 0ULL &&
                (ew & 15ULL) == 0ULL && (d & 15U) == 0U && (es & 3U) == 0U) {
                md.embed_w = ew;
                md.token_ids = tids;
                md.x = xo;
                md.dim = d;
                md.vocab_size = (uint32_t)op->inputs[0].dims[0];
                md.embed_stride = es;
                md.embed_dtype = (op->inputs[0].dtype == VELRI_DTYPE_F32)
                                     ? 1U
                                     : ((op->inputs[0].dtype == VELRI_DTYPE_F16) ? 2U : 3U);
                md.embed_scale = 1.0f;
                idx = 1U;
                /* Optional Gemma-style in-place embedding scale (VEC_AXPBY alpha=s, beta=0). */
                if (idx < count && items[idx].op && items[idx].op->kind == VELRI_OP_VEC_AXPBY &&
                    items[idx].op->raw.attr.axpby.beta == 0.0f &&
                    items[idx].op->raw.attr.axpby.alpha != 0.0f) {
                    uint32_t sn = 0U;
                    uint64_t sx = 0ULL, sy = 0ULL;
                    if (velri_op_effective_elemwise_count(items[idx].op, &items[idx].op->inputs[0],
                                                          items[idx].params, &sn) == VELRI_OK &&
                        sn == md.dim && velri_vk_binding_bda(&items[idx].inputs[0], &sx) &&
                        velri_vk_binding_bda(&items[idx].outputs[0], &sy) && sx == md.x &&
                        sy == md.x) {
                        md.embed_scale = items[idx].op->raw.attr.axpby.alpha;
                        idx++;
                    }
                }
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    /* 2. Match L >= 1 contiguous 20-item W8A8 Pre-Norm layers. */
    uint32_t max_layers = (count - idx) / 20U;
    if (max_layers == 0U) {
        return false;
    }
    vk_fast_w8_layer_info *ld_arr = (vk_fast_w8_layer_info *)calloc(max_layers, sizeof(*ld_arr));
    if (!ld_arr) {
        return false;
    }
    uint32_t n_layers = 0U;
    bool kv_is_f16 = false;
    bool kv_dtype_set = false;
    bool elided_slice = false;
    bool ok = true;

    uint64_t x_cur = md.x;
    while (idx + 20U <= count) {
        if (!items[idx].op || items[idx].op->kind != VELRI_OP_RMSNORM) {
            break;
        }
        if (idx + 3U == count && items[idx + 1U].op &&
            items[idx + 1U].op->kind == VELRI_OP_QUANTIZE_ROW && items[idx + 2U].op &&
            items[idx + 2U].op->kind == VELRI_OP_LINEAR) {
            break;
        }

        vk_fast_w8_layer_info ld;
        memset(&ld, 0, sizeof(ld));
        vk_rms_info r0;
        uint64_t xi8_0 = 0ULL, xs_0 = 0ULL;
        if (!match_fast_rms(&items[idx + 0U], x_cur, md.dim, &r0) ||
            !match_fast_quant(&items[idx + 1U], r0.y, r0.dim, &xi8_0, &xs_0)) {
            ok = false;
            break;
        }
        const uint32_t dim = r0.dim;
        ld.in_norm_w = r0.w;
        ld.in_eps = r0.eps;
        if (md.x == 0ULL) {
            md.x = r0.x;
            x_cur = r0.x;
            md.dim = dim;
        }
        if (r0.has_weight) ld.layer_flags |= 4U;
        if (r0.unit_offset) ld.layer_flags |= 1U;

        uint64_t qy = 0ULL, ky = 0ULL, vy = 0ULL;
        uint32_t qm = 0U, km = 0U, vm = 0U, qws = 0U, kws = 0U, vws = 0U;
        if (!match_fast_w8_lin(&items[idx + 2U], md.q_dim, dim, xi8_0, xs_0, &ld.qw, &ld.q_scale,
                               &ld.q_bias, &qy, &qm, &qws) ||
            !match_fast_w8_lin(&items[idx + 3U], md.kv_dim, dim, xi8_0, xs_0, &ld.kw, &ld.k_scale,
                               &ld.k_bias, &ky, &km, &kws) ||
            !match_fast_w8_lin(&items[idx + 4U], md.kv_dim, dim, xi8_0, xs_0, &ld.vw, &ld.v_scale,
                               &ld.v_bias, &vy, &vm, &vws) ||
            km != vm || qws != dim || kws != dim || vws != dim) {
            ok = false;
            break;
        }

        if (!items[idx + 7U].region || items[idx + 7U].region->kind != VELRI_REGION_SDPA) {
            ok = false;
            break;
        }
        const velri_resolved_region *reg = items[idx + 7U].region;
        velri_sdpa_step_args aa;
        if (velri_region_resolve_sdpa_step(reg, items[idx + 7U].params, &aa) != VELRI_OK ||
            aa.active_t != 1U || aa.d_k != aa.d_v ||
            (aa.d_k != 32U && aa.d_k != 64U && aa.d_k != 128U && aa.d_k != 256U)) {
            ok = false;
            break;
        }
        uint32_t nh = reg->raw.attr.sdpa.n_heads;
        uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
        if (nh == 0U || nkvh == 0U || (nh % nkvh) != 0U || nh * aa.d_k != qm ||
            nkvh * aa.d_k != km || (qm & 15U) != 0U) {
            ok = false;
            break;
        }
        bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
        if ((reg->outputs[1].dtype != VELRI_DTYPE_F32 && !f16) ||
            reg->outputs[2].dtype != reg->outputs[1].dtype) {
            ok = false;
            break;
        }
        if (kv_dtype_set && kv_is_f16 != f16) {
            ok = false;
            break;
        }
        kv_is_f16 = f16;
        kv_dtype_set = true;

        uint64_t qr_y = 0ULL, kr_y = 0ULL;
        if (!match_fast_rope(&items[idx + 5U], qy, nh, aa.d_k, &ld.cos_tbl, &ld.sin_tbl, &qr_y) ||
            !match_fast_rope(&items[idx + 6U], ky, nkvh, aa.d_k, &ld.cos_tbl, &ld.sin_tbl, &kr_y)) {
            ok = false;
            break;
        }
        uint64_t sq = 0ULL, sk = 0ULL, sv = 0ULL, sy = 0ULL, kc = 0ULL, vc = 0ULL;
        if (!velri_vk_binding_bda(&items[idx + 7U].inputs[0], &sq) ||
            !velri_vk_binding_bda(&items[idx + 7U].inputs[1], &sk) ||
            !velri_vk_binding_bda(&items[idx + 7U].inputs[2], &sv) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[0], &sy) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[1], &kc) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[2], &vc)) {
            ok = false;
            break;
        }
        if (sq != qr_y || sk != kr_y || sv != vy || kc == vc ||
            ((kc | vc | qr_y | sy) & 15ULL) != 0ULL ||
            fast_w8_bda_overlap(qr_y, (uint64_t)qm * sizeof(float), sy,
                                (uint64_t)qm * sizeof(float))) {
            ok = false;
            break;
        }
        ld.q_buf = qr_y;
        ld.attn_out = sy;
        ld.k_cache = kc;
        ld.v_cache = vc;
        ld.k_head_stride = (uint32_t)reg->outputs[1].strides[1];
        ld.k_row_stride = (uint32_t)reg->outputs[1].strides[0];
        ld.v_head_stride = (uint32_t)reg->outputs[2].strides[1];
        ld.v_row_stride = (uint32_t)reg->outputs[2].strides[0];
        if (((ld.k_row_stride | ld.v_row_stride) & 3U) != 0U) {
            ok = false;
            break;
        }
        ld.sliding_window = reg->raw.attr.sdpa.sliding_window;
        ld.causal_flags = (reg->raw.attr.sdpa.causal ? 1U : 0U) |
                          (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
        ld.max_ctx = aa.max_ctx;
        ld.attn_scale = aa.scale;

        if (n_layers == 0U) {
            md.q_dim = qm;
            md.kv_dim = km;
            md.n_heads = nh;
            md.n_kv_heads = nkvh;
            md.head_dim = aa.d_k;
            md.half_rot_dim = aa.d_k / 2U;
        } else if (md.n_heads != nh || md.n_kv_heads != nkvh || md.head_dim != aa.d_k) {
            ok = false;
            break;
        }

        uint64_t oi8 = 0ULL, os = 0ULL, oy = 0ULL;
        uint32_t ows = 0U;
        if (!match_fast_quant(&items[idx + 8U], sy, qm, &oi8, &os) ||
            !match_fast_w8_lin(&items[idx + 9U], dim, qm, oi8, os, &ld.ow, &ld.o_scale, &ld.o_bias,
                               &oy, nullptr, &ows) ||
            ows != qm || !match_fast_add(&items[idx + 10U], x_cur, oy, dim)) {
            ok = false;
            break;
        }

        uint32_t m_off = idx + 11U;
        if (m_off + 9U <= count && items[m_off].op && items[m_off].op->kind == VELRI_OP_SLICE_READ) {
            uint64_t sx = 0ULL, s_out = 0ULL;
            if (!velri_vk_binding_bda(&items[m_off].inputs[0], &sx) ||
                !velri_vk_binding_bda(&items[m_off].outputs[0], &s_out) || sx != x_cur) {
                ok = false;
                break;
            }
            x_cur = s_out;
            elided_slice = true;
            m_off++;
        }
        if (m_off + 9U > count) {
            ok = false;
            break;
        }

        vk_rms_info r1;
        uint64_t xi8_1 = 0ULL, xs_1 = 0ULL;
        if (!match_fast_rms(&items[m_off + 0U], x_cur, dim, &r1) ||
            !match_fast_quant(&items[m_off + 1U], r1.y, dim, &xi8_1, &xs_1)) {
            ok = false;
            break;
        }
        ld.post_norm_w = r1.w;
        ld.post_eps = r1.eps;
        if (r1.has_weight) ld.layer_flags |= 8U;
        if (r1.unit_offset) ld.layer_flags |= 2U;

        uint64_t gy = 0ULL, uy = 0ULL;
        uint32_t gm = 0U, um = 0U, gws = 0U, uws = 0U;
        if (!match_fast_w8_lin(&items[m_off + 2U], md.ff, dim, xi8_1, xs_1, &ld.gate_w,
                               &ld.gate_scale, &ld.gate_bias, &gy, &gm, &gws) ||
            !match_fast_w8_lin(&items[m_off + 3U], md.ff, dim, xi8_1, xs_1, &ld.up_w, &ld.up_scale,
                               &ld.up_bias, &uy, &um, &uws) ||
            gm != um || (gm & 15U) != 0U || gws != dim || uws != dim) {
            ok = false;
            break;
        }
        if (n_layers == 0U) md.ff = gm;

        const velri_resolved_op *act = items[m_off + 4U].op;
        if (!act || act->kind != VELRI_OP_ACTIVATION ||
            (act->raw.attr.activation.kind != VELRI_ACT_SILU &&
             act->raw.attr.activation.kind != VELRI_ACT_GELU_TANH)) {
            ok = false;
            break;
        }
        uint64_t up_eff_bda = uy;
        uint32_t mul_idx = m_off + 5U;
        if (act->raw.attr.activation.clamp_limit > 0.0f) {
            if (m_off + 10U > count) {
                ok = false;
                break;
            }
            const velri_resolved_op *uclamp = items[m_off + 5U].op;
            uint32_t uc_n = 0U;
            uint64_t ucx = 0ULL, ucy = 0ULL;
            if (!uclamp || uclamp->kind != VELRI_OP_ACTIVATION ||
                uclamp->raw.attr.activation.kind != VELRI_ACT_IDENTITY ||
                uclamp->raw.attr.activation.clamp_limit != act->raw.attr.activation.clamp_limit ||
                velri_op_effective_elemwise_count(uclamp, &uclamp->inputs[0],
                                                  items[m_off + 5U].params, &uc_n) != VELRI_OK ||
                uc_n != gm || !velri_vk_binding_bda(&items[m_off + 5U].inputs[0], &ucx) ||
                !velri_vk_binding_bda(&items[m_off + 5U].outputs[0], &ucy) || ucx != uy) {
                ok = false;
                break;
            }
            up_eff_bda = ucy;
            mul_idx = m_off + 6U;
        } else if (act->raw.attr.activation.clamp_limit != 0.0f) {
            ok = false;
            break;
        }
        const velri_resolved_op *mul = items[mul_idx].op;
        if (!mul || mul->kind != VELRI_OP_VEC_MUL) {
            ok = false;
            break;
        }
        uint32_t act_n = 0U, mul_n = 0U;
        uint64_t ax = 0ULL, ay = 0ULL, ma = 0ULL, mb = 0ULL, my = 0ULL;
        if (velri_op_effective_elemwise_count(act, &act->inputs[0], items[m_off + 4U].params,
                                              &act_n) != VELRI_OK ||
            velri_op_effective_elemwise_count(mul, &mul->inputs[0], items[mul_idx].params,
                                              &mul_n) != VELRI_OK ||
            act_n != gm || mul_n != gm ||
            !velri_vk_binding_bda(&items[m_off + 4U].inputs[0], &ax) ||
            !velri_vk_binding_bda(&items[m_off + 4U].outputs[0], &ay) ||
            !velri_vk_binding_bda(&items[mul_idx].inputs[0], &ma) ||
            !velri_vk_binding_bda(&items[mul_idx].inputs[1], &mb) ||
            !velri_vk_binding_bda(&items[mul_idx].outputs[0], &my) ||
            ax != gy || !((ma == ay && mb == up_eff_bda) || (mb == ay && ma == up_eff_bda)) ||
            (my & 15ULL) != 0ULL) {
            ok = false;
            break;
        }
        ld.mlp_buf = my;
        if (act->raw.attr.activation.kind == VELRI_ACT_GELU_TANH) ld.layer_flags |= 16U;
        ld.clamp_limit = act->raw.attr.activation.clamp_limit;

        uint64_t di8 = 0ULL, ds = 0ULL, dy = 0ULL;
        uint32_t dws = 0U;
        if (!match_fast_quant(&items[mul_idx + 1U], my, gm, &di8, &ds) ||
            !match_fast_w8_lin(&items[mul_idx + 2U], dim, gm, di8, ds, &ld.down_w, &ld.down_scale,
                               &ld.down_bias, &dy, nullptr, &dws) ||
            dws != gm || !match_fast_add(&items[mul_idx + 3U], x_cur, dy, dim)) {
            ok = false;
            break;
        }

        ld_arr[n_layers++] = ld;
        idx = mul_idx + 4U;
    }

    if (!ok || n_layers == 0U || !kv_dtype_set) {
        free(ld_arr);
        return false;
    }

    /* 3. Optional Final Suffix: [SLICE_READ] + RMSNORM + QUANTIZE_ROW + LINEAR (lm_head). */
    if (idx < count) {
        uint64_t h_bda = x_cur;
        if (items[idx].op && items[idx].op->kind == VELRI_OP_SLICE_READ) {
            uint64_t sx = 0ULL, sy = 0ULL;
            if (!velri_vk_binding_bda(&items[idx].inputs[0], &sx) ||
                !velri_vk_binding_bda(&items[idx].outputs[0], &sy) || sx != x_cur) {
                free(ld_arr);
                return false;
            }
            h_bda = sy;
            elided_slice = true;
            idx++;
        }
        if (idx + 3U != count) {
            free(ld_arr);
            return false;
        }
        vk_rms_info rf;
        uint64_t fqi8 = 0ULL, fqs = 0ULL;
        uint32_t lm_m = 0U, lm_ws = 0U;
        if (!match_fast_rms(&items[idx + 0U], h_bda, md.dim, &rf) ||
            !match_fast_quant(&items[idx + 1U], rf.y, md.dim, &fqi8, &fqs) ||
            !match_fast_w8_lin(&items[idx + 2U], 0U, md.dim, fqi8, fqs, &md.lm_head_w,
                               &md.lm_head_scale, &md.lm_head_bias, &md.logits, &lm_m, &lm_ws)) {
            free(ld_arr);
            return false;
        }
        md.final_norm_w = rf.w;
        md.final_eps = rf.eps;
        if (md.vocab_size == 0U) md.vocab_size = lm_m;
        if (md.vocab_size != lm_m) {
            free(ld_arr);
            return false;
        }
        md.lm_head_stride16 = lm_ws / 16U;
        md.model_flags = 1U | (rf.has_weight ? 2U : 0U) | (rf.unit_offset ? 4U : 0U);
        idx += 3U;
    }

    if (idx != count || (elided_slice && (md.model_flags & 1U) == 0U)) {
        free(ld_arr);
        return false;
    }

    /* Detect residual-stream aliasing when intermediate SLICE_READ was elided. */
    bool x_aliases = false;
    const uint64_t x_bytes = (uint64_t)md.dim * sizeof(float);
    const uint64_t q_bytes = (uint64_t)md.q_dim * sizeof(float);
    const uint64_t ff_bytes = (uint64_t)md.ff * sizeof(float);
    for (uint32_t L = 0U; L < n_layers; ++L) {
        if (fast_w8_bda_overlap(md.x, x_bytes, ld_arr[L].q_buf, q_bytes) ||
            fast_w8_bda_overlap(md.x, x_bytes, ld_arr[L].attn_out, q_bytes) ||
            fast_w8_bda_overlap(md.x, x_bytes, ld_arr[L].mlp_buf, ff_bytes)) {
            x_aliases = true;
            break;
        }
    }
    if (x_aliases && (md.model_flags & 1U) == 0U) {
        free(ld_arr);
        return false;
    }

    out->md = md;
    out->layers = ld_arr;
    out->n_layers = n_layers;
    out->kv_is_f16 = kv_is_f16;
    out->use_private_x = elided_slice || x_aliases;
    return true;
}
