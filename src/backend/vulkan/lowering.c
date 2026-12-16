#include "velri_vk_abi.h"

#include <stdlib.h>
#include <string.h>

/*
 * Typed Vulkan Region-to-Region Fusion & Pre-Meta Capture Lowering
 * (ZERO pc[128] mutation, ZERO 32-bit pointer packing, ZERO raw-op structural re-matching).
 * Matches directly on typed `velri_submit_item` region/op sequences and writes full 64-bit
 * BDA slabs into the batch's persistent host-BDA `vk_arg_writer`.
 */

typedef struct { uint64_t address; size_t bytes; } vk_device_span;

typedef struct {
    uint64_t x, w, y;
    uint32_t dim;
    float eps;
    bool has_weight, unit_offset;
    vk_device_span sp_x, sp_w, sp_y;
} vk_rms_info;

typedef struct { uint64_t x, x_i8, scale_out; uint32_t k; } vk_quant_info;

typedef struct {
    uint64_t x, w, bias, x_scale, w_scale, y;
    uint32_t m, k, x_stride, w_stride, y_stride, w_fmt, flags;
    bool has_bias, is_w8;
    vk_device_span sp_x, sp_w, sp_bias, sp_xs, sp_ws, sp_y;
} vk_decode_lin_info;

typedef struct {
    uint64_t gate, up, y;
    uint32_t count;
    velri_act_kind act_kind;
    float clamp_limit;
    vk_device_span sp_y;
} gated_act_info;

typedef struct { uint64_t b, y; uint32_t count; vk_device_span sp_y; } vk_axpby_info;
typedef struct { vk_rms_info norm; uint64_t delta, x_i8, scale_out; } vk_add_rms_region_info;

typedef struct {
    uint64_t q_in, k_in, cos_tbl, sin_tbl, q_out, k_out;
    uint32_t nt, pos, nh, nkvh, hd, q_stride, k_stride;
    bool freq_mode;
    vk_device_span sp_cos, sp_sin, sp_qout, sp_kout;
} vk_rope_qk_info;

typedef struct {
    uint64_t q, k, v, y, kc, vc;
    velri_sdpa_step_args aa;
    uint32_t nh, nkvh, v_stride, khs, krs, vhs, vrs, causal_flags;
    bool f16, ring_kv;
    vk_device_span sp_v, sp_y, sp_kc, sp_vc;
} vk_sdpa_info;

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

static inline vk_device_span input_span(const velri_submit_item *it, uint32_t i) {
    return bound_span(&it->inputs[i], velri_submit_item_input_view(it, i));
}

static inline vk_device_span output_span(const velri_submit_item *it, uint32_t i) {
    return bound_span(&it->outputs[i], velri_submit_item_output_view(it, i));
}

static inline bool overlap(vk_device_span a, vk_device_span b) {
    return !a.bytes || !b.bytes ||
           (a.address <= b.address ? b.address - a.address < a.bytes
                                   : a.address - b.address < b.bytes);
}

/* Every fused write is observable. Reject writes overlapping common inputs or other writes. */
static bool independent(const vk_device_span *reads, size_t nr, const vk_device_span *writes,
                        size_t nw) {
    for (size_t i = 0U; i < nw; ++i) {
        for (size_t j = 0U; j < nr; ++j) if (overlap(writes[i], reads[j])) return false;
        for (size_t j = 0U; j < i; ++j) if (overlap(writes[i], writes[j])) return false;
    }
    return true;
}

static inline bool item_is_custom_op(const velri_submit_item *it) {
    return !it->region && it->op && it->op->kind == VELRI_OP_CUSTOM;
}

static inline bool item_output_is_rmw(const velri_submit_item *it, uint32_t o) {
    if (it->region) {
        if (it->region->kind == VELRI_REGION_STREAM_COMBINE && o == 0U) {
            return velri_tensor_view_overlaps(&it->region->inputs[0], &it->region->outputs[0]);
        }
        return velri_region_output_is_rmw(it->region->kind, o);
    }
    return velri_op_output_is_rmw(it->op->kind, o);
}

static inline bool item_output_is_partial_inner(const velri_submit_item *it) {
    if (it->region || !it->op) return false;
    const velri_resolved_op *op = it->op;
    if (op->kind == VELRI_OP_MASK) return true;
    if (op->kind == VELRI_OP_SOFTMAX && op->inputs[0].rank == 3U && op->raw.attr.softmax.dynamic_kv) {
        return true;
    }
    if (op->kind == VELRI_OP_BATCHED_MATMUL &&
        op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT &&
        op->raw.attr.batched_matmul.dynamic_kv) {
        return true;
    }
    return false;
}

static bool item_resolve_seq_shrink(const velri_submit_item *it, const velri_tensor_view *v,
                                    uint32_t *out_active_rows) {
    if (!it || !v || v->rank == 0U || v->rank > VELRI_MAX_RANK) {
        return false;
    }
    const bool is_dyn = it->region ? velri_region_is_dynamic_seq(it->region)
                                   : velri_op_is_dynamic_seq(it->op);
    if (!is_dyn) return false;
    uint32_t active_rows = 0U;
    const velri_status st = it->region ? velri_region_active_rows(it->region, it->params, &active_rows)
                                       : velri_op_active_rows(it->op, it->params, &active_rows);
    if (st != VELRI_OK || active_rows == 0U || (size_t)active_rows >= v->dims[0]) {
        return false;
    }
    *out_active_rows = active_rows;
    return true;
}

static bool view_active_extent_bytes(const velri_tensor_view *v, uint32_t active_rows,
                                     size_t *out_bytes) {
    if (!v || v->rank == 0U || v->rank > VELRI_MAX_RANK || active_rows == 0U) return false;
    const size_t eb = velri_dtype_bytes(v->dtype);
    if (eb == 0U) return false;
    size_t max_elem = 0U;
    for (uint32_t d = 0U; d < v->rank; ++d) {
        const size_t dim = (d == 0U) ? (size_t)active_rows : v->dims[d];
        if (dim == 0U) return false;
        size_t term = 0U;
        if (velri_mul_overflow_size(dim - 1U, v->strides[d], &term) ||
            velri_add_overflow_size(max_elem, term, &max_elem)) {
            return false;
        }
    }
    size_t span_elems = 0U, span_bytes = 0U;
    if (velri_add_overflow_size(max_elem, 1U, &span_elems) ||
        velri_mul_overflow_size(span_elems, eb, &span_bytes)) {
        return false;
    }
    *out_bytes = span_bytes;
    return true;
}

/* Conservative UPPER bound of bytes read by input `k`. */
static vk_device_span active_item_input_span(const velri_submit_item *it, uint32_t k) {
    const vk_device_span full = input_span(it, k);
    if (full.bytes == 0U || item_is_custom_op(it)) return full;
    const bool in_dyn = it->region ? velri_region_input_is_seq_dynamic(it->region, k)
                                   : velri_op_input_is_seq_dynamic(it->op, k);
    if (!in_dyn) return full;
    const velri_tensor_view *v = velri_submit_item_input_view(it, k);
    uint32_t active_rows = 0U;
    size_t active_bytes = 0U;
    if (!item_resolve_seq_shrink(it, v, &active_rows) ||
        !view_active_extent_bytes(v, active_rows, &active_bytes) ||
        active_bytes == 0U || active_bytes > full.bytes) {
        return full;
    }
    return (vk_device_span){full.address, active_bytes};
}

/* If `for_kill == false`: conservative UPPER bound of bytes written by output `o`.
 * If `for_kill == true`:  conservative LOWER bound of contiguous bytes guaranteed 100% overwritten
 *                         by a non-RMW output `o` ({0, 0} if not provably contiguous/full). */
static vk_device_span active_item_output_span(const velri_submit_item *it, uint32_t o,
                                              bool for_kill) {
    const vk_device_span full = output_span(it, o);
    if (full.bytes == 0U) return full;
    const bool rmw = item_output_is_rmw(it, o);
    const bool is_custom = item_is_custom_op(it);
    if (for_kill && (rmw || item_output_is_partial_inner(it))) {
        return (vk_device_span){0};
    }
    /* Custom ops do not declare RMW; treat their output as a kill only if disjoint from all inputs. */
    if (for_kill && is_custom) {
        for (uint32_t k = 0U; k < it->num_inputs; ++k) {
            if (!velri_submit_item_input_present(it, k)) continue;
            const vk_device_span isp = input_span(it, k);
            if (isp.bytes == 0U || overlap(full, isp)) return (vk_device_span){0};
        }
    }
    const velri_tensor_view *v = velri_submit_item_output_view(it, o);
    if (!v || v->rank == 0U || v->rank > VELRI_MAX_RANK) {
        return for_kill ? (vk_device_span){0} : full;
    }
    const bool out_seq_dyn = !rmw && (it->region || (it->op && it->op->kind != VELRI_OP_SLICE_READ));
    uint32_t active_rows = 0U;
    const bool seq_shrunk = out_seq_dyn && item_resolve_seq_shrink(it, v, &active_rows);

    if (!for_kill) {
        if (!seq_shrunk) return full;
        size_t active_bytes = 0U;
        if (!view_active_extent_bytes(v, active_rows, &active_bytes) ||
            active_bytes == 0U || active_bytes > full.bytes) {
            return full;
        }
        return (vk_device_span){full.address, active_bytes};
    }

    /* for_kill == true: require contiguous byte coverage over rows [0 .. eff_rows - 1]. */
    const size_t eb = velri_dtype_bytes(v->dtype);
    if (eb == 0U) return (vk_device_span){0};
    const size_t eff_rows = seq_shrunk ? (size_t)active_rows : v->dims[0];
    size_t elems = 1U;
    for (uint32_t i = v->rank; i > 0U; --i) {
        const uint32_t d = i - 1U;
        const size_t dim = (d == 0U) ? eff_rows : v->dims[d];
        if (dim == 0U || (dim > 1U && v->strides[d] != elems) ||
            velri_mul_overflow_size(elems, dim, &elems)) {
            return (vk_device_span){0};
        }
    }
    size_t kill_bytes = 0U;
    if (velri_mul_overflow_size(elems, eb, &kill_bytes) || kill_bytes == 0U ||
        kill_bytes > full.bytes) {
        return (vk_device_span){0};
    }
    return (vk_device_span){full.address, kill_bytes};
}

static void subtract_kill_span(vk_device_span *live, uint32_t *io_nlive, uint32_t cap,
                               vk_device_span kill) {
    if (kill.bytes == 0U || *io_nlive == 0U || kill.address > UINT64_MAX - kill.bytes) return;
    const uint64_t ka = kill.address;
    const uint64_t ke = kill.address + kill.bytes;
    uint32_t n = *io_nlive;
    for (uint32_t m = 0U; m < n;) {
        if (live[m].address > UINT64_MAX - live[m].bytes) {
            ++m;
            continue;
        }
        const uint64_t la = live[m].address;
        const uint64_t le = la + live[m].bytes;
        if (ke <= la || ka >= le) {
            ++m;
            continue;
        }
        if (ka <= la && ke >= le) {
            live[m] = live[--n];
            continue;
        }
        if (ka <= la) {
            live[m] = (vk_device_span){ke, (size_t)(le - ke)};
            ++m;
            continue;
        }
        if (ke >= le) {
            live[m] = (vk_device_span){la, (size_t)(ka - la)};
            ++m;
            continue;
        }
        if (n < cap) {
            live[m] = (vk_device_span){la, (size_t)(ka - la)};
            live[n++] = (vk_device_span){ke, (size_t)(le - ke)};
        }
        ++m;
    }
    *io_nlive = n;
}

/* Soundness guard for elided intermediates: true iff `producer_item->outputs[out_idx]` is never
 * read in `items[scan_start..count-1]` before being completely overwritten by non-RMW outputs,
 * or proven batch-local dead scratch by the planner (`dead_outputs_mask`). */
static bool output_is_dead_from(const velri_submit_item *producer_item, uint32_t out_idx,
                                const velri_submit_item *items, uint32_t count,
                                uint32_t scan_start) {
    if (!producer_item || out_idx >= producer_item->num_outputs || out_idx >= 32U) return false;
    vk_device_span live[16];
    uint32_t nlive = 1U;
    live[0] = active_item_output_span(producer_item, out_idx, false);
    if (live[0].bytes == 0U) return false;

    for (uint32_t j = scan_start; j < count; ++j) {
        const velri_submit_item *it = &items[j];
        if (!velri_submit_item_header_valid(it)) return false;
        for (uint32_t k = 0U; k < it->num_inputs; ++k) {
            if (!velri_submit_item_input_present(it, k)) continue;
            const vk_device_span isp = active_item_input_span(it, k);
            if (isp.bytes == 0U) return false;
            for (uint32_t m = 0U; m < nlive; ++m) {
                if (overlap(live[m], isp)) return false;
            }
        }
        for (uint32_t o = 0U; o < it->num_outputs; ++o) {
            if (!item_output_is_rmw(it, o)) continue;
            const vk_device_span osp = output_span(it, o);
            if (osp.bytes == 0U) return false;
            for (uint32_t m = 0U; m < nlive; ++m) {
                if (overlap(live[m], osp)) return false;
            }
        }
        for (uint32_t o = 0U; o < it->num_outputs; ++o) {
            if (item_output_is_rmw(it, o)) continue;
            const vk_device_span ksp = active_item_output_span(it, o, true);
            if (ksp.bytes > 0U) {
                subtract_kill_span(live, &nlive, 16U, ksp);
            }
        }
        if (nlive == 0U) return true;
    }
    return (producer_item->dead_outputs_mask & (1U << out_idx)) != 0U;
}

static inline bool item_is_op(const velri_submit_item *it, velri_op_kind k) {
    return it && !it->region && it->op && it->op->kind == k;
}
static inline bool item_is_region(const velri_submit_item *it, velri_region_kind k) {
    return it && it->region && it->region->kind == k;
}
static inline bool item_in_bda(const velri_submit_item *it, uint32_t i, uint64_t *out) {
    return it && i < it->num_inputs && velri_submit_item_input_present(it, i) && it->inputs &&
           velri_vk_binding_bda(&it->inputs[i], out);
}
static inline bool item_out_bda(const velri_submit_item *it, uint32_t i, uint64_t *out) {
    return it && i < it->num_outputs && it->outputs && velri_vk_binding_bda(&it->outputs[i], out);
}

static inline bool rope_bounds_ok(const velri_tensor_view *cos_v, const velri_tensor_view *sin_v,
                                  uint32_t half_dim, uint32_t pos, uint32_t nt, bool freq_mode) {
    size_t ct_n = 0U, st_n = 0U;
    if (velri_tensor_view_num_elements(cos_v, &ct_n) != VELRI_OK ||
        velri_tensor_view_num_elements(sin_v, &st_n) != VELRI_OK) {
        return false;
    }
    if (freq_mode) {
        return ct_n >= (size_t)half_dim * 2U && st_n >= 2U;
    }
    size_t end_pos = 0U, need = 0U;
    return !velri_add_overflow_size((size_t)pos, (size_t)nt, &end_pos) &&
           !velri_mul_overflow_size(end_pos, (size_t)half_dim, &need) &&
           ct_n >= need && st_n >= need;
}

static inline bool dense_linear_w_fmt(const velri_linear_desc *desc, uint32_t *out_w_fmt,
                                      uint32_t *out_elem_bytes) {
    switch (velri_linear_classify(desc)) {
    case VELRI_LIN_F32:        *out_w_fmt = 0U; if (out_elem_bytes) *out_elem_bytes = 4U; return true;
    case VELRI_LIN_F32X_F16W:  *out_w_fmt = 1U; if (out_elem_bytes) *out_elem_bytes = 2U; return true;
    case VELRI_LIN_F32X_BF16W: *out_w_fmt = 2U; if (out_elem_bytes) *out_elem_bytes = 2U; return true;
    default:                   return false;
    }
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

/* ---- Local Typed Item & Region Extractors ---- */

/* align_req: 0 = unaligned (PIPE_RMSNORM_F32), 4 = ROW4 (dense fused), 16 = DIM16 (W8 premeta). */
static bool fill_rms_info(const velri_submit_item *it, uint32_t x_in, uint32_t w_in, uint32_t y_out,
                          float eps, bool unit_offset, uint32_t align_req, vk_rms_info *out) {
    const velri_tensor_view *xv = velri_submit_item_input_view(it, x_in);
    const velri_tensor_view *yv = velri_submit_item_output_view(it, y_out);
    const bool has_w = (w_in < it->num_inputs && velri_submit_item_input_present(it, w_in));
    uint64_t xb = 0ULL, wb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, x_in, &xb) || !item_out_bda(it, y_out, &yb) ||
        (has_w && !item_in_bda(it, w_in, &wb))) {
        return false;
    }
    const uint32_t dim = (uint32_t)xv->dims[1];
    if (dim == 0U) return false;
    if (align_req == 4U && ((((dim | xv->strides[0] | yv->strides[0]) & 3U) != 0U) ||
                            ((xb | yb) & 15ULL) != 0ULL || (has_w && (wb & 15ULL) != 0ULL))) {
        return false;
    }
    if (align_req == 16U &&
        ((dim & 15U) != 0U || (xb & 15ULL) != 0ULL || (has_w && (wb & 15ULL) != 0ULL))) {
        return false;
    }
    *out = (vk_rms_info){
        .x = xb, .w = wb, .y = yb, .dim = dim, .eps = eps, .has_weight = has_w,
        .unit_offset = unit_offset, .sp_x = input_span(it, x_in),
        .sp_w = has_w ? input_span(it, w_in) : (vk_device_span){0}, .sp_y = output_span(it, y_out),
    };
    return true;
}

static bool parse_rms_f32(const velri_submit_item *it, vk_rms_info *out) {
    if (!item_is_op(it, VELRI_OP_RMSNORM)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t rows = 0U;
    if (op->inputs[0].rank != 2U || op->raw.attr.rmsnorm.num_groups > 1U ||
        op->inputs[0].dtype != VELRI_DTYPE_F32 ||
        op->outputs[0].dtype != VELRI_DTYPE_F32 ||
        (op->num_inputs > 1U && op->input_present[1] && op->inputs[1].dtype != VELRI_DTYPE_F32) ||
        velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) {
        return false;
    }
    return fill_rms_info(it, 0U, 1U, 0U, op->raw.attr.rmsnorm.eps, op->raw.attr.rmsnorm.unit_offset,
                         4U, out);
}

static bool parse_quant_row(const velri_submit_item *it, vk_quant_info *out) {
    uint32_t rows = 0U;
    uint64_t xb = 0ULL, qb = 0ULL, sb = 0ULL;
    if (!item_is_op(it, VELRI_OP_QUANTIZE_ROW) ||
        velri_op_active_rows(it->op, it->params, &rows) != VELRI_OK || rows != 1U ||
        !item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &qb) || !item_out_bda(it, 1U, &sb)) {
        return false;
    }
    *out = (vk_quant_info){.x = xb, .x_i8 = qb, .scale_out = sb, .k = (uint32_t)it->op->inputs[0].dims[1]};
    return true;
}

/* Unified T=1 LINEAR extractor (`want_w8`: W8A8 vs dense F32/F16W/BF16W). */
static bool parse_decode_linear(const velri_submit_item *it, bool want_w8, bool require_vec_align,
                                vk_decode_lin_info *out) {
    if (!item_is_op(it, VELRI_OP_LINEAR)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t w_fmt = 0U, rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    if (want_w8) {
        if (velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) return false;
    } else if (!dense_linear_w_fmt(&op->raw.attr.linear.desc, &w_fmt, nullptr) ||
               (op->num_inputs > 3U && op->input_present[3]) ||
               (op->num_inputs > 4U && op->input_present[4])) {
        return false;
    }
    const bool has_bias = (op->num_inputs > 2U && op->input_present[2]);
    uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, xsb = 0ULL, wsb = 0ULL, yb = 0ULL;
    const uint32_t m = (uint32_t)op->inputs[1].dims[0], k = (uint32_t)op->inputs[0].dims[1];
    const uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    if (m == 0U || k == 0U || !item_in_bda(it, 0U, &xb) || !item_in_bda(it, 1U, &wb) ||
        !item_out_bda(it, 0U, &yb) || (has_bias && !item_in_bda(it, 2U, &bb)) ||
        (want_w8 && (!item_in_bda(it, 3U, &xsb) || !item_in_bda(it, 4U, &wsb))) ||
        (!want_w8 && require_vec_align &&
         (((k | ws) & ((w_fmt == 0U) ? 3U : 7U)) != 0U || ((xb | wb) & 15ULL) != 0ULL))) {
        return false;
    }
    *out = (vk_decode_lin_info){
        .x = xb, .w = wb, .bias = bb, .x_scale = xsb, .w_scale = wsb, .y = yb, .m = m, .k = k,
        .x_stride = (uint32_t)op->inputs[0].strides[0], .w_stride = ws,
        .y_stride = (uint32_t)op->outputs[0].strides[0], .w_fmt = w_fmt,
        .flags = velri_op_linear_epilogue_flags(op), .has_bias = has_bias, .is_w8 = want_w8,
        .sp_x = input_span(it, 0U), .sp_w = input_span(it, 1U),
        .sp_bias = has_bias ? input_span(it, 2U) : (vk_device_span){0},
        .sp_xs = want_w8 ? input_span(it, 3U) : (vk_device_span){0},
        .sp_ws = want_w8 ? input_span(it, 4U) : (vk_device_span){0},
        .sp_y = output_span(it, 0U),
    };
    return true;
}

static bool parse_axpby_add_inplace(const velri_submit_item *it, vk_axpby_info *out) {
    if (!item_is_op(it, VELRI_OP_VEC_AXPBY)) return false;
    const velri_resolved_op *op = it->op;
    uint32_t count = 0U;
    uint64_t ab = 0ULL, bb = 0ULL, yb = 0ULL;
    if (op->raw.attr.axpby.alpha != 1.0f || op->raw.attr.axpby.beta != 1.0f ||
        op->num_inputs < 2U || !op->input_present[1] ||
        velri_op_effective_elemwise_count(op, &op->inputs[0], it->params, &count) != VELRI_OK ||
        count == 0U || !item_in_bda(it, 0U, &ab) || !item_in_bda(it, 1U, &bb) ||
        !item_out_bda(it, 0U, &yb) || (ab != yb && bb != yb)) {
        return false;
    }
    *out = (vk_axpby_info){.b = (ab == yb) ? bb : ab, .y = yb, .count = count, .sp_y = output_span(it, 0U)};
    return true;
}

static bool parse_add_rmsnorm_region(const velri_submit_item *it, bool expect_quant,
                                     uint32_t align_req, vk_add_rms_region_info *out) {
    if (!item_is_region(it, VELRI_REGION_ADD_RMSNORM)) return false;
    const velri_resolved_region *reg = it->region;
    uint32_t rows = 0U;
    uint64_t r_out = 0ULL, db = 0ULL, qb = 0ULL, sb = 0ULL;
    if (reg->raw.attr.add_rmsnorm.quantize_out != expect_quant ||
        velri_region_active_rows(reg, it->params, &rows) != VELRI_OK || rows != 1U ||
        !fill_rms_info(it, 0U, 2U, 1U, reg->raw.attr.add_rmsnorm.eps,
                       reg->raw.attr.add_rmsnorm.unit_offset, align_req, &out->norm) ||
        !item_out_bda(it, 0U, &r_out) || r_out != out->norm.x || !item_in_bda(it, 1U, &db) ||
        (expect_quant && (!item_out_bda(it, 2U, &qb) || !item_out_bda(it, 3U, &sb)))) {
        return false;
    }
    out->delta = db; out->x_i8 = qb; out->scale_out = sb;
    return true;
}

static bool parse_norm_quant_region(const velri_submit_item *it, vk_rms_info *out_norm,
                                    uint64_t *out_xi8, uint64_t *out_xs) {
    if (!item_is_region(it, VELRI_REGION_NORM_QUANT)) return false;
    const velri_resolved_region *reg = it->region;
    uint32_t rows = 0U;
    return !reg->raw.attr.norm_quant.is_layernorm &&
           velri_region_active_rows(reg, it->params, &rows) == VELRI_OK && rows == 1U &&
           fill_rms_info(it, 0U, 1U, 0U, reg->raw.attr.norm_quant.eps,
                         reg->raw.attr.norm_quant.unit_offset, 16U, out_norm) &&
           item_out_bda(it, 1U, out_xi8) && item_out_bda(it, 2U, out_xs);
}

static bool parse_gated_act_region(const velri_submit_item *it, bool expect_quant,
                                   gated_act_info *out, uint64_t *out_xi8, uint64_t *out_xs) {
    if (!item_is_region(it, VELRI_REGION_GATED_ACT)) return false;
    const velri_resolved_region *reg = it->region;
    const velri_act_kind kind = reg->raw.attr.gated_act.act_kind;
    uint32_t count = 0U;
    uint64_t gb = 0ULL, ub = 0ULL, yb = 0ULL, qb = 0ULL, sb = 0ULL;
    if ((kind != VELRI_ACT_SILU && kind != VELRI_ACT_GELU_TANH) ||
        reg->raw.attr.gated_act.quantize_out != expect_quant ||
        velri_region_effective_elemwise_count(reg, &reg->inputs[0], it->params, &count) !=
            VELRI_OK ||
        count == 0U || !item_in_bda(it, 0U, &gb) || !item_in_bda(it, 1U, &ub) ||
        !item_out_bda(it, 0U, &yb) ||
        (expect_quant && (!item_out_bda(it, 1U, &qb) || !item_out_bda(it, 2U, &sb)))) {
        return false;
    }
    *out = (gated_act_info){
        .gate = gb, .up = ub, .y = yb, .count = count, .act_kind = kind,
        .clamp_limit = reg->raw.attr.gated_act.clamp_limit, .sp_y = output_span(it, 0U),
    };
    if (out_xi8) *out_xi8 = qb;
    if (out_xs) *out_xs = sb;
    return true;
}

static bool parse_rope_qk_half(const velri_submit_item *it, uint32_t min_rows, uint32_t max_rows,
                               bool check_bounds, vk_rope_qk_info *out) {
    if (!item_is_region(it, VELRI_REGION_ROPE_QK)) return false;
    const velri_resolved_region *rr = it->region;
    uint32_t nt = 0U, pos = 0U;
    if (rr->raw.attr.rope_qk.mode != VELRI_ROPE_HALF || rr->inputs[0].dtype != VELRI_DTYPE_F32 ||
        rr->inputs[1].dtype != VELRI_DTYPE_F32 || rr->outputs[0].dtype != VELRI_DTYPE_F32 ||
        rr->outputs[1].dtype != VELRI_DTYPE_F32 ||
        velri_region_active_rows(rr, it->params, &nt) != VELRI_OK || nt < min_rows ||
        nt > max_rows ||
        velri_op_resolve_pos_offset(rr->raw.attr.rope_qk.pos_offset, it->params, &pos) !=
            VELRI_OK) {
        return false;
    }
    const uint32_t nh = (uint32_t)rr->inputs[0].dims[1], nkvh = (uint32_t)rr->inputs[1].dims[1];
    const uint32_t hd = (uint32_t)rr->inputs[0].dims[2];
    uint64_t qi = 0ULL, ki = 0ULL, cb = 0ULL, sb = 0ULL, qo = 0ULL, ko = 0ULL;
    if (nh == 0U || nkvh == 0U || hd == 0U || (hd & 1U) != 0U || rr->inputs[1].dims[2] != hd ||
        rr->raw.attr.rope_qk.rotary_dim != hd || rr->inputs[0].strides[1] != hd ||
        rr->outputs[0].strides[1] != hd || rr->inputs[1].strides[1] != hd ||
        rr->outputs[1].strides[1] != hd ||
        (check_bounds && !rope_bounds_ok(&rr->inputs[2], &rr->inputs[3], hd >> 1U, pos, nt,
                                         rr->raw.attr.rope_qk.freq_mode)) ||
        !item_in_bda(it, 0U, &qi) || !item_in_bda(it, 1U, &ki) || !item_in_bda(it, 2U, &cb) ||
        !item_in_bda(it, 3U, &sb) || !item_out_bda(it, 0U, &qo) || !item_out_bda(it, 1U, &ko)) {
        return false;
    }
    *out = (vk_rope_qk_info){
        .q_in = qi, .k_in = ki, .cos_tbl = cb, .sin_tbl = sb, .q_out = qo, .k_out = ko,
        .nt = nt, .pos = pos, .nh = nh, .nkvh = nkvh, .hd = hd,
        .q_stride = (uint32_t)rr->inputs[0].strides[0],
        .k_stride = (uint32_t)rr->inputs[1].strides[0],
        .freq_mode = rr->raw.attr.rope_qk.freq_mode,
        .sp_cos = input_span(it, 2U), .sp_sin = input_span(it, 3U),
        .sp_qout = output_span(it, 0U), .sp_kout = output_span(it, 1U),
    };
    return true;
}

static bool parse_sdpa_target(const velri_submit_item *it, uint32_t exp_t, uint32_t exp_nh,
                              uint32_t exp_nkvh, uint32_t exp_hd, vk_sdpa_info *out) {
    if (!item_is_region(it, VELRI_REGION_SDPA)) return false;
    const velri_resolved_region *sr = it->region;
    if (sr->raw.attr.sdpa.sparse_block_size > 0U) return false;
    velri_sdpa_step_args aa;
    const bool f16 = (sr->outputs[1].dtype == VELRI_DTYPE_F16);
    uint64_t sq = 0ULL, sk = 0ULL, sv = 0ULL, sy = 0ULL, kc = 0ULL, vc = 0ULL;
    if (velri_region_resolve_sdpa_step(sr, it->params, &aa) != VELRI_OK || aa.active_t != exp_t ||
        (exp_nh != 0U && (sr->raw.attr.sdpa.n_heads != exp_nh ||
                          sr->raw.attr.sdpa.n_kv_heads != exp_nkvh ||
                          aa.d_k != exp_hd || aa.d_v != exp_hd)) ||
        (sr->outputs[1].dtype != VELRI_DTYPE_F32 && !f16) ||
        sr->outputs[2].dtype != sr->outputs[1].dtype ||
        !item_in_bda(it, 0U, &sq) || !item_in_bda(it, 1U, &sk) || !item_in_bda(it, 2U, &sv) ||
        !item_out_bda(it, 0U, &sy) || !item_out_bda(it, 1U, &kc) || !item_out_bda(it, 2U, &vc) ||
        kc == vc) {
        return false;
    }
    *out = (vk_sdpa_info){
        .q = sq, .k = sk, .v = sv, .y = sy, .kc = kc, .vc = vc, .aa = aa,
        .nh = sr->raw.attr.sdpa.n_heads, .nkvh = sr->raw.attr.sdpa.n_kv_heads,
        .v_stride = (uint32_t)sr->inputs[2].strides[0],
        .khs = (uint32_t)sr->outputs[1].strides[1], .krs = (uint32_t)sr->outputs[1].strides[0],
        .vhs = (uint32_t)sr->outputs[2].strides[1], .vrs = (uint32_t)sr->outputs[2].strides[0],
        .causal_flags = (sr->raw.attr.sdpa.causal ? 1U : 0U) | (sr->raw.attr.sdpa.ring_kv ? 2U : 0U),
        .f16 = f16, .ring_kv = sr->raw.attr.sdpa.ring_kv,
        .sp_v = input_span(it, 2U), .sp_y = output_span(it, 0U),
        .sp_kc = output_span(it, 1U), .sp_vc = output_span(it, 2U),
    };
    return true;
}

/* ---- Region-to-Region Fusion Lowerers ---- */

static bool finish_residual_gemv(const velri_backend_device *dev, VkPipeline pipe, uint64_t x,
                                 uint64_t w, uint64_t bias, uint64_t x_scale, uint64_t w_scale,
                                 uint64_t y, uint32_t m, uint32_t k, uint32_t x_stride,
                                 uint32_t w_stride, uint32_t y_stride, uint32_t flags,
                                 uint64_t residual, vk_encoded_dispatch *out) {
    const uint32_t gx = velri_vk_gemv_grid_x(dev, m);
    vk_linear_args args = {
        .x = x, .w = w, .bias = bias, .x_scale = x_scale, .w_scale = w_scale, .y = y,
        .rows = 1U, .m = m, .k = k, .x_stride = x_stride, .w_stride = w_stride,
        .y_stride = y_stride, .flags = flags, .split_k = 1U, .residual = residual, .grid_x = gx,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 2U, false);
}

/* Rule 1: REGION(ROPE_QK) + lookahead REGION(SDPA) -> PIPE_PREFILL_ROPE_KV_{F32,F16KV}. */
static bool try_fuse_prefill_rope_qk_sdpa(velri_backend_device *dev,
                                          const velri_submit_item *items, uint32_t count,
                                          uint64_t step_params_bda, vk_encoded_dispatch *out) {
    vk_rope_qk_info ri;
    vk_sdpa_info si;
    if (step_params_bda != 0ULL || count < 2U || !velri_submit_item_header_valid(&items[1]) ||
        !parse_rope_qk_half(&items[0], 2U, UINT32_MAX, true, &ri) || ri.freq_mode ||
        (ri.hd & 7U) != 0U ||
        ri.q_in != ri.q_out || ri.k_in != ri.k_out ||
        items[0].region->outputs[0].strides[0] != ri.q_stride ||
        items[0].region->outputs[1].strides[0] != ri.k_stride ||
        !parse_sdpa_target(&items[1], ri.nt, ri.nh, ri.nkvh, ri.hd, &si) ||
        si.q != ri.q_out || si.k != ri.k_out) {
        return false;
    }
    const uint32_t half_dim = ri.hd >> 1U;
    VkPipeline pipe =
        velri_vk_load_pipe(dev, si.f16 ? PIPE_PREFILL_ROPE_KV_F16KV : PIPE_PREFILL_ROPE_KV_F32);
    const vk_device_span reads[3] = {ri.sp_cos, ri.sp_sin, si.sp_v};
    const vk_device_span writes[4] = {ri.sp_qout, ri.sp_kout, si.sp_kc, si.sp_vc};
    const uint64_t total_units =
        (uint64_t)ri.nt * ((uint64_t)ri.nh + 2ULL * (uint64_t)ri.nkvh) * (uint64_t)(half_dim >> 2U);
    if (!pipe || total_units == 0ULL || total_units > (uint64_t)UINT32_MAX ||
        ((ri.q_stride | ri.k_stride | si.v_stride | si.khs | si.krs | si.vhs | si.vrs | half_dim) &
         3U) != 0U ||
        ((ri.q_out | ri.k_out | si.v | ri.cos_tbl | ri.sin_tbl) & 15ULL) != 0ULL ||
        ((si.kc | si.vc) & (si.f16 ? 7ULL : 3ULL)) != 0ULL ||
        !independent(reads, 3U, writes, 4U)) {
        return false;
    }
    const uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total_units, 256U));
    vk_prefill_rope_kv_args args = {
        .q = ri.q_out, .k = ri.k_out, .v = si.v, .cos_tbl = ri.cos_tbl, .sin_tbl = ri.sin_tbl,
        .k_cache = si.kc, .v_cache = si.vc, .rows = ri.nt, .n_q_heads = ri.nh,
        .n_kv_heads = ri.nkvh, .head_dim = ri.hd, .pos_offset = ri.pos, .kv_pos = si.aa.kv_pos,
        .max_ctx = si.aa.max_ctx, .q_stride = ri.q_stride, .k_stride = ri.k_stride,
        .v_stride = si.v_stride, .k_head_stride = si.khs, .k_row_stride = si.krs,
        .v_head_stride = si.vhs, .v_row_stride = si.vrs, .flags = si.ring_kv ? 1U : 0U,
        .grid_x = gx,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, 1U, true);
}

/* Shared dense multi-projection (QKV / Gate+Up) input & read-span extractor. */
static bool extract_dense_proj_inputs(const velri_submit_item *it, uint32_t np, uint32_t w_fmt,
                                      uint32_t exp_ws, const vk_rms_info *norm, uint64_t *out_x,
                                      uint64_t w[3], uint64_t b[3], vk_device_span *reads,
                                      size_t *io_nr) {
    const velri_resolved_region *reg = it->region;
    const uint32_t k = (uint32_t)reg->inputs[0].dims[1];
    if (k == 0U || ((k | exp_ws) & ((w_fmt == 0U) ? 3U : 7U)) != 0U ||
        !item_in_bda(it, 0U, out_x) || (*out_x & 15ULL) != 0ULL ||
        (norm && (norm->y != *out_x || norm->dim != k))) {
        return false;
    }
    reads[(*io_nr)++] = norm ? norm->sp_x : input_span(it, 0U);
    if (norm && norm->has_weight) reads[(*io_nr)++] = norm->sp_w;
    for (uint32_t p = 0U; p < np; ++p) {
        const uint32_t wi = velri_region_proj_w_idx(p), bi = velri_region_proj_b_idx(p);
        b[p] = 0ULL;
        if (reg->inputs[wi].strides[0] != exp_ws || !item_in_bda(it, wi, &w[p]) ||
            (w[p] & 15ULL) != 0ULL) {
            return false;
        }
        reads[(*io_nr)++] = input_span(it, wi);
        if (reg->input_present[bi]) {
            if (!item_in_bda(it, bi, &b[p])) return false;
            reads[(*io_nr)++] = input_span(it, bi);
        }
    }
    return true;
}

/* Unified dense QKV decode fusion: [RMSNORM] + (QKV_PROJ | MULTI_LINEAR(3)+ROPE_QK) [+ SDPA]. */
static bool try_fuse_qkv_dense(velri_backend_device *dev, const velri_submit_item *items,
                               uint32_t count, uint32_t max_consume, uint32_t base_idx,
                               const vk_rms_info *norm, uint64_t step_params_bda,
                               vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    if (!args_w || base_idx >= max_consume || base_idx >= count ||
        !velri_submit_item_header_valid(&items[base_idx])) {
        return false;
    }
    const velri_submit_item *qkv_it = &items[base_idx];
    uint32_t body_consumed = 0U, w_fmt = 0U, qh = 0U, kvh = 0U, hd = 0U, pos = 0U;
    bool freq_mode = false;
    uint64_t q_out = 0ULL, k_out = 0ULL, v_out = 0ULL, cb = 0ULL, sb = 0ULL;
    vk_device_span sp_cos = {0}, sp_sin = {0}, sp_qout = {0}, sp_kout = {0}, sp_vout = {0};

    if (item_is_region(qkv_it, VELRI_REGION_QKV_PROJ)) {
        const velri_resolved_region *reg = qkv_it->region;
        uint32_t rows = 0U;
        qh = reg->raw.attr.qkv_proj.n_heads; kvh = reg->raw.attr.qkv_proj.n_kv_heads;
        hd = reg->raw.attr.qkv_proj.head_dim;
        freq_mode = reg->raw.attr.qkv_proj.freq_mode;
        if (!reg->raw.attr.qkv_proj.has_rope || reg->raw.attr.qkv_proj.rope_mode != VELRI_ROPE_HALF ||
            !dense_linear_w_fmt(&reg->raw.attr.qkv_proj.desc, &w_fmt, nullptr) ||
            velri_region_active_rows(reg, qkv_it->params, &rows) != VELRI_OK || rows != 1U ||
            velri_op_resolve_pos_offset(reg->raw.attr.qkv_proj.pos_offset, qkv_it->params, &pos) !=
                VELRI_OK ||
            hd == 0U || (hd & 1U) != 0U || reg->raw.attr.qkv_proj.rotary_dim != hd ||
            !rope_bounds_ok(&reg->inputs[11], &reg->inputs[12], hd >> 1U, pos, 1U, freq_mode) ||
            !item_in_bda(qkv_it, 11U, &cb) || !item_in_bda(qkv_it, 12U, &sb) ||
            !item_out_bda(qkv_it, 0U, &q_out) || !item_out_bda(qkv_it, 1U, &k_out) ||
            !item_out_bda(qkv_it, 2U, &v_out)) {
            return false;
        }
        sp_cos = input_span(qkv_it, 11U); sp_sin = input_span(qkv_it, 12U);
        sp_qout = output_span(qkv_it, 0U); sp_kout = output_span(qkv_it, 1U);
        sp_vout = output_span(qkv_it, 2U); body_consumed = 1U;
    } else if (base_idx + 1U < max_consume && base_idx + 1U < count &&
               item_is_region(qkv_it, VELRI_REGION_MULTI_LINEAR) &&
               velri_submit_item_header_valid(&items[base_idx + 1U])) {
        const velri_resolved_region *ml = qkv_it->region;
        vk_rope_qk_info ri;
        uint32_t ml_rows = 0U;
        uint64_t py0 = 0ULL, py1 = 0ULL;
        if (ml->raw.attr.multi_linear.num_projs != 3U ||
            !dense_linear_w_fmt(&ml->raw.attr.multi_linear.desc, &w_fmt, nullptr) ||
            velri_region_active_rows(ml, qkv_it->params, &ml_rows) != VELRI_OK || ml_rows != 1U ||
            !parse_rope_qk_half(&items[base_idx + 1U], 1U, 1U, true, &ri) ||
            ml->inputs[2].dims[0] != (size_t)ri.nh * ri.hd ||
            ml->inputs[5].dims[0] != (size_t)ri.nkvh * ri.hd ||
            ml->inputs[8].dims[0] != (size_t)ri.nkvh * ri.hd ||
            !item_out_bda(qkv_it, 0U, &py0) || !item_out_bda(qkv_it, 1U, &py1) ||
            !item_out_bda(qkv_it, 2U, &v_out) || ri.q_in != py0 || ri.k_in != py1 ||
            (ri.q_out != py0 && !output_is_dead_from(qkv_it, 0U, items, count, base_idx + 2U)) ||
            (ri.k_out != py1 && !output_is_dead_from(qkv_it, 1U, items, count, base_idx + 2U))) {
            return false;
        }
        qh = ri.nh; kvh = ri.nkvh; hd = ri.hd; pos = ri.pos; freq_mode = ri.freq_mode;
        cb = ri.cos_tbl; sb = ri.sin_tbl; q_out = ri.q_out; k_out = ri.k_out;
        sp_cos = ri.sp_cos; sp_sin = ri.sp_sin; sp_qout = ri.sp_qout; sp_kout = ri.sp_kout;
        sp_vout = output_span(qkv_it, 2U); body_consumed = 2U;
    } else {
        return false;
    }

    const uint32_t k = (uint32_t)qkv_it->region->inputs[0].dims[1];
    uint64_t x = 0ULL, w[3] = {0}, b[3] = {0};
    vk_device_span reads[10];
    size_t nr = 0U;
    if (!extract_dense_proj_inputs(qkv_it, 3U, w_fmt, k, norm, &x, w, b, reads, &nr)) return false;
    reads[nr++] = sp_cos; reads[nr++] = sp_sin;

    bool has_sdpa = false;
    vk_sdpa_info si = {0};
    VkPipeline pipe = VK_NULL_HANDLE;
    const velri_submit_item *opt_sdpa =
        (base_idx + body_consumed < max_consume && base_idx + body_consumed < count)
            ? &items[base_idx + body_consumed]
            : nullptr;
    if (opt_sdpa && velri_submit_item_header_valid(opt_sdpa) &&
        parse_sdpa_target(opt_sdpa, 1U, qh, kvh, hd, &si) && si.q == q_out && si.k == k_out &&
        si.v == v_out && si.khs == hd && si.vhs == hd && si.krs == kvh * hd && si.vrs == kvh * hd) {
        VkPipeline sp = velri_vk_load_pipe(dev, si.f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32);
        vk_device_span ws[6] = {
            sp_qout, sp_kout, sp_vout, si.sp_kc, si.sp_vc, norm ? norm->sp_y : (vk_device_span){0},
        };
        if (sp && independent(reads, nr, ws, norm ? 6U : 5U)) { has_sdpa = true; pipe = sp; }
    }
    if (!has_sdpa) {
        if (!norm && body_consumed == 1U) return false;
        pipe = velri_vk_load_pipe(dev, PIPE_RMS_QKV_F32);
        vk_device_span wn[4] = {sp_qout, sp_kout, sp_vout, norm ? norm->sp_y : (vk_device_span){0}};
        if (!pipe || !independent(reads, nr, wn, norm ? 4U : 3U)) return false;
    }

    const uint64_t pairs = ((uint64_t)qh + 2ULL * (uint64_t)kvh) * (uint64_t)(hd >> 1U);
    if (pairs == 0ULL || pairs > (uint64_t)UINT32_MAX) return false;
    const uint32_t gx = velri_vk_clamp_gx(
        dev, velri_div_ceil_u32((uint32_t)pairs, VK_ROW_WG_SIZE / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_qkv_slab_args *sa =
        (vk_qkv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    *sa = (vk_qkv_slab_args){
        .x = norm ? norm->x : x, .qw = w[0], .kw = w[1], .vw = w[2],
        .q_bias = b[0], .k_bias = b[1], .v_bias = b[2], .q = q_out, .k = k_out, .v = v_out,
        .c = cb, .s = sb, .k_cache = has_sdpa ? si.kc : 0ULL, .v_cache = has_sdpa ? si.vc : 0ULL,
        .step = step_params_bda, .norm_weight = norm ? norm->w : 0ULL,
        .norm_y = norm ? norm->y : 0ULL, .k4 = k / 4U, .q_heads = qh, .kv_heads = kvh,
        .head_dim = hd, .max_ctx = has_sdpa ? si.aa.max_ctx : 0U, .pos = pos,
        .kv_pos = has_sdpa ? si.aa.kv_pos : 0U, .w_fmt = w_fmt,
        .flags = (has_sdpa && si.ring_kv ? 2U : 0U) | (freq_mode ? 16U : 0U) |
                 (norm ? (8U | (norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 4U : 0U)) : 0U),
        .eps = norm ? norm->eps : 0.0f,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx};
    return finish_fused_stage(out, pipe, &push, sizeof(push), gx, 1U,
                              (norm ? 1U : 0U) + body_consumed, has_sdpa);
}

/* Unified dense Gated MLP decode fusion: [RMSNORM] + (GATED_MLP | MULTI_LINEAR(2)+GATED_ACT). */
static bool try_fuse_gated_dense(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint32_t max_consume, uint32_t base_idx,
                                 const vk_rms_info *norm, vk_arg_writer *args_w,
                                 vk_encoded_dispatch *out) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_RMS_GATED_GEMV_F32);
    if (!pipe || !args_w || base_idx >= max_consume || base_idx >= count ||
        !velri_submit_item_header_valid(&items[base_idx])) {
        return false;
    }
    const velri_submit_item *mlp_it = &items[base_idx];
    uint32_t body_consumed = 0U, w_fmt = 0U, elem_bytes = 4U;
    velri_act_kind ak = VELRI_ACT_SILU;
    float clamp_limit = 0.0f;
    uint64_t up_write = 0ULL, y = 0ULL;
    vk_device_span sp_up_w = {0}, sp_y = {0};

    if (item_is_region(mlp_it, VELRI_REGION_GATED_MLP)) {
        const velri_resolved_region *reg = mlp_it->region;
        uint32_t rows = 0U;
        ak = reg->raw.attr.gated_mlp.act_kind; clamp_limit = reg->raw.attr.gated_mlp.clamp_limit;
        if (!norm || reg->raw.attr.gated_mlp.quantize_out ||
            (ak != VELRI_ACT_SILU && ak != VELRI_ACT_GELU_TANH) ||
            !dense_linear_w_fmt(&reg->raw.attr.gated_mlp.desc, &w_fmt, &elem_bytes) ||
            velri_region_active_rows(reg, mlp_it->params, &rows) != VELRI_OK || rows != 1U ||
            !item_out_bda(mlp_it, 0U, &y)) {
            return false;
        }
        sp_y = output_span(mlp_it, 0U); body_consumed = 1U;
    } else if (base_idx + 1U < max_consume && base_idx + 1U < count &&
               item_is_region(mlp_it, VELRI_REGION_MULTI_LINEAR) &&
               velri_submit_item_header_valid(&items[base_idx + 1U])) {
        const velri_resolved_region *ml = mlp_it->region;
        uint32_t rows = 0U;
        uint64_t py0 = 0ULL, py1 = 0ULL;
        gated_act_info ga;
        if (ml->raw.attr.multi_linear.num_projs != 2U ||
            !dense_linear_w_fmt(&ml->raw.attr.multi_linear.desc, &w_fmt, &elem_bytes) ||
            velri_region_active_rows(ml, mlp_it->params, &rows) != VELRI_OK || rows != 1U ||
            ml->inputs[2].dims[0] == 0U || ml->inputs[2].dims[0] != ml->inputs[5].dims[0] ||
            !item_out_bda(mlp_it, 0U, &py0) || !item_out_bda(mlp_it, 1U, &py1) ||
            !parse_gated_act_region(&items[base_idx + 1U], false, &ga, nullptr, nullptr) ||
            ga.count != (uint32_t)ml->inputs[2].dims[0] || ga.gate != py0 || ga.up != py1 ||
            (ga.y != py0 && !output_is_dead_from(mlp_it, 0U, items, count, base_idx + 2U))) {
            return false;
        }
        if (ga.y != py1 && !output_is_dead_from(mlp_it, 1U, items, count, base_idx + 2U)) {
            up_write = py1; sp_up_w = output_span(mlp_it, 1U);
        }
        ak = ga.act_kind; clamp_limit = ga.clamp_limit; y = ga.y; sp_y = ga.sp_y;
        body_consumed = 2U;
    } else {
        return false;
    }

    const velri_resolved_region *mreg = mlp_it->region;
    const uint32_t m = (uint32_t)mreg->inputs[2].dims[0], k = (uint32_t)mreg->inputs[0].dims[1];
    const uint32_t ws0 = (uint32_t)mreg->inputs[2].strides[0];
    uint64_t x = 0ULL, w[3] = {0}, b[3] = {0};
    vk_device_span reads[6], writes[3];
    size_t nr = 0U, nw = 0U;
    if (m == 0U || (uint64_t)ws0 * elem_bytes > (uint64_t)UINT32_MAX ||
        !extract_dense_proj_inputs(mlp_it, 2U, w_fmt, ws0, norm, &x, w, b, reads, &nr)) {
        return false;
    }
    writes[nw++] = sp_y;
    if (norm) writes[nw++] = norm->sp_y;
    if (up_write != 0ULL) writes[nw++] = sp_up_w;
    if (!independent(reads, nr, writes, nw)) return false;

    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32(m, VK_ROW_WG_SIZE / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_gated_gemv_slab_args *sa =
        (vk_gated_gemv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    *sa = (vk_gated_gemv_slab_args){
        .x = norm ? norm->x : x, .gate_w = w[0], .up_w = w[1],
        .gate_bias = b[0], .up_bias = b[1], .up = up_write, .y = y,
        .norm_weight = norm ? norm->w : 0ULL, .norm_y = norm ? norm->y : 0ULL,
        .m = m, .k4 = k / 4U, .w_stride_bytes = ws0 * elem_bytes, .w_fmt = w_fmt,
        .flags = ((ak == VELRI_ACT_GELU_TANH) ? 2U : 0U) |
                 (norm ? (8U | (norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 4U : 0U)) : 0U),
        .clamp_limit = clamp_limit, .eps = norm ? norm->eps : 0.0f,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx};
    return finish_fused_stage(out, pipe, &push, sizeof(push), gx, 1U,
                              (norm ? 1U : 0U) + body_consumed, false);
}

/* Rule 5: LINEAR(dense) + REGION(ADD_RMSNORM, quant=false) + (QKV Form A|B | Gated Form A|B). */
static bool try_dense_gemv_add_rms_chain(velri_backend_device *dev, const velri_submit_item *items,
                                         uint32_t count, uint32_t max_consume,
                                         const vk_decode_lin_info *lin, uint64_t step_params_bda,
                                         vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    static const int k_pipes[3] = {PIPE_GEMV_F32, PIPE_GEMV_F32X_F16W, PIPE_GEMV_F32X_BF16W};
    VkPipeline gemv_pipe = velri_vk_load_pipe(dev, k_pipes[lin->w_fmt]);
    vk_add_rms_region_info ar;
    if (!args_w || !gemv_pipe || max_consume < 3U || count < 3U ||
        !velri_submit_item_header_valid(&items[1]) || !velri_submit_item_header_valid(&items[2]) ||
        !parse_add_rmsnorm_region(&items[1], false, 4U, &ar) || ar.delta != lin->y ||
        ar.norm.dim != lin->m) {
        return false;
    }
    const vk_device_span reads0[3] = {lin->sp_x, lin->sp_w, lin->sp_bias};
    const vk_device_span writes0[2] = {lin->sp_y, ar.norm.sp_x};
    if (!independent(reads0, lin->has_bias ? 3U : 2U, writes0, 2U)) return false;

    vk_encoded_dispatch stage1, stage0;
    if ((!try_fuse_qkv_dense(dev, items, count, max_consume, 2U, &ar.norm, step_params_bda, args_w,
                             &stage1) &&
         !try_fuse_gated_dense(dev, items, count, max_consume, 2U, &ar.norm, args_w, &stage1)) ||
        !finish_residual_gemv(dev, gemv_pipe, lin->x, lin->w, lin->has_bias ? lin->bias : 0ULL,
                              0ULL, 0ULL, lin->y, lin->m, lin->k, lin->x_stride, lin->w_stride,
                              lin->y_stride, lin->flags, ar.norm.x, &stage0)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->stages[0] = stage0.stages[0];
    out->stages[1] = stage1.stages[0];
    out->stages[1].no_barrier_before = false;
    out->num_stages = 2U;
    out->consumed = 1U + stage1.consumed;
    out->fused = true;
    out->fused_sdpa_append = stage1.fused_sdpa_append;
    return true;
}

/* Fuse T=1 LAYERNORM(F32) + LINEAR(dense) [+ opt ACTIVATION(GELU_TANH)] -> PIPE_LN_GEMV_F32. */
static bool try_fuse_layernorm_linear(velri_backend_device *dev, const velri_submit_item *items,
                                      uint32_t count, uint32_t max_consume,
                                      vk_encoded_dispatch *out) {
    if (max_consume < 2U || count < 2U || !velri_submit_item_header_valid(&items[0]) ||
        !velri_submit_item_header_valid(&items[1]) || !item_is_op(&items[0], VELRI_OP_LAYERNORM)) {
        return false;
    }
    const velri_resolved_op *ln = items[0].op;
    uint32_t ln_rows = 0U;
    uint64_t lx = 0ULL, lw = 0ULL, lb = 0ULL, ly = 0ULL;
    const bool has_lw = (ln->num_inputs > 1U && ln->input_present[1]);
    const bool has_lb = (ln->num_inputs > 2U && ln->input_present[2]);
    const uint32_t dim = (uint32_t)ln->inputs[0].dims[1];
    if (ln->inputs[0].dtype != VELRI_DTYPE_F32 || ln->outputs[0].dtype != VELRI_DTYPE_F32 ||
        velri_op_active_rows(ln, items[0].params, &ln_rows) != VELRI_OK || ln_rows != 1U ||
        dim < 4U || (dim & 3U) != 0U || !item_in_bda(&items[0], 0U, &lx) ||
        !item_out_bda(&items[0], 0U, &ly) || (has_lw && !item_in_bda(&items[0], 1U, &lw)) ||
        (has_lb && !item_in_bda(&items[0], 2U, &lb)) ||
        ((lx | ly | (has_lw ? lw : 0ULL) | (has_lb ? lb : 0ULL)) & 15ULL) != 0ULL) {
        return false;
    }

    vk_decode_lin_info li;
    if (!parse_decode_linear(&items[1], false, true, &li) || li.x != ly || li.k != dim) {
        return false;
    }
    const uint32_t elem_bytes = (li.w_fmt == 0U) ? 4U : 2U;
    if ((uint64_t)li.w_stride * (uint64_t)elem_bytes > (uint64_t)UINT32_MAX) {
        return false;
    }

    bool fuse_gelu = false;
    uint64_t final_y = li.y;
    vk_device_span sp_final_y = li.sp_y;
    uint32_t consumed = 2U;
    if (max_consume >= 3U && count >= 3U && velri_submit_item_header_valid(&items[2]) &&
        item_is_op(&items[2], VELRI_OP_ACTIVATION)) {
        const velri_resolved_op *act = items[2].op;
        uint32_t act_count = 0U;
        uint64_t act_x = 0ULL, act_y = 0ULL;
        if (act->raw.attr.activation.kind == VELRI_ACT_GELU_TANH &&
            act->raw.attr.activation.clamp_limit == 0.0f &&
            act->inputs[0].dtype == VELRI_DTYPE_F32 && act->outputs[0].dtype == VELRI_DTYPE_F32 &&
            velri_op_effective_elemwise_count(act, &act->inputs[0], items[2].params, &act_count) ==
                VELRI_OK &&
            act_count == li.m && item_in_bda(&items[2], 0U, &act_x) &&
            item_out_bda(&items[2], 0U, &act_y) && act_x == li.y &&
            (act_y == li.y || output_is_dead_from(&items[1], 0U, items, count, 3U))) {
            fuse_gelu = true;
            final_y = act_y;
            sp_final_y = output_span(&items[2], 0U);
            consumed = 3U;
        }
    }

    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_LN_GEMV_F32);
    if (!pipe) return false;

    const bool ln_y_dead = output_is_dead_from(&items[0], 0U, items, count, consumed);
    vk_device_span reads[5];
    size_t nr = 0U;
    reads[nr++] = input_span(&items[0], 0U);
    if (has_lw) reads[nr++] = input_span(&items[0], 1U);
    if (has_lb) reads[nr++] = input_span(&items[0], 2U);
    reads[nr++] = li.sp_w;
    if (li.has_bias) reads[nr++] = li.sp_bias;

    vk_device_span writes[2];
    size_t nw = 0U;
    writes[nw++] = sp_final_y;
    if (!ln_y_dead) writes[nw++] = output_span(&items[0], 0U);
    if (!independent(reads, nr, writes, nw)) return false;

    const uint32_t cols_per_wg = 2U * (VK_ROW_WG_SIZE / dev->subgroup_size);
    uint32_t raw_gx = velri_div_ceil_u32(li.m, cols_per_wg);
    if (dim <= 2048U && dev->sm_count > 0U) {
        const uint32_t cap_gx = dev->sm_count * 5U;
        if (raw_gx > cap_gx * 2U) {
            raw_gx = cap_gx;
        }
    }
    const uint32_t gx = velri_vk_clamp_gx(dev, raw_gx);
    vk_ln_gemv_args args = {
        .x = lx,
        .ln_w = has_lw ? lw : 0ULL,
        .ln_b = has_lb ? lb : 0ULL,
        .ln_y = ln_y_dead ? 0ULL : ly,
        .w = li.w,
        .bias = li.has_bias ? li.bias : 0ULL,
        .y = final_y,
        .m = li.m,
        .k4 = dim >> 2U,
        .w_stride_bytes = li.w_stride * elem_bytes,
        .w_fmt = li.w_fmt,
        .flags = (li.has_bias ? 1U : 0U) | (has_lw ? 2U : 0U) | (has_lb ? 4U : 0U) |
                 (fuse_gelu ? 8U : 0U),
        .eps = ln->raw.attr.layernorm.eps,
        .grid_x = gx,
        .pad = 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), gx, 1U, consumed, false);
}

/* Fuse BMM_SEQ_NT(G==1) -> ACT_RELU -> AXIS_OP(MEAN_G) [-> TOPK] into a single 1-pass atomic
 * BMM+ReLU+MEAN+TOPK dispatch (with runtime dynamic_kv `active_v <= k && values_dead` zero-BMM
 * fast path), falling back cleanly to 3-op BMM+ReLU+MEAN or 2-stage BMM+TOPK when needed. */
static bool try_fuse_bmm_seq_relu_mean(velri_backend_device *dev, const velri_submit_item *items,
                                       uint32_t count, uint32_t max_consume,
                                       uint64_t step_params_bda, uint64_t ctr_bda, size_t ctr_cap,
                                       vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    if (max_consume < 3U || count < 3U || !velri_submit_item_header_valid(&items[1]) ||
        !velri_submit_item_header_valid(&items[2]) ||
        !item_is_op(&items[0], VELRI_OP_BATCHED_MATMUL) ||
        !item_is_op(&items[1], VELRI_OP_ACTIVATION) ||
        !item_is_op(&items[2], VELRI_OP_AXIS_OP)) {
        return false;
    }
    const velri_resolved_op *bmm = items[0].op;
    const velri_resolved_op *act = items[1].op;
    const velri_resolved_op *ax = items[2].op;

    if (bmm->raw.attr.batched_matmul.layout != VELRI_BMM_SEQ_NT ||
        bmm->raw.attr.batched_matmul.n_groups != 1U ||
        bmm->raw.attr.batched_matmul.n_heads == 0U ||
        bmm->inputs[0].dtype != VELRI_DTYPE_F32 || bmm->outputs[0].dtype != VELRI_DTYPE_F32 ||
        (bmm->inputs[1].dtype != VELRI_DTYPE_F32 && bmm->inputs[1].dtype != VELRI_DTYPE_F16) ||
        bmm->inputs[0].strides[1] != 1U || bmm->inputs[1].strides[2] != 1U ||
        bmm->outputs[0].strides[2] != 1U) {
        return false;
    }
    const uint32_t nh = bmm->raw.attr.batched_matmul.n_heads;
    const uint32_t in_dim = bmm->raw.attr.batched_matmul.in_dim;
    const uint32_t out_dim = bmm->raw.attr.batched_matmul.out_dim;
    const uint32_t kv_cap = (uint32_t)bmm->inputs[1].dims[0];
    const uint32_t kv_div =
        (bmm->raw.attr.batched_matmul.kv_div > 1U) ? bmm->raw.attr.batched_matmul.kv_div : 1U;
    const bool bmm_dyn = bmm->raw.attr.batched_matmul.dynamic_kv;
    const bool dyn_captured = (bmm_dyn && step_params_bda != 0ULL);

    uint32_t active_t = 0U, dyn_dim = out_dim, bmm_kv_pos = 0U;
    velri_status st = VELRI_OK;
    if (dyn_captured) {
        st = velri_op_active_rows(bmm, items[0].params, &active_t);
        dyn_dim = kv_cap;
    } else if (bmm_dyn) {
        st = velri_op_resolve_kv_window(bmm, items[0].params, velri_op_kv_logical_max_ctx(bmm),
                                        &active_t, &bmm_kv_pos, &dyn_dim);
        if (st == VELRI_OK && kv_div > 1U) {
            dyn_dim = dyn_dim / kv_div;
            if (dyn_dim > kv_cap) dyn_dim = kv_cap;
        } else if (st == VELRI_OK && bmm->raw.attr.batched_matmul.ring_kv && dyn_dim > kv_cap) {
            dyn_dim = kv_cap;
        }
    } else {
        st = velri_op_active_rows(bmm, items[0].params, &active_t);
    }
    if (st != VELRI_OK || active_t == 0U) {
        return false;
    }

    uint64_t a_bda = 0ULL, b_bda = 0ULL, bmm_y = 0ULL;
    if (!item_in_bda(&items[0], 0U, &a_bda) || !item_in_bda(&items[0], 1U, &b_bda) ||
        !item_out_bda(&items[0], 0U, &bmm_y)) {
        return false;
    }

    uint64_t act_in = 0ULL, act_out = 0ULL;
    if (act->raw.attr.activation.kind != VELRI_ACT_RELU ||
        act->raw.attr.activation.clamp_limit != 0.0f ||
        act->inputs[0].dtype != VELRI_DTYPE_F32 || act->outputs[0].dtype != VELRI_DTYPE_F32 ||
        !velri_tensor_view_identical_layout(&act->inputs[0], &bmm->outputs[0]) ||
        !velri_tensor_view_identical_layout(&act->outputs[0], &bmm->outputs[0]) ||
        !item_in_bda(&items[1], 0U, &act_in) || !item_out_bda(&items[1], 0U, &act_out) ||
        act_in != bmm_y) {
        return false;
    }

    uint32_t ax_t = 0U;
    uint64_t ax_in = 0ULL, ax_y = 0ULL;
    if (ax->raw.attr.axis_op.op != VELRI_AXIS_MEAN_G || ax->inputs[0].dtype != VELRI_DTYPE_F32 ||
        ax->outputs[0].dtype != VELRI_DTYPE_F32 || ax->inputs[0].rank != 3U ||
        ax->outputs[0].rank != 3U || ax->inputs[0].dims[1] != nh ||
        ax->inputs[0].dims[2] != out_dim || ax->outputs[0].dims[1] != 1U ||
        ax->outputs[0].dims[2] != out_dim || ax->outputs[0].strides[2] != 1U ||
        !velri_tensor_view_identical_layout(&ax->inputs[0], &bmm->outputs[0]) ||
        velri_op_active_rows(ax, items[2].params, &ax_t) != VELRI_OK || ax_t != active_t ||
        !item_in_bda(&items[2], 0U, &ax_in) || !item_out_bda(&items[2], 0U, &ax_y) ||
        ax_in != act_out) {
        return false;
    }

    if (!output_is_dead_from(&items[0], 0U, items, count, 3U) ||
        !output_is_dead_from(&items[1], 0U, items, count, 3U)) {
        return false;
    }

    const vk_device_span reads[2] = {active_item_input_span(&items[0], 0U),
                                    input_span(&items[0], 1U)};
    const vk_device_span sp_out = active_item_output_span(&items[2], 0U, false);
    const float bmm_sc =
        (bmm->raw.attr.batched_matmul.scale != 0.0f) ? bmm->raw.attr.batched_matmul.scale : 1.0f;
    const float ax_sc =
        (ax->raw.attr.axis_op.scale != 0.0f) ? ax->raw.attr.axis_op.scale : 1.0f;
    const float out_sc = ax_sc / (float)nh;

    /* Preferred 1-pass atomic fusion: BMM_SEQ_NT -> ReLU -> MEAN_G -> TOPK (4 ops -> 1 dispatch).
     * Eliminates the separate TOPK dispatch + barrier, and when `dynamic_kv && active_v <= k &&
     * values_dead` skips 100% of BMM reads and atomics at runtime. */
    const bool has_tk = (max_consume >= 4U && count >= 4U &&
                         velri_submit_item_header_valid(&items[3]) &&
                         item_is_op(&items[3], VELRI_OP_TOPK));
    if (has_tk && args_w && !bmm->raw.attr.batched_matmul.ring_kv && out_dim <= kv_cap) {
        const velri_resolved_op *tk = items[3].op;
        const bool tk_dyn = tk->raw.attr.topk.dynamic_kv;
        const uint32_t tk_k = tk->raw.attr.topk.k;
        uint32_t tk_rows = 0U, tk_kv_pos = 0U;
        uint64_t tk_in = 0ULL, tk_idx = 0ULL, tk_val = 0ULL;
        const bool dyn_ok =
            (tk_dyn == bmm_dyn) &&
            (!tk_dyn || (tk->raw.attr.topk.kv_block_div == kv_div && kv_div >= 1U &&
                         (step_params_bda != 0ULL ||
                          (velri_op_resolve_kv_pos(items[3].params, &tk_kv_pos) == VELRI_OK &&
                           tk_kv_pos == bmm_kv_pos))));
        if (dyn_ok && tk_k > 0U && tk->inputs[0].dtype == VELRI_DTYPE_F32 &&
            tk->outputs[0].dtype == VELRI_DTYPE_I32 && tk->outputs[1].dtype == VELRI_DTYPE_F32 &&
            tk->inputs[0].rank == 2U && tk->inputs[0].dims[1] == out_dim &&
            tk->inputs[0].strides[1] == 1U && tk->outputs[0].dims[1] == tk_k &&
            tk->outputs[1].dims[1] == tk_k && tk->outputs[0].strides[1] == 1U &&
            tk->outputs[1].strides[1] == 1U &&
            velri_op_active_rows(tk, items[3].params, &tk_rows) == VELRI_OK &&
            tk_rows == active_t && item_in_bda(&items[3], 0U, &tk_in) && tk_in == ax_y &&
            item_out_bda(&items[3], 0U, &tk_idx) && item_out_bda(&items[3], 1U, &tk_val) &&
            output_is_dead_from(&items[0], 0U, items, count, 4U) &&
            output_is_dead_from(&items[1], 0U, items, count, 4U) &&
            output_is_dead_from(&items[2], 0U, items, count, 4U)) {
            const bool values_dead = output_is_dead_from(&items[3], 1U, items, count, 4U);
            const uint32_t live_outs = values_dead ? 1U : 2U;
            const vk_device_span tk_outs[2] = {active_item_output_span(&items[3], 0U, false),
                                               active_item_output_span(&items[3], 1U, false)};
            uint32_t max_active_v = out_dim;
            if (tk_dyn && step_params_bda == 0ULL) {
                const uint64_t av =
                    ((uint64_t)tk_kv_pos + (uint64_t)active_t) / (uint64_t)kv_div;
                max_active_v = (av < (uint64_t)out_dim) ? (uint32_t)av : out_dim;
            }
            const bool static_id_fast =
                (step_params_bda == 0ULL && tk_dyn && values_dead && max_active_v <= tk_k);
            const uint32_t dispatch_cols =
                static_id_fast ? 1U : ((step_params_bda != 0ULL) ? out_dim : max_active_v);
            const uint32_t fused_gx =
                (dispatch_cols > 0U) ? velri_div_ceil_u32(dispatch_cols, 8U) : 1U;
            const bool need_counters = (!static_id_fast && fused_gx > 1U);

            const int fused_pid = (bmm->inputs[1].dtype == VELRI_DTYPE_F16)
                                      ? PIPE_BMM_SEQ_NT_TOPK_F16KV
                                      : PIPE_BMM_SEQ_NT_TOPK_F32;
            VkPipeline fused_pipe = velri_vk_load_pipe(dev, fused_pid);
            const bool ctr_ok =
                (!need_counters ||
                 (ctr_bda != 0ULL && (size_t)active_t * sizeof(uint32_t) <= ctr_cap));
            if (fused_pipe && ctr_ok && fused_gx <= dev->max_wg_count[0] &&
                active_t <= dev->max_wg_count[1]) {
                uint64_t scores_tmp = 0ULL;
                uint32_t scores_stride = 0U;
                bool tmp_ok = false;
                if (static_id_fast || dispatch_cols == 0U) {
                    tmp_ok = true;
                } else if (independent(reads, 2U, tk_outs, live_outs)) {
                    if (independent(reads, 2U, &sp_out, 1U) &&
                        independent(&sp_out, 1U, tk_outs, live_outs)) {
                        scores_tmp = ax_y;
                        scores_stride = (uint32_t)ax->outputs[0].strides[0];
                        tmp_ok = true;
                    } else {
                        const vk_device_span bmm_y_sp = active_item_output_span(&items[0], 0U, false);
                        size_t tmp_bytes = 0U;
                        if (!velri_mul_overflow_size((size_t)active_t, (size_t)out_dim,
                                                     &tmp_bytes) &&
                            !velri_mul_overflow_size(tmp_bytes, sizeof(float), &tmp_bytes) &&
                            tmp_bytes > 0U && bmm_y_sp.bytes >= tmp_bytes) {
                            const uint32_t max_slices = (active_t == 1U) ? nh : 1U;
                            for (uint32_t s = 0U; s < max_slices; ++s) {
                                const size_t off = (size_t)s * tmp_bytes;
                                if (off > bmm_y_sp.bytes - tmp_bytes) break;
                                const vk_device_span cand = {bmm_y + (uint64_t)off, tmp_bytes};
                                if (independent(reads, 2U, &cand, 1U) &&
                                    independent(&cand, 1U, tk_outs, live_outs)) {
                                    scores_tmp = cand.address;
                                    scores_stride = out_dim;
                                    tmp_ok = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (tmp_ok) {
                    uint64_t slab_bda = 0ULL;
                    vk_bmm_topk_slab *sl = (vk_bmm_topk_slab *)velri_vk_arg_writer_alloc(
                        args_w, sizeof(*sl), &slab_bda);
                    if (!sl) return false;
                    const uint32_t flags =
                        (tk_dyn ? 1U : 0U) | (tk->raw.attr.topk.kv_causal ? 2U : 0U) |
                        (values_dead ? 4U : 0U) | (tk->raw.attr.topk.renormalize ? 8U : 0U);
                    *sl = (vk_bmm_topk_slab){
                        .a = a_bda,
                        .b = b_bda,
                        .scores_tmp = scores_tmp,
                        .indices = tk_idx,
                        .values = tk_val,
                        .step_params = tk_dyn ? step_params_bda : 0ULL,
                        .counters = need_counters ? ctr_bda : 0ULL,
                        .rows = active_t,
                        .n_heads = nh,
                        .inner_dim = in_dim,
                        .out_dim = out_dim,
                        .k = tk_k,
                        .a_t_stride = (uint32_t)bmm->inputs[0].strides[0],
                        .a_h_stride = in_dim,
                        .b_r_stride = (uint32_t)bmm->inputs[1].strides[0],
                        .scores_stride = scores_stride,
                        .idx_stride = (uint32_t)tk->outputs[0].strides[0],
                        .val_stride = (uint32_t)tk->outputs[1].strides[0],
                        .kv_pos = (tk_dyn && step_params_bda) ? 0U : tk_kv_pos,
                        .kv_div = tk_dyn ? kv_div : 1U,
                        .flags = flags,
                        .pre_act = (uint32_t)tk->raw.attr.topk.pre_act,
                        .scale = bmm_sc,
                        .out_scale = out_sc,
                        .pad0 = 0U,
                    };
                    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = fused_gx, .pad = 0U};
                    memset(out, 0, sizeof(*out));
                    set_dispatch_stage(&out->stages[0], fused_pipe, &push, sizeof(push), fused_gx,
                                       active_t, 1U);
                    out->num_stages = 1U;
                    out->consumed = 4U;
                    out->fused = true;
                    out->uses_counters = need_counters;
                    out->wave_safe_fused = true;
                    return true;
                }
            }
        }
    }

    if (!dyn_captured && dyn_dim == 0U) {
        return false;
    }

    const int pipe_id = (bmm->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_BMM_SEQ_NT_F16KV
                                                                  : PIPE_BMM_SEQ_NT_F32;
    VkPipeline pipe = velri_vk_load_pipe(dev, pipe_id);
    const uint32_t gx = velri_div_ceil_u32(dyn_dim, 4U);
    if (!pipe || gx > dev->max_wg_count[0] || active_t > dev->max_wg_count[1]) {
        return false;
    }

    vk_bmm_seq_args args = {
        .a = a_bda,
        .b = b_bda,
        .y = ax_y,
        .step_params = dyn_captured ? step_params_bda : 0ULL,
        .rows = active_t,
        .n_heads = nh,
        .n_groups = 1U,
        .inner_dim = in_dim,
        .out_dim = dyn_dim,
        .a_t_stride = (uint32_t)bmm->inputs[0].strides[0],
        .a_h_stride = in_dim,
        .b_h_stride = (uint32_t)bmm->inputs[1].strides[1],
        .b_r_stride = (uint32_t)bmm->inputs[1].strides[0],
        .y_t_stride = (uint32_t)ax->outputs[0].strides[0],
        .y_h_stride = (uint32_t)ax->outputs[0].strides[1],
        .scale = bmm_sc,
        .kv_pos = 0U,
        .kv_div = dyn_captured ? kv_div : 1U,
        .out_scale = out_sc,
        .fuse_flags = 1U,
    };
    if (independent(reads, 2U, &sp_out, 1U)) {
        return finish_fused_stage(out, pipe, &args, sizeof(args), gx, active_t, 3U, false);
    }

    /* Fallback 2-stage fusion when `ax_y` aliases dead `q_idx_rot` and 1-pass cannot run. */
    if (!has_tk) {
        return false;
    }
    const velri_resolved_op *tk = items[3].op;
    uint32_t tk_rows = 0U, tk_kv_pos = 0U;
    uint64_t tk_in = 0ULL, tk_idx = 0ULL, tk_val = 0ULL;
    if (tk->inputs[0].dtype != VELRI_DTYPE_F32 || tk->outputs[0].dtype != VELRI_DTYPE_I32 ||
        tk->outputs[1].dtype != VELRI_DTYPE_F32 || tk->inputs[0].rank != 2U ||
        tk->inputs[0].dims[1] != out_dim || tk->inputs[0].strides[1] != 1U ||
        velri_op_active_rows(tk, items[3].params, &tk_rows) != VELRI_OK || tk_rows != active_t ||
        !item_in_bda(&items[3], 0U, &tk_in) || tk_in != ax_y ||
        !item_out_bda(&items[3], 0U, &tk_idx) || !item_out_bda(&items[3], 1U, &tk_val) ||
        !output_is_dead_from(&items[2], 0U, items, count, 4U)) {
        return false;
    }
    if (tk->raw.attr.topk.dynamic_kv && step_params_bda == 0ULL &&
        velri_op_resolve_kv_pos(items[3].params, &tk_kv_pos) != VELRI_OK) {
        return false;
    }
    VkPipeline tk_pipe = velri_vk_load_pipe(dev, PIPE_TOPK_F32);
    if (!tk_pipe) {
        return false;
    }
    const vk_device_span bmm_y_sp = active_item_output_span(&items[0], 0U, false);
    const vk_device_span tk_outs[2] = {active_item_output_span(&items[3], 0U, false),
                                       active_item_output_span(&items[3], 1U, false)};
    size_t tmp_bytes = 0U;
    if (velri_mul_overflow_size((size_t)active_t, (size_t)out_dim, &tmp_bytes) ||
        velri_mul_overflow_size(tmp_bytes, sizeof(float), &tmp_bytes) ||
        tmp_bytes == 0U || bmm_y_sp.bytes < tmp_bytes) {
        return false;
    }
    const uint32_t max_slices = (active_t == 1U) ? nh : 1U;
    uint64_t tmp_y = 0ULL;
    for (uint32_t s = 0U; s < max_slices; ++s) {
        const size_t off = (size_t)s * tmp_bytes;
        if (off > bmm_y_sp.bytes - tmp_bytes) break;
        const vk_device_span cand = {bmm_y + (uint64_t)off, tmp_bytes};
        if (independent(reads, 2U, &cand, 1U) && independent(&cand, 1U, tk_outs, 2U)) {
            tmp_y = cand.address;
            break;
        }
    }
    if (tmp_y == 0ULL) {
        return false;
    }
    args.y = tmp_y;
    args.y_t_stride = out_dim;
    args.y_h_stride = out_dim;

    const uint32_t tk_gx = velri_vk_clamp_gx(dev, active_t);
    const vk_topk_args tk_args = {
        .scores = tmp_y,
        .indices = tk_idx,
        .values = tk_val,
        .step_params = tk->raw.attr.topk.dynamic_kv ? step_params_bda : 0ULL,
        .rows = active_t,
        .cols = out_dim,
        .k = tk->raw.attr.topk.k,
        .scores_stride = out_dim,
        .idx_stride = (uint32_t)tk->outputs[0].strides[0],
        .val_stride = (uint32_t)tk->outputs[1].strides[0],
        .pre_act = (uint32_t)tk->raw.attr.topk.pre_act,
        .renormalize = tk->raw.attr.topk.renormalize ? 1U : 0U,
        .dynamic_kv = tk->raw.attr.topk.dynamic_kv ? 1U : 0U,
        .kv_pos = (tk->raw.attr.topk.dynamic_kv && step_params_bda) ? 0U : tk_kv_pos,
        .kv_block_div = tk->raw.attr.topk.kv_block_div,
        .kv_causal = tk->raw.attr.topk.kv_causal ? 1U : 0U,
        .grid_x = tk_gx,
        .pad = 0U,
    };
    memset(out, 0, sizeof(*out));
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, active_t, 1U);
    set_dispatch_stage(&out->stages[1], tk_pipe, &tk_args, sizeof(tk_args), tk_gx, 1U, 1U);
    out->stages[1].no_barrier_before = false;
    out->num_stages = 2U;
    out->consumed = 4U;
    out->fused = true;
    return true;
}

/* Fuse LINEAR(m==1, F32/F16/BF16 W) -> ACTIVATION -> AXIS_OP(BCAST_MUL) [-> VEC_AXPBY]
 * into 1 workgroup per token row (e.g. MoE shared-expert output gate [+ residual add]). */
static bool try_fuse_gated_residual(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, uint32_t max_consume, bool allow_splitk,
                                    uint64_t splitk_bda, size_t splitk_cap, vk_arg_writer *args_w,
                                    vk_encoded_dispatch *out) {
    if (max_consume < 3U || count < 3U || !velri_submit_item_header_valid(&items[1]) ||
        !velri_submit_item_header_valid(&items[2]) ||
        !item_is_op(&items[0], VELRI_OP_LINEAR) || !item_is_op(&items[1], VELRI_OP_ACTIVATION) ||
        !item_is_op(&items[2], VELRI_OP_AXIS_OP)) {
        return false;
    }
    const velri_resolved_op *lin = items[0].op;
    const velri_resolved_op *act = items[1].op;
    const velri_resolved_op *ax = items[2].op;

    uint32_t w_fmt = 0U, rows = 0U;
    if (!dense_linear_w_fmt(&lin->raw.attr.linear.desc, &w_fmt, nullptr) ||
        (lin->num_inputs > 3U && lin->input_present[3]) ||
        (lin->num_inputs > 4U && lin->input_present[4]) ||
        lin->inputs[1].dims[0] != 1U || lin->inputs[0].dims[1] == 0U ||
        lin->outputs[0].strides[0] != 1U ||
        velri_op_active_rows(lin, items[0].params, &rows) != VELRI_OK || rows == 0U ||
        rows > dev->max_wg_count[1]) {
        return false;
    }
    const uint32_t k_dim = (uint32_t)lin->inputs[0].dims[1];
    const bool has_bias = (lin->num_inputs > 2U && lin->input_present[2]);
    uint64_t x_bda = 0ULL, w_bda = 0ULL, b_bda = 0ULL, sg_bda = 0ULL;
    if (!item_in_bda(&items[0], 0U, &x_bda) || !item_in_bda(&items[0], 1U, &w_bda) ||
        !item_out_bda(&items[0], 0U, &sg_bda) ||
        (has_bias && (!item_in_bda(&items[0], 2U, &b_bda) || lin->inputs[2].dtype != VELRI_DTYPE_F32)) ||
        (w_fmt != 0U && ((k_dim & 1U) != 0U || (w_bda & 3ULL) != 0ULL))) {
        return false;
    }

    uint32_t act_count = 0U;
    uint64_t act_in = 0ULL, act_out = 0ULL;
    const uint32_t act_kind = (uint32_t)act->raw.attr.activation.kind;
    if (act_kind > (uint32_t)VELRI_ACT_EXP || act->raw.attr.activation.clamp_limit != 0.0f ||
        act->inputs[0].dtype != VELRI_DTYPE_F32 || act->outputs[0].dtype != VELRI_DTYPE_F32 ||
        velri_op_effective_elemwise_count(act, &act->inputs[0], items[1].params, &act_count) !=
            VELRI_OK ||
        act_count != rows || !item_in_bda(&items[1], 0U, &act_in) ||
        !item_out_bda(&items[1], 0U, &act_out) || act_in != sg_bda) {
        return false;
    }

    uint32_t ax_rows = 0U;
    uint64_t shexp_bda = 0ULL, ax_b = 0ULL, ax_y = 0ULL;
    if (ax->raw.attr.axis_op.op != VELRI_AXIS_BCAST_MUL || ax->num_inputs < 2U ||
        !ax->input_present[1] || ax->inputs[0].dtype != VELRI_DTYPE_F32 ||
        ax->inputs[1].dtype != VELRI_DTYPE_F32 || ax->outputs[0].dtype != VELRI_DTYPE_F32 ||
        ax->inputs[0].rank != 3U || ax->inputs[1].rank != 3U || ax->outputs[0].rank != 3U ||
        ax->inputs[0].dims[1] != 1U || ax->inputs[1].dims[1] != 1U || ax->inputs[1].dims[2] != 1U ||
        ax->outputs[0].dims[1] != 1U || ax->outputs[0].dims[2] != ax->inputs[0].dims[2] ||
        ax->inputs[0].dims[2] == 0U ||
        velri_op_active_rows(ax, items[2].params, &ax_rows) != VELRI_OK || ax_rows != rows) {
        return false;
    }
    const uint32_t d_dim = (uint32_t)ax->inputs[0].dims[2];
    if (ax->inputs[0].strides[0] != d_dim || ax->inputs[0].strides[1] != d_dim ||
        ax->inputs[0].strides[2] != 1U || ax->inputs[1].strides[0] != 1U ||
        ax->outputs[0].strides[0] != d_dim || ax->outputs[0].strides[1] != d_dim ||
        ax->outputs[0].strides[2] != 1U || !item_in_bda(&items[2], 0U, &shexp_bda) ||
        !item_in_bda(&items[2], 1U, &ax_b) || !item_out_bda(&items[2], 0U, &ax_y) ||
        ax_b != act_out) {
        return false;
    }

    /* Elided intermediates items[0] (sg) and items[1] (act_out) must not alias shexp. */
    const vk_device_span sg_sp = output_span(&items[0], 0U);
    const vk_device_span act_sp = output_span(&items[1], 0U);
    const vk_device_span shexp_sp = input_span(&items[2], 0U);
    if (overlap(shexp_sp, sg_sp) || overlap(shexp_sp, act_sp)) {
        return false;
    }

    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_FUSED_GATED_RESIDUAL_F32);
    if (!pipe) return false;

    const float gate_scale =
        (ax->raw.attr.axis_op.scale == 0.0f) ? 1.0f : ax->raw.attr.axis_op.scale;

    /* Try 4-item fusion with trailing VEC_AXPBY first; fall back to 3-item gate+mul otherwise. */
    uint32_t consumed = 3U;
    uint64_t res_bda = 0ULL;
    uint64_t out_y = ax_y;
    float alpha_res = 0.0f;
    float beta_gated = 1.0f;
    vk_device_span sp_out = output_span(&items[2], 0U);
    vk_device_span reads[5] = {
        input_span(&items[0], 0U),
        input_span(&items[0], 1U),
        shexp_sp,
    };
    size_t nr = 3U;
    if (has_bias) reads[nr++] = input_span(&items[0], 2U);

    vk_device_span res_sp = {0};
    if (max_consume >= 4U && count >= 4U && velri_submit_item_header_valid(&items[3]) &&
        item_is_op(&items[3], VELRI_OP_VEC_AXPBY)) {
        const velri_resolved_op *add = items[3].op;
        uint32_t add_count = 0U;
        uint64_t add_a = 0ULL, add_b = 0ULL, add_y = 0ULL;
        if (add->num_inputs >= 2U && add->input_present[1] &&
            add->inputs[0].dtype == VELRI_DTYPE_F32 && add->inputs[1].dtype == VELRI_DTYPE_F32 &&
            add->outputs[0].dtype == VELRI_DTYPE_F32 &&
            velri_op_effective_elemwise_count(add, &add->inputs[0], items[3].params, &add_count) ==
                VELRI_OK &&
            (uint64_t)add_count == (uint64_t)rows * (uint64_t)d_dim &&
            item_in_bda(&items[3], 0U, &add_a) && item_in_bda(&items[3], 1U, &add_b) &&
            item_out_bda(&items[3], 0U, &add_y) && (add_a == ax_y || add_b == ax_y) &&
            add_a != add_b &&
            output_is_dead_from(&items[0], 0U, items, count, 4U) &&
            output_is_dead_from(&items[1], 0U, items, count, 4U) &&
            output_is_dead_from(&items[2], 0U, items, count, 4U)) {
            const bool gated_is_a = (add_a == ax_y);
            const uint64_t cand_res = gated_is_a ? add_b : add_a;
            const uint32_t res_in_idx = gated_is_a ? 1U : 0U;
            const vk_device_span cand_res_sp = input_span(&items[3], res_in_idx);
            size_t nr4 = nr;
            if (cand_res != add_y) reads[nr4++] = cand_res_sp;
            const vk_device_span sp4 = output_span(&items[3], 0U);
            if (!overlap(cand_res_sp, sg_sp) && !overlap(cand_res_sp, act_sp) &&
                !overlap(cand_res_sp, sp_out) && independent(reads, nr4, &sp4, 1U)) {
                consumed = 4U;
                res_bda = cand_res;
                res_sp = cand_res_sp;
                out_y = add_y;
                alpha_res = gated_is_a ? add->raw.attr.axpby.beta : add->raw.attr.axpby.alpha;
                beta_gated = gated_is_a ? add->raw.attr.axpby.alpha : add->raw.attr.axpby.beta;
                sp_out = sp4;
                nr = nr4;
            }
        }
    }

    /* Try 5-item (3-op gate+mul) or 6-item (4-op gate+mul+add) fusion with
     * STREAM_COMBINE + STREAM_MIX (2 stages on T=1 F16/BF16, or 3-stage fallback).
     * Liveness always scans full `count` so kills by STREAM_MIX outputs are observed. */
    const uint32_t comb_idx = consumed;
    const uint32_t mix_idx = consumed + 1U;
    const uint32_t total_fused = consumed + 2U;
    if (max_consume >= total_fused && count >= total_fused && allow_splitk && rows <= 8U &&
        velri_submit_item_header_valid(&items[comb_idx]) &&
        velri_vk_can_combine_streams(&items[comb_idx], &items[mix_idx])) {
        const bool dead_ok =
            (consumed == 4U)
                ? output_is_dead_from(&items[3], 0U, items, count, mix_idx)
                : (output_is_dead_from(&items[0], 0U, items, count, comb_idx) &&
                   output_is_dead_from(&items[1], 0U, items, count, comb_idx) &&
                   output_is_dead_from(&items[2], 0U, items, count, mix_idx));
        uint64_t comb_blk = 0ULL;
        uint32_t mix_t = 0U;
        const velri_resolved_region *creg = items[comb_idx].region;
        const velri_resolved_region *mreg = items[mix_idx].region;
        if (dead_ok && item_in_bda(&items[comb_idx], 1U, &comb_blk) && comb_blk == out_y &&
            creg->inputs[1].dims[1] == d_dim && creg->inputs[1].strides[0] == d_dim &&
            velri_region_active_rows(mreg, items[mix_idx].params, &mix_t) == VELRI_OK &&
            mix_t == rows &&
            !overlap(sp_out, input_span(&items[comb_idx], 0U)) &&
            !overlap(sp_out, input_span(&items[comb_idx], 2U))) {
            vk_device_span gate_reads[5] = {
                input_span(&items[0], 0U),
                input_span(&items[0], 1U),
                shexp_sp,
            };
            size_t n_gr = 3U;
            if (has_bias) gate_reads[n_gr++] = input_span(&items[0], 2U);
            if (consumed == 4U) gate_reads[n_gr++] = res_sp;

            const vk_device_span s0_write = output_span(&items[comb_idx], 0U);
            const bool s0_streams_disjoint = independent(gate_reads, n_gr, &s0_write, 1U);
            bool out_inj_disjoint = true;
            if (mreg->raw.attr.stream_mix.has_inject) {
                const vk_device_span oi_sp = output_span(&items[mix_idx], 1U);
                out_inj_disjoint =
                    independent(gate_reads, n_gr, &oi_sp, 1U) &&
                    !overlap(oi_sp, input_span(&items[comb_idx], 0U)) &&
                    !overlap(oi_sp, input_span(&items[comb_idx], 2U)) &&
                    !overlap(oi_sp, input_span(&items[mix_idx], 1U));
            }
            const vk_stream_mix_gate_info ginfo = {
                .x = x_bda,
                .w = w_bda,
                .bias = has_bias ? b_bda : 0ULL,
                .shexp = shexp_bda,
                .res = res_bda,
                .k_dim = k_dim,
                .x_stride = (uint32_t)lin->inputs[0].strides[0],
                .w_fmt = w_fmt,
                .act_kind = act_kind,
                .total_consumed = total_fused,
                .alpha = alpha_res,
                .beta_scale = gate_scale * beta_gated,
                .has_bias = has_bias,
                .s0_streams_disjoint = s0_streams_disjoint,
                .out_inj_disjoint = out_inj_disjoint,
            };
            memset(out, 0, sizeof(*out));
            if (velri_vk_encode_stream_mix_gated(dev, &items[mix_idx], &items[comb_idx], &ginfo,
                                                 allow_splitk, splitk_bda, splitk_cap, args_w,
                                                 out) == VELRI_OK) {
                return true;
            }
            if (args_w && args_w->failed) {
                return false;
            }
        }
    }

    if (consumed == 3U) {
        if (!output_is_dead_from(&items[0], 0U, items, count, 3U) ||
            !output_is_dead_from(&items[1], 0U, items, count, 3U)) {
            return false;
        }
        /* For 3-item path, x is read completely before wg_reduce_sum barrier, so rows==1 allows
         * out_y to reuse dead x scratch; shexp==ax_y in-place is also safe at matching indices. */
        vk_device_span r3[4] = {input_span(&items[0], 1U)};
        size_t nr3 = 1U;
        if (rows > 1U) r3[nr3++] = input_span(&items[0], 0U);
        if (has_bias) r3[nr3++] = input_span(&items[0], 2U);
        if (shexp_bda != ax_y) r3[nr3++] = input_span(&items[2], 0U);
        if (!independent(r3, nr3, &sp_out, 1U)) {
            return false;
        }
    }

    const vk_fused_gated_residual_args args = {
        .x = x_bda,
        .w = w_bda,
        .bias = has_bias ? b_bda : x_bda,
        .shexp = shexp_bda,
        .res = res_bda,
        .out_y = out_y,
        .rows = rows,
        .k_dim = k_dim,
        .d_dim = d_dim,
        .x_stride = (uint32_t)lin->inputs[0].strides[0],
        .w_fmt = w_fmt,
        .act_kind = act_kind,
        .alpha = alpha_res,
        .beta = beta_gated,
        .gate_scale = gate_scale,
        .has_bias = has_bias ? 1U : 0U,
    };
    return finish_fused_stage(out, pipe, &args, sizeof(args), 1U, rows, consumed, false);
}

/* Fuse dense LINEAR(m<=512, rows<=8, F32/F16/BF16 W) -> TOPK(k<=32, static) into a single
 * self-resetting atomic Wave32 pass (e.g. MoE router + expert selection). */
static bool try_fuse_linear_topk(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint64_t ctr_bda, size_t ctr_cap,
                                 vk_encoded_dispatch *out) {
    if (count < 2U || dev->subgroup_size != 32U || ctr_bda == 0ULL ||
        !velri_submit_item_header_valid(&items[1]) ||
        !item_is_op(&items[0], VELRI_OP_LINEAR) || !item_is_op(&items[1], VELRI_OP_TOPK)) {
        return false;
    }
    const velri_resolved_op *lin = items[0].op;
    const velri_resolved_op *tk = items[1].op;

    uint32_t w_fmt = 0U, elem_bytes = 0U, rows = 0U;
    if (!dense_linear_w_fmt(&lin->raw.attr.linear.desc, &w_fmt, &elem_bytes) ||
        (lin->num_inputs > 3U && lin->input_present[3]) ||
        (lin->num_inputs > 4U && lin->input_present[4]) ||
        lin->inputs[0].dtype != VELRI_DTYPE_F32 || lin->outputs[0].dtype != VELRI_DTYPE_F32 ||
        lin->inputs[0].rank != 2U || lin->outputs[0].rank != 2U ||
        lin->inputs[0].strides[1] != 1U || lin->outputs[0].strides[1] != 1U ||
        velri_op_active_rows(lin, items[0].params, &rows) != VELRI_OK ||
        rows == 0U || rows > 8U || rows > dev->max_wg_count[1] ||
        (size_t)rows * sizeof(uint32_t) > ctr_cap) {
        return false;
    }
    const uint32_t m = (uint32_t)lin->inputs[1].dims[0];
    const uint32_t k_dim = (uint32_t)lin->inputs[0].dims[1];
    const uint32_t x_stride = (uint32_t)lin->inputs[0].strides[0];
    const uint32_t w_stride = (uint32_t)lin->inputs[1].strides[0];
    const uint32_t l_stride = (uint32_t)lin->outputs[0].strides[0];
    const uint32_t k_align = (w_fmt == 0U) ? 3U : 7U;
    if (m == 0U || m > 512U || k_dim == 0U || (k_dim & k_align) != 0U ||
        (x_stride & 3U) != 0U || (((size_t)w_stride * (size_t)elem_bytes) & 15U) != 0U) {
        return false;
    }
    const bool has_bias = (lin->num_inputs > 2U && lin->input_present[2]);
    uint64_t x_bda = 0ULL, w_bda = 0ULL, b_bda = 0ULL, logits_bda = 0ULL;
    if (!item_in_bda(&items[0], 0U, &x_bda) || !item_in_bda(&items[0], 1U, &w_bda) ||
        !item_out_bda(&items[0], 0U, &logits_bda) ||
        (has_bias && !item_in_bda(&items[0], 2U, &b_bda)) ||
        ((x_bda | w_bda) & 15ULL) != 0ULL) {
        return false;
    }

    uint32_t tk_rows = 0U;
    uint64_t tk_in = 0ULL, tk_idx = 0ULL, tk_val = 0ULL;
    if (tk->inputs[0].dtype != VELRI_DTYPE_F32 || tk->outputs[0].dtype != VELRI_DTYPE_I32 ||
        tk->outputs[1].dtype != VELRI_DTYPE_F32 || tk->inputs[0].rank != 2U ||
        tk->inputs[0].dims[1] != m || tk->inputs[0].strides[1] != 1U ||
        tk->inputs[0].strides[0] != l_stride || tk->raw.attr.topk.dynamic_kv ||
        tk->raw.attr.topk.k == 0U || tk->raw.attr.topk.k > 32U ||
        velri_op_active_rows(tk, items[1].params, &tk_rows) != VELRI_OK || tk_rows != rows ||
        !item_in_bda(&items[1], 0U, &tk_in) || tk_in != logits_bda ||
        !item_out_bda(&items[1], 0U, &tk_idx) || !item_out_bda(&items[1], 1U, &tk_val)) {
        return false;
    }

    const vk_device_span reads[3] = {
        active_item_input_span(&items[0], 0U),
        input_span(&items[0], 1U),
        has_bias ? input_span(&items[0], 2U) : (vk_device_span){0},
    };
    const uint32_t nr = has_bias ? 3U : 2U;
    const vk_device_span sp_logits = active_item_output_span(&items[0], 0U, false);
    const vk_device_span tk_outs[2] = {
        active_item_output_span(&items[1], 0U, false),
        active_item_output_span(&items[1], 1U, false),
    };
    const vk_device_span all_outs[3] = {
        sp_logits,
        tk_outs[0],
        tk_outs[1],
    };
    if (!independent(reads, nr, all_outs, 3U) || !independent(&sp_logits, 1U, tk_outs, 2U)) {
        return false;
    }

    const bool use_f16_256 = (w_fmt == 1U && m <= 256U && tk->raw.attr.topk.k <= 8U);
    VkPipeline pipe = use_f16_256 ? velri_vk_load_pipe(dev, PIPE_FUSED_LINEAR_TOPK_F16_256)
                                  : VK_NULL_HANDLE;
    if (!pipe) {
        pipe = velri_vk_load_pipe(dev, PIPE_FUSED_LINEAR_TOPK_F32);
    }
    const uint32_t gx = velri_div_ceil_u32(m, 4U);
    if (!pipe || gx > dev->max_wg_count[0]) {
        return false;
    }
    const vk_fused_linear_topk_args args = {
        .x = x_bda,
        .w = w_bda,
        .bias = has_bias ? b_bda : 0ULL,
        .logits = logits_bda,
        .indices = tk_idx,
        .values = tk_val,
        .counters = ctr_bda,
        .rows = rows,
        .m = m,
        .k_dim = k_dim,
        .topk = tk->raw.attr.topk.k,
        .x_stride = x_stride,
        .w_stride = w_stride,
        .logits_stride = l_stride,
        .idx_stride = (uint32_t)tk->outputs[0].strides[0],
        .val_stride = (uint32_t)tk->outputs[1].strides[0],
        .w_fmt = w_fmt,
        .flags = has_bias ? 1U : 0U,
        .pre_act = (uint32_t)tk->raw.attr.topk.pre_act,
        .renormalize = tk->raw.attr.topk.renormalize ? 1U : 0U,
        .pad = 0U,
    };
    if (!finish_fused_stage(out, pipe, &args, sizeof(args), gx, rows, 2U, false)) {
        return false;
    }
    out->wave_safe_fused = true;
    out->uses_counters = true;
    return true;
}

/* Fuse per-head F32 RMSNORM + ROPE / ROPE_QK [+ SLICE_WRITE] into a single 1-WG-per-head pass:
 *   1. RMSNORM(Q) + RMSNORM(K) + ROPE_QK(Q, K)
 *   2. RMSNORM(X) + ROPE(X) [+ SLICE_WRITE(cache)]
 * Supports arbitrary T >= 1 (decode & prefill), partial rotary_dim, HALF/INTERLEAVED, unit_offset,
 * dynamic step_params capture, ring_wrap, stride_div, and F32/F16 KV caches. */
typedef struct {
    uint64_t x, w, y;
    uint32_t nt, nh, hd, tok_sx, head_sx, tok_sy, head_sy, w_gs;
    float eps;
    bool has_w, uoff;
    vk_device_span sp_x, sp_w, sp_y;
} vk_head_rms_info;

static bool parse_head_rms_f32(const velri_submit_item *it, vk_head_rms_info *out) {
    if (!item_is_op(it, VELRI_OP_RMSNORM)) return false;
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].dtype != VELRI_DTYPE_F32 || op->outputs[0].dtype != VELRI_DTYPE_F32) {
        return false;
    }
    const bool has_w = (op->num_inputs > 1U && op->input_present[1]);
    if (has_w && op->inputs[1].dtype != VELRI_DTYPE_F32) return false;
    uint32_t nt = 0U;
    if (velri_op_active_rows(op, it->params, &nt) != VELRI_OK || nt == 0U) return false;

    const bool is_3d = (op->inputs[0].rank == 3U);
    if (!is_3d && op->inputs[0].rank != 2U) return false;
    if (op->outputs[0].rank != op->inputs[0].rank) return false;
    if (op->inputs[0].strides[op->inputs[0].rank - 1U] != 1U ||
        op->outputs[0].strides[op->outputs[0].rank - 1U] != 1U) {
        return false;
    }

    uint32_t nh = 1U, hd = 0U, tok_sx = 0U, head_sx = 0U, tok_sy = 0U, head_sy = 0U, w_gs = 0U;
    if (is_3d) {
        nh = (uint32_t)op->inputs[0].dims[1];
        hd = (uint32_t)op->inputs[0].dims[2];
        tok_sx = (uint32_t)op->inputs[0].strides[0];
        head_sx = (uint32_t)op->inputs[0].strides[1];
        tok_sy = (uint32_t)op->outputs[0].strides[0];
        head_sy = (uint32_t)op->outputs[0].strides[1];
    } else {
        const uint32_t ng =
            (op->raw.attr.rmsnorm.num_groups > 1U) ? op->raw.attr.rmsnorm.num_groups : 1U;
        if (op->inputs[0].dims[1] % ng != 0U) return false;
        nh = ng;
        hd = (uint32_t)(op->inputs[0].dims[1] / ng);
        tok_sx = (uint32_t)op->inputs[0].strides[0];
        head_sx = hd;
        tok_sy = (uint32_t)op->outputs[0].strides[0];
        head_sy = hd;
        if (has_w && ng > 1U && op->inputs[1].dims[0] == op->inputs[0].dims[1]) {
            w_gs = hd;
        }
    }
    if (nh == 0U || hd == 0U || hd > 512U || (hd & 1U) != 0U) return false;

    uint64_t xb = 0ULL, wb = 0ULL, yb = 0ULL;
    if (!item_in_bda(it, 0U, &xb) || !item_out_bda(it, 0U, &yb) ||
        (has_w && !item_in_bda(it, 1U, &wb))) {
        return false;
    }
    *out = (vk_head_rms_info){
        .x = xb, .w = wb, .y = yb, .nt = nt, .nh = nh, .hd = hd,
        .tok_sx = tok_sx, .head_sx = head_sx, .tok_sy = tok_sy, .head_sy = head_sy, .w_gs = w_gs,
        .eps = op->raw.attr.rmsnorm.eps, .has_w = has_w, .uoff = op->raw.attr.rmsnorm.unit_offset,
        .sp_x = active_item_input_span(it, 0U),
        .sp_w = has_w ? input_span(it, 1U) : (vk_device_span){0},
        .sp_y = active_item_output_span(it, 0U, false),
    };
    return true;
}

static inline bool qk_inplace_or_disjoint(uint64_t out_bda, vk_device_span sp_out, uint64_t in_bda,
                                          vk_device_span sp_in, uint32_t nt, uint32_t nh,
                                          uint32_t tok_sy, uint32_t head_sy, uint32_t tok_sx,
                                          uint32_t head_sx) {
    if (!overlap(sp_out, sp_in)) return true;
    return out_bda == in_bda && (nt <= 1U || tok_sy == tok_sx) && (nh <= 1U || head_sy == head_sx);
}

static bool qsa_idx_elided_read_in_window(const velri_submit_item *items, uint32_t producer,
                                          vk_device_span sp) {
    if (sp.bytes == 0U) return true;
    for (uint32_t j = producer + 1U; j < 6U; ++j) {
        for (uint32_t k = 0U; k < items[j].num_inputs; ++k) {
            if (!velri_submit_item_input_present(&items[j], k)) continue;
            /* Skip internal fused wires whose producer (j - 1) 100% overwrites them. */
            if (k == 0U && (j == 1U || j == 3U || j == 4U || j == 5U)) continue;
            const vk_device_span isp = active_item_input_span(&items[j], k);
            if (isp.bytes == 0U || overlap(sp, isp)) return true;
        }
    }
    return false;
}

static bool try_fuse_qsa_idx_qk_prep(velri_backend_device *dev, const velri_submit_item *items,
                                     uint32_t count, uint32_t max_consume,
                                     uint64_t step_params_bda, vk_arg_writer *args_w,
                                     vk_encoded_dispatch *out) {
    if (!args_w || max_consume < 6U || count < 6U || dev->subgroup_size != 32U) return false;
    for (uint32_t j = 1U; j < 6U; ++j) {
        if (!velri_submit_item_header_valid(&items[j])) return false;
    }
    if (!item_is_op(&items[0], VELRI_OP_RMSNORM) || !item_is_op(&items[1], VELRI_OP_ROPE) ||
        !item_is_op(&items[2], VELRI_OP_CONV1D) || !item_is_op(&items[3], VELRI_OP_RMSNORM) ||
        !item_is_op(&items[4], VELRI_OP_ROPE) || !item_is_op(&items[5], VELRI_OP_SLICE_WRITE)) {
        return false;
    }

    /* 1. Q RMSNorm + RoPE (T=1, hd <= 256). */
    vk_head_rms_info rq;
    if (!parse_head_rms_f32(&items[0], &rq) || rq.nt != 1U || rq.hd > 256U ||
        rq.nh + 1U > dev->max_wg_count[0]) {
        return false;
    }
    const velri_resolved_op *q_rope = items[1].op;
    uint32_t q_nt = 0U, q_pos = 0U;
    uint64_t q_ri = 0ULL, q_cb = 0ULL, q_sb = 0ULL, q_ro = 0ULL;
    const uint32_t q_rdim = (uint32_t)q_rope->raw.attr.rope.rotary_dim;
    if (q_rope->inputs[0].dtype != VELRI_DTYPE_F32 ||
        q_rope->outputs[0].dtype != VELRI_DTYPE_F32 || q_rope->inputs[0].rank != 3U ||
        q_rope->outputs[0].rank != 3U || q_rope->inputs[0].strides[2] != 1U ||
        q_rope->outputs[0].strides[2] != 1U ||
        velri_op_resolve_rope_step(q_rope, items[1].params, &q_nt, &q_pos) != VELRI_OK ||
        q_nt != 1U || q_rdim == 0U || (q_rdim & 1U) != 0U || q_rdim > rq.hd ||
        q_rope->inputs[0].dims[1] != rq.nh || q_rope->inputs[0].dims[2] != rq.hd ||
        (step_params_bda == 0ULL &&
         !rope_bounds_ok(&q_rope->inputs[1], &q_rope->inputs[2], q_rdim >> 1U, q_pos, 1U,
                         q_rope->raw.attr.rope.freq_mode)) ||
        !item_in_bda(&items[1], 0U, &q_ri) || !item_in_bda(&items[1], 1U, &q_cb) ||
        !item_in_bda(&items[1], 2U, &q_sb) || !item_out_bda(&items[1], 0U, &q_ro) ||
        q_ri != rq.y || (rq.nh > 1U && q_rope->inputs[0].strides[1] != rq.head_sy)) {
        return false;
    }
    const uint32_t q_hsy = (uint32_t)q_rope->outputs[0].strides[1];

    /* 2. K Conv1D (T=1, channels == hd, 1 <= ksize <= 4, dilation == 1). */
    const velri_resolved_op *kc = items[2].op;
    uint32_t kc_t = 0U;
    const uint32_t ksize = kc->raw.attr.conv1d.kernel_size;
    const velri_dtype cw_dt = kc->inputs[1].dtype;
    if (kc->inputs[0].dtype != VELRI_DTYPE_F32 || kc->outputs[0].dtype != VELRI_DTYPE_F32 ||
        (cw_dt != VELRI_DTYPE_F32 && cw_dt != VELRI_DTYPE_F16 && cw_dt != VELRI_DTYPE_BF16) ||
        kc->inputs[0].rank != 2U || kc->outputs[0].rank != 2U ||
        kc->inputs[0].strides[1] != 1U || kc->outputs[0].strides[1] != 1U ||
        kc->inputs[0].dims[1] != rq.hd || kc->outputs[0].dims[1] != rq.hd ||
        ksize < 1U || ksize > 4U || kc->raw.attr.conv1d.dilation != 1U ||
        velri_op_active_rows(kc, items[2].params, &kc_t) != VELRI_OK || kc_t != 1U) {
        return false;
    }
    const bool has_state = (kc->num_inputs > 2U && kc->input_present[2] && kc->num_outputs > 1U);
    if (has_state && (kc->inputs[2].dtype != VELRI_DTYPE_F32 ||
                      kc->outputs[1].dtype != VELRI_DTYPE_F32 ||
                      kc->inputs[2].strides[1] != 1U || kc->outputs[1].strides[1] != 1U)) {
        return false;
    }
    uint64_t k_raw = 0ULL, cw_bda = 0ULL, kc_out = 0ULL, csi = 0ULL, cso = 0ULL;
    if (!item_in_bda(&items[2], 0U, &k_raw) || !item_in_bda(&items[2], 1U, &cw_bda) ||
        !item_out_bda(&items[2], 0U, &kc_out)) {
        return false;
    }
    if (has_state && (!item_in_bda(&items[2], 2U, &csi) || !item_out_bda(&items[2], 1U, &cso))) {
        return false;
    }
    const size_t cw_stride = kc->inputs[1].strides[0];
    if (rq.hd < 1U || ksize < 1U || cw_stride > (size_t)UINT32_MAX ||
        (cw_dt != VELRI_DTYPE_F32 &&
         (((cw_bda & 3ULL) != 0ULL) ||
          (((((uint64_t)rq.hd - 1ULL) * (uint64_t)cw_stride + (uint64_t)ksize) & 1ULL) != 0ULL)))) {
        return false;
    }

    /* 3. K RMSNorm (T=1, nh=1, hd == rq.hd, input == kc_out). */
    vk_head_rms_info rk;
    if (!parse_head_rms_f32(&items[3], &rk) || rk.nt != 1U || rk.nh != 1U || rk.hd != rq.hd ||
        rk.x != kc_out) {
        return false;
    }

    /* 4. K RoPE (T=1, nh=1, hd == rq.hd, input == rk.y). */
    const velri_resolved_op *k_rope = items[4].op;
    uint32_t k_nt = 0U, k_pos = 0U;
    uint64_t k_ri = 0ULL, k_cb = 0ULL, k_sb = 0ULL, k_ro = 0ULL;
    const uint32_t k_rdim = (uint32_t)k_rope->raw.attr.rope.rotary_dim;
    if (k_rope->inputs[0].dtype != VELRI_DTYPE_F32 ||
        k_rope->outputs[0].dtype != VELRI_DTYPE_F32 || k_rope->inputs[0].rank != 3U ||
        k_rope->outputs[0].rank != 3U || k_rope->inputs[0].strides[2] != 1U ||
        k_rope->outputs[0].strides[2] != 1U ||
        velri_op_resolve_rope_step(k_rope, items[4].params, &k_nt, &k_pos) != VELRI_OK ||
        k_nt != 1U || k_rdim == 0U || (k_rdim & 1U) != 0U || k_rdim > rq.hd ||
        k_rope->inputs[0].dims[1] != 1U || k_rope->inputs[0].dims[2] != rq.hd ||
        (step_params_bda == 0ULL &&
         !rope_bounds_ok(&k_rope->inputs[1], &k_rope->inputs[2], k_rdim >> 1U, k_pos, 1U,
                         k_rope->raw.attr.rope.freq_mode)) ||
        !item_in_bda(&items[4], 0U, &k_ri) || !item_in_bda(&items[4], 1U, &k_cb) ||
        !item_in_bda(&items[4], 2U, &k_sb) || !item_out_bda(&items[4], 0U, &k_ro) ||
        k_ri != rk.y) {
        return false;
    }

    /* 5. K SliceWrite (T=1, nh=1, hd == rq.hd, input == k_ro -> k_pool). */
    const velri_resolved_op *sw = items[5].op;
    uint32_t sw_t = 0U, sw_kvp = 0U;
    uint64_t sw_in = 0ULL, sw_out = 0ULL;
    const bool sw_f16 = (sw->outputs[0].dtype == VELRI_DTYPE_F16);
    const bool in_shape_ok =
        (sw->inputs[0].rank == 3U && sw->inputs[0].dims[1] == 1U &&
         sw->inputs[0].dims[2] == rq.hd && sw->inputs[0].strides[2] == 1U) ||
        (sw->inputs[0].rank == 2U && sw->inputs[0].dims[1] == rq.hd &&
         sw->inputs[0].strides[1] == 1U);
    if ((sw->outputs[0].dtype != VELRI_DTYPE_F32 && !sw_f16) ||
        sw->inputs[0].dtype != VELRI_DTYPE_F32 || sw->outputs[0].rank != 3U ||
        sw->outputs[0].dims[1] != 1U || sw->outputs[0].dims[2] != rq.hd ||
        sw->outputs[0].strides[2] != 1U || !in_shape_ok ||
        velri_op_resolve_kv_window(sw, items[5].params, velri_op_kv_logical_max_ctx(sw), &sw_t,
                                   &sw_kvp, nullptr) != VELRI_OK ||
        sw_t != 1U || !item_in_bda(&items[5], 0U, &sw_in) || sw_in != k_ro ||
        !item_out_bda(&items[5], 0U, &sw_out)) {
        return false;
    }

    /* 6. Deadness & full cross-aliasing verification. */
    const bool k_ro_dead = output_is_dead_from(&items[4], 0U, items, count, 6U);
    const uint64_t eff_k_out = k_ro_dead ? 0ULL : k_ro;
    const vk_device_span sp_kco = active_item_output_span(&items[2], 0U, false);
    if ((q_ro != rq.y && (qsa_idx_elided_read_in_window(items, 0U, rq.sp_y) ||
                          !output_is_dead_from(&items[0], 0U, items, count, 6U))) ||
        (eff_k_out != kc_out && (qsa_idx_elided_read_in_window(items, 2U, sp_kco) ||
                                 !output_is_dead_from(&items[2], 0U, items, count, 6U))) ||
        (eff_k_out != rk.y && (qsa_idx_elided_read_in_window(items, 3U, rk.sp_y) ||
                               !output_is_dead_from(&items[3], 0U, items, count, 6U)))) {
        return false;
    }

    const vk_device_span sp_qo = active_item_output_span(&items[1], 0U, false);
    const vk_device_span sp_qcos = input_span(&items[1], 1U);
    const vk_device_span sp_qsin = input_span(&items[1], 2U);
    const vk_device_span sp_kraw = active_item_input_span(&items[2], 0U);
    const vk_device_span sp_cw = input_span(&items[2], 1U);
    const vk_device_span sp_csi = has_state ? input_span(&items[2], 2U) : (vk_device_span){0};
    const vk_device_span sp_cso = has_state ? output_span(&items[2], 1U) : (vk_device_span){0};
    const vk_device_span sp_kcos = input_span(&items[4], 1U);
    const vk_device_span sp_ksin = input_span(&items[4], 2U);
    const vk_device_span sp_kro =
        (eff_k_out != 0ULL) ? active_item_output_span(&items[4], 0U, false) : (vk_device_span){0};
    const vk_device_span sp_pool = output_span(&items[5], 0U);

    if (!qk_inplace_or_disjoint(q_ro, sp_qo, rq.x, rq.sp_x, 1U, rq.nh, 0U, q_hsy, 0U,
                                rq.head_sx) ||
        (rq.has_w && overlap(sp_qo, rq.sp_w)) || overlap(sp_qo, sp_qcos) ||
        overlap(sp_qo, sp_qsin) || overlap(sp_qo, sp_kraw) || overlap(sp_qo, sp_cw) ||
        (has_state && (overlap(sp_qo, sp_csi) || overlap(sp_qo, sp_cso))) ||
        (rk.has_w && overlap(sp_qo, rk.sp_w)) || overlap(sp_qo, sp_kcos) ||
        overlap(sp_qo, sp_ksin) || overlap(sp_qo, sp_pool) ||
        (eff_k_out != 0ULL && overlap(sp_qo, sp_kro))) {
        return false;
    }
    if (overlap(sp_pool, rq.sp_x) || (rq.has_w && overlap(sp_pool, rq.sp_w)) ||
        overlap(sp_pool, sp_qcos) || overlap(sp_pool, sp_qsin) || overlap(sp_pool, sp_kraw) ||
        overlap(sp_pool, sp_cw) ||
        (has_state && (overlap(sp_pool, sp_csi) || overlap(sp_pool, sp_cso))) ||
        (rk.has_w && overlap(sp_pool, rk.sp_w)) || overlap(sp_pool, sp_kcos) ||
        overlap(sp_pool, sp_ksin) || (eff_k_out != 0ULL && overlap(sp_pool, sp_kro))) {
        return false;
    }
    if (has_state) {
        const bool st_alias_ok =
            !overlap(sp_cso, sp_csi) ||
            (cso == csi && kc->outputs[1].strides[0] == kc->inputs[2].strides[0]);
        if (!st_alias_ok || overlap(sp_cso, rq.sp_x) || (rq.has_w && overlap(sp_cso, rq.sp_w)) ||
            overlap(sp_cso, sp_qcos) || overlap(sp_cso, sp_qsin) || overlap(sp_cso, sp_kraw) ||
            overlap(sp_cso, sp_cw) || (rk.has_w && overlap(sp_cso, rk.sp_w)) ||
            overlap(sp_cso, sp_kcos) || overlap(sp_cso, sp_ksin) ||
            (eff_k_out != 0ULL && overlap(sp_cso, sp_kro))) {
            return false;
        }
    }
    if (eff_k_out != 0ULL) {
        if ((overlap(sp_kro, sp_kraw) && eff_k_out != k_raw) || overlap(sp_kro, rq.sp_x) ||
            (rq.has_w && overlap(sp_kro, rq.sp_w)) || overlap(sp_kro, sp_qcos) ||
            overlap(sp_kro, sp_qsin) || overlap(sp_kro, sp_cw) ||
            (has_state && overlap(sp_kro, sp_csi)) || (rk.has_w && overlap(sp_kro, rk.sp_w)) ||
            overlap(sp_kro, sp_kcos) || overlap(sp_kro, sp_ksin)) {
            return false;
        }
    }

    VkPipeline pipe = velri_vk_load_pipe(
        dev, sw_f16 ? PIPE_QSA_IDX_QK_PREP_F16KV : PIPE_QSA_IDX_QK_PREP_F32);
    if (!pipe) return false;

    uint64_t slab_bda = 0ULL;
    vk_qsa_idx_qk_prep_slab *sa = (vk_qsa_idx_qk_prep_slab *)velri_vk_arg_writer_alloc(
        args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;

    const uint32_t sdiv =
        (sw->raw.attr.slice_write.stride_div > 1U) ? sw->raw.attr.slice_write.stride_div : 1U;
    *sa = (vk_qsa_idx_qk_prep_slab){
        .q_in = rq.x,
        .q_w = rq.w,
        .q_out = q_ro,
        .q_cos = q_cb,
        .q_sin = q_sb,
        .k_raw = k_raw,
        .cw = cw_bda,
        .state_in = has_state ? csi : 0ULL,
        .state_out = has_state ? cso : 0ULL,
        .k_w = rk.w,
        .k_out = eff_k_out,
        .k_cos = k_cb,
        .k_sin = k_sb,
        .k_pool = sw_out,
        .step_params = step_params_bda,
        .n_q_heads = rq.nh,
        .head_dim = rq.hd,
        .q_rotary_dim = q_rdim,
        .k_rotary_dim = k_rdim,
        .q_pos_offset = q_pos,
        .k_pos_offset = k_pos,
        .kv_pos = sw_kvp,
        .max_ctx = (uint32_t)sw->outputs[0].dims[0],
        .q_head_sx = rq.head_sx,
        .q_head_sy = q_hsy,
        .q_w_gs = rq.w_gs,
        .cw_stride = (uint32_t)cw_stride,
        .cw_fmt = (cw_dt == VELRI_DTYPE_F32) ? 0U : ((cw_dt == VELRI_DTYPE_F16) ? 1U : 2U),
        .si_stride = has_state ? (uint32_t)kc->inputs[2].strides[0] : 0U,
        .so_stride = has_state ? (uint32_t)kc->outputs[1].strides[0] : 0U,
        .kernel_size = ksize,
        .pool_row_stride = (uint32_t)sw->outputs[0].strides[0],
        .stride_div = sdiv,
        .flags = ((q_rope->raw.attr.rope.mode == VELRI_ROPE_INTERLEAVED) ? 1U : 0U) |
                 (rq.has_w ? 2U : 0U) | (rq.uoff ? 4U : 0U) |
                 ((k_rope->raw.attr.rope.mode == VELRI_ROPE_INTERLEAVED) ? 8U : 0U) |
                 (rk.has_w ? 16U : 0U) | (rk.uoff ? 32U : 0U) |
                 (sw->raw.attr.slice_write.ring_wrap ? 64U : 0U) |
                 (q_rope->raw.attr.rope.freq_mode ? 128U : 0U) |
                 (k_rope->raw.attr.rope.freq_mode ? 256U : 0U),
        .eps_q = rq.eps,
        .eps_k = rk.eps,
        .pad = 0U,
    };
    const uint32_t gx = rq.nh + 1U;
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    if (!finish_fused_stage(out, pipe, &push, sizeof(push), gx, 1U, 6U, false)) return false;
    out->wave_safe_fused = true;
    return true;
}

static bool try_fuse_qk_norm_rope(velri_backend_device *dev, const velri_submit_item *items,
                                  uint32_t count, uint32_t max_consume, uint64_t step_params_bda,
                                  vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    if (!args_w || max_consume < 2U || count < 2U || !velri_submit_item_header_valid(&items[1])) {
        return false;
    }
    vk_head_rms_info rq;
    if (!parse_head_rms_f32(&items[0], &rq)) return false;

    /* Pattern 1: RMSNORM(Q) + RMSNORM(K) + ROPE_QK(Q, K). */
    if (max_consume >= 3U && count >= 3U && velri_submit_item_header_valid(&items[2]) &&
        item_is_op(&items[1], VELRI_OP_RMSNORM) &&
        item_is_region(&items[2], VELRI_REGION_ROPE_QK)) {
        vk_head_rms_info rk;
        const velri_resolved_region *rr = items[2].region;
        uint32_t nt = 0U, pos = 0U;
        uint64_t qi = 0ULL, ki = 0ULL, cb = 0ULL, sb = 0ULL, qo = 0ULL, ko = 0ULL;
        const uint32_t rdim = rr->raw.attr.rope_qk.rotary_dim;
        if (parse_head_rms_f32(&items[1], &rk) && rk.nt == rq.nt && rk.hd == rq.hd &&
            rr->inputs[0].dtype == VELRI_DTYPE_F32 && rr->inputs[1].dtype == VELRI_DTYPE_F32 &&
            rr->outputs[0].dtype == VELRI_DTYPE_F32 && rr->outputs[1].dtype == VELRI_DTYPE_F32 &&
            rr->inputs[0].rank == 3U && rr->inputs[1].rank == 3U &&
            rr->outputs[0].rank == 3U && rr->outputs[1].rank == 3U &&
            rr->inputs[0].strides[2] == 1U && rr->inputs[1].strides[2] == 1U &&
            rr->outputs[0].strides[2] == 1U && rr->outputs[1].strides[2] == 1U &&
            velri_region_active_rows(rr, items[2].params, &nt) == VELRI_OK && nt == rq.nt &&
            velri_op_resolve_pos_offset(rr->raw.attr.rope_qk.pos_offset, items[2].params, &pos) ==
                VELRI_OK &&
            rdim > 0U && (rdim & 1U) == 0U && rdim <= rq.hd &&
            rr->inputs[0].dims[1] == rq.nh && rr->inputs[0].dims[2] == rq.hd &&
            rr->inputs[1].dims[1] == rk.nh && rr->inputs[1].dims[2] == rk.hd &&
            (step_params_bda != 0ULL ||
             rope_bounds_ok(&rr->inputs[2], &rr->inputs[3], rdim >> 1U, pos, nt,
                            rr->raw.attr.rope_qk.freq_mode)) &&
            item_in_bda(&items[2], 0U, &qi) && item_in_bda(&items[2], 1U, &ki) &&
            item_in_bda(&items[2], 2U, &cb) && item_in_bda(&items[2], 3U, &sb) &&
            item_out_bda(&items[2], 0U, &qo) && item_out_bda(&items[2], 1U, &ko) &&
            qi == rq.y && ki == rk.y &&
            (nt <= 1U || rr->inputs[0].strides[0] == rq.tok_sy) &&
            (rq.nh <= 1U || rr->inputs[0].strides[1] == rq.head_sy) &&
            (nt <= 1U || rr->inputs[1].strides[0] == rk.tok_sy) &&
            (rk.nh <= 1U || rr->inputs[1].strides[1] == rk.head_sy)) {
            const uint32_t q_tsy = (uint32_t)rr->outputs[0].strides[0];
            const uint32_t q_hsy = (uint32_t)rr->outputs[0].strides[1];
            const uint32_t k_tsy = (uint32_t)rr->outputs[1].strides[0];
            const uint32_t k_hsy = (uint32_t)rr->outputs[1].strides[1];
            const vk_device_span sp_qo = active_item_output_span(&items[2], 0U, false);
            const vk_device_span sp_ko = active_item_output_span(&items[2], 1U, false);
            const vk_device_span sp_cos = input_span(&items[2], 2U);
            const vk_device_span sp_sin = input_span(&items[2], 3U);

            const bool q_ok =
                qk_inplace_or_disjoint(qo, sp_qo, rq.x, rq.sp_x, nt, rq.nh, q_tsy, q_hsy,
                                       rq.tok_sx, rq.head_sx) &&
                !overlap(sp_qo, rk.sp_x) && !overlap(sp_qo, sp_ko) && !overlap(sp_qo, sp_cos) &&
                !overlap(sp_qo, sp_sin) && (!rq.has_w || !overlap(sp_qo, rq.sp_w)) &&
                (!rk.has_w || !overlap(sp_qo, rk.sp_w)) &&
                (qo == rq.y || output_is_dead_from(&items[0], 0U, items, count, 3U));
            const bool k_ok =
                qk_inplace_or_disjoint(ko, sp_ko, rk.x, rk.sp_x, nt, rk.nh, k_tsy, k_hsy,
                                       rk.tok_sx, rk.head_sx) &&
                !overlap(sp_ko, rq.sp_x) && !overlap(sp_ko, sp_cos) && !overlap(sp_ko, sp_sin) &&
                (!rq.has_w || !overlap(sp_ko, rq.sp_w)) &&
                (!rk.has_w || !overlap(sp_ko, rk.sp_w)) &&
                (ko == rk.y || output_is_dead_from(&items[1], 0U, items, count, 3U));
            const uint32_t gx = rq.nh + rk.nh;
            VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_FUSED_QK_NORM_ROPE_F32);
            if (q_ok && k_ok && pipe && gx <= dev->max_wg_count[0] && nt <= dev->max_wg_count[1]) {
                uint64_t slab_bda = 0ULL;
                vk_fused_qk_norm_rope_slab *sa = (vk_fused_qk_norm_rope_slab *)
                    velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
                if (!sa) return false;
                *sa = (vk_fused_qk_norm_rope_slab){
                    .q_in = rq.x, .q_w = rq.w, .q_out = qo,
                    .k_in = rk.x, .k_w = rk.w, .k_out = ko,
                    .cos_tbl = cb, .sin_tbl = sb, .step_params = step_params_bda,
                    .n_tokens = nt, .n_q_heads = rq.nh, .n_k_heads = rk.nh,
                    .head_dim = rq.hd, .rotary_dim = rdim, .pos_offset = pos,
                    .kv_pos = 0U, .max_ctx = 0U,
                    .q_tok_sx = rq.tok_sx, .q_head_sx = rq.head_sx,
                    .q_tok_sy = q_tsy, .q_head_sy = q_hsy, .q_w_gs = rq.w_gs,
                    .k_tok_sx = rk.tok_sx, .k_head_sx = rk.head_sx,
                    .k_tok_sy = k_tsy, .k_head_sy = k_hsy, .k_w_gs = rk.w_gs,
                    .flags = ((rr->raw.attr.rope_qk.mode == VELRI_ROPE_INTERLEAVED) ? 1U : 0U) |
                             (rq.has_w ? 2U : 0U) | (rq.uoff ? 4U : 0U) |
                             (rk.has_w ? 8U : 0U) | (rk.uoff ? 16U : 0U) |
                             (rr->raw.attr.rope_qk.freq_mode ? 128U : 0U),
                    .stride_div = 1U, .eps_q = rq.eps, .eps_k = rk.eps,
                };
                vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
                if (!finish_fused_stage(out, pipe, &push, sizeof(push), gx, nt, 3U, false)) {
                    return false;
                }
                out->wave_safe_fused = true;
                return true;
            }
        }
    }

    /* Pattern 2 & 3: RMSNORM(X) + ROPE(X) [+ SLICE_WRITE(cache)]. */
    if (!item_is_op(&items[1], VELRI_OP_ROPE)) return false;
    const velri_resolved_op *rope = items[1].op;
    uint32_t nt = 0U, pos = 0U;
    uint64_t ri = 0ULL, cb = 0ULL, sb = 0ULL, ro = 0ULL;
    const uint32_t rdim = (uint32_t)rope->raw.attr.rope.rotary_dim;
    if (rope->inputs[0].dtype != VELRI_DTYPE_F32 || rope->outputs[0].dtype != VELRI_DTYPE_F32 ||
        rope->inputs[0].rank != 3U || rope->outputs[0].rank != 3U ||
        rope->inputs[0].strides[2] != 1U || rope->outputs[0].strides[2] != 1U ||
        velri_op_resolve_rope_step(rope, items[1].params, &nt, &pos) != VELRI_OK || nt != rq.nt ||
        rdim == 0U || (rdim & 1U) != 0U || rdim > rq.hd ||
        rope->inputs[0].dims[1] != rq.nh || rope->inputs[0].dims[2] != rq.hd ||
        (step_params_bda == 0ULL &&
         !rope_bounds_ok(&rope->inputs[1], &rope->inputs[2], rdim >> 1U, pos, nt,
                         rope->raw.attr.rope.freq_mode)) ||
        !item_in_bda(&items[1], 0U, &ri) || !item_in_bda(&items[1], 1U, &cb) ||
        !item_in_bda(&items[1], 2U, &sb) || !item_out_bda(&items[1], 0U, &ro) ||
        ri != rq.y || (nt > 1U && rope->inputs[0].strides[0] != rq.tok_sy) ||
        (rq.nh > 1U && rope->inputs[0].strides[1] != rq.head_sy)) {
        return false;
    }

    const uint32_t q_tsy = (uint32_t)rope->outputs[0].strides[0];
    const uint32_t q_hsy = (uint32_t)rope->outputs[0].strides[1];
    const vk_device_span sp_ro = active_item_output_span(&items[1], 0U, false);
    const vk_device_span sp_cos = input_span(&items[1], 1U);
    const vk_device_span sp_sin = input_span(&items[1], 2U);

    bool has_sw = false;
    bool sw_f16 = false;
    uint64_t cache_bda = 0ULL;
    uint32_t kv_pos = 0U, max_ctx = 0U, c_rs = 0U, c_hs = 0U, sdiv = 1U;
    bool ring_wrap = false;
    bool ro_dead_after_sw = false;
    if (max_consume >= 3U && count >= 3U && velri_submit_item_header_valid(&items[2]) &&
        item_is_op(&items[2], VELRI_OP_SLICE_WRITE)) {
        const velri_resolved_op *sw = items[2].op;
        uint32_t sw_t = 0U, sw_kvp = 0U;
        uint64_t sw_in = 0ULL, sw_out = 0ULL;
        const bool dt_ok = (sw->outputs[0].dtype == VELRI_DTYPE_F32 ||
                            sw->outputs[0].dtype == VELRI_DTYPE_F16);
        const bool in_shape_ok =
            (sw->inputs[0].rank == 3U && sw->inputs[0].dims[1] == rq.nh &&
             sw->inputs[0].dims[2] == rq.hd && sw->inputs[0].strides[2] == 1U &&
             (nt <= 1U || sw->inputs[0].strides[0] == q_tsy) &&
             (rq.nh <= 1U || sw->inputs[0].strides[1] == q_hsy)) ||
            (sw->inputs[0].rank == 2U && rq.nh == 1U && sw->inputs[0].dims[1] == rq.hd &&
             sw->inputs[0].strides[1] == 1U && (nt <= 1U || sw->inputs[0].strides[0] == q_tsy));
        if (dt_ok && sw->inputs[0].dtype == VELRI_DTYPE_F32 && sw->outputs[0].rank == 3U &&
            sw->outputs[0].dims[1] == rq.nh && sw->outputs[0].dims[2] == rq.hd &&
            sw->outputs[0].strides[2] == 1U && in_shape_ok &&
            velri_op_resolve_kv_window(sw, items[2].params, velri_op_kv_logical_max_ctx(sw), &sw_t,
                                       &sw_kvp, nullptr) == VELRI_OK &&
            sw_t == nt && item_in_bda(&items[2], 0U, &sw_in) && sw_in == ro &&
            item_out_bda(&items[2], 0U, &sw_out)) {
            const vk_device_span sp_cache = output_span(&items[2], 0U);
            if (!overlap(sp_cache, rq.sp_x) && (!rq.has_w || !overlap(sp_cache, rq.sp_w)) &&
                !overlap(sp_cache, sp_cos) && !overlap(sp_cache, sp_sin) &&
                !overlap(sp_cache, sp_ro)) {
                has_sw = true;
                sw_f16 = (sw->outputs[0].dtype == VELRI_DTYPE_F16);
                cache_bda = sw_out;
                kv_pos = sw_kvp;
                max_ctx = (uint32_t)sw->outputs[0].dims[0];
                c_rs = (uint32_t)sw->outputs[0].strides[0];
                c_hs = (uint32_t)sw->outputs[0].strides[1];
                sdiv = (sw->raw.attr.slice_write.stride_div > 1U)
                           ? sw->raw.attr.slice_write.stride_div
                           : 1U;
                ring_wrap = sw->raw.attr.slice_write.ring_wrap;
                ro_dead_after_sw = output_is_dead_from(&items[1], 0U, items, count, 3U);
            }
        }
    }

    const uint32_t consumed = has_sw ? 3U : 2U;
    const uint64_t eff_q_out = (has_sw && ro_dead_after_sw) ? 0ULL : ro;
    if (eff_q_out != 0ULL) {
        if (!qk_inplace_or_disjoint(eff_q_out, sp_ro, rq.x, rq.sp_x, nt, rq.nh, q_tsy, q_hsy,
                                    rq.tok_sx, rq.head_sx) ||
            !(!overlap(sp_ro, sp_cos) && !overlap(sp_ro, sp_sin) &&
              (!rq.has_w || !overlap(sp_ro, rq.sp_w)))) {
            return false;
        }
    }
    if ((eff_q_out == 0ULL || eff_q_out != rq.y) &&
        !output_is_dead_from(&items[0], 0U, items, count, consumed)) {
        return false;
    }

    VkPipeline pipe = velri_vk_load_pipe(
        dev, sw_f16 ? PIPE_FUSED_QK_NORM_ROPE_F16KV : PIPE_FUSED_QK_NORM_ROPE_F32);
    if (!pipe || rq.nh > dev->max_wg_count[0] || nt > dev->max_wg_count[1]) return false;

    uint64_t slab_bda = 0ULL;
    vk_fused_qk_norm_rope_slab *sa = (vk_fused_qk_norm_rope_slab *)velri_vk_arg_writer_alloc(
        args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;
    *sa = (vk_fused_qk_norm_rope_slab){
        .q_in = rq.x, .q_w = rq.w, .q_out = eff_q_out,
        .k_in = 0ULL, .k_w = 0ULL, .k_out = cache_bda,
        .cos_tbl = cb, .sin_tbl = sb, .step_params = step_params_bda,
        .n_tokens = nt, .n_q_heads = rq.nh, .n_k_heads = 0U,
        .head_dim = rq.hd, .rotary_dim = rdim, .pos_offset = pos,
        .kv_pos = kv_pos, .max_ctx = max_ctx,
        .q_tok_sx = rq.tok_sx, .q_head_sx = rq.head_sx,
        .q_tok_sy = q_tsy, .q_head_sy = q_hsy, .q_w_gs = rq.w_gs,
        .k_tok_sx = 0U, .k_head_sx = 0U,
        .k_tok_sy = c_rs, .k_head_sy = c_hs, .k_w_gs = 0U,
        .flags = ((rope->raw.attr.rope.mode == VELRI_ROPE_INTERLEAVED) ? 1U : 0U) |
                 (rq.has_w ? 2U : 0U) | (rq.uoff ? 4U : 0U) |
                 (has_sw ? 32U : 0U) | (ring_wrap ? 64U : 0U) |
                 (rope->raw.attr.rope.freq_mode ? 128U : 0U),
        .stride_div = sdiv, .eps_q = rq.eps, .eps_k = 0.0f,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = rq.nh, .pad = 0U};
    if (!finish_fused_stage(out, pipe, &push, sizeof(push), rq.nh, nt, consumed, false)) {
        return false;
    }
    out->wave_safe_fused = true;
    return true;
}

/* Fuse T=1 LINEAR(dense|W8A8) + ACTIVATION(GELU_TANH, clamp==0) into GEMV epilogue. */
static bool try_fuse_linear_activation(velri_backend_device *dev, const velri_submit_item *items,
                                       uint32_t count, uint32_t max_consume,
                                       vk_encoded_dispatch *out) {
    vk_decode_lin_info li;
    if (max_consume < 2U || count < 2U || !velri_submit_item_header_valid(&items[1]) ||
        !item_is_op(&items[1], VELRI_OP_ACTIVATION) ||
        (!parse_decode_linear(&items[0], false, false, &li) &&
         !parse_decode_linear(&items[0], true, false, &li))) {
        return false;
    }
    const velri_resolved_op *act = items[1].op;
    uint32_t act_count = 0U;
    uint64_t act_x = 0ULL, act_y = 0ULL;
    if (act->raw.attr.activation.kind != VELRI_ACT_GELU_TANH ||
        act->raw.attr.activation.clamp_limit != 0.0f ||
        act->inputs[0].dtype != VELRI_DTYPE_F32 || act->outputs[0].dtype != VELRI_DTYPE_F32 ||
        velri_op_effective_elemwise_count(act, &act->inputs[0], items[1].params, &act_count) !=
            VELRI_OK ||
        act_count != li.m || !item_in_bda(&items[1], 0U, &act_x) ||
        !item_out_bda(&items[1], 0U, &act_y) || act_x != li.y) {
        return false;
    }
    if (act_y != li.y && !output_is_dead_from(&items[0], 0U, items, count, 2U)) {
        return false;
    }
    static const int k_dense_pipes[3] = {PIPE_GEMV_F32, PIPE_GEMV_F32X_F16W, PIPE_GEMV_F32X_BF16W};
    VkPipeline pipe = velri_vk_load_pipe(dev, li.is_w8 ? PIPE_GEMV_W8A8 : k_dense_pipes[li.w_fmt]);
    vk_device_span reads[5] = {li.sp_x, li.sp_w};
    size_t nr = 2U;
    if (li.is_w8) { reads[nr++] = li.sp_xs; reads[nr++] = li.sp_ws; }
    if (li.has_bias) reads[nr++] = li.sp_bias;
    const vk_device_span sp_out = output_span(&items[1], 0U);
    if (!pipe || !independent(reads, nr, &sp_out, 1U)) {
        return false;
    }
    return finish_residual_gemv(dev, pipe, li.x, li.w, li.has_bias ? li.bias : 0ULL, li.x_scale,
                                li.w_scale, act_y, li.m, li.k, li.x_stride, li.w_stride,
                                li.y_stride, li.flags | VELRI_VK_LIN_FLAG_ACT_GELU, 0ULL, out);
}

/* Lowest-priority fallback for unified dims[0] > 1 plans: LINEAR(dense|W8A8) + VEC_AXPBY. */
static bool try_fuse_linear_residual_fallback(velri_backend_device *dev,
                                              const velri_submit_item *items, uint32_t count,
                                              uint32_t max_consume, vk_encoded_dispatch *out) {
    vk_axpby_info add;
    vk_decode_lin_info li;
    if (max_consume < 2U || count < 2U || !velri_submit_item_header_valid(&items[1]) ||
        !parse_axpby_add_inplace(&items[1], &add) ||
        (!parse_decode_linear(&items[0], false, false, &li) &&
         !parse_decode_linear(&items[0], true, false, &li)) ||
        add.b != li.y || add.count != li.m) {
        return false;
    }
    static const int k_dense_pipes[3] = {PIPE_GEMV_F32, PIPE_GEMV_F32X_F16W, PIPE_GEMV_F32X_BF16W};
    VkPipeline pipe = velri_vk_load_pipe(dev, li.is_w8 ? PIPE_GEMV_W8A8 : k_dense_pipes[li.w_fmt]);
    const bool y_dead = output_is_dead_from(&items[0], 0U, items, count, 2U);
    vk_device_span reads[5] = {li.sp_x, li.sp_w};
    size_t nr = 2U;
    if (li.is_w8) { reads[nr++] = li.sp_xs; reads[nr++] = li.sp_ws; }
    if (li.has_bias) reads[nr++] = li.sp_bias;
    const vk_device_span writes[2] = {add.sp_y, li.sp_y};
    if (!pipe || overlap(add.sp_y, li.sp_y) || !independent(reads, nr, writes, y_dead ? 1U : 2U)) {
        return false;
    }
    return finish_residual_gemv(dev, pipe, li.x, li.w, li.has_bias ? li.bias : 0ULL, li.x_scale,
                                li.w_scale, y_dead ? 0ULL : li.y, li.m, li.k, li.x_stride,
                                li.w_stride, li.y_stride, li.flags, add.y, out);
}

/* Only move the combine into the first mix stage. The residual remains
 * materialized and all other mix outputs are still written in later stages. */
bool velri_vk_can_combine_streams(const velri_submit_item *combine, const velri_submit_item *mix) {
    if (!item_is_region(combine, VELRI_REGION_STREAM_COMBINE) ||
        !item_is_region(mix, VELRI_REGION_STREAM_MIX) ||
        !velri_submit_item_header_valid(mix) || !combine->prepared || !mix->prepared) {
        return false;
    }
    const velri_resolved_region *c = combine->region, *m = mix->region;
    uint32_t cr = 0U, mr = 0U;
    if (c->raw.attr.stream_combine.num_streams != m->raw.attr.stream_mix.num_streams ||
        !velri_tensor_view_identical_layout(&c->outputs[0], &m->inputs[0]) ||
        velri_region_active_rows(c, combine->params, &cr) != VELRI_OK ||
        velri_region_active_rows(m, mix->params, &mr) != VELRI_OK || cr != mr) {
        return false;
    }
    uint64_t residual, updated, x;
    if (!item_in_bda(combine, 0U, &residual) || !item_out_bda(combine, 0U, &updated) ||
        !item_in_bda(mix, 0U, &x) || x != updated) return false;
    const vk_device_span in_sp = input_span(combine, 0U);
    const vk_device_span out_sp = output_span(combine, 0U);
    if (residual != updated && overlap(in_sp, out_sp)) return false;
    const vk_device_span writes[] = {out_sp};
    vk_device_span reads[6] = {
        input_span(combine, 1U), input_span(combine, 2U), input_span(mix, 1U),
        input_span(mix, 2U),     input_span(mix, 3U),
    };
    uint32_t n_reads = 5U;
    if (m->raw.attr.stream_mix.has_inject) {
        reads[n_reads++] = input_span(mix, 4U);
    }
    return independent(reads, n_reads, writes, 1U);
}

bool velri_vk_items_disjoint(const velri_submit_item *a, const velri_submit_item *b) {
    if (!a || !b) return false;
    const uint32_t a_ni = a->region ? a->region->num_inputs : (a->op ? a->op->num_inputs : 0U);
    const uint32_t a_no = a->region ? a->region->num_outputs : (a->op ? a->op->num_outputs : 0U);
    const uint32_t b_ni = b->region ? b->region->num_inputs : (b->op ? b->op->num_inputs : 0U);
    const uint32_t b_no = b->region ? b->region->num_outputs : (b->op ? b->op->num_outputs : 0U);
    /* RAW & WAW: any output of A vs any input or output of B. */
    for (uint32_t ao = 0U; ao < a_no; ++ao) {
        vk_device_span sa = output_span(a, ao);
        if (sa.bytes == 0U) return false;
        for (uint32_t bi = 0U; bi < b_ni; ++bi) {
            if (!velri_submit_item_input_present(b, bi)) continue;
            if (overlap(sa, input_span(b, bi))) return false;
        }
        for (uint32_t bo = 0U; bo < b_no; ++bo) {
            if (overlap(sa, output_span(b, bo))) return false;
        }
    }
    /* WAR: any input of A vs any output of B. */
    for (uint32_t ai = 0U; ai < a_ni; ++ai) {
        if (!velri_submit_item_input_present(a, ai)) continue;
        vk_device_span sa = input_span(a, ai);
        if (sa.bytes == 0U) return false;
        for (uint32_t bo = 0U; bo < b_no; ++bo) {
            if (overlap(sa, output_span(b, bo))) return false;
        }
    }
    return true;
}

static bool try_fuse_delta_rule_gated_rmsnorm(velri_backend_device *dev,
                                              const velri_submit_item *items, uint32_t count,
                                              uint64_t ctr_bda, size_t ctr_cap,
                                              vk_encoded_dispatch *out) {
    if (count < 2U || dev->subgroup_size != 32U || ctr_bda == 0ULL ||
        !velri_submit_item_header_valid(&items[1]) ||
        !item_is_op(&items[0], VELRI_OP_DELTA_RULE) ||
        !item_is_region(&items[1], VELRI_REGION_GATED_RMSNORM)) {
        return false;
    }
    const velri_resolved_op *dr = items[0].op;
    const velri_resolved_region *gr = items[1].region;
    uint32_t dr_t = 0U, gr_t = 0U;
    if (velri_op_active_rows(dr, items[0].params, &dr_t) != VELRI_OK || dr_t != 1U ||
        velri_region_active_rows(gr, items[1].params, &gr_t) != VELRI_OK || gr_t != 1U) {
        return false;
    }
    const uint32_t nkh = dr->raw.attr.delta_rule.n_k_heads;
    const uint32_t nvh = dr->raw.attr.delta_rule.n_v_heads;
    const uint32_t dk = dr->raw.attr.delta_rule.head_dim_k;
    const uint32_t dv = dr->raw.attr.delta_rule.head_dim_v;
    const uint32_t n_tiles = velri_div_ceil_u32(dv, 32U);
    if (nkh == 0U || nvh == 0U || nkh > 65535U || nvh > 1024U || dk == 0U || dk > 128U ||
        dv == 0U || dv > 512U || (dv & 3U) != 0U || (nvh % nkh) != 0U ||
        4096U + (size_t)nvh * (size_t)n_tiles * sizeof(float) > ctr_cap ||
        nvh > dev->max_wg_count[0] || n_tiles > dev->max_wg_count[1]) {
        return false;
    }
    if (gr->raw.attr.gated_rmsnorm.num_groups != nvh ||
        gr->inputs[0].dtype != VELRI_DTYPE_F32 || gr->inputs[1].dtype != VELRI_DTYPE_F32 ||
        gr->outputs[0].dtype != VELRI_DTYPE_F32 ||
        gr->inputs[0].dims[1] != (size_t)nvh * (size_t)dv ||
        gr->inputs[1].dims[1] != (size_t)nvh * (size_t)dv ||
        gr->outputs[0].dims[1] != (size_t)nvh * (size_t)dv ||
        gr->inputs[0].strides[1] != 1U || gr->inputs[1].strides[1] != 1U ||
        gr->outputs[0].strides[1] != 1U) {
        return false;
    }
    const bool has_w = (gr->num_inputs > 2U && gr->input_present[2]);
    if (has_w && (gr->inputs[2].dtype != VELRI_DTYPE_F32 || gr->inputs[2].dims[0] != dv)) {
        return false;
    }

    uint64_t q = 0ULL, k = 0ULL, v = 0ULL, g = 0ULL, beta = 0ULL, si = 0ULL, y = 0ULL, so = 0ULL;
    uint64_t gx = 0ULL, gz = 0ULL, gw = 0ULL, gy = 0ULL;
    if (!item_in_bda(&items[0], 0U, &q) || !item_in_bda(&items[0], 1U, &k) ||
        !item_in_bda(&items[0], 2U, &v) || !item_in_bda(&items[0], 3U, &g) ||
        !item_in_bda(&items[0], 4U, &beta) || !item_in_bda(&items[0], 5U, &si) ||
        !item_out_bda(&items[0], 0U, &y) || !item_out_bda(&items[0], 1U, &so) ||
        !item_in_bda(&items[1], 0U, &gx) || gx != y ||
        !item_in_bda(&items[1], 1U, &gz) ||
        (has_w && !item_in_bda(&items[1], 2U, &gw)) ||
        !item_out_bda(&items[1], 0U, &gy)) {
        return false;
    }

    const vk_device_span sp_y = active_item_output_span(&items[0], 0U, false);
    const vk_device_span sp_so = output_span(&items[0], 1U);
    const vk_device_span sp_gy = active_item_output_span(&items[1], 0U, false);
    if (gy != y && overlap(sp_y, sp_gy)) {
        return false;
    }
    const vk_device_span reads[8] = {
        active_item_input_span(&items[0], 0U),
        active_item_input_span(&items[0], 1U),
        active_item_input_span(&items[0], 2U),
        active_item_input_span(&items[0], 3U),
        active_item_input_span(&items[0], 4U),
        input_span(&items[0], 5U),
        active_item_input_span(&items[1], 1U),
        has_w ? input_span(&items[1], 2U) : (vk_device_span){0},
    };
    const vk_device_span y_outs[2] = {sp_y, sp_gy};
    const size_t n_y_outs = (gy == y) ? 1U : 2U;
    if (!independent(reads, has_w ? 8U : 7U, y_outs, n_y_outs) || overlap(sp_so, sp_y) ||
        overlap(sp_so, sp_gy) || overlap(sp_so, reads[6]) || (has_w && overlap(sp_so, reads[7]))) {
        return false;
    }

    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_DELTA_RULE_DECODE_GATED_F32);
    if (!pipe) return false;

    const float dr_eps = (dr->raw.attr.delta_rule.eps > 0.0f) ? dr->raw.attr.delta_rule.eps : 1e-6f;
    const float q_scale = (dr->raw.attr.delta_rule.q_scale != 0.0f)
                              ? dr->raw.attr.delta_rule.q_scale
                              : (1.0f / sqrtf((float)dk));
    const float norm_eps =
        (gr->raw.attr.gated_rmsnorm.eps > 0.0f) ? gr->raw.attr.gated_rmsnorm.eps : 1e-6f;
    const uint32_t flags = (dr->raw.attr.delta_rule.l2_norm_qk ? 1U : 0U) |
                           (gr->raw.attr.gated_rmsnorm.unit_offset ? 2U : 0U) |
                           (((uint32_t)gr->raw.attr.gated_rmsnorm.act_kind & 255U) << 8U);
    const vk_delta_rule_decode_gated_args args = {
        .q = q,
        .k = k,
        .v = v,
        .g = g,
        .beta = beta,
        .state_in = si,
        .y = y,
        .state_out = so,
        .z = gz,
        .norm_w = has_w ? gw : 0ULL,
        .out_y = gy,
        .counters = ctr_bda,
        .nk_nv = (nkh << 16U) | nvh,
        .dk_dv = (dk << 16U) | dv,
        .flags = flags,
        .pad = 0U,
        .eps = dr_eps,
        .q_scale = q_scale,
        .norm_eps = norm_eps,
        .pad2 = 0U,
    };
    if (!finish_fused_stage(out, pipe, &args, sizeof(args), nvh, n_tiles, 2U, false)) {
        return false;
    }
    out->uses_counters = true;
    return true;
}

static bool try_fuse_gdn_gate_conv1d(velri_backend_device *dev, const velri_submit_item *items,
                                     uint32_t count, vk_arg_writer *args_w,
                                     vk_encoded_dispatch *out) {
    if (!args_w || count < 2U || dev->subgroup_size != 32U ||
        !velri_submit_item_header_valid(&items[1])) {
        return false;
    }
    const velri_submit_item *it_gate = nullptr;
    const velri_submit_item *it_conv = nullptr;
    if (item_is_region(&items[0], VELRI_REGION_RECURRENT_GATE) &&
        item_is_region(&items[1], VELRI_REGION_CONV1D_ACT)) {
        it_gate = &items[0];
        it_conv = &items[1];
    } else if (item_is_region(&items[0], VELRI_REGION_CONV1D_ACT) &&
               item_is_region(&items[1], VELRI_REGION_RECURRENT_GATE)) {
        it_conv = &items[0];
        it_gate = &items[1];
    } else {
        return false;
    }
    const velri_resolved_region *rg = it_gate->region;
    const velri_resolved_region *rc = it_conv->region;
    if ((!it_gate->prepared && velri_region_validate(rg) != VELRI_OK) ||
        (!it_conv->prepared && velri_region_validate(rc) != VELRI_OK)) {
        return false;
    }
    uint32_t rows_g = 0U, rows_c = 0U;
    if (velri_region_active_rows(rg, it_gate->params, &rows_g) != VELRI_OK || rows_g != 1U ||
        velri_region_active_rows(rc, it_conv->params, &rows_c) != VELRI_OK || rows_c != 1U) {
        return false;
    }
    if (!velri_vk_items_disjoint(&items[0], &items[1])) return false;

    const velri_dtype w_dt = rg->raw.attr.recurrent_gate.w_dtype;
    if (w_dt != VELRI_DTYPE_F32 && w_dt != VELRI_DTYPE_F16 && w_dt != VELRI_DTYPE_BF16) {
        return false;
    }
    const size_t align_mask = (w_dt == VELRI_DTYPE_F32) ? 3U : 7U;
    const size_t d_dim = rg->inputs[0].dims[1];
    const size_t n_heads = rg->inputs[1].dims[0];
    if (d_dim == 0U || d_dim > (size_t)UINT32_MAX || (d_dim & align_mask) != 0U ||
        n_heads == 0U || dev->max_wg_count[0] < 3U ||
        n_heads > ((size_t)dev->max_wg_count[0] - 1U) / 2U ||
        ((rg->inputs[1].strides[0] | rg->inputs[2].strides[0]) & align_mask) != 0U) {
        return false;
    }

    const uint32_t ksize = rc->raw.attr.conv1d_act.kernel_size;
    if (ksize < 1U || ksize > 4U || rc->raw.attr.conv1d_act.dilation != 1U) return false;
    const size_t channels = rc->inputs[0].dims[1];
    if (channels == 0U || channels > (size_t)UINT32_MAX) return false;
    const velri_dtype cw_dt = rc->inputs[1].dtype;
    if (cw_dt != VELRI_DTYPE_F32 && cw_dt != VELRI_DTYPE_F16 && cw_dt != VELRI_DTYPE_BF16) {
        return false;
    }
    const size_t cw_stride = rc->inputs[1].strides[0];
    if (cw_stride > (size_t)UINT32_MAX) return false;

    const bool has_state =
        (rc->num_inputs > 2U && rc->input_present[2] && rc->num_outputs > 1U);
    uint64_t gx = 0ULL, gwb = 0ULL, gwa = 0ULL, gdtb = 0ULL, galog = 0ULL;
    uint64_t gbeta = 0ULL, gg = 0ULL;
    uint64_t cx = 0ULL, cw = 0ULL, cy = 0ULL, csi = 0ULL, cso = 0ULL;
    if (!item_in_bda(it_gate, 0U, &gx) || !item_in_bda(it_gate, 1U, &gwb) ||
        !item_in_bda(it_gate, 2U, &gwa) || !item_in_bda(it_gate, 3U, &gdtb) ||
        !item_in_bda(it_gate, 4U, &galog) || !item_out_bda(it_gate, 0U, &gbeta) ||
        !item_out_bda(it_gate, 1U, &gg) || ((gx | gwb | gwa) & 15ULL) != 0ULL ||
        !item_in_bda(it_conv, 0U, &cx) || !item_in_bda(it_conv, 1U, &cw) ||
        !item_out_bda(it_conv, 0U, &cy)) {
        return false;
    }
    if (has_state && (!item_in_bda(it_conv, 2U, &csi) || !item_out_bda(it_conv, 1U, &cso))) {
        return false;
    }
    if (cw_dt != VELRI_DTYPE_F32 &&
        (channels < 1U || ksize < 1U || ((cw & 3ULL) != 0ULL) ||
         (((((uint64_t)channels - 1ULL) * (uint64_t)cw_stride + (uint64_t)ksize) & 1ULL) != 0ULL))) {
        return false;
    }
    const vk_device_span g_reads[5] = {
        input_span(it_gate, 0U), input_span(it_gate, 1U), input_span(it_gate, 2U),
        input_span(it_gate, 3U), input_span(it_gate, 4U),
    };
    const vk_device_span g_writes[2] = {
        output_span(it_gate, 0U), output_span(it_gate, 1U),
    };
    if (!independent(g_reads, 5U, g_writes, 2U)) return false;

    const vk_device_span sp_cx = input_span(it_conv, 0U);
    const vk_device_span sp_cw = input_span(it_conv, 1U);
    const vk_device_span sp_cy = output_span(it_conv, 0U);
    if (sp_cx.bytes == 0U || sp_cw.bytes == 0U || sp_cy.bytes == 0U || overlap(sp_cy, sp_cw) ||
        (overlap(sp_cy, sp_cx) && cy != cx)) {
        return false;
    }
    if (has_state) {
        const vk_device_span sp_csi = input_span(it_conv, 2U);
        const vk_device_span sp_cso = output_span(it_conv, 1U);
        const bool st_alias_ok =
            !overlap(sp_cso, sp_csi) ||
            (cso == csi && rc->outputs[1].strides[0] == rc->inputs[2].strides[0]);
        if (sp_csi.bytes == 0U || sp_cso.bytes == 0U || !st_alias_ok || overlap(sp_cy, sp_csi) ||
            overlap(sp_cso, sp_cx) || overlap(sp_cso, sp_cw) || overlap(sp_cso, sp_cy)) {
            return false;
        }
    }

    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_GDN_GATE_CONV1D_F32);
    if (!pipe) return false;

    const uint32_t gate_wgs = 2U * (uint32_t)n_heads;
    uint32_t conv_wgs = velri_div_ceil_u32((uint32_t)channels, 256U);
    const uint32_t max_conv = dev->max_wg_count[0] - gate_wgs;
    if (conv_wgs > max_conv) conv_wgs = max_conv;
    if (conv_wgs == 0U) return false;
    const uint32_t grid_x = gate_wgs + conv_wgs;

    uint64_t slab_bda = 0ULL;
    vk_gdn_gate_conv1d_slab *sa = (vk_gdn_gate_conv1d_slab *)velri_vk_arg_writer_alloc(
        args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;
    *sa = (vk_gdn_gate_conv1d_slab){
        .x = gx,
        .w_b = gwb,
        .w_a = gwa,
        .dt_bias = gdtb,
        .a_log = galog,
        .beta = gbeta,
        .g_out = gg,
        .cx = cx,
        .cw = cw,
        .state_in = has_state ? csi : 0ULL,
        .cy = cy,
        .state_out = has_state ? cso : 0ULL,
        .d_dim = (uint32_t)d_dim,
        .n_heads = (uint32_t)n_heads,
        .w_fmt = (w_dt == VELRI_DTYPE_F32) ? 0U : ((w_dt == VELRI_DTYPE_F16) ? 1U : 2U),
        .wb_stride = (uint32_t)rg->inputs[1].strides[0],
        .wa_stride = (uint32_t)rg->inputs[2].strides[0],
        .channels = (uint32_t)channels,
        .cw_stride = (uint32_t)cw_stride,
        .cw_fmt = (cw_dt == VELRI_DTYPE_F32) ? 0U : ((cw_dt == VELRI_DTYPE_F16) ? 1U : 2U),
        .si_stride = has_state ? (uint32_t)rc->inputs[2].strides[0] : 0U,
        .so_stride = has_state ? (uint32_t)rc->outputs[1].strides[0] : 0U,
        .kernel_size = ksize,
        .act_kind = 1U + (uint32_t)rc->raw.attr.conv1d_act.act_kind,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = grid_x, .pad = 0U};
    return finish_fused_stage(out, pipe, &push, sizeof(push), grid_x, 1U, 2U, false);
}

static bool item_reads_span(const velri_submit_item *it, vk_device_span sp) {
    if (!it || sp.bytes == 0U) return false;
    for (uint32_t k = 0U; k < it->num_inputs; ++k) {
        if (!velri_submit_item_input_present(it, k)) continue;
        const vk_device_span isp = active_item_input_span(it, k);
        if (isp.bytes == 0U || overlap(isp, sp)) return true;
    }
    return false;
}

static bool item_writes_span(const velri_submit_item *it, vk_device_span sp) {
    if (!it || sp.bytes == 0U) return false;
    for (uint32_t o = 0U; o < it->num_outputs; ++o) {
        const vk_device_span osp = output_span(it, o);
        if (osp.bytes == 0U || overlap(osp, sp)) return true;
    }
    return false;
}

static bool match_sparse_sdpa_mul_pair(const velri_submit_item *items, uint32_t count, uint32_t m,
                                       uint64_t expected_gate_bda, vk_device_span sp_g3s,
                                       uint32_t expected_nh, uint32_t expected_dv,
                                       uint32_t expected_t, uint64_t *out_other_bda,
                                       uint64_t *out_y_bda, uint32_t *out_y_stride) {
    if (m + 1U >= count || !velri_submit_item_header_valid(&items[m]) ||
        !velri_submit_item_header_valid(&items[m + 1U]) ||
        !item_is_region(&items[m], VELRI_REGION_SDPA) ||
        !item_is_op(&items[m + 1U], VELRI_OP_VEC_MUL)) {
        return false;
    }
    const velri_resolved_region *sr = items[m].region;
    if (sr->raw.attr.sdpa.sparse_block_size == 0U) return false;
    velri_sdpa_step_args aa;
    if (velri_region_resolve_sdpa_step(sr, items[m].params, &aa) != VELRI_OK ||
        aa.active_t == 0U || (expected_t != 0U && aa.active_t != expected_t)) {
        return false;
    }
    const uint32_t nh = sr->raw.attr.sdpa.n_heads;
    const uint32_t dv = velri_region_sdpa_dv(sr);
    if ((expected_nh != 0U && nh != expected_nh) || (expected_dv != 0U && dv != expected_dv)) {
        return false;
    }
    if (sr->outputs[0].dtype != VELRI_DTYPE_F32 || sr->outputs[0].rank != 2U ||
        sr->outputs[0].strides[1] != 1U) {
        return false;
    }
    const size_t total_elems = (size_t)nh * (size_t)dv;
    if (total_elems == 0U || total_elems > (size_t)UINT32_MAX ||
        sr->outputs[0].dims[1] != total_elems ||
        (aa.active_t > 1U && sr->outputs[0].strides[0] != total_elems)) {
        return false;
    }

    const velri_resolved_op *mul = items[m + 1U].op;
    uint32_t mul_rows = 0U;
    if (mul->inputs[0].dtype != VELRI_DTYPE_F32 || mul->inputs[1].dtype != VELRI_DTYPE_F32 ||
        mul->outputs[0].dtype != VELRI_DTYPE_F32 ||
        velri_op_active_rows(mul, items[m + 1U].params, &mul_rows) != VELRI_OK ||
        mul_rows != aa.active_t) {
        return false;
    }
    size_t n_a = 0U, n_b = 0U, n_y = 0U;
    if (!velri_tensor_view_is_contiguous(&mul->inputs[0]) ||
        !velri_tensor_view_is_contiguous(&mul->inputs[1]) ||
        !velri_tensor_view_is_contiguous(&mul->outputs[0])) {
        return false;
    }
    if (mul->inputs[0].rank == 2U) {
        n_a = mul->inputs[0].dims[1];
        n_b = (mul->inputs[1].rank == 2U) ? mul->inputs[1].dims[1] : 0U;
        n_y = (mul->outputs[0].rank == 2U) ? mul->outputs[0].dims[1] : 0U;
    } else if (aa.active_t == 1U && mul->inputs[0].rank == 1U) {
        n_a = mul->inputs[0].dims[0];
        n_b = (mul->inputs[1].rank == 1U) ? mul->inputs[1].dims[0] : 0U;
        n_y = (mul->outputs[0].rank == 1U) ? mul->outputs[0].dims[0] : 0U;
    } else {
        return false;
    }
    if (n_a != total_elems || n_b != total_elems || n_y != total_elems) return false;

    uint64_t sdpa_out = 0ULL, mul_a = 0ULL, mul_b = 0ULL, mul_y = 0ULL;
    if (!item_out_bda(&items[m], 0U, &sdpa_out) || !item_in_bda(&items[m + 1U], 0U, &mul_a) ||
        !item_in_bda(&items[m + 1U], 1U, &mul_b) || !item_out_bda(&items[m + 1U], 0U, &mul_y)) {
        return false;
    }
    uint64_t other_bda = 0ULL;
    uint32_t other_in_idx = 0U;
    if (mul_a == sdpa_out) {
        other_bda = mul_b;
        other_in_idx = 1U;
    } else if (mul_b == sdpa_out) {
        other_bda = mul_a;
        other_in_idx = 0U;
    } else {
        return false;
    }
    if (expected_gate_bda != 0ULL && other_bda != expected_gate_bda) return false;

    const vk_device_span sp_gate_src =
        (expected_gate_bda != 0ULL) ? sp_g3s : active_item_input_span(&items[m + 1U], other_in_idx);
    if (sp_gate_src.bytes == 0U || item_writes_span(&items[m], sp_gate_src)) return false;

    const vk_device_span sp_mul_y = active_item_output_span(&items[m + 1U], 0U, false);
    if (mul_y != sdpa_out) {
        if (!output_is_dead_from(&items[m], 0U, items, count, m + 2U)) return false;
        if (overlap(sp_mul_y, sp_gate_src) ||
            overlap(sp_mul_y, active_item_output_span(&items[m], 0U, false)) ||
            item_reads_span(&items[m], sp_mul_y)) {
            return false;
        }
        for (uint32_t o = 1U; o < items[m].num_outputs; ++o) {
            if (overlap(sp_mul_y, output_span(&items[m], o))) return false;
        }
    }
    if (out_other_bda) *out_other_bda = other_bda;
    *out_y_bda = mul_y;
    *out_y_stride = (uint32_t)total_elems;
    return true;
}

bool velri_vk_sdpa_can_inline_kv_append(const velri_submit_item *item,
                                        const velri_sdpa_step_args *aa,
                                        const vk_sdpa_gate_spec *gate, bool skip_kv_append) {
    if (!item || !item->region || !item->inputs || !item->outputs || !aa || skip_kv_append ||
        aa->active_t != 1U || item->num_inputs < 3U || item->num_outputs < 3U ||
        !velri_submit_item_input_present(item, 1U) || !velri_submit_item_input_present(item, 2U)) {
        return false;
    }
    const velri_resolved_region *reg = item->region;
    if (reg->inputs[1].rank < 2U || reg->inputs[2].rank < 2U || reg->inputs[1].strides[1] != 1U ||
        reg->inputs[2].strides[1] != 1U) {
        return false;
    }
    const vk_device_span sp_kn = active_item_input_span(item, 1U);
    const vk_device_span sp_vn = active_item_input_span(item, 2U);
    const vk_device_span sp_kc = output_span(item, 1U);
    const vk_device_span sp_vc = output_span(item, 2U);
    vk_device_span sp_fy = active_item_output_span(item, 0U, false);
    if (gate && gate->out_bda != 0ULL) {
        size_t elems = 0U, bytes = 0U;
        if (velri_mul_overflow_size((size_t)reg->raw.attr.sdpa.n_heads, (size_t)aa->d_v, &elems) ||
            velri_mul_overflow_size(elems, sizeof(float), &bytes) || bytes == 0U) {
            return false;
        }
        sp_fy = (vk_device_span){gate->out_bda, bytes};
    }
    if (sp_kn.bytes == 0U || sp_vn.bytes == 0U || sp_kc.bytes == 0U || sp_vc.bytes == 0U ||
        sp_fy.bytes == 0U) {
        return false;
    }
    return !overlap(sp_kn, sp_kc) && !overlap(sp_kn, sp_vc) && !overlap(sp_kn, sp_fy) &&
           !overlap(sp_vn, sp_kc) && !overlap(sp_vn, sp_vc) && !overlap(sp_vn, sp_fy);
}

uint32_t velri_vk_plan_qsa_gate_folds(const velri_submit_item *items, uint32_t count,
                                      vk_qsa_gate_plan *out_plans, uint32_t max_plans) {
    if (!items || !out_plans || max_plans == 0U || count < 2U) return 0U;
    uint32_t n_plans = 0U;

    /* Pass 1: Match full 3-op QSA gate fold: AXIS_OP(REPEAT_G, g3_s -> g3_c) +
     * ACTIVATION(SIGMOID, inplace -> q_gate) + ... + SDPA_SPARSE(-> attn) + VEC_MUL(attn, q_gate). */
    for (uint32_t i = 0U; i + 3U < count && n_plans < max_plans; ++i) {
        if (!velri_submit_item_header_valid(&items[i]) ||
            !velri_submit_item_header_valid(&items[i + 1U]) ||
            !item_is_op(&items[i], VELRI_OP_AXIS_OP) ||
            !item_is_op(&items[i + 1U], VELRI_OP_ACTIVATION)) {
            continue;
        }
        const velri_resolved_op *ax = items[i].op;
        const velri_resolved_op *act = items[i + 1U].op;
        if (ax->raw.attr.axis_op.op != VELRI_AXIS_REPEAT_G ||
            (ax->raw.attr.axis_op.scale != 0.0f && ax->raw.attr.axis_op.scale != 1.0f) ||
            (ax->num_inputs > 1U && ax->input_present[1]) ||
            ax->inputs[0].dtype != VELRI_DTYPE_F32 || ax->outputs[0].dtype != VELRI_DTYPE_F32 ||
            ax->inputs[0].rank != 3U || ax->outputs[0].rank != 3U ||
            ax->inputs[0].strides[2] != 1U || ax->outputs[0].strides[2] != 1U ||
            act->raw.attr.activation.kind != VELRI_ACT_SIGMOID ||
            act->raw.attr.activation.clamp_limit != 0.0f ||
            act->inputs[0].dtype != VELRI_DTYPE_F32 || act->outputs[0].dtype != VELRI_DTYPE_F32) {
            continue;
        }
        uint32_t ax_t = 0U, act_t = 0U;
        if (velri_op_active_rows(ax, items[i].params, &ax_t) != VELRI_OK || ax_t == 0U ||
            velri_op_active_rows(act, items[i + 1U].params, &act_t) != VELRI_OK ||
            act_t != ax_t) {
            continue;
        }
        if (ax->inputs[0].dims[1] == 0U || ax->inputs[0].dims[1] > (size_t)UINT32_MAX ||
            ax->inputs[0].dims[2] == 0U || ax->inputs[0].dims[2] > (size_t)UINT32_MAX ||
            ax->inputs[0].strides[0] > (size_t)UINT32_MAX ||
            ax->inputs[0].strides[1] > (size_t)UINT32_MAX) {
            continue;
        }
        const uint32_t nh = (uint32_t)ax->inputs[0].dims[1];
        const uint32_t dv = (uint32_t)ax->inputs[0].dims[2];
        const size_t total = (size_t)nh * (size_t)dv;
        if (ax->outputs[0].dims[1] != nh || ax->outputs[0].dims[2] != dv ||
            ax->outputs[0].strides[1] != dv ||
            (ax_t > 1U && ax->outputs[0].strides[0] != total)) {
            continue;
        }
        if (!velri_tensor_view_is_contiguous(&act->inputs[0]) ||
            !velri_tensor_view_is_contiguous(&act->outputs[0])) {
            continue;
        }
        const size_t act_elems =
            (act->inputs[0].rank == 2U)
                ? act->inputs[0].dims[1]
                : ((ax_t == 1U && act->inputs[0].rank == 1U) ? act->inputs[0].dims[0] : 0U);
        if (act_elems != total) continue;

        uint64_t g3s_bda = 0ULL, ax_out = 0ULL, act_in = 0ULL, act_out = 0ULL;
        if (!item_in_bda(&items[i], 0U, &g3s_bda) || !item_out_bda(&items[i], 0U, &ax_out) ||
            !item_in_bda(&items[i + 1U], 0U, &act_in) ||
            !item_out_bda(&items[i + 1U], 0U, &act_out) || act_in != ax_out || act_out != ax_out) {
            continue;
        }
        const vk_device_span sp_g3s = active_item_input_span(&items[i], 0U);
        const vk_device_span sp_gate = active_item_output_span(&items[i], 0U, false);
        if (sp_g3s.bytes == 0U || sp_gate.bytes == 0U || overlap(sp_g3s, sp_gate)) continue;

        const uint32_t scan_lim = (i + 40U < count) ? (i + 40U) : count;
        for (uint32_t m = i + 2U; m + 1U < scan_lim; ++m) {
            if (!velri_submit_item_header_valid(&items[m]) ||
                item_reads_span(&items[m], sp_gate) || item_writes_span(&items[m], sp_gate) ||
                item_writes_span(&items[m], sp_g3s)) {
                break;
            }
            uint64_t y_bda = 0ULL;
            uint32_t y_stride = 0U;
            if (match_sparse_sdpa_mul_pair(items, count, m, ax_out, sp_g3s, nh, dv, ax_t, nullptr,
                                           &y_bda, &y_stride)) {
                if (output_is_dead_from(&items[i + 1U], 0U, items, count, m + 2U)) {
                    out_plans[n_plans++] = (vk_qsa_gate_plan){
                        .axis_idx = i,
                        .act_idx = i + 1U,
                        .sdpa_idx = m,
                        .gate = {
                            .bda = g3s_bda,
                            .tok_stride = (uint32_t)ax->inputs[0].strides[0],
                            .head_stride = (uint32_t)ax->inputs[0].strides[1],
                            .flags = 1U,
                            .out_bda = y_bda,
                            .out_stride = y_stride,
                        },
                    };
                }
                break;
            }
        }
    }

    /* Pass 1B: 2-op QSA gate fold: ACTIVATION(SIGMOID, inplace -> q_gate) + ... +
     * SDPA_SPARSE(-> attn) + VEC_MUL(attn, q_gate). Fires even when q_full scratch was reused
     * between AXIS_OP(REPEAT_G) and SDPA_SPARSE (so AXIS_OP must run, while SIGMOID + VEC_MUL
     * still fold directly into sparse SDPA / FA2 / splitkv_reduce). */
    for (uint32_t i = 0U; i + 2U < count && n_plans < max_plans; ++i) {
        if (!velri_submit_item_header_valid(&items[i]) ||
            !item_is_op(&items[i], VELRI_OP_ACTIVATION)) {
            continue;
        }
        bool act_claimed = false;
        for (uint32_t p = 0U; p < n_plans; ++p) {
            if (out_plans[p].act_idx == i) {
                act_claimed = true;
                break;
            }
        }
        if (act_claimed) continue;

        const velri_resolved_op *act = items[i].op;
        if (act->raw.attr.activation.kind != VELRI_ACT_SIGMOID ||
            act->raw.attr.activation.clamp_limit != 0.0f ||
            act->inputs[0].dtype != VELRI_DTYPE_F32 ||
            act->outputs[0].dtype != VELRI_DTYPE_F32 ||
            !velri_tensor_view_is_contiguous(&act->inputs[0]) ||
            !velri_tensor_view_is_contiguous(&act->outputs[0])) {
            continue;
        }
        uint32_t act_t = 0U;
        if (velri_op_active_rows(act, items[i].params, &act_t) != VELRI_OK || act_t == 0U) {
            continue;
        }
        const size_t act_elems =
            (act->inputs[0].rank == 2U)
                ? act->inputs[0].dims[1]
                : ((act_t == 1U && act->inputs[0].rank == 1U) ? act->inputs[0].dims[0] : 0U);
        if (act_elems == 0U) continue;

        uint64_t act_in = 0ULL, act_out = 0ULL;
        if (!item_in_bda(&items[i], 0U, &act_in) || !item_out_bda(&items[i], 0U, &act_out) ||
            act_in != act_out) {
            continue;
        }
        const vk_device_span sp_gate = active_item_output_span(&items[i], 0U, false);
        if (sp_gate.bytes == 0U) continue;

        const uint32_t scan_lim = (i + 40U < count) ? (i + 40U) : count;
        for (uint32_t m = i + 1U; m + 1U < scan_lim; ++m) {
            if (!velri_submit_item_header_valid(&items[m]) ||
                item_reads_span(&items[m], sp_gate) || item_writes_span(&items[m], sp_gate)) {
                break;
            }
            bool m_claimed = false;
            for (uint32_t p = 0U; p < n_plans; ++p) {
                if (out_plans[p].sdpa_idx == m) {
                    m_claimed = true;
                    break;
                }
            }
            if (!m_claimed) {
                uint64_t y_bda = 0ULL;
                uint32_t y_stride = 0U;
                if (match_sparse_sdpa_mul_pair(items, count, m, act_out, sp_gate, 0U, 0U, act_t,
                                               nullptr, &y_bda, &y_stride)) {
                    const velri_resolved_region *sr = items[m].region;
                    const uint32_t nh = sr->raw.attr.sdpa.n_heads;
                    const uint32_t dv = velri_region_sdpa_dv(sr);
                    if (act_elems == (size_t)nh * (size_t)dv &&
                        output_is_dead_from(&items[i], 0U, items, count, m + 2U)) {
                        out_plans[n_plans++] = (vk_qsa_gate_plan){
                            .axis_idx = UINT32_MAX,
                            .act_idx = i,
                            .sdpa_idx = m,
                            .gate = {
                                .bda = act_out,
                                .tok_stride = nh * dv,
                                .head_stride = dv,
                                .flags = 1U,
                                .out_bda = y_bda,
                                .out_stride = y_stride,
                            },
                        };
                    }
                    break;
                }
            }
        }
    }

    /* Pass 2: Standalone SDPA_SPARSE + VEC_MUL (no AXIS_OP+SIGMOID elision). */
    for (uint32_t m = 0U; m + 1U < count && n_plans < max_plans; ++m) {
        if (!velri_submit_item_header_valid(&items[m]) ||
            !item_is_region(&items[m], VELRI_REGION_SDPA)) {
            continue;
        }
        bool claimed = false;
        for (uint32_t p = 0U; p < n_plans; ++p) {
            if (out_plans[p].sdpa_idx == m) {
                claimed = true;
                break;
            }
        }
        if (claimed) continue;
        uint64_t other_bda = 0ULL, y_bda = 0ULL;
        uint32_t y_stride = 0U;
        if (match_sparse_sdpa_mul_pair(items, count, m, 0ULL, (vk_device_span){0}, 0U, 0U, 0U,
                                       &other_bda, &y_bda, &y_stride)) {
            const velri_resolved_region *sr = items[m].region;
            const uint32_t nh = sr->raw.attr.sdpa.n_heads;
            const uint32_t dv = velri_region_sdpa_dv(sr);
            out_plans[n_plans++] = (vk_qsa_gate_plan){
                .axis_idx = UINT32_MAX,
                .act_idx = UINT32_MAX,
                .sdpa_idx = m,
                .gate = {
                    .bda = other_bda,
                    .tok_stride = nh * dv,
                    .head_stride = dv,
                    .flags = 0U,
                    .out_bda = y_bda,
                    .out_stride = y_stride,
                },
            };
        }
    }
    return n_plans;
}

uint32_t velri_vk_try_fuse_items_ex(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, uint32_t max_consume, uint64_t step_params_bda,
                                    bool allow_splitk, uint64_t splitk_bda, size_t splitk_cap,
                                    uint64_t ctr_bda, size_t ctr_cap, vk_arg_writer *args_w,
                                    vk_encoded_dispatch *out) {
    if (!dev || !items || count < 2U || !out) return 0U;
    if (max_consume > count) max_consume = count;
    if (max_consume < 2U) return 0U;
    if (item_is_op(&items[0], VELRI_OP_DELTA_RULE) &&
        try_fuse_delta_rule_gated_rmsnorm(dev, items, max_consume, ctr_bda, ctr_cap, out)) {
        return out->consumed;
    }
    if (item_is_region(&items[0], VELRI_REGION_ROPE_QK) &&
        try_fuse_prefill_rope_qk_sdpa(dev, items, max_consume, step_params_bda, out)) {
        return out->consumed;
    }
    if (item_is_op(&items[0], VELRI_OP_LINEAR) && max_consume >= 3U &&
        try_fuse_gated_residual(dev, items, count, max_consume, allow_splitk, splitk_bda,
                                splitk_cap, args_w, out)) {
        return out->consumed;
    }
    if (item_is_op(&items[0], VELRI_OP_BATCHED_MATMUL) && max_consume >= 3U &&
        try_fuse_bmm_seq_relu_mean(dev, items, count, max_consume, step_params_bda, ctr_bda,
                                   ctr_cap, args_w, out)) {
        return out->consumed;
    }
    if (item_is_op(&items[0], VELRI_OP_RMSNORM)) {
        if (max_consume >= 6U &&
            try_fuse_qsa_idx_qk_prep(dev, items, count, max_consume, step_params_bda, args_w,
                                     out)) {
            return out->consumed;
        }
        if (try_fuse_qk_norm_rope(dev, items, count, max_consume, step_params_bda, args_w, out)) {
            return out->consumed;
        }
    }
    if (dev->subgroup_size != 32U) return 0U;
    if ((item_is_region(&items[0], VELRI_REGION_RECURRENT_GATE) ||
         item_is_region(&items[0], VELRI_REGION_CONV1D_ACT)) &&
        try_fuse_gdn_gate_conv1d(dev, items, max_consume, args_w, out)) {
        return out->consumed;
    }
    if ((item_is_region(&items[0], VELRI_REGION_QKV_PROJ) ||
         item_is_region(&items[0], VELRI_REGION_MULTI_LINEAR)) &&
        (try_fuse_qkv_dense(dev, items, count, max_consume, 0U, nullptr, step_params_bda, args_w,
                            out) ||
         try_fuse_gated_dense(dev, items, count, max_consume, 0U, nullptr, args_w, out))) {
        return out->consumed;
    }
    if (item_is_op(&items[0], VELRI_OP_RMSNORM)) {
        vk_rms_info norm;
        if (parse_rms_f32(&items[0], &norm) &&
            (try_fuse_qkv_dense(dev, items, count, max_consume, 1U, &norm, step_params_bda, args_w,
                                out) ||
             try_fuse_gated_dense(dev, items, count, max_consume, 1U, &norm, args_w, out))) {
            return out->consumed;
        }
        return 0U;
    }
    if (item_is_op(&items[0], VELRI_OP_LAYERNORM)) {
        if (try_fuse_layernorm_linear(dev, items, count, max_consume, out)) return out->consumed;
        return 0U;
    }
    if (item_is_op(&items[0], VELRI_OP_LINEAR)) {
        if (try_fuse_linear_topk(dev, items, max_consume, ctr_bda, ctr_cap, out)) {
            return out->consumed;
        }
        vk_decode_lin_info lin;
        if (max_consume >= 3U && parse_decode_linear(&items[0], false, true, &lin) &&
            try_dense_gemv_add_rms_chain(dev, items, count, max_consume, &lin, step_params_bda,
                                         args_w, out)) {
            return out->consumed;
        }
        if (try_fuse_linear_activation(dev, items, count, max_consume, out)) return out->consumed;
        if (try_fuse_linear_residual_fallback(dev, items, count, max_consume, out)) {
            return out->consumed;
        }
    }
    return 0U;
}

uint32_t velri_vk_try_fuse_items(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                 uint64_t splitk_bda, size_t splitk_cap, uint64_t ctr_bda,
                                 size_t ctr_cap, vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    return velri_vk_try_fuse_items_ex(dev, items, count, count, step_params_bda, allow_splitk,
                                      splitk_bda, splitk_cap, ctr_bda, ctr_cap, args_w, out);
}

/* ---- Local Region-Driven W8A8 Pre-Meta Capture Stream ---- */

static inline uint32_t fast_w8_sm_balanced_gx(const velri_backend_device *dev, uint32_t raw_gx,
                                              uint32_t cap) {
    if (dev->sm_count > 0U) {
        uint32_t a = velri_div_ceil_u32(raw_gx, dev->sm_count) * dev->sm_count;
        if (a <= cap && a <= raw_gx + raw_gx / 2U) raw_gx = a;
    }
    return velri_vk_clamp_gx(dev, raw_gx);
}

static inline size_t fast_w8_ep_stride(void) {
    return velri_align_up(sizeof(vk_fast_qkv_ep_slab), 16U);
}

typedef struct {
    bool active, is_rms;
    uint8_t slot;
    uint32_t count, dim, norm_flags;
    uint64_t target_x, norm_w, xi8, xs;
    vk_device_span sp_x, sp_norm_w;
    float eps;
} vk_premeta_state;

static bool parse_w8_multi_linear_projs(const velri_submit_item *it, uint32_t np, uint32_t exp_dim,
                                        uint64_t exp_xi8, uint64_t exp_xs, uint64_t pw[3],
                                        uint64_t pws[3], uint64_t pb[3], uint64_t py[3],
                                        uint32_t pm_m[3]) {
    if (!item_is_region(it, VELRI_REGION_MULTI_LINEAR)) return false;
    const velri_resolved_region *ml = it->region;
    uint32_t rows = 0U;
    uint64_t x_bda = 0ULL, xs_bda = 0ULL;
    if (ml->raw.attr.multi_linear.num_projs != np ||
        velri_linear_classify(&ml->raw.attr.multi_linear.desc) != VELRI_LIN_W8A8_F32 ||
        velri_region_active_rows(ml, it->params, &rows) != VELRI_OK || rows != 1U ||
        ml->inputs[0].dims[1] != exp_dim || (exp_dim & 15U) != 0U ||
        !item_in_bda(it, 0U, &x_bda) || !item_in_bda(it, 1U, &xs_bda) ||
        x_bda != exp_xi8 || xs_bda != exp_xs) {
        return false;
    }
    for (uint32_t p = 0U; p < np; ++p) {
        const uint32_t wi = velri_region_proj_w_idx(p), bi = velri_region_proj_b_idx(p);
        const uint32_t wsi = velri_region_proj_ws_idx(p);
        pm_m[p] = (uint32_t)ml->inputs[wi].dims[0]; pb[p] = 0ULL;
        if (pm_m[p] == 0U || ml->inputs[wi].strides[0] != exp_dim ||
            !item_in_bda(it, wi, &pw[p]) || !item_in_bda(it, wsi, &pws[p]) ||
            !item_out_bda(it, p, &py[p]) || (pw[p] & 15ULL) != 0ULL ||
            (ml->input_present[bi] && !item_in_bda(it, bi, &pb[p]))) {
            return false;
        }
    }
    return true;
}

static bool probe_premeta_gemv_res(const velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, uint32_t pos, const vk_premeta_state *pm,
                                   bool allow_next_norm_lookahead, vk_premeta_action *out_act,
                                   vk_premeta_state *out_next_pm);

static bool probe_premeta_qkv(const velri_backend_device *dev, const velri_submit_item *items,
                              uint32_t count, uint32_t pos, const vk_premeta_state *pm,
                              vk_premeta_action *out_act) {
    uint64_t pw[3] = {0}, pws[3] = {0}, pb[3] = {0}, py[3] = {0};
    uint32_t pm_m[3] = {0};
    vk_rope_qk_info ri;
    vk_sdpa_info si;
    if (pos + 2U >= count ||
        !parse_w8_multi_linear_projs(&items[pos], 3U, pm->dim, pm->xi8, pm->xs, pw, pws, pb, py,
                                     pm_m) ||
        pm_m[1] != pm_m[2] || (pm_m[0] & 15U) != 0U ||
        !parse_rope_qk_half(&items[pos + 1U], 1U, 1U, false, &ri) || ri.freq_mode ||
        (ri.nh % ri.nkvh) != 0U ||
        (ri.hd != 32U && ri.hd != 64U && ri.hd != 128U && ri.hd != 256U) ||
        (uint64_t)ri.nh * ri.hd != pm_m[0] || (uint64_t)ri.nkvh * ri.hd != pm_m[1] ||
        ri.q_in != py[0] || ri.k_in != py[1] ||
        !parse_sdpa_target(&items[pos + 2U], 1U, ri.nh, ri.nkvh, ri.hd, &si) ||
        si.q != ri.q_out || si.k != ri.k_out || si.v != py[2] ||
        ((si.kc | si.vc | ri.q_out | si.y) & 15ULL) != 0ULL ||
        ((si.khs | si.vhs | si.krs | si.vrs) & 3U) != 0U) {
        return false;
    }

    const velri_resolved_region *ml = items[pos].region;
    vk_device_span reads[13];
    size_t nr = 0U;
    reads[nr++] = pm->sp_x;
    if (pm->sp_norm_w.bytes > 0U) reads[nr++] = pm->sp_norm_w;
    reads[nr++] = ri.sp_cos; reads[nr++] = ri.sp_sin;
    for (uint32_t p = 0U; p < 3U; ++p) {
        reads[nr++] = input_span(&items[pos], velri_region_proj_w_idx(p));
        reads[nr++] = input_span(&items[pos], velri_region_proj_ws_idx(p));
        const uint32_t bi = velri_region_proj_b_idx(p);
        if (ml->input_present[bi]) reads[nr++] = input_span(&items[pos], bi);
    }
    const vk_device_span writes[3] = {ri.sp_qout, si.sp_kc, si.sp_vc};
    if (!independent(reads, nr, writes, 3U) || overlap(ri.sp_qout, si.sp_y) ||
        overlap(si.sp_kc, si.sp_y) || overlap(si.sp_vc, si.sp_y) ||
        (ri.q_out != py[0] && !output_is_dead_from(&items[pos], 0U, items, count, pos + 2U)) ||
        (ri.k_out != py[1] && !output_is_dead_from(&items[pos], 1U, items, count, pos + 2U)) ||
        !output_is_dead_from(&items[pos + 1U], 1U, items, count, pos + 3U) ||
        !output_is_dead_from(&items[pos], 2U, items, count, pos + 3U)) {
        return false;
    }

    if (out_act) {
        const uint32_t total_pairs = ((ri.nh + 2U * ri.nkvh) * ri.hd) >> 1U;
        *out_act = (vk_premeta_action){
            .kind = VK_PM_ACT_QKV, .item_idx = pos, .consumed = 2U,
            .u.qkv = {
                .x = pm->target_x, .norm_w = pm->norm_w, .qw = pw[0], .kw = pw[1], .vw = pw[2],
                .q_scale = pws[0], .k_scale = pws[1], .v_scale = pws[2],
                .q_bias = pb[0], .k_bias = pb[1], .v_bias = pb[2],
                .q_buf = ri.q_out, .cos_tbl = ri.cos_tbl, .sin_tbl = ri.sin_tbl,
                .k_cache = si.kc, .v_cache = si.vc, .dim = pm->dim, .n_heads = ri.nh,
                .n_kv_heads = ri.nkvh, .head_dim = ri.hd, .k_head_stride = si.khs,
                .k_row_stride = si.krs, .v_head_stride = si.vhs, .v_row_stride = si.vrs,
                .max_ctx = si.aa.max_ctx, .causal_flags = si.causal_flags,
                .norm_flags = pm->norm_flags, .eps = pm->eps,
                .gx = fast_w8_sm_balanced_gx(dev, velri_div_ceil_u32(total_pairs, 8U), total_pairs),
                .in_meta_cnt = pm->count, .in_slot = pm->slot, .kv_is_f16 = si.f16,
            },
        };
    }
    return true;
}

static bool probe_premeta_gated(const velri_backend_device *dev, const velri_submit_item *items,
                                uint32_t count, uint32_t pos, const vk_premeta_state *pm,
                                vk_premeta_action *out_act, vk_premeta_state *out_next_pm) {
    uint64_t pw[3] = {0}, pws[3] = {0}, pb[3] = {0}, py[3] = {0}, di8 = 0ULL, ds = 0ULL;
    uint32_t pm_m[3] = {0};
    gated_act_info ga;
    if (pos + 2U >= count ||
        !parse_w8_multi_linear_projs(&items[pos], 2U, pm->dim, pm->xi8, pm->xs, pw, pws, pb, py,
                                     pm_m) ||
        pm_m[0] != pm_m[1] || (pm_m[0] & 15U) != 0U ||
        !parse_gated_act_region(&items[pos + 1U], true, &ga, &di8, &ds) || ga.count != pm_m[0] ||
        ga.gate != py[0] || ga.up != py[1] || (ga.y & 15ULL) != 0ULL ||
        overlap(ga.sp_y, pm->sp_x) ||
        (pm->sp_norm_w.bytes > 0U && overlap(ga.sp_y, pm->sp_norm_w)) ||
        !output_is_dead_from(&items[pos], 0U, items, count, pos + 2U) ||
        !output_is_dead_from(&items[pos], 1U, items, count, pos + 2U) ||
        !output_is_dead_from(&items[pos + 1U], 1U, items, count, pos + 3U) ||
        !output_is_dead_from(&items[pos + 1U], 2U, items, count, pos + 3U)) {
        return false;
    }
    const uint32_t ff = pm_m[0];
    const vk_premeta_state down_pm = {
        .active = true, .is_rms = false, .slot = 1U, .dim = ff,
        .target_x = ga.y, .xi8 = di8, .xs = ds, .sp_x = ga.sp_y,
    };
    if (!probe_premeta_gemv_res(dev, items, count, pos + 2U, &down_pm, false, nullptr, nullptr)) {
        return false;
    }
    const uint32_t gx = fast_w8_sm_balanced_gx(dev, velri_div_ceil_u32(ff, 8U), ff);
    if (out_act) {
        *out_act = (vk_premeta_action){
            .kind = VK_PM_ACT_GATED, .item_idx = pos, .consumed = 2U,
            .u.gated = {
                .x = pm->target_x, .norm_w = pm->norm_w, .gate_w = pw[0], .up_w = pw[1],
                .gate_scale = pws[0], .up_scale = pws[1], .gate_bias = pb[0], .up_bias = pb[1],
                .mlp_buf = ga.y, .dim = pm->dim, .ff = ff, .gx = gx, .in_meta_cnt = pm->count,
                .norm_flags = pm->norm_flags, .clamp_limit = ga.clamp_limit, .eps = pm->eps,
                .in_slot = pm->slot, .out_slot = 1U, .is_gelu = (ga.act_kind == VELRI_ACT_GELU_TANH),
            },
        };
    }
    if (out_next_pm) { *out_next_pm = down_pm; out_next_pm->count = gx; }
    return true;
}

static bool probe_premeta_lm_head(const velri_backend_device *dev, const velri_submit_item *items,
                                  uint32_t count, uint32_t pos, const vk_premeta_state *pm,
                                  vk_premeta_action *out_act) {
    vk_decode_lin_info li;
    if (pos >= count || !parse_decode_linear(&items[pos], true, false, &li) || li.x != pm->xi8 ||
        li.x_scale != pm->xs || li.k != pm->dim || ((li.k | li.w_stride) & 15U) != 0U ||
        (li.w & 15ULL) != 0U || overlap(li.sp_y, pm->sp_x) ||
        (pm->sp_norm_w.bytes > 0U && overlap(li.sp_y, pm->sp_norm_w))) {
        return false;
    }
    if (out_act) {
        *out_act = (vk_premeta_action){
            .kind = VK_PM_ACT_LM_HEAD, .item_idx = pos, .consumed = 1U,
            .u.lm_head = {
                .x = pm->target_x, .norm_w = pm->norm_w, .w = li.w, .w_scale = li.w_scale,
                .bias = li.has_bias ? li.bias : 0ULL, .logits = li.y, .dim = pm->dim,
                .vocab_size = li.m, .w_stride = li.w_stride,
                .lm_gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(li.m, 8U)),
                .in_meta_cnt = pm->count, .norm_flags = pm->norm_flags, .eps = pm->eps,
                .in_slot = pm->slot, .has_bias = li.has_bias,
            },
        };
    }
    return true;
}

static bool can_consume_rms_at(const velri_backend_device *dev, const velri_submit_item *items,
                               uint32_t count, uint32_t pos, const velri_submit_item *norm_producer,
                               uint32_t xi8_out_idx, uint32_t xs_out_idx,
                               const vk_premeta_state *pm) {
    if (pos >= count || !output_is_dead_from(norm_producer, xi8_out_idx, items, count, pos + 1U) ||
        !output_is_dead_from(norm_producer, xs_out_idx, items, count, pos + 1U)) {
        return false;
    }
    if (probe_premeta_qkv(dev, items, count, pos, pm, nullptr) && pos + 4U < count) {
        vk_quant_info qi;
        uint64_t aout = 0ULL;
        const velri_resolved_region *sr = items[pos + 2U].region;
        const uint32_t qdim = sr->raw.attr.sdpa.n_heads * sr->raw.attr.sdpa.head_dim_k;
        if (item_out_bda(&items[pos + 2U], 0U, &aout) && parse_quant_row(&items[pos + 3U], &qi) &&
            qi.x == aout && qi.k == qdim &&
            output_is_dead_from(&items[pos + 3U], 0U, items, count, pos + 5U) &&
            output_is_dead_from(&items[pos + 3U], 1U, items, count, pos + 5U)) {
            const vk_premeta_state oproj_pm = {
                .active = true, .is_rms = false, .slot = 1U, .dim = qdim, .target_x = aout,
                .xi8 = qi.x_i8, .xs = qi.scale_out, .sp_x = output_span(&items[pos + 2U], 0U),
            };
            if (probe_premeta_gemv_res(dev, items, count, pos + 4U, &oproj_pm, false, nullptr, nullptr))
                return true;
        }
    }
    return probe_premeta_gated(dev, items, count, pos, pm, nullptr, nullptr) ||
           probe_premeta_lm_head(dev, items, count, pos, pm, nullptr);
}

static inline int fast_sdpa_short_pipe(bool f16, bool gqa2) {
    return gqa2 ? (f16 ? PIPE_W8_FAST_SDPA_GQA2_F16KV : PIPE_W8_FAST_SDPA_GQA2_F32)
                : (f16 ? PIPE_W8_FAST_SDPA_SHORT_F16KV : PIPE_W8_FAST_SDPA_SHORT_F32);
}
static inline int fast_sdpa_split_pipe(bool f16, uint32_t group_heads) {
    return (group_heads > 1U) ? PIPE_ATTENTION_GROUPED_F16KV
                              : (f16 ? PIPE_ATTENTION_SPLITKV_F16KV : PIPE_ATTENTION_SPLITKV_F32);
}
static inline int fast_gemv_res_pipe(uint32_t k, uint32_t gx, uint32_t m) {
    return (k <= 4096U && gx * 16U >= m) ? PIPE_W8_FAST_GEMV_RES_S : PIPE_W8_FAST_GEMV_RES;
}
static inline vk_premeta_state make_rms_premeta(uint8_t slot, uint32_t count, const vk_rms_info *r,
                                                uint64_t xi8, uint64_t xs) {
    return (vk_premeta_state){
        .active = true, .is_rms = true, .slot = slot, .count = count, .dim = r->dim,
        .norm_flags = (r->unit_offset ? 1U : 0U) | (r->has_weight ? 2U : 0U),
        .target_x = r->x, .norm_w = r->w, .xi8 = xi8, .xs = xs, .sp_x = r->sp_x,
        .sp_norm_w = r->sp_w, .eps = r->eps,
    };
}

static bool try_match_next_norm_quant(const velri_backend_device *dev,
                                      const velri_submit_item *items, uint32_t count,
                                      uint32_t nq_pos, uint64_t exp_res, vk_device_span sp_res,
                                      uint32_t exp_m, vk_rms_info *out_norm, uint64_t *out_xi8,
                                      uint64_t *out_xs) {
    if (nq_pos + 1U >= count || !parse_norm_quant_region(&items[nq_pos], out_norm, out_xi8, out_xs) ||
        (exp_res != 0ULL && (out_norm->x != exp_res || out_norm->dim != exp_m ||
                             (out_norm->has_weight && overlap(out_norm->sp_w, sp_res)))) ||
        !output_is_dead_from(&items[nq_pos], 0U, items, count, nq_pos + 1U)) {
        return false;
    }
    const vk_premeta_state next_pm = make_rms_premeta(0U, 1U, out_norm, *out_xi8, *out_xs);
    return can_consume_rms_at(dev, items, count, nq_pos + 1U, &items[nq_pos], 1U, 2U, &next_pm);
}

static void fill_gemv_res_action(const velri_backend_device *dev, uint32_t pos, uint32_t consumed,
                                 const vk_premeta_state *pm, uint64_t w, uint64_t w_scale,
                                 uint64_t bias, bool has_bias, uint64_t res, uint32_t m,
                                 bool write_meta, bool emit_term_rms, const vk_rms_info *norm,
                                 uint64_t next_xi8, uint64_t next_xs, vk_premeta_action *out_act,
                                 vk_premeta_state *out_next_pm) {
    const uint32_t gx = fast_w8_sm_balanced_gx(dev, velri_div_ceil_u32(m, 16U), m);
    const uint32_t nf = (write_meta || emit_term_rms)
                            ? ((norm->unit_offset ? 1U : 0U) | (norm->has_weight ? 2U : 0U))
                            : 0U;
    if (out_act) {
        *out_act = (vk_premeta_action){
            .kind = VK_PM_ACT_GEMV_RES, .item_idx = pos, .consumed = consumed,
            .u.gemv_res = {
                .x_in = pm->target_x, .w = w, .w_scale = w_scale, .bias = has_bias ? bias : 0ULL,
                .res = res, .next_norm_w = (write_meta || emit_term_rms) ? norm->w : 0ULL,
                .term_norm_y = emit_term_rms ? norm->y : 0ULL, .m = m, .k = pm->dim, .gx = gx,
                .in_meta_cnt = pm->count, .next_norm_flags = nf,
                .term_eps = emit_term_rms ? norm->eps : 0.0f, .in_slot = pm->slot, .out_slot = 0U,
                .has_bias = has_bias, .write_meta = write_meta, .emit_term_rms = emit_term_rms,
            },
        };
    }
    if (out_next_pm) {
        *out_next_pm = write_meta ? make_rms_premeta(0U, gx, norm, next_xi8, next_xs)
                                  : (vk_premeta_state){0};
    }
}

static bool probe_premeta_gemv_res(const velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, uint32_t pos, const vk_premeta_state *pm,
                                   bool allow_next_norm_lookahead, vk_premeta_action *out_act,
                                   vk_premeta_state *out_next_pm) {
    if (pos >= count || (pm->dim & 15U) != 0U) return false;

    /* Form B: REGION(LINEAR_RESIDUAL, W8A8, rows==1) [+ opt REGION(NORM_QUANT)]. */
    if (item_is_region(&items[pos], VELRI_REGION_LINEAR_RESIDUAL)) {
        const velri_resolved_region *reg = items[pos].region;
        uint32_t rows = 0U;
        uint64_t xb = 0ULL, wb = 0ULL, bb = 0ULL, xsb = 0ULL, wsb = 0ULL, ri = 0ULL, ro = 0ULL;
        const bool has_b = reg->input_present[2];
        const uint32_t m = (uint32_t)reg->inputs[1].dims[0];
        if (velri_linear_classify(&reg->raw.attr.linear_residual.desc) != VELRI_LIN_W8A8_F32 ||
            velri_region_active_rows(reg, items[pos].params, &rows) != VELRI_OK || rows != 1U ||
            m == 0U || reg->inputs[0].dims[1] != pm->dim || reg->inputs[1].strides[0] != pm->dim ||
            !item_in_bda(&items[pos], 0U, &xb) || !item_in_bda(&items[pos], 1U, &wb) ||
            !item_in_bda(&items[pos], 3U, &xsb) || !item_in_bda(&items[pos], 4U, &wsb) ||
            !item_in_bda(&items[pos], 5U, &ri) || !item_out_bda(&items[pos], 0U, &ro) ||
            (has_b && !item_in_bda(&items[pos], 2U, &bb)) || xb != pm->xi8 || xsb != pm->xs ||
            ri != ro || (wb & 15ULL) != 0ULL) {
            return false;
        }
        const vk_device_span sp_res = output_span(&items[pos], 0U);
        if (overlap(pm->sp_x, sp_res)) return false;
        vk_rms_info nq_norm = {0};
        uint64_t nq_xi8 = 0ULL, nq_xs = 0ULL;
        const bool wm = allow_next_norm_lookahead &&
                        try_match_next_norm_quant(dev, items, count, pos + 1U, ro, sp_res, m,
                                                  &nq_norm, &nq_xi8, &nq_xs);
        fill_gemv_res_action(dev, pos, wm ? 2U : 1U, pm, wb, wsb, bb, has_b, ro, m, wm, false,
                             &nq_norm, nq_xi8, nq_xs, out_act, out_next_pm);
        return true;
    }

    /* Forms A (quant=true / terminal quant=false) and C start with LINEAR(W8A8, rows==1). */
    vk_decode_lin_info li;
    if (pos + 1U >= count || !parse_decode_linear(&items[pos], true, false, &li) || li.x != pm->xi8 ||
        li.x_scale != pm->xs || li.k != pm->dim || li.w_stride != pm->dim ||
        (li.w & 15ULL) != 0ULL) {
        return false;
    }

    /* Form A (quant=true) & Form A-terminal (tied-embedding LM head, quant=false). */
    if (item_is_region(&items[pos + 1U], VELRI_REGION_ADD_RMSNORM)) {
        const bool quant = items[pos + 1U].region->raw.attr.add_rmsnorm.quantize_out;
        vk_add_rms_region_info ar;
        if (parse_add_rmsnorm_region(&items[pos + 1U], quant, quant ? 16U : 0U, &ar) &&
            ar.delta == li.y && ar.norm.dim == li.m && !overlap(pm->sp_x, ar.norm.sp_x) &&
            (!ar.norm.has_weight || !overlap(ar.norm.sp_w, ar.norm.sp_x)) &&
            output_is_dead_from(&items[pos], 0U, items, count, pos + 2U)) {
            if (!quant) {
                fill_gemv_res_action(dev, pos, 2U, pm, li.w, li.w_scale, li.bias, li.has_bias,
                                     ar.norm.x, li.m, false, true, &ar.norm, 0ULL, 0ULL, out_act,
                                     out_next_pm);
                return true;
            }
            if (output_is_dead_from(&items[pos + 1U], 1U, items, count, pos + 2U)) {
                const vk_premeta_state next_pm =
                    make_rms_premeta(0U, 1U, &ar.norm, ar.x_i8, ar.scale_out);
                const bool next_ok =
                    allow_next_norm_lookahead
                        ? can_consume_rms_at(dev, items, count, pos + 2U, &items[pos + 1U], 2U, 3U,
                                             &next_pm)
                        : (pos + 2U < count &&
                           (item_is_region(&items[pos + 2U], VELRI_REGION_MULTI_LINEAR) ||
                            item_is_op(&items[pos + 2U], VELRI_OP_LINEAR)));
                if (next_ok) {
                    fill_gemv_res_action(dev, pos, 2U, pm, li.w, li.w_scale, li.bias, li.has_bias,
                                         ar.norm.x, li.m, true, false, &ar.norm, ar.x_i8,
                                         ar.scale_out, out_act, out_next_pm);
                    return true;
                }
            }
        }
    }

    /* Form C: LINEAR(W8A8) + VEC_AXPBY(res += y) [+ opt REGION(NORM_QUANT)]. */
    vk_axpby_info add;
    if (parse_axpby_add_inplace(&items[pos + 1U], &add) && add.b == li.y && add.count == li.m &&
        !overlap(pm->sp_x, add.sp_y) && !overlap(add.sp_y, li.sp_y) &&
        output_is_dead_from(&items[pos], 0U, items, count, pos + 2U)) {
        vk_rms_info nq_norm = {0};
        uint64_t nq_xi8 = 0ULL, nq_xs = 0ULL;
        const bool wm = allow_next_norm_lookahead &&
                        try_match_next_norm_quant(dev, items, count, pos + 2U, add.y, add.sp_y,
                                                  li.m, &nq_norm, &nq_xi8, &nq_xs);
        fill_gemv_res_action(dev, pos, wm ? 3U : 2U, pm, li.w, li.w_scale, li.bias, li.has_bias,
                             add.y, li.m, wm, false, &nq_norm, nq_xi8, nq_xs, out_act, out_next_pm);
        return true;
    }
    return false;
}

static void init_premeta_embed_action(vk_premeta_action *out_act, vk_premeta_state *out_pm,
                                      uint32_t item_idx, uint32_t consumed, uint64_t tids,
                                      uint64_t ew, uint32_t vocab, uint32_t es, uint32_t edtype,
                                      float escale, const vk_rms_info *r0, uint64_t xi8,
                                      uint64_t xs) {
    *out_pm = make_rms_premeta(0U, 1U, r0, xi8, xs);
    *out_act = (vk_premeta_action){
        .kind = VK_PM_ACT_EMBED, .item_idx = item_idx, .consumed = consumed,
        .u.embed = {
            .token_ids = tids, .embed_w = ew, .next_norm_w = r0->w, .x_out = r0->x,
            .dim = r0->dim, .vocab_size = vocab, .embed_stride = es, .embed_dtype = edtype,
            .norm_flags = out_pm->norm_flags, .embed_scale = escale, .out_slot = 0U,
        },
    };
}

bool velri_vk_plan_premeta_capture(const velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, vk_premeta_plan *out) {
    memset(out, 0, sizeof(*out));
    if (!dev || !items || count == 0U || dev->subgroup_size != 32U ||
        dev->max_wg_invocations < 512U || dev->max_wg_size_x < 512U) {
        return false;
    }

    vk_premeta_action *acts = (vk_premeta_action *)calloc(count, sizeof(*acts));
    if (!acts) return false;
    uint32_t num_actions = 0U, chain_start_item = 0U, chain_start_act = 0U;
    vk_premeta_state pm = {0};
    bool skip_sdpa_append = false;

    for (uint32_t i = 0U; i < count;) {
        /* Case 0: SDPA immediately following VK_PM_ACT_QKV (kv_append already fused). */
        if (skip_sdpa_append) {
            vk_sdpa_info si;
            vk_quant_info qi;
            if (i + 2U < count && parse_sdpa_target(&items[i], 1U, 0U, 0U, 0U, &si) &&
                parse_quant_row(&items[i + 1U], &qi) && qi.x == si.y &&
                qi.k == si.nh * si.aa.d_k &&
                output_is_dead_from(&items[i + 1U], 0U, items, count, i + 3U) &&
                output_is_dead_from(&items[i + 1U], 1U, items, count, i + 3U)) {
                const velri_resolved_region *sr = items[i].region;
                const uint32_t hd = si.aa.d_k, sw = sr->raw.attr.sdpa.sliding_window;
                const uint32_t gqa = si.nh / si.nkvh;
                vk_premeta_action *act = &acts[num_actions++];
                *act = (vk_premeta_action){
                    .kind = VK_PM_ACT_SDPA, .item_idx = i, .consumed = 2U,
                    .u.sdpa = {
                        .q_buf = si.q, .attn_out = si.y, .k_cache = si.kc, .v_cache = si.vc,
                        .n_heads = si.nh, .n_kv_heads = si.nkvh, .head_dim = hd,
                        .k_head_stride = si.khs, .k_row_stride = si.krs,
                        .v_head_stride = si.vhs, .v_row_stride = si.vrs, .sliding_window = sw,
                        .causal_flags = si.causal_flags, .max_ctx = si.aa.max_ctx,
                        .attn_scale = si.aa.scale, .out_slot = 1U, .kv_is_f16 = si.f16,
                        .use_gqa2_4slice =
                            (gqa >= 2U && (gqa & 1U) == 0U && (hd == 64U || hd == 128U)),
                    },
                };
                velri_vk_init_splitkv_policy(dev, sr, si.q | si.kc | si.vc,
                                             (size_t)VK_SPLITK_MAX_BYTES, true,
                                             &act->u.sdpa.splitkv_pol);
                const uint32_t eff_kv = (sw > 0U && sw < si.aa.max_ctx) ? sw : si.aa.max_ctx;
                act->u.sdpa.max_splits = velri_vk_choose_split_kv(&act->u.sdpa.splitkv_pol, eff_kv);
                skip_sdpa_append = false;
                pm = (vk_premeta_state){
                    .active = true, .is_rms = false, .slot = 1U, .count = si.nh * 2U,
                    .dim = si.nh * hd, .target_x = si.y, .xi8 = qi.x_i8, .xs = qi.scale_out,
                    .sp_x = si.sp_y,
                };
                i += 2U;
                continue;
            }
            goto rollback_chain;
        }

        /* Case 1: RMS pre-meta active -> match QKV, Gated MLP, or LM Head. */
        if (pm.active && pm.is_rms) {
            vk_premeta_state next_pm;
            if (probe_premeta_qkv(dev, items, count, i, &pm, &acts[num_actions])) {
                num_actions++; pm = (vk_premeta_state){0}; skip_sdpa_append = true; i += 2U; continue;
            }
            if (probe_premeta_gated(dev, items, count, i, &pm, &acts[num_actions], &next_pm)) {
                num_actions++; pm = next_pm; i += 2U; continue;
            }
            if (probe_premeta_lm_head(dev, items, count, i, &pm, &acts[num_actions])) {
                num_actions++; pm = (vk_premeta_state){0}; i += 1U; continue;
            }
            goto rollback_chain;
        }
        /* Case 2: Amax pre-meta active -> match O-proj or Down-proj GEMV + Residual. */
        if (pm.active) {
            vk_premeta_state next_pm;
            if (probe_premeta_gemv_res(dev, items, count, i, &pm, true, &acts[num_actions], &next_pm)) {
                i += acts[num_actions++].consumed; pm = next_pm; continue;
            }
            goto rollback_chain;
        }

        /* Case 3: Idle -> start chain (GATHER+NORM_QUANT or standalone NORM_QUANT) or GENERIC. */
        chain_start_item = i; chain_start_act = num_actions;
        if (item_is_op(&items[i], VELRI_OP_GATHER) && velri_op_gather_has_indices(items[i].op)) {
            const velri_resolved_op *op = items[i].op;
            uint32_t g_rows = 0U, dim = (uint32_t)op->inputs[0].dims[1], es = (uint32_t)op->inputs[0].strides[0];
            uint64_t ew = 0ULL, tids = 0ULL, xo = 0ULL;
            const vk_device_span sp_xo = output_span(&items[i], 0U);
            const velri_dtype et = op->inputs[0].dtype;
            if (velri_op_active_rows(op, items[i].params, &g_rows) == VELRI_OK && g_rows == 1U &&
                op->outputs[0].dtype == VELRI_DTYPE_F32 && op->inputs[1].dtype == VELRI_DTYPE_I32 &&
                (et == VELRI_DTYPE_F32 || et == VELRI_DTYPE_F16 || et == VELRI_DTYPE_BF16) &&
                item_in_bda(&items[i], 0U, &ew) && item_in_bda(&items[i], 1U, &tids) &&
                item_out_bda(&items[i], 0U, &xo) && ((xo | ew) & 15ULL) == 0ULL && dim > 0U &&
                (dim & 15U) == 0U && (es & 3U) == 0U &&
                !overlap(sp_xo, input_span(&items[i], 0U)) && !overlap(sp_xo, input_span(&items[i], 1U))) {
                float escale = 1.0f;
                uint32_t norm_idx = i + 1U;
                if (norm_idx < count && item_is_op(&items[norm_idx], VELRI_OP_VEC_AXPBY) &&
                    items[norm_idx].op->raw.attr.axpby.beta == 0.0f &&
                    items[norm_idx].op->raw.attr.axpby.alpha != 0.0f) {
                    uint32_t sn = 0U;
                    uint64_t sx = 0ULL, sy = 0ULL;
                    if (velri_op_effective_elemwise_count(items[norm_idx].op, &items[norm_idx].op->inputs[0],
                                                          items[norm_idx].params, &sn) == VELRI_OK &&
                        sn == dim && item_in_bda(&items[norm_idx], 0U, &sx) &&
                        item_out_bda(&items[norm_idx], 0U, &sy) && sx == xo && sy == xo) {
                        escale = items[norm_idx++].op->raw.attr.axpby.alpha;
                    }
                }
                vk_rms_info r0;
                uint64_t xi8 = 0ULL, xs = 0ULL;
                if (try_match_next_norm_quant(dev, items, count, norm_idx, xo, sp_xo, dim, &r0, &xi8, &xs)) {
                    const uint32_t edtype = (et == VELRI_DTYPE_F32) ? 1U : ((et == VELRI_DTYPE_F16) ? 2U : 3U);
                    init_premeta_embed_action(&acts[num_actions++], &pm, i, (norm_idx - i) + 1U,
                                              tids, ew, (uint32_t)op->inputs[0].dims[0], es, edtype,
                                              escale, &r0, xi8, xs);
                    i = norm_idx + 1U;
                    continue;
                }
            }
        }
        vk_rms_info r0;
        uint64_t xi8 = 0ULL, xs = 0ULL;
        if (try_match_next_norm_quant(dev, items, count, i, 0ULL, (vk_device_span){0}, 0U, &r0, &xi8, &xs)) {
            init_premeta_embed_action(&acts[num_actions++], &pm, i, 1U, 0ULL, 0ULL, 0U, 0U, 0U, 1.0f,
                                      &r0, xi8, xs);
            i += 1U;
            continue;
        }
        acts[num_actions++] = (vk_premeta_action){.kind = VK_PM_ACT_GENERIC, .item_idx = i++, .consumed = 1U};
        continue;

    rollback_chain:
        num_actions = chain_start_act; i = chain_start_item;
        pm = (vk_premeta_state){0}; skip_sdpa_append = false;
        acts[num_actions++] = (vk_premeta_action){.kind = VK_PM_ACT_GENERIC, .item_idx = i++, .consumed = 1U};
    }

    if (pm.active || skip_sdpa_append) {
        num_actions = chain_start_act;
        for (uint32_t j = chain_start_item; j < count; ++j)
            acts[num_actions++] = (vk_premeta_action){.kind = VK_PM_ACT_GENERIC, .item_idx = j, .consumed = 1U};
    }

    uint32_t num_qkv_slabs = 0U, num_sdpa_layers = 0U, num_lm_heads = 0U;
    uint32_t num_qkv_or_gated = 0U, num_generic = 0U, max_meta_wgs = 1U, max_lm_dim = 0U;
    size_t max_skv_bytes = 0U;
    uint32_t long_kv_min = UINT32_MAX;
    bool any_split_sdpa = false, has_generic_sdpa = false, need_pipe[PIPE_COUNT] = {false};

    for (uint32_t a = 0U; a < num_actions; ++a) {
        vk_premeta_action *act = &acts[a];
        switch (act->kind) {
        case VK_PM_ACT_EMBED: need_pipe[PIPE_W8_FAST_EMBED] = true; break;
        case VK_PM_ACT_QKV:
            act->u.qkv.ep_slab_idx = num_qkv_slabs++;
            num_qkv_or_gated++;
            need_pipe[act->u.qkv.kv_is_f16 ? PIPE_W8_FAST_QKV_F16KV : PIPE_W8_FAST_QKV_F32] = true;
            break;
        case VK_PM_ACT_SDPA: {
            typeof(act->u.sdpa) *s = &act->u.sdpa;
            s->sdpa_idx = num_sdpa_layers++;
            if (s->n_heads * 2U > max_meta_wgs) max_meta_wgs = s->n_heads * 2U;
            need_pipe[fast_sdpa_short_pipe(s->kv_is_f16, s->use_gqa2_4slice)] = true;
            size_t lbytes = 0U;
            if (s->max_splits >= 2U &&
                velri_vk_splitkv_layout(s->max_splits, s->splitkv_pol.n_heads, s->splitkv_pol.d_v,
                                        nullptr, &lbytes)) {
                any_split_sdpa = true;
                if (lbytes > max_skv_bytes) max_skv_bytes = lbytes;
                if (s->splitkv_pol.min_len < long_kv_min) long_kv_min = s->splitkv_pol.min_len;
                need_pipe[PIPE_SDPA_INDIRECT_SETUP] = true;
                need_pipe[PIPE_W8_FAST_SDPA_REDUCE_F32] = true;
                need_pipe[fast_sdpa_split_pipe(s->kv_is_f16, s->splitkv_pol.group_heads)] = true;
            }
            break;
        }
        case VK_PM_ACT_GEMV_RES: {
            const typeof(act->u.gemv_res) *g = &act->u.gemv_res;
            need_pipe[fast_gemv_res_pipe(g->k, g->gx, g->m)] = true;
            if (g->emit_term_rms) need_pipe[PIPE_RMSNORM_F32] = true;
            if (g->write_meta && g->gx > max_meta_wgs) max_meta_wgs = g->gx;
            break;
        }
        case VK_PM_ACT_GATED:
            num_qkv_or_gated++; need_pipe[PIPE_W8_FAST_GATED] = true;
            if (act->u.gated.gx > max_meta_wgs) max_meta_wgs = act->u.gated.gx;
            break;
        case VK_PM_ACT_LM_HEAD:
            num_lm_heads++;
            need_pipe[PIPE_W8_FAST_PREMETA_RMS_QUANT] = true;
            need_pipe[PIPE_GEMV_W8A8] = true;
            if (act->u.lm_head.dim > max_lm_dim) max_lm_dim = act->u.lm_head.dim;
            break;
        case VK_PM_ACT_GENERIC:
            num_generic++;
            if (item_is_region(&items[act->item_idx], VELRI_REGION_SDPA) ||
                item_is_region(&items[act->item_idx], VELRI_REGION_STREAM_MIX)) {
                has_generic_sdpa = true;
            }
            break;
        }
    }

    if (num_qkv_or_gated == 0U || has_generic_sdpa) { free(acts); return false; }
    for (int pid = 0; pid < PIPE_COUNT; ++pid)
        if (need_pipe[pid] && velri_vk_load_pipe(dev, pid) == VK_NULL_HANDLE) { free(acts); return false; }
    if (!any_split_sdpa) long_kv_min = 0U;

    const size_t meta_slot_bytes = velri_align_up((size_t)max_meta_wgs * 8U, 256U);
    const size_t xi8_bytes = (max_lm_dim > 0U) ? velri_align_up((size_t)max_lm_dim, 256U) : 0U;
    *out = (vk_premeta_plan){
        .actions = acts, .num_actions = num_actions, .num_qkv_slabs = num_qkv_slabs,
        .num_sdpa_layers = num_sdpa_layers, .num_lm_heads = num_lm_heads,
        .meta_slot_bytes = meta_slot_bytes, .xi8_bytes = xi8_bytes,
        .fast_buf_bytes = meta_slot_bytes * 2U + xi8_bytes + 256U,
        .arg_slab_bytes = (size_t)num_qkv_slabs * fast_w8_ep_stride() + (size_t)num_generic * 512U + 256U,
        .max_skv_bytes = max_skv_bytes, .long_kv_min = long_kv_min, .any_split_sdpa = any_split_sdpa,
    };
    return true;
}

bool velri_vk_write_premeta_slabs(const vk_premeta_plan *pm, uint64_t step_bda,
                                  vk_arg_writer *args_w, uint64_t *out_base_bda,
                                  size_t *out_stride) {
    const size_t stride = fast_w8_ep_stride();
    if (pm->num_qkv_slabs == 0U) { *out_base_bda = 0ULL; *out_stride = stride; return true; }
    uint64_t base_bda = 0ULL;
    uint8_t *raw = (uint8_t *)velri_vk_arg_writer_alloc(
        args_w, (size_t)pm->num_qkv_slabs * stride, &base_bda);
    if (!raw) return false;
    for (uint32_t a = 0U; a < pm->num_actions; ++a) {
        const vk_premeta_action *act = &pm->actions[a];
        if (act->kind != VK_PM_ACT_QKV) continue;
        const typeof(act->u.qkv) *q = &act->u.qkv;
        const vk_fast_qkv_ep_slab slab = {
            .q_scale = q->q_scale, .k_scale = q->k_scale, .v_scale = q->v_scale,
            .q_bias = q->q_bias, .k_bias = q->k_bias, .v_bias = q->v_bias,
            .q_out = q->q_buf, .k_cache = q->k_cache, .v_cache = q->v_cache,
            .cos_tbl = q->cos_tbl, .sin_tbl = q->sin_tbl, .step = step_bda,
            .k_head_stride = q->k_head_stride, .k_row_stride = q->k_row_stride,
            .v_head_stride = q->v_head_stride, .v_row_stride = q->v_row_stride,
            .max_ctx = q->max_ctx,
        };
        memcpy(raw + (size_t)q->ep_slab_idx * stride, &slab, sizeof(slab));
    }
    *out_base_bda = base_bda; *out_stride = stride;
    return true;
}

void velri_vk_fill_premeta_sdpa_descs(const vk_premeta_plan *pm, void *out_descs) {
    vk_sdpa_layer_desc *desc_map = (vk_sdpa_layer_desc *)out_descs;
    for (uint32_t a = 0U; a < pm->num_actions; ++a) {
        const vk_premeta_action *act = &pm->actions[a];
        if (act->kind != VK_PM_ACT_SDPA) continue;
        const typeof(act->u.sdpa) *s = &act->u.sdpa;
        const vk_splitkv_policy *pol = &s->splitkv_pol;
        desc_map[s->sdpa_idx] = (vk_sdpa_layer_desc){
            .n_heads = pol->n_heads, .n_kv_heads = pol->n_kv_heads, .d_k = s->head_dim,
            .d_v = pol->d_v, .max_ctx = s->max_ctx, .sliding_window = s->sliding_window,
            .min_len = pol->min_len, .split_limit = pol->split_limit,
            .group_heads = pol->group_heads, .target_wgs = pol->target_wgs,
            .keys_per_split = pol->keys_per_split, .max_splits_cap = s->max_splits,
            .can_slice_decode = s->use_gqa2_4slice ? 2U : 1U, .causal = s->causal_flags,
        };
    }
}

velri_status velri_vk_emit_premeta_capture(velri_backend_device *dev,
                                           const vk_premeta_emit_ctx *emit,
                                           vk_encoded_dispatch *out_enc, uint32_t out_cap,
                                           uint32_t *out_num_enc) {
    const vk_premeta_plan *pm = emit->plan;
    const bool need_setup = emit->is_long && pm->any_split_sdpa;
    const uint64_t meta_slots[2] = {emit->fast_meta_bda, emit->fast_meta_bda + pm->meta_slot_bytes};
    const uint64_t xi8_bda = meta_slots[1] + pm->meta_slot_bytes;
    const uint64_t xsc_bda = xi8_bda + pm->xi8_bytes;
    VkPipeline pipe_setup =
        need_setup ? velri_vk_load_pipe(dev, PIPE_SDPA_INDIRECT_SETUP) : VK_NULL_HANDLE;
    if (need_setup && !pipe_setup) return VELRI_ERR_UNSUPPORTED;

    uint32_t n = 0U;
    bool setup_emitted = !need_setup;
    if (!setup_emitted && (pm->num_actions == 0U || pm->actions[0].kind != VK_PM_ACT_EMBED)) {
        if (n >= out_cap) return VELRI_ERR_OVERFLOW;
        memset(&out_enc[n], 0, sizeof(out_enc[n]));
        velri_vk_fill_sdpa_indirect_setup_stage(pipe_setup, emit->step_bda, emit->layer_desc_bda,
                                                emit->indirect_bda, pm->num_sdpa_layers, true,
                                                &out_enc[n].stages[0]);
        out_enc[n].num_stages = 1U; out_enc[n++].fused = true;
        setup_emitted = true;
    }

    for (uint32_t a = 0U; a < pm->num_actions; ++a) {
        const vk_premeta_action *act = &pm->actions[a];
        if (act->kind != VK_PM_ACT_GENERIC && n >= out_cap) return VELRI_ERR_OVERFLOW;
        switch (act->kind) {
        case VK_PM_ACT_EMBED: {
            const typeof(act->u.embed) *e = &act->u.embed;
            VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_W8_FAST_EMBED);
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
            vk_fast_embed_args ea = {
                .token_ids = e->token_ids, .embed_w = e->embed_w, .next_norm_w = e->next_norm_w,
                .x_out = e->x_out, .meta_out = meta_slots[e->out_slot & 1U], .dim4 = e->dim / 4U,
                .vocab_size = e->vocab_size, .embed_stride = e->embed_stride,
                .embed_dtype = e->embed_dtype, .norm_flags = e->norm_flags, .embed_scale = e->embed_scale,
            };
            memset(&out_enc[n], 0, sizeof(out_enc[n]));
            uint32_t stg = 0U;
            if (!setup_emitted) {
                velri_vk_fill_sdpa_indirect_setup_stage(pipe_setup, emit->step_bda, emit->layer_desc_bda,
                                                        emit->indirect_bda, pm->num_sdpa_layers, false,
                                                        &out_enc[n].stages[stg++]);
                setup_emitted = true;
            }
            set_dispatch_stage(&out_enc[n].stages[stg], pipe, &ea, sizeof(ea), 1U, 1U, 1U);
            if (stg > 0U) {
                out_enc[n].stages[stg].no_barrier_before = true;
                out_enc[n].stages[stg].indirect_barrier_after = true;
            }
            out_enc[n].num_stages = stg + 1U; out_enc[n].consumed = act->consumed; out_enc[n++].fused = true;
            break;
        }
        case VK_PM_ACT_QKV: {
            const typeof(act->u.qkv) *q = &act->u.qkv;
            VkPipeline pipe = velri_vk_load_pipe(dev, q->kv_is_f16 ? PIPE_W8_FAST_QKV_F16KV : PIPE_W8_FAST_QKV_F32);
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
            vk_fast_qkv_direct_args qa = {
                .x = q->x, .norm_w = q->norm_w, .meta_in = meta_slots[q->in_slot & 1U],
                .qw = q->qw, .kw = q->kw, .vw = q->vw,
                .ep = emit->qkv_ep_base_bda + (uint64_t)q->ep_slab_idx * emit->qkv_ep_stride,
                .q_pairs = (q->n_heads * q->head_dim) >> 1U, .kv_pairs = (q->n_kv_heads * q->head_dim) >> 1U,
                .k16 = q->dim / 16U, .half_dim = q->head_dim >> 1U, .meta_count = q->in_meta_cnt,
                .flags = q->norm_flags | ((q->causal_flags & 2U) ? 4U : 0U), .eps = q->eps, .grid_x = q->gx,
            };
            finish_fused_stage(&out_enc[n++], pipe, &qa, sizeof(qa), q->gx, 1U, act->consumed, false);
            break;
        }
        case VK_PM_ACT_SDPA: {
            const typeof(act->u.sdpa) *s = &act->u.sdpa;
            VkPipeline pipe_short = velri_vk_load_pipe(dev, fast_sdpa_short_pipe(s->kv_is_f16, s->use_gqa2_4slice));
            if (!pipe_short) return VELRI_ERR_UNSUPPORTED;
            const uint64_t meta_out = meta_slots[s->out_slot & 1U];
            vk_fast_sdpa_args s0 = {
                .q = s->q_buf, .k_cache = s->k_cache, .v_cache = s->v_cache, .out_buf = s->attn_out,
                .meta_out = meta_out, .step = emit->step_bda, .n_heads = s->n_heads,
                .gqa_group = s->n_heads / s->n_kv_heads, .head_dim = s->head_dim,
                .k_head_stride = s->k_head_stride, .k_row_stride = s->k_row_stride,
                .v_head_stride = s->v_head_stride, .v_row_stride = s->v_row_stride,
                .max_ctx = s->max_ctx, .sliding_window = s->sliding_window,
                .causal_flags = s->causal_flags, .scale = s->attn_scale,
            };
            if (!(emit->is_long && s->max_splits >= 2U)) {
                finish_fused_stage(&out_enc[n++], pipe_short, &s0, sizeof(s0),
                                   s->use_gqa2_4slice ? (s->n_heads / 2U) : s->n_heads,
                                   s->use_gqa2_4slice ? 4U : 2U, act->consumed, false);
                break;
            }
            const vk_splitkv_policy *pol = &s->splitkv_pol;
            VkPipeline pipe_skv = velri_vk_load_pipe(dev, fast_sdpa_split_pipe(s->kv_is_f16, pol->group_heads));
            VkPipeline pipe_sred = velri_vk_load_pipe(dev, PIPE_W8_FAST_SDPA_REDUCE_F32);
            if (!pipe_skv || !pipe_sred) return VELRI_ERR_UNSUPPORTED;
            const VkDeviceSize ind_off = (VkDeviceSize)s->sdpa_idx * VK_SDPA_INDIRECT_ENTRY_BYTES;
            const uint64_t ind_entry = emit->indirect_bda + (uint64_t)ind_off;
            const bool guaranteed = (velri_vk_choose_split_kv(pol, pm->long_kv_min) >= 2U);
            memset(&out_enc[n], 0, sizeof(out_enc[n]));
            uint32_t ns = 0U;
            if (!guaranteed)
                set_indirect_dispatch_stage(&out_enc[n].stages[ns++], pipe_short, &s0, sizeof(s0),
                                            emit->indirect_buf, ind_off + VK_SDPA_INDIRECT_SINGLE_BYTES);
            vk_split_kv_args skv_a = {
                .q = s->q_buf, .k_cache = s->k_cache, .v_cache = s->v_cache, .partials = emit->splitkv_bda,
                .step_params = emit->step_bda, .indirect_entry = ind_entry, .n_heads = s->n_heads,
                .n_kv_heads = s->n_kv_heads, .d_k = s->head_dim, .d_v = s->head_dim, .max_ctx = s->max_ctx,
                .part_stride = pol->part_stride, .k_head_stride = s->k_head_stride,
                .k_row_stride = s->k_row_stride, .v_head_stride = s->v_head_stride,
                .v_row_stride = s->v_row_stride, .sliding_window = s->sliding_window,
                .causal = s->causal_flags, .n_splits = 2U, .group_heads = pol->group_heads,
                .scale = s->attn_scale,
            };
            set_indirect_dispatch_stage(&out_enc[n].stages[ns], pipe_skv, &skv_a, sizeof(skv_a),
                                        emit->indirect_buf, ind_off + VK_SDPA_INDIRECT_SPLIT_BYTES);
            if (!guaranteed) out_enc[n].stages[ns].no_barrier_before = true;
            ns++;
            vk_fast_sdpa_reduce_args ra = {
                .partials = emit->splitkv_bda, .attn_out = s->attn_out, .meta_out = meta_out,
                .indirect_entry = ind_entry, .n_heads = s->n_heads, .head_dim = s->head_dim,
                .part_stride = pol->part_stride,
            };
            set_indirect_dispatch_stage(&out_enc[n].stages[ns++], pipe_sred, &ra, sizeof(ra),
                                        emit->indirect_buf, ind_off + VK_SDPA_INDIRECT_REDUCE_BYTES);
            out_enc[n].num_stages = ns; out_enc[n].consumed = act->consumed;
            out_enc[n].fused = true; out_enc[n++].splitk_kind = VK_SPLITK_ATTN;
            break;
        }
        case VK_PM_ACT_GEMV_RES: {
            const typeof(act->u.gemv_res) *g = &act->u.gemv_res;
            VkPipeline pipe_gr = velri_vk_load_pipe(dev, fast_gemv_res_pipe(g->k, g->gx, g->m));
            if (!pipe_gr) return VELRI_ERR_UNSUPPORTED;
            vk_fast_gemv_res_direct_args ga = {
                .x = g->x_in, .meta_in = meta_slots[g->in_slot & 1U], .w = g->w,
                .w_scale = g->w_scale, .bias = g->has_bias ? g->bias : 0ULL, .residual = g->res,
                .next_norm_w = g->write_meta ? g->next_norm_w : 0ULL,
                .meta_out = g->write_meta ? meta_slots[g->out_slot & 1U] : 0ULL,
                .channels = g->m, .k16 = g->k / 16U, .stride16 = g->k / 16U,
                .meta_count = g->in_meta_cnt,
                .next_norm_flags = g->write_meta ? (g->next_norm_flags | 4U) : 0U, .grid_x = g->gx,
            };
            finish_fused_stage(&out_enc[n], pipe_gr, &ga, sizeof(ga), g->gx, 1U, act->consumed, false);
            if (g->emit_term_rms) {
                VkPipeline pipe_rms = velri_vk_load_pipe(dev, PIPE_RMSNORM_F32);
                if (!pipe_rms) return VELRI_ERR_UNSUPPORTED;
                const bool has_w = (g->next_norm_flags & 2U) != 0U;
                vk_rms_norm_args rargs = {
                    .x = g->res, .w = has_w ? g->next_norm_w : 0ULL, .y = g->term_norm_y,
                    .rows = 1U, .dim = g->m, .x_stride = g->m, .y_stride = g->m, .eps = g->term_eps,
                    .has_weight = has_w ? 1U : 0U, .unit_offset = (g->next_norm_flags & 1U) ? 1U : 0U,
                    .grid_x = 1U,
                };
                set_dispatch_stage(&out_enc[n].stages[1], pipe_rms, &rargs, sizeof(rargs), 1U, 1U, 1U);
                out_enc[n].stages[1].no_barrier_before = false;
                out_enc[n].num_stages = 2U;
            }
            n++;
            break;
        }
        case VK_PM_ACT_GATED: {
            const typeof(act->u.gated) *g = &act->u.gated;
            VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_W8_FAST_GATED);
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
            vk_fast_gated_direct_args ga = {
                .x = g->x, .norm_w = g->norm_w, .meta_in = meta_slots[g->in_slot & 1U],
                .gate_w = g->gate_w, .up_w = g->up_w, .gate_scale = g->gate_scale,
                .up_scale = g->up_scale, .gate_bias = g->gate_bias, .up_bias = g->up_bias,
                .y_out = g->mlp_buf, .meta_out = meta_slots[g->out_slot & 1U], .m = g->ff,
                .k16 = g->dim / 16U, .meta_count = g->in_meta_cnt,
                .flags = g->norm_flags | (g->is_gelu ? 4U : 0U), .eps = g->eps,
                .clamp_limit = g->clamp_limit, .grid_x = g->gx,
            };
            finish_fused_stage(&out_enc[n++], pipe, &ga, sizeof(ga), g->gx, 1U, act->consumed, false);
            break;
        }
        case VK_PM_ACT_LM_HEAD: {
            if (n + 2U > out_cap) return VELRI_ERR_OVERFLOW;
            const typeof(act->u.lm_head) *l = &act->u.lm_head;
            VkPipeline pipe_prmsq = velri_vk_load_pipe(dev, PIPE_W8_FAST_PREMETA_RMS_QUANT);
            VkPipeline pipe_lm = velri_vk_load_pipe(dev, PIPE_GEMV_W8A8);
            if (!pipe_prmsq || !pipe_lm) return VELRI_ERR_UNSUPPORTED;
            vk_fast_premeta_rms_quant_args fqa = {
                .x = l->x, .norm_w = l->norm_w, .meta_in = meta_slots[l->in_slot & 1U],
                .x_i8_out = xi8_bda, .x_scale_out = xsc_bda, .dim4 = l->dim / 4U,
                .meta_count = l->in_meta_cnt, .flags = l->norm_flags, .eps = l->eps,
            };
            finish_fused_stage(&out_enc[n++], pipe_prmsq, &fqa, sizeof(fqa), 1U, 1U, 0U, false);
            vk_linear_args lm_a = {
                .x = xi8_bda, .w = l->w, .bias = l->has_bias ? l->bias : 0ULL, .x_scale = xsc_bda,
                .w_scale = l->w_scale, .y = l->logits, .rows = 1U, .m = l->vocab_size, .k = l->dim,
                .x_stride = l->dim, .w_stride = l->w_stride, .y_stride = l->vocab_size,
                .flags = 6U | (l->has_bias ? 1U : 0U), .split_k = 1U, .grid_x = l->lm_gx,
            };
            finish_fused_stage(&out_enc[n++], pipe_lm, &lm_a, sizeof(lm_a), l->lm_gx, 1U,
                               act->consumed, false);
            break;
        }
        case VK_PM_ACT_GENERIC: {
            const uint32_t start_item = act->item_idx;
            uint32_t run_len = 1U;
            while (a + run_len < pm->num_actions &&
                   pm->actions[a + run_len].kind == VK_PM_ACT_GENERIC &&
                   pm->actions[a + run_len].item_idx == start_item + run_len) {
                run_len++;
            }
            if (start_item + run_len > emit->item_count) return VELRI_ERR_INVALID;
            uint32_t n_gen = 0U;
            velri_status st = velri_vk_encode_batch(
                dev, &emit->items[start_item], run_len, emit->step_bda, false, true, 0ULL, 0U,
                emit->generic_args_w, nullptr, nullptr, &out_enc[n], out_cap - n, &n_gen, nullptr);
            if (st != VELRI_OK) return st;
            n += n_gen; a += run_len - 1U;
            break;
        }
        }
    }

    *out_num_enc = n;
    return VELRI_OK;
}
