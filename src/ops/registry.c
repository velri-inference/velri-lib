#include "core_internal.h"
#include <math.h>

/*
 * Central pure-MatOp & semantic-region metadata registry and validator.
 * Device-agnostic single source of truth for op metadata, linear dtype classification,
 * shapes, dtypes, strides, attributes, 32-bit kernel index bounds, memory aliasing rules,
 * and dynamic step-parameter bounds across all backends.
 */

static const velri_op_meta k_op_meta[] = {
    [VELRI_OP_LINEAR]         = {2U, 5U, 1U, 0x3U, 0x0U, false, false},
    [VELRI_OP_BATCHED_MATMUL] = {2U, 3U, 1U, 0x3U, 0x0U, false, false},
    [VELRI_OP_RMSNORM]        = {1U, 2U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_LAYERNORM]      = {1U, 3U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_ROPE]           = {3U, 3U, 1U, 0x7U, 0x0U, false, false},
    [VELRI_OP_ACTIVATION]     = {1U, 1U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_SOFTMAX]        = {1U, 1U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_MASK]           = {1U, 2U, 1U, 0x1U, 0x0U, true,  false},
    [VELRI_OP_VEC_AXPBY]      = {1U, 2U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_VEC_MUL]        = {2U, 2U, 1U, 0x3U, 0x0U, false, false},
    [VELRI_OP_FWHT]           = {1U, 2U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_QUANTIZE_ROW]   = {1U, 1U, 2U, 0x1U, 0x0U, false, false},
    [VELRI_OP_GATHER]         = {1U, 2U, 1U, 0x1U, 0x0U, true,  true},
    [VELRI_OP_SLICE_READ]     = {1U, 1U, 1U, 0x1U, 0x0U, true,  false},
    [VELRI_OP_SLICE_WRITE]    = {1U, 1U, 1U, 0x1U, 0x1U, true,  false},
    [VELRI_OP_CONV1D]         = {2U, 3U, 2U, 0x3U, 0x2U, false, false},
    [VELRI_OP_DELTA_RULE]     = {6U, 6U, 2U, 0x3FU, 0x2U, false, false},
    [VELRI_OP_TOPK]           = {1U, 1U, 2U, 0x1U, 0x0U, false, false},
    [VELRI_OP_INDEXED_LINEAR] = {3U, 4U, 1U, 0x7U, 0x0U, false, false},
    [VELRI_OP_AXIS_OP]        = {1U, 2U, 1U, 0x1U, 0x0U, false, false},
    [VELRI_OP_CUSTOM]         = {1U, VELRI_OP_MAX_INPUTS, 1U, 0x0U, 0x0U, false, true},
};

static_assert(sizeof(k_op_meta) / sizeof(k_op_meta[0]) == 21U,
              "k_op_meta must cover all velri_op_kind values");

const velri_op_meta *velri_op_get_meta(velri_op_kind kind) {
    unsigned int idx = (unsigned int)kind;
    if (idx >= sizeof(k_op_meta) / sizeof(k_op_meta[0])) {
        return nullptr;
    }
    return &k_op_meta[idx];
}

bool velri_region_output_is_rmw(velri_region_kind kind, uint32_t out_idx) {
    switch (kind) {
    case VELRI_REGION_SDPA:
        return out_idx == 1U || out_idx == 2U;
    case VELRI_REGION_ADD_RMSNORM:
    case VELRI_REGION_LINEAR_RESIDUAL:
        return out_idx == 0U;
    case VELRI_REGION_CONV1D_ACT:
        return out_idx == 1U;
    case VELRI_REGION_NORM_QUANT:
    case VELRI_REGION_GATED_ACT:
    case VELRI_REGION_MULTI_LINEAR:
    case VELRI_REGION_ROPE_QK:
    case VELRI_REGION_QKV_PROJ:
    case VELRI_REGION_GATED_MLP:
    case VELRI_REGION_STREAM_MIX:
    case VELRI_REGION_STREAM_COMBINE:
    case VELRI_REGION_RECURRENT_GATE:
    case VELRI_REGION_GATED_RMSNORM:
    case VELRI_REGION_SPARSE_INDEX_TOPK:
    default:
        return false;
    }
}

velri_linear_mode velri_linear_classify(const velri_linear_desc *d) {
    if (!d) {
        return VELRI_LIN_UNSUPPORTED;
    }
    if (d->x_dtype == VELRI_DTYPE_I8 && d->w_dtype == VELRI_DTYPE_I8 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return (d->has_x_scale && d->has_w_scale) ? VELRI_LIN_W8A8_F32 : VELRI_LIN_UNSUPPORTED;
    }
    if (d->has_x_scale || d->has_w_scale) {
        return VELRI_LIN_UNSUPPORTED;
    }
    if (d->x_dtype == VELRI_DTYPE_F32 && d->w_dtype == VELRI_DTYPE_F32 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return VELRI_LIN_F32;
    }
    if (d->x_dtype == VELRI_DTYPE_F16 && d->w_dtype == VELRI_DTYPE_F16 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return VELRI_LIN_F16_F32;
    }
    if (d->x_dtype == VELRI_DTYPE_BF16 && d->w_dtype == VELRI_DTYPE_BF16 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return VELRI_LIN_BF16_F32;
    }
    if (d->x_dtype == VELRI_DTYPE_F32 && d->w_dtype == VELRI_DTYPE_F16 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return VELRI_LIN_F32X_F16W;
    }
    if (d->x_dtype == VELRI_DTYPE_F32 && d->w_dtype == VELRI_DTYPE_BF16 &&
        d->y_dtype == VELRI_DTYPE_F32) {
        return VELRI_LIN_F32X_BF16W;
    }
    if (d->x_dtype == VELRI_DTYPE_F64 && d->w_dtype == VELRI_DTYPE_F64 &&
        d->y_dtype == VELRI_DTYPE_F64) {
        return VELRI_LIN_F64;
    }
    return VELRI_LIN_UNSUPPORTED;
}

/* ---- View Shape & Aliasing Predicates ---- */

static bool fits_u32(size_t v) { return v <= (size_t)UINT32_MAX; }

static bool is_unit_1d(const velri_tensor_view *v) {
    return v->rank == 1U && v->dims[0] > 0U && v->strides[0] == 1U && fits_u32(v->dims[0]);
}

static bool is_unit_inner_2d(const velri_tensor_view *v) {
    return v->rank == 2U && v->dims[0] > 0U && v->dims[1] > 0U &&
           v->strides[1] == 1U && v->strides[0] >= v->dims[1] &&
           fits_u32(v->dims[0]) && fits_u32(v->dims[1]) && fits_u32(v->strides[0]);
}

static bool is_contiguous_2d(const velri_tensor_view *v) {
    return is_unit_inner_2d(v) && v->strides[0] == v->dims[1];
}

static bool is_nonoverlapping_unit_inner_3d(const velri_tensor_view *v) {
    if (v->rank != 3U || v->dims[0] == 0U || v->dims[1] == 0U || v->dims[2] == 0U ||
        v->strides[2] != 1U || v->strides[1] < v->dims[2] ||
        !fits_u32(v->dims[0]) || !fits_u32(v->dims[1]) || !fits_u32(v->dims[2]) ||
        !fits_u32(v->strides[0]) || !fits_u32(v->strides[1])) {
        return false;
    }
    size_t min_s0 = 0U;
    return !velri_mul_overflow_size(v->dims[1], v->strides[1], &min_s0) &&
           v->strides[0] >= min_s0;
}

static bool check_same_2d(const velri_tensor_view *a, const velri_tensor_view *b) {
    return is_unit_inner_2d(a) && is_unit_inner_2d(b) &&
           a->dtype == b->dtype && a->dims[0] == b->dims[0] && a->dims[1] == b->dims[1];
}

static bool check_same_3d(const velri_tensor_view *a, const velri_tensor_view *b) {
    return is_nonoverlapping_unit_inner_3d(a) && is_nonoverlapping_unit_inner_3d(b) &&
           a->dtype == b->dtype && a->dims[0] == b->dims[0] && a->dims[1] == b->dims[1] &&
           a->dims[2] == b->dims[2];
}

static bool check_opt_1d_param(const velri_resolved_op *op, uint32_t idx, velri_dtype dt,
                               size_t len, const velri_tensor_view *out0) {
    if (idx >= op->num_inputs || !op->input_present[idx]) {
        return true;
    }
    const velri_tensor_view *p = &op->inputs[idx];
    if (!is_unit_1d(p) || p->dtype != dt || p->dims[0] != len) {
        return false;
    }
    return !(out0 && velri_tensor_view_overlaps(p, out0));
}

static bool check_gated_1d_scale(const velri_resolved_op *op, uint32_t idx, bool expected,
                                 size_t len, const velri_tensor_view *out0) {
    bool present = (idx < op->num_inputs && op->input_present[idx]);
    if (present != expected) {
        return false;
    }
    return !expected || check_opt_1d_param(op, idx, VELRI_DTYPE_F32, len, out0);
}

static velri_status check_elemwise_f32_view(const velri_tensor_view *v, size_t *out_n) {
    if (!velri_tensor_view_is_contiguous(v) || v->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    size_t n = 0U;
    velri_status st = velri_tensor_view_num_elements(v, &n);
    if (st != VELRI_OK) {
        return st;
    }
    if (!fits_u32(n)) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_n = n;
    return VELRI_OK;
}

static velri_status check_gather_pos_bounds(const velri_resolved_op *op, size_t active_t,
                                            size_t pos) {
    size_t end_pos = 0U;
    if (!fits_u32(pos) || velri_add_overflow_size(pos, active_t, &end_pos)) {
        return VELRI_ERR_OVERFLOW;
    }
    return (end_pos <= op->inputs[0].dims[0]) ? VELRI_OK : VELRI_ERR_INVALID;
}

/* ---- Per-Op Validators ---- */

static velri_status validate_elemwise_f32(const velri_resolved_op *op) {
    size_t ny = 0U;
    velri_status st = check_elemwise_f32_view(&op->outputs[0], &ny);
    if (st != VELRI_OK) {
        return st;
    }
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (!op->input_present[i]) {
            continue;
        }
        size_t ni = 0U;
        st = check_elemwise_f32_view(&op->inputs[i], &ni);
        if (st != VELRI_OK) {
            return st;
        }
        if (ni != ny || !velri_tensor_view_no_partial_overlap(&op->inputs[i], &op->outputs[0])) {
            return VELRI_ERR_INVALID;
        }
        if (velri_op_is_dynamic_seq(op) && op->inputs[i].dims[0] != op->outputs[0].dims[0]) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static bool is_valid_act_kind(velri_act_kind k) {
    switch (k) {
    case VELRI_ACT_SILU:
    case VELRI_ACT_GELU_TANH:
    case VELRI_ACT_RELU2:
    case VELRI_ACT_IDENTITY:
    case VELRI_ACT_GELU_EXACT:
    case VELRI_ACT_RELU:
    case VELRI_ACT_SIGMOID:
    case VELRI_ACT_SOFTPLUS:
    case VELRI_ACT_SIGNED_SQRT:
    case VELRI_ACT_EXP:
        return true;
    default:
        return false;
    }
}

static velri_status validate_norm_op(const velri_resolved_op *op, float eps, bool allow_f16_bf16,
                                     uint32_t max_opt_param_idx) {
    if (!(eps > 0.0f) || !isfinite(eps)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *out0 = &op->outputs[0];
    const uint32_t num_groups =
        (op->kind == VELRI_OP_RMSNORM && op->raw.attr.rmsnorm.num_groups > 1U)
            ? op->raw.attr.rmsnorm.num_groups
            : 1U;

    bool shape_ok = false;
    size_t norm_dim = 0U;
    if (x->rank == 2U) {
        shape_ok = check_same_2d(x, out0);
        if (num_groups > 1U) {
            if ((x->dims[1] % (size_t)num_groups) != 0U) {
                return VELRI_ERR_INVALID;
            }
            norm_dim = x->dims[1] / (size_t)num_groups;
            if (norm_dim == 0U) {
                return VELRI_ERR_INVALID;
            }
        } else {
            norm_dim = x->dims[1];
        }
    } else if (allow_f16_bf16 && num_groups == 1U && x->rank == 3U) {
        shape_ok = check_same_3d(x, out0);
        norm_dim = x->dims[2];
    }
    if (!shape_ok || !velri_tensor_view_no_partial_overlap(x, out0)) {
        return VELRI_ERR_INVALID;
    }
    if (allow_f16_bf16) {
        if (x->dtype != VELRI_DTYPE_F32 && x->dtype != VELRI_DTYPE_BF16 &&
            x->dtype != VELRI_DTYPE_F16) {
            return VELRI_ERR_UNSUPPORTED;
        }
    } else if (x->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (num_groups > 1U) {
        if (op->num_inputs > 1U && op->input_present[1]) {
            const velri_tensor_view *w = &op->inputs[1];
            if (!is_unit_1d(w) || w->dtype != x->dtype ||
                (w->dims[0] != x->dims[1] && w->dims[0] != norm_dim) ||
                velri_tensor_view_overlaps(w, out0)) {
                return VELRI_ERR_INVALID;
            }
        }
    } else {
        for (uint32_t idx = 1U; idx <= max_opt_param_idx; ++idx) {
            if (!check_opt_1d_param(op, idx, x->dtype, norm_dim, out0)) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

static velri_status validate_linear(const velri_resolved_op *op) {
    const velri_linear_desc *d = &op->raw.attr.linear.desc;
    velri_linear_mode mode = velri_linear_classify(d);
    if (mode == VELRI_LIN_UNSUPPORTED) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (op->num_inputs > 5U) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *w = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(w) || !is_unit_inner_2d(y)) {
        return VELRI_ERR_INVALID;
    }
    if (x->dtype != d->x_dtype || w->dtype != d->w_dtype || y->dtype != d->y_dtype) {
        return VELRI_ERR_INVALID;
    }
    if (x->dims[1] != w->dims[1] || x->dims[0] != y->dims[0] || w->dims[0] != y->dims[1]) {
        return VELRI_ERR_INVALID;
    }
    if (!check_opt_1d_param(op, 2U, d->y_dtype, w->dims[0], y) ||
        !check_gated_1d_scale(op, 3U, d->has_x_scale, x->dims[0], y) ||
        !check_gated_1d_scale(op, 4U, d->has_w_scale, w->dims[0], y) ||
        velri_tensor_view_overlaps(x, y) || velri_tensor_view_overlaps(w, y)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_bmm_packed(const velri_resolved_op *op) {
    const velri_tensor_view *a = &op->inputs[0];
    const velri_tensor_view *b = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    const uint32_t nh = op->raw.attr.batched_matmul.n_heads;
    const uint32_t ng = op->raw.attr.batched_matmul.n_groups;
    const uint32_t in_d = op->raw.attr.batched_matmul.in_dim;
    const uint32_t out_d = op->raw.attr.batched_matmul.out_dim;
    const bool wt = op->raw.attr.batched_matmul.b_transposed;

    if (!is_unit_inner_2d(a) || !is_unit_inner_2d(b) || !is_unit_inner_2d(y)) {
        return VELRI_ERR_INVALID;
    }
    if (a->dtype != VELRI_DTYPE_F32 || b->dtype != VELRI_DTYPE_F32 ||
        y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t bk = 0U, bm = 0U, gm = 0U, gk = 0U;
    if (velri_mul_overflow_size((size_t)nh, (size_t)in_d, &bk) ||
        velri_mul_overflow_size((size_t)nh, (size_t)out_d, &bm) ||
        velri_mul_overflow_size((size_t)ng, (size_t)out_d, &gm) ||
        velri_mul_overflow_size((size_t)ng, (size_t)in_d, &gk) ||
        !fits_u32(bk) || !fits_u32(bm) || !fits_u32(gm) || !fits_u32(gk)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (y->dims[0] != a->dims[0] || a->dims[1] != bk || y->dims[1] != bm ||
        b->dims[0] != (wt ? gk : gm) || b->dims[1] != (wt ? (size_t)out_d : (size_t)in_d) ||
        !check_opt_1d_param(op, 2U, VELRI_DTYPE_F32, gm, y) ||
        velri_tensor_view_overlaps(y, a) || velri_tensor_view_overlaps(y, b)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_bmm_seq(const velri_resolved_op *op, bool is_nt) {
    const velri_tensor_view *a = &op->inputs[0];
    const velri_tensor_view *b = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    const uint32_t nh = op->raw.attr.batched_matmul.n_heads;
    const uint32_t ng = op->raw.attr.batched_matmul.n_groups;
    const uint32_t in_d = op->raw.attr.batched_matmul.in_dim;
    const uint32_t out_d = op->raw.attr.batched_matmul.out_dim;

    if (op->num_inputs > 2U && op->input_present[2]) {
        return VELRI_ERR_INVALID;
    }
    bool shapes_valid = is_nt
                            ? (is_unit_inner_2d(a) && is_nonoverlapping_unit_inner_3d(b) &&
                               is_nonoverlapping_unit_inner_3d(y))
                            : (is_nonoverlapping_unit_inner_3d(a) &&
                               is_nonoverlapping_unit_inner_3d(b) && is_unit_inner_2d(y));
    if (!shapes_valid) {
        return VELRI_ERR_INVALID;
    }
    if (a->dtype != VELRI_DTYPE_F32 || y->dtype != VELRI_DTYPE_F32 ||
        (b->dtype != VELRI_DTYPE_F32 && b->dtype != VELRI_DTYPE_F16)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t packed = 0U;
    if (velri_mul_overflow_size((size_t)nh, (size_t)(is_nt ? in_d : out_d), &packed) ||
        !fits_u32(packed)) {
        return VELRI_ERR_OVERFLOW;
    }
    bool dims_ok = is_nt
                       ? (a->dims[1] == packed && b->dims[0] == out_d && b->dims[1] == ng &&
                          b->dims[2] == in_d && y->dims[0] == a->dims[0] && y->dims[1] == nh &&
                          y->dims[2] == out_d)
                       : (a->dims[1] == nh && a->dims[2] == in_d && b->dims[0] == in_d &&
                          b->dims[1] == ng && b->dims[2] == out_d && y->dims[0] == a->dims[0] &&
                          y->dims[1] == packed);
    const uint32_t kv_div = op->raw.attr.batched_matmul.kv_div;
    if (kv_div > 1U) {
        if (!is_nt || !op->raw.attr.batched_matmul.dynamic_kv ||
            op->raw.attr.batched_matmul.ring_kv || b->dims[0] == 0U) {
            return VELRI_ERR_INVALID;
        }
        size_t lcap = 0U;
        if (velri_mul_overflow_size(b->dims[0], (size_t)kv_div, &lcap) ||
            velri_add_overflow_size(lcap, (size_t)(kv_div - 1U), &lcap)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (lcap < a->dims[0]) {
            return VELRI_ERR_INVALID;
        }
    }
    if (!dims_ok ||
        (kv_div <= 1U && op->raw.attr.batched_matmul.dynamic_kv && b->dims[0] < a->dims[0]) ||
        velri_tensor_view_overlaps(y, a) || velri_tensor_view_overlaps(y, b)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_batched_matmul(const velri_resolved_op *op) {
    const uint32_t nh = op->raw.attr.batched_matmul.n_heads;
    const uint32_t ng = op->raw.attr.batched_matmul.n_groups;
    const uint32_t in_d = op->raw.attr.batched_matmul.in_dim;
    const uint32_t out_d = op->raw.attr.batched_matmul.out_dim;
    const float sc = op->raw.attr.batched_matmul.scale;
    if (nh == 0U || ng == 0U || in_d == 0U || out_d == 0U || (nh % ng) != 0U ||
        (sc != 0.0f && !isfinite(sc))) {
        return VELRI_ERR_INVALID;
    }
    switch (op->raw.attr.batched_matmul.layout) {
    case VELRI_BMM_PACKED_2D:
        return validate_bmm_packed(op);
    case VELRI_BMM_SEQ_NT:
        return validate_bmm_seq(op, true);
    case VELRI_BMM_SEQ_NN:
        return validate_bmm_seq(op, false);
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}

static velri_status validate_rope(const velri_resolved_op *op) {
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *ct = &op->inputs[1];
    const velri_tensor_view *st = &op->inputs[2];
    const velri_tensor_view *y = &op->outputs[0];
    if (!check_same_3d(x, y)) {
        return VELRI_ERR_INVALID;
    }
    if (x->dtype != VELRI_DTYPE_F32 && x->dtype != VELRI_DTYPE_BF16) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (op->raw.attr.rope.mode != VELRI_ROPE_HALF &&
        op->raw.attr.rope.mode != VELRI_ROPE_INTERLEAVED) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t rd = op->raw.attr.rope.rotary_dim;
    if (rd == 0U || (rd & 1U) != 0U || rd > x->dims[2] || !fits_u32(rd) ||
        !velri_tensor_view_is_contiguous(ct) || !velri_tensor_view_is_contiguous(st) ||
        ct->dtype != VELRI_DTYPE_F32 || st->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    velri_status tbl_st = velri_op_resolve_rope_step(op, nullptr, nullptr, nullptr);
    if (tbl_st != VELRI_OK) {
        return tbl_st;
    }
    if (!velri_tensor_view_no_partial_overlap(x, y) ||
        velri_tensor_view_overlaps(ct, y) || velri_tensor_view_overlaps(st, y)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_softmax(const velri_resolved_op *op) {
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *y = &op->outputs[0];
    if (x->dtype != VELRI_DTYPE_F32 || !velri_tensor_view_no_partial_overlap(x, y)) {
        return VELRI_ERR_INVALID;
    }
    if (x->rank == 2U) {
        return (!op->raw.attr.softmax.dynamic_kv && check_same_2d(x, y)) ? VELRI_OK
                                                                         : VELRI_ERR_INVALID;
    }
    if (x->rank == 3U) {
        if (!check_same_3d(x, y) ||
            (op->raw.attr.softmax.dynamic_kv && x->dims[2] < x->dims[0])) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    return VELRI_ERR_INVALID;
}

static velri_status validate_fwht(const velri_resolved_op *op) {
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *y = &op->outputs[0];
    const size_t bs = op->raw.attr.fwht.block_size;
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(y) || x->dtype != VELRI_DTYPE_F32 ||
        y->dtype != VELRI_DTYPE_F32 || x->dims[0] != y->dims[0]) {
        return VELRI_ERR_INVALID;
    }
    if (bs == 0U) {
        /* Full Kronecker Inner-DCT: out-of-place, y_cols >= x_cols, p2 >= 32, odd q <= 512. */
        if (y->dims[1] < x->dims[1] || velri_tensor_view_overlaps(x, y)) {
            return VELRI_ERR_INVALID;
        }
        size_t k = y->dims[1];
        size_t p2 = k & (~k + 1U);
        size_t q = k / p2;
        if (p2 < 32U || q > (size_t)VELRI_FWHT_MAX_ODD_Q) {
            return VELRI_ERR_INVALID;
        }
    } else if (bs == 1U) {
        /* Elementwise sign-vector scaling + zero-pad/truncate: y_cols may be <, ==, or > x_cols. */
        if (x->dims[1] == y->dims[1]) {
            if (!velri_tensor_view_no_partial_overlap(x, y)) {
                return VELRI_ERR_INVALID;
            }
        } else if (velri_tensor_view_overlaps(x, y)) {
            return VELRI_ERR_INVALID;
        }
    } else if (bs == 16U || bs == 32U || bs == 64U || bs == 128U || bs == 256U) {
        /* Block-wise FWHT: y_cols >= x_cols and y_cols divisible by block_size. */
        if (y->dims[1] < x->dims[1] || (y->dims[1] % bs) != 0U) {
            return VELRI_ERR_INVALID;
        }
        if (x->dims[1] == y->dims[1]) {
            if (!velri_tensor_view_no_partial_overlap(x, y)) {
                return VELRI_ERR_INVALID;
            }
        } else if (velri_tensor_view_overlaps(x, y)) {
            return VELRI_ERR_INVALID;
        }
    } else {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (op->num_inputs > 1U && op->input_present[1]) {
        velri_dtype sdt = op->raw.attr.fwht.suh_dtype;
        if (sdt != VELRI_DTYPE_F32 && sdt != VELRI_DTYPE_F16) {
            return VELRI_ERR_UNSUPPORTED;
        }
        if (!check_opt_1d_param(op, 1U, sdt, y->dims[1], y)) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static velri_status validate_quantize_row(const velri_resolved_op *op) {
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *q = &op->outputs[0];
    const velri_tensor_view *s = &op->outputs[1];
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(q) || !is_unit_1d(s) ||
        x->dtype != VELRI_DTYPE_F32 || q->dtype != VELRI_DTYPE_I8 ||
        s->dtype != VELRI_DTYPE_F32 ||
        x->dims[0] != q->dims[0] || x->dims[1] != q->dims[1] || s->dims[0] != x->dims[0] ||
        velri_tensor_view_overlaps(x, q) || velri_tensor_view_overlaps(x, s) ||
        velri_tensor_view_overlaps(q, s)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_gather(const velri_resolved_op *op) {
    const velri_tensor_view *table = &op->inputs[0];
    const velri_tensor_view *out = &op->outputs[0];
    if (!is_unit_inner_2d(table) || !is_unit_inner_2d(out) ||
        (table->dtype != VELRI_DTYPE_F32 && table->dtype != VELRI_DTYPE_F16 &&
         table->dtype != VELRI_DTYPE_BF16) ||
        out->dtype != VELRI_DTYPE_F32 ||
        table->dims[1] != out->dims[1] || velri_tensor_view_overlaps(table, out)) {
        return VELRI_ERR_INVALID;
    }
    if (velri_op_gather_has_indices(op)) {
        const velri_tensor_view *ids = &op->inputs[1];
        if (!is_unit_1d(ids) || ids->dtype != VELRI_DTYPE_I32 ||
            ids->dims[0] != out->dims[0] || velri_tensor_view_overlaps(ids, out)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    return check_gather_pos_bounds(op, out->dims[0], op->raw.attr.gather.pos_offset);
}

static velri_status validate_slice_write(const velri_resolved_op *op) {
    const velri_tensor_view *src = &op->inputs[0];
    const velri_tensor_view *dst = &op->outputs[0];
    if (!is_unit_inner_2d(src) || !is_nonoverlapping_unit_inner_3d(dst)) {
        return VELRI_ERR_INVALID;
    }
    if (src->dtype != VELRI_DTYPE_F32 ||
        (dst->dtype != VELRI_DTYPE_F32 && dst->dtype != VELRI_DTYPE_F16)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t gd = 0U;
    if (velri_mul_overflow_size(dst->dims[1], dst->dims[2], &gd) || !fits_u32(gd)) {
        return VELRI_ERR_OVERFLOW;
    }
    const uint32_t sdiv = op->raw.attr.slice_write.stride_div;
    if (sdiv > 65535U) {
        return VELRI_ERR_INVALID;
    }
    if (sdiv > 1U) {
        if (op->raw.attr.slice_write.ring_wrap || dst->dims[0] == 0U) {
            return VELRI_ERR_INVALID;
        }
        size_t lcap = 0U;
        if (velri_mul_overflow_size(dst->dims[0], (size_t)sdiv, &lcap) ||
            velri_add_overflow_size(lcap, (size_t)(sdiv - 1U), &lcap)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (src->dims[1] != gd || lcap < src->dims[0] || velri_tensor_view_overlaps(src, dst)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (src->dims[1] != gd || dst->dims[0] < src->dims[0] ||
        velri_tensor_view_overlaps(src, dst)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_conv1d(const velri_resolved_op *op) {
    const uint32_t k = op->raw.attr.conv1d.kernel_size;
    const uint32_t dil = op->raw.attr.conv1d.dilation;
    if (k == 0U || k > 16U || dil == 0U) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *w = &op->inputs[1];
    const velri_tensor_view *y = &op->outputs[0];
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(w) || !is_unit_inner_2d(y) ||
        x->dtype != VELRI_DTYPE_F32 || y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (w->dtype != VELRI_DTYPE_F32 && w->dtype != VELRI_DTYPE_F16 &&
        w->dtype != VELRI_DTYPE_BF16) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (x->dims[0] != y->dims[0] || x->dims[1] != y->dims[1] ||
        w->dims[0] != x->dims[1] || w->dims[1] != (size_t)k ||
        velri_tensor_view_overlaps(x, y) || velri_tensor_view_overlaps(w, y)) {
        return VELRI_ERR_INVALID;
    }
    if (k == 1U) {
        if ((op->num_inputs > 2U && op->input_present[2]) || op->num_outputs != 1U) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    size_t hist = 0U;
    if (velri_mul_overflow_size((size_t)(k - 1U), (size_t)dil, &hist) || !fits_u32(hist)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (op->num_inputs != 3U || !op->input_present[2] || op->num_outputs != 2U) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *si = &op->inputs[2];
    const velri_tensor_view *so = &op->outputs[1];
    if (!check_same_2d(si, so) || si->dtype != VELRI_DTYPE_F32 ||
        si->dims[0] != x->dims[1] || si->dims[1] != hist ||
        !velri_tensor_view_no_partial_overlap(si, so) ||
        velri_tensor_view_overlaps(si, y) || velri_tensor_view_overlaps(so, x) ||
        velri_tensor_view_overlaps(so, w) || velri_tensor_view_overlaps(so, y)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_delta_rule(const velri_resolved_op *op) {
    const uint32_t hk = op->raw.attr.delta_rule.n_k_heads;
    const uint32_t hv = op->raw.attr.delta_rule.n_v_heads;
    const uint32_t dk = op->raw.attr.delta_rule.head_dim_k;
    const uint32_t dv = op->raw.attr.delta_rule.head_dim_v;
    const float eps = op->raw.attr.delta_rule.eps;
    const float qsc = op->raw.attr.delta_rule.q_scale;
    if (hk == 0U || hv == 0U || (hv % hk) != 0U || dk == 0U || dv == 0U ||
        dk > 512U || dv > 512U ||
        (eps != 0.0f && (!(eps > 0.0f) || !isfinite(eps))) ||
        (qsc != 0.0f && (!(qsc > 0.0f) || !isfinite(qsc)))) {
        return VELRI_ERR_INVALID;
    }
    size_t k_dim = 0U, v_dim = 0U;
    if (velri_mul_overflow_size((size_t)hk, (size_t)dk, &k_dim) ||
        velri_mul_overflow_size((size_t)hv, (size_t)dv, &v_dim) ||
        !fits_u32(k_dim) || !fits_u32(v_dim)) {
        return VELRI_ERR_OVERFLOW;
    }
    const velri_tensor_view *q = &op->inputs[0];
    const velri_tensor_view *k = &op->inputs[1];
    const velri_tensor_view *v = &op->inputs[2];
    const velri_tensor_view *g = &op->inputs[3];
    const velri_tensor_view *beta = &op->inputs[4];
    const velri_tensor_view *si = &op->inputs[5];
    const velri_tensor_view *y = &op->outputs[0];
    const velri_tensor_view *so = &op->outputs[1];
    if (!is_unit_inner_2d(q) || !is_unit_inner_2d(k) || !is_unit_inner_2d(v) ||
        !is_unit_inner_2d(g) || !is_unit_inner_2d(beta) || !is_unit_inner_2d(y) ||
        !velri_tensor_view_is_contiguous(si) || !velri_tensor_view_is_contiguous(so) ||
        si->rank != 3U || so->rank != 3U) {
        return VELRI_ERR_INVALID;
    }
    if (q->dtype != VELRI_DTYPE_F32 || k->dtype != VELRI_DTYPE_F32 ||
        v->dtype != VELRI_DTYPE_F32 || g->dtype != VELRI_DTYPE_F32 ||
        beta->dtype != VELRI_DTYPE_F32 || si->dtype != VELRI_DTYPE_F32 ||
        y->dtype != VELRI_DTYPE_F32 || so->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t t = q->dims[0];
    if (k->dims[0] != t || v->dims[0] != t || g->dims[0] != t || beta->dims[0] != t ||
        y->dims[0] != t || q->dims[1] != k_dim || k->dims[1] != k_dim || v->dims[1] != v_dim ||
        g->dims[1] != (size_t)hv || beta->dims[1] != (size_t)hv || y->dims[1] != v_dim ||
        si->dims[0] != (size_t)hv || si->dims[1] != (size_t)dk || si->dims[2] != (size_t)dv ||
        so->dims[0] != (size_t)hv || so->dims[1] != (size_t)dk || so->dims[2] != (size_t)dv) {
        return VELRI_ERR_INVALID;
    }
    if (!velri_tensor_view_no_partial_overlap(si, so) || velri_tensor_view_overlaps(y, so)) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
        if (velri_tensor_view_overlaps(&op->inputs[i], y)) {
            return VELRI_ERR_INVALID;
        }
        if (i < 5U && velri_tensor_view_overlaps(&op->inputs[i], so)) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static velri_status validate_topk(const velri_resolved_op *op) {
    const velri_tensor_view *sc = &op->inputs[0];
    const velri_tensor_view *idx = &op->outputs[0];
    const velri_tensor_view *val = &op->outputs[1];
    const uint32_t k = op->raw.attr.topk.k;
    const velri_topk_act pa = op->raw.attr.topk.pre_act;
    if (pa != VELRI_TOPK_ACT_NONE && pa != VELRI_TOPK_ACT_SOFTMAX && pa != VELRI_TOPK_ACT_SIGMOID) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (!is_unit_inner_2d(sc) || !is_unit_inner_2d(idx) || !is_unit_inner_2d(val) ||
        sc->dtype != VELRI_DTYPE_F32 || idx->dtype != VELRI_DTYPE_I32 ||
        val->dtype != VELRI_DTYPE_F32 || k == 0U || (size_t)k > sc->dims[1] ||
        idx->dims[0] != sc->dims[0] || idx->dims[1] != (size_t)k ||
        val->dims[0] != sc->dims[0] || val->dims[1] != (size_t)k ||
        (op->raw.attr.topk.dynamic_kv && op->raw.attr.topk.kv_block_div == 0U) ||
        velri_tensor_view_overlaps(sc, idx) || velri_tensor_view_overlaps(sc, val) ||
        velri_tensor_view_overlaps(idx, val)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_indexed_linear(const velri_resolved_op *op) {
    const velri_tensor_view *x = &op->inputs[0];
    const velri_tensor_view *w = &op->inputs[1];
    const velri_tensor_view *idx = &op->inputs[2];
    const velri_tensor_view *y = &op->outputs[0];
    const bool reduce = op->raw.attr.indexed_linear.reduce_sum;
    const bool has_wt = (op->num_inputs > 3U && op->input_present[3]);
    if (reduce && !has_wt) {
        return VELRI_ERR_INVALID;
    }
    if (!velri_tensor_view_is_contiguous(w) || w->rank != 3U ||
        w->dims[0] == 0U || w->dims[1] == 0U || w->dims[2] == 0U ||
        !fits_u32(w->dims[0]) || !fits_u32(w->dims[1]) || !fits_u32(w->dims[2]) ||
        !is_unit_inner_2d(idx) || idx->dtype != VELRI_DTYPE_I32) {
        return VELRI_ERR_INVALID;
    }
    if (x->dtype != VELRI_DTYPE_F32 || y->dtype != VELRI_DTYPE_F32 ||
        (w->dtype != VELRI_DTYPE_F32 && w->dtype != VELRI_DTYPE_F16 &&
         w->dtype != VELRI_DTYPE_BF16)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const size_t t = idx->dims[0];
    const size_t r = idx->dims[1];
    const size_t m = w->dims[1];
    const size_t k = w->dims[2];
    if (x->rank == 2U) {
        if (!is_unit_inner_2d(x) || x->dims[0] != t || x->dims[1] != k) {
            return VELRI_ERR_INVALID;
        }
    } else if (x->rank == 3U) {
        if (!is_nonoverlapping_unit_inner_3d(x) || x->dims[0] != t || x->dims[1] != r ||
            x->dims[2] != k) {
            return VELRI_ERR_INVALID;
        }
    } else {
        return VELRI_ERR_INVALID;
    }
    if (has_wt) {
        const velri_tensor_view *wt = &op->inputs[3];
        if (!is_unit_inner_2d(wt) || wt->dtype != VELRI_DTYPE_F32 ||
            wt->dims[0] != t || wt->dims[1] != r) {
            return VELRI_ERR_INVALID;
        }
    }
    if (reduce) {
        if (!is_unit_inner_2d(y) || y->dims[0] != t || y->dims[1] != m) {
            return VELRI_ERR_INVALID;
        }
    } else {
        if (!is_nonoverlapping_unit_inner_3d(y) || y->dims[0] != t || y->dims[1] != r ||
            y->dims[2] != m) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (op->input_present[i] && velri_tensor_view_overlaps(&op->inputs[i], y)) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static velri_status validate_axis_op(const velri_resolved_op *op) {
    const velri_tensor_view *a = &op->inputs[0];
    const velri_tensor_view *y = &op->outputs[0];
    const velri_axis_op_kind kind = op->raw.attr.axis_op.op;
    const float sc = op->raw.attr.axis_op.scale;
    if (!isfinite(sc) || !is_nonoverlapping_unit_inner_3d(a) ||
        !is_nonoverlapping_unit_inner_3d(y) ||
        a->dtype != VELRI_DTYPE_F32 || y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    const bool has_b = (op->num_inputs > 1U && op->input_present[1]);
    switch (kind) {
    case VELRI_AXIS_SUM_D:
        if (has_b || y->dims[0] != a->dims[0] || y->dims[1] != a->dims[1] || y->dims[2] != 1U ||
            velri_tensor_view_overlaps(a, y)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    case VELRI_AXIS_MEAN_G:
        if (has_b || y->dims[0] != a->dims[0] || y->dims[1] != 1U || y->dims[2] != a->dims[2] ||
            velri_tensor_view_overlaps(a, y)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    case VELRI_AXIS_REPEAT_G:
        if (has_b || (a->dims[1] != 1U && a->dims[1] != y->dims[1]) ||
            y->dims[0] != a->dims[0] || y->dims[2] != a->dims[2] ||
            velri_tensor_view_overlaps(a, y)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    case VELRI_AXIS_BCAST_MUL:
    case VELRI_AXIS_BCAST_ADD: {
        if (!has_b) {
            return VELRI_ERR_INVALID;
        }
        const velri_tensor_view *b = &op->inputs[1];
        if (!is_nonoverlapping_unit_inner_3d(b) || b->dtype != VELRI_DTYPE_F32) {
            return VELRI_ERR_INVALID;
        }
        if (b->dims[0] != a->dims[0] && b->dims[0] != 1U) {
            return VELRI_ERR_INVALID;
        }
        if (a->dims[1] != b->dims[1] && a->dims[1] != 1U && b->dims[1] != 1U) {
            return VELRI_ERR_INVALID;
        }
        if (a->dims[2] != b->dims[2] && a->dims[2] != 1U && b->dims[2] != 1U) {
            return VELRI_ERR_INVALID;
        }
        size_t gy = (a->dims[1] > b->dims[1]) ? a->dims[1] : b->dims[1];
        size_t dy = (a->dims[2] > b->dims[2]) ? a->dims[2] : b->dims[2];
        if (y->dims[0] != a->dims[0] || y->dims[1] != gy || y->dims[2] != dy) {
            return VELRI_ERR_INVALID;
        }
        bool a_same = (a->dims[0] == y->dims[0] && a->dims[1] == y->dims[1] && a->dims[2] == y->dims[2]);
        bool b_same = (b->dims[0] == y->dims[0] && b->dims[1] == y->dims[1] && b->dims[2] == y->dims[2]);
        if (velri_tensor_view_overlaps(a, y) &&
            !(a_same && velri_tensor_view_identical_layout(a, y))) {
            return VELRI_ERR_INVALID;
        }
        if (velri_tensor_view_overlaps(b, y) &&
            !(b_same && velri_tensor_view_identical_layout(b, y))) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}

velri_status velri_op_validate_custom_layout(const velri_resolved_op *op) {
    if (!op || op->num_inputs == 0U || op->num_outputs == 0U ||
        op->raw.attr.custom.params_size > VELRI_EXT_OP_PARAMS_MAX ||
        op->outputs[0].rank == 0U || op->outputs[0].dims[0] == 0U ||
        !fits_u32(op->outputs[0].dims[0])) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t o = 0U; o < op->num_outputs; ++o) {
        for (uint32_t i = 0U; i < op->num_inputs; ++i) {
            if (op->input_present[i] &&
                velri_tensor_view_overlaps(&op->inputs[i], &op->outputs[o])) {
                return VELRI_ERR_INVALID;
            }
        }
        for (uint32_t o2 = o + 1U; o2 < op->num_outputs; ++o2) {
            if (velri_tensor_view_overlaps(&op->outputs[o], &op->outputs[o2])) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

/* ---- Top-Level Op & Region Validation ---- */

velri_status velri_op_validate(const velri_resolved_op *op) {
    if (!op || op->num_inputs > VELRI_OP_MAX_INPUTS || op->num_outputs == 0U ||
        op->num_outputs > VELRI_OP_MAX_OUTPUTS) {
        return VELRI_ERR_INVALID;
    }
    const velri_op_meta *meta = velri_op_get_meta(op->kind);
    if (!meta) {
        return VELRI_ERR_UNSUPPORTED;
    }
    bool out_count_ok = (op->kind == VELRI_OP_CUSTOM)
                            ? (op->num_outputs > 0U && op->num_outputs <= VELRI_OP_MAX_OUTPUTS)
                            : (op->kind == VELRI_OP_CONV1D
                                   ? (op->num_outputs == 1U || op->num_outputs == 2U)
                                   : (op->num_outputs == meta->num_outputs));
    if (op->num_inputs < meta->min_inputs || op->num_inputs > meta->max_inputs || !out_count_ok) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (((meta->req_input_mask & (1U << i)) != 0U) && !op->input_present[i]) {
            return VELRI_ERR_INVALID;
        }
    }

    switch (op->kind) {
    case VELRI_OP_LINEAR:
        return validate_linear(op);
    case VELRI_OP_BATCHED_MATMUL:
        return validate_batched_matmul(op);
    case VELRI_OP_RMSNORM:
        return validate_norm_op(op, op->raw.attr.rmsnorm.eps, true, 1U);
    case VELRI_OP_LAYERNORM:
        return validate_norm_op(op, op->raw.attr.layernorm.eps, false, 2U);
    case VELRI_OP_ROPE:
        return validate_rope(op);
    case VELRI_OP_ACTIVATION: {
        if (!is_valid_act_kind(op->raw.attr.activation.kind)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        float lim = op->raw.attr.activation.clamp_limit;
        if (!isfinite(lim) || lim < 0.0f) {
            return VELRI_ERR_INVALID;
        }
        return validate_elemwise_f32(op);
    }
    case VELRI_OP_VEC_MUL:
        return validate_elemwise_f32(op);
    case VELRI_OP_VEC_AXPBY: {
        velri_status st = validate_elemwise_f32(op);
        if (st != VELRI_OK) {
            return st;
        }
        if (!(op->num_inputs > 1U && op->input_present[1]) && op->raw.attr.axpby.beta != 0.0f) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    case VELRI_OP_SOFTMAX:
        return validate_softmax(op);
    case VELRI_OP_MASK: {
        const velri_tensor_view *x = &op->inputs[0];
        const velri_tensor_view *y = &op->outputs[0];
        if (x->dtype != VELRI_DTYPE_F32 || !check_same_3d(x, y) ||
            !velri_tensor_view_no_partial_overlap(x, y) || x->dims[2] < x->dims[0]) {
            return VELRI_ERR_INVALID;
        }
        const uint32_t sbs = op->raw.attr.mask.sparse_block_size;
        const bool has_sb = (op->num_inputs > 1U && op->input_present[1]);
        if (sbs > 0U) {
            if (!has_sb) {
                return VELRI_ERR_INVALID;
            }
            const velri_tensor_view *sb = &op->inputs[1];
            if (!is_unit_inner_2d(sb) || sb->dtype != VELRI_DTYPE_I32 ||
                sb->dims[0] != x->dims[0] || velri_tensor_view_overlaps(sb, y)) {
                return VELRI_ERR_INVALID;
            }
        } else if (has_sb) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    case VELRI_OP_FWHT:
        return validate_fwht(op);
    case VELRI_OP_QUANTIZE_ROW:
        return validate_quantize_row(op);
    case VELRI_OP_GATHER:
        return validate_gather(op);
    case VELRI_OP_SLICE_READ: {
        const velri_tensor_view *x = &op->inputs[0];
        const velri_tensor_view *y = &op->outputs[0];
        return (is_unit_inner_2d(x) && is_unit_inner_2d(y) &&
                x->dtype == VELRI_DTYPE_F32 && y->dtype == VELRI_DTYPE_F32 &&
                y->dims[0] == 1U && x->dims[1] == y->dims[1] &&
                op->raw.attr.slice_read.row_offset < x->dims[0] &&
                !velri_tensor_view_overlaps(x, y))
                   ? VELRI_OK
                   : VELRI_ERR_INVALID;
    }
    case VELRI_OP_SLICE_WRITE:
        return validate_slice_write(op);
    case VELRI_OP_CONV1D:
        return validate_conv1d(op);
    case VELRI_OP_DELTA_RULE:
        return validate_delta_rule(op);
    case VELRI_OP_TOPK:
        return validate_topk(op);
    case VELRI_OP_INDEXED_LINEAR:
        return validate_indexed_linear(op);
    case VELRI_OP_AXIS_OP:
        return validate_axis_op(op);
    case VELRI_OP_CUSTOM: {
        velri_status cst = velri_op_validate_custom_layout(op);
        if (cst != VELRI_OK) {
            return cst;
        }
        if (!op->ext_op || !op->ext_op->validate_op ||
            (op->raw.dynamic_seq && (op->ext_op->flags & VELRI_EXT_OP_FLAG_DYNAMIC_SEQ) == 0U)) {
            return VELRI_ERR_INVALID;
        }
        return op->ext_op->validate_op(op, op->ext_op->user_data);
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}

static velri_status validate_region_sdpa(const velri_resolved_region *reg) {
    const uint32_t sbs = reg->raw.attr.sdpa.sparse_block_size;
    if (sbs > 0U) {
        if (reg->num_inputs != 6U || reg->num_outputs != 3U ||
            !reg->input_present[0] || !reg->input_present[1] || !reg->input_present[2] ||
            reg->input_present[3] || reg->input_present[4] || !reg->input_present[5]) {
            return VELRI_ERR_INVALID;
        }
    } else if (reg->num_inputs != 3U || reg->num_outputs != 3U ||
               !reg->input_present[0] || !reg->input_present[1] || !reg->input_present[2]) {
        return VELRI_ERR_INVALID;
    }

    const velri_tensor_view *q = &reg->inputs[0];
    const velri_tensor_view *k_in = &reg->inputs[1];
    const velri_tensor_view *v_in = &reg->inputs[2];
    const velri_tensor_view *out = &reg->outputs[0];
    const velri_tensor_view *k_cache = &reg->outputs[1];
    const velri_tensor_view *v_cache = &reg->outputs[2];

    uint32_t nh = reg->raw.attr.sdpa.n_heads;
    uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    uint32_t dv = velri_region_sdpa_dv(reg);
    float sc = reg->raw.attr.sdpa.scale;
    if (nh == 0U || nkvh == 0U || dk == 0U || dk > VELRI_ATTN_MAX_HEAD_DIM ||
        dv == 0U || dv > VELRI_ATTN_MAX_HEAD_DIM || (nh % nkvh) != 0U ||
        (sc != 0.0f && (!(sc > 0.0f) || !isfinite(sc)))) {
        return VELRI_ERR_INVALID;
    }
    if (!is_unit_inner_2d(q) || !is_unit_inner_2d(k_in) || !is_unit_inner_2d(v_in) ||
        !is_unit_inner_2d(out)) {
        return VELRI_ERR_INVALID;
    }
    if (q->dtype != VELRI_DTYPE_F32 || k_in->dtype != VELRI_DTYPE_F32 ||
        v_in->dtype != VELRI_DTYPE_F32 || out->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_UNSUPPORTED;
    }
    size_t max_t = q->dims[0];
    if (k_in->dims[0] != max_t || v_in->dims[0] != max_t || out->dims[0] != max_t) {
        return VELRI_ERR_INVALID;
    }
    size_t q_dim = 0U, o_dim = 0U, k_dim = 0U, v_dim = 0U;
    if (velri_mul_overflow_size((size_t)nh, (size_t)dk, &q_dim) ||
        velri_mul_overflow_size((size_t)nh, (size_t)dv, &o_dim) ||
        velri_mul_overflow_size((size_t)nkvh, (size_t)dk, &k_dim) ||
        velri_mul_overflow_size((size_t)nkvh, (size_t)dv, &v_dim) ||
        !fits_u32(q_dim) || !fits_u32(o_dim) || !fits_u32(k_dim) || !fits_u32(v_dim)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (q->dims[1] != q_dim || out->dims[1] != o_dim ||
        k_in->dims[1] != k_dim || v_in->dims[1] != v_dim) {
        return VELRI_ERR_INVALID;
    }
    if (!is_nonoverlapping_unit_inner_3d(k_cache) ||
        !is_nonoverlapping_unit_inner_3d(v_cache) ||
        (k_cache->dtype != VELRI_DTYPE_F32 && k_cache->dtype != VELRI_DTYPE_F16) ||
        v_cache->dtype != k_cache->dtype) {
        return VELRI_ERR_INVALID;
    }
    size_t max_ctx = k_cache->dims[0];
    if (k_cache->dims[1] != nkvh || v_cache->dims[1] != nkvh ||
        k_cache->dims[2] != dk || v_cache->dims[2] != dv ||
        v_cache->dims[0] != max_ctx || max_ctx < max_t) {
        return VELRI_ERR_INVALID;
    }
    if (reg->raw.attr.sdpa.ring_kv) {
        if (sbs > 0U) {
            return VELRI_ERR_INVALID;
        }
        uint32_t sw = reg->raw.attr.sdpa.sliding_window;
        if (sw == 0U || (size_t)sw + max_t - 1U > max_ctx) {
            return VELRI_ERR_INVALID;
        }
        if (reg->raw.attr.sdpa.max_ctx > 0U && (size_t)reg->raw.attr.sdpa.max_ctx < max_ctx) {
            return VELRI_ERR_INVALID;
        }
    }
    if (sbs > 0U) {
        const velri_tensor_view *sb = &reg->inputs[5];
        if (!is_unit_inner_2d(sb) || sb->dtype != VELRI_DTYPE_I32 || sb->dims[0] != max_t ||
            velri_tensor_view_overlaps(sb, out) || velri_tensor_view_overlaps(sb, k_cache) ||
            velri_tensor_view_overlaps(sb, v_cache)) {
            return VELRI_ERR_INVALID;
        }
    }
    if ((velri_tensor_view_overlaps(out, q) &&
         !(dk == dv && velri_tensor_view_identical_layout(q, out))) ||
        velri_tensor_view_overlaps(out, k_in) || velri_tensor_view_overlaps(out, v_in) ||
        velri_tensor_view_overlaps(out, k_cache) || velri_tensor_view_overlaps(out, v_cache) ||
        velri_tensor_view_overlaps(k_cache, q) || velri_tensor_view_overlaps(k_cache, k_in) ||
        velri_tensor_view_overlaps(k_cache, v_in) || velri_tensor_view_overlaps(v_cache, q) ||
        velri_tensor_view_overlaps(v_cache, k_in) ||
        velri_tensor_view_overlaps(v_cache, v_in)) {
        return VELRI_ERR_INVALID;
    }
    if (velri_tensor_view_overlaps(k_cache, v_cache) &&
        !velri_kv_views_share_prefix(k_in->storage_id, k_in->byte_offset, k_in->strides[0],
                                     v_in->storage_id, v_in->byte_offset, v_in->strides[0],
                                     k_cache->storage_id, k_cache->byte_offset, k_cache->strides[0],
                                     k_cache->strides[1], v_cache->storage_id, v_cache->byte_offset,
                                     v_cache->strides[0], v_cache->strides[1], nkvh, dk, dv)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static bool check_region_quant_outputs(const velri_tensor_view *src,
                                       const velri_tensor_view *q_out,
                                       const velri_tensor_view *s_out,
                                       const velri_resolved_region *reg, uint32_t q_out_idx) {
    if (!is_unit_inner_2d(src) || !is_unit_inner_2d(q_out) || !is_unit_1d(s_out) ||
        q_out->dtype != VELRI_DTYPE_I8 || s_out->dtype != VELRI_DTYPE_F32 ||
        q_out->dims[0] != src->dims[0] || q_out->dims[1] != src->dims[1] ||
        s_out->dims[0] != src->dims[0] || velri_tensor_view_overlaps(q_out, s_out)) {
        return false;
    }
    for (uint32_t i = 0U; i < reg->num_inputs; ++i) {
        if (!reg->input_present[i]) continue;
        if (velri_tensor_view_overlaps(&reg->inputs[i], q_out) ||
            velri_tensor_view_overlaps(&reg->inputs[i], s_out)) {
            return false;
        }
    }
    for (uint32_t o = 0U; o < q_out_idx; ++o) {
        if (velri_tensor_view_overlaps(&reg->outputs[o], q_out) ||
            velri_tensor_view_overlaps(&reg->outputs[o], s_out)) {
            return false;
        }
    }
    return true;
}

static bool check_region_opt_1d_param(const velri_resolved_region *reg, uint32_t idx, size_t len) {
    if (idx >= reg->num_inputs || !reg->input_present[idx]) {
        return true;
    }
    const velri_tensor_view *p = &reg->inputs[idx];
    if (!is_unit_1d(p) || p->dtype != VELRI_DTYPE_F32 || p->dims[0] != len) {
        return false;
    }
    for (uint32_t o = 0U; o < reg->num_outputs; ++o) {
        if (velri_tensor_view_overlaps(p, &reg->outputs[o])) {
            return false;
        }
    }
    return true;
}

static velri_status validate_region_add_rmsnorm(const velri_resolved_region *reg) {
    const float eps = reg->raw.attr.add_rmsnorm.eps;
    const bool quant = reg->raw.attr.add_rmsnorm.quantize_out;
    if (!(eps > 0.0f) || !isfinite(eps)) {
        return VELRI_ERR_INVALID;
    }
    if ((reg->num_inputs != 2U && reg->num_inputs != 3U) ||
        !reg->input_present[0] || !reg->input_present[1] ||
        reg->num_outputs != (quant ? 4U : 2U)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *res = &reg->inputs[0];
    const velri_tensor_view *delta = &reg->inputs[1];
    const velri_tensor_view *res_out = &reg->outputs[0];
    const velri_tensor_view *norm_out = &reg->outputs[1];

    size_t n_res = 0U, n_delta = 0U;
    velri_status st = check_elemwise_f32_view(res, &n_res);
    if (st != VELRI_OK) return st;
    st = check_elemwise_f32_view(delta, &n_delta);
    if (st != VELRI_OK) return st;
    if (!is_unit_inner_2d(res) || !check_same_2d(res, delta) || !check_same_2d(res, norm_out) ||
        n_res != n_delta || !velri_tensor_view_identical_layout(res, res_out)) {
        return VELRI_ERR_INVALID;
    }
    if (velri_tensor_view_overlaps(res, delta) || velri_tensor_view_overlaps(res, norm_out) ||
        !velri_tensor_view_no_partial_overlap(delta, norm_out)) {
        return VELRI_ERR_INVALID;
    }
    if (!check_region_opt_1d_param(reg, 2U, res->dims[1])) {
        return VELRI_ERR_INVALID;
    }
    if (quant &&
        !check_region_quant_outputs(norm_out, &reg->outputs[2], &reg->outputs[3], reg, 2U)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_region_norm_quant(const velri_resolved_region *reg) {
    const bool is_ln = reg->raw.attr.norm_quant.is_layernorm;
    const float eps = reg->raw.attr.norm_quant.eps;
    if (!(eps > 0.0f) || !isfinite(eps) || (is_ln && reg->raw.attr.norm_quant.unit_offset)) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t max_in = is_ln ? 3U : 2U;
    if (reg->num_inputs < 1U || reg->num_inputs > max_in || !reg->input_present[0] ||
        reg->num_outputs != 3U) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *norm_out = &reg->outputs[0];
    if (x->dtype != VELRI_DTYPE_F32 || !check_same_2d(x, norm_out) ||
        !velri_tensor_view_no_partial_overlap(x, norm_out)) {
        return VELRI_ERR_INVALID;
    }
    if (!check_region_opt_1d_param(reg, 1U, x->dims[1]) ||
        (is_ln && !check_region_opt_1d_param(reg, 2U, x->dims[1]))) {
        return VELRI_ERR_INVALID;
    }
    if (!check_region_quant_outputs(norm_out, &reg->outputs[1], &reg->outputs[2], reg, 1U)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_region_gated_act(const velri_resolved_region *reg) {
    const velri_act_kind ak = reg->raw.attr.gated_act.act_kind;
    const float lim = reg->raw.attr.gated_act.clamp_limit;
    const bool quant = reg->raw.attr.gated_act.quantize_out;
    if (!is_valid_act_kind(ak)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (!isfinite(lim) || lim < 0.0f) {
        return VELRI_ERR_INVALID;
    }
    if (reg->num_inputs != 2U || !reg->input_present[0] || !reg->input_present[1] ||
        reg->num_outputs != (quant ? 3U : 1U)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *gate = &reg->inputs[0];
    const velri_tensor_view *up = &reg->inputs[1];
    const velri_tensor_view *out = &reg->outputs[0];

    const bool is_strided_3d =
        gate->rank == 3U && up->rank == 3U && out->rank == 3U &&
        (!velri_tensor_view_is_contiguous(gate) || !velri_tensor_view_is_contiguous(up));
    if (is_strided_3d) {
        if (quant || !is_nonoverlapping_unit_inner_3d(gate) ||
            !is_nonoverlapping_unit_inner_3d(up) || gate->dtype != VELRI_DTYPE_F32 ||
            up->dtype != VELRI_DTYPE_F32 ||
            gate->strides[0] != gate->dims[1] * gate->strides[1] ||
            up->strides[0] != up->dims[1] * up->strides[1]) {
            return VELRI_ERR_INVALID;
        }
        size_t no = 0U;
        velri_status st = check_elemwise_f32_view(out, &no);
        if (st != VELRI_OK) return st;
        (void)no;
        if (gate->dims[0] != up->dims[0] || gate->dims[1] != up->dims[1] ||
            gate->dims[2] != up->dims[2] || gate->dims[0] != out->dims[0] ||
            gate->dims[1] != out->dims[1] || gate->dims[2] != out->dims[2] ||
            velri_tensor_view_overlaps(gate, out) || velri_tensor_view_overlaps(up, out)) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }

    size_t ng = 0U, nu = 0U, no = 0U;
    velri_status st = check_elemwise_f32_view(gate, &ng);
    if (st != VELRI_OK) return st;
    st = check_elemwise_f32_view(up, &nu);
    if (st != VELRI_OK) return st;
    st = check_elemwise_f32_view(out, &no);
    if (st != VELRI_OK) return st;
    if (ng != nu || ng != no || gate->rank != up->rank || gate->rank != out->rank) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t d = 0U; d < gate->rank; ++d) {
        if (gate->dims[d] != up->dims[d] || gate->dims[d] != out->dims[d]) {
            return VELRI_ERR_INVALID;
        }
    }
    if (!velri_tensor_view_no_partial_overlap(gate, out) || velri_tensor_view_overlaps(up, out)) {
        return VELRI_ERR_INVALID;
    }
    if (quant && !check_region_quant_outputs(out, &reg->outputs[1], &reg->outputs[2], reg, 1U)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static bool check_region_1d_param_typed(const velri_resolved_region *reg, uint32_t idx,
                                        bool required, velri_dtype dtype, size_t len) {
    if (idx >= reg->num_inputs || !reg->input_present[idx]) {
        return !required;
    }
    const velri_tensor_view *p = &reg->inputs[idx];
    if (!is_unit_1d(p) || p->dtype != dtype || p->dims[0] != len) {
        return false;
    }
    for (uint32_t o = 0U; o < reg->num_outputs; ++o) {
        if (velri_tensor_view_overlaps(p, &reg->outputs[o])) {
            return false;
        }
    }
    return true;
}

static bool check_region_rope_tables(const velri_tensor_view *ct, const velri_tensor_view *st,
                                     size_t rotary_dim, size_t pos_offset, size_t rows,
                                     size_t head_dim, velri_rope_mode mode, bool freq_mode,
                                     const velri_resolved_region *reg, velri_status *out_err) {
    if (mode != VELRI_ROPE_HALF && mode != VELRI_ROPE_INTERLEAVED) {
        *out_err = VELRI_ERR_UNSUPPORTED;
        return false;
    }
    if (rotary_dim == 0U || (rotary_dim & 1U) != 0U || rotary_dim > head_dim ||
        !fits_u32(rotary_dim) || !velri_tensor_view_is_contiguous(ct) ||
        !velri_tensor_view_is_contiguous(st) || ct->dtype != VELRI_DTYPE_F32 ||
        st->dtype != VELRI_DTYPE_F32) {
        *out_err = VELRI_ERR_INVALID;
        return false;
    }
    size_t ct_n = 0U, st_n = 0U;
    if (velri_tensor_view_num_elements(ct, &ct_n) != VELRI_OK ||
        velri_tensor_view_num_elements(st, &st_n) != VELRI_OK) {
        *out_err = VELRI_ERR_OVERFLOW;
        return false;
    }
    if (!fits_u32(pos_offset)) {
        *out_err = VELRI_ERR_OVERFLOW;
        return false;
    }
    if (freq_mode) {
        if (ct_n < rotary_dim || st_n < 2U) {
            *out_err = VELRI_ERR_INVALID;
            return false;
        }
    } else {
        size_t end_pos = 0U, need = 0U;
        if (velri_add_overflow_size(pos_offset, rows, &end_pos) ||
            velri_mul_overflow_size(end_pos, rotary_dim / 2U, &need)) {
            *out_err = VELRI_ERR_OVERFLOW;
            return false;
        }
        if (need > ct_n || need > st_n) {
            *out_err = VELRI_ERR_INVALID;
            return false;
        }
    }
    for (uint32_t o = 0U; o < reg->num_outputs; ++o) {
        if (velri_tensor_view_overlaps(ct, &reg->outputs[o]) ||
            velri_tensor_view_overlaps(st, &reg->outputs[o])) {
            *out_err = VELRI_ERR_INVALID;
            return false;
        }
    }
    return true;
}

static velri_status validate_region_linear_group(const velri_resolved_region *reg,
                                                 const velri_linear_desc *d, uint32_t num_projs,
                                                 uint32_t num_y_outputs) {
    if (velri_linear_classify(d) == VELRI_LIN_UNSUPPORTED) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (!reg->input_present[0] || reg->input_present[1] != d->has_x_scale) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    if (!is_unit_inner_2d(x) || x->dtype != d->x_dtype) {
        return VELRI_ERR_INVALID;
    }
    if (d->has_x_scale &&
        !check_region_1d_param_typed(reg, 1U, true, VELRI_DTYPE_F32, x->dims[0])) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t p = 0U; p < num_projs; ++p) {
        const uint32_t wi = 2U + 3U * p;
        const uint32_t bi = 3U + 3U * p;
        const uint32_t wsi = 4U + 3U * p;
        if (!reg->input_present[wi] || reg->input_present[wsi] != d->has_w_scale) {
            return VELRI_ERR_INVALID;
        }
        const velri_tensor_view *w = &reg->inputs[wi];
        if (!is_unit_inner_2d(w) || w->dtype != d->w_dtype || w->dims[1] != x->dims[1]) {
            return VELRI_ERR_INVALID;
        }
        if (!check_region_1d_param_typed(reg, bi, false, d->y_dtype, w->dims[0]) ||
            (d->has_w_scale &&
             !check_region_1d_param_typed(reg, wsi, true, VELRI_DTYPE_F32, w->dims[0]))) {
            return VELRI_ERR_INVALID;
        }
        if (p < num_y_outputs) {
            const velri_tensor_view *y = &reg->outputs[p];
            if (!is_unit_inner_2d(y) || y->dtype != d->y_dtype || y->dims[0] != x->dims[0] ||
                y->dims[1] != w->dims[0]) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    for (uint32_t o = 0U; o < num_y_outputs; ++o) {
        const velri_tensor_view *yo = &reg->outputs[o];
        if (velri_tensor_view_overlaps(x, yo)) {
            return VELRI_ERR_INVALID;
        }
        for (uint32_t p = 0U; p < num_projs; ++p) {
            if (velri_tensor_view_overlaps(&reg->inputs[2U + 3U * p], yo)) {
                return VELRI_ERR_INVALID;
            }
        }
        for (uint32_t o2 = o + 1U; o2 < num_y_outputs; ++o2) {
            if (velri_tensor_view_overlaps(yo, &reg->outputs[o2])) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

static velri_status validate_region_multi_linear(const velri_resolved_region *reg) {
    const uint32_t np = reg->raw.attr.multi_linear.num_projs;
    if ((np != 2U && np != 3U) || reg->num_inputs != 2U + 3U * np || reg->num_outputs != np) {
        return VELRI_ERR_INVALID;
    }
    return validate_region_linear_group(reg, &reg->raw.attr.multi_linear.desc, np, np);
}

static velri_status validate_region_rope_qk(const velri_resolved_region *reg) {
    if (reg->num_inputs != 4U || reg->num_outputs != 2U || !reg->input_present[0] ||
        !reg->input_present[1] || !reg->input_present[2] || !reg->input_present[3]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *q = &reg->inputs[0];
    const velri_tensor_view *k = &reg->inputs[1];
    const velri_tensor_view *ct = &reg->inputs[2];
    const velri_tensor_view *st = &reg->inputs[3];
    const velri_tensor_view *qo = &reg->outputs[0];
    const velri_tensor_view *ko = &reg->outputs[1];
    if (q->dtype != VELRI_DTYPE_F32 || k->dtype != VELRI_DTYPE_F32 || !check_same_3d(q, qo) ||
        !check_same_3d(k, ko) || q->dims[0] != k->dims[0] || q->dims[2] != k->dims[2]) {
        return VELRI_ERR_INVALID;
    }
    if (!velri_tensor_view_no_partial_overlap(q, qo) ||
        !velri_tensor_view_no_partial_overlap(k, ko) || velri_tensor_view_overlaps(q, ko) ||
        velri_tensor_view_overlaps(k, qo) || velri_tensor_view_overlaps(qo, ko)) {
        return VELRI_ERR_INVALID;
    }
    velri_status err = VELRI_OK;
    if (!check_region_rope_tables(ct, st, reg->raw.attr.rope_qk.rotary_dim,
                                  reg->raw.attr.rope_qk.pos_offset, q->dims[0], q->dims[2],
                                  reg->raw.attr.rope_qk.mode, reg->raw.attr.rope_qk.freq_mode,
                                  reg, &err)) {
        return err;
    }
    return VELRI_OK;
}

static velri_status validate_region_qkv_proj(const velri_resolved_region *reg) {
    const uint32_t nh = reg->raw.attr.qkv_proj.n_heads;
    const uint32_t nkvh = reg->raw.attr.qkv_proj.n_kv_heads;
    const uint32_t hd = reg->raw.attr.qkv_proj.head_dim;
    const bool has_rope = reg->raw.attr.qkv_proj.has_rope;
    if (nh == 0U || nkvh == 0U || hd == 0U || (nh % nkvh) != 0U ||
        reg->num_inputs != (has_rope ? 13U : 11U) || reg->num_outputs != 3U) {
        return VELRI_ERR_INVALID;
    }
    size_t q_dim = 0U, kv_dim = 0U;
    if (velri_mul_overflow_size((size_t)nh, (size_t)hd, &q_dim) ||
        velri_mul_overflow_size((size_t)nkvh, (size_t)hd, &kv_dim) || !fits_u32(q_dim) ||
        !fits_u32(kv_dim)) {
        return VELRI_ERR_OVERFLOW;
    }
    velri_status st =
        validate_region_linear_group(reg, &reg->raw.attr.qkv_proj.desc, 3U, 3U);
    if (st != VELRI_OK) {
        return st;
    }
    if (reg->outputs[0].dims[1] != q_dim || reg->outputs[1].dims[1] != kv_dim ||
        reg->outputs[2].dims[1] != kv_dim) {
        return VELRI_ERR_INVALID;
    }
    if (has_rope) {
        if (reg->raw.attr.qkv_proj.desc.y_dtype != VELRI_DTYPE_F32 ||
            !reg->input_present[11] || !reg->input_present[12]) {
            return VELRI_ERR_INVALID;
        }
        velri_status err = VELRI_OK;
        if (!check_region_rope_tables(&reg->inputs[11], &reg->inputs[12],
                                      reg->raw.attr.qkv_proj.rotary_dim,
                                      reg->raw.attr.qkv_proj.pos_offset, reg->inputs[0].dims[0],
                                      hd, reg->raw.attr.qkv_proj.rope_mode,
                                      reg->raw.attr.qkv_proj.freq_mode, reg, &err)) {
            return err;
        }
    }
    return VELRI_OK;
}

static velri_status validate_region_gated_mlp(const velri_resolved_region *reg) {
    const velri_act_kind ak = reg->raw.attr.gated_mlp.act_kind;
    const float lim = reg->raw.attr.gated_mlp.clamp_limit;
    const bool quant = reg->raw.attr.gated_mlp.quantize_out;
    if (!is_valid_act_kind(ak)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (!isfinite(lim) || lim < 0.0f ||
        reg->raw.attr.gated_mlp.desc.y_dtype != VELRI_DTYPE_F32 || reg->num_inputs != 8U ||
        reg->num_outputs != (quant ? 3U : 1U)) {
        return VELRI_ERR_INVALID;
    }
    velri_status st =
        validate_region_linear_group(reg, &reg->raw.attr.gated_mlp.desc, 2U, 1U);
    if (st != VELRI_OK) {
        return st;
    }
    if (reg->inputs[2].dims[0] != reg->inputs[5].dims[0]) {
        return VELRI_ERR_INVALID;
    }
    size_t no = 0U;
    st = check_elemwise_f32_view(&reg->outputs[0], &no);
    if (st != VELRI_OK) {
        return st;
    }
    (void)no;
    if (quant &&
        !check_region_quant_outputs(&reg->outputs[0], &reg->outputs[1], &reg->outputs[2], reg,
                                    1U)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_region_linear_residual(const velri_resolved_region *reg) {
    const velri_linear_desc *d = &reg->raw.attr.linear_residual.desc;
    if (velri_linear_classify(d) == VELRI_LIN_UNSUPPORTED) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (d->y_dtype != VELRI_DTYPE_F32 || reg->num_inputs != 6U || reg->num_outputs != 1U ||
        !reg->input_present[0] || !reg->input_present[1] || !reg->input_present[5] ||
        reg->input_present[3] != d->has_x_scale || reg->input_present[4] != d->has_w_scale) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *w = &reg->inputs[1];
    const velri_tensor_view *res = &reg->inputs[5];
    const velri_tensor_view *out = &reg->outputs[0];
    size_t n_res = 0U;
    velri_status st = check_elemwise_f32_view(res, &n_res);
    if (st != VELRI_OK) {
        return st;
    }
    (void)n_res;
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(w) || !is_unit_inner_2d(res) ||
        x->dtype != d->x_dtype || w->dtype != d->w_dtype || res->dtype != VELRI_DTYPE_F32 ||
        x->dims[1] != w->dims[1] || x->dims[0] != res->dims[0] || w->dims[0] != res->dims[1] ||
        !velri_tensor_view_identical_layout(res, out)) {
        return VELRI_ERR_INVALID;
    }
    if (!check_region_1d_param_typed(reg, 2U, false, VELRI_DTYPE_F32, w->dims[0]) ||
        (d->has_x_scale &&
         !check_region_1d_param_typed(reg, 3U, true, VELRI_DTYPE_F32, x->dims[0])) ||
        (d->has_w_scale &&
         !check_region_1d_param_typed(reg, 4U, true, VELRI_DTYPE_F32, w->dims[0])) ||
        velri_tensor_view_overlaps(x, out) || velri_tensor_view_overlaps(w, out)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static bool is_dense_fp_weight_dtype(velri_dtype dt) {
    return dt == VELRI_DTYPE_F32 || dt == VELRI_DTYPE_F16 || dt == VELRI_DTYPE_BF16;
}

static velri_status validate_region_stream_mix(const velri_resolved_region *reg) {
    const uint32_t g = reg->raw.attr.stream_mix.num_streams;
    const float eps = reg->raw.attr.stream_mix.eps;
    const bool has_inj = reg->raw.attr.stream_mix.has_inject;
    if (g == 0U || !(eps > 0.0f) || !isfinite(eps) ||
        !isfinite(reg->raw.attr.stream_mix.down_scale) ||
        !isfinite(reg->raw.attr.stream_mix.inject_in_scale) ||
        !isfinite(reg->raw.attr.stream_mix.inject_out_scale)) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t exp_in = has_inj ? 5U : 4U;
    const uint32_t exp_out = has_inj ? 2U : 1U;
    if (reg->num_inputs != exp_in || reg->num_outputs != exp_out) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < exp_in; ++i) {
        if (!reg->input_present[i]) return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *wd = &reg->inputs[2];
    const velri_tensor_view *wu = &reg->inputs[3];
    const velri_tensor_view *out = &reg->outputs[0];
    if (!is_unit_inner_2d(x) || x->dtype != VELRI_DTYPE_F32 || (x->dims[1] % (size_t)g) != 0U ||
        !is_unit_inner_2d(wd) || !is_unit_inner_2d(wu) || !is_unit_inner_2d(out) ||
        out->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (!is_dense_fp_weight_dtype(wd->dtype) || wu->dtype != wd->dtype) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const size_t gd = x->dims[1];
    const size_t d_dim = gd / (size_t)g;
    const size_t r_dim = wd->dims[0];
    if (r_dim == 0U || wd->dims[1] != gd || wu->dims[0] != gd || wu->dims[1] != r_dim ||
        out->dims[0] != x->dims[0] || out->dims[1] != d_dim ||
        !check_region_1d_param_typed(reg, 1U, true, VELRI_DTYPE_F32, gd)) {
        return VELRI_ERR_INVALID;
    }
    if (has_inj) {
        const velri_tensor_view *wi = &reg->inputs[4];
        const velri_tensor_view *oi = &reg->outputs[1];
        if (!is_unit_inner_2d(wi) || !is_unit_inner_2d(oi) || oi->dtype != VELRI_DTYPE_F32 ||
            wi->dims[0] != (size_t)g || wi->dims[1] != gd ||
            oi->dims[0] != x->dims[0] || oi->dims[1] != (size_t)g ||
            velri_tensor_view_overlaps(out, oi)) {
            return VELRI_ERR_INVALID;
        }
        if (wi->dtype != wd->dtype) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    for (uint32_t o = 0U; o < exp_out; ++o) {
        for (uint32_t i = 0U; i < exp_in; ++i) {
            if (velri_tensor_view_overlaps(&reg->inputs[i], &reg->outputs[o])) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

static velri_status validate_region_stream_combine(const velri_resolved_region *reg) {
    const uint32_t g = reg->raw.attr.stream_combine.num_streams;
    if (g == 0U || reg->num_inputs != 3U || reg->num_outputs != 1U ||
        !reg->input_present[0] || !reg->input_present[1] || !reg->input_present[2]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *res = &reg->inputs[0];
    const velri_tensor_view *bo = &reg->inputs[1];
    const velri_tensor_view *inj = &reg->inputs[2];
    const velri_tensor_view *out = &reg->outputs[0];
    if (!is_contiguous_2d(res) || !is_unit_inner_2d(bo) || !is_unit_inner_2d(inj) ||
        !is_contiguous_2d(out) || res->dtype != VELRI_DTYPE_F32 || bo->dtype != VELRI_DTYPE_F32 ||
        inj->dtype != VELRI_DTYPE_F32 || out->dtype != VELRI_DTYPE_F32 ||
        res->dims[0] != out->dims[0] || res->dims[1] != out->dims[1] ||
        !velri_tensor_view_no_partial_overlap(res, out)) {
        return VELRI_ERR_INVALID;
    }
    size_t gd = 0U;
    if (velri_mul_overflow_size((size_t)g, bo->dims[1], &gd) ||
        res->dims[0] != bo->dims[0] || res->dims[0] != inj->dims[0] ||
        res->dims[1] != gd || inj->dims[1] != (size_t)g ||
        velri_tensor_view_overlaps(bo, out) || velri_tensor_view_overlaps(inj, out)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static bool check_region_head_param(const velri_tensor_view *v, size_t n_heads,
                                    const velri_resolved_region *reg) {
    if (v->dtype != VELRI_DTYPE_F32) return false;
    bool ok_shape = (is_unit_1d(v) && v->dims[0] == n_heads) ||
                    (is_nonoverlapping_unit_inner_3d(v) && v->dims[0] == 1U &&
                     v->dims[1] == 1U && v->dims[2] == n_heads);
    if (!ok_shape) return false;
    for (uint32_t o = 0U; o < reg->num_outputs; ++o) {
        if (velri_tensor_view_overlaps(v, &reg->outputs[o])) return false;
    }
    return true;
}

static velri_status validate_region_recurrent_gate(const velri_resolved_region *reg) {
    const velri_dtype w_dt = reg->raw.attr.recurrent_gate.w_dtype;
    if (!is_dense_fp_weight_dtype(w_dt)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (reg->num_inputs != 5U || reg->num_outputs != 2U) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < 5U; ++i) {
        if (!reg->input_present[i]) return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *wb = &reg->inputs[1];
    const velri_tensor_view *wa = &reg->inputs[2];
    const velri_tensor_view *dtb = &reg->inputs[3];
    const velri_tensor_view *alog = &reg->inputs[4];
    const velri_tensor_view *beta = &reg->outputs[0];
    const velri_tensor_view *gout = &reg->outputs[1];
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(wb) || !is_unit_inner_2d(wa) ||
        !is_unit_inner_2d(beta) || !is_unit_inner_2d(gout) ||
        x->dtype != VELRI_DTYPE_F32 || beta->dtype != VELRI_DTYPE_F32 ||
        gout->dtype != VELRI_DTYPE_F32 || wb->dtype != w_dt || wa->dtype != w_dt) {
        return VELRI_ERR_INVALID;
    }
    const size_t nh = wb->dims[0];
    if (wb->dims[1] != x->dims[1] || wa->dims[0] != nh || wa->dims[1] != x->dims[1] ||
        beta->dims[0] != x->dims[0] || beta->dims[1] != nh ||
        gout->dims[0] != x->dims[0] || gout->dims[1] != nh ||
        !check_region_head_param(dtb, nh, reg) || !check_region_head_param(alog, nh, reg) ||
        velri_tensor_view_overlaps(beta, gout)) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t o = 0U; o < 2U; ++o) {
        for (uint32_t i = 0U; i < 3U; ++i) {
            if (velri_tensor_view_overlaps(&reg->inputs[i], &reg->outputs[o])) {
                return VELRI_ERR_INVALID;
            }
        }
    }
    return VELRI_OK;
}

static velri_status validate_region_conv1d_act(const velri_resolved_region *reg) {
    const uint32_t k = reg->raw.attr.conv1d_act.kernel_size;
    const uint32_t dil = reg->raw.attr.conv1d_act.dilation;
    const velri_act_kind ak = reg->raw.attr.conv1d_act.act_kind;
    if (!is_valid_act_kind(ak)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (k == 0U || k > 16U || dil == 0U || reg->num_inputs < 2U || !reg->input_present[0] ||
        !reg->input_present[1]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *w = &reg->inputs[1];
    const velri_tensor_view *y = &reg->outputs[0];
    if (!is_unit_inner_2d(x) || !is_unit_inner_2d(w) || !is_unit_inner_2d(y) ||
        x->dtype != VELRI_DTYPE_F32 || y->dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_INVALID;
    }
    if (!is_dense_fp_weight_dtype(w->dtype)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (x->dims[0] != y->dims[0] || x->dims[1] != y->dims[1] ||
        w->dims[0] != x->dims[1] || w->dims[1] != (size_t)k ||
        velri_tensor_view_overlaps(x, y) || velri_tensor_view_overlaps(w, y)) {
        return VELRI_ERR_INVALID;
    }
    if (k == 1U) {
        if ((reg->num_inputs > 2U && reg->input_present[2]) || reg->num_outputs != 1U) {
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    size_t hist = 0U;
    if (velri_mul_overflow_size((size_t)(k - 1U), (size_t)dil, &hist) || !fits_u32(hist)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (reg->num_inputs != 3U || !reg->input_present[2] || reg->num_outputs != 2U) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *si = &reg->inputs[2];
    const velri_tensor_view *so = &reg->outputs[1];
    if (!check_same_2d(si, so) || si->dtype != VELRI_DTYPE_F32 ||
        si->dims[0] != x->dims[1] || si->dims[1] != hist ||
        !velri_tensor_view_no_partial_overlap(si, so) ||
        velri_tensor_view_overlaps(si, y) || velri_tensor_view_overlaps(so, x) ||
        velri_tensor_view_overlaps(so, w) || velri_tensor_view_overlaps(so, y)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_region_gated_rmsnorm(const velri_resolved_region *reg) {
    const uint32_t g = reg->raw.attr.gated_rmsnorm.num_groups;
    const float eps = reg->raw.attr.gated_rmsnorm.eps;
    const velri_act_kind ak = reg->raw.attr.gated_rmsnorm.act_kind;
    if (!is_valid_act_kind(ak)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (g == 0U || !(eps > 0.0f) || !isfinite(eps) || reg->num_inputs < 2U ||
        reg->num_inputs > 3U || reg->num_outputs != 1U ||
        !reg->input_present[0] || !reg->input_present[1]) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *x = &reg->inputs[0];
    const velri_tensor_view *z = &reg->inputs[1];
    const velri_tensor_view *out = &reg->outputs[0];
    if (!is_unit_inner_2d(x) || !is_contiguous_2d(z) || !is_contiguous_2d(out) ||
        x->dtype != VELRI_DTYPE_F32 || z->dtype != VELRI_DTYPE_F32 ||
        out->dtype != VELRI_DTYPE_F32 || (x->dims[1] % (size_t)g) != 0U ||
        x->dims[0] != z->dims[0] || x->dims[1] != z->dims[1] ||
        x->dims[0] != out->dims[0] || x->dims[1] != out->dims[1] ||
        !velri_tensor_view_no_partial_overlap(x, out) || velri_tensor_view_overlaps(z, out)) {
        return VELRI_ERR_INVALID;
    }
    const size_t d = x->dims[1] / (size_t)g;
    if (!check_region_1d_param_typed(reg, 2U, false, VELRI_DTYPE_F32, d)) {
        return VELRI_ERR_INVALID;
    }
    return VELRI_OK;
}

static velri_status validate_region_sparse_index_topk(const velri_resolved_region *reg) {
    if (reg->num_inputs != 2U || !reg->input_present[0] || !reg->input_present[1] ||
        (reg->num_outputs != 1U && reg->num_outputs != 2U)) {
        return VELRI_ERR_INVALID;
    }
    const velri_tensor_view *q = &reg->inputs[0];
    const velri_tensor_view *kp = &reg->inputs[1];
    const velri_tensor_view *idx = &reg->outputs[0];
    const velri_tensor_view *val = (reg->num_outputs == 2U) ? &reg->outputs[1] : nullptr;
    const uint32_t nh = reg->raw.attr.sparse_index_topk.n_heads;
    const uint32_t hd = reg->raw.attr.sparse_index_topk.head_dim;
    const uint32_t k = reg->raw.attr.sparse_index_topk.k;
    const uint32_t div = reg->raw.attr.sparse_index_topk.kv_block_div;
    const float sc = reg->raw.attr.sparse_index_topk.scale;
    const float osc = reg->raw.attr.sparse_index_topk.out_scale;
    if (nh == 0U || hd == 0U || k == 0U || div == 0U ||
        !isfinite(sc) || sc <= 0.0f || !isfinite(osc) || osc <= 0.0f) {
        return VELRI_ERR_INVALID;
    }
    size_t q_cols = 0U;
    if (velri_mul_overflow_size((size_t)nh, (size_t)hd, &q_cols)) {
        return VELRI_ERR_OVERFLOW;
    }
    if (!is_unit_inner_2d(q) || q->dtype != VELRI_DTYPE_F32 || q->dims[1] != q_cols) {
        return VELRI_ERR_INVALID;
    }
    if (kp->rank != 3U || kp->dims[0] == 0U || kp->dims[1] != 1U || kp->dims[2] != (size_t)hd ||
        kp->strides[2] != 1U || kp->dims[0] > (size_t)UINT32_MAX ||
        (kp->dtype != VELRI_DTYPE_F32 && kp->dtype != VELRI_DTYPE_F16)) {
        return VELRI_ERR_INVALID;
    }
    if (!is_unit_inner_2d(idx) || idx->dtype != VELRI_DTYPE_I32 ||
        idx->dims[0] != q->dims[0] || idx->dims[1] != (size_t)k) {
        return VELRI_ERR_INVALID;
    }
    if (velri_tensor_view_overlaps(q, idx) || velri_tensor_view_overlaps(kp, idx)) {
        return VELRI_ERR_INVALID;
    }
    if (val) {
        if (!is_unit_inner_2d(val) || val->dtype != VELRI_DTYPE_F32 ||
            val->dims[0] != q->dims[0] || val->dims[1] != (size_t)k ||
            velri_tensor_view_overlaps(q, val) || velri_tensor_view_overlaps(kp, val) ||
            velri_tensor_view_overlaps(idx, val)) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

velri_status velri_region_validate(const velri_resolved_region *reg) {
    if (!reg || reg->num_inputs > VELRI_REGION_MAX_INPUTS || reg->num_outputs == 0U ||
        reg->num_outputs > VELRI_REGION_MAX_OUTPUTS) {
        return VELRI_ERR_INVALID;
    }
    switch (reg->kind) {
    case VELRI_REGION_SDPA:
        return validate_region_sdpa(reg);
    case VELRI_REGION_ADD_RMSNORM:
        return validate_region_add_rmsnorm(reg);
    case VELRI_REGION_NORM_QUANT:
        return validate_region_norm_quant(reg);
    case VELRI_REGION_GATED_ACT:
        return validate_region_gated_act(reg);
    case VELRI_REGION_MULTI_LINEAR:
        return validate_region_multi_linear(reg);
    case VELRI_REGION_ROPE_QK:
        return validate_region_rope_qk(reg);
    case VELRI_REGION_QKV_PROJ:
        return validate_region_qkv_proj(reg);
    case VELRI_REGION_GATED_MLP:
        return validate_region_gated_mlp(reg);
    case VELRI_REGION_LINEAR_RESIDUAL:
        return validate_region_linear_residual(reg);
    case VELRI_REGION_STREAM_MIX:
        return validate_region_stream_mix(reg);
    case VELRI_REGION_STREAM_COMBINE:
        return validate_region_stream_combine(reg);
    case VELRI_REGION_RECURRENT_GATE:
        return validate_region_recurrent_gate(reg);
    case VELRI_REGION_CONV1D_ACT:
        return validate_region_conv1d_act(reg);
    case VELRI_REGION_GATED_RMSNORM:
        return validate_region_gated_rmsnorm(reg);
    case VELRI_REGION_SPARSE_INDEX_TOPK:
        return validate_region_sparse_index_topk(reg);
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}
