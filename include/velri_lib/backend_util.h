#ifndef VELRI_LIB_BACKEND_UTIL_H
#define VELRI_LIB_BACKEND_UTIL_H

#include "velri_lib/backend.h"
#include "velri_lib/platform.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Public Backend-Authoring Utilities for Velri-lib.
 *
 * Exposes the single source of truth for overflow-checked allocation sizing,
 * buffer-binding helpers, tensor-view overlap predicates, op/region validation
 * & linear classification, and unified dynamic step-parameter semantics so both
 * built-in backend bricks (`src/backend/<name>/`) and third-party/test backends
 * never need to include private core headers (`core_internal.h` / `ops_internal.h`).
 */

enum {
    /* Cross-language (C23 <-> GLSL) epilogue bitflags for Linear & BatchedMatmul. */
    VELRI_EP_FLAG_BIAS    = 1U << 0,
    VELRI_EP_FLAG_X_SCALE = 1U << 1,
    VELRI_EP_FLAG_W_SCALE = 1U << 2,

    /* Cross-language (C23 <-> GLSL) FWHT sign-vector modes & odd-DCT cap. */
    VELRI_FWHT_SUH_NONE  = 0U,
    VELRI_FWHT_SUH_F32   = 1U,
    VELRI_FWHT_SUH_F16   = 2U,
    VELRI_FWHT_MAX_ODD_Q = 512U
};

typedef enum {
    VELRI_LIN_UNSUPPORTED = -1,
    VELRI_LIN_F32         = 0,
    VELRI_LIN_F16_F32     = 1,
    VELRI_LIN_BF16_F32    = 2,
    VELRI_LIN_F32X_F16W   = 3,
    VELRI_LIN_F32X_BF16W  = 4,
    VELRI_LIN_F64         = 5,
    VELRI_LIN_W8A8_F32    = 6
} velri_linear_mode;

typedef struct {
    uint32_t min_inputs;
    uint32_t max_inputs;
    uint32_t num_outputs;
    uint32_t req_input_mask;   /* Bit i => inputs[i] must be present */
    uint32_t rmw_output_mask;  /* Bit o => outputs[o] is read-modify-write */
    bool always_dynamic_seq;   /* Axis-0 scales with seq_len_override even when op.dynamic_seq==false */
    bool rows_from_output0;    /* True for GATHER (outputs[0].dims[0]); false => inputs[0].dims[0] */
} velri_op_meta;

typedef struct {
    uint32_t active_t;
    uint32_t kv_pos;
    uint32_t d_k;
    uint32_t d_v;
    uint32_t max_ctx;
    float scale;
} velri_sdpa_step_args;

/* ---- Overflow-Checked Arithmetic & Allocation Sizing ---- */

velri_status velri_shape_byte_size(velri_dtype dtype, uint32_t rank, const size_t *dims,
                                   size_t *out_bytes);

static inline bool velri_is_pow2(size_t x) { return x != 0U && (x & (x - 1U)) == 0U; }

static inline bool velri_mul_overflow_size(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > SIZE_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline bool velri_add_overflow_size(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) {
        return true;
    }
    *out = a + b;
    return false;
}

static inline size_t velri_sat_add_size(size_t a, size_t b) {
    return (a > SIZE_MAX - b) ? SIZE_MAX : (a + b);
}

static inline bool velri_align_up_overflow(size_t n, size_t align, size_t *out) {
    if (align <= 1U) {
        *out = n;
        return false;
    }
    if (!velri_is_pow2(align)) {
        return true;
    }
    size_t mask = align - 1U;
    if (n > SIZE_MAX - mask) {
        return true;
    }
    *out = (n + mask) & ~mask;
    return false;
}

static inline size_t velri_align_up(size_t n, size_t align) {
    size_t out = 0U;
    return velri_align_up_overflow(n, align, &out) ? SIZE_MAX : out;
}

static inline uint32_t velri_div_ceil_u32(uint32_t a, uint32_t b) {
    return (a == 0U) ? 0U : (1U + (a - 1U) / b);
}

static inline uint32_t velri_u32_log2_pow2(uint32_t v) {
    uint32_t s = 0U;
    while (v > 1U) {
        v >>= 1U;
        s++;
    }
    return s;
}

static inline velri_status velri_calc_alloc_bytes(size_t bytes, size_t align, size_t min_align,
                                                  size_t *out_align, size_t *out_bytes) {
    size_t eff_align = (align == 0U) ? min_align : align;
    if (!velri_is_pow2(eff_align)) {
        return VELRI_ERR_INVALID;
    }
    if (eff_align < min_align) {
        eff_align = min_align;
    }
    size_t req = bytes ? bytes : eff_align;
    size_t alloc_sz = 0U;
    if (velri_align_up_overflow(req, eff_align, &alloc_sz)) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_align = eff_align;
    *out_bytes = alloc_sz;
    return VELRI_OK;
}

/* ---- Buffer Binding Helpers ---- */

static inline void *velri_binding_ptr(const velri_buffer_binding *b) {
    return (void *)((uint8_t *)b->mem_handle + b->byte_offset);
}

static inline const void *velri_binding_cptr(const velri_buffer_binding *b) {
    return (const void *)((const uint8_t *)b->mem_handle + b->byte_offset);
}

static inline bool velri_binding_range_valid(const velri_buffer_binding *b, size_t bytes) {
    return b && b->mem_handle && b->byte_offset <= b->byte_size &&
           bytes <= b->byte_size - b->byte_offset;
}

/* ---- Tensor-View Layout Predicates ---- */

bool velri_tensor_view_overlaps(const velri_tensor_view *a, const velri_tensor_view *b);
bool velri_tensor_view_identical_layout(const velri_tensor_view *a, const velri_tensor_view *b);
bool velri_tensor_view_no_partial_overlap(const velri_tensor_view *in,
                                          const velri_tensor_view *out);
bool velri_tensor_view_covers_storage(const velri_tensor_view *v, size_t storage_bytes);

/* ---- Op & Region Metadata Registry & Validation ---- */

const velri_op_meta *velri_op_get_meta(velri_op_kind kind);
velri_linear_mode velri_linear_classify(const velri_linear_desc *d);
velri_status velri_op_validate_custom_layout(const velri_resolved_op *op);
velri_status velri_op_validate(const velri_resolved_op *op);
velri_status velri_region_validate(const velri_resolved_region *region);
bool velri_region_output_is_rmw(velri_region_kind kind, uint32_t out_idx);

/* ---- Unified Dynamic Step-Parameter Semantics ---- */

static inline bool velri_step_is_paged_batch(const velri_step_params *params) {
    return params != nullptr && params->num_seqs > 0U;
}

static inline velri_status velri_validate_step_params_header(const velri_step_params *params) {
    if (!params) {
        return VELRI_OK;
    }
    if (params->has_pos_offset && params->pos_offset_override > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    if (params->has_seq_len) {
        if (params->seq_len_override == 0U) {
            return VELRI_ERR_INVALID;
        }
        if (params->seq_len_override > (size_t)UINT32_MAX) {
            return VELRI_ERR_OVERFLOW;
        }
    }
    if (params->has_kv_len && params->kv_len_override > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    if (params->num_seqs > 0U) {
        if (!params->seqs || !params->block_table || !params->has_seq_len ||
            params->kv_block_size == 0U ||
            (params->kv_block_size & (params->kv_block_size - 1U)) != 0U) {
            return VELRI_ERR_INVALID;
        }
        size_t expected_tok = 0U;
        for (uint32_t b = 0U; b < params->num_seqs; ++b) {
            const velri_batch_seq_desc *sd = &params->seqs[b];
            if (sd->seq_len == 0U || (size_t)sd->token_offset != expected_tok) {
                return VELRI_ERR_INVALID;
            }
            if (velri_add_overflow_size(expected_tok, (size_t)sd->seq_len, &expected_tok)) {
                return VELRI_ERR_OVERFLOW;
            }
            size_t kv_end = 0U;
            if (velri_add_overflow_size((size_t)sd->kv_len, (size_t)sd->seq_len, &kv_end)) {
                return VELRI_ERR_OVERFLOW;
            }
            size_t need_blocks =
                (kv_end + (size_t)params->kv_block_size - 1U) / (size_t)params->kv_block_size;
            if ((size_t)sd->num_blocks < need_blocks) {
                return VELRI_ERR_INVALID;
            }
            size_t bt_end = 0U;
            if (velri_add_overflow_size((size_t)sd->block_table_off, (size_t)sd->num_blocks,
                                        &bt_end) ||
                bt_end > (size_t)params->block_table_len) {
                return VELRI_ERR_INVALID;
            }
        }
        if (expected_tok != params->seq_len_override) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static inline velri_status velri_step_paged_max_pos_end(const velri_step_params *params,
                                                        size_t *out_max_end) {
    size_t max_end = 0U;
    for (uint32_t b = 0U; b < params->num_seqs; ++b) {
        size_t end_p = 0U;
        if (velri_add_overflow_size((size_t)params->seqs[b].pos_offset,
                                    (size_t)params->seqs[b].seq_len, &end_p)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (end_p > max_end) {
            max_end = end_p;
        }
    }
    *out_max_end = max_end;
    return VELRI_OK;
}

static inline velri_status velri_step_paged_max_phys_kv_end(const velri_step_params *params,
                                                            size_t *out_max_end) {
    size_t max_end = 0U;
    const size_t bsz = (size_t)params->kv_block_size;
    for (uint32_t b = 0U; b < params->num_seqs; ++b) {
        const velri_batch_seq_desc *sd = &params->seqs[b];
        for (uint32_t j = 0U; j < sd->num_blocks; ++j) {
            uint32_t blk_id = params->block_table[sd->block_table_off + j];
            size_t end_row = 0U;
            if (velri_mul_overflow_size((size_t)blk_id + 1U, bsz, &end_row)) {
                return VELRI_ERR_OVERFLOW;
            }
            if (end_row > max_end) {
                max_end = end_row;
            }
        }
    }
    *out_max_end = max_end;
    return VELRI_OK;
}

static inline bool velri_op_is_dynamic_seq(const velri_resolved_op *op) {
    if (!op) {
        return false;
    }
    const velri_op_meta *m = velri_op_get_meta(op->kind);
    return op->raw.dynamic_seq || (m && m->always_dynamic_seq);
}

static inline bool velri_op_output_is_rmw(velri_op_kind kind, uint32_t out_idx) {
    const velri_op_meta *m = velri_op_get_meta(kind);
    return m && out_idx < 32U && ((m->rmw_output_mask & (1U << out_idx)) != 0U);
}

static inline size_t velri_op_static_rows(const velri_resolved_op *op) {
    if (!op) {
        return 0U;
    }
    const velri_op_meta *m = velri_op_get_meta(op->kind);
    if (m && m->rows_from_output0) {
        return op->num_outputs > 0U ? op->outputs[0].dims[0] : 0U;
    }
    return op->num_inputs > 0U ? op->inputs[0].dims[0] : 0U;
}

static inline velri_status velri_resolve_active_rows_for(size_t static_rows, bool is_dynamic,
                                                         const velri_step_params *params,
                                                         uint32_t *out_rows) {
    size_t active = static_rows;
    if (params && params->has_seq_len && is_dynamic) {
        if (params->seq_len_override == 0U || params->seq_len_override > static_rows) {
            return VELRI_ERR_INVALID;
        }
        active = params->seq_len_override;
    }
    if (active == 0U) {
        return VELRI_ERR_INVALID;
    }
    if (active > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_rows = (uint32_t)active;
    return VELRI_OK;
}

static inline velri_status velri_op_active_rows(const velri_resolved_op *op,
                                                const velri_step_params *params,
                                                uint32_t *out_rows) {
    return velri_resolve_active_rows_for(velri_op_static_rows(op), velri_op_is_dynamic_seq(op),
                                         params, out_rows);
}

static inline velri_status velri_op_effective_elemwise_count(const velri_resolved_op *op,
                                                             const velri_tensor_view *v,
                                                             const velri_step_params *params,
                                                             uint32_t *out_count) {
    size_t n = 0U;
    velri_status st = velri_tensor_view_num_elements(v, &n);
    if (st != VELRI_OK) {
        return st;
    }
    if (params && params->has_seq_len && velri_op_is_dynamic_seq(op) && v->rank >= 1U &&
        v->dims[0] > 0U) {
        if (params->seq_len_override == 0U || params->seq_len_override > v->dims[0]) {
            return VELRI_ERR_INVALID;
        }
        n = params->seq_len_override * (n / v->dims[0]);
    }
    if (n == 0U) {
        return VELRI_ERR_INVALID;
    }
    if (n > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_count = (uint32_t)n;
    return VELRI_OK;
}

static inline velri_status velri_op_resolve_pos_offset(size_t static_pos,
                                                       const velri_step_params *params,
                                                       uint32_t *out_pos) {
    size_t pos = (params && params->has_pos_offset) ? params->pos_offset_override : static_pos;
    if (pos > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_pos = (uint32_t)pos;
    return VELRI_OK;
}

static inline velri_status velri_op_resolve_rope_step(const velri_resolved_op *op,
                                                      const velri_step_params *params,
                                                      uint32_t *out_rows, uint32_t *out_pos) {
    uint32_t active_t = 0U;
    velri_status st = velri_op_active_rows(op, params, &active_t);
    if (st != VELRI_OK) {
        return st;
    }
    uint32_t pos = 0U;
    size_t end_pos = 0U;
    if (velri_step_is_paged_batch(params)) {
        st = velri_step_paged_max_pos_end(params, &end_pos);
        if (st != VELRI_OK) {
            return st;
        }
    } else {
        st = velri_op_resolve_pos_offset(op->raw.attr.rope.pos_offset, params, &pos);
        if (st != VELRI_OK) {
            return st;
        }
        if (velri_add_overflow_size((size_t)pos, (size_t)active_t, &end_pos)) {
            return VELRI_ERR_OVERFLOW;
        }
    }
    size_t ct_n = 0U, st_n = 0U;
    if (velri_tensor_view_num_elements(&op->inputs[1], &ct_n) != VELRI_OK ||
        velri_tensor_view_num_elements(&op->inputs[2], &st_n) != VELRI_OK) {
        return VELRI_ERR_INVALID;
    }
    if (op->raw.attr.rope.freq_mode) {
        if (ct_n < op->raw.attr.rope.rotary_dim || st_n < 2U) {
            return VELRI_ERR_INVALID;
        }
    } else {
        size_t need = 0U;
        if (velri_mul_overflow_size(end_pos, op->raw.attr.rope.rotary_dim / 2U, &need)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (ct_n < need || st_n < need) {
            return VELRI_ERR_INVALID;
        }
    }
    if (out_rows) {
        *out_rows = active_t;
    }
    if (out_pos) {
        *out_pos = pos;
    }
    return VELRI_OK;
}

static inline velri_status velri_op_resolve_kv_pos(const velri_step_params *params,
                                                   uint32_t *out_kv_pos) {
    size_t kv_pos = 0U;
    if (params) {
        if (params->has_kv_len) {
            kv_pos = params->kv_len_override;
        } else if (params->has_pos_offset) {
            kv_pos = params->pos_offset_override;
        }
    }
    if (kv_pos > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_kv_pos = (uint32_t)kv_pos;
    return VELRI_OK;
}

static inline velri_status velri_resolve_kv_window_for(size_t static_rows, bool is_dynamic,
                                                       const velri_step_params *params,
                                                       size_t max_ctx_sz, uint32_t *out_active_t,
                                                       uint32_t *out_kv_pos,
                                                       uint32_t *out_kv_end) {
    uint32_t active_t = 0U;
    velri_status st = velri_resolve_active_rows_for(static_rows, is_dynamic, params, &active_t);
    if (st != VELRI_OK) {
        return st;
    }
    uint32_t kv_pos = 0U;
    st = velri_op_resolve_kv_pos(params, &kv_pos);
    if (st != VELRI_OK) {
        return st;
    }
    size_t kv_end = 0U;
    if (velri_add_overflow_size((size_t)kv_pos, (size_t)active_t, &kv_end) ||
        max_ctx_sz > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    if (kv_end > max_ctx_sz) {
        return VELRI_ERR_INVALID;
    }
    if (out_active_t) *out_active_t = active_t;
    if (out_kv_pos) *out_kv_pos = kv_pos;
    if (out_kv_end) *out_kv_end = (uint32_t)kv_end;
    return VELRI_OK;
}

static inline size_t velri_op_kv_logical_max_ctx(const velri_resolved_op *op) {
    switch (op->kind) {
    case VELRI_OP_SLICE_WRITE:
        if (op->raw.attr.slice_write.stride_div > 1U) {
            if (op->raw.attr.slice_write.max_ctx > 0U) {
                return (size_t)op->raw.attr.slice_write.max_ctx;
            }
            size_t sd = (size_t)op->raw.attr.slice_write.stride_div;
            return (op->outputs[0].dims[0] <= (SIZE_MAX - (sd - 1U)) / sd)
                       ? (op->outputs[0].dims[0] * sd + (sd - 1U))
                       : SIZE_MAX;
        }
        if (op->raw.attr.slice_write.ring_wrap && op->raw.attr.slice_write.max_ctx > 0U) {
            return (size_t)op->raw.attr.slice_write.max_ctx;
        }
        return op->outputs[0].dims[0];
    case VELRI_OP_MASK:
        if (op->raw.attr.mask.ring_kv && op->raw.attr.mask.max_ctx > 0U) {
            return (size_t)op->raw.attr.mask.max_ctx;
        }
        return op->inputs[0].dims[2];
    case VELRI_OP_SOFTMAX:
        if (op->raw.attr.softmax.ring_kv && op->raw.attr.softmax.max_ctx > 0U) {
            return (size_t)op->raw.attr.softmax.max_ctx;
        }
        return op->inputs[0].dims[2];
    case VELRI_OP_BATCHED_MATMUL:
        if (op->raw.attr.batched_matmul.kv_div > 1U) {
            if (op->raw.attr.batched_matmul.max_ctx > 0U) {
                return (size_t)op->raw.attr.batched_matmul.max_ctx;
            }
            size_t kd = (size_t)op->raw.attr.batched_matmul.kv_div;
            return (op->inputs[1].dims[0] <= (SIZE_MAX - (kd - 1U)) / kd)
                       ? (op->inputs[1].dims[0] * kd + (kd - 1U))
                       : SIZE_MAX;
        }
        if (op->raw.attr.batched_matmul.ring_kv && op->raw.attr.batched_matmul.max_ctx > 0U) {
            return (size_t)op->raw.attr.batched_matmul.max_ctx;
        }
        return op->inputs[1].dims[0];
    default:
        return 0U;
    }
}

static inline velri_status velri_op_resolve_kv_window(const velri_resolved_op *op,
                                                      const velri_step_params *params,
                                                      size_t phys_cap_sz, uint32_t *out_active_t,
                                                      uint32_t *out_kv_pos, uint32_t *out_kv_end) {
    size_t logical_max = velri_op_kv_logical_max_ctx(op);
    if (logical_max < phys_cap_sz) {
        logical_max = phys_cap_sz;
    }
    uint32_t active_t = 0U, kv_pos = 0U, total_end = 0U;
    velri_status st = velri_resolve_kv_window_for(velri_op_static_rows(op),
                                                  velri_op_is_dynamic_seq(op), params, logical_max,
                                                  &active_t, &kv_pos, &total_end);
    if (st != VELRI_OK) {
        return st;
    }
    if (out_active_t) *out_active_t = active_t;
    if (out_kv_pos) *out_kv_pos = kv_pos;
    if (out_kv_end) {
        uint32_t cap = (phys_cap_sz > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)phys_cap_sz;
        *out_kv_end = (total_end < cap) ? total_end : cap;
    }
    return VELRI_OK;
}

static inline bool velri_kv_views_share_prefix(velri_storage_id k_in_sid, size_t k_in_off,
                                               size_t k_in_s0, velri_storage_id v_in_sid,
                                               size_t v_in_off, size_t v_in_s0,
                                               velri_storage_id k_cache_sid, size_t k_cache_off,
                                               size_t k_cache_s0, size_t k_cache_s1,
                                               velri_storage_id v_cache_sid, size_t v_cache_off,
                                               size_t v_cache_s0, size_t v_cache_s1,
                                               uint32_t n_kv_heads, uint32_t dk, uint32_t dv) {
    bool cache_ok = (k_cache_sid == v_cache_sid && k_cache_off == v_cache_off &&
                     k_cache_s0 == v_cache_s0 && k_cache_s1 == v_cache_s1 && dv <= dk);
    bool in_ok = (k_in_sid == v_in_sid && k_in_off == v_in_off && k_in_s0 == v_in_s0 &&
                  (dv == dk || n_kv_heads == 1U));
    return cache_ok && in_ok;
}

static inline bool velri_region_is_dynamic_seq(const velri_resolved_region *reg) {
    if (!reg) {
        return false;
    }
    return reg->kind == VELRI_REGION_SDPA || reg->raw.dynamic_seq;
}

static inline velri_status velri_region_active_rows(const velri_resolved_region *reg,
                                                    const velri_step_params *params,
                                                    uint32_t *out_rows) {
    if (!reg || reg->num_inputs == 0U || !reg->input_present[0]) {
        return VELRI_ERR_INVALID;
    }
    return velri_resolve_active_rows_for(reg->inputs[0].dims[0],
                                         velri_region_is_dynamic_seq(reg), params, out_rows);
}

static inline velri_status velri_region_effective_elemwise_count(const velri_resolved_region *reg,
                                                                 const velri_tensor_view *v,
                                                                 const velri_step_params *params,
                                                                 uint32_t *out_count) {
    if (!reg || !v || !out_count) {
        return VELRI_ERR_INVALID;
    }
    size_t n = 0U;
    velri_status st = velri_tensor_view_num_elements(v, &n);
    if (st != VELRI_OK) {
        return st;
    }
    if (params && params->has_seq_len && velri_region_is_dynamic_seq(reg) && v->rank >= 1U &&
        v->dims[0] > 0U) {
        if (params->seq_len_override == 0U || params->seq_len_override > v->dims[0]) {
            return VELRI_ERR_INVALID;
        }
        n = params->seq_len_override * (n / v->dims[0]);
    }
    if (n == 0U) {
        return VELRI_ERR_INVALID;
    }
    if (n > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    *out_count = (uint32_t)n;
    return VELRI_OK;
}

static inline uint32_t velri_region_sdpa_dv(const velri_resolved_region *reg) {
    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    return reg->raw.attr.sdpa.head_dim_v ? reg->raw.attr.sdpa.head_dim_v : dk;
}

static inline float velri_region_sdpa_scale(const velri_resolved_region *reg) {
    return (reg->raw.attr.sdpa.scale > 0.0f)
               ? reg->raw.attr.sdpa.scale
               : (1.0f / sqrtf((float)reg->raw.attr.sdpa.head_dim_k));
}

static inline size_t velri_region_sdpa_logical_max_ctx(const velri_resolved_region *reg) {
    if (reg->raw.attr.sdpa.ring_kv && reg->raw.attr.sdpa.max_ctx > 0U) {
        return (size_t)reg->raw.attr.sdpa.max_ctx;
    }
    return reg->outputs[1].dims[0];
}

static inline velri_status velri_region_resolve_sdpa_step(const velri_resolved_region *reg,
                                                          const velri_step_params *params,
                                                          velri_sdpa_step_args *out) {
    if (!reg || reg->kind != VELRI_REGION_SDPA || !out) {
        return VELRI_ERR_INVALID;
    }
    uint32_t active_t = 0U, kv_pos = 0U;
    size_t phys_cap = reg->outputs[1].dims[0];
    if (velri_step_is_paged_batch(params)) {
        velri_status st = velri_resolve_active_rows_for(reg->inputs[0].dims[0], true, params,
                                                        &active_t);
        if (st != VELRI_OK) {
            return st;
        }
        size_t max_phys = 0U;
        st = velri_step_paged_max_phys_kv_end(params, &max_phys);
        if (st != VELRI_OK) {
            return st;
        }
        if (max_phys > phys_cap) {
            return VELRI_ERR_INVALID;
        }
    } else {
        size_t max_ctx_sz = velri_region_sdpa_logical_max_ctx(reg);
        velri_status st = velri_resolve_kv_window_for(reg->inputs[0].dims[0], true, params,
                                                      max_ctx_sz, &active_t, &kv_pos, nullptr);
        if (st != VELRI_OK) {
            return st;
        }
    }
    out->active_t = active_t;
    out->kv_pos = kv_pos;
    out->d_k = reg->raw.attr.sdpa.head_dim_k;
    out->d_v = velri_region_sdpa_dv(reg);
    out->max_ctx = (uint32_t)phys_cap;
    out->scale = velri_region_sdpa_scale(reg);
    return VELRI_OK;
}

static inline bool velri_op_gather_has_indices(const velri_resolved_op *op) {
    return op && op->num_inputs >= 2U && op->input_present[1];
}

static inline uint32_t velri_op_linear_epilogue_flags(const velri_resolved_op *op) {
    return ((op->num_inputs > 2U && op->input_present[2]) ? VELRI_EP_FLAG_BIAS : 0U) |
           ((op->num_inputs > 3U && op->input_present[3]) ? VELRI_EP_FLAG_X_SCALE : 0U) |
           ((op->num_inputs > 4U && op->input_present[4]) ? VELRI_EP_FLAG_W_SCALE : 0U);
}

static inline uint32_t velri_op_fwht_suh_mode(const velri_resolved_op *op) {
    if (!(op->num_inputs > 1U && op->input_present[1])) {
        return VELRI_FWHT_SUH_NONE;
    }
    return (op->raw.attr.fwht.suh_dtype == VELRI_DTYPE_F32) ? VELRI_FWHT_SUH_F32
                                                            : VELRI_FWHT_SUH_F16;
}

static inline bool velri_submit_item_header_valid(const velri_submit_item *item) {
    if (!item) {
        return false;
    }
    if (item->op && !item->region) {
        return item->num_inputs == item->op->num_inputs &&
               item->num_outputs == item->op->num_outputs;
    }
    if (item->region && !item->op) {
        return item->num_inputs == item->region->num_inputs &&
               item->num_outputs == item->region->num_outputs;
    }
    return false;
}

static inline const velri_tensor_view *velri_submit_item_input_view(const velri_submit_item *item,
                                                                    uint32_t i) {
    return item->region ? &item->region->inputs[i] : &item->op->inputs[i];
}

static inline bool velri_submit_item_input_present(const velri_submit_item *item, uint32_t i) {
    return item->region ? item->region->input_present[i] : item->op->input_present[i];
}

static inline const velri_tensor_view *velri_submit_item_output_view(const velri_submit_item *item,
                                                                     uint32_t o) {
    return item->region ? &item->region->outputs[o] : &item->op->outputs[o];
}

/* Slot indices for projection `p` inside `MULTI_LINEAR`, `QKV_PROJ`, and `GATED_MLP` regions:
 * inputs[0]=x, inputs[1]=x_scale(opt), inputs[2+3*p]=w[p], inputs[3+3*p]=b[p], inputs[4+3*p]=ws[p]. */
static inline uint32_t velri_region_proj_w_idx(uint32_t p) { return 2U + 3U * p; }
static inline uint32_t velri_region_proj_b_idx(uint32_t p) { return 3U + 3U * p; }
static inline uint32_t velri_region_proj_ws_idx(uint32_t p) { return 4U + 3U * p; }

/* Bitmask helper and conformance-tier masks for `velri_device_caps.supported_regions_mask`
 * (each bit indicates that at least one instance of that kind lowers natively; `query_region`
 * decides per instance). */
static inline uint32_t velri_region_bit(velri_region_kind kind) {
    return 1U << (uint32_t)kind;
}

enum {
    VELRI_REGION_TIER1_MASK = (1U << VELRI_REGION_SDPA),
    VELRI_REGION_TIER2_MASK = (1U << VELRI_REGION_SDPA) | (1U << VELRI_REGION_ADD_RMSNORM) |
                              (1U << VELRI_REGION_NORM_QUANT) | (1U << VELRI_REGION_GATED_ACT)
};

/* Bitmask of region input indices carrying dense weight matrices (for weight packing / DMA). */
static inline uint32_t velri_region_weight_input_mask(const velri_resolved_region *reg) {
    if (!reg) {
        return 0U;
    }
    switch (reg->kind) {
    case VELRI_REGION_MULTI_LINEAR: {
        uint32_t m = 0U;
        for (uint32_t p = 0U; p < reg->raw.attr.multi_linear.num_projs && p < 3U; ++p) {
            m |= 1U << velri_region_proj_w_idx(p);
        }
        return m;
    }
    case VELRI_REGION_QKV_PROJ:
        return (1U << 2U) | (1U << 5U) | (1U << 8U);
    case VELRI_REGION_GATED_MLP:
        return (1U << 2U) | (1U << 5U);
    case VELRI_REGION_LINEAR_RESIDUAL:
        return (1U << 1U);
    case VELRI_REGION_STREAM_MIX:
        return (1U << 2U) | (1U << 3U) | (reg->raw.attr.stream_mix.has_inject ? (1U << 4U) : 0U);
    case VELRI_REGION_RECURRENT_GATE:
        return (1U << 1U) | (1U << 2U);
    default:
        return 0U;
    }
}

static inline bool velri_region_is_weight_input(const velri_resolved_region *reg,
                                                uint32_t input_idx) {
    return reg && input_idx < reg->num_inputs && reg->input_present[input_idx] &&
           ((velri_region_weight_input_mask(reg) & (1U << input_idx)) != 0U);
}

/* True iff axis-0 of MatOp input `i` scales dynamically with `seq_len_override`. */
static inline bool velri_op_input_is_seq_dynamic(const velri_resolved_op *op, uint32_t i) {
    if (!op || i >= op->num_inputs) {
        return false;
    }
    switch (op->kind) {
    case VELRI_OP_LINEAR:
        return i == 0U || i == 3U;
    case VELRI_OP_BATCHED_MATMUL:
    case VELRI_OP_RMSNORM:
    case VELRI_OP_LAYERNORM:
    case VELRI_OP_ROPE:
    case VELRI_OP_ACTIVATION:
    case VELRI_OP_SOFTMAX:
    case VELRI_OP_FWHT:
    case VELRI_OP_QUANTIZE_ROW:
    case VELRI_OP_SLICE_READ:
    case VELRI_OP_SLICE_WRITE:
    case VELRI_OP_CONV1D:
    case VELRI_OP_TOPK:
        return i == 0U;
    case VELRI_OP_MASK:
        return i == 0U || i == 1U;
    case VELRI_OP_DELTA_RULE:
        return i <= 4U;
    case VELRI_OP_INDEXED_LINEAR:
        return i == 0U || i == 2U || i == 3U;
    case VELRI_OP_AXIS_OP:
        return i == 0U || (i == 1U && op->input_present[1] &&
                           op->inputs[1].dims[0] == op->inputs[0].dims[0] &&
                           op->inputs[1].dims[0] > 1U);
    case VELRI_OP_VEC_AXPBY:
    case VELRI_OP_VEC_MUL:
        return i == 0U || i == 1U;
    case VELRI_OP_GATHER:
        return i == 1U;
    case VELRI_OP_CUSTOM:
        return !op->ext_op || ((op->ext_op->weight_storage_mask & (1U << i)) == 0U);
    default:
        return false;
    }
}

/* True iff axis-0 of region input `i` scales dynamically with `seq_len_override`. */
static inline bool velri_region_input_is_seq_dynamic(const velri_resolved_region *rr, uint32_t i) {
    if (!rr || i >= rr->num_inputs) {
        return false;
    }
    switch (rr->kind) {
    case VELRI_REGION_SDPA:
        return i <= 2U || i == 5U;
    case VELRI_REGION_ADD_RMSNORM:
    case VELRI_REGION_GATED_ACT:
    case VELRI_REGION_MULTI_LINEAR:
    case VELRI_REGION_ROPE_QK:
    case VELRI_REGION_QKV_PROJ:
    case VELRI_REGION_GATED_MLP:
        return i <= 1U;
    case VELRI_REGION_NORM_QUANT:
        return i == 0U;
    case VELRI_REGION_LINEAR_RESIDUAL:
        return i == 0U || i == 3U || i == 5U;
    case VELRI_REGION_STREAM_MIX:
    case VELRI_REGION_RECURRENT_GATE:
    case VELRI_REGION_CONV1D_ACT:
    case VELRI_REGION_SPARSE_INDEX_TOPK:
        return i == 0U;
    case VELRI_REGION_STREAM_COMBINE:
        return i <= 2U;
    case VELRI_REGION_GATED_RMSNORM:
        return i <= 1U;
    default:
        return false;
    }
}

#endif /* VELRI_LIB_BACKEND_UTIL_H */
