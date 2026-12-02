#include "backend.h"

#include <stdlib.h>

/*
 * CPU Backend Region Lowering and Batch Operator Fusion:
 *   - Semantic Region: VELRI_REGION_SDPA (F32 & F16 KV) -> tiled Flash SDPA & FlashDecoding Split-KV
 *   - Batch Fusion:
 *       - VecAxpby(1,1) + RMSNorm (+ optional QuantizeRow) -> fused_add_rmsnorm / add_rms_quant
 *       - RMSNorm + QuantizeRow -> rms_quant
 *       - LayerNorm + QuantizeRow -> layernorm_quant
 *       - Activation(SiLU|GeLU) [+ Activation(Identity, clamp)] + VecMul (+ optional QuantizeRow)
 *         -> gated_silu / gated_gelu / gated_silu_quant / gated_gelu_quant
 * All intermediate observable outputs remain exact; physical span overlap is checked before fusing.
 */

velri_status velri_cpu_query_region(const velri_backend_device *dev,
                                    const velri_resolved_region *region) {
    if (!dev || !region) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_region_validate(region);
    if (st != VELRI_OK) {
        return st;
    }
    if (region->kind != VELRI_REGION_SDPA ||
        (region->outputs[1].dtype != VELRI_DTYPE_F32 &&
         region->outputs[1].dtype != VELRI_DTYPE_F16)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    return VELRI_OK;
}

velri_status velri_cpu_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                  velri_prepared_op **out_prepared) {
    if (!dev || !op || !out_prepared) {
        return VELRI_ERR_INVALID;
    }
    *out_prepared = nullptr;
    velri_status st = velri_cpu_query_operation(dev, op);
    if (st != VELRI_OK) {
        return st;
    }
    if (op->kind == VELRI_OP_FWHT && op->raw.attr.fwht.block_size == 0U) {
        const uint32_t y_cols = (uint32_t)op->outputs[0].dims[1];
        const uint32_t p2 = y_cols & (~y_cols + 1U);
        const uint32_t q = (p2 > 0U) ? (y_cols / p2) : 0U;
        if (q > 1U) {
            struct velri_prepared_op *p = (struct velri_prepared_op *)calloc(1U, sizeof(*p));
            if (!p) {
                return VELRI_ERR_NOMEM;
            }
            float *tbl = (float *)velri_os_aligned_alloc(
                CPU_MIN_ALIGN_BYTES, (size_t)q * (size_t)q * sizeof(float));
            if (!tbl) {
                free(p);
                return VELRI_ERR_NOMEM;
            }
            velri_cpu_build_dct_table(q, tbl);
            p->kind = CPU_PREP_FWHT_DCT;
            p->u.fwht_dct.p2 = p2;
            p->u.fwht_dct.q = q;
            p->u.fwht_dct.dct_table = tbl;
            *out_prepared = p;
        }
        return VELRI_OK;
    }
    if (op->kind == VELRI_OP_CUSTOM) {
        size_t psize = 0U;
        const velri_ext_host_provider_v1 *prov = (const velri_ext_host_provider_v1 *)
            velri_ext_op_find_provider(op->ext_op, VELRI_EXT_ABI_HOST_V1, &psize);
        if (!prov || psize != sizeof(*prov) || !prov->exec) {
            return VELRI_ERR_UNSUPPORTED;
        }
        struct velri_prepared_op *p = (struct velri_prepared_op *)calloc(1U, sizeof(*p));
        if (!p) {
            return VELRI_ERR_NOMEM;
        }
        p->kind = CPU_PREP_CUSTOM;
        p->u.custom.prov = prov;
        *out_prepared = p;
        return VELRI_OK;
    }
    return VELRI_OK;
}

velri_status velri_cpu_prepare_region(velri_backend_device *dev,
                                      const velri_resolved_region *region,
                                      velri_prepared_op **out_prepared) {
    if (!dev || !region || !out_prepared) {
        return VELRI_ERR_INVALID;
    }
    *out_prepared = nullptr;
    velri_status st = velri_cpu_query_region(dev, region);
    if (st != VELRI_OK) {
        return st;
    }
    struct velri_prepared_op *p = (struct velri_prepared_op *)calloc(1U, sizeof(*p));
    if (!p) {
        return VELRI_ERR_NOMEM;
    }
    const uint32_t dk = region->raw.attr.sdpa.head_dim_k;
    const uint32_t dv = velri_region_sdpa_dv(region);
    p->kind = CPU_PREP_SDPA;
    p->u.sdpa.dk = dk;
    p->u.sdpa.dv = dv;
    p->u.sdpa.causal_flags = (region->raw.attr.sdpa.causal ? 1U : 0U) |
                             (region->raw.attr.sdpa.ring_kv ? 2U : 0U);
    p->u.sdpa.cache_cap = (uint32_t)region->outputs[1].dims[0];
    p->u.sdpa.partial_stride = (dv + 2U + 15U) & ~15U;
    p->u.sdpa.wide = cpu_attn_is_wide(dk, dv);
    p->u.sdpa.f16_kv = (region->outputs[1].dtype == VELRI_DTYPE_F16);
    *out_prepared = p;
    return VELRI_OK;
}

void velri_cpu_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared) {
    (void)dev;
    if (!prepared) {
        return;
    }
    if (prepared->kind == CPU_PREP_FWHT_DCT) {
        velri_os_aligned_free(prepared->u.fwht_dct.dct_table);
    }
    free(prepared);
}

static inline void cpu_touch_lifetime(uint32_t sid, uint32_t step, uint32_t *first_use,
                                      uint32_t *last_use) {
    if (step < first_use[sid]) first_use[sid] = step;
    if (step > last_use[sid]) last_use[sid] = step;
}

/* Single shared predicate for fusable gated activation chains (planner + submit-time matcher). */
static bool cpu_gated_chain_fusable(const velri_resolved_op *op0, const velri_resolved_op *op_clamp,
                                    const velri_resolved_op *op_mul,
                                    const velri_resolved_op *op_q) {
    if (!op0 || !op_mul) {
        return false;
    }
    if (op0->kind != VELRI_OP_ACTIVATION ||
        (op0->raw.attr.activation.kind != VELRI_ACT_SILU &&
         op0->raw.attr.activation.kind != VELRI_ACT_GELU_TANH) ||
        op0->inputs[0].dtype != VELRI_DTYPE_F32) {
        return false;
    }
    const float clamp = op0->raw.attr.activation.clamp_limit;
    if (op_clamp) {
        if (!(clamp > 0.0f) || op_clamp->kind != VELRI_OP_ACTIVATION ||
            op_clamp->raw.attr.activation.kind != VELRI_ACT_IDENTITY ||
            op_clamp->raw.attr.activation.clamp_limit != clamp ||
            op_clamp->inputs[0].dtype != VELRI_DTYPE_F32) {
            return false;
        }
    } else if (clamp != 0.0f) {
        return false;
    }
    if (op_mul->kind != VELRI_OP_VEC_MUL || op_mul->inputs[0].dtype != VELRI_DTYPE_F32) {
        return false;
    }
    if (op_q && (op_q->kind != VELRI_OP_QUANTIZE_ROW ||
                 op_q->inputs[0].dtype != VELRI_DTYPE_F32 ||
                 op_q->outputs[0].dtype != VELRI_DTYPE_I8)) {
        return false;
    }
    return true;
}

void velri_cpu_plan_extend_lifetimes(const velri_backend_device *dev,
                                     const velri_lifetime_step *steps, uint32_t num_steps,
                                     uint32_t step_base, uint32_t *first_use, uint32_t *last_use) {
    (void)dev;
    if (!steps || num_steps < 3U || !first_use || !last_use) {
        return;
    }
    /* Keep gated MLP's `up` (and optional clamped `up_eff`) disjoint from the following
     * QuantizeRow output so multi-row fused gated-act + quant has no cross-worker overlap. */
    for (uint32_t i = 0U; i + 2U < num_steps; ++i) {
        const velri_lifetime_step *a = &steps[i];
        const velri_lifetime_step *b = &steps[i + 1U];
        const velri_lifetime_step *q = &steps[i + 2U];
        if (!a->is_region && !b->is_region && !q->is_region &&
            cpu_gated_chain_fusable(a->op, nullptr, b->op, q->op) &&
            a->out_storage_idx[0] == b->in_storage_idx[0] &&
            b->out_storage_idx[0] == q->in_storage_idx[0] && b->op->input_present[1]) {
            cpu_touch_lifetime(b->in_storage_idx[1], step_base + i + 2U, first_use, last_use);
            continue;
        }
        if (i + 3U < num_steps) {
            const velri_lifetime_step *c = &steps[i + 1U];
            const velri_lifetime_step *m = &steps[i + 2U];
            const velri_lifetime_step *q4 = &steps[i + 3U];
            if (!a->is_region && !c->is_region && !m->is_region && !q4->is_region &&
                cpu_gated_chain_fusable(a->op, c->op, m->op, q4->op) &&
                a->out_storage_idx[0] == m->in_storage_idx[0] &&
                c->out_storage_idx[0] == m->in_storage_idx[1] &&
                m->out_storage_idx[0] == q4->in_storage_idx[0]) {
                cpu_touch_lifetime(c->in_storage_idx[0], step_base + i + 3U, first_use, last_use);
                cpu_touch_lifetime(c->out_storage_idx[0], step_base + i + 3U, first_use, last_use);
            }
        }
    }
}

void velri_cpu_fused_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_fused_ctx *c = (const cpu_fused_ctx *)vctx;
    uint32_t r0 = 0U, r1 = 0U;
    cpu_split_1d(c->rows, wid, nw, &r0, &r1);
    if (r0 >= r1) return;
    switch (c->kind) {
    case CPU_FUSED_ADD_RMS:
        c->vt->fused_add_rmsnorm_f32(c->res, c->r_stride, c->x, c->x_stride, c->w, c->has_weight,
                                     c->y, c->y_stride, r0, r1, c->cols, c->eps_or_clamp,
                                     c->unit_offset);
        break;
    case CPU_FUSED_RMS_QUANT:
        c->vt->rms_quant_f32(c->x, c->x_stride, c->w, c->has_weight, c->y, c->y_stride, c->x_i8,
                             c->xi8_stride, c->scale_out, r0, r1, c->cols, c->eps_or_clamp,
                             c->unit_offset);
        break;
    case CPU_FUSED_ADD_RMS_QUANT:
        c->vt->add_rms_quant_f32(c->res, c->r_stride, c->x, c->x_stride, c->w, c->has_weight, c->y,
                                 c->y_stride, c->x_i8, c->xi8_stride, c->scale_out, r0, r1, c->cols,
                                 c->eps_or_clamp, c->unit_offset);
        break;
    case CPU_FUSED_LAYERNORM_QUANT:
        c->vt->layernorm_quant_f32(c->x, c->x_stride, c->w, c->has_weight, c->b, c->has_bias, c->y,
                                   c->y_stride, c->x_i8, c->xi8_stride, c->scale_out, r0, r1,
                                   c->cols, c->eps_or_clamp);
        break;
    case CPU_FUSED_GATED_SILU:
        c->vt->gated_silu_f32(c->x, c->w, c->y, c->up_out, r0, r1, c->eps_or_clamp);
        break;
    case CPU_FUSED_GATED_GELU:
        c->vt->gated_gelu_f32(c->x, c->w, c->y, c->up_out, r0, r1, c->eps_or_clamp);
        break;
    case CPU_FUSED_GATED_SILU_QUANT:
        c->vt->gated_silu_quant_f32(c->x, c->w, c->y, c->up_out, c->x_i8, c->xi8_stride,
                                    c->scale_out, r0, r1, c->cols, c->eps_or_clamp);
        break;
    case CPU_FUSED_GATED_GELU_QUANT:
        c->vt->gated_gelu_quant_f32(c->x, c->w, c->y, c->up_out, c->x_i8, c->xi8_stride,
                                    c->scale_out, r0, r1, c->cols, c->eps_or_clamp);
        break;
    }
}

/* Validate a trailing F32->I8 QUANTIZE_ROW consuming `y` (`rows x dim`, stride `y_stride`). */
static bool match_trailing_quant(const velri_submit_item *q_item, const void *y_ptr,
                                 size_t y_stride, uint32_t expected_rows, uint32_t expected_dim,
                                 cpu_span *out_qi, cpu_span *out_qs, uint32_t *out_rows,
                                 uint32_t *out_cols) {
    if (!q_item->op || q_item->op->kind != VELRI_OP_QUANTIZE_ROW ||
        q_item->op->inputs[0].dtype != VELRI_DTYPE_F32 ||
        q_item->op->outputs[0].dtype != VELRI_DTYPE_I8) {
        return false;
    }
    const velri_resolved_op *oq = q_item->op;
    uint32_t q_rows = 0U;
    uint32_t q_cols = (uint32_t)oq->inputs[0].dims[1];
    if (q_cols == 0U || velri_binding_cptr(&q_item->inputs[0]) != y_ptr ||
        velri_op_active_rows(oq, q_item->params, &q_rows) != VELRI_OK || q_rows == 0U) {
        return false;
    }
    if (expected_dim > 0U) {
        if (q_rows != expected_rows || q_cols != expected_dim || oq->inputs[0].strides[0] != y_stride) {
            return false;
        }
    } else if (oq->inputs[0].strides[0] != (size_t)q_cols ||
               (uint64_t)expected_rows != (uint64_t)q_rows * (uint64_t)q_cols) {
        return false;
    }
    *out_qi = cpu_output_span(q_item, 0U);
    *out_qs = cpu_output_span(q_item, 1U);
    if (out_rows) *out_rows = q_rows;
    if (out_cols) *out_cols = q_cols;
    return true;
}

static uint32_t try_fuse_add_rms_chain(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                       uint32_t rem, cpu_fused_ctx *out) {
    if (!items[0].op || !items[1].op) return 0U;
    const velri_resolved_op *op0 = items[0].op;
    const velri_resolved_op *op1 = items[1].op;
    if (op0->kind != VELRI_OP_VEC_AXPBY || op1->kind != VELRI_OP_RMSNORM ||
        op1->inputs[0].rank != 2U ||
        op0->num_inputs <= 1U || !op0->input_present[1] ||
        op0->raw.attr.axpby.alpha != 1.0f || op0->raw.attr.axpby.beta != 1.0f ||
        op1->inputs[0].dtype != VELRI_DTYPE_F32 || op1->outputs[0].dtype != VELRI_DTYPE_F32) {
        return 0U;
    }
    const float *a = (const float *)velri_binding_cptr(&items[0].inputs[0]);
    const float *delta = (const float *)velri_binding_cptr(&items[0].inputs[1]);
    float *res = (float *)velri_binding_ptr(&items[0].outputs[0]);
    const float *nx = (const float *)velri_binding_cptr(&items[1].inputs[0]);
    const float *nw = (op1->num_inputs > 1U && op1->input_present[1])
                          ? (const float *)velri_binding_cptr(&items[1].inputs[1])
                          : nullptr;
    float *ny = (float *)velri_binding_ptr(&items[1].outputs[0]);
    uint32_t elem_count = 0U, rows = 0U;
    uint32_t dim = (uint32_t)op1->inputs[0].dims[1];
    if (a != res || nx != res || dim == 0U || (uint32_t)op1->inputs[0].strides[0] != dim ||
        velri_op_effective_elemwise_count(op0, &op0->inputs[0], items[0].params, &elem_count) !=
            VELRI_OK ||
        velri_op_active_rows(op1, items[1].params, &rows) != VELRI_OK || rows == 0U ||
        (uint64_t)elem_count != (uint64_t)rows * (uint64_t)dim) {
        return 0U;
    }

    cpu_span res_span = cpu_output_span(&items[0], 0U);
    cpu_span delta_span = cpu_input_span(&items[0], 1U);
    cpu_span ny_span = cpu_output_span(&items[1], 0U);
    bool alias_delta = ((const float *)ny == delta &&
                        (uint32_t)op1->outputs[0].strides[0] == dim &&
                        ny_span.bytes == delta_span.bytes);
    cpu_span reads[2];
    size_t nr = 0U;
    if (nw) reads[nr++] = cpu_input_span(&items[1], 1U);
    if (!alias_delta) reads[nr++] = delta_span;

    cpu_fused_ctx base = {
        .vt = vt,
        .kind = CPU_FUSED_ADD_RMS,
        .rows = rows,
        .cols = dim,
        .r_stride = dim,
        .x_stride = dim,
        .y_stride = (uint32_t)op1->outputs[0].strides[0],
        .has_weight = nw ? 1U : 0U,
        .unit_offset = op1->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
        .eps_or_clamp = op1->raw.attr.rmsnorm.eps,
        .res = res,
        .x = delta,
        .w = nw,
        .y = ny,
    };

    cpu_span qi_span = {0U, 0U}, qs_span = {0U, 0U};
    if (rem >= 3U && match_trailing_quant(&items[2], ny, op1->outputs[0].strides[0], rows, dim,
                                          &qi_span, &qs_span, nullptr, nullptr)) {
        cpu_span writes[4] = {res_span, ny_span, qi_span, qs_span};
        if (cpu_spans_independent(reads, nr, writes, 4U) &&
            (!alias_delta || (!cpu_spans_overlap(delta_span, res_span) &&
                              !cpu_spans_overlap(delta_span, qi_span) &&
                              !cpu_spans_overlap(delta_span, qs_span)))) {
            base.kind = CPU_FUSED_ADD_RMS_QUANT;
            base.xi8_stride = (uint32_t)items[2].op->outputs[0].strides[0];
            base.x_i8 = (int8_t *)velri_binding_ptr(&items[2].outputs[0]);
            base.scale_out = (float *)velri_binding_ptr(&items[2].outputs[1]);
            *out = base;
            return 3U;
        }
    }

    cpu_span writes2[2] = {res_span, ny_span};
    if (cpu_spans_independent(reads, nr, writes2, 2U) &&
        (!alias_delta || !cpu_spans_overlap(delta_span, res_span))) {
        *out = base;
        return 2U;
    }
    return 0U;
}

static uint32_t try_fuse_norm_quant(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                    cpu_fused_ctx *out) {
    if (!items[0].op || !items[1].op) return 0U;
    const velri_resolved_op *op0 = items[0].op;
    const bool is_rms = (op0->kind == VELRI_OP_RMSNORM);
    if ((!is_rms && op0->kind != VELRI_OP_LAYERNORM) || op0->inputs[0].rank != 2U ||
        op0->inputs[0].dtype != VELRI_DTYPE_F32 || op0->outputs[0].dtype != VELRI_DTYPE_F32) {
        return 0U;
    }
    const float *nx = (const float *)velri_binding_cptr(&items[0].inputs[0]);
    const float *nw = (op0->num_inputs > 1U && op0->input_present[1])
                          ? (const float *)velri_binding_cptr(&items[0].inputs[1])
                          : nullptr;
    const float *nb = (!is_rms && op0->num_inputs > 2U && op0->input_present[2])
                          ? (const float *)velri_binding_cptr(&items[0].inputs[2])
                          : nullptr;
    float *ny = (float *)velri_binding_ptr(&items[0].outputs[0]);
    uint32_t rows = 0U;
    uint32_t dim = (uint32_t)op0->inputs[0].dims[1];
    cpu_span qi_span = {0U, 0U}, qs_span = {0U, 0U};
    if (dim == 0U || velri_op_active_rows(op0, items[0].params, &rows) != VELRI_OK || rows == 0U ||
        !match_trailing_quant(&items[1], ny, op0->outputs[0].strides[0], rows, dim, &qi_span,
                              &qs_span, nullptr, nullptr)) {
        return 0U;
    }
    cpu_span nx_span = cpu_input_span(&items[0], 0U);
    cpu_span ny_span = cpu_output_span(&items[0], 0U);
    bool inplace = ((const float *)ny == nx &&
                    op0->inputs[0].strides[0] == op0->outputs[0].strides[0] &&
                    nx_span.bytes == ny_span.bytes);
    cpu_span reads[3];
    size_t nr = 0U;
    if (nw) reads[nr++] = cpu_input_span(&items[0], 1U);
    if (nb) reads[nr++] = cpu_input_span(&items[0], 2U);
    if (!inplace) reads[nr++] = nx_span;
    cpu_span writes[3] = {ny_span, qi_span, qs_span};
    if (!cpu_spans_independent(reads, nr, writes, 3U) ||
        (inplace && (cpu_spans_overlap(nx_span, qi_span) ||
                     cpu_spans_overlap(nx_span, qs_span)))) {
        return 0U;
    }
    *out = (cpu_fused_ctx){
        .vt = vt,
        .kind = is_rms ? CPU_FUSED_RMS_QUANT : CPU_FUSED_LAYERNORM_QUANT,
        .rows = rows,
        .cols = dim,
        .x_stride = (uint32_t)op0->inputs[0].strides[0],
        .y_stride = (uint32_t)op0->outputs[0].strides[0],
        .xi8_stride = (uint32_t)items[1].op->outputs[0].strides[0],
        .has_weight = nw ? 1U : 0U,
        .has_bias = nb ? 1U : 0U,
        .unit_offset = (is_rms && op0->raw.attr.rmsnorm.unit_offset) ? 1U : 0U,
        .eps_or_clamp = is_rms ? op0->raw.attr.rmsnorm.eps : op0->raw.attr.layernorm.eps,
        .x = nx,
        .w = nw,
        .b = nb,
        .y = ny,
        .x_i8 = (int8_t *)velri_binding_ptr(&items[1].outputs[0]),
        .scale_out = (float *)velri_binding_ptr(&items[1].outputs[1]),
    };
    return 2U;
}

/* Match [ACTIVATION(SiLU|GeLU), (optional ACTIVATION(IDENTITY, clamp)), VEC_MUL]
 * (+ optional QUANTIZE_ROW for both SiLU and GeLU-Tanh). */
static uint32_t try_fuse_gated_act_chain(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                         uint32_t rem, cpu_fused_ctx *out) {
    if (!items[0].op || !items[1].op) return 0U;
    const velri_resolved_op *op0 = items[0].op;
    const float clamp =
        (op0->kind == VELRI_OP_ACTIVATION) ? op0->raw.attr.activation.clamp_limit : 0.0f;
    const velri_resolved_op *op_clamp = nullptr;
    uint32_t mul_idx = 1U;
    if (clamp > 0.0f) {
        if (rem < 3U || !items[1].op || !items[2].op) return 0U;
        op_clamp = items[1].op;
        mul_idx = 2U;
    }
    const velri_resolved_op *op_mul = items[mul_idx].op;
    if (!cpu_gated_chain_fusable(op0, op_clamp, op_mul, nullptr)) {
        return 0U;
    }
    const bool is_silu = (op0->raw.attr.activation.kind == VELRI_ACT_SILU);
    const float *up = nullptr;
    float *up_out = nullptr;
    cpu_span up_span = {0U, 0U};
    cpu_span up_out_span = {0U, 0U};
    if (op_clamp) {
        up = (const float *)velri_binding_cptr(&items[1].inputs[0]);
        up_out = (float *)velri_binding_ptr(&items[1].outputs[0]);
        up_span = cpu_input_span(&items[1], 0U);
        up_out_span = cpu_output_span(&items[1], 0U);
    }
    const float *gate = (const float *)velri_binding_cptr(&items[0].inputs[0]);
    float *y = (float *)velri_binding_ptr(&items[0].outputs[0]);
    const float *mul_a = (const float *)velri_binding_cptr(&items[mul_idx].inputs[0]);
    const float *mul_b = (const float *)velri_binding_cptr(&items[mul_idx].inputs[1]);
    float *mul_y = (float *)velri_binding_ptr(&items[mul_idx].outputs[0]);
    if (mul_a != (const float *)y || mul_y != y) {
        return 0U;
    }
    if (clamp > 0.0f) {
        if (mul_b != (const float *)up_out) return 0U;
    } else {
        up = mul_b;
        up_span = cpu_input_span(&items[mul_idx], 1U);
    }

    uint32_t n0 = 0U, n_mul = 0U;
    if (velri_op_effective_elemwise_count(op0, &op0->inputs[0], items[0].params, &n0) != VELRI_OK ||
        velri_op_effective_elemwise_count(op_mul, &op_mul->inputs[0], items[mul_idx].params,
                                          &n_mul) != VELRI_OK ||
        n0 == 0U || n0 != n_mul) {
        return 0U;
    }
    if (clamp > 0.0f) {
        uint32_t nc = 0U;
        if (velri_op_effective_elemwise_count(items[1].op, &items[1].op->inputs[0], items[1].params,
                                              &nc) != VELRI_OK ||
            nc != n0) {
            return 0U;
        }
    }

    cpu_span gate_span = cpu_input_span(&items[0], 0U);
    cpu_span y_span = cpu_output_span(&items[0], 0U);
    bool inplace_gate = ((const float *)y == gate && y_span.bytes == gate_span.bytes);
    uint32_t base_consumed = mul_idx + 1U;

    cpu_span qi_span = {0U, 0U}, qs_span = {0U, 0U};
    uint32_t q_rows = 0U, q_cols = 0U;
    if (rem > base_consumed && match_trailing_quant(&items[base_consumed], y, 0U, n0, 0U, &qi_span,
                                                    &qs_span, &q_rows, &q_cols)) {
        cpu_span reads[2] = {up_span, gate_span};
        size_t nr = inplace_gate ? 1U : 2U;
        cpu_span writes[4] = {y_span, qi_span, qs_span, up_out_span};
        size_t nw = (clamp > 0.0f) ? 4U : 3U;
        if (cpu_spans_independent(reads, nr, writes, nw) &&
            (!inplace_gate ||
             (!cpu_spans_overlap(gate_span, qi_span) &&
              !cpu_spans_overlap(gate_span, qs_span) &&
              (clamp == 0.0f || !cpu_spans_overlap(gate_span, up_out_span))))) {
            *out = (cpu_fused_ctx){
                .vt = vt,
                .kind = is_silu ? CPU_FUSED_GATED_SILU_QUANT : CPU_FUSED_GATED_GELU_QUANT,
                .rows = q_rows,
                .cols = q_cols,
                .xi8_stride = (uint32_t)items[base_consumed].op->outputs[0].strides[0],
                .eps_or_clamp = clamp,
                .x = gate,
                .w = up,
                .y = y,
                .up_out = up_out,
                .x_i8 = (int8_t *)velri_binding_ptr(&items[base_consumed].outputs[0]),
                .scale_out = (float *)velri_binding_ptr(&items[base_consumed].outputs[1]),
            };
            return base_consumed + 1U;
        }
    }

    cpu_span reads2[2] = {up_span, gate_span};
    size_t nr2 = inplace_gate ? 1U : 2U;
    cpu_span writes2[2] = {y_span, up_out_span};
    size_t nw2 = (clamp > 0.0f) ? 2U : 1U;
    if (!cpu_spans_independent(reads2, nr2, writes2, nw2) ||
        (inplace_gate && clamp > 0.0f && cpu_spans_overlap(gate_span, up_out_span))) {
        return 0U;
    }
    *out = (cpu_fused_ctx){
        .vt = vt,
        .kind = is_silu ? CPU_FUSED_GATED_SILU : CPU_FUSED_GATED_GELU,
        .rows = n0,
        .cols = 0U,
        .eps_or_clamp = clamp,
        .x = gate,
        .w = up,
        .y = y,
        .up_out = up_out,
    };
    return base_consumed;
}

uint32_t velri_cpu_try_fuse_batch(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                  uint32_t rem, cpu_fused_ctx *out) {
    if (rem < 2U) return 0U;
    uint32_t n = try_fuse_add_rms_chain(vt, items, rem, out);
    if (n > 0U) return n;
    n = try_fuse_norm_quant(vt, items, out);
    if (n > 0U) return n;
    return try_fuse_gated_act_chain(vt, items, rem, out);
}
