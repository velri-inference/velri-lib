#include "backend.h"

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

velri_status velri_cpu_prepare_region(velri_backend_device *dev,
                                      const velri_resolved_region *region,
                                      velri_prepared_op **out_prepared) {
    if (!dev || !region || !out_prepared) {
        return VELRI_ERR_INVALID;
    }
    *out_prepared = nullptr;
    return velri_cpu_query_region(dev, region);
}

void velri_cpu_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared) {
    (void)dev;
    (void)prepared;
}

static inline void cpu_touch_lifetime(uint32_t sid, uint32_t step, uint32_t *first_use,
                                      uint32_t *last_use) {
    if (step < first_use[sid]) first_use[sid] = step;
    if (step > last_use[sid]) last_use[sid] = step;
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
            a->op->kind == VELRI_OP_ACTIVATION && b->op->kind == VELRI_OP_VEC_MUL &&
            q->op->kind == VELRI_OP_QUANTIZE_ROW &&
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
                a->op->kind == VELRI_OP_ACTIVATION && c->op->kind == VELRI_OP_ACTIVATION &&
                c->op->raw.attr.activation.kind == VELRI_ACT_IDENTITY &&
                m->op->kind == VELRI_OP_VEC_MUL && q4->op->kind == VELRI_OP_QUANTIZE_ROW &&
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

    if (rem >= 3U && items[2].op && items[2].op->kind == VELRI_OP_QUANTIZE_ROW &&
        items[2].op->inputs[0].dtype == VELRI_DTYPE_F32 &&
        items[2].op->outputs[0].dtype == VELRI_DTYPE_I8) {
        const velri_resolved_op *op2 = items[2].op;
        uint32_t q_rows = 0U;
        if (velri_op_active_rows(op2, items[2].params, &q_rows) == VELRI_OK &&
            q_rows == rows && (uint32_t)op2->inputs[0].dims[1] == dim &&
            velri_binding_cptr(&items[2].inputs[0]) == (const void *)ny &&
            op2->inputs[0].strides[0] == op1->outputs[0].strides[0]) {
            cpu_span qi_span = cpu_output_span(&items[2], 0U);
            cpu_span qs_span = cpu_output_span(&items[2], 1U);
            cpu_span writes[4] = {res_span, ny_span, qi_span, qs_span};
            if (cpu_spans_independent(reads, nr, writes, 4U) &&
                (!alias_delta || (!cpu_spans_overlap(delta_span, res_span) &&
                                  !cpu_spans_overlap(delta_span, qi_span) &&
                                  !cpu_spans_overlap(delta_span, qs_span)))) {
                *out = (cpu_fused_ctx){
                    .vt = vt,
                    .kind = CPU_FUSED_ADD_RMS_QUANT,
                    .rows = rows,
                    .cols = dim,
                    .r_stride = dim,
                    .x_stride = dim,
                    .y_stride = (uint32_t)op1->outputs[0].strides[0],
                    .xi8_stride = (uint32_t)op2->outputs[0].strides[0],
                    .has_weight = nw ? 1U : 0U,
                    .unit_offset = op1->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
                    .eps_or_clamp = op1->raw.attr.rmsnorm.eps,
                    .res = res,
                    .x = delta,
                    .w = nw,
                    .y = ny,
                    .x_i8 = (int8_t *)velri_binding_ptr(&items[2].outputs[0]),
                    .scale_out = (float *)velri_binding_ptr(&items[2].outputs[1]),
                };
                return 3U;
            }
        }
    }

    cpu_span writes2[2] = {res_span, ny_span};
    if (cpu_spans_independent(reads, nr, writes2, 2U) &&
        (!alias_delta || !cpu_spans_overlap(delta_span, res_span))) {
        *out = (cpu_fused_ctx){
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
        return 2U;
    }
    return 0U;
}

static uint32_t try_fuse_rms_quant(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                   cpu_fused_ctx *out) {
    if (!items[0].op || !items[1].op) return 0U;
    const velri_resolved_op *op0 = items[0].op;
    const velri_resolved_op *op1 = items[1].op;
    if (op0->kind != VELRI_OP_RMSNORM || op1->kind != VELRI_OP_QUANTIZE_ROW ||
        op0->inputs[0].rank != 2U ||
        op0->inputs[0].dtype != VELRI_DTYPE_F32 || op0->outputs[0].dtype != VELRI_DTYPE_F32 ||
        op1->inputs[0].dtype != VELRI_DTYPE_F32 || op1->outputs[0].dtype != VELRI_DTYPE_I8) {
        return 0U;
    }
    const float *nx = (const float *)velri_binding_cptr(&items[0].inputs[0]);
    const float *nw = (op0->num_inputs > 1U && op0->input_present[1])
                          ? (const float *)velri_binding_cptr(&items[0].inputs[1])
                          : nullptr;
    float *ny = (float *)velri_binding_ptr(&items[0].outputs[0]);
    uint32_t rows = 0U, q_rows = 0U;
    uint32_t dim = (uint32_t)op0->inputs[0].dims[1];
    if (dim == 0U || (uint32_t)op1->inputs[0].dims[1] != dim ||
        velri_binding_cptr(&items[1].inputs[0]) != (const void *)ny ||
        op1->inputs[0].strides[0] != op0->outputs[0].strides[0] ||
        velri_op_active_rows(op0, items[0].params, &rows) != VELRI_OK ||
        velri_op_active_rows(op1, items[1].params, &q_rows) != VELRI_OK ||
        rows == 0U || q_rows != rows) {
        return 0U;
    }
    cpu_span nx_span = cpu_input_span(&items[0], 0U);
    cpu_span ny_span = cpu_output_span(&items[0], 0U);
    cpu_span qi_span = cpu_output_span(&items[1], 0U);
    cpu_span qs_span = cpu_output_span(&items[1], 1U);
    bool inplace = ((const float *)ny == nx &&
                    op0->inputs[0].strides[0] == op0->outputs[0].strides[0] &&
                    nx_span.bytes == ny_span.bytes);
    cpu_span reads[2];
    size_t nr = 0U;
    if (nw) reads[nr++] = cpu_input_span(&items[0], 1U);
    if (!inplace) reads[nr++] = nx_span;
    cpu_span writes[3] = {ny_span, qi_span, qs_span};
    if (!cpu_spans_independent(reads, nr, writes, 3U) ||
        (inplace && (cpu_spans_overlap(nx_span, qi_span) ||
                     cpu_spans_overlap(nx_span, qs_span)))) {
        return 0U;
    }
    *out = (cpu_fused_ctx){
        .vt = vt,
        .kind = CPU_FUSED_RMS_QUANT,
        .rows = rows,
        .cols = dim,
        .x_stride = (uint32_t)op0->inputs[0].strides[0],
        .y_stride = (uint32_t)op0->outputs[0].strides[0],
        .xi8_stride = (uint32_t)op1->outputs[0].strides[0],
        .has_weight = nw ? 1U : 0U,
        .unit_offset = op0->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
        .eps_or_clamp = op0->raw.attr.rmsnorm.eps,
        .x = nx,
        .w = nw,
        .y = ny,
        .x_i8 = (int8_t *)velri_binding_ptr(&items[1].outputs[0]),
        .scale_out = (float *)velri_binding_ptr(&items[1].outputs[1]),
    };
    return 2U;
}

static uint32_t try_fuse_layernorm_quant(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                         cpu_fused_ctx *out) {
    if (!items[0].op || !items[1].op) return 0U;
    const velri_resolved_op *op0 = items[0].op;
    const velri_resolved_op *op1 = items[1].op;
    if (op0->kind != VELRI_OP_LAYERNORM || op1->kind != VELRI_OP_QUANTIZE_ROW ||
        op0->inputs[0].rank != 2U ||
        op0->inputs[0].dtype != VELRI_DTYPE_F32 || op0->outputs[0].dtype != VELRI_DTYPE_F32 ||
        op1->inputs[0].dtype != VELRI_DTYPE_F32 || op1->outputs[0].dtype != VELRI_DTYPE_I8) {
        return 0U;
    }
    const float *nx = (const float *)velri_binding_cptr(&items[0].inputs[0]);
    const float *nw = (op0->num_inputs > 1U && op0->input_present[1])
                          ? (const float *)velri_binding_cptr(&items[0].inputs[1])
                          : nullptr;
    const float *nb = (op0->num_inputs > 2U && op0->input_present[2])
                          ? (const float *)velri_binding_cptr(&items[0].inputs[2])
                          : nullptr;
    float *ny = (float *)velri_binding_ptr(&items[0].outputs[0]);
    uint32_t rows = 0U, q_rows = 0U;
    uint32_t dim = (uint32_t)op0->inputs[0].dims[1];
    if (dim == 0U || (uint32_t)op1->inputs[0].dims[1] != dim ||
        velri_binding_cptr(&items[1].inputs[0]) != (const void *)ny ||
        op1->inputs[0].strides[0] != op0->outputs[0].strides[0] ||
        velri_op_active_rows(op0, items[0].params, &rows) != VELRI_OK ||
        velri_op_active_rows(op1, items[1].params, &q_rows) != VELRI_OK ||
        rows == 0U || q_rows != rows) {
        return 0U;
    }
    cpu_span nx_span = cpu_input_span(&items[0], 0U);
    cpu_span ny_span = cpu_output_span(&items[0], 0U);
    cpu_span qi_span = cpu_output_span(&items[1], 0U);
    cpu_span qs_span = cpu_output_span(&items[1], 1U);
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
        .kind = CPU_FUSED_LAYERNORM_QUANT,
        .rows = rows,
        .cols = dim,
        .x_stride = (uint32_t)op0->inputs[0].strides[0],
        .y_stride = (uint32_t)op0->outputs[0].strides[0],
        .xi8_stride = (uint32_t)op1->outputs[0].strides[0],
        .has_weight = nw ? 1U : 0U,
        .has_bias = nb ? 1U : 0U,
        .eps_or_clamp = op0->raw.attr.layernorm.eps,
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
    if (op0->kind != VELRI_OP_ACTIVATION ||
        (op0->raw.attr.activation.kind != VELRI_ACT_SILU &&
         op0->raw.attr.activation.kind != VELRI_ACT_GELU_TANH) ||
        op0->inputs[0].dtype != VELRI_DTYPE_F32) {
        return 0U;
    }
    const float clamp = op0->raw.attr.activation.clamp_limit;
    const bool is_silu = (op0->raw.attr.activation.kind == VELRI_ACT_SILU);
    uint32_t mul_idx = 1U;
    const float *up = nullptr;
    float *up_out = nullptr;
    cpu_span up_span = {0U, 0U};
    cpu_span up_out_span = {0U, 0U};
    if (clamp > 0.0f) {
        if (rem < 3U || !items[1].op || !items[2].op) return 0U;
        const velri_resolved_op *opc = items[1].op;
        if (opc->kind != VELRI_OP_ACTIVATION ||
            opc->raw.attr.activation.kind != VELRI_ACT_IDENTITY ||
            opc->raw.attr.activation.clamp_limit != clamp ||
            opc->inputs[0].dtype != VELRI_DTYPE_F32) {
            return 0U;
        }
        up = (const float *)velri_binding_cptr(&items[1].inputs[0]);
        up_out = (float *)velri_binding_ptr(&items[1].outputs[0]);
        up_span = cpu_input_span(&items[1], 0U);
        up_out_span = cpu_output_span(&items[1], 0U);
        mul_idx = 2U;
    } else if (clamp != 0.0f) {
        return 0U;
    }

    const velri_resolved_op *op_mul = items[mul_idx].op;
    if (op_mul->kind != VELRI_OP_VEC_MUL || op_mul->inputs[0].dtype != VELRI_DTYPE_F32) {
        return 0U;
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

    if (rem > base_consumed && items[base_consumed].op &&
        items[base_consumed].op->kind == VELRI_OP_QUANTIZE_ROW &&
        items[base_consumed].op->inputs[0].dtype == VELRI_DTYPE_F32 &&
        items[base_consumed].op->outputs[0].dtype == VELRI_DTYPE_I8) {
        const velri_resolved_op *op_q = items[base_consumed].op;
        uint32_t rows = 0U;
        uint32_t cols = (uint32_t)op_q->inputs[0].dims[1];
        if (cols > 0U && (uint32_t)op_q->inputs[0].strides[0] == cols &&
            velri_binding_cptr(&items[base_consumed].inputs[0]) == (const void *)y &&
            velri_op_active_rows(op_q, items[base_consumed].params, &rows) == VELRI_OK &&
            rows > 0U && (uint64_t)n0 == (uint64_t)rows * (uint64_t)cols) {
            cpu_span qi_span = cpu_output_span(&items[base_consumed], 0U);
            cpu_span qs_span = cpu_output_span(&items[base_consumed], 1U);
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
                    .rows = rows,
                    .cols = cols,
                    .xi8_stride = (uint32_t)op_q->outputs[0].strides[0],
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
    n = try_fuse_rms_quant(vt, items, out);
    if (n > 0U) return n;
    n = try_fuse_layernorm_quant(vt, items, out);
    if (n > 0U) return n;
    return try_fuse_gated_act_chain(vt, items, rem, out);
}
