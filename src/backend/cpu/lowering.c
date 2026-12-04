#include "backend.h"
#include "cpu_constants.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * CPU Backend Region Lowering and Multi-Projection Batch Fusion:
 *   - Semantic Regions:
 *       - VELRI_REGION_SDPA (F32 & F16 KV) -> tiled Flash SDPA & FlashDecoding Split-KV
 *       - VELRI_REGION_ADD_RMSNORM (+ optional quant) -> fused_add_rmsnorm / add_rms_quant
 *       - VELRI_REGION_NORM_QUANT (RMSNorm | LayerNorm) -> rms_quant / layernorm_quant
 *       - VELRI_REGION_GATED_ACT (SiLU | GeLU-Tanh, + optional clamp & quant) ->
 *         gated_silu / gated_gelu / gated_silu_quant / gated_gelu_quant
 *   - Batch Fusion:
 *       - Multi-projection W8A8 Linear (Q+K+V, Gate+Up) -> single parallel panel dispatch
 */

static void cpu_build_dct_table(uint32_t q, float *dct_tbl_buf) {
    const double pi_over_2q = 3.14159265358979323846 / (2.0 * (double)q);
    const double c0 = sqrt(1.0 / (double)q);
    const double c1 = sqrt(2.0 / (double)q);
    for (uint32_t m = 0U; m < q; ++m) {
        const double sc = (m == 0U) ? c0 : c1;
        for (uint32_t n = 0U; n < q; ++n) {
            dct_tbl_buf[(size_t)m * q + n] =
                (float)(sc * cos(pi_over_2q * (double)m * (double)(2U * n + 1U)));
        }
    }
}

velri_status velri_cpu_query_region(const velri_backend_device *dev,
                                    const velri_resolved_region *region) {
    if (!dev || !region) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_region_validate(region);
    if (st != VELRI_OK) {
        return st;
    }
    switch (region->kind) {
    case VELRI_REGION_SDPA:
        return (region->outputs[1].dtype == VELRI_DTYPE_F32 ||
                region->outputs[1].dtype == VELRI_DTYPE_F16)
                   ? VELRI_OK
                   : VELRI_ERR_UNSUPPORTED;
    case VELRI_REGION_ADD_RMSNORM:
    case VELRI_REGION_NORM_QUANT:
        return VELRI_OK;
    case VELRI_REGION_GATED_ACT: {
        velri_act_kind ak = region->raw.attr.gated_act.act_kind;
        return (ak == VELRI_ACT_SILU || ak == VELRI_ACT_GELU_TANH) ? VELRI_OK
                                                                   : VELRI_ERR_UNSUPPORTED;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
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
            cpu_build_dct_table(q, tbl);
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
    if (region->kind != VELRI_REGION_SDPA) {
        return VELRI_OK;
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

/* Match 2..3 consecutive W8A8 Linear ops sharing activation X (Q+K+V, Gate+Up). */
static uint32_t try_fuse_multi_w8a8(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t rem, cpu_multi_w8a8_ctx *out) {
    if (rem < 2U || !dev->pool || dev->workers <= 1U || !dev->w8a8 || !items[0].op ||
        items[0].region || items[0].op->kind != VELRI_OP_LINEAR ||
        velri_linear_classify(&items[0].op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) {
        return 0U;
    }
    const velri_resolved_op *op0 = items[0].op;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op0, items[0].params, &rows) != VELRI_OK || rows == 0U) {
        return 0U;
    }
    const void *x_ptr = velri_binding_cptr(&items[0].inputs[0]);
    const float *xsc_ptr = (op0->num_inputs > 3U && op0->input_present[3])
                               ? (const float *)velri_binding_cptr(&items[0].inputs[3])
                               : nullptr;
    const uint32_t k = (uint32_t)op0->inputs[0].dims[1];
    const uint32_t xs = (uint32_t)op0->inputs[0].strides[0];
    const uint32_t nr = (uint32_t)dev->w8a8->nr;
    if (k == 0U || nr == 0U) {
        return 0U;
    }

    cpu_span y_spans[3];
    cpu_span read_spans[14];
    size_t n_reads = 0U;
    read_spans[n_reads++] = cpu_input_span(&items[0], 0U);
    if (xsc_ptr) {
        read_spans[n_reads++] = cpu_input_span(&items[0], 3U);
    }

    cpu_multi_w8a8_ctx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.dev = dev;
    mctx.w8a8 = dev->w8a8;
    mctx.x = (const int8_t *)x_ptr;
    mctx.xsc = xsc_ptr;
    mctx.rows = rows;
    mctx.k = k;
    mctx.xs = xs;
    mctx.packed = items[0].uses_packed_weight;

    const uint32_t max_n = (rem < 3U) ? rem : 3U;
    for (uint32_t j = 0U; j < max_n; ++j) {
        const velri_submit_item *it = &items[j];
        if (!it->op || it->region || it->op->kind != VELRI_OP_LINEAR ||
            velri_linear_classify(&it->op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32 ||
            it->uses_packed_weight != mctx.packed) {
            break;
        }
        uint32_t r_j = 0U;
        if (velri_op_active_rows(it->op, it->params, &r_j) != VELRI_OK || r_j != rows ||
            (uint32_t)it->op->inputs[0].dims[1] != k ||
            (uint32_t)it->op->inputs[0].strides[0] != xs ||
            velri_binding_cptr(&it->inputs[0]) != x_ptr) {
            break;
        }
        const float *xsc_j = (it->op->num_inputs > 3U && it->op->input_present[3])
                                 ? (const float *)velri_binding_cptr(&it->inputs[3])
                                 : nullptr;
        if (xsc_j != xsc_ptr) {
            break;
        }
        velri_weight_packing pack_j = {0};
        if (mctx.packed && (!velri_cpu_describe_weight_pack(dev, it->op, 1U, &pack_j) ||
                            !velri_binding_range_valid(&it->inputs[1], pack_j.bytes))) {
            break;
        }
        if (cpu_linear_output_overlaps_input(it, pack_j.bytes)) {
            break;
        }
        cpu_span yj = cpu_output_span(it, 0U);
        if (!yj.bytes) {
            break;
        }
        bool conflict = false;
        for (uint32_t p = 0U; p < mctx.n_ops; ++p) {
            if (cpu_spans_overlap(yj, y_spans[p])) {
                conflict = true;
                break;
            }
        }
        if (conflict) {
            break;
        }
        cpu_span wj =
            mctx.packed
                ? (cpu_span){(uintptr_t)velri_binding_cptr(&it->inputs[1]), pack_j.bytes}
                : cpu_input_span(it, 1U);
        cpu_span new_reads[3];
        size_t nnr = 0U;
        new_reads[nnr++] = wj;
        if (it->op->num_inputs > 2U && it->op->input_present[2]) {
            new_reads[nnr++] = cpu_input_span(it, 2U);
        }
        if (it->op->num_inputs > 4U && it->op->input_present[4]) {
            new_reads[nnr++] = cpu_input_span(it, 4U);
        }
        for (size_t r = 0U; r < n_reads && !conflict; ++r) {
            if (cpu_spans_overlap(yj, read_spans[r])) {
                conflict = true;
            }
        }
        for (size_t r = 0U; r < nnr && !conflict; ++r) {
            for (uint32_t p = 0U; p < mctx.n_ops; ++p) {
                if (cpu_spans_overlap(y_spans[p], new_reads[r])) {
                    conflict = true;
                    break;
                }
            }
        }
        if (conflict) {
            break;
        }
        y_spans[mctx.n_ops] = yj;
        for (size_t r = 0U; r < nnr; ++r) {
            read_spans[n_reads++] = new_reads[r];
        }
        const uint32_t mj = (uint32_t)it->op->inputs[1].dims[0];
        const uint32_t np = (mj + nr - 1U) / nr;
        mctx.ops[mctx.n_ops].w = (const int8_t *)velri_binding_cptr(&it->inputs[1]);
        mctx.ops[mctx.n_ops].bias = (it->op->num_inputs > 2U && it->op->input_present[2])
                                        ? (const float *)velri_binding_cptr(&it->inputs[2])
                                        : nullptr;
        mctx.ops[mctx.n_ops].wsc = (it->op->num_inputs > 4U && it->op->input_present[4])
                                       ? (const float *)velri_binding_cptr(&it->inputs[4])
                                       : nullptr;
        mctx.ops[mctx.n_ops].y = (float *)velri_binding_ptr(&it->outputs[0]);
        mctx.ops[mctx.n_ops].m = mj;
        mctx.ops[mctx.n_ops].ws = (uint32_t)it->op->inputs[1].strides[0];
        mctx.ops[mctx.n_ops].ys = (uint32_t)it->op->outputs[0].strides[0];
        mctx.ops[mctx.n_ops].panel_start = mctx.total_panels;
        mctx.ops[mctx.n_ops].n_panels = np;
        mctx.total_panels += np;
        mctx.n_ops++;
    }

    if (mctx.n_ops < 2U || mctx.total_panels == 0U ||
        (rows >= VELRI_CPU_GEMV_ROW_THRESHOLD && (size_t)mctx.total_panels < dev->workers)) {
        return 0U;
    }
    *out = mctx;
    return mctx.n_ops;
}

uint32_t velri_cpu_try_fuse_batch(velri_backend_device *dev, const velri_submit_item *items,
                                  uint32_t rem, cpu_multi_w8a8_ctx *out) {
    if (rem < 2U) return 0U;
    return try_fuse_multi_w8a8(dev, items, rem, out);
}
