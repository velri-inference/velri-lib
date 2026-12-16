#include "backend.h"
#include "cpu_constants.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * CPU Backend Semantic Region Lowering:
 *   - VELRI_REGION_SDPA (F32 & F16 KV) -> tiled Flash SDPA & FlashDecoding Split-KV
 *   - VELRI_REGION_ADD_RMSNORM (+ optional quant) -> fused_add_rmsnorm / add_rms_quant
 *   - VELRI_REGION_NORM_QUANT (RMSNorm | LayerNorm) -> rms_quant / layernorm_quant
 *   - VELRI_REGION_GATED_ACT (SiLU | GeLU-Tanh, + optional clamp & quant) ->
 *     gated_silu / gated_gelu / gated_silu_quant / gated_gelu_quant
 *   - VELRI_REGION_MULTI_LINEAR (all dense linear modes) -> single parallel panel dispatch (Q+K+V, Gate+Up)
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
    case VELRI_REGION_SPARSE_INDEX_TOPK:
        return (region->raw.attr.sparse_index_topk.k <= 512U &&
                (region->inputs[1].dtype == VELRI_DTYPE_F32 ||
                 region->inputs[1].dtype == VELRI_DTYPE_F16))
                   ? VELRI_OK
                   : VELRI_ERR_UNSUPPORTED;
    case VELRI_REGION_GATED_ACT: {
        velri_act_kind ak = region->raw.attr.gated_act.act_kind;
        return (ak == VELRI_ACT_SILU || ak == VELRI_ACT_GELU_TANH) ? VELRI_OK
                                                                   : VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_MULTI_LINEAR: {
        velri_linear_mode lm = velri_linear_classify(&region->raw.attr.multi_linear.desc);
        if (lm == VELRI_LIN_W8A8_F32) {
            return dev->w8a8 != nullptr ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
        }
        return (lm != VELRI_LIN_UNSUPPORTED) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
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
