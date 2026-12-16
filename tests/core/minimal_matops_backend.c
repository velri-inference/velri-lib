#include "minimal_matops_backend.h"
#include "reference.h"
#include "velri_lib/backend_util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct minimal_matops_dev {
    uint32_t local_index;
};

static size_t active_rows_for(const velri_resolved_op *op, const velri_step_params *p) {
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, p, &rows) != VELRI_OK) {
        return velri_op_static_rows(op);
    }
    return (size_t)rows;
}

static size_t kv_pos_for(const velri_step_params *p) {
    uint32_t kv = 0U;
    if (velri_op_resolve_kv_pos(p, &kv) != VELRI_OK) {
        return 0U;
    }
    return (size_t)kv;
}

static size_t elemwise_count_for(const velri_resolved_op *op, const velri_step_params *p) {
    uint32_t n = 0U;
    if (velri_op_effective_elemwise_count(op, &op->inputs[0], p, &n) != VELRI_OK) {
        size_t fb = 0U;
        (void)velri_tensor_view_num_elements(&op->inputs[0], &fb);
        return fb;
    }
    return (size_t)n;
}

static float clamp_sym(float v, float lim) {
    if (!(lim > 0.0f)) return v;
    if (v > lim) return lim;
    if (v < -lim) return -lim;
    return v;
}

static float apply_act(velri_act_kind kind, float v) {
    switch (kind) {
    case VELRI_ACT_SILU:
        return (float)((double)v / (1.0 + exp(-(double)v)));
    case VELRI_ACT_GELU_TANH: {
        double x = (double)v;
        double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return (float)(0.5 * x * (1.0 + tanh(inner)));
    }
    case VELRI_ACT_GELU_EXACT: {
        double x = (double)v;
        return (float)(0.5 * x * (1.0 + erf(x * 0.7071067811865475)));
    }
    case VELRI_ACT_RELU:
        return v > 0.0f ? v : 0.0f;
    case VELRI_ACT_RELU2:
        return v > 0.0f ? (v * v) : 0.0f;
    case VELRI_ACT_SIGMOID:
        return (float)(1.0 / (1.0 + exp(-(double)v)));
    case VELRI_ACT_SOFTPLUS:
        return (v > 20.0f) ? v : (float)log1p(exp((double)v));
    case VELRI_ACT_SIGNED_SQRT: {
        if (isnan(v)) return v;
        double s = (v > 0.0f) ? 1.0 : ((v < 0.0f) ? -1.0 : 0.0);
        double a = fabs((double)v);
        if (a < 1.0e-6) a = 1.0e-6;
        return (float)(s * sqrt(a));
    }
    case VELRI_ACT_EXP:
        return (float)exp((double)v);
    case VELRI_ACT_IDENTITY:
    default:
        return v;
    }
}

static float load_cache_f32(velri_dtype dt, const void *base, size_t idx) {
    if (dt == VELRI_DTYPE_F16) {
        return velri_f16_to_f32_scalar(((const velri_fp16 *)base)[idx]);
    }
    return ((const float *)base)[idx];
}

static void store_cache_f32(velri_dtype dt, void *base, size_t idx, float v) {
    if (dt == VELRI_DTYPE_F16) {
        ((velri_fp16 *)base)[idx] = velri_f32_to_f16_scalar(v);
    } else {
        ((float *)base)[idx] = v;
    }
}

static velri_status mm_enum(uint32_t *out_count) {
    if (!out_count) return VELRI_ERR_INVALID;
    *out_count = 1U;
    return VELRI_OK;
}

static velri_status mm_open(uint32_t local_index, const velri_backend_option *opts,
                            uint32_t num_opts, velri_backend_device **out_dev) {
    (void)opts;
    (void)num_opts;
    if (!out_dev || local_index != 0U) return VELRI_ERR_NOT_FOUND;
    struct minimal_matops_dev *d = (struct minimal_matops_dev *)calloc(1U, sizeof(*d));
    if (!d) return VELRI_ERR_NOMEM;
    d->local_index = local_index;
    *out_dev = (velri_backend_device *)d;
    return VELRI_OK;
}

static velri_status mm_caps(const velri_backend_device *dev, velri_device_caps *caps) {
    if (!dev || !caps) return VELRI_ERR_INVALID;
    memset(caps, 0, sizeof(*caps));
    snprintf(caps->backend_name, sizeof(caps->backend_name), "%s", "minimal_matops");
    snprintf(caps->device_name, sizeof(caps->device_name), "%s", "Minimal Pure-MatOps Reference");
    snprintf(caps->variant_info, sizeof(caps->variant_info), "%s", "matops20-scalar");
    caps->local_index = 0U;
    caps->is_host_memory = true;
    caps->is_uma = true;
    caps->min_align_bytes = 64U;
    caps->worker_count = 1U;
    return VELRI_OK;
}

static void mm_close(velri_backend_device *dev) { free(dev); }

static velri_status mm_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena_kind, void **out_handle) {
    (void)dev;
    (void)arena_kind;
    if (!out_handle) return VELRI_ERR_INVALID;
    size_t eff = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + eff - 1U) & ~(eff - 1U)) : eff;
    void *p = velri_os_aligned_alloc(eff, sz);
    if (!p) return VELRI_ERR_NOMEM;
    memset(p, 0, sz);
    *out_handle = p;
    return VELRI_OK;
}

static void mm_free(velri_backend_device *dev, void *h) {
    (void)dev;
    velri_os_aligned_free(h);
}

static velri_status mm_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                   const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    if (bytes) memcpy(dst_ram, velri_binding_cptr(src), bytes);
    return VELRI_OK;
}

static velri_status mm_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                     const void *src_ram, size_t bytes) {
    (void)dev;
    if (bytes) memcpy(velri_binding_ptr(dst), src_ram, bytes);
    return VELRI_OK;
}

static velri_status mm_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes) {
    (void)dev;
    if (bytes) memset(mem_handle, 0, bytes);
    return VELRI_OK;
}

static velri_status mm_query_op(const velri_backend_device *dev, const velri_resolved_op *op) {
    (void)dev;
    if (!op) return VELRI_ERR_INVALID;
    if (op->kind > VELRI_OP_AXIS_OP) return VELRI_ERR_UNSUPPORTED;
    return velri_op_validate(op);
}

static velri_status mm_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_comp) {
    (void)dev;
    if (out_comp) *out_comp = nullptr;
    if (!item || !item->op || item->region) return VELRI_ERR_INVALID;

    const velri_resolved_op *op = item->op;
    const velri_step_params *p = item->params;

    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        size_t rows = active_rows_for(op, p);
        size_t m = op->inputs[1].dims[0];
        size_t k = op->inputs[0].dims[1];
        const void *bias = (op->num_inputs > 2U && op->input_present[2]) ? velri_binding_cptr(&item->inputs[2]) : nullptr;
        const float *xsc = (op->num_inputs > 3U && op->input_present[3]) ? (const float *)velri_binding_cptr(&item->inputs[3]) : nullptr;
        const float *wsc = (op->num_inputs > 4U && op->input_present[4]) ? (const float *)velri_binding_cptr(&item->inputs[4]) : nullptr;
        ref_linear_run(&op->raw.attr.linear.desc, rows, m, k,
                       velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0], xsc,
                       velri_binding_cptr(&item->inputs[1]), op->inputs[1].strides[0], wsc,
                       bias, velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        return VELRI_OK;
    }

    case VELRI_OP_BATCHED_MATMUL: {
        uint32_t nh = op->raw.attr.batched_matmul.n_heads;
        uint32_t ng = op->raw.attr.batched_matmul.n_groups;
        uint32_t in_d = op->raw.attr.batched_matmul.in_dim;
        uint32_t out_d = op->raw.attr.batched_matmul.out_dim;
        float sc = (op->raw.attr.batched_matmul.scale != 0.0f) ? op->raw.attr.batched_matmul.scale : 1.0f;
        uint32_t q_per_g = nh / ng;
        size_t rows = active_rows_for(op, p);

        if (op->raw.attr.batched_matmul.layout == VELRI_BMM_PACKED_2D) {
            const float *bias = (op->num_inputs > 2U && op->input_present[2])
                                    ? (const float *)velri_binding_cptr(&item->inputs[2])
                                    : nullptr;
            velri_ref_batched_linear_f32(rows, nh, ng, in_d, out_d,
                                         op->raw.attr.batched_matmul.b_transposed,
                                         (const float *)velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                                         (const float *)velri_binding_cptr(&item->inputs[1]), op->inputs[1].strides[0],
                                         bias, (float *)velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
            if (sc != 1.0f) {
                float *y = (float *)velri_binding_ptr(&item->outputs[0]);
                size_t ys = op->outputs[0].strides[0];
                for (size_t t = 0U; t < rows; ++t) {
                    for (size_t c = 0U; c < (size_t)nh * out_d; ++c) {
                        y[t * ys + c] *= sc;
                    }
                }
            }
            return VELRI_OK;
        }
        if (op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT) {
            size_t total = kv_pos_for(p) + rows;
            uint32_t kdiv = op->raw.attr.batched_matmul.kv_div;
            if (op->raw.attr.batched_matmul.dynamic_kv && kdiv > 1U) {
                total /= (size_t)kdiv;
            }
            size_t cols = op->raw.attr.batched_matmul.dynamic_kv
                              ? (total < (size_t)out_d ? total : (size_t)out_d)
                              : (size_t)out_d;
            const float *a = (const float *)velri_binding_cptr(&item->inputs[0]);
            const void *b = velri_binding_cptr(&item->inputs[1]);
            float *y = (float *)velri_binding_ptr(&item->outputs[0]);
            velri_dtype bdt = op->inputs[1].dtype;
            size_t ats = op->inputs[0].strides[0];
            size_t bhs = op->inputs[1].strides[1], brs = op->inputs[1].strides[0];
            size_t yts = op->outputs[0].strides[0], yhs = op->outputs[0].strides[1];
            for (size_t t = 0U; t < rows; ++t) {
                for (uint32_t h = 0U; h < nh; ++h) {
                    uint32_t g = h / q_per_g;
                    const float *ap = a + t * ats + (size_t)h * in_d;
                    for (size_t l = 0U; l < cols; ++l) {
                        double acc = 0.0;
                        size_t boff = (size_t)g * bhs + l * brs;
                        for (uint32_t k = 0U; k < in_d; ++k) {
                            acc += (double)ap[k] * (double)load_cache_f32(bdt, b, boff + k);
                        }
                        y[t * yts + (size_t)h * yhs + l] = (float)(acc * (double)sc);
                    }
                }
            }
            return VELRI_OK;
        }
        /* VELRI_BMM_SEQ_NN */
        size_t total_nn = kv_pos_for(p) + rows;
        size_t inner = op->raw.attr.batched_matmul.dynamic_kv
                           ? (total_nn < (size_t)in_d ? total_nn : (size_t)in_d)
                           : (size_t)in_d;
        const float *a = (const float *)velri_binding_cptr(&item->inputs[0]);
        const void *b = velri_binding_cptr(&item->inputs[1]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        velri_dtype bdt = op->inputs[1].dtype;
        size_t ats = op->inputs[0].strides[0], ahs = op->inputs[0].strides[1];
        size_t bhs = op->inputs[1].strides[1], brs = op->inputs[1].strides[0];
        size_t yts = op->outputs[0].strides[0];
        for (size_t t = 0U; t < rows; ++t) {
            for (uint32_t h = 0U; h < nh; ++h) {
                uint32_t g = h / q_per_g;
                const float *ap = a + t * ats + (size_t)h * ahs;
                float *yp = y + t * yts + (size_t)h * out_d;
                for (uint32_t m = 0U; m < out_d; ++m) {
                    double acc = 0.0;
                    for (size_t l = 0U; l < inner; ++l) {
                        acc += (double)ap[l] * (double)load_cache_f32(bdt, b, (size_t)g * bhs + l * brs + m);
                    }
                    yp[m] = (float)(acc * (double)sc);
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_RMSNORM: {
        const void *w = (op->num_inputs > 1U && op->input_present[1]) ? velri_binding_cptr(&item->inputs[1]) : nullptr;
        velri_dtype wdt = w ? op->inputs[1].dtype : op->inputs[0].dtype;
        size_t t_rows = active_rows_for(op, p);
        if (op->inputs[0].rank == 3U) {
            size_t nh = op->inputs[0].dims[1];
            size_t d = op->inputs[0].dims[2];
            size_t eb = velri_dtype_bytes(op->inputs[0].dtype);
            const uint8_t *xb = (const uint8_t *)velri_binding_cptr(&item->inputs[0]);
            uint8_t *yb = (uint8_t *)velri_binding_ptr(&item->outputs[0]);
            for (size_t t = 0U; t < t_rows; ++t) {
                ref_rmsnorm(op->inputs[0].dtype, wdt, nh, d, op->raw.attr.rmsnorm.eps,
                            op->raw.attr.rmsnorm.unit_offset,
                            xb + t * op->inputs[0].strides[0] * eb, op->inputs[0].strides[1], w,
                            yb + t * op->outputs[0].strides[0] * eb, op->outputs[0].strides[1]);
            }
        } else if (op->raw.attr.rmsnorm.num_groups > 1U) {
            size_t g = op->raw.attr.rmsnorm.num_groups;
            size_t d = op->inputs[0].dims[1] / g;
            size_t eb = velri_dtype_bytes(op->inputs[0].dtype);
            size_t web = w ? velri_dtype_bytes(wdt) : 0U;
            bool w_per_group = w && (op->inputs[1].dims[0] == op->inputs[0].dims[1]);
            const uint8_t *xb = (const uint8_t *)velri_binding_cptr(&item->inputs[0]);
            uint8_t *yb = (uint8_t *)velri_binding_ptr(&item->outputs[0]);
            for (size_t t = 0U; t < t_rows; ++t) {
                for (size_t gi = 0U; gi < g; ++gi) {
                    const void *wg = w_per_group ? ((const uint8_t *)w + gi * d * web) : w;
                    ref_rmsnorm(op->inputs[0].dtype, wdt, 1U, d, op->raw.attr.rmsnorm.eps,
                                op->raw.attr.rmsnorm.unit_offset,
                                xb + (t * op->inputs[0].strides[0] + gi * d) * eb, d, wg,
                                yb + (t * op->outputs[0].strides[0] + gi * d) * eb, d);
                }
            }
        } else {
            ref_rmsnorm(op->inputs[0].dtype, wdt, t_rows, op->inputs[0].dims[1],
                        op->raw.attr.rmsnorm.eps, op->raw.attr.rmsnorm.unit_offset,
                        velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0], w,
                        velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        }
        return VELRI_OK;
    }

    case VELRI_OP_LAYERNORM: {
        const float *w = (op->num_inputs > 1U && op->input_present[1]) ? (const float *)velri_binding_cptr(&item->inputs[1]) : nullptr;
        const float *b = (op->num_inputs > 2U && op->input_present[2]) ? (const float *)velri_binding_cptr(&item->inputs[2]) : nullptr;
        ref_layernorm_f32(active_rows_for(op, p), op->inputs[0].dims[1], op->raw.attr.layernorm.eps,
                          (const float *)velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                          w, b, (float *)velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        return VELRI_OK;
    }

    case VELRI_OP_ROPE: {
        size_t pos = (p && p->has_pos_offset) ? p->pos_offset_override : op->raw.attr.rope.pos_offset;
        size_t nt = active_rows_for(op, p);
        const float *ct = (const float *)velri_binding_cptr(&item->inputs[1]);
        const float *st = (const float *)velri_binding_cptr(&item->inputs[2]);
        if (op->raw.attr.rope.freq_mode) {
            size_t rd = op->raw.attr.rope.rotary_dim;
            size_t half = rd / 2U;
            double af = (double)st[0];
            size_t shift = (st[1] > 0.0f) ? (size_t)st[1] : 0U;
            const double two_pi = 6.283185307179586476925286766559;
            float *tc = (float *)malloc(nt * half * sizeof(float));
            float *ts = (float *)malloc(nt * half * sizeof(float));
            if (!tc || !ts) {
                free(tc);
                free(ts);
                return VELRI_ERR_NOMEM;
            }
            for (size_t t = 0U; t < nt; ++t) {
                size_t raw_p = pos + t;
                double dp = (double)((raw_p >= shift) ? (raw_p - shift) : 0U);
                for (size_t i = 0U; i < half; ++i) {
                    double turns = dp * ((double)ct[i] + (double)ct[half + i]);
                    double frac = turns - floor(turns + 0.5);
                    double ang = frac * two_pi;
                    tc[t * half + i] = (float)(cos(ang) * af);
                    ts[t * half + i] = (float)(sin(ang) * af);
                }
            }
            ref_rope(op->inputs[0].dtype, nt, op->inputs[0].dims[1], op->inputs[0].dims[2], rd, 0U,
                     velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                     op->inputs[0].strides[1], tc, ts, velri_binding_ptr(&item->outputs[0]),
                     op->outputs[0].strides[0], op->outputs[0].strides[1], op->raw.attr.rope.mode);
            free(tc);
            free(ts);
            return VELRI_OK;
        }
        ref_rope(op->inputs[0].dtype, nt, op->inputs[0].dims[1], op->inputs[0].dims[2],
                 op->raw.attr.rope.rotary_dim, pos,
                 velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0], op->inputs[0].strides[1],
                 ct, st, velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0],
                 op->outputs[0].strides[1], op->raw.attr.rope.mode);
        return VELRI_OK;
    }

    case VELRI_OP_ACTIVATION: {
        size_t n = elemwise_count_for(op, p);
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        float lim = op->raw.attr.activation.clamp_limit;
        for (size_t i = 0U; i < n; ++i) {
            y[i] = apply_act(op->raw.attr.activation.kind, clamp_sym(x[i], lim));
        }
        return VELRI_OK;
    }

    case VELRI_OP_SOFTMAX: {
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        size_t rows = active_rows_for(op, p);
        if (op->inputs[0].rank == 3U) {
            size_t nh = op->inputs[0].dims[1];
            size_t cap = op->inputs[0].dims[2];
            size_t total_sm = kv_pos_for(p) + rows;
            size_t cols = op->raw.attr.softmax.dynamic_kv ? (total_sm < cap ? total_sm : cap) : cap;
            size_t xts = op->inputs[0].strides[0], xhs = op->inputs[0].strides[1];
            size_t yts = op->outputs[0].strides[0], yhs = op->outputs[0].strides[1];
            for (size_t t = 0U; t < rows; ++t) {
                for (size_t h = 0U; h < nh; ++h) {
                    ref_softmax_f32(1U, cols, x + t * xts + h * xhs, xhs,
                                    y + t * yts + h * yhs, yhs);
                }
            }
        } else {
            ref_softmax_f32(rows, op->inputs[0].dims[1], x, op->inputs[0].strides[0],
                            y, op->outputs[0].strides[0]);
        }
        return VELRI_OK;
    }

    case VELRI_OP_MASK: {
        size_t rows = active_rows_for(op, p);
        size_t kv_pos = kv_pos_for(p);
        size_t total_kv = kv_pos + rows;
        size_t cap = op->inputs[0].dims[2];
        size_t kv_end = (total_kv < cap) ? total_kv : cap;
        bool ring_wrapped = op->raw.attr.mask.ring_kv && cap > 0U && total_kv > cap;
        size_t rem = ring_wrapped ? (total_kv % cap) : 0U;
        size_t base = ring_wrapped ? (total_kv - rem) : 0U;
        size_t nh = op->inputs[0].dims[1];
        uint32_t sw = op->raw.attr.mask.sliding_window;
        bool causal = op->raw.attr.mask.causal;
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        size_t xts = op->inputs[0].strides[0], xhs = op->inputs[0].strides[1];
        size_t yts = op->outputs[0].strides[0], yhs = op->outputs[0].strides[1];
        const int32_t *sb =
            (op->raw.attr.mask.sparse_block_size > 0U && op->num_inputs > 1U &&
             op->input_present[1])
                ? (const int32_t *)velri_binding_cptr(&item->inputs[1])
                : nullptr;
        size_t sb_stride = sb ? op->inputs[1].strides[0] : 0U;
        size_t k_blocks = sb ? op->inputs[1].dims[1] : 0U;
        size_t blk_sz = op->raw.attr.mask.sparse_block_size;
        bool keep_tail = op->raw.attr.mask.sparse_keep_tail;
        size_t sparse_budget = k_blocks * blk_sz;
        for (size_t t = 0U; t < rows; ++t) {
            size_t q_pos = kv_pos + t;
            size_t max_j = causal ? ((q_pos + 1U < total_kv) ? (q_pos + 1U) : total_kv) : total_kv;
            size_t min_j = (sw > 0U && max_j > (size_t)sw) ? (max_j - (size_t)sw) : 0U;
            bool use_sparse = (sb != nullptr && blk_sz > 0U && max_j > sparse_budget);
            size_t tail_start = use_sparse ? ((max_j / blk_sz) * blk_sz) : 0U;
            const int32_t *sb_row = use_sparse ? (sb + t * sb_stride) : nullptr;
            for (size_t h = 0U; h < nh; ++h) {
                for (size_t k = 0U; k < kv_end; ++k) {
                    size_t lj = ring_wrapped ? ((k < rem) ? (base + k) : (base - cap + k)) : k;
                    bool masked = (lj < min_j) || (lj >= max_j);
                    if (!masked && use_sparse) {
                        bool vis = keep_tail && (lj >= tail_start);
                        if (!vis) {
                            int32_t blk = (int32_t)(lj / blk_sz);
                            for (size_t bi = 0U; bi < k_blocks; ++bi) {
                                if (sb_row[bi] == blk) {
                                    vis = true;
                                    break;
                                }
                            }
                        }
                        if (!vis) masked = true;
                    }
                    y[t * yts + h * yhs + k] = masked ? -1.0e30f : x[t * xts + h * xhs + k];
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_VEC_AXPBY: {
        const float *b = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)velri_binding_cptr(&item->inputs[1])
                             : nullptr;
        ref_vec_axpby_f32(elemwise_count_for(op, p), op->raw.attr.axpby.alpha,
                          (const float *)velri_binding_cptr(&item->inputs[0]),
                          op->raw.attr.axpby.beta, b, (float *)velri_binding_ptr(&item->outputs[0]));
        return VELRI_OK;
    }

    case VELRI_OP_VEC_MUL:
        ref_vec_mul_f32(elemwise_count_for(op, p), (const float *)velri_binding_cptr(&item->inputs[0]),
                        (const float *)velri_binding_cptr(&item->inputs[1]),
                        (float *)velri_binding_ptr(&item->outputs[0]));
        return VELRI_OK;

    case VELRI_OP_FWHT: {
        const void *suh = (op->num_inputs > 1U && op->input_present[1]) ? velri_binding_cptr(&item->inputs[1]) : nullptr;
        ref_fwht_f32(active_rows_for(op, p), op->inputs[0].dims[1], op->raw.attr.fwht.block_size,
                     (const float *)velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                     op->raw.attr.fwht.suh_dtype, suh,
                     (float *)velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        return VELRI_OK;
    }

    case VELRI_OP_QUANTIZE_ROW:
        ref_quantize_row_f32_i8(active_rows_for(op, p), op->inputs[0].dims[1],
                                (const float *)velri_binding_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                                (int8_t *)velri_binding_ptr(&item->outputs[0]), op->outputs[0].strides[0],
                                (float *)velri_binding_ptr(&item->outputs[1]));
        return VELRI_OK;

    case VELRI_OP_GATHER: {
        const int32_t *ids = (op->num_inputs > 1U && op->input_present[1])
                                 ? (const int32_t *)velri_binding_cptr(&item->inputs[1])
                                 : nullptr;
        size_t pos = (p && p->has_pos_offset) ? p->pos_offset_override : op->raw.attr.gather.pos_offset;
        size_t vocab = op->inputs[0].dims[0];
        size_t dim = op->outputs[0].dims[1];
        size_t rows = active_rows_for(op, p);
        size_t ts = op->inputs[0].strides[0];
        size_t os = op->outputs[0].strides[0];
        const void *tbl = velri_binding_cptr(&item->inputs[0]);
        float *out = (float *)velri_binding_ptr(&item->outputs[0]);
        velri_dtype tdt = op->inputs[0].dtype;
        if (tdt == VELRI_DTYPE_F32) {
            velri_ref_embedding_f32(vocab, dim, rows, pos, (const float *)tbl, ts, ids, out, os);
        } else {
            for (size_t r = 0U; r < rows; ++r) {
                float *dst = out + r * os;
                bool valid = false;
                size_t idx = 0U;
                if (ids) {
                    int32_t raw_id = ids[r];
                    valid = (raw_id >= 0 && (size_t)raw_id < vocab);
                    idx = (size_t)raw_id;
                } else {
                    valid = (pos + r < vocab);
                    idx = pos + r;
                }
                if (!valid) {
                    memset(dst, 0, dim * sizeof(float));
                } else {
                    for (size_t c = 0U; c < dim; ++c) {
                        dst[c] = (float)velri_test_load_f64(tdt, tbl, idx * ts + c);
                    }
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_SLICE_READ: {
        size_t rows = active_rows_for(op, p);
        size_t off = op->raw.attr.slice_read.row_offset;
        size_t src_row = op->raw.attr.slice_read.from_end ? (rows - 1U - off) : off;
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        memcpy(y, x + src_row * op->inputs[0].strides[0], op->inputs[0].dims[1] * sizeof(float));
        return VELRI_OK;
    }

    case VELRI_OP_SLICE_WRITE: {
        size_t rows = active_rows_for(op, p);
        size_t kv_pos = kv_pos_for(p);
        size_t cap = op->outputs[0].dims[0];
        size_t nkvh = op->outputs[0].dims[1];
        size_t d = op->outputs[0].dims[2];
        uint32_t sdiv = op->raw.attr.slice_write.stride_div;
        bool ring_wrap = op->raw.attr.slice_write.ring_wrap && cap > 0U;
        size_t s_str = op->inputs[0].strides[0];
        size_t d_hs = op->outputs[0].strides[1], d_rs = op->outputs[0].strides[0];
        const float *src = (const float *)velri_binding_cptr(&item->inputs[0]);
        void *dst = velri_binding_ptr(&item->outputs[0]);
        velri_dtype ddt = op->outputs[0].dtype;
        for (size_t t = 0U; t < rows; ++t) {
            size_t slot = 0U;
            if (sdiv > 1U) {
                size_t pos = kv_pos + t;
                if ((pos % (size_t)sdiv) != (size_t)(sdiv - 1U)) continue;
                slot = pos / (size_t)sdiv;
                if (slot >= cap) continue;
            } else {
                slot = ring_wrap ? ((kv_pos + t) % cap) : (kv_pos + t);
            }
            for (size_t h = 0U; h < nkvh; ++h) {
                for (size_t c = 0U; c < d; ++c) {
                    store_cache_f32(ddt, dst, h * d_hs + slot * d_rs + c,
                                    src[t * s_str + h * d + c]);
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_CONV1D: {
        size_t active_t = active_rows_for(op, p);
        size_t ch = op->inputs[0].dims[1];
        size_t ksz = op->raw.attr.conv1d.kernel_size;
        size_t dil = op->raw.attr.conv1d.dilation;
        size_t hist = (ksz - 1U) * dil;
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        const void *w = velri_binding_cptr(&item->inputs[1]);
        velri_dtype wdt = op->inputs[1].dtype;
        bool has_st = (op->num_inputs > 2U && op->input_present[2] && op->num_outputs > 1U);
        const float *si = has_st ? (const float *)velri_binding_cptr(&item->inputs[2]) : nullptr;
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        float *so = has_st ? (float *)velri_binding_ptr(&item->outputs[1]) : nullptr;
        size_t xs = op->inputs[0].strides[0], ws = op->inputs[1].strides[0];
        size_t sis = has_st ? op->inputs[2].strides[0] : 0U;
        size_t ys = op->outputs[0].strides[0];
        size_t sos = has_st ? op->outputs[1].strides[0] : 0U;
        for (size_t c = 0U; c < ch; ++c) {
            for (size_t t = 0U; t < active_t; ++t) {
                double acc = 0.0;
                for (size_t k = 0U; k < ksz; ++k) {
                    size_t pos = t + k * dil;
                    double xv = (pos < hist) ? (double)si[c * sis + pos]
                                             : (double)x[(pos - hist) * xs + c];
                    acc += velri_test_load_f64(wdt, w, c * ws + k) * xv;
                }
                y[t * ys + c] = (float)acc;
            }
            if (hist > 0U && so) {
                for (size_t h = 0U; h < hist; ++h) {
                    size_t pos = active_t + h;
                    so[c * sos + h] = (pos < hist) ? si[c * sis + pos] : x[(pos - hist) * xs + c];
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_DELTA_RULE: {
        size_t active_t = active_rows_for(op, p);
        uint32_t nkh = op->raw.attr.delta_rule.n_k_heads;
        uint32_t nvh = op->raw.attr.delta_rule.n_v_heads;
        uint32_t dk = op->raw.attr.delta_rule.head_dim_k;
        uint32_t dv = op->raw.attr.delta_rule.head_dim_v;
        if (dk > 512U || dv > 512U) return VELRI_ERR_UNSUPPORTED;
        double eps = (op->raw.attr.delta_rule.eps > 0.0f) ? (double)op->raw.attr.delta_rule.eps : 1e-6;
        double q_scale = (op->raw.attr.delta_rule.q_scale != 0.0f)
                             ? (double)op->raw.attr.delta_rule.q_scale
                             : (1.0 / sqrt((double)dk));
        bool l2 = op->raw.attr.delta_rule.l2_norm_qk;
        const float *q = (const float *)velri_binding_cptr(&item->inputs[0]);
        const float *k = (const float *)velri_binding_cptr(&item->inputs[1]);
        const float *v = (const float *)velri_binding_cptr(&item->inputs[2]);
        const float *g = (const float *)velri_binding_cptr(&item->inputs[3]);
        const float *beta = (const float *)velri_binding_cptr(&item->inputs[4]);
        const float *sin_p = (const float *)velri_binding_cptr(&item->inputs[5]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        float *sout_p = (float *)velri_binding_ptr(&item->outputs[1]);
        size_t qs = op->inputs[0].strides[0], ks = op->inputs[1].strides[0];
        size_t vs = op->inputs[2].strides[0], gs = op->inputs[3].strides[0];
        size_t bs = op->inputs[4].strides[0], ys = op->outputs[0].strides[0];
        uint32_t gqa = nvh / nkh;
        double q_t[512], k_t[512], kv_mem[512], delta[512];
        size_t head_elems = (size_t)dk * (size_t)dv;
        for (uint32_t hv = 0U; hv < nvh; ++hv) {
            uint32_t hk = hv / gqa;
            const float *s_src = sin_p + (size_t)hv * head_elems;
            float *s_dst = sout_p + (size_t)hv * head_elems;
            if (s_dst != s_src) memcpy(s_dst, s_src, head_elems * sizeof(float));
            for (size_t t = 0U; t < active_t; ++t) {
                const float *qr = q + t * qs + (size_t)hk * dk;
                const float *kr = k + t * ks + (size_t)hk * dk;
                const float *vr = v + t * vs + (size_t)hv * dv;
                float *yr = y + t * ys + (size_t)hv * dv;
                double qm = q_scale, km = 1.0;
                if (l2) {
                    double qq = 0.0, kk = 0.0;
                    for (uint32_t i = 0U; i < dk; ++i) {
                        qq += (double)qr[i] * (double)qr[i];
                        kk += (double)kr[i] * (double)kr[i];
                    }
                    qm = q_scale / sqrt(qq + eps);
                    km = 1.0 / sqrt(kk + eps);
                }
                for (uint32_t i = 0U; i < dk; ++i) {
                    q_t[i] = (double)qr[i] * qm;
                    k_t[i] = (double)kr[i] * km;
                }
                double decay = exp((double)g[t * gs + hv]);
                double b = (double)beta[t * bs + hv];
                for (uint32_t j = 0U; j < dv; ++j) kv_mem[j] = 0.0;
                for (uint32_t i = 0U; i < dk; ++i) {
                    float *sr = s_dst + (size_t)i * dv;
                    for (uint32_t j = 0U; j < dv; ++j) {
                        double sv = (double)sr[j] * decay;
                        sr[j] = (float)sv;
                        kv_mem[j] += sv * k_t[i];
                    }
                }
                for (uint32_t j = 0U; j < dv; ++j) {
                    delta[j] = ((double)vr[j] - kv_mem[j]) * b;
                    yr[j] = 0.0f;
                }
                for (uint32_t i = 0U; i < dk; ++i) {
                    float *sr = s_dst + (size_t)i * dv;
                    for (uint32_t j = 0U; j < dv; ++j) {
                        double sv = (double)sr[j] + k_t[i] * delta[j];
                        sr[j] = (float)sv;
                        yr[j] = (float)((double)yr[j] + sv * q_t[i]);
                    }
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_TOPK: {
        size_t rows = active_rows_for(op, p);
        size_t cols = op->inputs[0].dims[1];
        uint32_t k = op->raw.attr.topk.k;
        velri_topk_act pre_act = op->raw.attr.topk.pre_act;
        bool renorm = op->raw.attr.topk.renormalize;
        bool dyn_kv = op->raw.attr.topk.dynamic_kv;
        size_t kv_pos = dyn_kv ? kv_pos_for(p) : 0U;
        uint32_t blk_div = op->raw.attr.topk.kv_block_div;
        bool kv_causal = op->raw.attr.topk.kv_causal;
        const float *scores = (const float *)velri_binding_cptr(&item->inputs[0]);
        int32_t *indices = (int32_t *)velri_binding_ptr(&item->outputs[0]);
        float *values = (float *)velri_binding_ptr(&item->outputs[1]);
        size_t ss = op->inputs[0].strides[0];
        size_t is = op->outputs[0].strides[0], vs = op->outputs[1].strides[0];
        for (size_t r = 0U; r < rows; ++r) {
            const float *sr = scores + r * ss;
            int32_t *ir = indices + r * is;
            float *vr = values + r * vs;
            size_t active_v = cols;
            if (dyn_kv && blk_div > 0U) {
                size_t tok_lim = kv_causal ? (kv_pos + r + 1U) : (kv_pos + rows);
                size_t av = tok_lim / (size_t)blk_div;
                if (av < active_v) active_v = av;
            }
            double rmax = -1.0e30, inv_sum = 0.0;
            if (pre_act == VELRI_TOPK_ACT_SOFTMAX && active_v > 0U) {
                for (size_t c = 0U; c < active_v; ++c) {
                    if ((double)sr[c] > rmax) rmax = (double)sr[c];
                }
                if (rmax > -1.0e29) {
                    double sum = 0.0;
                    for (size_t c = 0U; c < active_v; ++c) {
                        if ((double)sr[c] > -1.0e29) sum += exp((double)sr[c] - rmax);
                    }
                    inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
                }
            }
            if (dyn_kv && active_v <= (size_t)k) {
                double sum = 0.0;
                for (size_t j = 0U; j < (size_t)k; ++j) {
                    if (j < active_v) {
                        float v = sr[j];
                        if (pre_act == VELRI_TOPK_ACT_SOFTMAX) {
                            v = ((double)v > -1.0e29) ? (float)(exp((double)v - rmax) * inv_sum) : 0.0f;
                        } else if (pre_act == VELRI_TOPK_ACT_SIGMOID) {
                            v = apply_act(VELRI_ACT_SIGMOID, v);
                        }
                        ir[j] = (int32_t)j;
                        vr[j] = v;
                        sum += (double)v;
                    } else {
                        ir[j] = -1;
                        vr[j] = 0.0f;
                    }
                }
                if (renorm && active_v > 0U && sum > 0.0) {
                    for (size_t j = 0U; j < active_v; ++j) vr[j] = (float)((double)vr[j] / sum);
                }
                continue;
            }
            size_t eff_k = ((size_t)k < active_v) ? (size_t)k : active_v;
            bool has_prev = false;
            float prev_v = 0.0f;
            int32_t prev_i = -1;
            for (size_t ki = 0U; ki < eff_k; ++ki) {
                float best_v = 0.0f;
                int32_t best_i = -1;
                for (size_t c = 0U; c < active_v; ++c) {
                    float v = sr[c];
                    if (pre_act == VELRI_TOPK_ACT_SOFTMAX) {
                        v = ((double)v > -1.0e29) ? (float)(exp((double)v - rmax) * inv_sum) : 0.0f;
                    } else if (pre_act == VELRI_TOPK_ACT_SIGMOID) {
                        v = apply_act(VELRI_ACT_SIGMOID, v);
                    }
                    int32_t ci = (int32_t)c;
                    if (has_prev) {
                        bool p_nan = !(prev_v == prev_v), c_nan = !(v == v);
                        bool p_better = (p_nan != c_nan)
                                            ? !p_nan
                                            : (p_nan ? (prev_i < ci)
                                                     : ((prev_v != v) ? (prev_v > v) : (prev_i < ci)));
                        if (!p_better) continue;
                    }
                    bool better = false;
                    if (best_i < 0) {
                        better = true;
                    } else {
                        bool c_nan = !(v == v), b_nan = !(best_v == best_v);
                        better = (c_nan != b_nan)
                                     ? !c_nan
                                     : (c_nan ? (ci < best_i)
                                              : ((v != best_v) ? (v > best_v) : (ci < best_i)));
                    }
                    if (better) {
                        best_v = v;
                        best_i = ci;
                    }
                }
                ir[ki] = best_i;
                vr[ki] = best_v;
                prev_v = best_v;
                prev_i = best_i;
                has_prev = true;
            }
            for (size_t j = eff_k; j < (size_t)k; ++j) {
                ir[j] = -1;
                vr[j] = 0.0f;
            }
            if (renorm && eff_k > 0U) {
                double sum = 0.0;
                for (size_t j = 0U; j < eff_k; ++j) sum += (double)vr[j];
                if (sum > 0.0) {
                    for (size_t j = 0U; j < eff_k; ++j) vr[j] = (float)((double)vr[j] / sum);
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_INDEXED_LINEAR: {
        size_t active_t = active_rows_for(op, p);
        bool x3d = (op->inputs[0].rank == 3U);
        bool red = op->raw.attr.indexed_linear.reduce_sum;
        bool has_wt = (op->num_inputs > 3U && op->input_present[3]);
        size_t r_cnt = op->inputs[2].dims[1];
        size_t n_exp = op->inputs[1].dims[0];
        size_t m_dim = op->inputs[1].dims[1];
        size_t k_dim = op->inputs[1].dims[2];
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        const void *w = velri_binding_cptr(&item->inputs[1]);
        velri_dtype wdt = op->inputs[1].dtype;
        const int32_t *idx = (const int32_t *)velri_binding_cptr(&item->inputs[2]);
        const float *wt = has_wt ? (const float *)velri_binding_cptr(&item->inputs[3]) : nullptr;
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        size_t xts = op->inputs[0].strides[0], xrs = x3d ? op->inputs[0].strides[1] : 0U;
        size_t is = op->inputs[2].strides[0], wts = has_wt ? op->inputs[3].strides[0] : 0U;
        size_t yts = op->outputs[0].strides[0], yrs = red ? 0U : op->outputs[0].strides[1];
        size_t exp_stride = m_dim * k_dim;
        for (size_t t = 0U; t < active_t; ++t) {
            if (red) {
                for (size_t m = 0U; m < m_dim; ++m) {
                    double acc = 0.0;
                    for (size_t r = 0U; r < r_cnt; ++r) {
                        int32_t e = idx[t * is + r];
                        if (e < 0 || (size_t)e >= n_exp) continue;
                        const float *xr = x + t * xts + (x3d ? r * xrs : 0U);
                        size_t woff = (size_t)e * exp_stride + m * k_dim;
                        double d = 0.0;
                        for (size_t j = 0U; j < k_dim; ++j) {
                            d += (double)xr[j] * velri_test_load_f64(wdt, w, woff + j);
                        }
                        acc += (double)wt[t * wts + r] * d;
                    }
                    y[t * yts + m] = (float)acc;
                }
            } else {
                for (size_t r = 0U; r < r_cnt; ++r) {
                    int32_t e = idx[t * is + r];
                    const float *xr = x + t * xts + (x3d ? r * xrs : 0U);
                    for (size_t m = 0U; m < m_dim; ++m) {
                        double val = 0.0;
                        if (e >= 0 && (size_t)e < n_exp) {
                            size_t woff = (size_t)e * exp_stride + m * k_dim;
                            for (size_t j = 0U; j < k_dim; ++j) {
                                val += (double)xr[j] * velri_test_load_f64(wdt, w, woff + j);
                            }
                            if (has_wt) val *= (double)wt[t * wts + r];
                        }
                        y[t * yts + r * yrs + m] = (float)val;
                    }
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_AXIS_OP: {
        size_t active_t = active_rows_for(op, p);
        velri_axis_op_kind ak = op->raw.attr.axis_op.op;
        double sc = (op->raw.attr.axis_op.scale == 0.0f) ? 1.0 : (double)op->raw.attr.axis_op.scale;
        const float *a = (const float *)velri_binding_cptr(&item->inputs[0]);
        bool has_b = (op->num_inputs > 1U && op->input_present[1]);
        const float *b = has_b ? (const float *)velri_binding_cptr(&item->inputs[1]) : nullptr;
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        size_t a_s0 = op->inputs[0].strides[0], a_s1 = op->inputs[0].strides[1];
        size_t b_s0 = has_b ? op->inputs[1].strides[0] : 0U;
        size_t b_s1 = has_b ? op->inputs[1].strides[1] : 0U;
        size_t y_s0 = op->outputs[0].strides[0], y_s1 = op->outputs[0].strides[1];
        size_t ga = op->inputs[0].dims[1], da = op->inputs[0].dims[2];
        size_t tb = has_b ? op->inputs[1].dims[0] : 0U;
        size_t gb = has_b ? op->inputs[1].dims[1] : 0U;
        size_t db = has_b ? op->inputs[1].dims[2] : 0U;
        size_t gy = op->outputs[0].dims[1], dy = op->outputs[0].dims[2];
        for (size_t t = 0U; t < active_t; ++t) {
            for (size_t g = 0U; g < gy; ++g) {
                for (size_t d = 0U; d < dy; ++d) {
                    size_t yoff = t * y_s0 + g * y_s1 + d;
                    if (ak == VELRI_AXIS_SUM_D) {
                        double acc = 0.0;
                        for (size_t di = 0U; di < da; ++di) acc += (double)a[t * a_s0 + g * a_s1 + di];
                        y[yoff] = (float)(acc * sc);
                    } else if (ak == VELRI_AXIS_MEAN_G) {
                        double acc = 0.0;
                        for (size_t gi = 0U; gi < ga; ++gi) acc += (double)a[t * a_s0 + gi * a_s1 + d];
                        y[yoff] = (float)(acc * sc / (double)ga);
                    } else if (ak == VELRI_AXIS_REPEAT_G) {
                        size_t agi = (ga == 1U) ? 0U : g;
                        y[yoff] = (float)((double)a[t * a_s0 + agi * a_s1 + d] * sc);
                    } else {
                        size_t agi = (ga == 1U) ? 0U : g;
                        size_t adi = (da == 1U) ? 0U : d;
                        size_t bti = (tb == 1U) ? 0U : t;
                        size_t bgi = (gb == 1U) ? 0U : g;
                        size_t bdi = (db == 1U) ? 0U : d;
                        double av = (double)a[t * a_s0 + agi * a_s1 + adi];
                        double bv = (double)b[bti * b_s0 + bgi * b_s1 + bdi];
                        y[yoff] = (ak == VELRI_AXIS_BCAST_MUL) ? (float)(av * bv * sc)
                                                               : (float)(av + sc * bv);
                    }
                }
            }
        }
        return VELRI_OK;
    }

    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}

static const velri_backend_vtable g_minimal_matops_vt = {
    .name = "minimal_matops",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .validate_option = nullptr,
    .enumerate_devices = mm_enum,
    .open_device = mm_open,
    .query_caps = mm_caps,
    .close_device = mm_close,
    .alloc = mm_alloc,
    .free = mm_free,
    .copy_to_ram = mm_copy_to_ram,
    .copy_from_ram = mm_copy_from_ram,
    .zero_mem = mm_zero_mem,
    .describe_weight_pack = nullptr,
    .pack_weight = nullptr,
    .query_operation = mm_query_op,
    .prepare_op = nullptr,
    .prepare_region = nullptr,
    .destroy_prepared_op = nullptr,
    .submit = mm_submit,
    .submit_batch = nullptr,
    .wait = nullptr,
    .destroy_completion = nullptr,
    .capture_graph = nullptr,
    .destroy_captured_graph = nullptr,
    .replay_graph = nullptr,
    .apply_program_options = nullptr,
};

const velri_backend_vtable *velri_minimal_matops_backend_vtable(void) {
    return &g_minimal_matops_vt;
}
