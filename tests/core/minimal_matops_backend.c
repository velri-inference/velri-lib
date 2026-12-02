#include "minimal_matops_backend.h"
#include "os.h"
#include "reference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct minimal_matops_dev {
    uint32_t local_index;
};

static const void *bind_cptr(const velri_buffer_binding *b) {
    return (const uint8_t *)b->mem_handle + b->byte_offset;
}

static void *bind_ptr(const velri_buffer_binding *b) {
    return (uint8_t *)b->mem_handle + b->byte_offset;
}

static bool op_is_dynamic_seq(const velri_resolved_op *op) {
    if (op->raw.dynamic_seq) return true;
    switch (op->kind) {
    case VELRI_OP_GATHER:
    case VELRI_OP_SLICE_READ:
    case VELRI_OP_SLICE_WRITE:
    case VELRI_OP_MASK:
        return true;
    case VELRI_OP_SOFTMAX:
        return op->inputs[0].rank == 3U && op->raw.attr.softmax.dynamic_kv;
    case VELRI_OP_BATCHED_MATMUL:
        return op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D &&
               op->raw.attr.batched_matmul.dynamic_kv;
    default:
        return false;
    }
}

static size_t active_rows_for(const velri_resolved_op *op, const velri_step_params *p) {
    size_t rows = (op->kind == VELRI_OP_GATHER) ? op->outputs[0].dims[0] : op->inputs[0].dims[0];
    if (p && p->has_seq_len && op_is_dynamic_seq(op)) {
        rows = p->seq_len_override;
    }
    return rows;
}

static size_t kv_pos_for(const velri_step_params *p) {
    if (!p) return 0U;
    if (p->has_kv_len) return p->kv_len_override;
    if (p->has_pos_offset) return p->pos_offset_override;
    return 0U;
}

static size_t elemwise_count_for(const velri_resolved_op *op, const velri_step_params *p) {
    size_t n = 0U;
    (void)velri_tensor_view_num_elements(&op->inputs[0], &n);
    if (p && p->has_seq_len && op_is_dynamic_seq(op) && op->inputs[0].rank >= 1U &&
        op->inputs[0].dims[0] > 0U) {
        n = p->seq_len_override * (n / op->inputs[0].dims[0]);
    }
    return n;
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
    snprintf(caps->variant_info, sizeof(caps->variant_info), "%s", "matops15-scalar");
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
    if (bytes) memcpy(dst_ram, bind_cptr(src), bytes);
    return VELRI_OK;
}

static velri_status mm_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                     const void *src_ram, size_t bytes) {
    (void)dev;
    if (bytes) memcpy(bind_ptr(dst), src_ram, bytes);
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
    return (op->kind <= VELRI_OP_SLICE_WRITE) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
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
        const void *bias = (op->num_inputs > 2U && op->input_present[2]) ? bind_cptr(&item->inputs[2]) : nullptr;
        const float *xsc = (op->num_inputs > 3U && op->input_present[3]) ? (const float *)bind_cptr(&item->inputs[3]) : nullptr;
        const float *wsc = (op->num_inputs > 4U && op->input_present[4]) ? (const float *)bind_cptr(&item->inputs[4]) : nullptr;
        ref_linear_run(&op->raw.attr.linear.desc, rows, m, k,
                       bind_cptr(&item->inputs[0]), op->inputs[0].strides[0], xsc,
                       bind_cptr(&item->inputs[1]), op->inputs[1].strides[0], wsc,
                       bias, bind_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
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
                                    ? (const float *)bind_cptr(&item->inputs[2])
                                    : nullptr;
            velri_ref_batched_linear_f32(rows, nh, ng, in_d, out_d,
                                         op->raw.attr.batched_matmul.b_transposed,
                                         (const float *)bind_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                                         (const float *)bind_cptr(&item->inputs[1]), op->inputs[1].strides[0],
                                         bias, (float *)bind_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
            if (sc != 1.0f) {
                float *y = (float *)bind_ptr(&item->outputs[0]);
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
            size_t cols = op->raw.attr.batched_matmul.dynamic_kv
                              ? (total < (size_t)out_d ? total : (size_t)out_d)
                              : (size_t)out_d;
            const float *a = (const float *)bind_cptr(&item->inputs[0]);
            const void *b = bind_cptr(&item->inputs[1]);
            float *y = (float *)bind_ptr(&item->outputs[0]);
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
        const float *a = (const float *)bind_cptr(&item->inputs[0]);
        const void *b = bind_cptr(&item->inputs[1]);
        float *y = (float *)bind_ptr(&item->outputs[0]);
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
        const void *w = (op->num_inputs > 1U && op->input_present[1]) ? bind_cptr(&item->inputs[1]) : nullptr;
        velri_dtype wdt = w ? op->inputs[1].dtype : op->inputs[0].dtype;
        size_t t_rows = active_rows_for(op, p);
        if (op->inputs[0].rank == 3U) {
            size_t nh = op->inputs[0].dims[1];
            size_t d = op->inputs[0].dims[2];
            size_t eb = velri_dtype_bytes(op->inputs[0].dtype);
            const uint8_t *xb = (const uint8_t *)bind_cptr(&item->inputs[0]);
            uint8_t *yb = (uint8_t *)bind_ptr(&item->outputs[0]);
            for (size_t t = 0U; t < t_rows; ++t) {
                ref_rmsnorm(op->inputs[0].dtype, wdt, nh, d, op->raw.attr.rmsnorm.eps,
                            op->raw.attr.rmsnorm.unit_offset,
                            xb + t * op->inputs[0].strides[0] * eb, op->inputs[0].strides[1], w,
                            yb + t * op->outputs[0].strides[0] * eb, op->outputs[0].strides[1]);
            }
        } else {
            ref_rmsnorm(op->inputs[0].dtype, wdt, t_rows, op->inputs[0].dims[1],
                        op->raw.attr.rmsnorm.eps, op->raw.attr.rmsnorm.unit_offset,
                        bind_cptr(&item->inputs[0]), op->inputs[0].strides[0], w,
                        bind_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        }
        return VELRI_OK;
    }

    case VELRI_OP_LAYERNORM: {
        const float *w = (op->num_inputs > 1U && op->input_present[1]) ? (const float *)bind_cptr(&item->inputs[1]) : nullptr;
        const float *b = (op->num_inputs > 2U && op->input_present[2]) ? (const float *)bind_cptr(&item->inputs[2]) : nullptr;
        ref_layernorm_f32(active_rows_for(op, p), op->inputs[0].dims[1], op->raw.attr.layernorm.eps,
                          (const float *)bind_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                          w, b, (float *)bind_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        return VELRI_OK;
    }

    case VELRI_OP_ROPE: {
        size_t pos = (p && p->has_pos_offset) ? p->pos_offset_override : op->raw.attr.rope.pos_offset;
        ref_rope(op->inputs[0].dtype, active_rows_for(op, p), op->inputs[0].dims[1], op->inputs[0].dims[2],
                 op->raw.attr.rope.rotary_dim, pos,
                 bind_cptr(&item->inputs[0]), op->inputs[0].strides[0], op->inputs[0].strides[1],
                 (const float *)bind_cptr(&item->inputs[1]), (const float *)bind_cptr(&item->inputs[2]),
                 bind_ptr(&item->outputs[0]), op->outputs[0].strides[0], op->outputs[0].strides[1],
                 op->raw.attr.rope.mode);
        return VELRI_OK;
    }

    case VELRI_OP_ACTIVATION: {
        size_t n = elemwise_count_for(op, p);
        const float *x = (const float *)bind_cptr(&item->inputs[0]);
        float *y = (float *)bind_ptr(&item->outputs[0]);
        float lim = op->raw.attr.activation.clamp_limit;
        for (size_t i = 0U; i < n; ++i) {
            y[i] = apply_act(op->raw.attr.activation.kind, clamp_sym(x[i], lim));
        }
        return VELRI_OK;
    }

    case VELRI_OP_SOFTMAX: {
        const float *x = (const float *)bind_cptr(&item->inputs[0]);
        float *y = (float *)bind_ptr(&item->outputs[0]);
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
        const float *x = (const float *)bind_cptr(&item->inputs[0]);
        float *y = (float *)bind_ptr(&item->outputs[0]);
        size_t xts = op->inputs[0].strides[0], xhs = op->inputs[0].strides[1];
        size_t yts = op->outputs[0].strides[0], yhs = op->outputs[0].strides[1];
        for (size_t t = 0U; t < rows; ++t) {
            size_t q_pos = kv_pos + t;
            size_t max_j = causal ? ((q_pos + 1U < total_kv) ? (q_pos + 1U) : total_kv) : total_kv;
            size_t min_j = (sw > 0U && max_j > (size_t)sw) ? (max_j - (size_t)sw) : 0U;
            for (size_t h = 0U; h < nh; ++h) {
                for (size_t k = 0U; k < kv_end; ++k) {
                    size_t lj = ring_wrapped ? ((k < rem) ? (base + k) : (base - cap + k)) : k;
                    bool masked = (lj < min_j) || (lj >= max_j);
                    y[t * yts + h * yhs + k] = masked ? -1.0e30f : x[t * xts + h * xhs + k];
                }
            }
        }
        return VELRI_OK;
    }

    case VELRI_OP_VEC_AXPBY: {
        const float *b = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)bind_cptr(&item->inputs[1])
                             : nullptr;
        ref_vec_axpby_f32(elemwise_count_for(op, p), op->raw.attr.axpby.alpha,
                          (const float *)bind_cptr(&item->inputs[0]),
                          op->raw.attr.axpby.beta, b, (float *)bind_ptr(&item->outputs[0]));
        return VELRI_OK;
    }

    case VELRI_OP_VEC_MUL:
        ref_vec_mul_f32(elemwise_count_for(op, p), (const float *)bind_cptr(&item->inputs[0]),
                        (const float *)bind_cptr(&item->inputs[1]),
                        (float *)bind_ptr(&item->outputs[0]));
        return VELRI_OK;

    case VELRI_OP_FWHT: {
        const void *suh = (op->num_inputs > 1U && op->input_present[1]) ? bind_cptr(&item->inputs[1]) : nullptr;
        ref_fwht_f32(active_rows_for(op, p), op->inputs[0].dims[1], op->raw.attr.fwht.block_size,
                     (const float *)bind_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                     op->raw.attr.fwht.suh_dtype, suh,
                     (float *)bind_ptr(&item->outputs[0]), op->outputs[0].strides[0]);
        return VELRI_OK;
    }

    case VELRI_OP_QUANTIZE_ROW:
        ref_quantize_row_f32_i8(active_rows_for(op, p), op->inputs[0].dims[1],
                                (const float *)bind_cptr(&item->inputs[0]), op->inputs[0].strides[0],
                                (int8_t *)bind_ptr(&item->outputs[0]), op->outputs[0].strides[0],
                                (float *)bind_ptr(&item->outputs[1]));
        return VELRI_OK;

    case VELRI_OP_GATHER: {
        const int32_t *ids = (op->num_inputs > 1U && op->input_present[1])
                                 ? (const int32_t *)bind_cptr(&item->inputs[1])
                                 : nullptr;
        size_t pos = (p && p->has_pos_offset) ? p->pos_offset_override : op->raw.attr.gather.pos_offset;
        size_t vocab = op->inputs[0].dims[0];
        size_t dim = op->outputs[0].dims[1];
        size_t rows = active_rows_for(op, p);
        size_t ts = op->inputs[0].strides[0];
        size_t os = op->outputs[0].strides[0];
        const void *tbl = bind_cptr(&item->inputs[0]);
        float *out = (float *)bind_ptr(&item->outputs[0]);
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
        const float *x = (const float *)bind_cptr(&item->inputs[0]);
        float *y = (float *)bind_ptr(&item->outputs[0]);
        memcpy(y, x + src_row * op->inputs[0].strides[0], op->inputs[0].dims[1] * sizeof(float));
        return VELRI_OK;
    }

    case VELRI_OP_SLICE_WRITE: {
        size_t rows = active_rows_for(op, p);
        size_t kv_pos = kv_pos_for(p);
        size_t cap = op->outputs[0].dims[0];
        size_t nkvh = op->outputs[0].dims[1];
        size_t d = op->outputs[0].dims[2];
        bool ring_wrap = op->raw.attr.slice_write.ring_wrap && cap > 0U;
        size_t s_str = op->inputs[0].strides[0];
        size_t d_hs = op->outputs[0].strides[1], d_rs = op->outputs[0].strides[0];
        const float *src = (const float *)bind_cptr(&item->inputs[0]);
        void *dst = bind_ptr(&item->outputs[0]);
        velri_dtype ddt = op->outputs[0].dtype;
        for (size_t t = 0U; t < rows; ++t) {
            size_t slot = ring_wrap ? ((kv_pos + t) % cap) : (kv_pos + t);
            for (size_t h = 0U; h < nkvh; ++h) {
                for (size_t c = 0U; c < d; ++c) {
                    store_cache_f32(ddt, dst, h * d_hs + slot * d_rs + c,
                                    src[t * s_str + h * d + c]);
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
};

const velri_backend_vtable *velri_minimal_matops_backend_vtable(void) {
    return &g_minimal_matops_vt;
}
