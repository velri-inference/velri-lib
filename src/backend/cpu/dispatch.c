#include "backend.h"
#include "cpu_constants.h"
#include "math_constants.h"

#include <math.h>
#include <string.h>

/*
 * CPU Backend Execution Dispatch over Multi-ISA C23 Kernels, Canonical W8A8, and Multi-Tenant `velri_pool`.
 *
 * Concurrency & Resource Discipline:
 *   - Multiple slots may call `submit` / `submit_batch` concurrently; `velri_pool` schedules
 *     their tasks lock-free without serializing or degrading to 1 thread.
 *   - Caller affinity guards are acquired ONCE per batch (`velri_pool_batch_begin`/`end`).
 *   - All BLIS / W8A8 / Split-KV / row-correction scratch lives in pre-allocated 64B-aligned
 *     per-worker or device-pooled arenas (0 B hot-path allocations, < 4 KiB stack frames).
 */

enum {
    CPU_GEMV_ROW_THRESHOLD         = VELRI_CPU_GEMV_ROW_THRESHOLD,
    CPU_W8A8_DIRECT_ORDER          = VELRI_CPU_LINEAR_FLAG_DIRECT_ORDER,
    CPU_LINEAR_STREAM_WEIGHTS      = VELRI_CPU_LINEAR_FLAG_STREAM_WEIGHTS,
    CPU_GEMV_STREAM_MIN_K          = 256U,
    CPU_GEMM_COL_ALIGN_SMALL       = 4U,
    CPU_GEMM_COL_ALIGN_MED         = 16U,
    CPU_ELEMWISE_PARALLEL_MIN      = 4096U,
    CPU_ELEMWISE_CHUNK_ELEMS       = 2048U,
    CPU_KV_APPEND_PARALLEL_MIN     = 4096U,
    CPU_SOFTMAX_PAR_MIN_COLS       = 16384U,
    CPU_SOFTMAX_PAR_CHUNK_COLS     = 4096U,
    CPU_SOFTMAX_PAR_MAX_CHUNKS     = 64U,
    CPU_SPLITKV_MIN_KV             = 256U,
    CPU_SPLITKV_MIN_KEYS_PER_SPLIT = 64U,
    CPU_SPLITKV_MAX_SPLITS         = 64U
};

static const float kCpuNegInfSentinel = VELRI_MATH_NEG_INF_SENTINEL;
static const float kCpuNegInfCutoff = VELRI_MATH_NEG_INF_CUTOFF;

typedef struct {
    velri_backend_device *dev;
    const cpu_kernel_vtable *vt;
    const velri_w8a8_kernel *w8a8;
    const uint32_t *w8a8_pre_corr;
    const velri_ext_host_provider_v1 *custom_prov;
    const float *dct_table;
    bool packed_w8a8;
    const velri_resolved_op *op;
    const velri_resolved_region *region;
    const velri_step_params *params;
    const velri_buffer_binding *in_b;
    const velri_buffer_binding *out_b;
    uint32_t active_rows;
    uint32_t pos_offset;
    uint32_t kv_pos;
    uint32_t kv_end;
    uint32_t elem_count;
    uint32_t attn_work;
    uint32_t same_kv_cache;
    float attn_scale;
    /* Static SDPA properties copied once from `prepared` (or resolved once for direct submit). */
    uint32_t sdpa_dk;
    uint32_t sdpa_dv;
    uint32_t sdpa_causal_flags;
    uint32_t sdpa_cache_cap;
    uint32_t sdpa_partial_stride;
    bool sdpa_wide;
    bool sdpa_f16_kv;
    velri_linear_mode linear_mode;
    uint32_t linear_flags;
    uint32_t host_isa_mask;
} cpu_dispatch_ctx;

/* ---- Pre-allocated Auxiliary Slot Leases (0 hot-path allocs) ---- */

static int cpu_acquire_slot(atomic_flag *busy, uint32_t count) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (!atomic_flag_test_and_set_explicit(&busy[i], memory_order_acquire)) {
            return (int)i;
        }
    }
    return -1;
}

static void cpu_release_slot(atomic_flag *busy, uint32_t count, int slot) {
    if (slot >= 0 && (uint32_t)slot < count) {
        atomic_flag_clear_explicit(&busy[slot], memory_order_release);
    }
}

static inline void cpu_run_parallel(velri_backend_device *dev, size_t work, velri_parallel_fn fn,
                                    void *ctx) {
    size_t nw = (work > 1U) ? work : 1U;
    velri_pool_parallel(dev->pool, nw, fn, ctx);
}

/* ---- Overlap Checks ---- */

static bool cpu_custom_outputs_overlap(const velri_submit_item *item) {
    const velri_resolved_op *op = item->op;
    for (uint32_t o = 0U; o < op->num_outputs; ++o) {
        const cpu_span y_span = cpu_output_span(item, o);
        if (!y_span.bytes) {
            return true;
        }
        for (uint32_t i = 0U; i < op->num_inputs; ++i) {
            if (!op->input_present[i]) {
                continue;
            }
            if (cpu_spans_overlap(y_span, cpu_input_span(item, i))) {
                return true;
            }
        }
        for (uint32_t o2 = o + 1U; o2 < op->num_outputs; ++o2) {
            const cpu_span y2_span = cpu_output_span(item, o2);
            if (!y2_span.bytes || cpu_spans_overlap(y_span, y2_span)) {
                return true;
            }
        }
    }
    return false;
}

/* ---- KV Append & Attention Workers (F32 & F16 KV + FlashDecoding Split-KV) ---- */

static inline void call_kv_append(const cpu_kernel_vtable *vt, bool f16_kv, const float *k_in,
                                  uint32_t k_stride, const float *v_in, uint32_t v_stride,
                                  void *k_cache, uint32_t k_hstride, uint32_t k_rstride,
                                  void *v_cache, uint32_t v_hstride, uint32_t v_rstride,
                                  uint32_t same_kv_cache, uint32_t kvh0, uint32_t kvh1,
                                  uint32_t active_rows, uint32_t kv_pos, uint32_t dk, uint32_t dv,
                                  uint32_t ring_cap) {
    if (f16_kv) {
        vt->kv_append_f16kv(k_in, k_stride, v_in, v_stride, (uint16_t *)k_cache, k_hstride,
                            k_rstride, (uint16_t *)v_cache, v_hstride, v_rstride, same_kv_cache,
                            kvh0, kvh1, active_rows, kv_pos, dk, dv, ring_cap);
    } else {
        vt->kv_append_f32(k_in, k_stride, v_in, v_stride, (float *)k_cache, k_hstride, k_rstride,
                          (float *)v_cache, v_hstride, v_rstride, same_kv_cache, kvh0, kvh1,
                          active_rows, kv_pos, dk, dv, ring_cap);
    }
}

static void dispatch_kv_append(const cpu_kernel_vtable *vt, size_t wid, size_t nw,
                               const float *k_in, uint32_t k_stride, const float *v_in,
                               uint32_t v_stride, void *k_cache, uint32_t k_hstride,
                               uint32_t k_rstride, void *v_cache, uint32_t v_hstride,
                               uint32_t v_rstride, bool f16_kv, uint32_t same_kv_cache,
                               uint32_t nkvh, uint32_t active_rows, uint32_t kv_pos, uint32_t dk,
                               uint32_t dv, uint32_t ring_cap) {
    /* During prefill (active_rows > nkvh), split tokens across workers so GQA models with small
     * n_kv_heads use all available cores for KV append. */
    if (nw > 1U && active_rows > nkvh) {
        uint32_t t0 = 0U, t1 = 0U;
        cpu_split_1d(active_rows, wid, nw, &t0, &t1);
        if (t0 >= t1) return;
        call_kv_append(vt, f16_kv, k_in + (size_t)t0 * k_stride, k_stride,
                       v_in + (size_t)t0 * v_stride, v_stride, k_cache, k_hstride, k_rstride,
                       v_cache, v_hstride, v_rstride, same_kv_cache, 0U, nkvh, t1 - t0,
                       kv_pos + t0, dk, dv, ring_cap);
        return;
    }

    uint32_t kvh0 = 0U, kvh1 = 0U;
    cpu_split_1d(nkvh, wid, nw, &kvh0, &kvh1);
    if (kvh0 >= kvh1) return;
    call_kv_append(vt, f16_kv, k_in, k_stride, v_in, v_stride, k_cache, k_hstride, k_rstride,
                   v_cache, v_hstride, v_rstride, same_kv_cache, kvh0, kvh1, active_rows, kv_pos,
                   dk, dv, ring_cap);
}

static inline const velri_batch_seq_desc *cpu_find_paged_seq(const velri_step_params *p,
                                                             uint32_t row, uint32_t *out_local_t) {
    uint32_t lo = 0U, hi = p->num_seqs;
    while (lo + 1U < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1U);
        if (p->seqs[mid].token_offset <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const velri_batch_seq_desc *sd = &p->seqs[lo];
    *out_local_t = row - sd->token_offset;
    return sd;
}

static void cpu_kv_append_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_dispatch_ctx *c = (const cpu_dispatch_ctx *)vctx;
    const velri_resolved_region *reg = c->region;
    const bool f16_kv = c->sdpa_f16_kv;
    const float *k_in = (const float *)velri_binding_cptr(&c->in_b[1]);
    uint32_t k_stride = (uint32_t)reg->inputs[1].strides[0];
    const float *v_in = (const float *)velri_binding_cptr(&c->in_b[2]);
    uint32_t v_stride = (uint32_t)reg->inputs[2].strides[0];
    void *k_cache = velri_binding_ptr(&c->out_b[1]);
    uint32_t k_hstride = (uint32_t)reg->outputs[1].strides[1];
    uint32_t k_rstride = (uint32_t)reg->outputs[1].strides[0];
    void *v_cache = velri_binding_ptr(&c->out_b[2]);
    uint32_t v_hstride = (uint32_t)reg->outputs[2].strides[1];
    uint32_t v_rstride = (uint32_t)reg->outputs[2].strides[0];
    uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    uint32_t dk = c->sdpa_dk;
    uint32_t dv = c->sdpa_dv;

    if (velri_step_is_paged_batch(c->params)) {
        uint32_t t0 = 0U, t1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &t0, &t1);
        if (t0 >= t1) return;
        const uint32_t shift = velri_u32_log2_pow2(c->params->kv_block_size);
        const uint32_t mask = c->params->kv_block_size - 1U;
        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t lt = 0U;
            const velri_batch_seq_desc *sd = cpu_find_paged_seq(c->params, t, &lt);
            uint32_t lpos = sd->kv_len + lt;
            uint32_t blk_id = c->params->block_table[sd->block_table_off + (lpos >> shift)];
            uint32_t phys_row = (blk_id << shift) | (lpos & mask);
            call_kv_append(c->vt, f16_kv, k_in + (size_t)t * k_stride, k_stride,
                           v_in + (size_t)t * v_stride, v_stride, k_cache, k_hstride, k_rstride,
                           v_cache, v_hstride, v_rstride, c->same_kv_cache, 0U, nkvh, 1U, phys_row,
                           dk, dv, 0U);
        }
        return;
    }

    uint32_t ring_cap = (c->sdpa_causal_flags & 2U) ? c->sdpa_cache_cap : 0U;
    dispatch_kv_append(c->vt, wid, nw, k_in, k_stride, v_in, v_stride, k_cache, k_hstride,
                       k_rstride, v_cache, v_hstride, v_rstride, f16_kv, c->same_kv_cache, nkvh,
                       c->active_rows, c->kv_pos, dk, dv, ring_cap);
}

static void worker_sdpa_region(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const velri_resolved_region *reg = c->region;
    uint32_t w0 = 0U, w1 = 0U;
    cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
    if (w0 >= w1) {
        return;
    }
    const uint32_t dk = c->sdpa_dk;
    const uint32_t dv = c->sdpa_dv;
    const uint32_t causal_flags = c->sdpa_causal_flags;
    const uint32_t cache_cap = c->sdpa_cache_cap;
    const bool wide = c->sdpa_wide;
    const bool f16_kv = c->sdpa_f16_kv;

    const float *q = (const float *)velri_binding_cptr(&c->in_b[0]);
    uint32_t qs = (uint32_t)reg->inputs[0].strides[0];
    const void *kc = velri_binding_cptr(&c->out_b[1]);
    uint32_t khs = (uint32_t)reg->outputs[1].strides[1];
    uint32_t krs = (uint32_t)reg->outputs[1].strides[0];
    const void *vc = velri_binding_cptr(&c->out_b[2]);
    uint32_t vhs = (uint32_t)reg->outputs[2].strides[1];
    uint32_t vrs = (uint32_t)reg->outputs[2].strides[0];
    float *out = (float *)velri_binding_ptr(&c->out_b[0]);
    uint32_t os = (uint32_t)reg->outputs[0].strides[0];

    if (velri_step_is_paged_batch(c->params)) {
        const uint32_t nh = reg->raw.attr.sdpa.n_heads;
        const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
        const uint32_t shift = velri_u32_log2_pow2(c->params->kv_block_size);
        const uint32_t mask = c->params->kv_block_size - 1U;
        const uint32_t causal_bit = reg->raw.attr.sdpa.causal ? 1U : 0U;
        uint32_t w = w0;
        while (w < w1) {
            uint32_t t = w / nh;
            uint32_t h0 = w - t * nh;
            uint32_t rem_h = nh - h0;
            uint32_t cnt = (w1 - w < rem_h) ? (w1 - w) : rem_h;
            uint32_t h1 = h0 + cnt;
            uint32_t lt = 0U;
            const velri_batch_seq_desc *sd = cpu_find_paged_seq(c->params, t, &lt);
            const float *qr = q + (size_t)t * qs;
            float *orow = out + (size_t)t * os;
            if (f16_kv) {
                void (*fn) CPU_SIG_ATTN_PAGED(uint16_t) =
                    wide ? c->vt->attention_paged_wide_f16kv : c->vt->attention_paged_small_f16kv;
                fn(qr, (const uint16_t *)kc, khs, krs, (const uint16_t *)vc, vhs, vrs, orow,
                   c->params->block_table, sd->block_table_off, sd->kv_len, lt, sd->seq_len, shift,
                   mask, h0, h1, nh, nkvh, dk, dv, c->attn_scale,
                   reg->raw.attr.sdpa.sliding_window, causal_bit);
            } else {
                void (*fn) CPU_SIG_ATTN_PAGED(float) =
                    wide ? c->vt->attention_paged_wide_f32 : c->vt->attention_paged_small_f32;
                fn(qr, (const float *)kc, khs, krs, (const float *)vc, vhs, vrs, orow,
                   c->params->block_table, sd->block_table_off, sd->kv_len, lt, sd->seq_len, shift,
                   mask, h0, h1, nh, nkvh, dk, dv, c->attn_scale,
                   reg->raw.attr.sdpa.sliding_window, causal_bit);
            }
            w += cnt;
        }
        return;
    }

    if (reg->raw.attr.sdpa.sparse_block_size > 0U) {
        const int32_t *sb = (reg->num_inputs > 5U && reg->input_present[5])
                                ? (const int32_t *)velri_binding_cptr(&c->in_b[5])
                                : nullptr;
        uint32_t sb_stride = sb ? (uint32_t)reg->inputs[5].strides[0] : 0U;
        uint32_t k_blocks = sb ? (uint32_t)reg->inputs[5].dims[1] : 0U;
        uint32_t block_size = reg->raw.attr.sdpa.sparse_block_size;
        uint32_t keep_tail = reg->raw.attr.sdpa.sparse_keep_tail ? 1U : 0U;
        if (f16_kv) {
            void (*fn) CPU_SIG_ATTN_SPARSE(uint16_t) =
                wide ? c->vt->attention_sparse_wide_f16kv : c->vt->attention_sparse_small_f16kv;
            fn(q, qs, (const uint16_t *)kc, khs, krs, (const uint16_t *)vc, vhs, vrs, sb,
               sb_stride, k_blocks, block_size, keep_tail, out, os, w0, w1, c->active_rows,
               reg->raw.attr.sdpa.n_heads, reg->raw.attr.sdpa.n_kv_heads, dk, dv, c->kv_pos,
               c->attn_scale, reg->raw.attr.sdpa.sliding_window, causal_flags, cache_cap);
        } else {
            void (*fn) CPU_SIG_ATTN_SPARSE(float) =
                wide ? c->vt->attention_sparse_wide_f32 : c->vt->attention_sparse_small_f32;
            fn(q, qs, (const float *)kc, khs, krs, (const float *)vc, vhs, vrs, sb, sb_stride,
               k_blocks, block_size, keep_tail, out, os, w0, w1, c->active_rows,
               reg->raw.attr.sdpa.n_heads, reg->raw.attr.sdpa.n_kv_heads, dk, dv, c->kv_pos,
               c->attn_scale, reg->raw.attr.sdpa.sliding_window, causal_flags, cache_cap);
        }
        return;
    }

    if (f16_kv) {
        void (*fn) CPU_SIG_ATTN(uint16_t) =
            wide ? c->vt->attention_wide_f16kv : c->vt->attention_small_f16kv;
        fn(q, qs, (const uint16_t *)kc, khs, krs, (const uint16_t *)vc, vhs, vrs, out, os, w0, w1,
           c->active_rows, reg->raw.attr.sdpa.n_heads, reg->raw.attr.sdpa.n_kv_heads, dk, dv,
           c->kv_pos, c->attn_scale, reg->raw.attr.sdpa.sliding_window, causal_flags, cache_cap);
    } else {
        void (*fn) CPU_SIG_ATTN(float) =
            wide ? c->vt->attention_wide_f32 : c->vt->attention_small_f32;
        fn(q, qs, (const float *)kc, khs, krs, (const float *)vc, vhs, vrs, out, os, w0, w1,
           c->active_rows, reg->raw.attr.sdpa.n_heads, reg->raw.attr.sdpa.n_kv_heads, dk, dv,
           c->kv_pos, c->attn_scale, reg->raw.attr.sdpa.sliding_window, causal_flags, cache_cap);
    }
}

typedef struct {
    const cpu_dispatch_ctx *base;
    float *partials;
    uint32_t partial_stride;
    uint32_t n_splits;
    uint32_t dk;
    uint32_t dv;
    uint32_t causal_flags;
    uint32_t cache_cap;
    bool wide;
    bool f16_kv;
} cpu_splitkv_ctx;

static void cpu_sdpa_splitkv_worker(void *vctx, size_t task_id, size_t num_tasks) {
    (void)num_tasks;
    const cpu_splitkv_ctx *s = (const cpu_splitkv_ctx *)vctx;
    const cpu_dispatch_ctx *c = s->base;
    const velri_resolved_region *reg = c->region;
    uint32_t t0 = (uint32_t)task_id;
    uint32_t t1 = t0 + 1U;

    const float *q = (const float *)velri_binding_cptr(&c->in_b[0]);
    uint32_t qs = (uint32_t)reg->inputs[0].strides[0];
    const void *kc = velri_binding_cptr(&c->out_b[1]);
    uint32_t khs = (uint32_t)reg->outputs[1].strides[1];
    uint32_t krs = (uint32_t)reg->outputs[1].strides[0];
    const void *vc = velri_binding_cptr(&c->out_b[2]);
    uint32_t vhs = (uint32_t)reg->outputs[2].strides[1];
    uint32_t vrs = (uint32_t)reg->outputs[2].strides[0];

    if (s->f16_kv) {
        void (*fn) CPU_SIG_ATTN_SPLITKV(uint16_t) =
            s->wide ? c->vt->attention_splitkv_wide_f16kv : c->vt->attention_splitkv_small_f16kv;
        fn(q, qs, (const uint16_t *)kc, khs, krs, (const uint16_t *)vc, vhs, vrs, s->partials,
           s->partial_stride, t0, t1, s->n_splits, c->active_rows, reg->raw.attr.sdpa.n_heads,
           reg->raw.attr.sdpa.n_kv_heads, s->dk, s->dv, c->kv_pos, c->attn_scale,
           reg->raw.attr.sdpa.sliding_window, s->causal_flags, s->cache_cap);
    } else {
        void (*fn) CPU_SIG_ATTN_SPLITKV(float) =
            s->wide ? c->vt->attention_splitkv_wide_f32 : c->vt->attention_splitkv_small_f32;
        fn(q, qs, (const float *)kc, khs, krs, (const float *)vc, vhs, vrs, s->partials,
           s->partial_stride, t0, t1, s->n_splits, c->active_rows, reg->raw.attr.sdpa.n_heads,
           reg->raw.attr.sdpa.n_kv_heads, s->dk, s->dv, c->kv_pos, c->attn_scale,
           reg->raw.attr.sdpa.sliding_window, s->causal_flags, s->cache_cap);
    }
}

static void cpu_sdpa_splitkv_reduce_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_splitkv_ctx *s = (const cpu_splitkv_ctx *)vctx;
    const cpu_dispatch_ctx *c = s->base;
    const velri_resolved_region *reg = c->region;
    uint32_t w0 = 0U, w1 = 0U;
    cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
    if (w0 >= w1) {
        return;
    }
    c->vt->attention_splitkv_reduce_f32(s->partials, s->partial_stride,
                                        (float *)velri_binding_ptr(&c->out_b[0]),
                                        (uint32_t)reg->outputs[0].strides[0], w0, w1, s->n_splits,
                                        c->active_rows, s->dv);
}

/* ---- 2-Pass Parallel Large-Vocab Single-Row Softmax Workers ---- */

typedef struct {
    const cpu_kernel_vtable *vt;
    const float *x;
    float *y;
    uint32_t cols;
    float *chunk_max;
    float *chunk_sum;
    float global_max;
    float inv_sum;
} cpu_softmax_par_ctx;

static void cpu_softmax_stats_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_softmax_par_ctx *c = (const cpu_softmax_par_ctx *)vctx;
    uint32_t c0 = 0U, c1 = 0U;
    cpu_split_1d(c->cols, wid, nw, &c0, &c1);
    if (c0 < c1) {
        c->vt->softmax_chunk_stats_f32(c->x, c0, c1, &c->chunk_max[wid], &c->chunk_sum[wid]);
    } else {
        c->chunk_max[wid] = kCpuNegInfSentinel;
        c->chunk_sum[wid] = 0.0f;
    }
}

static void cpu_softmax_norm_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_softmax_par_ctx *c = (const cpu_softmax_par_ctx *)vctx;
    uint32_t c0 = 0U, c1 = 0U;
    cpu_split_1d(c->cols, wid, nw, &c0, &c1);
    if (c0 < c1) {
        c->vt->softmax_chunk_norm_f32(c->x, c->y, c0, c1, c->global_max, c->inv_sum);
    }
}

/* ---- Per-Category Workers ---- */

static void worker_custom(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const velri_resolved_op *op = c->op;
    const velri_ext_host_provider_v1 *prov = c->custom_prov;
    if (!prov || !prov->exec) {
        return;
    }
    velri_ext_host_exec_ctx hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.op = op;
    hctx.active_rows = c->active_rows;
    hctx.host_isa_mask = c->host_isa_mask;
    hctx.user_data = op->ext_op->user_data;
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (op->input_present[i]) {
            hctx.inputs[i] = velri_binding_cptr(&c->in_b[i]);
        }
    }
    for (uint32_t o = 0U; o < op->num_outputs; ++o) {
        hctx.outputs[o] = velri_binding_ptr(&c->out_b[o]);
    }
    prov->exec(&hctx, wid, nw);
}

/* Exact, monotonically-snapped linearized (panel, row) 2D work partitioner.
 * Eliminates load imbalance whenever `panels % nw != 0` (e.g. M=1600 -> 25 panels, M=6400 -> 100
 * panels, M=11008 -> 172 panels) AND utilizes all cores with full NR-wide panels even when
 * `panels < nw`, while collapsing cleanly to pure full panels whenever `panels % nw == 0`. */
typedef struct {
    uint64_t lead_p;
    uint32_t lead_r0, lead_r1;
    uint64_t mid_p0, mid_p1;
    uint64_t trail_p;
    uint32_t trail_r0, trail_r1;
} cpu_panel_row_plan;

static inline uint64_t cpu_snap_panel_row(uint64_t u, uint64_t total_units, uint32_t rows,
                                          uint32_t rb, uint32_t min_r) {
    if (u == 0ULL) return 0ULL;
    if (u >= total_units) return total_units;
    const uint64_t r64 = (uint64_t)rows;
    const uint64_t p = u / r64;
    const uint32_t r = (uint32_t)(u % r64);
    uint64_t rs64 = (((uint64_t)r + (uint64_t)(rb >> 1U)) / (uint64_t)rb) * (uint64_t)rb;
    uint32_t rs = (rs64 > r64) ? rows : (uint32_t)rs64;
    if (rs < min_r) {
        rs = 0U;
    } else if (rs > rows - min_r) {
        rs = rows;
    }
    return p * r64 + (uint64_t)rs;
}

static bool cpu_split_2d_panel_rows(uint64_t panels, uint32_t rows, uint32_t row_block, size_t wid,
                                    size_t nw, cpu_panel_row_plan *out) {
    memset(out, 0, sizeof(*out));
    if (panels == 0ULL || rows < 24U || nw < 2U) {
        return false;
    }
    const uint32_t rb = (row_block > 0U) ? row_block : 1U;
    const uint64_t total_units = panels * (uint64_t)rows;
    const uint64_t nw64 = (uint64_t)nw;
    uint32_t min_r = (rows >= rb * 4U) ? (rb * 2U) : rb;
    if (total_units / nw64 < (uint64_t)min_r) {
        min_r = rb;
    }
    const uint64_t w64 = (uint64_t)wid;
    const uint64_t q = total_units / nw64;
    const uint64_t rem = total_units % nw64;
    const uint64_t u0 = w64 * q + (w64 < rem ? w64 : rem);
    const uint64_t u1 = u0 + q + (w64 < rem ? 1ULL : 0ULL);
    const uint64_t s0 = cpu_snap_panel_row(u0, total_units, rows, rb, min_r);
    const uint64_t s1 = cpu_snap_panel_row(u1, total_units, rows, rb, min_r);
    if (s0 >= s1) {
        return true; /* Valid empty slice (worker has 0 units). */
    }
    const uint64_t r64 = (uint64_t)rows;
    const uint64_t p0 = s0 / r64;
    const uint32_t r0 = (uint32_t)(s0 % r64);
    const uint64_t p1 = s1 / r64;
    const uint32_t r1 = (uint32_t)(s1 % r64);
    if (p0 == p1) {
        out->lead_p = p0;
        out->lead_r0 = r0;
        out->lead_r1 = r1;
        return true;
    }
    uint64_t mp0 = p0;
    if (r0 > 0U) {
        out->lead_p = p0;
        out->lead_r0 = r0;
        out->lead_r1 = rows;
        mp0 = p0 + 1ULL;
    }
    out->mid_p0 = mp0;
    out->mid_p1 = p1;
    if (r1 > 0U) {
        out->trail_p = p1;
        out->trail_r0 = 0U;
        out->trail_r1 = r1;
    }
    return true;
}

static inline void cpu_exec_linear_rect(const velri_backend_device *dev, velri_linear_mode mode,
                                        const void *x, uint32_t xs, const void *w, uint32_t ws,
                                        bool packed_w8a8, const void *bias, const float *xsc,
                                        const float *wsc, uint32_t flags, void *y, uint32_t ys,
                                        uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1,
                                        uint32_t k, const uint32_t *pre_corr, uint8_t *scratch) {
    if (r0 >= r1 || c0 >= c1) return;
    const cpu_kernel_vtable *vt = dev->vt;
    const velri_w8a8_kernel *w8a8 = dev->w8a8;
    switch (mode) {
    case VELRI_LIN_F32:
        vt->linear_f32((const float *)x, xs, (const float *)w, ws, (const float *)bias, flags,
                       (float *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_F16_F32:
        vt->linear_f16_f32((const uint16_t *)x, xs, (const uint16_t *)w, ws, (const float *)bias,
                           flags, (float *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_BF16_F32:
        vt->linear_bf16_f32((const uint16_t *)x, xs, (const uint16_t *)w, ws, (const float *)bias,
                            flags, (float *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_F32X_F16W:
        vt->linear_f32x_f16w((const float *)x, xs, (const uint16_t *)w, ws, (const float *)bias,
                             flags, (float *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_F32X_BF16W:
        vt->linear_f32x_bf16w((const float *)x, xs, (const uint16_t *)w, ws, (const float *)bias,
                              flags, (float *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_F64:
        vt->linear_f64((const double *)x, xs, (const double *)w, ws, (const double *)bias, flags,
                       (double *)y, ys, r0, r1, c0, c1, k, scratch);
        break;
    case VELRI_LIN_W8A8_F32: {
        bool direct = (flags & CPU_W8A8_DIRECT_ORDER) != 0U;
        w8a8->run((const int8_t *)x, xs, (const int8_t *)w, ws, packed_w8a8, (const float *)bias,
                  xsc, wsc, (float *)y, ys, r0, r1, c0, c1, k, direct, pre_corr, scratch);
        break;
    }
    case VELRI_LIN_UNSUPPORTED:
    default:
        break;
    }
}

static void worker_linear(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const velri_resolved_op *op = c->op;
    uint32_t rows = c->active_rows;
    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];

    const void *x = velri_binding_cptr(&c->in_b[0]);
    const void *w = velri_binding_cptr(&c->in_b[1]);
    const void *bias =
        (op->num_inputs > 2U && op->input_present[2]) ? velri_binding_cptr(&c->in_b[2]) : nullptr;
    const float *xsc = (op->num_inputs > 3U && op->input_present[3])
                           ? (const float *)velri_binding_cptr(&c->in_b[3])
                           : nullptr;
    const float *wsc = (op->num_inputs > 4U && op->input_present[4])
                           ? (const float *)velri_binding_cptr(&c->in_b[4])
                           : nullptr;
    void *y = velri_binding_ptr(&c->out_b[0]);
    uint32_t flags = c->linear_flags;
    bool needs_scratch = (c->linear_mode == VELRI_LIN_W8A8_F32) || (rows >= CPU_GEMV_ROW_THRESHOLD);
    uint8_t *scratch = needs_scratch ? (uint8_t *)velri_pool_tls_scratch() : nullptr;

    const uint64_t rb = (uint64_t)c->dev->gemm_mr;
    const uint64_t want_nr = (c->linear_mode == VELRI_LIN_F64) ? (uint64_t)c->dev->gemm_nr_f64
                                                               : (uint64_t)c->dev->gemm_nr_f32;
    const uint64_t panel_w =
        (c->linear_mode == VELRI_LIN_W8A8_F32 && c->w8a8) ? (uint64_t)c->w8a8->nr : want_nr;

    if (nw > 1U && rows >= 24U && (flags & CPU_W8A8_DIRECT_ORDER) == 0U && panel_w > 0ULL) {
        uint64_t panels = ((uint64_t)m + panel_w - 1ULL) / panel_w;
        cpu_panel_row_plan plan;
        if (cpu_split_2d_panel_rows(panels, rows, c->dev->gemm_mr, wid, nw, &plan)) {
            if (plan.lead_r0 < plan.lead_r1) {
                uint32_t lc0 = (uint32_t)(plan.lead_p * panel_w);
                uint64_t lc1_64 = (plan.lead_p + 1ULL) * panel_w;
                uint32_t lc1 = (uint32_t)(lc1_64 > m ? m : lc1_64);
                cpu_exec_linear_rect(c->dev, c->linear_mode, x, xs, w, ws, c->packed_w8a8, bias,
                                     xsc, wsc, flags, y, ys, plan.lead_r0, plan.lead_r1, lc0, lc1,
                                     k, c->w8a8_pre_corr, scratch);
            }
            if (plan.mid_p0 < plan.mid_p1) {
                uint32_t mc0 = (uint32_t)(plan.mid_p0 * panel_w);
                uint64_t mc1_64 = plan.mid_p1 * panel_w;
                uint32_t mc1 = (uint32_t)(mc1_64 > m ? m : mc1_64);
                cpu_exec_linear_rect(c->dev, c->linear_mode, x, xs, w, ws, c->packed_w8a8, bias,
                                     xsc, wsc, flags, y, ys, 0U, rows, mc0, mc1, k,
                                     c->w8a8_pre_corr, scratch);
            }
            if (plan.trail_r0 < plan.trail_r1) {
                uint32_t tc0 = (uint32_t)(plan.trail_p * panel_w);
                uint64_t tc1_64 = (plan.trail_p + 1ULL) * panel_w;
                uint32_t tc1 = (uint32_t)(tc1_64 > m ? m : tc1_64);
                cpu_exec_linear_rect(c->dev, c->linear_mode, x, xs, w, ws, c->packed_w8a8, bias,
                                     xsc, wsc, flags, y, ys, plan.trail_r0, plan.trail_r1, tc0,
                                     tc1, k, c->w8a8_pre_corr, scratch);
            }
            return;
        }
    }

    uint32_t r0 = 0U, r1 = rows, c0 = 0U, c1 = m;
    const uint64_t col_med =
        (want_nr < (uint64_t)CPU_GEMM_COL_ALIGN_MED) ? want_nr : (uint64_t)CPU_GEMM_COL_ALIGN_MED;
    uint64_t col_min = (c->linear_mode == VELRI_LIN_W8A8_F32 && c->w8a8) ? (uint64_t)c->w8a8->nr
                                                                         : col_med;
    if (rows >= CPU_GEMV_ROW_THRESHOLD && (uint64_t)m < (uint64_t)nw * col_min &&
        (uint64_t)rows >= (uint64_t)nw * rb) {
        uint64_t panels = (uint64_t)m / col_min;
        uint64_t nc = 1ULL;
        if ((uint64_t)m % col_min == 0ULL && panels >= 2ULL) {
            for (uint64_t g = panels; g >= 2ULL; --g) {
                if ((uint64_t)nw % g == 0ULL && panels % g == 0ULL) {
                    uint64_t nr = (uint64_t)nw / g;
                    if ((uint64_t)rows >= nr * rb) {
                        nc = g;
                        break;
                    }
                }
            }
        }
        if (nc > 1ULL) {
            uint64_t nr = (uint64_t)nw / nc;
            uint64_t cid = (uint64_t)wid / nr;
            uint64_t rid = (uint64_t)wid % nr;
            uint64_t p_per_c = panels / nc;
            c0 = (uint32_t)(cid * p_per_c * col_min);
            c1 = (uint32_t)((cid + 1ULL) * p_per_c * col_min);
            uint64_t br0 = (((uint64_t)rows * rid) / nr);
            uint64_t br1 = (((uint64_t)rows * (rid + 1ULL)) / nr);
            if (rid > 0ULL) br0 = (br0 / rb) * rb;
            if (rid + 1ULL < nr) br1 = (br1 / rb) * rb;
            if (br0 >= br1) return;
            r0 = (uint32_t)br0;
            r1 = (uint32_t)br1;
        } else {
            uint64_t rblocks = ((uint64_t)rows + rb - 1ULL) / rb;
            uint64_t br0 = ((rblocks * (uint64_t)wid) / (uint64_t)nw) * rb;
            uint64_t br1 = ((rblocks * (uint64_t)(wid + 1U)) / (uint64_t)nw) * rb;
            if (br1 > rows) br1 = rows;
            if (br0 >= br1) return;
            r0 = (uint32_t)br0;
            r1 = (uint32_t)br1;
        }
    } else {
        uint64_t align = (uint64_t)CPU_GEMM_COL_ALIGN_SMALL;
        if (c->linear_mode == VELRI_LIN_W8A8_F32 && c->w8a8) {
            uint64_t pnr = (uint64_t)c->w8a8->nr;
            if ((uint64_t)m >= (uint64_t)nw * pnr) {
                align = pnr;
            } else if ((uint64_t)m >= (uint64_t)nw * (uint64_t)CPU_GEMM_COL_ALIGN_MED) {
                align = (uint64_t)CPU_GEMM_COL_ALIGN_MED;
            }
        } else if (rows >= CPU_GEMV_ROW_THRESHOLD) {
            if ((uint64_t)m >= (uint64_t)nw * want_nr) align = want_nr;
            else if ((uint64_t)m >= (uint64_t)nw * col_med) align = col_med;
        }
        uint64_t cblocks = ((uint64_t)m + align - 1ULL) / align;
        uint64_t bc0 = ((cblocks * (uint64_t)wid) / (uint64_t)nw) * align;
        uint64_t bc1 = ((cblocks * (uint64_t)(wid + 1U)) / (uint64_t)nw) * align;
        if (bc1 > m) bc1 = m;
        if (bc0 >= bc1) return;
        c0 = (uint32_t)bc0;
        c1 = (uint32_t)bc1;
    }

    cpu_exec_linear_rect(c->dev, c->linear_mode, x, xs, w, ws, c->packed_w8a8, bias, xsc, wsc,
                         flags, y, ys, r0, r1, c0, c1, k, c->w8a8_pre_corr, scratch);
}

static void worker_batched_matmul(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_op *op = c->op;
    uint32_t w0 = 0U, w1 = 0U;
    cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
    if (w0 >= w1) {
        return;
    }
    float sc =
        (op->raw.attr.batched_matmul.scale != 0.0f) ? op->raw.attr.batched_matmul.scale : 1.0f;
    switch (op->raw.attr.batched_matmul.layout) {
    case VELRI_BMM_PACKED_2D: {
        const float *bias = (op->num_inputs > 2U && op->input_present[2])
                                ? (const float *)velri_binding_cptr(&c->in_b[2])
                                : nullptr;
        vt->batched_linear_f32(
            (const float *)velri_binding_cptr(&c->in_b[0]), (uint32_t)op->inputs[0].strides[0],
            (const float *)velri_binding_cptr(&c->in_b[1]), (uint32_t)op->inputs[1].strides[0], bias,
            bias ? VELRI_EP_FLAG_BIAS : 0U, (float *)velri_binding_ptr(&c->out_b[0]),
            (uint32_t)op->outputs[0].strides[0], w0, w1, op->raw.attr.batched_matmul.n_heads,
            op->raw.attr.batched_matmul.n_groups, op->raw.attr.batched_matmul.in_dim,
            op->raw.attr.batched_matmul.out_dim, op->raw.attr.batched_matmul.b_transposed ? 1U : 0U,
            sc);
        break;
    }
    case VELRI_BMM_SEQ_NT: {
        uint32_t cols = op->raw.attr.batched_matmul.dynamic_kv ? c->kv_end
                                                               : op->raw.attr.batched_matmul.out_dim;
        if (cols == 0U) {
            break;
        }
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) {
            vt->bmm_seq_nt_f16kv(
                (const float *)velri_binding_cptr(&c->in_b[0]), (uint32_t)op->inputs[0].strides[0],
                (const uint16_t *)velri_binding_cptr(&c->in_b[1]),
                (uint32_t)op->inputs[1].strides[1], (uint32_t)op->inputs[1].strides[0],
                (float *)velri_binding_ptr(&c->out_b[0]), (uint32_t)op->outputs[0].strides[0],
                (uint32_t)op->outputs[0].strides[1], w0, w1, op->raw.attr.batched_matmul.n_heads,
                op->raw.attr.batched_matmul.n_groups, op->raw.attr.batched_matmul.in_dim, cols, sc);
        } else {
            vt->bmm_seq_nt_f32(
                (const float *)velri_binding_cptr(&c->in_b[0]), (uint32_t)op->inputs[0].strides[0],
                (const float *)velri_binding_cptr(&c->in_b[1]), (uint32_t)op->inputs[1].strides[1],
                (uint32_t)op->inputs[1].strides[0], (float *)velri_binding_ptr(&c->out_b[0]),
                (uint32_t)op->outputs[0].strides[0], (uint32_t)op->outputs[0].strides[1], w0, w1,
                op->raw.attr.batched_matmul.n_heads, op->raw.attr.batched_matmul.n_groups,
                op->raw.attr.batched_matmul.in_dim, cols, sc);
        }
        break;
    }
    case VELRI_BMM_SEQ_NN: {
        uint32_t inner = op->raw.attr.batched_matmul.dynamic_kv ? c->kv_end
                                                                : op->raw.attr.batched_matmul.in_dim;
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) {
            vt->bmm_seq_nn_f16kv(
                (const float *)velri_binding_cptr(&c->in_b[0]), (uint32_t)op->inputs[0].strides[0],
                (uint32_t)op->inputs[0].strides[1],
                (const uint16_t *)velri_binding_cptr(&c->in_b[1]),
                (uint32_t)op->inputs[1].strides[1], (uint32_t)op->inputs[1].strides[0],
                (float *)velri_binding_ptr(&c->out_b[0]), (uint32_t)op->outputs[0].strides[0], w0,
                w1, op->raw.attr.batched_matmul.n_heads, op->raw.attr.batched_matmul.n_groups,
                inner, op->raw.attr.batched_matmul.out_dim, sc);
        } else {
            vt->bmm_seq_nn_f32(
                (const float *)velri_binding_cptr(&c->in_b[0]), (uint32_t)op->inputs[0].strides[0],
                (uint32_t)op->inputs[0].strides[1], (const float *)velri_binding_cptr(&c->in_b[1]),
                (uint32_t)op->inputs[1].strides[1], (uint32_t)op->inputs[1].strides[0],
                (float *)velri_binding_ptr(&c->out_b[0]), (uint32_t)op->outputs[0].strides[0], w0,
                w1, op->raw.attr.batched_matmul.n_heads, op->raw.attr.batched_matmul.n_groups,
                inner, op->raw.attr.batched_matmul.out_dim, sc);
        }
        break;
    }
    }
}

static inline void call_rmsnorm(const cpu_kernel_vtable *vt, velri_dtype dt, const void *x,
                                uint32_t xs, const void *w, uint32_t has_w, void *y, uint32_t ys,
                                uint32_t r0, uint32_t r1, uint32_t dim, float eps, uint32_t uo) {
    if (dt == VELRI_DTYPE_F32) {
        vt->rmsnorm_f32((const float *)x, xs, (const float *)w, has_w, (float *)y, ys, r0, r1, dim,
                        eps, uo);
    } else if (dt == VELRI_DTYPE_BF16) {
        vt->rmsnorm_bf16((const uint16_t *)x, xs, (const uint16_t *)w, has_w, (uint16_t *)y, ys, r0,
                         r1, dim, eps, uo);
    } else {
        vt->rmsnorm_f16((const uint16_t *)x, xs, (const uint16_t *)w, has_w, (uint16_t *)y, ys, r0,
                        r1, dim, eps, uo);
    }
}

static inline void call_rope(const cpu_kernel_vtable *vt, velri_dtype dt, const void *x,
                             uint32_t tsx, uint32_t hsx, const float *ct, const float *st, void *y,
                             uint32_t tsy, uint32_t hsy, uint32_t t0, uint32_t t1, uint32_t nh,
                             uint32_t hd, uint32_t rd, uint32_t pos, uint32_t mode,
                             uint32_t pairs) {
    if (dt == VELRI_DTYPE_F32) {
        vt->rope_f32((const float *)x, tsx, hsx, ct, st, (float *)y, tsy, hsy, t0, t1, nh, hd, rd,
                     pos, mode, pairs);
    } else {
        vt->rope_bf16((const uint16_t *)x, tsx, hsx, ct, st, (uint16_t *)y, tsy, hsy, t0, t1, nh, hd,
                      rd, pos, mode, pairs);
    }
}

static void worker_norm_rope(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_op *op = c->op;
    uint32_t r0 = 0U, r1 = 0U;
    cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
    if (r0 >= r1) {
        return;
    }

    switch (op->kind) {
    case VELRI_OP_RMSNORM: {
        const bool is_3d = (op->inputs[0].rank == 3U);
        const uint32_t num_groups =
            (!is_3d && op->raw.attr.rmsnorm.num_groups > 1U) ? op->raw.attr.rmsnorm.num_groups : 1U;
        const velri_dtype dt = op->inputs[0].dtype;
        const uint32_t dim = is_3d ? (uint32_t)op->inputs[0].dims[2]
                                   : (uint32_t)(op->inputs[0].dims[1] / num_groups);
        const uint32_t nh = is_3d ? (uint32_t)op->inputs[0].dims[1] : num_groups;
        const size_t xs0 = op->inputs[0].strides[0], ys0 = op->outputs[0].strides[0];
        const size_t xs1 = is_3d ? op->inputs[0].strides[1] : (num_groups > 1U ? (size_t)dim : xs0);
        const size_t ys1 = is_3d ? op->outputs[0].strides[1] : (num_groups > 1U ? (size_t)dim : ys0);
        const void *x = velri_binding_cptr(&c->in_b[0]);
        const void *w = (op->num_inputs > 1U && op->input_present[1])
                            ? velri_binding_cptr(&c->in_b[1])
                            : nullptr;
        void *y = velri_binding_ptr(&c->out_b[0]);
        uint32_t has_w = w ? 1U : 0U;
        const bool w_per_group =
            w && (num_groups > 1U) && (op->inputs[1].dims[0] == op->inputs[0].dims[1]);
        const bool flat_ok = !w_per_group &&
                             ((!is_3d && num_groups == 1U) ||
                              (xs0 == (size_t)nh * xs1 && ys0 == (size_t)nh * ys1));
        uint32_t uo = op->raw.attr.rmsnorm.unit_offset ? 1U : 0U;
        float eps = op->raw.attr.rmsnorm.eps;
        if (flat_ok) {
            call_rmsnorm(vt, dt, x, (uint32_t)xs1, w, has_w, y, (uint32_t)ys1, r0, r1, dim, eps, uo);
        } else {
            size_t eb = velri_dtype_bytes(dt);
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t t = r / nh, h = r - t * nh;
                const uint8_t *xr = (const uint8_t *)x + ((size_t)t * xs0 + (size_t)h * xs1) * eb;
                uint8_t *yr = (uint8_t *)y + ((size_t)t * ys0 + (size_t)h * ys1) * eb;
                const void *wh = w_per_group ? ((const uint8_t *)w + (size_t)h * dim * eb) : w;
                call_rmsnorm(vt, dt, xr, dim, wh, has_w, yr, dim, 0U, 1U, dim, eps, uo);
            }
        }
        break;
    }
    case VELRI_OP_LAYERNORM: {
        const float *w = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)velri_binding_cptr(&c->in_b[1])
                             : nullptr;
        const float *b = (op->num_inputs > 2U && op->input_present[2])
                             ? (const float *)velri_binding_cptr(&c->in_b[2])
                             : nullptr;
        vt->layernorm_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                          (uint32_t)op->inputs[0].strides[0], w, w ? 1U : 0U, b, b ? 1U : 0U,
                          (float *)velri_binding_ptr(&c->out_b[0]),
                          (uint32_t)op->outputs[0].strides[0], r0, r1,
                          (uint32_t)op->inputs[0].dims[1], op->raw.attr.layernorm.eps);
        break;
    }
    case VELRI_OP_ROPE: {
        const velri_dtype dt = op->inputs[0].dtype;
        const void *x = velri_binding_cptr(&c->in_b[0]);
        const float *ct = (const float *)velri_binding_cptr(&c->in_b[1]);
        const float *st = (const float *)velri_binding_cptr(&c->in_b[2]);
        void *y = velri_binding_ptr(&c->out_b[0]);
        uint32_t tsx = (uint32_t)op->inputs[0].strides[0], hsx = (uint32_t)op->inputs[0].strides[1];
        uint32_t tsy = (uint32_t)op->outputs[0].strides[0], hsy = (uint32_t)op->outputs[0].strides[1];
        uint32_t nh = (uint32_t)op->inputs[0].dims[1], hd = (uint32_t)op->inputs[0].dims[2];
        uint32_t rd = (uint32_t)op->raw.attr.rope.rotary_dim, mode = (uint32_t)op->raw.attr.rope.mode;
        const bool freq_mode = op->raw.attr.rope.freq_mode;
        if (freq_mode) {
            const uint32_t half = rd >> 1U;
            const size_t eb = velri_dtype_bytes(dt);
            const double af = (double)st[0];
            const uint32_t pos_shift = (st[1] > 0.0f) ? (uint32_t)st[1] : 0U;
            const double two_pi = 6.283185307179586476925286766559;
            enum { PAIRS_PER_TILE = 256 };
            float rc[PAIRS_PER_TILE], rs[PAIRS_PER_TILE];
            const bool is_paged = velri_step_is_paged_batch(c->params);
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t raw_pos = c->pos_offset + r;
                if (is_paged) {
                    uint32_t lt = 0U;
                    const velri_batch_seq_desc *sd = cpu_find_paged_seq(c->params, r, &lt);
                    raw_pos = sd->pos_offset + lt;
                }
                const double dp = (raw_pos >= pos_shift) ? (double)(raw_pos - pos_shift) : 0.0;
                for (uint32_t base = 0U; base < half; base += PAIRS_PER_TILE) {
                    const uint32_t pairs = half - base < PAIRS_PER_TILE ? half - base : PAIRS_PER_TILE;
                    for (uint32_t i = 0U; i < pairs; ++i) {
                        const uint32_t j = base + i;
                        double turns = dp * ((double)ct[j] + (double)ct[half + j]);
                        double frac = turns - floor(turns + 0.5);
                        double angle = frac * two_pi;
                        rc[i] = (float)(cos(angle) * af);
                        rs[i] = (float)(sin(angle) * af);
                    }
                    /* HALF pairs stay rd/2 apart. Copy the unrotated tail only on the
                     * first tile, where x and y still point to the start of the head. */
                    const uint32_t off = mode == VELRI_ROPE_HALF ? base : 2U * base;
                    call_rope(vt, dt, (const uint8_t *)x + ((size_t)r * tsx + off) * eb,
                              tsx, hsx, rc, rs, (uint8_t *)y + ((size_t)r * tsy + off) * eb,
                              tsy, hsy, 0U, 1U, nh, base == 0U ? hd : rd, rd, 0U, mode, pairs);
                }
            }
        } else if (velri_step_is_paged_batch(c->params)) {
            size_t eb = velri_dtype_bytes(dt);
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t lt = 0U;
                const velri_batch_seq_desc *sd = cpu_find_paged_seq(c->params, r, &lt);
                call_rope(vt, dt, (const uint8_t *)x + (size_t)r * tsx * eb, tsx, hsx, ct, st,
                          (uint8_t *)y + (size_t)r * tsy * eb, tsy, hsy, 0U, 1U, nh, hd, rd,
                          sd->pos_offset + lt, mode, rd / 2U);
            }
        } else {
            call_rope(vt, dt, x, tsx, hsx, ct, st, y, tsy, hsy, r0, r1, nh, hd, rd, c->pos_offset,
                      mode, rd / 2U);
        }
        break;
    }
    default:
        break;
    }
}

static void worker_elementwise(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_op *op = c->op;

    switch (op->kind) {
    case VELRI_OP_ACTIVATION: {
        uint32_t i0 = 0U, i1 = 0U;
        cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
        if (i0 >= i1) return;
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        velri_act_kind k = op->raw.attr.activation.kind;
        float lim = op->raw.attr.activation.clamp_limit;
        if (k == VELRI_ACT_SILU) vt->activation_silu_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_GELU_TANH) vt->activation_gelu_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_GELU_EXACT) vt->activation_gelu_exact_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_RELU) vt->activation_relu_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_RELU2) vt->activation_relu2_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_SIGMOID) vt->activation_sigmoid_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_SOFTPLUS) vt->activation_softplus_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_SIGNED_SQRT) vt->activation_signed_sqrt_f32(x, y, i0, i1, lim);
        else if (k == VELRI_ACT_EXP) vt->activation_exp_f32(x, y, i0, i1, lim);
        else vt->activation_identity_f32(x, y, i0, i1, lim);
        break;
    }
    case VELRI_OP_SOFTMAX: {
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        if (op->inputs[0].rank == 3U) {
            uint32_t nh = (uint32_t)op->inputs[0].dims[1];
            uint32_t cols =
                op->raw.attr.softmax.dynamic_kv ? c->kv_end : (uint32_t)op->inputs[0].dims[2];
            uint32_t w0 = 0U, w1 = 0U;
            cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
            if (w0 >= w1) return;
            size_t tsx = op->inputs[0].strides[0], hsx = op->inputs[0].strides[1];
            size_t tsy = op->outputs[0].strides[0], hsy = op->outputs[0].strides[1];
            for (uint32_t w = w0; w < w1; ++w) {
                uint32_t t = w / nh;
                uint32_t h = w - t * nh;
                vt->softmax_f32(x + (size_t)t * tsx + (size_t)h * hsx, (uint32_t)hsx,
                                y + (size_t)t * tsy + (size_t)h * hsy, (uint32_t)hsy, 0U, 1U, cols);
            }
        } else {
            uint32_t r0 = 0U, r1 = 0U;
            cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
            if (r0 >= r1) return;
            vt->softmax_f32(x, (uint32_t)op->inputs[0].strides[0], y,
                            (uint32_t)op->outputs[0].strides[0], r0, r1,
                            (uint32_t)op->inputs[0].dims[1]);
        }
        break;
    }
    case VELRI_OP_MASK: {
        uint32_t t0 = 0U, t1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &t0, &t1);
        if (t0 >= t1) return;
        uint32_t causal_flags =
            (op->raw.attr.mask.causal ? 1U : 0U) | (op->raw.attr.mask.ring_kv ? 2U : 0U);
        const int32_t *sb =
            (op->raw.attr.mask.sparse_block_size > 0U && op->num_inputs > 1U &&
             op->input_present[1])
                ? (const int32_t *)velri_binding_cptr(&c->in_b[1])
                : nullptr;
        uint32_t sb_stride = sb ? (uint32_t)op->inputs[1].strides[0] : 0U;
        uint32_t k_blocks = sb ? (uint32_t)op->inputs[1].dims[1] : 0U;
        vt->mask_scores_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                            (uint32_t)op->inputs[0].strides[0], (uint32_t)op->inputs[0].strides[1],
                            sb, sb_stride, k_blocks, op->raw.attr.mask.sparse_block_size,
                            op->raw.attr.mask.sparse_keep_tail ? 1U : 0U,
                            (float *)velri_binding_ptr(&c->out_b[0]),
                            (uint32_t)op->outputs[0].strides[0],
                            (uint32_t)op->outputs[0].strides[1], t0, t1,
                            (uint32_t)op->inputs[0].dims[1], c->kv_pos, c->kv_end,
                            c->kv_pos + c->active_rows, op->raw.attr.mask.sliding_window,
                            causal_flags);
        break;
    }
    case VELRI_OP_VEC_AXPBY: {
        uint32_t i0 = 0U, i1 = 0U;
        cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
        if (i0 >= i1) return;
        const float *a = (const float *)velri_binding_cptr(&c->in_b[0]);
        const float *b = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)velri_binding_cptr(&c->in_b[1])
                             : a;
        vt->vec_axpby_f32(op->raw.attr.axpby.alpha, a, op->raw.attr.axpby.beta, b,
                          (float *)velri_binding_ptr(&c->out_b[0]), i0, i1);
        break;
    }
    case VELRI_OP_VEC_MUL: {
        uint32_t i0 = 0U, i1 = 0U;
        cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
        if (i0 >= i1) return;
        vt->vec_mul_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                        (const float *)velri_binding_cptr(&c->in_b[1]),
                        (float *)velri_binding_ptr(&c->out_b[0]), i0, i1);
        break;
    }
    case VELRI_OP_FWHT: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        uint32_t suh_mode = velri_op_fwht_suh_mode(op);
        const uint8_t *suh = (suh_mode != VELRI_FWHT_SUH_NONE)
                                 ? (const uint8_t *)velri_binding_cptr(&c->in_b[1])
                                 : (const uint8_t *)x;
        vt->fwht_f32(x, (uint32_t)op->inputs[0].strides[0], (uint32_t)op->inputs[0].dims[1], suh,
                     suh_mode, (float *)velri_binding_ptr(&c->out_b[0]),
                     (uint32_t)op->outputs[0].strides[0], (uint32_t)op->outputs[0].dims[1], r0, r1,
                     (uint32_t)op->raw.attr.fwht.block_size, op->raw.attr.fwht.inverse ? 1U : 0U,
                     c->dct_table);
        break;
    }
    case VELRI_OP_QUANTIZE_ROW: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        vt->quantize_row_f32_i8((const float *)velri_binding_cptr(&c->in_b[0]),
                                (uint32_t)op->inputs[0].strides[0],
                                (int8_t *)velri_binding_ptr(&c->out_b[0]),
                                (uint32_t)op->outputs[0].strides[0],
                                (float *)velri_binding_ptr(&c->out_b[1]), r0, r1,
                                (uint32_t)op->inputs[0].dims[1]);
        break;
    }
    default:
        break;
    }
}

static inline void call_embedding(const cpu_kernel_vtable *vt, velri_dtype dt, const void *table,
                                  uint32_t ts, const int32_t *ids, uint32_t has_ids, uint32_t vocab,
                                  uint32_t pos, float *out, uint32_t os, uint32_t r0, uint32_t r1,
                                  uint32_t dim) {
    if (dt == VELRI_DTYPE_F16) {
        vt->embedding_f16_f32((const uint16_t *)table, ts, ids, has_ids, vocab, pos, out, os, r0,
                              r1, dim);
    } else if (dt == VELRI_DTYPE_BF16) {
        vt->embedding_bf16_f32((const uint16_t *)table, ts, ids, has_ids, vocab, pos, out, os, r0,
                               r1, dim);
    } else {
        vt->embedding_f32((const float *)table, ts, ids, has_ids, vocab, pos, out, os, r0, r1, dim);
    }
}

static void worker_gather_slice(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_op *op = c->op;

    switch (op->kind) {
    case VELRI_OP_GATHER: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        velri_dtype dt = op->inputs[0].dtype;
        bool has_ids = velri_op_gather_has_indices(op);
        const int32_t *ids = has_ids ? (const int32_t *)velri_binding_cptr(&c->in_b[1]) : nullptr;
        const void *table = velri_binding_cptr(&c->in_b[0]);
        uint32_t ts = (uint32_t)op->inputs[0].strides[0];
        uint32_t vocab = (uint32_t)op->inputs[0].dims[0];
        float *out = (float *)velri_binding_ptr(&c->out_b[0]);
        uint32_t os = (uint32_t)op->outputs[0].strides[0];
        uint32_t dim = (uint32_t)op->outputs[0].dims[1];
        if (!has_ids && velri_step_is_paged_batch(c->params)) {
            for (uint32_t r = r0; r < r1; ++r) {
                uint32_t lt = 0U;
                const velri_batch_seq_desc *sd = cpu_find_paged_seq(c->params, r, &lt);
                call_embedding(vt, dt, table, ts, nullptr, 0U, vocab, sd->pos_offset + lt,
                               out + (size_t)r * os, os, 0U, 1U, dim);
            }
        } else {
            call_embedding(vt, dt, table, ts, ids, has_ids ? 1U : 0U, vocab, c->pos_offset, out,
                           os, r0, r1, dim);
        }
        break;
    }
    case VELRI_OP_SLICE_READ: {
        if (wid != 0U) return;
        uint32_t src_row = op->raw.attr.slice_read.from_end
                               ? (c->active_rows - 1U - (uint32_t)op->raw.attr.slice_read.row_offset)
                               : (uint32_t)op->raw.attr.slice_read.row_offset;
        vt->copy_last_row_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                              (uint32_t)op->inputs[0].strides[0],
                              (float *)velri_binding_ptr(&c->out_b[0]), src_row,
                              (uint32_t)op->inputs[0].dims[1]);
        break;
    }
    case VELRI_OP_SLICE_WRITE: {
        uint32_t d = (uint32_t)op->outputs[0].dims[2];
        uint32_t nkvh = (uint32_t)op->outputs[0].dims[1];
        uint32_t s_stride = (uint32_t)op->inputs[0].strides[0];
        uint32_t hs = (uint32_t)op->outputs[0].strides[1];
        uint32_t rs = (uint32_t)op->outputs[0].strides[0];
        uint32_t sdiv = op->raw.attr.slice_write.stride_div;
        bool f16_kv = (op->outputs[0].dtype == VELRI_DTYPE_F16);
        const float *src = (const float *)velri_binding_cptr(&c->in_b[0]);
        void *dst = velri_binding_ptr(&c->out_b[0]);
        if (sdiv > 1U) {
            if (wid != 0U) {
                break;
            }
            uint32_t cap = (uint32_t)op->outputs[0].dims[0];
            for (uint32_t t = 0U; t < c->active_rows; ++t) {
                uint64_t pos = (uint64_t)c->kv_pos + (uint64_t)t;
                if ((pos % (uint64_t)sdiv) != (uint64_t)(sdiv - 1U)) {
                    continue;
                }
                uint64_t slot = pos / (uint64_t)sdiv;
                if (slot >= (uint64_t)cap) {
                    continue;
                }
                const float *st = src + (uint64_t)t * (uint64_t)s_stride;
                dispatch_kv_append(vt, 0U, 1U, st, s_stride, st, s_stride, dst, hs, rs, dst, hs, rs,
                                   f16_kv, 1U, nkvh, 1U, (uint32_t)slot, d, d, 0U);
            }
            break;
        }
        uint32_t ring_cap =
            op->raw.attr.slice_write.ring_wrap ? (uint32_t)op->outputs[0].dims[0] : 0U;
        dispatch_kv_append(vt, wid, nw, src, s_stride, src, s_stride, dst, hs, rs, dst, hs, rs,
                           f16_kv, 1U, nkvh, c->active_rows, c->kv_pos, d, d, ring_cap);
        break;
    }
    default:
        break;
    }
}

static void worker_fused_region(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_region *reg = c->region;
    switch (reg->kind) {
    case VELRI_REGION_ADD_RMSNORM: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        float *res = (float *)velri_binding_ptr(&c->out_b[0]);
        const float *delta = (const float *)velri_binding_cptr(&c->in_b[1]);
        const float *w = (reg->num_inputs > 2U && reg->input_present[2])
                             ? (const float *)velri_binding_cptr(&c->in_b[2])
                             : nullptr;
        float *y = (float *)velri_binding_ptr(&c->out_b[1]);
        uint32_t dim = (uint32_t)reg->inputs[0].dims[1];
        uint32_t rs = (uint32_t)reg->inputs[0].strides[0];
        uint32_t ds = (uint32_t)reg->inputs[1].strides[0];
        uint32_t ys = (uint32_t)reg->outputs[1].strides[0];
        float eps = reg->raw.attr.add_rmsnorm.eps;
        uint32_t uoff = reg->raw.attr.add_rmsnorm.unit_offset ? 1U : 0U;
        if (reg->raw.attr.add_rmsnorm.quantize_out) {
            vt->add_rms_quant_f32(res, rs, delta, ds, w, w ? 1U : 0U, y, ys,
                                  (int8_t *)velri_binding_ptr(&c->out_b[2]),
                                  (uint32_t)reg->outputs[2].strides[0],
                                  (float *)velri_binding_ptr(&c->out_b[3]), r0, r1, dim, eps, uoff);
        } else {
            vt->fused_add_rmsnorm_f32(res, rs, delta, ds, w, w ? 1U : 0U, y, ys, r0, r1, dim, eps,
                                      uoff);
        }
        break;
    }
    case VELRI_REGION_NORM_QUANT: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        const float *w = (reg->num_inputs > 1U && reg->input_present[1])
                             ? (const float *)velri_binding_cptr(&c->in_b[1])
                             : nullptr;
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        int8_t *xi8 = (int8_t *)velri_binding_ptr(&c->out_b[1]);
        float *sc = (float *)velri_binding_ptr(&c->out_b[2]);
        uint32_t dim = (uint32_t)reg->inputs[0].dims[1];
        uint32_t xs = (uint32_t)reg->inputs[0].strides[0];
        uint32_t ys = (uint32_t)reg->outputs[0].strides[0];
        uint32_t xi8s = (uint32_t)reg->outputs[1].strides[0];
        float eps = reg->raw.attr.norm_quant.eps;
        if (reg->raw.attr.norm_quant.is_layernorm) {
            const float *b = (reg->num_inputs > 2U && reg->input_present[2])
                                 ? (const float *)velri_binding_cptr(&c->in_b[2])
                                 : nullptr;
            vt->layernorm_quant_f32(x, xs, w, w ? 1U : 0U, b, b ? 1U : 0U, y, ys, xi8, xi8s, sc, r0,
                                    r1, dim, eps);
        } else {
            vt->rms_quant_f32(x, xs, w, w ? 1U : 0U, y, ys, xi8, xi8s, sc, r0, r1, dim, eps,
                              reg->raw.attr.norm_quant.unit_offset ? 1U : 0U);
        }
        break;
    }
    case VELRI_REGION_GATED_ACT: {
        const float *gate = (const float *)velri_binding_cptr(&c->in_b[0]);
        const float *up = (const float *)velri_binding_cptr(&c->in_b[1]);
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        const bool is_silu = (reg->raw.attr.gated_act.act_kind == VELRI_ACT_SILU);
        const float clamp = reg->raw.attr.gated_act.clamp_limit;
        const bool is_strided_3d =
            reg->inputs[0].rank == 3U &&
            (!velri_tensor_view_is_contiguous(&reg->inputs[0]) ||
             !velri_tensor_view_is_contiguous(&reg->inputs[1]));
        if (is_strided_3d) {
            uint32_t r0 = 0U, r1 = 0U;
            cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
            if (r0 >= r1) return;
            const size_t gs = reg->inputs[0].strides[1];
            const size_t us = reg->inputs[1].strides[1];
            const uint32_t cols = (uint32_t)reg->inputs[0].dims[2];
            for (uint32_t row = r0; row < r1; ++row) {
                const float *gr = gate + (size_t)row * gs;
                const float *ur = up + (size_t)row * us;
                float *yr = y + (size_t)row * (size_t)cols;
                if (is_silu) {
                    vt->gated_silu_f32(gr, ur, yr, 0U, cols, clamp);
                } else {
                    vt->gated_gelu_f32(gr, ur, yr, 0U, cols, clamp);
                }
            }
        } else if (reg->raw.attr.gated_act.quantize_out) {
            uint32_t r0 = 0U, r1 = 0U;
            cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
            if (r0 >= r1) return;
            int8_t *xi8 = (int8_t *)velri_binding_ptr(&c->out_b[1]);
            uint32_t xi8s = (uint32_t)reg->outputs[1].strides[0];
            float *sc = (float *)velri_binding_ptr(&c->out_b[2]);
            uint32_t cols = (uint32_t)reg->inputs[0].dims[1];
            if (is_silu) {
                vt->gated_silu_quant_f32(gate, up, y, xi8, xi8s, sc, r0, r1, cols, clamp);
            } else {
                vt->gated_gelu_quant_f32(gate, up, y, xi8, xi8s, sc, r0, r1, cols, clamp);
            }
        } else {
            uint32_t i0 = 0U, i1 = 0U;
            cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
            if (i0 >= i1) return;
            if (is_silu) {
                vt->gated_silu_f32(gate, up, y, i0, i1, clamp);
            } else {
                vt->gated_gelu_f32(gate, up, y, i0, i1, clamp);
            }
        }
        break;
    }
    case VELRI_REGION_SPARSE_INDEX_TOPK: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        const float *q = (const float *)velri_binding_cptr(&c->in_b[0]);
        const void *kp = velri_binding_cptr(&c->in_b[1]);
        const bool f16_kp = (reg->inputs[1].dtype == VELRI_DTYPE_F16);
        int32_t *idx_out = (int32_t *)velri_binding_ptr(&c->out_b[0]);
        float *val_out =
            (reg->num_outputs >= 2U) ? (float *)velri_binding_ptr(&c->out_b[1]) : nullptr;

        const uint32_t nh = reg->raw.attr.sparse_index_topk.n_heads;
        const uint32_t hd = reg->raw.attr.sparse_index_topk.head_dim;
        const uint32_t k_want = reg->raw.attr.sparse_index_topk.k;
        const uint32_t kv_div = reg->raw.attr.sparse_index_topk.kv_block_div;
        const uint32_t max_blocks = (uint32_t)reg->inputs[1].dims[0];
        const bool kv_causal = reg->raw.attr.sparse_index_topk.kv_causal;
        const float scale = reg->raw.attr.sparse_index_topk.scale;
        const float out_scale = reg->raw.attr.sparse_index_topk.out_scale;
        const size_t q_stride = reg->inputs[0].strides[0];
        const size_t kp_stride = reg->inputs[1].strides[0];
        const size_t idx_stride = reg->outputs[0].strides[0];
        const size_t val_stride = (val_out != nullptr) ? reg->outputs[1].strides[0] : 0U;

        float heap_v[512];
        int32_t heap_i[512];

        for (uint32_t t = r0; t < r1; ++t) {
            uint64_t tok_lim = kv_causal ? ((uint64_t)c->kv_pos + (uint64_t)t + 1ULL)
                                         : ((uint64_t)c->kv_pos + (uint64_t)c->active_rows);
            uint64_t av = (kv_div > 0U) ? (tok_lim / (uint64_t)kv_div) : (uint64_t)max_blocks;
            uint32_t active_v = (av < (uint64_t)max_blocks) ? (uint32_t)av : max_blocks;

            int32_t *ir = idx_out + (size_t)t * idx_stride;
            float *vr = val_out ? (val_out + (size_t)t * val_stride) : nullptr;
            const float *qt = q + (size_t)t * q_stride;

            if (active_v <= k_want) {
                for (uint32_t col = 0U; col < active_v; ++col) {
                    ir[col] = (int32_t)col;
                    if (vr) {
                        float tot = 0.0f;
                        if (f16_kp) {
                            const uint16_t *kr = (const uint16_t *)kp + (size_t)col * kp_stride;
                            for (uint32_t hh = 0U; hh < nh; ++hh) {
                                const float *qh = qt + (size_t)hh * (size_t)hd;
                                float acc = 0.0f;
                                for (uint32_t d = 0U; d < hd; ++d) {
                                    uint32_t h = kr[d];
                                    uint32_t sign = (h & 0x8000U) << 16U;
                                    uint32_t exp = (h >> 10U) & 0x1FU;
                                    uint32_t mant = h & 0x3FFU;
                                    uint32_t f32_u = 0U;
                                    if (exp == 0U) {
                                        if (mant != 0U) {
                                            exp = 1U;
                                            while ((mant & 0x400U) == 0U) {
                                                mant <<= 1U;
                                                exp--;
                                            }
                                            mant &= 0x3FFU;
                                            f32_u = sign | ((exp + 112U) << 23U) | (mant << 13U);
                                        } else {
                                            f32_u = sign;
                                        }
                                    } else if (exp == 31U) {
                                        f32_u = sign | 0x7F800000U | (mant << 13U);
                                    } else {
                                        f32_u = sign | ((exp + 112U) << 23U) | (mant << 13U);
                                    }
                                    float kf = 0.0f;
                                    memcpy(&kf, &f32_u, sizeof(kf));
                                    acc += qh[d] * kf;
                                }
                                float s = acc * scale;
                                if (s > 0.0f) tot += s;
                            }
                        } else {
                            const float *kr = (const float *)kp + (size_t)col * kp_stride;
                            for (uint32_t hh = 0U; hh < nh; ++hh) {
                                const float *qh = qt + (size_t)hh * (size_t)hd;
                                float acc = 0.0f;
                                for (uint32_t d = 0U; d < hd; ++d) acc += qh[d] * kr[d];
                                float s = acc * scale;
                                if (s > 0.0f) tot += s;
                            }
                        }
                        vr[col] = tot * out_scale;
                    }
                }
                for (uint32_t j = active_v; j < k_want; ++j) {
                    ir[j] = -1;
                    if (vr) vr[j] = 0.0f;
                }
                continue;
            }

            /* Streaming min-heap of size k_want (root = worst of top-k): O(active_v log K), 0 alloc. */
            uint32_t hsz = 0U;
            for (uint32_t col = 0U; col < active_v; ++col) {
                float tot = 0.0f;
                if (f16_kp) {
                    const uint16_t *kr = (const uint16_t *)kp + (size_t)col * kp_stride;
                    for (uint32_t hh = 0U; hh < nh; ++hh) {
                        const float *qh = qt + (size_t)hh * (size_t)hd;
                        float acc = 0.0f;
                        for (uint32_t d = 0U; d < hd; ++d) {
                            uint32_t h = kr[d];
                            uint32_t sign = (h & 0x8000U) << 16U;
                            uint32_t exp = (h >> 10U) & 0x1FU;
                            uint32_t mant = h & 0x3FFU;
                            uint32_t f32_u = 0U;
                            if (exp == 0U) {
                                if (mant != 0U) {
                                    exp = 1U;
                                    while ((mant & 0x400U) == 0U) {
                                        mant <<= 1U;
                                        exp--;
                                    }
                                    mant &= 0x3FFU;
                                    f32_u = sign | ((exp + 112U) << 23U) | (mant << 13U);
                                } else {
                                    f32_u = sign;
                                }
                            } else if (exp == 31U) {
                                f32_u = sign | 0x7F800000U | (mant << 13U);
                            } else {
                                f32_u = sign | ((exp + 112U) << 23U) | (mant << 13U);
                            }
                            float kf = 0.0f;
                            memcpy(&kf, &f32_u, sizeof(kf));
                            acc += qh[d] * kf;
                        }
                        float s = acc * scale;
                        if (s > 0.0f) tot += s;
                    }
                } else {
                    const float *kr = (const float *)kp + (size_t)col * kp_stride;
                    for (uint32_t hh = 0U; hh < nh; ++hh) {
                        const float *qh = qt + (size_t)hh * (size_t)hd;
                        float acc = 0.0f;
                        for (uint32_t d = 0U; d < hd; ++d) acc += qh[d] * kr[d];
                        float s = acc * scale;
                        if (s > 0.0f) tot += s;
                    }
                }
                float sc = tot * out_scale;
                int32_t ci = (int32_t)col;
                if (hsz < k_want) {
                    uint32_t pos = hsz++;
                    heap_v[pos] = sc;
                    heap_i[pos] = ci;
                    /* Sift up: worst element at root (smaller val, or equal val & larger idx). */
                    while (pos > 0U) {
                        uint32_t par = (pos - 1U) >> 1U;
                        bool pos_worse =
                            (isnan(heap_v[pos]) && !isnan(heap_v[par])) ||
                            (isnan(heap_v[pos]) && isnan(heap_v[par]) && heap_i[pos] > heap_i[par]) ||
                            (!isnan(heap_v[pos]) && !isnan(heap_v[par]) &&
                             (heap_v[pos] < heap_v[par] ||
                              (heap_v[pos] == heap_v[par] && heap_i[pos] > heap_i[par])));
                        if (!pos_worse) break;
                        float tv = heap_v[par]; heap_v[par] = heap_v[pos]; heap_v[pos] = tv;
                        int32_t ti = heap_i[par]; heap_i[par] = heap_i[pos]; heap_i[pos] = ti;
                        pos = par;
                    }
                } else {
                    /* Replace root iff (sc, ci) is strictly better than (heap_v[0], heap_i[0]). */
                    bool better =
                        (!isnan(sc) && isnan(heap_v[0])) ||
                        (isnan(sc) && isnan(heap_v[0]) && ci < heap_i[0]) ||
                        (!isnan(sc) && !isnan(heap_v[0]) &&
                         (sc > heap_v[0] || (sc == heap_v[0] && ci < heap_i[0])));
                    if (better) {
                        heap_v[0] = sc;
                        heap_i[0] = ci;
                        uint32_t pos = 0U;
                        for (;;) {
                            uint32_t l = (pos << 1U) + 1U;
                            uint32_t r = l + 1U;
                            uint32_t worst = pos;
                            if (l < k_want) {
                                bool l_worse =
                                    (isnan(heap_v[l]) && !isnan(heap_v[worst])) ||
                                    (isnan(heap_v[l]) && isnan(heap_v[worst]) &&
                                     heap_i[l] > heap_i[worst]) ||
                                    (!isnan(heap_v[l]) && !isnan(heap_v[worst]) &&
                                     (heap_v[l] < heap_v[worst] ||
                                      (heap_v[l] == heap_v[worst] && heap_i[l] > heap_i[worst])));
                                if (l_worse) worst = l;
                            }
                            if (r < k_want) {
                                bool r_worse =
                                    (isnan(heap_v[r]) && !isnan(heap_v[worst])) ||
                                    (isnan(heap_v[r]) && isnan(heap_v[worst]) &&
                                     heap_i[r] > heap_i[worst]) ||
                                    (!isnan(heap_v[r]) && !isnan(heap_v[worst]) &&
                                     (heap_v[r] < heap_v[worst] ||
                                      (heap_v[r] == heap_v[worst] && heap_i[r] > heap_i[worst])));
                                if (r_worse) worst = r;
                            }
                            if (worst == pos) break;
                            float tv = heap_v[pos]; heap_v[pos] = heap_v[worst]; heap_v[worst] = tv;
                            int32_t ti = heap_i[pos]; heap_i[pos] = heap_i[worst]; heap_i[worst] = ti;
                            pos = worst;
                        }
                    }
                }
            }

            /* Pop min-heap in reverse order -> sorted descending by (val desc, idx asc). */
            for (uint32_t rem = k_want; rem > 0U; --rem) {
                ir[rem - 1U] = heap_i[0];
                if (vr) vr[rem - 1U] = heap_v[0];
                uint32_t last = rem - 1U;
                heap_v[0] = heap_v[last];
                heap_i[0] = heap_i[last];
                uint32_t pos = 0U;
                for (;;) {
                    uint32_t l = (pos << 1U) + 1U;
                    uint32_t r = l + 1U;
                    uint32_t worst = pos;
                    if (l < last) {
                        bool l_worse =
                            (isnan(heap_v[l]) && !isnan(heap_v[worst])) ||
                            (isnan(heap_v[l]) && isnan(heap_v[worst]) &&
                             heap_i[l] > heap_i[worst]) ||
                            (!isnan(heap_v[l]) && !isnan(heap_v[worst]) &&
                             (heap_v[l] < heap_v[worst] ||
                              (heap_v[l] == heap_v[worst] && heap_i[l] > heap_i[worst])));
                        if (l_worse) worst = l;
                    }
                    if (r < last) {
                        bool r_worse =
                            (isnan(heap_v[r]) && !isnan(heap_v[worst])) ||
                            (isnan(heap_v[r]) && isnan(heap_v[worst]) &&
                             heap_i[r] > heap_i[worst]) ||
                            (!isnan(heap_v[r]) && !isnan(heap_v[worst]) &&
                             (heap_v[r] < heap_v[worst] ||
                              (heap_v[r] == heap_v[worst] && heap_i[r] > heap_i[worst])));
                        if (r_worse) worst = r;
                    }
                    if (worst == pos) break;
                    float tv = heap_v[pos]; heap_v[pos] = heap_v[worst]; heap_v[worst] = tv;
                    int32_t ti = heap_i[pos]; heap_i[pos] = heap_i[worst]; heap_i[worst] = ti;
                    pos = worst;
                }
            }
        }
        break;
    }
    default:
        break;
    }
}

static void worker_sequence_ops(const cpu_dispatch_ctx *c, size_t wid, size_t nw) {
    const cpu_kernel_vtable *vt = c->vt;
    const velri_resolved_op *op = c->op;

    switch (op->kind) {
    case VELRI_OP_CONV1D: {
        uint32_t channels = (uint32_t)op->inputs[0].dims[1];
        uint32_t c0 = 0U, c1 = 0U;
        cpu_split_1d(channels, wid, nw, &c0, &c1);
        if (c0 >= c1) return;
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        uint32_t xs = (uint32_t)op->inputs[0].strides[0];
        const void *w = velri_binding_cptr(&c->in_b[1]);
        uint32_t ws = (uint32_t)op->inputs[1].strides[0];
        bool has_state = (op->num_inputs > 2U && op->input_present[2] && op->num_outputs > 1U);
        const float *si = has_state ? (const float *)velri_binding_cptr(&c->in_b[2]) : nullptr;
        uint32_t sis = has_state ? (uint32_t)op->inputs[2].strides[0] : 0U;
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        uint32_t ys = (uint32_t)op->outputs[0].strides[0];
        float *so = has_state ? (float *)velri_binding_ptr(&c->out_b[1]) : nullptr;
        uint32_t sos = has_state ? (uint32_t)op->outputs[1].strides[0] : 0U;
        uint32_t ksz = op->raw.attr.conv1d.kernel_size;
        uint32_t dil = op->raw.attr.conv1d.dilation;
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) {
            vt->conv1d_f16w(x, xs, (const uint16_t *)w, ws, si, sis, y, ys, so, sos, c0, c1,
                            c->active_rows, ksz, dil);
        } else if (op->inputs[1].dtype == VELRI_DTYPE_BF16) {
            vt->conv1d_bf16w(x, xs, (const uint16_t *)w, ws, si, sis, y, ys, so, sos, c0, c1,
                             c->active_rows, ksz, dil);
        } else {
            vt->conv1d_f32(x, xs, (const float *)w, ws, si, sis, y, ys, so, sos, c0, c1,
                           c->active_rows, ksz, dil);
        }
        break;
    }
    case VELRI_OP_DELTA_RULE: {
        uint32_t nvh = op->raw.attr.delta_rule.n_v_heads;
        uint32_t hv0 = 0U, hv1 = 0U;
        cpu_split_1d(nvh, wid, nw, &hv0, &hv1);
        if (hv0 >= hv1) return;
        uint32_t dk = op->raw.attr.delta_rule.head_dim_k;
        float eps = (op->raw.attr.delta_rule.eps > 0.0f) ? op->raw.attr.delta_rule.eps : 1e-6f;
        float q_scale = (op->raw.attr.delta_rule.q_scale != 0.0f)
                            ? op->raw.attr.delta_rule.q_scale
                            : (1.0f / sqrtf((float)dk));
        vt->delta_rule_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                           (uint32_t)op->inputs[0].strides[0],
                           (const float *)velri_binding_cptr(&c->in_b[1]),
                           (uint32_t)op->inputs[1].strides[0],
                           (const float *)velri_binding_cptr(&c->in_b[2]),
                           (uint32_t)op->inputs[2].strides[0],
                           (const float *)velri_binding_cptr(&c->in_b[3]),
                           (uint32_t)op->inputs[3].strides[0],
                           (const float *)velri_binding_cptr(&c->in_b[4]),
                           (uint32_t)op->inputs[4].strides[0],
                           (const float *)velri_binding_cptr(&c->in_b[5]),
                           (float *)velri_binding_ptr(&c->out_b[0]),
                           (uint32_t)op->outputs[0].strides[0],
                           (float *)velri_binding_ptr(&c->out_b[1]), hv0, hv1, c->active_rows,
                           op->raw.attr.delta_rule.n_k_heads, nvh, dk,
                           op->raw.attr.delta_rule.head_dim_v, eps, q_scale,
                           op->raw.attr.delta_rule.l2_norm_qk ? 1U : 0U);
        break;
    }
    case VELRI_OP_TOPK: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        vt->topk_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                     (uint32_t)op->inputs[0].strides[0],
                     (int32_t *)velri_binding_ptr(&c->out_b[0]),
                     (uint32_t)op->outputs[0].strides[0],
                     (float *)velri_binding_ptr(&c->out_b[1]),
                     (uint32_t)op->outputs[1].strides[0], r0, r1, c->active_rows,
                     (uint32_t)op->inputs[0].dims[1], op->raw.attr.topk.k,
                     (uint32_t)op->raw.attr.topk.pre_act,
                     op->raw.attr.topk.renormalize ? 1U : 0U,
                     op->raw.attr.topk.dynamic_kv ? 1U : 0U, c->kv_pos,
                     op->raw.attr.topk.kv_block_div, op->raw.attr.topk.kv_causal ? 1U : 0U);
        break;
    }
    case VELRI_OP_INDEXED_LINEAR: {
        uint32_t w0 = 0U, w1 = 0U;
        cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
        if (w0 >= w1) return;
        const bool x_is_3d = (op->inputs[0].rank == 3U);
        const bool red = op->raw.attr.indexed_linear.reduce_sum;
        const bool has_wt = (op->num_inputs > 3U && op->input_present[3]);
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        uint32_t x_ts = (uint32_t)op->inputs[0].strides[0];
        uint32_t x_rs = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U;
        const void *w = velri_binding_cptr(&c->in_b[1]);
        const int32_t *idx = (const int32_t *)velri_binding_cptr(&c->in_b[2]);
        uint32_t idx_s = (uint32_t)op->inputs[2].strides[0];
        const float *wt = has_wt ? (const float *)velri_binding_cptr(&c->in_b[3]) : nullptr;
        uint32_t wt_s = has_wt ? (uint32_t)op->inputs[3].strides[0] : 0U;
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        uint32_t y_ts = (uint32_t)op->outputs[0].strides[0];
        uint32_t y_rs = red ? 0U : (uint32_t)op->outputs[0].strides[1];
        uint32_t r_cnt = (uint32_t)op->inputs[2].dims[1];
        uint32_t n_exp = (uint32_t)op->inputs[1].dims[0];
        uint32_t m_dim = (uint32_t)op->inputs[1].dims[1];
        uint32_t k_dim = (uint32_t)op->inputs[1].dims[2];
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) {
            vt->indexed_linear_f16w(x, x_ts, x_rs, x_is_3d ? 1U : 0U, (const uint16_t *)w, idx,
                                    idx_s, wt, wt_s, y, y_ts, y_rs, w0, w1, r_cnt, n_exp, m_dim,
                                    k_dim, has_wt ? 1U : 0U, red ? 1U : 0U);
        } else if (op->inputs[1].dtype == VELRI_DTYPE_BF16) {
            vt->indexed_linear_bf16w(x, x_ts, x_rs, x_is_3d ? 1U : 0U, (const uint16_t *)w, idx,
                                     idx_s, wt, wt_s, y, y_ts, y_rs, w0, w1, r_cnt, n_exp, m_dim,
                                     k_dim, has_wt ? 1U : 0U, red ? 1U : 0U);
        } else {
            vt->indexed_linear_f32(x, x_ts, x_rs, x_is_3d ? 1U : 0U, (const float *)w, idx, idx_s,
                                   wt, wt_s, y, y_ts, y_rs, w0, w1, r_cnt, n_exp, m_dim, k_dim,
                                   has_wt ? 1U : 0U, red ? 1U : 0U);
        }
        break;
    }
    case VELRI_OP_AXIS_OP: {
        uint32_t tg0 = 0U, tg1 = 0U;
        cpu_split_1d(c->attn_work, wid, nw, &tg0, &tg1);
        if (tg0 >= tg1) return;
        const bool has_b = (op->num_inputs > 1U && op->input_present[1]);
        const float *a = (const float *)velri_binding_cptr(&c->in_b[0]);
        const float *b = has_b ? (const float *)velri_binding_cptr(&c->in_b[1]) : nullptr;
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        vt->axis_op_f32(a, (uint32_t)op->inputs[0].strides[0], (uint32_t)op->inputs[0].strides[1],
                        b, has_b ? (uint32_t)op->inputs[1].strides[0] : 0U,
                        has_b ? (uint32_t)op->inputs[1].strides[1] : 0U, y,
                        (uint32_t)op->outputs[0].strides[0], (uint32_t)op->outputs[0].strides[1],
                        (uint32_t)op->raw.attr.axis_op.op, tg0, tg1,
                        (uint32_t)op->inputs[0].dims[1], (uint32_t)op->inputs[0].dims[2],
                        has_b ? (uint32_t)op->inputs[1].dims[0] : 0U,
                        has_b ? (uint32_t)op->inputs[1].dims[1] : 0U,
                        has_b ? (uint32_t)op->inputs[1].dims[2] : 0U,
                        (uint32_t)op->outputs[0].dims[1], (uint32_t)op->outputs[0].dims[2],
                        c->active_rows, op->raw.attr.axis_op.scale);
        break;
    }
    default:
        break;
    }
}

static void cpu_op_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_dispatch_ctx *c = (const cpu_dispatch_ctx *)vctx;
    if (c->region) {
        if (c->region->kind == VELRI_REGION_SDPA) {
            worker_sdpa_region(c, wid, nw);
        } else {
            worker_fused_region(c, wid, nw);
        }
        return;
    }
    switch (c->op->kind) {
    case VELRI_OP_LINEAR:
        worker_linear(c, wid, nw);
        break;
    case VELRI_OP_BATCHED_MATMUL:
        worker_batched_matmul(c, wid, nw);
        break;
    case VELRI_OP_RMSNORM:
    case VELRI_OP_LAYERNORM:
    case VELRI_OP_ROPE:
        worker_norm_rope(c, wid, nw);
        break;
    case VELRI_OP_ACTIVATION:
    case VELRI_OP_SOFTMAX:
    case VELRI_OP_MASK:
    case VELRI_OP_VEC_AXPBY:
    case VELRI_OP_VEC_MUL:
    case VELRI_OP_FWHT:
    case VELRI_OP_QUANTIZE_ROW:
        worker_elementwise(c, wid, nw);
        break;
    case VELRI_OP_GATHER:
    case VELRI_OP_SLICE_READ:
    case VELRI_OP_SLICE_WRITE:
        worker_gather_slice(c, wid, nw);
        break;
    case VELRI_OP_CONV1D:
    case VELRI_OP_DELTA_RULE:
    case VELRI_OP_TOPK:
    case VELRI_OP_INDEXED_LINEAR:
    case VELRI_OP_AXIS_OP:
        worker_sequence_ops(c, wid, nw);
        break;
    case VELRI_OP_CUSTOM:
        worker_custom(c, wid, nw);
        break;
    default:
        break;
    }
}

/* ---- W8A8 Row-Correction Cache (backed by device-pooled slot, < 64 B on stack) ---- */

typedef struct {
    bool valid;
    const void *x;
    uint32_t xs;
    uint32_t rows;
    uint32_t depth;
    cpu_span x_span;
    uint32_t *values;
} cpu_corr_cache;

typedef struct {
    void (*row_corr)(const int8_t *, size_t, size_t, size_t, size_t, uint32_t *);
    const int8_t *x;
    size_t xs;
    uint32_t rows;
    size_t depth;
    uint32_t *out;
} cpu_w8a8_corr_ctx;

static void cpu_w8a8_corr_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_w8a8_corr_ctx *c = (const cpu_w8a8_corr_ctx *)vctx;
    uint32_t r0 = 0U, r1 = 0U;
    cpu_split_1d(c->rows, wid, nw, &r0, &r1);
    if (r0 < r1) {
        c->row_corr(c->x, c->xs, r0, r1, c->depth, c->out);
    }
}

/* ---- Submission Validation, Context Preparation, and Dispatch ---- */

static bool validate_submit_item(const velri_submit_item *item) {
    if (!velri_submit_item_header_valid(item)) {
        return false;
    }
    const uint32_t n_in = item->region ? item->region->num_inputs : item->op->num_inputs;
    const uint32_t n_out = item->region ? item->region->num_outputs : item->op->num_outputs;
    for (uint32_t i = 0U; i < n_in; ++i) {
        if (velri_submit_item_input_present(item, i) &&
            (!item->inputs || !velri_binding_range_valid(&item->inputs[i], 0U))) {
            return false;
        }
    }
    for (uint32_t o = 0U; o < n_out; ++o) {
        if (!item->outputs || !velri_binding_range_valid(&item->outputs[o], 0U)) {
            return false;
        }
    }
    return true;
}

static size_t cpu_linear_work_units(const velri_backend_device *dev, velri_linear_mode mode,
                                    uint32_t rows, uint32_t m, uint32_t k, bool overlaps,
                                    bool packed) {
    if (overlaps || rows == 0U || m == 0U || k == 0U) {
        return 1U;
    }
    uint64_t macs = (uint64_t)rows * (uint64_t)m * (uint64_t)k;
    if (macs < UINT64_C(8192)) {
        return 1U;
    }
    const uint64_t want_nr =
        (mode == VELRI_LIN_F64) ? (uint64_t)dev->gemm_nr_f64 : (uint64_t)dev->gemm_nr_f32;
    const uint64_t col_med =
        (want_nr < (uint64_t)CPU_GEMM_COL_ALIGN_MED) ? want_nr : (uint64_t)CPU_GEMM_COL_ALIGN_MED;
    const uint64_t panel_w =
        (mode == VELRI_LIN_W8A8_F32 && dev->w8a8) ? (uint64_t)dev->w8a8->nr : col_med;
    const uint64_t rb = (uint64_t)dev->gemm_mr;
    uint64_t col_tiles = ((uint64_t)m + panel_w - 1ULL) / panel_w;
    if (rows >= CPU_GEMV_ROW_THRESHOLD) {
        uint64_t row_tiles = ((uint64_t)rows + rb - 1ULL) / rb;
        uint64_t total = col_tiles * row_tiles;
        return total > 1ULL ? (size_t)(total > dev->workers ? dev->workers : total) : 1U;
    }
    /* Packed W8A8 panels are NR-column atomic tiles; splitting finer causes N-way redundant reads. */
    if (mode == VELRI_LIN_W8A8_F32 && packed) {
        return col_tiles > 1ULL ? (size_t)(col_tiles > dev->workers ? dev->workers : col_tiles)
                                : 1U;
    }
    /* Decode GEMV (rows < 4): allow splitting down to 4-col chunks when K is large enough. */
    if (col_tiles < dev->workers && (uint64_t)m * (uint64_t)k >= UINT64_C(32768)) {
        uint64_t fine = ((uint64_t)m + (uint64_t)CPU_GEMM_COL_ALIGN_SMALL - 1ULL) /
                        (uint64_t)CPU_GEMM_COL_ALIGN_SMALL;
        if (fine > col_tiles) {
            col_tiles = fine;
        }
    }
    return col_tiles > 1ULL ? (size_t)(col_tiles > dev->workers ? dev->workers : col_tiles) : 1U;
}

typedef struct {
    velri_linear_mode linear_mode;
    size_t pack_bytes;
    uint32_t active_rows;
    uint32_t pos_offset;
    uint32_t kv_pos;
    uint32_t kv_end;
    uint32_t elem_count;
    uint32_t attn_work;
    float attn_scale;
    const float *dct_table;
    const velri_ext_host_provider_v1 *custom_prov;
} cpu_validated_step;

/* Single source of truth for step resolution/validation across `submit_batch` pre-pass and
 * `prepare_dispatch_ctx`. Callers validate the item header/bindings via `validate_submit_item`
 * once at entry (`velri_cpu_submit` or `velri_cpu_submit_batch` pre-pass). Populates `*out`
 * when non-null so context assembly never duplicates failure checks or re-resolves metadata. */
static velri_status validate_submit_item_step(const velri_backend_device *dev,
                                              const velri_submit_item *item,
                                              cpu_validated_step *out) {
    const velri_resolved_region *reg = item->region;
    if (reg) {
        switch (reg->kind) {
        case VELRI_REGION_SDPA: {
            if (velri_step_is_paged_batch(item->params) &&
                reg->raw.attr.sdpa.sparse_block_size > 0U) {
                return VELRI_ERR_UNSUPPORTED;
            }
            if (!(item->prepared && item->prepared->kind == CPU_PREP_SDPA)) {
                if (reg->outputs[1].dtype != VELRI_DTYPE_F32 &&
                    reg->outputs[1].dtype != VELRI_DTYPE_F16) {
                    return VELRI_ERR_UNSUPPORTED;
                }
            }
            velri_sdpa_step_args aa;
            velri_status st = velri_region_resolve_sdpa_step(reg, item->params, &aa);
            if (st != VELRI_OK) return st;
            size_t attn_work = 0U;
            if (velri_mul_overflow_size((size_t)aa.active_t, (size_t)reg->raw.attr.sdpa.n_heads,
                                        &attn_work) ||
                attn_work > (size_t)UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
            if (out) {
                out->active_rows = aa.active_t;
                out->kv_pos = aa.kv_pos;
                out->attn_work = (uint32_t)attn_work;
                out->attn_scale = aa.scale;
            }
            return VELRI_OK;
        }
        case VELRI_REGION_ADD_RMSNORM:
        case VELRI_REGION_NORM_QUANT: {
            uint32_t rows = 0U;
            velri_status st = velri_region_active_rows(reg, item->params, &rows);
            if (st != VELRI_OK) return st;
            if (out) {
                out->active_rows = rows;
            }
            return VELRI_OK;
        }
        case VELRI_REGION_SPARSE_INDEX_TOPK: {
            if (reg->raw.attr.sparse_index_topk.k > 512U ||
                (reg->inputs[1].dtype != VELRI_DTYPE_F32 &&
                 reg->inputs[1].dtype != VELRI_DTYPE_F16)) {
                return VELRI_ERR_UNSUPPORTED;
            }
            uint32_t rows = 0U, kv_pos = 0U;
            velri_status st = velri_region_active_rows(reg, item->params, &rows);
            if (st != VELRI_OK) return st;
            st = velri_op_resolve_kv_pos(item->params, &kv_pos);
            if (st != VELRI_OK) return st;
            if (out) {
                out->active_rows = rows;
                out->kv_pos = kv_pos;
            }
            return VELRI_OK;
        }
        case VELRI_REGION_GATED_ACT: {
            velri_act_kind ak = reg->raw.attr.gated_act.act_kind;
            if (ak != VELRI_ACT_SILU && ak != VELRI_ACT_GELU_TANH) {
                return VELRI_ERR_UNSUPPORTED;
            }
            const bool is_strided_3d =
                reg->inputs[0].rank == 3U &&
                (!velri_tensor_view_is_contiguous(&reg->inputs[0]) ||
                 !velri_tensor_view_is_contiguous(&reg->inputs[1]));
            if (reg->raw.attr.gated_act.quantize_out || is_strided_3d) {
                uint32_t rows = 0U;
                velri_status st = velri_region_active_rows(reg, item->params, &rows);
                if (st != VELRI_OK) return st;
                if (is_strided_3d) {
                    uint64_t nr64 = (uint64_t)rows * (uint64_t)reg->inputs[0].dims[1];
                    if (nr64 > UINT32_MAX) return VELRI_ERR_OVERFLOW;
                    rows = (uint32_t)nr64;
                }
                if (out) {
                    out->active_rows = rows;
                }
            } else {
                uint32_t cnt = 0U;
                velri_status st =
                    velri_region_effective_elemwise_count(reg, &reg->inputs[0], item->params, &cnt);
                if (st != VELRI_OK) return st;
                if (out) {
                    out->elem_count = cnt;
                }
            }
            return VELRI_OK;
        }
        case VELRI_REGION_MULTI_LINEAR: {
            velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.multi_linear.desc);
            if (lm == VELRI_LIN_UNSUPPORTED || (lm == VELRI_LIN_W8A8_F32 && !dev->w8a8)) {
                return VELRI_ERR_UNSUPPORTED;
            }
            uint32_t rows = 0U;
            velri_status st = velri_region_active_rows(reg, item->params, &rows);
            if (st != VELRI_OK) return st;
            const uint32_t np = reg->raw.attr.multi_linear.num_projs;
            for (uint32_t p = 0U; p < np; ++p) {
                const uint32_t wi = velri_region_proj_w_idx(p);
                if ((item->packed_inputs_mask & (1U << wi)) != 0U) {
                    velri_weight_packing packing = {0};
                    if (!velri_cpu_describe_region_weight_pack(dev, reg, wi, &packing) ||
                        !velri_binding_range_valid(&item->inputs[wi], packing.bytes)) {
                        return VELRI_ERR_INVALID;
                    }
                }
            }
            if (out) {
                out->linear_mode = lm;
                out->active_rows = rows;
            }
            return VELRI_OK;
        }
        default:
            return VELRI_ERR_UNSUPPORTED;
        }
    }

    const velri_resolved_op *op = item->op;
    uint32_t active_rows = 0U, pos_off = 0U, kv_pos = 0U, kv_end = 0U, elem_cnt = 0U;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        velri_linear_mode mode = velri_linear_classify(&op->raw.attr.linear.desc);
        if (mode == VELRI_LIN_UNSUPPORTED) {
            return VELRI_ERR_UNSUPPORTED;
        }
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        velri_weight_packing packing = {0};
        if (item->uses_packed_weight &&
            (!velri_cpu_describe_weight_pack(dev, op, 1U, &packing) ||
             !velri_binding_range_valid(&item->inputs[1], packing.bytes))) {
            return VELRI_ERR_INVALID;
        }
        if (out) {
            out->linear_mode = mode;
            out->active_rows = active_rows;
            out->pack_bytes = packing.bytes;
        }
        return VELRI_OK;
    }
    case VELRI_OP_ROPE:
        st = velri_op_resolve_rope_step(op, item->params, &active_rows, &pos_off);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
            out->pos_offset = pos_off;
        }
        return VELRI_OK;
    case VELRI_OP_ACTIVATION:
    case VELRI_OP_VEC_AXPBY:
    case VELRI_OP_VEC_MUL:
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &elem_cnt);
        if (st != VELRI_OK) return st;
        if (out) {
            out->elem_count = elem_cnt;
        }
        return VELRI_OK;
    case VELRI_OP_RMSNORM:
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (op->inputs[0].rank == 3U) {
            uint64_t total = (uint64_t)active_rows * (uint64_t)op->inputs[0].dims[1];
            if (total > UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
            active_rows = (uint32_t)total;
        } else if (op->raw.attr.rmsnorm.num_groups > 1U) {
            uint64_t total = (uint64_t)active_rows * (uint64_t)op->raw.attr.rmsnorm.num_groups;
            if (total > UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
            active_rows = (uint32_t)total;
        }
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_FWHT: {
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        const float *dct_table = nullptr;
        if (op->raw.attr.fwht.block_size == 0U) {
            const uint32_t y_cols = (uint32_t)op->outputs[0].dims[1];
            const uint32_t p2 = y_cols & (~y_cols + 1U);
            const uint32_t q = (p2 > 0U) ? (y_cols / p2) : 0U;
            if (q > 1U) {
                if (!item->prepared || item->prepared->kind != CPU_PREP_FWHT_DCT ||
                    !item->prepared->u.fwht_dct.dct_table) {
                    return VELRI_ERR_INVALID;
                }
                dct_table = item->prepared->u.fwht_dct.dct_table;
            }
        }
        if (out) {
            out->active_rows = active_rows;
            out->dct_table = dct_table;
        }
        return VELRI_OK;
    }
    case VELRI_OP_LAYERNORM:
    case VELRI_OP_QUANTIZE_ROW:
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_SOFTMAX:
        if (op->inputs[0].rank == 3U) {
            if (op->raw.attr.softmax.dynamic_kv) {
                st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2],
                                                &active_rows, &kv_pos, &kv_end);
            } else {
                st = velri_op_active_rows(op, item->params, &active_rows);
                kv_end = (uint32_t)op->inputs[0].dims[2];
            }
            if (st != VELRI_OK) return st;
            size_t work = 0U;
            if (velri_mul_overflow_size((size_t)active_rows, op->inputs[0].dims[1], &work) ||
                work > (size_t)UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
            if (out) {
                out->active_rows = active_rows;
                out->kv_pos = kv_pos;
                out->kv_end = kv_end;
                out->attn_work = (uint32_t)work;
            }
            return VELRI_OK;
        }
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_MASK:
        if (velri_step_is_paged_batch(item->params)) return VELRI_ERR_UNSUPPORTED;
        st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2], &active_rows,
                                        &kv_pos, &kv_end);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
            out->kv_pos = kv_pos;
            out->kv_end = kv_end;
        }
        return VELRI_OK;
    case VELRI_OP_GATHER:
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (!velri_op_gather_has_indices(op) && !velri_step_is_paged_batch(item->params)) {
            st = velri_op_resolve_pos_offset(op->raw.attr.gather.pos_offset, item->params,
                                             &pos_off);
            if (st != VELRI_OK) return st;
        }
        if (out) {
            out->active_rows = active_rows;
            out->pos_offset = pos_off;
        }
        return VELRI_OK;
    case VELRI_OP_SLICE_READ:
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (op->raw.attr.slice_read.row_offset >= (size_t)active_rows) {
            return VELRI_ERR_INVALID;
        }
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_SLICE_WRITE:
        if (velri_step_is_paged_batch(item->params)) return VELRI_ERR_UNSUPPORTED;
        if (op->outputs[0].dtype != VELRI_DTYPE_F32 && op->outputs[0].dtype != VELRI_DTYPE_F16) {
            return VELRI_ERR_UNSUPPORTED;
        }
        st = velri_op_resolve_kv_window(op, item->params, velri_op_kv_logical_max_ctx(op),
                                        &active_rows, &kv_pos, &kv_end);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
            out->kv_pos = kv_pos;
            out->kv_end = kv_end;
        }
        return VELRI_OK;
    case VELRI_OP_BATCHED_MATMUL:
        if (op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D) {
            if (velri_step_is_paged_batch(item->params)) return VELRI_ERR_UNSUPPORTED;
            if (op->inputs[1].dtype != VELRI_DTYPE_F32 && op->inputs[1].dtype != VELRI_DTYPE_F16) {
                return VELRI_ERR_UNSUPPORTED;
            }
            if (op->raw.attr.batched_matmul.dynamic_kv) {
                st = velri_op_resolve_kv_window(op, item->params, velri_op_kv_logical_max_ctx(op),
                                                &active_rows, &kv_pos, &kv_end);
                if (st == VELRI_OK && op->raw.attr.batched_matmul.kv_div > 1U) {
                    kv_end = kv_end / op->raw.attr.batched_matmul.kv_div;
                    if (kv_end > (uint32_t)op->inputs[1].dims[0]) {
                        kv_end = (uint32_t)op->inputs[1].dims[0];
                    }
                } else if (st == VELRI_OK && op->raw.attr.batched_matmul.ring_kv &&
                           kv_end > (uint32_t)op->inputs[1].dims[0]) {
                    kv_end = (uint32_t)op->inputs[1].dims[0];
                }
            } else {
                st = velri_op_active_rows(op, item->params, &active_rows);
                kv_end = (uint32_t)op->inputs[1].dims[0];
            }
        } else {
            st = velri_op_active_rows(op, item->params, &active_rows);
        }
        if (st != VELRI_OK) return st;
        {
            size_t work = 0U;
            if (velri_mul_overflow_size((size_t)active_rows,
                                        (size_t)op->raw.attr.batched_matmul.n_heads, &work) ||
                work > (size_t)UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
            if (out) {
                out->active_rows = active_rows;
                out->kv_pos = kv_pos;
                out->kv_end = kv_end;
                out->attn_work = (uint32_t)work;
            }
        }
        return VELRI_OK;
    case VELRI_OP_CONV1D:
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_DELTA_RULE:
        if (op->raw.attr.delta_rule.head_dim_k > 512U ||
            op->raw.attr.delta_rule.head_dim_v > 512U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (out) {
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    case VELRI_OP_TOPK:
        if (op->raw.attr.topk.dynamic_kv && velri_step_is_paged_batch(item->params)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (op->raw.attr.topk.dynamic_kv) {
            st = velri_op_resolve_kv_pos(item->params, &kv_pos);
            if (st != VELRI_OK) return st;
        }
        if (out) {
            out->active_rows = active_rows;
            out->kv_pos = kv_pos;
        }
        return VELRI_OK;
    case VELRI_OP_INDEXED_LINEAR: {
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        size_t work = 0U;
        if (op->raw.attr.indexed_linear.reduce_sum) {
            if (velri_mul_overflow_size((size_t)active_rows, op->inputs[1].dims[1], &work) ||
                work > (size_t)UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
        } else {
            size_t tr = 0U;
            if (velri_mul_overflow_size((size_t)active_rows, op->inputs[2].dims[1], &tr) ||
                velri_mul_overflow_size(tr, op->inputs[1].dims[1], &work) ||
                work > (size_t)UINT32_MAX) {
                return VELRI_ERR_OVERFLOW;
            }
        }
        if (out) {
            out->active_rows = active_rows;
            out->attn_work = (uint32_t)work;
        }
        return VELRI_OK;
    }
    case VELRI_OP_AXIS_OP: {
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        size_t work = 0U;
        if (velri_mul_overflow_size((size_t)active_rows, op->outputs[0].dims[1], &work) ||
            work > (size_t)UINT32_MAX) {
            return VELRI_ERR_OVERFLOW;
        }
        if (out) {
            out->active_rows = active_rows;
            out->attn_work = (uint32_t)work;
        }
        return VELRI_OK;
    }
    case VELRI_OP_CUSTOM: {
        const velri_ext_host_provider_v1 *prov = nullptr;
        if (item->prepared && item->prepared->kind == CPU_PREP_CUSTOM &&
            item->prepared->u.custom.prov) {
            prov = item->prepared->u.custom.prov;
        } else {
            size_t psize = 0U;
            prov = (const velri_ext_host_provider_v1 *)velri_ext_op_find_provider(
                op->ext_op, VELRI_EXT_ABI_HOST_V1, &psize);
            if (!prov || psize != sizeof(*prov) || !prov->exec) {
                return VELRI_ERR_UNSUPPORTED;
            }
        }
        st = velri_op_active_rows(op, item->params, &active_rows);
        if (st != VELRI_OK) return st;
        if (out) {
            out->custom_prov = prov;
            out->active_rows = active_rows;
        }
        return VELRI_OK;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
}

static velri_status prepare_dispatch_ctx(velri_backend_device *dev, const velri_submit_item *item,
                                         cpu_dispatch_ctx *ctx, size_t *out_work_units) {
    cpu_validated_step vs = {.linear_mode = VELRI_LIN_UNSUPPORTED};
    velri_status st = validate_submit_item_step(dev, item, &vs);
    if (st != VELRI_OK) {
        return st;
    }

    const velri_resolved_op *op = item->op;
    const velri_resolved_region *reg = item->region;
    *ctx = (cpu_dispatch_ctx){
        .dev = dev,
        .vt = dev->vt,
        .w8a8 = dev->w8a8,
        .op = op,
        .region = reg,
        .params = item->params,
        .in_b = item->inputs,
        .out_b = item->outputs,
        .linear_mode = vs.linear_mode,
        .active_rows = vs.active_rows,
        .pos_offset = vs.pos_offset,
        .kv_pos = vs.kv_pos,
        .kv_end = vs.kv_end,
        .elem_count = vs.elem_count,
        .attn_work = vs.attn_work,
        .attn_scale = vs.attn_scale,
        .dct_table = vs.dct_table,
        .custom_prov = vs.custom_prov,
    };

    if (reg) {
        if (reg->kind == VELRI_REGION_SDPA) {
            if (item->prepared && item->prepared->kind == CPU_PREP_SDPA) {
                ctx->sdpa_dk = item->prepared->u.sdpa.dk;
                ctx->sdpa_dv = item->prepared->u.sdpa.dv;
                ctx->sdpa_causal_flags = item->prepared->u.sdpa.causal_flags;
                ctx->sdpa_cache_cap = item->prepared->u.sdpa.cache_cap;
                ctx->sdpa_partial_stride = item->prepared->u.sdpa.partial_stride;
                ctx->sdpa_wide = item->prepared->u.sdpa.wide;
                ctx->sdpa_f16_kv = item->prepared->u.sdpa.f16_kv;
            } else {
                const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
                const uint32_t dv = velri_region_sdpa_dv(reg);
                ctx->sdpa_dk = dk;
                ctx->sdpa_dv = dv;
                ctx->sdpa_causal_flags = (reg->raw.attr.sdpa.causal ? 1U : 0U) |
                                         (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
                ctx->sdpa_cache_cap = (uint32_t)reg->outputs[1].dims[0];
                ctx->sdpa_partial_stride = (dv + 2U + 15U) & ~15U;
                ctx->sdpa_wide = cpu_attn_is_wide(dk, dv);
                ctx->sdpa_f16_kv = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
            }
            ctx->same_kv_cache = (item->outputs[1].mem_handle == item->outputs[2].mem_handle &&
                                  item->outputs[1].byte_offset == item->outputs[2].byte_offset)
                                     ? 1U
                                     : 0U;
            *out_work_units = (size_t)vs.attn_work;
            return VELRI_OK;
        }
        const bool ga_strided_3d =
            reg->kind == VELRI_REGION_GATED_ACT && reg->inputs[0].rank == 3U &&
            (!velri_tensor_view_is_contiguous(&reg->inputs[0]) ||
             !velri_tensor_view_is_contiguous(&reg->inputs[1]));
        if (reg->kind == VELRI_REGION_GATED_ACT && !reg->raw.attr.gated_act.quantize_out &&
            !ga_strided_3d) {
            *out_work_units = (vs.elem_count >= CPU_ELEMWISE_PARALLEL_MIN)
                                  ? ((size_t)vs.elem_count / CPU_ELEMWISE_CHUNK_ELEMS)
                                  : 1U;
        } else {
            *out_work_units = (size_t)vs.active_rows;
        }
        return VELRI_OK;
    }

    size_t work_units = 1U;
    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        ctx->packed_w8a8 = item->uses_packed_weight;
        const bool overlaps = cpu_linear_output_overlaps_input(item, vs.pack_bytes);
        ctx->linear_flags = velri_op_linear_epilogue_flags(op);
#if VELRI_X86_VARIANTS
        if (ctx->linear_mode != VELRI_LIN_W8A8_F32 && ctx->active_rows == 1U &&
            !velri_cpu_is_base_vt(dev->vt) && op->inputs[1].dims[1] >= CPU_GEMV_STREAM_MIN_K &&
            op->inputs[1].strides[0] == op->inputs[1].dims[1] && !overlaps) {
            ctx->linear_flags |= CPU_LINEAR_STREAM_WEIGHTS;
        }
#endif
        if (overlaps) {
            ctx->linear_flags |= CPU_W8A8_DIRECT_ORDER;
        }
        work_units = cpu_linear_work_units(dev, ctx->linear_mode, ctx->active_rows,
                                           (uint32_t)op->inputs[1].dims[0],
                                           (uint32_t)op->inputs[0].dims[1], overlaps,
                                           ctx->packed_w8a8);
        break;
    }
    case VELRI_OP_ACTIVATION:
    case VELRI_OP_VEC_AXPBY:
    case VELRI_OP_VEC_MUL:
        work_units = (ctx->elem_count >= CPU_ELEMWISE_PARALLEL_MIN)
                         ? ((size_t)ctx->elem_count / CPU_ELEMWISE_CHUNK_ELEMS)
                         : 1U;
        break;
    case VELRI_OP_ROPE:
    case VELRI_OP_RMSNORM:
    case VELRI_OP_FWHT:
    case VELRI_OP_LAYERNORM:
    case VELRI_OP_QUANTIZE_ROW:
    case VELRI_OP_MASK:
    case VELRI_OP_GATHER:
        work_units = ctx->active_rows;
        break;
    case VELRI_OP_SOFTMAX:
        if (op->inputs[0].rank == 3U) {
            work_units = (size_t)ctx->attn_work;
        } else if (ctx->active_rows == 1U &&
                   op->inputs[0].dims[1] >= CPU_SOFTMAX_PAR_MIN_COLS) {
            work_units = op->inputs[0].dims[1] / CPU_SOFTMAX_PAR_CHUNK_COLS;
        } else {
            work_units = ctx->active_rows;
        }
        break;
    case VELRI_OP_SLICE_READ:
        work_units = 1U;
        break;
    case VELRI_OP_SLICE_WRITE: {
        uint32_t nkvh = (uint32_t)op->outputs[0].dims[1];
        uint64_t elems = (uint64_t)ctx->active_rows * (uint64_t)nkvh *
                         (uint64_t)op->outputs[0].dims[2];
        if (elems >= (uint64_t)CPU_KV_APPEND_PARALLEL_MIN) {
            work_units = (ctx->active_rows > nkvh) ? (size_t)ctx->active_rows : (size_t)nkvh;
        } else {
            work_units = 1U;
        }
        break;
    }
    case VELRI_OP_BATCHED_MATMUL:
        work_units = (size_t)ctx->attn_work;
        break;
    case VELRI_OP_CONV1D: {
        uint32_t ch = (uint32_t)op->inputs[0].dims[1];
        uint64_t macs = (uint64_t)ctx->active_rows * (uint64_t)ch *
                        (uint64_t)op->raw.attr.conv1d.kernel_size;
        work_units = (macs >= UINT64_C(4096)) ? (size_t)ch : 1U;
        break;
    }
    case VELRI_OP_DELTA_RULE:
        work_units = (size_t)op->raw.attr.delta_rule.n_v_heads;
        break;
    case VELRI_OP_TOPK:
        work_units = (size_t)ctx->active_rows;
        break;
    case VELRI_OP_INDEXED_LINEAR:
        work_units = (size_t)ctx->attn_work;
        break;
    case VELRI_OP_AXIS_OP: {
        uint64_t elems = (uint64_t)ctx->attn_work * (uint64_t)op->outputs[0].dims[2];
        work_units = (elems >= UINT64_C(4096)) ? (size_t)ctx->attn_work : 1U;
        break;
    }
    case VELRI_OP_CUSTOM:
        ctx->host_isa_mask = 0U;
        if (dev->resolved_variant == CPU_ISA_AVX2) {
            ctx->host_isa_mask = VELRI_EXT_HOST_ISA_AVX2;
        } else if (dev->resolved_variant == CPU_ISA_AVX512) {
            ctx->host_isa_mask = VELRI_EXT_HOST_ISA_AVX2 | VELRI_EXT_HOST_ISA_AVX512;
            if (velri_cpu_caps_info()->has_avx512_vnni) {
                ctx->host_isa_mask |= VELRI_EXT_HOST_ISA_AVX512_VNNI;
            }
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        ctx->host_isa_mask |= VELRI_EXT_HOST_ISA_NEON;
#endif
        work_units = cpu_custom_outputs_overlap(item) ? 1U : dev->workers;
        break;
    default:
        break;
    }

    *out_work_units = work_units;
    return VELRI_OK;
}

static const uint32_t *cpu_w8a8_resolve_corr(velri_backend_device *dev, cpu_corr_cache *corr_cache,
                                             const velri_submit_item *item, const void *x_ptr,
                                             uint32_t xs, uint32_t rows, uint32_t depth,
                                             uint64_t min_elems) {
    if (!dev->w8a8 || !dev->w8a8->row_corr || !corr_cache || !corr_cache->values ||
        rows < CPU_GEMV_ROW_THRESHOLD || rows > CPU_CORR_CACHE_MAX_ROWS) {
        return nullptr;
    }
    if (corr_cache->valid && corr_cache->x == x_ptr && corr_cache->xs == xs &&
        corr_cache->rows >= rows && corr_cache->depth == depth) {
        return corr_cache->values;
    }
    if ((uint64_t)rows * (uint64_t)depth < min_elems) {
        return nullptr;
    }
    cpu_w8a8_corr_ctx cctx = {
        .row_corr = dev->w8a8->row_corr,
        .x = (const int8_t *)x_ptr,
        .xs = xs,
        .rows = rows,
        .depth = depth,
        .out = corr_cache->values,
    };
    cpu_run_parallel(dev, (size_t)rows, cpu_w8a8_corr_worker, &cctx);
    corr_cache->valid = true;
    corr_cache->x = x_ptr;
    corr_cache->xs = xs;
    corr_cache->rows = rows;
    corr_cache->depth = depth;
    corr_cache->x_span = cpu_input_span(item, 0U);
    return corr_cache->values;
}

typedef struct {
    velri_backend_device *dev;
    const cpu_kernel_vtable *vt;
    const velri_w8a8_kernel *w8a8;
    velri_linear_mode mode;
    const void *x;
    const float *xsc;
    const uint32_t *pre_corr;
    uint32_t rows;
    uint32_t k;
    uint32_t xs;
    uint32_t n_ops;
    uint64_t panel_w;
    uint64_t total_panels;
    struct {
        const void *w;
        const void *bias;
        const float *wsc;
        void *y;
        uint32_t m;
        uint32_t ws;
        uint32_t ys;
        uint32_t flags;
        uint64_t panel_start;
        uint64_t n_panels;
        bool packed;
    } ops[3];
} cpu_multi_linear_ctx;

static void cpu_multi_linear_run_panels(const cpu_multi_linear_ctx *c, uint64_t p0, uint64_t p1,
                                        uint32_t r0, uint32_t r1, uint8_t *scratch) {
    if (p0 >= p1 || r0 >= r1) {
        return;
    }
    const uint64_t pw = c->panel_w;
    for (uint32_t o = 0U; o < c->n_ops; ++o) {
        const uint64_t os = c->ops[o].panel_start;
        const uint64_t oe = os + c->ops[o].n_panels;
        const uint64_t lo = (p0 > os) ? p0 : os;
        const uint64_t hi = (p1 < oe) ? p1 : oe;
        if (lo >= hi) {
            continue;
        }
        const uint64_t c0_64 = (lo - os) * pw;
        uint64_t c1_64 = (hi - os) * pw;
        if (c1_64 > (uint64_t)c->ops[o].m) {
            c1_64 = (uint64_t)c->ops[o].m;
        }
        cpu_exec_linear_rect(c->dev, c->mode, c->x, c->xs, c->ops[o].w, c->ops[o].ws,
                             c->ops[o].packed, c->ops[o].bias, c->xsc, c->ops[o].wsc,
                             c->ops[o].flags, c->ops[o].y, c->ops[o].ys, r0, r1, (uint32_t)c0_64,
                             (uint32_t)c1_64, c->k, c->pre_corr, scratch);
    }
}

static void cpu_multi_linear_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_multi_linear_ctx *c = (const cpu_multi_linear_ctx *)vctx;
    bool needs_scratch = (c->mode == VELRI_LIN_W8A8_F32) || (c->rows >= CPU_GEMV_ROW_THRESHOLD);
    uint8_t *scratch = needs_scratch ? (uint8_t *)velri_pool_tls_scratch() : nullptr;

    cpu_panel_row_plan plan;
    if (nw > 1U && c->rows >= 24U &&
        cpu_split_2d_panel_rows(c->total_panels, c->rows, c->dev->gemm_mr, wid, nw, &plan)) {
        if (plan.lead_r0 < plan.lead_r1) {
            cpu_multi_linear_run_panels(c, plan.lead_p, plan.lead_p + 1ULL, plan.lead_r0,
                                        plan.lead_r1, scratch);
        }
        if (plan.mid_p0 < plan.mid_p1) {
            cpu_multi_linear_run_panels(c, plan.mid_p0, plan.mid_p1, 0U, c->rows, scratch);
        }
        if (plan.trail_r0 < plan.trail_r1) {
            cpu_multi_linear_run_panels(c, plan.trail_p, plan.trail_p + 1ULL, plan.trail_r0,
                                        plan.trail_r1, scratch);
        }
        return;
    }
    const uint64_t nw64 = (uint64_t)nw;
    const uint64_t w64 = (uint64_t)wid;
    const uint64_t q = c->total_panels / nw64;
    const uint64_t rem = c->total_panels % nw64;
    const uint64_t p0 = w64 * q + (w64 < rem ? w64 : rem);
    const uint64_t p1 = p0 + q + (w64 < rem ? 1ULL : 0ULL);
    cpu_multi_linear_run_panels(c, p0, p1, 0U, c->rows, scratch);
}

static void cpu_multi_linear_rows_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_multi_linear_ctx *c = (const cpu_multi_linear_ctx *)vctx;
    bool needs_scratch = (c->mode == VELRI_LIN_W8A8_F32) || (c->rows >= CPU_GEMV_ROW_THRESHOLD);
    uint8_t *scratch = needs_scratch ? (uint8_t *)velri_pool_tls_scratch() : nullptr;
    uint32_t r0 = 0U, r1 = 0U;
    cpu_split_1d(c->rows, wid, nw, &r0, &r1);
    if (r0 < r1) {
        for (uint32_t o = 0U; o < c->n_ops; ++o) {
            cpu_exec_linear_rect(c->dev, c->mode, c->x, c->xs, c->ops[o].w, c->ops[o].ws,
                                 c->ops[o].packed, c->ops[o].bias, c->xsc, c->ops[o].wsc,
                                 c->ops[o].flags, c->ops[o].y, c->ops[o].ys, r0, r1, 0U,
                                 c->ops[o].m, c->k, c->pre_corr, scratch);
        }
    }
}

static void cpu_multi_linear_seq_worker(void *vctx, size_t wid, size_t nw) {
    (void)wid;
    (void)nw;
    const cpu_multi_linear_ctx *c = (const cpu_multi_linear_ctx *)vctx;
    uint8_t *scratch = (uint8_t *)velri_pool_tls_scratch();
    for (uint32_t o = 0U; o < c->n_ops; ++o) {
        cpu_exec_linear_rect(c->dev, c->mode, c->x, c->xs, c->ops[o].w, c->ops[o].ws,
                             c->ops[o].packed, c->ops[o].bias, c->xsc, c->ops[o].wsc,
                             c->ops[o].flags, c->ops[o].y, c->ops[o].ys, 0U, c->rows, 0U,
                             c->ops[o].m, c->k, nullptr, scratch);
    }
}

static void dispatch_multi_linear_region(velri_backend_device *dev, const velri_submit_item *item,
                                         velri_linear_mode mode, uint32_t rows,
                                         cpu_corr_cache *corr_cache) {
    const velri_resolved_region *reg = item->region;
    const uint64_t want_nr =
        (mode == VELRI_LIN_F64) ? (uint64_t)dev->gemm_nr_f64 : (uint64_t)dev->gemm_nr_f32;
    const uint64_t pw = (mode == VELRI_LIN_W8A8_F32)
                            ? (uint64_t)dev->w8a8->nr
                            : ((rows >= CPU_GEMV_ROW_THRESHOLD)
                                   ? want_nr
                                   : (uint64_t)CPU_GEMM_COL_ALIGN_SMALL);
    cpu_multi_linear_ctx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.dev = dev;
    mctx.vt = dev->vt;
    mctx.w8a8 = dev->w8a8;
    mctx.mode = mode;
    mctx.x = velri_binding_cptr(&item->inputs[0]);
    mctx.xsc = reg->input_present[1] ? (const float *)velri_binding_cptr(&item->inputs[1]) : nullptr;
    mctx.rows = rows;
    mctx.k = (uint32_t)reg->inputs[0].dims[1];
    mctx.xs = (uint32_t)reg->inputs[0].strides[0];
    mctx.n_ops = reg->raw.attr.multi_linear.num_projs;
    mctx.panel_w = pw;

    bool overlaps = false;
    cpu_span y_spans[3];
    for (uint32_t p = 0U; p < mctx.n_ops; ++p) {
        const uint32_t wi = velri_region_proj_w_idx(p);
        const uint32_t bi = velri_region_proj_b_idx(p);
        const uint32_t wsi = velri_region_proj_ws_idx(p);
        const uint32_t mp = (uint32_t)reg->inputs[wi].dims[0];
        const uint64_t np = (pw > 0ULL) ? (((uint64_t)mp + pw - 1ULL) / pw) : 0ULL;
        mctx.ops[p].w = velri_binding_cptr(&item->inputs[wi]);
        mctx.ops[p].bias = reg->input_present[bi] ? velri_binding_cptr(&item->inputs[bi]) : nullptr;
        mctx.ops[p].wsc = reg->input_present[wsi]
                              ? (const float *)velri_binding_cptr(&item->inputs[wsi])
                              : nullptr;
        mctx.ops[p].y = velri_binding_ptr(&item->outputs[p]);
        mctx.ops[p].m = mp;
        mctx.ops[p].ws = (uint32_t)reg->inputs[wi].strides[0];
        mctx.ops[p].ys = (uint32_t)reg->outputs[p].strides[0];
        mctx.ops[p].flags = mctx.ops[p].bias ? VELRI_MATH_EP_FLAG_BIAS : 0U;
        mctx.ops[p].panel_start = mctx.total_panels;
        mctx.ops[p].n_panels = np;
        mctx.ops[p].packed = (item->packed_inputs_mask & (1U << wi)) != 0U;
        if (np > UINT64_MAX - mctx.total_panels) {
            overlaps = true;
        } else {
            mctx.total_panels += np;
        }
        y_spans[p] = cpu_output_span(item, p);
        if (!y_spans[p].bytes) overlaps = true;
    }
    for (uint32_t p = 0U; p < mctx.n_ops && !overlaps; ++p) {
        for (uint32_t q = p + 1U; q < mctx.n_ops; ++q) {
            if (cpu_spans_overlap(y_spans[p], y_spans[q])) overlaps = true;
        }
        for (uint32_t i = 0U; i < reg->num_inputs && !overlaps; ++i) {
            if (!reg->input_present[i]) continue;
            cpu_span ispan = cpu_input_span(item, i);
            if ((item->packed_inputs_mask & (1U << i)) != 0U) {
                velri_weight_packing pk = {0};
                if (velri_cpu_describe_region_weight_pack(dev, reg, i, &pk)) {
                    ispan = (cpu_span){(uintptr_t)velri_binding_cptr(&item->inputs[i]), pk.bytes};
                }
            }
            if (cpu_spans_overlap(y_spans[p], ispan)) overlaps = true;
        }
    }

    if (overlaps || mctx.total_panels == 0ULL) {
        if (overlaps) {
            for (uint32_t o = 0U; o < mctx.n_ops; ++o) {
                mctx.ops[o].flags |= CPU_W8A8_DIRECT_ORDER;
            }
        }
        cpu_run_parallel(dev, 1U, cpu_multi_linear_seq_worker, &mctx);
        return;
    }

#if VELRI_X86_VARIANTS
    if (mode != VELRI_LIN_W8A8_F32 && rows == 1U && !velri_cpu_is_base_vt(dev->vt) &&
        mctx.k >= CPU_GEMV_STREAM_MIN_K) {
        for (uint32_t p = 0U; p < mctx.n_ops; ++p) {
            if (mctx.ops[p].ws == mctx.k) {
                mctx.ops[p].flags |= CPU_LINEAR_STREAM_WEIGHTS;
            }
        }
    }
#endif

    if (mode == VELRI_LIN_W8A8_F32) {
        mctx.pre_corr = cpu_w8a8_resolve_corr(dev, corr_cache, item, mctx.x, mctx.xs, mctx.rows,
                                              mctx.k, UINT64_C(262144));
    }
    if (mctx.rows >= 24U) {
        uint64_t rb = (uint64_t)(dev->gemm_mr > 0U ? dev->gemm_mr : 1U);
        uint64_t total_work = mctx.total_panels * ((uint64_t)mctx.rows / rb);
        size_t work =
            (total_work > (uint64_t)dev->workers) ? dev->workers : (size_t)(total_work ? total_work : 1ULL);
        cpu_run_parallel(dev, work, cpu_multi_linear_worker, &mctx);
    } else if (mctx.rows >= VELRI_CPU_GEMV_ROW_THRESHOLD &&
               mctx.total_panels < (uint64_t)dev->workers) {
        cpu_run_parallel(dev, (size_t)mctx.rows, cpu_multi_linear_rows_worker, &mctx);
    } else {
        const size_t work =
            (mctx.total_panels > (uint64_t)dev->workers) ? dev->workers : (size_t)mctx.total_panels;
        cpu_run_parallel(dev, work, cpu_multi_linear_worker, &mctx);
    }
}

static velri_status dispatch_prepared_item(velri_backend_device *dev, const velri_submit_item *item,
                                           cpu_dispatch_ctx *ctx, size_t work_units,
                                           cpu_corr_cache *corr_cache) {
    const velri_resolved_region *reg = item->region;
    if (reg && reg->kind == VELRI_REGION_MULTI_LINEAR) {
        dispatch_multi_linear_region(dev, item, ctx->linear_mode, ctx->active_rows, corr_cache);
        return VELRI_OK;
    }

    velri_pool *pool = dev->pool;
    size_t use_nw = (pool && dev->workers > 1U && work_units > 1U)
                        ? ((work_units < dev->workers) ? work_units : dev->workers)
                        : 1U;

    const velri_resolved_op *op = item->op;
    if (op && op->kind == VELRI_OP_LINEAR && ctx->linear_mode == VELRI_LIN_W8A8_F32 &&
        (ctx->linear_flags & CPU_W8A8_DIRECT_ORDER) == 0U && pool && use_nw > 1U) {
        ctx->w8a8_pre_corr = cpu_w8a8_resolve_corr(
            dev, corr_cache, item, velri_binding_cptr(&item->inputs[0]),
            (uint32_t)op->inputs[0].strides[0], ctx->active_rows, (uint32_t)op->inputs[0].dims[1],
            UINT64_C(524288));
    }

    if (reg && reg->kind == VELRI_REGION_SDPA) {
        /* Stage 1: append K/V tokens into cache before any worker reads the cache. */
        const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
        const uint32_t dk = ctx->sdpa_dk;
        const uint32_t dv = ctx->sdpa_dv;
        uint64_t kv_elems =
            (uint64_t)ctx->active_rows * (uint64_t)nkvh * (uint64_t)(dk > dv ? dk : dv);
        size_t kv_work = (kv_elems >= (uint64_t)CPU_KV_APPEND_PARALLEL_MIN)
                             ? ((ctx->active_rows > nkvh) ? (size_t)ctx->active_rows : (size_t)nkvh)
                             : 1U;
        cpu_run_parallel(dev, kv_work, cpu_kv_append_worker, ctx);

        /* Stage 2: FlashDecoding Split-KV when active_t * n_heads under-utilizes available cores. */
        const uint32_t total_qh = ctx->attn_work;
        const uint32_t cache_cap = ctx->sdpa_cache_cap;
        uint64_t end64 = (uint64_t)ctx->kv_pos + (uint64_t)ctx->active_rows;
        uint32_t eff_kv = (end64 > (uint64_t)cache_cap) ? cache_cap : (uint32_t)end64;
        if (reg->raw.attr.sdpa.sliding_window > 0U && eff_kv > reg->raw.attr.sdpa.sliding_window) {
            eff_kv = reg->raw.attr.sdpa.sliding_window;
        }
        bool ran_splitkv = false;
        if (!velri_step_is_paged_batch(ctx->params) &&
            reg->raw.attr.sdpa.sparse_block_size == 0U && dev->workers > 1U && total_qh > 0U &&
            (size_t)total_qh < dev->workers && eff_kv >= CPU_SPLITKV_MIN_KV) {
            const uint32_t partial_stride = ctx->sdpa_partial_stride;
            size_t floats_per_split = (size_t)total_qh * (size_t)partial_stride;
            uint32_t max_splits_mem =
                (floats_per_split > 0U)
                    ? (uint32_t)((size_t)CPU_SPLITKV_SLOT_FLOATS / floats_per_split)
                    : 0U;
            uint32_t max_splits_kv = eff_kv / CPU_SPLITKV_MIN_KEYS_PER_SPLIT;
            uint32_t n_splits = (uint32_t)((dev->workers + (size_t)total_qh - 1U) / total_qh);
            if (n_splits > max_splits_mem) n_splits = max_splits_mem;
            if (n_splits > max_splits_kv) n_splits = max_splits_kv;
            if (n_splits > CPU_SPLITKV_MAX_SPLITS) n_splits = CPU_SPLITKV_MAX_SPLITS;
            if (n_splits >= 2U) {
                int skv_slot = cpu_acquire_slot(dev->splitkv_busy, CPU_SPLITKV_SLOTS);
                if (skv_slot >= 0) {
                    cpu_splitkv_ctx sctx = {
                        .base = ctx,
                        .partials = dev->splitkv_slots[skv_slot],
                        .partial_stride = partial_stride,
                        .n_splits = n_splits,
                        .dk = dk,
                        .dv = dv,
                        .causal_flags = ctx->sdpa_causal_flags,
                        .cache_cap = cache_cap,
                        .wide = ctx->sdpa_wide,
                        .f16_kv = ctx->sdpa_f16_kv,
                    };
                    velri_pool_parallel_for(pool, (size_t)total_qh * (size_t)n_splits,
                                            cpu_sdpa_splitkv_worker, &sctx);
                    cpu_run_parallel(dev, (size_t)total_qh, cpu_sdpa_splitkv_reduce_worker, &sctx);
                    cpu_release_slot(dev->splitkv_busy, CPU_SPLITKV_SLOTS, skv_slot);
                    ran_splitkv = true;
                }
            }
        }
        if (!ran_splitkv) {
            cpu_run_parallel(dev, work_units, cpu_op_worker, ctx);
        }
        return VELRI_OK;
    }

    /* 2-pass parallel single-row softmax for large vocabularies (e.g. 32k..262k logits). */
    if (op && op->kind == VELRI_OP_SOFTMAX && op->inputs[0].rank == 2U && ctx->active_rows == 1U &&
        pool && use_nw > 1U && op->inputs[0].dims[1] >= CPU_SOFTMAX_PAR_MIN_COLS) {
        size_t n_chunks = use_nw;
        if (n_chunks > CPU_SOFTMAX_PAR_MAX_CHUNKS) {
            n_chunks = CPU_SOFTMAX_PAR_MAX_CHUNKS;
        }
        float chunk_max[CPU_SOFTMAX_PAR_MAX_CHUNKS];
        float chunk_sum[CPU_SOFTMAX_PAR_MAX_CHUNKS];
        cpu_softmax_par_ctx sm_ctx = {
            .vt = dev->vt,
            .x = (const float *)velri_binding_cptr(&item->inputs[0]),
            .y = (float *)velri_binding_ptr(&item->outputs[0]),
            .cols = (uint32_t)op->inputs[0].dims[1],
            .chunk_max = chunk_max,
            .chunk_sum = chunk_sum,
            .global_max = kCpuNegInfSentinel,
            .inv_sum = 0.0f,
        };
        velri_pool_parallel(pool, n_chunks, cpu_softmax_stats_worker, &sm_ctx);
        float gm = kCpuNegInfSentinel;
        for (size_t i = 0U; i < n_chunks; ++i) {
            if (chunk_max[i] > gm) {
                gm = chunk_max[i];
            }
        }
        float total_sum = 0.0f;
        if (gm > kCpuNegInfCutoff) {
            for (size_t i = 0U; i < n_chunks; ++i) {
                if (chunk_sum[i] > 0.0f && chunk_max[i] > kCpuNegInfCutoff) {
                    total_sum += chunk_sum[i] * expf(chunk_max[i] - gm);
                }
            }
        }
        sm_ctx.global_max = gm;
        sm_ctx.inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        velri_pool_parallel(pool, n_chunks, cpu_softmax_norm_worker, &sm_ctx);
        return VELRI_OK;
    }

    cpu_run_parallel(dev, work_units, cpu_op_worker, ctx);
    return VELRI_OK;
}

velri_status velri_cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !validate_submit_item(item)) {
        return VELRI_ERR_INVALID;
    }
    cpu_dispatch_ctx ctx;
    size_t work_units = 1U;
    velri_status st = prepare_dispatch_ctx(dev, item, &ctx, &work_units);
    if (st != VELRI_OK) {
        return st;
    }
    const bool use_corr = (dev->w8a8 && dev->w8a8->row_corr && dev->workers > 1U);
    int corr_slot = use_corr ? cpu_acquire_slot(dev->corr_busy, CPU_CORR_SLOTS) : -1;
    cpu_corr_cache corr_cache = {
        .valid = false,
        .values = (corr_slot >= 0) ? dev->corr_slots[corr_slot] : nullptr,
    };
    velri_os_affinity_guard batch_guard = {0};
    velri_pool_batch_begin(dev->pool, &batch_guard);
    st = dispatch_prepared_item(dev, item, &ctx, work_units, &corr_cache);
    velri_pool_batch_end(&batch_guard);
    cpu_release_slot(dev->corr_busy, CPU_CORR_SLOTS, corr_slot);
    return st;
}

static void cpu_invalidate_corr_cache(cpu_corr_cache *corr_cache, const velri_submit_item *items,
                                      uint32_t count) {
    if (!corr_cache || !corr_cache->valid) {
        return;
    }
    for (uint32_t idx = 0U; idx < count; ++idx) {
        const uint32_t n_out =
            items[idx].region ? items[idx].region->num_outputs : items[idx].op->num_outputs;
        for (uint32_t o = 0U; o < n_out; ++o) {
            if (cpu_spans_overlap(cpu_output_span(&items[idx], o), corr_cache->x_span)) {
                corr_cache->valid = false;
                return;
            }
        }
    }
}

velri_status velri_cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !items || count == 0U) {
        return VELRI_ERR_INVALID;
    }

    /* Pre-validate every item cheaply before mutating any state or output (Backend Contract v6),
     * then assemble full `cpu_dispatch_ctx` lazily per item. */
    for (uint32_t k = 0U; k < count; ++k) {
        if (!validate_submit_item(&items[k])) {
            return VELRI_ERR_INVALID;
        }
        velri_status vst = validate_submit_item_step(dev, &items[k], nullptr);
        if (vst != VELRI_OK) {
            return vst;
        }
    }

    const bool use_corr = (dev->w8a8 && dev->w8a8->row_corr && dev->workers > 1U);
    int corr_slot = use_corr ? cpu_acquire_slot(dev->corr_busy, CPU_CORR_SLOTS) : -1;
    cpu_corr_cache corr_cache = {
        .valid = false,
        .values = (corr_slot >= 0) ? dev->corr_slots[corr_slot] : nullptr,
    };

    velri_os_affinity_guard batch_guard = {0};
    velri_pool_batch_begin(dev->pool, &batch_guard);

    velri_status final_st = VELRI_OK;
    for (uint32_t i = 0U; i < count; ++i) {
        cpu_dispatch_ctx local_ctx;
        size_t local_work = 1U;
        velri_status pst = prepare_dispatch_ctx(dev, &items[i], &local_ctx, &local_work);
        if (pst != VELRI_OK) {
            final_st = (i > 0U) ? VELRI_ERR_EXEC : pst;
            break;
        }
        velri_status st = dispatch_prepared_item(dev, &items[i], &local_ctx, local_work, &corr_cache);
        if (st != VELRI_OK) {
            final_st = (i > 0U) ? VELRI_ERR_EXEC : st;
            break;
        }
        cpu_invalidate_corr_cache(&corr_cache, &items[i], 1U);
    }

    velri_pool_batch_end(&batch_guard);
    cpu_release_slot(dev->corr_busy, CPU_CORR_SLOTS, corr_slot);
    return final_st;
}
