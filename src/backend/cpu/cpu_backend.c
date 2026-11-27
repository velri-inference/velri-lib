#include "cpu_internal.h"
#include "pool.h"
#include "w8a8.h"
#include "w8a8_layout.h"
#include <stdio.h>
#include <string.h>

/*
 * Built-in CPU Backend wrapping Slang AOT kernels (`entry_cpu.slang`) and `velri_pool`.
 *
 * Single X-macro kernel table generates declarations, vtable struct, and ISA profiles
 * (base + optional x86-64 AVX2/AVX-512 fat-binary dispatch).
 *
 * Concurrency:
 *   Multiple slots may call `submit` concurrently. A non-blocking atomic flag guards
 *   shared `velri_pool` usage; if another slot holds the pool, the second caller runs
 *   directly on its own thread without blocking or corrupting pool state.
 */

enum {
    CPU_MIN_ALIGN_BYTES        = 64U,
    CPU_GEMV_ROW_THRESHOLD     = 4U,
    CPU_W8A8_DIRECT_ORDER      = 1U << 3, /* kLinearFlagDirectOrder in epilogue.slang */
    CPU_LINEAR_STREAM_WEIGHTS  = 1U << 4, /* kLinearFlagStreamWeights in epilogue.slang */
    CPU_LINEAR_ALIGNED_WEIGHTS = 1U << 5, /* kLinearFlagAlignedWeights in epilogue.slang */
    CPU_GEMV_STREAM_MIN_K      = 256U,
    CPU_GEMM_ROW_BLOCK         = 6U,
    CPU_GEMM_COL_ALIGN_SMALL   = 4U,
    CPU_GEMM_COL_ALIGN_MED     = 16U,
    CPU_GEMM_COL_ALIGN_F64     = 32U,
    CPU_GEMM_COL_ALIGN_F32     = 64U,
    CPU_ELEMWISE_PARALLEL_MIN  = 4096U,
    CPU_ELEMWISE_CHUNK_ELEMS   = 2048U,
    CPU_KV_APPEND_PARALLEL_MIN = 4096U
};

typedef void (*slang_attn_fn)(const float *, uint32_t, const float *, uint32_t, uint32_t,
                              const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t,
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                              float, uint32_t, uint32_t);

#define DECL_BASE(NAME, SIG) extern void velri_slang_base_##NAME SIG;
SLANG_CPU_KERNELS(DECL_BASE)
#undef DECL_BASE

#if VELRI_X86_VARIANTS
#define DECL_AVX2(NAME, SIG) extern void velri_slang_avx2_##NAME SIG;
#define DECL_AVX512(NAME, SIG) extern void velri_slang_avx512_##NAME SIG;
SLANG_CPU_KERNELS(DECL_AVX2)
SLANG_CPU_KERNELS(DECL_AVX512)
#undef DECL_AVX2
#undef DECL_AVX512
#endif

#define INIT_BASE(NAME, SIG) .NAME = velri_slang_base_##NAME,
static const slang_cpu_vtable g_vt_base = {SLANG_CPU_KERNELS(INIT_BASE)};
#undef INIT_BASE

#if VELRI_X86_VARIANTS
#define INIT_AVX2(NAME, SIG) .NAME = velri_slang_avx2_##NAME,
#define INIT_AVX512(NAME, SIG) .NAME = velri_slang_avx512_##NAME,
static const slang_cpu_vtable g_vt_avx2 = {SLANG_CPU_KERNELS(INIT_AVX2)};
static const slang_cpu_vtable g_vt_avx512 = {SLANG_CPU_KERNELS(INIT_AVX512)};
#if VELRI_HAS_SLANG_CPU_DOT
#define DECL_DOT(NAME, SIG) extern void velri_slang_dot_##NAME SIG;
#define INIT_DOT(NAME, SIG) .NAME = velri_slang_dot_##NAME,
SLANG_CPU_W8A8_KERNELS(DECL_DOT)
extern uint32_t velri_slang_dot_packed_stride(uint32_t depth);
static const slang_cpu_vtable g_vt_avx512_dot = {
    SLANG_CPU_COMMON_KERNELS(INIT_AVX512) SLANG_CPU_W8A8_KERNELS(INIT_DOT)
};
#undef DECL_DOT
#undef INIT_DOT
#endif
#undef INIT_AVX2
#undef INIT_AVX512
#endif

static const slang_cpu_vtable *resolve_slang_vt(velri_cpu_variant variant) {
    if (!velri_cpu_variant_supported(variant)) {
        return nullptr;
    }
    velri_cpu_variant r = velri_cpu_resolve_variant(variant);
#if VELRI_X86_VARIANTS
#if VELRI_HAS_SLANG_CPU_DOT
    if (r == VELRI_CPU_AVX512 && velri_get_cpu_info()->has_avx512_vnni) return &g_vt_avx512_dot;
#endif
    if (r == VELRI_CPU_AVX512) return &g_vt_avx512;
    if (r == VELRI_CPU_AVX2) return &g_vt_avx2;
#endif
    return (r == VELRI_CPU_BASE) ? &g_vt_base : nullptr;
}

struct velri_backend_device {
    velri_pool *pool;
    size_t workers;
    const slang_cpu_vtable *vt;
#if VELRI_C23_W8A8
    const velri_w8a8_kernel *w8a8;
#endif
    atomic_flag pool_busy;
};

/* ---- 1. Registration ---- */

static velri_status cpu_enumerate_devices(uint32_t *out_count) {
    if (!out_count) {
        return VELRI_ERR_INVALID;
    }
    *out_count = 1U;
    return VELRI_OK;
}

/* ---- 2. Device ---- */

static velri_status cpu_open_device(uint32_t local_index, const void *cfg,
                                    velri_backend_device **out_dev) {
    if (local_index != 0U || !out_dev) {
        return VELRI_ERR_NOT_FOUND;
    }
    const velri_cpu_open_cfg *ocfg = (const velri_cpu_open_cfg *)cfg;
    velri_cpu_variant req_var = ocfg ? ocfg->variant : VELRI_CPU_AUTO;
    const slang_cpu_vtable *vt = resolve_slang_vt(req_var);
    if (!vt) {
        return VELRI_ERR_UNSUPPORTED;
    }

    velri_backend_device *dev = (velri_backend_device *)calloc(1U, sizeof(*dev));
    if (!dev) {
        return VELRI_ERR_NOMEM;
    }

    size_t nw = ocfg ? ocfg->workers : 0U;
    if (nw == 0U) {
        if (ocfg && ocfg->use_physical_cores) {
            uint32_t cores = velri_os_available_physical_cores();
            if (cores > 0U) {
                nw = cores > ocfg->reserve_cores ? cores - ocfg->reserve_cores : 1U;
            }
        }
        if (nw == 0U) {
            const velri_cpu_info *ci = velri_get_cpu_info();
            int hw = ci->hardware_threads > 0 ? ci->hardware_threads : 1;
            nw = (size_t)(hw > 16 ? hw / 2 : hw);
            if (ocfg && ocfg->use_physical_cores && ocfg->reserve_cores > 0U) {
                nw = nw > ocfg->reserve_cores ? nw - ocfg->reserve_cores : 1U;
            }
        }
        if (nw > (size_t)VELRI_POOL_MAX_WORKERS) {
            nw = (size_t)VELRI_POOL_MAX_WORKERS;
        }
    }
    dev->workers = nw;
    dev->vt = vt;
#if VELRI_C23_W8A8
    dev->w8a8 = &velri_w8a8_portable;
#if VELRI_X86_VARIANTS
    velri_cpu_variant variant = velri_cpu_resolve_variant(req_var);
    if (variant == VELRI_CPU_AVX2 || variant == VELRI_CPU_AVX512)
        dev->w8a8 = &velri_w8a8_avx2;
    if (variant == VELRI_CPU_AVX512 && velri_get_cpu_info()->has_avx512_vnni)
        dev->w8a8 = &velri_w8a8_vnni;
#endif
#endif
    atomic_flag_clear(&dev->pool_busy);

    if (nw > 1U) {
        velri_status st = velri_pool_create(nw, &dev->pool);
        if (st != VELRI_OK) {
            free(dev);
            return st;
        }
    }
    *out_dev = dev;
    return VELRI_OK;
}

static velri_status cpu_query_caps(const velri_backend_device *dev, velri_device_caps *out_caps) {
    if (!dev || !out_caps) {
        return VELRI_ERR_INVALID;
    }
    memset(out_caps, 0, sizeof(*out_caps));
    snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "%s", "cpu");
    snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Slang AOT CPU (workers=%zu)",
             dev->workers);
    out_caps->local_index = 0U;
    out_caps->is_host_memory = true;
    out_caps->is_uma = true;
    out_caps->mem_total_known = false;
    out_caps->mem_total_bytes = 0U;
    out_caps->min_align_bytes = CPU_MIN_ALIGN_BYTES;
    out_caps->cpu_workers = (uint32_t)dev->workers;
    return VELRI_OK;
}

static void cpu_close_device(velri_backend_device *dev) {
    if (!dev) {
        return;
    }
    velri_pool_destroy(dev->pool);
    free(dev);
}

/* ---- 3. Memory ---- */

static velri_status cpu_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                              void **out_mem_handle) {
    (void)dev;
    if (!out_mem_handle) {
        return VELRI_ERR_INVALID;
    }
    size_t eff_align = 0U, alloc_bytes = 0U;
    velri_status st =
        velri_calc_alloc_bytes(bytes, align, CPU_MIN_ALIGN_BYTES, &eff_align, &alloc_bytes);
    if (st != VELRI_OK) {
        return st;
    }
    void *p = velri_os_aligned_alloc(eff_align, alloc_bytes);
    if (!p) {
        return VELRI_ERR_NOMEM;
    }
    *out_mem_handle = p;
    return VELRI_OK;
}

static void cpu_free(velri_backend_device *dev, void *mem_handle) {
    (void)dev;
    velri_os_aligned_free(mem_handle);
}

static velri_status cpu_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                    const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    if (!dst_ram || !velri_binding_range_valid(src, bytes)) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memcpy(dst_ram, velri_binding_cptr(src), bytes);
    }
    return VELRI_OK;
}

static velri_status cpu_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                      const void *src_ram, size_t bytes) {
    (void)dev;
    if (!src_ram || !velri_binding_range_valid(dst, bytes)) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memcpy(velri_binding_ptr(dst), src_ram, bytes);
    }
    return VELRI_OK;
}

static velri_status cpu_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes) {
    if (!dev || !mem_handle) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memset(mem_handle, 0, bytes);
    }
    return VELRI_OK;
}

/* ---- 4. Preparation ---- */

static velri_status cpu_query_operation(const velri_backend_device *dev,
                                        const velri_resolved_op *op) {
    if (!dev || !op) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_op_validate(op);
    if (st == VELRI_OK && op->kind == VELRI_OP_ATTENTION && op->outputs[1].dtype != VELRI_DTYPE_F32)
        return VELRI_ERR_UNSUPPORTED;
    return st;
}

struct velri_prepared_op { bool packed_w8a8; };
static const velri_prepared_op cpu_packed_w8a8 = {.packed_w8a8 = true};

static bool cpu_describe_weight(const velri_backend_device *dev, const velri_resolved_op *op,
                                uint32_t input, velri_weight_packing *out) {
    if (op->kind != VELRI_OP_LINEAR || input != 1 ||
        velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32)
        return false;
    const velri_tensor_view *w = &op->inputs[input];
    size_t channels;
    if (w->byte_offset != 0 || w->strides[1] != 1 || w->strides[0] > UINT32_MAX ||
        w->dims[0] > UINT32_MAX || w->dims[1] > UINT32_MAX ||
        velri_align_up_overflow(w->dims[0], VELRI_W8A8_SIGNED_PANEL_WIDTH, &channels) ||
        velri_mul_overflow_size(channels, w->dims[1], &out->bytes))
        return false;
#if VELRI_HAS_SLANG_CPU_DOT
    if (dev->vt == &g_vt_avx512_dot &&
        !(VELRI_C23_W8A8 && velri_w8a8_panel_shape(w->dims[0], w->dims[1]))) {
        size_t native_bytes;
        if (velri_mul_overflow_size(w->dims[0], velri_slang_dot_packed_stride((uint32_t)w->dims[1]),
                                    &native_bytes)) return false;
        if (native_bytes > out->bytes) out->bytes = native_bytes;
    }
#else
    (void)dev;
#endif
    out->channels = (uint32_t)w->dims[0];
    out->depth = (uint32_t)w->dims[1];
    out->stride = (uint32_t)w->strides[0];
    return true;
}

static void cpu_pack_weight(const velri_backend_device *dev, const velri_weight_packing *p,
                            const void *source, void *dst) {
#if VELRI_C23_W8A8
    if (dev->w8a8->pack && velri_w8a8_panel_shape(p->channels, p->depth)) {
        dev->w8a8->pack(source, p->stride, p->channels, p->depth, dst);
        return;
    }
#endif
    dev->vt->pack_w8a8(source, p->stride, p->channels, p->depth, dst);
}

const velri_device_hooks velri_cpu_device_hooks = {
    .packed_weight_op = &cpu_packed_w8a8,
    .describe_weight = cpu_describe_weight,
    .pack_weight = cpu_pack_weight,
};

/* ---- 5. Execution ---- */

typedef struct {
    const slang_cpu_vtable *vt;
    bool packed_w8a8;
#if VELRI_C23_W8A8
    const velri_w8a8_kernel *w8a8;
    const uint32_t *w8a8_pre_corr;
#endif
    const velri_resolved_op *op;
    const velri_buffer_binding *in_b;
    const velri_buffer_binding *out_b;
    uint32_t active_rows;
    uint32_t pos_offset;
    uint32_t kv_pos;
    uint32_t elem_count;
    uint32_t attn_work;
    uint32_t same_kv_cache;
    float attn_scale;
    velri_linear_mode linear_mode;
    uint32_t linear_flags;
} cpu_dispatch_ctx;

/* Physical host bindings can overlap even when the graph uses separate storage IDs.
   Keep the direct tile traversal when writes could change a later input read. */
static bool cpu_linear_output_overlaps_input(const velri_submit_item *item, size_t packed_bytes) {
    const velri_resolved_op *op = item->op;
    size_t start, end;
    if (velri_tensor_view_byte_span(&op->outputs[0], &start, &end) != VELRI_OK) return true;
    const uintptr_t y = (uintptr_t)velri_binding_cptr(&item->outputs[0]);
    const size_t y_bytes = end - start;
    for (uint32_t i = 0; i < op->num_inputs; ++i) {
        if (!op->input_present[i]) continue;
        const uintptr_t x = (uintptr_t)velri_binding_cptr(&item->inputs[i]);
        if (x >= y) {
            if (x - y < y_bytes) return true;
        } else if (i == 1U && packed_bytes) {
            if (y - x < packed_bytes) return true;
        } else {
            if (velri_tensor_view_byte_span(&op->inputs[i], &start, &end) != VELRI_OK) return true;
            if (y - x < end - start) return true;
        }
    }
    return false;
}

static void cpu_kv_append_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_dispatch_ctx *c = (const cpu_dispatch_ctx *)vctx;
    const velri_resolved_op *op = c->op;
    uint32_t nkvh = op->raw.attr.attention.n_kv_heads;
    uint32_t dk = op->raw.attr.attention.head_dim;
    uint32_t dv = velri_op_attn_dv(op);
    uint32_t k_stride = (uint32_t)op->inputs[1].strides[0];
    uint32_t v_stride = (uint32_t)op->inputs[2].strides[0];
    const float *k_in = (const float *)velri_binding_cptr(&c->in_b[1]);
    const float *v_in = (const float *)velri_binding_cptr(&c->in_b[2]);
    float *k_cache = (float *)velri_binding_ptr(&c->out_b[1]);
    float *v_cache = (float *)velri_binding_ptr(&c->out_b[2]);

    /* During prefill (active_rows >= nw), split tokens across all workers instead of only nkvh
     * workers so GQA models with small n_kv_heads (e.g. 4) use all cores for KV append. */
    if (nw > 1U && c->active_rows > nkvh) {
        uint32_t t0 = 0U, t1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &t0, &t1);
        if (t0 >= t1) return;
        c->vt->kv_append_f32(k_in + (size_t)t0 * k_stride, k_stride,
                             v_in + (size_t)t0 * v_stride, v_stride,
                             k_cache, (uint32_t)op->outputs[1].strides[0],
                             (uint32_t)op->outputs[1].strides[1],
                             v_cache, (uint32_t)op->outputs[2].strides[0],
                             (uint32_t)op->outputs[2].strides[1],
                             c->same_kv_cache, 0U, nkvh, t1 - t0, c->kv_pos + t0, dk, dv);
        return;
    }

    uint32_t kvh0 = 0U, kvh1 = 0U;
    cpu_split_1d(nkvh, wid, nw, &kvh0, &kvh1);
    if (kvh0 >= kvh1) return;
    c->vt->kv_append_f32(k_in, k_stride, v_in, v_stride, k_cache,
                         (uint32_t)op->outputs[1].strides[0], (uint32_t)op->outputs[1].strides[1],
                         v_cache, (uint32_t)op->outputs[2].strides[0],
                         (uint32_t)op->outputs[2].strides[1], c->same_kv_cache, kvh0, kvh1,
                         c->active_rows, c->kv_pos, dk, dv);
}

static void cpu_op_worker(void *vctx, size_t wid, size_t nw) {
    const cpu_dispatch_ctx *c = (const cpu_dispatch_ctx *)vctx;
    const velri_resolved_op *op = c->op;
    const slang_cpu_vtable *vt = c->vt;

    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        uint32_t rows = c->active_rows;
        uint32_t m = (uint32_t)op->inputs[1].dims[0];
        uint32_t k = (uint32_t)op->inputs[0].dims[1];
        uint32_t xs = (uint32_t)op->inputs[0].strides[0];
        uint32_t ws = (uint32_t)op->inputs[1].strides[0];
        uint32_t ys = (uint32_t)op->outputs[0].strides[0];
        uint32_t r0 = 0U, r1 = rows, c0 = 0U, c1 = m;

        uint64_t col_min = (c->linear_mode == VELRI_LIN_W8A8_F32)
                               ? (uint64_t)CPU_GEMM_COL_ALIGN_F32
                               : (uint64_t)CPU_GEMM_COL_ALIGN_MED;
        /* When a W8A8 GEMM has an exact half-panel remainder (e.g. 88 panels on 16 threads = 5.5
         * panels/thread), pair adjacent same-CCD workers so each pair shares only its middle panel
         * across rows (eliminating 9% tail imbalance without duplicating DRAM weight traffic). */
        uint32_t mid_r0 = 0U, mid_r1 = 0U, mid_c0 = 0U, mid_c1 = 0U;
        bool has_mid_slice = false;
        if (c->linear_mode == VELRI_LIN_W8A8_F32 &&
            (c->linear_flags & CPU_W8A8_DIRECT_ORDER) == 0U &&
            rows >= 32U && nw >= 2U && (nw & 1U) == 0U &&
            (uint64_t)m >= (uint64_t)nw * col_min) {
            uint64_t panels = ((uint64_t)m + col_min - 1ULL) / col_min;
            if (panels % (uint64_t)nw != 0ULL && (panels * 2ULL) % (uint64_t)nw == 0ULL) {
                uint64_t pair = (uint64_t)(wid / 2U);
                uint64_t half = (uint64_t)(wid & 1U);
                uint64_t pair_panels = panels / (uint64_t)(nw / 2U);
                uint64_t base_p = pair * pair_panels;
                uint64_t full_p = pair_panels / 2ULL;
                uint64_t mid_p = base_p + full_p;
                uint32_t mid_r = ((rows / 2U) / (uint32_t)CPU_GEMM_ROW_BLOCK) *
                                 (uint32_t)CPU_GEMM_ROW_BLOCK;
                if (mid_r == 0U) mid_r = rows / 2U;
                uint64_t bc0 = (half == 0ULL ? base_p : mid_p + 1ULL) * col_min;
                uint64_t bc1 = (half == 0ULL ? mid_p : base_p + pair_panels) * col_min;
                if (bc1 > m) bc1 = m;
                c0 = (uint32_t)bc0;
                c1 = (uint32_t)bc1;
                mid_c0 = (uint32_t)(mid_p * col_min);
                uint64_t mc1 = (mid_p + 1ULL) * col_min;
                mid_c1 = (uint32_t)(mc1 > m ? m : mc1);
                mid_r0 = (half == 0ULL) ? 0U : mid_r;
                mid_r1 = (half == 0ULL) ? mid_r : rows;
                has_mid_slice = (mid_c0 < mid_c1 && mid_r0 < mid_r1);
            }
        }
        if (has_mid_slice) {
            /* Full-panel slice [r0..r1) x [c0..c1) + shared half-panel [mid_r0..mid_r1) x [mid_c0..mid_c1). */
        } else if (rows >= CPU_GEMV_ROW_THRESHOLD &&
                   (uint64_t)m < (uint64_t)nw * col_min &&
                   (uint64_t)rows >= (uint64_t)nw * (uint64_t)CPU_GEMM_ROW_BLOCK) {
            uint64_t panels = (uint64_t)m / col_min;
            uint64_t nc = 1ULL;
            if ((uint64_t)m % col_min == 0ULL && panels >= 2ULL) {
                for (uint64_t g = panels; g >= 2ULL; --g) {
                    if ((uint64_t)nw % g == 0ULL && panels % g == 0ULL) {
                        uint64_t nr = (uint64_t)nw / g;
                        if ((uint64_t)rows >= nr * (uint64_t)CPU_GEMM_ROW_BLOCK) {
                            nc = g;
                            break;
                        }
                    }
                }
            }
            if (nc > 1ULL) {
                /* 2D split (adjacent workers share one column group in L3 and divide rows evenly). */
                uint64_t nr = (uint64_t)nw / nc;
                uint64_t cid = (uint64_t)wid / nr;
                uint64_t rid = (uint64_t)wid % nr;
                uint64_t p_per_c = panels / nc;
                c0 = (uint32_t)(cid * p_per_c * col_min);
                c1 = (uint32_t)((cid + 1ULL) * p_per_c * col_min);
                uint64_t rb = (uint64_t)CPU_GEMM_ROW_BLOCK;
                uint64_t br0 = (((uint64_t)rows * rid) / nr);
                uint64_t br1 = (((uint64_t)rows * (rid + 1ULL)) / nr);
                if (rid > 0ULL) br0 = (br0 / rb) * rb;
                if (rid + 1ULL < nr) br1 = (br1 / rb) * rb;
                if (br0 >= br1) return;
                r0 = (uint32_t)br0;
                r1 = (uint32_t)br1;
            } else {
                uint64_t rb = (uint64_t)CPU_GEMM_ROW_BLOCK;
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
            if (rows >= CPU_GEMV_ROW_THRESHOLD) {
                uint64_t want = (c->linear_mode == VELRI_LIN_F64)
                                    ? (uint64_t)CPU_GEMM_COL_ALIGN_F64
                                    : (uint64_t)CPU_GEMM_COL_ALIGN_F32;
                if ((uint64_t)m >= (uint64_t)nw * want) align = want;
                else if ((uint64_t)m >= (uint64_t)nw * (uint64_t)CPU_GEMM_COL_ALIGN_MED)
                    align = (uint64_t)CPU_GEMM_COL_ALIGN_MED;
            }
            uint64_t cblocks = ((uint64_t)m + align - 1ULL) / align;
            uint64_t bc0 = ((cblocks * (uint64_t)wid) / (uint64_t)nw) * align;
            uint64_t bc1 = ((cblocks * (uint64_t)(wid + 1U)) / (uint64_t)nw) * align;
            if (bc1 > m) bc1 = m;
            if (bc0 >= bc1) return;
            c0 = (uint32_t)bc0;
            c1 = (uint32_t)bc1;
        }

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

        switch (c->linear_mode) {
        case VELRI_LIN_F32:
            vt->linear_f32((const float *)x, xs, (const float *)w, ws, (const float *)bias, flags,
                           (float *)y, ys, r0, r1, c0, c1, k);
            break;
        case VELRI_LIN_F16_F32:
            vt->linear_f16_f32((const uint16_t *)x, xs, (const uint16_t *)w, ws,
                               (const float *)bias, flags, (float *)y, ys, r0, r1, c0, c1, k);
            break;
        case VELRI_LIN_BF16_F32:
            vt->linear_bf16_f32((const uint16_t *)x, xs, (const uint16_t *)w, ws,
                                (const float *)bias, flags, (float *)y, ys, r0, r1, c0, c1, k);
            break;
        case VELRI_LIN_F32X_BF16W:
            vt->linear_f32x_bf16w((const float *)x, xs, (const uint16_t *)w, ws,
                                  (const float *)bias, flags, (float *)y, ys, r0, r1, c0, c1, k);
            break;
        case VELRI_LIN_F64:
            vt->linear_f64((const double *)x, xs, (const double *)w, ws, (const double *)bias,
                           flags, (double *)y, ys, r0, r1, c0, c1, k);
            break;
        case VELRI_LIN_W8A8_F32:
#if VELRI_C23_W8A8
            if (c->w8a8) {
                bool native_layout = c->packed_w8a8 && c->w8a8->pack;
                bool direct = (flags & CPU_W8A8_DIRECT_ORDER) != 0;
                if (native_layout || (!direct && r1 - r0 >= CPU_GEMV_ROW_THRESHOLD)) {
                    c->w8a8->run(x, xs, w, ws, c->packed_w8a8, bias, xsc, wsc, y, ys,
                                 r0, r1, c0, c1, k, direct, c->w8a8_pre_corr);
                    if (has_mid_slice) {
                        c->w8a8->run(x, xs, w, ws, c->packed_w8a8, bias, xsc, wsc, y, ys,
                                     mid_r0, mid_r1, mid_c0, mid_c1, k, direct, c->w8a8_pre_corr);
                    }
                    break;
                }
            }
#endif
            if (c->packed_w8a8) {
                vt->linear_w8a8_f32_packed(x, xs, w, bias, xsc, wsc, flags, y, ys,
                                           r0, r1, c0, c1, k);
                if (has_mid_slice) {
                    vt->linear_w8a8_f32_packed(x, xs, w, bias, xsc, wsc, flags, y, ys,
                                               mid_r0, mid_r1, mid_c0, mid_c1, k);
                }
            } else {
                vt->linear_w8a8_f32(x, xs, w, ws, bias, xsc, wsc, flags, y, ys,
                                    r0, r1, c0, c1, k);
                if (has_mid_slice) {
                    vt->linear_w8a8_f32(x, xs, w, ws, bias, xsc, wsc, flags, y, ys,
                                        mid_r0, mid_r1, mid_c0, mid_c1, k);
                }
            }
            break;
        case VELRI_LIN_UNSUPPORTED:
        default:
            break;
        }
        break;
    }

    case VELRI_OP_RMSNORM: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        uint32_t dim = (uint32_t)op->inputs[0].dims[1];
        uint32_t xs = (uint32_t)op->inputs[0].strides[0];
        uint32_t ys = (uint32_t)op->outputs[0].strides[0];
        const void *x = velri_binding_cptr(&c->in_b[0]);
        const void *w =
            (op->num_inputs > 1U && op->input_present[1]) ? velri_binding_cptr(&c->in_b[1]) : nullptr;
        void *y = velri_binding_ptr(&c->out_b[0]);
        uint32_t has_w = w ? 1U : 0U;
        uint32_t uo = op->raw.attr.rmsnorm.unit_offset ? 1U : 0U;
        float eps = op->raw.attr.rmsnorm.eps;
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) {
            vt->rmsnorm_f32((const float *)x, xs, (const float *)w, has_w, (float *)y, ys, r0, r1,
                            dim, eps, uo);
        } else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) {
            vt->rmsnorm_bf16((const uint16_t *)x, xs, (const uint16_t *)w, has_w, (uint16_t *)y, ys,
                             r0, r1, dim, eps, uo);
        } else {
            vt->rmsnorm_f16((const uint16_t *)x, xs, (const uint16_t *)w, has_w, (uint16_t *)y, ys,
                            r0, r1, dim, eps, uo);
        }
        break;
    }

    case VELRI_OP_FUSED_ADD_RMSNORM: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        const float *w = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)velri_binding_cptr(&c->in_b[1])
                             : nullptr;
        vt->fused_add_rmsnorm_f32((float *)velri_binding_ptr(&c->out_b[0]),
                                  (uint32_t)op->outputs[0].strides[0],
                                  (const float *)velri_binding_cptr(&c->in_b[0]),
                                  (uint32_t)op->inputs[0].strides[0], w, w ? 1U : 0U,
                                  (float *)velri_binding_ptr(&c->out_b[1]),
                                  (uint32_t)op->outputs[1].strides[0], r0, r1,
                                  (uint32_t)op->inputs[0].dims[1], op->raw.attr.rmsnorm.eps,
                                  op->raw.attr.rmsnorm.unit_offset ? 1U : 0U);
        break;
    }

    case VELRI_OP_LAYERNORM: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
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
        uint32_t t0 = 0U, t1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &t0, &t1);
        if (t0 >= t1) return;
        const void *x = velri_binding_cptr(&c->in_b[0]);
        const float *ct = (const float *)velri_binding_cptr(&c->in_b[1]);
        const float *st = (const float *)velri_binding_cptr(&c->in_b[2]);
        void *y = velri_binding_ptr(&c->out_b[0]);
        uint32_t tsx = (uint32_t)op->inputs[0].strides[0];
        uint32_t hsx = (uint32_t)op->inputs[0].strides[1];
        uint32_t tsy = (uint32_t)op->outputs[0].strides[0];
        uint32_t hsy = (uint32_t)op->outputs[0].strides[1];
        uint32_t nh = (uint32_t)op->inputs[0].dims[1];
        uint32_t hd = (uint32_t)op->inputs[0].dims[2];
        uint32_t rd = (uint32_t)op->raw.attr.rope.rotary_dim;
        uint32_t mode = (uint32_t)op->raw.attr.rope.mode;
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) {
            vt->rope_f32((const float *)x, tsx, hsx, ct, st, (float *)y, tsy, hsy, t0, t1, nh, hd,
                         rd, c->pos_offset, mode);
        } else {
            vt->rope_bf16((const uint16_t *)x, tsx, hsx, ct, st, (uint16_t *)y, tsy, hsy, t0, t1,
                          nh, hd, rd, c->pos_offset, mode);
        }
        break;
    }

    case VELRI_OP_ACTIVATION: {
        uint32_t i0 = 0U, i1 = 0U;
        cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
        if (i0 >= i1) return;
        const float *x = (const float *)velri_binding_cptr(&c->in_b[0]);
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        velri_act_kind k = op->raw.attr.activation.kind;
        if (k == VELRI_ACT_SILU) vt->activation_silu_f32(x, y, i0, i1);
        else if (k == VELRI_ACT_GELU_TANH) vt->activation_gelu_f32(x, y, i0, i1);
        else vt->activation_relu2_f32(x, y, i0, i1);
        break;
    }

    case VELRI_OP_GATED_MLP: {
        uint32_t i0 = 0U, i1 = 0U;
        cpu_split_1d(c->elem_count, wid, nw, &i0, &i1);
        if (i0 >= i1) return;
        const float *g = (const float *)velri_binding_cptr(&c->in_b[0]);
        const float *u = (const float *)velri_binding_cptr(&c->in_b[1]);
        float *y = (float *)velri_binding_ptr(&c->out_b[0]);
        if (op->raw.attr.gated_mlp.act == VELRI_ACT_SILU) {
            vt->gated_silu_f32(g, u, y, i0, i1, op->raw.attr.gated_mlp.clamp_limit);
        } else {
            vt->gated_gelu_f32(g, u, y, i0, i1, op->raw.attr.gated_mlp.clamp_limit);
        }
        break;
    }

    case VELRI_OP_SOFTMAX: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        vt->softmax_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                        (uint32_t)op->inputs[0].strides[0],
                        (float *)velri_binding_ptr(&c->out_b[0]),
                        (uint32_t)op->outputs[0].strides[0], r0, r1,
                        (uint32_t)op->inputs[0].dims[1]);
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
        vt->fwht_f32(x, (uint32_t)op->inputs[0].strides[0], suh, suh_mode,
                     (float *)velri_binding_ptr(&c->out_b[0]),
                     (uint32_t)op->outputs[0].strides[0], r0, r1, (uint32_t)op->inputs[0].dims[1],
                     (uint32_t)op->raw.attr.fwht.block_size);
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

    case VELRI_OP_EMBEDDING: {
        uint32_t r0 = 0U, r1 = 0U;
        cpu_split_1d(c->active_rows, wid, nw, &r0, &r1);
        if (r0 >= r1) return;
        bool has_ids = velri_op_embedding_has_ids(op);
        const int32_t *ids = has_ids ? (const int32_t *)velri_binding_cptr(&c->in_b[1]) : nullptr;
        vt->embedding_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                          (uint32_t)op->inputs[0].strides[0], ids, has_ids ? 1U : 0U,
                          (uint32_t)op->inputs[0].dims[0], c->pos_offset,
                          (float *)velri_binding_ptr(&c->out_b[0]),
                          (uint32_t)op->outputs[0].strides[0], r0, r1,
                          (uint32_t)op->outputs[0].dims[1]);
        break;
    }

    case VELRI_OP_ATTENTION: {
        uint32_t w0 = 0U, w1 = 0U;
        cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
        if (w0 >= w1) return;
        uint32_t dk = op->raw.attr.attention.head_dim;
        uint32_t dv = velri_op_attn_dv(op);
        slang_attn_fn attn_fn =
            velri_op_attn_is_wide(dk, dv) ? vt->attention_wide_f32 : vt->attention_small_f32;
        attn_fn((const float *)velri_binding_cptr(&c->in_b[0]),
                (uint32_t)op->inputs[0].strides[0],
                (const float *)velri_binding_cptr(&c->out_b[1]),
                (uint32_t)op->outputs[1].strides[0], (uint32_t)op->outputs[1].strides[1],
                (const float *)velri_binding_cptr(&c->out_b[2]),
                (uint32_t)op->outputs[2].strides[0], (uint32_t)op->outputs[2].strides[1],
                (float *)velri_binding_ptr(&c->out_b[0]), (uint32_t)op->outputs[0].strides[0], w0,
                w1, c->active_rows, op->raw.attr.attention.n_heads,
                op->raw.attr.attention.n_kv_heads, dk, dv, c->kv_pos, c->attn_scale,
                op->raw.attr.attention.sliding_window, op->raw.attr.attention.causal ? 1U : 0U);
        break;
    }

    case VELRI_OP_COPY_LAST_ROW: {
        if (wid != 0U) return;
        vt->copy_last_row_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                              (uint32_t)op->inputs[0].strides[0],
                              (float *)velri_binding_ptr(&c->out_b[0]), c->active_rows - 1U,
                              (uint32_t)op->inputs[0].dims[1]);
        break;
    }

    case VELRI_OP_BATCHED_LINEAR: {
        uint32_t w0 = 0U, w1 = 0U;
        cpu_split_1d(c->attn_work, wid, nw, &w0, &w1);
        if (w0 >= w1) return;
        const float *bias = (op->num_inputs > 2U && op->input_present[2])
                                ? (const float *)velri_binding_cptr(&c->in_b[2])
                                : nullptr;
        vt->batched_linear_f32((const float *)velri_binding_cptr(&c->in_b[0]),
                               (uint32_t)op->inputs[0].strides[0],
                               (const float *)velri_binding_cptr(&c->in_b[1]),
                               (uint32_t)op->inputs[1].strides[0], bias,
                               bias ? VELRI_EP_FLAG_BIAS : 0U,
                               (float *)velri_binding_ptr(&c->out_b[0]),
                               (uint32_t)op->outputs[0].strides[0], w0, w1,
                               op->raw.attr.batched_linear.n_heads,
                               op->raw.attr.batched_linear.n_groups,
                               op->raw.attr.batched_linear.in_dim,
                               op->raw.attr.batched_linear.out_dim,
                               op->raw.attr.batched_linear.weight_transposed ? 1U : 0U);
        break;
    }

    default:
        break;
    }
}

#if VELRI_C23_W8A8
enum { CPU_CORR_CACHE_MAX_ROWS = 4096U };

typedef struct {
    bool valid;
    const void *x;
    uint32_t xs;
    uint32_t rows;
    uint32_t depth;
    cpu_span x_span;
    uint32_t values[CPU_CORR_CACHE_MAX_ROWS];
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
    if (r0 < r1) c->row_corr(c->x, c->xs, r0, r1, c->depth, c->out);
}
#endif

static velri_status cpu_submit_internal(velri_backend_device *dev, const velri_submit_item *item,
#if VELRI_C23_W8A8
                                        cpu_corr_cache *corr_cache,
#endif
                                        velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !velri_submit_item_header_valid(item)) {
        return VELRI_ERR_INVALID;
    }

    const velri_resolved_op *op = item->op;
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (op->input_present[i] &&
            (!item->inputs || !velri_binding_range_valid(&item->inputs[i], 0U))) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t o = 0U; o < op->num_outputs; ++o) {
        if (!item->outputs || !velri_binding_range_valid(&item->outputs[o], 0U)) {
            return VELRI_ERR_INVALID;
        }
    }

    cpu_dispatch_ctx ctx = {
        .vt = dev->vt,
        .op = op,
        .in_b = item->inputs,
        .out_b = item->outputs,
        .active_rows = 0U,
        .pos_offset = 0U,
        .kv_pos = 0U,
        .elem_count = 0U,
        .attn_work = 0U,
        .same_kv_cache = 0U,
        .attn_scale = 0.0f,
        .linear_mode = VELRI_LIN_UNSUPPORTED,
    };

    size_t work_units = 1U;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        ctx.linear_mode = velri_linear_classify(&op->raw.attr.linear.desc);
        if (ctx.linear_mode == VELRI_LIN_UNSUPPORTED) {
            return VELRI_ERR_UNSUPPORTED;
        }
        st = velri_op_active_rows(op, item->params, &ctx.active_rows);
        if (st != VELRI_OK) {
            return st;
        }
        ctx.linear_flags = velri_op_linear_epilogue_flags(op);
#if VELRI_X86_VARIANTS
        if (ctx.linear_mode != VELRI_LIN_W8A8_F32 && ctx.active_rows == 1U && dev->vt != &g_vt_base &&
            op->inputs[1].dims[1] >= CPU_GEMV_STREAM_MIN_K &&
            op->inputs[1].strides[0] == op->inputs[1].dims[1] &&
            !cpu_linear_output_overlaps_input(item, 0U))
            ctx.linear_flags |= CPU_LINEAR_STREAM_WEIGHTS;
#endif
        if (ctx.linear_mode != VELRI_LIN_W8A8_F32) {
            size_t vec4_align_mask = 4U * velri_dtype_bytes(op->inputs[1].dtype) - 1U;
            if ((((uintptr_t)velri_binding_cptr(&item->inputs[1]) & vec4_align_mask) == 0U) &&
                ((op->inputs[1].strides[0] & 3U) == 0U))
                ctx.linear_flags |= CPU_LINEAR_ALIGNED_WEIGHTS;
        }
        ctx.packed_w8a8 = item->prepared == &cpu_packed_w8a8;
        velri_weight_packing packing = {0};
        if (ctx.packed_w8a8 &&
            (!cpu_describe_weight(dev, op, 1U, &packing) ||
             !velri_binding_range_valid(&item->inputs[1], packing.bytes)))
            return VELRI_ERR_INVALID;
#if VELRI_C23_W8A8
        if (ctx.linear_mode == VELRI_LIN_W8A8_F32 &&
            velri_w8a8_panel_shape(op->inputs[1].dims[0], op->inputs[1].dims[1]))
            ctx.w8a8 = dev->w8a8;
#endif
        if (ctx.linear_mode == VELRI_LIN_W8A8_F32 &&
            cpu_linear_output_overlaps_input(item, packing.bytes))
            ctx.linear_flags |= CPU_W8A8_DIRECT_ORDER;
        work_units = 2U; /* Always parallelize across M or rows */
        break;
    }

    case VELRI_OP_ROPE:
        st = velri_op_resolve_rope_step(op, item->params, &ctx.active_rows, &ctx.pos_offset);
        if (st != VELRI_OK) {
            return st;
        }
        work_units = ctx.active_rows;
        break;

    case VELRI_OP_ACTIVATION:
    case VELRI_OP_GATED_MLP:
    case VELRI_OP_VEC_AXPBY:
    case VELRI_OP_VEC_MUL:
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &ctx.elem_count);
        if (st != VELRI_OK) {
            return st;
        }
        work_units = (ctx.elem_count >= CPU_ELEMWISE_PARALLEL_MIN)
                         ? ((size_t)ctx.elem_count / CPU_ELEMWISE_CHUNK_ELEMS)
                         : 1U;
        break;

    case VELRI_OP_RMSNORM:
    case VELRI_OP_FUSED_ADD_RMSNORM:
    case VELRI_OP_LAYERNORM:
    case VELRI_OP_SOFTMAX:
    case VELRI_OP_FWHT:
    case VELRI_OP_QUANTIZE_ROW:
        st = velri_op_active_rows(op, item->params, &ctx.active_rows);
        if (st != VELRI_OK) {
            return st;
        }
        work_units = ctx.active_rows;
        break;

    case VELRI_OP_EMBEDDING:
        st = velri_op_active_rows(op, item->params, &ctx.active_rows);
        if (st != VELRI_OK) {
            return st;
        }
        if (!velri_op_embedding_has_ids(op)) {
            st = velri_op_resolve_pos_offset(op->raw.attr.embedding.pos_offset, item->params,
                                             &ctx.pos_offset);
            if (st != VELRI_OK) {
                return st;
            }
        }
        work_units = ctx.active_rows;
        break;

    case VELRI_OP_ATTENTION: {
        if (op->outputs[1].dtype != VELRI_DTYPE_F32) return VELRI_ERR_UNSUPPORTED;
        velri_attn_step_args aa;
        st = velri_op_resolve_attention_step(op, item->params, &aa);
        if (st != VELRI_OK) {
            return st;
        }
        size_t attn_work = 0U;
        if (velri_mul_overflow_size((size_t)aa.active_t, (size_t)op->raw.attr.attention.n_heads,
                                    &attn_work) ||
            attn_work > (size_t)UINT32_MAX) {
            return VELRI_ERR_OVERFLOW;
        }
        ctx.active_rows = aa.active_t;
        ctx.kv_pos = aa.kv_pos;
        ctx.attn_work = (uint32_t)attn_work;
        ctx.attn_scale = aa.scale;
        ctx.same_kv_cache = (item->outputs[1].mem_handle == item->outputs[2].mem_handle &&
                             item->outputs[1].byte_offset == item->outputs[2].byte_offset)
                                ? 1U
                                : 0U;
        work_units = attn_work;
        break;
    }

    case VELRI_OP_COPY_LAST_ROW:
        st = velri_op_active_rows(op, item->params, &ctx.active_rows);
        if (st != VELRI_OK) {
            return st;
        }
        work_units = 1U;
        break;

    case VELRI_OP_BATCHED_LINEAR: {
        st = velri_op_active_rows(op, item->params, &ctx.active_rows);
        if (st != VELRI_OK) {
            return st;
        }
        size_t work = 0U;
        if (velri_mul_overflow_size((size_t)ctx.active_rows,
                                    (size_t)op->raw.attr.batched_linear.n_heads, &work) ||
            work > (size_t)UINT32_MAX) {
            return VELRI_ERR_OVERFLOW;
        }
        ctx.attn_work = (uint32_t)work;
        work_units = work;
        break;
    }

    default:
        return VELRI_ERR_UNSUPPORTED;
    }

    bool owns_pool = false;
    velri_pool *use_pool = nullptr;
    size_t use_nw = 1U;
    if (work_units > 1U && dev->pool &&
        !atomic_flag_test_and_set_explicit(&dev->pool_busy, memory_order_acquire)) {
        owns_pool = true;
        use_pool = dev->pool;
        use_nw = dev->workers;
    }

#if VELRI_C23_W8A8
    uint32_t stack_corr[CPU_CORR_CACHE_MAX_ROWS];
    if (op->kind == VELRI_OP_LINEAR && ctx.linear_mode == VELRI_LIN_W8A8_F32 && ctx.w8a8 &&
        ctx.w8a8->row_corr && (ctx.linear_flags & CPU_W8A8_DIRECT_ORDER) == 0U &&
        ctx.active_rows >= CPU_GEMV_ROW_THRESHOLD && ctx.active_rows <= CPU_CORR_CACHE_MAX_ROWS &&
        use_pool && use_nw > 1U) {
        const void *x_ptr = velri_binding_cptr(&item->inputs[0]);
        uint32_t xs = (uint32_t)op->inputs[0].strides[0];
        uint32_t depth = (uint32_t)op->inputs[0].dims[1];
        if (corr_cache && corr_cache->valid && corr_cache->x == x_ptr && corr_cache->xs == xs &&
            corr_cache->rows >= ctx.active_rows && corr_cache->depth == depth) {
            ctx.w8a8_pre_corr = corr_cache->values;
        } else if ((uint64_t)ctx.active_rows * (uint64_t)depth >= UINT64_C(524288)) {
            uint32_t *dst_corr = corr_cache ? corr_cache->values : stack_corr;
            cpu_w8a8_corr_ctx cctx = {
                .row_corr = ctx.w8a8->row_corr,
                .x = (const int8_t *)x_ptr,
                .xs = xs,
                .rows = ctx.active_rows,
                .depth = depth,
                .out = dst_corr,
            };
            velri_pool_parallel(use_pool, use_nw, cpu_w8a8_corr_worker, &cctx);
            ctx.w8a8_pre_corr = dst_corr;
            if (corr_cache) {
                corr_cache->valid = true;
                corr_cache->x = x_ptr;
                corr_cache->xs = xs;
                corr_cache->rows = ctx.active_rows;
                corr_cache->depth = depth;
                corr_cache->x_span = cpu_input_span(item, 0U);
            }
        }
    }
#endif

    if (op->kind == VELRI_OP_ATTENTION) {
        /* Stage 1: append K/V tokens into cache before any worker reads the cache. */
        uint32_t nkvh = op->raw.attr.attention.n_kv_heads;
        uint32_t dk = op->raw.attr.attention.head_dim;
        uint32_t dv = velri_op_attn_dv(op);
        uint64_t kv_elems =
            (uint64_t)ctx.active_rows * (uint64_t)nkvh * (uint64_t)(dk > dv ? dk : dv);
        if (use_pool && use_nw > 1U && (nkvh > 1U || ctx.active_rows > 1U) &&
            kv_elems >= (uint64_t)CPU_KV_APPEND_PARALLEL_MIN) {
            velri_pool_parallel(use_pool, use_nw, cpu_kv_append_worker, &ctx);
        } else {
            cpu_kv_append_worker(&ctx, 0U, 1U);
        }
        /* Stage 2: parallel attention across active_t * n_heads. */
        if (use_pool && use_nw > 1U) {
            velri_pool_parallel(use_pool, use_nw, cpu_op_worker, &ctx);
        } else {
            cpu_op_worker(&ctx, 0U, 1U);
        }
    } else if (use_pool && use_nw > 1U) {
        velri_pool_parallel(use_pool, use_nw, cpu_op_worker, &ctx);
    } else {
        cpu_op_worker(&ctx, 0U, 1U);
    }

    if (owns_pool) {
        atomic_flag_clear_explicit(&dev->pool_busy, memory_order_release);
    }
    return VELRI_OK;
}

static velri_status cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                               velri_completion **out_completion) {
    return cpu_submit_internal(dev, item,
#if VELRI_C23_W8A8
                               nullptr,
#endif
                               out_completion);
}

static velri_status cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                     uint32_t count, velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !items || count == 0U) {
        return VELRI_ERR_INVALID;
    }

    for (uint32_t k = 0U; k < count; ++k) {
        if (!velri_submit_item_header_valid(&items[k])) {
            return VELRI_ERR_INVALID;
        }
        const velri_resolved_op *op = items[k].op;
        for (uint32_t i = 0U; i < op->num_inputs; ++i) {
            if (op->input_present[i] &&
                (!items[k].inputs || !velri_binding_range_valid(&items[k].inputs[i], 0U))) {
                return VELRI_ERR_INVALID;
            }
        }
        for (uint32_t o = 0U; o < op->num_outputs; ++o) {
            if (!items[k].outputs || !velri_binding_range_valid(&items[k].outputs[o], 0U)) {
                return VELRI_ERR_INVALID;
            }
        }
    }

#if VELRI_C23_W8A8
    cpu_corr_cache corr_cache = {.valid = false};
#endif
    for (uint32_t i = 0U; i < count;) {
        cpu_fused_ctx fctx;
        uint32_t consumed = velri_cpu_try_fuse_batch(dev->vt, items + i, count - i, &fctx);
        if (consumed > 0U) {
            if (fctx.rows > 1U && dev->pool &&
                !atomic_flag_test_and_set_explicit(&dev->pool_busy, memory_order_acquire)) {
                velri_pool_parallel(dev->pool, dev->workers, velri_cpu_fused_worker, &fctx);
                atomic_flag_clear_explicit(&dev->pool_busy, memory_order_release);
            } else {
                velri_cpu_fused_worker(&fctx, 0U, 1U);
            }
#if VELRI_C23_W8A8
            corr_cache.valid = false;
#endif
            i += consumed;
            continue;
        }
        velri_completion *comp = nullptr;
        velri_status st = cpu_submit_internal(dev, &items[i],
#if VELRI_C23_W8A8
                                              &corr_cache,
#endif
                                              &comp);
        if (st != VELRI_OK) {
            return st;
        }
#if VELRI_C23_W8A8
        if (corr_cache.valid) {
            const velri_resolved_op *op = items[i].op;
            for (uint32_t o = 0U; o < op->num_outputs; ++o) {
                if (cpu_spans_overlap(cpu_output_span(&items[i], o), corr_cache.x_span)) {
                    corr_cache.valid = false;
                    break;
                }
            }
        }
#endif
        i += 1U;
    }
    return VELRI_OK;
}

static const velri_backend_vtable g_cpu_vtable = {
    .name = "cpu",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = cpu_enumerate_devices,
    .open_device = cpu_open_device,
    .query_caps = cpu_query_caps,
    .close_device = cpu_close_device,
    .alloc = cpu_alloc,
    .free = cpu_free,
    .copy_to_ram = cpu_copy_to_ram,
    .copy_from_ram = cpu_copy_from_ram,
    .zero_mem = cpu_zero_mem,
    .query_operation = cpu_query_operation,
    .prepare_op = nullptr,
    .destroy_prepared_op = nullptr,
    .submit = cpu_submit,
    .submit_batch = cpu_submit_batch,
    .wait = nullptr,
    .destroy_completion = nullptr,
};

const velri_backend_vtable *velri_cpu_backend_vtable(void) { return &g_cpu_vtable; }
