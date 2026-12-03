#ifndef VELRI_BACKEND_CPU_H
#define VELRI_BACKEND_CPU_H

#include "../../math/slang/math_constants.h"
#include "os.h"
#include "pool.h"
#include "velri_lib/backend_cpu_ext.h"
#include "velri_lib/backend_util.h"
#include "w8a8.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Private CPU Backend Brick Header (`src/backend/cpu/`).
 * Everything CPU-specific (ISA detection, Slang AOT vtables, weight packing,
 * worker pool, and batch lowering) stays strictly encapsulated inside this brick.
 */

enum {
    CPU_MIN_ALIGN_BYTES     = 64U,
    CPU_SPLITKV_SLOTS       = 4U,
    CPU_SPLITKV_SLOT_FLOATS = 131072U, /* 512 KiB per slot (0 hot-path allocs) */
    CPU_CORR_CACHE_MAX_ROWS = 4096U,
    CPU_CORR_SLOTS          = 4U
};

static inline bool cpu_attn_is_wide(uint32_t dk, uint32_t dv) {
    return dk > VELRI_MATH_ATTN_FAST_HEAD_DIM || dv > VELRI_MATH_ATTN_FAST_HEAD_DIM;
}

typedef enum {
    CPU_ISA_AUTO = 0,
    CPU_ISA_BASE = 1,
    CPU_ISA_AVX2 = 2,
    CPU_ISA_AVX512 = 3
} cpu_isa_variant;

typedef struct {
    int hardware_threads;
    bool has_avx2;
    bool has_fma;
    bool has_f16c;
    bool has_avx512f;
    bool has_avx512bw;
    bool has_avx512dq;
    bool has_avx512vl;
    bool has_avx512_vnni;
} cpu_isa_info;

#define CPU_SIG_LINEAR(TX, TW, TY)                                                                 \
    (const TX *, uint32_t, const TW *, uint32_t, const TY *, uint32_t, TY *, uint32_t, uint32_t,   \
     uint32_t, uint32_t, uint32_t, uint32_t, uint8_t *)
#define CPU_SIG_RMSNORM(T)                                                                         \
    (const T *, uint32_t, const T *, uint32_t, T *, uint32_t, uint32_t, uint32_t, uint32_t, float, \
     uint32_t)
#define CPU_SIG_ROPE(T)                                                                            \
    (const T *, uint32_t, uint32_t, const float *, const float *, T *, uint32_t, uint32_t,         \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ACT (const float *, float *, uint32_t, uint32_t, float)
#define CPU_SIG_GATED (const float *, const float *, float *, float *, uint32_t, uint32_t, float)
#define CPU_SIG_GATED_QUANT                                                                        \
    (const float *, const float *, float *, float *, int8_t *, uint32_t, float *, uint32_t,        \
     uint32_t, uint32_t, float)
#define CPU_SIG_EMBED(T)                                                                           \
    (const T *, uint32_t, const int32_t *, uint32_t, uint32_t, uint32_t, float *, uint32_t,        \
     uint32_t, uint32_t, uint32_t)
#define CPU_SIG_KV_APPEND(T)                                                                       \
    (const float *, uint32_t, const float *, uint32_t, T *, uint32_t, uint32_t, T *, uint32_t,     \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN(T)                                                                            \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t,        \
     float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
     uint32_t, float, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN_SPLITKV(T)                                                                    \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t,        \
     float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
     uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN_PAGED(T)                                                                      \
    (const float *, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t, float *,         \
     const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t)
#define CPU_SIG_BMM_NT(T)                                                                          \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, float *, uint32_t, uint32_t,          \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float)
#define CPU_SIG_BMM_NN(T)                                                                          \
    (const float *, uint32_t, uint32_t, const T *, uint32_t, uint32_t, float *, uint32_t,          \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float)

#define SLANG_CPU_KERNELS(X)                                                                       \
    X(tile_geometry, (uint32_t *, uint32_t *, uint32_t *))                                         \
    X(linear_f32, CPU_SIG_LINEAR(float, float, float))                                             \
    X(linear_f16_f32, CPU_SIG_LINEAR(uint16_t, uint16_t, float))                                   \
    X(linear_bf16_f32, CPU_SIG_LINEAR(uint16_t, uint16_t, float))                                  \
    X(linear_f32x_f16w, CPU_SIG_LINEAR(float, uint16_t, float))                                    \
    X(linear_f32x_bf16w, CPU_SIG_LINEAR(float, uint16_t, float))                                   \
    X(linear_f64, CPU_SIG_LINEAR(double, double, double))                                          \
    X(rmsnorm_f32, CPU_SIG_RMSNORM(float))                                                         \
    X(rmsnorm_bf16, CPU_SIG_RMSNORM(uint16_t))                                                     \
    X(rmsnorm_f16, CPU_SIG_RMSNORM(uint16_t))                                                      \
    X(fused_add_rmsnorm_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t, \
                              float *, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t))   \
    X(rms_quant_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t,         \
                      int8_t *, uint32_t, float *, uint32_t, uint32_t, uint32_t, float, uint32_t)) \
    X(add_rms_quant_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t,     \
                          float *, uint32_t, int8_t *, uint32_t, float *, uint32_t, uint32_t,      \
                          uint32_t, float, uint32_t))                                              \
    X(gated_silu_quant_f32, CPU_SIG_GATED_QUANT)                                                   \
    X(gated_gelu_quant_f32, CPU_SIG_GATED_QUANT)                                                   \
    X(layernorm_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,   \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t, float))                     \
    X(layernorm_quant_f32, (const float *, uint32_t, const float *, uint32_t, const float *,       \
                            uint32_t, float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,    \
                            uint32_t, uint32_t, float))                                            \
    X(rope_f32, CPU_SIG_ROPE(float))                                                               \
    X(rope_bf16, CPU_SIG_ROPE(uint16_t))                                                           \
    X(activation_silu_f32, CPU_SIG_ACT)                                                            \
    X(activation_gelu_f32, CPU_SIG_ACT)                                                            \
    X(activation_gelu_exact_f32, CPU_SIG_ACT)                                                      \
    X(activation_relu_f32, CPU_SIG_ACT)                                                            \
    X(activation_relu2_f32, CPU_SIG_ACT)                                                           \
    X(activation_identity_f32, CPU_SIG_ACT)                                                        \
    X(mask_scores_f32, (const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t, uint32_t,  \
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(gated_silu_f32, CPU_SIG_GATED)                                                               \
    X(gated_gelu_f32, CPU_SIG_GATED)                                                               \
    X(softmax_f32, (const float *, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(softmax_chunk_stats_f32, (const float *, uint32_t, uint32_t, float *, float *))              \
    X(softmax_chunk_norm_f32, (const float *, float *, uint32_t, uint32_t, float, float))          \
    X(vec_axpby_f32, (float, const float *, float, const float *, float *, uint32_t, uint32_t))    \
    X(vec_mul_f32, (const float *, const float *, float *, uint32_t, uint32_t))                    \
    X(fwht_f32, (const float *, uint32_t, uint32_t, const uint8_t *, uint32_t, float *, uint32_t,  \
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float *))                 \
    X(quantize_row_f32_i8, (const float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,        \
                            uint32_t, uint32_t))                                                   \
    X(embedding_f32, CPU_SIG_EMBED(float))                                                         \
    X(embedding_f16_f32, CPU_SIG_EMBED(uint16_t))                                                  \
    X(embedding_bf16_f32, CPU_SIG_EMBED(uint16_t))                                                 \
    X(copy_last_row_f32, (const float *, uint32_t, float *, uint32_t, uint32_t))                   \
    X(kv_append_f32, CPU_SIG_KV_APPEND(float))                                                     \
    X(kv_append_f16kv, CPU_SIG_KV_APPEND(uint16_t))                                                \
    X(attention_small_f32, CPU_SIG_ATTN(float))                                                    \
    X(attention_small_f16kv, CPU_SIG_ATTN(uint16_t))                                               \
    X(attention_wide_f32, CPU_SIG_ATTN(float))                                                     \
    X(attention_wide_f16kv, CPU_SIG_ATTN(uint16_t))                                                \
    X(attention_splitkv_small_f32, CPU_SIG_ATTN_SPLITKV(float))                                    \
    X(attention_splitkv_small_f16kv, CPU_SIG_ATTN_SPLITKV(uint16_t))                               \
    X(attention_splitkv_wide_f32, CPU_SIG_ATTN_SPLITKV(float))                                     \
    X(attention_splitkv_wide_f16kv, CPU_SIG_ATTN_SPLITKV(uint16_t))                                \
    X(attention_splitkv_reduce_f32, (const float *, uint32_t, float *, uint32_t, uint32_t,         \
                                     uint32_t, uint32_t, uint32_t, uint32_t))                      \
    X(attention_paged_small_f32, CPU_SIG_ATTN_PAGED(float))                                        \
    X(attention_paged_small_f16kv, CPU_SIG_ATTN_PAGED(uint16_t))                                   \
    X(attention_paged_wide_f32, CPU_SIG_ATTN_PAGED(float))                                         \
    X(attention_paged_wide_f16kv, CPU_SIG_ATTN_PAGED(uint16_t))                                    \
    X(batched_linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *,        \
                           uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                           uint32_t, uint32_t, uint32_t, float))                                   \
    X(bmm_seq_nt_f32, CPU_SIG_BMM_NT(float))                                                       \
    X(bmm_seq_nt_f16kv, CPU_SIG_BMM_NT(uint16_t))                                                  \
    X(bmm_seq_nn_f32, CPU_SIG_BMM_NN(float))                                                       \
    X(bmm_seq_nn_f16kv, CPU_SIG_BMM_NN(uint16_t))

typedef struct {
#define FIELD_DEF(NAME, SIG) void (*NAME) SIG;
    SLANG_CPU_KERNELS(FIELD_DEF)
#undef FIELD_DEF
} slang_cpu_vtable;

typedef enum {
    CPU_PREP_NONE = 0,
    CPU_PREP_SDPA,
    CPU_PREP_FWHT_DCT,
    CPU_PREP_CUSTOM
} cpu_prep_kind;

struct velri_prepared_op {
    cpu_prep_kind kind;
    union {
        struct {
            uint32_t dk;
            uint32_t dv;
            uint32_t causal_flags;
            uint32_t cache_cap;
            uint32_t partial_stride;
            bool wide;
            bool f16_kv;
        } sdpa;
        struct {
            uint32_t p2;
            uint32_t q;
            float *dct_table; /* Precomputed q*q orthogonal DCT-II matrix (64B-aligned). */
        } fwht_dct;
        struct {
            const velri_ext_host_provider_v1 *prov;
        } custom;
    } u;
};

struct velri_backend_device {
    velri_pool *pool;
    size_t workers;
    uint32_t preferred_prefill_chunk;
    cpu_isa_variant resolved_variant;
    const slang_cpu_vtable *vt;
    const velri_w8a8_kernel *w8a8;
    /* BLIS tile geometry queried directly from the active Slang AOT object. */
    uint32_t gemm_mr;
    uint32_t gemm_nr_f32;
    uint32_t gemm_nr_f64;
    /* Pre-allocated FlashDecoding Split-KV partial accumulator slots (nw > 1 only). */
    float *splitkv_slots[CPU_SPLITKV_SLOTS];
    atomic_flag splitkv_busy[CPU_SPLITKV_SLOTS];
    /* Pre-allocated W8A8 row-correction cache slots (VNNI + nw > 1 only). */
    uint32_t *corr_slots[CPU_CORR_SLOTS];
    atomic_flag corr_busy[CPU_CORR_SLOTS];
};

static inline void cpu_split_1d(uint32_t total, size_t wid, size_t nw, uint32_t *out0,
                                uint32_t *out1) {
    *out0 = (uint32_t)(((uint64_t)total * (uint64_t)wid) / (uint64_t)nw);
    *out1 = (uint32_t)(((uint64_t)total * (uint64_t)(wid + 1U)) / (uint64_t)nw);
}

typedef struct {
    uintptr_t addr;
    size_t bytes;
} cpu_span;

static inline cpu_span cpu_bound_span(const velri_buffer_binding *b, const velri_tensor_view *v) {
    size_t start = 0U, end = 0U;
    if (velri_tensor_view_byte_span(v, &start, &end) != VELRI_OK) {
        return (cpu_span){0U, 0U};
    }
    return (cpu_span){(uintptr_t)velri_binding_cptr(b), end - start};
}

static inline cpu_span cpu_input_span(const velri_submit_item *item, uint32_t i) {
    return cpu_bound_span(&item->inputs[i], velri_submit_item_input_view(item, i));
}

static inline cpu_span cpu_output_span(const velri_submit_item *item, uint32_t i) {
    return cpu_bound_span(&item->outputs[i], velri_submit_item_output_view(item, i));
}

static inline bool cpu_spans_overlap(cpu_span a, cpu_span b) {
    return !a.bytes || !b.bytes ||
           (a.addr <= b.addr ? b.addr - a.addr < a.bytes : a.addr - b.addr < b.bytes);
}

static inline bool cpu_spans_independent(const cpu_span *reads, size_t nr, const cpu_span *writes,
                                         size_t nw) {
    for (size_t i = 0U; i < nw; ++i) {
        for (size_t j = 0U; j < nr; ++j) {
            if (cpu_spans_overlap(writes[i], reads[j])) return false;
        }
        for (size_t j = 0U; j < i; ++j) {
            if (cpu_spans_overlap(writes[i], writes[j])) return false;
        }
    }
    return true;
}

/* Physical host bindings can overlap even when the graph uses separate storage IDs. */
static inline bool cpu_linear_output_overlaps_input(const velri_submit_item *item,
                                                    size_t packed_bytes) {
    const velri_resolved_op *op = item->op;
    const cpu_span y_span = cpu_output_span(item, 0U);
    if (!y_span.bytes) {
        return true;
    }
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        if (!op->input_present[i]) {
            continue;
        }
        const cpu_span x_span =
            (i == 1U && packed_bytes)
                ? (cpu_span){(uintptr_t)velri_binding_cptr(&item->inputs[i]), packed_bytes}
                : cpu_input_span(item, i);
        if (cpu_spans_overlap(y_span, x_span)) {
            return true;
        }
    }
    return false;
}

typedef enum {
    CPU_FUSED_ADD_RMS = 0,
    CPU_FUSED_RMS_QUANT,
    CPU_FUSED_ADD_RMS_QUANT,
    CPU_FUSED_LAYERNORM_QUANT,
    CPU_FUSED_GATED_SILU,
    CPU_FUSED_GATED_GELU,
    CPU_FUSED_GATED_SILU_QUANT,
    CPU_FUSED_GATED_GELU_QUANT,
} cpu_fused_kind;

typedef struct {
    const slang_cpu_vtable *vt;
    cpu_fused_kind kind;
    uint32_t rows;
    uint32_t cols;
    uint32_t r_stride;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t xi8_stride;
    uint32_t has_weight;
    uint32_t has_bias;
    uint32_t unit_offset;
    float eps_or_clamp;
    float *res;
    const float *x;
    const float *w;
    const float *b;
    float *y;
    float *up_out;
    int8_t *x_i8;
    float *scale_out;
} cpu_fused_ctx;

typedef struct {
    velri_backend_device *dev;
    const velri_w8a8_kernel *w8a8;
    const int8_t *x;
    const float *xsc;
    const uint32_t *pre_corr;
    uint32_t rows;
    uint32_t k;
    uint32_t xs;
    uint32_t n_ops;
    uint32_t total_panels;
    bool packed;
    struct {
        const int8_t *w;
        const float *bias;
        const float *wsc;
        float *y;
        uint32_t m;
        uint32_t ws;
        uint32_t ys;
        uint32_t panel_start;
        uint32_t n_panels;
    } ops[3];
} cpu_multi_w8a8_ctx;

typedef enum {
    CPU_FUSE_NONE = 0,
    CPU_FUSE_NORM_ACT,
    CPU_FUSE_MULTI_W8A8
} cpu_fuse_kind;

typedef struct {
    cpu_fuse_kind kind;
    union {
        cpu_fused_ctx norm_act;
        cpu_multi_w8a8_ctx multi_w8a8;
    } u;
} cpu_fused_plan;

/* cpu_caps.c */
const cpu_isa_info *velri_cpu_caps_info(void);
bool velri_cpu_caps_variant_supported(cpu_isa_variant variant);
cpu_isa_variant velri_cpu_caps_resolve_variant(cpu_isa_variant variant);
const char *velri_cpu_caps_variant_name(cpu_isa_variant variant);

/* pipeline.c */
const slang_cpu_vtable *velri_cpu_resolve_slang_vt(cpu_isa_variant variant);
bool velri_cpu_is_base_vt(const slang_cpu_vtable *vt);
velri_status velri_cpu_query_operation(const velri_backend_device *dev, const velri_resolved_op *op);

/* memory.c */
velri_status velri_cpu_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena_kind, void **out_mem_handle);
void velri_cpu_free(velri_backend_device *dev, void *mem_handle);
velri_status velri_cpu_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                   const velri_buffer_binding *src, size_t bytes);
velri_status velri_cpu_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                     const void *src_ram, size_t bytes);
velri_status velri_cpu_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes);
bool velri_cpu_describe_weight_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                                    uint32_t input_idx, velri_weight_packing *out);
void velri_cpu_pack_weight(const velri_backend_device *dev, const velri_weight_packing *packing,
                           const void *source, void *dst);

/* lowering.c */
velri_status velri_cpu_query_region(const velri_backend_device *dev,
                                    const velri_resolved_region *region);
velri_status velri_cpu_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                  velri_prepared_op **out_prepared);
velri_status velri_cpu_prepare_region(velri_backend_device *dev,
                                      const velri_resolved_region *region,
                                      velri_prepared_op **out_prepared);
void velri_cpu_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared);
void velri_cpu_plan_extend_lifetimes(const velri_backend_device *dev,
                                     const velri_lifetime_step *steps, uint32_t num_steps,
                                     uint32_t step_base, uint32_t *first_use, uint32_t *last_use);
uint32_t velri_cpu_try_fuse_batch(velri_backend_device *dev, const velri_submit_item *items,
                                  uint32_t rem, cpu_fused_plan *out);

/* dispatch.c */
velri_status velri_cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_completion);
velri_status velri_cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, velri_completion **out_completion);

/* device.c */
const velri_backend_vtable *velri_backend_cpu_vtable(void);

#endif /* VELRI_BACKEND_CPU_H */
