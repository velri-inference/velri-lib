#ifndef VELRI_BACKEND_CPU_H
#define VELRI_BACKEND_CPU_H

#include "core_internal.h"
#include "pool.h"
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
    CPU_FALLBACK_SLOTS      = 4U,
    CPU_SPLITKV_SLOTS       = 4U,
    CPU_SPLITKV_SLOT_FLOATS = 131072U, /* 512 KiB per slot (0 hot-path allocs) */
    CPU_CORR_CACHE_MAX_ROWS = 4096U,
    CPU_CORR_SLOTS          = 4U
};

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

#define SLANG_CPU_KERNELS(X)                                                                       \
    X(linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,      \
                   float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,            \
                   uint8_t *))                                                                     \
    X(linear_f16_f32, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, const float *,      \
                       uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,        \
                       uint32_t, uint8_t *))                                                       \
    X(linear_bf16_f32, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, const float *,     \
                        uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
                        uint32_t, uint8_t *))                                                      \
    X(linear_f32x_f16w, (const float *, uint32_t, const uint16_t *, uint32_t, const float *,       \
                         uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
                         uint32_t, uint8_t *))                                                     \
    X(linear_f32x_bf16w, (const float *, uint32_t, const uint16_t *, uint32_t, const float *,      \
                          uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,     \
                          uint32_t, uint8_t *))                                                    \
    X(linear_f64, (const double *, uint32_t, const double *, uint32_t, const double *, uint32_t,   \
                   double *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,           \
                   uint8_t *))                                                                     \
    X(rmsnorm_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t, uint32_t, \
                    uint32_t, uint32_t, float, uint32_t))                                          \
    X(rmsnorm_bf16, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, uint16_t *, uint32_t, \
                     uint32_t, uint32_t, uint32_t, float, uint32_t))                               \
    X(rmsnorm_f16, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, uint16_t *, uint32_t,  \
                    uint32_t, uint32_t, uint32_t, float, uint32_t))                                \
    X(fused_add_rmsnorm_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t, \
                              float *, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t))   \
    X(rms_quant_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t,         \
                      int8_t *, uint32_t, float *, uint32_t, uint32_t, uint32_t, float, uint32_t)) \
    X(add_rms_quant_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t,     \
                          float *, uint32_t, int8_t *, uint32_t, float *, uint32_t, uint32_t,      \
                          uint32_t, float, uint32_t))                                              \
    X(gated_silu_quant_f32, (const float *, const float *, float *, float *, int8_t *, uint32_t,   \
                             float *, uint32_t, uint32_t, uint32_t, float))                        \
    X(gated_gelu_quant_f32, (const float *, const float *, float *, float *, int8_t *, uint32_t,   \
                             float *, uint32_t, uint32_t, uint32_t, float))                        \
    X(layernorm_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,   \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t, float))                     \
    X(layernorm_quant_f32, (const float *, uint32_t, const float *, uint32_t, const float *,       \
                            uint32_t, float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,    \
                            uint32_t, uint32_t, float))                                            \
    X(rope_f32, (const float *, uint32_t, uint32_t, const float *, const float *, float *,         \
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                 uint32_t))                                                                        \
    X(rope_bf16, (const uint16_t *, uint32_t, uint32_t, const float *, const float *, uint16_t *,  \
                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,  \
                  uint32_t))                                                                       \
    X(activation_silu_f32, (const float *, float *, uint32_t, uint32_t, float))                    \
    X(activation_gelu_f32, (const float *, float *, uint32_t, uint32_t, float))                    \
    X(activation_gelu_exact_f32, (const float *, float *, uint32_t, uint32_t, float))              \
    X(activation_relu_f32, (const float *, float *, uint32_t, uint32_t, float))                    \
    X(activation_relu2_f32, (const float *, float *, uint32_t, uint32_t, float))                   \
    X(activation_identity_f32, (const float *, float *, uint32_t, uint32_t, float))                \
    X(mask_scores_f32, (const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t, uint32_t,  \
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(gated_silu_f32, (const float *, const float *, float *, float *, uint32_t, uint32_t, float)) \
    X(gated_gelu_f32, (const float *, const float *, float *, float *, uint32_t, uint32_t, float)) \
    X(softmax_f32, (const float *, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(softmax_chunk_stats_f32, (const float *, uint32_t, uint32_t, float *, float *))              \
    X(softmax_chunk_norm_f32, (const float *, float *, uint32_t, uint32_t, float, float))          \
    X(vec_axpby_f32, (float, const float *, float, const float *, float *, uint32_t, uint32_t))    \
    X(vec_mul_f32, (const float *, const float *, float *, uint32_t, uint32_t))                    \
    X(fwht_f32, (const float *, uint32_t, const uint8_t *, uint32_t, float *, uint32_t, uint32_t,  \
                 uint32_t, uint32_t, uint32_t))                                                    \
    X(quantize_row_f32_i8, (const float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,        \
                            uint32_t, uint32_t))                                                   \
    X(embedding_f32, (const float *, uint32_t, const int32_t *, uint32_t, uint32_t, uint32_t,      \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t))                            \
    X(embedding_f16_f32, (const uint16_t *, uint32_t, const int32_t *, uint32_t, uint32_t,         \
                          uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))              \
    X(embedding_bf16_f32, (const uint16_t *, uint32_t, const int32_t *, uint32_t, uint32_t,        \
                           uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))             \
    X(copy_last_row_f32, (const float *, uint32_t, float *, uint32_t, uint32_t))                   \
    X(kv_append_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t,         \
                      uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,         \
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))                           \
    X(kv_append_f16kv, (const float *, uint32_t, const float *, uint32_t, uint16_t *, uint32_t,    \
                        uint32_t, uint16_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))                         \
    X(attention_small_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,            \
                            const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t,        \
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,  \
                            float, uint32_t, uint32_t, uint32_t))                                  \
    X(attention_small_f16kv, (const float *, uint32_t, const uint16_t *, uint32_t, uint32_t,       \
                              const uint16_t *, uint32_t, uint32_t, float *, uint32_t, uint32_t,   \
                              uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,          \
                              uint32_t, float, uint32_t, uint32_t, uint32_t))                      \
    X(attention_wide_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,             \
                           const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t,         \
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                           float, uint32_t, uint32_t, uint32_t))                                   \
    X(attention_wide_f16kv, (const float *, uint32_t, const uint16_t *, uint32_t, uint32_t,        \
                             const uint16_t *, uint32_t, uint32_t, float *, uint32_t, uint32_t,    \
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, \
                             float, uint32_t, uint32_t, uint32_t))                                 \
    X(attention_splitkv_small_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,    \
                                    const float *, uint32_t, uint32_t, float *, uint32_t,          \
                                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                                    uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t,       \
                                    uint32_t))                                                     \
    X(attention_splitkv_small_f16kv, (const float *, uint32_t, const uint16_t *, uint32_t,         \
                                      uint32_t, const uint16_t *, uint32_t, uint32_t, float *,     \
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,  \
                                      uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,     \
                                      uint32_t, uint32_t))                                         \
    X(attention_splitkv_wide_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,     \
                                   const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t, \
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,     \
                                   uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t))       \
    X(attention_splitkv_wide_f16kv, (const float *, uint32_t, const uint16_t *, uint32_t,          \
                                     uint32_t, const uint16_t *, uint32_t, uint32_t, float *,      \
                                     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                                     uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,      \
                                     uint32_t, uint32_t))                                          \
    X(attention_splitkv_reduce_f32, (const float *, uint32_t, float *, uint32_t, uint32_t,         \
                                     uint32_t, uint32_t, uint32_t, uint32_t))                      \
    X(attention_paged_small_f32, (const float *, const float *, uint32_t, uint32_t, const float *, \
                                  uint32_t, uint32_t, float *, const uint32_t *, uint32_t,         \
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
                                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,         \
                                  uint32_t, uint32_t))                                             \
    X(attention_paged_small_f16kv, (const float *, const uint16_t *, uint32_t, uint32_t,           \
                                    const uint16_t *, uint32_t, uint32_t, float *,                 \
                                    const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,      \
                                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                                    uint32_t, uint32_t, float, uint32_t, uint32_t))                \
    X(attention_paged_wide_f32, (const float *, const float *, uint32_t, uint32_t, const float *,  \
                                 uint32_t, uint32_t, float *, const uint32_t *, uint32_t,          \
                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float,          \
                                 uint32_t, uint32_t))                                              \
    X(attention_paged_wide_f16kv, (const float *, const uint16_t *, uint32_t, uint32_t,            \
                                   const uint16_t *, uint32_t, uint32_t, float *,                  \
                                   const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,       \
                                   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,     \
                                   uint32_t, uint32_t, float, uint32_t, uint32_t))                 \
    X(batched_linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *,        \
                           uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                           uint32_t, uint32_t, uint32_t, float))                                   \
    X(bmm_seq_nt_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t, float *,        \
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
                       uint32_t, float))                                                           \
    X(bmm_seq_nt_f16kv, (const float *, uint32_t, const uint16_t *, uint32_t, uint32_t, float *,   \
                         uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,     \
                         uint32_t, float))                                                         \
    X(bmm_seq_nn_f32, (const float *, uint32_t, uint32_t, const float *, uint32_t, uint32_t,       \
                       float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,        \
                       uint32_t, float))                                                           \
    X(bmm_seq_nn_f16kv, (const float *, uint32_t, uint32_t, const uint16_t *, uint32_t, uint32_t,  \
                         float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
                         uint32_t, float))

typedef struct {
#define FIELD_DEF(NAME, SIG) void (*NAME) SIG;
    SLANG_CPU_KERNELS(FIELD_DEF)
#undef FIELD_DEF
} slang_cpu_vtable;

struct velri_backend_device {
    velri_pool *pool;
    size_t workers;
    uint32_t preferred_prefill_chunk;
    velri_pool_affinity affinity;
    cpu_isa_variant resolved_variant;
    const slang_cpu_vtable *vt;
    const velri_w8a8_kernel *w8a8;
    /* Pre-allocated 64B-aligned fallback scratch slots for single-thread / non-pool execution. */
    void *fallback_scratch[CPU_FALLBACK_SLOTS];
    atomic_flag fallback_busy[CPU_FALLBACK_SLOTS];
    velri_os_mutex *fallback_mtx;
    void *fallback_shared;
    /* Pre-allocated FlashDecoding Split-KV partial accumulator slots (nw > 1 only). */
    float *splitkv_slots[CPU_SPLITKV_SLOTS];
    atomic_flag splitkv_busy[CPU_SPLITKV_SLOTS];
    /* Pre-allocated W8A8 row-correction cache slots (keeps submit stack < 2 KiB). */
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
uint64_t velri_cpu_query_alloc_count(const velri_backend_device *dev);
bool velri_cpu_describe_weight_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                                    uint32_t input_idx, velri_weight_packing *out);
void velri_cpu_pack_weight(const velri_backend_device *dev, const velri_weight_packing *packing,
                           const void *source, void *dst);

/* lowering.c */
velri_status velri_cpu_query_region(const velri_backend_device *dev,
                                    const velri_resolved_region *region);
velri_status velri_cpu_prepare_region(velri_backend_device *dev,
                                      const velri_resolved_region *region,
                                      velri_prepared_op **out_prepared);
void velri_cpu_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared);
void velri_cpu_plan_extend_lifetimes(const velri_backend_device *dev,
                                     const velri_lifetime_step *steps, uint32_t num_steps,
                                     uint32_t step_base, uint32_t *first_use, uint32_t *last_use);
void velri_cpu_fused_worker(void *vctx, size_t wid, size_t nw);
uint32_t velri_cpu_try_fuse_batch(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                  uint32_t rem, cpu_fused_ctx *out);

/* ortho.c */
void velri_cpu_ortho_fwht_f32(const float *x, uint32_t x_stride, uint32_t x_cols,
                              const uint8_t *suh, uint32_t suh_mode, float *y, uint32_t y_stride,
                              uint32_t y_cols, uint32_t r0, uint32_t r1, uint32_t block_size,
                              bool inverse);

/* dispatch.c */
velri_status velri_cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_completion);
velri_status velri_cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, velri_completion **out_completion);

/* device.c */
const velri_backend_vtable *velri_backend_cpu_vtable(void);

#endif /* VELRI_BACKEND_CPU_H */
