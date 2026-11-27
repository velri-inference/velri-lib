#ifndef VELRI_BACKEND_CPU_INTERNAL_H
#define VELRI_BACKEND_CPU_INTERNAL_H

#include "core_internal.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Internal shared Slang AOT CPU kernel table, 1D worker partitioning,
 * physical-span overlap helpers, and batch-fusion interface.
 */

#define SLANG_CPU_W8A8_KERNELS(X)                                                                  \
    X(linear_w8a8_f32, (const int8_t *, uint32_t, const int8_t *, uint32_t, const float *,         \
                        const float *, const float *, uint32_t, float *, uint32_t, uint32_t,       \
                        uint32_t, uint32_t, uint32_t, uint32_t))                                   \
    X(linear_w8a8_f32_packed, (const int8_t *, uint32_t, const int8_t *, const float *,            \
                               const float *, const float *, uint32_t, float *, uint32_t,          \
                               uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))                  \
    X(pack_w8a8, (const int8_t *, uint32_t, uint32_t, uint32_t, int8_t *))

#define SLANG_CPU_COMMON_KERNELS(X)                                                                \
    X(linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,      \
                   float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))           \
    X(linear_f16_f32, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, const float *,      \
                       uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,        \
                       uint32_t))                                                                  \
    X(linear_bf16_f32, (const uint16_t *, uint32_t, const uint16_t *, uint32_t, const float *,     \
                        uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
                        uint32_t))                                                                 \
    X(linear_f32x_bf16w, (const float *, uint32_t, const uint16_t *, uint32_t, const float *,      \
                          uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,     \
                          uint32_t))                                                               \
    X(linear_f64, (const double *, uint32_t, const double *, uint32_t, const double *, uint32_t,   \
                   double *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))          \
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
    X(gated_silu_quant_f32, (const float *, const float *, float *, int8_t *, uint32_t, float *,   \
                             uint32_t, uint32_t, uint32_t, float))                                 \
    X(layernorm_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,   \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t, float))                     \
    X(rope_f32, (const float *, uint32_t, uint32_t, const float *, const float *, float *,         \
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                 uint32_t))                                                                        \
    X(rope_bf16, (const uint16_t *, uint32_t, uint32_t, const float *, const float *, uint16_t *,  \
                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,  \
                  uint32_t))                                                                       \
    X(activation_silu_f32, (const float *, float *, uint32_t, uint32_t))                           \
    X(activation_gelu_f32, (const float *, float *, uint32_t, uint32_t))                           \
    X(activation_relu2_f32, (const float *, float *, uint32_t, uint32_t))                          \
    X(gated_silu_f32, (const float *, const float *, float *, uint32_t, uint32_t, float))          \
    X(gated_gelu_f32, (const float *, const float *, float *, uint32_t, uint32_t, float))          \
    X(softmax_f32, (const float *, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(vec_axpby_f32, (float, const float *, float, const float *, float *, uint32_t, uint32_t))    \
    X(vec_mul_f32, (const float *, const float *, float *, uint32_t, uint32_t))                    \
    X(fwht_f32, (const float *, uint32_t, const uint8_t *, uint32_t, float *, uint32_t, uint32_t,  \
                 uint32_t, uint32_t, uint32_t))                                                    \
    X(quantize_row_f32_i8, (const float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,        \
                            uint32_t, uint32_t))                                                   \
    X(embedding_f32, (const float *, uint32_t, const int32_t *, uint32_t, uint32_t, uint32_t,      \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t))                            \
    X(copy_last_row_f32, (const float *, uint32_t, float *, uint32_t, uint32_t))                   \
    X(kv_append_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t,         \
                      uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,         \
                      uint32_t, uint32_t, uint32_t, uint32_t))                                     \
    X(attention_small_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,            \
                            const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t,        \
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,  \
                            float, uint32_t, uint32_t))                                            \
    X(attention_wide_f32, (const float *, uint32_t, const float *, uint32_t, uint32_t,             \
                           const float *, uint32_t, uint32_t, float *, uint32_t, uint32_t,         \
                           uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                           float, uint32_t, uint32_t))                                             \
    X(batched_linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *,        \
                           uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                           uint32_t, uint32_t, uint32_t))

#define SLANG_CPU_KERNELS(X) SLANG_CPU_COMMON_KERNELS(X) SLANG_CPU_W8A8_KERNELS(X)

typedef struct {
#define FIELD_DEF(NAME, SIG) void (*NAME) SIG;
    SLANG_CPU_KERNELS(FIELD_DEF)
#undef FIELD_DEF
} slang_cpu_vtable;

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
    return cpu_bound_span(&item->inputs[i], &item->op->inputs[i]);
}

static inline cpu_span cpu_output_span(const velri_submit_item *item, uint32_t i) {
    return cpu_bound_span(&item->outputs[i], &item->op->outputs[i]);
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
    CPU_FUSED_GATED_SILU_QUANT,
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
    uint32_t unit_offset;
    float eps_or_clamp;
    float *res;
    const float *x;
    const float *w;
    float *y;
    int8_t *x_i8;
    float *scale_out;
} cpu_fused_ctx;

void velri_cpu_fused_worker(void *vctx, size_t wid, size_t nw);
uint32_t velri_cpu_try_fuse_batch(const slang_cpu_vtable *vt, const velri_submit_item *items,
                                  uint32_t rem, cpu_fused_ctx *out);

#endif /* VELRI_BACKEND_CPU_INTERNAL_H */
