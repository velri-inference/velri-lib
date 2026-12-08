#ifndef VELRI_BACKEND_CPU_H
#define VELRI_BACKEND_CPU_H

#include "../../math/math_constants.h"
#include "kernels/kernel_table.h"
#include "os.h"
#include "pool.h"
#include "velri_lib/backend_cpu_ext.h"
#include "velri_lib/backend_util.h"
#include "w8a8.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Private CPU Backend Brick Header (`src/backend/cpu/`).
 * Everything CPU-specific (ISA detection, multi-ISA kernel vtables, weight packing,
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
    bool has_avx512_bf16;
} cpu_isa_info;

typedef struct {
#define FIELD_DEF(NAME, SIG) void (*NAME) SIG;
    VELRI_CPU_KERNELS(FIELD_DEF)
#undef FIELD_DEF
} cpu_kernel_vtable;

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
    const cpu_kernel_vtable *vt;
    cpu_kernel_vtable vt_storage;
    const velri_w8a8_kernel *w8a8;
    /* BLIS tile geometry queried directly from the active ISA kernel object. */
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

/* cpu_caps.c */
const cpu_isa_info *velri_cpu_caps_info(void);
bool velri_cpu_caps_variant_supported(cpu_isa_variant variant);
cpu_isa_variant velri_cpu_caps_resolve_variant(cpu_isa_variant variant);
const char *velri_cpu_caps_variant_name(cpu_isa_variant variant);

#if VELRI_X86_VARIANTS
/* kernels/linear.c (VELRI_ISA=avx512_bf16, VELRI_CPU_ONLY_BF16_DP=1) */
void velri_cpu_avx512_bf16_linear_bf16_f32 CPU_SIG_LINEAR(uint16_t, uint16_t, float);
#endif

/* pipeline.c */
const cpu_kernel_vtable *velri_cpu_resolve_kernel_vt(cpu_isa_variant variant);
bool velri_cpu_is_base_vt(const cpu_kernel_vtable *vt);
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
bool velri_cpu_describe_region_weight_pack(const velri_backend_device *dev,
                                           const velri_resolved_region *region, uint32_t input_idx,
                                           velri_weight_packing *out);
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

/* dispatch.c */
velri_status velri_cpu_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_completion);
velri_status velri_cpu_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, velri_completion **out_completion);

/* device.c */
const velri_backend_vtable *velri_backend_cpu_vtable(void);

#endif /* VELRI_BACKEND_CPU_H */
