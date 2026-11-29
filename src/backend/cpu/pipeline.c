#include "backend.h"

/*
 * CPU Backend Slang AOT Kernel Table, ISA Selection, and Operation Querying.
 */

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

const slang_cpu_vtable *velri_cpu_resolve_slang_vt(cpu_isa_variant variant) {
    if (!velri_cpu_caps_variant_supported(variant)) {
        return nullptr;
    }
    cpu_isa_variant r = velri_cpu_caps_resolve_variant(variant);
#if VELRI_X86_VARIANTS
#if VELRI_HAS_SLANG_CPU_DOT
    if (r == CPU_ISA_AVX512 && velri_cpu_caps_info()->has_avx512_vnni) {
        return &g_vt_avx512_dot;
    }
#endif
    if (r == CPU_ISA_AVX512) return &g_vt_avx512;
    if (r == CPU_ISA_AVX2) return &g_vt_avx2;
#endif
    return (r == CPU_ISA_BASE) ? &g_vt_base : nullptr;
}

bool velri_cpu_is_base_vt(const slang_cpu_vtable *vt) {
    return vt == &g_vt_base;
}

bool velri_cpu_is_dot_vt(const slang_cpu_vtable *vt) {
#if VELRI_X86_VARIANTS && VELRI_HAS_SLANG_CPU_DOT
    return vt == &g_vt_avx512_dot;
#else
    (void)vt;
    return false;
#endif
}

uint32_t velri_cpu_dot_packed_stride(uint32_t depth) {
#if VELRI_X86_VARIANTS && VELRI_HAS_SLANG_CPU_DOT
    return velri_slang_dot_packed_stride(depth);
#else
    return depth;
#endif
}

velri_status velri_cpu_query_operation(const velri_backend_device *dev,
                                       const velri_resolved_op *op) {
    if (!dev || !op) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_op_validate(op);
    if (st != VELRI_OK) {
        return st;
    }
    if (op->kind == VELRI_OP_SLICE_WRITE && op->outputs[0].dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (op->kind == VELRI_OP_BATCHED_MATMUL &&
        op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D &&
        op->inputs[1].dtype != VELRI_DTYPE_F32) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (op->kind == VELRI_OP_CUSTOM) {
        if (!op->ext_op || !op->ext_op->host_exec) {
            return VELRI_ERR_UNSUPPORTED;
        }
        if (op->ext_op->host_query) {
            return op->ext_op->host_query(op, op->ext_op->user_data);
        }
    }
    return VELRI_OK;
}
