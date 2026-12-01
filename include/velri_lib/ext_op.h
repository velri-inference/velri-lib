#ifndef VELRI_LIB_EXT_OP_H
#define VELRI_LIB_EXT_OP_H

#include "velri_lib/types.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Generic External / Custom Operation Plugin ABI for Velri-lib.
 *
 * Strictly separates backend-agnostic op registration (`velri_ext_op_desc`) from
 * backend-specific execution providers registered by execution-ABI tag via
 * `velri_context_register_ext_op_provider`:
 *   - `VELRI_EXT_ABI_HOST_V1`:      host-memory worker-pool execution (`velri_ext_host_provider_v1`)
 *   - `VELRI_EXT_ABI_SPIRV_BDA_V1`: SPIR-V BDA compute execution (`velri_ext_spirv_provider_v1`)
 *
 * Adding a future backend provider ABI (e.g. Metal / CUDA) requires ZERO changes
 * to `velri_ext_op_desc` or `velri-lib/src/core/`.
 */

typedef uint32_t velri_ext_op_id;

#define VELRI_EXT_ABI_HOST_V1 "velri.ext.host.v1"
#define VELRI_EXT_ABI_SPIRV_BDA_V1 "velri.ext.spirv_bda.v1"

enum {
    VELRI_EXT_OP_INVALID_ID = 0xFFFFFFFFU,
    VELRI_EXT_OP_MAX_REGISTERED = 64U,
    VELRI_EXT_OP_MAX_PROVIDERS = 8U,
    VELRI_EXT_PROVIDER_ABI_MAX = 64U,
    VELRI_EXT_OP_MAX_SHADERS = 4U,
    VELRI_EXT_OP_PARAMS_MAX = 64U,
    VELRI_EXT_OP_NAME_MAX = 64U,
    VELRI_EXT_SPIRV_MAX_STAGES = 2U,
    VELRI_EXT_SPIRV_MAX_PC_BYTES = 128U,
    VELRI_EXT_BIND_SNAPSHOT_MAX = 4194304U,

    /* `velri_ext_op_desc.flags` */
    VELRI_EXT_OP_FLAG_DYNAMIC_SEQ = 1U << 0,

    /* `velri_ext_host_exec_ctx.host_isa_mask` */
    VELRI_EXT_HOST_ISA_AVX2 = 1U << 0,
    VELRI_EXT_HOST_ISA_AVX512 = 1U << 1,
    VELRI_EXT_HOST_ISA_NEON = 1U << 2,

    /* `velri_ext_spirv_caps.caps_mask` / `velri_ext_spirv_shader.req_caps` */
    VELRI_EXT_SPIRV_CAP_FP16_INT8 = 1U << 0,
    VELRI_EXT_SPIRV_CAP_COOPMAT_F16 = 1U << 1,
    VELRI_EXT_SPIRV_CAP_ALL_MASK = VELRI_EXT_SPIRV_CAP_FP16_INT8 | VELRI_EXT_SPIRV_CAP_COOPMAT_F16,

    /* Built-in compute stage bitmask reported by `velri_ext_spirv_provider_v1.query`. */
    VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W = 1U << 0,

    /* `velri_ext_gemm_f32x_f16w_args.flags` */
    VELRI_EXT_GEMM_FLAG_BIAS = 1U << 0,

    /* Sentinel `shader_index`: dispatch backend built-in F32 x F16 -> F32 CoopMat GEMM.
     * `push_const` must contain a `velri_ext_gemm_f32x_f16w_args` struct. */
    VELRI_EXT_SPIRV_BUILTIN_GEMM_F32X_F16W = 0xFFFFFFF0U
};

struct velri_resolved_op;
struct velri_context;

/* ---- Core Backend-Agnostic External Operation Descriptor ---- */

/* Host pointers passed to `validate_bind` are already offset by `op->inputs[i].byte_offset`
 * with `byte_sizes[i]` set to the remaining bytes from that offset. On non-host devices,
 * only the currently bound input and previously bound inputs in `validate_bind_mask`
 * (<= VELRI_EXT_BIND_SNAPSHOT_MAX bytes, snapshotted by the plan) are non-null. */
typedef struct {
    const struct velri_resolved_op *op;
    const void *host_ptrs[6];
    size_t byte_sizes[6];
    uint32_t binding_input_idx; /* Input index currently being bound */
    void *user_data;
} velri_ext_bind_check_ctx;

typedef struct velri_ext_op_desc {
    const char *name; /* Unique plugin operation name (< 64 bytes, copied by value) */
    void *user_data;
    uint32_t flags;               /* Bitmask of VELRI_EXT_OP_FLAG_* */
    uint32_t weight_storage_mask; /* Bit i => inputs[i] MUST have VELRI_STORAGE_WEIGHT */
    uint32_t validate_bind_mask;  /* Subset of weight_storage_mask to snapshot for cross-input validate_bind */

    /* Required structural validator invoked during plan preparation. */
    velri_status (*validate_op)(const struct velri_resolved_op *op, void *user_data);

    /* Optional host weight validator invoked in `velri_plan_bind_weight_host` BEFORE upload. */
    velri_status (*validate_bind)(const velri_ext_bind_check_ctx *ctx);
} velri_ext_op_desc;

/* Register a backend-agnostic custom op on `ctx`, then attach one or more execution providers
 * with `velri_context_register_ext_op_provider`. Re-registering identical descriptors/providers
 * is idempotent and returns `VELRI_OK`. */
velri_status velri_context_register_ext_op(struct velri_context *ctx,
                                           const velri_ext_op_desc *desc,
                                           velri_ext_op_id *out_id);
velri_status velri_context_register_ext_op_provider(struct velri_context *ctx, velri_ext_op_id id,
                                                    const char *provider_abi,
                                                    const void *provider_ptr, size_t provider_size);
velri_status velri_context_find_ext_op(const struct velri_context *ctx, const char *name,
                                       velri_ext_op_id *out_id);
const void *velri_ext_op_find_provider(const velri_ext_op_desc *ext, const char *provider_abi,
                                       size_t *out_size);

/* ---- Execution Provider ABI 1: Host-Memory Worker Pool (`VELRI_EXT_ABI_HOST_V1`) ---- */

typedef struct {
    const struct velri_resolved_op *op;
    const void *inputs[6];
    void *outputs[3];
    uint32_t active_rows;
    uint32_t host_isa_mask; /* Bitmask of VELRI_EXT_HOST_ISA_* */
    void *user_data;
} velri_ext_host_exec_ctx;

typedef struct {
    velri_status (*query)(const struct velri_resolved_op *op, void *user_data);
    void (*exec)(const velri_ext_host_exec_ctx *ctx, size_t worker_id, size_t num_workers);
} velri_ext_host_provider_v1;

/* ---- Execution Provider ABI 2: SPIR-V BDA Compute (`VELRI_EXT_ABI_SPIRV_BDA_V1`) ---- */

typedef struct {
    uint64_t x;
    uint64_t w;
    uint64_t bias;
    uint64_t y;
    uint32_t rows;
    uint32_t m;
    uint32_t k;
    uint32_t x_stride;
    uint32_t w_stride;
    uint32_t y_stride;
    uint32_t flags; /* Bitmask of VELRI_EXT_GEMM_FLAG_* */
    uint32_t pad;
} velri_ext_gemm_f32x_f16w_args;

typedef struct {
    const char *entry_name; /* SPIR-V entry point name (typically "main", < 64 bytes) */
    const uint32_t *spirv_words;
    size_t spirv_bytes;
    uint32_t req_caps; /* Bitmask of VELRI_EXT_SPIRV_CAP_* */
} velri_ext_spirv_shader;

typedef struct {
    uint32_t caps_mask; /* Bitmask of VELRI_EXT_SPIRV_CAP_* */
    uint32_t max_wg_count[3];
    uint32_t max_push_const_bytes;
    size_t max_scratch_bytes;
} velri_ext_spirv_caps;

typedef struct {
    const struct velri_resolved_op *op;
    uint64_t input_bda[6];
    uint64_t output_bda[3];
    uint32_t active_rows;
    uint64_t scratch_bda;
    size_t scratch_bytes;
    bool allow_scratch;
    velri_ext_spirv_caps caps;
    void *user_data;
} velri_ext_spirv_encode_ctx;

typedef struct {
    uint32_t shader_index; /* 0..num_shaders-1 or VELRI_EXT_SPIRV_BUILTIN_* */
    uint32_t gx, gy, gz;
    uint32_t push_const_size; /* Must be a multiple of 4 and <= caps.max_push_const_bytes */
    alignas(8) uint8_t push_const[VELRI_EXT_SPIRV_MAX_PC_BYTES];
} velri_ext_spirv_stage;

typedef struct {
    const velri_ext_spirv_shader *shaders; /* Must remain valid for lifetime of `ctx` */
    uint32_t num_shaders;
    velri_status (*query)(const struct velri_resolved_op *op, const velri_ext_spirv_caps *caps,
                          size_t *out_scratch_bytes, uint32_t *out_builtin_mask, void *user_data);
    velri_status (*encode)(const velri_ext_spirv_encode_ctx *ctx,
                           velri_ext_spirv_stage out_stages[VELRI_EXT_SPIRV_MAX_STAGES],
                           uint32_t *out_num_stages, size_t *out_scratch_used_bytes);
} velri_ext_spirv_provider_v1;

#endif /* VELRI_LIB_EXT_OP_H */
