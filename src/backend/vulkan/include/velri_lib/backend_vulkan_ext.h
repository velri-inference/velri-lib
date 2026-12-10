#ifndef VELRI_LIB_BACKEND_VULKAN_EXT_H
#define VELRI_LIB_BACKEND_VULKAN_EXT_H

#include "velri_lib/ext_op.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Vulkan / SPIR-V BDA External Operation Execution Provider ABI (`VELRI_EXT_ABI_SPIRV_BDA_V1`).
 *
 * Owned and installed exclusively by the Vulkan backend brick (`src/backend/vulkan/`).
 * Deleting `src/backend/vulkan/` removes this header cleanly without affecting core or other bricks.
 */

#define VELRI_EXT_ABI_SPIRV_BDA_V1 "velri.ext.spirv_bda.v1"

enum {
    VELRI_EXT_OP_MAX_SHADERS     = 8U,
    VELRI_EXT_SPIRV_MAX_STAGES   = 4U,
    VELRI_EXT_SPIRV_MAX_PC_BYTES = 128U,

    /* `velri_ext_spirv_caps.caps_mask` / `velri_ext_spirv_shader.req_caps`.
     * Shaders requesting `VELRI_EXT_SPIRV_CAP_COOPMAT_F16` or `VELRI_EXT_SPIRV_CAP_SUBGROUP_32`
     * require `local_size_x % 32 == 0` (pinned to Wave32 when `subgroupSizeControl` is active);
     * `COOPMAT_F16` additionally requires `<= 32 KiB` shared memory. */
    VELRI_EXT_SPIRV_CAP_FP16_INT8   = 1U << 0,
    VELRI_EXT_SPIRV_CAP_COOPMAT_F16 = 1U << 1,
    VELRI_EXT_SPIRV_CAP_SUBGROUP_32 = 1U << 2,
    VELRI_EXT_SPIRV_CAP_INT_DOT     = 1U << 3,
    VELRI_EXT_SPIRV_CAP_ALL_MASK    = VELRI_EXT_SPIRV_CAP_FP16_INT8 |
                                      VELRI_EXT_SPIRV_CAP_COOPMAT_F16 |
                                      VELRI_EXT_SPIRV_CAP_SUBGROUP_32 |
                                      VELRI_EXT_SPIRV_CAP_INT_DOT,

    /* Built-in compute stage bitmask reported by `velri_ext_spirv_provider_v1.query`. */
    VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W = 1U << 0,

    /* `velri_ext_gemm_f32x_f16w_args.flags` */
    VELRI_EXT_GEMM_FLAG_BIAS = 1U << 0,

    /* Sentinel `shader_index`: dispatch backend built-in F32 x F16 -> F32 CoopMat GEMM.
     * `push_const` must contain a `velri_ext_gemm_f32x_f16w_args` struct. */
    VELRI_EXT_SPIRV_BUILTIN_GEMM_F32X_F16W = 0xFFFFFFF0U
};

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
    uint64_t input_bda[VELRI_OP_MAX_INPUTS];
    uint64_t output_bda[VELRI_OP_MAX_OUTPUTS];
    uint32_t active_rows;
    uint64_t scratch_bda;
    size_t scratch_bytes;
    bool allow_scratch;
    uint64_t atomic_counters_bda; /* Zero-initialized self-resetting uint32 atomic counters (or 0). */
    size_t atomic_counters_bytes;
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

#endif /* VELRI_LIB_BACKEND_VULKAN_EXT_H */
