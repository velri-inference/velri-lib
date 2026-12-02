#ifndef VELRI_BACKEND_VULKAN_H
#define VELRI_BACKEND_VULKAN_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include "os.h"
#include "velri_lib/backend_util.h"
#include "velri_lib/backend_vulkan_ext.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

/*
 * Internal shared types, ABI push-constant & host-BDA slab layouts, named tuning/hardware
 * constants, and cross-TU interfaces for the built-in Vulkan 1.3 Compute Backend.
 */

enum {
    VK_CMD_RING_SIZE              = 8U,
    VK_SPLITK_POOL_SIZE           = 4U,
    VK_MAPPED_IO_MAX_BYTES        = 256U * 1024U,       /* Keep BAR allocation small for inputs. */
    VK_READBACK_MAX_BYTES         = 4U * 1024U * 1024U, /* Covers 262k-vocab F32 logits (~1 MiB). */
    VK_STAGE_MAX_BYTES            = 4U * 1024U * 1024U,
    VK_UPLOAD_RING_SLOTS          = 8U,
    VK_UPLOAD_SLOT_MAX_BYTES      = 8U * 1024U * 1024U,
    VK_UPLOAD_UMA_SLOT_BYTES      = 4U * 1024U * 1024U,
    VK_UPLOAD_PREWARM_MIN_BYTES   = 4U * 1024U * 1024U,
    VK_UPLOAD_PACK_ALIGN          = 64U,
    VK_PIPE_CACHE_MAX_BYTES       = 64U * 1024U * 1024U,
    VK_MAX_PC_BYTES               = 128U,
    VK_MAX_DISPATCH_STAGES        = 4U,
    VK_MIN_BUF_ALIGN_BYTES        = 16U,
    VK_ATTN_FAST_HEAD_DIM         = 256U,
    VK_GEMM_F32_SMEM_BYTES        = 2U * 2U * 8U * 33U * 16U, /* 16896 B */
    VK_COOPMAT_128_SMEM_BYTES     = 2U * 128U * 5U * 16U,     /* 20480 B */
    VK_DEFAULT_TARGET_WGS         = 140U,
    VK_SHORT_GEMM_TARGET_WGS      = 512U,
    VK_MIXED_GEMM_MIN_ROWS        = 64U,
    VK_GEMV_WG_SIZE               = 128U,
    VK_ROW_WG_SIZE                = 256U,
    VK_SPLITKV_MIN_KV_LEN         = 256U,
    VK_SPLITKV_TILE_MIN_KV_LEN    = 128U,
    VK_SPLITKV_SLICED_MIN_KV_LEN  = 257U,
    VK_SPLITKV_MAX_SPLITS         = 64U,
    VK_SDPA_INDIRECT_ENTRY_UINTS  = 12U,
    VK_SDPA_INDIRECT_ENTRY_BYTES  = 48U,
    VK_ARGMAX_MAX_STAGE0_WGS      = 256U,
    VK_ARG_BUF_INIT_BYTES         = 64U * 1024U,
    VK_STEP_SLAB_SLOTS            = 1024U, /* 64 KiB shared host-BDA slab = 1024 captured batches */
    VK_ENC_SCRATCH_INIT_CAP       = 1024U,
    VK_ENC_SCRATCH_MAX_PREPARE_CAP = 32768U,
    VK_SUBALLOC_DEV_BLOCK_BYTES   = 32U * 1024U * 1024U,
    VK_SUBALLOC_HOST_BLOCK_BYTES  = 8U * 1024U * 1024U,
    VK_SUBALLOC_BAR_BLOCK_BYTES   = 4U * 1024U * 1024U
};

static inline bool vk_attn_is_wide(uint32_t dk, uint32_t dv) {
    return dk > VK_ATTN_FAST_HEAD_DIM || dv > VK_ATTN_FAST_HEAD_DIM;
}

#define VK_SPLITK_MAX_BYTES (32ULL * 1024ULL * 1024ULL)

/* Dynamic step-parameter uniform buffer read by persistent captured T=1 decode graphs. */
typedef struct {
    uint32_t seq_len;
    uint32_t pos_offset;
    uint32_t kv_pos;
    uint32_t pad[13];
} vk_gpu_step_params;
static_assert(sizeof(vk_gpu_step_params) == 64, "vk_gpu_step_params size mismatch");

/* ---- Capability Bitmask & Single-Source Pipeline Table ---- */

enum {
    VK_CAP_NONE          = 0U,
    VK_CAP_INT16         = 1U << 0,
    VK_CAP_F16_I8        = 1U << 1,
    VK_CAP_INT_DOT       = 1U << 2,
    VK_CAP_F32_GEMM      = 1U << 3,
    VK_CAP_BF16_EXT      = 1U << 4,
    VK_CAP_CM_F16        = 1U << 5,
    VK_CAP_CM_BF16       = 1U << 6,
    VK_CAP_CM_I8         = 1U << 7,
    VK_CAP_F16_KV        = 1U << 8,
    VK_CAP_SHARED_32K    = 1U << 9,
    VK_CAP_NV_ATTENTION  = 1U << 10,
    VK_CAP_SHARED_48K    = 1U << 11,
    VK_CAP_SUBGROUP_VOTE = 1U << 12,
    VK_CAP_NV_SM_BUILTINS = 1U << 13
};

/* X(ENUM_SUFFIX, spv_suffix, req_caps) — single source for PIPE_* enum and k_pipes[] table. */
#define VK_PIPELINES(X)                                                                           \
    X(RMSNORM_F32,                   rmsnorm_f32,                   VK_CAP_NONE)                  \
    X(RMSNORM_BF16,                  rmsnorm_bf16,                  VK_CAP_INT16)                 \
    X(RMSNORM_F16,                   rmsnorm_f16,                   VK_CAP_F16_I8)                \
    X(FUSED_ADD_RMSNORM_F32,         fused_add_rmsnorm_f32,         VK_CAP_NONE)                  \
    X(LAYERNORM_F32,                 layernorm_f32,                 VK_CAP_NONE)                  \
    X(ROPE_F32,                      rope_f32,                      VK_CAP_NONE)                  \
    X(ROPE_BF16,                     rope_bf16,                     VK_CAP_INT16)                 \
    X(ACT_SILU_F32,                  activation_silu_f32,           VK_CAP_NONE)                  \
    X(ACT_GELU_F32,                  activation_gelu_f32,           VK_CAP_NONE)                  \
    X(ACT_GELU_EXACT_F32,            activation_gelu_exact_f32,     VK_CAP_NONE)                  \
    X(ACT_RELU_F32,                  activation_relu_f32,           VK_CAP_NONE)                  \
    X(ACT_RELU2_F32,                 activation_relu2_f32,          VK_CAP_NONE)                  \
    X(ACT_IDENTITY_F32,              activation_identity_f32,       VK_CAP_NONE)                  \
    X(GATED_SILU_F32,                gated_silu_f32,                VK_CAP_NONE)                  \
    X(GATED_GELU_F32,                gated_gelu_f32,                VK_CAP_NONE)                  \
    X(VEC_AXPBY_F32,                 vec_axpby_f32,                 VK_CAP_NONE)                  \
    X(VEC_MUL_F32,                   vec_mul_f32,                   VK_CAP_NONE)                  \
    X(MASK_F32,                      mask_f32,                      VK_CAP_NONE)                  \
    X(SOFTMAX_F32,                   softmax_f32,                   VK_CAP_NONE)                  \
    X(FWHT_F32,                      fwht_f32,                      VK_CAP_F16_I8)                \
    X(ORTHO_DCT_FWHT_F32,            ortho_dct_fwht_f32,            VK_CAP_F16_I8)                \
    X(ORTHO_HADAMARD_STRIDED_F32,    ortho_hadamard_strided_f32,    VK_CAP_F16_I8)                \
    X(QUANTIZE_ROW_F32_I8,           quantize_row_f32_i8,           VK_CAP_F16_I8)                \
    X(ARGMAX_F32,                    argmax_f32,                    VK_CAP_NONE)                  \
    X(RMS_QUANT,                     rms_quant,                     VK_CAP_F16_I8)                \
    X(ADD_RMS_QUANT,                 add_rms_quant,                 VK_CAP_F16_I8)                \
    X(GATED_SILU_QUANT,              gated_silu_quant,              VK_CAP_F16_I8)                \
    X(PREFILL_ROPE_KV_F32,           prefill_rope_kv_f32,           VK_CAP_NONE)                  \
    X(PREFILL_ROPE_KV_F16KV,         prefill_rope_kv_f16kv,         VK_CAP_F16_KV)                \
    X(GEMV_F32,                      gemv_f32,                      VK_CAP_NONE)                  \
    X(RMS_QKV_F32,                   rms_qkv_f32,                   VK_CAP_NONE)                  \
    X(RMS_QKV_F16KV,                 rms_qkv_f16kv,                 VK_CAP_F16_KV)                \
    X(RMS_GATED_GEMV_F32,            rms_gated_gemv_f32,            VK_CAP_NONE)                  \
    X(GEMV_F16,                      gemv_f16,                      VK_CAP_F16_I8)                \
    X(GEMV_BF16,                     gemv_bf16,                     VK_CAP_INT16)                 \
    X(GEMV_F32X_F16W,                gemv_f32x_f16w,                VK_CAP_F16_KV)                \
    X(GEMV_F32X_BF16W,               gemv_f32x_bf16w,               VK_CAP_INT16)                 \
    X(GEMV_W8A8,                     gemv_w8a8,                     VK_CAP_F16_I8 | VK_CAP_INT_DOT) \
    X(GEMM_F32,                      gemm_f32,                      VK_CAP_F32_GEMM | VK_CAP_SHARED_32K) \
    X(GEMM_F32_128x256,              gemm_f32_128x256,              VK_CAP_F32_GEMM | VK_CAP_SHARED_32K) \
    X(GEMM_SHORT_F32,                gemm_short_f32,                VK_CAP_F32_GEMM)              \
    X(GEMV_ROWS_F32,                 gemv_rows_f32,                 VK_CAP_NONE)                  \
    X(SPLITK_REDUCE,                 splitk_reduce,                 VK_CAP_NONE)                  \
    X(SPLITK_REDUCE_W8A8,            splitk_reduce_w8a8,            VK_CAP_NONE)                  \
    X(GEMM_COOPMAT_F16,              gemm_coopmat_f16,              VK_CAP_CM_F16)                \
    X(GEMM_COOPMAT_BF16,             gemm_coopmat_bf16,             VK_CAP_CM_BF16)               \
    X(GEMM_COOPMAT_W8A8,             gemm_coopmat_w8a8,             VK_CAP_CM_I8)                 \
    X(GEMM_COOPMAT_W8A8_128_K128,    gemm_coopmat_w8a8_128_k128,    VK_CAP_CM_I8 | VK_CAP_SHARED_48K) \
    X(GEMM_COOPMAT_F16_64,           gemm_coopmat_f16_64,           VK_CAP_CM_F16)                \
    X(GEMM_F32_AS_F16,               gemm_f32_as_f16,               VK_CAP_CM_F16)                \
    X(GEMM_F32X_F16W,                gemm_f32x_f16w,                VK_CAP_CM_F16)                \
    X(GEMM_F32X_F16W_128,            gemm_f32x_f16w_128,            VK_CAP_CM_F16)                \
    X(GEMM_F32X_BF16W,               gemm_f32x_bf16w,               VK_CAP_CM_BF16)               \
    X(GEMM_F32X_BF16W_128,           gemm_f32x_bf16w_128,           VK_CAP_CM_BF16)               \
    X(GEMM_COOPMAT_BF16_64,          gemm_coopmat_bf16_64,          VK_CAP_CM_BF16)               \
    X(GEMM_COOPMAT_W8A8_64,          gemm_coopmat_w8a8_64,          VK_CAP_CM_I8)                 \
    X(GEMM_COOPMAT_W8A8_64_K128,     gemm_coopmat_w8a8_64_k128,     VK_CAP_CM_I8)                 \
    X(GEMM_COOPMAT_W8A8_128x64,      gemm_coopmat_w8a8_128x64,      VK_CAP_CM_I8 | VK_CAP_SHARED_32K) \
    X(GEMM_COOPMAT_W8A8_MULTI,       gemm_coopmat_w8a8_multi,       VK_CAP_CM_I8)                 \
    X(GEMM_COOPMAT_W8A8_MULTI_K128,  gemm_coopmat_w8a8_multi_k128,  VK_CAP_CM_I8 | VK_CAP_SHARED_48K) \
    X(GEMM_COOPMAT_W8A8_MULTI_64_K128, gemm_coopmat_w8a8_multi_64_k128, VK_CAP_CM_I8)             \
    X(GEMM_SHORT_W8A8,               gemm_short_w8a8,               VK_CAP_CM_I8)                 \
    X(EMBEDDING_F32,                 embedding_f32,                 VK_CAP_NONE)                  \
    X(EMBEDDING_F16_F32,             embedding_f16_f32,             VK_CAP_F16_KV)                \
    X(EMBEDDING_BF16_F32,            embedding_bf16_f32,            VK_CAP_INT16)                 \
    X(COPY_LAST_ROW_F32,             copy_last_row_f32,             VK_CAP_NONE)                  \
    X(KV_APPEND_F32,                 kv_append_f32,                 VK_CAP_NONE)                  \
    X(KV_APPEND_F16KV,               kv_append_f16kv,               VK_CAP_F16_KV)                \
    X(ATTENTION_DECODE_F32,          attention_decode_f32,          VK_CAP_NONE)                  \
    X(ATTENTION_DECODE_F16KV,        attention_decode_f16kv,        VK_CAP_F16_KV)                \
    X(ATTENTION_PREFILL_F32,         attention_prefill_f32,         VK_CAP_NONE)                  \
    X(ATTENTION_PREFILL_F16KV,       attention_prefill_f16kv,       VK_CAP_F16_KV)                \
    X(FLASH_ATTENTION_F32,           flash_attention_f32,           VK_CAP_NONE)                  \
    X(FLASH_ATTENTION_F16KV,         flash_attention_f16kv,         VK_CAP_F16_KV)                \
    X(PREFILL_FA2_D64_F32,           prefill_fa2_d64_f32,           VK_CAP_CM_F16 | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D64_F16KV,         prefill_fa2_d64_f16kv,         VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D64_COMP_F16KV,    prefill_fa2_d64_comp_f16kv,    VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D128_F32,          prefill_fa2_d128_f32,          VK_CAP_CM_F16 | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D128_F16KV,        prefill_fa2_d128_f16kv,        VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D128_COMP_F16KV,   prefill_fa2_d128_comp_f16kv,   VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D256_F32,          prefill_fa2_d256_f32,          VK_CAP_CM_F16 | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D256_F16KV,        prefill_fa2_d256_f16kv,        VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_FA2_D256_COMP_F16KV,   prefill_fa2_d256_comp_f16kv,   VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D64_F32_COMP,       prefill_nv_d64_f32_comp,       VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D64_F32_FAST,       prefill_nv_d64_f32_fast,       VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D64_F16KV_COMP,     prefill_nv_d64_f16kv_comp,     VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D64_F16KV_FAST,     prefill_nv_d64_f16kv_fast,     VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D128_F32_COMP,      prefill_nv_d128_f32_comp,      VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D128_F32_FAST,      prefill_nv_d128_f32_fast,      VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D128_F16KV_COMP,    prefill_nv_d128_f16kv_comp,    VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D128_F16KV_FAST,    prefill_nv_d128_f16kv_fast,    VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D256_F32_COMP,      prefill_nv_d256_f32_comp,      VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D256_F32_FAST,      prefill_nv_d256_f32_fast,      VK_CAP_NV_ATTENTION | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D256_F16KV_COMP,    prefill_nv_d256_f16kv_comp,    VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(PREFILL_NV_D256_F16KV_FAST,    prefill_nv_d256_f16kv_fast,    VK_CAP_NV_ATTENTION | VK_CAP_F16_KV | VK_CAP_SUBGROUP_VOTE) \
    X(ATTENTION_WIDE_F32,            attention_wide_f32,            VK_CAP_NONE)                  \
    X(ATTENTION_WIDE_F16KV,          attention_wide_f16kv,          VK_CAP_F16_KV)                \
    X(ATTENTION_SPLITKV_F32,         attention_splitkv_f32,         VK_CAP_NONE)                  \
    X(ATTENTION_SPLITKV_F16KV,       attention_splitkv_f16kv,       VK_CAP_F16_KV)                \
    X(ATTENTION_SPLITKV_REDUCE_F32,  attention_splitkv_reduce_f32,  VK_CAP_NONE)                  \
    X(ATTENTION_GROUPED_F16KV,       attention_grouped_f16kv,       VK_CAP_F16_KV)                \
    X(ATTENTION_PAGED_F32,           attention_paged_f32,           VK_CAP_NONE)                  \
    X(ATTENTION_PAGED_F16KV,         attention_paged_f16kv,         VK_CAP_F16_KV)                \
    X(SDPA_INDIRECT_SETUP,           sdpa_indirect_setup,           VK_CAP_NONE)                  \
    X(BATCHED_LINEAR_NT_F32,         batched_linear_nt_f32,         VK_CAP_NONE)                  \
    X(BATCHED_LINEAR_NN_F32,         batched_linear_nn_f32,         VK_CAP_NONE)                  \
    X(BMM_SEQ_NT_F32,                bmm_seq_nt_f32,                VK_CAP_NONE)                  \
    X(BMM_SEQ_NT_F16KV,              bmm_seq_nt_f16kv,              VK_CAP_F16_KV)                \
    X(BMM_SEQ_NN_F32,                bmm_seq_nn_f32,                VK_CAP_NONE)                  \
    X(BMM_SEQ_NN_F16KV,              bmm_seq_nn_f16kv,              VK_CAP_F16_KV)                \
    X(W8_FAST_EMBED,                 w8_fast_embed,                 VK_CAP_NONE)                  \
    X(W8_FAST_PREMETA_RMS_QUANT,     w8_fast_premeta_rms_quant,     VK_CAP_F16_I8)                \
    X(W8_FAST_QKV_F32,               w8_fast_qkv_f32,               VK_CAP_F16_I8 | VK_CAP_INT_DOT) \
    X(W8_FAST_QKV_F16KV,             w8_fast_qkv_f16kv,             VK_CAP_F16_I8 | VK_CAP_INT_DOT | VK_CAP_F16_KV) \
    X(W8_FAST_SDPA_GQA2_F32,         w8_fast_sdpa_gqa2_f32,         VK_CAP_NONE)                  \
    X(W8_FAST_SDPA_GQA2_F16KV,       w8_fast_sdpa_gqa2_f16kv,       VK_CAP_F16_KV)                \
    X(W8_FAST_SDPA_SHORT_F32,        w8_fast_sdpa_short_f32,        VK_CAP_NONE)                  \
    X(W8_FAST_SDPA_SHORT_F16KV,      w8_fast_sdpa_short_f16kv,      VK_CAP_F16_KV)                \
    X(W8_FAST_SDPA_F32,              w8_fast_sdpa_f32,              VK_CAP_NONE)                  \
    X(W8_FAST_SDPA_F16KV,            w8_fast_sdpa_f16kv,            VK_CAP_F16_KV)                \
    X(W8_FAST_SDPA_REDUCE_F32,       w8_fast_sdpa_reduce_f32,       VK_CAP_NONE)                  \
    X(W8_FAST_GEMV_RES_S,            w8_fast_gemv_res_s,            VK_CAP_F16_I8 | VK_CAP_INT_DOT) \
    X(W8_FAST_GEMV_RES,              w8_fast_gemv_res,              VK_CAP_F16_I8 | VK_CAP_INT_DOT) \
    X(W8_FAST_GATED,                 w8_fast_gated,                 VK_CAP_F16_I8 | VK_CAP_INT_DOT)

enum {
#define VK_PIPE_ENUM(NAME, SPV, CAPS) PIPE_##NAME,
    VK_PIPELINES(VK_PIPE_ENUM)
#undef VK_PIPE_ENUM
    PIPE_COUNT
};

/* ---- X-Macro Vulkan Loader Tables ---- */

#define VK_INST_FUNCS(X)                             \
    X(vkDestroyInstance)                             \
    X(vkEnumeratePhysicalDevices)                    \
    X(vkGetPhysicalDeviceProperties2)                \
    X(vkGetPhysicalDeviceFeatures2)                  \
    X(vkGetPhysicalDeviceMemoryProperties)           \
    X(vkGetPhysicalDeviceQueueFamilyProperties)      \
    X(vkEnumerateDeviceExtensionProperties)          \
    X(vkCreateDevice)                                \
    X(vkGetDeviceProcAddr)

#define VK_DEV_FUNCS(X)                              \
    X(vkDestroyDevice)                               \
    X(vkGetDeviceQueue)                              \
    X(vkCreateCommandPool)                           \
    X(vkDestroyCommandPool)                          \
    X(vkAllocateCommandBuffers)                      \
    X(vkResetCommandBuffer)                          \
    X(vkBeginCommandBuffer)                          \
    X(vkEndCommandBuffer)                            \
    X(vkQueueSubmit)                                 \
    X(vkQueueWaitIdle)                               \
    X(vkCreateFence)                                 \
    X(vkDestroyFence)                                \
    X(vkWaitForFences)                               \
    X(vkResetFences)                                 \
    X(vkCreateSemaphore)                             \
    X(vkDestroySemaphore)                            \
    X(vkWaitSemaphores)                              \
    X(vkGetSemaphoreCounterValue)                    \
    X(vkQueueSubmit2)                                \
    X(vkCreateBuffer)                                \
    X(vkDestroyBuffer)                               \
    X(vkGetBufferMemoryRequirements)                 \
    X(vkAllocateMemory)                              \
    X(vkFreeMemory)                                  \
    X(vkBindBufferMemory)                            \
    X(vkMapMemory)                                   \
    X(vkUnmapMemory)                                 \
    X(vkGetBufferDeviceAddress)                      \
    X(vkCreateShaderModule)                          \
    X(vkDestroyShaderModule)                         \
    X(vkCreatePipelineLayout)                        \
    X(vkDestroyPipelineLayout)                       \
    X(vkCreatePipelineCache)                         \
    X(vkDestroyPipelineCache)                        \
    X(vkGetPipelineCacheData)                        \
    X(vkCreateComputePipelines)                      \
    X(vkDestroyPipeline)                             \
    X(vkCmdBindPipeline)                             \
    X(vkCmdPushConstants)                            \
    X(vkCmdDispatch)                                 \
    X(vkCmdDispatchIndirect)                         \
    X(vkCmdPipelineBarrier)                          \
    X(vkCmdCopyBuffer)                               \
    X(vkCmdFillBuffer)

typedef struct {
    velri_os_lib *dl;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
#define DECL_INST_FIELD(NAME) PFN_##NAME NAME;
    VK_INST_FUNCS(DECL_INST_FIELD)
#undef DECL_INST_FIELD
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    VkInstance instance;
} vk_inst_loader;

typedef struct {
    size_t offset;
    size_t size;
} vk_block_span;

typedef struct vk_mem_block {
    VkDeviceMemory memory;
    uint32_t mem_type;
    bool has_bda;
    bool is_host_visible;
    size_t size;
    void *host_map;
    vk_block_span *free_spans;
    uint32_t num_free;
    uint32_t cap_free;
    uint32_t live_allocs;
    struct vk_mem_block *next;
} vk_mem_block;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceAddress bda;
    size_t size;
    void *host_map;        /* Persistent host mapping for writable IO, UMA, or UVA shared host. */
    vk_mem_block *sub_block;
    size_t sub_offset;
    size_t sub_size;
    uint64_t last_upload_timeline; /* Target xfer_timeline of last async upload referencing this buffer (0 = none). */
    bool is_shared_host;   /* True => HOST_VISIBLE | HOST_COHERENT (+ CACHED) BDA shared with CPU. */
    bool is_imported_host; /* True => imported via VK_EXT_external_memory_host (skip vkUnmapMemory). */
} vk_buf;

typedef struct {
    vk_buf *buf;
    size_t used;
    size_t cap;
    bool failed;
} vk_arg_writer;

typedef struct vk_step_slab {
    vk_buf *buf;
    uint64_t used_mask[VK_STEP_SLAB_SLOTS / 64U];
    struct vk_step_slab *next;
} vk_step_slab;

typedef enum {
    VK_SPLITK_NONE        = 0,
    VK_SPLITK_GEMM        = 1,
    VK_SPLITK_ATTN        = 2,
    VK_SPLITK_EXT_SCRATCH = 3
} vk_splitk_kind;

typedef struct {
    VkPipeline pipe;
    uint32_t gx, gy, gz;
    VkBuffer indirect_buf;
    VkDeviceSize indirect_offset;
    bool is_indirect;
    bool no_barrier_before; /* Skip intra-item compute barrier before this stage (e.g. mutually exclusive indirect dispatches). */
    uint32_t pc_size;
    alignas(8) uint8_t pc[VK_MAX_PC_BYTES];
} vk_dispatch_stage;

static inline void set_dispatch_stage(vk_dispatch_stage *st, VkPipeline pipe, const void *pc,
                                      size_t pc_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    st->pipe = pipe;
    st->gx = gx;
    st->gy = gy;
    st->gz = gz;
    st->indirect_buf = VK_NULL_HANDLE;
    st->indirect_offset = 0U;
    st->is_indirect = false;
    st->no_barrier_before = false;
    st->pc_size = (uint32_t)pc_size;
    memcpy(st->pc, pc, pc_size);
}

static inline void set_indirect_dispatch_stage(vk_dispatch_stage *st, VkPipeline pipe,
                                               const void *pc, size_t pc_size,
                                               VkBuffer indirect_buf,
                                               VkDeviceSize indirect_offset) {
    st->pipe = pipe;
    st->gx = 1U;
    st->gy = 1U;
    st->gz = 1U;
    st->indirect_buf = indirect_buf;
    st->indirect_offset = indirect_offset;
    st->is_indirect = true;
    st->no_barrier_before = false;
    st->pc_size = (uint32_t)pc_size;
    memcpy(st->pc, pc, pc_size);
}

typedef struct {
    vk_dispatch_stage stages[VK_MAX_DISPATCH_STAGES];
    uint32_t num_stages;
    vk_splitk_kind splitk_kind;
    size_t splitk_bytes;
    uint32_t consumed;       /* Number of consecutive submit items folded into this dispatch (>= 1). */
    bool fused;              /* True if produced by a multi-op fusion in lowering.c. */
    bool fused_sdpa_append;  /* True if this dispatch already appended K/V for the next SDPA item. */
} vk_encoded_dispatch;

struct velri_completion {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    vk_encoded_dispatch *enc_scratch;
    uint32_t enc_scratch_cap;
    vk_buf *arg_buf;
    int splitk_pool_idx;     /* -1 if none; 0..VK_SPLITK_POOL_SIZE-1 if holding a pooled buffer. */
    int32_t *pending_argmax_out;
    const vk_buf *argmax_out_buf;
    bool in_use;
    bool is_captured_graph;
    bool waited;
};

struct velri_captured_graph {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkCommandBuffer cmd_long; /* Optional Split-KV fast W8A8 decode cmd for kv_pos+1 >= long_kv_min. */
    VkCommandBuffer tail_readback_cmd;
    VkCommandBuffer tail_argmax_cmd;
    VkFence fence;
    struct velri_completion comp;
    vk_step_slab *step_slab;
    uint32_t step_slot;
    VkDeviceAddress step_bda;
    vk_gpu_step_params *step_map;
    vk_buf *readback;       /* Private coherent staging for full-logits readback (<= 4 MiB). */
    vk_buf *argmax_part;    /* Private device partials for GPU greedy argmax. */
    vk_buf *argmax_out;     /* Private coherent 16 B host-mapped result for GPU greedy argmax. */
    vk_buf *arg_buf;        /* Private host-BDA slab buffer for fused decode projection args. */
    vk_buf *splitkv_buf;    /* Private Split-KV partials buffer (zero cross-slot contention). */
    vk_buf *layer_desc_buf; /* Private host-BDA array of vk_sdpa_layer_desc. */
    vk_buf *indirect_buf;   /* Private device STORAGE|INDIRECT|BDA buffer (48 B per SDPA layer). */
    vk_buf *fast_meta_buf;  /* Private device ping-pong pre-meta buffer for fast W8A8 decode. */
    uint32_t num_sdpa_layers;
    uint32_t long_kv_min;
    bool require_explicit_pos_offset;
    uint32_t default_pos_offset;
    bool has_pos_bound;
    uint32_t max_pos_offset;
    bool has_kv_bound;
    uint32_t max_kv_pos;
};

struct velri_prepared_op {
    int pipe_id;
    int alt_pipe_id;                   /* LINEAR: GEMV pipeline for dynamic active_rows <= 2 */
    int reduce_pipe_id;                /* LINEAR Split-K: PIPE_SPLITK_REDUCE */
    int stage2_decode_pipe_id;         /* SDPA: stage 2 decode/wide pipeline */
    velri_linear_mode linear_mode;     /* LINEAR: classified mode for unified CoopMat tile selection */
    bool short_w8a8;
    bool flash_prefill;                /* Eligible layout; final addresses checked when encoding. */
    bool is_custom;
    uint32_t custom_builtin_mask;
    int stage2_prefill_pipe_id;        /* SDPA: PIPE_ATTENTION_PREFILL_F32 */
    int stage2_splitkv_pipe_id;        /* SDPA: PIPE_ATTENTION_SPLITKV_F32 */
    int stage3_splitkv_reduce_pipe_id; /* SDPA: PIPE_ATTENTION_SPLITKV_REDUCE_F32 */
    uint32_t split_k;
    size_t splitk_bytes;
    size_t arg_slab_bytes;             /* Worst-case per-op contribution to batch arg slab. */
    size_t paged_arg_bytes;            /* Worst-case single-batch paged metadata bytes (SDPA). */
};

typedef struct {
    uint64_t code_hash;
    size_t bytes;
    char entry[VELRI_EXT_OP_NAME_MAX];
    VkPipeline pipe;
} vk_ext_pipe_entry;

typedef struct {
    VkBool32 shader_int16;
    VkBool32 storage_16bit;
    VkBool32 storage_8bit;
    VkBool32 shader_float16;
    VkBool32 shader_int8;
    VkBool32 subgroup_size_control;
    VkBool32 compute_full_subgroups;
} vk_probed_feats;

typedef struct {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    size_t used;
    VkBuffer last_dst_buf;
    size_t dst_min_start;
    size_t dst_max_end;
    uint64_t wait_compute_val; /* Optional compute_timeline value to wait on before DMA starts. */
    bool recording; /* `cmd` is open and holds >= 1 batched `vkCmdCopyBuffer` */
    bool pending;   /* submitted to `dev->xfer_queue`; wait `fence` before reusing slot */
} vk_upload_slot;

typedef struct {
    vk_buf *buf;
    bool in_use;
} vk_splitk_pool_entry;

struct velri_backend_device {
    vk_inst_loader inst;
#define DECL_DEV_FIELD(NAME) PFN_##NAME NAME;
    VK_DEV_FUNCS(DECL_DEV_FIELD)
#undef DECL_DEV_FIELD

    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t queue_family;
    uint32_t xfer_queue_family;
    bool has_dedicated_xfer_queue;
    uint32_t local_index;
    uint32_t subgroup_size;
    bool force_subgroup_32;
    bool compute_full_subgroups;
    uint32_t target_wgs;
    uint32_t sm_count;
    uint32_t max_wg_count[3];
    uint32_t max_wg_size_x;
    uint32_t max_wg_invocations;
    uint32_t max_memory_alloc_count;
    uint32_t live_vk_allocs;
    uint32_t caps_mask;
    velri_device_caps caps;

    VkDevice device;
    VkQueue queue;
    VkQueue xfer_queue;
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT;
#endif
    VkSemaphore xfer_timeline;
    uint64_t xfer_timeline_val;
    uint64_t compute_waited_xfer_val;
    VkSemaphore compute_timeline;
    uint64_t compute_timeline_val;
    uint64_t prev_compute_timeline_val;
    VkPipelineLayout pipe_layout;
    VkPipelineCache pipe_cache;
    char pipe_cache_file[128];
    size_t pipe_cache_saved_bytes;
    uint64_t pipe_cache_saved_hash;
    bool pipe_cache_dirty;
    _Atomic(VkPipeline) pipes[PIPE_COUNT];
    vk_ext_pipe_entry *ext_pipes;
    uint32_t num_ext_pipes;
    uint32_t cap_ext_pipes;

    velri_os_mutex *mtx;          /* Serializes queues, ring/pool/block allocation, cmd submission. */
    velri_os_mutex *pipe_mtx;     /* Serializes shader/pipeline compilation off dev->mtx. */
    velri_os_mutex *readback_mtx; /* Serializes stage_buf/xfer_cmd without blocking compute. */
    velri_os_cond *slot_cv;

    /* Dedicated readback/zero transfer slot + cached readback staging (under `readback_mtx`). */
    VkCommandPool xfer_pool;
    VkCommandBuffer xfer_cmd;
    VkFence xfer_fence;
    VkBuffer stage_buf;
    VkDeviceMemory stage_mem;
    void *stage_map;
    size_t stage_cap;

    /* Pipelined write-combined async upload ring (single contiguous buffer sliced across slots). */
    VkBuffer upload_buf;
    VkDeviceMemory upload_mem;
    void *upload_map;
    size_t upload_slot_cap;
    vk_upload_slot upload_ring[VK_UPLOAD_RING_SLOTS];
    uint32_t upload_cur;

    /* Async compute submission ring (0-alloc hot path; per-slot scratch + arg slab). */
    struct velri_completion ring[VK_CMD_RING_SIZE];

    /* Pooled Split-K / Split-KV partial buffers (eliminates global splitk_busy stall). */
    vk_splitk_pool_entry splitk_pool[VK_SPLITK_POOL_SIZE];
    size_t splitk_high_water;

    /* Persistent scratch buffers for standalone `velri_vk_argmax_f32` (0-alloc hot path). */
    vk_buf *argmax_part_buf;
    vk_buf *argmax_out_buf;

    /* Coalescing block sub-allocator for small/medium Vulkan buffers. */
    vk_mem_block *mem_blocks;

    /* Shared host-BDA slab pool for captured-graph `vk_gpu_step_params`. */
    vk_step_slab *step_slabs;
    uint32_t live_prepared_ops;
    size_t prepared_arg_slab_bytes;
    size_t prepared_paged_arg_bytes;

    /* Backend-private options parsed from `backends.vulkan.*`. */
    bool allow_f16_matmul;
    bool allow_f16_attention_matmul;
    bool enable_uva;
    bool ext_external_memory_host;
    size_t min_host_ptr_align;
    vk_probed_feats features;
};

static inline uint32_t velri_vk_clamp_gx(const velri_backend_device *dev, uint32_t gx) {
    if (gx == 0U) return 1U;
    return (gx > dev->max_wg_count[0]) ? dev->max_wg_count[0] : gx;
}

static inline bool velri_vk_mixed_gemm_fits(const velri_backend_device *dev, uint32_t rows,
                                            uint32_t cols) {
    return rows >= VK_MIXED_GEMM_MIN_ROWS &&
           velri_div_ceil_u32(cols, 64U) <= dev->max_wg_count[0] &&
           velri_div_ceil_u32(rows, 64U) <= dev->max_wg_count[1];
}

/* Q-tiled FlashAttention-2 (64 queries/WG, dedicated D in {64, 128, 256}) on KHR CoopMat. */
static inline bool velri_vk_fa2_fits(const velri_backend_device *dev,
                                     const velri_resolved_region *reg, uint32_t rows) {
    const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    uint32_t dv = velri_region_sdpa_dv(reg);
    size_t kv_mask = (k->dtype == VELRI_DTYPE_F16) ? 7U : 3U;
    return rows >= 32U && !reg->raw.attr.sdpa.ring_kv && dev->subgroup_size == 32U &&
           (dev->caps_mask & VK_CAP_SUBGROUP_VOTE) != 0U && dk == dv &&
           (dk == 64U || dk == 128U || dk == 256U) && (q->strides[0] & 3U) == 0U &&
           ((k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1]) & kv_mask) == 0U;
}

/* GQA-adaptive NV CoopMat2 FlashAttention-2 (D=64, 8 warps/WG, 2 WGs/SM, F32KV & F16KV).
 * Returns qh_per_wg in {8, 4, 2, 1} dividing gqa with (16 * (8/qh_per_wg)) dividing rows, else 0. */
static inline uint32_t velri_vk_nv_fa2_qh_per_wg(const velri_backend_device *dev,
                                                 const velri_resolved_region *reg, uint32_t rows) {
    const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
    const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    const uint32_t dv = velri_region_sdpa_dv(reg);
    if (rows < 16U || (rows & 15U) != 0U || reg->raw.attr.sdpa.ring_kv ||
        dev->subgroup_size != 32U || (dev->caps_mask & VK_CAP_NV_ATTENTION) == 0U ||
        (dev->caps_mask & VK_CAP_SUBGROUP_VOTE) == 0U || dk != dv ||
        (dk != 64U && dk != 128U && dk != 256U) || (q->strides[0] & 3U) != 0U) {
        return 0U;
    }
    size_t kv_mask = (k->dtype == VELRI_DTYPE_F16) ? 7U : 3U;
    if (((k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1]) & kv_mask) != 0U) {
        return 0U;
    }
    uint32_t gqa = reg->raw.attr.sdpa.n_heads / reg->raw.attr.sdpa.n_kv_heads;
    const uint32_t cands[4] = {8U, 4U, 2U, 1U};
    for (uint32_t i = 0U; i < 4U; ++i) {
        uint32_t qh = cands[i];
        uint32_t wg_q_rows = (8U / qh) * 16U;
        if (gqa % qh == 0U && rows % wg_q_rows == 0U) {
            return qh;
        }
    }
    return 0U;
}

static inline int velri_vk_nv_fa2_pipe_id(const velri_backend_device *dev, uint32_t dk, bool f16) {
    static const int k_tbl[3][2][2] = {
        {{PIPE_PREFILL_NV_D64_F32_COMP, PIPE_PREFILL_NV_D64_F32_FAST},
         {PIPE_PREFILL_NV_D64_F16KV_COMP, PIPE_PREFILL_NV_D64_F16KV_FAST}},
        {{PIPE_PREFILL_NV_D128_F32_COMP, PIPE_PREFILL_NV_D128_F32_FAST},
         {PIPE_PREFILL_NV_D128_F16KV_COMP, PIPE_PREFILL_NV_D128_F16KV_FAST}},
        {{PIPE_PREFILL_NV_D256_F32_COMP, PIPE_PREFILL_NV_D256_F32_FAST},
         {PIPE_PREFILL_NV_D256_F16KV_COMP, PIPE_PREFILL_NV_D256_F16KV_FAST}},
    };
    uint32_t di = (dk == 128U) ? 1U : ((dk == 256U) ? 2U : 0U);
    return k_tbl[di][f16 ? 1U : 0U][dev->allow_f16_attention_matmul ? 1U : 0U];
}

static inline int velri_vk_fa2_pipe_id(const velri_backend_device *dev, uint32_t dk, bool f16) {
    static const int k_tbl[3][3] = {
        {PIPE_PREFILL_FA2_D64_F32, PIPE_PREFILL_FA2_D64_COMP_F16KV, PIPE_PREFILL_FA2_D64_F16KV},
        {PIPE_PREFILL_FA2_D128_F32, PIPE_PREFILL_FA2_D128_COMP_F16KV, PIPE_PREFILL_FA2_D128_F16KV},
        {PIPE_PREFILL_FA2_D256_F32, PIPE_PREFILL_FA2_D256_COMP_F16KV, PIPE_PREFILL_FA2_D256_F16KV},
    };
    uint32_t di = (dk == 64U) ? 0U : ((dk == 128U) ? 1U : 2U);
    return k_tbl[di][f16 ? (dev->allow_f16_attention_matmul ? 2U : 1U) : 0U];
}

static inline uint64_t velri_vk_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline void velri_vk_factor_large_p2(uint32_t p2, uint32_t *out_b1, uint32_t *out_b2) {
    uint32_t bits = 0U;
    for (uint32_t v = p2; v > 1U; v >>= 1U) {
        bits++;
    }
    uint32_t b1 = 1U << (bits / 2U);
    uint32_t b2 = p2 / b1;
    *out_b1 = b1;
    *out_b2 = b2;
}

static inline uint32_t velri_vk_effective_splitkv_len(uint32_t kv_pos, uint32_t max_ctx,
                                                      uint32_t sw) {
    uint64_t kv_end64 = (uint64_t)kv_pos + 1ULL;
    uint32_t kv_end = (kv_end64 < (uint64_t)max_ctx) ? (uint32_t)kv_end64 : max_ctx;
    return (sw > 0U && kv_end > sw) ? sw : kv_end;
}

static inline void velri_vk_record_compute_barrier(velri_backend_device *dev,
                                                   VkCommandBuffer cmd) {
    VkMemoryBarrier mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &mbar, 0U, nullptr,
                              0U, nullptr);
}

static inline void velri_vk_release_completion_locked(velri_backend_device *dev,
                                                      struct velri_completion *comp) {
    bool wake = !comp->is_captured_graph;
    if (comp->splitk_pool_idx >= 0 && comp->splitk_pool_idx < (int)VK_SPLITK_POOL_SIZE) {
        dev->splitk_pool[comp->splitk_pool_idx].in_use = false;
        comp->splitk_pool_idx = -1;
        wake = true;
    }
    comp->pending_argmax_out = nullptr;
    comp->argmax_out_buf = nullptr;
    comp->in_use = false;
    comp->waited = false;
    if (wake) {
        velri_os_cond_broadcast(dev->slot_cv);
    }
}

/* Decode 16-byte argmax output [bits(val), idx, bad, 0] into *out_index (-1 on invalid/NaN/-INF). */
static inline void velri_vk_decode_argmax_result(const void *host_map, int32_t *out_index) {
    if (!out_index) return;
    if (!host_map) {
        *out_index = -1;
        return;
    }
    uint32_t res[4];
    memcpy(res, host_map, sizeof(res));
    if (res[2] != 0U || res[1] == UINT32_MAX || res[0] == 0xFF800000U ||
        res[1] > (uint32_t)INT32_MAX) {
        *out_index = -1;
    } else {
        *out_index = (int32_t)res[1];
    }
}

/* ---- Cross-TU Vulkan Backend Functions ---- */

/* device.c */
velri_status velri_vk_activate_locked(velri_backend_device *dev);
velri_status velri_vk_init_cmd_slot(velri_backend_device *dev, VkCommandPool *out_pool,
                                    VkCommandBuffer *out_cmd, VkFence *out_fence);
velri_status velri_vk_init_cmd_slot_on(velri_backend_device *dev, uint32_t queue_family,
                                       VkCommandPool *out_pool, VkCommandBuffer *out_cmd,
                                       VkFence *out_fence);
void velri_vk_save_pipe_cache(velri_backend_device *dev);
const velri_backend_vtable *velri_backend_vulkan_vtable(void);

/* memory.c */
velri_status velri_vk_alloc_buf_locked(velri_backend_device *dev, size_t bytes, size_t align,
                                       vk_buf **out_buf);
velri_status velri_vk_alloc_indirect_buf_locked(velri_backend_device *dev, size_t bytes,
                                                vk_buf **out_buf);
velri_status velri_vk_alloc_arg_buf_locked(velri_backend_device *dev, size_t bytes,
                                           vk_buf **out_buf);
velri_status velri_vk_ensure_arg_buf_locked(velri_backend_device *dev, vk_buf **buf_ptr,
                                            size_t min_bytes);
void *velri_vk_arg_writer_alloc(vk_arg_writer *w, size_t bytes, uint64_t *out_bda);
void velri_vk_free_buf_locked(velri_backend_device *dev, vk_buf *b);
void velri_vk_free_all_mem_blocks_locked(velri_backend_device *dev);
void velri_vk_record_readback(velri_backend_device *dev, VkCommandBuffer cmd, VkBuffer src,
                              velri_io_range range, VkBuffer dst);
velri_status velri_vk_alloc_readback_locked(velri_backend_device *dev, size_t bytes, vk_buf **out);
velri_status velri_vk_alloc_step_slot_locked(velri_backend_device *dev, vk_step_slab **out_slab,
                                             uint32_t *out_slot, VkDeviceAddress *out_bda,
                                             vk_gpu_step_params **out_map);
void velri_vk_free_step_slot_locked(vk_step_slab *slab, uint32_t slot);
void velri_vk_free_all_step_slabs_locked(velri_backend_device *dev);
velri_status velri_vk_splitk_reserve_locked(velri_backend_device *dev, size_t target_bytes,
                                            size_t fallback_bytes, bool required);
velri_status velri_vk_splitk_acquire_locked(velri_backend_device *dev, size_t min_bytes,
                                            int *out_idx, vk_buf **out_buf);
void velri_vk_free_splitk_pool_locked(velri_backend_device *dev);
velri_status velri_vk_init_staging_buffer(velri_backend_device *dev);
void velri_vk_destroy_upload_ring_locked(velri_backend_device *dev);
velri_status velri_vk_flush_uploads_locked(velri_backend_device *dev, bool wait_all);
velri_status velri_vk_submit_compute_multi_locked(velri_backend_device *dev,
                                                  const VkCommandBuffer *cmds, uint32_t num_cmds,
                                                  VkFence fence);
velri_status velri_vk_submit_compute_locked(velri_backend_device *dev, VkCommandBuffer cmd,
                                            VkFence fence);
velri_status velri_vk_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                            velri_arena_kind arena_kind, void **out_mem_handle);
void velri_vk_free(velri_backend_device *dev, void *mem_handle);
velri_status velri_vk_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                  const velri_buffer_binding *src, size_t bytes);
velri_status velri_vk_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                    const void *src_ram, size_t bytes);
velri_status velri_vk_copy_from_ram_async(velri_backend_device *dev,
                                          const velri_buffer_binding *dst, const void *src_ram,
                                          size_t bytes);
velri_status velri_vk_copy_uva_to_device_async(velri_backend_device *dev,
                                               const velri_buffer_binding *dst,
                                               const velri_buffer_binding *src_uva, size_t bytes);
velri_status velri_vk_alloc_shared_host(velri_backend_device *dev, size_t bytes, size_t align,
                                        void **out_mem_handle, void **out_host_ptr);
velri_status velri_vk_import_host_ptr(velri_backend_device *dev, const void *host_ptr,
                                      size_t bytes, bool read_only, void **out_mem_handle,
                                      size_t *out_base_offset);
velri_status velri_vk_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes);
uint64_t velri_vk_query_alloc_count(const velri_backend_device *dev);
void velri_vk_note_host_alloc(void);

/* lowering.c */
typedef struct {
    uint64_t address;
    size_t bytes;
} vk_device_span;

typedef enum {
    VK_RMS_ALIGN_NONE  = 0,
    VK_RMS_ALIGN_ROW4  = 1, /* dim/xs/ys % 4 == 0, x/y/w BDA % 16 == 0 */
    VK_RMS_ALIGN_DIM16 = 2, /* dim % 16 == 0, x/w BDA % 16 == 0 */
} vk_rms_align_mode;

typedef struct {
    uint64_t x, w, y;
    uint32_t rows, dim, x_stride, y_stride;
    float eps;
    bool has_weight, unit_offset;
    vk_device_span sp_x, sp_w, sp_y;
} vk_rms_info;

typedef struct {
    uint64_t x, x_i8, scale_out;
    uint32_t rows, k, x_stride, xi8_stride;
    vk_device_span sp_x, sp_xi8, sp_scale;
} vk_quant_info;

typedef struct {
    uint64_t x, w, bias, x_scale, w_scale, y;
    uint32_t rows, m, k, x_stride, w_stride, y_stride, flags;
    bool has_bias;
    vk_device_span sp_x, sp_w, sp_bias, sp_xs, sp_ws, sp_y;
} vk_w8_lin_info;

typedef struct {
    uint64_t a, b, y;
    uint32_t count;
    float alpha, beta;
    bool has_b;
    vk_device_span sp_a, sp_b, sp_y;
} vk_axpby_info;

typedef struct {
    uint64_t x, y, cos_tbl, sin_tbl;
    uint32_t rows, n_heads, head_dim, pos_offset, x_stride, y_stride;
    vk_device_span sp_cos, sp_sin;
} vk_rope_info;

bool velri_vk_parse_rms_f32(const velri_submit_item *it, bool single_row_only, bool require_weight,
                            vk_rms_align_mode align_mode, vk_rms_info *out);
bool velri_vk_parse_quant_row(const velri_submit_item *it, bool single_row_only,
                              vk_quant_info *out);
bool velri_vk_parse_w8_linear(const velri_submit_item *it, uint32_t min_rows, uint32_t max_rows,
                              vk_w8_lin_info *out);
bool velri_vk_parse_axpby_add_inplace(const velri_submit_item *it, bool allow_commuted,
                                      vk_axpby_info *out);
bool velri_vk_parse_half_rope_f32(const velri_submit_item *it, uint32_t min_rows, uint32_t max_rows,
                                  bool require_inplace, vk_rope_info *out);
typedef struct {
    uint64_t in_norm_w, post_norm_w;
    uint64_t qw, kw, vw, ow;
    uint64_t q_scale, k_scale, v_scale, o_scale;
    uint64_t q_bias, k_bias, v_bias, o_bias;
    uint64_t gate_w, up_w, down_w;
    uint64_t gate_scale, up_scale, down_scale;
    uint64_t gate_bias, up_bias, down_bias;
    uint64_t q_buf, attn_out, mlp_buf;
    uint64_t k_cache, v_cache;
    uint64_t cos_tbl, sin_tbl;
    uint32_t k_head_stride, k_row_stride;
    uint32_t v_head_stride, v_row_stride;
    uint32_t sliding_window, causal_flags, layer_flags, max_ctx;
    float clamp_limit, in_eps, post_eps, attn_scale;
} vk_fast_w8_layer_info;

typedef struct {
    uint64_t token_ids, embed_w, x;
    uint64_t final_norm_w, lm_head_w, lm_head_scale, lm_head_bias, logits;
    uint32_t dim, q_dim, kv_dim, ff, vocab_size;
    uint32_t n_heads, n_kv_heads, head_dim, half_rot_dim;
    uint32_t embed_dtype, embed_stride, model_flags, lm_head_stride16;
    float final_eps, embed_scale;
} vk_fast_w8_model_info;

typedef struct {
    vk_fast_w8_model_info md;
    vk_fast_w8_layer_info *layers; /* Caller frees via free() when match returns true. */
    uint32_t n_layers;
    bool kv_is_f16;
    bool use_private_x;
} vk_fast_w8_match;

bool velri_vk_match_fast_w8a8_decode(const velri_backend_device *dev,
                                     const velri_submit_item *items, uint32_t count,
                                     vk_fast_w8_match *out);
void velri_vk_plan_extend_lifetimes(const velri_backend_device *dev,
                                    const velri_lifetime_step *steps, uint32_t num_steps,
                                    uint32_t step_base, uint32_t *first_use, uint32_t *last_use);
uint32_t velri_vk_try_fuse_items(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint64_t step_params_bda, vk_arg_writer *args_w,
                                 vk_encoded_dispatch *out);

/* pipeline.c */
static inline VkPipeline velri_vk_load_pipe(const velri_backend_device *dev, int id) {
    if (!dev || id < 0 || id >= PIPE_COUNT) {
        return VK_NULL_HANDLE;
    }
    return atomic_load_explicit(&dev->pipes[id], memory_order_acquire);
}
VkPipeline velri_vk_get_pipe(velri_backend_device *dev, int id);
void velri_vk_precompile_pipes(velri_backend_device *dev, const int *ids, size_t count);
VkPipeline velri_vk_get_ext_pipe(velri_backend_device *dev, const velri_ext_spirv_shader *sh);
void velri_vk_fill_ext_spirv_caps(const velri_backend_device *dev, velri_ext_spirv_caps *out);
bool velri_vk_splitk_layout(uint32_t sk, uint32_t rows, uint32_t m, uint32_t *out_part_stride,
                            size_t *out_bytes);
uint32_t velri_vk_choose_split_k(uint32_t rows, uint32_t m, uint32_t k, uint32_t tile_m,
                                 uint32_t tile_n, uint32_t target_wgs, uint32_t bk_elems);
bool velri_vk_select_w8a8_k128(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                               uint32_t k, bool allow_splitk, int *out_pipe, uint32_t *out_sk);
int velri_vk_select_coopmat_pipe(const velri_backend_device *dev, velri_linear_mode mode,
                                 uint32_t rows, uint32_t m, uint32_t k, int *out_gemv_id,
                                 int *out_cm64_id, int *out_cm_main_id, int *out_cm_128x64_id);
bool velri_vk_splitkv_layout(uint32_t n_splits, uint32_t n_heads, uint32_t d_v,
                             uint32_t *out_part_stride, size_t *out_bytes);
uint32_t velri_vk_splitkv_min_len(const velri_backend_device *dev, const velri_resolved_region *reg);
/* Each group stays within the Q heads sharing one KV head. */
static inline uint32_t velri_vk_decode_group_size(uint32_t queries_per_kv, uint32_t d_k) {
    if (d_k == 256U) {
        return (queries_per_kv % 2U == 0U) ? 2U : 1U;
    }
    if (d_k == 64U || d_k == 128U) {
        if (queries_per_kv % 4U == 0U) return 4U;
        if (queries_per_kv % 3U == 0U) return 3U;
        if (queries_per_kv % 2U == 0U) return 2U;
    }
    return 1U;
}
typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_v;
    uint32_t min_len;
    uint32_t split_limit;
    uint32_t group_heads;
    uint32_t target_wgs;
    uint32_t keys_per_split;
    uint32_t max_splits_cap;
    uint32_t part_stride;
    size_t max_bytes;
} vk_splitkv_policy;

uint32_t velri_vk_splitkv_limit(const velri_backend_device *dev, const velri_resolved_region *reg);
void velri_vk_init_splitkv_policy(const velri_backend_device *dev, const velri_resolved_region *reg,
                                  uint64_t bda_or, size_t budget_bytes, bool check_grouped_pipe,
                                  vk_splitkv_policy *out);
void velri_vk_init_fast_w8_splitkv_policy(const velri_backend_device *dev, uint32_t n_heads,
                                          uint32_t n_kv_heads, uint32_t head_dim,
                                          bool use_gqa2_4slice, vk_splitkv_policy *out);
uint32_t velri_vk_choose_split_kv(const vk_splitkv_policy *pol, uint32_t eff_kv);
velri_status velri_vk_resolve_op_pipes(const velri_backend_device *dev, const velri_resolved_op *op,
                                       struct velri_prepared_op *out_plan);
velri_status velri_vk_resolve_region_pipes(const velri_backend_device *dev,
                                           const velri_resolved_region *reg,
                                           struct velri_prepared_op *out_plan);
velri_status velri_vk_query_operation(const velri_backend_device *dev, const velri_resolved_op *op);
velri_status velri_vk_query_region(const velri_backend_device *dev,
                                   const velri_resolved_region *reg);
velri_status velri_vk_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                 velri_prepared_op **out_prepared);
velri_status velri_vk_prepare_region(velri_backend_device *dev, const velri_resolved_region *reg,
                                     velri_prepared_op **out_prepared);
void velri_vk_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared);

/* dispatch.c */
bool velri_vk_binding_bda(const velri_buffer_binding *b, uint64_t *out_bda);
velri_status velri_vk_ensure_enc_scratch(vk_encoded_dispatch **buf, uint32_t *cap, uint32_t count);
void velri_vk_fill_sdpa_kv_append_stage(const velri_backend_device *dev, VkPipeline pipe,
                                        const velri_resolved_region *reg,
                                        const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                        const uint64_t ob[3], uint64_t step_params,
                                        uint32_t same_kv, vk_dispatch_stage *out);
void velri_vk_fill_sdpa_attn_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                   const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                   const uint64_t ob[3], uint64_t step_params,
                                   uint32_t value_slices, uint64_t k_new, uint64_t v_new,
                                   uint32_t gx, uint32_t gy, VkBuffer ind_buf,
                                   VkDeviceSize ind_off, vk_dispatch_stage *out);
void velri_vk_fill_splitkv_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                 const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                 const uint64_t ob[3], uint64_t partials, uint64_t step_params,
                                 uint64_t ind_entry, uint32_t part_stride, uint32_t n_splits,
                                 uint32_t group_heads, VkBuffer ind_buf, VkDeviceSize ind_off,
                                 vk_dispatch_stage *out);
void velri_vk_fill_splitkv_reduce_stage(VkPipeline pipe, uint64_t partials, uint64_t out_bda,
                                        uint64_t ind_entry, uint32_t n_heads, uint32_t d_v,
                                        uint32_t part_stride, uint32_t n_splits,
                                        uint32_t value_slices, VkBuffer ind_buf,
                                        VkDeviceSize ind_off, vk_dispatch_stage *out);
void velri_vk_record_shared_host_barrier(velri_backend_device *dev, VkCommandBuffer cmd,
                                         const velri_submit_item *items, uint32_t count);
typedef velri_status (*vk_encode_item_override_fn)(void *ctx, uint32_t item_idx,
                                                   const velri_submit_item *item,
                                                   bool skip_kv_append, bool *out_handled,
                                                   vk_encoded_dispatch *out_enc);
velri_status velri_vk_encode_batch_ex(velri_backend_device *dev, const velri_submit_item *items,
                                      uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                      bool reject_wanted_splitk, uint64_t splitk_bda,
                                      size_t splitk_cap, vk_arg_writer *args_w,
                                      vk_encode_item_override_fn override_fn, void *override_ctx,
                                      vk_encoded_dispatch *out_enc, uint32_t *out_num_enc,
                                      size_t *out_max_splitk);
velri_status velri_vk_encode_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                   uint64_t splitk_bda, size_t splitk_cap, vk_arg_writer *args_w,
                                   vk_encoded_dispatch *out_enc, uint32_t *out_num_enc,
                                   size_t *out_max_splitk);
void velri_vk_record_stage(velri_backend_device *dev, VkCommandBuffer cmd,
                           const vk_dispatch_stage *ds);
void velri_vk_record_encoded_dispatches_ex(velri_backend_device *dev, VkCommandBuffer cmd,
                                           const velri_submit_item *items, uint32_t num_items,
                                           const vk_encoded_dispatch *enc, uint32_t num_enc,
                                           uint64_t splitk_bda, size_t splitk_cap,
                                           bool skip_initial_barrier);
void velri_vk_record_encoded_dispatches(velri_backend_device *dev, VkCommandBuffer cmd,
                                        const velri_submit_item *items, uint32_t num_items,
                                        const vk_encoded_dispatch *enc, uint32_t num_enc,
                                        uint64_t splitk_bda, size_t splitk_cap);
void velri_vk_record_argmax(velri_backend_device *dev, VkCommandBuffer cmd, uint64_t logits_bda,
                            uint32_t count, const vk_buf *part_buf, const vk_buf *out_buf);
velri_status velri_vk_argmax_f32(velri_backend_device *dev, const velri_buffer_binding *src,
                                 uint32_t count, int32_t *out_index);
velri_status velri_vk_submit(velri_backend_device *dev, const velri_submit_item *item,
                             velri_completion **out_completion);
velri_status velri_vk_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, velri_completion **out_completion);
velri_status velri_vk_wait(velri_backend_device *dev, velri_completion *comp);
void velri_vk_destroy_completion(velri_backend_device *dev, velri_completion *comp);

/* capture.c */
velri_status velri_vk_capture_graph(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, const velri_capture_readback *readback,
                                    const void **out_readback_ptr,
                                    velri_captured_graph **out_graph);
void velri_vk_destroy_captured_graph(velri_backend_device *dev, velri_captured_graph *graph);
velri_status velri_vk_replay_graph(velri_backend_device *dev, velri_captured_graph *graph,
                                   const velri_step_params *params,
                                   velri_completion **out_completion);

#endif /* VELRI_BACKEND_VULKAN_H */
