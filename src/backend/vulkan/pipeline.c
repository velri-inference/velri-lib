#include "backend.h"
#include "velri_vk_shaders.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan SPIR-V Compute Pipeline Table, Lazy Compilation, Split-K Planning,
 * and Operation Preparation.
 */

typedef struct {
    const uint32_t *code;
    size_t bytes;
    uint32_t req_caps;
} vk_pipe_spec;

static const vk_pipe_spec k_pipes[PIPE_COUNT] = {
    [PIPE_RMSNORM_F32]           = {spv_vk_rmsnorm_f32, spv_vk_rmsnorm_f32_bytes, VK_CAP_NONE},
    [PIPE_RMSNORM_BF16]          = {spv_vk_rmsnorm_bf16, spv_vk_rmsnorm_bf16_bytes, VK_CAP_INT16},
    [PIPE_RMSNORM_F16]           = {spv_vk_rmsnorm_f16, spv_vk_rmsnorm_f16_bytes, VK_CAP_F16_I8},
    [PIPE_FUSED_ADD_RMSNORM_F32] = {spv_vk_fused_add_rmsnorm_f32, spv_vk_fused_add_rmsnorm_f32_bytes, VK_CAP_NONE},
    [PIPE_LAYERNORM_F32]         = {spv_vk_layernorm_f32, spv_vk_layernorm_f32_bytes, VK_CAP_NONE},
    [PIPE_ROPE_F32]              = {spv_vk_rope_f32, spv_vk_rope_f32_bytes, VK_CAP_NONE},
    [PIPE_ROPE_BF16]             = {spv_vk_rope_bf16, spv_vk_rope_bf16_bytes, VK_CAP_INT16},
    [PIPE_ACT_SILU_F32]          = {spv_vk_activation_silu_f32, spv_vk_activation_silu_f32_bytes, VK_CAP_NONE},
    [PIPE_ACT_GELU_F32]          = {spv_vk_activation_gelu_f32, spv_vk_activation_gelu_f32_bytes, VK_CAP_NONE},
    [PIPE_ACT_RELU2_F32]         = {spv_vk_activation_relu2_f32, spv_vk_activation_relu2_f32_bytes, VK_CAP_NONE},
    [PIPE_ACT_IDENTITY_F32]      = {spv_vk_activation_identity_f32, spv_vk_activation_identity_f32_bytes, VK_CAP_NONE},
    [PIPE_GATED_SILU_F32]        = {spv_vk_gated_silu_f32, spv_vk_gated_silu_f32_bytes, VK_CAP_NONE},
    [PIPE_GATED_GELU_F32]        = {spv_vk_gated_gelu_f32, spv_vk_gated_gelu_f32_bytes, VK_CAP_NONE},
    [PIPE_VEC_AXPBY_F32]         = {spv_vk_vec_axpby_f32, spv_vk_vec_axpby_f32_bytes, VK_CAP_NONE},
    [PIPE_VEC_MUL_F32]           = {spv_vk_vec_mul_f32, spv_vk_vec_mul_f32_bytes, VK_CAP_NONE},
    [PIPE_MASK_F32]              = {spv_vk_mask_f32, spv_vk_mask_f32_bytes, VK_CAP_NONE},
    [PIPE_SOFTMAX_F32]           = {spv_vk_softmax_f32, spv_vk_softmax_f32_bytes, VK_CAP_NONE},
    [PIPE_FWHT_F32]              = {spv_vk_fwht_f32, spv_vk_fwht_f32_bytes, VK_CAP_F16_I8},
    [PIPE_ORTHO_DCT_FWHT_F32]    = {spv_vk_ortho_dct_fwht_f32, spv_vk_ortho_dct_fwht_f32_bytes, VK_CAP_F16_I8},
    [PIPE_ORTHO_HADAMARD_STRIDED_F32] = {spv_vk_ortho_hadamard_strided_f32, spv_vk_ortho_hadamard_strided_f32_bytes, VK_CAP_F16_I8},
    [PIPE_RMS_QUANT]             = {spv_vk_rms_quant, spv_vk_rms_quant_bytes, VK_CAP_F16_I8},
    [PIPE_ADD_RMS_QUANT]         = {spv_vk_add_rms_quant, spv_vk_add_rms_quant_bytes, VK_CAP_F16_I8},
    [PIPE_GATED_SILU_QUANT]      = {spv_vk_gated_silu_quant, spv_vk_gated_silu_quant_bytes, VK_CAP_F16_I8},
    [PIPE_QUANTIZE_ROW_F32_I8]   = {spv_vk_quantize_row_f32_i8, spv_vk_quantize_row_f32_i8_bytes, VK_CAP_F16_I8},
    [PIPE_QKV_ROPE_CACHE_F32] = {spv_vk_qkv_rope_cache_f32, spv_vk_qkv_rope_cache_f32_bytes, VK_CAP_NONE},
    [PIPE_QKV_ROPE_CACHE_F16KV] = {spv_vk_qkv_rope_cache_f16kv, spv_vk_qkv_rope_cache_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_RMS_QKV_F32] = {spv_vk_rms_qkv_f32, spv_vk_rms_qkv_f32_bytes, VK_CAP_NONE},
    [PIPE_RMS_QKV_F16KV] = {spv_vk_rms_qkv_f16kv, spv_vk_rms_qkv_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_RMS_GATED_GEMV_F32] = {spv_vk_rms_gated_gemv_f32, spv_vk_rms_gated_gemv_f32_bytes, VK_CAP_NONE},
    [PIPE_GATED_GEMV_F32] = {spv_vk_gated_gemv_f32, spv_vk_gated_gemv_f32_bytes, VK_CAP_NONE},
    [PIPE_GEMV_RESIDUAL_F32] = {spv_vk_gemv_residual_f32, spv_vk_gemv_residual_f32_bytes, VK_CAP_NONE},
    [PIPE_GEMV_F32]              = {spv_vk_gemv_f32, spv_vk_gemv_f32_bytes, VK_CAP_NONE},
    [PIPE_GEMV_F16]              = {spv_vk_gemv_f16, spv_vk_gemv_f16_bytes, VK_CAP_F16_I8},
    [PIPE_GEMV_BF16]             = {spv_vk_gemv_bf16, spv_vk_gemv_bf16_bytes, VK_CAP_INT16},
    [PIPE_GATED_W8A8] = {spv_vk_gated_w8a8, spv_vk_gated_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_RMS_GATED_W8A8] = {spv_vk_rms_gated_w8a8, spv_vk_rms_gated_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_QKV_ROPE_W8A8] = {spv_vk_qkv_rope_w8a8, spv_vk_qkv_rope_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_RMS_QKV_W8A8] = {spv_vk_rms_qkv_w8a8, spv_vk_rms_qkv_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_QUANT_GEMV_W8A8] = {spv_vk_quant_gemv_w8a8, spv_vk_quant_gemv_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_QUANT_GEMV_W8A8_8K] = {spv_vk_quant_gemv_w8a8_8k, spv_vk_quant_gemv_w8a8_8k_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_GEMV_W8A8]             = {spv_vk_gemv_w8a8, spv_vk_gemv_w8a8_bytes, VK_CAP_F16_I8 | VK_CAP_INT_DOT},
    [PIPE_GEMM_SHORT_F32]        = {spv_vk_gemm_short_f32, spv_vk_gemm_short_f32_bytes, VK_CAP_F32_GEMM},
    [PIPE_GEMV_ROWS_F32]         = {spv_vk_gemv_rows_f32, spv_vk_gemv_rows_f32_bytes, VK_CAP_NONE},
    [PIPE_GEMM_F32]              = {spv_vk_gemm_f32, spv_vk_gemm_f32_bytes, VK_CAP_F32_GEMM | VK_CAP_SHARED_32K},
    [PIPE_GEMM_F32_128x256]      = {spv_vk_gemm_f32_128x256, spv_vk_gemm_f32_128x256_bytes, VK_CAP_F32_GEMM | VK_CAP_SHARED_32K},
    [PIPE_SPLITK_REDUCE]         = {spv_vk_splitk_reduce, spv_vk_splitk_reduce_bytes, VK_CAP_NONE},
    [PIPE_SPLITK_REDUCE_W8A8]    = {spv_vk_splitk_reduce_w8a8, spv_vk_splitk_reduce_w8a8_bytes, VK_CAP_NONE},
    [PIPE_GEMM_COOPMAT_F16]      = {spv_vk_gemm_coopmat_f16, spv_vk_gemm_coopmat_f16_bytes, VK_CAP_CM_F16},
    [PIPE_GEMM_COOPMAT_BF16]     = {spv_vk_gemm_coopmat_bf16, spv_vk_gemm_coopmat_bf16_bytes, VK_CAP_CM_BF16},
    [PIPE_GEMM_COOPMAT_W8A8]     = {spv_vk_gemm_coopmat_w8a8, spv_vk_gemm_coopmat_w8a8_bytes, VK_CAP_CM_I8},
    [PIPE_GEMM_COOPMAT_W8A8_128_K128] = {spv_vk_gemm_coopmat_w8a8_128_k128, spv_vk_gemm_coopmat_w8a8_128_k128_bytes, VK_CAP_CM_I8 | VK_CAP_SHARED_48K},
    [PIPE_GEMM_COOPMAT_F16_64]   = {spv_vk_gemm_coopmat_f16_64, spv_vk_gemm_coopmat_f16_64_bytes, VK_CAP_CM_F16},
    [PIPE_GEMM_F32_AS_F16]       = {spv_vk_gemm_f32_as_f16, spv_vk_gemm_f32_as_f16_bytes, VK_CAP_CM_F16},
    [PIPE_GEMM_F32X_F16W]        = {spv_vk_gemm_f32x_f16w, spv_vk_gemm_f32x_f16w_bytes, VK_CAP_CM_F16},
    [PIPE_GEMM_COOPMAT_BF16_64]  = {spv_vk_gemm_coopmat_bf16_64, spv_vk_gemm_coopmat_bf16_64_bytes, VK_CAP_CM_BF16},
    [PIPE_GEMM_SHORT_W8A8]       = {spv_vk_gemm_short_w8a8, spv_vk_gemm_short_w8a8_bytes, VK_CAP_CM_I8},
    [PIPE_GEMM_COOPMAT_W8A8_64]  = {spv_vk_gemm_coopmat_w8a8_64, spv_vk_gemm_coopmat_w8a8_64_bytes, VK_CAP_CM_I8},
    [PIPE_GEMM_COOPMAT_W8A8_64_K128] = {spv_vk_gemm_coopmat_w8a8_64_k128, spv_vk_gemm_coopmat_w8a8_64_k128_bytes, VK_CAP_CM_I8},
    [PIPE_GEMM_COOPMAT_W8A8_128x64] = {spv_vk_gemm_coopmat_w8a8_128x64, spv_vk_gemm_coopmat_w8a8_128x64_bytes, VK_CAP_CM_I8 | VK_CAP_SHARED_32K},
    [PIPE_EMBEDDING_F32]         = {spv_vk_embedding_f32, spv_vk_embedding_f32_bytes, VK_CAP_NONE},
    [PIPE_COPY_LAST_ROW_F32]     = {spv_vk_copy_last_row_f32, spv_vk_copy_last_row_f32_bytes, VK_CAP_NONE},
    [PIPE_KV_APPEND_F32]         = {spv_vk_kv_append_f32, spv_vk_kv_append_f32_bytes, VK_CAP_NONE},
    [PIPE_KV_APPEND_F16KV]         = {spv_vk_kv_append_f16kv, spv_vk_kv_append_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_ATTENTION_DECODE_F32]  = {spv_vk_attention_decode_f32, spv_vk_attention_decode_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_DECODE_F16KV]  = {spv_vk_attention_decode_f16kv, spv_vk_attention_decode_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_ATTENTION_PREFILL_F32] = {spv_vk_attention_prefill_f32, spv_vk_attention_prefill_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_PREFILL_F16KV] = {spv_vk_attention_prefill_f16kv, spv_vk_attention_prefill_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_FLASH_ATTENTION_F32]   = {spv_vk_flash_attention_f32, spv_vk_flash_attention_f32_bytes, VK_CAP_NONE},
    [PIPE_FLASH_ATTENTION_F16KV]   = {spv_vk_flash_attention_f16kv, spv_vk_flash_attention_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_PREFILL_FA2_F32] = {spv_vk_prefill_fa2_f32, spv_vk_prefill_fa2_f32_bytes, VK_CAP_CM_F16 | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE},
    [PIPE_PREFILL_FA2_F16KV] = {spv_vk_prefill_fa2_f16kv, spv_vk_prefill_fa2_f16kv_bytes, VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE},
    [PIPE_PREFILL_FA2_COMP_F16KV] = {spv_vk_prefill_fa2_comp_f16kv, spv_vk_prefill_fa2_comp_f16kv_bytes, VK_CAP_CM_F16 | VK_CAP_F16_KV | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE},
    [PIPE_PREFILL_COOP_NV_F16KV] = {spv_vk_prefill_coop_nv_f16kv, spv_vk_prefill_coop_nv_f16kv_bytes, VK_CAP_NV_ATTENTION | VK_CAP_F16_KV},
    [PIPE_PREFILL_TILE_F32]      = {spv_vk_prefill_tile_f32, spv_vk_prefill_tile_f32_bytes, VK_CAP_F32_GEMM},
    [PIPE_PREFILL_SPLIT_F32] = {spv_vk_prefill_split_f32, spv_vk_prefill_split_f32_bytes, VK_CAP_F32_GEMM},
    [PIPE_PREFILL_SPLIT_F16KV] = {spv_vk_prefill_split_f16kv, spv_vk_prefill_split_f16kv_bytes, VK_CAP_F16_KV | VK_CAP_F32_GEMM},
    [PIPE_PREFILL_MERGE_F32] = {spv_vk_prefill_merge_f32, spv_vk_prefill_merge_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_WIDE_F32]    = {spv_vk_attention_wide_f32, spv_vk_attention_wide_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_WIDE_F16KV]    = {spv_vk_attention_wide_f16kv, spv_vk_attention_wide_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_ATTENTION_SPLITKV_F32] = {spv_vk_attention_splitkv_f32, spv_vk_attention_splitkv_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_SPLITKV_F16KV] = {spv_vk_attention_splitkv_f16kv, spv_vk_attention_splitkv_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_ATTENTION_GROUPED_F16KV] = {spv_vk_attention_grouped_f16kv, spv_vk_attention_grouped_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_ATTENTION_MERGE64_F32] = {spv_vk_attention_merge64_f32, spv_vk_attention_merge64_f32_bytes, VK_CAP_NONE},
    [PIPE_ATTENTION_SPLITKV_REDUCE_F32] = {spv_vk_attention_splitkv_reduce_f32, spv_vk_attention_splitkv_reduce_f32_bytes, VK_CAP_NONE},
    [PIPE_BATCHED_LINEAR_NT_F32] = {spv_vk_batched_linear_nt_f32, spv_vk_batched_linear_nt_f32_bytes, VK_CAP_NONE},
    [PIPE_BATCHED_LINEAR_NN_F32] = {spv_vk_batched_linear_nn_f32, spv_vk_batched_linear_nn_f32_bytes, VK_CAP_NONE},
    [PIPE_BMM_SEQ_NT_F32]        = {spv_vk_bmm_seq_nt_f32, spv_vk_bmm_seq_nt_f32_bytes, VK_CAP_NONE},
    [PIPE_BMM_SEQ_NT_F16KV]      = {spv_vk_bmm_seq_nt_f16kv, spv_vk_bmm_seq_nt_f16kv_bytes, VK_CAP_F16_KV},
    [PIPE_BMM_SEQ_NN_F32]        = {spv_vk_bmm_seq_nn_f32, spv_vk_bmm_seq_nn_f32_bytes, VK_CAP_NONE},
    [PIPE_BMM_SEQ_NN_F16KV]      = {spv_vk_bmm_seq_nn_f16kv, spv_vk_bmm_seq_nn_f16kv_bytes, VK_CAP_F16_KV},
};

static bool has_pipe_caps(const velri_backend_device *dev, int id) {
    return id >= 0 && id < PIPE_COUNT &&
           (dev->caps_mask & k_pipes[id].req_caps) == k_pipes[id].req_caps;
}

VkPipeline velri_vk_get_pipe_locked(velri_backend_device *dev, int id) {
    if (!has_pipe_caps(dev, id)) {
        return VK_NULL_HANDLE;
    }
    if (dev->pipes[id] != VK_NULL_HANDLE) {
        return dev->pipes[id];
    }
    VkShaderModuleCreateInfo sm_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = k_pipes[id].bytes,
        .pCode = k_pipes[id].code,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->vkCreateShaderModule(dev->device, &sm_ci, nullptr, &sm) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo p_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = dev->pipe_layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res =
        dev->vkCreateComputePipelines(dev->device, dev->pipe_cache, 1U, &p_ci, nullptr, &pipe);
    dev->vkDestroyShaderModule(dev->device, sm, nullptr);
    if (res != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    dev->pipes[id] = pipe;
    dev->pipe_cache_dirty = true;
    return pipe;
}

void velri_vk_fill_ext_spirv_caps(const velri_backend_device *dev, velri_ext_spirv_caps *out) {
    memset(out, 0, sizeof(*out));
    if ((dev->caps_mask & VK_CAP_F16_I8) == VK_CAP_F16_I8) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_FP16_INT8;
    }
    if ((dev->caps_mask & VK_CAP_CM_F16) == VK_CAP_CM_F16) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_COOPMAT_F16;
    }
    out->max_wg_count[0] = dev->max_wg_count[0];
    out->max_wg_count[1] = dev->max_wg_count[1];
    out->max_wg_count[2] = dev->max_wg_count[2];
    out->max_push_const_bytes = (uint32_t)VK_MAX_PC_BYTES;
    out->max_scratch_bytes = (size_t)VK_SPLITK_MAX_BYTES;
}

static uint64_t hash_spirv_words(const uint32_t *words, size_t bytes) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t *p = (const uint8_t *)words;
    for (size_t i = 0U; i < bytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

VkPipeline velri_vk_get_ext_pipe_locked(velri_backend_device *dev,
                                        const velri_ext_spirv_shader *sh) {
    if (!dev || !sh || !sh->spirv_words || sh->spirv_bytes < 20U || (sh->spirv_bytes & 3U) != 0U ||
        !sh->entry_name || sh->entry_name[0] == '\0' ||
        strlen(sh->entry_name) >= VELRI_EXT_OP_NAME_MAX) {
        return VK_NULL_HANDLE;
    }
    velri_ext_spirv_caps caps;
    velri_vk_fill_ext_spirv_caps(dev, &caps);
    if ((caps.caps_mask & sh->req_caps) != sh->req_caps) {
        return VK_NULL_HANDLE;
    }
    uint64_t code_hash = hash_spirv_words(sh->spirv_words, sh->spirv_bytes);
    for (uint32_t i = 0U; i < dev->num_ext_pipes; ++i) {
        if (dev->ext_pipes[i].code_hash == code_hash &&
            dev->ext_pipes[i].bytes == sh->spirv_bytes &&
            strcmp(dev->ext_pipes[i].entry, sh->entry_name) == 0) {
            return dev->ext_pipes[i].pipe;
        }
    }
    if (dev->num_ext_pipes == dev->cap_ext_pipes) {
        uint32_t new_cap = dev->cap_ext_pipes ? dev->cap_ext_pipes * 2U : 16U;
        vk_ext_pipe_entry *nb =
            (vk_ext_pipe_entry *)realloc(dev->ext_pipes, (size_t)new_cap * sizeof(*nb));
        if (!nb) {
            return VK_NULL_HANDLE;
        }
        dev->ext_pipes = nb;
        dev->cap_ext_pipes = new_cap;
    }
    VkShaderModuleCreateInfo sm_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sh->spirv_bytes,
        .pCode = sh->spirv_words,
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    if (dev->vkCreateShaderModule(dev->device, &sm_ci, nullptr, &sm) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo p_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = sh->entry_name,
        },
        .layout = dev->pipe_layout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res =
        dev->vkCreateComputePipelines(dev->device, dev->pipe_cache, 1U, &p_ci, nullptr, &pipe);
    dev->vkDestroyShaderModule(dev->device, sm, nullptr);
    if (res != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    vk_ext_pipe_entry *ent = &dev->ext_pipes[dev->num_ext_pipes++];
    memset(ent, 0, sizeof(*ent));
    ent->code_hash = code_hash;
    ent->bytes = sh->spirv_bytes;
    snprintf(ent->entry, sizeof(ent->entry), "%s", sh->entry_name);
    ent->pipe = pipe;
    dev->pipe_cache_dirty = true;
    return pipe;
}

bool velri_vk_splitk_layout(uint32_t sk, uint32_t rows, uint32_t m, uint32_t *out_part_stride,
                            size_t *out_bytes) {
    if (sk == 0U || rows == 0U || m == 0U || m > UINT32_MAX - 3U) {
        return false;
    }
    uint32_t part_stride = (m + 3U) & ~3U;
    size_t tmp = 0U, elems = 0U, bytes = 0U;
    if (velri_mul_overflow_size((size_t)sk, (size_t)rows, &tmp) ||
        velri_mul_overflow_size(tmp, (size_t)part_stride, &elems) ||
        velri_mul_overflow_size(elems, sizeof(float), &bytes)) {
        return false;
    }
    if (out_part_stride) {
        *out_part_stride = part_stride;
    }
    if (out_bytes) {
        *out_bytes = bytes;
    }
    return true;
}

uint32_t velri_vk_choose_split_k(uint32_t rows, uint32_t m, uint32_t k, uint32_t tile_m,
                                 uint32_t tile_n, uint32_t target_wgs, uint32_t bk_elems) {
    uint64_t wgs =
        (uint64_t)velri_div_ceil_u32(m, tile_n) * (uint64_t)velri_div_ceil_u32(rows, tile_m);
    if (rows < 16U || wgs == 0ULL || wgs >= target_wgs) {
        return 1U;
    }
    uint32_t k_tiles = velri_div_ceil_u32(k, bk_elems);
    if (k_tiles < 16U) {
        return 1U;
    }
    uint32_t sk = (uint32_t)((uint64_t)target_wgs / wgs);
    if (sk > 8U) sk = 8U;
    if (sk > k_tiles / 4U) sk = k_tiles / 4U;
    if (sk < 2U) return 1U;
    size_t part_bytes = 0U;
    if (!velri_vk_splitk_layout(sk, rows, m, nullptr, &part_bytes) ||
        (uint64_t)part_bytes > VK_SPLITK_MAX_BYTES) {
        return 1U;
    }
    return sk;
}

bool velri_vk_select_w8a8_k128(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                               uint32_t k, bool allow_splitk, int *out_pipe, uint32_t *out_sk) {
    if (rows < 64U || (rows & 63U) != 0U || m < 64U || (m & 63U) != 0U ||
        k < 128U || (k & 127U) != 0U) {
        return false;
    }
    const bool has_128 = has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_128_K128);
    const bool has_64 = has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_64_K128);
    const uint64_t tiles128 =
        (rows >= 128U && (rows & 127U) == 0U && m >= 128U && (m & 127U) == 0U)
            ? ((uint64_t)(m >> 7U) * (uint64_t)(rows >> 7U))
            : 0ULL;
    if (tiles128 >= (uint64_t)VK_TARGET_WGS) {
        return false;
    }
    if (has_128 && tiles128 >= 32ULL) {
        *out_pipe = PIPE_GEMM_COOPMAT_W8A8_128_K128;
        *out_sk = 1U;
        return true;
    }
    if (!allow_splitk || k < 1024U) {
        return false;
    }
    const uint32_t k_tiles = k >> 7U;
    int pipe = -1;
    uint32_t sk = 1U;
    if (has_128 && tiles128 >= 16ULL && k_tiles >= 32U) {
        pipe = PIPE_GEMM_COOPMAT_W8A8_128_K128;
        sk = 4U;
    } else if (has_64) {
        const uint64_t tiles64 = (uint64_t)(m >> 6U) * (uint64_t)(rows >> 6U);
        if (tiles64 < (uint64_t)VK_TARGET_WGS && k_tiles >= 8U) {
            pipe = PIPE_GEMM_COOPMAT_W8A8_64_K128;
            sk = (uint32_t)((uint64_t)VK_TARGET_WGS / tiles64);
            if (sk > 4U) sk = 4U;
            if (sk > k_tiles / 4U) sk = k_tiles / 4U;
            if (sk >= 4U) sk = 4U;
            else if (sk >= 2U) sk = 2U;
            else sk = 1U;
        }
    }
    if (pipe < 0 || sk < 2U) {
        return false;
    }
    size_t part_bytes = 0U;
    if (!velri_vk_splitk_layout(sk, rows, m, nullptr, &part_bytes) ||
        (uint64_t)part_bytes > VK_SPLITK_MAX_BYTES) {
        return false;
    }
    *out_pipe = pipe;
    *out_sk = sk;
    return true;
}

bool velri_vk_splitkv_layout(uint32_t n_splits, uint32_t n_heads, uint32_t d_v,
                             uint32_t *out_part_stride, size_t *out_bytes) {
    if (n_splits == 0U || n_heads == 0U || d_v == 0U || d_v > UINT32_MAX - 5U) {
        return false;
    }
    uint32_t part_stride = ((d_v + 2U) + 3U) & ~3U;
    size_t tmp = 0U, elems = 0U, bytes = 0U;
    if (velri_mul_overflow_size((size_t)n_heads, (size_t)n_splits, &tmp) ||
        velri_mul_overflow_size(tmp, (size_t)part_stride, &elems) ||
        velri_mul_overflow_size(elems, sizeof(float), &bytes)) {
        return false;
    }
    if (out_part_stride) {
        *out_part_stride = part_stride;
    }
    if (out_bytes) {
        *out_bytes = bytes;
    }
    return true;
}

/* The 32x32 score kernel uses 16896 shared bytes, the same capacity gate as F32 GEMM. */
uint32_t velri_vk_prefill_splits(const velri_backend_device *dev, const velri_resolved_region *reg,
                                 uint32_t rows, uint32_t keys, size_t *out_bytes) {
    const uint32_t heads = reg->raw.attr.sdpa.n_heads;
    if (dev->subgroup_size != 32U || !(dev->caps_mask & VK_CAP_F32_GEMM) ||
        reg->raw.attr.sdpa.head_dim_k != 64U || velri_region_sdpa_dv(reg) != 64U ||
        rows < 32U || rows > 64U || reg->inputs[0].dims[0] > 64U || heads > dev->max_wg_count[1] ||
        heads > UINT32_MAX / rows ||
        velri_div_ceil_u32(rows * heads, 8U) > dev->max_wg_count[0]) {
        return 0U;
    }
    const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
    if (((q->byte_offset | k->byte_offset | v->byte_offset) & 15U) ||
        ((q->strides[0] | k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1]) & 3U)) {
        return 0U;
    }
    uint32_t window = reg->raw.attr.sdpa.sliding_window;
    if (window && window < keys) keys = window;
    if (keys < 256U) return 0U;
    uint32_t splits = velri_div_ceil_u32(keys, 128U);
    if (splits > 8U) splits = 8U;
    size_t bytes = 0U;
    if (splits > dev->max_wg_count[2] ||
        !velri_vk_splitkv_layout(splits, rows * heads, 64U, nullptr, &bytes) ||
        bytes > VK_SPLITK_MAX_BYTES) return 0U;
    *out_bytes = bytes;
    return splits;
}

uint32_t velri_vk_splitkv_min_len(const velri_backend_device *dev, const velri_resolved_region *reg) {
    uint32_t d_k = reg->raw.attr.sdpa.head_dim_k;
    uint32_t d_v = velri_region_sdpa_dv(reg);
    if (dev->subgroup_size != 32U || d_k != d_v || (d_k != 32U && d_k != 64U && d_k != 128U)) {
        return VK_SPLITKV_MIN_KV_LEN;
    }
    const velri_tensor_view *q = &reg->inputs[0], *y = &reg->outputs[0];
    const velri_tensor_view *k = &reg->outputs[1], *v = &reg->outputs[2];
    size_t offsets = q->byte_offset | reg->inputs[1].byte_offset | reg->inputs[2].byte_offset |
                     k->byte_offset | v->byte_offset;
    size_t strides = k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1];
    /* All slices read Q before their own writes, so Q and the output must be disjoint.
     * The encoder verifies physical buffer alignment once the bindings are available. */
    if ((q->storage_id != y->storage_id || q->byte_offset != y->byte_offset) &&
        (offsets & 15U) == 0U && (strides & 3U) == 0U) {
        return VK_SPLITKV_SLICED_MIN_KV_LEN;
    }
    return d_k == 32U ? VK_SPLITKV_MIN_KV_LEN : VK_SPLITKV_TILE_MIN_KV_LEN;
}

uint32_t velri_vk_splitkv_limit(const velri_backend_device *dev, const velri_resolved_region *reg) {
    if (dev->subgroup_size != 32U || reg->outputs[1].dtype != VELRI_DTYPE_F16 ||
        reg->raw.attr.sdpa.head_dim_k != 64U || velri_region_sdpa_dv(reg) != 64U) return 16U;
    const velri_tensor_view *k = &reg->outputs[1], *v = &reg->outputs[2];
    const size_t strides = k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1];
    uint32_t grouped = velri_vk_decode_group_size(reg->raw.attr.sdpa.n_heads /
                                                 reg->raw.attr.sdpa.n_kv_heads);
    return grouped > 1U && !(strides & 7U) && dev->max_wg_count[1] >= 64U ? 64U : 32U;
}

uint32_t velri_vk_choose_split_kv(uint32_t n_heads, uint32_t d_v, uint32_t kv_len,
                                  uint32_t min_len, uint32_t split_limit) {
    if (n_heads == 0U || d_v == 0U || kv_len < min_len) {
        return 1U;
    }
    /* Target ~2x SM count at >=1024 keys to hide DRAM latency on 4-warp Split-KV WGs. */
    uint32_t target_wgs = (kv_len >= 1024U) ? (VK_TARGET_WGS * 2U) : VK_TARGET_WGS;
    // More simultaneous F16-cache partitions hide the per-lane conversion cost on long histories.
    if (split_limit > 16U && kv_len >= 1024U) target_wgs *= 2U;
    else split_limit = 16U;
    /* Grouped workgroups share KV traffic across Q heads. Fill the grid again once
     * each of 64 sections can process two complete 32-key tiles. */
    if (split_limit == 64U) {
        if (kv_len >= 4096U) target_wgs *= 2U;
        else split_limit = 32U;
    }
    uint32_t sp = velri_div_ceil_u32(target_wgs, n_heads);
    if (sp < 2U) {
        return 1U;
    }
    uint32_t keys_per_split = ((min_len == VK_SPLITKV_SLICED_MIN_KV_LEN && d_v != 32U) ||
                               min_len == VK_SPLITKV_TILE_MIN_KV_LEN) ? 16U : 64U;
    uint32_t by_len = kv_len / keys_per_split;
    if (sp > by_len) {
        sp = by_len;
    }
    if (sp > split_limit) {
        sp = split_limit;
    }
    /* Powers of two correspond to pre-recorded graph buckets. */
    uint32_t p2 = VK_SPLITKV_MAX_SPLITS;
    while (p2 > sp && p2 > 1U) {
        p2 >>= 1U;
    }
    sp = p2;
    while (sp >= 2U) {
        size_t bytes = 0U;
        if (velri_vk_splitkv_layout(sp, n_heads, d_v, nullptr, &bytes) &&
            (uint64_t)bytes <= VK_SPLITK_MAX_BYTES) {
            return sp;
        }
        sp >>= 1U;
    }
    return 1U;
}

static void select_coopmat_plan(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                                uint32_t tile_m, uint32_t tile_n, int gemv_id, int cm64_id,
                                int cm_main_id, struct velri_prepared_op *out_plan) {
    if (rows <= 2U || !has_pipe_caps(dev, cm_main_id)) {
        out_plan->pipe_id = has_pipe_caps(dev, gemv_id) ? gemv_id : -1;
        return;
    }
    uint64_t tiles =
        (uint64_t)velri_div_ceil_u32(m, tile_n) * (uint64_t)velri_div_ceil_u32(rows, tile_m);
    out_plan->pipe_id = (rows < tile_m || tiles < (uint64_t)VK_TARGET_WGS) ? cm64_id : cm_main_id;
    if (has_pipe_caps(dev, gemv_id)) {
        out_plan->alt_pipe_id = gemv_id;
    }
}

velri_status velri_vk_resolve_op_pipes(const velri_backend_device *dev, const velri_resolved_op *op,
                                       struct velri_prepared_op *out_plan) {
    out_plan->pipe_id = -1;
    out_plan->alt_pipe_id = -1;
    out_plan->reduce_pipe_id = -1;
    out_plan->stage2_decode_pipe_id = -1;
    out_plan->stage2_prefill_pipe_id = -1;
    out_plan->flash_prefill = false;
    out_plan->short_w8a8 = false;
    out_plan->is_custom = false;
    out_plan->custom_builtin_mask = 0U;
    out_plan->stage2_splitkv_pipe_id = -1;
    out_plan->stage3_splitkv_reduce_pipe_id = -1;
    out_plan->split_k = 1U;
    out_plan->splitk_bytes = 0U;

    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        uint32_t rows = (uint32_t)op->inputs[0].dims[0];
        uint32_t m = (uint32_t)op->inputs[1].dims[0];
        uint32_t k = (uint32_t)op->inputs[0].dims[1];
        switch (velri_linear_classify(&op->raw.attr.linear.desc)) {
        case VELRI_LIN_F32:
            if (rows <= 2U || !has_pipe_caps(dev, PIPE_GEMM_F32)) {
                out_plan->pipe_id = PIPE_GEMV_F32;
            } else {
                out_plan->pipe_id = PIPE_GEMM_F32;
                out_plan->alt_pipe_id = PIPE_GEMV_F32;
                uint32_t sk = velri_vk_choose_split_k(rows, m, k, 64U, 128U, VK_TARGET_WGS, 16U);
                size_t sk_bytes = 0U;
                if (sk > 1U && velri_vk_splitk_layout(sk, rows, m, nullptr, &sk_bytes)) {
                    out_plan->split_k = sk;
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE;
                    out_plan->splitk_bytes = sk_bytes;
                }
            }
            break;
        case VELRI_LIN_F16_F32:
            select_coopmat_plan(dev, rows, m, 64U, 128U, PIPE_GEMV_F16, PIPE_GEMM_COOPMAT_F16_64,
                                PIPE_GEMM_COOPMAT_F16, out_plan);
            break;
        case VELRI_LIN_BF16_F32:
            select_coopmat_plan(dev, rows, m, 64U, 128U, PIPE_GEMV_BF16, PIPE_GEMM_COOPMAT_BF16_64,
                                PIPE_GEMM_COOPMAT_BF16, out_plan);
            break;
        case VELRI_LIN_W8A8_F32:
            select_coopmat_plan(dev, rows, m, 128U, 128U, PIPE_GEMV_W8A8, PIPE_GEMM_COOPMAT_W8A8_64,
                                PIPE_GEMM_COOPMAT_W8A8, out_plan);
            if (out_plan->pipe_id == PIPE_GEMM_COOPMAT_W8A8_64 &&
                rows >= 128U && k >= 128U && has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_128x64) &&
                (uint64_t)velri_div_ceil_u32(m, 64U) * (uint64_t)velri_div_ceil_u32(rows, 128U) >= 64ULL) {
                out_plan->pipe_id = PIPE_GEMM_COOPMAT_W8A8_128x64;
            }
            /* A 64x32 tile doubles the grid width and reads 128 contiguous bytes per K step. */
            out_plan->short_w8a8 = has_pipe_caps(dev, PIPE_GEMM_SHORT_W8A8) &&
                rows >= 64U && m % 32U == 0U && m / 32U <= dev->max_wg_count[0] &&
                k % 128U == 0U && ((op->inputs[0].strides[0] | op->inputs[1].strides[0]) & 15U) == 0U;
            if (rows >= 64U && (m & 63U) == 0U && (k & 127U) == 0U &&
                ((op->inputs[0].strides[0] | op->inputs[1].strides[0]) & 15U) == 0U) {
                const uint32_t cands[3] = {rows, 128U, 64U};
                const size_t n_cands = velri_op_is_dynamic_seq(op) ? 3U : 1U;
                size_t max_sk_bytes = 0U;
                for (size_t ci = 0U; ci < n_cands; ++ci) {
                    uint32_t cr = cands[ci];
                    if (cr > rows || (ci > 0U && cr == rows)) continue;
                    int kp = -1;
                    uint32_t sk = 1U;
                    size_t sk_bytes = 0U;
                    if (velri_vk_select_w8a8_k128(dev, cr, m, k, true, &kp, &sk) && sk > 1U &&
                        velri_vk_splitk_layout(sk, cr, m, nullptr, &sk_bytes) &&
                        sk_bytes > max_sk_bytes) {
                        max_sk_bytes = sk_bytes;
                    }
                }
                if (max_sk_bytes > 0U) {
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE_W8A8;
                    /* Reserve 2x partials (up to VK_SPLITK_MAX_BYTES) so parallel K/V Split-K waves overlap. */
                    size_t wave_bytes = (max_sk_bytes <= VK_SPLITK_MAX_BYTES / 2U)
                                            ? (max_sk_bytes * 2U)
                                            : max_sk_bytes;
                    out_plan->splitk_bytes = wave_bytes;
                }
            }
            break;
        case VELRI_LIN_F32X_BF16W:
        case VELRI_LIN_F64:
        case VELRI_LIN_UNSUPPORTED:
        default:
            break;
        }
        break;
    }
    case VELRI_OP_RMSNORM:
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) out_plan->pipe_id = PIPE_RMSNORM_F32;
        else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_RMSNORM_BF16;
        else if (op->inputs[0].dtype == VELRI_DTYPE_F16) out_plan->pipe_id = PIPE_RMSNORM_F16;
        break;
    case VELRI_OP_LAYERNORM:
        out_plan->pipe_id = PIPE_LAYERNORM_F32;
        break;
    case VELRI_OP_ROPE:
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) out_plan->pipe_id = PIPE_ROPE_F32;
        else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_ROPE_BF16;
        break;
    case VELRI_OP_ACTIVATION:
        if (op->raw.attr.activation.kind == VELRI_ACT_SILU) out_plan->pipe_id = PIPE_ACT_SILU_F32;
        else if (op->raw.attr.activation.kind == VELRI_ACT_GELU_TANH)
            out_plan->pipe_id = PIPE_ACT_GELU_F32;
        else if (op->raw.attr.activation.kind == VELRI_ACT_RELU2)
            out_plan->pipe_id = PIPE_ACT_RELU2_F32;
        else if (op->raw.attr.activation.kind == VELRI_ACT_IDENTITY)
            out_plan->pipe_id = PIPE_ACT_IDENTITY_F32;
        break;
    case VELRI_OP_SOFTMAX:
        out_plan->pipe_id = PIPE_SOFTMAX_F32;
        break;
    case VELRI_OP_MASK:
        out_plan->pipe_id = PIPE_MASK_F32;
        break;
    case VELRI_OP_VEC_AXPBY:
        out_plan->pipe_id = PIPE_VEC_AXPBY_F32;
        break;
    case VELRI_OP_VEC_MUL:
        out_plan->pipe_id = PIPE_VEC_MUL_F32;
        break;
    case VELRI_OP_FWHT: {
        size_t bs = op->raw.attr.fwht.block_size;
        size_t x_cols = op->inputs[0].dims[1];
        size_t y_cols = op->outputs[0].dims[1];
        if (op->inputs[0].dims[0] > (size_t)dev->max_wg_count[1]) {
            break;
        }
        if (bs == 0U || bs == 1U || x_cols != y_cols || op->raw.attr.fwht.inverse) {
            if (bs == 0U) {
                uint32_t p2 = (uint32_t)(y_cols & (~y_cols + 1U));
                size_t q = y_cols / (size_t)p2;
                if (p2 > 4096U) {
                    uint32_t b1 = 0U, b2 = 0U;
                    velri_vk_factor_large_p2(p2, &b1, &b2);
                    if (b1 > 4096U || b2 > 4096U ||
                        (size_t)b1 * q > (size_t)dev->max_wg_count[0] ||
                        (size_t)b2 * q > (size_t)dev->max_wg_count[0]) {
                        break;
                    }
                    out_plan->pipe_id = PIPE_ORTHO_DCT_FWHT_F32;
                    out_plan->alt_pipe_id = PIPE_ORTHO_HADAMARD_STRIDED_F32;
                } else if (q <= (size_t)dev->max_wg_count[0]) {
                    out_plan->pipe_id = PIPE_ORTHO_DCT_FWHT_F32;
                }
            } else {
                size_t gx = (bs == 1U) ? velri_div_ceil_u32((uint32_t)y_cols, 256U)
                                       : (uint32_t)(y_cols / bs);
                if (gx <= (size_t)dev->max_wg_count[0]) {
                    out_plan->pipe_id = PIPE_ORTHO_DCT_FWHT_F32;
                }
            }
        } else if (velri_div_ceil_u32((uint32_t)x_cols, 1024U) <= dev->max_wg_count[0]) {
            out_plan->pipe_id = PIPE_FWHT_F32;
        }
        break;
    }
    case VELRI_OP_QUANTIZE_ROW:
        out_plan->pipe_id = PIPE_QUANTIZE_ROW_F32_I8;
        break;
    case VELRI_OP_GATHER:
        out_plan->pipe_id = PIPE_EMBEDDING_F32;
        break;
    case VELRI_OP_SLICE_READ:
        out_plan->pipe_id = PIPE_COPY_LAST_ROW_F32;
        break;
    case VELRI_OP_SLICE_WRITE:
        out_plan->pipe_id = (op->outputs[0].dtype == VELRI_DTYPE_F16) ? PIPE_KV_APPEND_F16KV
                                                                      : PIPE_KV_APPEND_F32;
        break;
    case VELRI_OP_BATCHED_MATMUL:
        switch (op->raw.attr.batched_matmul.layout) {
        case VELRI_BMM_PACKED_2D:
            out_plan->pipe_id = op->raw.attr.batched_matmul.b_transposed
                                    ? PIPE_BATCHED_LINEAR_NN_F32
                                    : PIPE_BATCHED_LINEAR_NT_F32;
            break;
        case VELRI_BMM_SEQ_NT:
            out_plan->pipe_id = (op->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_BMM_SEQ_NT_F16KV
                                                                         : PIPE_BMM_SEQ_NT_F32;
            break;
        case VELRI_BMM_SEQ_NN:
            out_plan->pipe_id = (op->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_BMM_SEQ_NN_F16KV
                                                                         : PIPE_BMM_SEQ_NN_F32;
            break;
        default:
            break;
        }
        break;
    case VELRI_OP_CUSTOM: {
        const velri_ext_op_desc *ext = op->ext_op;
        if (!ext || !ext->spirv_encode || !ext->spirv_shaders || ext->num_spirv_shaders == 0U ||
            ext->num_spirv_shaders > VELRI_EXT_OP_MAX_SHADERS) {
            return VELRI_ERR_UNSUPPORTED;
        }
        velri_ext_spirv_caps caps;
        velri_vk_fill_ext_spirv_caps(dev, &caps);
        uint32_t eligible = 0U;
        for (uint32_t i = 0U; i < ext->num_spirv_shaders; ++i) {
            if ((caps.caps_mask & ext->spirv_shaders[i].req_caps) ==
                ext->spirv_shaders[i].req_caps) {
                eligible++;
            }
        }
        if (eligible == 0U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        size_t need_scratch = 0U;
        uint32_t builtin_mask = 0U;
        if (ext->spirv_query) {
            velri_status qst =
                ext->spirv_query(op, &caps, &need_scratch, &builtin_mask, ext->user_data);
            if (qst != VELRI_OK) {
                return qst;
            }
            if (need_scratch > caps.max_scratch_bytes ||
                (builtin_mask & ~(uint32_t)VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W) != 0U) {
                return VELRI_ERR_UNSUPPORTED;
            }
            if ((builtin_mask & VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W) != 0U &&
                !has_pipe_caps(dev, PIPE_GEMM_F32X_F16W)) {
                return VELRI_ERR_UNSUPPORTED;
            }
        }
        out_plan->is_custom = true;
        out_plan->custom_builtin_mask = builtin_mask;
        out_plan->splitk_bytes = need_scratch;
        return VELRI_OK;
    }
    default:
        break;
    }

    if (!has_pipe_caps(dev, out_plan->pipe_id)) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const int opt_pipes[2] = {out_plan->alt_pipe_id, out_plan->reduce_pipe_id};
    for (size_t i = 0U; i < sizeof(opt_pipes) / sizeof(opt_pipes[0]); ++i) {
        if (opt_pipes[i] >= 0 && !has_pipe_caps(dev, opt_pipes[i])) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    return VELRI_OK;
}

velri_status velri_vk_resolve_region_pipes(const velri_backend_device *dev,
                                           const velri_resolved_region *reg,
                                           struct velri_prepared_op *out_plan) {
    out_plan->pipe_id = -1;
    out_plan->alt_pipe_id = -1;
    out_plan->reduce_pipe_id = -1;
    out_plan->stage2_decode_pipe_id = -1;
    out_plan->stage2_prefill_pipe_id = -1;
    out_plan->flash_prefill = false;
    out_plan->short_w8a8 = false;
    out_plan->is_custom = false;
    out_plan->custom_builtin_mask = 0U;
    out_plan->stage2_splitkv_pipe_id = -1;
    out_plan->stage3_splitkv_reduce_pipe_id = -1;
    out_plan->split_k = 1U;
    out_plan->splitk_bytes = 0U;

    if (reg->kind != VELRI_REGION_SDPA) {
        return VELRI_ERR_UNSUPPORTED;
    }

    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    uint32_t dv = velri_region_sdpa_dv(reg);
    const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
    out_plan->pipe_id = f16 ? PIPE_KV_APPEND_F16KV : PIPE_KV_APPEND_F32;
    if (!velri_op_attn_is_wide(dk, dv)) {
        out_plan->stage2_decode_pipe_id = f16 ? PIPE_ATTENTION_DECODE_F16KV : PIPE_ATTENTION_DECODE_F32;
        out_plan->stage2_prefill_pipe_id = f16 ? PIPE_ATTENTION_PREFILL_F16KV : PIPE_ATTENTION_PREFILL_F32;
        const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
        const size_t strides = q->strides[0] | k->strides[0] | k->strides[1] |
                               v->strides[0] | v->strides[1];
        out_plan->flash_prefill = q->dims[0] >= 128U && dev->subgroup_size == 32U &&
                                  dk == dv && (dk == 32U || dk == 64U || dk == 128U) &&
                                  (strides & 3U) == 0U;
        out_plan->stage2_splitkv_pipe_id = f16 ? PIPE_ATTENTION_SPLITKV_F16KV : PIPE_ATTENTION_SPLITKV_F32;
        out_plan->stage3_splitkv_reduce_pipe_id = PIPE_ATTENTION_SPLITKV_REDUCE_F32;
        uint32_t max_ctx = (uint32_t)reg->outputs[1].dims[1];
        uint32_t sw = reg->raw.attr.sdpa.sliding_window;
        uint32_t eff_max_kv = (sw > 0U && sw < max_ctx) ? sw : max_ctx;
        uint32_t min_len = velri_vk_splitkv_min_len(dev, reg);
        uint32_t max_splits =
            velri_vk_choose_split_kv(reg->raw.attr.sdpa.n_heads, dv, eff_max_kv, min_len,
                                     velri_vk_splitkv_limit(dev, reg));
        size_t skv_bytes = 0U;
        if (max_splits > 1U &&
            velri_vk_splitkv_layout(max_splits, reg->raw.attr.sdpa.n_heads, dv, nullptr,
                                    &skv_bytes)) {
            out_plan->splitk_bytes = skv_bytes;
        }
    } else {
        out_plan->stage2_decode_pipe_id = f16 ? PIPE_ATTENTION_WIDE_F16KV : PIPE_ATTENTION_WIDE_F32;
        out_plan->stage2_prefill_pipe_id = f16 ? PIPE_ATTENTION_WIDE_F16KV : PIPE_ATTENTION_WIDE_F32;
    }

    const int req[5] = {
        out_plan->pipe_id,
        out_plan->stage2_decode_pipe_id,
        out_plan->stage2_prefill_pipe_id,
        out_plan->stage2_splitkv_pipe_id,
        out_plan->stage3_splitkv_reduce_pipe_id,
    };
    for (size_t i = 0U; i < sizeof(req) / sizeof(req[0]); ++i) {
        if (req[i] >= 0 && !has_pipe_caps(dev, req[i])) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    return VELRI_OK;
}

/* Prepare optional shaders from each candidate's shape. Cross-operation fusion checks the
 * neighboring operations and their physical bindings when encoding the batch. */
static void prepare_optional_pipes_locked(velri_backend_device *dev, const velri_resolved_op *op,
                                          velri_prepared_op *plan) {
    if (plan->short_w8a8) {
        plan->short_w8a8 = velri_vk_get_pipe_locked(dev, PIPE_GEMM_SHORT_W8A8) != VK_NULL_HANDLE;
    }
    if (plan->alt_pipe_id == PIPE_GEMV_W8A8 && op->inputs[0].dims[0] >= 64U &&
        (op->inputs[1].dims[0] & 63U) == 0U && (op->inputs[0].dims[1] & 127U) == 0U) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_GEMM_COOPMAT_W8A8_128_K128);
        (void)velri_vk_get_pipe_locked(dev, PIPE_GEMM_COOPMAT_W8A8_64_K128);
    }
    if (plan->pipe_id == PIPE_GEMM_F32) {
        const velri_tensor_view *x = &op->inputs[0], *w = &op->inputs[1];
        const size_t k = x->dims[1];
        const size_t min_rows = velri_op_is_dynamic_seq(op) ? 1U : x->dims[0];
        if (dev->allow_f16_matmul && x->dims[0] >= VK_MIXED_GEMM_MIN_ROWS) {
            const uint32_t rows = (uint32_t)x->dims[0], cols = (uint32_t)w->dims[0];
            if (velri_vk_get_pipe_locked(dev, PIPE_GEMM_F32_AS_F16) &&
                velri_vk_mixed_gemm_fits(dev, rows, cols) && plan->split_k > 1U) {
                /* All larger active row counts use the cooperative shader. Keep the original
                 * split factor for a dynamic tail, which may still select either F32 tile. */
                if (min_rows < VK_MIXED_GEMM_MIN_ROWS) {
                    (void)velri_vk_splitk_layout(plan->split_k, VK_MIXED_GEMM_MIN_ROWS - 1U,
                                                 cols, nullptr, &plan->splitk_bytes);
                } else {
                    plan->splitk_bytes = 0U;
                    plan->split_k = 1U;
                }
            }
        }
        if (((k | x->strides[0] | w->strides[0]) & 3U) == 0U) {
            if (min_rows <= 16U) {
                (void)velri_vk_get_pipe_locked(dev, PIPE_GEMV_ROWS_F32);
            }
            if (x->dims[0] >= 17U && min_rows <= 32U && k % 16U == 0U) {
                (void)velri_vk_get_pipe_locked(dev, PIPE_GEMM_SHORT_F32);
            }
        }
        if (x->dims[0] >= 128U && w->dims[0] >= 256U) {
            (void)velri_vk_get_pipe_locked(dev, PIPE_GEMM_F32_128x256);
        }
    }
    if (plan->pipe_id == PIPE_RMSNORM_F32) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_FUSED_ADD_RMSNORM_F32);
    } else if (plan->pipe_id == PIPE_ACT_SILU_F32) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_GATED_SILU_F32);
    } else if (plan->pipe_id == PIPE_ACT_GELU_F32) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_GATED_GELU_F32);
    }
    if (dev->subgroup_size != 32U) {
        return;
    }
    if (plan->pipe_id == PIPE_GEMV_W8A8 || plan->alt_pipe_id == PIPE_GEMV_W8A8) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_GATED_W8A8);
        (void)velri_vk_get_pipe_locked(dev, PIPE_RMS_GATED_W8A8);
        (void)velri_vk_get_pipe_locked(dev, PIPE_QKV_ROPE_W8A8);
        (void)velri_vk_get_pipe_locked(dev, PIPE_RMS_QKV_W8A8);
    }
    switch (plan->pipe_id) {
    case PIPE_QUANTIZE_ROW_F32_I8: {
        const velri_tensor_view *x = &op->inputs[0];
        if (!(x->dims[1] & 3U)) {
            (void)velri_vk_get_pipe_locked(dev, PIPE_GATED_SILU_QUANT);
            if (x->dims[1] <= 2048U) {
                (void)velri_vk_get_pipe_locked(dev, PIPE_RMS_QUANT);
                (void)velri_vk_get_pipe_locked(dev, PIPE_ADD_RMS_QUANT);
            }
            if (x->dims[1] <= 8192U && (x->dims[0] == 1U || velri_op_is_dynamic_seq(op)) &&
                !(x->dims[1] & 15U)) {
                (void)velri_vk_get_pipe_locked(dev, x->dims[1] <= 2048U ? PIPE_QUANT_GEMV_W8A8
                                                                        : PIPE_QUANT_GEMV_W8A8_8K);
            }
        }
        break;
    }
    case PIPE_ACT_SILU_F32:
        (void)velri_vk_get_pipe_locked(dev, PIPE_GATED_GEMV_F32);
        (void)velri_vk_get_pipe_locked(dev, PIPE_RMS_GATED_GEMV_F32);
        break;
    case PIPE_VEC_AXPBY_F32:
        if (op->raw.attr.axpby.alpha == 1.0f && op->raw.attr.axpby.beta == 1.0f) {
            (void)velri_vk_get_pipe_locked(dev, PIPE_GEMV_RESIDUAL_F32);
        }
        break;
    default:
        break;
    }
}

static void prepare_region_optional_pipes_locked(velri_backend_device *dev,
                                                 const velri_resolved_region *reg,
                                                 const velri_prepared_op *plan) {
    if (reg->kind != VELRI_REGION_SDPA) {
        return;
    }
    if (velri_vk_splitkv_limit(dev, reg) == 64U) {
        uint32_t keys = (uint32_t)reg->outputs[1].dims[1];
        uint32_t window = reg->raw.attr.sdpa.sliding_window;
        if (window && window < keys) keys = window;
        if (velri_vk_choose_split_kv(reg->raw.attr.sdpa.n_heads, 64U, keys,
                                     velri_vk_splitkv_min_len(dev, reg), 64U) == 64U) {
            (void)velri_vk_get_pipe_locked(dev, PIPE_ATTENTION_GROUPED_F16KV);
            (void)velri_vk_get_pipe_locked(dev, PIPE_ATTENTION_MERGE64_F32);
        }
    }
    const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
    if (plan->flash_prefill) {
        (void)velri_vk_get_pipe_locked(dev, f16 ? PIPE_FLASH_ATTENTION_F16KV
                                                : PIPE_FLASH_ATTENTION_F32);
    }
    uint32_t rows = (uint32_t)reg->inputs[0].dims[0];
    if (velri_vk_fa2_fits(dev, reg, rows)) {
        (void)velri_vk_get_pipe_locked(dev, velri_vk_fa2_pipe_id(dev, f16));
    }
    if (dev->allow_f16_attention_matmul && f16 && rows >= 512U && velri_vk_nv_prefill_shape(reg)) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_PREFILL_COOP_NV_F16KV);
    }
    if (plan->flash_prefill && rows >= 512U && reg->raw.attr.sdpa.head_dim_k == 64U && !f16) {
        (void)velri_vk_get_pipe_locked(dev, PIPE_PREFILL_TILE_F32);
    }
    if (dev->subgroup_size == 32U) {
        (void)velri_vk_get_pipe_locked(dev, f16 ? PIPE_QKV_ROPE_CACHE_F16KV
                                                : PIPE_QKV_ROPE_CACHE_F32);
        (void)velri_vk_get_pipe_locked(dev, f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32);
    }
}

/* ---- 4. Preparation Backend Contract ---- */

static velri_status compile_req_pipes_locked(velri_backend_device *dev, const int *pipes,
                                             size_t count) {
    velri_status st = velri_vk_activate_locked(dev);
    if (st != VELRI_OK) {
        return st;
    }
    for (size_t i = 0U; i < count; ++i) {
        if (pipes[i] >= 0 && !velri_vk_get_pipe_locked(dev, pipes[i])) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    return VELRI_OK;
}

static velri_status ensure_splitk_buf_locked(velri_backend_device *dev, size_t target_bytes,
                                             size_t fallback_bytes, bool required) {
    if (target_bytes == 0U || (dev->splitk_buf && dev->splitk_buf->size >= target_bytes)) {
        return VELRI_OK;
    }
    while (dev->splitk_busy) {
        velri_os_cond_wait(dev->slot_cv, dev->mtx);
    }
    if (dev->splitk_buf && dev->splitk_buf->size >= target_bytes) {
        return VELRI_OK;
    }
    vk_buf *nb = nullptr;
    velri_status st = velri_vk_alloc_buf_locked(dev, target_bytes, 256U, &nb);
    if (st != VELRI_OK && fallback_bytes > 0U && target_bytes > fallback_bytes &&
        (!dev->splitk_buf || dev->splitk_buf->size < fallback_bytes)) {
        st = velri_vk_alloc_buf_locked(dev, fallback_bytes, 256U, &nb);
    }
    if (!nb) {
        return required ? st : VELRI_OK;
    }
    velri_vk_free_buf_locked(dev, dev->splitk_buf);
    dev->splitk_buf = nb;
    dev->splitk_buf_gen++;
    velri_os_cond_broadcast(dev->slot_cv);
    return VELRI_OK;
}

static void reserve_prepared_enc_scratch_locked(velri_backend_device *dev) {
    if (dev->live_prepared_ops < UINT32_MAX) {
        dev->live_prepared_ops++;
    }
    uint32_t target = dev->live_prepared_ops;
    if (target > VK_ENC_SCRATCH_MAX_PREPARE_CAP) {
        target = VK_ENC_SCRATCH_MAX_PREPARE_CAP;
    }
    (void)velri_vk_ensure_enc_scratch_locked(dev, target);
}

velri_status velri_vk_query_operation(const velri_backend_device *dev,
                                      const velri_resolved_op *op) {
    if (!dev || !op) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_op_validate(op);
    if (st != VELRI_OK) {
        return st;
    }
    struct velri_prepared_op plan;
    return velri_vk_resolve_op_pipes(dev, op, &plan);
}

velri_status velri_vk_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                 velri_prepared_op **out_prepared) {
    if (!dev || !op || !out_prepared) {
        return VELRI_ERR_INVALID;
    }
    *out_prepared = nullptr;
    velri_status st = velri_op_validate(op);
    if (st != VELRI_OK) {
        return st;
    }
    struct velri_prepared_op plan;
    st = velri_vk_resolve_op_pipes(dev, op, &plan);
    if (st != VELRI_OK) {
        return st;
    }
    velri_prepared_op *res = (velri_prepared_op *)calloc(1U, sizeof(*res));
    if (!res) {
        return VELRI_ERR_NOMEM;
    }

    const int req_pipes[3] = {plan.pipe_id, plan.alt_pipe_id, plan.reduce_pipe_id};

    velri_os_mutex_lock(dev->mtx);
    if (plan.is_custom) {
        st = velri_vk_activate_locked(dev);
        if (st == VELRI_OK) {
            velri_ext_spirv_caps caps;
            velri_vk_fill_ext_spirv_caps(dev, &caps);
            uint32_t compiled = 0U;
            for (uint32_t i = 0U; i < op->ext_op->num_spirv_shaders; ++i) {
                const velri_ext_spirv_shader *sh = &op->ext_op->spirv_shaders[i];
                if ((caps.caps_mask & sh->req_caps) != sh->req_caps) {
                    continue;
                }
                if (!velri_vk_get_ext_pipe_locked(dev, sh)) {
                    st = VELRI_ERR_UNSUPPORTED;
                    break;
                }
                compiled++;
            }
            if (st == VELRI_OK && compiled == 0U) {
                st = VELRI_ERR_UNSUPPORTED;
            }
        }
        if (st == VELRI_OK &&
            (plan.custom_builtin_mask & VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W) != 0U &&
            !velri_vk_get_pipe_locked(dev, PIPE_GEMM_F32X_F16W)) {
            st = VELRI_ERR_UNSUPPORTED;
        }
        if (st == VELRI_OK) {
            st = ensure_splitk_buf_locked(dev, plan.splitk_bytes, 0U, true);
        }
    } else {
        st = compile_req_pipes_locked(dev, req_pipes, sizeof(req_pipes) / sizeof(req_pipes[0]));
        if (st == VELRI_OK) {
            prepare_optional_pipes_locked(dev, op, &plan);
            st = ensure_splitk_buf_locked(dev, plan.splitk_bytes, 0U, true);
        }
    }
    if (st == VELRI_OK) {
        reserve_prepared_enc_scratch_locked(dev);
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        free(res);
        return st;
    }
    *res = plan;
    *out_prepared = res;
    return VELRI_OK;
}

velri_status velri_vk_prepare_region(velri_backend_device *dev, const velri_resolved_region *reg,
                                     velri_prepared_op **out_prepared) {
    if (!dev || !reg || !out_prepared) {
        return VELRI_ERR_INVALID;
    }
    *out_prepared = nullptr;
    velri_status st = velri_region_validate(reg);
    if (st != VELRI_OK) {
        return st;
    }
    struct velri_prepared_op plan;
    st = velri_vk_resolve_region_pipes(dev, reg, &plan);
    if (st != VELRI_OK) {
        return st;
    }
    velri_prepared_op *res = (velri_prepared_op *)calloc(1U, sizeof(*res));
    if (!res) {
        return VELRI_ERR_NOMEM;
    }

    const int req_pipes[5] = {
        plan.pipe_id,
        plan.stage2_decode_pipe_id,
        plan.stage2_prefill_pipe_id,
        plan.stage2_splitkv_pipe_id,
        plan.stage3_splitkv_reduce_pipe_id,
    };

    velri_os_mutex_lock(dev->mtx);
    st = compile_req_pipes_locked(dev, req_pipes, sizeof(req_pipes) / sizeof(req_pipes[0]));
    if (st == VELRI_OK) {
        prepare_region_optional_pipes_locked(dev, reg, &plan);
        size_t preferred_bytes = plan.splitk_bytes;
        if (reg->kind == VELRI_REGION_SDPA) {
            size_t prefill_bytes = 0U;
            if (velri_vk_prefill_splits(dev, reg, (uint32_t)reg->inputs[0].dims[0],
                                        (uint32_t)reg->outputs[1].dims[1], &prefill_bytes) &&
                velri_vk_get_pipe_locked(dev, reg->outputs[1].dtype == VELRI_DTYPE_F16
                                                  ? PIPE_PREFILL_SPLIT_F16KV
                                                  : PIPE_PREFILL_SPLIT_F32) &&
                velri_vk_get_pipe_locked(dev, PIPE_PREFILL_MERGE_F32) &&
                prefill_bytes > preferred_bytes) {
                preferred_bytes = prefill_bytes;
            }
        }
        (void)ensure_splitk_buf_locked(dev, preferred_bytes, plan.splitk_bytes, false);
        reserve_prepared_enc_scratch_locked(dev);
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        free(res);
        return st;
    }
    *res = plan;
    *out_prepared = res;
    return VELRI_OK;
}

void velri_vk_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared) {
    if (!prepared) {
        return;
    }
    if (dev && dev->mtx) {
        velri_os_mutex_lock(dev->mtx);
        if (dev->live_prepared_ops > 0U) {
            dev->live_prepared_ops--;
        }
        velri_os_mutex_unlock(dev->mtx);
    }
    free(prepared);
}
