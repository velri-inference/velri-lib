#include "velri_vk_abi.h"
#include "velri_vk_shaders.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan SPIR-V Compute Pipeline Table, Off-Mutex Batched Compilation with
 * subgroupSizeControl, Split-K / Split-KV Planning (D in {32, 64, 128, 256}),
 * and Operation/Region Preparation.
 */

typedef struct {
    const uint32_t *code;
    size_t bytes;
    uint32_t req_caps;
    uint32_t req_sg;
    uint32_t smem_bytes;
    uint32_t wg_x;
    uint32_t wg_size;
} vk_pipe_spec;

static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32 <= 32768U, "gemm_f32 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32_128 <= 32768U, "gemm_f32_128 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_f16w_f32 <= 32768U, "gemm_f32x_f16w_f32 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_bf16w_f32 <= 32768U, "gemm_f32x_bf16w_f32 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_short_f32 <= 16384U, "gemm_short_f32 exceeds 16 KiB baseline smem");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_coopmat_w8a8_128_k128 <= 40960U, "w8a8_128_k128 exceeds 40 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_delta_rule_decode_f32 <= 16384U, "delta_rule_decode_f32 exceeds 16 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_delta_rule_prefill_f32 <= 32768U, "delta_rule_prefill_f32 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_delta_rule_prefill_cm_f32 <= 49152U, "delta_rule_prefill_cm_f32 exceeds 48 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_delta_rule_prefill_cm_f16 <= 32768U, "delta_rule_prefill_cm_f16 exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_f16w_comp <= 16384U, "f32x_f16w_comp exceeds 16 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_f16w_comp_128 <= 24576U, "f32x_f16w_comp_128 exceeds 24 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_f16w_comp_32x128 <= 16384U, "f32x_f16w_comp_32x128 exceeds 16 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_bf16w_comp <= 16384U, "f32x_bf16w_comp exceeds 16 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_gemm_f32x_bf16w_comp_128 <= 24576U, "f32x_bf16w_comp_128 exceeds 24 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_stream_mix_up_prefill_f16w_comp <= 32768U, "stream_mix_up_prefill_f16w_comp exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_stream_mix_up_prefill_bf16w_comp <= 32768U, "stream_mix_up_prefill_bf16w_comp exceeds 32 KiB smem cap");
static_assert(VK_SPV_SMEM_BYTES_vk_stream_mix_up_prefill_f32_comp <= 32768U, "stream_mix_up_prefill_f32_comp exceeds 32 KiB smem cap");

static const vk_pipe_spec k_pipes[PIPE_COUNT] = {
#define VK_PIPE_SPEC(NAME, SPV, CAPS, REQ_SG)                                                      \
    [PIPE_##NAME] = {spv_vk_##SPV, spv_vk_##SPV##_bytes, (CAPS), (REQ_SG),                         \
                     VK_SPV_SMEM_BYTES_vk_##SPV, VK_SPV_WG_X_vk_##SPV, VK_SPV_WG_SIZE_vk_##SPV},
    VK_PIPELINES(VK_PIPE_SPEC)
#undef VK_PIPE_SPEC
};

static bool has_pipe_caps(const velri_backend_device *dev, int id) {
    if (id < 0 || id >= PIPE_COUNT ||
        (dev->caps_mask & k_pipes[id].req_caps) != k_pipes[id].req_caps ||
        dev->max_shared_mem_bytes < k_pipes[id].smem_bytes) {
        return false;
    }
    if ((dev->max_wg_size_x != 0U && dev->max_wg_size_x < k_pipes[id].wg_x) ||
        (dev->max_wg_invocations != 0U && dev->max_wg_invocations < k_pipes[id].wg_size)) {
        return false;
    }
    const uint32_t eff_sg =
        (k_pipes[id].req_sg != 0U) ? k_pipes[id].req_sg : (dev->force_subgroup_32 ? 32U : 0U);
    if (eff_sg != 0U && !velri_vk_supports_sg_wg(dev, eff_sg, k_pipes[id].wg_size)) {
        return false;
    }
    return true;
}

/* The fused RMSNorm+quantize kernel reduces with Wave32 subgroup ops; one source of truth for the
 * NORM_QUANT mask bit and per-instance resolution. */
static bool vk_norm_quant_available(const velri_backend_device *dev) {
    return dev->subgroup_size == 32U && has_pipe_caps(dev, PIPE_RMS_QUANT);
}

/* Pre-meta fast W8A8 decode kernels require Wave32 and 512-thread workgroups. */
static inline bool vk_premeta_supported(const velri_backend_device *dev) {
    return dev->subgroup_size == 32U && dev->max_wg_invocations >= 512U &&
           dev->max_wg_size_x >= 512U;
}

static void compile_pipe_batch_locked(velri_backend_device *dev, const int *ids, size_t count) {
    int todo[32];
    VkShaderModule mods[32];
    VkComputePipelineCreateInfo cis[32];
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_cis[32];
    VkPipeline out_pipes[32];

    size_t pos = 0U;
    while (pos < count) {
        uint32_t batch = 0U;
        while (pos < count && batch < 32U) {
            int id = ids[pos++];
            if (!has_pipe_caps(dev, id) ||
                atomic_load_explicit(&dev->pipes[id], memory_order_relaxed) != VK_NULL_HANDLE) {
                continue;
            }
            bool dup = false;
            for (uint32_t j = 0U; j < batch; ++j) {
                if (todo[j] == id) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            VkShaderModuleCreateInfo sm_ci = {
                .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                .codeSize = k_pipes[id].bytes,
                .pCode = k_pipes[id].code,
            };
            VkShaderModule sm = VK_NULL_HANDLE;
            if (dev->vkCreateShaderModule(dev->device, &sm_ci, nullptr, &sm) != VK_SUCCESS) {
                continue;
            }
            todo[batch] = id;
            mods[batch] = sm;
            VkPipelineShaderStageCreateFlags sflags = 0U;
            const void *spnext = nullptr;
            uint32_t pin_sg = k_pipes[id].req_sg;
            if (pin_sg != 0U) {
                if (dev->has_subgroup_size_control) {
                    sg_cis[batch] = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){
                        .sType =
                            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                        .requiredSubgroupSize = pin_sg,
                    };
                    spnext = &sg_cis[batch];
                    if (dev->compute_full_subgroups) {
                        sflags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
                    }
                }
            } else if (dev->force_subgroup_32) {
                sg_cis[batch] = (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo){
                    .sType =
                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                    .requiredSubgroupSize = 32U,
                };
                spnext = &sg_cis[batch];
                if (dev->compute_full_subgroups) {
                    sflags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
                }
            }
            cis[batch] = (VkComputePipelineCreateInfo){
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .pNext = spnext,
                    .flags = sflags,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                    .module = sm,
                    .pName = "main",
                },
                .layout = dev->pipe_layout,
            };
            out_pipes[batch] = VK_NULL_HANDLE;
            batch++;
        }
        if (batch == 0U) {
            continue;
        }
        VkResult res = dev->vkCreateComputePipelines(dev->device, dev->pipe_cache, batch, cis,
                                                     nullptr, out_pipes);
        for (uint32_t j = 0U; j < batch; ++j) {
            dev->vkDestroyShaderModule(dev->device, mods[j], nullptr);
            if (out_pipes[j] != VK_NULL_HANDLE) {
                atomic_store_explicit(&dev->pipes[todo[j]], out_pipes[j], memory_order_release);
                dev->pipe_cache_dirty = true;
            } else {
                fprintf(stderr, "velri: vulkan pipeline id=%d failed to compile (res=%d)\n",
                        todo[j], (int)res);
            }
        }
    }
}

void velri_vk_precompile_pipes(velri_backend_device *dev, const int *ids, size_t count) {
    if (!dev || !dev->device || !ids || count == 0U) {
        return;
    }
    bool any_missing = false;
    for (size_t i = 0U; i < count; ++i) {
        if (has_pipe_caps(dev, ids[i]) && velri_vk_load_pipe(dev, ids[i]) == VK_NULL_HANDLE) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        return;
    }
    velri_os_mutex_lock(dev->pipe_mtx);
    compile_pipe_batch_locked(dev, ids, count);
    velri_os_mutex_unlock(dev->pipe_mtx);
}

VkPipeline velri_vk_get_pipe(velri_backend_device *dev, int id) {
    if (!dev || !dev->device || !has_pipe_caps(dev, id)) {
        return VK_NULL_HANDLE;
    }
    VkPipeline p = velri_vk_load_pipe(dev, id);
    if (p != VK_NULL_HANDLE) {
        return p;
    }
    velri_os_mutex_lock(dev->pipe_mtx);
    p = atomic_load_explicit(&dev->pipes[id], memory_order_relaxed);
    if (p == VK_NULL_HANDLE) {
        compile_pipe_batch_locked(dev, &id, 1U);
        p = atomic_load_explicit(&dev->pipes[id], memory_order_relaxed);
    }
    velri_os_mutex_unlock(dev->pipe_mtx);
    return p;
}

void velri_vk_fill_ext_spirv_caps(const velri_backend_device *dev, velri_ext_spirv_caps *out) {
    memset(out, 0, sizeof(*out));
    if ((dev->caps_mask & VK_CAP_F16_I8) == VK_CAP_F16_I8) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_FP16_INT8;
    }
    if ((dev->caps_mask & (VK_CAP_CM_F16 | VK_CAP_SHARED_32K)) ==
        (VK_CAP_CM_F16 | VK_CAP_SHARED_32K)) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_COOPMAT_F16;
    }
    if ((dev->subgroup_size == 32U || velri_vk_flash_supports_sg(dev, 32U)) &&
        (dev->max_wg_subgroups == 0U || (uint64_t)dev->max_wg_subgroups * 32ULL >= 256ULL)) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_SUBGROUP_32;
    }
    if ((dev->caps_mask & VK_CAP_INT_DOT) != 0U) {
        out->caps_mask |= VELRI_EXT_SPIRV_CAP_INT_DOT;
    }
    out->max_wg_count[0] = dev->max_wg_count[0];
    out->max_wg_count[1] = dev->max_wg_count[1];
    out->max_wg_count[2] = dev->max_wg_count[2];
    out->max_push_const_bytes = (uint32_t)VK_MAX_PC_BYTES;
    out->max_scratch_bytes = (size_t)VK_SPLITK_MAX_BYTES;
}

VkPipeline velri_vk_get_ext_pipe(velri_backend_device *dev, const velri_ext_spirv_shader *sh) {
    if (!dev || !dev->device || !sh || !sh->spirv_words || sh->spirv_bytes < 20U ||
        (sh->spirv_bytes & 3U) != 0U || !sh->entry_name || sh->entry_name[0] == '\0' ||
        strlen(sh->entry_name) >= VELRI_EXT_OP_NAME_MAX) {
        return VK_NULL_HANDLE;
    }
    velri_ext_spirv_caps caps;
    velri_vk_fill_ext_spirv_caps(dev, &caps);
    if ((caps.caps_mask & sh->req_caps) != sh->req_caps) {
        return VK_NULL_HANDLE;
    }
    const bool pin_sg32 =
        (sh->req_caps & (VELRI_EXT_SPIRV_CAP_COOPMAT_F16 | VELRI_EXT_SPIRV_CAP_SUBGROUP_32)) != 0U &&
        (dev->force_subgroup_32 ||
         (dev->has_subgroup_size_control && dev->native_subgroup_size != 32U));
    velri_os_mutex_lock(dev->pipe_mtx);
    for (uint32_t i = 0U; i < dev->num_ext_pipes; ++i) {
        const vk_ext_pipe_entry *ent = &dev->ext_pipes[i];
        if (ent->spirv_words == sh->spirv_words && ent->bytes == sh->spirv_bytes &&
            ent->pin_sg32 == pin_sg32 && strcmp(ent->entry, sh->entry_name) == 0) {
            VkPipeline cached = ent->pipe;
            velri_os_mutex_unlock(dev->pipe_mtx);
            return cached;
        }
    }
    uint64_t code_hash = velri_vk_spirv_hash64(sh->spirv_words, sh->spirv_bytes);
    for (uint32_t i = 0U; i < dev->num_ext_pipes; ++i) {
        if (dev->ext_pipes[i].code_hash == code_hash &&
            dev->ext_pipes[i].bytes == sh->spirv_bytes &&
            dev->ext_pipes[i].pin_sg32 == pin_sg32 &&
            strcmp(dev->ext_pipes[i].entry, sh->entry_name) == 0) {
            VkPipeline cached = dev->ext_pipes[i].pipe;
            velri_os_mutex_unlock(dev->pipe_mtx);
            return cached;
        }
    }
    if (dev->num_ext_pipes == dev->cap_ext_pipes) {
        uint32_t new_cap = dev->cap_ext_pipes ? dev->cap_ext_pipes * 2U : 16U;
        vk_ext_pipe_entry *nb =
            (vk_ext_pipe_entry *)realloc(dev->ext_pipes, (size_t)new_cap * sizeof(*nb));
        if (!nb) {
            velri_os_mutex_unlock(dev->pipe_mtx);
            return VK_NULL_HANDLE;
        }
        velri_vk_note_host_alloc();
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
        velri_os_mutex_unlock(dev->pipe_mtx);
        return VK_NULL_HANDLE;
    }
    VkPipelineShaderStageCreateFlags sflags = 0U;
    const void *spnext = nullptr;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32U,
    };
    if (pin_sg32) {
        spnext = &sg_ci;
        if (dev->compute_full_subgroups) {
            sflags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
    }
    VkComputePipelineCreateInfo p_ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = spnext,
            .flags = sflags,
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
        velri_os_mutex_unlock(dev->pipe_mtx);
        return VK_NULL_HANDLE;
    }
    vk_ext_pipe_entry *ent = &dev->ext_pipes[dev->num_ext_pipes++];
    memset(ent, 0, sizeof(*ent));
    ent->spirv_words = sh->spirv_words;
    ent->code_hash = code_hash;
    ent->bytes = sh->spirv_bytes;
    ent->pin_sg32 = pin_sg32;
    snprintf(ent->entry, sizeof(ent->entry), "%s", sh->entry_name);
    ent->pipe = pipe;
    dev->pipe_cache_dirty = true;
    velri_os_mutex_unlock(dev->pipe_mtx);
    return pipe;
}

/* ---- 2. Split-K & Split-KV Heuristics ---- */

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
    if (out_part_stride) *out_part_stride = part_stride;
    if (out_bytes) *out_bytes = bytes;
    return true;
}

uint32_t velri_vk_splitk_target_wgs(const velri_backend_device *dev, int pipe_id) {
    if (!dev || !dev->sm_count || pipe_id < 0 || pipe_id >= PIPE_COUNT) {
        return dev ? dev->target_wgs : 0U;
    }
    const uint32_t smem = k_pipes[pipe_id].smem_bytes;
    const uint32_t carveout =
        (dev->max_shared_mem_bytes > 0U && dev->max_shared_mem_bytes < 49152U)
            ? dev->max_shared_mem_bytes
            : 49152U;
    uint32_t wgs_per_sm = (smem > 0U) ? (carveout / smem) : 4U;
    if (wgs_per_sm < 1U) wgs_per_sm = 1U;
    if (wgs_per_sm > 4U) wgs_per_sm = 4U;
    const uint32_t target = dev->sm_count * wgs_per_sm;
    return (target < dev->target_wgs) ? target : dev->target_wgs;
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
    if (sk > 32U) sk = 32U;
    if (sk > k_tiles / 4U) sk = k_tiles / 4U;
    if (sk < 2U) return 1U;
    size_t part_bytes = 0U;
    if (!velri_vk_splitk_layout(sk, rows, m, nullptr, &part_bytes) ||
        (uint64_t)part_bytes > VK_SPLITK_MAX_BYTES) {
        return 1U;
    }
    return sk;
}

uint32_t velri_vk_choose_gemv_split_k(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                                      uint32_t k) {
    if (!dev || rows != 1U || m == 0U || m > 512U || k < 2048U || dev->max_wg_count[2] < 2U) {
        return 1U;
    }
    /* Skip Split-K + SPLITK_REDUCE overhead on tiny matrices (<= 128 KiB, e.g. 1x2048 = 4 KiB)
     * and wide-enough matrices (m >= 256 && k <= 2048) where a single GEMV dispatch already
     * outperforms paying an extra barrier + reduce launch. */
    if ((uint64_t)m * (uint64_t)k * 2ULL <= 131072ULL || (m >= 256U && k <= 2048U)) {
        return 1U;
    }
    const uint32_t warps_per_wg =
        (dev->subgroup_size > 0U && dev->subgroup_size <= VK_GEMV_WG_SIZE)
            ? (VK_GEMV_WG_SIZE / dev->subgroup_size)
            : 1U;
    const uint32_t base_wgs = velri_div_ceil_u32(m, 2U * warps_per_wg);
    const uint32_t target =
        dev->sm_count ? (dev->sm_count * 4U) : (dev->target_wgs ? dev->target_wgs : 128U);
    if (base_wgs == 0U || base_wgs >= target) {
        return 1U;
    }
    uint32_t sk = velri_div_ceil_u32(target, base_wgs);
    /* Keep >= 256 BF16 elements (1 full Wave32 x 8-elem vector pass) per split. */
    const uint32_t max_by_k = k / 256U;
    if (sk > max_by_k) sk = max_by_k;
    if (sk > 32U) sk = 32U;
    if (sk > dev->max_wg_count[2]) sk = dev->max_wg_count[2];
    uint32_t p2 = 1U;
    while ((p2 << 1U) <= sk) p2 <<= 1U;
    sk = p2;
    if (sk < 2U) {
        return 1U;
    }
    size_t part_bytes = 0U;
    if (!velri_vk_splitk_layout(sk, rows, m, nullptr, &part_bytes) ||
        (uint64_t)part_bytes > VK_SPLITK_MAX_BYTES) {
        return 1U;
    }
    return sk;
}

bool velri_vk_select_w8a8_k128(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                               uint32_t k, bool allow_splitk, int *out_pipe, uint32_t *out_sk) {
    if (rows < 64U || (rows < 128U && (rows & 63U) != 0U) || m < 64U || (m & 63U) != 0U ||
        k < 128U || (k & 127U) != 0U) {
        return false;
    }
    const bool has_128 = has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_128_K128);
    const bool has_64 = has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_64_K128);
    const uint64_t target = (uint64_t)dev->target_wgs;
    const uint64_t sm = dev->sm_count ? (uint64_t)dev->sm_count : (target / 4ULL);
    /* PIPE_GEMM_COOPMAT_W8A8 (128x128x64, 256t, 20 KiB SMEM) runs 4 WGs/SM and beats 128_K128
     * once a full wave is populated (>= 40% of target_wgs). */
    const uint64_t k128_ceil = (target * 2ULL) / 5ULL;
    const uint64_t tiles128 =
        (rows >= 128U && m >= 128U)
            ? ((uint64_t)velri_div_ceil_u32(m, 128U) * (uint64_t)velri_div_ceil_u32(rows, 128U))
            : 0ULL;
    if (tiles128 >= (k128_ceil > 64ULL ? k128_ceil : 64ULL)) {
        return false;
    }
    const uint64_t tiles64 =
        (uint64_t)velri_div_ceil_u32(m, 64U) * (uint64_t)velri_div_ceil_u32(rows, 64U);

    if (has_128 && tiles128 >= sm) {
        *out_pipe = PIPE_GEMM_COOPMAT_W8A8_128_K128;
        *out_sk = 1U;
        return true;
    }
    if (has_64 && tiles64 >= sm) {
        *out_pipe = PIPE_GEMM_COOPMAT_W8A8_64_K128;
        *out_sk = 1U;
        return true;
    }
    if (!allow_splitk || k < 1024U) {
        if (has_128 && tiles128 >= 32ULL) {
            *out_pipe = PIPE_GEMM_COOPMAT_W8A8_128_K128;
            *out_sk = 1U;
            return true;
        }
        return false;
    }
    const uint32_t k_tiles = k >> 7U;
    int pipe = -1;
    uint32_t sk = 1U;
    if (has_128 && tiles128 >= 16ULL && k_tiles >= 16U) {
        pipe = PIPE_GEMM_COOPMAT_W8A8_128_K128;
        sk = (k_tiles >= 32U && tiles128 * 4ULL <= target) ? 4U : 2U;
    } else if (has_64) {
        if (tiles64 < target && k_tiles >= 8U) {
            pipe = PIPE_GEMM_COOPMAT_W8A8_64_K128;
            sk = (uint32_t)(target / tiles64);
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
    if (n_splits == 0U || n_heads == 0U || d_v == 0U || d_v > UINT32_MAX - 7U) {
        return false;
    }
    uint32_t part_stride = ((d_v + 4U) + 3U) & ~3U;
    size_t tmp = 0U, elems = 0U, bytes = 0U;
    if (velri_mul_overflow_size((size_t)n_heads, (size_t)n_splits, &tmp) ||
        velri_mul_overflow_size(tmp, (size_t)part_stride, &elems) ||
        velri_mul_overflow_size(elems, sizeof(float), &bytes)) {
        return false;
    }
    if (out_part_stride) *out_part_stride = part_stride;
    if (out_bytes) *out_bytes = bytes;
    return true;
}

vk_splitkv_cfg velri_vk_splitkv_config(const velri_backend_device *dev,
                                       const velri_resolved_region *reg) {
    uint32_t d_k = reg->raw.attr.sdpa.head_dim_k;
    uint32_t d_v = velri_region_sdpa_dv(reg);
    if (dev->subgroup_size != 32U || d_k != d_v ||
        (d_k != 32U && d_k != 64U && d_k != 128U && d_k != 256U)) {
        return (vk_splitkv_cfg){VK_SPLITKV_MIN_KV_LEN, VK_SPLITKV_MODE_STD};
    }
    const velri_tensor_view *q = &reg->inputs[0], *y = &reg->outputs[0];
    const velri_tensor_view *k = &reg->outputs[1], *v = &reg->outputs[2];
    size_t offsets = q->byte_offset | reg->inputs[1].byte_offset | reg->inputs[2].byte_offset |
                     k->byte_offset | v->byte_offset;
    size_t strides = k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1];
    if ((q->storage_id != y->storage_id || q->byte_offset != y->byte_offset) &&
        (offsets & 15U) == 0U && (strides & 3U) == 0U) {
        const uint32_t gqa = reg->raw.attr.sdpa.n_heads / reg->raw.attr.sdpa.n_kv_heads;
        const bool f16 = (k->dtype == VELRI_DTYPE_F16);
        const uint32_t min_len =
            (gqa >= 2U && (d_k == 64U || (d_k == 128U && f16))) ? VK_SPLITKV_SLICED_GQA_MIN_KV_LEN
                                                                : VK_SPLITKV_SLICED_MIN_KV_LEN;
        return (vk_splitkv_cfg){min_len, VK_SPLITKV_MODE_SLICED};
    }
    return (d_k == 32U) ? (vk_splitkv_cfg){VK_SPLITKV_MIN_KV_LEN, VK_SPLITKV_MODE_STD}
                        : (vk_splitkv_cfg){VK_SPLITKV_TILE_MIN_KV_LEN, VK_SPLITKV_MODE_TILE};
}

uint32_t velri_vk_splitkv_limit(const velri_backend_device *dev, const velri_resolved_region *reg) {
    uint32_t d_k = reg->raw.attr.sdpa.head_dim_k;
    uint32_t d_v = velri_region_sdpa_dv(reg);
    if (dev->subgroup_size != 32U || reg->outputs[1].dtype != VELRI_DTYPE_F16 ||
        d_k != d_v || (d_k != 64U && d_k != 128U && d_k != 256U)) {
        return 16U;
    }
    const velri_tensor_view *k = &reg->outputs[1], *v = &reg->outputs[2];
    const size_t strides = k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1];
    uint32_t grouped = velri_vk_decode_group_size(
        reg->raw.attr.sdpa.n_heads / reg->raw.attr.sdpa.n_kv_heads, d_k);
    return (grouped > 1U && !(strides & 7U) && dev->max_wg_count[1] >= 64U) ? 64U : 32U;
}

static void splitkv_cap_for_budget(uint32_t n_heads, uint32_t d_v, uint32_t split_limit,
                                   size_t budget_bytes, uint32_t *out_cap, uint32_t *out_stride,
                                   size_t *out_bytes) {
    size_t cap_bytes = (budget_bytes < (size_t)VK_SPLITK_MAX_BYTES) ? budget_bytes
                                                                    : (size_t)VK_SPLITK_MAX_BYTES;
    uint32_t p2 = VK_SPLITKV_MAX_SPLITS;
    while (p2 > split_limit && p2 > 1U) {
        p2 >>= 1U;
    }
    while (p2 >= 2U) {
        uint32_t stride = 0U;
        size_t bytes = 0U;
        if (velri_vk_splitkv_layout(p2, n_heads, d_v, &stride, &bytes) && bytes <= cap_bytes) {
            *out_cap = p2;
            *out_stride = stride;
            *out_bytes = bytes;
            return;
        }
        p2 >>= 1U;
    }
    *out_cap = 1U;
    *out_stride = ((d_v + 4U) + 3U) & ~3U;
    *out_bytes = 0U;
}

void velri_vk_init_splitkv_policy(const velri_backend_device *dev, const velri_resolved_region *reg,
                                  uint64_t bda_or, size_t budget_bytes, bool check_grouped_pipe,
                                  vk_splitkv_policy *out) {
    const uint32_t nh = reg->raw.attr.sdpa.n_heads;
    const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    const uint32_t d_k = reg->raw.attr.sdpa.head_dim_k;
    const uint32_t d_v = velri_region_sdpa_dv(reg);
    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
    const vk_splitkv_cfg cfg = velri_vk_splitkv_config(dev, reg);
    uint32_t split_lim = velri_vk_splitkv_limit(dev, reg);
    uint32_t group_heads = 1U;
    if (split_lim == 64U && f16 && (bda_or & 15ULL) == 0ULL &&
        (!check_grouped_pipe ||
         velri_vk_load_pipe(dev, PIPE_ATTENTION_GROUPED_F16KV) != VK_NULL_HANDLE)) {
        group_heads = velri_vk_decode_group_size(nh / nkvh, d_k);
    }
    if (split_lim == 64U && group_heads == 1U) {
        split_lim = 32U;
    }
    const uint32_t keys_per_split =
        ((cfg.mode == VK_SPLITKV_MODE_SLICED && d_v != 32U) || cfg.mode == VK_SPLITKV_MODE_TILE)
            ? 16U
            : 64U;
    uint32_t max_cap = 1U, part_stride = 0U;
    size_t max_bytes = 0U;
    splitkv_cap_for_budget(nh, d_v, split_lim, budget_bytes, &max_cap, &part_stride, &max_bytes);
    *out = (vk_splitkv_policy){
        .n_heads = nh,
        .n_kv_heads = nkvh,
        .d_v = d_v,
        .min_len = cfg.min_len,
        .mode = cfg.mode,
        .split_limit = split_lim,
        .group_heads = group_heads,
        .target_wgs = dev->target_wgs,
        .keys_per_split = keys_per_split,
        .max_splits_cap = max_cap,
        .part_stride = part_stride,
        .max_bytes = max_bytes,
    };
}

/* Canonical Split-KV split-count selector — must stay identical to `vk_sdpa_indirect_setup`.
 * `target_wgs` already scales 2x/4x/8x for higher `split_limit` (grouped F16KV), so divide by
 * `n_heads` rather than `n_groups` to avoid 4x oversplitting on wide GQA-4 models. */
uint32_t velri_vk_choose_split_kv(const vk_splitkv_policy *p, uint32_t eff_kv) {
    if (!p || p->n_heads == 0U || p->d_v == 0U || p->max_splits_cap < 2U || eff_kv < p->min_len) {
        return 1U;
    }
    uint32_t target_wgs = (eff_kv >= 1024U) ? (p->target_wgs * 2U) : p->target_wgs;
    uint32_t lim = p->split_limit;
    if (lim > 16U && (eff_kv >= 2048U || (p->group_heads >= 2U && eff_kv >= 1024U) ||
                      (p->group_heads >= 4U && eff_kv >= 512U))) {
        target_wgs *= 2U;
    }
    if (lim > 16U && eff_kv < 1024U) {
        lim = (p->group_heads >= 4U && eff_kv >= 512U) ? 32U : 16U;
    }
    if (lim == 64U) {
        if (eff_kv >= 4096U) target_wgs *= 2U;
        else lim = 32U;
    }
    uint32_t cand = velri_div_ceil_u32(target_wgs, p->n_heads);
    uint32_t kps = p->keys_per_split > 0U ? p->keys_per_split : 1U;
    uint32_t by_len = eff_kv / kps;
    if (cand > by_len) cand = by_len;
    if (cand > lim) cand = lim;
    if (cand > p->max_splits_cap) cand = p->max_splits_cap;
    if (cand < 2U) {
        return 1U;
    }
    uint32_t p2 = VK_SPLITKV_MAX_SPLITS;
    while (p2 > cand && p2 > 1U) {
        p2 >>= 1U;
    }
    return p2;
}

/* Bound work by the visible window and the selection budget. Keep at least
 * one tile of keys per partition, even if more workgroups would fit. */
uint32_t velri_vk_sparse_splits(const velri_backend_device *dev, const velri_resolved_region *reg,
                                 uint32_t visible, size_t budget, uint32_t *stride, size_t *bytes) {
    const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    const uint32_t dv = velri_region_sdpa_dv(reg);
    const uint32_t nh = reg->raw.attr.sdpa.n_heads;
    const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    if (reg->num_inputs <= 5U || !reg->input_present[5]) return 1U;
    const size_t blocks = reg->inputs[5].dims[1];
    if (!blocks) return 1U;
    const uint64_t limit = (uint64_t)blocks * reg->raw.attr.sdpa.sparse_block_size;
    if (visible > limit) visible = (uint32_t)limit;
    const uint32_t window = reg->raw.attr.sdpa.sliding_window;
    if (window && visible > window) visible = window;
    const uint32_t g_size = velri_vk_sparse_gqa_group(dev, nh, nkvh, dk, dv);
    const uint32_t n_q_groups = nh / g_size;
    vk_splitkv_policy pol = {
        .n_heads = n_q_groups, .d_v = dv, .target_wgs = dev->target_wgs,
        .min_len = (n_q_groups <= 4U) ? 64U : VK_SPLITKV_MIN_KV_LEN,
        .keys_per_split = (g_size > 1U) ? 16U : VELRI_VK_SPARSE_WG_SIZE,
        .split_limit = VK_SPLITKV_MAX_SPLITS,
        .group_heads = g_size,
    };
    splitkv_cap_for_budget(nh, dv, pol.split_limit, budget, &pol.max_splits_cap,
                           &pol.part_stride, &pol.max_bytes);
    const uint32_t splits = velri_vk_choose_split_kv(&pol, visible);
    if (splits > 1U && velri_vk_splitkv_layout(splits, nh, dv, stride, bytes)) return splits;
    return 1U;
}

/* ---- 3. Op & Region Pipe Resolution ---- */

typedef struct {
    uint32_t tile_m;
    uint32_t tile_n;
    int gemv_id;
    int cm64_id;
    int cm_main_id;
    int cm_128x64_id;
    int strict_f32_id;
    bool require_allow_f16;
} vk_coopmat_mode_spec;

static bool vk_coopmat_spec_for_mode(velri_linear_mode mode, vk_coopmat_mode_spec *out) {
    switch (mode) {
    case VELRI_LIN_F16_F32:
        *out = (vk_coopmat_mode_spec){64U, 128U, PIPE_GEMV_F16, PIPE_GEMM_COOPMAT_F16_64,
                                      PIPE_GEMM_COOPMAT_F16, -1, -1, false};
        return true;
    case VELRI_LIN_BF16_F32:
        *out = (vk_coopmat_mode_spec){64U, 128U, PIPE_GEMV_BF16, PIPE_GEMM_COOPMAT_BF16_64,
                                      PIPE_GEMM_COOPMAT_BF16, -1, -1, false};
        return true;
    case VELRI_LIN_W8A8_F32:
        *out = (vk_coopmat_mode_spec){128U, 128U, PIPE_GEMV_W8A8, PIPE_GEMM_COOPMAT_W8A8_64,
                                      PIPE_GEMM_COOPMAT_W8A8, PIPE_GEMM_COOPMAT_W8A8_128x64, -1, false};
        return true;
    case VELRI_LIN_F32X_F16W:
        *out = (vk_coopmat_mode_spec){64U, 128U, PIPE_GEMV_F32X_F16W, PIPE_GEMM_F32X_F16W,
                                      PIPE_GEMM_F32X_F16W_128, -1, PIPE_GEMM_F32X_F16W_F32, true};
        return true;
    case VELRI_LIN_F32X_BF16W:
        *out = (vk_coopmat_mode_spec){64U, 128U, PIPE_GEMV_F32X_BF16W, PIPE_GEMM_F32X_BF16W,
                                      PIPE_GEMM_F32X_BF16W_128, -1, PIPE_GEMM_F32X_BF16W_F32, true};
        return true;
    default:
        return false;
    }
}

/* Canonical CoopMat tile selector shared by both prepare (precompile) and encode (active rows). */
int velri_vk_select_coopmat_pipe(const velri_backend_device *dev, velri_linear_mode mode,
                                 uint32_t rows, uint32_t m, uint32_t k, int *out_gemv_id,
                                 int *out_cm64_id, int *out_cm_main_id, int *out_cm_128x64_id) {
    if (out_gemv_id) *out_gemv_id = -1;
    if (out_cm64_id) *out_cm64_id = -1;
    if (out_cm_main_id) *out_cm_main_id = -1;
    if (out_cm_128x64_id) *out_cm_128x64_id = -1;

    vk_coopmat_mode_spec sp;
    if (!dev || !vk_coopmat_spec_for_mode(mode, &sp)) {
        return -1;
    }
    const bool gemv_ok = has_pipe_caps(dev, sp.gemv_id);
    if (out_gemv_id && gemv_ok) *out_gemv_id = sp.gemv_id;

    if (mode == VELRI_LIN_F32X_F16W && !dev->allow_f16_matmul) {
        if (has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP_128)) {
            sp.cm64_id = PIPE_GEMM_F32X_F16W_COMP;
            sp.cm_main_id = PIPE_GEMM_F32X_F16W_COMP_128;
            sp.require_allow_f16 = false;
        } else if (has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP)) {
            sp.cm64_id = PIPE_GEMM_F32X_F16W_COMP;
            sp.cm_main_id = PIPE_GEMM_F32X_F16W_COMP;
            sp.tile_n = 64U;
            sp.require_allow_f16 = false;
        }
    } else if (mode == VELRI_LIN_F32X_BF16W && !dev->allow_f16_matmul) {
        if (has_pipe_caps(dev, PIPE_GEMM_F32X_BF16W_COMP_128)) {
            sp.cm64_id = PIPE_GEMM_F32X_BF16W_COMP;
            sp.cm_main_id = PIPE_GEMM_F32X_BF16W_COMP_128;
            sp.require_allow_f16 = false;
        } else if (has_pipe_caps(dev, PIPE_GEMM_F32X_BF16W_COMP)) {
            sp.cm64_id = PIPE_GEMM_F32X_BF16W_COMP;
            sp.cm_main_id = PIPE_GEMM_F32X_BF16W_COMP;
            sp.tile_n = 64U;
            sp.require_allow_f16 = false;
        }
    }

    if ((sp.require_allow_f16 && !dev->allow_f16_matmul) || !has_pipe_caps(dev, sp.cm_main_id)) {
        if (sp.strict_f32_id >= 0 && has_pipe_caps(dev, sp.strict_f32_id)) {
            if (out_cm_main_id) *out_cm_main_id = sp.strict_f32_id;
            if (rows > 2U) return sp.strict_f32_id;
        }
        return gemv_ok ? sp.gemv_id : -1;
    }
    if (out_cm64_id && has_pipe_caps(dev, sp.cm64_id)) *out_cm64_id = sp.cm64_id;
    if (out_cm_main_id) *out_cm_main_id = sp.cm_main_id;
    if (out_cm_128x64_id && sp.cm_128x64_id >= 0 && has_pipe_caps(dev, sp.cm_128x64_id)) {
        *out_cm_128x64_id = sp.cm_128x64_id;
    }
    if (rows <= 2U) {
        return gemv_ok ? sp.gemv_id : -1;
    }

    uint64_t tiles = (uint64_t)velri_div_ceil_u32(m, sp.tile_n) *
                     (uint64_t)velri_div_ceil_u32(rows, sp.tile_m);
    uint64_t min_tiles = (sp.tile_m == 128U && sp.tile_n == 128U)
                             ? (((uint64_t)dev->target_wgs * 2ULL) / 5ULL)
                             : ((k >= 1024U) ? 32ULL : (uint64_t)dev->target_wgs);
    if (sp.tile_m == 128U && sp.tile_n == 128U && min_tiles < 64ULL) min_tiles = 64ULL;

    int chosen = (rows < sp.tile_m || tiles < min_tiles) ? sp.cm64_id : sp.cm_main_id;
    if (chosen == sp.cm64_id && sp.cm_128x64_id >= 0 && rows >= 128U && k >= 128U &&
        has_pipe_caps(dev, sp.cm_128x64_id) &&
        (uint64_t)velri_div_ceil_u32(m, 64U) * (uint64_t)velri_div_ceil_u32(rows, 128U) >= 64ULL) {
        chosen = sp.cm_128x64_id;
    } else if (chosen == sp.cm64_id && mode == VELRI_LIN_F32X_F16W && !dev->allow_f16_matmul &&
               rows >= 32U && m > 64U && (rows < 64U || m <= 256U) &&
               has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP_32x128)) {
        chosen = PIPE_GEMM_F32X_F16W_COMP_32x128;
    }
    return chosen;
}

static uint32_t choose_down_split_k(const velri_backend_device *dev, int pid, uint32_t rows,
                                    uint32_t m, uint32_t k) {
    const uint32_t sk_target = dev->sm_count ? (dev->sm_count * 2U) : dev->target_wgs;
    if (pid == PIPE_GEMM_F32_128 || pid == PIPE_GEMM_F32X_F16W_F32 ||
        pid == PIPE_GEMM_F32X_BF16W_F32) {
        return velri_vk_choose_split_k(rows, m, k, 128U, 128U, sk_target, 16U);
    }
    if (pid == PIPE_GEMM_F32) {
        return velri_vk_choose_split_k(rows, m, k, 64U, 128U, dev->target_wgs, 16U);
    }
    const bool is_64 = (pid == PIPE_GEMM_F32X_F16W || pid == PIPE_GEMM_F32X_F16W_COMP ||
                        pid == PIPE_GEMM_F32X_BF16W || pid == PIPE_GEMM_F32X_BF16W_COMP);
    const uint32_t tm = (pid == PIPE_GEMM_F32X_F16W_COMP_32x128) ? 32U : 64U;
    return velri_vk_choose_split_k(rows, m, k, tm, is_64 ? 64U : 128U,
                                   velri_vk_splitk_target_wgs(dev, pid), 32U);
}

int velri_vk_select_stream_mix_down_pipe(const velri_backend_device *dev, velri_linear_mode mode,
                                         uint32_t rows, uint32_t r_dim, uint32_t gd,
                                         uint32_t *out_sk) {
    if (out_sk) *out_sk = 1U;
    if (!dev || rows == 0U || r_dim == 0U || gd == 0U) return -1;
    int pid = -1;
    if (mode == VELRI_LIN_F32) {
        if (rows >= 96U && r_dim >= 128U && has_pipe_caps(dev, PIPE_GEMM_F32_128)) {
            pid = PIPE_GEMM_F32_128;
        } else if (has_pipe_caps(dev, PIPE_GEMM_F32)) {
            pid = PIPE_GEMM_F32;
        }
    } else {
        pid = velri_vk_select_coopmat_pipe(dev, mode, rows, r_dim, gd, nullptr, nullptr, nullptr,
                                           nullptr);
        if (pid >= 0 && !has_pipe_caps(dev, pid)) pid = -1;
    }
    if (pid >= 0 && out_sk) {
        *out_sk = choose_down_split_k(dev, pid, rows, r_dim, gd);
    }
    return pid;
}

static void select_coopmat_plan(const velri_backend_device *dev, velri_linear_mode mode,
                                uint32_t rows, uint32_t m, uint32_t k,
                                struct velri_prepared_op *out_plan) {
    int gemv_id = -1;
    int chosen =
        velri_vk_select_coopmat_pipe(dev, mode, rows, m, k, &gemv_id, nullptr, nullptr, nullptr);
    out_plan->pipe_id = chosen;
    if (chosen >= 0 && chosen != gemv_id && gemv_id >= 0) {
        out_plan->alt_pipe_id = gemv_id;
    }
}

static void vk_reset_prepared_op(struct velri_prepared_op *p) {
    *p = (struct velri_prepared_op){
        .pipe_id = -1,
        .alt_pipe_id = -1,
        .reduce_pipe_id = -1,
        .stage2_decode_pipe_id = -1,
        .stage2_quant_pipe_id = -1,
        .linear_mode = VELRI_LIN_UNSUPPORTED,
        .stage2_prefill_pipe_id = -1,
        .stage2_splitkv_pipe_id = -1,
        .stage3_splitkv_reduce_pipe_id = -1,
        .split_k = 1U,
    };
}

velri_status velri_vk_resolve_op_pipes(const velri_backend_device *dev, const velri_resolved_op *op,
                                       struct velri_prepared_op *out_plan) {
    vk_reset_prepared_op(out_plan);

    switch (op->kind) {
    case VELRI_OP_LINEAR: {
        uint32_t rows = (uint32_t)op->inputs[0].dims[0];
        uint32_t m = (uint32_t)op->inputs[1].dims[0];
        uint32_t k = (uint32_t)op->inputs[0].dims[1];
        velri_linear_mode lin_mode = velri_linear_classify(&op->raw.attr.linear.desc);
        out_plan->linear_mode = lin_mode;
        const size_t dense_slab =
            velri_align_up(sizeof(vk_qkv_slab_args) > sizeof(vk_gated_gemv_slab_args)
                               ? sizeof(vk_qkv_slab_args)
                               : sizeof(vk_gated_gemv_slab_args),
                           16U);
        const size_t multi_slab = velri_align_up(sizeof(vk_w8_prefill_multi_slab), 16U);
        out_plan->arg_slab_bytes =
            (lin_mode == VELRI_LIN_W8A8_F32) ? ((multi_slab + 1U) / 2U) : ((dense_slab + 1U) / 2U);
        switch (lin_mode) {
        case VELRI_LIN_F32:
            if (rows <= 2U || !has_pipe_caps(dev, PIPE_GEMM_F32)) {
                out_plan->pipe_id = PIPE_GEMV_F32;
            } else {
                out_plan->pipe_id = PIPE_GEMM_F32;
                out_plan->alt_pipe_id = PIPE_GEMV_F32;
                const uint32_t sk_target =
                    dev->sm_count ? (dev->sm_count * 2U) : dev->target_wgs;
                const uint32_t cands[4] = {rows, 256U, 128U, 64U};
                const size_t n_cands = velri_op_is_dynamic_seq(op) ? 4U : 1U;
                uint32_t max_sk = 1U;
                size_t max_sk_bytes = 0U;
                for (size_t ci = 0U; ci < n_cands; ++ci) {
                    uint32_t cr = cands[ci];
                    if (cr > rows || (ci > 0U && cr == rows)) continue;
                    uint32_t sk = (cr >= 96U && m >= 128U && has_pipe_caps(dev, PIPE_GEMM_F32_128))
                                      ? velri_vk_choose_split_k(cr, m, k, 128U, 128U, sk_target, 16U)
                                      : velri_vk_choose_split_k(cr, m, k, 64U, 128U, dev->target_wgs,
                                                                16U);
                    size_t sk_bytes = 0U;
                    if (sk > 1U && velri_vk_splitk_layout(sk, cr, m, nullptr, &sk_bytes)) {
                        if (sk > max_sk) max_sk = sk;
                        if (sk_bytes > max_sk_bytes) max_sk_bytes = sk_bytes;
                    }
                }
                if (max_sk > 1U && max_sk_bytes > 0U) {
                    out_plan->split_k = max_sk;
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE;
                    out_plan->splitk_bytes = max_sk_bytes;
                }
            }
            break;
        case VELRI_LIN_F16_F32:
        case VELRI_LIN_BF16_F32:
        case VELRI_LIN_F32X_F16W:
        case VELRI_LIN_F32X_BF16W:
            select_coopmat_plan(dev, lin_mode, rows, m, k, out_plan);
            if (out_plan->pipe_id == PIPE_GEMM_F32X_F16W_F32 ||
                out_plan->pipe_id == PIPE_GEMM_F32X_BF16W_F32) {
                const uint32_t sk_target =
                    dev->sm_count ? (dev->sm_count * 2U) : dev->target_wgs;
                const uint32_t cands[4] = {rows, 256U, 128U, 64U};
                const size_t n_cands = velri_op_is_dynamic_seq(op) ? 4U : 1U;
                uint32_t max_sk = 1U;
                size_t max_sk_bytes = 0U;
                for (size_t ci = 0U; ci < n_cands; ++ci) {
                    uint32_t cr = cands[ci];
                    if (cr > rows || (ci > 0U && cr == rows)) continue;
                    uint32_t sk = velri_vk_choose_split_k(cr, m, k, 128U, 128U, sk_target, 16U);
                    size_t sk_bytes = 0U;
                    if (sk > 1U && velri_vk_splitk_layout(sk, cr, m, nullptr, &sk_bytes)) {
                        if (sk > max_sk) max_sk = sk;
                        if (sk_bytes > max_sk_bytes) max_sk_bytes = sk_bytes;
                    }
                }
                if (max_sk > 1U && max_sk_bytes > 0U) {
                    out_plan->split_k = max_sk;
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE;
                    out_plan->splitk_bytes = max_sk_bytes;
                }
            } else if (out_plan->pipe_id == PIPE_GEMM_COOPMAT_F16 ||
                       out_plan->pipe_id == PIPE_GEMM_COOPMAT_BF16 ||
                       out_plan->pipe_id == PIPE_GEMM_COOPMAT_F16_64 ||
                       out_plan->pipe_id == PIPE_GEMM_COOPMAT_BF16_64 ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_F16W ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_F16W_128 ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_F16W_COMP ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_F16W_COMP_128 ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_F16W_COMP_32x128 ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_BF16W ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_BF16W_128 ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_BF16W_COMP ||
                       out_plan->pipe_id == PIPE_GEMM_F32X_BF16W_COMP_128) {
                const uint32_t cands[4] = {rows, 256U, 128U, 64U};
                const size_t n_cands = velri_op_is_dynamic_seq(op) ? 4U : 1U;
                uint32_t max_sk = 1U;
                size_t max_sk_bytes = 0U;
                for (size_t ci = 0U; ci < n_cands; ++ci) {
                    uint32_t cr = cands[ci];
                    if (cr > rows || (ci > 0U && cr == rows)) continue;
                    int cp = velri_vk_select_coopmat_pipe(dev, lin_mode, cr, m, k, nullptr, nullptr,
                                                          nullptr, nullptr);
                    const bool is_64 = (cp == PIPE_GEMM_COOPMAT_F16_64 ||
                                        cp == PIPE_GEMM_COOPMAT_BF16_64 ||
                                        cp == PIPE_GEMM_F32X_F16W ||
                                        cp == PIPE_GEMM_F32X_F16W_COMP ||
                                        cp == PIPE_GEMM_F32X_BF16W ||
                                        cp == PIPE_GEMM_F32X_BF16W_COMP);
                    const uint32_t tm = (cp == PIPE_GEMM_F32X_F16W_COMP_32x128) ? 32U : 64U;
                    uint32_t sk = velri_vk_choose_split_k(cr, m, k, tm, is_64 ? 64U : 128U,
                                                          velri_vk_splitk_target_wgs(dev, cp), 32U);
                    size_t sk_bytes = 0U;
                    if (sk > 1U && velri_vk_splitk_layout(sk, cr, m, nullptr, &sk_bytes)) {
                        if (sk > max_sk) max_sk = sk;
                        if (sk_bytes > max_sk_bytes) max_sk_bytes = sk_bytes;
                    }
                }
                if (max_sk > 1U && max_sk_bytes > 0U) {
                    out_plan->split_k = max_sk;
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE;
                    out_plan->splitk_bytes = max_sk_bytes;
                }
            }
            if (lin_mode == VELRI_LIN_F32X_BF16W && (rows == 1U || velri_op_is_dynamic_seq(op))) {
                uint32_t gsk = velri_vk_choose_gemv_split_k(dev, 1U, m, k);
                size_t gsk_bytes = 0U;
                if (gsk > 1U && velri_vk_splitk_layout(gsk, 1U, m, nullptr, &gsk_bytes)) {
                    if (gsk > out_plan->split_k) out_plan->split_k = gsk;
                    out_plan->reduce_pipe_id = PIPE_SPLITK_REDUCE;
                    if (gsk_bytes > out_plan->splitk_bytes) out_plan->splitk_bytes = gsk_bytes;
                }
            }
            break;
        case VELRI_LIN_W8A8_F32:
            select_coopmat_plan(dev, lin_mode, rows, m, k, out_plan);
            out_plan->short_w8a8 =
                has_pipe_caps(dev, PIPE_GEMM_SHORT_W8A8) && rows >= 64U && m % 32U == 0U &&
                m / 32U <= dev->max_wg_count[0] && k % 128U == 0U &&
                ((op->inputs[0].strides[0] | op->inputs[1].strides[0]) & 15U) == 0U;
            if (rows >= 64U && (m & 63U) == 0U && (k & 127U) == 0U &&
                ((op->inputs[0].strides[0] | op->inputs[1].strides[0]) & 15U) == 0U) {
                const uint32_t cands[4] = {rows, 256U, 128U, 64U};
                const size_t n_cands = velri_op_is_dynamic_seq(op) ? 4U : 1U;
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
                    size_t wave_bytes = (max_sk_bytes <= VK_SPLITK_MAX_BYTES / 2U)
                                            ? (max_sk_bytes * 2U)
                                            : max_sk_bytes;
                    out_plan->splitk_bytes = wave_bytes;
                }
            }
            break;
        case VELRI_LIN_F64:
        case VELRI_LIN_UNSUPPORTED:
        default:
            break;
        }
        break;
    }
    case VELRI_OP_RMSNORM:
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) {
            out_plan->pipe_id = PIPE_RMSNORM_F32;
            const size_t qk_sz = sizeof(vk_fused_qk_norm_rope_slab);
            const size_t idx_sz = sizeof(vk_qsa_idx_qk_prep_slab);
            out_plan->arg_slab_bytes = velri_align_up((idx_sz > qk_sz) ? idx_sz : qk_sz, 16U);
        } else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_RMSNORM_BF16;
        else if (op->inputs[0].dtype == VELRI_DTYPE_F16) out_plan->pipe_id = PIPE_RMSNORM_F16;
        break;
    case VELRI_OP_LAYERNORM:
        out_plan->pipe_id = PIPE_LAYERNORM_F32;
        break;
    case VELRI_OP_ROPE:
        if (op->inputs[0].dtype == VELRI_DTYPE_F32) out_plan->pipe_id = PIPE_ROPE_F32;
        else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_ROPE_BF16;
        break;
    case VELRI_OP_ACTIVATION: {
        static const struct { velri_act_kind k; int pid; } k_act_pipes[] = {
            {VELRI_ACT_SILU, PIPE_ACT_SILU_F32},
            {VELRI_ACT_GELU_TANH, PIPE_ACT_GELU_F32},
            {VELRI_ACT_GELU_EXACT, PIPE_ACT_GELU_EXACT_F32},
            {VELRI_ACT_RELU, PIPE_ACT_RELU_F32},
            {VELRI_ACT_RELU2, PIPE_ACT_RELU2_F32},
            {VELRI_ACT_IDENTITY, PIPE_ACT_IDENTITY_F32},
            {VELRI_ACT_SIGMOID, PIPE_ACT_SIGMOID_F32},
            {VELRI_ACT_SOFTPLUS, PIPE_ACT_SOFTPLUS_F32},
            {VELRI_ACT_SIGNED_SQRT, PIPE_ACT_SIGNED_SQRT_F32},
            {VELRI_ACT_EXP, PIPE_ACT_EXP_F32},
        };
        for (size_t i = 0U; i < sizeof(k_act_pipes) / sizeof(k_act_pipes[0]); ++i) {
            if (op->raw.attr.activation.kind == k_act_pipes[i].k) {
                out_plan->pipe_id = k_act_pipes[i].pid;
                break;
            }
        }
        break;
    }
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
        if (op->inputs[0].dtype == VELRI_DTYPE_F16) out_plan->pipe_id = PIPE_EMBEDDING_F16_F32;
        else if (op->inputs[0].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_EMBEDDING_BF16_F32;
        else out_plan->pipe_id = PIPE_EMBEDDING_F32;
        break;
    case VELRI_OP_SLICE_READ:
        out_plan->pipe_id = PIPE_COPY_LAST_ROW_F32;
        break;
    case VELRI_OP_SLICE_WRITE:
        out_plan->pipe_id =
            (op->outputs[0].dtype == VELRI_DTYPE_F16) ? PIPE_KV_APPEND_F16KV : PIPE_KV_APPEND_F32;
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
            out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_bmm_topk_slab), 16U);
            break;
        case VELRI_BMM_SEQ_NN:
            out_plan->pipe_id = (op->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_BMM_SEQ_NN_F16KV
                                                                         : PIPE_BMM_SEQ_NN_F32;
            break;
        default:
            break;
        }
        break;
    case VELRI_OP_CONV1D:
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) out_plan->pipe_id = PIPE_CONV1D_F16W;
        else if (op->inputs[1].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_CONV1D_BF16W;
        else out_plan->pipe_id = PIPE_CONV1D_F32;
        break;
    case VELRI_OP_DELTA_RULE:
        if (op->raw.attr.delta_rule.head_dim_k <= 512U &&
            op->raw.attr.delta_rule.head_dim_v <= 512U) {
            out_plan->pipe_id = PIPE_DELTA_RULE_F32;
            if (op->raw.attr.delta_rule.head_dim_k <= 128U) {
                if ((op->raw.attr.delta_rule.head_dim_v & 3U) == 0U &&
                    has_pipe_caps(dev, PIPE_DELTA_RULE_DECODE_F32)) {
                    out_plan->alt_pipe_id = PIPE_DELTA_RULE_DECODE_F32;
                }
                if (op->inputs[0].dims[0] >= 16U) {
                    if (dev->subgroup_size == 32U && dev->allow_f16_matmul &&
                        has_pipe_caps(dev, PIPE_DELTA_RULE_PREFILL_CM_F16)) {
                        out_plan->stage2_prefill_pipe_id = PIPE_DELTA_RULE_PREFILL_CM_F16;
                    } else if (dev->subgroup_size == 32U &&
                               has_pipe_caps(dev, PIPE_DELTA_RULE_PREFILL_CM_F32)) {
                        out_plan->stage2_prefill_pipe_id = PIPE_DELTA_RULE_PREFILL_CM_F32;
                    } else if (has_pipe_caps(dev, PIPE_DELTA_RULE_PREFILL_F32)) {
                        out_plan->stage2_prefill_pipe_id = PIPE_DELTA_RULE_PREFILL_F32;
                    }
                }
            }
        }
        break;
    case VELRI_OP_TOPK:
        out_plan->pipe_id = PIPE_TOPK_F32;
        break;
    case VELRI_OP_INDEXED_LINEAR:
        if (op->inputs[1].dtype == VELRI_DTYPE_F16) out_plan->pipe_id = PIPE_INDEXED_LINEAR_F16W;
        else if (op->inputs[1].dtype == VELRI_DTYPE_BF16) out_plan->pipe_id = PIPE_INDEXED_LINEAR_BF16W;
        else out_plan->pipe_id = PIPE_INDEXED_LINEAR_F32;
        break;
    case VELRI_OP_AXIS_OP:
        out_plan->pipe_id = (op->raw.attr.axis_op.op == VELRI_AXIS_SUM_D) ? PIPE_AXIS_SUM_D_F32
                                                                          : PIPE_AXIS_ELEM_F32;
        break;
    case VELRI_OP_CUSTOM: {
        const velri_ext_op_desc *ext = op->ext_op;
        size_t psize = 0U;
        const velri_ext_spirv_provider_v1 *prov = (const velri_ext_spirv_provider_v1 *)
            velri_ext_op_find_provider(ext, VELRI_EXT_ABI_SPIRV_BDA_V1, &psize);
        if (!prov || psize != sizeof(*prov) || !prov->encode || !prov->shaders ||
            prov->num_shaders == 0U || prov->num_shaders > VELRI_EXT_OP_MAX_SHADERS) {
            return VELRI_ERR_UNSUPPORTED;
        }
        velri_ext_spirv_caps caps;
        velri_vk_fill_ext_spirv_caps(dev, &caps);
        uint32_t eligible = 0U;
        for (uint32_t i = 0U; i < prov->num_shaders; ++i) {
            const velri_ext_spirv_shader *sh = &prov->shaders[i];
            if (!sh->entry_name || sh->entry_name[0] == '\0' ||
                strlen(sh->entry_name) >= VELRI_EXT_OP_NAME_MAX || !sh->spirv_words ||
                sh->spirv_bytes < 20U || (sh->spirv_bytes & 3U) != 0U ||
                sh->spirv_words[0] != 0x07230203U ||
                (sh->req_caps & ~(uint32_t)VELRI_EXT_SPIRV_CAP_ALL_MASK) != 0U) {
                return VELRI_ERR_INVALID;
            }
            if ((caps.caps_mask & sh->req_caps) == sh->req_caps) {
                eligible++;
            }
        }
        if (eligible == 0U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        size_t need_scratch = 0U;
        uint32_t builtin_mask = 0U;
        if (prov->query) {
            velri_status qst =
                prov->query(op, &caps, &need_scratch, &builtin_mask, ext->user_data);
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
    vk_reset_prepared_op(out_plan);

    switch (reg->kind) {
    case VELRI_REGION_ADD_RMSNORM: {
        if (reg->raw.attr.add_rmsnorm.quantize_out) {
            const bool has_w = (reg->num_inputs > 2U && reg->input_present[2]);
            const size_t dim = reg->inputs[0].dims[1];
            const size_t ys = reg->outputs[1].strides[0];
            const size_t xi8s = reg->outputs[2].strides[0];
            const bool fused_ok =
                dev->subgroup_size == 32U && has_w && ((dim | ys | xi8s) & 3U) == 0U &&
                ((reg->inputs[0].byte_offset | reg->inputs[1].byte_offset |
                  reg->inputs[2].byte_offset | reg->outputs[1].byte_offset) &
                 15U) == 0U &&
                (reg->outputs[2].byte_offset & 3U) == 0U &&
                has_pipe_caps(dev, PIPE_ADD_RMS_QUANT);
            if (fused_ok) {
                out_plan->pipe_id = PIPE_ADD_RMS_QUANT;
                return VELRI_OK;
            }
            /* Non-Wave32 / unaligned / weightless: lower to 2 stages (Fused Add+RMS -> Quantize)
             * instead of falling back to 3 separate MatOps. */
            out_plan->pipe_id = PIPE_FUSED_ADD_RMSNORM_F32;
            out_plan->stage2_quant_pipe_id = PIPE_QUANTIZE_ROW_F32_I8;
            return (has_pipe_caps(dev, out_plan->pipe_id) &&
                    has_pipe_caps(dev, out_plan->stage2_quant_pipe_id))
                       ? VELRI_OK
                       : VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_FUSED_ADD_RMSNORM_F32;
        return has_pipe_caps(dev, out_plan->pipe_id) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_NORM_QUANT: {
        if (reg->raw.attr.norm_quant.is_layernorm) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const bool has_w = (reg->num_inputs > 1U && reg->input_present[1]);
        const size_t dim = reg->inputs[0].dims[1];
        const size_t xs = reg->inputs[0].strides[0];
        const size_t ys = reg->outputs[0].strides[0];
        const size_t xi8s = reg->outputs[1].strides[0];
        if (!vk_norm_quant_available(dev) || !has_w || ((dim | xs | ys | xi8s) & 3U) != 0U ||
            ((reg->inputs[0].byte_offset | reg->inputs[1].byte_offset |
              reg->outputs[0].byte_offset) &
             15U) != 0U ||
            (reg->outputs[1].byte_offset & 3U) != 0U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_RMS_QUANT;
        return VELRI_OK;
    }
    case VELRI_REGION_GATED_ACT: {
        const velri_act_kind ak = reg->raw.attr.gated_act.act_kind;
        if (ak != VELRI_ACT_SILU && ak != VELRI_ACT_GELU_TANH) {
            return VELRI_ERR_UNSUPPORTED;
        }
        if (reg->raw.attr.gated_act.quantize_out) {
            const size_t k = reg->inputs[0].dims[1];
            const size_t xi8s = reg->outputs[1].strides[0];
            const bool fused_ok =
                dev->subgroup_size == 32U && ((k | xi8s) & 3U) == 0U &&
                ((reg->inputs[0].byte_offset | reg->inputs[1].byte_offset |
                  reg->outputs[0].byte_offset) &
                 15U) == 0U &&
                (reg->outputs[1].byte_offset & 3U) == 0U &&
                has_pipe_caps(dev, PIPE_GATED_SILU_QUANT);
            if (fused_ok) {
                out_plan->pipe_id = PIPE_GATED_SILU_QUANT;
                return VELRI_OK;
            }
            /* Non-Wave32 / unaligned: lower to 2 stages (GatedAct -> Quantize) instead of falling
             * back to 3-4 separate MatOps. */
            out_plan->pipe_id =
                (ak == VELRI_ACT_GELU_TANH) ? PIPE_GATED_GELU_F32 : PIPE_GATED_SILU_F32;
            out_plan->stage2_quant_pipe_id = PIPE_QUANTIZE_ROW_F32_I8;
            return (has_pipe_caps(dev, out_plan->pipe_id) &&
                    has_pipe_caps(dev, out_plan->stage2_quant_pipe_id))
                       ? VELRI_OK
                       : VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id =
            (ak == VELRI_ACT_GELU_TANH) ? PIPE_GATED_GELU_F32 : PIPE_GATED_SILU_F32;
        return has_pipe_caps(dev, out_plan->pipe_id) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_MULTI_LINEAR: {
        if (dev->subgroup_size != 32U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.multi_linear.desc);
        const size_t rows = reg->inputs[0].dims[0];
        const size_t k = reg->inputs[0].dims[1];
        const uint32_t np = reg->raw.attr.multi_linear.num_projs;
        if (lm == VELRI_LIN_W8A8_F32) {
            if (!has_pipe_caps(dev, PIPE_GEMV_W8A8)) {
                return VELRI_ERR_UNSUPPORTED;
            }
            out_plan->pipe_id = PIPE_GEMV_W8A8;
            out_plan->linear_mode = VELRI_LIN_W8A8_F32;
            if (rows >= 64U) {
                const size_t xs = reg->inputs[0].strides[0];
                const size_t ws0 = reg->inputs[2].strides[0];
                bool multi_ok = (k >= 128U && (k & 127U) == 0U && ((xs | ws0) & 15U) == 0U &&
                                 (reg->inputs[0].byte_offset & 15U) == 0U);
                for (uint32_t p = 0U; multi_ok && p < np; ++p) {
                    const velri_tensor_view *wp = &reg->inputs[velri_region_proj_w_idx(p)];
                    if (wp->dims[0] < 64U || wp->strides[0] != ws0 ||
                        (wp->byte_offset & 15U) != 0U) {
                        multi_ok = false;
                    }
                }
                if (multi_ok) {
                    int mp_id = -1;
                    if (has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128)) {
                        mp_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
                    } else if (has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI)) {
                        mp_id = PIPE_GEMM_COOPMAT_W8A8_MULTI;
                    } else if (has_pipe_caps(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_K128)) {
                        mp_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
                    }
                    if (mp_id >= 0) {
                        out_plan->pipe_id = mp_id;
                        out_plan->alt_pipe_id = PIPE_GEMV_W8A8;
                        out_plan->arg_slab_bytes =
                            velri_align_up(sizeof(vk_w8_prefill_multi_slab), 16U);
                    }
                }
            }
            return VELRI_OK;
        }
        if (rows >= 2U &&
            (lm == VELRI_LIN_F32 || lm == VELRI_LIN_F32X_F16W || lm == VELRI_LIN_F32X_BF16W)) {
            uint32_t max_m = 0U;
            for (uint32_t p = 0U; p < np; ++p) {
                const uint32_t mp = (uint32_t)reg->inputs[velri_region_proj_w_idx(p)].dims[0];
                if (mp > max_m) max_m = mp;
            }
            out_plan->linear_mode = lm;
            if (lm == VELRI_LIN_F32) {
                if (has_pipe_caps(dev, PIPE_GEMM_F32)) {
                    out_plan->pipe_id = PIPE_GEMM_F32;
                    out_plan->alt_pipe_id = PIPE_GEMV_F32;
                } else {
                    out_plan->pipe_id = PIPE_GEMV_F32;
                }
            } else {
                select_coopmat_plan(dev, lm, (uint32_t)rows, max_m, (uint32_t)k, out_plan);
            }
            if (!has_pipe_caps(dev, out_plan->pipe_id) ||
                (out_plan->alt_pipe_id >= 0 && !has_pipe_caps(dev, out_plan->alt_pipe_id))) {
                return VELRI_ERR_UNSUPPORTED;
            }
            out_plan->arg_slab_bytes =
                velri_align_up(sizeof(vk_qkv_slab_args) > sizeof(vk_gated_gemv_slab_args)
                                   ? sizeof(vk_qkv_slab_args)
                                   : sizeof(vk_gated_gemv_slab_args),
                               16U);
            return VELRI_OK;
        }
        return VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_ROPE_QK: {
        if (reg->raw.attr.rope_qk.mode != VELRI_ROPE_HALF ||
            !has_pipe_caps(dev, PIPE_ROPE_F32)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_ROPE_F32;
        return VELRI_OK;
    }
    case VELRI_REGION_QKV_PROJ: {
        const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.qkv_proj.desc);
        if (dev->subgroup_size != 32U || reg->inputs[0].dims[0] != 1U ||
            !reg->raw.attr.qkv_proj.has_rope ||
            reg->raw.attr.qkv_proj.rope_mode != VELRI_ROPE_HALF ||
            reg->raw.attr.qkv_proj.rotary_dim != reg->raw.attr.qkv_proj.head_dim ||
            (reg->raw.attr.qkv_proj.head_dim & 1U) != 0U ||
            (lm != VELRI_LIN_F32 && lm != VELRI_LIN_F32X_F16W && lm != VELRI_LIN_F32X_BF16W)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const size_t k = reg->inputs[0].dims[1];
        const size_t align_mask = (lm == VELRI_LIN_F32) ? 3U : 7U;
        if (k == 0U || (k & align_mask) != 0U || (reg->inputs[0].byte_offset & 15U) != 0U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        for (uint32_t p = 0U; p < 3U; ++p) {
            const velri_tensor_view *wp = &reg->inputs[velri_region_proj_w_idx(p)];
            if (wp->strides[0] != k || (wp->byte_offset & 15U) != 0U) {
                return VELRI_ERR_UNSUPPORTED;
            }
        }
        if (!has_pipe_caps(dev, PIPE_RMS_QKV_F32)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_RMS_QKV_F32;
        out_plan->linear_mode = lm;
        out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_qkv_slab_args), 16U);
        return VELRI_OK;
    }
    case VELRI_REGION_GATED_MLP: {
        const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.gated_mlp.desc);
        const velri_act_kind ak = reg->raw.attr.gated_mlp.act_kind;
        if (dev->subgroup_size != 32U || reg->inputs[0].dims[0] != 1U ||
            reg->raw.attr.gated_mlp.quantize_out ||
            (ak != VELRI_ACT_SILU && ak != VELRI_ACT_GELU_TANH) ||
            (lm != VELRI_LIN_F32 && lm != VELRI_LIN_F32X_F16W && lm != VELRI_LIN_F32X_BF16W)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const size_t k = reg->inputs[0].dims[1];
        const size_t align_mask = (lm == VELRI_LIN_F32) ? 3U : 7U;
        const size_t ws0 = reg->inputs[2].strides[0];
        const size_t ws1 = reg->inputs[5].strides[0];
        const size_t elem_bytes = velri_dtype_bytes(reg->inputs[2].dtype);
        size_t ws_bytes = 0U;
        if (k == 0U || ws0 != ws1 || ((k | ws0) & align_mask) != 0U || elem_bytes == 0U ||
            velri_mul_overflow_size(ws0, elem_bytes, &ws_bytes) || ws_bytes > (size_t)UINT32_MAX ||
            ((reg->inputs[0].byte_offset | reg->inputs[2].byte_offset |
              reg->inputs[5].byte_offset) &
             15U) != 0U ||
            !has_pipe_caps(dev, PIPE_RMS_GATED_GEMV_F32)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_RMS_GATED_GEMV_F32;
        out_plan->linear_mode = lm;
        out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_gated_gemv_slab_args), 16U);
        return VELRI_OK;
    }
    case VELRI_REGION_LINEAR_RESIDUAL: {
        if (dev->subgroup_size != 32U || reg->inputs[0].dims[0] != 1U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.linear_residual.desc);
        int gpid = -1;
        switch (lm) {
        case VELRI_LIN_F32:         gpid = PIPE_GEMV_F32; break;
        case VELRI_LIN_F32X_F16W:   gpid = PIPE_GEMV_F32X_F16W; break;
        case VELRI_LIN_F32X_BF16W:  gpid = PIPE_GEMV_F32X_BF16W; break;
        case VELRI_LIN_W8A8_F32:    gpid = PIPE_GEMV_W8A8; break;
        default:                    return VELRI_ERR_UNSUPPORTED;
        }
        if (!has_pipe_caps(dev, gpid)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = gpid;
        out_plan->linear_mode = lm;
        return VELRI_OK;
    }
    case VELRI_REGION_STREAM_MIX: {
        const size_t max_t = reg->inputs[0].dims[0];
        if (dev->subgroup_size != 32U || max_t == 0U || max_t > (size_t)dev->max_wg_count[1]) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const velri_dtype w_dt = reg->inputs[2].dtype;
        const size_t align_mask = (w_dt == VELRI_DTYPE_F32) ? 3U : 7U;
        const uint32_t g = reg->raw.attr.stream_mix.num_streams;
        const size_t gd = reg->inputs[0].dims[1];
        const size_t d_dim = (g > 0U) ? (gd / (size_t)g) : 0U;
        const size_t r_dim = reg->inputs[2].dims[0];
        const bool has_inj = reg->raw.attr.stream_mix.has_inject;
        const uint32_t inj_g = has_inj ? g : 0U;
        if (gd == 0U || d_dim == 0U || r_dim == 0U || gd > (size_t)UINT32_MAX ||
            d_dim > (size_t)UINT32_MAX || r_dim > (size_t)(UINT32_MAX - inj_g) ||
            ((gd | r_dim) & align_mask) != 0U ||
            reg->inputs[2].strides[0] != gd || reg->inputs[3].strides[0] != r_dim ||
            ((reg->inputs[2].byte_offset | reg->inputs[3].byte_offset) & 15U) != 0U ||
            (has_inj &&
             (reg->inputs[4].strides[0] != gd || (reg->inputs[4].byte_offset & 15U) != 0U))) {
            return VELRI_ERR_UNSUPPORTED;
        }
        if ((max_t <= 8U || velri_region_is_dynamic_seq(reg)) &&
            ((uint32_t)r_dim + inj_g > dev->max_wg_count[0] ||
             velri_div_ceil_u32((uint32_t)d_dim, 2U) > dev->max_wg_count[0])) {
            return VELRI_ERR_UNSUPPORTED;
        }
        size_t xn_bytes = 0U, lo_bytes = 0U;
        if (velri_mul_overflow_size(max_t, gd, &xn_bytes) ||
            velri_mul_overflow_size(xn_bytes, 4U, &xn_bytes) ||
            velri_mul_overflow_size(max_t, r_dim, &lo_bytes) ||
            velri_mul_overflow_size(lo_bytes, 4U, &lo_bytes)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const size_t base_scratch =
            velri_align_up(xn_bytes, 256U) + velri_align_up(lo_bytes, 256U);
        if (base_scratch == 0U || base_scratch > (size_t)VK_SPLITK_MAX_BYTES) {
            return VELRI_ERR_UNSUPPORTED;
        }
        if (!has_pipe_caps(dev, PIPE_RMSNORM_F32) ||
            !has_pipe_caps(dev, PIPE_STREAM_MIX_DOWN_F32) ||
            !has_pipe_caps(dev, PIPE_STREAM_MIX_UP_MEAN_F32)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_RMSNORM_F32;
        out_plan->stage2_decode_pipe_id = PIPE_STREAM_MIX_DOWN_F32;
        out_plan->stage2_prefill_pipe_id = PIPE_STREAM_MIX_UP_MEAN_F32;
        size_t decode_extra = 0U;
        if (dev->subgroup_size == 32U && (max_t == 1U || velri_region_is_dynamic_seq(reg)) &&
            g <= 4U && d_dim <= 2048U &&
            base_scratch + velri_align_up(gd * 4U, 256U) + 256U <= (size_t)VK_SPLITK_MAX_BYTES) {
            decode_extra = velri_align_up(gd * 4U, 256U) + 256U;
            out_plan->arg_slab_bytes =
                velri_align_up(sizeof(vk_stream_mix_combine_down_gated_slab), 16U);
        }
        out_plan->splitk_bytes = base_scratch + decode_extra;
        if (max_t > 8U) {
            const velri_linear_mode lin_mode =
                (w_dt == VELRI_DTYPE_F32)
                    ? VELRI_LIN_F32
                    : ((w_dt == VELRI_DTYPE_F16) ? VELRI_LIN_F32X_F16W : VELRI_LIN_F32X_BF16W);
            const int up_prefill_pid =
                (w_dt == VELRI_DTYPE_F32)
                    ? (dev->allow_f16_matmul ? PIPE_STREAM_MIX_UP_PREFILL_F32
                                             : PIPE_STREAM_MIX_UP_PREFILL_F32_COMP)
                    : ((w_dt == VELRI_DTYPE_F16)
                           ? (dev->allow_f16_matmul ? PIPE_STREAM_MIX_UP_PREFILL_F16W
                                                    : PIPE_STREAM_MIX_UP_PREFILL_F16W_COMP)
                           : (dev->allow_f16_matmul ? PIPE_STREAM_MIX_UP_PREFILL_BF16W
                                                    : PIPE_STREAM_MIX_UP_PREFILL_BF16W_COMP));
            if (!has_pipe_caps(dev, up_prefill_pid) ||
                velri_div_ceil_u32((uint32_t)d_dim, 128U) > dev->max_wg_count[0] ||
                velri_div_ceil_u32((uint32_t)max_t, 32U) > dev->max_wg_count[1]) {
                return VELRI_ERR_UNSUPPORTED;
            }
            if (has_inj && (!has_pipe_caps(dev, PIPE_STREAM_MIX_INJECT_PREFILL_F32) ||
                            max_t > (size_t)dev->max_wg_count[0])) {
                return VELRI_ERR_UNSUPPORTED;
            }
            uint32_t sk = 1U;
            const int down_pid = velri_vk_select_stream_mix_down_pipe(
                dev, lin_mode, (uint32_t)max_t, (uint32_t)r_dim, (uint32_t)gd, &sk);
            if (down_pid < 0) return VELRI_ERR_UNSUPPORTED;

            uint32_t max_sk = 1U;
            size_t max_sk_bytes = 0U;
            if (has_pipe_caps(dev, PIPE_SPLITK_REDUCE)) {
                const size_t rem_cap = (size_t)VK_SPLITK_MAX_BYTES - base_scratch;
                const uint32_t cands[4] = {(uint32_t)max_t, 256U, 128U, 64U};
                const size_t n_cands = velri_region_is_dynamic_seq(reg) ? 4U : 1U;
                for (size_t ci = 0U; ci < n_cands; ++ci) {
                    uint32_t cr = cands[ci];
                    if (cr <= 8U || cr > (uint32_t)max_t || (ci > 0U && cr == (uint32_t)max_t)) {
                        continue;
                    }
                    uint32_t csk = 1U;
                    (void)velri_vk_select_stream_mix_down_pipe(dev, lin_mode, cr, (uint32_t)r_dim,
                                                               (uint32_t)gd, &csk);
                    size_t skb = 0U;
                    while (csk > 1U &&
                           (!velri_vk_splitk_layout(csk, cr, (uint32_t)r_dim, nullptr, &skb) ||
                            skb > rem_cap)) {
                        csk /= 2U;
                    }
                    if (csk > 1U) {
                        if (csk > max_sk) max_sk = csk;
                        if (skb > max_sk_bytes) max_sk_bytes = skb;
                    }
                }
            }
            out_plan->alt_pipe_id = has_inj ? PIPE_STREAM_MIX_INJECT_PREFILL_F32 : -1;
            out_plan->stage2_splitkv_pipe_id = down_pid;
            out_plan->stage3_splitkv_reduce_pipe_id = up_prefill_pid;
            out_plan->reduce_pipe_id =
                has_pipe_caps(dev, PIPE_SPLITK_REDUCE) ? PIPE_SPLITK_REDUCE : -1;
            out_plan->linear_mode = lin_mode;
            out_plan->split_k = max_sk;
            if (base_scratch + max_sk_bytes > out_plan->splitk_bytes) {
                out_plan->splitk_bytes = base_scratch + max_sk_bytes;
            }
        }
        return VELRI_OK;
    }
    case VELRI_REGION_STREAM_COMBINE: {
        out_plan->pipe_id = PIPE_STREAM_COMBINE_F32;
        return has_pipe_caps(dev, out_plan->pipe_id) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_RECURRENT_GATE: {
        const size_t max_t = reg->inputs[0].dims[0];
        const size_t n_heads = reg->inputs[1].dims[0];
        if (max_t == 0U || max_t > 8U || n_heads == 0U ||
            n_heads > (size_t)(UINT32_MAX / 2U) || 2U * (uint32_t)n_heads > dev->max_wg_count[0] ||
            max_t > (size_t)dev->max_wg_count[1]) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const velri_dtype w_dt = reg->raw.attr.recurrent_gate.w_dtype;
        const size_t align_mask = (w_dt == VELRI_DTYPE_F32) ? 3U : 7U;
        const size_t d_dim = reg->inputs[0].dims[1];
        if (d_dim == 0U || d_dim > (size_t)UINT32_MAX || (d_dim & align_mask) != 0U ||
            (reg->inputs[0].strides[0] & 3U) != 0U ||
            ((reg->inputs[1].strides[0] | reg->inputs[2].strides[0]) & align_mask) != 0U ||
            ((reg->inputs[0].byte_offset | reg->inputs[1].byte_offset |
              reg->inputs[2].byte_offset) &
             15U) != 0U ||
            !has_pipe_caps(dev, PIPE_RECURRENT_GATE_F32)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->pipe_id = PIPE_RECURRENT_GATE_F32;
        if (dev->subgroup_size == 32U && (max_t == 1U || velri_region_is_dynamic_seq(reg))) {
            out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_gdn_gate_conv1d_slab), 16U);
        }
        return VELRI_OK;
    }
    case VELRI_REGION_CONV1D_ACT: {
        int cpid = PIPE_CONV1D_F32;
        if (reg->inputs[1].dtype == VELRI_DTYPE_F16) cpid = PIPE_CONV1D_F16W;
        else if (reg->inputs[1].dtype == VELRI_DTYPE_BF16) cpid = PIPE_CONV1D_BF16W;
        if (!has_pipe_caps(dev, cpid)) return VELRI_ERR_UNSUPPORTED;
        out_plan->pipe_id = cpid;
        if (dev->subgroup_size == 32U &&
            (reg->inputs[0].dims[0] == 1U || velri_region_is_dynamic_seq(reg))) {
            out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_gdn_gate_conv1d_slab), 16U);
        }
        return VELRI_OK;
    }
    case VELRI_REGION_GATED_RMSNORM: {
        out_plan->pipe_id = PIPE_GATED_RMSNORM_F32;
        return has_pipe_caps(dev, out_plan->pipe_id) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
    }
    case VELRI_REGION_SPARSE_INDEX_TOPK: {
        const uint32_t k = reg->raw.attr.sparse_index_topk.k;
        if (k == 0U || k > 512U) {
            return VELRI_ERR_UNSUPPORTED;
        }
        const bool f16 = (reg->inputs[1].dtype == VELRI_DTYPE_F16);
        out_plan->pipe_id = f16 ? PIPE_SPARSE_INDEX_TOPK_F16KV : PIPE_SPARSE_INDEX_TOPK_F32;
        if (!has_pipe_caps(dev, out_plan->pipe_id)) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_sparse_index_topk_slab), 16U);
        /* Adaptive Split-K: `rows * splits <= 64`, each slot stores `p_len` (u32 key + i32 idx). */
        uint32_t p_len = 1U;
        while (p_len < k && p_len < 512U) {
            p_len <<= 1U;
        }
        const uint32_t max_rows = (uint32_t)reg->inputs[0].dims[0];
        if (max_rows < 32U || velri_region_is_dynamic_seq(reg)) {
            out_plan->splitk_bytes = (size_t)64U * (size_t)p_len * 8U;
        }
        return VELRI_OK;
    }
    case VELRI_REGION_SDPA:
        break;
    default:
        return VELRI_ERR_UNSUPPORTED;
    }

    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    uint32_t dv = velri_region_sdpa_dv(reg);
    const size_t max_q = reg->inputs[0].dims[0];
    const size_t max_kv = reg->outputs[1].dims[0];
    out_plan->paged_arg_bytes = velri_align_up(max_q * sizeof(uint32_t), 16U) * 2U +
                                velri_align_up(max_q * sizeof(vk_paged_tok_desc), 16U) +
                                velri_align_up((max_kv / 16U + 64U) * sizeof(uint32_t), 16U);
    const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
    out_plan->pipe_id = f16 ? PIPE_KV_APPEND_F16KV : PIPE_KV_APPEND_F32;
    if (reg->raw.attr.sdpa.sparse_block_size > 0U) {
        if (dk > VELRI_VK_SPARSE_CHANNELS || dv > VELRI_VK_SPARSE_CHANNELS) {
            return VELRI_ERR_UNSUPPORTED;
        }
        out_plan->stage2_decode_pipe_id =
            f16 ? PIPE_ATTENTION_SPARSE_F16KV : PIPE_ATTENTION_SPARSE_F32;
        out_plan->stage2_prefill_pipe_id = out_plan->stage2_decode_pipe_id;
        out_plan->arg_slab_bytes = velri_align_up(sizeof(vk_sparse_sdpa_slab), 16U);
        if ((max_q == 1U || velri_region_is_dynamic_seq(reg)) &&
            has_pipe_caps(dev, PIPE_ATTENTION_SPLITKV_REDUCE_F32) &&
            velri_vk_sparse_splits(dev, reg, (uint32_t)max_kv, VK_SPLITK_MAX_BYTES, nullptr,
                                   &out_plan->splitk_bytes) > 1U) {
            out_plan->stage3_splitkv_reduce_pipe_id = PIPE_ATTENTION_SPLITKV_REDUCE_F32;
        }
        return (has_pipe_caps(dev, out_plan->pipe_id) &&
                has_pipe_caps(dev, out_plan->stage2_decode_pipe_id))
                   ? VELRI_OK
                   : VELRI_ERR_UNSUPPORTED;
    }
    if (!vk_attn_is_wide(dk, dv)) {
        out_plan->stage2_decode_pipe_id =
            f16 ? PIPE_ATTENTION_DECODE_F16KV : PIPE_ATTENTION_DECODE_F32;
        if (max_q >= 2U) {
            out_plan->stage2_prefill_pipe_id =
                f16 ? PIPE_ATTENTION_PREFILL_F16KV : PIPE_ATTENTION_PREFILL_F32;
        }
        const int flash_pid = velri_vk_flash_pipe_id(dev, f16);
        out_plan->flash_prefill =
            velri_vk_flash_fits(reg, max_q) && has_pipe_caps(dev, flash_pid);
        out_plan->stage2_splitkv_pipe_id =
            f16 ? PIPE_ATTENTION_SPLITKV_F16KV : PIPE_ATTENTION_SPLITKV_F32;
        out_plan->stage3_splitkv_reduce_pipe_id = PIPE_ATTENTION_SPLITKV_REDUCE_F32;
        uint32_t max_ctx = (uint32_t)reg->outputs[1].dims[0];
        uint32_t sw = reg->raw.attr.sdpa.sliding_window;
        uint32_t eff_max_kv = (sw > 0U && sw < max_ctx) ? sw : max_ctx;
        vk_splitkv_policy pol;
        velri_vk_init_splitkv_policy(dev, reg, 0ULL, (size_t)VK_SPLITK_MAX_BYTES, false, &pol);
        uint32_t max_splits = velri_vk_choose_split_kv(&pol, eff_max_kv);
        size_t skv_bytes = 0U;
        if (max_splits > 1U &&
            velri_vk_splitkv_layout(max_splits, reg->raw.attr.sdpa.n_heads, dv, nullptr,
                                    &skv_bytes)) {
            out_plan->splitk_bytes = skv_bytes;
        }
    } else {
        out_plan->stage2_decode_pipe_id = f16 ? PIPE_ATTENTION_WIDE_F16KV : PIPE_ATTENTION_WIDE_F32;
        out_plan->stage2_prefill_pipe_id =
            f16 ? PIPE_ATTENTION_WIDE_F16KV : PIPE_ATTENTION_WIDE_F32;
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

uint32_t velri_vk_supported_regions_mask(const velri_backend_device *dev) {
    uint32_t mask = 0U;
    if (has_pipe_caps(dev, PIPE_KV_APPEND_F32) && has_pipe_caps(dev, PIPE_ATTENTION_DECODE_F32) &&
        has_pipe_caps(dev, PIPE_ATTENTION_PREFILL_F32) &&
        has_pipe_caps(dev, PIPE_ATTENTION_SPLITKV_F32) &&
        has_pipe_caps(dev, PIPE_ATTENTION_SPLITKV_REDUCE_F32)) {
        mask |= velri_region_bit(VELRI_REGION_SDPA);
    }
    if (has_pipe_caps(dev, PIPE_FUSED_ADD_RMSNORM_F32)) {
        mask |= velri_region_bit(VELRI_REGION_ADD_RMSNORM);
    }
    if (vk_norm_quant_available(dev)) {
        mask |= velri_region_bit(VELRI_REGION_NORM_QUANT);
    }
    if (has_pipe_caps(dev, PIPE_GATED_SILU_F32) || has_pipe_caps(dev, PIPE_GATED_GELU_F32)) {
        mask |= velri_region_bit(VELRI_REGION_GATED_ACT);
    }
    if (dev->subgroup_size == 32U &&
        (has_pipe_caps(dev, PIPE_GEMV_W8A8) || has_pipe_caps(dev, PIPE_GEMV_F32))) {
        mask |= velri_region_bit(VELRI_REGION_MULTI_LINEAR);
    }
    if (has_pipe_caps(dev, PIPE_ROPE_F32)) {
        mask |= velri_region_bit(VELRI_REGION_ROPE_QK);
    }
    if (dev->subgroup_size == 32U && has_pipe_caps(dev, PIPE_RMS_QKV_F32)) {
        mask |= velri_region_bit(VELRI_REGION_QKV_PROJ);
    }
    if (dev->subgroup_size == 32U && has_pipe_caps(dev, PIPE_RMS_GATED_GEMV_F32)) {
        mask |= velri_region_bit(VELRI_REGION_GATED_MLP);
    }
    if (dev->subgroup_size == 32U && has_pipe_caps(dev, PIPE_GEMV_F32)) {
        mask |= velri_region_bit(VELRI_REGION_LINEAR_RESIDUAL);
    }
    if (dev->subgroup_size == 32U && has_pipe_caps(dev, PIPE_RMSNORM_F32) &&
        has_pipe_caps(dev, PIPE_STREAM_MIX_DOWN_F32) &&
        has_pipe_caps(dev, PIPE_STREAM_MIX_UP_MEAN_F32)) {
        mask |= velri_region_bit(VELRI_REGION_STREAM_MIX);
    }
    if (has_pipe_caps(dev, PIPE_STREAM_COMBINE_F32)) {
        mask |= velri_region_bit(VELRI_REGION_STREAM_COMBINE);
    }
    if (has_pipe_caps(dev, PIPE_RECURRENT_GATE_F32)) {
        mask |= velri_region_bit(VELRI_REGION_RECURRENT_GATE);
    }
    if (has_pipe_caps(dev, PIPE_CONV1D_F32)) {
        mask |= velri_region_bit(VELRI_REGION_CONV1D_ACT);
    }
    if (has_pipe_caps(dev, PIPE_GATED_RMSNORM_F32)) {
        mask |= velri_region_bit(VELRI_REGION_GATED_RMSNORM);
    }
    if (has_pipe_caps(dev, PIPE_SPARSE_INDEX_TOPK_F32)) {
        mask |= velri_region_bit(VELRI_REGION_SPARSE_INDEX_TOPK);
    }
    return mask;
}

static void collect_optional_op_pipes(const velri_backend_device *dev, const velri_resolved_op *op,
                                      velri_prepared_op *plan, int *out_ids, size_t *out_n) {
    size_t n = *out_n;
    const size_t rows = (op->num_inputs > 0U) ? op->inputs[0].dims[0] : 1U;
    const bool may_decode = (rows == 1U || velri_op_is_dynamic_seq(op));

    if (op->num_outputs > 0U && op->outputs[0].dtype == VELRI_DTYPE_F32) {
        out_ids[n++] = PIPE_ARGMAX_F32;
    }
    if (op->kind == VELRI_OP_LAYERNORM && may_decode && dev->subgroup_size == 32U) {
        out_ids[n++] = PIPE_LN_GEMV_F32;
    }
    if (op->kind == VELRI_OP_RMSNORM && op->inputs[0].dtype == VELRI_DTYPE_F32 &&
        op->outputs[0].dtype == VELRI_DTYPE_F32) {
        out_ids[n++] = PIPE_FUSED_QK_NORM_ROPE_F32;
        if ((dev->caps_mask & VK_CAP_F16_KV) != 0U) {
            out_ids[n++] = PIPE_FUSED_QK_NORM_ROPE_F16KV;
        }
        if (may_decode && dev->subgroup_size == 32U) {
            out_ids[n++] = PIPE_QSA_IDX_QK_PREP_F32;
            if ((dev->caps_mask & VK_CAP_F16_KV) != 0U) {
                out_ids[n++] = PIPE_QSA_IDX_QK_PREP_F16KV;
            }
        }
    }
    if (op->kind == VELRI_OP_LINEAR && op->inputs[1].dims[0] == 1U &&
        op->inputs[0].dtype == VELRI_DTYPE_F32 && op->outputs[0].dtype == VELRI_DTYPE_F32) {
        out_ids[n++] = PIPE_FUSED_GATED_RESIDUAL_F32;
        out_ids[n++] = PIPE_FUSED_GATED_ADD_RMSNORM_F32;
        if (may_decode && dev->subgroup_size == 32U) {
            out_ids[n++] = PIPE_STREAM_MIX_COMBINE_DOWN_GATED_F32;
        }
    }
    if (op->kind == VELRI_OP_LINEAR && (rows <= 8U || velri_op_is_dynamic_seq(op)) &&
        dev->subgroup_size == 32U && op->inputs[1].dims[0] <= 512U &&
        op->inputs[0].dtype == VELRI_DTYPE_F32 && op->outputs[0].dtype == VELRI_DTYPE_F32) {
        out_ids[n++] = PIPE_FUSED_LINEAR_TOPK_F32;
        if (op->inputs[1].dtype == VELRI_DTYPE_F16 && op->inputs[1].dims[0] <= 256U) {
            out_ids[n++] = PIPE_FUSED_LINEAR_TOPK_F16_256;
        }
    }
    if (op->kind == VELRI_OP_DELTA_RULE && plan->stage2_prefill_pipe_id >= 0) {
        out_ids[n++] = plan->stage2_prefill_pipe_id;
    }
    if (op->kind == VELRI_OP_DELTA_RULE && may_decode && dev->subgroup_size == 32U &&
        op->raw.attr.delta_rule.head_dim_k <= 128U &&
        (op->raw.attr.delta_rule.head_dim_v & 3U) == 0U) {
        out_ids[n++] = PIPE_DELTA_RULE_DECODE_GATED_F32;
    }
    if (op->kind == VELRI_OP_BATCHED_MATMUL &&
        op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT &&
        op->raw.attr.batched_matmul.n_groups == 1U) {
        out_ids[n++] = (op->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_BMM_SEQ_NT_TOPK_F16KV
                                                                : PIPE_BMM_SEQ_NT_TOPK_F32;
    }
    if (op->kind == VELRI_OP_LINEAR && velri_op_is_dynamic_seq(op) && rows > 2U &&
        plan->alt_pipe_id >= 0) {
        int cm64 = -1, cm_main = -1, cm_128x64 = -1;
        (void)velri_vk_select_coopmat_pipe(dev, plan->linear_mode, (uint32_t)rows,
                                           (uint32_t)op->inputs[1].dims[0],
                                           (uint32_t)op->inputs[0].dims[1], nullptr, &cm64,
                                           &cm_main, &cm_128x64);
        if (cm64 >= 0) out_ids[n++] = cm64;
        if (cm_main >= 0) out_ids[n++] = cm_main;
        if (cm_128x64 >= 0 && rows >= 128U && op->inputs[0].dims[1] >= 128U) {
            out_ids[n++] = cm_128x64;
        }
        if (plan->linear_mode == VELRI_LIN_F32X_F16W && !dev->allow_f16_matmul && rows >= 32U &&
            op->inputs[1].dims[0] > 64U &&
            has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP_32x128)) {
            out_ids[n++] = PIPE_GEMM_F32X_F16W_COMP_32x128;
        }
    }
    if ((plan->pipe_id == PIPE_GEMV_W8A8 || plan->alt_pipe_id == PIPE_GEMV_W8A8) && may_decode &&
        vk_premeta_supported(dev)) {
        out_ids[n++] = PIPE_W8_FAST_EMBED;
        out_ids[n++] = PIPE_W8_FAST_PREMETA_RMS_QUANT;
        out_ids[n++] = PIPE_W8_FAST_SDPA_REDUCE_F32;
        out_ids[n++] = PIPE_W8_FAST_GEMV_RES_S;
        out_ids[n++] = PIPE_W8_FAST_GEMV_RES;
        out_ids[n++] = PIPE_W8_FAST_GATED;
    }
    if (plan->short_w8a8) {
        out_ids[n++] = PIPE_GEMM_SHORT_W8A8;
    }
    if (plan->alt_pipe_id == PIPE_GEMV_W8A8 && rows >= 64U) {
        out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8;
        out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_64;
        if ((op->inputs[1].dims[0] & 63U) == 0U && (op->inputs[0].dims[1] & 127U) == 0U) {
            out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_128_K128;
            out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_64_K128;
            out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI;
            out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
            out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
        }
    }
    if (plan->pipe_id == PIPE_GEMM_F32) {
        const velri_tensor_view *x = &op->inputs[0], *w = &op->inputs[1];
        const size_t k = x->dims[1];
        const size_t min_rows = velri_op_is_dynamic_seq(op) ? 1U : x->dims[0];
        if (dev->allow_f16_matmul && x->dims[0] >= VK_MIXED_GEMM_MIN_ROWS &&
            has_pipe_caps(dev, PIPE_GEMM_F32_AS_F16)) {
            out_ids[n++] = PIPE_GEMM_F32_AS_F16;
            if (velri_vk_mixed_gemm_fits(dev, (uint32_t)x->dims[0], (uint32_t)w->dims[0]) &&
                plan->split_k > 1U) {
                if (min_rows < VK_MIXED_GEMM_MIN_ROWS) {
                    (void)velri_vk_splitk_layout(plan->split_k, VK_MIXED_GEMM_MIN_ROWS - 1U,
                                                 (uint32_t)w->dims[0], nullptr,
                                                 &plan->splitk_bytes);
                } else {
                    plan->splitk_bytes = 0U;
                    plan->split_k = 1U;
                }
            }
        }
        if (((k | x->strides[0] | w->strides[0]) & 3U) == 0U) {
            if (min_rows <= 16U) out_ids[n++] = PIPE_GEMV_ROWS_F32;
            if (x->dims[0] >= 17U && min_rows <= 32U && k % 16U == 0U) {
                out_ids[n++] = PIPE_GEMM_SHORT_F32;
            }
        }
        if (x->dims[0] >= 96U && w->dims[0] >= 128U) {
            out_ids[n++] = PIPE_GEMM_F32_128;
        }
    }
    *out_n = n;
}

static void collect_optional_region_pipes(const velri_backend_device *dev,
                                          const velri_resolved_region *reg,
                                          const velri_prepared_op *plan, int *out_ids,
                                          size_t *out_n) {
    size_t n = *out_n;
    if (reg->kind == VELRI_REGION_STREAM_MIX) {
        out_ids[n++] = PIPE_FUSED_ADD_RMSNORM_F32;
        out_ids[n++] = PIPE_FUSED_GATED_ADD_RMSNORM_F32;
        if (dev->subgroup_size == 32U) {
            out_ids[n++] = PIPE_STREAM_MIX_COMBINE_DOWN_F32;
            out_ids[n++] = PIPE_STREAM_MIX_COMBINE_DOWN_GATED_F32;
        }
        if (reg->inputs[0].dims[0] > 8U) {
            if (dev->subgroup_size == 32U || velri_vk_flash_supports_sg(dev, 32U)) {
                out_ids[n++] = PIPE_FUSED_ADD_RMSNORM_G2_F32;
            }
            if (plan->reduce_pipe_id >= 0) {
                out_ids[n++] = plan->reduce_pipe_id;
            }
            const uint32_t rows = (uint32_t)reg->inputs[0].dims[0];
            const uint32_t r_dim = (uint32_t)reg->inputs[2].dims[0];
            const uint32_t gd = (uint32_t)reg->inputs[0].dims[1];
            if (plan->linear_mode == VELRI_LIN_F32) {
                if (has_pipe_caps(dev, PIPE_GEMM_F32)) out_ids[n++] = PIPE_GEMM_F32;
                if (rows >= 96U && has_pipe_caps(dev, PIPE_GEMM_F32_128)) {
                    out_ids[n++] = PIPE_GEMM_F32_128;
                }
            } else {
                int cm64 = -1, cm_main = -1;
                (void)velri_vk_select_coopmat_pipe(dev, plan->linear_mode, rows, r_dim, gd,
                                                   nullptr, &cm64, &cm_main, nullptr);
                if (cm64 >= 0) out_ids[n++] = cm64;
                if (cm_main >= 0) out_ids[n++] = cm_main;
                if (plan->linear_mode == VELRI_LIN_F32X_F16W && !dev->allow_f16_matmul &&
                    rows >= 32U && r_dim > 64U &&
                    has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP_32x128)) {
                    out_ids[n++] = PIPE_GEMM_F32X_F16W_COMP_32x128;
                }
            }
        }
        *out_n = n;
        return;
    }
    if (reg->kind == VELRI_REGION_RECURRENT_GATE || reg->kind == VELRI_REGION_CONV1D_ACT) {
        const size_t rows = reg->inputs[0].dims[0];
        if (dev->subgroup_size == 32U && (rows == 1U || velri_region_is_dynamic_seq(reg)) &&
            has_pipe_caps(dev, PIPE_GDN_GATE_CONV1D_F32)) {
            out_ids[n++] = PIPE_GDN_GATE_CONV1D_F32;
        }
        *out_n = n;
        return;
    }
    if (reg->kind == VELRI_REGION_MULTI_LINEAR) {
        const size_t rows = reg->inputs[0].dims[0];
        const bool may_decode = (rows == 1U || velri_region_is_dynamic_seq(reg));
        if (plan->linear_mode == VELRI_LIN_W8A8_F32) {
            if (rows >= 64U) {
                out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI;
                out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
                out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
            }
            if (rows >= 2U) {
                out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8;
                out_ids[n++] = PIPE_GEMM_COOPMAT_W8A8_64;
                out_ids[n++] = PIPE_GEMM_SHORT_W8A8;
                out_ids[n++] = PIPE_GEMV_W8A8;
            }
            if (may_decode && vk_premeta_supported(dev)) {
                out_ids[n++] = PIPE_W8_FAST_EMBED;
                out_ids[n++] = PIPE_W8_FAST_PREMETA_RMS_QUANT;
                out_ids[n++] = PIPE_W8_FAST_SDPA_REDUCE_F32;
                out_ids[n++] = PIPE_W8_FAST_GEMV_RES_S;
                out_ids[n++] = PIPE_W8_FAST_GEMV_RES;
                out_ids[n++] = PIPE_W8_FAST_GATED;
            }
        } else {
            if (plan->linear_mode == VELRI_LIN_F32) {
                out_ids[n++] = PIPE_GEMV_F32;
                out_ids[n++] = PIPE_GEMV_ROWS_F32;
                out_ids[n++] = PIPE_GEMM_SHORT_F32;
                out_ids[n++] = PIPE_GEMM_F32;
                if (dev->allow_f16_matmul && rows >= VK_MIXED_GEMM_MIN_ROWS) {
                    out_ids[n++] = PIPE_GEMM_F32_AS_F16;
                }
                if (rows >= 96U) {
                    out_ids[n++] = PIPE_GEMM_F32_128;
                }
            } else {
                uint32_t max_m = 0U;
                const uint32_t np = reg->raw.attr.multi_linear.num_projs;
                for (uint32_t p = 0U; p < np; ++p) {
                    const uint32_t mp = (uint32_t)reg->inputs[velri_region_proj_w_idx(p)].dims[0];
                    if (mp > max_m) max_m = mp;
                }
                int gemv_id = -1, cm64 = -1, cm_main = -1;
                (void)velri_vk_select_coopmat_pipe(dev, plan->linear_mode, (uint32_t)rows, max_m,
                                                   (uint32_t)reg->inputs[0].dims[1], &gemv_id,
                                                   &cm64, &cm_main, nullptr);
                if (gemv_id >= 0) out_ids[n++] = gemv_id;
                if (cm64 >= 0) out_ids[n++] = cm64;
                if (cm_main >= 0) out_ids[n++] = cm_main;
                if (plan->linear_mode == VELRI_LIN_F32X_F16W && !dev->allow_f16_matmul &&
                    rows >= 32U && max_m > 64U &&
                    has_pipe_caps(dev, PIPE_GEMM_F32X_F16W_COMP_32x128)) {
                    out_ids[n++] = PIPE_GEMM_F32X_F16W_COMP_32x128;
                }
            }
            if (dev->subgroup_size == 32U && may_decode) {
                if (reg->raw.attr.multi_linear.num_projs == 3U) {
                    out_ids[n++] = PIPE_RMS_QKV_F32;
                    out_ids[n++] = PIPE_RMS_QKV_F16KV;
                } else if (reg->raw.attr.multi_linear.num_projs == 2U) {
                    out_ids[n++] = PIPE_RMS_GATED_GEMV_F32;
                }
            }
        }
        *out_n = n;
        return;
    }
    if (reg->kind == VELRI_REGION_QKV_PROJ) {
        out_ids[n++] = PIPE_RMS_QKV_F16KV;
        *out_n = n;
        return;
    }
    if (reg->kind == VELRI_REGION_ROPE_QK) {
        if (reg->inputs[0].dims[0] >= 2U) {
            out_ids[n++] = PIPE_PREFILL_ROPE_KV_F32;
            out_ids[n++] = PIPE_PREFILL_ROPE_KV_F16KV;
        }
        *out_n = n;
        return;
    }
    if (reg->kind == VELRI_REGION_GATED_ACT) {
        const bool may_decode =
            (reg->inputs[0].dims[0] == 1U || velri_region_is_dynamic_seq(reg));
        if (dev->subgroup_size == 32U && !reg->raw.attr.gated_act.quantize_out && may_decode) {
            out_ids[n++] = PIPE_RMS_GATED_GEMV_F32;
        }
        *out_n = n;
        return;
    }
    if (reg->kind != VELRI_REGION_SDPA) {
        return;
    }
    if (reg->raw.attr.sdpa.sparse_block_size > 0U) {
        const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
        const uint32_t rows = (uint32_t)reg->inputs[0].dims[0];
        if (rows >= 16U && velri_vk_fa2_layout_fits(dev, reg)) {
            out_ids[n++] = velri_vk_fa2_pipe_id(dev, reg->raw.attr.sdpa.head_dim_k, f16);
        }
        *out_n = n;
        return;
    }
    const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
    const uint32_t rows = (uint32_t)reg->inputs[0].dims[0];
    const bool may_decode = (rows == 1U || velri_region_is_dynamic_seq(reg));

    if (!vk_attn_is_wide(reg->raw.attr.sdpa.head_dim_k, velri_region_sdpa_dv(reg))) {
        out_ids[n++] = f16 ? PIPE_ATTENTION_PAGED_F16KV : PIPE_ATTENTION_PAGED_F32;
    }
    out_ids[n++] = PIPE_ARGMAX_F32;
    if (velri_vk_splitkv_limit(dev, reg) == 64U) {
        out_ids[n++] = PIPE_ATTENTION_GROUPED_F16KV;
    }
    if (may_decode) {
        out_ids[n++] = PIPE_SDPA_INDIRECT_SETUP;
        if (vk_premeta_supported(dev)) {
            out_ids[n++] = f16 ? PIPE_W8_FAST_QKV_F16KV : PIPE_W8_FAST_QKV_F32;
            out_ids[n++] = f16 ? PIPE_W8_FAST_SDPA_GQA2_F16KV : PIPE_W8_FAST_SDPA_GQA2_F32;
            out_ids[n++] = f16 ? PIPE_W8_FAST_SDPA_SHORT_F16KV : PIPE_W8_FAST_SDPA_SHORT_F32;
            out_ids[n++] = PIPE_W8_FAST_SDPA_REDUCE_F32;
        }
        if (dev->subgroup_size == 32U) {
            out_ids[n++] = f16 ? PIPE_RMS_QKV_F16KV : PIPE_RMS_QKV_F32;
        }
    }
    if (plan->flash_prefill) {
        int flash_pid = velri_vk_flash_pipe_id(dev, f16);
        if (flash_pid >= 0) {
            out_ids[n++] = flash_pid;
        }
    }
    const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    if (rows >= 2U) {
        out_ids[n++] = f16 ? PIPE_PREFILL_ROPE_KV_F16KV : PIPE_PREFILL_ROPE_KV_F32;
    }
    if (velri_vk_fa2_fits(dev, reg, rows)) {
        out_ids[n++] = velri_vk_fa2_pipe_id(dev, dk, f16);
    }
    *out_n = n;
}

/* ---- 4. Preparation Backend Contract ---- */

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

static velri_status vk_activate_and_compile_pipes(velri_backend_device *dev, const int *req,
                                                  size_t n_req, const int *batch, size_t n_batch) {
    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) return st;
    if (n_batch > 0U) {
        velri_vk_precompile_pipes(dev, batch, n_batch);
    }
    for (size_t i = 0U; i < n_req; ++i) {
        if (req[i] >= 0 && !velri_vk_get_pipe(dev, req[i])) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    return VELRI_OK;
}

static velri_status vk_commit_prepared_plan(velri_backend_device *dev,
                                            const struct velri_prepared_op *plan,
                                            velri_prepared_op **out_prepared) {
    velri_prepared_op *res = (velri_prepared_op *)calloc(1U, sizeof(*res));
    if (!res) return VELRI_ERR_NOMEM;
    velri_os_mutex_lock(dev->mtx);
    const size_t paged = plan->paged_arg_bytes > dev->prepared_paged_arg_bytes
                             ? plan->paged_arg_bytes : dev->prepared_paged_arg_bytes;
    velri_status st = VELRI_OK;
    if (dev->live_prepared_ops == UINT32_MAX || plan->arg_slab_bytes > SIZE_MAX - paged ||
        dev->prepared_arg_slab_bytes > SIZE_MAX - paged - plan->arg_slab_bytes) {
        st = VELRI_ERR_OVERFLOW;
    }
    if (st == VELRI_OK) {
        const uint32_t target = dev->live_prepared_ops + 1U;
        const size_t bytes = dev->prepared_arg_slab_bytes + plan->arg_slab_bytes + paged;
        for (uint32_t i = 0; i < VK_CMD_RING_SIZE; ++i) {
            velri_completion *slot = &dev->ring[i];
            if (slot->in_use) {
                if (slot->enc_scratch_cap >= target && slot->arg_buf && slot->arg_buf->size >= bytes)
                    continue;
                st = VELRI_ERR_BUSY;
                break;
            }
            st = velri_vk_ensure_enc_scratch(&slot->enc_scratch, &slot->enc_scratch_cap, target);
            if (st != VELRI_OK) break;
            st = velri_vk_ensure_arg_buf_locked(dev, &slot->arg_buf, bytes);
            if (st != VELRI_OK) break;
        }
    }
    if (st == VELRI_OK) st = velri_vk_splitk_reserve_locked(dev, plan->splitk_bytes);
    /* Cached capacity may grow on failure, but only complete plans own reservations. */
    if (st == VELRI_OK) {
        ++dev->live_prepared_ops;
        dev->prepared_arg_slab_bytes += plan->arg_slab_bytes;
        dev->prepared_paged_arg_bytes = paged;
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        free(res);
        return st;
    }
    *res = *plan;
    *out_prepared = res;
    return VELRI_OK;
}

velri_status velri_vk_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                 velri_prepared_op **out_prepared) {
    if (!dev || !op || !out_prepared) return VELRI_ERR_INVALID;
    *out_prepared = nullptr;
    velri_status st = velri_op_validate(op);
    struct velri_prepared_op plan;
    if (st == VELRI_OK) st = velri_vk_resolve_op_pipes(dev, op, &plan);
    if (st != VELRI_OK) return st;

    if (plan.is_custom) {
        st = vk_activate_and_compile_pipes(dev, nullptr, 0U, nullptr, 0U);
        if (st != VELRI_OK) return st;
        size_t psize = 0U;
        const velri_ext_spirv_provider_v1 *prov = (const velri_ext_spirv_provider_v1 *)
            velri_ext_op_find_provider(op->ext_op, VELRI_EXT_ABI_SPIRV_BDA_V1, &psize);
        velri_ext_spirv_caps caps;
        velri_vk_fill_ext_spirv_caps(dev, &caps);
        uint32_t compiled = 0U;
        if (!prov || psize != sizeof(*prov)) return VELRI_ERR_UNSUPPORTED;
        plan.ext_prov = prov;
        for (uint32_t i = 0U; i < prov->num_shaders; ++i) {
            const velri_ext_spirv_shader *sh = &prov->shaders[i];
            if ((caps.caps_mask & sh->req_caps) != sh->req_caps) continue;
            VkPipeline pipe = velri_vk_get_ext_pipe(dev, sh);
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
            plan.ext_pipes[i] = pipe;
            compiled++;
        }
        if (compiled == 0U ||
            ((plan.custom_builtin_mask & VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W) != 0U &&
             !velri_vk_get_pipe(dev, PIPE_GEMM_F32X_F16W))) {
            return VELRI_ERR_UNSUPPORTED;
        }
    } else {
        int batch_ids[48];
        size_t n_batch = 0U;
        const int req[3] = {plan.pipe_id, plan.alt_pipe_id, plan.reduce_pipe_id};
        for (size_t i = 0U; i < 3U; ++i) {
            if (req[i] >= 0) batch_ids[n_batch++] = req[i];
        }
        collect_optional_op_pipes(dev, op, &plan, batch_ids, &n_batch);
        st = vk_activate_and_compile_pipes(dev, req, 3U, batch_ids, n_batch);
        if (st != VELRI_OK) return st;
        if (plan.short_w8a8) {
            plan.short_w8a8 = (velri_vk_get_pipe(dev, PIPE_GEMM_SHORT_W8A8) != VK_NULL_HANDLE);
        }
    }
    return vk_commit_prepared_plan(dev, &plan, out_prepared);
}

velri_status velri_vk_query_region(const velri_backend_device *dev,
                                   const velri_resolved_region *reg) {
    if (!dev || !reg) return VELRI_ERR_INVALID;
    velri_status st = velri_region_validate(reg);
    if (st != VELRI_OK) return st;
    struct velri_prepared_op plan;
    return velri_vk_resolve_region_pipes(dev, reg, &plan);
}

velri_status velri_vk_prepare_region(velri_backend_device *dev, const velri_resolved_region *reg,
                                     velri_prepared_op **out_prepared) {
    if (!dev || !reg || !out_prepared) return VELRI_ERR_INVALID;
    *out_prepared = nullptr;
    velri_status st = velri_region_validate(reg);
    struct velri_prepared_op plan;
    if (st == VELRI_OK) st = velri_vk_resolve_region_pipes(dev, reg, &plan);
    if (st != VELRI_OK) return st;

    int batch_ids[48];
    size_t n_batch = 0U;
    const int req[7] = {
        plan.pipe_id,
        plan.alt_pipe_id,
        plan.stage2_decode_pipe_id,
        plan.stage2_quant_pipe_id,
        plan.stage2_prefill_pipe_id,
        plan.stage2_splitkv_pipe_id,
        plan.stage3_splitkv_reduce_pipe_id,
    };
    for (size_t i = 0U; i < 7U; ++i) {
        if (req[i] >= 0) batch_ids[n_batch++] = req[i];
    }
    collect_optional_region_pipes(dev, reg, &plan, batch_ids, &n_batch);
    st = vk_activate_and_compile_pipes(dev, req, 7U, batch_ids, n_batch);
    if (st != VELRI_OK) return st;
    return vk_commit_prepared_plan(dev, &plan, out_prepared);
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
        if (dev->prepared_arg_slab_bytes >= prepared->arg_slab_bytes) {
            dev->prepared_arg_slab_bytes -= prepared->arg_slab_bytes;
        } else {
            dev->prepared_arg_slab_bytes = 0U;
        }
        if (dev->live_prepared_ops == 0U) {
            dev->prepared_paged_arg_bytes = 0U;
        }
        velri_os_mutex_unlock(dev->mtx);
    }
    free(prepared);
}
