#define VK_NO_PROTOTYPES

#include "bench_decode.h"
#include "os.h"
#include "reference.h"
#include "test_graph_helpers.h"
#include "velri_lib/velri_lib.h"
#include "velri_vk_abi.h"
#include "velri_vk_ceilings.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

/*
 * Vulkan Hardware Ceiling & Batched Kernel Roofline Benchmark.
 * Uses `velri_vk_ceilings.h` (benchmark-only SPIR-V shaders) for physical ceiling calibration
 * and runs production kernels through the public `VelriLib` batched `velri_slot` API.
 */

static void check_ok(velri_status st, const char *ctx) {
    if (st != VELRI_OK) {
        fprintf(stderr, "ERROR (%s): velri_status=%d\n", ctx, (int)st);
        exit(1);
    }
}

static void *xalloc(size_t bytes) {
    size_t sz = bytes ? ((bytes + 63U) & ~(size_t)63U) : 64U;
    void *p = velri_os_aligned_alloc(64U, sz);
    if (!p) {
        fprintf(stderr, "FATAL: aligned alloc failed\n");
        exit(1);
    }
    memset(p, 0, sz);
    return p;
}

typedef struct {
    uint64_t src, dst;
    uint32_t count_vec4, pad;
} ceil_bw_args;

typedef struct {
    uint64_t sink;
    uint32_t iters;
    float seed;
} ceil_comp_args;

typedef struct {
    double bw_copy_gbps;
    double bw_read_gbps;
    double fma_f32_tflops;
    double cm_f16_tflops;
    double cm_bf16_tflops;
    double cm_i8_tops;
} vk_ceilings;

static bool has_vk_ext(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return true;
    }
    return false;
}

/* Minimal standalone Vulkan timestamp runner for hardware ceiling calibration only. */
static vk_ceilings measure_vk_ceilings(void) {
    static const char *const k_vk_libs[] = {
#if defined(_WIN32)
        "vulkan-1.dll",
#elif defined(__APPLE__)
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "libMoltenVK.dylib",
#else
        "libvulkan.so.1",
        "libvulkan.so",
#endif
        nullptr,
    };
    vk_ceilings out = {0};
    velri_os_lib *dl = velri_os_dlopen(k_vk_libs);
    if (!dl) return out;

    PFN_vkGetInstanceProcAddr gipa = nullptr;
    void *sym = velri_os_dlsym(dl, "vkGetInstanceProcAddr");
    if (!sym) { velri_os_dlclose(dl); return out; }
    memcpy(&gipa, &sym, sizeof(gipa));

    PFN_vkCreateInstance pCreateInst = nullptr;
    PFN_vkVoidFunction fn = gipa(VK_NULL_HANDLE, "vkCreateInstance");
    memcpy(&pCreateInst, &fn, sizeof(pCreateInst));
    if (!pCreateInst) { velri_os_dlclose(dl); return out; }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "velri-bench-vk",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    if (pCreateInst(&ici, nullptr, &inst) != VK_SUCCESS) { velri_os_dlclose(dl); return out; }

#define LD_I(N) PFN_##N N = nullptr; do { PFN_vkVoidFunction _f = gipa(inst, #N); memcpy(&N, &_f, sizeof(N)); } while (0)
    LD_I(vkDestroyInstance);
    LD_I(vkEnumeratePhysicalDevices);
    LD_I(vkEnumerateDeviceExtensionProperties);
    LD_I(vkGetPhysicalDeviceProperties2);
    LD_I(vkGetPhysicalDeviceFeatures2);
    LD_I(vkGetPhysicalDeviceMemoryProperties);
    LD_I(vkGetPhysicalDeviceQueueFamilyProperties);
    LD_I(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    LD_I(vkCreateDevice);
    LD_I(vkGetDeviceProcAddr);
#undef LD_I

    uint32_t nd = 0U;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    if (nd == 0U) { vkDestroyInstance(inst, nullptr); velri_os_dlclose(dl); return out; }
    VkPhysicalDevice *pds = (VkPhysicalDevice *)calloc(nd, sizeof(*pds));
    if (!pds) { vkDestroyInstance(inst, nullptr); velri_os_dlclose(dl); return out; }
    if (vkEnumeratePhysicalDevices(inst, &nd, pds) != VK_SUCCESS) {
        free(pds);
        vkDestroyInstance(inst, nullptr);
        velri_os_dlclose(dl);
        return out;
    }

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qf = UINT32_MAX;
    uint32_t sg_size = 0U;
    uint32_t sel_min_sg = 0U, sel_max_sg = 0U, sel_max_wg_sg = 0U;
    VkShaderStageFlags sel_req_sg_stages = 0U;
    float ts_period = 0.0f;
    for (uint32_t i = 0U; i < nd; ++i) {
        VkPhysicalDeviceVulkan13Properties p13 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
        };
        VkPhysicalDeviceSubgroupProperties sgp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            .pNext = &p13,
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sgp,
        };
        vkGetPhysicalDeviceProperties2(pds[i], &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_3) continue;
        if (p2.properties.limits.maxComputeWorkGroupInvocations < 256U) continue;
        const VkSubgroupFeatureFlags req_sg =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if (sgp.subgroupSize == 0U || !(sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
            (sgp.supportedOperations & req_sg) != req_sg) {
            continue;
        }
        VkPhysicalDeviceVulkan12Features chk12 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        };
        VkPhysicalDeviceFeatures2 chk2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &chk12,
        };
        vkGetPhysicalDeviceFeatures2(pds[i], &chk2);
        if (!chk2.features.shaderInt64 || !chk12.scalarBlockLayout || !chk12.vulkanMemoryModel ||
            !chk12.vulkanMemoryModelDeviceScope || !chk12.bufferDeviceAddress) {
            continue;
        }
        uint32_t nq = 0U;
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &nq, nullptr);
        if (nq == 0U) continue;
        VkQueueFamilyProperties *qps = (VkQueueFamilyProperties *)calloc(nq, sizeof(*qps));
        if (!qps) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &nq, qps);
        for (uint32_t q = 0U; q < nq; ++q) {
            if ((qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && qps[q].timestampValidBits > 0U) {
                phys = pds[i];
                qf = q;
                sg_size = sgp.subgroupSize;
                sel_min_sg = p13.minSubgroupSize;
                sel_max_sg = p13.maxSubgroupSize;
                sel_max_wg_sg = p13.maxComputeWorkgroupSubgroups;
                sel_req_sg_stages = p13.requiredSubgroupSizeStages;
                ts_period = p2.properties.limits.timestampPeriod;
                break;
            }
        }
        free(qps);
        if (phys == pds[i] && p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
    }
    free(pds);
    if (!phys || ts_period <= 0.0f) {
        vkDestroyInstance(inst, nullptr);
        velri_os_dlclose(dl);
        return out;
    }

    uint32_t nexts = 0U;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &nexts, nullptr);
    VkExtensionProperties *exts =
        (VkExtensionProperties *)calloc(nexts ? nexts : 1U, sizeof(*exts));
    if (exts && nexts > 0U) {
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &nexts, exts);
    }
    bool ext_cm = exts && has_vk_ext(exts, nexts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    bool ext_bf16 = exts && has_vk_ext(exts, nexts, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    VkPhysicalDeviceShaderBfloat16FeaturesKHR q_bf16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
    };
#else
    bool ext_bf16 = false;
#endif
    free(exts);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR q_cm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    };
    VkPhysicalDeviceVulkan13Features q13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features q12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &q13,
    };
    VkPhysicalDeviceVulkan11Features q11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &q12,
    };
    void **tail_q = &q13.pNext;
    if (ext_cm) {
        *tail_q = &q_cm;
        tail_q = &q_cm.pNext;
    }
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    if (ext_bf16) {
        *tail_q = &q_bf16;
    }
#else
    (void)ext_bf16;
    (void)tail_q;
#endif
    VkPhysicalDeviceFeatures2 q2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &q11,
    };
    vkGetPhysicalDeviceFeatures2(phys, &q2);

    bool has_sg_ctrl = (q13.subgroupSizeControl == VK_TRUE &&
                        (sel_req_sg_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U);
    bool force_cm_sg32 = (sg_size != 32U && has_sg_ctrl && sel_min_sg <= 32U && sel_max_sg >= 32U &&
                          (sel_max_wg_sg == 0U || (uint64_t)sel_max_wg_sg * 32ULL >= 256ULL));
    bool cm_full_sg = (force_cm_sg32 && q13.computeFullSubgroups == VK_TRUE);
    uint32_t cm_sg_size = force_cm_sg32 ? 32U : sg_size;

    bool has_cm_f16 = false, has_cm_bf16 = false, has_cm_i8 = false;
    if (ext_cm && q_cm.cooperativeMatrix == VK_TRUE &&
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR &&
        cm_sg_size > 0U && (256U % cm_sg_size) == 0U) {
        uint32_t ncm = 0U;
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &ncm, nullptr);
        VkCooperativeMatrixPropertiesKHR *cm_props =
            (VkCooperativeMatrixPropertiesKHR *)calloc(ncm ? ncm : 1U, sizeof(*cm_props));
        if (cm_props && ncm > 0U) {
            for (uint32_t i = 0U; i < ncm; ++i) {
                cm_props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &ncm, cm_props);
            for (uint32_t i = 0U; i < ncm; ++i) {
                const VkCooperativeMatrixPropertiesKHR *p = &cm_props[i];
                if (p->scope != VK_SCOPE_SUBGROUP_KHR || p->saturatingAccumulation) continue;
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 16U &&
                    p->AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    p->BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    q2.features.shaderInt16 && q11.storageBuffer16BitAccess && q12.shaderFloat16) {
                    has_cm_f16 = true;
                }
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 16U &&
                    p->AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                    p->BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                    p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    ext_bf16 && q_bf16.shaderBFloat16Type == VK_TRUE &&
                    q_bf16.shaderBFloat16CooperativeMatrix == VK_TRUE) {
                    has_cm_bf16 = true;
                }
#endif
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 32U &&
                    p->AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p->BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p->CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    q12.shaderInt8 && q12.storageBuffer8BitAccess) {
                    has_cm_i8 = true;
                }
            }
        }
        free(cm_props);
    }

    const char *en_exts[4];
    uint32_t n_en_exts = 0U;
    bool enable_cm = has_cm_f16 || has_cm_bf16 || has_cm_i8;
    if (enable_cm) en_exts[n_en_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    if (has_cm_bf16) en_exts[n_en_exts++] = VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME;
    VkPhysicalDeviceShaderBfloat16FeaturesKHR en_bf16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
        .shaderBFloat16Type = has_cm_bf16 ? VK_TRUE : VK_FALSE,
        .shaderBFloat16CooperativeMatrix = has_cm_bf16 ? VK_TRUE : VK_FALSE,
    };
    void *bf16_next = has_cm_bf16 ? (void *)&en_bf16 : nullptr;
#else
    void *bf16_next = nullptr;
#endif
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = bf16_next,
        .cooperativeMatrix = enable_cm ? VK_TRUE : VK_FALSE,
    };

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = enable_cm ? (void *)&en_cm : bf16_next,
        .subgroupSizeControl = has_sg_ctrl ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups = cm_full_sg ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &en13,
        .storageBuffer8BitAccess = q12.storageBuffer8BitAccess,
        .shaderFloat16 = q12.shaderFloat16,
        .shaderInt8 = q12.shaderInt8,
        .scalarBlockLayout = VK_TRUE,
        .vulkanMemoryModel = VK_TRUE,
        .vulkanMemoryModelDeviceScope = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = q11.storageBuffer16BitAccess,
    };
    VkPhysicalDeviceFeatures2 en2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &en11,
        .features = {
            .shaderInt16 = q2.features.shaderInt16,
            .shaderInt64 = q2.features.shaderInt64,
        },
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf,
        .queueCount = 1U, .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &en2,
        .queueCreateInfoCount = 1U, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = n_en_exts, .ppEnabledExtensionNames = en_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
        vkDestroyInstance(inst, nullptr);
        velri_os_dlclose(dl);
        return out;
    }

#define LD_D(N) PFN_##N N = nullptr; do { PFN_vkVoidFunction _f = vkGetDeviceProcAddr(dev, #N); memcpy(&N, &_f, sizeof(N)); } while (0)
    LD_D(vkDestroyDevice); LD_D(vkGetDeviceQueue); LD_D(vkCreateCommandPool); LD_D(vkDestroyCommandPool);
    LD_D(vkAllocateCommandBuffers); LD_D(vkResetCommandBuffer); LD_D(vkBeginCommandBuffer);
    LD_D(vkEndCommandBuffer); LD_D(vkQueueSubmit); LD_D(vkCreateFence); LD_D(vkDestroyFence);
    LD_D(vkWaitForFences); LD_D(vkResetFences); LD_D(vkCreateQueryPool); LD_D(vkDestroyQueryPool);
    LD_D(vkGetQueryPoolResults); LD_D(vkCreateBuffer); LD_D(vkDestroyBuffer);
    LD_D(vkGetBufferMemoryRequirements); LD_D(vkAllocateMemory); LD_D(vkFreeMemory);
    LD_D(vkBindBufferMemory); LD_D(vkGetBufferDeviceAddress); LD_D(vkCreateShaderModule);
    LD_D(vkDestroyShaderModule); LD_D(vkCreatePipelineLayout); LD_D(vkDestroyPipelineLayout);
    LD_D(vkCreateComputePipelines); LD_D(vkDestroyPipeline); LD_D(vkCmdBindPipeline);
    LD_D(vkCmdPushConstants); LD_D(vkCmdDispatch); LD_D(vkCmdPipelineBarrier);
    LD_D(vkCmdFillBuffer); LD_D(vkCmdResetQueryPool); LD_D(vkCmdWriteTimestamp);
#undef LD_D

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qf, 0U, &q);
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qp = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qf};
    bool setup_ok = (vkCreateCommandPool(dev, &cpci, nullptr, &cp) == VK_SUCCESS);
    if (setup_ok) {
        VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1U};
        setup_ok = (vkAllocateCommandBuffers(dev, &cbai, &cb) == VK_SUCCESS);
    }
    if (setup_ok) {
        VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        setup_ok = (vkCreateFence(dev, &fci, nullptr, &fence) == VK_SUCCESS);
    }
    if (setup_ok) {
        VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2U};
        setup_ok = (vkCreateQueryPool(dev, &qpci, nullptr, &qp) == VK_SUCCESS);
    }
    if (setup_ok) {
        VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128U};
        VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1U, .pPushConstantRanges = &pcr};
        setup_ok = (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS);
    }

    /* Measure Copy BW + Read-Only BW (256 MiB) + F32 FMA + CoopMat F16 / BF16 / INT8 Peaks */
    size_t bw_bytes = 256U * 1024U * 1024U;
    VkBuffer bufs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mems[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceAddress bdas[2] = {0, 0};
    for (int i = 0; setup_ok && i < 2; ++i) {
        VkBufferCreateInfo bci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bw_bytes,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateBuffer(dev, &bci, nullptr, &bufs[i]) == VK_SUCCESS) {
            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(dev, bufs[i], &mr);
            uint32_t mt = UINT32_MAX;
            for (uint32_t t = 0U; t < mp.memoryTypeCount; ++t) {
                if ((mr.memoryTypeBits & (1U << t)) && (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mt = t; break; }
            }
            VkMemoryAllocateFlagsInfo afi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
            VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &afi, .allocationSize = mr.size, .memoryTypeIndex = mt};
            if (mt != UINT32_MAX && vkAllocateMemory(dev, &mai, nullptr, &mems[i]) == VK_SUCCESS &&
                vkBindBufferMemory(dev, bufs[i], mems[i], 0U) == VK_SUCCESS) {
                VkBufferDeviceAddressInfo bai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = bufs[i]};
                bdas[i] = vkGetBufferDeviceAddress(dev, &bai);
            }
        }
    }

    if (setup_ok && bdas[0] && bdas[1]) {
        const uint32_t *codes[6] = {
            spv_vk_ceiling_bw_f32x4,
            spv_vk_ceiling_bw_read_f32x4,
            spv_vk_ceiling_fma_f32,
            spv_vk_ceiling_coopmat_f16,
            spv_vk_ceiling_coopmat_bf16,
            spv_vk_ceiling_coopmat_i8,
        };
        const size_t sizes[6] = {
            spv_vk_ceiling_bw_f32x4_bytes,
            spv_vk_ceiling_bw_read_f32x4_bytes,
            spv_vk_ceiling_fma_f32_bytes,
            spv_vk_ceiling_coopmat_f16_bytes,
            spv_vk_ceiling_coopmat_bf16_bytes,
            spv_vk_ceiling_coopmat_i8_bytes,
        };
        const bool enabled[6] = {true, true, true, has_cm_f16, has_cm_bf16, has_cm_i8};
        VkPipeline pipes[6] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                               VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        for (int i = 0; i < 6; ++i) {
            if (!enabled[i]) continue;
            VkShaderModule sm = VK_NULL_HANDLE;
            VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizes[i], .pCode = codes[i]};
            if (vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci = {
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                    .requiredSubgroupSize = 32U,
                };
                bool pin_sg32 = (i >= 3 && force_cm_sg32);
                VkPipelineShaderStageCreateFlags sflags =
                    (pin_sg32 && cm_full_sg) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0U;
                VkComputePipelineCreateInfo pci = {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .stage = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .pNext = pin_sg32 ? (const void *)&sg_ci : nullptr,
                        .flags = sflags,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = sm,
                        .pName = "main",
                    },
                    .layout = pl,
                };
                if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1U, &pci, nullptr, &pipes[i]) != VK_SUCCESS) {
                    pipes[i] = VK_NULL_HANDLE;
                }
                vkDestroyShaderModule(dev, sm, nullptr);
            }
        }

        VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VkMemoryBarrier mbar = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1U, .pCommandBuffers = &cb};

        /* Commit pages */
        vkResetCommandBuffer(cb, 0U);
        vkBeginCommandBuffer(cb, &bi);
        vkCmdFillBuffer(cb, bufs[0], 0U, bw_bytes, 0x3F800000U);
        vkCmdFillBuffer(cb, bufs[1], 0U, bw_bytes, 0U);
        vkEndCommandBuffer(cb);
        vkResetFences(dev, 1U, &fence);
        vkQueueSubmit(q, 1U, &si, fence);
        vkWaitForFences(dev, 1U, &fence, VK_TRUE, UINT64_MAX);

        for (int k = 0; k < 6; ++k) {
            if (!pipes[k]) continue;
            uint32_t iters = (k < 2) ? 20U : 5U;
            uint32_t gx = (k == 0) ? (uint32_t)((bw_bytes / 16U + 1023U) / 1024U)
                                   : ((k == 1) ? 2048U : 4096U);
            ceil_bw_args ba = {.src = bdas[0], .dst = bdas[1], .count_vec4 = (uint32_t)(bw_bytes / 16U)};
            ceil_comp_args ca = {
                .sink = bdas[1],
                .iters = (k == 2) ? 2000U : 1000U,
                .seed = (k == 5) ? 3.0f : 0.5f,
            };
            const void *pc = (k < 2) ? (const void *)&ba : (const void *)&ca;
            uint32_t pcsz = (k < 2) ? (uint32_t)sizeof(ba) : (uint32_t)sizeof(ca);

            /* Warmup pass to lock boost clocks before timestamped measurement. */
            vkResetCommandBuffer(cb, 0U);
            vkBeginCommandBuffer(cb, &bi);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[k]);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, pcsz, pc);
            for (uint32_t w = 0U; w < 2U; ++w) {
                vkCmdDispatch(cb, gx, 1U, 1U);
                if (w + 1U < 2U) {
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &mbar, 0U, nullptr, 0U, nullptr);
                }
            }
            vkEndCommandBuffer(cb);
            vkResetFences(dev, 1U, &fence);
            vkQueueSubmit(q, 1U, &si, fence);
            vkWaitForFences(dev, 1U, &fence, VK_TRUE, UINT64_MAX);

            double best_val = 0.0;
            for (int sample = 0; sample < 2; ++sample) {
                vkResetCommandBuffer(cb, 0U);
                vkBeginCommandBuffer(cb, &bi);
                vkCmdResetQueryPool(cb, qp, 0U, 2U);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0U);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[k]);
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0U, pcsz, pc);
                for (uint32_t it = 0U; it < iters; ++it) {
                    vkCmdDispatch(cb, gx, 1U, 1U);
                    if (it + 1U < iters) {
                        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &mbar, 0U, nullptr, 0U, nullptr);
                    }
                }
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1U);
                vkEndCommandBuffer(cb);
                vkResetFences(dev, 1U, &fence);
                vkQueueSubmit(q, 1U, &si, fence);
                vkWaitForFences(dev, 1U, &fence, VK_TRUE, UINT64_MAX);

                uint64_t ts[2] = {0, 0};
                if (vkGetQueryPoolResults(dev, qp, 0U, 2U, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS && ts[1] > ts[0]) {
                    double sec = ((double)(ts[1] - ts[0]) * (double)ts_period * 1e-9) / (double)iters;
                    double val = 0.0;
                    if (k == 0) {
                        val = (2.0 * (double)bw_bytes) / sec / 1e9;
                    } else if (k == 1) {
                        val = (double)bw_bytes / sec / 1e9;
                    } else if (k == 2) {
                        val = ((double)gx * 256.0 * (double)ca.iters * 512.0) / sec / 1e12;
                    } else {
                        double warps = (double)gx * (256.0 / (double)cm_sg_size);
                        double ops_per_mma = (k == 5) ? 16384.0 : 8192.0;
                        val = (warps * (double)ca.iters * 8.0 * ops_per_mma) / sec / 1e12;
                    }
                    if (val > best_val) best_val = val;
                }
            }
            if (k == 0) out.bw_copy_gbps = best_val;
            else if (k == 1) out.bw_read_gbps = best_val;
            else if (k == 2) out.fma_f32_tflops = best_val;
            else if (k == 3) out.cm_f16_tflops = best_val;
            else if (k == 4) out.cm_bf16_tflops = best_val;
            else if (k == 5) out.cm_i8_tops = best_val;
            vkDestroyPipeline(dev, pipes[k], nullptr);
        }
    }

    for (int i = 0; i < 2; ++i) {
        if (bufs[i]) vkDestroyBuffer(dev, bufs[i], nullptr);
        if (mems[i]) vkFreeMemory(dev, mems[i], nullptr);
    }
    if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
    if (qp) vkDestroyQueryPool(dev, qp, nullptr);
    if (fence) vkDestroyFence(dev, fence, nullptr);
    if (cp) vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    velri_os_dlclose(dl);
    return out;
}

static int compare_times(const void *left, const void *right) {
    double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

/* Benchmark a Vulkan Linear op via batched `velri_slot` (resident WEIGHT + STATE, 0 PCIe traffic). */
static double bench_vk_linear_ms(velri_context *ctx, velri_device_id dev, velri_linear_desc d,
                                 size_t rows, size_t m, size_t k, uint32_t batch_reps, size_t weights) {
    size_t xb = velri_dtype_bytes(d.x_dtype);
    size_t wb = velri_dtype_bytes(d.w_dtype);
    size_t yb = velri_dtype_bytes(d.y_dtype);

    velri_graph *g = nullptr;
    check_ok(velri_graph_create(&g), "g");
    velri_storage_id sx = 0U, sy = 0U, sxs = 0U, sws = 0U;
    velri_storage_id sw[32];
    velri_view_id vw[32];
    if (!weights || weights > sizeof(sw) / sizeof(sw[0]) || batch_reps % weights) abort();
    velri_storage_desc dx = {
        .kind = VELRI_STORAGE_WEIGHT, .dtype = d.x_dtype, .byte_size = rows * k * xb,
        .align = 256U, .device_id = dev,
    };
    velri_storage_desc dw = {
        .kind = VELRI_STORAGE_WEIGHT, .dtype = d.w_dtype, .byte_size = m * k * wb,
        .align = 256U, .device_id = dev,
    };
    velri_storage_desc dy = {
        .kind = VELRI_STORAGE_STATE, .dtype = d.y_dtype, .byte_size = rows * m * yb,
        .align = 256U, .device_id = dev,
    };
    check_ok(velri_graph_add_storage(g, &dx, &sx), "sx");
    check_ok(velri_graph_add_storage(g, &dy, &sy), "sy");
    if (d.has_x_scale) {
        velri_storage_desc dxs = {
            .kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
            .byte_size = rows * sizeof(float), .align = 256U, .device_id = dev,
        };
        check_ok(velri_graph_add_storage(g, &dxs, &sxs), "sxs");
    }
    if (d.has_w_scale) {
        velri_storage_desc dws = {
            .kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
            .byte_size = m * sizeof(float), .align = 256U, .device_id = dev,
        };
        check_ok(velri_graph_add_storage(g, &dws, &sws), "sws");
    }

    size_t xd[2] = {rows, k}, wd[2] = {m, k}, yd[2] = {rows, m}, xsd[1] = {rows}, wsd[1] = {m};
    velri_tensor_view vxt, vwt, vyt, vxst, vwst;
    velri_view_id vx = 0U, vy = 0U, vxs = VELRI_INVALID_ID, vws = VELRI_INVALID_ID;
    check_ok(velri_tensor_view_contiguous(sx, d.x_dtype, 2U, xd, 0U, &vxt), "vx");
    check_ok(velri_tensor_view_contiguous(sy, d.y_dtype, 2U, yd, 0U, &vyt), "vy");
    check_ok(velri_graph_add_view(g, &vxt, &vx), "avx");
    for (size_t i = 0U; i < weights; ++i) {
        check_ok(velri_graph_add_storage(g, &dw, &sw[i]), "sw");
        check_ok(velri_tensor_view_contiguous(sw[i], d.w_dtype, 2U, wd, 0U, &vwt), "vw");
        check_ok(velri_graph_add_view(g, &vwt, &vw[i]), "avw");
    }
    check_ok(velri_graph_add_view(g, &vyt, &vy), "avy");
    if (d.has_x_scale) {
        check_ok(velri_tensor_view_contiguous(sxs, VELRI_DTYPE_F32, 1U, xsd, 0U, &vxst), "vxs");
        check_ok(velri_graph_add_view(g, &vxst, &vxs), "avxs");
    }
    if (d.has_w_scale) {
        check_ok(velri_tensor_view_contiguous(sws, VELRI_DTYPE_F32, 1U, wsd, 0U, &vwst), "vws");
        check_ok(velri_graph_add_view(g, &vwst, &vws), "avws");
    }

    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
        .inputs = {vx, VELRI_INVALID_ID, VELRI_INVALID_ID, vxs, vws}, .outputs = {vy},
        .attr.linear.desc = d,
    };
    for (uint32_t i = 0U; i < batch_reps; ++i) {
        op.inputs[1] = vw[i % weights];
        check_ok(velri_graph_add_op(g, &op, dev, nullptr), "add op");
    }

    velri_plan *plan = nullptr;
    velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
    if (pst == VELRI_ERR_UNSUPPORTED) {
        velri_graph_destroy(g);
        return -1.0;
    }
    check_ok(pst, "prep");

    uint64_t rng = 0xD0000001ULL;
    void *hx = xalloc(rows * k * xb);
    void *hw = xalloc(m * k * wb);
    float *hxs = d.has_x_scale ? (float *)xalloc(rows * sizeof(float)) : nullptr;
    float *hws = d.has_w_scale ? (float *)xalloc(m * sizeof(float)) : nullptr;
    velri_test_fill_dtype(d.x_dtype, hx, rows * k, &rng, 0.5f);
    velri_test_fill_dtype(d.w_dtype, hw, m * k, &rng, 0.5f);
    if (hxs) velri_test_fill_dtype(VELRI_DTYPE_F32, hxs, rows, &rng, 0.02f);
    if (hws) velri_test_fill_dtype(VELRI_DTYPE_F32, hws, m, &rng, 0.02f);

    check_ok(velri_plan_bind_weight_host(plan, sx, hx, rows * k * xb), "bx");
    for (size_t i = 0U; i < weights; ++i)
        check_ok(velri_plan_bind_weight_host(plan, sw[i], hw, m * k * wb), "bw");
    if (hxs) check_ok(velri_plan_bind_weight_host(plan, sxs, hxs, rows * sizeof(float)), "bxs");
    if (hws) check_ok(velri_plan_bind_weight_host(plan, sws, hws, m * sizeof(float)), "bws");

    velri_slot *slot = nullptr;
    check_ok(velri_slot_create(plan, &slot), "slot");
    // Sustain GPU clocks and amortize queue submission over multiple graph replays.
    uint64_t warm = velri_os_monotonic_ns();
    do {
        check_ok(velri_slot_run(slot, nullptr, nullptr), "warmup");
    } while (velri_os_monotonic_ns() - warm < 180000000U);
    double times[5];
    for (size_t s = 0U; s < 5U; ++s) {
        uint64_t start = velri_os_monotonic_ns(), elapsed;
        size_t count = 0U;
        do {
            check_ok(velri_slot_run(slot, nullptr, nullptr), "run");
            ++count;
            elapsed = velri_os_monotonic_ns() - start;
        } while (elapsed < 100000000U);
        times[s] = (double)elapsed * 1e-6 / (double)(count * batch_reps);
    }
    qsort(times, 5U, sizeof(*times), compare_times);

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    velri_os_aligned_free(hx); velri_os_aligned_free(hw);
    velri_os_aligned_free(hxs); velri_os_aligned_free(hws);
    return times[2];
}

static uint64_t splitkv_next_rng(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static float splitkv_rand_f32(uint64_t *state, float scale) {
    return ((float)(int32_t)(splitkv_next_rng(state) >> 40U) / 8388608.0f) * scale;
}

static uint16_t splitkv_f32_to_f16(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16U) & 0x8000U;
    int32_t e = (int32_t)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t m = u & 0x007FFFFFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10U) | (m >> 13U));
}

static void splitkv_init_rope(float *cos_tbl, float *sin_tbl, uint32_t max_ctx, uint32_t hd) {
    uint32_t half = hd / 2U;
    for (uint32_t pos = 0U; pos < max_ctx; ++pos) {
        for (uint32_t i = 0U; i < half; ++i) {
            double freq = 1.0 / pow(10000.0, (2.0 * (double)i) / (double)hd);
            double ang = (double)pos * freq;
            cos_tbl[(size_t)pos * half + i] = (float)cos(ang);
            sin_tbl[(size_t)pos * half + i] = (float)sin(ang);
        }
    }
}

static double bench_slot_kv_ms(velri_slot *slot, uint32_t kv_len, bool expect_capture,
                               int min_warmup_ms, int runs, int steps_per_run,
                               double *out_min, double *out_max) {
    int32_t best = -1;
    velri_step_params sp = {
        .pos_offset_override = kv_len - 1U,
        .has_pos_offset = true,
        .seq_len_override = 1U,
        .has_seq_len = true,
        .kv_len_override = kv_len - 1U,
        .has_kv_len = true,
        .output_argmax_out = &best,
    };
    uint64_t wt0 = velri_os_monotonic_ns();
    int wcount = 0;
    while (wcount < 20 || (double)(velri_os_monotonic_ns() - wt0) * 1e-6 < (double)min_warmup_ms) {
        check_ok(velri_slot_run(slot, &sp, nullptr), "splitkv warmup");
        wcount++;
    }
    uint64_t replays = velri_slot_last_run_graph_replays(slot);
    if ((expect_capture && replays == 0U) || (!expect_capture && replays != 0U)) {
        fprintf(stderr, "ERROR: expected capture=%d, got graph_replays=%llu\n",
                (int)expect_capture, (unsigned long long)replays);
        exit(1);
    }

    double samples[32];
    if (runs > 32) runs = 32;
    for (int r = 0; r < runs; ++r) {
        uint64_t t0 = velri_os_monotonic_ns();
        for (int s = 0; s < steps_per_run; ++s) {
            check_ok(velri_slot_run(slot, &sp, nullptr), "splitkv timed");
        }
        uint64_t t1 = velri_os_monotonic_ns();
        samples[r] = (double)(t1 - t0) * 1e-6 / (double)steps_per_run;
    }
    qsort(samples, (size_t)runs, sizeof(double), compare_times);
    if (out_min) *out_min = samples[0];
    if (out_max) *out_max = samples[runs - 1];
    return samples[runs / 2];
}

static void bench_sdpa_case(velri_context *ctx, velri_device_id vk_dev, const char *name,
                            uint32_t nh, uint32_t nkvh, uint32_t hd, bool f16_kv, uint32_t n_layers,
                            const uint32_t *kvs, size_t n_kvs, bool run_uncap, bool run_cap) {
    enum { MAX_CTX = 8192 };
    velri_graph *g = nullptr;
    check_ok(velri_graph_create(&g), "sdpa graph");
    velri_builder *b = nullptr;
    check_ok(velri_b_create(g, vk_dev, vk_dev, &b), "sdpa builder");

    const size_t dq[2] = {1U, (size_t)nh * hd};
    const size_t dkv_in[2] = {1U, (size_t)nkvh * hd};
    const size_t dkv_c[3] = {MAX_CTX, nkvh, hd};
    velri_dtype kv_dt = f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;

    velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
    velri_tensor ki = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor vi = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    const velri_sdpa_params spec = {
        .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = hd, .head_dim_v = hd, .causal = true,
    };

    velri_tensor cur_q = q;
    velri_storage_id *kc_sids = (velri_storage_id *)calloc(n_layers, sizeof(velri_storage_id));
    velri_storage_id *vc_sids = (velri_storage_id *)calloc(n_layers, sizeof(velri_storage_id));
    if (!kc_sids || !vc_sids) { fprintf(stderr, "OOM\n"); exit(1); }

    for (uint32_t L = 0U; L < n_layers; ++L) {
        velri_tensor kc =
            velri_b_state_ex(b, 1000ULL + (uint64_t)L * 2ULL, kv_dt, 3U, dkv_c, 0U);
        velri_tensor vc =
            velri_b_state_ex(b, 1001ULL + (uint64_t)L * 2ULL, kv_dt, 3U, dkv_c, 0U);
        kc_sids[L] = kc.storage_id;
        vc_sids[L] = vc.storage_id;
        cur_q = velri_region_sdpa(b, cur_q, ki, vi, kc, vc, &spec);
    }

    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, dq);
    velri_op_desc copy_op = {
        .kind = VELRI_OP_VEC_AXPBY,
        .inputs = {cur_q.view_id, cur_q.view_id},
        .num_inputs = 2U,
        .outputs = {out.view_id},
        .num_outputs = 1U,
        .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    check_ok(velri_graph_add_op(g, &copy_op, vk_dev, nullptr), "sdpa copy");
    check_ok(velri_b_status(b), "sdpa build");
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    check_ok(velri_plan_prepare(ctx, g, nullptr, &plan), "sdpa prepare");

    velri_slot *slot_uncap = nullptr;
    velri_slot *slot_cap = nullptr;
    check_ok(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slot_uncap), "sdpa slot u");
    check_ok(velri_slot_create_shared_state(plan, slot_uncap, &slot_cap), "sdpa slot c");

    const size_t q_elems = (size_t)nh * hd;
    const size_t kv_in_elems = (size_t)nkvh * hd;
    const size_t kv_cache_elems = (size_t)MAX_CTX * nkvh * hd;
    const size_t kv_cache_bytes = kv_cache_elems * (f16_kv ? sizeof(uint16_t) : sizeof(float));

    float *hq = (float *)xalloc(q_elems * sizeof(float));
    float *hki = (float *)xalloc(kv_in_elems * sizeof(float));
    float *hvi = (float *)xalloc(kv_in_elems * sizeof(float));
    float *hout = (float *)xalloc(q_elems * sizeof(float));
    void *hkc = xalloc(kv_cache_bytes);
    void *hvc = xalloc(kv_cache_bytes);

    uint64_t rng = 0x1122334455667788ULL + nh * 17ULL + nkvh;
    for (size_t i = 0U; i < q_elems; ++i) hq[i] = splitkv_rand_f32(&rng, 0.25f);
    for (size_t i = 0U; i < kv_in_elems; ++i) {
        hki[i] = splitkv_rand_f32(&rng, 0.25f);
        hvi[i] = splitkv_rand_f32(&rng, 0.25f);
    }
    if (f16_kv) {
        uint16_t *pk = (uint16_t *)hkc, *pv = (uint16_t *)hvc;
        for (size_t i = 0U; i < kv_cache_elems; ++i) {
            pk[i] = splitkv_f32_to_f16(splitkv_rand_f32(&rng, 0.25f));
            pv[i] = splitkv_f32_to_f16(splitkv_rand_f32(&rng, 0.25f));
        }
    } else {
        float *pk = (float *)hkc, *pv = (float *)hvc;
        for (size_t i = 0U; i < kv_cache_elems; ++i) {
            pk[i] = splitkv_rand_f32(&rng, 0.25f);
            pv[i] = splitkv_rand_f32(&rng, 0.25f);
        }
    }

    for (uint32_t L = 0U; L < n_layers; ++L) {
        check_ok(velri_slot_bind_host(slot_uncap, kc_sids[L], hkc, kv_cache_bytes), "bind kc");
        check_ok(velri_slot_bind_host(slot_uncap, vc_sids[L], hvc, kv_cache_bytes), "bind vc");
        check_ok(velri_slot_sync_state_from_host(slot_uncap, kc_sids[L]), "sync kc");
        check_ok(velri_slot_sync_state_from_host(slot_uncap, vc_sids[L]), "sync vc");
    }

    check_ok(velri_slot_bind_host(slot_uncap, q.storage_id, hq, q_elems * sizeof(float)), "q u");
    check_ok(velri_slot_bind_host(slot_uncap, ki.storage_id, hki, kv_in_elems * sizeof(float)), "k u");
    check_ok(velri_slot_bind_host(slot_uncap, vi.storage_id, hvi, kv_in_elems * sizeof(float)), "v u");
    check_ok(velri_slot_bind_host(slot_uncap, out.storage_id, hout, q_elems * sizeof(float)), "o u");

    check_ok(velri_slot_bind_host(slot_cap, q.storage_id, hq, q_elems * sizeof(float)), "q c");
    check_ok(velri_slot_bind_host(slot_cap, ki.storage_id, hki, kv_in_elems * sizeof(float)), "k c");
    check_ok(velri_slot_bind_host(slot_cap, vi.storage_id, hvi, kv_in_elems * sizeof(float)), "v c");
    check_ok(velri_slot_bind_host(slot_cap, out.storage_id, hout, q_elems * sizeof(float)), "o c");

    for (size_t ki_idx = 0U; ki_idx < n_kvs; ++ki_idx) {
        double mn = 0.0, mx = 0.0;
        if (run_uncap) {
            double u_ms = bench_slot_kv_ms(slot_uncap, kvs[ki_idx], false, 300, 11, 40, &mn, &mx);
            printf("RESULT,%s,uncaptured,%u,%.4f,%.4f,%.4f\n", name, kvs[ki_idx], u_ms, mn, mx);
        }
        if (run_cap) {
            double c_ms = bench_slot_kv_ms(slot_cap, kvs[ki_idx], true, 300, 11, 40, &mn, &mx);
            printf("RESULT,%s,captured,%u,%.4f,%.4f,%.4f\n", name, kvs[ki_idx], c_ms, mn, mx);
        }
        fflush(stdout);
    }

    velri_os_aligned_free(hvc); velri_os_aligned_free(hkc); velri_os_aligned_free(hout);
    velri_os_aligned_free(hvi); velri_os_aligned_free(hki); velri_os_aligned_free(hq);
    free(vc_sids); free(kc_sids);
    velri_slot_destroy(slot_cap);
    velri_slot_destroy(slot_uncap);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void bench_w8_llm_case(velri_context *ctx, velri_device_id vk_dev, const char *name,
                              uint32_t nh, uint32_t nkvh, uint32_t hd, bool f16_kv,
                              uint32_t n_layers, const uint32_t *kvs, size_t n_kvs,
                              bool run_uncap, bool run_cap) {
    enum { MAX_CTX = 8192, VOCAB = 2048 };
    const uint32_t dim = nh * hd;
    const uint32_t ff = dim * 2U;

    velri_graph *g = nullptr;
    check_ok(velri_graph_create(&g), "w8 graph");
    vtest_w8_graph_cfg wcfg = {
        .vocab = VOCAB, .dim = dim, .ff = ff,
        .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
        .max_ctx = MAX_CTX, .n_layers = n_layers, .f16_kv = f16_kv,
    };
    vtest_w8_graph_io gio;
    check_ok(vtest_build_w8_decode_graph(g, vk_dev, &wcfg, &gio), "w8 build");

    velri_plan *plan = nullptr;
    check_ok(velri_plan_prepare(ctx, g, nullptr, &plan), "w8 prepare");

    uint64_t rng = 0xCAFE0001ULL + nh * 31ULL + nkvh;
    void **wbufs = (void **)calloc(gio.weights.count, sizeof(void *));
    if (!wbufs) { fprintf(stderr, "OOM\n"); exit(1); }
    for (uint32_t w = 0U; w < gio.weights.count; ++w) {
        const vtest_tensor_rec *e = &gio.weights.items[w];
        size_t elems = vtest_rec_elems(e);
        size_t bytes = vtest_rec_bytes(e);
        wbufs[w] = xalloc(bytes);
        if (e->dtype == VELRI_DTYPE_I8) {
            int8_t *p = (int8_t *)wbufs[w];
            for (size_t k = 0U; k < elems; ++k) {
                p[k] = (int8_t)((int32_t)(splitkv_next_rng(&rng) % 127ULL) - 63);
            }
        } else if (e->role == VTEST_ROLE_ROPE_COS || e->role == VTEST_ROLE_ROPE_SIN) {
            float *ct = (float *)xalloc(bytes), *st = (float *)xalloc(bytes);
            splitkv_init_rope(ct, st, MAX_CTX, hd);
            memcpy(wbufs[w], e->role == VTEST_ROLE_ROPE_COS ? ct : st, bytes);
            velri_os_aligned_free(ct); velri_os_aligned_free(st);
        } else if (e->role == VTEST_ROLE_WEIGHT_SCALE) {
            float *p = (float *)wbufs[w];
            float sc = 1.0f / (64.0f * sqrtf((float)dim));
            for (size_t k = 0U; k < elems; ++k) p[k] = sc;
        } else if (e->role == VTEST_ROLE_NORM_WEIGHT) {
            float *p = (float *)wbufs[w];
            for (size_t k = 0U; k < elems; ++k) p[k] = 1.0f + splitkv_rand_f32(&rng, 0.05f);
        } else {
            float *p = (float *)wbufs[w];
            for (size_t k = 0U; k < elems; ++k) p[k] = splitkv_rand_f32(&rng, 0.25f);
        }
        check_ok(velri_plan_bind_weight_host(plan, e->storage_id, wbufs[w], bytes), "bind w");
    }

    velri_slot *slot_uncap = nullptr;
    velri_slot *slot_cap = nullptr;
    check_ok(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slot_uncap), "w8 slot u");
    check_ok(velri_slot_create_shared_state(plan, slot_uncap, &slot_cap), "w8 slot c");

    for (uint32_t s = 0U; s < gio.states.count; ++s) {
        const vtest_tensor_rec *e = &gio.states.items[s];
        size_t elems = vtest_rec_elems(e);
        size_t bytes = vtest_rec_bytes(e);
        void *sb = xalloc(bytes);
        if (e->dtype == VELRI_DTYPE_F16) {
            uint16_t *p = (uint16_t *)sb;
            for (size_t k = 0U; k < elems; ++k) {
                p[k] = splitkv_f32_to_f16(splitkv_rand_f32(&rng, 0.25f));
            }
        } else {
            float *p = (float *)sb;
            for (size_t k = 0U; k < elems; ++k) p[k] = splitkv_rand_f32(&rng, 0.25f);
        }
        check_ok(velri_slot_bind_host(slot_uncap, e->storage_id, sb, bytes), "bind s");
        check_ok(velri_slot_sync_state_from_host(slot_uncap, e->storage_id), "sync s");
        velri_os_aligned_free(sb);
    }

    int32_t tok = 7;
    float logits[VOCAB] = {0};
    check_ok(velri_slot_bind_host(slot_uncap, gio.token_ids_in, &tok, sizeof(tok)), "tok u");
    check_ok(velri_slot_bind_host(slot_uncap, gio.logits_out, logits, sizeof(logits)), "log u");
    check_ok(velri_slot_bind_host(slot_cap, gio.token_ids_in, &tok, sizeof(tok)), "tok c");
    check_ok(velri_slot_bind_host(slot_cap, gio.logits_out, logits, sizeof(logits)), "log c");

    for (size_t ki_idx = 0U; ki_idx < n_kvs; ++ki_idx) {
        double mn = 0.0, mx = 0.0;
        if (run_uncap) {
            double u_ms = bench_slot_kv_ms(slot_uncap, kvs[ki_idx], false, 300, 11, 40, &mn, &mx);
            printf("RESULT,%s,uncaptured,%u,%.4f,%.4f,%.4f\n", name, kvs[ki_idx], u_ms, mn, mx);
        }
        if (run_cap) {
            double c_ms = bench_slot_kv_ms(slot_cap, kvs[ki_idx], true, 300, 11, 40, &mn, &mx);
            printf("RESULT,%s,captured,%u,%.4f,%.4f,%.4f\n", name, kvs[ki_idx], c_ms, mn, mx);
        }
        fflush(stdout);
    }

    velri_slot_destroy(slot_cap);
    velri_slot_destroy(slot_uncap);
    velri_plan_destroy(plan);
    for (uint32_t w = 0U; w < gio.weights.count; ++w) velri_os_aligned_free(wbufs[w]);
    free(wbufs);
    vtest_list_destroy(&gio.states);
    vtest_list_destroy(&gio.weights);
    velri_graph_destroy(g);
}

static int run_splitkv_suite(velri_context *ctx, velri_device_id vk_dev, bool w8_short_mode,
                             const char *filter) {
    static const uint32_t k_long_kvs[] = {2048U, 8192U};
    static const uint32_t k_short_kvs[] = {128U, 200U, 400U, 600U, 1024U};
    const uint32_t *kvs = w8_short_mode ? k_short_kvs : k_long_kvs;
    const size_t n_kvs =
        w8_short_mode ? (sizeof(k_short_kvs) / sizeof(k_short_kvs[0]))
                      : (sizeof(k_long_kvs) / sizeof(k_long_kvs[0]));

    if (!filter) printf("case,mode,kv_len,median_ms,min_ms,max_ms\n");
    if (!w8_short_mode) {
        static const struct {
            const char *name;
            uint32_t nh, nkvh, hd, n_layers;
            bool f16_kv;
        } k_sdpa[] = {
            {"sdpa16-gqa1-nh32-f16", 32U, 32U, 128U, 16U, true},
            {"sdpa16-gqa1-nh32-f32", 32U, 32U, 128U, 16U, false},
            {"sdpa16-gqa4-nh32-f16", 32U,  8U, 128U, 16U, true},
            {"sdpa16-gqa4-nh32-f32", 32U,  8U, 128U, 16U, false},
            {"sdpa16-gqa4-nh64-f16", 64U, 16U, 128U, 16U, true},
            {"sdpa16-gqa4-nh64-f32", 64U, 16U, 128U, 16U, false},
        };
        for (size_t i = 0U; i < sizeof(k_sdpa) / sizeof(k_sdpa[0]); ++i) {
            if (!filter || strcmp(filter, k_sdpa[i].name) == 0) {
                bench_sdpa_case(ctx, vk_dev, k_sdpa[i].name, k_sdpa[i].nh, k_sdpa[i].nkvh,
                                k_sdpa[i].hd, k_sdpa[i].f16_kv, k_sdpa[i].n_layers, kvs, n_kvs,
                                true, true);
            }
        }
    }

    static const struct {
        const char *name;
        uint32_t nh, nkvh, hd, n_layers;
        bool f16_kv;
        bool short_only;
    } k_w8[] = {
        {"w8llm4-gqa1-nh32-f16",     32U, 32U, 128U, 4U, true,  false},
        {"w8llm4-gqa1-nh32-f32",     32U, 32U, 128U, 4U, false, false},
        {"w8llm4-gqa2-nh32-f16",     32U, 16U, 128U, 4U, true,  false},
        {"w8llm4-gqa2-nh32-f32",     32U, 16U, 128U, 4U, false, false},
        {"w8llm4-gqa4-nh32-f16",     32U,  8U, 128U, 4U, true,  false},
        {"w8llm4-gqa4-nh32-f32",     32U,  8U, 128U, 4U, false, false},
        {"w8llm4-gqa1-nh32-d64-f16", 32U, 32U,  64U, 4U, true,  true},
        {"w8llm4-gqa1-nh32-d64-f32", 32U, 32U,  64U, 4U, false, true},
        {"w8llm4-gqa2-nh32-d64-f16", 32U, 16U,  64U, 4U, true,  true},
        {"w8llm4-gqa2-nh32-d64-f32", 32U, 16U,  64U, 4U, false, true},
        {"w8llm4-gqa4-nh32-d64-f16", 32U,  8U,  64U, 4U, true,  true},
        {"w8llm4-gqa4-nh32-d64-f32", 32U,  8U,  64U, 4U, false, true},
    };
    for (size_t i = 0U; i < sizeof(k_w8) / sizeof(k_w8[0]); ++i) {
        if (!w8_short_mode && k_w8[i].short_only && !filter) continue;
        if (!filter || strcmp(filter, k_w8[i].name) == 0) {
            bench_w8_llm_case(ctx, vk_dev, k_w8[i].name, k_w8[i].nh, k_w8[i].nkvh, k_w8[i].hd,
                              k_w8[i].f16_kv, k_w8[i].n_layers, kvs, n_kvs, !w8_short_mode, true);
        }
    }
    return 0;
}

static int run_prefill_ab_suite(void);

int main(int argc, char **argv) {
    bool decode = argc == 2 && strcmp(argv[1], "--decode") == 0;
    bool splitkv = (argc == 2 || argc == 3) && strcmp(argv[1], "--splitkv") == 0;
    bool w8_decode = (argc == 2 || argc == 3) && strcmp(argv[1], "--w8-decode") == 0;
    bool prefill_ab = argc == 2 && strcmp(argv[1], "--prefill-ab") == 0;
    const char *filter = ((splitkv || w8_decode) && argc == 3) ? argv[2] : nullptr;
    if (argc != 1 && !decode && !splitkv && !w8_decode && !prefill_ab) {
        fprintf(stderr, "usage: %s [--decode | --splitkv [case] | --w8-decode [case] | --prefill-ab]\n",
                argv[0]);
        return 2;
    }
    if (prefill_ab) {
        return run_prefill_ab_suite();
    }
    const char *backends[1] = {"vulkan"};
    velri_context_config cfg = {
        .enabled_backends = backends,
        .num_enabled_backends = 1U,
    };
    velri_context *ctx = nullptr;
    check_ok(velri_context_create(&cfg, &ctx), "ctx");

    velri_device_id vk_dev = 0U;
    if (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) != VELRI_OK) {
        fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        velri_context_destroy(ctx);
        return (decode || splitkv || w8_decode) ? 1 : 0;
    }

    if (splitkv || w8_decode) {
        int rc = run_splitkv_suite(ctx, vk_dev, w8_decode, filter);
        velri_context_destroy(ctx);
        return rc;
    }

    struct {
        const char *name;
        velri_linear_desc desc;
    } modes[] = {
        {"F32", velri_desc_f32()},
        {"F16->F32", velri_desc_f16(VELRI_DTYPE_F32)},
        {"BF16->F32", velri_desc_bf16(VELRI_DTYPE_F32)},
        {"W8A8->F32", velri_desc_w8a8_f32()},
    };

    if (decode) {
        decode_csv_header();
        for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
            for (size_t j = 0; j < sizeof(decode_shapes) / sizeof(decode_shapes[0]); ++j) {
                size_t weights = decode_shapes[j].stream ? 3U : 1U;
                uint32_t reps = decode_shapes[j].stream ? 9U : 8U;
                double ms = bench_vk_linear_ms(ctx, vk_dev, modes[i].desc, decode_shapes[j].rows,
                                               decode_shapes[j].m, decode_shapes[j].k, reps, weights);
                if (ms > 0.0) decode_csv_row(modes[i].name, modes[i].desc, j, weights, ms);
                else fprintf(stderr, "unsupported: %s at %zu rows\n", modes[i].name, decode_shapes[j].rows);
            }
        }
        velri_context_destroy(ctx);
        return 0;
    }

    velri_device_caps caps;
    check_ok(velri_context_device_caps(ctx, vk_dev, &caps), "caps");
    printf("Velri-lib Vulkan Roofline Benchmark — %s (UMA=%d, VRAM=%.1f GiB)\n",
           caps.device_name, (int)caps.is_uma, (double)caps.mem_total_bytes / (1024.0 * 1024.0 * 1024.0));

    vk_ceilings ceil = measure_vk_ceilings();
    printf("\n=== Measured GPU Physical Ceilings ===\n");
    printf("  VRAM Read-Only BW (256 MiB) : %7.1f GB/s\n", ceil.bw_read_gbps);
    printf("  VRAM Copy BW (256->256 MiB) : %7.1f GB/s\n", ceil.bw_copy_gbps);
    printf("  FP32 FMA Peak               : %7.2f TFLOPS\n", ceil.fma_f32_tflops);
    if (ceil.cm_f16_tflops > 0.0)
        printf("  CoopMat F16 Peak            : %7.2f TFLOPS\n", ceil.cm_f16_tflops);
    else
        printf("  CoopMat F16 Peak            :     n/a\n");
    if (ceil.cm_bf16_tflops > 0.0)
        printf("  CoopMat BF16 Peak           : %7.2f TFLOPS\n", ceil.cm_bf16_tflops);
    else
        printf("  CoopMat BF16 Peak           :     n/a\n");
    if (ceil.cm_i8_tops > 0.0)
        printf("  CoopMat INT8 Peak           : %7.2f TOPS\n", ceil.cm_i8_tops);
    else
        printf("  CoopMat INT8 Peak           :     n/a\n");

    static const struct {
        size_t m, k;
        const char *tag;
    } gemv_shapes[] = {
        {14336U, 4096U, "Llama MLP"},
        {1600U, 1600U, "GPT-2-XL Attn"},
        {1600U, 6400U, "GPT-2-XL MLP"},
    };
    for (size_t gi = 0U; gi < sizeof(gemv_shapes) / sizeof(gemv_shapes[0]); ++gi) {
        size_t gm = gemv_shapes[gi].m, gk = gemv_shapes[gi].k;
        printf("\n=== Vulkan GEMV (rows=1, M=%zu, K=%zu, %s) ===\n", gm, gk, gemv_shapes[gi].tag);
        printf("%-11s | %8s | %11s | %10s\n", "Mode", "Time ms", "Eff GB/s", "%Meas Read");
        printf("------------+----------+-------------+-----------\n");
        for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
            velri_linear_desc d = modes[i].desc;
            size_t w_bytes = gm * gk * velri_dtype_bytes(d.w_dtype);
            size_t weights = (96U * 1024U * 1024U + w_bytes - 1U) / w_bytes;
            if (weights < 3U) weights = 3U;
            if (weights > 32U) weights = 32U;
            uint32_t reps = (uint32_t)(((15U + weights - 1U) / weights) * weights);
            double ms = bench_vk_linear_ms(ctx, vk_dev, d, 1U, gm, gk, reps, weights);
            if (ms <= 0.0) continue;
            double bytes = (double)linear_logical_bytes(d, 1U, gm, gk);
            double gbps = bytes / (ms * 1e-3) / 1e9;
            printf("%-11s | %8.4f | %6.1f GB/s | %9.1f%%\n", modes[i].name, ms, gbps,
                   ceil.bw_read_gbps > 0.0 ? 100.0 * gbps / ceil.bw_read_gbps : 0.0);
        }
    }

    const double silicon_peaks[4] = {
        ceil.fma_f32_tflops,
        ceil.cm_f16_tflops,
        ceil.cm_bf16_tflops,
        ceil.cm_i8_tops,
    };
    const char *const silicon_refs[4] = {
        "FP32 FMA",
        "CoopMat F16",
        "CoopMat BF16",
        "CoopMat INT8",
    };
    double peak_gemm[4] = {0.0, 0.0, 0.0, 0.0};

    printf("\n=== Vulkan GEMM Peak Reference (rows=2048, M=2048, K=2048) ===\n");
    printf("%-11s | %8s | %13s | %8s | %s\n", "Mode", "Time ms", "Throughput", "%Silicon", "Reference");
    printf("------------+----------+---------------+----------+-------------\n");
    double ref_ops = 2.0 * 2048.0 * 2048.0 * 2048.0;
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        velri_linear_desc d = modes[i].desc;
        double ms = bench_vk_linear_ms(ctx, vk_dev, d, 2048U, 2048U, 2048U, 8U, 1U);
        if (ms <= 0.0) continue;
        double tops = ref_ops / (ms * 1e-3) / 1e12;
        peak_gemm[i] = tops;
        printf("%-11s | %8.3f | %6.2f %-6s | ", modes[i].name, ms, tops,
               d.x_dtype == VELRI_DTYPE_I8 ? "TOPS" : "TFLOPS");
        if (silicon_peaks[i] > 0.0) {
            printf("%7.1f%% | %s\n", 100.0 * tops / silicon_peaks[i], silicon_refs[i]);
        } else {
            printf("     n/a | %s\n", silicon_refs[i]);
        }
    }

    static const size_t prefill_shapes[3][3] = {
        {128U, 4096U, 4096U},
        {512U, 4096U, 4096U},
        {512U, 14336U, 4096U},
    };
    for (size_t si = 0U; si < sizeof(prefill_shapes) / sizeof(prefill_shapes[0]); ++si) {
        size_t pr = prefill_shapes[si][0], pm = prefill_shapes[si][1], pk = prefill_shapes[si][2];
        printf("\n=== Vulkan LLM Prefill GEMM (rows=%zu, M=%zu, K=%zu) ===\n", pr, pm, pk);
        printf("%-11s | %8s | %13s | %9s | %8s\n",
               "Mode", "Time ms", "Throughput", "%PeakGEMM", "%Silicon");
        printf("------------+----------+---------------+-----------+---------\n");
        double ops = 2.0 * (double)pr * (double)pm * (double)pk;
        for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
            velri_linear_desc d = modes[i].desc;
            double ms = bench_vk_linear_ms(ctx, vk_dev, d, pr, pm, pk, 8U, 1U);
            if (ms <= 0.0) continue;
            double tops = ops / (ms * 1e-3) / 1e12;
            printf("%-11s | %8.3f | %6.2f %-6s | ", modes[i].name, ms, tops,
                   d.x_dtype == VELRI_DTYPE_I8 ? "TOPS" : "TFLOPS");
            if (peak_gemm[i] > 0.0) printf("%8.1f%% | ", 100.0 * tops / peak_gemm[i]);
            else printf("      n/a | ");
            if (silicon_peaks[i] > 0.0) printf("%7.1f%%\n", 100.0 * tops / silicon_peaks[i]);
            else printf("     n/a\n");
        }
    }

    velri_context_destroy(ctx);
    return 0;
}

/* ---- A3/X4 Prefill A/B Harness: Scalar Flash vs Fallback (`attention_prefill`) ---- */

typedef struct {
    PFN_vkCreateQueryPool vkCreateQueryPool;
    PFN_vkDestroyQueryPool vkDestroyQueryPool;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp;
    VkQueryPool qpool;
    double ts_period_ns;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
} prefill_ab_timer;

static bool prefill_ab_timer_init(velri_backend_device *dev, prefill_ab_timer *t) {
    memset(t, 0, sizeof(*t));
    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_init_cmd_slot(dev, &t->cmd_pool, &t->cmd, &t->fence);
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) return false;

    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &p2);
    uint32_t nq = 0U;
    dev->inst.vkGetPhysicalDeviceQueueFamilyProperties(dev->phys, &nq, nullptr);
    VkQueueFamilyProperties *qps = (VkQueueFamilyProperties *)calloc(nq ? nq : 1U, sizeof(*qps));
    uint32_t ts_bits = 0U;
    if (qps) {
        dev->inst.vkGetPhysicalDeviceQueueFamilyProperties(dev->phys, &nq, qps);
        if (dev->queue_family < nq) ts_bits = qps[dev->queue_family].timestampValidBits;
        free(qps);
    }

    if (ts_bits > 0U && p2.properties.limits.timestampPeriod > 0.0f) {
#define LOAD_QFN(N)                                                                                \
    do {                                                                                           \
        PFN_vkVoidFunction _f = dev->inst.vkGetDeviceProcAddr(dev->device, #N);                    \
        memcpy(&t->N, &_f, sizeof(t->N));                                                          \
    } while (0)
        LOAD_QFN(vkCreateQueryPool);
        LOAD_QFN(vkDestroyQueryPool);
        LOAD_QFN(vkGetQueryPoolResults);
        LOAD_QFN(vkCmdResetQueryPool);
        LOAD_QFN(vkCmdWriteTimestamp);
#undef LOAD_QFN
        if (t->vkCreateQueryPool && t->vkDestroyQueryPool && t->vkGetQueryPoolResults &&
            t->vkCmdResetQueryPool && t->vkCmdWriteTimestamp) {
            VkQueryPoolCreateInfo qpci = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = 2U,
            };
            if (t->vkCreateQueryPool(dev->device, &qpci, nullptr, &t->qpool) == VK_SUCCESS) {
                t->ts_period_ns = (double)p2.properties.limits.timestampPeriod;
            }
        }
    }
    return true;
}

static void prefill_ab_timer_destroy(velri_backend_device *dev, prefill_ab_timer *t) {
    if (t->qpool && t->vkDestroyQueryPool) {
        t->vkDestroyQueryPool(dev->device, t->qpool, nullptr);
    }
    velri_os_mutex_lock(dev->mtx);
    if (t->fence) dev->vkDestroyFence(dev->device, t->fence, nullptr);
    if (t->cmd_pool) dev->vkDestroyCommandPool(dev->device, t->cmd_pool, nullptr);
    velri_os_mutex_unlock(dev->mtx);
}

static double prefill_ab_measure_us(velri_backend_device *dev, prefill_ab_timer *t, VkPipeline pipe,
                                    const vk_attention_args *aa, uint32_t gx, uint32_t gy,
                                    uint32_t reps) {
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    double samples[5];
    for (int iter = -2; iter < 5; ++iter) {
        velri_os_mutex_lock(dev->mtx);
        if (dev->vkResetFences(dev->device, 1U, &t->fence) != VK_SUCCESS ||
            dev->vkResetCommandBuffer(t->cmd, 0U) != VK_SUCCESS ||
            dev->vkBeginCommandBuffer(t->cmd, &bi) != VK_SUCCESS) {
            velri_os_mutex_unlock(dev->mtx);
            fprintf(stderr, "ERROR: failed to record prefill A/B command buffer\n");
            exit(1);
        }
        if (t->qpool) {
            t->vkCmdResetQueryPool(t->cmd, t->qpool, 0U, 2U);
            t->vkCmdWriteTimestamp(t->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, t->qpool, 0U);
        }
        dev->vkCmdBindPipeline(t->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        dev->vkCmdPushConstants(t->cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                                (uint32_t)sizeof(*aa), aa);
        for (uint32_t r = 0U; r < reps; ++r) {
            dev->vkCmdDispatch(t->cmd, gx, gy, 1U);
            if (r + 1U < reps) velri_vk_record_compute_barrier(dev, t->cmd);
        }
        if (t->qpool) {
            t->vkCmdWriteTimestamp(t->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t->qpool, 1U);
        }
        if (dev->vkEndCommandBuffer(t->cmd) != VK_SUCCESS) {
            velri_os_mutex_unlock(dev->mtx);
            fprintf(stderr, "ERROR: vkEndCommandBuffer failed\n");
            exit(1);
        }
        uint64_t t0 = velri_os_monotonic_ns();
        check_ok(velri_vk_submit_compute_locked(dev, t->cmd, t->fence), "prefill_ab submit");
        if (dev->vkWaitForFences(dev->device, 1U, &t->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            velri_os_mutex_unlock(dev->mtx);
            fprintf(stderr, "ERROR: vkWaitForFences failed\n");
            exit(1);
        }
        uint64_t t1 = velri_os_monotonic_ns();
        velri_os_mutex_unlock(dev->mtx);

        if (iter >= 0) {
            double us = (double)(t1 - t0) * 1e-3 / (double)reps;
            if (t->qpool) {
                uint64_t ts[2] = {0ULL, 0ULL};
                if (t->vkGetQueryPoolResults(dev->device, t->qpool, 0U, 2U, sizeof(ts), ts,
                                             sizeof(uint64_t),
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
                        VK_SUCCESS &&
                    ts[1] > ts[0]) {
                    us = ((double)(ts[1] - ts[0]) * t->ts_period_ns * 1e-3) / (double)reps;
                }
            }
            samples[iter] = us;
        }
    }
    qsort(samples, 5U, sizeof(double), compare_times);
    return samples[2];
}

typedef struct {
    uint32_t d, kv, nh, nkvh, t;
    bool f16;
    double fb_rounds[3];
    double fl_rounds[3];
    double fb_med;
    double fl_med;
    double diff_pct;
} prefill_ab_case;

static int run_prefill_ab_suite(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t count = 0U;
    check_ok(vt->enumerate_devices(&count), "vk enumerate");
    if (count == 0U) {
        fprintf(stderr, "No Vulkan 1.3 GPU found.\n");
        return 1;
    }
    velri_backend_device *dev = nullptr;
    check_ok(vt->open_device(0U, nullptr, 0U, &dev), "open vk 0");
    velri_os_mutex_lock(dev->mtx);
    check_ok(velri_vk_activate_locked(dev), "activate vk 0");
    velri_os_mutex_unlock(dev->mtx);

    const uint32_t flash_sg = velri_vk_flash_subgroup_size(dev);
    if (flash_sg == 0U) {
        fprintf(stderr, "Device %s has no supported flash subgroup size (16/32/64).\n",
                dev->caps.device_name);
        vt->close_device(dev);
        return 1;
    }

    VkPipeline p_fb_f32 = velri_vk_get_pipe(dev, PIPE_ATTENTION_PREFILL_F32);
    VkPipeline p_fl_f32 = velri_vk_get_pipe(dev, velri_vk_flash_pipe_id(dev, false));
    VkPipeline p_fb_f16 = (dev->caps_mask & VK_CAP_F16_KV)
                              ? velri_vk_get_pipe(dev, PIPE_ATTENTION_PREFILL_F16KV)
                              : VK_NULL_HANDLE;
    VkPipeline p_fl_f16 = (dev->caps_mask & VK_CAP_F16_KV)
                              ? velri_vk_get_pipe(dev, velri_vk_flash_pipe_id(dev, true))
                              : VK_NULL_HANDLE;
    if (!p_fb_f32 || !p_fl_f32) {
        fprintf(stderr, "Failed to compile F32 prefill/flash pipelines.\n");
        vt->close_device(dev);
        return 1;
    }

    prefill_ab_timer timer;
    if (!prefill_ab_timer_init(dev, &timer)) {
        fprintf(stderr, "Failed to initialize GPU timer.\n");
        vt->close_device(dev);
        return 1;
    }

    /* Sampled t set including both powers of two and non-multiples of Rows (3, 5, 31, 127). */
    static const uint32_t k_ts[] = {2U, 3U, 4U, 5U, 8U, 16U, 31U, 32U, 64U, 127U};
    static const uint32_t k_kvs[] = {512U, 4096U};
    static const uint32_t k_ds[] = {64U, 128U};
    static const uint32_t k_nkvhs[] = {32U, 8U}; /* GQA-1, GQA-4 with nh=32 */
    const uint32_t max_nh = 32U, max_d = 128U, max_t = 127U, max_kv = 4096U;
    const size_t q_bytes = (size_t)max_t * max_nh * max_d * sizeof(float);
    const size_t kv_f32_bytes = (size_t)max_kv * max_nh * max_d * sizeof(float);
    const size_t kv_f16_bytes = (size_t)max_kv * max_nh * max_d * sizeof(uint16_t);

    void *hq = xalloc(q_bytes);
    void *hk32 = xalloc(kv_f32_bytes);
    void *hv32 = xalloc(kv_f32_bytes);
    void *hk16 = xalloc(kv_f16_bytes);
    void *hv16 = xalloc(kv_f16_bytes);
    uint64_t rng = 0xA3F1A54000000001ULL;
    float *fq = (float *)hq, *fk32 = (float *)hk32, *fv32 = (float *)hv32;
    uint16_t *fk16 = (uint16_t *)hk16, *fv16 = (uint16_t *)hv16;
    for (size_t i = 0U; i < q_bytes / sizeof(float); ++i) fq[i] = splitkv_rand_f32(&rng, 0.25f);
    for (size_t i = 0U; i < kv_f32_bytes / sizeof(float); ++i) {
        float k = splitkv_rand_f32(&rng, 0.25f);
        float v = splitkv_rand_f32(&rng, 0.25f);
        fk32[i] = k;
        fv32[i] = v;
        fk16[i] = splitkv_f32_to_f16(k);
        fv16[i] = splitkv_f32_to_f16(v);
    }

    void *dq = nullptr, *dy = nullptr, *dk32 = nullptr, *dv32 = nullptr, *dk16 = nullptr, *dv16 = nullptr;
    check_ok(velri_vk_alloc(dev, q_bytes, 256U, VELRI_ARENA_WEIGHT, &dq), "alloc dq");
    check_ok(velri_vk_alloc(dev, q_bytes, 256U, VELRI_ARENA_STATE, &dy), "alloc dy");
    check_ok(velri_vk_alloc(dev, kv_f32_bytes, 256U, VELRI_ARENA_STATE, &dk32), "alloc dk32");
    check_ok(velri_vk_alloc(dev, kv_f32_bytes, 256U, VELRI_ARENA_STATE, &dv32), "alloc dv32");
    check_ok(velri_vk_alloc(dev, kv_f16_bytes, 256U, VELRI_ARENA_STATE, &dk16), "alloc dk16");
    check_ok(velri_vk_alloc(dev, kv_f16_bytes, 256U, VELRI_ARENA_STATE, &dv16), "alloc dv16");

    velri_buffer_binding bq = {.mem_handle = dq, .byte_size = q_bytes};
    velri_buffer_binding bk32 = {.mem_handle = dk32, .byte_size = kv_f32_bytes};
    velri_buffer_binding bv32 = {.mem_handle = dv32, .byte_size = kv_f32_bytes};
    velri_buffer_binding bk16 = {.mem_handle = dk16, .byte_size = kv_f16_bytes};
    velri_buffer_binding bv16 = {.mem_handle = dv16, .byte_size = kv_f16_bytes};
    check_ok(velri_vk_copy_from_ram(dev, &bq, hq, q_bytes), "upload q");
    check_ok(velri_vk_copy_from_ram(dev, &bk32, hk32, kv_f32_bytes), "upload k32");
    check_ok(velri_vk_copy_from_ram(dev, &bv32, hv32, kv_f32_bytes), "upload v32");
    check_ok(velri_vk_copy_from_ram(dev, &bk16, hk16, kv_f16_bytes), "upload k16");
    check_ok(velri_vk_copy_from_ram(dev, &bv16, hv16, kv_f16_bytes), "upload v16");

    const size_t n_ts = sizeof(k_ts) / sizeof(k_ts[0]);
    const size_t n_cases_max = n_ts * 2U * 2U * 2U * 2U;
    prefill_ab_case *cases = (prefill_ab_case *)calloc(n_cases_max, sizeof(*cases));
    if (!cases) {
        fprintf(stderr, "OOM\n");
        exit(1);
    }
    size_t n_cases = 0U;
    for (size_t ti = 0U; ti < n_ts; ++ti) {
        for (size_t di = 0U; di < 2U; ++di) {
            for (size_t ki = 0U; ki < 2U; ++ki) {
                for (size_t gi = 0U; gi < 2U; ++gi) {
                    for (int f16 = 0; f16 < 2; ++f16) {
                        if (f16 && (!p_fb_f16 || !p_fl_f16)) continue;
                        cases[n_cases++] = (prefill_ab_case){
                            .d = k_ds[di],
                            .kv = k_kvs[ki],
                            .nh = max_nh,
                            .nkvh = k_nkvhs[gi],
                            .t = k_ts[ti],
                            .f16 = (f16 != 0),
                        };
                    }
                }
            }
        }
    }

    /* 3 interleaved A/B rounds: R0 (fallback->flash), R1 (flash->fallback), R2 (fallback->flash). */
    for (int round = 0; round < 3; ++round) {
        const bool flash_first = (round == 1);
        for (size_t ci = 0U; ci < n_cases; ++ci) {
            prefill_ab_case *c = &cases[ci];
            const uint32_t reps = (c->kv == 512U && c->t <= 8U)
                                      ? 24U
                                      : ((c->kv == 512U && c->t <= 32U)
                                             ? 16U
                                             : ((c->t <= 16U) ? 10U : ((c->t <= 64U) ? 6U : 4U)));
            vk_attention_args aa = {
                .q = (uint64_t)((const vk_buf *)dq)->bda,
                .k_cache = (uint64_t)((const vk_buf *)(c->f16 ? dk16 : dk32))->bda,
                .v_cache = (uint64_t)((const vk_buf *)(c->f16 ? dv16 : dv32))->bda,
                .y = (uint64_t)((const vk_buf *)dy)->bda,
                .step_params = 0ULL,
                .rows = c->t,
                .n_heads = c->nh,
                .n_kv_heads = c->nkvh,
                .d_k = c->d,
                .d_v = c->d,
                .max_ctx = c->kv,
                .kv_pos = c->kv - c->t,
                .q_stride = c->nh * c->d,
                .o_stride = c->nh * c->d,
                .k_head_stride = c->d,
                .k_row_stride = c->nkvh * c->d,
                .v_head_stride = c->d,
                .v_row_stride = c->nkvh * c->d,
                .sliding_window = 0U,
                .causal = 1U,
                .scale = 1.0f / sqrtf((float)c->d),
                .value_slices = 0U,
                .k_new = 0ULL,
                .v_new = 0ULL,
            };
            VkPipeline p_fb = c->f16 ? p_fb_f16 : p_fb_f32;
            VkPipeline p_fl = c->f16 ? p_fl_f16 : p_fl_f32;
            const uint32_t rpw = (c->d == 128U) ? 2U : 4U;
            const uint32_t gx_fb = c->t;
            const uint32_t gx_fl = velri_div_ceil_u32(c->t, rpw);
            if (!flash_first) {
                c->fb_rounds[round] = prefill_ab_measure_us(dev, &timer, p_fb, &aa, gx_fb, c->nh, reps);
                c->fl_rounds[round] = prefill_ab_measure_us(dev, &timer, p_fl, &aa, gx_fl, c->nh, reps);
            } else {
                c->fl_rounds[round] = prefill_ab_measure_us(dev, &timer, p_fl, &aa, gx_fl, c->nh, reps);
                c->fb_rounds[round] = prefill_ab_measure_us(dev, &timer, p_fb, &aa, gx_fb, c->nh, reps);
            }
        }
    }

    printf("Velri-lib Vulkan Prefill A/B (scalar flash SG=%u vs attention_prefill fallback) — %s\n",
           flash_sg, dev->caps.device_name);
    printf("Timer: %s | Rounds: 3 interleaved (AB/BA/AB) | Sampled t in {2,3,4,5,8,16,31,32,64,127} | "
           "causal, kv_pos=kv-t, max_ctx=kv (note: on SG32 CoopMat GPUs, production selects KHR FA2 for t>=32)\n\n",
           timer.qpool ? "Vulkan GPU timestamps" : "host monotonic clock");

    printf("| t | D | kv | GQA | KV | fallback_us | flash_us | diff_pct |\n");
    printf("|---:|---:|---:|---:|---|---:|---:|---:|\n");

    double *all_diffs = (double *)calloc(n_cases, sizeof(double));
    size_t n_faster = 0U, n_within_2_5 = 0U;
    double min_diff = 1e9, max_diff = -1e9;
    size_t worst_idx = 0U;
    for (size_t ci = 0U; ci < n_cases; ++ci) {
        prefill_ab_case *c = &cases[ci];
        double fb3[3] = {c->fb_rounds[0], c->fb_rounds[1], c->fb_rounds[2]};
        double fl3[3] = {c->fl_rounds[0], c->fl_rounds[1], c->fl_rounds[2]};
        qsort(fb3, 3U, sizeof(double), compare_times);
        qsort(fl3, 3U, sizeof(double), compare_times);
        c->fb_med = fb3[1];
        c->fl_med = fl3[1];
        c->diff_pct = 100.0 * (c->fl_med - c->fb_med) / c->fb_med;
        all_diffs[ci] = c->diff_pct;
        if (c->diff_pct < 0.0) n_faster++;
        if (c->diff_pct <= 2.5) n_within_2_5++;
        if (c->diff_pct < min_diff) min_diff = c->diff_pct;
        if (c->diff_pct > max_diff) {
            max_diff = c->diff_pct;
            worst_idx = ci;
        }
        printf("| %u | %u | %u | %u | %s | %.2f | %.2f | %+.2f%% |\n",
               c->t, c->d, c->kv, c->nh / c->nkvh, c->f16 ? "F16" : "F32",
               c->fb_med, c->fl_med, c->diff_pct);
    }

    qsort(all_diffs, n_cases, sizeof(double), compare_times);
    double med_diff = all_diffs[n_cases / 2U];

    printf("\nPer-t summary (sampled t in {2,3,4,5,8,16,31,32,64,127}, negative = flash faster):\n");
    printf("| t | Cases | Faster | <= +2.5%% | Min diff | Median diff | Max diff | Worst case |\n");
    printf("|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for (size_t ti = 0U; ti < n_ts; ++ti) {
        double td[16];
        size_t tn = 0U, tf = 0U, tw = 0U, widx = 0U;
        double tmin = 1e9, tmax = -1e9;
        for (size_t ci = 0U; ci < n_cases; ++ci) {
            if (cases[ci].t != k_ts[ti]) continue;
            double d = cases[ci].diff_pct;
            td[tn++] = d;
            if (d < 0.0) tf++;
            if (d <= 2.5) tw++;
            if (d < tmin) tmin = d;
            if (d > tmax) { tmax = d; widx = ci; }
        }
        qsort(td, tn, sizeof(double), compare_times);
        const prefill_ab_case *wc = &cases[widx];
        printf("| %u | %zu | %zu/%zu | %zu/%zu | %+.2f%% | %+.2f%% | %+.2f%% | D=%u kv=%u GQA-%u %s (%.2f->%.2f us) |\n",
               k_ts[ti], tn, tf, tn, tw, tn, tmin, td[tn / 2U], tmax,
               wc->d, wc->kv, wc->nh / wc->nkvh, wc->f16 ? "F16" : "F32", wc->fb_med, wc->fl_med);
    }
    const prefill_ab_case *ow = &cases[worst_idx];
    printf("\nOverall (%zu sampled cases): min=%+.2f%%, median=%+.2f%%, max=%+.2f%% (t=%u D=%u kv=%u GQA-%u %s: %.2f->%.2f us), "
           "%zu/%zu faster, %zu/%zu <= +2.5%%\n",
           n_cases, min_diff, med_diff, max_diff, ow->t, ow->d, ow->kv, ow->nh / ow->nkvh,
           ow->f16 ? "F16" : "F32", ow->fb_med, ow->fl_med, n_faster, n_cases, n_within_2_5, n_cases);

    free(all_diffs);
    free(cases);
    velri_vk_free(dev, dv16); velri_vk_free(dev, dk16);
    velri_vk_free(dev, dv32); velri_vk_free(dev, dk32);
    velri_vk_free(dev, dy); velri_vk_free(dev, dq);
    velri_os_aligned_free(hv16); velri_os_aligned_free(hk16);
    velri_os_aligned_free(hv32); velri_os_aligned_free(hk32);
    velri_os_aligned_free(hq);
    prefill_ab_timer_destroy(dev, &timer);
    vt->close_device(dev);
    return 0;
}
