#include "backend.h"

#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan 1.3 Shared Refcounted Instance Loader, Physical/Logical Device Selection,
 * Capability Probing (including subgroupSizeControl & vendor CU count), and Lifecycle Management.
 */

static atomic_flag g_vk_inst_lock = ATOMIC_FLAG_INIT;
static vk_inst_loader g_vk_shared_inst;
static uint32_t g_vk_shared_inst_refs = 0U;

static void vk_inst_lock(void) {
    while (atomic_flag_test_and_set_explicit(&g_vk_inst_lock, memory_order_acquire)) {
    }
}

static void vk_inst_unlock(void) {
    atomic_flag_clear_explicit(&g_vk_inst_lock, memory_order_release);
}

static velri_os_lib *velri_vk_dlopen(void) {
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
    return velri_os_dlopen(k_vk_libs);
}

static bool has_ext(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0U; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

static void vk_inst_destroy_raw(vk_inst_loader *L) {
    if (L->instance && L->vkDestroyInstance) {
        L->vkDestroyInstance(L->instance, nullptr);
    }
    velri_os_dlclose(L->dl);
    memset(L, 0, sizeof(*L));
}

static velri_status vk_inst_init_raw(vk_inst_loader *L) {
    memset(L, 0, sizeof(*L));
    L->dl = velri_vk_dlopen();
    if (!L->dl) {
        return VELRI_ERR_UNSUPPORTED;
    }
    void *sym = velri_os_dlsym(L->dl, "vkGetInstanceProcAddr");
    if (!sym) {
        vk_inst_destroy_raw(L);
        return VELRI_ERR_UNSUPPORTED;
    }
    memcpy(&L->vkGetInstanceProcAddr, &sym, sizeof(L->vkGetInstanceProcAddr));

    PFN_vkVoidFunction p_ci = L->vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    memcpy(&L->vkCreateInstance, &p_ci, sizeof(L->vkCreateInstance));
    if (!L->vkCreateInstance) {
        vk_inst_destroy_raw(L);
        return VELRI_ERR_UNSUPPORTED;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "velri-lib",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "Velri",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (L->vkCreateInstance(&ci, nullptr, &L->instance) != VK_SUCCESS) {
        vk_inst_destroy_raw(L);
        return VELRI_ERR_UNSUPPORTED;
    }

    bool ok = true;
#define LOAD_REQ_INST(NAME)                                                      \
    do {                                                                         \
        PFN_vkVoidFunction _p = L->vkGetInstanceProcAddr(L->instance, #NAME);    \
        memcpy(&L->NAME, &_p, sizeof(L->NAME));                                  \
        if (!L->NAME) ok = false;                                                \
    } while (0);
    VK_INST_FUNCS(LOAD_REQ_INST)
#undef LOAD_REQ_INST
    if (!ok) {
        vk_inst_destroy_raw(L);
        return VELRI_ERR_UNSUPPORTED;
    }

    PFN_vkVoidFunction p_cm =
        L->vkGetInstanceProcAddr(L->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    memcpy(&L->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR, &p_cm,
           sizeof(L->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR));
    return VELRI_OK;
}

static velri_status vk_inst_acquire(vk_inst_loader *out) {
    memset(out, 0, sizeof(*out));
    vk_inst_lock();
    velri_status st = VELRI_OK;
    if (g_vk_shared_inst_refs == 0U) {
        st = vk_inst_init_raw(&g_vk_shared_inst);
    }
    if (st == VELRI_OK) {
        g_vk_shared_inst_refs++;
        *out = g_vk_shared_inst;
    }
    vk_inst_unlock();
    return st;
}

static void vk_inst_release(vk_inst_loader *L) {
    if (!L || !L->instance) {
        return;
    }
    vk_inst_lock();
    if (g_vk_shared_inst_refs > 0U) {
        g_vk_shared_inst_refs--;
        if (g_vk_shared_inst_refs == 0U) {
            vk_inst_destroy_raw(&g_vk_shared_inst);
        }
    }
    vk_inst_unlock();
    memset(L, 0, sizeof(*L));
}

typedef struct {
    VkPhysicalDevice phys;
    uint32_t queue_family;
    uint32_t xfer_queue_family;
    bool has_dedicated_xfer_queue;
    bool is_discrete;
} vk_eligible_phys;

static bool probe_phys_device(const vk_inst_loader *L, VkPhysicalDevice phys, uint32_t *out_qf,
                              uint32_t *out_xfer_qf, bool *out_has_xfer, bool *out_discrete) {
    VkPhysicalDeviceSubgroupProperties sg = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg,
    };
    L->vkGetPhysicalDeviceProperties2(phys, &p2);
    if (p2.properties.apiVersion < VK_API_VERSION_1_3) {
        return false;
    }
    if (p2.properties.limits.maxComputeWorkGroupInvocations < 256U) {
        return false;
    }
    VkSubgroupFeatureFlags req_sg = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                    VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if (sg.subgroupSize < 4U || sg.subgroupSize > 128U || !velri_is_pow2(sg.subgroupSize) ||
        !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        (sg.supportedOperations & req_sg) != req_sg) {
        return false;
    }

    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f12,
    };
    L->vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!f2.features.shaderInt64 || !f12.bufferDeviceAddress || !f12.vulkanMemoryModel ||
        !f12.vulkanMemoryModelDeviceScope || !f12.scalarBlockLayout ||
        !f12.timelineSemaphore || !f13.synchronization2) {
        return false;
    }

    uint32_t nqf = 0U;
    L->vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
    if (nqf == 0U) {
        return false;
    }
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(nqf, sizeof(*qfs));
    if (!qfs) {
        return false;
    }
    L->vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
    uint32_t qf = UINT32_MAX;
    uint32_t xqf = UINT32_MAX;
    for (uint32_t q = 0U; q < nqf; ++q) {
        VkQueueFlags fl = qfs[q].queueFlags;
        if (fl & VK_QUEUE_COMPUTE_BIT) {
            if (qf == UINT32_MAX || !(fl & VK_QUEUE_GRAPHICS_BIT)) {
                qf = q;
            }
        } else if ((fl & VK_QUEUE_TRANSFER_BIT) && !(fl & VK_QUEUE_GRAPHICS_BIT) &&
                   xqf == UINT32_MAX) {
            xqf = q;
        }
    }
    free(qfs);
    if (qf == UINT32_MAX) {
        return false;
    }

    *out_qf = qf;
    *out_has_xfer = (xqf != UINT32_MAX && xqf != qf);
    *out_xfer_qf = *out_has_xfer ? xqf : qf;
    *out_discrete = (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    return true;
}

static velri_status collect_eligible_devices(const vk_inst_loader *L, vk_eligible_phys **out_list,
                                             uint32_t *out_count) {
    *out_list = nullptr;
    *out_count = 0U;
    uint32_t ndev = 0U;
    if (L->vkEnumeratePhysicalDevices(L->instance, &ndev, nullptr) != VK_SUCCESS || ndev == 0U) {
        return VELRI_OK;
    }
    VkPhysicalDevice *raw = (VkPhysicalDevice *)calloc(ndev, sizeof(*raw));
    vk_eligible_phys *elig = (vk_eligible_phys *)calloc(ndev, sizeof(*elig));
    if (!raw || !elig) {
        free(raw);
        free(elig);
        return VELRI_ERR_NOMEM;
    }
    if (L->vkEnumeratePhysicalDevices(L->instance, &ndev, raw) != VK_SUCCESS) {
        free(raw);
        free(elig);
        return VELRI_OK;
    }

    uint32_t n = 0U;
    for (int pass = 0; pass < 2; ++pass) {
        bool want_discrete = (pass == 0);
        for (uint32_t i = 0U; i < ndev; ++i) {
            uint32_t qf = 0U, xqf = 0U;
            bool has_xfer = false, disc = false;
            if (probe_phys_device(L, raw[i], &qf, &xqf, &has_xfer, &disc) &&
                disc == want_discrete) {
                elig[n++] = (vk_eligible_phys){
                    .phys = raw[i],
                    .queue_family = qf,
                    .xfer_queue_family = xqf,
                    .has_dedicated_xfer_queue = has_xfer,
                    .is_discrete = disc,
                };
            }
        }
    }
    free(raw);
    if (n == 0U) {
        free(elig);
        return VELRI_OK;
    }
    *out_list = elig;
    *out_count = n;
    return VELRI_OK;
}

/* ---- 1. Registration ---- */

static velri_status velri_vk_enumerate_devices(uint32_t *out_count) {
    if (!out_count) {
        return VELRI_ERR_INVALID;
    }
    *out_count = 0U;
    vk_inst_loader L;
    if (vk_inst_acquire(&L) != VELRI_OK) {
        return VELRI_OK; /* No Vulkan runtime installed => 0 devices */
    }
    vk_eligible_phys *list = nullptr;
    uint32_t count = 0U;
    velri_status st = collect_eligible_devices(&L, &list, &count);
    free(list);
    vk_inst_release(&L);
    if (st == VELRI_OK) {
        *out_count = count;
    }
    return st;
}

/* ---- 2. Device Capability Probing ---- */

static uint32_t estimate_target_wgs(const VkPhysicalDeviceProperties *props, uint64_t total_vram) {
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    if (props->deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        return (total_vram >= 8ULL * gib) ? 64U : 32U;
    }
    if (total_vram >= 32ULL * gib) return 256U;
    if (total_vram >= 20ULL * gib) return 192U;
    if (total_vram >= 12ULL * gib) return 140U;
    if (total_vram >= 6ULL * gib)  return 96U;
    return 64U;
}

static void populate_device_caps(velri_backend_device *dev,
                                 const VkPhysicalDeviceProperties2 *props2,
                                 const VkPhysicalDeviceSubgroupProperties *sg_props,
                                 const VkPhysicalDeviceVulkan11Properties *props11,
                                 const VkPhysicalDeviceVulkan13Properties *props13) {
    dev->subgroup_size = sg_props->subgroupSize;
    if ((sg_props->supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0U) {
        dev->caps_mask |= VK_CAP_SUBGROUP_VOTE;
    }
    dev->max_wg_count[0] = props2->properties.limits.maxComputeWorkGroupCount[0];
    dev->max_wg_count[1] = props2->properties.limits.maxComputeWorkGroupCount[1];
    dev->max_wg_count[2] = props2->properties.limits.maxComputeWorkGroupCount[2];
    dev->max_wg_size_x = props2->properties.limits.maxComputeWorkGroupSize[0];
    dev->max_wg_invocations = props2->properties.limits.maxComputeWorkGroupInvocations;
    dev->max_memory_alloc_count = props2->properties.limits.maxMemoryAllocationCount;

    memset(&dev->caps, 0, sizeof(dev->caps));
    snprintf(dev->caps.backend_name, sizeof(dev->caps.backend_name), "%s", "vulkan");
    snprintf(dev->caps.device_name, sizeof(dev->caps.device_name), "%.127s",
             props2->properties.deviceName);
    dev->caps.local_index = dev->local_index;
    dev->caps.is_host_memory = false;

    bool all_dev_local_host_vis = true;
    bool has_dev_local = false;
    for (uint32_t i = 0U; i < dev->mem_props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags pf = dev->mem_props.memoryTypes[i].propertyFlags;
        if (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            has_dev_local = true;
            if (!(pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                all_dev_local_host_vis = false;
            }
        }
    }
    dev->caps.is_uma =
        (props2->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
        (has_dev_local && all_dev_local_host_vis);

    uint64_t total_vram = 0ULL;
    for (uint32_t i = 0U; i < dev->mem_props.memoryHeapCount; ++i) {
        if (dev->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            uint64_t hsz = (uint64_t)dev->mem_props.memoryHeaps[i].size;
            total_vram = (hsz > UINT64_MAX - total_vram) ? UINT64_MAX : (total_vram + hsz);
        }
    }
    dev->caps.mem_total_known = (total_vram > 0ULL);
    dev->caps.mem_total_bytes =
        (total_vram > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)total_vram;
    dev->target_wgs = estimate_target_wgs(&props2->properties, total_vram);

    size_t min_align = 256U;
    size_t drv_align = (size_t)props2->properties.limits.minStorageBufferOffsetAlignment;
    while (min_align < drv_align && min_align < (1U << 20)) {
        min_align <<= 1U;
    }
    dev->caps.min_align_bytes = min_align;
    dev->caps.max_alloc_bytes =
        (props11->maxMemoryAllocationSize > (VkDeviceSize)SIZE_MAX)
            ? SIZE_MAX
            : (size_t)props11->maxMemoryAllocationSize;
    dev->caps.max_buffer_bytes =
        (props13->maxBufferSize > (VkDeviceSize)SIZE_MAX)
            ? SIZE_MAX
            : (size_t)props13->maxBufferSize;
    dev->caps.max_readback_bytes = VK_READBACK_MAX_BYTES;
    dev->caps.supports_async_transfer = dev->has_dedicated_xfer_queue;

    /* Probe host-visible coherent heap budget for zero-copy Vulkan UVA direct host access. */
    uint64_t cached_host_heap = 0ULL;
    uint64_t coherent_host_heap = 0ULL;
    const VkMemoryPropertyFlags host_coh =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0U; i < dev->mem_props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags pf = dev->mem_props.memoryTypes[i].propertyFlags;
        if ((pf & host_coh) != host_coh) {
            continue;
        }
        uint32_t hidx = dev->mem_props.memoryTypes[i].heapIndex;
        if (hidx >= dev->mem_props.memoryHeapCount) {
            continue;
        }
        uint64_t hsz = (uint64_t)dev->mem_props.memoryHeaps[hidx].size;
        if ((pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && hsz > cached_host_heap) {
            cached_host_heap = hsz;
        }
        if (hsz > coherent_host_heap) {
            coherent_host_heap = hsz;
        }
    }
    uint64_t host_budget = cached_host_heap ? cached_host_heap : coherent_host_heap;
    if (dev->enable_uva && host_budget > 0ULL) {
        dev->caps.supports_direct_host_access = true;
        dev->caps.direct_host_budget_bytes =
            (host_budget > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)host_budget;
    }

    snprintf(dev->caps.variant_info, sizeof(dev->caps.variant_info), "vulkan1.3-sg%u",
             dev->subgroup_size);
}

static velri_status probe_features_and_coopmat(velri_backend_device *dev,
                                               const VkPhysicalDeviceLimits *limits,
                                               const VkPhysicalDeviceVulkan13Properties *props13,
                                               vk_probed_feats *out_feats) {
    uint32_t max_smem = limits->maxComputeSharedMemorySize;
    uint32_t nexts = 0U;
    dev->inst.vkEnumerateDeviceExtensionProperties(dev->phys, nullptr, &nexts, nullptr);
    VkExtensionProperties *exts =
        (VkExtensionProperties *)calloc(nexts ? nexts : 1U, sizeof(*exts));
    if (!exts) {
        return VELRI_ERR_NOMEM;
    }
    if (nexts > 0U) {
        dev->inst.vkEnumerateDeviceExtensionProperties(dev->phys, nullptr, &nexts, exts);
    }
    bool ext_coopmat = has_ext(exts, nexts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    bool ext_cm2 = has_ext(exts, nexts, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME);
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV f_cm2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
    };
#endif
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    bool ext_bf16 = has_ext(exts, nexts, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    VkPhysicalDeviceShaderBfloat16FeaturesKHR f_bf16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
    };
#else
    bool ext_bf16 = false;
#endif
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    bool ext_host_ptr = has_ext(exts, nexts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#else
    bool ext_host_ptr = false;
#endif
#ifdef VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME
    bool ext_amd_cores = has_ext(exts, nexts, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME);
#else
    bool ext_amd_cores = false;
#endif
#ifdef VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME
    bool ext_nv_sm = has_ext(exts, nexts, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
#else
    bool ext_nv_sm = false;
#endif
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
    dev->ext_memory_budget = has_ext(exts, nexts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#endif
    free(exts);

#ifdef VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME
    if (ext_nv_sm) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV smp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV,
        };
        VkPhysicalDeviceProperties2 p2_sm = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &smp,
        };
        dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &p2_sm);
        if (smp.shaderSMCount > 0U && smp.shaderWarpsPerSM >= 16U) {
            dev->sm_count = smp.shaderSMCount;
            dev->warps_per_sm = smp.shaderWarpsPerSM;
            dev->caps_mask |= VK_CAP_NV_SM_BUILTINS;
            uint64_t wgs = (uint64_t)smp.shaderSMCount * 4ULL;
            if (wgs < 64ULL) wgs = 64ULL;
            if (wgs > 512ULL) wgs = 512ULL;
            dev->target_wgs = (uint32_t)wgs;
        }
    }
#else
    (void)ext_nv_sm;
#endif

#ifdef VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME
    if (ext_amd_cores) {
        VkPhysicalDeviceShaderCorePropertiesAMD sc = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD,
        };
        VkPhysicalDeviceProperties2 p2_sc = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sc,
        };
        dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &p2_sc);
        uint64_t cus = (uint64_t)sc.shaderEngineCount * (uint64_t)sc.shaderArraysPerEngineCount *
                       (uint64_t)sc.computeUnitsPerShaderArray;
        if (cus > 0ULL) {
            uint64_t wgs = cus * 2ULL;
            if (wgs < 32ULL) wgs = 32ULL;
            if (wgs > 512ULL) wgs = 512ULL;
            dev->target_wgs = (uint32_t)wgs;
        }
    }
#else
    (void)ext_amd_cores;
#endif

#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (ext_host_ptr) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
        };
        VkPhysicalDeviceProperties2 p2_hp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &hp,
        };
        dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &p2_hp);
        if (hp.minImportedHostPointerAlignment > 0U &&
            hp.minImportedHostPointerAlignment <= (VkDeviceSize)SIZE_MAX &&
            velri_is_pow2((size_t)hp.minImportedHostPointerAlignment)) {
            dev->ext_external_memory_host = true;
            dev->min_host_ptr_align = (size_t)hp.minImportedHostPointerAlignment;
            if (dev->enable_uva && dev->caps.supports_direct_host_access) {
                dev->caps.supports_host_ptr_import = true;
                dev->caps.host_ptr_import_align = dev->min_host_ptr_align;
            }
        }
    }
#else
    (void)ext_host_ptr;
#endif

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_cm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &f13,
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
    };
    void **tail_pnext = &f13.pNext;
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    if (ext_cm2) {
        *tail_pnext = &f_cm2;
        tail_pnext = &f_cm2.pNext;
    }
#endif
    if (ext_coopmat) {
        *tail_pnext = &f_cm;
        tail_pnext = &f_cm.pNext;
    }
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    if (ext_bf16) {
        *tail_pnext = &f_bf16;
    }
#else
    (void)ext_bf16;
    (void)tail_pnext;
#endif
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f11,
    };
    dev->inst.vkGetPhysicalDeviceFeatures2(dev->phys, &f2);

    out_feats->shader_int16 = f2.features.shaderInt16;
    out_feats->storage_16bit = f11.storageBuffer16BitAccess;
    out_feats->storage_8bit = f12.storageBuffer8BitAccess;
    out_feats->shader_float16 = f12.shaderFloat16;
    out_feats->shader_int8 = f12.shaderInt8;
    out_feats->subgroup_size_control = VK_FALSE;
    out_feats->compute_full_subgroups = VK_FALSE;

    /* Force Wave32 on AMD RDNA (default Wave64) / Intel Xe (default Wave16) via Vulkan 1.3
     * subgroupSizeControl so CoopMat, FA2, and Wave32 decode fusions unlock across vendors. */
    if (dev->subgroup_size != 32U && f13.subgroupSizeControl == VK_TRUE &&
        (props13->requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U &&
        props13->minSubgroupSize <= 32U && props13->maxSubgroupSize >= 32U) {
        dev->force_subgroup_32 = true;
        dev->compute_full_subgroups = (f13.computeFullSubgroups == VK_TRUE);
        dev->subgroup_size = 32U;
        out_feats->subgroup_size_control = VK_TRUE;
        out_feats->compute_full_subgroups = f13.computeFullSubgroups;
        snprintf(dev->caps.variant_info, sizeof(dev->caps.variant_info),
                 "vulkan1.3-sg32ctl-wgs%u", dev->target_wgs);
    } else {
        snprintf(dev->caps.variant_info, sizeof(dev->caps.variant_info),
                 "vulkan1.3-sg%u-wgs%u", dev->subgroup_size, dev->target_wgs);
    }

    if (f2.features.shaderInt16 && f11.storageBuffer16BitAccess) {
        dev->caps_mask |= VK_CAP_INT16;
    }
    if ((dev->caps_mask & VK_CAP_INT16) && f12.shaderFloat16) {
        dev->caps_mask |= VK_CAP_F16_KV;
    }
    if ((dev->caps_mask & VK_CAP_INT16) && f12.shaderFloat16 && f12.shaderInt8 &&
        f12.storageBuffer8BitAccess) {
        dev->caps_mask |= VK_CAP_F16_I8;
    }
    if (f13.shaderIntegerDotProduct) {
        dev->caps_mask |= VK_CAP_INT_DOT;
    }
    if (max_smem >= 32768U) dev->caps_mask |= VK_CAP_SHARED_32K;
    if (max_smem >= 40960U && limits->maxComputeWorkGroupInvocations >= 512U &&
        limits->maxComputeWorkGroupSize[0] >= 512U) {
        dev->caps_mask |= VK_CAP_SHARED_48K;
    }
    if (max_smem >= VK_GEMM_F32_SMEM_BYTES) {
        dev->caps_mask |= VK_CAP_F32_GEMM;
    }
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    if (ext_bf16 && f_bf16.shaderBFloat16Type) {
        dev->caps_mask |= VK_CAP_BF16_EXT;
    }
#endif

    bool has_coopmat = (ext_coopmat && f_cm.cooperativeMatrix == VK_TRUE);
    if (has_coopmat && dev->subgroup_size == 32U && max_smem >= VK_COOPMAT_128_SMEM_BYTES &&
        (dev->caps_mask & VK_CAP_F16_I8) &&
        dev->inst.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        uint32_t ncm = 0U;
        dev->inst.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev->phys, &ncm, nullptr);
        VkCooperativeMatrixPropertiesKHR *cm_props =
            (VkCooperativeMatrixPropertiesKHR *)calloc(ncm ? ncm : 1U, sizeof(*cm_props));
        if (cm_props && ncm > 0U) {
            for (uint32_t i = 0U; i < ncm; ++i) {
                cm_props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            dev->inst.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(dev->phys, &ncm, cm_props);
            for (uint32_t i = 0U; i < ncm; ++i) {
                const VkCooperativeMatrixPropertiesKHR *p = &cm_props[i];
                if (p->scope != VK_SCOPE_SUBGROUP_KHR || p->saturatingAccumulation) continue;
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 16U &&
                    p->AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    p->BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                    dev->caps_mask |= VK_CAP_CM_F16;
                }
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 16U &&
                    p->AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                    p->BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                    p->CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && ext_bf16 &&
                    f_bf16.shaderBFloat16Type == VK_TRUE &&
                    f_bf16.shaderBFloat16CooperativeMatrix == VK_TRUE) {
                    dev->caps_mask |= VK_CAP_CM_BF16;
                }
#endif
                if (p->MSize == 16U && p->NSize == 16U && p->KSize == 32U &&
                    p->AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p->BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    p->CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    p->ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                    dev->caps_mask |= VK_CAP_CM_I8;
                }
            }
        }
        free(cm_props);
    }
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    if ((dev->caps_mask & VK_CAP_CM_F16) && f_cm2.cooperativeMatrixReductions &&
        f_cm2.cooperativeMatrixConversions && f_cm2.cooperativeMatrixPerElementOperations &&
        max_smem >= 49152U && limits->maxComputeWorkGroupSize[0] >= 256U) {
        dev->caps_mask |= VK_CAP_NV_ATTENTION;
    }
#endif
    return VELRI_OK;
}

static velri_status create_logical_device(velri_backend_device *dev,
                                          const vk_probed_feats *feats) {
    bool enable_cm = (dev->caps_mask & (VK_CAP_CM_F16 | VK_CAP_CM_BF16 | VK_CAP_CM_I8)) != 0U;
    const char *en_exts[8];
    uint32_t n_en_exts = 0U;
    if (enable_cm) {
        en_exts[n_en_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    }
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (dev->caps.supports_host_ptr_import) {
        en_exts[n_en_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    }
#endif
#ifdef VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME
    bool enable_bf16 = (dev->caps_mask & (VK_CAP_BF16_EXT | VK_CAP_CM_BF16)) != 0U;
    if (enable_bf16) {
        en_exts[n_en_exts++] = VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME;
    }
    VkPhysicalDeviceShaderBfloat16FeaturesKHR en_bf16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
        .shaderBFloat16Type = (dev->caps_mask & VK_CAP_BF16_EXT) ? VK_TRUE : VK_FALSE,
        .shaderBFloat16CooperativeMatrix = (dev->caps_mask & VK_CAP_CM_BF16) ? VK_TRUE : VK_FALSE,
    };
    void *bf16_next = enable_bf16 ? (void *)&en_bf16 : nullptr;
#else
    void *bf16_next = nullptr;
#endif
#ifdef VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV en_cm2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV,
        .pNext = bf16_next,
        .cooperativeMatrixReductions = VK_TRUE,
        .cooperativeMatrixConversions = VK_TRUE,
        .cooperativeMatrixPerElementOperations = VK_TRUE,
    };
    if (dev->caps_mask & VK_CAP_NV_ATTENTION) {
        en_exts[n_en_exts++] = VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME;
        bf16_next = &en_cm2;
    }
#endif
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .pNext = bf16_next,
        .cooperativeMatrix = enable_cm ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = enable_cm ? (void *)&en_cm : bf16_next,
        .subgroupSizeControl = feats->subgroup_size_control,
        .computeFullSubgroups = feats->compute_full_subgroups,
        .synchronization2 = VK_TRUE,
        .shaderIntegerDotProduct = (dev->caps_mask & VK_CAP_INT_DOT) ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &en13,
        .storageBuffer8BitAccess = feats->storage_8bit,
        .shaderFloat16 = feats->shader_float16,
        .shaderInt8 = feats->shader_int8,
        .scalarBlockLayout = VK_TRUE,
        .timelineSemaphore = VK_TRUE,
        .vulkanMemoryModel = VK_TRUE,
        .vulkanMemoryModelDeviceScope = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = feats->storage_16bit,
    };
    VkPhysicalDeviceFeatures2 en2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &en11,
        .features = {
            .shaderInt16 = feats->shader_int16,
            .shaderInt64 = VK_TRUE,
        },
    };

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo q_cis[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = dev->queue_family,
            .queueCount = 1U,
            .pQueuePriorities = &qprio,
        },
        {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = dev->xfer_queue_family,
            .queueCount = 1U,
            .pQueuePriorities = &qprio,
        },
    };
    VkDeviceCreateInfo dev_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en2,
        .queueCreateInfoCount = dev->has_dedicated_xfer_queue ? 2U : 1U,
        .pQueueCreateInfos = q_cis,
        .enabledExtensionCount = n_en_exts,
        .ppEnabledExtensionNames = en_exts,
    };
    if (dev->inst.vkCreateDevice(dev->phys, &dev_ci, nullptr, &dev->device) != VK_SUCCESS) {
        return VELRI_ERR_UNSUPPORTED;
    }

    bool dev_ok = true;
#define LOAD_REQ_DEV(NAME)                                                          \
    do {                                                                            \
        PFN_vkVoidFunction _p = dev->inst.vkGetDeviceProcAddr(dev->device, #NAME);  \
        memcpy(&dev->NAME, &_p, sizeof(dev->NAME));                                 \
        if (!dev->NAME) dev_ok = false;                                             \
    } while (0);
    VK_DEV_FUNCS(LOAD_REQ_DEV)
#undef LOAD_REQ_DEV
    if (!dev_ok) {
        return VELRI_ERR_UNSUPPORTED;
    }

#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (dev->caps.supports_host_ptr_import) {
        PFN_vkVoidFunction p_hp =
            dev->inst.vkGetDeviceProcAddr(dev->device, "vkGetMemoryHostPointerPropertiesEXT");
        memcpy(&dev->vkGetMemoryHostPointerPropertiesEXT, &p_hp,
               sizeof(dev->vkGetMemoryHostPointerPropertiesEXT));
        if (!dev->vkGetMemoryHostPointerPropertiesEXT) {
            dev->caps.supports_host_ptr_import = false;
            dev->caps.host_ptr_import_align = 0U;
        }
    }
#endif

    dev->vkGetDeviceQueue(dev->device, dev->queue_family, 0U, &dev->queue);
    if (dev->has_dedicated_xfer_queue) {
        dev->vkGetDeviceQueue(dev->device, dev->xfer_queue_family, 0U, &dev->xfer_queue);
    } else {
        dev->xfer_queue = dev->queue;
    }
    return VELRI_OK;
}

velri_status velri_vk_init_cmd_slot_on(velri_backend_device *dev, uint32_t queue_family,
                                       VkCommandPool *out_pool, VkCommandBuffer *out_cmd,
                                       VkFence *out_fence) {
    *out_pool = VK_NULL_HANDLE;
    *out_cmd = VK_NULL_HANDLE;
    *out_fence = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cp_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue_family,
    };
    if (dev->vkCreateCommandPool(dev->device, &cp_ci, nullptr, out_pool) != VK_SUCCESS) {
        return VELRI_ERR_NOMEM;
    }
    VkCommandBufferAllocateInfo cb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = *out_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    VkFenceCreateInfo fn_ci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (dev->vkAllocateCommandBuffers(dev->device, &cb_ai, out_cmd) != VK_SUCCESS ||
        dev->vkCreateFence(dev->device, &fn_ci, nullptr, out_fence) != VK_SUCCESS) {
        if (*out_fence) {
            dev->vkDestroyFence(dev->device, *out_fence, nullptr);
            *out_fence = VK_NULL_HANDLE;
        }
        dev->vkDestroyCommandPool(dev->device, *out_pool, nullptr);
        *out_pool = VK_NULL_HANDLE;
        *out_cmd = VK_NULL_HANDLE;
        return VELRI_ERR_NOMEM;
    }
    return VELRI_OK;
}

velri_status velri_vk_init_cmd_slot(velri_backend_device *dev, VkCommandPool *out_pool,
                                    VkCommandBuffer *out_cmd, VkFence *out_fence) {
    return velri_vk_init_cmd_slot_on(dev, dev->queue_family, out_pool, out_cmd, out_fence);
}

/* ---- 3. Device Lifecycle & Off-Mutex Pipeline Cache Persistence ---- */

static void format_pipe_cache_filename(const VkPhysicalDeviceProperties *props, char *out,
                                       size_t cap) {
    char uuid_hex[VK_UUID_SIZE * 2U + 1U];
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0U; i < VK_UUID_SIZE; ++i) {
        uint8_t b = props->pipelineCacheUUID[i];
        uuid_hex[i * 2U] = k_hex[b >> 4U];
        uuid_hex[i * 2U + 1U] = k_hex[b & 0x0FU];
    }
    uuid_hex[VK_UUID_SIZE * 2U] = '\0';
    snprintf(out, cap, "vk_pipe_cache_%04x_%04x_%08x_%s.bin", (unsigned)props->vendorID,
             (unsigned)props->deviceID, (unsigned)props->driverVersion, uuid_hex);
}

static uint64_t fnv1a_64_bytes(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void init_pipeline_cache(velri_backend_device *dev) {
    void *init_data = nullptr;
    size_t init_bytes = 0U;
    uint64_t init_hash = 0ULL;
    if (dev->pipe_cache_file[0] != '\0') {
        if (velri_os_cache_read(dev->pipe_cache_file, VK_PIPE_CACHE_MAX_BYTES, &init_data,
                                &init_bytes) &&
            init_bytes > 0U) {
            init_hash = fnv1a_64_bytes(init_data, init_bytes);
        }
    }
    VkPipelineCacheCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = init_bytes,
        .pInitialData = init_data,
    };
    VkResult res = dev->vkCreatePipelineCache(dev->device, &ci, nullptr, &dev->pipe_cache);
    free(init_data);
    if (res != VK_SUCCESS && init_bytes > 0U) {
        ci.initialDataSize = 0U;
        ci.pInitialData = nullptr;
        init_bytes = 0U;
        init_hash = 0ULL;
        res = dev->vkCreatePipelineCache(dev->device, &ci, nullptr, &dev->pipe_cache);
    }
    if (res == VK_SUCCESS) {
        dev->pipe_cache_saved_bytes = init_bytes;
        dev->pipe_cache_saved_hash = init_hash;
        dev->pipe_cache_dirty = false;
    } else {
        dev->pipe_cache = VK_NULL_HANDLE;
        dev->pipe_cache_saved_bytes = 0U;
        dev->pipe_cache_saved_hash = 0ULL;
        dev->pipe_cache_dirty = false;
    }
}

void velri_vk_save_pipe_cache(velri_backend_device *dev) {
    if (!dev || !dev->device || !dev->pipe_cache || !dev->pipe_mtx ||
        dev->pipe_cache_file[0] == '\0' || !dev->vkGetPipelineCacheData) {
        return;
    }
    void *buf = nullptr;
    size_t sz = 0U;
    size_t prev_bytes = 0U;
    uint64_t prev_hash = 0ULL;
    char cache_file[128];

    velri_os_mutex_lock(dev->pipe_mtx);
    if (!dev->pipe_cache_dirty) {
        velri_os_mutex_unlock(dev->pipe_mtx);
        return;
    }
    if (dev->vkGetPipelineCacheData(dev->device, dev->pipe_cache, &sz, nullptr) == VK_SUCCESS &&
        sz > 0U && sz <= VK_PIPE_CACHE_MAX_BYTES) {
        buf = malloc(sz);
        if (buf &&
            dev->vkGetPipelineCacheData(dev->device, dev->pipe_cache, &sz, buf) != VK_SUCCESS) {
            free(buf);
            buf = nullptr;
            sz = 0U;
        }
    }
    prev_bytes = dev->pipe_cache_saved_bytes;
    prev_hash = dev->pipe_cache_saved_hash;
    memcpy(cache_file, dev->pipe_cache_file, sizeof(cache_file));
    velri_os_mutex_unlock(dev->pipe_mtx);

    if (!buf || sz == 0U) {
        free(buf);
        return;
    }

    uint64_t h = fnv1a_64_bytes(buf, sz);
    bool wrote_or_same = (sz == prev_bytes && h == prev_hash);
    if (!wrote_or_same) {
        wrote_or_same = velri_os_cache_write_atomic(cache_file, buf, sz);
    }
    free(buf);

    if (wrote_or_same) {
        velri_os_mutex_lock(dev->pipe_mtx);
        dev->pipe_cache_saved_bytes = sz;
        dev->pipe_cache_saved_hash = h;
        dev->pipe_cache_dirty = false;
        velri_os_mutex_unlock(dev->pipe_mtx);
    }
}

static void release_logical_device(velri_backend_device *dev) {
    if (dev->device) {
        if (dev->queue && dev->vkQueueWaitIdle) {
            dev->vkQueueWaitIdle(dev->queue);
        }
        if (dev->has_dedicated_xfer_queue && dev->xfer_queue && dev->vkQueueWaitIdle) {
            dev->vkQueueWaitIdle(dev->xfer_queue);
        }
        velri_vk_save_pipe_cache(dev);

        velri_vk_free_splitk_pool_locked(dev);
        velri_vk_free_buf_locked(dev, dev->argmax_part_buf);
        dev->argmax_part_buf = nullptr;
        velri_vk_free_buf_locked(dev, dev->argmax_out_buf);
        dev->argmax_out_buf = nullptr;
        velri_vk_free_all_step_slabs_locked(dev);
        velri_vk_destroy_upload_ring_locked(dev);

        for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
            velri_vk_free_buf_locked(dev, dev->ring[i].arg_buf);
            dev->ring[i].arg_buf = nullptr;
            free(dev->ring[i].enc_scratch);
            dev->ring[i].enc_scratch = nullptr;
            dev->ring[i].enc_scratch_cap = 0U;
            if (dev->ring[i].fence && dev->vkDestroyFence) {
                dev->vkDestroyFence(dev->device, dev->ring[i].fence, nullptr);
            }
            if (dev->ring[i].pool && dev->vkDestroyCommandPool) {
                dev->vkDestroyCommandPool(dev->device, dev->ring[i].pool, nullptr);
            }
        }

        if (dev->stage_map && dev->vkUnmapMemory) {
            dev->vkUnmapMemory(dev->device, dev->stage_mem);
        }
        if (dev->stage_buf && dev->vkDestroyBuffer) {
            dev->vkDestroyBuffer(dev->device, dev->stage_buf, nullptr);
        }
        if (dev->stage_mem && dev->vkFreeMemory) {
            dev->vkFreeMemory(dev->device, dev->stage_mem, nullptr);
        }
        dev->stage_map = nullptr;
        dev->stage_buf = VK_NULL_HANDLE;
        dev->stage_mem = VK_NULL_HANDLE;

        velri_vk_free_all_mem_blocks_locked(dev);

        for (size_t i = 0U; i < (size_t)PIPE_COUNT; ++i) {
            if (dev->pipes[i] && dev->vkDestroyPipeline) {
                dev->vkDestroyPipeline(dev->device, dev->pipes[i], nullptr);
            }
            dev->pipes[i] = VK_NULL_HANDLE;
        }
        for (uint32_t i = 0U; i < dev->num_ext_pipes; ++i) {
            if (dev->ext_pipes[i].pipe && dev->vkDestroyPipeline) {
                dev->vkDestroyPipeline(dev->device, dev->ext_pipes[i].pipe, nullptr);
            }
        }
        free(dev->ext_pipes);
        dev->ext_pipes = nullptr;
        dev->num_ext_pipes = 0U;
        dev->cap_ext_pipes = 0U;
        if (dev->pipe_cache && dev->vkDestroyPipelineCache) {
            dev->vkDestroyPipelineCache(dev->device, dev->pipe_cache, nullptr);
            dev->pipe_cache = VK_NULL_HANDLE;
        }
        if (dev->pipe_layout && dev->vkDestroyPipelineLayout) {
            dev->vkDestroyPipelineLayout(dev->device, dev->pipe_layout, nullptr);
        }
        if (dev->xfer_fence && dev->vkDestroyFence) {
            dev->vkDestroyFence(dev->device, dev->xfer_fence, nullptr);
        }
        if (dev->xfer_pool && dev->vkDestroyCommandPool) {
            dev->vkDestroyCommandPool(dev->device, dev->xfer_pool, nullptr);
        }
        if (dev->xfer_timeline && dev->vkDestroySemaphore) {
            dev->vkDestroySemaphore(dev->device, dev->xfer_timeline, nullptr);
        }
        if (dev->compute_timeline && dev->vkDestroySemaphore) {
            dev->vkDestroySemaphore(dev->device, dev->compute_timeline, nullptr);
        }
        if (dev->vkDestroyDevice) {
            dev->vkDestroyDevice(dev->device, nullptr);
        }
    }
    free(dev->capture_scratch);
    dev->capture_scratch = nullptr;
    dev->capture_scratch_cap = 0U;
}

static void velri_vk_close_device(velri_backend_device *dev) {
    if (!dev) {
        return;
    }
    release_logical_device(dev);
    velri_os_cond_destroy(dev->slot_cv);
    velri_os_mutex_destroy(dev->readback_mtx);
    velri_os_mutex_destroy(dev->pipe_mtx);
    velri_os_mutex_destroy(dev->mtx);
    vk_inst_release(&dev->inst);
    free(dev);
}

static velri_status init_logical_resources(velri_backend_device *dev) {
    velri_status st = create_logical_device(dev, &dev->features);
    if (st != VELRI_OK) {
        return st;
    }

    VkSemaphoreTypeCreateInfo stype = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0ULL,
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &stype,
    };
    if (dev->vkCreateSemaphore(dev->device, &sci, nullptr, &dev->xfer_timeline) != VK_SUCCESS ||
        dev->vkCreateSemaphore(dev->device, &sci, nullptr, &dev->compute_timeline) != VK_SUCCESS) {
        return VELRI_ERR_NOMEM;
    }
    dev->xfer_timeline_val = 0ULL;
    dev->compute_waited_xfer_val = 0ULL;
    dev->compute_timeline_val = 0ULL;
    dev->prev_compute_timeline_val = 0ULL;

    st = velri_vk_init_cmd_slot_on(dev, dev->xfer_queue_family, &dev->xfer_pool, &dev->xfer_cmd,
                                   &dev->xfer_fence);
    if (st != VELRI_OK) {
        return st;
    }
    for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
        dev->ring[i].splitk_pool_idx = -1;
        st = velri_vk_init_cmd_slot(dev, &dev->ring[i].pool, &dev->ring[i].cmd,
                                    &dev->ring[i].fence);
        if (st != VELRI_OK) {
            return st;
        }
        st = velri_vk_ensure_arg_buf_locked(dev, &dev->ring[i].arg_buf, VK_ARG_BUF_INIT_BYTES);
        if (st != VELRI_OK) {
            return st;
        }
    }

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0U,
        .size = VK_MAX_PC_BYTES,
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1U,
        .pPushConstantRanges = &pcr,
    };
    if (dev->vkCreatePipelineLayout(dev->device, &pl_ci, nullptr, &dev->pipe_layout) !=
        VK_SUCCESS) {
        return VELRI_ERR_NOMEM;
    }

    init_pipeline_cache(dev);
    return velri_vk_init_staging_buffer(dev);
}

velri_status velri_vk_activate_locked(velri_backend_device *dev) {
    if (dev->device) {
        return VELRI_OK;
    }
    velri_status st = init_logical_resources(dev);
    if (st != VELRI_OK) {
        release_logical_device(dev);
        dev->device = VK_NULL_HANDLE;
        dev->queue = VK_NULL_HANDLE;
        dev->xfer_queue = VK_NULL_HANDLE;
        dev->xfer_timeline = VK_NULL_HANDLE;
        dev->compute_timeline = VK_NULL_HANDLE;
        dev->pipe_layout = VK_NULL_HANDLE;
        dev->xfer_pool = VK_NULL_HANDLE;
        dev->xfer_cmd = VK_NULL_HANDLE;
        dev->xfer_fence = VK_NULL_HANDLE;
        memset(dev->ring, 0, sizeof(dev->ring));
        for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
            dev->ring[i].splitk_pool_idx = -1;
        }
    }
    return st;
}

static bool parse_vk_u32(const char *s, uint32_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > (unsigned long)UINT32_MAX) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_vk_bool(const char *s, bool *out) {
    if (!s) return false;
    if (strcmp(s, "true") == 0 || strcmp(s, "1") == 0) { *out = true; return true; }
    if (strcmp(s, "false") == 0 || strcmp(s, "0") == 0) { *out = false; return true; }
    return false;
}

static velri_status velri_vk_validate_option(const char *key, const char *value, char *err_msg,
                                             size_t err_cap) {
    if (!key || !value) {
        return VELRI_ERR_INVALID;
    }
    if (strcmp(key, "prefill-chunk-size") == 0) {
        uint32_t v = 0U;
        if (!parse_vk_u32(value, &v) || v == 0U) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap,
                         "backends.vulkan.prefill-chunk-size must be a positive integer");
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "prefill-attention-bits") == 0 || strcmp(key, "prefill-matmul-bits") == 0) {
        uint32_t v = 0U;
        if (!parse_vk_u32(value, &v) || (v != 16U && v != 32U)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.vulkan.%s must be 16 or 32", key);
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "defer-secondary-devices") == 0 || strcmp(key, "uva") == 0) {
        bool b = false;
        if (!parse_vk_bool(value, &b)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.vulkan.%s must be true or false", key);
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (err_msg && err_cap) {
        snprintf(err_msg, err_cap, "unknown backends.vulkan option '%s'", key);
    }
    return VELRI_ERR_INVALID;
}

static velri_status velri_vk_open_device(uint32_t local_index, const velri_backend_option *opts,
                                         uint32_t num_opts, velri_backend_device **out_dev) {
    if (!out_dev) {
        return VELRI_ERR_INVALID;
    }
    *out_dev = nullptr;

    bool defer_secondary = true;
    bool allow_f16_matmul = false;
    bool allow_f16_attention = false;
    bool enable_uva = true;
    uint32_t prefill_chunk = 0U;
    for (uint32_t i = 0U; i < num_opts; ++i) {
        velri_status vst = velri_vk_validate_option(opts[i].key, opts[i].value, nullptr, 0U);
        if (vst != VELRI_OK) {
            return vst;
        }
        if (strcmp(opts[i].key, "prefill-chunk-size") == 0) {
            (void)parse_vk_u32(opts[i].value, &prefill_chunk);
        } else if (strcmp(opts[i].key, "prefill-attention-bits") == 0) {
            uint32_t bits = 32U;
            (void)parse_vk_u32(opts[i].value, &bits);
            allow_f16_attention = (bits == 16U);
        } else if (strcmp(opts[i].key, "prefill-matmul-bits") == 0) {
            uint32_t bits = 32U;
            (void)parse_vk_u32(opts[i].value, &bits);
            allow_f16_matmul = (bits == 16U);
        } else if (strcmp(opts[i].key, "defer-secondary-devices") == 0) {
            (void)parse_vk_bool(opts[i].value, &defer_secondary);
        } else if (strcmp(opts[i].key, "uva") == 0) {
            (void)parse_vk_bool(opts[i].value, &enable_uva);
        }
    }

    velri_backend_device *dev = (velri_backend_device *)calloc(1U, sizeof(*dev));
    if (!dev) {
        return VELRI_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
        dev->ring[i].splitk_pool_idx = -1;
    }
    dev->allow_f16_matmul = allow_f16_matmul;
    dev->allow_f16_attention_matmul = allow_f16_attention;
    dev->enable_uva = enable_uva;
    dev->target_wgs = VK_DEFAULT_TARGET_WGS;

    velri_status st = vk_inst_acquire(&dev->inst);
    if (st != VELRI_OK) {
        free(dev);
        return st;
    }

    vk_eligible_phys *list = nullptr;
    uint32_t count = 0U;
    st = collect_eligible_devices(&dev->inst, &list, &count);
    if (st != VELRI_OK || local_index >= count) {
        free(list);
        velri_vk_close_device(dev);
        return (st != VELRI_OK) ? st : VELRI_ERR_NOT_FOUND;
    }
    dev->phys = list[local_index].phys;
    dev->queue_family = list[local_index].queue_family;
    dev->xfer_queue_family = list[local_index].xfer_queue_family;
    dev->has_dedicated_xfer_queue = list[local_index].has_dedicated_xfer_queue;
    dev->local_index = local_index;
    free(list);

    VkPhysicalDeviceVulkan13Properties props13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
    };
    VkPhysicalDeviceVulkan11Properties props11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
        .pNext = &props13,
    };
    VkPhysicalDeviceSubgroupProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = &props11,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    dev->inst.vkGetPhysicalDeviceProperties2(dev->phys, &props2);
    dev->inst.vkGetPhysicalDeviceMemoryProperties(dev->phys, &dev->mem_props);
    populate_device_caps(dev, &props2, &sg_props, &props11, &props13);
    format_pipe_cache_filename(&props2.properties, dev->pipe_cache_file,
                               sizeof(dev->pipe_cache_file));
    dev->caps.preferred_prefill_chunk = prefill_chunk;

    st = probe_features_and_coopmat(dev, &props2.properties.limits, &props13, &dev->features);
    if (st != VELRI_OK) {
        velri_vk_close_device(dev);
        return st;
    }

    if (!velri_os_mutex_create(&dev->mtx) || !velri_os_mutex_create(&dev->pipe_mtx) ||
        !velri_os_mutex_create(&dev->readback_mtx) || !velri_os_cond_create(&dev->slot_cv)) {
        velri_vk_close_device(dev);
        return VELRI_ERR_NOMEM;
    }

    if (local_index == 0U || !defer_secondary) {
        st = velri_vk_activate_locked(dev);
        if (st != VELRI_OK) {
            velri_vk_close_device(dev);
            return st;
        }
    }
    *out_dev = dev;
    return VELRI_OK;
}

static velri_status velri_vk_query_caps(const velri_backend_device *dev,
                                        velri_device_caps *out_caps) {
    if (!dev || !out_caps) {
        return VELRI_ERR_INVALID;
    }
    *out_caps = dev->caps;
    return VELRI_OK;
}

static bool velri_vk_option_compatible(const char *key, const char *active_or_null,
                                       const char *requested) {
    if (!key || !requested) {
        return false;
    }
    if (strcmp(key, "prefill-chunk-size") == 0) {
        return true;
    }
    if (strcmp(key, "defer-secondary-devices") == 0 || strcmp(key, "uva") == 0) {
        bool req_b = false;
        if (!parse_vk_bool(requested, &req_b)) {
            return false;
        }
        bool act_b = true;
        if (active_or_null && !parse_vk_bool(active_or_null, &act_b)) {
            return false;
        }
        return act_b == req_b;
    }
    if (active_or_null) {
        return strcmp(active_or_null, requested) == 0;
    }
    if (strcmp(key, "prefill-attention-bits") == 0 || strcmp(key, "prefill-matmul-bits") == 0) {
        return strcmp(requested, "32") == 0;
    }
    return false;
}

static const velri_backend_vtable g_vk_vtable = {
    .name = "vulkan",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .validate_option = velri_vk_validate_option,
    .option_compatible = velri_vk_option_compatible,
    .enumerate_devices = velri_vk_enumerate_devices,
    .open_device = velri_vk_open_device,
    .query_caps = velri_vk_query_caps,
    .close_device = velri_vk_close_device,
    .alloc = velri_vk_alloc,
    .free = velri_vk_free,
    .copy_to_ram = velri_vk_copy_to_ram,
    .copy_from_ram = velri_vk_copy_from_ram,
    .zero_mem = velri_vk_zero_mem,
    .query_alloc_count = velri_vk_query_alloc_count,
    .describe_weight_pack = nullptr,
    .pack_weight = nullptr,
    .query_operation = velri_vk_query_operation,
    .query_region = velri_vk_query_region,
    .prepare_op = velri_vk_prepare_op,
    .prepare_region = velri_vk_prepare_region,
    .destroy_prepared_op = velri_vk_destroy_prepared_op,
    .plan_extend_lifetimes = velri_vk_plan_extend_lifetimes,
    .submit = velri_vk_submit,
    .submit_batch = velri_vk_submit_batch,
    .wait = velri_vk_wait,
    .destroy_completion = velri_vk_destroy_completion,
    .capture_graph = velri_vk_capture_graph,
    .destroy_captured_graph = velri_vk_destroy_captured_graph,
    .replay_graph = velri_vk_replay_graph,
    .alloc_shared_host = velri_vk_alloc_shared_host,
    .import_host_ptr = velri_vk_import_host_ptr,
    .copy_from_ram_async = velri_vk_copy_from_ram_async,
    .copy_uva_to_device_async = velri_vk_copy_uva_to_device_async,
    .argmax_f32 = velri_vk_argmax_f32,
};

const velri_backend_vtable *velri_backend_vulkan_vtable(void) { return &g_vk_vtable; }
