#define VK_NO_PROTOTYPES

#include "bench_decode.h"
#include "os.h"
#include "reference.h"
#include "velri_lib/velri_lib.h"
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
    LD_I(vkGetPhysicalDeviceProperties2);
    LD_I(vkGetPhysicalDeviceFeatures2);
    LD_I(vkGetPhysicalDeviceMemoryProperties);
    LD_I(vkGetPhysicalDeviceQueueFamilyProperties);
    LD_I(vkCreateDevice);
    LD_I(vkGetDeviceProcAddr);
#undef LD_I

    uint32_t nd = 0U;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    if (nd == 0U) { vkDestroyInstance(inst, nullptr); velri_os_dlclose(dl); return out; }
    VkPhysicalDevice *pds = (VkPhysicalDevice *)calloc(nd, sizeof(*pds));
    vkEnumeratePhysicalDevices(inst, &nd, pds);

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qf = UINT32_MAX;
    float ts_period = 0.0f;
    for (uint32_t i = 0U; i < nd; ++i) {
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        vkGetPhysicalDeviceProperties2(pds[i], &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_3) continue;
        uint32_t nq = 0U;
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &nq, nullptr);
        VkQueueFamilyProperties *qps = (VkQueueFamilyProperties *)calloc(nq ? nq : 1U, sizeof(*qps));
        vkGetPhysicalDeviceQueueFamilyProperties(pds[i], &nq, qps);
        for (uint32_t q = 0U; q < nq; ++q) {
            if ((qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) && qps[q].timestampValidBits > 0U) {
                phys = pds[i];
                qf = q;
                ts_period = p2.properties.limits.timestampPeriod;
                break;
            }
        }
        free(qps);
        if (phys && p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
    }
    free(pds);
    if (!phys || ts_period <= 0.0f) {
        vkDestroyInstance(inst, nullptr);
        velri_os_dlclose(dl);
        return out;
    }

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .scalarBlockLayout = VK_TRUE,
        .vulkanMemoryModel = VK_TRUE,
        .vulkanMemoryModelDeviceScope = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 en2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &en12};
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf,
        .queueCount = 1U, .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &en2,
        .queueCreateInfoCount = 1U, .pQueueCreateInfos = &qci,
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
    vkCreateCommandPool(dev, &cpci, nullptr, &cp);
    VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1U};
    vkAllocateCommandBuffers(dev, &cbai, &cb);
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    vkCreateFence(dev, &fci, nullptr, &fence);
    VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2U};
    vkCreateQueryPool(dev, &qpci, nullptr, &qp);
    VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 128U};
    VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1U, .pPushConstantRanges = &pcr};
    vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

    /* Measure Read-Only BW (256 MiB) + Copy BW (256 MiB) + F32 FMA Peak */
    size_t bw_bytes = 256U * 1024U * 1024U;
    VkBuffer bufs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mems[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceAddress bdas[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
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

    if (bdas[0] && bdas[1]) {
        const uint32_t *codes[3] = {spv_vk_ceiling_bw_f32x4, spv_vk_ceiling_bw_read_f32x4, spv_vk_ceiling_fma_f32};
        const size_t sizes[3] = {spv_vk_ceiling_bw_f32x4_bytes, spv_vk_ceiling_bw_read_f32x4_bytes, spv_vk_ceiling_fma_f32_bytes};
        VkPipeline pipes[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        for (int i = 0; i < 3; ++i) {
            VkShaderModule sm = VK_NULL_HANDLE;
            VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizes[i], .pCode = codes[i]};
            if (vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS) {
                VkComputePipelineCreateInfo pci = {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main"},
                    .layout = pl,
                };
                vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1U, &pci, nullptr, &pipes[i]);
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

        for (int k = 0; k < 3; ++k) {
            if (!pipes[k]) continue;
            uint32_t iters = (k == 2) ? 5U : 20U;
            uint32_t gx = (k == 0) ? (uint32_t)((bw_bytes / 16U + 1023U) / 1024U) : (k == 1 ? 2048U : 4096U);
            ceil_bw_args ba = {.src = bdas[0], .dst = bdas[1], .count_vec4 = (uint32_t)(bw_bytes / 16U)};
            ceil_comp_args ca = {.sink = bdas[1], .iters = 2000U, .seed = 0.5f};
            const void *pc = (k < 2) ? (const void *)&ba : (const void *)&ca;
            uint32_t pcsz = (k < 2) ? (uint32_t)sizeof(ba) : (uint32_t)sizeof(ca);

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
                if (k == 0) out.bw_copy_gbps = (2.0 * (double)bw_bytes) / sec / 1e9;
                else if (k == 1) out.bw_read_gbps = (double)bw_bytes / sec / 1e9;
                else out.fma_f32_tflops = (4096.0 * 256.0 * 2000.0 * 512.0) / sec / 1e12;
            }
            vkDestroyPipeline(dev, pipes[k], nullptr);
        }
    }

    for (int i = 0; i < 2; ++i) {
        if (bufs[i]) vkDestroyBuffer(dev, bufs[i], nullptr);
        if (mems[i]) vkFreeMemory(dev, mems[i], nullptr);
    }
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyQueryPool(dev, qp, nullptr);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cp, nullptr);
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
    velri_storage_id sw[3];
    velri_view_id vw[3];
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
    velri_manifest man;
    velri_manifest_init(&man);
    velri_builder *b = nullptr;
    check_ok(velri_b_create(g, &man, vk_dev, vk_dev, nullptr, nullptr, &b), "sdpa builder");

    const size_t dq[2] = {1U, (size_t)nh * hd};
    const size_t dkv_in[2] = {1U, (size_t)nkvh * hd};
    const size_t dkv_c[3] = {MAX_CTX, nkvh, hd};
    velri_dtype kv_dt = f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;

    velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
    velri_tensor ki = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor vi = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    const velri_attention_core_spec spec = {
        .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = hd, .head_dim_v = hd, .causal = true,
    };

    velri_tensor cur_q = q;
    velri_storage_id *kc_sids = (velri_storage_id *)calloc(n_layers, sizeof(velri_storage_id));
    velri_storage_id *vc_sids = (velri_storage_id *)calloc(n_layers, sizeof(velri_storage_id));
    if (!kc_sids || !vc_sids) { fprintf(stderr, "OOM\n"); exit(1); }

    for (uint32_t L = 0U; L < n_layers; ++L) {
        char kn[32], vn[32];
        snprintf(kn, sizeof(kn), "k_cache_%u", L);
        snprintf(vn, sizeof(vn), "v_cache_%u", L);
        velri_tensor kc = velri_b_state(b, kn, kv_dt, 3U, dkv_c);
        velri_tensor vc = velri_b_state(b, vn, kv_dt, 3U, dkv_c);
        kc_sids[L] = kc.storage_id;
        vc_sids[L] = vc.storage_id;
        cur_q = velri_block_attention_core(b, cur_q, ki, vi, kc, vc, &spec);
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
    velri_manifest_destroy(&man);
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
    velri_manifest man;
    velri_manifest_init(&man);
    velri_builder *b = nullptr;
    check_ok(velri_b_create(g, &man, vk_dev, vk_dev, nullptr, nullptr, &b), "w8 builder");

    const velri_embedding_spec espec = {
        .token_weight = "model.embed_tokens.weight",
        .vocab_size = VOCAB, .dim = dim, .max_seq_len = 1U, .dtype = VELRI_DTYPE_F32,
    };
    velri_tensor x = velri_block_embedding(b, &espec);
    const velri_layer_spec lspec = {
        .norm1_name = "input_layernorm",
        .norm2_name = "post_attention_layernorm",
        .norm = {.kind = VELRI_NORM_RMS, .eps = 1e-6f},
        .attn = {
            .q_name = "self_attn.q_proj", .k_name = "self_attn.k_proj",
            .v_name = "self_attn.v_proj", .o_name = "self_attn.o_proj",
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd, .max_ctx = MAX_CTX,
            .causal = true, .f16_kv = f16_kv, .dtype = VELRI_DTYPE_I8,
            .rope = {.enabled = true, .rotary_dim = hd, .mode = VELRI_ROPE_HALF,
                     .cos_name = "rope.cos", .sin_name = "rope.sin"},
        },
        .mlp = {
            .gate_name = "mlp.gate_proj", .up_name = "mlp.up_proj",
            .down_name = "mlp.down_proj", .intermediate_size = ff,
            .act = VELRI_ACT_SILU, .is_gated = true, .dtype = VELRI_DTYPE_I8,
        },
    };
    for (uint32_t L = 0U; L < n_layers; ++L) {
        x = velri_layer_pre_norm(b, x, "model.layers", L, &lspec);
    }
    const velri_lm_head_spec hspec = {
        .norm_name = "model.norm", .norm = {.kind = VELRI_NORM_RMS, .eps = 1e-6f},
        .weight_name = "lm_head.weight", .vocab_size = VOCAB, .dim = dim,
        .dtype = VELRI_DTYPE_I8,
    };
    (void)velri_block_lm_head(b, x, &hspec);
    check_ok(velri_b_status(b), "w8 build");
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    check_ok(velri_plan_prepare(ctx, g, nullptr, &plan), "w8 prepare");

    uint64_t rng = 0xCAFE0001ULL + nh * 31ULL + nkvh;
    void **wbufs = (void **)calloc(man.num_weights, sizeof(void *));
    if (!wbufs) { fprintf(stderr, "OOM\n"); exit(1); }
    for (uint32_t w = 0U; w < man.num_weights; ++w) {
        const velri_manifest_entry *e = &man.weights[w];
        size_t elems = 1U;
        for (uint32_t r = 0U; r < e->rank; ++r) elems *= e->dims[r];
        size_t bytes = elems * velri_dtype_bytes(e->dtype);
        wbufs[w] = xalloc(bytes);
        if (e->dtype == VELRI_DTYPE_I8) {
            int8_t *p = (int8_t *)wbufs[w];
            for (size_t k = 0U; k < elems; ++k) {
                p[k] = (int8_t)((int32_t)(splitkv_next_rng(&rng) % 127ULL) - 63);
            }
        } else if (strcmp(e->name, "rope.cos") == 0 || strcmp(e->name, "rope.sin") == 0) {
            float *ct = (float *)xalloc(bytes), *st = (float *)xalloc(bytes);
            splitkv_init_rope(ct, st, MAX_CTX, hd);
            memcpy(wbufs[w], strcmp(e->name, "rope.cos") == 0 ? ct : st, bytes);
            velri_os_aligned_free(ct); velri_os_aligned_free(st);
        } else if (strstr(e->name, "weight_scale") != nullptr) {
            float *p = (float *)wbufs[w];
            float sc = 1.0f / (64.0f * sqrtf((float)dim));
            for (size_t k = 0U; k < elems; ++k) p[k] = sc;
        } else if (strstr(e->name, "norm") != nullptr) {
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

    for (uint32_t s = 0U; s < man.num_states; ++s) {
        const velri_manifest_entry *e = &man.states[s];
        size_t elems = 1U;
        for (uint32_t r = 0U; r < e->rank; ++r) elems *= e->dims[r];
        size_t bytes = elems * velri_dtype_bytes(e->dtype);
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
    check_ok(velri_slot_bind_host(slot_uncap, man.token_ids_in, &tok, sizeof(tok)), "tok u");
    check_ok(velri_slot_bind_host(slot_uncap, man.logits_out, logits, sizeof(logits)), "log u");
    check_ok(velri_slot_bind_host(slot_cap, man.token_ids_in, &tok, sizeof(tok)), "tok c");
    check_ok(velri_slot_bind_host(slot_cap, man.logits_out, logits, sizeof(logits)), "log c");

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
    for (uint32_t w = 0U; w < man.num_weights; ++w) velri_os_aligned_free(wbufs[w]);
    free(wbufs);
    velri_manifest_destroy(&man);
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

int main(int argc, char **argv) {
    bool decode = argc == 2 && strcmp(argv[1], "--decode") == 0;
    bool splitkv = (argc == 2 || argc == 3) && strcmp(argv[1], "--splitkv") == 0;
    bool w8_decode = (argc == 2 || argc == 3) && strcmp(argv[1], "--w8-decode") == 0;
    const char *filter = ((splitkv || w8_decode) && argc == 3) ? argv[2] : nullptr;
    if (argc != 1 && !decode && !splitkv && !w8_decode) {
        fprintf(stderr, "usage: %s [--decode | --splitkv [case] | --w8-decode [case]]\n", argv[0]);
        return 2;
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

    printf("\n=== Vulkan GEMV (rows=1, M=14336, K=4096) ===\n");
    printf("%-11s | %8s | %11s | %10s\n", "Mode", "Time ms", "Eff GB/s", "%Meas Read");
    printf("------------+----------+-------------+-----------\n");
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        velri_linear_desc d = modes[i].desc;
        double ms = bench_vk_linear_ms(ctx, vk_dev, d, 1U, 14336U, 4096U, 15U, 3U);
        if (ms <= 0.0) continue;
        double bytes = (double)linear_logical_bytes(d, 1U, 14336U, 4096U);
        double gbps = bytes / (ms * 1e-3) / 1e9;
        printf("%-11s | %8.4f | %6.1f GB/s | %9.1f%%\n", modes[i].name, ms, gbps,
               ceil.bw_read_gbps > 0.0 ? 100.0 * gbps / ceil.bw_read_gbps : 0.0);
    }

    printf("\n=== Vulkan GEMM (rows=2048, M=2048, K=2048) ===\n");
    printf("%-11s | %8s | %12s\n", "Mode", "Time ms", "Throughput");
    printf("------------+----------+-------------\n");
    double ops = 2.0 * 2048.0 * 2048.0 * 2048.0;
    for (size_t i = 0; i < sizeof(modes) / sizeof(modes[0]); ++i) {
        velri_linear_desc d = modes[i].desc;
        double ms = bench_vk_linear_ms(ctx, vk_dev, d, 2048U, 2048U, 2048U, 8U, 1U);
        if (ms <= 0.0) continue;
        double tops = ops / (ms * 1e-3) / 1e12;
        printf("%-11s | %8.3f | %6.2f %s\n", modes[i].name, ms, tops,
               d.x_dtype == VELRI_DTYPE_I8 ? "TOPS" : "TFLOPS");
    }

    velri_context_destroy(ctx);
    return 0;
}
