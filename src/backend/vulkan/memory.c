#include "backend.h"

#include <stdlib.h>
#include <string.h>

/*
 * Vulkan Device-Local Buffer Allocation, Bounded Staging Transfers, and Buffer Zeroing.
 */

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits,
                              VkMemoryPropertyFlags req) {
    for (uint32_t i = 0U; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

static uint32_t find_mem_type_ex(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits,
                                 VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0U; i < mp->memoryTypeCount; ++i) {
        if ((type_bits & (1U << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req) &&
            ((mp->memoryTypes[i].propertyFlags & forbid) == 0U)) {
            return i;
        }
    }
    return UINT32_MAX;
}

static const VkBufferUsageFlags k_vk_compute_buf_usage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

static velri_status alloc_buf_locked(velri_backend_device *dev, size_t bytes, size_t align,
                                     VkBufferUsageFlags usage, VkMemoryPropertyFlags properties,
                                     size_t budget, vk_buf **out_buf) {
    *out_buf = nullptr;
    size_t eff_align = 0U, alloc_bytes = 0U;
    velri_status st =
        velri_calc_alloc_bytes(bytes, align, VK_MIN_BUF_ALIGN_BYTES, &eff_align, &alloc_bytes);
    if (st != VELRI_OK) {
        return st;
    }
    (void)eff_align;
    st = velri_vk_activate_locked(dev);
    if (st != VELRI_OK) {
        return st;
    }

    vk_buf *b = (vk_buf *)calloc(1U, sizeof(*b));
    if (!b) {
        return VELRI_ERR_NOMEM;
    }
    VkBufferCreateInfo b_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)alloc_bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (dev->vkCreateBuffer(dev->device, &b_ci, nullptr, &b->buffer) != VK_SUCCESS) {
        free(b);
        return VELRI_ERR_NOMEM;
    }

    VkMemoryRequirements mr;
    dev->vkGetBufferMemoryRequirements(dev->device, b->buffer, &mr);
    uint32_t mtype = find_mem_type(&dev->mem_props, mr.memoryTypeBits, properties);
    if (mtype == UINT32_MAX || mr.size > budget) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        return VELRI_ERR_NOMEM;
    }

    const bool need_bda = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0U;
    VkMemoryAllocateFlagsInfo flags_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo ma = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = need_bda ? (const void *)&flags_info : nullptr,
        .allocationSize = mr.size,
        .memoryTypeIndex = mtype,
    };
    if (dev->vkAllocateMemory(dev->device, &ma, nullptr, &b->memory) != VK_SUCCESS) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        return VELRI_ERR_NOMEM;
    }
    if (dev->vkBindBufferMemory(dev->device, b->buffer, b->memory, 0) != VK_SUCCESS) {
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        return VELRI_ERR_NOMEM;
    }

    if (need_bda) {
        VkBufferDeviceAddressInfo bda_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = b->buffer,
        };
        b->bda = dev->vkGetBufferDeviceAddress(dev->device, &bda_info);
    }
    b->size = alloc_bytes;
    if ((properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        dev->vkMapMemory(dev->device, b->memory, 0, mr.size, 0, &b->host_map) != VK_SUCCESS) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        free(b);
        return VELRI_ERR_NOMEM;
    }
    *out_buf = b;
    return VELRI_OK;
}

velri_status velri_vk_alloc_readback_locked(velri_backend_device *dev, size_t bytes, vk_buf **out) {
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    return alloc_buf_locked(dev, bytes, 4U, VK_BUFFER_USAGE_TRANSFER_DST_BIT, cached, SIZE_MAX,
                            out);
}

velri_status velri_vk_alloc_buf_locked(velri_backend_device *dev, size_t bytes, size_t align,
                                       vk_buf **out_buf) {
    return alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, SIZE_MAX, out_buf);
}

void velri_vk_free_buf_locked(velri_backend_device *dev, vk_buf *b) {
    if (!b) return;
    /* Wait for any pending async uploads so no in-flight DMA references a destroyed VkBuffer. */
    (void)velri_vk_flush_uploads_locked(dev, true);
    if (b->host_map) {
        dev->vkUnmapMemory(dev->device, b->memory);
    }
    if (b->buffer) dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
    if (b->memory) dev->vkFreeMemory(dev->device, b->memory, nullptr);
    free(b);
}

velri_status velri_vk_alloc_step_slot_locked(velri_backend_device *dev, vk_step_slab **out_slab,
                                             uint32_t *out_slot, VkDeviceAddress *out_bda,
                                             vk_gpu_step_params **out_map) {
    *out_slab = nullptr;
    *out_slot = 0U;
    *out_bda = 0U;
    *out_map = nullptr;

    for (vk_step_slab *sl = dev->step_slabs; sl != nullptr; sl = sl->next) {
        for (uint32_t w = 0U; w < VK_STEP_SLAB_SLOTS / 64U; ++w) {
            if (sl->used_mask[w] != UINT64_MAX) {
                uint64_t inv = ~sl->used_mask[w];
                uint32_t bit = 0U;
                while (((inv >> bit) & 1ULL) == 0ULL) {
                    bit++;
                }
                sl->used_mask[w] |= (1ULL << bit);
                uint32_t slot = w * 64U + bit;
                *out_slab = sl;
                *out_slot = slot;
                *out_bda =
                    sl->buf->bda + (VkDeviceAddress)((size_t)slot * sizeof(vk_gpu_step_params));
                *out_map = &((vk_gpu_step_params *)sl->buf->host_map)[slot];
                return VELRI_OK;
            }
        }
    }

    vk_step_slab *sl = (vk_step_slab *)calloc(1U, sizeof(*sl));
    if (!sl) {
        return VELRI_ERR_NOMEM;
    }
    const VkMemoryPropertyFlags host =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    velri_status st = alloc_buf_locked(dev, (size_t)VK_STEP_SLAB_SLOTS * sizeof(vk_gpu_step_params),
                                       64U, k_vk_compute_buf_usage, host, SIZE_MAX, &sl->buf);
    if (st != VELRI_OK) {
        free(sl);
        return st;
    }
    sl->used_mask[0] = 1ULL;
    sl->next = dev->step_slabs;
    dev->step_slabs = sl;

    *out_slab = sl;
    *out_slot = 0U;
    *out_bda = sl->buf->bda;
    *out_map = (vk_gpu_step_params *)sl->buf->host_map;
    return VELRI_OK;
}

void velri_vk_free_step_slot_locked(vk_step_slab *slab, uint32_t slot) {
    if (!slab || slot >= VK_STEP_SLAB_SLOTS) {
        return;
    }
    slab->used_mask[slot / 64U] &= ~(1ULL << (slot % 64U));
}

void velri_vk_free_all_step_slabs_locked(velri_backend_device *dev) {
    if (!dev) {
        return;
    }
    vk_step_slab *sl = dev->step_slabs;
    dev->step_slabs = nullptr;
    while (sl) {
        vk_step_slab *next = sl->next;
        velri_vk_free_buf_locked(dev, sl->buf);
        free(sl);
        sl = next;
    }
}

/* Readbacks are copied by the CPU, so prefer a cached mapping. On devices with a
 * smaller cached heap, the same staging buffer can use any coherent host memory. */
static velri_status bind_staging_memory(velri_backend_device *dev) {
    VkMemoryRequirements req;
    dev->vkGetBufferMemoryRequirements(dev->device, dev->stage_buf, &req);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t available = req.memoryTypeBits;
    velri_status st = VELRI_ERR_UNSUPPORTED;
    while (available != 0U) {
        uint32_t type = find_mem_type(&dev->mem_props, available,
                                      host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type == UINT32_MAX) {
            type = find_mem_type(&dev->mem_props, available, host);
        }
        if (type == UINT32_MAX) {
            break;
        }
        available &= ~(1U << type);
        st = VELRI_ERR_NOMEM;
        VkMemoryAllocateInfo ma = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = type,
        };
        VkDeviceMemory memory;
        if (dev->vkAllocateMemory(dev->device, &ma, nullptr, &memory) != VK_SUCCESS) {
            continue;
        }
        void *mapped;
        if (dev->vkMapMemory(dev->device, memory, 0, req.size, 0, &mapped) != VK_SUCCESS) {
            dev->vkFreeMemory(dev->device, memory, nullptr);
            continue;
        }
        if (dev->vkBindBufferMemory(dev->device, dev->stage_buf, memory, 0) != VK_SUCCESS) {
            dev->vkUnmapMemory(dev->device, memory);
            dev->vkFreeMemory(dev->device, memory, nullptr);
            break;
        }
        dev->stage_mem = memory;
        dev->stage_map = mapped;
        return VELRI_OK;
    }
    return st;
}

velri_status velri_vk_init_staging_buffer(velri_backend_device *dev) {
    static const size_t k_sizes[] = {
        VK_STAGE_MAX_BYTES, 1U * 1024U * 1024U, 256U * 1024U
    };
    for (size_t i = 0U; i < sizeof(k_sizes) / sizeof(k_sizes[0]); ++i) {
        size_t sz = k_sizes[i];
        VkBufferCreateInfo b_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = (VkDeviceSize)sz,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (dev->vkCreateBuffer(dev->device, &b_ci, nullptr, &dev->stage_buf) != VK_SUCCESS) {
            continue;
        }
        velri_status st = bind_staging_memory(dev);
        if (st == VELRI_OK) {
            dev->stage_cap = sz;
            return VELRI_OK;
        }
        dev->vkDestroyBuffer(dev->device, dev->stage_buf, nullptr);
        dev->stage_buf = VK_NULL_HANDLE;
        if (st == VELRI_ERR_UNSUPPORTED) {
            return st;
        }
    }
    return VELRI_ERR_NOMEM;
}

/* ---- 2b. Pipelined Write-Combined Async Upload Ring ---- */

static void destroy_upload_slot_locked(velri_backend_device *dev, vk_upload_slot *s) {
    if (s->fence && dev->vkDestroyFence) {
        dev->vkDestroyFence(dev->device, s->fence, nullptr);
    }
    if (s->pool && dev->vkDestroyCommandPool) {
        dev->vkDestroyCommandPool(dev->device, s->pool, nullptr);
    }
    memset(s, 0, sizeof(*s));
}

void velri_vk_destroy_upload_ring_locked(velri_backend_device *dev) {
    if (!dev) {
        return;
    }
    for (uint32_t i = 0U; i < VK_UPLOAD_RING_SLOTS; ++i) {
        destroy_upload_slot_locked(dev, &dev->upload_ring[i]);
    }
    if (dev->upload_map && dev->upload_mem && dev->vkUnmapMemory) {
        dev->vkUnmapMemory(dev->device, dev->upload_mem);
    }
    if (dev->upload_buf && dev->vkDestroyBuffer) {
        dev->vkDestroyBuffer(dev->device, dev->upload_buf, nullptr);
    }
    if (dev->upload_mem && dev->vkFreeMemory) {
        dev->vkFreeMemory(dev->device, dev->upload_mem, nullptr);
    }
    dev->upload_buf = VK_NULL_HANDLE;
    dev->upload_mem = VK_NULL_HANDLE;
    dev->upload_map = nullptr;
    dev->upload_slot_cap = 0U;
    dev->upload_cur = 0U;
}

/* Uploads are write-only from the CPU, so prefer uncached write-combined host memory
 * (`HOST_VISIBLE | HOST_COHERENT` without `HOST_CACHED`) to avoid CPU cache pollution
 * and maximize PCIe DMA throughput; fall back to any coherent host memory (e.g. UMA). */
static velri_status bind_upload_ring_memory_locked(velri_backend_device *dev, VkBuffer buf,
                                                   VkDeviceMemory *out_mem, void **out_map) {
    *out_mem = VK_NULL_HANDLE;
    *out_map = nullptr;
    VkMemoryRequirements req;
    dev->vkGetBufferMemoryRequirements(dev->device, buf, &req);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t available = req.memoryTypeBits;
    velri_status st = VELRI_ERR_UNSUPPORTED;
    while (available != 0U) {
        uint32_t type = find_mem_type_ex(&dev->mem_props, available, host,
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) {
            type = find_mem_type_ex(&dev->mem_props, available, host,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (type == UINT32_MAX) {
            type = find_mem_type(&dev->mem_props, available, host);
        }
        if (type == UINT32_MAX) {
            break;
        }
        available &= ~(1U << type);
        st = VELRI_ERR_NOMEM;
        VkMemoryAllocateInfo ma = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = type,
        };
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (dev->vkAllocateMemory(dev->device, &ma, nullptr, &memory) != VK_SUCCESS) {
            continue;
        }
        void *mapped = nullptr;
        if (dev->vkMapMemory(dev->device, memory, 0, req.size, 0, &mapped) != VK_SUCCESS) {
            dev->vkFreeMemory(dev->device, memory, nullptr);
            continue;
        }
        if (dev->vkBindBufferMemory(dev->device, buf, memory, 0) != VK_SUCCESS) {
            dev->vkUnmapMemory(dev->device, memory);
            dev->vkFreeMemory(dev->device, memory, nullptr);
            break;
        }
        *out_mem = memory;
        *out_map = mapped;
        return VELRI_OK;
    }
    return st;
}

/* Allocate all `VK_UPLOAD_RING_SLOTS` slices in one contiguous host-mapped buffer and pre-fault
 * every 4 KiB page so weight streaming hits peak PCIe DMA speed from byte 0 with zero lazy
 * `vkAllocateMemory` stalls or cold PTE faults during the first 64 MiB. */
static velri_status ensure_upload_ring_locked(velri_backend_device *dev) {
    if (dev->upload_buf != VK_NULL_HANDLE) {
        return VELRI_OK;
    }
    const size_t max_slot = dev->caps.is_uma ? VK_UPLOAD_UMA_SLOT_BYTES : VK_UPLOAD_SLOT_MAX_BYTES;
    static const size_t k_slot_sizes[] = {
        VK_UPLOAD_SLOT_MAX_BYTES, VK_UPLOAD_UMA_SLOT_BYTES, 1U * 1024U * 1024U, 256U * 1024U
    };

    velri_status st = VELRI_ERR_NOMEM;
    for (size_t i = 0U; i < sizeof(k_slot_sizes) / sizeof(k_slot_sizes[0]); ++i) {
        size_t slot_sz = k_slot_sizes[i];
        if (slot_sz > max_slot) {
            continue;
        }
        size_t total_sz = slot_sz * (size_t)VK_UPLOAD_RING_SLOTS;
        VkBuffer buf = VK_NULL_HANDLE;
        VkBufferCreateInfo b_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = (VkDeviceSize)total_sz,
            .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (dev->vkCreateBuffer(dev->device, &b_ci, nullptr, &buf) != VK_SUCCESS) {
            continue;
        }
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *map = nullptr;
        st = bind_upload_ring_memory_locked(dev, buf, &mem, &map);
        if (st == VELRI_OK) {
            dev->upload_buf = buf;
            dev->upload_mem = mem;
            dev->upload_map = map;
            dev->upload_slot_cap = slot_sz;
            break;
        }
        dev->vkDestroyBuffer(dev->device, buf, nullptr);
        if (st == VELRI_ERR_UNSUPPORTED) {
            return st;
        }
    }
    if (dev->upload_buf == VK_NULL_HANDLE) {
        return (st == VELRI_OK) ? VELRI_ERR_NOMEM : st;
    }

    for (uint32_t i = 0U; i < VK_UPLOAD_RING_SLOTS; ++i) {
        vk_upload_slot *s = &dev->upload_ring[i];
        st = velri_vk_init_cmd_slot(dev, &s->pool, &s->cmd, &s->fence);
        if (st != VELRI_OK) {
            velri_vk_destroy_upload_ring_locked(dev);
            return st;
        }
    }

    /* Pre-fault every 4 KiB page of the mapped staging ring upfront. */
    size_t total_sz = dev->upload_slot_cap * (size_t)VK_UPLOAD_RING_SLOTS;
    volatile uint8_t *vp = (volatile uint8_t *)dev->upload_map;
    for (size_t off = 0U; off < total_sz; off += 4096U) {
        vp[off] = 0U;
    }
    return VELRI_OK;
}

static velri_status submit_upload_slot_locked(velri_backend_device *dev, vk_upload_slot *s) {
    if (!s->recording) {
        return VELRI_OK;
    }
    if (s->used == 0U) {
        s->recording = false;
        return VELRI_OK;
    }
    VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
    };
    dev->vkCmdPipelineBarrier(
        s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0U, 1U, &barrier,
        0U, nullptr, 0U, nullptr);
    if (dev->vkEndCommandBuffer(s->cmd) != VK_SUCCESS ||
        dev->vkResetFences(dev->device, 1U, &s->fence) != VK_SUCCESS) {
        s->recording = false;
        s->used = 0U;
        return VELRI_ERR_EXEC;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &s->cmd,
    };
    if (dev->vkQueueSubmit(dev->queue, 1U, &si, s->fence) != VK_SUCCESS) {
        s->recording = false;
        s->used = 0U;
        return VELRI_ERR_EXEC;
    }
    s->recording = false;
    s->used = 0U;
    s->pending = true;
    return VELRI_OK;
}

static velri_status wait_upload_slot_locked(velri_backend_device *dev, vk_upload_slot *s) {
    if (!s->pending) {
        return VELRI_OK;
    }
    if (dev->vkWaitForFences(dev->device, 1U, &s->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    s->pending = false;
    return VELRI_OK;
}

static velri_status begin_upload_slot_locked(velri_backend_device *dev, vk_upload_slot *s) {
    velri_status st = wait_upload_slot_locked(dev, s);
    if (st != VELRI_OK) {
        return st;
    }
    if (!s->recording) {
        if (dev->vkResetCommandBuffer(s->cmd, 0U) != VK_SUCCESS) {
            return VELRI_ERR_EXEC;
        }
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (dev->vkBeginCommandBuffer(s->cmd, &bi) != VK_SUCCESS) {
            return VELRI_ERR_EXEC;
        }
        s->recording = true;
        s->used = 0U;
        s->last_dst_buf = VK_NULL_HANDLE;
        s->last_dst_end = 0U;
    }
    return VELRI_OK;
}

velri_status velri_vk_flush_uploads_locked(velri_backend_device *dev, bool wait_all) {
    if (!dev || !dev->device) {
        return VELRI_OK;
    }
    velri_status st = VELRI_OK;
    vk_upload_slot *cur = &dev->upload_ring[dev->upload_cur];
    if (cur->recording) {
        st = submit_upload_slot_locked(dev, cur);
        dev->upload_cur = (dev->upload_cur + 1U) % VK_UPLOAD_RING_SLOTS;
    }
    if (wait_all) {
        for (uint32_t i = 0U; i < VK_UPLOAD_RING_SLOTS; ++i) {
            velri_status wst = wait_upload_slot_locked(dev, &dev->upload_ring[i]);
            if (st == VELRI_OK && wst != VELRI_OK) {
                st = wst;
            }
        }
    }
    return st;
}

static velri_status xfer_begin_locked(velri_backend_device *dev) {
    if (dev->vkResetCommandBuffer(dev->xfer_cmd, 0U) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    return (dev->vkBeginCommandBuffer(dev->xfer_cmd, &bi) == VK_SUCCESS) ? VELRI_OK
                                                                         : VELRI_ERR_EXEC;
}

static velri_status xfer_end_submit_locked(velri_backend_device *dev) {
    if (dev->vkEndCommandBuffer(dev->xfer_cmd) != VK_SUCCESS ||
        dev->vkResetFences(dev->device, 1U, &dev->xfer_fence) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &dev->xfer_cmd,
    };
    if (dev->vkQueueSubmit(dev->queue, 1U, &si, dev->xfer_fence) != VK_SUCCESS ||
        dev->vkWaitForFences(dev->device, 1U, &dev->xfer_fence, VK_TRUE, UINT64_MAX) !=
            VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    return VELRI_OK;
}

/* ---- 3. Memory Backend Contract ---- */

/* A small device-local IO arena can accept token IDs through its CPU-visible aperture.
 * Keep shader writes in VRAM and read them back through the cached staging buffer. */
velri_status velri_vk_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                            velri_arena_kind arena_kind, void **out_mem_handle) {
    if (!dev || !out_mem_handle) {
        return VELRI_ERR_INVALID;
    }
    if (arena_kind == VELRI_ARENA_IO && bytes <= VK_MAPPED_IO_MAX_BYTES) {
        const VkMemoryPropertyFlags properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        vk_buf *buf = nullptr;
        velri_os_mutex_lock(dev->mtx);
        velri_status st =
            alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage, properties, SIZE_MAX, &buf);
        velri_os_mutex_unlock(dev->mtx);
        if (st == VELRI_OK) {
            *out_mem_handle = buf;
            return VELRI_OK;
        }
    }
    vk_buf *buf = nullptr;
    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_alloc_buf_locked(dev, bytes, align, &buf);
    if (st == VELRI_OK && arena_kind == VELRI_ARENA_WEIGHT &&
        bytes >= VK_UPLOAD_PREWARM_MIN_BYTES) {
        (void)ensure_upload_ring_locked(dev);
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        return st;
    }
    *out_mem_handle = buf;
    return VELRI_OK;
}

void velri_vk_free(velri_backend_device *dev, void *mem_handle) {
    if (!dev || !mem_handle) {
        return;
    }
    velri_os_mutex_lock(dev->mtx);
    velri_vk_free_buf_locked(dev, (vk_buf *)mem_handle);
    velri_os_mutex_unlock(dev->mtx);
}

void velri_vk_record_readback(velri_backend_device *dev, VkCommandBuffer cmd, VkBuffer src,
                              velri_io_range range, VkBuffer dst) {
    VkMemoryBarrier before = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    VkPipelineStageFlags writers = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_TRANSFER_BIT;
    dev->vkCmdPipelineBarrier(cmd, writers, VK_PIPELINE_STAGE_TRANSFER_BIT, 0U, 1U, &before, 0U,
                              nullptr, 0U, nullptr);
    VkBufferCopy region = {.srcOffset = range.offset, .size = range.bytes};
    dev->vkCmdCopyBuffer(cmd, src, dst, 1U, &region);
    VkMemoryBarrier after = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0U,
                              1U, &after, 0U, nullptr, 0U, nullptr);
}

static velri_status vk_upload_from_ram_locked(velri_backend_device *dev, const vk_buf *vb,
                                              size_t dst_offset, const void *src_ram,
                                              size_t bytes) {
    velri_status st = ensure_upload_ring_locked(dev);
    if (st != VELRI_OK) {
        return st;
    }
    const size_t slot_cap = dev->upload_slot_cap;
    size_t done = 0U;
    while (done < bytes) {
        uint32_t cur_idx = dev->upload_cur;
        vk_upload_slot *s = &dev->upload_ring[cur_idx];
        size_t slot_off = 0U;
        if (s->recording && s->used > 0U) {
            slot_off = (s->used + (VK_UPLOAD_PACK_ALIGN - 1U)) & ~(size_t)(VK_UPLOAD_PACK_ALIGN - 1U);
            if (slot_off >= slot_cap) {
                st = submit_upload_slot_locked(dev, s);
                if (st != VELRI_OK) {
                    return st;
                }
                dev->upload_cur = (dev->upload_cur + 1U) % VK_UPLOAD_RING_SLOTS;
                continue;
            }
        } else {
            st = begin_upload_slot_locked(dev, s);
            if (st != VELRI_OK) {
                return st;
            }
            slot_off = 0U;
        }

        size_t avail = slot_cap - slot_off;
        size_t chunk = bytes - done;
        if (chunk > avail) {
            chunk = avail;
        }
        size_t ring_off = (size_t)cur_idx * slot_cap + slot_off;
        memcpy((uint8_t *)dev->upload_map + ring_off, (const uint8_t *)src_ram + done, chunk);
        /* Guard against WAW hazards if consecutive batched uploads overwrite an earlier range. */
        if (s->used > 0U &&
            (s->last_dst_buf != vb->buffer || dst_offset + done < s->last_dst_end)) {
            VkMemoryBarrier waw = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            dev->vkCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0U, 1U, &waw, 0U, nullptr,
                                      0U, nullptr);
        }
        VkBufferCopy region = {
            .srcOffset = (VkDeviceSize)ring_off,
            .dstOffset = (VkDeviceSize)(dst_offset + done),
            .size = (VkDeviceSize)chunk,
        };
        dev->vkCmdCopyBuffer(s->cmd, dev->upload_buf, vb->buffer, 1U, &region);
        s->used = slot_off + chunk;
        s->last_dst_buf = vb->buffer;
        s->last_dst_end = dst_offset + done + chunk;
        done += chunk;

        /* Immediately dispatch filled slots so GPU PCIe DMA overlaps the next CPU copy. */
        if (s->used >= slot_cap) {
            st = submit_upload_slot_locked(dev, s);
            if (st != VELRI_OK) {
                return st;
            }
            dev->upload_cur = (dev->upload_cur + 1U) % VK_UPLOAD_RING_SLOTS;
        }
    }
    return VELRI_OK;
}

velri_status velri_vk_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                    const void *src_ram, size_t bytes) {
    if (!dev || !dst || !dst->mem_handle || (bytes > 0U && !src_ram)) {
        return VELRI_ERR_INVALID;
    }
    const vk_buf *vb = (const vk_buf *)dst->mem_handle;
    if (dst->byte_offset > vb->size || bytes > vb->size - dst->byte_offset) {
        return VELRI_ERR_INVALID;
    }
    if (bytes == 0U) {
        return VELRI_OK;
    }
    if (vb->host_map) {
        /* Slot IO is private and each preceding batch is complete. The next queue submission
         * makes this coherent host write visible to device accesses. */
        memcpy((uint8_t *)vb->host_map + dst->byte_offset, src_ram, bytes);
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = vk_upload_from_ram_locked(dev, vb, dst->byte_offset, src_ram, bytes);
    velri_os_mutex_unlock(dev->mtx);
    return st;
}

velri_status velri_vk_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                  const velri_buffer_binding *src, size_t bytes) {
    if (!dev || !src || !src->mem_handle || (bytes > 0U && !dst_ram)) {
        return VELRI_ERR_INVALID;
    }
    const vk_buf *vb = (const vk_buf *)src->mem_handle;
    if (src->byte_offset > vb->size || bytes > vb->size - src->byte_offset) {
        return VELRI_ERR_INVALID;
    }
    if (bytes == 0U) {
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_flush_uploads_locked(dev, false);
    size_t done = 0U;
    while (st == VELRI_OK && done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > dev->stage_cap) {
            chunk = dev->stage_cap;
        }
        st = xfer_begin_locked(dev);
        if (st != VELRI_OK) {
            break;
        }
        velri_io_range range = {.offset = src->byte_offset + done, .bytes = chunk};
        velri_vk_record_readback(dev, dev->xfer_cmd, vb->buffer, range, dev->stage_buf);
        st = xfer_end_submit_locked(dev);
        if (st != VELRI_OK) {
            break;
        }
        memcpy((uint8_t *)dst_ram + done, dev->stage_map, chunk);
        done += chunk;
    }
    velri_os_mutex_unlock(dev->mtx);
    return st;
}

velri_status velri_vk_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes) {
    if (!dev || !mem_handle) {
        return VELRI_ERR_INVALID;
    }
    const vk_buf *vb = (const vk_buf *)mem_handle;
    if (bytes > vb->size) {
        return VELRI_ERR_INVALID;
    }
    if (bytes == 0U) {
        return VELRI_OK;
    }
    /* `vkCmdFillBuffer` requires 4-byte-aligned size; zero any 1-3 trailing bytes exactly. */
    size_t fill_sz = bytes & ~(size_t)3U;
    size_t tail = bytes - fill_sz;

    velri_os_mutex_lock(dev->mtx);
    velri_vk_save_pipe_cache_locked(dev);
    velri_status st = velri_vk_flush_uploads_locked(dev, false);
    if (st == VELRI_OK && fill_sz > 0U) {
        st = xfer_begin_locked(dev);
        if (st == VELRI_OK) {
            dev->vkCmdFillBuffer(dev->xfer_cmd, vb->buffer, 0U, (VkDeviceSize)fill_sz, 0U);
            VkMemoryBarrier post_bar = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            dev->vkCmdPipelineBarrier(dev->xfer_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &post_bar, 0U,
                                      nullptr, 0U, nullptr);
            st = xfer_end_submit_locked(dev);
        }
    }
    if (st == VELRI_OK && tail > 0U) {
        static const uint8_t k_zero_tail[4] = {0U, 0U, 0U, 0U};
        st = vk_upload_from_ram_locked(dev, vb, fill_sz, k_zero_tail, tail);
        if (st == VELRI_OK) {
            st = velri_vk_flush_uploads_locked(dev, false);
        }
    }
    velri_os_mutex_unlock(dev->mtx);
    return st;
}
