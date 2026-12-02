#include "backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan Coalescing Block Sub-Allocator, Pooled Split-K Buffers, UVA/UMA Shared Host Memory,
 * Bounded Staging Transfers, Async Upload Ring, and Multi-CmdBuf Queue Submission.
 */

static thread_local uint64_t g_vk_tls_allocs = 0ULL;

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

static const VkBufferUsageFlags k_vk_indirect_buf_usage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

static void set_buf_sharing_mode(const velri_backend_device *dev, VkBufferCreateInfo *ci,
                                 uint32_t qfs[2]) {
    if (dev->has_dedicated_xfer_queue && dev->queue_family != dev->xfer_queue_family) {
        qfs[0] = dev->queue_family;
        qfs[1] = dev->xfer_queue_family;
        ci->sharingMode = VK_SHARING_MODE_CONCURRENT;
        ci->queueFamilyIndexCount = 2U;
        ci->pQueueFamilyIndices = qfs;
    } else {
        ci->sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci->queueFamilyIndexCount = 0U;
        ci->pQueueFamilyIndices = nullptr;
    }
}

/* ---- 1. Coalescing Block Sub-Allocator ---- */

static size_t align_up_size(size_t v, size_t align) {
    if (align <= 1U) {
        return v;
    }
    size_t mask = align - 1U;
    if (v > SIZE_MAX - mask) {
        return SIZE_MAX;
    }
    return (v + mask) & ~mask;
}

static size_t choose_suballoc_block_size(const velri_backend_device *dev, uint32_t mem_type,
                                         size_t budget) {
    VkMemoryPropertyFlags pf = dev->mem_props.memoryTypes[mem_type].propertyFlags;
    const bool is_dev = (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0U;
    const bool is_host = (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U;
    size_t sz = is_dev ? (is_host ? (size_t)VK_SUBALLOC_BAR_BLOCK_BYTES
                                  : (size_t)VK_SUBALLOC_DEV_BLOCK_BYTES)
                       : (size_t)VK_SUBALLOC_HOST_BLOCK_BYTES;
    if (dev->caps.max_alloc_bytes > 0U && sz > dev->caps.max_alloc_bytes) {
        sz = dev->caps.max_alloc_bytes;
    }
    if (budget < sz) {
        sz = budget;
    }
    uint32_t hidx = dev->mem_props.memoryTypes[mem_type].heapIndex;
    if (hidx < dev->mem_props.memoryHeapCount) {
        uint64_t hsz = (uint64_t)dev->mem_props.memoryHeaps[hidx].size;
        if (hsz > 0ULL && (uint64_t)sz > hsz / 4ULL && hsz >= 4U * 1024U * 1024U) {
            size_t quarter = (size_t)(hsz / 4ULL);
            quarter &= ~(size_t)4095U;
            if (quarter >= 1024U * 1024U && quarter < sz) {
                sz = quarter;
            }
        }
    }
    return sz;
}

static bool block_reserve_span(vk_mem_block *blk, size_t req_size, size_t req_align,
                               size_t *out_offset) {
    for (uint32_t i = 0U; i < blk->num_free; ++i) {
        vk_block_span sp = blk->free_spans[i];
        size_t aligned = align_up_size(sp.offset, req_align);
        if (aligned < sp.offset || aligned > sp.offset + sp.size) {
            continue;
        }
        size_t lead = aligned - sp.offset;
        if (sp.size - lead < req_size) {
            continue;
        }
        size_t tail = (sp.size - lead) - req_size;
        if (lead > 0U && tail > 0U) {
            if (blk->num_free == blk->cap_free) {
                uint32_t ncap = blk->cap_free ? blk->cap_free * 2U : 16U;
                vk_block_span *ns =
                    (vk_block_span *)realloc(blk->free_spans, (size_t)ncap * sizeof(*ns));
                if (!ns) {
                    return false;
                }
                blk->free_spans = ns;
                blk->cap_free = ncap;
            }
            memmove(&blk->free_spans[i + 2U], &blk->free_spans[i + 1U],
                    (size_t)(blk->num_free - i - 1U) * sizeof(vk_block_span));
            blk->free_spans[i] = (vk_block_span){.offset = sp.offset, .size = lead};
            blk->free_spans[i + 1U] =
                (vk_block_span){.offset = aligned + req_size, .size = tail};
            blk->num_free++;
        } else if (lead > 0U) {
            blk->free_spans[i] = (vk_block_span){.offset = sp.offset, .size = lead};
        } else if (tail > 0U) {
            blk->free_spans[i] = (vk_block_span){.offset = aligned + req_size, .size = tail};
        } else {
            memmove(&blk->free_spans[i], &blk->free_spans[i + 1U],
                    (size_t)(blk->num_free - i - 1U) * sizeof(vk_block_span));
            blk->num_free--;
        }
        blk->live_allocs++;
        *out_offset = aligned;
        return true;
    }
    return false;
}

static void block_release_span(vk_mem_block *blk, size_t offset, size_t size) {
    if (blk->live_allocs > 0U) {
        blk->live_allocs--;
    }
    uint32_t pos = 0U;
    while (pos < blk->num_free && blk->free_spans[pos].offset < offset) {
        pos++;
    }
    bool merge_left =
        (pos > 0U && blk->free_spans[pos - 1U].offset + blk->free_spans[pos - 1U].size == offset);
    bool merge_right =
        (pos < blk->num_free && offset + size == blk->free_spans[pos].offset);
    if (merge_left && merge_right) {
        blk->free_spans[pos - 1U].size += size + blk->free_spans[pos].size;
        memmove(&blk->free_spans[pos], &blk->free_spans[pos + 1U],
                (size_t)(blk->num_free - pos - 1U) * sizeof(vk_block_span));
        blk->num_free--;
    } else if (merge_left) {
        blk->free_spans[pos - 1U].size += size;
    } else if (merge_right) {
        blk->free_spans[pos].offset = offset;
        blk->free_spans[pos].size += size;
    } else {
        if (blk->num_free == blk->cap_free) {
            uint32_t ncap = blk->cap_free ? blk->cap_free * 2U : 16U;
            vk_block_span *ns =
                (vk_block_span *)realloc(blk->free_spans, (size_t)ncap * sizeof(*ns));
            if (!ns) {
                return; /* Worst case: span stays uncoalesced until block destruction. */
            }
            blk->free_spans = ns;
            blk->cap_free = ncap;
        }
        memmove(&blk->free_spans[pos + 1U], &blk->free_spans[pos],
                (size_t)(blk->num_free - pos) * sizeof(vk_block_span));
        blk->free_spans[pos] = (vk_block_span){.offset = offset, .size = size};
        blk->num_free++;
    }
}

static void destroy_mem_block_locked(velri_backend_device *dev, vk_mem_block *blk) {
    if (!blk) return;
    if (blk->host_map && dev->vkUnmapMemory) {
        dev->vkUnmapMemory(dev->device, blk->memory);
    }
    if (blk->memory && dev->vkFreeMemory) {
        dev->vkFreeMemory(dev->device, blk->memory, nullptr);
        if (dev->live_vk_allocs > 0U) {
            dev->live_vk_allocs--;
        }
    }
    free(blk->free_spans);
    free(blk);
}

void velri_vk_free_all_mem_blocks_locked(velri_backend_device *dev) {
    if (!dev) return;
    vk_mem_block *blk = dev->mem_blocks;
    dev->mem_blocks = nullptr;
    while (blk) {
        vk_mem_block *next = blk->next;
        destroy_mem_block_locked(dev, blk);
        blk = next;
    }
}

static vk_mem_block *alloc_new_mem_block_locked(velri_backend_device *dev, uint32_t mtype,
                                                bool need_bda, bool is_host, size_t block_size) {
    if (dev->max_memory_alloc_count > 0U && dev->live_vk_allocs >= dev->max_memory_alloc_count) {
        return nullptr;
    }
    vk_mem_block *blk = (vk_mem_block *)calloc(1U, sizeof(*blk));
    if (!blk) {
        return nullptr;
    }
    blk->free_spans = (vk_block_span *)calloc(16U, sizeof(*blk->free_spans));
    if (!blk->free_spans) {
        free(blk);
        return nullptr;
    }
    blk->cap_free = 16U;
    blk->num_free = 1U;
    blk->free_spans[0] = (vk_block_span){.offset = 0U, .size = block_size};

    VkMemoryAllocateFlagsInfo flags_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo ma = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = need_bda ? (const void *)&flags_info : nullptr,
        .allocationSize = (VkDeviceSize)block_size,
        .memoryTypeIndex = mtype,
    };
    if (dev->vkAllocateMemory(dev->device, &ma, nullptr, &blk->memory) != VK_SUCCESS) {
        free(blk->free_spans);
        free(blk);
        return nullptr;
    }
    dev->live_vk_allocs++;
    if (is_host &&
        dev->vkMapMemory(dev->device, blk->memory, 0, (VkDeviceSize)block_size, 0, &blk->host_map) !=
            VK_SUCCESS) {
        dev->vkFreeMemory(dev->device, blk->memory, nullptr);
        dev->live_vk_allocs--;
        free(blk->free_spans);
        free(blk);
        return nullptr;
    }
    blk->mem_type = mtype;
    blk->has_bda = need_bda;
    blk->is_host_visible = is_host;
    blk->size = block_size;
    blk->next = dev->mem_blocks;
    dev->mem_blocks = blk;
    return blk;
}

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
    st = velri_vk_activate_locked(dev);
    if (st != VELRI_OK) {
        return st;
    }

    vk_buf *b = (vk_buf *)calloc(1U, sizeof(*b));
    if (!b) {
        return VELRI_ERR_NOMEM;
    }
    uint32_t qfs[2];
    VkBufferCreateInfo b_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = (VkDeviceSize)alloc_bytes,
        .usage = usage,
    };
    set_buf_sharing_mode(dev, &b_ci, qfs);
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
    const bool is_host = (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U;
    size_t bind_align = (size_t)mr.alignment;
    if (bind_align < eff_align) {
        bind_align = eff_align;
    }
    if (bind_align < 256U) {
        bind_align = 256U;
    }

    /* Try coalescing block sub-allocator for small/medium buffers (<= half a block). */
    size_t block_sz = choose_suballoc_block_size(dev, mtype, budget);
    if (block_sz >= 64U * 1024U && (size_t)mr.size <= block_sz / 2U) {
        vk_mem_block *chosen = nullptr;
        size_t sub_off = 0U;
        for (vk_mem_block *blk = dev->mem_blocks; blk != nullptr; blk = blk->next) {
            if (blk->mem_type == mtype && blk->has_bda == need_bda &&
                blk->is_host_visible == is_host &&
                block_reserve_span(blk, (size_t)mr.size, bind_align, &sub_off)) {
                chosen = blk;
                break;
            }
        }
        if (!chosen) {
            vk_mem_block *nb =
                alloc_new_mem_block_locked(dev, mtype, need_bda, is_host, block_sz);
            if (nb && block_reserve_span(nb, (size_t)mr.size, bind_align, &sub_off)) {
                chosen = nb;
            }
        }
        if (chosen) {
            if (dev->vkBindBufferMemory(dev->device, b->buffer, chosen->memory,
                                        (VkDeviceSize)sub_off) != VK_SUCCESS) {
                block_release_span(chosen, sub_off, (size_t)mr.size);
                dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
                free(b);
                return VELRI_ERR_NOMEM;
            }
            g_vk_tls_allocs++;
            b->memory = chosen->memory;
            b->sub_block = chosen;
            b->sub_offset = sub_off;
            b->sub_size = (size_t)mr.size;
            b->size = alloc_bytes;
            if (chosen->host_map) {
                b->host_map = (uint8_t *)chosen->host_map + sub_off;
            }
            if (need_bda) {
                VkBufferDeviceAddressInfo bda_info = {
                    .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                    .buffer = b->buffer,
                };
                b->bda = dev->vkGetBufferDeviceAddress(dev->device, &bda_info);
            }
            *out_buf = b;
            return VELRI_OK;
        }
    }

    /* Dedicated allocation fallback for large slabs or when block creation declined. */
    if (dev->max_memory_alloc_count > 0U && dev->live_vk_allocs >= dev->max_memory_alloc_count) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        return VELRI_ERR_NOMEM;
    }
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
    dev->live_vk_allocs++;
    g_vk_tls_allocs++;
    if (dev->vkBindBufferMemory(dev->device, b->buffer, b->memory, 0) != VK_SUCCESS) {
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        dev->live_vk_allocs--;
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
    if (is_host &&
        dev->vkMapMemory(dev->device, b->memory, 0, mr.size, 0, &b->host_map) != VK_SUCCESS) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        dev->live_vk_allocs--;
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
    const VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    velri_status st = alloc_buf_locked(dev, bytes, 16U, usage, cached, SIZE_MAX, out);
    if (st != VELRI_OK) {
        st = alloc_buf_locked(dev, bytes, 16U, usage, coherent, SIZE_MAX, out);
    }
    return st;
}

velri_status velri_vk_alloc_buf_locked(velri_backend_device *dev, size_t bytes, size_t align,
                                       vk_buf **out_buf) {
    return alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, SIZE_MAX, out_buf);
}

velri_status velri_vk_alloc_indirect_buf_locked(velri_backend_device *dev, size_t bytes,
                                                vk_buf **out_buf) {
    return alloc_buf_locked(dev, bytes, 64U, k_vk_indirect_buf_usage,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, SIZE_MAX, out_buf);
}

velri_status velri_vk_alloc_arg_buf_locked(velri_backend_device *dev, size_t bytes,
                                           vk_buf **out_buf) {
    const VkMemoryPropertyFlags bar = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags coh =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    velri_status st = VELRI_ERR_NOMEM;
    if (bytes <= VK_MAPPED_IO_MAX_BYTES) {
        st = alloc_buf_locked(dev, bytes, 64U, k_vk_compute_buf_usage, bar, SIZE_MAX, out_buf);
    }
    if (st != VELRI_OK) {
        st = alloc_buf_locked(dev, bytes, 64U, k_vk_compute_buf_usage, coh, SIZE_MAX, out_buf);
    }
    return st;
}

velri_status velri_vk_ensure_arg_buf_locked(velri_backend_device *dev, vk_buf **buf_ptr,
                                            size_t min_bytes) {
    if (min_bytes < VK_ARG_BUF_INIT_BYTES) {
        min_bytes = VK_ARG_BUF_INIT_BYTES;
    }
    if (*buf_ptr && (*buf_ptr)->size >= min_bytes) {
        return VELRI_OK;
    }
    size_t target = (*buf_ptr) ? (*buf_ptr)->size * 2U : VK_ARG_BUF_INIT_BYTES;
    while (target < min_bytes) {
        if (target > SIZE_MAX / 2U) {
            target = min_bytes;
            break;
        }
        target *= 2U;
    }
    vk_buf *nb = nullptr;
    velri_status st = velri_vk_alloc_arg_buf_locked(dev, target, &nb);
    if (st != VELRI_OK) {
        return st;
    }
    velri_vk_free_buf_locked(dev, *buf_ptr);
    *buf_ptr = nb;
    return VELRI_OK;
}

void *velri_vk_arg_writer_alloc(vk_arg_writer *w, size_t bytes, uint64_t *out_bda) {
    if (!w || !w->buf || !w->buf->host_map || w->failed) {
        if (w) w->failed = true;
        return nullptr;
    }
    size_t off = align_up_size(w->used, 16U);
    if (off == SIZE_MAX || bytes > w->cap || off > w->cap - bytes) {
        w->failed = true;
        return nullptr;
    }
    w->used = off + bytes;
    if (out_bda) {
        *out_bda = (uint64_t)(w->buf->bda + (VkDeviceAddress)off);
    }
    return (uint8_t *)w->buf->host_map + off;
}

void velri_vk_free_buf_locked(velri_backend_device *dev, vk_buf *b) {
    if (!b) return;
    /* Wait for any pending async uploads so no in-flight DMA references a destroyed VkBuffer. */
    bool any_upload_active = false;
    for (uint32_t i = 0U; i < VK_UPLOAD_RING_SLOTS; ++i) {
        if (dev->upload_ring[i].recording || dev->upload_ring[i].pending) {
            any_upload_active = true;
            break;
        }
    }
    if (any_upload_active) {
        (void)velri_vk_flush_uploads_locked(dev, true);
    }

    if (b->sub_block) {
        if (b->buffer) {
            dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        }
        vk_mem_block *blk = b->sub_block;
        block_release_span(blk, b->sub_offset, b->sub_size);
        if (blk->live_allocs == 0U) {
            /* Keep at most 1 warm empty block per (mem_type, has_bda, is_host_visible). */
            uint32_t empty_same = 0U;
            for (vk_mem_block *it = dev->mem_blocks; it != nullptr; it = it->next) {
                if (it->live_allocs == 0U && it->mem_type == blk->mem_type &&
                    it->has_bda == blk->has_bda && it->is_host_visible == blk->is_host_visible) {
                    empty_same++;
                }
            }
            if (empty_same > 1U) {
                vk_mem_block **pp = &dev->mem_blocks;
                while (*pp && *pp != blk) {
                    pp = &(*pp)->next;
                }
                if (*pp == blk) {
                    *pp = blk->next;
                    destroy_mem_block_locked(dev, blk);
                }
            }
        }
        free(b);
        return;
    }

    if (b->host_map && !b->is_imported_host) {
        dev->vkUnmapMemory(dev->device, b->memory);
    }
    if (b->buffer) dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
    if (b->memory) {
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        if (dev->live_vk_allocs > 0U) {
            dev->live_vk_allocs--;
        }
    }
    free(b);
}

/* ---- 2. Shared Step-Params Slab & Pooled Split-K Buffers ---- */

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

velri_status velri_vk_splitk_reserve_locked(velri_backend_device *dev, size_t target_bytes,
                                            size_t fallback_bytes, bool required) {
    if (target_bytes == 0U) {
        return VELRI_OK;
    }
    if (target_bytes > dev->splitk_high_water) {
        dev->splitk_high_water = target_bytes;
    }
    /* Pre-warm pooled Split-K slots during prepare so pipelined hot-path runs do 0 allocs. */
    uint32_t n_warm = (target_bytes <= 8U * 1024U * 1024U) ? VK_SPLITK_POOL_SIZE : 2U;
    for (uint32_t i = 0U; i < n_warm; ++i) {
        vk_splitk_pool_entry *ei = &dev->splitk_pool[i];
        if (ei->buf && ei->buf->size >= target_bytes) {
            continue;
        }
        if (i == 0U) {
            while (ei->in_use) {
                velri_os_cond_wait(dev->slot_cv, dev->mtx);
            }
            if (ei->buf && ei->buf->size >= target_bytes) {
                continue;
            }
        } else if (ei->in_use) {
            continue;
        }
        vk_buf *nb = nullptr;
        velri_status st = velri_vk_alloc_buf_locked(dev, target_bytes, 256U, &nb);
        if (st != VELRI_OK && fallback_bytes > 0U && target_bytes > fallback_bytes &&
            (!ei->buf || ei->buf->size < fallback_bytes)) {
            st = velri_vk_alloc_buf_locked(dev, fallback_bytes, 256U, &nb);
        }
        if (!nb) {
            if (i == 0U && required) {
                return st;
            }
            break;
        }
        velri_vk_free_buf_locked(dev, ei->buf);
        ei->buf = nb;
    }
    return VELRI_OK;
}

velri_status velri_vk_splitk_acquire_locked(velri_backend_device *dev, size_t min_bytes,
                                            int *out_idx, vk_buf **out_buf) {
    *out_idx = -1;
    *out_buf = nullptr;
    if (min_bytes == 0U) {
        return VELRI_OK;
    }
    for (;;) {
        /* 1. Prefer an idle pool buffer that is already large enough (0 allocs). */
        for (uint32_t i = 0U; i < VK_SPLITK_POOL_SIZE; ++i) {
            if (!dev->splitk_pool[i].in_use && dev->splitk_pool[i].buf &&
                dev->splitk_pool[i].buf->size >= min_bytes) {
                dev->splitk_pool[i].in_use = true;
                *out_idx = (int)i;
                *out_buf = dev->splitk_pool[i].buf;
                return VELRI_OK;
            }
        }
        /* 2. Otherwise claim any idle pool slot and allocate/grow it. */
        int free_idx = -1;
        for (uint32_t i = 0U; i < VK_SPLITK_POOL_SIZE; ++i) {
            if (!dev->splitk_pool[i].in_use) {
                free_idx = (int)i;
                break;
            }
        }
        if (free_idx >= 0) {
            size_t want = (min_bytes > dev->splitk_high_water) ? min_bytes : dev->splitk_high_water;
            vk_buf *nb = nullptr;
            velri_status st = velri_vk_alloc_buf_locked(dev, want, 256U, &nb);
            if (st != VELRI_OK && want > min_bytes) {
                st = velri_vk_alloc_buf_locked(dev, min_bytes, 256U, &nb);
            }
            if (st != VELRI_OK) {
                return st;
            }
            velri_vk_free_buf_locked(dev, dev->splitk_pool[free_idx].buf);
            dev->splitk_pool[free_idx].buf = nb;
            dev->splitk_pool[free_idx].in_use = true;
            *out_idx = free_idx;
            *out_buf = nb;
            return VELRI_OK;
        }
        /* 3. All 4 concurrent Split-K slots are active; wait for one to finish. */
        velri_os_cond_wait(dev->slot_cv, dev->mtx);
    }
}

void velri_vk_free_splitk_pool_locked(velri_backend_device *dev) {
    if (!dev) return;
    for (uint32_t i = 0U; i < VK_SPLITK_POOL_SIZE; ++i) {
        velri_vk_free_buf_locked(dev, dev->splitk_pool[i].buf);
        dev->splitk_pool[i].buf = nullptr;
        dev->splitk_pool[i].in_use = false;
    }
    dev->splitk_high_water = 0U;
}

/* ---- 3. Staging Buffer & Async Upload Ring ---- */

static velri_status bind_staging_memory(velri_backend_device *dev) {
    VkMemoryRequirements req;
    dev->vkGetBufferMemoryRequirements(dev->device, dev->stage_buf, &req);
    const VkMemoryPropertyFlags host =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t available = req.memoryTypeBits;
    velri_status st = VELRI_ERR_UNSUPPORTED;
    while (available != 0U) {
        uint32_t type =
            find_mem_type(&dev->mem_props, available, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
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
        dev->live_vk_allocs++;
        g_vk_tls_allocs++;
        void *mapped;
        if (dev->vkMapMemory(dev->device, memory, 0, req.size, 0, &mapped) != VK_SUCCESS) {
            dev->vkFreeMemory(dev->device, memory, nullptr);
            dev->live_vk_allocs--;
            continue;
        }
        if (dev->vkBindBufferMemory(dev->device, dev->stage_buf, memory, 0) != VK_SUCCESS) {
            dev->vkUnmapMemory(dev->device, memory);
            dev->vkFreeMemory(dev->device, memory, nullptr);
            dev->live_vk_allocs--;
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
        if (dev->live_vk_allocs > 0U) {
            dev->live_vk_allocs--;
        }
    }
    dev->upload_buf = VK_NULL_HANDLE;
    dev->upload_mem = VK_NULL_HANDLE;
    dev->upload_map = nullptr;
    dev->upload_slot_cap = 0U;
    dev->upload_cur = 0U;
}

static velri_status bind_upload_ring_memory_locked(velri_backend_device *dev, VkBuffer buf,
                                                   VkDeviceMemory *out_mem, void **out_map) {
    *out_mem = VK_NULL_HANDLE;
    *out_map = nullptr;
    VkMemoryRequirements req;
    dev->vkGetBufferMemoryRequirements(dev->device, buf, &req);
    const VkMemoryPropertyFlags host =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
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
        dev->live_vk_allocs++;
        g_vk_tls_allocs++;
        void *mapped = nullptr;
        if (dev->vkMapMemory(dev->device, memory, 0, req.size, 0, &mapped) != VK_SUCCESS) {
            dev->vkFreeMemory(dev->device, memory, nullptr);
            dev->live_vk_allocs--;
            continue;
        }
        if (dev->vkBindBufferMemory(dev->device, buf, memory, 0) != VK_SUCCESS) {
            dev->vkUnmapMemory(dev->device, memory);
            dev->vkFreeMemory(dev->device, memory, nullptr);
            dev->live_vk_allocs--;
            break;
        }
        *out_mem = memory;
        *out_map = mapped;
        return VELRI_OK;
    }
    return st;
}

static velri_status ensure_upload_cmds_locked(velri_backend_device *dev) {
    if (dev->upload_ring[0].pool != VK_NULL_HANDLE) {
        return VELRI_OK;
    }
    for (uint32_t i = 0U; i < VK_UPLOAD_RING_SLOTS; ++i) {
        vk_upload_slot *s = &dev->upload_ring[i];
        velri_status st =
            velri_vk_init_cmd_slot_on(dev, dev->xfer_queue_family, &s->pool, &s->cmd, &s->fence);
        if (st != VELRI_OK) {
            for (uint32_t j = 0U; j < i; ++j) {
                destroy_upload_slot_locked(dev, &dev->upload_ring[j]);
            }
            return st;
        }
    }
    return VELRI_OK;
}

static velri_status ensure_upload_ring_locked(velri_backend_device *dev) {
    velri_status st = ensure_upload_cmds_locked(dev);
    if (st != VELRI_OK) {
        return st;
    }
    if (dev->upload_buf != VK_NULL_HANDLE) {
        return VELRI_OK;
    }
    const size_t max_slot = dev->caps.is_uma ? VK_UPLOAD_UMA_SLOT_BYTES : VK_UPLOAD_SLOT_MAX_BYTES;
    static const size_t k_slot_sizes[] = {
        VK_UPLOAD_SLOT_MAX_BYTES, VK_UPLOAD_UMA_SLOT_BYTES, 1U * 1024U * 1024U, 256U * 1024U
    };

    st = VELRI_ERR_NOMEM;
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
        s->wait_compute_val = 0ULL;
        return VELRI_OK;
    }
    if (dev->vkEndCommandBuffer(s->cmd) != VK_SUCCESS ||
        dev->vkResetFences(dev->device, 1U, &s->fence) != VK_SUCCESS) {
        s->recording = false;
        s->used = 0U;
        s->wait_compute_val = 0ULL;
        return VELRI_ERR_EXEC;
    }
    VkSemaphoreSubmitInfo waits[2];
    uint32_t n_waits = 0U;
    if (s->wait_compute_val > 0ULL) {
        waits[n_waits++] = (VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = dev->compute_timeline,
            .value = s->wait_compute_val,
            .stageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        };
    }
    if (dev->xfer_timeline_val > dev->compute_waited_xfer_val) {
        waits[n_waits++] = (VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = dev->xfer_timeline,
            .value = dev->xfer_timeline_val,
            .stageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
        };
    }
    uint64_t next_xfer_val = dev->xfer_timeline_val + 1ULL;
    VkSemaphoreSubmitInfo sig_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = dev->xfer_timeline,
        .value = next_xfer_val,
        .stageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
    };
    VkCommandBufferSubmitInfo cb_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = s->cmd,
    };
    VkSubmitInfo2 si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = n_waits,
        .pWaitSemaphoreInfos = n_waits ? waits : nullptr,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cb_info,
        .signalSemaphoreInfoCount = 1U,
        .pSignalSemaphoreInfos = &sig_info,
    };
    if (dev->vkQueueSubmit2(dev->xfer_queue, 1U, &si, s->fence) != VK_SUCCESS) {
        s->recording = false;
        s->used = 0U;
        s->wait_compute_val = 0ULL;
        return VELRI_ERR_EXEC;
    }
    dev->xfer_timeline_val = next_xfer_val;
    s->recording = false;
    s->used = 0U;
    s->wait_compute_val = 0ULL;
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
        s->wait_compute_val = 0ULL;
        s->last_dst_buf = VK_NULL_HANDLE;
        s->dst_min_start = SIZE_MAX;
        s->dst_max_end = 0U;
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

static velri_status xfer_end_submit_async_locked(velri_backend_device *dev,
                                                 VkPipelineStageFlags2 wait_stage,
                                                 VkPipelineStageFlags2 sig_stage,
                                                 uint64_t *out_wait_val) {
    *out_wait_val = 0ULL;
    if (dev->vkEndCommandBuffer(dev->xfer_cmd) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    VkSemaphoreSubmitInfo waits[2];
    uint32_t n_waits = 0U;
    if (dev->compute_timeline_val > 0ULL) {
        waits[n_waits++] = (VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = dev->compute_timeline,
            .value = dev->compute_timeline_val,
            .stageMask = wait_stage,
        };
    }
    if (dev->xfer_timeline_val > 0ULL) {
        waits[n_waits++] = (VkSemaphoreSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = dev->xfer_timeline,
            .value = dev->xfer_timeline_val,
            .stageMask = wait_stage,
        };
    }
    uint64_t next_xfer_val = dev->xfer_timeline_val + 1ULL;
    VkSemaphoreSubmitInfo sig_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = dev->xfer_timeline,
        .value = next_xfer_val,
        .stageMask = sig_stage,
    };
    VkCommandBufferSubmitInfo cb_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = dev->xfer_cmd,
    };
    VkSubmitInfo2 si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = n_waits,
        .pWaitSemaphoreInfos = n_waits ? waits : nullptr,
        .commandBufferInfoCount = 1U,
        .pCommandBufferInfos = &cb_info,
        .signalSemaphoreInfoCount = 1U,
        .pSignalSemaphoreInfos = &sig_info,
    };
    if (dev->vkQueueSubmit2(dev->xfer_queue, 1U, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    dev->xfer_timeline_val = next_xfer_val;
    *out_wait_val = next_xfer_val;
    return VELRI_OK;
}

static velri_status wait_xfer_timeline(velri_backend_device *dev, uint64_t val) {
    VkSemaphoreWaitInfo wi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1U,
        .pSemaphores = &dev->xfer_timeline,
        .pValues = &val,
    };
    return (dev->vkWaitSemaphores(dev->device, &wi, UINT64_MAX) == VK_SUCCESS) ? VELRI_OK
                                                                               : VELRI_ERR_EXEC;
}

velri_status velri_vk_submit_compute_multi_locked(velri_backend_device *dev,
                                                  const VkCommandBuffer *cmds, uint32_t num_cmds,
                                                  VkFence fence) {
    if (!cmds || num_cmds == 0U || num_cmds > 4U) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_vk_flush_uploads_locked(dev, false);
    if (st != VELRI_OK) {
        return st;
    }
    if (dev->vkResetFences(dev->device, 1U, &fence) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    VkSemaphoreSubmitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = dev->xfer_timeline,
        .value = dev->xfer_timeline_val,
        .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    };
    const bool need_wait = dev->xfer_timeline_val > dev->compute_waited_xfer_val;
    uint64_t next_compute_val = dev->compute_timeline_val + 1ULL;
    VkSemaphoreSubmitInfo sig_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = dev->compute_timeline,
        .value = next_compute_val,
        .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
    };
    VkCommandBufferSubmitInfo cb_infos[4];
    for (uint32_t i = 0U; i < num_cmds; ++i) {
        cb_infos[i] = (VkCommandBufferSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmds[i],
        };
    }
    VkSubmitInfo2 si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = need_wait ? 1U : 0U,
        .pWaitSemaphoreInfos = need_wait ? &wait_info : nullptr,
        .commandBufferInfoCount = num_cmds,
        .pCommandBufferInfos = cb_infos,
        .signalSemaphoreInfoCount = 1U,
        .pSignalSemaphoreInfos = &sig_info,
    };
    if (dev->vkQueueSubmit2(dev->queue, 1U, &si, fence) != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    if (need_wait) {
        dev->compute_waited_xfer_val = dev->xfer_timeline_val;
    }
    dev->prev_compute_timeline_val = dev->compute_timeline_val;
    dev->compute_timeline_val = next_compute_val;
    return VELRI_OK;
}

velri_status velri_vk_submit_compute_locked(velri_backend_device *dev, VkCommandBuffer cmd,
                                            VkFence fence) {
    return velri_vk_submit_compute_multi_locked(dev, &cmd, 1U, fence);
}

/* ---- 4. Memory Backend Contract ---- */

velri_status velri_vk_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                            velri_arena_kind arena_kind, void **out_mem_handle) {
    if (!dev || !out_mem_handle) {
        return VELRI_ERR_INVALID;
    }
    if (dev->caps.is_uma && dev->enable_uva && arena_kind != VELRI_ARENA_SCRATCH) {
        const VkMemoryPropertyFlags uma_cached = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        const VkMemoryPropertyFlags uma_coherent = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        vk_buf *buf = nullptr;
        velri_os_mutex_lock(dev->mtx);
        velri_status st = alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage, uma_cached,
                                           SIZE_MAX, &buf);
        if (st != VELRI_OK) {
            st = alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage, uma_coherent,
                                  SIZE_MAX, &buf);
        }
        velri_os_mutex_unlock(dev->mtx);
        if (st == VELRI_OK) {
            buf->is_shared_host = true;
            *out_mem_handle = buf;
            return VELRI_OK;
        }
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
    if (st == VELRI_OK &&
        ((arena_kind == VELRI_ARENA_WEIGHT && bytes >= VK_UPLOAD_PREWARM_MIN_BYTES) ||
         arena_kind == VELRI_ARENA_IO)) {
        (void)ensure_upload_ring_locked(dev);
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        return st;
    }
    *out_mem_handle = buf;
    return VELRI_OK;
}

velri_status velri_vk_alloc_shared_host(velri_backend_device *dev, size_t bytes, size_t align,
                                        void **out_mem_handle, void **out_host_ptr) {
    if (!dev || !out_mem_handle || !out_host_ptr) {
        return VELRI_ERR_INVALID;
    }
    *out_mem_handle = nullptr;
    *out_host_ptr = nullptr;
    if (!dev->enable_uva || !dev->caps.supports_direct_host_access) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const size_t budget =
        dev->caps.direct_host_budget_bytes ? dev->caps.direct_host_budget_bytes : SIZE_MAX;
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    vk_buf *buf = nullptr;
    velri_status st = VELRI_ERR_NOMEM;
    velri_os_mutex_lock(dev->mtx);
    if (dev->caps.is_uma) {
        st = alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage,
                              cached | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, budget, &buf);
    }
    if (st != VELRI_OK) {
        st = alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage, cached, budget, &buf);
    }
    if (st != VELRI_OK) {
        st = alloc_buf_locked(dev, bytes, align, k_vk_compute_buf_usage, coherent, budget, &buf);
    }
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        return st;
    }
    buf->is_shared_host = true;
    *out_mem_handle = buf;
    *out_host_ptr = buf->host_map;
    return VELRI_OK;
}

#ifdef __linux__
/* VK_EXT_external_memory_host (HOST_ALLOCATION_BIT_EXT) requires writable host pages; passing
 * PROT_READ file mmaps or .rodata causes kernel FOLL_WRITE faults that can poison driver state. */
static bool linux_range_is_rw_mapped(uintptr_t start, size_t len) {
    if (len == 0U || start > UINTPTR_MAX - len) {
        return false;
    }
    const uintptr_t end = start + len;
    FILE *fp = fopen("/proc/self/maps", "r");
    if (!fp) {
        return false;
    }
    uintptr_t covered = start;
    char line[512];
    while (fgets(line, (int)sizeof(line), fp)) {
        unsigned long long lo = 0ULL, hi = 0ULL;
        char perms[8] = {0};
        if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) {
            continue;
        }
        if ((uintptr_t)hi <= covered) {
            continue;
        }
        if ((uintptr_t)lo > covered) {
            break;
        }
        if (perms[0] != 'r' || perms[1] != 'w') {
            break;
        }
        covered = (uintptr_t)hi;
        if (covered >= end) {
            fclose(fp);
            return true;
        }
    }
    fclose(fp);
    return false;
}
#endif

velri_status velri_vk_import_host_ptr(velri_backend_device *dev, const void *host_ptr,
                                      size_t bytes, bool read_only, void **out_mem_handle,
                                      size_t *out_base_offset) {
    if (!dev || !host_ptr || bytes == 0U || !out_mem_handle || !out_base_offset) {
        return VELRI_ERR_INVALID;
    }
    *out_mem_handle = nullptr;
    *out_base_offset = 0U;
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    if (!dev->enable_uva || !dev->ext_external_memory_host || dev->min_host_ptr_align == 0U) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const size_t align = dev->min_host_ptr_align;
    const uintptr_t raw = (uintptr_t)host_ptr;
    const uintptr_t base = raw & ~(uintptr_t)(align - 1U);
    const size_t lead = (size_t)(raw - base);
    if (bytes > SIZE_MAX - lead || lead + bytes > SIZE_MAX - (align - 1U)) {
        return VELRI_ERR_OVERFLOW;
    }
    const size_t aligned_bytes = (lead + bytes + (align - 1U)) & ~(align - 1U);
    if (dev->caps.max_buffer_bytes > 0U && aligned_bytes > dev->caps.max_buffer_bytes) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (dev->caps.max_alloc_bytes > 0U && aligned_bytes > dev->caps.max_alloc_bytes) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (dev->caps.direct_host_budget_bytes > 0U &&
        aligned_bytes > dev->caps.direct_host_budget_bytes) {
        return VELRI_ERR_UNSUPPORTED;
    }
#ifdef __linux__
    if (!linux_range_is_rw_mapped(base, aligned_bytes)) {
        return VELRI_ERR_UNSUPPORTED;
    }
#endif

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    if (st != VELRI_OK) {
        velri_os_mutex_unlock(dev->mtx);
        return st;
    }
    if (!dev->vkGetMemoryHostPointerPropertiesEXT) {
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }

    VkMemoryHostPointerPropertiesEXT hp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    };
    if (dev->vkGetMemoryHostPointerPropertiesEXT(
            dev->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            (const void *)base, &hp) != VK_SUCCESS ||
        hp.memoryTypeBits == 0U) {
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }

    vk_buf *b = (vk_buf *)calloc(1U, sizeof(*b));
    if (!b) {
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_NOMEM;
    }
    VkExternalMemoryBufferCreateInfo ext_buf_ci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
    };
    uint32_t qfs[2];
    VkBufferCreateInfo b_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_buf_ci,
        .size = (VkDeviceSize)aligned_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 (read_only ? 0U : VK_BUFFER_USAGE_TRANSFER_DST_BIT),
    };
    set_buf_sharing_mode(dev, &b_ci, qfs);
    if (dev->vkCreateBuffer(dev->device, &b_ci, nullptr, &b->buffer) != VK_SUCCESS) {
        free(b);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }

    VkMemoryRequirements mr;
    dev->vkGetBufferMemoryRequirements(dev->device, b->buffer, &mr);
    if (mr.size > (VkDeviceSize)aligned_bytes ||
        (mr.alignment > 0U && ((size_t)base % (size_t)mr.alignment) != 0U)) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }

    const uint32_t valid_bits = mr.memoryTypeBits & hp.memoryTypeBits;
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mtype = find_mem_type(&dev->mem_props, valid_bits, cached);
    if (mtype == UINT32_MAX) {
        mtype = find_mem_type(&dev->mem_props, valid_bits, coherent);
    }
    if (mtype == UINT32_MAX) {
        mtype = find_mem_type(&dev->mem_props, valid_bits, 0U);
    }
    if (mtype == UINT32_MAX) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }

    VkImportMemoryHostPointerInfoEXT import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = (void *)base,
    };
    VkMemoryAllocateFlagsInfo flags_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .pNext = &import_info,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo ma = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &flags_info,
        .allocationSize = (VkDeviceSize)aligned_bytes,
        .memoryTypeIndex = mtype,
    };
    if (dev->vkAllocateMemory(dev->device, &ma, nullptr, &b->memory) != VK_SUCCESS) {
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }
    dev->live_vk_allocs++;
    g_vk_tls_allocs++;
    if (dev->vkBindBufferMemory(dev->device, b->buffer, b->memory, 0) != VK_SUCCESS) {
        dev->vkFreeMemory(dev->device, b->memory, nullptr);
        dev->live_vk_allocs--;
        dev->vkDestroyBuffer(dev->device, b->buffer, nullptr);
        free(b);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_UNSUPPORTED;
    }
    VkBufferDeviceAddressInfo bda_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = b->buffer,
    };
    b->bda = dev->vkGetBufferDeviceAddress(dev->device, &bda_info);
    b->size = aligned_bytes;
    b->host_map = read_only ? nullptr : (void *)base;
    b->is_shared_host = !read_only;
    b->is_imported_host = true;
    velri_os_mutex_unlock(dev->mtx);

    *out_mem_handle = b;
    *out_base_offset = lead;
    return VELRI_OK;
#else
    (void)read_only;
    return VELRI_ERR_UNSUPPORTED;
#endif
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
    VkPipelineStageFlags writers =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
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
                                              size_t bytes, uint64_t wait_compute_val) {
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
            slot_off =
                (s->used + (VK_UPLOAD_PACK_ALIGN - 1U)) & ~(size_t)(VK_UPLOAD_PACK_ALIGN - 1U);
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
        if (wait_compute_val > s->wait_compute_val) {
            s->wait_compute_val = wait_compute_val;
        }

        size_t avail = slot_cap - slot_off;
        size_t chunk = bytes - done;
        if (chunk > avail) {
            chunk = avail;
        }
        size_t ring_off = (size_t)cur_idx * slot_cap + slot_off;
        memcpy((uint8_t *)dev->upload_map + ring_off, (const uint8_t *)src_ram + done, chunk);

        size_t new_start = dst_offset + done;
        size_t new_end = new_start + chunk;
        /* Guard against WAW hazards only on actual range overlap within the destination buffer. */
        if (s->used > 0U && s->last_dst_buf == vb->buffer && new_start < s->dst_max_end &&
            new_end > s->dst_min_start) {
            VkMemoryBarrier waw = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            dev->vkCmdPipelineBarrier(s->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0U, 1U, &waw, 0U, nullptr,
                                      0U, nullptr);
            s->dst_min_start = new_start;
            s->dst_max_end = new_end;
        } else if (s->used == 0U || s->last_dst_buf != vb->buffer) {
            s->last_dst_buf = vb->buffer;
            s->dst_min_start = new_start;
            s->dst_max_end = new_end;
        } else {
            if (new_start < s->dst_min_start) s->dst_min_start = new_start;
            if (new_end > s->dst_max_end) s->dst_max_end = new_end;
        }

        VkBufferCopy region = {
            .srcOffset = (VkDeviceSize)ring_off,
            .dstOffset = (VkDeviceSize)new_start,
            .size = (VkDeviceSize)chunk,
        };
        dev->vkCmdCopyBuffer(s->cmd, dev->upload_buf, vb->buffer, 1U, &region);
        s->used = slot_off + chunk;
        done += chunk;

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
        memcpy((uint8_t *)vb->host_map + dst->byte_offset, src_ram, bytes);
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = vk_upload_from_ram_locked(dev, vb, dst->byte_offset, src_ram, bytes, 0ULL);
    velri_os_mutex_unlock(dev->mtx);
    return st;
}

velri_status velri_vk_copy_from_ram_async(velri_backend_device *dev,
                                          const velri_buffer_binding *dst, const void *src_ram,
                                          size_t bytes) {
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
        memcpy((uint8_t *)vb->host_map + dst->byte_offset, src_ram, bytes);
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = vk_upload_from_ram_locked(dev, vb, dst->byte_offset, src_ram, bytes,
                                                dev->prev_compute_timeline_val);
    if (st == VELRI_OK) {
        st = velri_vk_flush_uploads_locked(dev, false);
    }
    velri_os_mutex_unlock(dev->mtx);
    return st;
}

velri_status velri_vk_copy_uva_to_device_async(velri_backend_device *dev,
                                               const velri_buffer_binding *dst,
                                               const velri_buffer_binding *src_uva, size_t bytes) {
    if (!dev || !dst || !dst->mem_handle || !src_uva || !src_uva->mem_handle || dst->is_host_ptr ||
        src_uva->is_host_ptr) {
        return VELRI_ERR_INVALID;
    }
    const vk_buf *dst_vb = (const vk_buf *)dst->mem_handle;
    const vk_buf *src_vb = (const vk_buf *)src_uva->mem_handle;
    if (dst->byte_offset > dst_vb->size || bytes > dst_vb->size - dst->byte_offset ||
        src_uva->byte_offset > src_vb->size || bytes > src_vb->size - src_uva->byte_offset) {
        return VELRI_ERR_INVALID;
    }
    if (bytes == 0U) {
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    if (st == VELRI_OK) {
        st = ensure_upload_cmds_locked(dev);
    }
    if (st == VELRI_OK) {
        vk_upload_slot *cur = &dev->upload_ring[dev->upload_cur];
        if (cur->recording) {
            st = submit_upload_slot_locked(dev, cur);
            dev->upload_cur = (dev->upload_cur + 1U) % VK_UPLOAD_RING_SLOTS;
        }
    }
    if (st == VELRI_OK) {
        vk_upload_slot *s = &dev->upload_ring[dev->upload_cur];
        st = begin_upload_slot_locked(dev, s);
        if (st == VELRI_OK) {
            VkBufferCopy region = {
                .srcOffset = (VkDeviceSize)src_uva->byte_offset,
                .dstOffset = (VkDeviceSize)dst->byte_offset,
                .size = (VkDeviceSize)bytes,
            };
            dev->vkCmdCopyBuffer(s->cmd, src_vb->buffer, dst_vb->buffer, 1U, &region);
            s->used = 1U;
            s->wait_compute_val = dev->prev_compute_timeline_val;
            st = submit_upload_slot_locked(dev, s);
            dev->upload_cur = (dev->upload_cur + 1U) % VK_UPLOAD_RING_SLOTS;
        }
    }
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
    if (vb->host_map && vb->is_shared_host) {
        memcpy(dst_ram, (const uint8_t *)vb->host_map + src->byte_offset, bytes);
        return VELRI_OK;
    }

    velri_os_mutex_lock(dev->readback_mtx);
    velri_status st = VELRI_OK;
    size_t done = 0U;
    while (st == VELRI_OK && done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > dev->stage_cap) {
            chunk = dev->stage_cap;
        }
        uint64_t wait_val = 0ULL;
        velri_os_mutex_lock(dev->mtx);
        st = velri_vk_flush_uploads_locked(dev, false);
        if (st == VELRI_OK) {
            st = xfer_begin_locked(dev);
        }
        if (st == VELRI_OK) {
            VkBufferCopy region = {
                .srcOffset = (VkDeviceSize)(src->byte_offset + done),
                .dstOffset = 0U,
                .size = (VkDeviceSize)chunk,
            };
            dev->vkCmdCopyBuffer(dev->xfer_cmd, vb->buffer, dev->stage_buf, 1U, &region);
            VkMemoryBarrier after = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            dev->vkCmdPipelineBarrier(dev->xfer_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_HOST_BIT, 0U, 1U, &after, 0U, nullptr, 0U,
                                      nullptr);
            st = xfer_end_submit_async_locked(dev, VK_PIPELINE_STAGE_2_COPY_BIT,
                                              VK_PIPELINE_STAGE_2_COPY_BIT, &wait_val);
        }
        velri_os_mutex_unlock(dev->mtx);
        if (st != VELRI_OK) {
            break;
        }
        st = wait_xfer_timeline(dev, wait_val);
        if (st != VELRI_OK) {
            break;
        }
        memcpy((uint8_t *)dst_ram + done, dev->stage_map, chunk);
        done += chunk;
    }
    velri_os_mutex_unlock(dev->readback_mtx);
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
    if (vb->host_map) {
        memset(vb->host_map, 0, bytes);
        return VELRI_OK;
    }
    size_t fill_sz = bytes & ~(size_t)3U;
    size_t tail = bytes - fill_sz;

    velri_os_mutex_lock(dev->readback_mtx);
    velri_status st = VELRI_OK;
    uint64_t wait_val = 0ULL;
    bool need_wait = false;

    velri_os_mutex_lock(dev->mtx);
    st = velri_vk_flush_uploads_locked(dev, false);
    if (st == VELRI_OK && fill_sz > 0U) {
        st = xfer_begin_locked(dev);
        if (st == VELRI_OK) {
            dev->vkCmdFillBuffer(dev->xfer_cmd, vb->buffer, 0U, (VkDeviceSize)fill_sz, 0U);
            st = xfer_end_submit_async_locked(dev, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                              VK_PIPELINE_STAGE_2_CLEAR_BIT, &wait_val);
            need_wait = (st == VELRI_OK);
        }
    }
    velri_os_mutex_unlock(dev->mtx);

    if (need_wait) {
        st = wait_xfer_timeline(dev, wait_val);
    }
    if (st == VELRI_OK && tail > 0U) {
        static const uint8_t k_zero_tail[4] = {0U, 0U, 0U, 0U};
        velri_os_mutex_lock(dev->mtx);
        st = vk_upload_from_ram_locked(dev, vb, fill_sz, k_zero_tail, tail, 0ULL);
        if (st == VELRI_OK) {
            st = velri_vk_flush_uploads_locked(dev, false);
        }
        velri_os_mutex_unlock(dev->mtx);
    }
    velri_os_mutex_unlock(dev->readback_mtx);
    return st;
}

uint64_t velri_vk_query_alloc_count(const velri_backend_device *dev) {
    (void)dev;
    return g_vk_tls_allocs;
}
