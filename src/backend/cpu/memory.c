#include "backend.h"
#include <string.h>

/*
 * CPU Backend Memory Management and Native W8A8 Weight Packing.
 */

velri_status velri_cpu_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena_kind, void **out_mem_handle) {
    (void)dev;
    (void)arena_kind;
    if (!out_mem_handle) {
        return VELRI_ERR_INVALID;
    }
    size_t eff_align = 0U, alloc_bytes = 0U;
    velri_status st =
        velri_calc_alloc_bytes(bytes, align, CPU_MIN_ALIGN_BYTES, &eff_align, &alloc_bytes);
    if (st != VELRI_OK) {
        return st;
    }
    void *p = velri_os_aligned_alloc(eff_align, alloc_bytes);
    if (!p) {
        return VELRI_ERR_NOMEM;
    }
    *out_mem_handle = p;
    return VELRI_OK;
}

void velri_cpu_free(velri_backend_device *dev, void *mem_handle) {
    (void)dev;
    velri_os_aligned_free(mem_handle);
}

velri_status velri_cpu_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                   const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    if (!dst_ram || !velri_binding_range_valid(src, bytes)) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memcpy(dst_ram, velri_binding_cptr(src), bytes);
    }
    return VELRI_OK;
}

velri_status velri_cpu_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                     const void *src_ram, size_t bytes) {
    (void)dev;
    if (!src_ram || !velri_binding_range_valid(dst, bytes)) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memcpy(velri_binding_ptr(dst), src_ram, bytes);
    }
    return VELRI_OK;
}

velri_status velri_cpu_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes) {
    if (!dev || !mem_handle) {
        return VELRI_ERR_INVALID;
    }
    if (bytes > 0U) {
        memset(mem_handle, 0, bytes);
    }
    return VELRI_OK;
}

static bool describe_w8a8_view_pack(const velri_backend_device *dev, const velri_tensor_view *w,
                                    velri_weight_packing *out) {
    if (!dev || !dev->w8a8 || !w || !out) {
        return false;
    }
    size_t channels_pad = 0U;
    size_t depth_pad = 0U;
    if (w->byte_offset != 0U || w->strides[1] != 1U || w->strides[0] > UINT32_MAX ||
        w->dims[0] > UINT32_MAX || w->dims[1] > UINT32_MAX ||
        velri_align_up_overflow(w->dims[0], (size_t)dev->w8a8->nr, &channels_pad) ||
        velri_align_up_overflow(w->dims[1], (size_t)dev->w8a8->k_align, &depth_pad) ||
        velri_mul_overflow_size(channels_pad, depth_pad, &out->bytes)) {
        return false;
    }
    out->channels = (uint32_t)w->dims[0];
    out->depth = (uint32_t)w->dims[1];
    out->stride = (uint32_t)w->strides[0];
    return true;
}

bool velri_cpu_describe_weight_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                                    uint32_t input_idx, velri_weight_packing *out) {
    if (!dev || !dev->w8a8 || !op || op->kind != VELRI_OP_LINEAR || input_idx != 1U ||
        velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) {
        return false;
    }
    return describe_w8a8_view_pack(dev, &op->inputs[input_idx], out);
}

bool velri_cpu_describe_region_weight_pack(const velri_backend_device *dev,
                                           const velri_resolved_region *region, uint32_t input_idx,
                                           velri_weight_packing *out) {
    if (!dev || !dev->w8a8 || !region || region->kind != VELRI_REGION_MULTI_LINEAR ||
        velri_linear_classify(&region->raw.attr.multi_linear.desc) != VELRI_LIN_W8A8_F32 ||
        !velri_region_is_weight_input(region, input_idx)) {
        return false;
    }
    return describe_w8a8_view_pack(dev, &region->inputs[input_idx], out);
}

typedef struct {
    const velri_w8a8_kernel *w8a8;
    const int8_t *src;
    uint8_t *dst;
    size_t stride;
    size_t channels;
    size_t depth;
    size_t n_panels;
} cpu_w8a8_pack_ctx;

static void cpu_w8a8_pack_worker(void *vctx, size_t task_id, size_t num_tasks) {
    const cpu_w8a8_pack_ctx *c = (const cpu_w8a8_pack_ctx *)vctx;
    size_t p0 = (c->n_panels * task_id) / num_tasks;
    size_t p1 = (c->n_panels * (task_id + 1U)) / num_tasks;
    if (p0 < p1) {
        size_t nr = (size_t)c->w8a8->nr;
        size_t c0 = p0 * nr;
        size_t c1 = p1 * nr;
        if (c1 > c->channels) {
            c1 = c->channels;
        }
        c->w8a8->pack_range(c->src, c->stride, c->channels, c->depth, c->dst, c0, c1);
    }
}

void velri_cpu_pack_weight(const velri_backend_device *dev, const velri_weight_packing *p,
                           const void *source, void *dst) {
    if (!dev || !dev->w8a8 || !p || !source || !dst || p->channels == 0U || p->depth == 0U) {
        return;
    }
    size_t nr = (size_t)dev->w8a8->nr;
    size_t n_panels = ((size_t)p->channels + nr - 1U) / nr;
    if (dev->pool && dev->workers > 1U && n_panels >= 4U && p->bytes >= 65536U) {
        size_t tasks = n_panels < dev->workers ? n_panels : dev->workers;
        cpu_w8a8_pack_ctx pctx = {
            .w8a8 = dev->w8a8,
            .src = (const int8_t *)source,
            .dst = (uint8_t *)dst,
            .stride = (size_t)p->stride,
            .channels = (size_t)p->channels,
            .depth = (size_t)p->depth,
            .n_panels = n_panels,
        };
        velri_pool_parallel(dev->pool, tasks, cpu_w8a8_pack_worker, &pctx);
        return;
    }
    dev->w8a8->pack_range((const int8_t *)source, (size_t)p->stride, (size_t)p->channels,
                          (size_t)p->depth, (uint8_t *)dst, 0U, (size_t)p->channels);
}
