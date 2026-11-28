#include "backend.h"
#include "w8a8_layout.h"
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

bool velri_cpu_describe_weight_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                                    uint32_t input_idx, velri_weight_packing *out) {
    if (op->kind != VELRI_OP_LINEAR || input_idx != 1U ||
        velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) {
        return false;
    }
    const velri_tensor_view *w = &op->inputs[input_idx];
    size_t channels = 0U;
    if (w->byte_offset != 0U || w->strides[1] != 1U || w->strides[0] > UINT32_MAX ||
        w->dims[0] > UINT32_MAX || w->dims[1] > UINT32_MAX ||
        velri_align_up_overflow(w->dims[0], VELRI_W8A8_SIGNED_PANEL_WIDTH, &channels) ||
        velri_mul_overflow_size(channels, w->dims[1], &out->bytes)) {
        return false;
    }
    if (velri_cpu_is_dot_vt(dev->vt)
#if VELRI_C23_W8A8
        && !velri_w8a8_panel_shape(w->dims[0], w->dims[1])
#endif
    ) {
        size_t native_bytes = 0U;
        if (velri_mul_overflow_size(w->dims[0], velri_cpu_dot_packed_stride((uint32_t)w->dims[1]),
                                    &native_bytes)) {
            return false;
        }
        if (native_bytes > out->bytes) {
            out->bytes = native_bytes;
        }
    }
    out->channels = (uint32_t)w->dims[0];
    out->depth = (uint32_t)w->dims[1];
    out->stride = (uint32_t)w->strides[0];
    return true;
}

void velri_cpu_pack_weight(const velri_backend_device *dev, const velri_weight_packing *p,
                           const void *source, void *dst) {
#if VELRI_C23_W8A8
    if (dev->w8a8->pack && velri_w8a8_panel_shape(p->channels, p->depth)) {
        dev->w8a8->pack(source, p->stride, p->channels, p->depth, dst);
        return;
    }
#endif
    dev->vt->pack_w8a8(source, p->stride, p->channels, p->depth, dst);
}
