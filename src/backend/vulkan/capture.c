#include "velri_vk_abi.h"

#include <stdlib.h>
#include <string.h>

/*
 * Single-Command-Buffer Indirect Launch-Graph Capture & Zero-Contention Decode Replay.
 *
 * Replaces the legacy 6-bucket splitkv_cmds[6] duplication and global splitk_busy lock with:
 *  - ONE persistent primary command buffer (`cg->cmd`) driven by `vk_sdpa_indirect_setup`,
 *    supporting arbitrary hybrid sliding-window + global models across all context lengths.
 *  - Private per-graph `cg->splitkv_buf`, `cg->indirect_buf`, `cg->layer_desc_buf`, `cg->arg_buf`.
 *  - Optional tiny tail command buffers (`cg->tail_readback_cmd` up to 4 MiB, or
 *    `cg->tail_argmax_cmd` reading back 16 B) submitted together with `cg->cmd` in 1 vkQueueSubmit2.
 */

static void free_captured_graph_locked(velri_backend_device *dev, velri_captured_graph *cg) {
    if (!cg) {
        return;
    }
    if (cg->comp.in_use) {
        if (!cg->comp.waited && cg->fence) {
            dev->vkWaitForFences(dev->device, 1U, &cg->fence, VK_TRUE, UINT64_MAX);
        }
        velri_vk_release_completion_locked(dev, &cg->comp);
    }
    if (cg->step_slab) {
        velri_vk_free_step_slot_locked(cg->step_slab, cg->step_slot);
    }
    if (cg->fence) {
        dev->vkDestroyFence(dev->device, cg->fence, nullptr);
    }
    if (cg->pool) {
        dev->vkDestroyCommandPool(dev->device, cg->pool, nullptr);
    }
    velri_vk_free_buf_locked(dev, cg->readback);
    velri_vk_free_buf_locked(dev, cg->argmax_part);
    velri_vk_free_buf_locked(dev, cg->argmax_out);
    velri_vk_free_buf_locked(dev, cg->arg_buf);
    velri_vk_free_buf_locked(dev, cg->splitkv_buf);
    velri_vk_free_buf_locked(dev, cg->layer_desc_buf);
    velri_vk_free_buf_locked(dev, cg->indirect_buf);
    free(cg);
}

typedef struct {
    uint32_t item_idx;
    vk_sdpa_layer_desc desc;
    uint32_t part_stride;
    size_t max_bytes;
    int kv_append_pipe;
    int single_decode_pipe;
    int splitkv_pipe;
    int reduce_pipe;
} vk_capture_sdpa_layer;

static bool collect_indirect_sdpa_layer(velri_backend_device *dev, const velri_submit_item *it,
                                        uint32_t item_idx, vk_capture_sdpa_layer *out) {
    if (!it->region || it->region->kind != VELRI_REGION_SDPA) {
        return false;
    }
    const velri_resolved_region *reg = it->region;
    struct velri_prepared_op plan;
    if (it->prepared) {
        plan = *it->prepared;
    } else if (velri_region_validate(reg) != VELRI_OK ||
               velri_vk_resolve_region_pipes(dev, reg, &plan) != VELRI_OK) {
        return false;
    }
    velri_sdpa_step_args aa;
    if (velri_region_resolve_sdpa_step(reg, it->params, &aa) != VELRI_OK || aa.active_t != 1U) {
        return false;
    }
    if (velri_op_attn_is_wide(aa.d_k, aa.d_v) || plan.stage2_splitkv_pipe_id < 0 ||
        plan.stage3_splitkv_reduce_pipe_id < 0) {
        return false;
    }

    uint64_t ib[3] = {0}, ob[3] = {0};
    if (!it->inputs || !it->outputs || !velri_vk_binding_bda(&it->inputs[0], &ib[0]) ||
        !velri_vk_binding_bda(&it->inputs[1], &ib[1]) ||
        !velri_vk_binding_bda(&it->inputs[2], &ib[2]) ||
        !velri_vk_binding_bda(&it->outputs[0], &ob[0]) ||
        !velri_vk_binding_bda(&it->outputs[1], &ob[1]) ||
        !velri_vk_binding_bda(&it->outputs[2], &ob[2])) {
        return false;
    }

    const uint32_t nh = reg->raw.attr.sdpa.n_heads;
    const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    const uint32_t sw = reg->raw.attr.sdpa.sliding_window;
    const uint32_t eff_max_kv = (sw > 0U && sw < aa.max_ctx) ? sw : aa.max_ctx;
    const uint32_t min_len = velri_vk_splitkv_min_len(dev, reg);
    uint32_t split_lim = velri_vk_splitkv_limit(dev, reg);
    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);

    uint32_t group_heads = 1U;
    if (split_lim == 64U && f16 && ((ib[0] | ob[1] | ob[2]) & 15ULL) == 0ULL &&
        velri_vk_get_pipe(dev, PIPE_ATTENTION_GROUPED_F16KV) != VK_NULL_HANDLE) {
        group_heads = velri_vk_decode_group_size(nh / nkvh, aa.d_k);
    }
    if (split_lim == 64U && group_heads == 1U) {
        split_lim = 32U;
    }

    uint32_t max_sp = velri_vk_choose_split_kv(nh, aa.d_v, eff_max_kv, min_len, split_lim,
                                               dev->target_wgs);
    if (max_sp < 2U) {
        return false;
    }
    uint32_t part_stride = 0U;
    size_t max_bytes = 0U;
    while (max_sp >= 2U) {
        if (velri_vk_splitkv_layout(max_sp, nh, aa.d_v, &part_stride, &max_bytes) &&
            (uint64_t)max_bytes <= VK_SPLITK_MAX_BYTES) {
            break;
        }
        max_sp >>= 1U;
    }
    if (max_sp < 2U) {
        return false;
    }

    const uint32_t keys_per_split =
        ((min_len == VK_SPLITKV_SLICED_MIN_KV_LEN && aa.d_v != 32U) ||
         min_len == VK_SPLITKV_TILE_MIN_KV_LEN)
            ? 16U
            : 64U;
    const bool can_slice = (min_len == VK_SPLITKV_SLICED_MIN_KV_LEN && ib[0] != ob[0] &&
                            ((ib[0] | ib[1] | ib[2] | ob[1] | ob[2]) & 15ULL) == 0ULL);
    const bool allow_red_slice = (dev->subgroup_size == 32U && (aa.d_v % 8U) == 0U);
    const uint32_t causal_flags =
        (reg->raw.attr.sdpa.causal ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);

    *out = (vk_capture_sdpa_layer){
        .item_idx = item_idx,
        .desc = {
            .n_heads = nh,
            .n_kv_heads = nkvh,
            .d_k = aa.d_k,
            .d_v = aa.d_v,
            .max_ctx = aa.max_ctx,
            .sliding_window = sw,
            .min_len = min_len,
            .split_limit = split_lim,
            .group_heads = group_heads,
            .target_wgs = dev->target_wgs,
            .keys_per_split = keys_per_split,
            .max_splits_cap = max_sp,
            .can_slice_decode = can_slice ? 1U : 0U,
            .allow_reduce_slice = allow_red_slice ? 1U : 0U,
            .causal = causal_flags,
            .pad = 0U,
        },
        .part_stride = part_stride,
        .max_bytes = max_bytes,
        .kv_append_pipe = plan.pipe_id,
        .single_decode_pipe = plan.stage2_decode_pipe_id,
        .splitkv_pipe =
            (group_heads > 1U) ? PIPE_ATTENTION_GROUPED_F16KV : plan.stage2_splitkv_pipe_id,
        .reduce_pipe = plan.stage3_splitkv_reduce_pipe_id,
    };
    return true;
}

static velri_status record_indirect_sdpa_layer(velri_backend_device *dev, VkCommandBuffer cmd,
                                               const velri_submit_item *it,
                                               const vk_capture_sdpa_layer *layer,
                                               uint32_t layer_idx, const velri_captured_graph *cg,
                                               bool skip_kv_append, bool *any_dispatched) {
    const velri_resolved_region *reg = it->region;
    velri_sdpa_step_args aa;
    velri_status st = velri_region_resolve_sdpa_step(reg, it->params, &aa);
    if (st != VELRI_OK) return st;

    uint64_t ib[3] = {0}, ob[3] = {0};
    for (uint32_t k = 0U; k < 3U; ++k) {
        if (!velri_vk_binding_bda(&it->inputs[k], &ib[k]) ||
            !velri_vk_binding_bda(&it->outputs[k], &ob[k])) {
            return VELRI_ERR_INVALID;
        }
    }

    VkPipeline pipe_append = velri_vk_get_pipe(dev, layer->kv_append_pipe);
    VkPipeline pipe_single = velri_vk_get_pipe(dev, layer->single_decode_pipe);
    VkPipeline pipe_skv = velri_vk_get_pipe(dev, layer->splitkv_pipe);
    VkPipeline pipe_red = velri_vk_get_pipe(dev, layer->reduce_pipe);
    if (!pipe_append || !pipe_single || !pipe_skv || !pipe_red) {
        return VELRI_ERR_UNSUPPORTED;
    }

    if (*any_dispatched) {
        velri_vk_record_compute_barrier(dev, cmd);
    }

    const uint32_t same_kv = ((ob[1] == ob[2]) ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
    if (!skip_kv_append) {
        uint32_t append_cols = ((same_kv & 1U) || aa.d_k >= aa.d_v)
                                   ? (layer->desc.n_kv_heads * aa.d_k)
                                   : (layer->desc.n_kv_heads * aa.d_v);
        uint32_t gx_app = velri_vk_clamp_gx(dev, velri_div_ceil_u32(append_cols, 256U));
        vk_kv_append_args s1 = {
            .k_in = ib[1],
            .v_in = ib[2],
            .k_cache = ob[1],
            .v_cache = ob[2],
            .step_params = (uint64_t)cg->step_bda,
            .rows = 1U,
            .n_kv_heads = layer->desc.n_kv_heads,
            .d_k = aa.d_k,
            .d_v = aa.d_v,
            .max_ctx = aa.max_ctx,
            .kv_pos = 0U,
            .k_stride = (uint32_t)reg->inputs[1].strides[0],
            .v_stride = (uint32_t)reg->inputs[2].strides[0],
            .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
            .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
            .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
            .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
            .same_kv_cache = same_kv,
            .grid_x = gx_app,
        };
        vk_dispatch_stage st_app;
        set_dispatch_stage(&st_app, pipe_append, &s1, sizeof(s1), gx_app, 1U, 1U);
        velri_vk_record_stage(dev, cmd, &st_app);
        velri_vk_record_compute_barrier(dev, cmd);
    }

    const VkDeviceSize base_off = (VkDeviceSize)layer_idx * (VkDeviceSize)VK_SDPA_INDIRECT_ENTRY_BYTES;
    const uint64_t entry_bda = (uint64_t)(cg->indirect_buf->bda + base_off);

    /* 1) Indirect single-decode (offset +24; becomes (0,0,0) no-op when Split-KV is selected). */
    vk_attention_args s_single = {
        .q = ib[0],
        .k_cache = ob[1],
        .v_cache = ob[2],
        .y = ob[0],
        .step_params = (uint64_t)cg->step_bda,
        .rows = 1U,
        .n_heads = layer->desc.n_heads,
        .n_kv_heads = layer->desc.n_kv_heads,
        .d_k = aa.d_k,
        .d_v = aa.d_v,
        .max_ctx = aa.max_ctx,
        .kv_pos = 0U,
        .q_stride = (uint32_t)reg->inputs[0].strides[0],
        .o_stride = (uint32_t)reg->outputs[0].strides[0],
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .sliding_window = layer->desc.sliding_window,
        .causal = layer->desc.causal,
        .scale = aa.scale,
        .value_slices = layer->desc.can_slice_decode ? 2U : 0U,
        .k_new = 0ULL,
        .v_new = 0ULL,
    };
    vk_dispatch_stage st_single;
    set_indirect_dispatch_stage(&st_single, pipe_single, &s_single, sizeof(s_single),
                                cg->indirect_buf->buffer, base_off + 24U);
    velri_vk_record_stage(dev, cmd, &st_single);

    /* 2) Indirect Split-KV partials (offset +0; mutually exclusive with single-decode). */
    vk_split_kv_args s_skv = {
        .q = ib[0],
        .k_cache = ob[1],
        .v_cache = ob[2],
        .partials = (uint64_t)cg->splitkv_buf->bda,
        .step_params = (uint64_t)cg->step_bda,
        .indirect_entry = entry_bda,
        .n_heads = layer->desc.n_heads,
        .n_kv_heads = layer->desc.n_kv_heads,
        .d_k = aa.d_k,
        .d_v = aa.d_v,
        .max_ctx = aa.max_ctx,
        .kv_pos = 0U,
        .part_stride = layer->part_stride,
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .sliding_window = layer->desc.sliding_window,
        .causal = layer->desc.causal,
        .n_splits = 2U, /* overridden at GPU runtime via indirect_entry[9] */
        .group_heads = layer->desc.group_heads,
        .scale = aa.scale,
    };
    vk_dispatch_stage st_skv;
    set_indirect_dispatch_stage(&st_skv, pipe_skv, &s_skv, sizeof(s_skv), cg->indirect_buf->buffer,
                                base_off + 0U);
    velri_vk_record_stage(dev, cmd, &st_skv);

    velri_vk_record_compute_barrier(dev, cmd);

    /* 3) Indirect Split-KV reduce (offset +12; becomes (0,0,0) no-op when single-decode ran). */
    vk_split_kv_reduce_args s_red = {
        .partials = (uint64_t)cg->splitkv_buf->bda,
        .out = ob[0],
        .indirect_entry = entry_bda,
        .n_heads = layer->desc.n_heads,
        .d_v = aa.d_v,
        .part_stride = layer->part_stride,
        .n_splits = 2U,      /* overridden at GPU runtime via indirect_entry[9] */
        .value_slices = 0U,  /* overridden at GPU runtime via indirect_entry[10] */
    };
    vk_dispatch_stage st_red;
    set_indirect_dispatch_stage(&st_red, pipe_red, &s_red, sizeof(s_red), cg->indirect_buf->buffer,
                                base_off + 12U);
    velri_vk_record_stage(dev, cmd, &st_red);

    *any_dispatched = true;
    return VELRI_OK;
}

static velri_status alloc_tail_cmd_locked(velri_backend_device *dev, VkCommandPool pool,
                                          VkCommandBuffer *out_cmd) {
    VkCommandBufferAllocateInfo cb_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1U,
    };
    return (dev->vkAllocateCommandBuffers(dev->device, &cb_ai, out_cmd) == VK_SUCCESS)
               ? VELRI_OK
               : VELRI_ERR_NOMEM;
}

velri_status velri_vk_capture_graph(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, const velri_capture_readback *readback,
                                    const void **out_readback, velri_captured_graph **out_graph) {
    void *io_arena = readback ? readback->io_arena : nullptr;
    velri_io_range range = readback ? readback->range : (velri_io_range){0};
    uint32_t argmax_count = readback ? readback->argmax_count : 0U;
    if (!dev || !items || count == 0U || !out_graph) {
        return VELRI_ERR_INVALID;
    }
    *out_graph = nullptr;
    if (out_readback) {
        *out_readback = nullptr;
    }

    velri_captured_graph *cg = (velri_captured_graph *)calloc(1U, sizeof(*cg));
    if (!cg) {
        return VELRI_ERR_NOMEM;
    }

    vk_capture_sdpa_layer *sdpa_layers = nullptr;
    uint32_t num_sdpa = 0U;
    size_t max_skv_bytes = 0U;

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    if (st == VELRI_OK) {
        st = velri_vk_init_cmd_slot(dev, &cg->pool, &cg->cmd, &cg->fence);
    }
    if (st == VELRI_OK) {
        st = velri_vk_alloc_step_slot_locked(dev, &cg->step_slab, &cg->step_slot, &cg->step_bda,
                                             &cg->step_map);
        if (st == VELRI_OK) {
            memset(cg->step_map, 0, sizeof(*cg->step_map));
        }
    }
    if (st == VELRI_OK) {
        st = velri_vk_ensure_arg_buf_locked(dev, &cg->arg_buf, (size_t)count * 256U);
    }
    if (st != VELRI_OK) {
        goto fail;
    }

    bool seen_pos_op = false;
    cg->max_pos_offset = UINT32_MAX;
    cg->max_kv_pos = UINT32_MAX;

    /* Pass 1: validate items, extract pos/kv bounds, and collect indirect SDPA layers. */
    uint32_t sdpa_cap = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (!velri_submit_item_header_valid(&items[i])) {
            st = VELRI_ERR_INVALID;
            goto fail;
        }
        if (items[i].op) {
            const velri_resolved_op *op = items[i].op;
            if (op->kind == VELRI_OP_MASK ||
                (op->kind == VELRI_OP_SOFTMAX && op->raw.attr.softmax.dynamic_kv) ||
                (op->kind == VELRI_OP_BATCHED_MATMUL &&
                 op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D &&
                 op->raw.attr.batched_matmul.dynamic_kv)) {
                st = VELRI_ERR_UNSUPPORTED;
                goto fail;
            }
            if (op->kind == VELRI_OP_ROPE ||
                (op->kind == VELRI_OP_GATHER && !velri_op_gather_has_indices(op))) {
                size_t def_pos = (op->kind == VELRI_OP_ROPE) ? op->raw.attr.rope.pos_offset
                                                             : op->raw.attr.gather.pos_offset;
                if (def_pos > (size_t)UINT32_MAX) {
                    cg->require_explicit_pos_offset = true;
                } else if (!seen_pos_op) {
                    cg->default_pos_offset = (uint32_t)def_pos;
                    seen_pos_op = true;
                } else if (cg->default_pos_offset != (uint32_t)def_pos) {
                    cg->require_explicit_pos_offset = true;
                }
                uint32_t nt = 1U;
                (void)velri_op_active_rows(op, items[i].params, &nt);
                size_t tbl_rows = 0U;
                bool have_tbl = false;
                if (op->kind == VELRI_OP_ROPE) {
                    size_t half = op->raw.attr.rope.rotary_dim / 2U;
                    size_t ct_n = 0U, st_n = 0U;
                    if (half > 0U &&
                        velri_tensor_view_num_elements(&op->inputs[1], &ct_n) == VELRI_OK &&
                        velri_tensor_view_num_elements(&op->inputs[2], &st_n) == VELRI_OK) {
                        tbl_rows = (ct_n < st_n ? ct_n : st_n) / half;
                        have_tbl = true;
                    }
                } else {
                    tbl_rows = op->inputs[0].dims[0];
                    have_tbl = true;
                }
                if (have_tbl) {
                    size_t rem = (tbl_rows >= (size_t)nt) ? (tbl_rows - (size_t)nt) : 0U;
                    uint32_t lim = (rem > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)rem;
                    cg->has_pos_bound = true;
                    if (lim < cg->max_pos_offset) cg->max_pos_offset = lim;
                }
            } else if (op->kind == VELRI_OP_SLICE_WRITE) {
                uint32_t nt = 1U;
                (void)velri_op_active_rows(op, items[i].params, &nt);
                size_t logical_max = velri_op_kv_logical_max_ctx(op);
                uint32_t max_ctx =
                    (logical_max > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)logical_max;
                uint32_t kv_lim = (max_ctx >= nt) ? (max_ctx - nt) : 0U;
                cg->has_kv_bound = true;
                if (kv_lim < cg->max_kv_pos) cg->max_kv_pos = kv_lim;
            }
        } else if (items[i].region && items[i].region->kind == VELRI_REGION_SDPA) {
            const velri_resolved_region *reg = items[i].region;
            size_t logical_max = velri_region_sdpa_logical_max_ctx(reg);
            uint32_t max_ctx =
                (logical_max > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)logical_max;
            uint32_t kv_lim = (max_ctx > 0U) ? (max_ctx - 1U) : 0U;
            cg->has_kv_bound = true;
            if (kv_lim < cg->max_kv_pos) cg->max_kv_pos = kv_lim;

            vk_capture_sdpa_layer layer;
            if (collect_indirect_sdpa_layer(dev, &items[i], i, &layer)) {
                if (num_sdpa == sdpa_cap) {
                    uint32_t ncap = sdpa_cap ? sdpa_cap * 2U : 32U;
                    vk_capture_sdpa_layer *nl = (vk_capture_sdpa_layer *)realloc(
                        sdpa_layers, (size_t)ncap * sizeof(*nl));
                    if (!nl) {
                        st = VELRI_ERR_NOMEM;
                        goto fail;
                    }
                    sdpa_layers = nl;
                    sdpa_cap = ncap;
                }
                sdpa_layers[num_sdpa++] = layer;
                if (layer.max_bytes > max_skv_bytes) {
                    max_skv_bytes = layer.max_bytes;
                }
            }
        }
    }

    /* Allocate private per-graph indirect SDPA resources if any SDPA layer uses Split-KV. */
    VkPipeline setup_pipe = VK_NULL_HANDLE;
    if (num_sdpa > 0U && max_skv_bytes > 0U) {
        setup_pipe = velri_vk_get_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
        if (!setup_pipe) {
            st = VELRI_ERR_UNSUPPORTED;
            goto fail;
        }
        st = velri_vk_alloc_buf_locked(dev, max_skv_bytes, 256U, &cg->splitkv_buf);
        if (st == VELRI_OK) {
            st = velri_vk_alloc_arg_buf_locked(dev, (size_t)num_sdpa * sizeof(vk_sdpa_layer_desc),
                                               &cg->layer_desc_buf);
        }
        if (st == VELRI_OK) {
            st = velri_vk_alloc_indirect_buf_locked(
                dev, (size_t)num_sdpa * (size_t)VK_SDPA_INDIRECT_ENTRY_BYTES, &cg->indirect_buf);
        }
        if (st != VELRI_OK) {
            goto fail;
        }
        vk_sdpa_layer_desc *desc_map = (vk_sdpa_layer_desc *)cg->layer_desc_buf->host_map;
        for (uint32_t r = 0U; r < num_sdpa; ++r) {
            desc_map[r] = sdpa_layers[r].desc;
        }
        cg->num_sdpa_layers = num_sdpa;
    }

    /* Record single reusable compute command buffer (`cg->cmd`). */
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0U,
    };
    if (dev->vkBeginCommandBuffer(cg->cmd, &bi) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }

    bool any_dispatched = false;
    bool previous_fused = false;
    bool skip_next_append = false;
    uint32_t next_sdpa = 0U;

    if (cg->num_sdpa_layers > 0U) {
        vk_sdpa_indirect_setup_args sa = {
            .step_params = (uint64_t)cg->step_bda,
            .descs = (uint64_t)cg->layer_desc_buf->bda,
            .entries = (uint64_t)cg->indirect_buf->bda,
            .num_layers = cg->num_sdpa_layers,
            .pad = 0U,
        };
        vk_dispatch_stage st_setup;
        uint32_t gx_setup = velri_div_ceil_u32(cg->num_sdpa_layers, 64U);
        set_dispatch_stage(&st_setup, setup_pipe, &sa, sizeof(sa), gx_setup, 1U, 1U);
        velri_vk_record_stage(dev, cg->cmd, &st_setup);

        VkMemoryBarrier ind_bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT,
        };
        dev->vkCmdPipelineBarrier(
            cg->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U,
            &ind_bar, 0U, nullptr, 0U, nullptr);
        any_dispatched = true;
    }

    vk_arg_writer arg_w = {
        .buf = cg->arg_buf,
        .used = 0U,
        .cap = cg->arg_buf ? cg->arg_buf->size : 0U,
        .failed = false,
    };

    for (uint32_t i = 0U; i < count;) {
        vk_encoded_dispatch enc;
        uint32_t consumed = 0U;
        if (!skip_next_append && count - i >= 2U) {
            consumed = velri_vk_try_fuse_items(dev, &items[i], count - i, (uint64_t)cg->step_bda,
                                               &arg_w, &enc);
            if (arg_w.failed) {
                st = VELRI_ERR_NOMEM;
                goto fail_end_cmd;
            }
        }
        if (consumed > 0U) {
            if (any_dispatched) {
                velri_vk_record_compute_barrier(dev, cg->cmd);
            }
            velri_vk_record_stage(dev, cg->cmd, &enc.stages[0]);
            any_dispatched = true;
            previous_fused = true;
            skip_next_append = enc.fused_sdpa_append;
            i += consumed;
            continue;
        }

        if (next_sdpa < cg->num_sdpa_layers && sdpa_layers[next_sdpa].item_idx == i) {
            st = record_indirect_sdpa_layer(dev, cg->cmd, &items[i], &sdpa_layers[next_sdpa],
                                            next_sdpa, cg, skip_next_append, &any_dispatched);
            if (st != VELRI_OK) {
                goto fail_end_cmd;
            }
            previous_fused = false;
            skip_next_append = false;
            next_sdpa++;
            i++;
            continue;
        }

        /* Non-fused op or wide/short SDPA: pass allow_splitk=true with splitk_bda=0 so static
         * Split-K GEMMs / custom-scratch ops cleanly reject capture if they require scratch. */
        uint64_t probe_sk = dev->splitk_pool[0].buf ? (uint64_t)dev->splitk_pool[0].buf->bda : 0ULL;
        size_t probe_cap = dev->splitk_pool[0].buf ? dev->splitk_pool[0].buf->size : 0U;
        st = velri_vk_encode_item(dev, &items[i], (uint64_t)cg->step_bda, true, probe_sk,
                                  probe_cap, skip_next_append, &enc);
        if (st != VELRI_OK) {
            goto fail_end_cmd;
        }
        if (enc.splitk_kind != VK_SPLITK_NONE) {
            st = VELRI_ERR_UNSUPPORTED;
            goto fail_end_cmd;
        }
        for (uint32_t s = 0U; s < enc.num_stages; ++s) {
            if (s > 0U || (any_dispatched && (previous_fused || !items[i].no_barrier_before))) {
                velri_vk_record_compute_barrier(dev, cg->cmd);
            }
            velri_vk_record_stage(dev, cg->cmd, &enc.stages[s]);
            any_dispatched = true;
        }
        previous_fused = false;
        skip_next_append = false;
        i++;
    }

    if (any_dispatched) {
        bool writes_shared_host = false;
        for (uint32_t i = 0U; i < count && !writes_shared_host; ++i) {
            for (uint32_t o = 0U; o < items[i].num_outputs; ++o) {
                const vk_buf *vb = (const vk_buf *)items[i].outputs[o].mem_handle;
                if (vb && vb->is_shared_host) {
                    writes_shared_host = true;
                    break;
                }
            }
        }
        if (writes_shared_host) {
            VkMemoryBarrier host_bar = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            dev->vkCmdPipelineBarrier(
                cg->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, 0U, 1U, &host_bar, 0U, nullptr, 0U, nullptr);
        }
    }

    if (dev->vkEndCommandBuffer(cg->cmd) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }

    /* Record optional tiny tail command buffers: full logits readback (<= 4 MiB) & GPU argmax. */
    const vk_buf *source = (const vk_buf *)io_arena;
    if (source && out_readback && range.bytes > 0U && range.offset <= source->size &&
        range.bytes <= source->size - range.offset && range.bytes <= VK_READBACK_MAX_BYTES) {
        if (velri_vk_alloc_readback_locked(dev, range.bytes, &cg->readback) == VELRI_OK &&
            alloc_tail_cmd_locked(dev, cg->pool, &cg->tail_readback_cmd) == VELRI_OK) {
            if (dev->vkBeginCommandBuffer(cg->tail_readback_cmd, &bi) == VK_SUCCESS) {
                velri_vk_record_readback(dev, cg->tail_readback_cmd, source->buffer, range,
                                         cg->readback->buffer);
                if (dev->vkEndCommandBuffer(cg->tail_readback_cmd) != VK_SUCCESS) {
                    cg->tail_readback_cmd = VK_NULL_HANDLE;
                    velri_vk_free_buf_locked(dev, cg->readback);
                    cg->readback = nullptr;
                }
            } else {
                cg->tail_readback_cmd = VK_NULL_HANDLE;
                velri_vk_free_buf_locked(dev, cg->readback);
                cg->readback = nullptr;
            }
        } else {
            velri_vk_free_buf_locked(dev, cg->readback);
            cg->readback = nullptr;
            cg->tail_readback_cmd = VK_NULL_HANDLE;
        }
    }

    if (source && argmax_count > 0U && range.offset <= source->size &&
        (size_t)argmax_count * sizeof(float) <= source->size - range.offset &&
        velri_vk_get_pipe(dev, PIPE_ARGMAX_F32) != VK_NULL_HANDLE) {
        if (velri_vk_alloc_buf_locked(dev, (size_t)VK_ARGMAX_MAX_STAGE0_WGS * 16U, 64U,
                                      &cg->argmax_part) == VELRI_OK &&
            velri_vk_alloc_readback_locked(dev, 16U, &cg->argmax_out) == VELRI_OK &&
            alloc_tail_cmd_locked(dev, cg->pool, &cg->tail_argmax_cmd) == VELRI_OK) {
            if (dev->vkBeginCommandBuffer(cg->tail_argmax_cmd, &bi) == VK_SUCCESS) {
                uint64_t logits_bda = (uint64_t)(source->bda + (VkDeviceAddress)range.offset);
                velri_vk_record_argmax(dev, cg->tail_argmax_cmd, logits_bda, argmax_count,
                                       cg->argmax_part, cg->argmax_out);
                if (dev->vkEndCommandBuffer(cg->tail_argmax_cmd) != VK_SUCCESS) {
                    cg->tail_argmax_cmd = VK_NULL_HANDLE;
                }
            } else {
                cg->tail_argmax_cmd = VK_NULL_HANDLE;
            }
        }
        if (cg->tail_argmax_cmd == VK_NULL_HANDLE) {
            velri_vk_free_buf_locked(dev, cg->argmax_part);
            velri_vk_free_buf_locked(dev, cg->argmax_out);
            cg->argmax_part = nullptr;
            cg->argmax_out = nullptr;
        }
    }

    cg->comp.pool = cg->pool;
    cg->comp.cmd = cg->cmd;
    cg->comp.fence = cg->fence;
    cg->comp.splitk_pool_idx = -1;
    cg->comp.in_use = false;
    cg->comp.is_captured_graph = true;
    cg->comp.waited = false;
    cg->comp.pending_argmax_out = nullptr;
    cg->comp.argmax_out_buf = nullptr;

    if (cg->readback && out_readback) {
        *out_readback = cg->readback->host_map;
    }
    *out_graph = cg;
    free(sdpa_layers);
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;

fail_end_cmd:
    (void)dev->vkEndCommandBuffer(cg->cmd);
fail:
    free(sdpa_layers);
    free_captured_graph_locked(dev, cg);
    velri_os_mutex_unlock(dev->mtx);
    return st;
}

void velri_vk_destroy_captured_graph(velri_backend_device *dev, velri_captured_graph *graph) {
    if (!dev || !graph) {
        return;
    }
    velri_os_mutex_lock(dev->mtx);
    free_captured_graph_locked(dev, graph);
    velri_os_mutex_unlock(dev->mtx);
}

velri_status velri_vk_replay_graph(velri_backend_device *dev, velri_captured_graph *graph,
                                   const velri_step_params *params,
                                   velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !graph) {
        return VELRI_ERR_INVALID;
    }
    if (params && params->has_seq_len && params->seq_len_override != 1U) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (params && params->has_pos_offset && params->pos_offset_override > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    if (graph->require_explicit_pos_offset && (!params || !params->has_pos_offset)) {
        return VELRI_ERR_UNSUPPORTED;
    }

    uint32_t eff_pos = (params && params->has_pos_offset) ? (uint32_t)params->pos_offset_override
                                                          : graph->default_pos_offset;
    uint32_t eff_kv = 0U;
    velri_status kv_st = velri_op_resolve_kv_pos(params, &eff_kv);
    if (kv_st != VELRI_OK) {
        return kv_st;
    }
    if ((graph->has_pos_bound && eff_pos > graph->max_pos_offset) ||
        (graph->has_kv_bound && eff_kv > graph->max_kv_pos)) {
        return VELRI_ERR_INVALID;
    }

    velri_os_mutex_lock(dev->mtx);
    if (graph->comp.in_use) {
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_BUSY;
    }
    graph->comp.in_use = true;
    graph->comp.splitk_pool_idx = -1;
    graph->comp.waited = false;
    graph->comp.pending_argmax_out = nullptr;
    graph->comp.argmax_out_buf = nullptr;

    /* Vulkan 1.3 §6.9 guarantees HOST_COHERENT writes before vkQueueSubmit2 are shader-visible. */
    graph->step_map->seq_len = 1U;
    graph->step_map->pos_offset = eff_pos;
    graph->step_map->kv_pos = eff_kv;

    VkCommandBuffer cmds[2];
    uint32_t n_cmds = 0U;
    cmds[n_cmds++] = graph->cmd;

    const bool want_argmax =
        (params && params->output_argmax_out && graph->tail_argmax_cmd != VK_NULL_HANDLE);
    const bool skip_out = (params && params->skip_outputs);
    if (want_argmax) {
        cmds[n_cmds++] = graph->tail_argmax_cmd;
        graph->comp.pending_argmax_out = params->output_argmax_out;
        graph->comp.argmax_out_buf = graph->argmax_out;
    } else if (!skip_out && graph->tail_readback_cmd != VK_NULL_HANDLE) {
        cmds[n_cmds++] = graph->tail_readback_cmd;
    }

    if (velri_vk_submit_compute_multi_locked(dev, cmds, n_cmds, graph->fence) != VELRI_OK) {
        velri_vk_release_completion_locked(dev, &graph->comp);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_EXEC;
    }

    *out_completion = &graph->comp;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;
}
