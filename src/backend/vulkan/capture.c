#include "backend.h"

#include <stdlib.h>
#include <string.h>

/*
 * Persistent Launch-Graph Capture, Split-KV Bucket Pre-Recording,
 * and Zero-Recording Decode Replay.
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
    free(cg);
}

static uint32_t splitkv_bucket_index(uint32_t n_splits) {
    switch (n_splits) {
    case 2U:
        return 0U;
    case 4U:
        return 1U;
    case 8U:
        return 2U;
    case 16U:
        return 3U;
    case 32U:
        return 4U;
    case 64U:
        return 5U;
    default:
        return VK_SPLITKV_BUCKETS;
    }
}

static void record_output_readback(velri_backend_device *dev, VkCommandBuffer cmd,
                                   const vk_buf *source, velri_io_range range, const vk_buf *dst) {
    if (dst) velri_vk_record_readback(dev, cmd, source->buffer, range, dst->buffer);
}

velri_status velri_vk_capture_graph(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, const velri_capture_readback *readback,
                                    const void **out_readback, velri_captured_graph **out_graph) {
    void *io_arena = readback ? readback->io_arena : nullptr;
    velri_io_range range = readback ? readback->range : (velri_io_range){0};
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

    velri_os_mutex_lock(dev->mtx);

    velri_status st = velri_vk_ensure_enc_scratch_locked(dev, count);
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
    if (st != VELRI_OK) {
        goto fail;
    }

    bool seen_pos_op = false;
    bool seen_splitkv_attn = false;
    cg->splitkv_uniform = true;
    cg->max_pos_offset = UINT32_MAX;
    cg->max_kv_pos = UINT32_MAX;

    vk_encoded_dispatch *enc = dev->enc_scratch;
    for (uint32_t i = 0U; i < count; ++i) {
        /* allow_splitk=true lets static multi-row GEMMs select VK_SPLITK_GEMM so capture rejects
         * them cleanly (preserving Split-K GEMM execution), while Split-KV is skipped at kv_pos=0. */
        st = velri_vk_encode_item_locked(dev, &items[i], (uint64_t)cg->step_bda, true, 0U, &enc[i]);
        if (st != VELRI_OK) {
            goto fail;
        }
        if (enc[i].splitk_kind != VK_SPLITK_NONE) {
            st = VELRI_ERR_UNSUPPORTED;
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
                    if (half > 0U && velri_tensor_view_num_elements(&op->inputs[1], &ct_n) == VELRI_OK &&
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
                    if (lim < cg->max_pos_offset) {
                        cg->max_pos_offset = lim;
                    }
                }
            } else if (op->kind == VELRI_OP_SLICE_WRITE) {
                uint32_t nt = 1U;
                (void)velri_op_active_rows(op, items[i].params, &nt);
                uint32_t max_ctx = (uint32_t)op->outputs[0].dims[1];
                uint32_t kv_lim = (max_ctx >= nt) ? (max_ctx - nt) : 0U;
                cg->has_kv_bound = true;
                if (kv_lim < cg->max_kv_pos) {
                    cg->max_kv_pos = kv_lim;
                }
            }
        } else if (items[i].region && items[i].region->kind == VELRI_REGION_SDPA) {
            const velri_resolved_region *reg = items[i].region;
            uint32_t max_ctx = (uint32_t)reg->outputs[1].dims[1];
            uint32_t kv_lim = (max_ctx > 0U) ? (max_ctx - 1U) : 0U;
            cg->has_kv_bound = true;
            if (kv_lim < cg->max_kv_pos) {
                cg->max_kv_pos = kv_lim;
            }
            uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
            uint32_t dv = velri_region_sdpa_dv(reg);
            if (!velri_op_attn_is_wide(dk, dv)) {
                uint32_t nh = reg->raw.attr.sdpa.n_heads;
                uint32_t sw = reg->raw.attr.sdpa.sliding_window;
                uint32_t eff_max_kv = (sw > 0U && sw < max_ctx) ? sw : max_ctx;
                uint32_t min_len = velri_vk_splitkv_min_len(dev, reg);
                uint32_t split_limit = velri_vk_splitkv_limit(dev, reg);
                uint32_t max_sp = velri_vk_choose_split_kv(nh, dv, eff_max_kv, min_len, split_limit);
                size_t min_bytes = 0U;
                if (max_sp > 1U &&
                    velri_vk_splitkv_layout(2U, nh, dv, nullptr, &min_bytes) &&
                    dev->splitk_buf && dev->splitk_buf->size >= min_bytes) {
                    cg->splitkv_possible = true;

                    if (!seen_splitkv_attn) {
                        seen_splitkv_attn = true;
                        cg->splitkv_min_len = min_len;
                        cg->splitkv_nh = nh;
                        cg->splitkv_dv = dv;
                        cg->splitkv_max_ctx = max_ctx;
                        cg->splitkv_sw = sw;
                        cg->splitkv_max_splits = max_sp;
                        cg->splitkv_limit = split_limit;
                    } else if (cg->splitkv_nh != nh || cg->splitkv_dv != dv ||
                               cg->splitkv_max_ctx != max_ctx || cg->splitkv_sw != sw ||
                               cg->splitkv_min_len != min_len || cg->splitkv_limit != split_limit) {
                        cg->splitkv_uniform = false;
                        if (min_len < cg->splitkv_min_len) cg->splitkv_min_len = min_len;
                    }
                }
            }
        }
    }

    /* Record primary persistent command buffer (flags = 0: Executable <-> Pending). */
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0U,
    };
    if (dev->vkBeginCommandBuffer(cg->cmd, &bi) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }
    const vk_buf *source = (const vk_buf *)io_arena;
    if (source && out_readback && range.bytes > 0U && range.offset <= source->size &&
        range.bytes <= source->size - range.offset && range.bytes <= VK_MAPPED_IO_MAX_BYTES) {
        (void)velri_vk_alloc_readback_locked(dev, range.bytes, &cg->readback);
    }
    velri_vk_record_encoded_batch(dev, cg->cmd, items, enc, count);
    record_output_readback(dev, cg->cmd, source, range, cg->readback);
    if (dev->vkEndCommandBuffer(cg->cmd) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }

    /* Pre-record bucketed Split-KV command buffers ({2,4,8,16,32,64}) on the SAME pool & step slot
     * so split decode also runs without host command recording. */
    if (cg->splitkv_possible && cg->splitkv_uniform && cg->splitkv_max_splits >= 2U) {
        cg->splitkv_buf_gen = dev->splitk_buf_gen;
        for (uint32_t b = 0U; b < VK_SPLITKV_BUCKETS; ++b) {
            uint32_t b_splits = 2U << b;
            if (b_splits > cg->splitkv_max_splits) {
                break;
            }
            size_t need_bytes = 0U;
            if (!velri_vk_splitkv_layout(b_splits, cg->splitkv_nh, cg->splitkv_dv, nullptr,
                                         &need_bytes) ||
                !dev->splitk_buf || dev->splitk_buf->size < need_bytes) {
                break;
            }
            bool bucket_ok = true;
            for (uint32_t i = 0U; i < count; ++i) {
                if (velri_vk_encode_item_locked(dev, &items[i], (uint64_t)cg->step_bda, true,
                                                b_splits, &enc[i]) != VELRI_OK ||
                    enc[i].splitk_kind == VK_SPLITK_EXT_SCRATCH) {
                    bucket_ok = false;
                    break;
                }
            }
            if (!bucket_ok) {
                break;
            }
            VkCommandBufferAllocateInfo cb_ai = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = cg->pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1U,
            };
            VkCommandBuffer bcmd = VK_NULL_HANDLE;
            if (dev->vkAllocateCommandBuffers(dev->device, &cb_ai, &bcmd) != VK_SUCCESS ||
                dev->vkBeginCommandBuffer(bcmd, &bi) != VK_SUCCESS) {
                break;
            }
            velri_vk_record_encoded_batch(dev, bcmd, items, enc, count);
            record_output_readback(dev, bcmd, source, range, cg->readback);
            if (dev->vkEndCommandBuffer(bcmd) != VK_SUCCESS) {
                break;
            }
            cg->splitkv_cmds[b] = bcmd;
        }
    }

    cg->comp.pool = cg->pool;
    cg->comp.cmd = cg->cmd;
    cg->comp.fence = cg->fence;
    cg->comp.in_use = false;
    cg->comp.uses_splitk = false;
    cg->comp.is_captured_graph = true;
    cg->comp.waited = false;

    if (cg->readback && out_readback) {
        *out_readback = cg->readback->host_map;
    }
    *out_graph = cg;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;

fail:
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

    uint32_t bucket = VK_SPLITKV_BUCKETS;
    if (graph->splitkv_possible) {
        if (!graph->splitkv_uniform) {
            if (eff_kv >= graph->splitkv_min_len - 1U) {
                return VELRI_ERR_UNSUPPORTED;
            }
        } else {
            uint32_t eff_kv_len =
                velri_vk_effective_splitkv_len(eff_kv, graph->splitkv_max_ctx, graph->splitkv_sw);
            uint32_t want_sp =
                velri_vk_choose_split_kv(graph->splitkv_nh, graph->splitkv_dv, eff_kv_len,
                                         graph->splitkv_min_len, graph->splitkv_limit);
            if (want_sp >= 2U) {
                bucket = splitkv_bucket_index(want_sp);
                while (bucket < VK_SPLITKV_BUCKETS && !graph->splitkv_cmds[bucket]) {
                    bucket = bucket > 0U ? bucket - 1U : VK_SPLITKV_BUCKETS;
                }
            }
        }
    }

    velri_os_mutex_lock(dev->mtx);
    if (graph->comp.in_use) {
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_BUSY;
    }

    bool use_splitk = (bucket < VK_SPLITKV_BUCKETS);
    VkCommandBuffer target_cmd = use_splitk ? graph->splitkv_cmds[bucket] : graph->cmd;
    if (use_splitk) {
        graph->comp.in_use = true; /* Reserve graph before any cond_wait */
        while (dev->splitk_busy) {
            velri_os_cond_wait(dev->slot_cv, dev->mtx);
        }
        if (graph->splitkv_buf_gen != dev->splitk_buf_gen) {
            graph->comp.in_use = false;
            velri_os_mutex_unlock(dev->mtx);
            return VELRI_ERR_UNSUPPORTED;
        }
        dev->splitk_busy = true;
        graph->comp.uses_splitk = true;
        graph->comp.waited = false;
    } else {
        graph->comp.in_use = true;
        graph->comp.uses_splitk = false;
        graph->comp.waited = false;
    }

    /* Vulkan 1.3 §6.9 guarantees HOST_COHERENT writes before vkQueueSubmit are shader-visible. */
    graph->step_map->seq_len = 1U;
    graph->step_map->pos_offset = eff_pos;
    graph->step_map->kv_pos = eff_kv;

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1U,
        .pCommandBuffers = &target_cmd,
    };
    if (velri_vk_flush_uploads_locked(dev, false) != VELRI_OK ||
        dev->vkResetFences(dev->device, 1U, &graph->fence) != VK_SUCCESS ||
        dev->vkQueueSubmit(dev->queue, 1U, &si, graph->fence) != VK_SUCCESS) {
        velri_vk_release_completion_locked(dev, &graph->comp);
        velri_os_mutex_unlock(dev->mtx);
        return VELRI_ERR_EXEC;
    }

    graph->comp.cmd = target_cmd;
    *out_completion = &graph->comp;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;
}
