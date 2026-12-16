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
    velri_vk_free_buf_locked(dev, cg->fast_meta_buf);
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
    bool is_sparse;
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

    const uint32_t causal_flags =
        (reg->raw.attr.sdpa.causal ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
    const bool allow_red_slice = (dev->subgroup_size == 32U && (aa.d_v % 8U) == 0U);

    if (reg->raw.attr.sdpa.sparse_block_size > 0U) {
        if (plan.stage2_decode_pipe_id < 0 || plan.stage3_splitkv_reduce_pipe_id < 0 ||
            reg->num_inputs <= 5U || !reg->input_present[5] || reg->inputs[5].dims[1] == 0U) {
            return false;
        }
        const uint64_t raw_budget =
            (uint64_t)reg->inputs[5].dims[1] * (uint64_t)reg->raw.attr.sdpa.sparse_block_size;
        const uint32_t budget =
            (raw_budget > (uint64_t)aa.max_ctx) ? aa.max_ctx : (uint32_t)raw_budget;
        if (budget == 0U) return false;
        uint32_t part_stride = 0U;
        size_t max_bytes = 0U;
        const uint32_t max_sp = velri_vk_sparse_splits(
            dev, reg, budget, (size_t)VK_SPLITK_MAX_BYTES, &part_stride, &max_bytes);
        if (max_sp < 2U) return false;
        const uint32_t nh = reg->raw.attr.sdpa.n_heads;
        const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
        const uint32_t g_size = velri_vk_sparse_gqa_group(dev, nh, nkvh, aa.d_k, aa.d_v);
        const uint32_t n_q_groups = nh / g_size;
        *out = (vk_capture_sdpa_layer){
            .item_idx = item_idx,
            .desc = {
                .n_heads = nh,
                .n_kv_heads = nkvh,
                .d_k = aa.d_k,
                .d_v = aa.d_v,
                .max_ctx = aa.max_ctx,
                .sliding_window = reg->raw.attr.sdpa.sliding_window,
                .min_len = (n_q_groups <= 4U) ? 64U : VK_SPLITKV_MIN_KV_LEN,
                .split_limit = VK_SPLITKV_MAX_SPLITS,
                .group_heads = g_size,
                .target_wgs = dev->target_wgs,
                .keys_per_split = (g_size > 1U) ? 16U : VELRI_VK_SPARSE_WG_SIZE,
                .max_splits_cap = max_sp,
                .can_slice_decode = 0U,
                .allow_reduce_slice = allow_red_slice ? 1U : 0U,
                .causal = causal_flags,
                .pad = budget,
            },
            .part_stride = part_stride,
            .max_bytes = max_bytes,
            .kv_append_pipe = plan.pipe_id,
            .single_decode_pipe = plan.stage2_decode_pipe_id,
            .splitkv_pipe = plan.stage2_decode_pipe_id,
            .reduce_pipe = plan.stage3_splitkv_reduce_pipe_id,
            .is_sparse = true,
        };
        return true;
    }

    if (vk_attn_is_wide(aa.d_k, aa.d_v) || plan.stage2_splitkv_pipe_id < 0 ||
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

    const uint32_t sw = reg->raw.attr.sdpa.sliding_window;
    const uint32_t eff_max_kv = (sw > 0U && sw < aa.max_ctx) ? sw : aa.max_ctx;
    vk_splitkv_policy pol;
    velri_vk_init_splitkv_policy(dev, reg, ib[0] | ob[1] | ob[2], (size_t)VK_SPLITK_MAX_BYTES, true,
                                 &pol);
    uint32_t max_sp = velri_vk_choose_split_kv(&pol, eff_max_kv);
    if (max_sp < 2U) {
        return false;
    }
    uint32_t part_stride = 0U;
    size_t max_bytes = 0U;
    if (!velri_vk_splitkv_layout(max_sp, pol.n_heads, pol.d_v, &part_stride, &max_bytes)) {
        return false;
    }

    const bool can_slice = (pol.mode == VK_SPLITKV_MODE_SLICED && ib[0] != ob[0] &&
                            ((ib[0] | ib[1] | ib[2] | ob[1] | ob[2]) & 15ULL) == 0ULL);

    *out = (vk_capture_sdpa_layer){
        .item_idx = item_idx,
        .desc = {
            .n_heads = pol.n_heads,
            .n_kv_heads = pol.n_kv_heads,
            .d_k = aa.d_k,
            .d_v = pol.d_v,
            .max_ctx = aa.max_ctx,
            .sliding_window = sw,
            .min_len = pol.min_len,
            .split_limit = pol.split_limit,
            .group_heads = pol.group_heads,
            .target_wgs = pol.target_wgs,
            .keys_per_split = pol.keys_per_split,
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
            (pol.group_heads > 1U) ? PIPE_ATTENTION_GROUPED_F16KV : plan.stage2_splitkv_pipe_id,
        .reduce_pipe = plan.stage3_splitkv_reduce_pipe_id,
        .is_sparse = false,
    };
    return true;
}

typedef struct {
    velri_backend_device *dev;
    const velri_captured_graph *cg;
    const vk_capture_sdpa_layer *layers;
    uint32_t num_layers;
    uint32_t next_layer;
} vk_capture_indirect_ctx;

static velri_status encode_indirect_sdpa_override(void *vctx, uint32_t item_idx,
                                                  const velri_submit_item *it, bool skip_kv_append,
                                                  vk_arg_writer *args_w,
                                                  const vk_sdpa_gate_spec *gate,
                                                  uint32_t gate_consumed, bool *out_handled,
                                                  vk_encoded_dispatch *out) {
    vk_capture_indirect_ctx *c = (vk_capture_indirect_ctx *)vctx;
    if (c->next_layer >= c->num_layers || c->layers[c->next_layer].item_idx != item_idx) {
        *out_handled = false;
        return VELRI_OK;
    }
    const vk_capture_sdpa_layer *layer = &c->layers[c->next_layer];
    const uint32_t layer_idx = c->next_layer++;
    velri_backend_device *dev = c->dev;
    const velri_captured_graph *cg = c->cg;

    const velri_resolved_region *reg = it->region;
    velri_sdpa_step_args aa;
    velri_status st = velri_region_resolve_sdpa_step(reg, it->params, &aa);
    if (st != VELRI_OK) return st;

    uint64_t ib[VELRI_REGION_MAX_INPUTS] = {0};
    uint64_t ob[VELRI_REGION_MAX_OUTPUTS] = {0};
    for (uint32_t k = 0U; k < it->num_inputs; ++k) {
        if (velri_submit_item_input_present(it, k) &&
            (!it->inputs || !velri_vk_binding_bda(&it->inputs[k], &ib[k]))) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t o = 0U; o < it->num_outputs; ++o) {
        if (!it->outputs || !velri_vk_binding_bda(&it->outputs[o], &ob[o])) {
            return VELRI_ERR_INVALID;
        }
    }

    VkPipeline pipe_append = velri_vk_load_pipe(dev, layer->kv_append_pipe);
    VkPipeline pipe_single = velri_vk_load_pipe(dev, layer->single_decode_pipe);
    VkPipeline pipe_skv = velri_vk_load_pipe(dev, layer->splitkv_pipe);
    VkPipeline pipe_red = velri_vk_load_pipe(dev, layer->reduce_pipe);
    if (!pipe_append || !pipe_single || !pipe_skv || !pipe_red) {
        return VELRI_ERR_UNSUPPORTED;
    }

    memset(out, 0, sizeof(*out));
    out->consumed = (layer->is_sparse && gate) ? gate_consumed : 1U;
    out->fused = (layer->is_sparse && gate != nullptr);
    out->splitk_kind = VK_SPLITK_ATTN;
    uint32_t s_base = 0U;

    const VkDeviceSize base_off = (VkDeviceSize)layer_idx * (VkDeviceSize)VK_SDPA_INDIRECT_ENTRY_BYTES;
    const uint64_t entry_bda = (uint64_t)(cg->indirect_buf->bda + base_off);
    const uint32_t same_kv = ((ob[1] == ob[2]) ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);

    if (layer->is_sparse) {
        const bool inline_kv =
            velri_vk_sdpa_can_inline_kv_append(it, &aa, gate, skip_kv_append);
        if (!skip_kv_append && !inline_kv) {
            velri_vk_fill_sdpa_kv_append_stage(dev, pipe_append, reg, &aa, ib, ob,
                                               (uint64_t)cg->step_bda, same_kv,
                                               &out->stages[s_base++]);
        }
        const uint32_t n_q_groups = layer->desc.n_heads / layer->desc.group_heads;
        const bool use_atomic_red =
            (dev->atomic_counters_buf != nullptr &&
             (size_t)n_q_groups * sizeof(uint32_t) <= dev->atomic_counters_buf->size);
        const uint64_t ctr_bda = use_atomic_red ? (uint64_t)dev->atomic_counters_buf->bda : 0ULL;
        if (!velri_vk_fill_sparse_sdpa_stage(
                pipe_skv, reg, &aa, ib, ob, (uint64_t)cg->step_bda, (uint64_t)cg->splitkv_buf->bda,
                layer->part_stride, inline_kv ? ib[1] : 0ULL, inline_kv ? ib[2] : 0ULL,
                (ob[1] == ob[2]), gate, ctr_bda, n_q_groups, 1U, 1U, cg->indirect_buf->buffer,
                base_off + (VkDeviceSize)VK_SDPA_INDIRECT_SPLIT_BYTES, args_w,
                &out->stages[s_base++])) {
            return VELRI_ERR_NOMEM;
        }
        if (use_atomic_red) {
            out->uses_counters = true;
        } else {
            velri_vk_fill_splitkv_reduce_stage_gated(
                pipe_red, (uint64_t)cg->splitkv_buf->bda, ob[0], entry_bda, layer->desc.n_heads,
                aa.d_v, layer->part_stride, 2U, 0U, gate, cg->indirect_buf->buffer,
                base_off + (VkDeviceSize)VK_SDPA_INDIRECT_REDUCE_BYTES, &out->stages[s_base++]);
        }
        out->num_stages = s_base;
        *out_handled = true;
        return VELRI_OK;
    }

    if (!skip_kv_append) {
        velri_vk_fill_sdpa_kv_append_stage(dev, pipe_append, reg, &aa, ib, ob,
                                           (uint64_t)cg->step_bda, same_kv, &out->stages[s_base++]);
    }

    /* 1) Indirect single-decode and 2) Split-KV partials, mutually exclusive at runtime. */
    velri_vk_fill_sdpa_attn_stage(pipe_single, reg, &aa, ib, ob, (uint64_t)cg->step_bda,
                                  layer->desc.can_slice_decode ? 2U : 0U, 0ULL, 0ULL, 1U, 1U,
                                  cg->indirect_buf->buffer,
                                  base_off + (VkDeviceSize)VK_SDPA_INDIRECT_SINGLE_BYTES,
                                  &out->stages[s_base++]);

    velri_vk_fill_splitkv_stage(pipe_skv, reg, &aa, ib, ob, (uint64_t)cg->splitkv_buf->bda,
                                (uint64_t)cg->step_bda, entry_bda, layer->part_stride, 2U,
                                layer->desc.group_heads, cg->indirect_buf->buffer,
                                base_off + (VkDeviceSize)VK_SDPA_INDIRECT_SPLIT_BYTES,
                                &out->stages[s_base]);
    out->stages[s_base].no_barrier_before = true;
    s_base++;

    /* 3) Indirect Split-KV reduce (no-op when single-decode ran). */
    velri_vk_fill_splitkv_reduce_stage(pipe_red, (uint64_t)cg->splitkv_buf->bda, ob[0], entry_bda,
                                       layer->desc.n_heads, aa.d_v, layer->part_stride, 2U, 0U,
                                       cg->indirect_buf->buffer,
                                       base_off + (VkDeviceSize)VK_SDPA_INDIRECT_REDUCE_BYTES,
                                       &out->stages[s_base++]);
    out->num_stages = s_base;
    *out_handled = true;
    return VELRI_OK;
}

static void free_fast_w8_bufs_locked(velri_backend_device *dev, velri_captured_graph *cg) {
    velri_vk_free_buf_locked(dev, cg->fast_meta_buf);  cg->fast_meta_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->splitkv_buf);    cg->splitkv_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->layer_desc_buf); cg->layer_desc_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->indirect_buf);   cg->indirect_buf = nullptr;
}

static velri_status alloc_indirect_sdpa_bufs_locked(velri_backend_device *dev,
                                                    velri_captured_graph *cg, size_t max_skv_bytes,
                                                    uint32_t n_layers) {
    velri_status st = velri_vk_alloc_buf_locked(dev, max_skv_bytes, 256U, &cg->splitkv_buf);
    if (st == VELRI_OK) {
        st = velri_vk_alloc_arg_buf_locked(dev, (size_t)n_layers * sizeof(vk_sdpa_layer_desc),
                                           &cg->layer_desc_buf);
    }
    if (st == VELRI_OK) {
        st = velri_vk_alloc_indirect_buf_locked(
            dev, (size_t)n_layers * (size_t)VK_SDPA_INDIRECT_ENTRY_BYTES, &cg->indirect_buf);
    }
    return st;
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

static inline void push_unique_pipe(int *ids, bool *seen, size_t *n, int id) {
    if (id >= 0 && id < PIPE_COUNT && !seen[id]) {
        seen[id] = true;
        ids[(*n)++] = id;
    }
}

static void precompile_capture_pipes_unlocked(velri_backend_device *dev,
                                              const velri_submit_item *items, uint32_t count,
                                              uint32_t argmax_count) {
    int ids[PIPE_COUNT];
    bool seen[PIPE_COUNT] = {false};
    size_t n = 0U;
    bool has_sdpa = false;
    bool has_f16_kv = false;
    bool has_f32_kv = false;
    bool has_w8 = false;
    if (argmax_count > 0U) {
        push_unique_pipe(ids, seen, &n, PIPE_ARGMAX_F32);
    }
    for (uint32_t i = 0U; i < count; ++i) {
        if (items[i].region && items[i].region->kind == VELRI_REGION_SDPA) {
            has_sdpa = true;
            if (items[i].region->outputs[1].dtype == VELRI_DTYPE_F16) has_f16_kv = true;
            else has_f32_kv = true;
            if (!items[i].prepared) {
                struct velri_prepared_op plan;
                if (velri_region_validate(items[i].region) == VELRI_OK &&
                    velri_vk_resolve_region_pipes(dev, items[i].region, &plan) == VELRI_OK) {
                    const bool reg_f16 = (items[i].region->outputs[1].dtype == VELRI_DTYPE_F16);
                    const uint32_t reg_rows = (uint32_t)items[i].region->inputs[0].dims[0];
                    const int rp[5] = {plan.pipe_id, plan.stage2_decode_pipe_id,
                                       plan.stage2_prefill_pipe_id, plan.stage2_splitkv_pipe_id,
                                       plan.stage3_splitkv_reduce_pipe_id};
                    for (size_t k = 0U; k < 5U; ++k) {
                        push_unique_pipe(ids, seen, &n, rp[k]);
                    }
                    if (plan.flash_prefill) {
                        push_unique_pipe(ids, seen, &n, velri_vk_flash_pipe_id(dev, reg_f16));
                    }
                    if (velri_vk_fa2_fits(dev, items[i].region, reg_rows) ||
                        (items[i].region->raw.attr.sdpa.sparse_block_size > 0U &&
                         reg_rows >= 16U &&
                         velri_vk_fa2_layout_fits(dev, items[i].region))) {
                        push_unique_pipe(
                            ids, seen, &n,
                            velri_vk_fa2_pipe_id(dev, items[i].region->raw.attr.sdpa.head_dim_k,
                                                 reg_f16));
                    }
                }
            }
        } else if (items[i].region) {
            const velri_resolved_region *reg = items[i].region;
            if (reg->kind == VELRI_REGION_MULTI_LINEAR) {
                const velri_linear_mode lk = velri_linear_classify(&reg->raw.attr.multi_linear.desc);
                if (lk == VELRI_LIN_W8A8_F32) {
                    has_w8 = true;
                } else if (dev->subgroup_size == 32U &&
                           (lk == VELRI_LIN_F32 || lk == VELRI_LIN_F32X_F16W ||
                            lk == VELRI_LIN_F32X_BF16W)) {
                    if (reg->raw.attr.multi_linear.num_projs == 3U) {
                        push_unique_pipe(ids, seen, &n, PIPE_RMS_QKV_F32);
                        push_unique_pipe(ids, seen, &n, PIPE_RMS_QKV_F16KV);
                    } else if (reg->raw.attr.multi_linear.num_projs == 2U) {
                        push_unique_pipe(ids, seen, &n, PIPE_RMS_GATED_GEMV_F32);
                    }
                }
            } else if (reg->kind == VELRI_REGION_LINEAR_RESIDUAL &&
                       velri_linear_classify(&reg->raw.attr.linear_residual.desc) ==
                           VELRI_LIN_W8A8_F32) {
                has_w8 = true;
            } else if (reg->kind == VELRI_REGION_QKV_PROJ && dev->subgroup_size == 32U) {
                push_unique_pipe(ids, seen, &n, PIPE_RMS_QKV_F32);
                push_unique_pipe(ids, seen, &n, PIPE_RMS_QKV_F16KV);
            } else if (reg->kind == VELRI_REGION_GATED_MLP &&
                       !reg->raw.attr.gated_mlp.quantize_out && dev->subgroup_size == 32U) {
                push_unique_pipe(ids, seen, &n, PIPE_RMS_GATED_GEMV_F32);
            } else if ((reg->kind == VELRI_REGION_RECURRENT_GATE ||
                        reg->kind == VELRI_REGION_CONV1D_ACT) &&
                       dev->subgroup_size == 32U) {
                push_unique_pipe(ids, seen, &n, PIPE_GDN_GATE_CONV1D_F32);
            } else if (reg->kind == VELRI_REGION_STREAM_MIX) {
                push_unique_pipe(ids, seen, &n, PIPE_FUSED_ADD_RMSNORM_F32);
                push_unique_pipe(ids, seen, &n, PIPE_FUSED_GATED_ADD_RMSNORM_F32);
                if (dev->subgroup_size == 32U) {
                    push_unique_pipe(ids, seen, &n, PIPE_STREAM_MIX_COMBINE_DOWN_F32);
                    push_unique_pipe(ids, seen, &n, PIPE_STREAM_MIX_COMBINE_DOWN_GATED_F32);
                }
            }
            if (!items[i].prepared) {
                struct velri_prepared_op plan;
                if (velri_region_validate(reg) == VELRI_OK &&
                    velri_vk_resolve_region_pipes(dev, reg, &plan) == VELRI_OK) {
                    push_unique_pipe(ids, seen, &n, plan.pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.alt_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.stage2_quant_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.stage2_decode_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.stage2_prefill_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.stage2_splitkv_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.stage3_splitkv_reduce_pipe_id);
                    push_unique_pipe(ids, seen, &n, plan.reduce_pipe_id);
                }
            }
        } else if (items[i].op) {
            if (items[i].op->kind == VELRI_OP_LAYERNORM && dev->subgroup_size == 32U) {
                push_unique_pipe(ids, seen, &n, PIPE_LN_GEMV_F32);
            }
            if (items[i].op->kind == VELRI_OP_RMSNORM && dev->subgroup_size == 32U) {
                push_unique_pipe(ids, seen, &n, PIPE_QSA_IDX_QK_PREP_F32);
                if ((dev->caps_mask & VK_CAP_F16_KV) != 0U) {
                    push_unique_pipe(ids, seen, &n, PIPE_QSA_IDX_QK_PREP_F16KV);
                }
            }
            if (items[i].op->kind == VELRI_OP_LINEAR) {
                const velri_resolved_op *lop = items[i].op;
                velri_linear_mode lm = velri_linear_classify(&lop->raw.attr.linear.desc);
                if (lm == VELRI_LIN_W8A8_F32) {
                    has_w8 = true;
                } else if (lm == VELRI_LIN_F32X_BF16W &&
                           velri_vk_choose_gemv_split_k(
                               dev, 1U, (uint32_t)lop->inputs[1].dims[0],
                               (uint32_t)lop->inputs[0].dims[1]) > 1U) {
                    push_unique_pipe(ids, seen, &n, PIPE_SPLITK_REDUCE);
                }
                if (!items[i].prepared && lop->num_inputs >= 2U && lop->num_outputs >= 1U &&
                    lop->inputs[0].dtype == VELRI_DTYPE_F32 &&
                    lop->outputs[0].dtype == VELRI_DTYPE_F32) {
                    const size_t rows = lop->inputs[0].dims[0];
                    if (lop->inputs[1].dims[0] == 1U) {
                        push_unique_pipe(ids, seen, &n, PIPE_FUSED_GATED_RESIDUAL_F32);
                        push_unique_pipe(ids, seen, &n, PIPE_FUSED_GATED_ADD_RMSNORM_F32);
                        if (dev->subgroup_size == 32U) {
                            push_unique_pipe(ids, seen, &n, PIPE_STREAM_MIX_COMBINE_DOWN_GATED_F32);
                        }
                    }
                    if ((rows <= 8U || velri_op_is_dynamic_seq(lop)) &&
                        dev->subgroup_size == 32U && lop->inputs[1].dims[0] <= 512U) {
                        push_unique_pipe(ids, seen, &n, PIPE_FUSED_LINEAR_TOPK_F32);
                        if (lop->inputs[1].dtype == VELRI_DTYPE_F16 &&
                            lop->inputs[1].dims[0] <= 256U) {
                            push_unique_pipe(ids, seen, &n, PIPE_FUSED_LINEAR_TOPK_F16_256);
                        }
                    }
                }
            }
            if (items[i].op->kind == VELRI_OP_DELTA_RULE &&
                items[i].op->raw.attr.delta_rule.head_dim_k <= 128U &&
                (items[i].op->raw.attr.delta_rule.head_dim_v & 3U) == 0U) {
                push_unique_pipe(ids, seen, &n, PIPE_DELTA_RULE_DECODE_F32);
            }
            if (items[i].op->kind == VELRI_OP_BATCHED_MATMUL &&
                items[i].op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT &&
                items[i].op->raw.attr.batched_matmul.n_groups == 1U) {
                push_unique_pipe(ids, seen, &n,
                                 (items[i].op->inputs[1].dtype == VELRI_DTYPE_F16)
                                     ? PIPE_BMM_SEQ_NT_TOPK_F16KV
                                     : PIPE_BMM_SEQ_NT_TOPK_F32);
            }
            if (!items[i].prepared) {
                struct velri_prepared_op plan;
                if (velri_op_validate(items[i].op) == VELRI_OK &&
                    velri_vk_resolve_op_pipes(dev, items[i].op, &plan) == VELRI_OK &&
                    !plan.is_custom) {
                    const int op_p[3] = {plan.pipe_id, plan.alt_pipe_id, plan.reduce_pipe_id};
                    for (size_t k = 0U; k < 3U; ++k) {
                        push_unique_pipe(ids, seen, &n, op_p[k]);
                    }
                }
            }
        }
    }
    if (has_sdpa) {
        push_unique_pipe(ids, seen, &n, PIPE_SDPA_INDIRECT_SETUP);
        if (has_f16_kv) {
            push_unique_pipe(ids, seen, &n, PIPE_ATTENTION_GROUPED_F16KV);
            push_unique_pipe(ids, seen, &n, PIPE_ATTENTION_SPLITKV_F16KV);
        }
        if (has_f32_kv) {
            push_unique_pipe(ids, seen, &n, PIPE_ATTENTION_SPLITKV_F32);
        }
    }
    if (has_w8 && dev->subgroup_size == 32U) {
        const int common_w8[] = {
            PIPE_W8_FAST_EMBED, PIPE_W8_FAST_PREMETA_RMS_QUANT,
            PIPE_W8_FAST_GEMV_RES_S, PIPE_W8_FAST_GEMV_RES, PIPE_W8_FAST_GATED, PIPE_GEMV_W8A8,
            PIPE_RMSNORM_F32,
        };
        for (size_t k = 0U; k < sizeof(common_w8) / sizeof(common_w8[0]); ++k) {
            push_unique_pipe(ids, seen, &n, common_w8[k]);
        }
        if (has_sdpa) {
            push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_SDPA_REDUCE_F32);
            if (has_f16_kv) {
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_QKV_F16KV);
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_SDPA_GQA2_F16KV);
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_SDPA_SHORT_F16KV);
            }
            if (has_f32_kv) {
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_QKV_F32);
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_SDPA_GQA2_F32);
                push_unique_pipe(ids, seen, &n, PIPE_W8_FAST_SDPA_SHORT_F32);
            }
        }
    }
    if (n > 0U) {
        velri_vk_precompile_pipes(dev, ids, n);
    }
}

static void update_capture_rope_pos_bounds(velri_captured_graph *cg, bool *seen_pos_op,
                                           size_t def_pos, uint32_t nt, size_t rotary_dim,
                                           bool freq_mode, const velri_tensor_view *cos_v,
                                           const velri_tensor_view *sin_v) {
    if (def_pos > (size_t)UINT32_MAX) {
        cg->require_explicit_pos_offset = true;
    } else if (!*seen_pos_op) {
        cg->default_pos_offset = (uint32_t)def_pos;
        *seen_pos_op = true;
    } else if (cg->default_pos_offset != (uint32_t)def_pos) {
        cg->require_explicit_pos_offset = true;
    }
    if (freq_mode) {
        return;
    }
    const size_t half = rotary_dim / 2U;
    size_t ct_n = 0U, st_n = 0U;
    if (half > 0U && velri_tensor_view_num_elements(cos_v, &ct_n) == VELRI_OK &&
        velri_tensor_view_num_elements(sin_v, &st_n) == VELRI_OK) {
        const size_t tbl_rows = (ct_n < st_n ? ct_n : st_n) / half;
        const size_t rem = (tbl_rows >= (size_t)nt) ? (tbl_rows - (size_t)nt) : 0U;
        const uint32_t lim = (rem > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)rem;
        cg->has_pos_bound = true;
        if (lim < cg->max_pos_offset) cg->max_pos_offset = lim;
    }
}

static velri_status init_generic_indirect_sdpa_locked(velri_backend_device *dev,
                                                      velri_captured_graph *cg,
                                                      const vk_capture_sdpa_layer *sdpa_layers,
                                                      uint32_t num_sdpa, size_t max_skv_bytes,
                                                      VkPipeline *out_setup_pipe) {
    *out_setup_pipe = VK_NULL_HANDLE;
    if (num_sdpa == 0U || max_skv_bytes == 0U) {
        return VELRI_OK;
    }
    VkPipeline sp = velri_vk_load_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
    if (!sp) {
        return VELRI_ERR_UNSUPPORTED;
    }
    velri_status st = alloc_indirect_sdpa_bufs_locked(dev, cg, max_skv_bytes, num_sdpa);
    if (st != VELRI_OK) {
        return st;
    }
    vk_sdpa_layer_desc *desc_map = (vk_sdpa_layer_desc *)cg->layer_desc_buf->host_map;
    for (uint32_t r = 0U; r < num_sdpa; ++r) {
        desc_map[r] = sdpa_layers[r].desc;
    }
    cg->num_sdpa_layers = num_sdpa;
    *out_setup_pipe = sp;
    return VELRI_OK;
}

static bool prepare_premeta_capture_locked(velri_backend_device *dev, velri_captured_graph *cg,
                                           const vk_premeta_plan *pm, uint64_t *out_ep_base,
                                           size_t *out_ep_stride, size_t *out_arg_used) {
    if (velri_vk_alloc_buf_locked(dev, pm->fast_buf_bytes, 256U, &cg->fast_meta_buf) != VELRI_OK ||
        velri_vk_ensure_arg_buf_locked(dev, &cg->arg_buf, pm->arg_slab_bytes) != VELRI_OK ||
        (pm->any_split_sdpa &&
         alloc_indirect_sdpa_bufs_locked(dev, cg, pm->max_skv_bytes, pm->num_sdpa_layers) !=
             VELRI_OK)) {
        free_fast_w8_bufs_locked(dev, cg);
        return false;
    }
    vk_arg_writer arg_w = {
        .buf = cg->arg_buf,
        .used = 0U,
        .cap = cg->arg_buf->size,
        .failed = false,
    };
    if (!velri_vk_write_premeta_slabs(pm, (uint64_t)cg->step_bda, &arg_w, out_ep_base,
                                      out_ep_stride)) {
        free_fast_w8_bufs_locked(dev, cg);
        return false;
    }
    *out_arg_used = arg_w.used;
    if (pm->any_split_sdpa) {
        if (alloc_tail_cmd_locked(dev, cg->pool, &cg->cmd_long) != VELRI_OK) {
            free_fast_w8_bufs_locked(dev, cg);
            cg->cmd_long = VK_NULL_HANDLE;
            return false;
        }
        velri_vk_fill_premeta_sdpa_descs(pm, cg->layer_desc_buf->host_map);
        cg->num_sdpa_layers = pm->num_sdpa_layers;
        cg->long_kv_min = pm->long_kv_min;
    } else {
        cg->num_sdpa_layers = 0U;
        cg->long_kv_min = 0U;
    }
    return true;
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

    /* Activate device and precompile any required capture pipelines OFF `dev->mtx`. */
    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) {
        return st;
    }
    precompile_capture_pipes_unlocked(dev, items, count, argmax_count);

    velri_captured_graph *cg = (velri_captured_graph *)calloc(1U, sizeof(*cg));
    if (!cg) {
        return VELRI_ERR_NOMEM;
    }

    vk_capture_sdpa_layer *sdpa_layers = nullptr;
    uint32_t num_sdpa = 0U;
    size_t max_skv_bytes = 0U;
    size_t max_capture_scratch = 0U;
    vk_premeta_plan pm_plan;
    memset(&pm_plan, 0, sizeof(pm_plan));
    vk_encoded_dispatch *enc_arr = nullptr;

    velri_os_mutex_lock(dev->mtx);
    st = velri_vk_init_cmd_slot(dev, &cg->pool, &cg->cmd, &cg->fence);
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
                 op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NN &&
                 op->raw.attr.batched_matmul.dynamic_kv)) {
                st = VELRI_ERR_UNSUPPORTED;
                goto fail;
            }
            if (op->kind == VELRI_OP_ROPE) {
                uint32_t nt = 1U;
                (void)velri_op_active_rows(op, items[i].params, &nt);
                update_capture_rope_pos_bounds(cg, &seen_pos_op, op->raw.attr.rope.pos_offset, nt,
                                               op->raw.attr.rope.rotary_dim,
                                               op->raw.attr.rope.freq_mode, &op->inputs[1],
                                               &op->inputs[2]);
            } else if (op->kind == VELRI_OP_GATHER && !velri_op_gather_has_indices(op)) {
                const size_t def_pos = op->raw.attr.gather.pos_offset;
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
                const size_t tbl_rows = op->inputs[0].dims[0];
                const size_t rem = (tbl_rows >= (size_t)nt) ? (tbl_rows - (size_t)nt) : 0U;
                const uint32_t lim = (rem > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)rem;
                cg->has_pos_bound = true;
                if (lim < cg->max_pos_offset) cg->max_pos_offset = lim;
            } else if (op->kind == VELRI_OP_SLICE_WRITE ||
                       (op->kind == VELRI_OP_BATCHED_MATMUL &&
                        op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT &&
                        op->raw.attr.batched_matmul.dynamic_kv)) {
                uint32_t nt = 1U;
                (void)velri_op_active_rows(op, items[i].params, &nt);
                size_t logical_max = velri_op_kv_logical_max_ctx(op);
                uint32_t max_ctx =
                    (logical_max > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)logical_max;
                uint32_t kv_lim = (max_ctx >= nt) ? (max_ctx - nt) : 0U;
                cg->has_kv_bound = true;
                if (kv_lim < cg->max_kv_pos) cg->max_kv_pos = kv_lim;
            } else if (op->kind == VELRI_OP_CUSTOM && items[i].prepared) {
                size_t cb = velri_align_up(items[i].prepared->splitk_bytes, 256U);
                size_t wave_cb = cb * 4U;
                if (wave_cb > (size_t)VK_SPLITK_MAX_BYTES) wave_cb = cb;
                if (wave_cb > max_capture_scratch) max_capture_scratch = wave_cb;
            } else if (op->kind == VELRI_OP_LINEAR &&
                       velri_linear_classify(&op->raw.attr.linear.desc) == VELRI_LIN_F32X_BF16W) {
                uint32_t gsk = velri_vk_choose_gemv_split_k(
                    dev, 1U, (uint32_t)op->inputs[1].dims[0], (uint32_t)op->inputs[0].dims[1]);
                size_t gsk_bytes = 0U;
                if (gsk > 1U &&
                    velri_vk_splitk_layout(gsk, 1U, (uint32_t)op->inputs[1].dims[0], nullptr,
                                           &gsk_bytes)) {
                    size_t wave_b = velri_align_up(gsk_bytes, 256U) * 4U;
                    if (wave_b > (size_t)VK_SPLITK_MAX_BYTES) wave_b = gsk_bytes;
                    if (wave_b > max_capture_scratch) max_capture_scratch = wave_b;
                }
            }
        } else if (items[i].region) {
            const velri_resolved_region *reg = items[i].region;
            if (reg->kind == VELRI_REGION_ROPE_QK) {
                uint32_t nt = 1U;
                (void)velri_region_active_rows(reg, items[i].params, &nt);
                update_capture_rope_pos_bounds(cg, &seen_pos_op, reg->raw.attr.rope_qk.pos_offset,
                                               nt, reg->raw.attr.rope_qk.rotary_dim,
                                               reg->raw.attr.rope_qk.freq_mode, &reg->inputs[2],
                                               &reg->inputs[3]);
            } else if (reg->kind == VELRI_REGION_QKV_PROJ && reg->raw.attr.qkv_proj.has_rope) {
                uint32_t nt = 1U;
                (void)velri_region_active_rows(reg, items[i].params, &nt);
                update_capture_rope_pos_bounds(cg, &seen_pos_op, reg->raw.attr.qkv_proj.pos_offset,
                                               nt, reg->raw.attr.qkv_proj.rotary_dim,
                                               reg->raw.attr.qkv_proj.freq_mode, &reg->inputs[11],
                                               &reg->inputs[12]);
            }
            /* Sparse decode replays a fixed grid. Reserve its planned partials
             * once, just like the temporary buffers for stream mixing. */
            if (reg->kind == VELRI_REGION_STREAM_MIX ||
                reg->kind == VELRI_REGION_SPARSE_INDEX_TOPK ||
                (reg->kind == VELRI_REGION_SDPA && reg->raw.attr.sdpa.sparse_block_size > 0U)) {
                size_t region_bytes = 0U;
                if (items[i].prepared) {
                    region_bytes = items[i].prepared->splitk_bytes;
                } else {
                    struct velri_prepared_op plan;
                    if (velri_region_validate(reg) == VELRI_OK &&
                        velri_vk_resolve_region_pipes(dev, reg, &plan) == VELRI_OK) {
                        region_bytes = plan.splitk_bytes;
                    }
                }
                if (region_bytes > max_capture_scratch) {
                    max_capture_scratch = region_bytes;
                }
            }
            if (reg->kind == VELRI_REGION_SDPA) {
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
    }

    /* Region-driven W8A8 pre-meta capture stream (planned & emitted in lowering.c) vs generic. */
    uint64_t fast_ep_base = 0ULL;
    size_t fast_ep_stride = 0U;
    size_t pm_arg_used = 0U;
    bool use_premeta = false;
    if (velri_vk_plan_premeta_capture(dev, items, count, &pm_plan)) {
        use_premeta = prepare_premeta_capture_locked(dev, cg, &pm_plan, &fast_ep_base,
                                                     &fast_ep_stride, &pm_arg_used);
        if (!use_premeta) {
            free(pm_plan.actions);
            pm_plan.actions = nullptr;
        }
    }

    VkPipeline setup_pipe = VK_NULL_HANDLE;
    const size_t capture_scratch_bytes =
        (max_capture_scratch > max_skv_bytes) ? max_capture_scratch : max_skv_bytes;
    if (!use_premeta) {
        st = init_generic_indirect_sdpa_locked(dev, cg, sdpa_layers, num_sdpa,
                                               capture_scratch_bytes, &setup_pipe);
        if (st == VELRI_OK && !cg->splitkv_buf && max_capture_scratch > 0U) {
            st = velri_vk_alloc_buf_locked(dev, max_capture_scratch, 256U, &cg->splitkv_buf);
        }
        if (st != VELRI_OK) goto fail;
    }

    /* Emit dispatches (pre-meta via lowering.c or generic via velri_vk_encode_batch) and record
     * through the single recorder (`velri_vk_record_encoded_dispatches`). */
    const uint32_t enc_cap = count + (use_premeta ? pm_plan.num_lm_heads : 0U) + 4U;
    enc_arr = (vk_encoded_dispatch *)malloc((size_t)enc_cap * sizeof(*enc_arr));
    if (!enc_arr) {
        st = VELRI_ERR_NOMEM;
        goto fail;
    }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0U,
    };
    vk_arg_writer pm_generic_arg_w = {
        .buf = cg->arg_buf,
        .used = pm_arg_used,
        .cap = cg->arg_buf ? cg->arg_buf->size : 0U,
        .failed = false,
    };
    const size_t generic_arg_base = pm_generic_arg_w.used;
    uint32_t n_passes = (use_premeta && cg->cmd_long != VK_NULL_HANDLE) ? 2U : 1U;
    for (uint32_t pass = 0U; pass < n_passes; ++pass) {
        const bool is_long = (pass == 1U);
        VkCommandBuffer cmd = is_long ? cg->cmd_long : cg->cmd;
        uint32_t num_enc = 0U;
        if (use_premeta) {
            /* Both passes emit identical GENERIC slabs; reuse the same slice of cg->arg_buf. */
            pm_generic_arg_w.used = generic_arg_base;
            pm_generic_arg_w.failed = false;
            vk_premeta_emit_ctx emit = {
                .plan = &pm_plan,
                .items = items,
                .item_count = count,
                .step_bda = (uint64_t)cg->step_bda,
                .fast_meta_bda = (uint64_t)cg->fast_meta_buf->bda,
                .splitkv_bda = cg->splitkv_buf ? (uint64_t)cg->splitkv_buf->bda : 0ULL,
                .layer_desc_bda = cg->layer_desc_buf ? (uint64_t)cg->layer_desc_buf->bda : 0ULL,
                .indirect_buf = cg->indirect_buf ? cg->indirect_buf->buffer : VK_NULL_HANDLE,
                .indirect_bda = cg->indirect_buf ? (uint64_t)cg->indirect_buf->bda : 0ULL,
                .qkv_ep_base_bda = fast_ep_base,
                .qkv_ep_stride = fast_ep_stride,
                .generic_args_w = &pm_generic_arg_w,
                .is_long = is_long,
            };
            st = velri_vk_emit_premeta_capture(dev, &emit, enc_arr, enc_cap, &num_enc);
            if (st != VELRI_OK && pass == 0U) {
                /* Cleanly fall back to generic capture before any command buffer is recorded. */
                free_fast_w8_bufs_locked(dev, cg);
                cg->cmd_long = VK_NULL_HANDLE;
                cg->num_sdpa_layers = 0U;
                cg->long_kv_min = 0U;
                free(pm_plan.actions);
                pm_plan.actions = nullptr;
                use_premeta = false;
                n_passes = 1U;
                st = init_generic_indirect_sdpa_locked(dev, cg, sdpa_layers, num_sdpa,
                                                       capture_scratch_bytes, &setup_pipe);
                if (st == VELRI_OK && !cg->splitkv_buf && max_capture_scratch > 0U) {
                    st = velri_vk_alloc_buf_locked(dev, max_capture_scratch, 256U,
                                                   &cg->splitkv_buf);
                }
                if (st != VELRI_OK) goto fail;
            }
        }
        if (!use_premeta) {
            vk_arg_writer arg_w = {
                .buf = cg->arg_buf,
                .used = 0U,
                .cap = cg->arg_buf ? cg->arg_buf->size : 0U,
                .failed = false,
            };
            uint32_t enc_off = 0U;
            if (cg->num_sdpa_layers > 0U) {
                memset(&enc_arr[0], 0, sizeof(enc_arr[0]));
                velri_vk_fill_sdpa_indirect_setup_stage(
                    setup_pipe, (uint64_t)cg->step_bda, (uint64_t)cg->layer_desc_buf->bda,
                    (uint64_t)cg->indirect_buf->bda, cg->num_sdpa_layers, true,
                    &enc_arr[0].stages[0]);
                enc_arr[0].num_stages = 1U;
                enc_arr[0].consumed = 0U;
                enc_arr[0].fused = true;
                enc_off = 1U;
            }
            vk_capture_indirect_ctx ind_ctx = {
                .dev = dev,
                .cg = cg,
                .layers = sdpa_layers,
                .num_layers = cg->num_sdpa_layers,
                .next_layer = 0U,
            };
            uint32_t num_body = 0U;
            const bool allow_cap_scratch = (cg->splitkv_buf != nullptr && max_capture_scratch > 0U);
            const uint64_t cap_sk_bda = allow_cap_scratch ? (uint64_t)cg->splitkv_buf->bda : 0ULL;
            const size_t cap_sk_sz = allow_cap_scratch ? cg->splitkv_buf->size : 0U;
            st = velri_vk_encode_batch(
                dev, items, count, (uint64_t)cg->step_bda, allow_cap_scratch, !allow_cap_scratch,
                cap_sk_bda, cap_sk_sz, &arg_w,
                (cg->num_sdpa_layers > 0U) ? encode_indirect_sdpa_override : nullptr, &ind_ctx,
                enc_arr + enc_off, enc_cap - enc_off, &num_body, nullptr);
            num_enc = enc_off + num_body;
        }
        if (st != VELRI_OK) {
            goto fail;
        }
        if (dev->vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
            st = VELRI_ERR_EXEC;
            goto fail;
        }
        const uint64_t rec_sk_bda =
            (!use_premeta && cg->splitkv_buf && max_capture_scratch > 0U) ? (uint64_t)cg->splitkv_buf->bda : 0ULL;
        const size_t rec_sk_sz =
            (!use_premeta && cg->splitkv_buf && max_capture_scratch > 0U) ? cg->splitkv_buf->size : 0U;
        velri_vk_record_encoded_dispatches(dev, cmd, items, count, enc_arr, num_enc, rec_sk_bda,
                                           rec_sk_sz);
        if (dev->vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            st = VELRI_ERR_EXEC;
            goto fail;
        }
    }
    free(enc_arr);
    enc_arr = nullptr;
    free(pm_plan.actions);
    pm_plan.actions = nullptr;

    /* Record optional tiny tail command buffers: full logits readback (<= 4 MiB) & GPU argmax. */
    const vk_buf *source = (const vk_buf *)io_arena;
    const void *direct_readback = nullptr;
    if (source && out_readback && range.bytes > 0U && range.offset <= source->size &&
        range.bytes <= source->size - range.offset && range.bytes <= VK_READBACK_MAX_BYTES) {
        if (source->is_shared_host && source->host_map) {
            /* Output arena is already HOST_COHERENT (+ HOST_CACHED) and flushed by the
             * shared-host epilogue barrier inside cg->cmd; skip readback buffer & tail copy. */
            direct_readback = (const uint8_t *)source->host_map + range.offset;
        } else if (velri_vk_alloc_readback_locked(dev, range.bytes, &cg->readback) == VELRI_OK &&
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
        velri_vk_load_pipe(dev, PIPE_ARGMAX_F32) != VK_NULL_HANDLE) {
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
    cg->comp.submit_ns = 0ULL;
    cg->comp.est_wait_ns = 0ULL;

    if (out_readback) {
        if (direct_readback) {
            *out_readback = direct_readback;
        } else if (cg->readback) {
            *out_readback = cg->readback->host_map;
        }
    }
    *out_graph = cg;
    free(sdpa_layers);
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;

fail:
    free(enc_arr);
    free(pm_plan.actions);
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
    const bool use_long = (graph->cmd_long != VK_NULL_HANDLE && graph->long_kv_min > 0U &&
                           (eff_kv + 1U) >= graph->long_kv_min);
    cmds[n_cmds++] = use_long ? graph->cmd_long : graph->cmd;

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
    graph->comp.submit_ns = velri_os_monotonic_ns();

    *out_completion = &graph->comp;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;
}
