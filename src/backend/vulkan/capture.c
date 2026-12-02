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
    const bool allow_red_slice = (dev->subgroup_size == 32U && (aa.d_v % 8U) == 0U);
    const uint32_t causal_flags =
        (reg->raw.attr.sdpa.causal ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);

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
                                                  bool *out_handled, vk_encoded_dispatch *out) {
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

    uint64_t ib[3] = {0}, ob[3] = {0};
    for (uint32_t k = 0U; k < 3U; ++k) {
        if (!velri_vk_binding_bda(&it->inputs[k], &ib[k]) ||
            !velri_vk_binding_bda(&it->outputs[k], &ob[k])) {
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
    out->consumed = 1U;
    out->splitk_kind = VK_SPLITK_ATTN;
    uint32_t s_base = 0U;

    const uint32_t same_kv = ((ob[1] == ob[2]) ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
    if (!skip_kv_append) {
        velri_vk_fill_sdpa_kv_append_stage(dev, pipe_append, reg, &aa, ib, ob,
                                           (uint64_t)cg->step_bda, same_kv, &out->stages[s_base++]);
    }

    const VkDeviceSize base_off = (VkDeviceSize)layer_idx * (VkDeviceSize)VK_SDPA_INDIRECT_ENTRY_BYTES;
    const uint64_t entry_bda = (uint64_t)(cg->indirect_buf->bda + base_off);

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

static inline uint32_t sm_balanced_gx(const velri_backend_device *dev, uint32_t raw_gx,
                                      uint32_t cap) {
    if (dev->sm_count > 0U) {
        uint32_t a = velri_div_ceil_u32(raw_gx, dev->sm_count) * dev->sm_count;
        if (a <= cap && a <= raw_gx + raw_gx / 2U) raw_gx = a;
    }
    return velri_vk_clamp_gx(dev, raw_gx);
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

static void record_indirect_setup_stage(velri_backend_device *dev, VkCommandBuffer cmd,
                                        VkPipeline pipe_setup, const velri_captured_graph *cg,
                                        uint32_t n_layers) {
    vk_sdpa_indirect_setup_args sa = {
        .step_params = (uint64_t)cg->step_bda,
        .descs = (uint64_t)cg->layer_desc_buf->bda,
        .entries = (uint64_t)cg->indirect_buf->bda,
        .num_layers = n_layers,
        .pad = 0U,
    };
    vk_dispatch_stage ds;
    set_dispatch_stage(&ds, pipe_setup, &sa, sizeof(sa), velri_div_ceil_u32(n_layers, 64U), 1U, 1U);
    velri_vk_record_stage(dev, cmd, &ds);
}

static void record_indirect_compute_barrier(velri_backend_device *dev, VkCommandBuffer cmd) {
    VkMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                         VK_ACCESS_SHADER_WRITE_BIT,
    };
    dev->vkCmdPipelineBarrier(
        cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &bar,
        0U, nullptr, 0U, nullptr);
}

static void record_fast_gemv_res(velri_backend_device *dev, VkCommandBuffer cmd, VkPipeline pipe,
                                 uint64_t x, uint64_t meta_in, uint64_t w, uint64_t w_scale,
                                 uint64_t bias, uint64_t residual, uint64_t next_norm_w,
                                 uint64_t meta_out, uint32_t channels, uint32_t k,
                                 uint32_t meta_count, uint32_t next_norm_flags, uint32_t gx) {
    vk_fast_gemv_res_direct_args ga = {
        .x = x, .meta_in = meta_in, .w = w, .w_scale = w_scale, .bias = bias,
        .residual = residual, .next_norm_w = next_norm_w, .meta_out = meta_out,
        .channels = channels, .k16 = k / 16U, .stride16 = k / 16U, .meta_count = meta_count,
        .next_norm_flags = next_norm_flags, .grid_x = gx,
    };
    vk_dispatch_stage ds;
    set_dispatch_stage(&ds, pipe, &ga, sizeof(ga), gx, 1U, 1U);
    velri_vk_record_stage(dev, cmd, &ds);
}

static inline size_t persist_align256(size_t v) {
    return (v + 255U) & ~(size_t)255U;
}

static velri_status alloc_tail_cmd_locked(velri_backend_device *dev, VkCommandPool pool,
                                          VkCommandBuffer *out_cmd);

/* Record a zero-SMEM 128-thread pre-meta W8A8 decode command buffer for a batch matched by
 * `velri_vk_match_fast_w8a8_decode` in `lowering.c`. */
static bool try_capture_fast_w8a8_decode(velri_backend_device *dev, const velri_submit_item *items,
                                         uint32_t count, velri_captured_graph *cg) {
    vk_fast_w8_match wm;
    if (!velri_vk_match_fast_w8a8_decode(dev, items, count, &wm)) {
        return false;
    }
    const vk_fast_w8_model_info md = wm.md;
    vk_fast_w8_layer_info *ld_arr = wm.layers;
    const uint32_t n_layers = wm.n_layers;
    const bool kv_is_f16 = wm.kv_is_f16;
    const bool use_private_x = wm.use_private_x;

    VkPipeline pipe_setup = velri_vk_load_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
    VkPipeline pipe_embed = velri_vk_load_pipe(dev, PIPE_W8_FAST_EMBED);
    VkPipeline pipe_prmsq = velri_vk_load_pipe(dev, PIPE_W8_FAST_PREMETA_RMS_QUANT);
    VkPipeline pipe_qkv =
        velri_vk_load_pipe(dev, kv_is_f16 ? PIPE_W8_FAST_QKV_F16KV : PIPE_W8_FAST_QKV_F32);
    VkPipeline pipe_sdpa_gqa2 = velri_vk_load_pipe(
        dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_GQA2_F16KV : PIPE_W8_FAST_SDPA_GQA2_F32);
    VkPipeline pipe_sdpa_s = velri_vk_load_pipe(
        dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_SHORT_F16KV : PIPE_W8_FAST_SDPA_SHORT_F32);
    VkPipeline pipe_sdpa =
        velri_vk_load_pipe(dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_F16KV : PIPE_W8_FAST_SDPA_F32);
    VkPipeline pipe_sred = velri_vk_load_pipe(dev, PIPE_W8_FAST_SDPA_REDUCE_F32);
    VkPipeline pipe_gemv_s = velri_vk_load_pipe(dev, PIPE_W8_FAST_GEMV_RES_S);
    VkPipeline pipe_gemv = velri_vk_load_pipe(dev, PIPE_W8_FAST_GEMV_RES);
    VkPipeline pipe_gated = velri_vk_load_pipe(dev, PIPE_W8_FAST_GATED);
    VkPipeline pipe_lm =
        (md.model_flags & 1U) ? velri_vk_load_pipe(dev, PIPE_GEMV_W8A8) : VK_NULL_HANDLE;
    if (!pipe_setup || !pipe_embed || !pipe_prmsq || !pipe_qkv || !pipe_sdpa_gqa2 ||
        !pipe_sdpa_s || !pipe_sdpa || !pipe_sred || !pipe_gemv_s || !pipe_gemv || !pipe_gated ||
        ((md.model_flags & 1U) && !pipe_lm)) {
        free(ld_arr);
        return false;
    }

    /* SM-balanced grid sizing: rounds up to exact sm_count multiples to eliminate wave-tail stragglers. */
    const uint32_t q_pairs = md.q_dim / 2U;
    const uint32_t kv_pairs = md.kv_dim / 2U;
    const uint32_t total_qkv_pairs = q_pairs + 2U * kv_pairs;
    const uint32_t qkv_gx = sm_balanced_gx(dev, velri_div_ceil_u32(total_qkv_pairs, 8U), total_qkv_pairs);
    const uint32_t o_gx = sm_balanced_gx(dev, velri_div_ceil_u32(md.dim, 16U), md.dim);
    const uint32_t d_gx = o_gx;
    const uint32_t g_gx = sm_balanced_gx(dev, velri_div_ceil_u32(md.ff, 8U), md.ff);

    const uint32_t lm_gx =
        (md.model_flags & 1U) ? velri_vk_clamp_gx(dev, velri_div_ceil_u32(md.vocab_size, 8U)) : 0U;
    VkPipeline pipe_o =
        (md.q_dim <= 4096U && o_gx * 16U >= md.dim) ? pipe_gemv_s : pipe_gemv;
    VkPipeline pipe_d =
        (md.ff <= 4096U && d_gx * 16U >= md.dim) ? pipe_gemv_s : pipe_gemv;

    uint32_t max_meta_wgs = md.n_heads * 2U;
    if (o_gx > max_meta_wgs) max_meta_wgs = o_gx;
    if (g_gx > max_meta_wgs) max_meta_wgs = g_gx;
    if (d_gx > max_meta_wgs) max_meta_wgs = d_gx;
    if (max_meta_wgs < 1U) max_meta_wgs = 1U;
    size_t meta_slot_bytes = persist_align256((size_t)max_meta_wgs * 8U);
    size_t xi8_bytes = persist_align256((size_t)md.dim);
    size_t x_work_bytes = use_private_x ? persist_align256((size_t)md.dim * sizeof(float)) : 0U;
    size_t fast_buf_bytes = meta_slot_bytes * 2U + xi8_bytes + 256U + x_work_bytes;

    const uint32_t gqa_group = md.n_heads / md.n_kv_heads;
    const bool use_gqa2_4slice =
        (gqa_group >= 2U && (gqa_group & 1U) == 0U && (md.head_dim == 64U || md.head_dim == 128U));
    vk_splitkv_policy fast_pol;
    velri_vk_init_fast_w8_splitkv_policy(dev, md.n_heads, md.n_kv_heads, md.head_dim,
                                         use_gqa2_4slice, &fast_pol);
    const uint32_t part_stride = fast_pol.part_stride;
    size_t max_skv_bytes = 0U;
    uint32_t max_sp_needed = 1U;
    bool any_split_sdpa = false;
    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t sw = ld_arr[L].sliding_window;
        uint32_t eff_max_kv =
            (sw > 0U && sw < ld_arr[L].max_ctx) ? sw : ld_arr[L].max_ctx;
        uint32_t lsp = velri_vk_choose_split_kv(&fast_pol, eff_max_kv);
        if (lsp > max_sp_needed) {
            max_sp_needed = lsp;
        }
    }
    if (max_sp_needed >= 2U &&
        velri_vk_splitkv_layout(max_sp_needed, md.n_heads, md.head_dim, nullptr, &max_skv_bytes)) {
        any_split_sdpa = true;
    }

    size_t arg_need = (size_t)n_layers * 1024U + 512U;
    if (velri_vk_alloc_buf_locked(dev, fast_buf_bytes, 256U, &cg->fast_meta_buf) != VELRI_OK ||
        velri_vk_ensure_arg_buf_locked(dev, &cg->arg_buf, arg_need) != VELRI_OK ||
        (any_split_sdpa &&
         alloc_indirect_sdpa_bufs_locked(dev, cg, max_skv_bytes, n_layers) != VELRI_OK)) {
        free_fast_w8_bufs_locked(dev, cg);
        free(ld_arr);
        return false;
    }

    if (any_split_sdpa) {
        if (alloc_tail_cmd_locked(dev, cg->pool, &cg->cmd_long) != VELRI_OK) {
            goto fail_fast_nobegin;
        }
        vk_sdpa_layer_desc *desc_map = (vk_sdpa_layer_desc *)cg->layer_desc_buf->host_map;
        for (uint32_t L = 0U; L < n_layers; ++L) {
            desc_map[L] = (vk_sdpa_layer_desc){
                .n_heads = fast_pol.n_heads,
                .n_kv_heads = fast_pol.n_kv_heads,
                .d_k = md.head_dim,
                .d_v = fast_pol.d_v,
                .max_ctx = ld_arr[L].max_ctx,
                .sliding_window = ld_arr[L].sliding_window,
                .min_len = fast_pol.min_len,
                .split_limit = fast_pol.split_limit,
                .group_heads = fast_pol.group_heads,
                .target_wgs = fast_pol.target_wgs,
                .keys_per_split = fast_pol.keys_per_split,
                .max_splits_cap = max_sp_needed,
                .can_slice_decode = use_gqa2_4slice ? 2U : 1U,
                .allow_reduce_slice = 0U,
                .causal = ld_arr[L].causal_flags,
                .pad = 0U,
            };
        }
        cg->num_sdpa_layers = n_layers;
        cg->long_kv_min = fast_pol.min_len;
    } else {
        cg->num_sdpa_layers = 0U;
        cg->long_kv_min = 0U;
    }

    vk_arg_writer arg_w = {
        .buf = cg->arg_buf,
        .used = 0U,
        .cap = cg->arg_buf->size,
        .failed = false,
    };
    uint64_t *qkv_ep_bdas = (uint64_t *)malloc((size_t)n_layers * sizeof(uint64_t));
    if (!qkv_ep_bdas) {
        goto fail_fast_nobegin;
    }
    for (uint32_t L = 0U; L < n_layers; ++L) {
        const vk_fast_w8_layer_info *ld = &ld_arr[L];
        vk_fast_qkv_ep_slab *qep = (vk_fast_qkv_ep_slab *)velri_vk_arg_writer_alloc(
            &arg_w, sizeof(*qep), &qkv_ep_bdas[L]);
        if (!qep) {
            free(qkv_ep_bdas);
            goto fail_fast_nobegin;
        }
        *qep = (vk_fast_qkv_ep_slab){
            .q_scale = ld->q_scale, .k_scale = ld->k_scale, .v_scale = ld->v_scale,
            .q_bias = ld->q_bias, .k_bias = ld->k_bias, .v_bias = ld->v_bias,
            .q_out = ld->q_buf, .k_cache = ld->k_cache, .v_cache = ld->v_cache,
            .cos_tbl = ld->cos_tbl, .sin_tbl = ld->sin_tbl, .step = (uint64_t)cg->step_bda,
            .k_head_stride = ld->k_head_stride, .k_row_stride = ld->k_row_stride,
            .v_head_stride = ld->v_head_stride, .v_row_stride = ld->v_row_stride,
            .max_ctx = ld->max_ctx, .pad = 0U,
        };
    }

    uint64_t meta_a = (uint64_t)cg->fast_meta_buf->bda;
    uint64_t meta_b = meta_a + (uint64_t)meta_slot_bytes;
    uint64_t xi8_bda = meta_b + (uint64_t)meta_slot_bytes;
    uint64_t xsc_bda = xi8_bda + (uint64_t)xi8_bytes;
    uint64_t x_work = use_private_x ? (xsc_bda + 256ULL) : md.x;
    uint64_t skv_bda = cg->splitkv_buf ? (uint64_t)cg->splitkv_buf->bda : 0ULL;
    uint64_t ind_base_bda = cg->indirect_buf ? (uint64_t)cg->indirect_buf->bda : 0ULL;

    const bool split_guaranteed =
        (max_sp_needed >= 2U && velri_vk_choose_split_kv(&fast_pol, fast_pol.min_len) >= 2U);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0U,
    };

    /* Pass 0: cg->cmd (pure direct short SDPA, 0 indirect setup, 0 skipped dispatches!).
     * Pass 1 (if any_split_sdpa): cg->cmd_long (Split-KV SDPA for kv_pos+1 >= fast_sdpa_min_len). */
    const uint32_t n_passes = any_split_sdpa ? 2U : 1U;
    for (uint32_t pass = 0U; pass < n_passes; ++pass) {
        const bool is_long = (pass == 1U);
        VkCommandBuffer cmd = is_long ? cg->cmd_long : cg->cmd;
        if (dev->vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
            free(qkv_ep_bdas);
            goto fail_fast_nobegin;
        }
        velri_vk_record_compute_barrier(dev, cmd);

        /* 1. Prologue: optional Indirect SDPA setup (long cmd only) + Embed/Meta0. */
        vk_dispatch_stage st;
        if (is_long) record_indirect_setup_stage(dev, cmd, pipe_setup, cg, n_layers);

        vk_fast_embed_args ea = {
            .token_ids = md.token_ids,
            .embed_w = (md.embed_dtype == 0U && use_private_x) ? md.x : md.embed_w,
            .next_norm_w = ld_arr[0].in_norm_w,
            .x_out = x_work,
            .meta_out = meta_a,
            .dim4 = md.dim / 4U,
            .vocab_size = md.vocab_size,
            .embed_stride = md.embed_stride,
            .embed_dtype = md.embed_dtype,
            .norm_flags = ((ld_arr[0].layer_flags & 1U) ? 1U : 0U) |
                          ((ld_arr[0].layer_flags & 4U) ? 2U : 0U),
            .embed_scale = md.embed_scale,
        };
        set_dispatch_stage(&st, pipe_embed, &ea, sizeof(ea), 1U, 1U, 1U);
        velri_vk_record_stage(dev, cmd, &st);

        if (is_long) record_indirect_compute_barrier(dev, cmd);
        else velri_vk_record_compute_barrier(dev, cmd);

        uint32_t cur_meta_cnt = 1U;

        /* 2. Record all L layers: SM-balanced GEMVs + GQA-2 4-Slice (short) / Split-KV (long)! */
        for (uint32_t L = 0U; L < n_layers; ++L) {
            const vk_fast_w8_layer_info *ld = &ld_arr[L];
            const VkDeviceSize ind_off =
                (VkDeviceSize)L * (VkDeviceSize)VK_SDPA_INDIRECT_ENTRY_BYTES;
            const uint64_t ind_entry_bda = ind_base_bda + (uint64_t)ind_off;
            const uint32_t eff_max_kv =
                (ld->sliding_window > 0U && ld->sliding_window < ld->max_ctx) ? ld->sliding_window
                                                                              : ld->max_ctx;
            const bool layer_split =
                is_long && velri_vk_choose_split_kv(&fast_pol, eff_max_kv) >= 2U;

            /* 2a. Direct-PC 256-thread 2 KiB SMEM Pre-Meta QKV + RoPE + Direct KV-Cache Write. */
            vk_fast_qkv_direct_args qa = {
                .x = x_work,
                .norm_w = ld->in_norm_w,
                .meta_in = meta_a,
                .qw = ld->qw,
                .kw = ld->kw,
                .vw = ld->vw,
                .ep = qkv_ep_bdas[L],
                .q_pairs = q_pairs,
                .kv_pairs = kv_pairs,
                .k16 = md.dim / 16U,
                .half_dim = md.half_rot_dim,
                .meta_count = cur_meta_cnt,
                .flags = ((ld->layer_flags & 1U) ? 1U : 0U) | ((ld->layer_flags & 4U) ? 2U : 0U) |
                         ((ld->causal_flags & 2U) ? 4U : 0U),
                .eps = ld->in_eps,
                .grid_x = qkv_gx,
            };
            set_dispatch_stage(&st, pipe_qkv, &qa, sizeof(qa), qkv_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            velri_vk_record_compute_barrier(dev, cmd);

            /* 2b. Direct-PC 2-Key Unrolled GQA-2 4-Slice (short) OR GQA-2 Split-KV (long). */
            vk_fast_sdpa_args s0 = {
                .q = ld->q_buf,
                .k_cache = ld->k_cache,
                .v_cache = ld->v_cache,
                .out_buf = ld->attn_out,
                .meta_out = meta_b,
                .step = (uint64_t)cg->step_bda,
                .indirect_entry = layer_split ? ind_entry_bda : 0ULL,
                .n_heads = md.n_heads,
                .gqa_group = gqa_group,
                .head_dim = md.head_dim,
                .k_head_stride = ld->k_head_stride,
                .k_row_stride = ld->k_row_stride,
                .v_head_stride = ld->v_head_stride,
                .v_row_stride = ld->v_row_stride,
                .max_ctx = ld->max_ctx,
                .sliding_window = ld->sliding_window,
                .causal_flags = ld->causal_flags,
                .part_stride = part_stride,
                .scale = ld->attn_scale,
            };
            const uint32_t sdpa_meta_cnt = md.n_heads * 2U;
            if (!layer_split) {
                if (use_gqa2_4slice) {
                    set_dispatch_stage(&st, pipe_sdpa_gqa2, &s0, sizeof(s0), md.n_heads / 2U, 4U,
                                       1U);
                } else {
                    set_dispatch_stage(&st, pipe_sdpa_s, &s0, sizeof(s0), md.n_heads, 2U, 1U);
                }
                velri_vk_record_stage(dev, cmd, &st);
                velri_vk_record_compute_barrier(dev, cmd);
            } else {
                vk_fast_sdpa_args s1 = s0;
                s1.out_buf = skv_bda;

                if (!split_guaranteed) {
                    set_indirect_dispatch_stage(
                        &st, use_gqa2_4slice ? pipe_sdpa_gqa2 : pipe_sdpa_s, &s0, sizeof(s0),
                        cg->indirect_buf->buffer,
                        ind_off + (VkDeviceSize)VK_SDPA_INDIRECT_SINGLE_BYTES);
                    velri_vk_record_stage(dev, cmd, &st);
                }

                set_indirect_dispatch_stage(&st, pipe_sdpa, &s1, sizeof(s1),
                                            cg->indirect_buf->buffer,
                                            ind_off + (VkDeviceSize)VK_SDPA_INDIRECT_SPLIT_BYTES);
                velri_vk_record_stage(dev, cmd, &st);
                velri_vk_record_compute_barrier(dev, cmd);

                vk_fast_sdpa_reduce_args ra = {
                    .partials = skv_bda,
                    .attn_out = ld->attn_out,
                    .meta_out = meta_b,
                    .indirect_entry = ind_entry_bda,
                    .n_heads = md.n_heads,
                    .head_dim = md.head_dim,
                    .part_stride = part_stride,
                    .pad = 0U,
                };
                set_indirect_dispatch_stage(&st, pipe_sred, &ra, sizeof(ra),
                                            cg->indirect_buf->buffer,
                                            ind_off + (VkDeviceSize)VK_SDPA_INDIRECT_REDUCE_BYTES);
                velri_vk_record_stage(dev, cmd, &st);
                velri_vk_record_compute_barrier(dev, cmd);
            }

            /* 2c. Direct-PC 256-thread SM-Balanced Pre-Meta O-Proj + Residual + Post-Norm Meta. */
            const uint32_t post_nf =
                ((ld->layer_flags & 2U) ? 1U : 0U) | ((ld->layer_flags & 8U) ? 2U : 0U) | 4U;
            record_fast_gemv_res(dev, cmd, pipe_o, ld->attn_out, meta_b, ld->ow, ld->o_scale,
                                 ld->o_bias, x_work, ld->post_norm_w, meta_a, md.dim, md.q_dim,
                                 sdpa_meta_cnt, post_nf, o_gx);
            velri_vk_record_compute_barrier(dev, cmd);

            /* 2d. Direct-PC 256-thread SM-Balanced Pre-Meta Gate/Up + SiLU/GeGLU + Amax Meta. */
            vk_fast_gated_direct_args ga = {
                .x = x_work, .norm_w = ld->post_norm_w, .meta_in = meta_a,
                .gate_w = ld->gate_w, .up_w = ld->up_w,
                .gate_scale = ld->gate_scale, .up_scale = ld->up_scale,
                .gate_bias = ld->gate_bias, .up_bias = ld->up_bias,
                .y_out = ld->mlp_buf, .meta_out = meta_b,
                .m = md.ff, .k16 = md.dim / 16U, .meta_count = o_gx,
                .flags = ((ld->layer_flags & 2U) ? 1U : 0U) | ((ld->layer_flags & 8U) ? 2U : 0U) |
                         ((ld->layer_flags & 16U) ? 4U : 0U),
                .eps = ld->post_eps, .clamp_limit = ld->clamp_limit, .grid_x = g_gx,
            };
            set_dispatch_stage(&st, pipe_gated, &ga, sizeof(ga), g_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            velri_vk_record_compute_barrier(dev, cmd);

            /* 2e. Direct-PC 512-thread SM-Balanced Pre-Meta Down-Proj + Residual + Next-Norm Meta. */
            uint64_t next_nw = 0ULL;
            uint32_t next_nf = 0U;
            if (L + 1U < n_layers) {
                next_nw = ld_arr[L + 1U].in_norm_w;
                next_nf = ((ld_arr[L + 1U].layer_flags & 1U) ? 1U : 0U) |
                          ((ld_arr[L + 1U].layer_flags & 4U) ? 2U : 0U) | 4U;
            } else if ((md.model_flags & 1U) != 0U) {
                next_nw = md.final_norm_w;
                next_nf =
                    ((md.model_flags & 4U) ? 1U : 0U) | ((md.model_flags & 2U) ? 2U : 0U) | 4U;
            }
            record_fast_gemv_res(dev, cmd, pipe_d, ld->mlp_buf, meta_b, ld->down_w, ld->down_scale,
                                 ld->down_bias, x_work, next_nw, meta_a, md.dim, md.ff, g_gx,
                                 next_nf, d_gx);
            cur_meta_cnt = d_gx;
            if (L + 1U < n_layers || (md.model_flags & 1U) != 0U) {
                velri_vk_record_compute_barrier(dev, cmd);
            }
        }

        /* 3. Fast Final Pre-Meta RMS-Quant + Pure Zero-SMEM vk_gemv_w8a8 LM-Head (801+ GB/s!). */
        if ((md.model_flags & 1U) != 0U) {
            vk_fast_premeta_rms_quant_args fqa = {
                .x = x_work, .norm_w = md.final_norm_w, .meta_in = meta_a,
                .x_i8_out = xi8_bda, .x_scale_out = xsc_bda,
                .dim4 = md.dim / 4U, .meta_count = cur_meta_cnt,
                .flags = ((md.model_flags & 4U) ? 1U : 0U) | ((md.model_flags & 2U) ? 2U : 0U),
                .eps = md.final_eps,
            };
            set_dispatch_stage(&st, pipe_prmsq, &fqa, sizeof(fqa), 1U, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            velri_vk_record_compute_barrier(dev, cmd);

            vk_linear_args lm_a = {
                .x = xi8_bda, .w = md.lm_head_w, .bias = md.lm_head_bias,
                .x_scale = xsc_bda, .w_scale = md.lm_head_scale, .y = md.logits,
                .rows = 1U, .m = md.vocab_size, .k = md.dim, .x_stride = md.dim,
                .w_stride = md.lm_head_stride16 * 16U, .y_stride = md.vocab_size,
                .flags = 6U | ((md.lm_head_bias != 0ULL) ? 1U : 0U),
                .split_k = 1U, .residual = 0ULL, .grid_x = lm_gx, .pad = 0U,
            };
            set_dispatch_stage(&st, pipe_lm, &lm_a, sizeof(lm_a), lm_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
        }

        velri_vk_record_shared_host_barrier(dev, cmd, items, count);

        if (dev->vkEndCommandBuffer(cmd) != VK_SUCCESS) {
            free(qkv_ep_bdas);
            goto fail_fast_nobegin;
        }
    }

    free(qkv_ep_bdas);
    free(ld_arr);
    return true;

fail_fast_nobegin:
    (void)dev->vkResetCommandBuffer(cg->cmd, 0U);
    if (cg->cmd_long != VK_NULL_HANDLE) {
        (void)dev->vkResetCommandBuffer(cg->cmd_long, 0U);
        cg->cmd_long = VK_NULL_HANDLE;
    }
    free_fast_w8_bufs_locked(dev, cg);
    cg->num_sdpa_layers = 0U;
    cg->long_kv_min = 0U;
    free(ld_arr);
    return false;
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

static void precompile_capture_pipes_unlocked(velri_backend_device *dev,
                                              const velri_submit_item *items, uint32_t count,
                                              uint32_t argmax_count) {
    int ids[64];
    size_t n = 0U;
    bool has_sdpa = false;
    bool has_f16_kv = false;
    bool has_f32_kv = false;
    bool has_w8 = false;
    if (argmax_count > 0U) {
        ids[n++] = PIPE_ARGMAX_F32;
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
                    const int rp[5] = {plan.pipe_id, plan.stage2_decode_pipe_id,
                                       plan.stage2_prefill_pipe_id, plan.stage2_splitkv_pipe_id,
                                       plan.stage3_splitkv_reduce_pipe_id};
                    for (size_t k = 0U; k < 5U && n < 64U; ++k) {
                        if (rp[k] >= 0) ids[n++] = rp[k];
                    }
                }
            }
        } else if (items[i].op) {
            if (items[i].op->kind == VELRI_OP_LINEAR &&
                velri_linear_classify(&items[i].op->raw.attr.linear.desc) == VELRI_LIN_W8A8_F32) {
                has_w8 = true;
            }
            if (!items[i].prepared) {
                struct velri_prepared_op plan;
                if (velri_op_validate(items[i].op) == VELRI_OK &&
                    velri_vk_resolve_op_pipes(dev, items[i].op, &plan) == VELRI_OK &&
                    !plan.is_custom) {
                    const int op_p[3] = {plan.pipe_id, plan.alt_pipe_id, plan.reduce_pipe_id};
                    for (size_t k = 0U; k < 3U && n < 64U; ++k) {
                        if (op_p[k] >= 0) ids[n++] = op_p[k];
                    }
                }
            }
        }
    }
    if (has_sdpa && n + 2U <= 64U) {
        ids[n++] = PIPE_SDPA_INDIRECT_SETUP;
        if (has_f16_kv) ids[n++] = PIPE_ATTENTION_GROUPED_F16KV;
    }
    if (has_w8 && has_sdpa) {
        const int common_w8[] = {
            PIPE_W8_FAST_EMBED, PIPE_W8_FAST_PREMETA_RMS_QUANT, PIPE_W8_FAST_SDPA_REDUCE_F32,
            PIPE_W8_FAST_GEMV_RES_S, PIPE_W8_FAST_GEMV_RES, PIPE_W8_FAST_GATED, PIPE_GEMV_W8A8,
        };
        for (size_t k = 0U; k < sizeof(common_w8) / sizeof(common_w8[0]) && n < 64U; ++k) {
            ids[n++] = common_w8[k];
        }
        if (has_f16_kv && n + 4U <= 64U) {
            ids[n++] = PIPE_W8_FAST_QKV_F16KV;
            ids[n++] = PIPE_W8_FAST_SDPA_GQA2_F16KV;
            ids[n++] = PIPE_W8_FAST_SDPA_SHORT_F16KV;
            ids[n++] = PIPE_W8_FAST_SDPA_F16KV;
        }
        if (has_f32_kv && n + 4U <= 64U) {
            ids[n++] = PIPE_W8_FAST_QKV_F32;
            ids[n++] = PIPE_W8_FAST_SDPA_GQA2_F32;
            ids[n++] = PIPE_W8_FAST_SDPA_SHORT_F32;
            ids[n++] = PIPE_W8_FAST_SDPA_F32;
        }
    }
    if (n > 0U) {
        velri_vk_precompile_pipes(dev, ids, n);
    }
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

    /* Fast path: zero-SMEM pre-meta W8A8 decode graph (on-the-fly L1 quant + indirect Split-KV). */
    bool used_fast_w8 = try_capture_fast_w8a8_decode(dev, items, count, cg);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = 0U,
    };
    if (!used_fast_w8) {
    /* Allocate private per-graph indirect SDPA resources if any SDPA layer uses Split-KV. */
    VkPipeline setup_pipe = VK_NULL_HANDLE;
    if (num_sdpa > 0U && max_skv_bytes > 0U) {
        setup_pipe = velri_vk_load_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
        if (!setup_pipe) {
            st = VELRI_ERR_UNSUPPORTED;
            goto fail;
        }
        st = alloc_indirect_sdpa_bufs_locked(dev, cg, max_skv_bytes, num_sdpa);
        if (st != VELRI_OK) goto fail;
        vk_sdpa_layer_desc *desc_map = (vk_sdpa_layer_desc *)cg->layer_desc_buf->host_map;
        for (uint32_t r = 0U; r < num_sdpa; ++r) {
            desc_map[r] = sdpa_layers[r].desc;
        }
        cg->num_sdpa_layers = num_sdpa;
    }

    /* Encode batch via the canonical fusion/encoding pipeline, then record into `cg->cmd`. */
    vk_arg_writer arg_w = {
        .buf = cg->arg_buf,
        .used = 0U,
        .cap = cg->arg_buf ? cg->arg_buf->size : 0U,
        .failed = false,
    };
    vk_encoded_dispatch *enc_arr = (vk_encoded_dispatch *)malloc((size_t)count * sizeof(*enc_arr));
    if (!enc_arr) {
        st = VELRI_ERR_NOMEM;
        goto fail;
    }
    vk_capture_indirect_ctx ind_ctx = {
        .dev = dev,
        .cg = cg,
        .layers = sdpa_layers,
        .num_layers = cg->num_sdpa_layers,
        .next_layer = 0U,
    };
    uint32_t num_enc = 0U;
    st = velri_vk_encode_batch_ex(dev, items, count, (uint64_t)cg->step_bda, false, true, 0ULL, 0U,
                                  &arg_w,
                                  (cg->num_sdpa_layers > 0U) ? encode_indirect_sdpa_override : nullptr,
                                  &ind_ctx, enc_arr, &num_enc, nullptr);
    if (st != VELRI_OK) {
        free(enc_arr);
        goto fail;
    }

    if (dev->vkBeginCommandBuffer(cg->cmd, &bi) != VK_SUCCESS) {
        free(enc_arr);
        st = VELRI_ERR_EXEC;
        goto fail;
    }
    if (cg->num_sdpa_layers > 0U) {
        velri_vk_record_compute_barrier(dev, cg->cmd);
        record_indirect_setup_stage(dev, cg->cmd, setup_pipe, cg, cg->num_sdpa_layers);
        record_indirect_compute_barrier(dev, cg->cmd);
    }
    velri_vk_record_encoded_dispatches_ex(dev, cg->cmd, items, count, enc_arr, num_enc, 0ULL, 0U,
                                          cg->num_sdpa_layers > 0U);
    free(enc_arr);

    if (dev->vkEndCommandBuffer(cg->cmd) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }
    } /* end if (!used_fast_w8) */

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

    if (cg->readback && out_readback) {
        *out_readback = cg->readback->host_map;
    }
    *out_graph = cg;
    free(sdpa_layers);
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;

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

    *out_completion = &graph->comp;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;
}
