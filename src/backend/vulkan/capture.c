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

static bool persist_match_w8_linear(const velri_submit_item *it, uint32_t exp_m, uint32_t exp_k,
                                    uint64_t exp_x, uint64_t exp_xs, uint64_t *out_w,
                                    uint64_t *out_ws, uint64_t *out_bias, uint64_t *out_y,
                                    uint32_t *out_m, uint32_t *out_k, uint32_t *out_w_stride) {
    if (!it->op || it->op->kind != VELRI_OP_LINEAR || it->num_inputs < 5U || it->num_outputs < 1U) {
        return false;
    }
    const velri_resolved_op *op = it->op;
    if (velri_linear_classify(&op->raw.attr.linear.desc) != VELRI_LIN_W8A8_F32) {
        return false;
    }
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    if ((k & 15U) != 0U || (ws & 15U) != 0U || (exp_m && m != exp_m) || (exp_k && k != exp_k)) {
        return false;
    }
    uint64_t xb = 0ULL, wb = 0ULL, xsb = 0ULL, wsb = 0ULL, yb = 0ULL, bb = 0ULL;
    if (!velri_vk_binding_bda(&it->inputs[0], &xb) || !velri_vk_binding_bda(&it->inputs[1], &wb) ||
        !velri_vk_binding_bda(&it->inputs[3], &xsb) || !velri_vk_binding_bda(&it->inputs[4], &wsb) ||
        !velri_vk_binding_bda(&it->outputs[0], &yb)) {
        return false;
    }
    if ((wb & 15ULL) != 0ULL || (exp_x && xb != exp_x) || (exp_xs && xsb != exp_xs)) {
        return false;
    }
    if (op->num_inputs > 2U && op->input_present[2]) {
        if (!velri_vk_binding_bda(&it->inputs[2], &bb)) return false;
    }
    *out_w = wb;
    *out_ws = wsb;
    *out_bias = bb;
    *out_y = yb;
    if (out_m) *out_m = m;
    if (out_k) *out_k = k;
    if (out_w_stride) *out_w_stride = ws;
    return true;
}

static bool persist_match_rmsnorm(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_dim,
                                  uint64_t *out_x, uint64_t *out_w, uint64_t *out_y,
                                  uint32_t *out_dim, float *out_eps, bool *out_has_w,
                                  bool *out_uoff) {
    if (!it->op || it->op->kind != VELRI_OP_RMSNORM || it->num_inputs < 1U || it->num_outputs < 1U) {
        return false;
    }
    const velri_resolved_op *op = it->op;
    if (op->inputs[0].rank != 2U || op->inputs[0].dtype != VELRI_DTYPE_F32 ||
        op->outputs[0].dtype != VELRI_DTYPE_F32) {
        return false;
    }
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    uint32_t dim = (uint32_t)op->inputs[0].dims[1];
    if ((dim & 15U) != 0U || (exp_dim && dim != exp_dim)) return false;
    uint64_t xb = 0ULL, wb = 0ULL, yb = 0ULL;
    if (!velri_vk_binding_bda(&it->inputs[0], &xb) || !velri_vk_binding_bda(&it->outputs[0], &yb)) {
        return false;
    }
    if ((xb & 15ULL) != 0ULL || (exp_x && xb != exp_x)) return false;
    bool has_w = (op->num_inputs > 1U && op->input_present[1]);
    if (has_w) {
        if (op->inputs[1].dtype != VELRI_DTYPE_F32 || !velri_vk_binding_bda(&it->inputs[1], &wb) ||
            (wb & 15ULL) != 0ULL) {
            return false;
        }
    }
    *out_x = xb;
    *out_w = wb;
    *out_y = yb;
    *out_dim = dim;
    *out_eps = op->raw.attr.rmsnorm.eps;
    *out_has_w = has_w;
    *out_uoff = op->raw.attr.rmsnorm.unit_offset;
    return true;
}

static bool persist_match_quant(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_k,
                                uint64_t *out_xi8, uint64_t *out_xs) {
    if (!it->op || it->op->kind != VELRI_OP_QUANTIZE_ROW || it->num_inputs < 1U ||
        it->num_outputs < 2U) {
        return false;
    }
    const velri_resolved_op *op = it->op;
    uint32_t rows = 0U;
    if (velri_op_active_rows(op, it->params, &rows) != VELRI_OK || rows != 1U) return false;
    if ((uint32_t)op->inputs[0].dims[1] != exp_k) return false;
    uint64_t xb = 0ULL, qib = 0ULL, qsb = 0ULL;
    if (!velri_vk_binding_bda(&it->inputs[0], &xb) || !velri_vk_binding_bda(&it->outputs[0], &qib) ||
        !velri_vk_binding_bda(&it->outputs[1], &qsb)) {
        return false;
    }
    if (xb != exp_x) return false;
    *out_xi8 = qib;
    *out_xs = qsb;
    return true;
}

static bool persist_match_rope(const velri_submit_item *it, uint64_t exp_x, uint32_t exp_heads,
                               uint32_t exp_hd, uint64_t *io_cos, uint64_t *io_sin,
                               uint64_t *out_y) {
    if (!it->op || it->op->kind != VELRI_OP_ROPE || it->num_inputs < 3U || it->num_outputs < 1U) {
        return false;
    }
    const velri_resolved_op *op = it->op;
    uint32_t nh = (uint32_t)op->inputs[0].dims[1];
    uint32_t hd = (uint32_t)op->inputs[0].dims[2];
    if (op->inputs[0].dtype != VELRI_DTYPE_F32 || op->outputs[0].dtype != VELRI_DTYPE_F32 ||
        op->raw.attr.rope.mode != VELRI_ROPE_HALF ||
        op->raw.attr.rope.rotary_dim != hd || nh != exp_heads ||
        (exp_hd && hd != exp_hd) ||
        op->inputs[0].strides[1] != hd || op->outputs[0].strides[1] != hd) {
        return false;
    }
    uint32_t rows = 0U, pos_off = 0U;
    if (velri_op_resolve_rope_step(op, it->params, &rows, &pos_off) != VELRI_OK || rows != 1U) {
        return false;
    }
    uint64_t xb = 0ULL, cb = 0ULL, sb = 0ULL, yb = 0ULL;
    if (!velri_vk_binding_bda(&it->inputs[0], &xb) || !velri_vk_binding_bda(&it->inputs[1], &cb) ||
        !velri_vk_binding_bda(&it->inputs[2], &sb) || !velri_vk_binding_bda(&it->outputs[0], &yb)) {
        return false;
    }
    if (xb != exp_x) return false;
    if (*io_cos && (*io_cos != cb || *io_sin != sb)) return false;
    *io_cos = cb;
    *io_sin = sb;
    *out_y = yb;
    return true;
}

static bool persist_match_add_inplace(const velri_submit_item *it, uint64_t exp_y, uint64_t exp_b,
                                      uint32_t exp_n) {
    if (!it->op || it->op->kind != VELRI_OP_VEC_AXPBY || it->num_inputs < 2U ||
        it->num_outputs < 1U) {
        return false;
    }
    const velri_resolved_op *op = it->op;
    if (op->raw.attr.axpby.alpha != 1.0f || op->raw.attr.axpby.beta != 1.0f) return false;
    uint32_t n = 0U;
    if (velri_op_effective_elemwise_count(op, &op->inputs[0], it->params, &n) != VELRI_OK ||
        n != exp_n) {
        return false;
    }
    uint64_t ab = 0ULL, bb = 0ULL, yb = 0ULL;
    if (!velri_vk_binding_bda(&it->inputs[0], &ab) || !velri_vk_binding_bda(&it->inputs[1], &bb) ||
        !velri_vk_binding_bda(&it->outputs[0], &yb)) {
        return false;
    }
    return yb == exp_y && ((ab == exp_y && bb == exp_b) || (bb == exp_y && ab == exp_b));
}

static inline size_t persist_align256(size_t v) {
    return (v + 255U) & ~(size_t)255U;
}

static inline bool persist_bda_overlap(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    if (a == 0ULL || b == 0ULL || a_bytes == 0ULL || b_bytes == 0ULL) {
        return false;
    }
    uint64_t a_end = (a <= UINT64_MAX - a_bytes) ? (a + a_bytes) : UINT64_MAX;
    uint64_t b_end = (b <= UINT64_MAX - b_bytes) ? (b + b_bytes) : UINT64_MAX;
    return a < b_end && b < a_end;
}

typedef struct {
    uint64_t in_norm_w, post_norm_w;
    uint64_t qw, kw, vw, ow;
    uint64_t q_scale, k_scale, v_scale, o_scale;
    uint64_t q_bias, k_bias, v_bias, o_bias;
    uint64_t gate_w, up_w, down_w;
    uint64_t gate_scale, up_scale, down_scale;
    uint64_t gate_bias, up_bias, down_bias;
    uint64_t q_buf, attn_out, mlp_buf;
    uint64_t k_cache, v_cache;
    uint64_t cos_tbl, sin_tbl;
    uint32_t k_head_stride, k_row_stride;
    uint32_t v_head_stride, v_row_stride;
    uint32_t sliding_window, causal_flags, layer_flags, max_ctx;
    float clamp_limit, in_eps, post_eps, attn_scale;
} fast_w8_layer_info;

typedef struct {
    uint64_t token_ids, embed_w, x;
    uint64_t final_norm_w, lm_head_w, lm_head_scale, lm_head_bias, logits;
    uint32_t dim, q_dim, kv_dim, ff, vocab_size;
    uint32_t n_heads, n_kv_heads, head_dim, half_rot_dim;
    uint32_t embed_dtype, embed_stride, model_flags, lm_head_stride16;
    float final_eps, embed_scale;
} fast_w8_model_info;

static velri_status alloc_tail_cmd_locked(velri_backend_device *dev, VkCommandPool pool,
                                          VkCommandBuffer *out_cmd);

/* Recognize a contiguous stack of W8A8 Pre-Norm Llama/Qwen/Mistral/Gemma decode layers
 * (+ optional Embedding prefix and Final Norm + LM-Head suffix) and record a zero-SMEM
 * 128-thread pre-meta W8A8 decode command buffer with direct/indirect SDPA and KV writes. */
static bool try_capture_fast_w8a8_decode(velri_backend_device *dev, const velri_submit_item *items,
                                         uint32_t count, velri_captured_graph *cg) {
    if (dev->subgroup_size != 32U || dev->max_wg_invocations < 512U ||
        dev->max_wg_size_x < 512U || count < 20U) {
        return false;
    }

    uint32_t idx = 0U;
    fast_w8_model_info md;
    memset(&md, 0, sizeof(md));

    /* 1. Optional Embedding prefix (VELRI_OP_GATHER). */
    if (items[0].op && items[0].op->kind == VELRI_OP_GATHER && items[0].num_inputs >= 2U &&
        items[0].num_outputs >= 1U && velri_op_gather_has_indices(items[0].op)) {
        const velri_resolved_op *op = items[0].op;
        uint32_t rows = 0U;
        if (velri_op_active_rows(op, items[0].params, &rows) == VELRI_OK && rows == 1U &&
            op->outputs[0].dtype == VELRI_DTYPE_F32 && op->inputs[1].dtype == VELRI_DTYPE_I32 &&
            (op->inputs[0].dtype == VELRI_DTYPE_F32 || op->inputs[0].dtype == VELRI_DTYPE_F16 ||
             op->inputs[0].dtype == VELRI_DTYPE_BF16)) {
            uint64_t ew = 0ULL, tids = 0ULL, xo = 0ULL;
            uint32_t d = (uint32_t)op->inputs[0].dims[1];
            uint32_t es = (uint32_t)op->inputs[0].strides[0];
            if (velri_vk_binding_bda(&items[0].inputs[0], &ew) &&
                velri_vk_binding_bda(&items[0].inputs[1], &tids) &&
                velri_vk_binding_bda(&items[0].outputs[0], &xo) && (xo & 15ULL) == 0ULL &&
                (ew & 15ULL) == 0ULL && (d & 15U) == 0U && (es & 3U) == 0U) {
                md.embed_w = ew;
                md.token_ids = tids;
                md.x = xo;
                md.dim = d;
                md.vocab_size = (uint32_t)op->inputs[0].dims[0];
                md.embed_stride = es;
                md.embed_dtype = (op->inputs[0].dtype == VELRI_DTYPE_F32)
                                     ? 1U
                                     : ((op->inputs[0].dtype == VELRI_DTYPE_F16) ? 2U : 3U);
                md.embed_scale = 1.0f;
                idx = 1U;
                /* Optional Gemma-style in-place embedding scale (VEC_AXPBY alpha=s, beta=0). */
                if (idx < count && items[idx].op && items[idx].op->kind == VELRI_OP_VEC_AXPBY &&
                    items[idx].op->raw.attr.axpby.beta == 0.0f &&
                    items[idx].op->raw.attr.axpby.alpha != 0.0f) {
                    uint32_t sn = 0U;
                    uint64_t sx = 0ULL, sy = 0ULL;
                    if (velri_op_effective_elemwise_count(items[idx].op, &items[idx].op->inputs[0],
                                                          items[idx].params, &sn) == VELRI_OK &&
                        sn == md.dim && velri_vk_binding_bda(&items[idx].inputs[0], &sx) &&
                        velri_vk_binding_bda(&items[idx].outputs[0], &sy) && sx == md.x &&
                        sy == md.x) {
                        md.embed_scale = items[idx].op->raw.attr.axpby.alpha;
                        idx++;
                    }
                }
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    /* 2. Match L >= 1 contiguous 20-item W8A8 Pre-Norm layers. */
    uint32_t max_layers = (count - idx) / 20U;
    if (max_layers == 0U) {
        return false;
    }
    fast_w8_layer_info *ld_arr = (fast_w8_layer_info *)calloc(max_layers, sizeof(*ld_arr));
    if (!ld_arr) {
        return false;
    }
    uint32_t n_layers = 0U;
    bool kv_is_f16 = false;
    bool kv_dtype_set = false;
    bool elided_slice = false;
    bool ok = true;

    uint64_t x_cur = md.x;
    while (idx + 20U <= count) {
        if (!items[idx].op || items[idx].op->kind != VELRI_OP_RMSNORM) {
            break;
        }
        if (idx + 3U == count && items[idx + 1U].op &&
            items[idx + 1U].op->kind == VELRI_OP_QUANTIZE_ROW && items[idx + 2U].op &&
            items[idx + 2U].op->kind == VELRI_OP_LINEAR) {
            break;
        }

        fast_w8_layer_info ld;
        memset(&ld, 0, sizeof(ld));
        uint64_t nx0 = 0ULL, ny0 = 0ULL, xi8_0 = 0ULL, xs_0 = 0ULL;
        uint32_t dim = 0U;
        bool in_hw = false, in_uo = false;
        if (!persist_match_rmsnorm(&items[idx + 0U], x_cur, md.dim, &nx0, &ld.in_norm_w, &ny0, &dim,
                                   &ld.in_eps, &in_hw, &in_uo) ||
            !persist_match_quant(&items[idx + 1U], ny0, dim, &xi8_0, &xs_0)) {
            ok = false;
            break;
        }
        if (md.x == 0ULL) {
            md.x = nx0;
            x_cur = nx0;
            md.dim = dim;
        }
        if (in_hw) ld.layer_flags |= 4U;
        if (in_uo) ld.layer_flags |= 1U;

        uint64_t qy = 0ULL, ky = 0ULL, vy = 0ULL;
        uint32_t qm = 0U, km = 0U, vm = 0U, qws = 0U, kws = 0U, vws = 0U;
        if (!persist_match_w8_linear(&items[idx + 2U], md.q_dim, dim, xi8_0, xs_0, &ld.qw,
                                     &ld.q_scale, &ld.q_bias, &qy, &qm, nullptr, &qws) ||
            !persist_match_w8_linear(&items[idx + 3U], md.kv_dim, dim, xi8_0, xs_0, &ld.kw,
                                     &ld.k_scale, &ld.k_bias, &ky, &km, nullptr, &kws) ||
            !persist_match_w8_linear(&items[idx + 4U], md.kv_dim, dim, xi8_0, xs_0, &ld.vw,
                                     &ld.v_scale, &ld.v_bias, &vy, &vm, nullptr, &vws) ||
            km != vm || qws != dim || kws != dim || vws != dim) {
            ok = false;
            break;
        }

        if (!items[idx + 7U].region || items[idx + 7U].region->kind != VELRI_REGION_SDPA) {
            ok = false;
            break;
        }
        const velri_resolved_region *reg = items[idx + 7U].region;
        velri_sdpa_step_args aa;
        if (velri_region_resolve_sdpa_step(reg, items[idx + 7U].params, &aa) != VELRI_OK ||
            aa.active_t != 1U || aa.d_k != aa.d_v ||
            (aa.d_k != 32U && aa.d_k != 64U && aa.d_k != 128U && aa.d_k != 256U)) {
            ok = false;
            break;
        }
        uint32_t nh = reg->raw.attr.sdpa.n_heads;
        uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
        if (nh == 0U || nkvh == 0U || (nh % nkvh) != 0U || nh * aa.d_k != qm ||
            nkvh * aa.d_k != km || (qm & 15U) != 0U) {
            ok = false;
            break;
        }
        bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
        if ((reg->outputs[1].dtype != VELRI_DTYPE_F32 && !f16) ||
            reg->outputs[2].dtype != reg->outputs[1].dtype) {
            ok = false;
            break;
        }
        if (kv_dtype_set && kv_is_f16 != f16) {
            ok = false;
            break;
        }
        kv_is_f16 = f16;
        kv_dtype_set = true;

        uint64_t qr_y = 0ULL, kr_y = 0ULL;
        if (!persist_match_rope(&items[idx + 5U], qy, nh, aa.d_k, &ld.cos_tbl, &ld.sin_tbl, &qr_y) ||
            !persist_match_rope(&items[idx + 6U], ky, nkvh, aa.d_k, &ld.cos_tbl, &ld.sin_tbl,
                                &kr_y)) {
            ok = false;
            break;
        }
        uint64_t sq = 0ULL, sk = 0ULL, sv = 0ULL, sy = 0ULL, kc = 0ULL, vc = 0ULL;
        if (!velri_vk_binding_bda(&items[idx + 7U].inputs[0], &sq) ||
            !velri_vk_binding_bda(&items[idx + 7U].inputs[1], &sk) ||
            !velri_vk_binding_bda(&items[idx + 7U].inputs[2], &sv) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[0], &sy) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[1], &kc) ||
            !velri_vk_binding_bda(&items[idx + 7U].outputs[2], &vc)) {
            ok = false;
            break;
        }
        if (sq != qr_y || sk != kr_y || sv != vy || kc == vc || ((kc | vc | qr_y | sy) & 15ULL) != 0ULL ||
            persist_bda_overlap(qr_y, (uint64_t)qm * sizeof(float), sy,
                                (uint64_t)qm * sizeof(float))) {
            ok = false;
            break;
        }
        ld.q_buf = qr_y;
        ld.attn_out = sy;
        ld.k_cache = kc;
        ld.v_cache = vc;
        ld.k_head_stride = (uint32_t)reg->outputs[1].strides[1];
        ld.k_row_stride = (uint32_t)reg->outputs[1].strides[0];
        ld.v_head_stride = (uint32_t)reg->outputs[2].strides[1];
        ld.v_row_stride = (uint32_t)reg->outputs[2].strides[0];
        if (((ld.k_row_stride | ld.v_row_stride) & 3U) != 0U) {
            ok = false;
            break;
        }
        ld.sliding_window = reg->raw.attr.sdpa.sliding_window;
        ld.causal_flags = (reg->raw.attr.sdpa.causal ? 1U : 0U) |
                          (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
        ld.max_ctx = aa.max_ctx;
        ld.attn_scale = aa.scale;

        if (n_layers == 0U) {
            md.q_dim = qm;
            md.kv_dim = km;
            md.n_heads = nh;
            md.n_kv_heads = nkvh;
            md.head_dim = aa.d_k;
            md.half_rot_dim = aa.d_k / 2U;
        } else if (md.n_heads != nh || md.n_kv_heads != nkvh || md.head_dim != aa.d_k) {
            ok = false;
            break;
        }

        uint64_t oi8 = 0ULL, os = 0ULL, oy = 0ULL;
        uint32_t ows = 0U;
        if (!persist_match_quant(&items[idx + 8U], sy, qm, &oi8, &os) ||
            !persist_match_w8_linear(&items[idx + 9U], dim, qm, oi8, os, &ld.ow, &ld.o_scale,
                                     &ld.o_bias, &oy, nullptr, nullptr, &ows) ||
            ows != qm || !persist_match_add_inplace(&items[idx + 10U], x_cur, oy, dim)) {
            ok = false;
            break;
        }

        uint32_t m_off = idx + 11U;
        if (m_off + 9U <= count && items[m_off].op && items[m_off].op->kind == VELRI_OP_SLICE_READ) {
            uint64_t sx = 0ULL, s_out = 0ULL;
            if (!velri_vk_binding_bda(&items[m_off].inputs[0], &sx) ||
                !velri_vk_binding_bda(&items[m_off].outputs[0], &s_out) || sx != x_cur) {
                ok = false;
                break;
            }
            x_cur = s_out;
            elided_slice = true;
            m_off++;
        }
        if (m_off + 9U > count) {
            ok = false;
            break;
        }

        uint64_t nx1 = 0ULL, ny1 = 0ULL, xi8_1 = 0ULL, xs_1 = 0ULL;
        bool p_hw = false, p_uo = false;
        if (!persist_match_rmsnorm(&items[m_off + 0U], x_cur, dim, &nx1, &ld.post_norm_w, &ny1, &dim,
                                   &ld.post_eps, &p_hw, &p_uo) ||
            !persist_match_quant(&items[m_off + 1U], ny1, dim, &xi8_1, &xs_1)) {
            ok = false;
            break;
        }
        if (p_hw) ld.layer_flags |= 8U;
        if (p_uo) ld.layer_flags |= 2U;

        uint64_t gy = 0ULL, uy = 0ULL;
        uint32_t gm = 0U, um = 0U, gws = 0U, uws = 0U;
        if (!persist_match_w8_linear(&items[m_off + 2U], md.ff, dim, xi8_1, xs_1, &ld.gate_w,
                                     &ld.gate_scale, &ld.gate_bias, &gy, &gm, nullptr, &gws) ||
            !persist_match_w8_linear(&items[m_off + 3U], md.ff, dim, xi8_1, xs_1, &ld.up_w,
                                     &ld.up_scale, &ld.up_bias, &uy, &um, nullptr, &uws) ||
            gm != um || (gm & 15U) != 0U || gws != dim || uws != dim) {
            ok = false;
            break;
        }
        if (n_layers == 0U) md.ff = gm;

        const velri_resolved_op *act = items[m_off + 4U].op;
        if (!act || act->kind != VELRI_OP_ACTIVATION ||
            (act->raw.attr.activation.kind != VELRI_ACT_SILU &&
             act->raw.attr.activation.kind != VELRI_ACT_GELU_TANH)) {
            ok = false;
            break;
        }
        uint64_t up_eff_bda = uy;
        uint32_t mul_idx = m_off + 5U;
        if (act->raw.attr.activation.clamp_limit > 0.0f) {
            if (m_off + 10U > count) {
                ok = false;
                break;
            }
            const velri_resolved_op *uclamp = items[m_off + 5U].op;
            uint32_t uc_n = 0U;
            uint64_t ucx = 0ULL, ucy = 0ULL;
            if (!uclamp || uclamp->kind != VELRI_OP_ACTIVATION ||
                uclamp->raw.attr.activation.kind != VELRI_ACT_IDENTITY ||
                uclamp->raw.attr.activation.clamp_limit != act->raw.attr.activation.clamp_limit ||
                velri_op_effective_elemwise_count(uclamp, &uclamp->inputs[0],
                                                  items[m_off + 5U].params, &uc_n) != VELRI_OK ||
                uc_n != gm || !velri_vk_binding_bda(&items[m_off + 5U].inputs[0], &ucx) ||
                !velri_vk_binding_bda(&items[m_off + 5U].outputs[0], &ucy) || ucx != uy) {
                ok = false;
                break;
            }
            up_eff_bda = ucy;
            mul_idx = m_off + 6U;
        } else if (act->raw.attr.activation.clamp_limit != 0.0f) {
            ok = false;
            break;
        }
        const velri_resolved_op *mul = items[mul_idx].op;
        if (!mul || mul->kind != VELRI_OP_VEC_MUL) {
            ok = false;
            break;
        }
        uint32_t act_n = 0U, mul_n = 0U;
        uint64_t ax = 0ULL, ay = 0ULL, ma = 0ULL, mb = 0ULL, my = 0ULL;
        if (velri_op_effective_elemwise_count(act, &act->inputs[0], items[m_off + 4U].params,
                                              &act_n) != VELRI_OK ||
            velri_op_effective_elemwise_count(mul, &mul->inputs[0], items[mul_idx].params,
                                              &mul_n) != VELRI_OK ||
            act_n != gm || mul_n != gm ||
            !velri_vk_binding_bda(&items[m_off + 4U].inputs[0], &ax) ||
            !velri_vk_binding_bda(&items[m_off + 4U].outputs[0], &ay) ||
            !velri_vk_binding_bda(&items[mul_idx].inputs[0], &ma) ||
            !velri_vk_binding_bda(&items[mul_idx].inputs[1], &mb) ||
            !velri_vk_binding_bda(&items[mul_idx].outputs[0], &my) ||
            ax != gy || !((ma == ay && mb == up_eff_bda) || (mb == ay && ma == up_eff_bda)) ||
            (my & 15ULL) != 0ULL) {
            ok = false;
            break;
        }
        ld.mlp_buf = my;
        if (act->raw.attr.activation.kind == VELRI_ACT_GELU_TANH) ld.layer_flags |= 16U;
        ld.clamp_limit = act->raw.attr.activation.clamp_limit;

        uint64_t di8 = 0ULL, ds = 0ULL, dy = 0ULL;
        uint32_t dws = 0U;
        if (!persist_match_quant(&items[mul_idx + 1U], my, gm, &di8, &ds) ||
            !persist_match_w8_linear(&items[mul_idx + 2U], dim, gm, di8, ds, &ld.down_w,
                                     &ld.down_scale, &ld.down_bias, &dy, nullptr, nullptr, &dws) ||
            dws != gm || !persist_match_add_inplace(&items[mul_idx + 3U], x_cur, dy, dim)) {
            ok = false;
            break;
        }

        ld_arr[n_layers++] = ld;
        idx = mul_idx + 4U;
    }

    if (!ok || n_layers == 0U || !kv_dtype_set) {
        free(ld_arr);
        return false;
    }

    /* 3. Optional Final Suffix: [SLICE_READ] + RMSNORM + QUANTIZE_ROW + LINEAR (lm_head). */
    if (idx < count) {
        uint64_t h_bda = x_cur;
        if (items[idx].op && items[idx].op->kind == VELRI_OP_SLICE_READ) {
            uint64_t sx = 0ULL, sy = 0ULL;
            if (!velri_vk_binding_bda(&items[idx].inputs[0], &sx) ||
                !velri_vk_binding_bda(&items[idx].outputs[0], &sy) || sx != x_cur) {
                free(ld_arr);
                return false;
            }
            h_bda = sy;
            elided_slice = true;
            idx++;
        }
        if (idx + 3U != count) {
            free(ld_arr);
            return false;
        }
        uint64_t fnx = 0ULL, fny = 0ULL, fqi8 = 0ULL, fqs = 0ULL;
        uint32_t fdim = 0U, lm_m = 0U, lm_ws = 0U;
        bool fhw = false, fuo = false;
        if (!persist_match_rmsnorm(&items[idx + 0U], h_bda, md.dim, &fnx, &md.final_norm_w, &fny,
                                   &fdim, &md.final_eps, &fhw, &fuo) ||
            !persist_match_quant(&items[idx + 1U], fny, md.dim, &fqi8, &fqs) ||
            !persist_match_w8_linear(&items[idx + 2U], 0U, md.dim, fqi8, fqs, &md.lm_head_w,
                                     &md.lm_head_scale, &md.lm_head_bias, &md.logits, &lm_m,
                                     nullptr, &lm_ws)) {
            free(ld_arr);
            return false;
        }
        if (md.vocab_size == 0U) md.vocab_size = lm_m;
        if (md.vocab_size != lm_m) {
            free(ld_arr);
            return false;
        }
        md.lm_head_stride16 = lm_ws / 16U;
        md.model_flags = 1U | (fhw ? 2U : 0U) | (fuo ? 4U : 0U);
        idx += 3U;
    }

    if (idx != count || (elided_slice && (md.model_flags & 1U) == 0U)) {
        free(ld_arr);
        return false;
    }

    /* When an intermediate SLICE_READ is elided (e.g. pre_norm last_row_only), the planner may
     * recycle pre-slice `md.x` for post-slice scratch such as `mlp_buf`. Detect any overlap and
     * isolate the residual stream in a private `x_work` slot inside `cg->fast_meta_buf` (0 extra
     * dispatches) whenever `elided_slice` or aliasing is present. */
    bool x_aliases = false;
    const uint64_t x_bytes = (uint64_t)md.dim * sizeof(float);
    const uint64_t q_bytes = (uint64_t)md.q_dim * sizeof(float);
    const uint64_t ff_bytes = (uint64_t)md.ff * sizeof(float);
    for (uint32_t L = 0U; L < n_layers; ++L) {
        if (persist_bda_overlap(md.x, x_bytes, ld_arr[L].q_buf, q_bytes) ||
            persist_bda_overlap(md.x, x_bytes, ld_arr[L].attn_out, q_bytes) ||
            persist_bda_overlap(md.x, x_bytes, ld_arr[L].mlp_buf, ff_bytes)) {
            x_aliases = true;
            break;
        }
    }
    if (x_aliases && (md.model_flags & 1U) == 0U) {
        free(ld_arr);
        return false;
    }
    const bool use_private_x = elided_slice || x_aliases;

    VkPipeline pipe_setup = velri_vk_get_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
    VkPipeline pipe_embed = velri_vk_get_pipe(dev, PIPE_W8_FAST_EMBED);
    VkPipeline pipe_prmsq = velri_vk_get_pipe(dev, PIPE_W8_FAST_PREMETA_RMS_QUANT);
    VkPipeline pipe_qkv =
        velri_vk_get_pipe(dev, kv_is_f16 ? PIPE_W8_FAST_QKV_F16KV : PIPE_W8_FAST_QKV_F32);
    VkPipeline pipe_sdpa_gqa2 = velri_vk_get_pipe(
        dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_GQA2_F16KV : PIPE_W8_FAST_SDPA_GQA2_F32);
    VkPipeline pipe_sdpa_s = velri_vk_get_pipe(
        dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_SHORT_F16KV : PIPE_W8_FAST_SDPA_SHORT_F32);
    VkPipeline pipe_sdpa =
        velri_vk_get_pipe(dev, kv_is_f16 ? PIPE_W8_FAST_SDPA_F16KV : PIPE_W8_FAST_SDPA_F32);
    VkPipeline pipe_sred = velri_vk_get_pipe(dev, PIPE_W8_FAST_SDPA_REDUCE_F32);
    VkPipeline pipe_gemv_s = velri_vk_get_pipe(dev, PIPE_W8_FAST_GEMV_RES_S);
    VkPipeline pipe_gemv = velri_vk_get_pipe(dev, PIPE_W8_FAST_GEMV_RES);
    VkPipeline pipe_gated = velri_vk_get_pipe(dev, PIPE_W8_FAST_GATED);
    VkPipeline pipe_lm =
        (md.model_flags & 1U) ? velri_vk_get_pipe(dev, PIPE_GEMV_W8A8) : VK_NULL_HANDLE;
    if (!pipe_setup || !pipe_embed || !pipe_prmsq || !pipe_qkv || !pipe_sdpa_gqa2 ||
        !pipe_sdpa_s || !pipe_sdpa || !pipe_sred || !pipe_gemv_s || !pipe_gemv || !pipe_gated ||
        ((md.model_flags & 1U) && !pipe_lm)) {
        free(ld_arr);
        return false;
    }

    /* SM-balanced grid sizing: rounds up to exact sm_count multiples to eliminate wave-tail stragglers. */
    const uint32_t sm = dev->sm_count;
    const uint32_t q_pairs = md.q_dim / 2U;
    const uint32_t kv_pairs = md.kv_dim / 2U;
    const uint32_t total_qkv_pairs = q_pairs + 2U * kv_pairs;
    uint32_t qkv_gx = velri_div_ceil_u32(total_qkv_pairs, 8U);
    if (sm > 0U) {
        uint32_t a = velri_div_ceil_u32(qkv_gx, sm) * sm;
        if (a <= total_qkv_pairs && a <= qkv_gx + qkv_gx / 2U) qkv_gx = a;
    }
    qkv_gx = velri_vk_clamp_gx(dev, qkv_gx);

    uint32_t o_gx = velri_div_ceil_u32(md.dim, 16U);
    if (sm > 0U) {
        uint32_t a = velri_div_ceil_u32(o_gx, sm) * sm;
        if (a <= md.dim && a <= o_gx + o_gx / 2U) o_gx = a;
    }
    o_gx = velri_vk_clamp_gx(dev, o_gx);

    uint32_t d_gx = velri_div_ceil_u32(md.dim, 16U);
    if (sm > 0U) {
        uint32_t a = velri_div_ceil_u32(d_gx, sm) * sm;
        if (a <= md.dim && a <= d_gx + d_gx / 2U) d_gx = a;
    }
    d_gx = velri_vk_clamp_gx(dev, d_gx);

    /* GATED: 1 pair/warp (8 pairs/WG) rounded up to sm_count -> 100% cycle-0 prefetched, 0 wave tail! */
    uint32_t g_gx = velri_div_ceil_u32(md.ff, 8U);
    if (sm > 0U) {
        uint32_t a = velri_div_ceil_u32(g_gx, sm) * sm;
        if (a <= md.ff && a <= g_gx + g_gx / 2U) g_gx = a;
    }
    g_gx = velri_vk_clamp_gx(dev, g_gx);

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
    /* 2-key unrolled GQA-2 4-slice (1 direct dispatch) <= 1024; 2-key GQA-2 Split-KV > 1024. */
    const uint32_t fast_sdpa_min_len = use_gqa2_4slice ? 1025U : 257U;
    uint32_t part_stride = 0U;
    size_t max_skv_bytes = 0U;
    uint32_t max_sp_cap = 32U;
    while (max_sp_cap >= 2U) {
        if (velri_vk_splitkv_layout(max_sp_cap, md.n_heads, md.head_dim, &part_stride,
                                    &max_skv_bytes) &&
            (uint64_t)max_skv_bytes <= VK_SPLITK_MAX_BYTES) {
            break;
        }
        max_sp_cap >>= 1U;
    }
    if (max_sp_cap < 2U) {
        max_sp_cap = 1U;
        part_stride = ((md.head_dim + 2U) + 3U) & ~3U;
        max_skv_bytes = (size_t)md.n_heads * (size_t)part_stride * sizeof(float);
    }

    bool any_split_sdpa = false;
    for (uint32_t L = 0U; L < n_layers; ++L) {
        uint32_t sw = ld_arr[L].sliding_window;
        uint32_t eff_max_kv =
            (sw > 0U && sw < ld_arr[L].max_ctx) ? sw : ld_arr[L].max_ctx;
        if (eff_max_kv >= fast_sdpa_min_len && max_sp_cap >= 2U) {
            any_split_sdpa = true;
            break;
        }
    }

    size_t arg_need = (size_t)n_layers * 1024U + 512U;
    if (velri_vk_alloc_buf_locked(dev, fast_buf_bytes, 256U, &cg->fast_meta_buf) != VELRI_OK ||
        velri_vk_ensure_arg_buf_locked(dev, &cg->arg_buf, arg_need) != VELRI_OK ||
        (any_split_sdpa &&
         (velri_vk_alloc_buf_locked(dev, max_skv_bytes, 256U, &cg->splitkv_buf) != VELRI_OK ||
          velri_vk_alloc_arg_buf_locked(dev, (size_t)n_layers * sizeof(vk_sdpa_layer_desc),
                                        &cg->layer_desc_buf) != VELRI_OK ||
          velri_vk_alloc_indirect_buf_locked(
              dev, (size_t)n_layers * (size_t)VK_SDPA_INDIRECT_ENTRY_BYTES, &cg->indirect_buf) !=
              VELRI_OK))) {
        velri_vk_free_buf_locked(dev, cg->fast_meta_buf);
        cg->fast_meta_buf = nullptr;
        velri_vk_free_buf_locked(dev, cg->splitkv_buf);
        cg->splitkv_buf = nullptr;
        velri_vk_free_buf_locked(dev, cg->layer_desc_buf);
        cg->layer_desc_buf = nullptr;
        velri_vk_free_buf_locked(dev, cg->indirect_buf);
        cg->indirect_buf = nullptr;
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
                .n_heads = md.n_heads,
                .n_kv_heads = md.n_kv_heads,
                .d_k = md.head_dim,
                .d_v = md.head_dim,
                .max_ctx = ld_arr[L].max_ctx,
                .sliding_window = ld_arr[L].sliding_window,
                .min_len = fast_sdpa_min_len,
                .split_limit = use_gqa2_4slice ? 16U : 32U,
                .group_heads = use_gqa2_4slice ? 2U : 1U,
                .target_wgs = dev->target_wgs,
                .keys_per_split = 64U,
                .max_splits_cap = max_sp_cap,
                .can_slice_decode = use_gqa2_4slice ? 2U : 1U,
                .allow_reduce_slice = 0U,
                .causal = ld_arr[L].causal_flags,
                .pad = 0U,
            };
        }
        cg->num_sdpa_layers = n_layers;
        cg->long_kv_min = fast_sdpa_min_len;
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
        const fast_w8_layer_info *ld = &ld_arr[L];
        vk_w8_fast_qkv_ep_slab *qep = (vk_w8_fast_qkv_ep_slab *)velri_vk_arg_writer_alloc(
            &arg_w, sizeof(*qep), &qkv_ep_bdas[L]);
        if (!qep) {
            free(qkv_ep_bdas);
            goto fail_fast_nobegin;
        }
        *qep = (vk_w8_fast_qkv_ep_slab){
            .q_scale = ld->q_scale,
            .k_scale = ld->k_scale,
            .v_scale = ld->v_scale,
            .q_bias = ld->q_bias,
            .k_bias = ld->k_bias,
            .v_bias = ld->v_bias,
            .q_out = ld->q_buf,
            .k_cache = ld->k_cache,
            .v_cache = ld->v_cache,
            .cos_tbl = ld->cos_tbl,
            .sin_tbl = ld->sin_tbl,
            .step = (uint64_t)cg->step_bda,
            .k_head_stride = ld->k_head_stride,
            .k_row_stride = ld->k_row_stride,
            .v_head_stride = ld->v_head_stride,
            .v_row_stride = ld->v_row_stride,
            .max_ctx = ld->max_ctx,
            .pad = 0U,
        };
    }

    uint64_t meta_a = (uint64_t)cg->fast_meta_buf->bda;
    uint64_t meta_b = meta_a + (uint64_t)meta_slot_bytes;
    uint64_t xi8_bda = meta_b + (uint64_t)meta_slot_bytes;
    uint64_t xsc_bda = xi8_bda + (uint64_t)xi8_bytes;
    uint64_t x_work = use_private_x ? (xsc_bda + 256ULL) : md.x;
    uint64_t skv_bda = cg->splitkv_buf ? (uint64_t)cg->splitkv_buf->bda : 0ULL;
    uint64_t ind_base_bda = cg->indirect_buf ? (uint64_t)cg->indirect_buf->bda : 0ULL;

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

    const uint32_t sp_groups = use_gqa2_4slice ? (md.n_heads / 2U) : md.n_heads;
    const uint32_t sp_eff_target =
        (fast_sdpa_min_len >= 1024U) ? (dev->target_wgs * 2U) : dev->target_wgs;
    const bool split_guaranteed = (sp_groups > 0U && sp_eff_target >= 2U * sp_groups &&
                                   (fast_sdpa_min_len / 64U) >= 2U);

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
        if (is_long) {
            vk_sdpa_indirect_setup_args sa_setup = {
                .step_params = (uint64_t)cg->step_bda,
                .descs = (uint64_t)cg->layer_desc_buf->bda,
                .entries = ind_base_bda,
                .num_layers = n_layers,
                .pad = 0U,
            };
            set_dispatch_stage(&st, pipe_setup, &sa_setup, sizeof(sa_setup),
                               velri_div_ceil_u32(n_layers, 64U), 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
        }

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

        if (is_long) {
            VkMemoryBarrier init_bar = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                 VK_ACCESS_SHADER_WRITE_BIT,
            };
            dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      0U, 1U, &init_bar, 0U, nullptr, 0U, nullptr);
        } else {
            velri_vk_record_compute_barrier(dev, cmd);
        }

        uint32_t cur_meta_cnt = 1U;

        /* 2. Record all L layers: SM-balanced GEMVs + GQA-2 4-Slice (short) / Split-KV (long)! */
        for (uint32_t L = 0U; L < n_layers; ++L) {
            const fast_w8_layer_info *ld = &ld_arr[L];
            const VkDeviceSize ind_off =
                (VkDeviceSize)L * (VkDeviceSize)VK_SDPA_INDIRECT_ENTRY_BYTES;
            const uint64_t ind_entry_bda = ind_base_bda + (uint64_t)ind_off;
            const uint32_t eff_max_kv =
                (ld->sliding_window > 0U && ld->sliding_window < ld->max_ctx) ? ld->sliding_window
                                                                              : ld->max_ctx;
            const bool layer_split =
                is_long && eff_max_kv >= fast_sdpa_min_len && max_sp_cap >= 2U;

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
                .is_split_stage = 0U,
                .scale = ld->attn_scale,
                .pad = 0U,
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
                s1.is_split_stage = 1U;

                if (!split_guaranteed) {
                    set_indirect_dispatch_stage(&st, use_gqa2_4slice ? pipe_sdpa_gqa2 : pipe_sdpa_s,
                                                &s0, sizeof(s0), cg->indirect_buf->buffer,
                                                ind_off + 24U);
                    velri_vk_record_stage(dev, cmd, &st);
                }

                set_indirect_dispatch_stage(&st, pipe_sdpa, &s1, sizeof(s1),
                                            cg->indirect_buf->buffer, ind_off + 0U);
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
                                            cg->indirect_buf->buffer, ind_off + 12U);
                velri_vk_record_stage(dev, cmd, &st);
                velri_vk_record_compute_barrier(dev, cmd);
            }

            /* 2c. Direct-PC 256-thread SM-Balanced Pre-Meta O-Proj + Residual + Post-Norm Meta. */
            vk_fast_gemv_res_direct_args oa = {
                .x = ld->attn_out,
                .meta_in = meta_b,
                .w = ld->ow,
                .w_scale = ld->o_scale,
                .bias = ld->o_bias,
                .residual = x_work,
                .next_norm_w = ld->post_norm_w,
                .meta_out = meta_a,
                .channels = md.dim,
                .k16 = md.q_dim / 16U,
                .stride16 = md.q_dim / 16U,
                .meta_count = sdpa_meta_cnt,
                .next_norm_flags = ((ld->layer_flags & 2U) ? 1U : 0U) |
                                   ((ld->layer_flags & 8U) ? 2U : 0U) | 4U,
                .grid_x = o_gx,
            };
            set_dispatch_stage(&st, pipe_o, &oa, sizeof(oa), o_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            velri_vk_record_compute_barrier(dev, cmd);

            /* 2d. Direct-PC 256-thread SM-Balanced Pre-Meta Gate/Up + SiLU/GeGLU + Amax Meta. */
            vk_fast_gated_direct_args ga = {
                .x = x_work,
                .norm_w = ld->post_norm_w,
                .meta_in = meta_a,
                .gate_w = ld->gate_w,
                .up_w = ld->up_w,
                .gate_scale = ld->gate_scale,
                .up_scale = ld->up_scale,
                .gate_bias = ld->gate_bias,
                .up_bias = ld->up_bias,
                .y_out = ld->mlp_buf,
                .meta_out = meta_b,
                .m = md.ff,
                .k16 = md.dim / 16U,
                .meta_count = o_gx,
                .flags = ((ld->layer_flags & 2U) ? 1U : 0U) | ((ld->layer_flags & 8U) ? 2U : 0U) |
                         ((ld->layer_flags & 16U) ? 4U : 0U),
                .eps = ld->post_eps,
                .clamp_limit = ld->clamp_limit,
                .grid_x = g_gx,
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
            vk_fast_gemv_res_direct_args da = {
                .x = ld->mlp_buf,
                .meta_in = meta_b,
                .w = ld->down_w,
                .w_scale = ld->down_scale,
                .bias = ld->down_bias,
                .residual = x_work,
                .next_norm_w = next_nw,
                .meta_out = meta_a,
                .channels = md.dim,
                .k16 = md.ff / 16U,
                .stride16 = md.ff / 16U,
                .meta_count = g_gx,
                .next_norm_flags = next_nf,
                .grid_x = d_gx,
            };
            set_dispatch_stage(&st, pipe_d, &da, sizeof(da), d_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            cur_meta_cnt = d_gx;
            if (L + 1U < n_layers || (md.model_flags & 1U) != 0U) {
                velri_vk_record_compute_barrier(dev, cmd);
            }
        }

        /* 3. Fast Final Pre-Meta RMS-Quant + Pure Zero-SMEM vk_gemv_w8a8 LM-Head (801+ GB/s!). */
        if ((md.model_flags & 1U) != 0U) {
            vk_fast_premeta_rms_quant_args fqa = {
                .x = x_work,
                .norm_w = md.final_norm_w,
                .meta_in = meta_a,
                .x_i8_out = xi8_bda,
                .x_scale_out = xsc_bda,
                .dim4 = md.dim / 4U,
                .meta_count = cur_meta_cnt,
                .flags = ((md.model_flags & 4U) ? 1U : 0U) | ((md.model_flags & 2U) ? 2U : 0U),
                .eps = md.final_eps,
            };
            set_dispatch_stage(&st, pipe_prmsq, &fqa, sizeof(fqa), 1U, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
            velri_vk_record_compute_barrier(dev, cmd);

            vk_linear_args lm_a = {
                .x = xi8_bda,
                .w = md.lm_head_w,
                .bias = md.lm_head_bias,
                .x_scale = xsc_bda,
                .w_scale = md.lm_head_scale,
                .y = md.logits,
                .rows = 1U,
                .m = md.vocab_size,
                .k = md.dim,
                .x_stride = md.dim,
                .w_stride = md.lm_head_stride16 * 16U,
                .y_stride = md.vocab_size,
                .flags = 6U | ((md.lm_head_bias != 0ULL) ? 1U : 0U),
                .split_k = 1U,
                .residual = 0ULL,
                .grid_x = lm_gx,
                .pad = 0U,
            };
            set_dispatch_stage(&st, pipe_lm, &lm_a, sizeof(lm_a), lm_gx, 1U, 1U);
            velri_vk_record_stage(dev, cmd, &st);
        }

        if (writes_shared_host) {
            VkMemoryBarrier host_bar = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            dev->vkCmdPipelineBarrier(
                cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, 0U, 1U, &host_bar, 0U, nullptr, 0U, nullptr);
        }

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
    velri_vk_free_buf_locked(dev, cg->fast_meta_buf);
    cg->fast_meta_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->splitkv_buf);
    cg->splitkv_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->layer_desc_buf);
    cg->layer_desc_buf = nullptr;
    velri_vk_free_buf_locked(dev, cg->indirect_buf);
    cg->indirect_buf = nullptr;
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
    if (dev->vkBeginCommandBuffer(cg->cmd, &bi) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
        goto fail;
    }
    velri_vk_record_compute_barrier(dev, cg->cmd);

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
    } /* end if (!used_persistent) */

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
