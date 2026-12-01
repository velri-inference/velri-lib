#include "velri_vk_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan Command Encoding, Multi-Stage Batched Ring Submission, and Completion Handling.
 */

static bool binding_bda(const velri_buffer_binding *b, uint64_t *out_bda) {
    if (!b || !b->mem_handle) {
        return false;
    }
    const vk_buf *vb = (const vk_buf *)b->mem_handle;
    if (b->byte_offset > vb->size) {
        return false;
    }
    *out_bda = (uint64_t)(vb->bda + (VkDeviceAddress)b->byte_offset);
    return true;
}

static bool grid_fits(const velri_backend_device *dev, uint32_t gx, uint32_t gy, uint32_t gz) {
    return gx > 0U && gy > 0U && gz > 0U && gx <= dev->max_wg_count[0] &&
           gy <= dev->max_wg_count[1] && gz <= dev->max_wg_count[2];
}

static inline uint32_t grid_x_vec4_256(uint32_t count) {
    return velri_div_ceil_u32(velri_div_ceil_u32(count, 4U), 256U);
}

static velri_status encode_sdpa_region_locked(velri_backend_device *dev,
                                              const velri_submit_item *item, const uint64_t *ib,
                                              const uint64_t *ob, uint64_t step_params_bda,
                                              bool allow_splitk, uint32_t force_splitkv,
                                              vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    velri_status st = VELRI_OK;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        st = velri_region_validate(reg);
        if (st != VELRI_OK) {
            return st;
        }
        st = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (st != VELRI_OK) {
            return st;
        }
    }
    VkPipeline pipe0 = velri_vk_get_pipe_locked(dev, plan.pipe_id);
    if (!pipe0 || reg->kind != VELRI_REGION_SDPA) {
        return VELRI_ERR_UNSUPPORTED;
    }
    velri_sdpa_step_args aa;
    st = velri_region_resolve_sdpa_step(reg, item->params, &aa);
    if (st != VELRI_OK) {
        return st;
    }
    uint32_t nh = reg->raw.attr.sdpa.n_heads;
    uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    uint32_t min_len = velri_vk_splitkv_min_len(dev, reg);
    uint32_t same_kv = (ob[1] == ob[2]) ? 1U : 0U;

    vk_kv_append_args s1 = {
        .k_in = ib[1],
        .v_in = ib[2],
        .k_cache = ob[1],
        .v_cache = ob[2],
        .step_params = step_params_bda,
        .rows = aa.active_t,
        .n_kv_heads = nkvh,
        .d_k = aa.d_k,
        .d_v = aa.d_v,
        .max_ctx = aa.max_ctx,
        .kv_pos = aa.kv_pos,
        .k_stride = (uint32_t)reg->inputs[1].strides[0],
        .v_stride = (uint32_t)reg->inputs[2].strides[0],
        .k_head_stride = (uint32_t)reg->outputs[1].strides[0],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[1],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[0],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[1],
        .same_kv_cache = same_kv,
        .pad = 0U,
    };
    uint32_t append_cols = (same_kv || aa.d_k >= aa.d_v) ? (nkvh * aa.d_k) : (nkvh * aa.d_v);
    set_dispatch_stage(&out->stages[0], pipe0, &s1, sizeof(s1),
                       velri_div_ceil_u32(append_cols, 256U), aa.active_t, 1U);

    /* FlashDecoding Split-KV fast path for long-context T=1 decode (d_k, d_v <= 256). */
    bool handled = false;
    if (allow_splitk && aa.active_t == 1U && plan.stage2_splitkv_pipe_id >= 0 &&
        plan.stage3_splitkv_reduce_pipe_id >= 0) {
        uint32_t sw = reg->raw.attr.sdpa.sliding_window;
        uint32_t eff_max_kv = (sw > 0U && sw < aa.max_ctx) ? sw : aa.max_ctx;
        uint32_t n_splits = (force_splitkv > 0U && eff_max_kv >= min_len) ? force_splitkv : 0U;
        if (n_splits == 0U && force_splitkv == 0U && step_params_bda == 0ULL) {
            uint32_t eff_kv_len = velri_vk_effective_splitkv_len(aa.kv_pos, aa.max_ctx, sw);
            n_splits = velri_vk_choose_split_kv(nh, aa.d_v, eff_kv_len, min_len,
                                                velri_vk_splitkv_limit(dev, reg));
        }
        uint32_t group_heads = 1U;
        if (n_splits == 64U) {
            if (!((ib[0] | ob[1] | ob[2]) & 15U) && velri_vk_splitkv_limit(dev, reg) == 64U &&
                dev->pipes[PIPE_ATTENTION_GROUPED_F16KV] &&
                dev->pipes[PIPE_ATTENTION_MERGE64_F32]) {
                group_heads = velri_vk_decode_group_size(nh / nkvh);
            }
            if (group_heads == 1U) n_splits = 32U;
        }
        uint32_t part_stride = 0U;
        size_t need_bytes = 0U;
        if (n_splits > 1U &&
            velri_vk_splitkv_layout(n_splits, nh, aa.d_v, &part_stride, &need_bytes) &&
            dev->splitk_buf && dev->splitk_buf->size >= need_bytes) {
            VkPipeline pipe_skv = velri_vk_get_pipe_locked(
                dev, group_heads > 1U ? PIPE_ATTENTION_GROUPED_F16KV : plan.stage2_splitkv_pipe_id);
            VkPipeline pipe_red = velri_vk_get_pipe_locked(
                dev, group_heads > 1U ? PIPE_ATTENTION_MERGE64_F32
                                      : plan.stage3_splitkv_reduce_pipe_id);
            if (pipe_skv != VK_NULL_HANDLE && pipe_red != VK_NULL_HANDLE) {
                vk_split_kv_args s2 = {
                    .q = ib[0],
                    .k_cache = ob[1],
                    .v_cache = ob[2],
                    .partials = (uint64_t)dev->splitk_buf->bda,
                    .step_params = step_params_bda,
                    .n_heads = nh,
                    .n_kv_heads = nkvh,
                    .d_k = aa.d_k,
                    .d_v = aa.d_v,
                    .max_ctx = aa.max_ctx,
                    .kv_pos = aa.kv_pos,
                    .part_stride = part_stride,
                    .k_head_stride = (uint32_t)reg->outputs[1].strides[0],
                    .k_row_stride = (uint32_t)reg->outputs[1].strides[1],
                    .v_head_stride = (uint32_t)reg->outputs[2].strides[0],
                    .v_row_stride = (uint32_t)reg->outputs[2].strides[1],
                    .sliding_window = sw,
                    .causal = reg->raw.attr.sdpa.causal ? 1U : 0U,
                    .n_splits = n_splits,
                    .group_heads = group_heads,
                    .scale = aa.scale,
                };
                vk_split_kv_reduce_args s3 = {
                    .partials = (uint64_t)dev->splitk_buf->bda,
                    .out = ob[0],
                    .n_heads = nh,
                    .d_v = aa.d_v,
                    .part_stride = part_stride,
                    .n_splits = n_splits,
                };
                set_dispatch_stage(&out->stages[1], pipe_skv, &s2, sizeof(s2), nh / group_heads,
                                   n_splits, 1U);
                if (dev->subgroup_size == 32U && aa.d_v % 8U == 0U) {
                    s3.value_slices = aa.d_v / (n_splits >= 32U ? 4U : 8U);
                }
                set_dispatch_stage(&out->stages[2], pipe_red, &s3, sizeof(s3), nh,
                                   s3.value_slices ? s3.value_slices : 1U, 1U);
                out->num_stages = 3U;
                out->splitk_kind = VK_SPLITK_ATTN;
                out->splitk_bytes = need_bytes;
                handled = true;
            }
        }
    }

    if (!handled) {
        int s2_pipe_id =
            (aa.active_t == 1U) ? plan.stage2_decode_pipe_id : plan.stage2_prefill_pipe_id;
        bool flash = plan.flash_prefill && aa.active_t >= 128U &&
                     ((ib[0] | ob[1] | ob[2]) & 15U) == 0U;
        const bool f16 = reg->outputs[1].dtype == VELRI_DTYPE_F16;
        const bool decode = s2_pipe_id == PIPE_ATTENTION_DECODE_F32 ||
                            s2_pipe_id == PIPE_ATTENTION_DECODE_F16KV;
        VkPipeline pipe2 =
            flash ? dev->pipes[f16 ? PIPE_FLASH_ATTENTION_F16KV : PIPE_FLASH_ATTENTION_F32]
                  : VK_NULL_HANDLE;
        if (!pipe2) {
            flash = false;
            pipe2 = velri_vk_get_pipe_locked(dev, s2_pipe_id);
        }
        if (!pipe2) {
            return VELRI_ERR_UNSUPPORTED;
        }
        vk_attention_args s2 = {
            .q = ib[0],
            .k_cache = ob[1],
            .v_cache = ob[2],
            .y = ob[0],
            .step_params = step_params_bda,
            .rows = aa.active_t,
            .n_heads = nh,
            .n_kv_heads = nkvh,
            .d_k = aa.d_k,
            .d_v = aa.d_v,
            .max_ctx = aa.max_ctx,
            .kv_pos = aa.kv_pos,
            .q_stride = (uint32_t)reg->inputs[0].strides[0],
            .o_stride = (uint32_t)reg->outputs[0].strides[0],
            .k_head_stride = (uint32_t)reg->outputs[1].strides[0],
            .k_row_stride = (uint32_t)reg->outputs[1].strides[1],
            .v_head_stride = (uint32_t)reg->outputs[2].strides[0],
            .v_row_stride = (uint32_t)reg->outputs[2].strides[1],
            .sliding_window = reg->raw.attr.sdpa.sliding_window,
            .causal = reg->raw.attr.sdpa.causal ? 1U : 0U,
            .scale = aa.scale,
        };
        bool fa2_ok = velri_vk_fa2_fits(dev, reg, aa.active_t) &&
                      ((ib[0] | ob[1] | ob[2]) & 15U) == 0U;
        VkPipeline fa2_pipe = fa2_ok ? dev->pipes[velri_vk_fa2_pipe_id(dev, f16)] : VK_NULL_HANDLE;
        if (!(fa2_pipe && aa.active_t >= 128U) && allow_splitk && !step_params_bda &&
            (s2_pipe_id == PIPE_ATTENTION_PREFILL_F32 ||
             s2_pipe_id == PIPE_ATTENTION_PREFILL_F16KV) &&
            ((ib[0] | ob[1] | ob[2]) & 15U) == 0U) {
            uint64_t end = (uint64_t)aa.kv_pos + aa.active_t;
            size_t bytes = 0U;
            uint32_t splits = velri_vk_prefill_splits(
                dev, reg, aa.active_t, end < aa.max_ctx ? (uint32_t)end : aa.max_ctx, &bytes);
            if (splits && dev->splitk_buf && dev->splitk_buf->size >= bytes) {
                VkPipeline partial =
                    dev->pipes[f16 ? PIPE_PREFILL_SPLIT_F16KV : PIPE_PREFILL_SPLIT_F32];
                VkPipeline reduce = dev->pipes[PIPE_PREFILL_MERGE_F32];
                if (partial && reduce) {
                    vk_prefill_merge_args merge = {
                        .partials = dev->splitk_buf->bda,
                        .output = s2.y,
                        .row_heads = aa.active_t * nh,
                        .heads = nh,
                        .output_stride = s2.o_stride,
                        .splits = splits,
                    };
                    s2.y = merge.partials;
                    s2.value_slices = splits;
                    set_dispatch_stage(&out->stages[1], partial, &s2, sizeof(s2),
                                       velri_div_ceil_u32(aa.active_t, 32U), nh, splits);
                    set_dispatch_stage(&out->stages[2], reduce, &merge, sizeof(merge),
                                       velri_div_ceil_u32(merge.row_heads, 8U), 1U, 1U);
                    out->num_stages = 3U;
                    out->splitk_kind = VK_SPLITK_ATTN;
                    out->splitk_bytes = bytes;
                    handled = true;
                }
            }
        }
        if (!handled) {
            uint32_t gx2 = decode ? nh : aa.active_t;
            uint32_t gy2 = decode ? 1U : nh;
            if (decode && min_len == VK_SPLITKV_SLICED_MIN_KV_LEN && ib[0] != ob[0] &&
                ((ib[0] | ib[1] | ib[2] | ob[1] | ob[2]) & 15U) == 0U) {
                s2.value_slices = 2U;
                gy2 = 2U;
            }
            bool nv_prefill_ok = dev->allow_f16_attention_matmul && f16 && !step_params_bda &&
                                 aa.kv_pos >= 1024U && aa.active_t >= 512U &&
                                 (aa.active_t & 31U) == 0U && (aa.kv_pos & 31U) == 0U &&
                                 (uint64_t)aa.kv_pos + aa.active_t <= aa.max_ctx &&
                                 ((ib[0] | ob[1] | ob[2]) & 15U) == 0U &&
                                 velri_vk_nv_prefill_shape(reg) &&
                                 dev->pipes[PIPE_PREFILL_COOP_NV_F16KV];
            if (nv_prefill_ok) {
                pipe2 = dev->pipes[PIPE_PREFILL_COOP_NV_F16KV];
                gx2 = aa.active_t / 32U;
            } else if (fa2_pipe) {
                pipe2 = fa2_pipe;
                gx2 = velri_div_ceil_u32(aa.active_t, 64U);
            } else if (flash) {
                gx2 = velri_div_ceil_u32(aa.active_t, aa.d_k == 128U ? 2U : 4U);
                if (!f16 && aa.active_t >= 512U && aa.d_k == 64U &&
                    (!s2.sliding_window || s2.sliding_window >= 512U) &&
                    dev->pipes[PIPE_PREFILL_TILE_F32]) {
                    pipe2 = dev->pipes[PIPE_PREFILL_TILE_F32];
                    gx2 = velri_div_ceil_u32(aa.active_t, 16U);
                }
            }
            set_dispatch_stage(&out->stages[1], pipe2, &s2, sizeof(s2), gx2, gy2, 1U);
            out->num_stages = 2U;
        }
    }
    return VELRI_OK;
}

static velri_status encode_custom_op_locked(velri_backend_device *dev,
                                            const velri_submit_item *item, const uint64_t *ib,
                                            const uint64_t *ob, bool allow_splitk,
                                            vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    const velri_ext_op_desc *ext = op->ext_op;
    if (!ext || !ext->spirv_encode) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) {
        return st;
    }

    velri_ext_spirv_encode_ctx ectx;
    memset(&ectx, 0, sizeof(ectx));
    ectx.op = op;
    for (uint32_t i = 0U; i < op->num_inputs; ++i) {
        ectx.input_bda[i] = ib[i];
    }
    for (uint32_t o = 0U; o < op->num_outputs; ++o) {
        ectx.output_bda[o] = ob[o];
    }
    ectx.active_rows = rows;
    ectx.allow_scratch = allow_splitk;
    if (allow_splitk && dev->splitk_buf) {
        ectx.scratch_bda = (uint64_t)dev->splitk_buf->bda;
        ectx.scratch_bytes = dev->splitk_buf->size;
    }
    velri_vk_fill_ext_spirv_caps(dev, &ectx.caps);
    ectx.user_data = ext->user_data;

    velri_ext_spirv_stage stages[VELRI_EXT_SPIRV_MAX_STAGES];
    memset(stages, 0, sizeof(stages));
    uint32_t num_stages = 0U;
    size_t scratch_used = 0U;
    st = ext->spirv_encode(&ectx, stages, &num_stages, &scratch_used);
    if (st != VELRI_OK) {
        return st;
    }
    if (num_stages == 0U || num_stages > VELRI_EXT_SPIRV_MAX_STAGES ||
        num_stages > VK_MAX_DISPATCH_STAGES ||
        (scratch_used > 0U && (!allow_splitk || scratch_used > ectx.scratch_bytes))) {
        return VELRI_ERR_INVALID;
    }

    for (uint32_t s = 0U; s < num_stages; ++s) {
        if (!grid_fits(dev, stages[s].gx, stages[s].gy, stages[s].gz)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (stages[s].shader_index == VELRI_EXT_SPIRV_BUILTIN_GEMM_F32X_F16W) {
            if (stages[s].push_const_size != sizeof(velri_ext_gemm_f32x_f16w_args)) {
                return VELRI_ERR_INVALID;
            }
            if ((ectx.caps.caps_mask & VELRI_EXT_SPIRV_CAP_COOPMAT_F16) == 0U ||
                (item->prepared &&
                 (item->prepared->custom_builtin_mask &
                  VELRI_EXT_SPIRV_BUILTIN_BIT_GEMM_F32X_F16W) == 0U)) {
                return VELRI_ERR_UNSUPPORTED;
            }
            VkPipeline pipe = velri_vk_get_pipe_locked(dev, PIPE_GEMM_F32X_F16W);
            if (!pipe) {
                return VELRI_ERR_UNSUPPORTED;
            }
            velri_ext_gemm_f32x_f16w_args ga;
            memcpy(&ga, stages[s].push_const, sizeof(ga));
            bool has_bias = (ga.flags & VELRI_EXT_GEMM_FLAG_BIAS) != 0U;
            if (ga.x == 0ULL || ga.w == 0ULL || ga.y == 0ULL || ga.rows == 0U || ga.m == 0U ||
                ga.k == 0U || ga.x_stride < ga.k || ga.w_stride < ga.k || ga.y_stride < ga.m ||
                (ga.flags & ~(uint32_t)VELRI_EXT_GEMM_FLAG_BIAS) != 0U ||
                (has_bias && ga.bias == 0ULL)) {
                return VELRI_ERR_INVALID;
            }
            vk_linear_args la = {
                .x = ga.x,
                .w = ga.w,
                .bias = has_bias ? ga.bias : 0ULL,
                .x_scale = 0ULL,
                .w_scale = 0ULL,
                .y = ga.y,
                .rows = ga.rows,
                .m = ga.m,
                .k = ga.k,
                .x_stride = ga.x_stride,
                .w_stride = ga.w_stride,
                .y_stride = ga.y_stride,
                .flags = has_bias ? VELRI_EP_FLAG_BIAS : 0U,
                .split_k = 1U,
            };
            set_dispatch_stage(&out->stages[s], pipe, &la, sizeof(la), stages[s].gx, stages[s].gy,
                               stages[s].gz);
        } else {
            if (stages[s].shader_index >= ext->num_spirv_shaders ||
                stages[s].push_const_size > VK_MAX_PC_BYTES ||
                (stages[s].push_const_size & 3U) != 0U) {
                return VELRI_ERR_INVALID;
            }
            VkPipeline pipe =
                velri_vk_get_ext_pipe_locked(dev, &ext->spirv_shaders[stages[s].shader_index]);
            if (!pipe) {
                return VELRI_ERR_UNSUPPORTED;
            }
            set_dispatch_stage(&out->stages[s], pipe, stages[s].push_const,
                               stages[s].push_const_size, stages[s].gx, stages[s].gy, stages[s].gz);
        }
    }
    out->num_stages = num_stages;
    out->splitk_kind = (scratch_used > 0U) ? VK_SPLITK_EXT_SCRATCH : VK_SPLITK_NONE;
    out->splitk_bytes = scratch_used;
    return VELRI_OK;
}

static velri_status encode_linear_op_locked(velri_backend_device *dev,
                                            const velri_submit_item *item,
                                            const struct velri_prepared_op *plan,
                                            const uint64_t *ib, const uint64_t *ob,
                                            bool allow_splitk, vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) {
        return st;
    }
    uint32_t m = (uint32_t)op->inputs[1].dims[0];
    uint32_t k = (uint32_t)op->inputs[0].dims[1];
    uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    uint32_t flags = velri_op_linear_epilogue_flags(op);
    uint32_t warps_per_wg = VK_GEMV_WG_SIZE / dev->subgroup_size;

    VkPipeline pipe0 = VK_NULL_HANDLE;
    int active_pipe_id = plan->pipe_id;
    if (rows <= 2U && plan->alt_pipe_id >= 0) {
        active_pipe_id = plan->alt_pipe_id;
    }
    bool w8a8_k128_selected = false;
    uint32_t w8a8_sk = 1U;
    if (plan->alt_pipe_id == PIPE_GEMV_W8A8 && rows >= 64U &&
        ((ib[0] | ib[1]) & 15U) == 0U && ((xs | ws) & 15U) == 0U) {
        int k128_pipe = -1;
        uint32_t sk_cand = 1U;
        if (velri_vk_select_w8a8_k128(dev, rows, m, k, allow_splitk, &k128_pipe, &sk_cand)) {
            size_t sk_bytes = 0U;
            bool sk_ready =
                (sk_cand == 1U) ||
                (velri_vk_splitk_layout(sk_cand, rows, m, nullptr, &sk_bytes) &&
                 dev->splitk_buf && dev->splitk_buf->size >= sk_bytes &&
                 velri_vk_get_pipe_locked(dev, PIPE_SPLITK_REDUCE_W8A8) != VK_NULL_HANDLE);
            if (sk_ready) {
                VkPipeline kp = velri_vk_get_pipe_locked(dev, k128_pipe);
                if (kp) {
                    active_pipe_id = k128_pipe;
                    pipe0 = kp;
                    w8a8_k128_selected = true;
                    w8a8_sk = sk_cand;
                }
            }
        }
    }
    if (!w8a8_k128_selected && plan->short_w8a8 && rows >= 64U && (rows & 63U) == 0U &&
        ((ib[0] | ib[1]) & 15U) == 0U && dev->pipes[PIPE_GEMM_SHORT_W8A8] &&
        (rows == 64U || (uint64_t)(m / 64U) * (rows / 64U) < 70U)) {
        active_pipe_id = PIPE_GEMM_SHORT_W8A8;
    }
    if (active_pipe_id == PIPE_GEMM_F32 && dev->allow_f16_matmul &&
        dev->pipes[PIPE_GEMM_F32_AS_F16] && velri_vk_mixed_gemm_fits(dev, rows, m)) {
        active_pipe_id = PIPE_GEMM_F32_AS_F16;
    }
    if (active_pipe_id == PIPE_GEMM_F32 && rows >= 128U && (rows & 127U) == 0U &&
        m >= 256U && (m & 255U) == 0U && (k & 15U) == 0U &&
        ((ib[0] | ib[1] | ob[0]) & 15U) == 0U && ((xs | ws | ys) & 3U) == 0U &&
        dev->pipes[PIPE_GEMM_F32_128x256] &&
        (uint64_t)(m / 256U) * (uint64_t)(rows / 128U) >= 64ULL) {
        active_pipe_id = PIPE_GEMM_F32_128x256;
    }
    if (active_pipe_id == PIPE_GEMM_F32 && rows >= 3U && rows <= 32U) {
        const bool vector_inputs = !((ib[0] | ib[1]) & 15U) && !((k | xs | ws) & 3U);
        int prompt_pipe = active_pipe_id;
        if (rows <= 16U) {
            prompt_pipe = vector_inputs ? PIPE_GEMV_ROWS_F32 : PIPE_GEMV_F32;
        } else if (vector_inputs && k % 16U == 0U) {
            prompt_pipe = PIPE_GEMM_SHORT_F32;
        }
        const uint32_t cols_per_group = rows <= 16U ? warps_per_wg : 64U;
        if (prompt_pipe != active_pipe_id &&
            velri_div_ceil_u32(m, cols_per_group) <= dev->max_wg_count[0]) {
            pipe0 = dev->pipes[prompt_pipe];
            if (pipe0) active_pipe_id = prompt_pipe;
        }
    }
    if (!pipe0) pipe0 = velri_vk_get_pipe_locked(dev, active_pipe_id);
    if (!pipe0) {
        return VELRI_ERR_UNSUPPORTED;
    }

    vk_linear_args args = {
        .x = ib[0],
        .w = ib[1],
        .bias = (op->num_inputs > 2U && op->input_present[2]) ? ib[2] : 0ULL,
        .x_scale = (op->num_inputs > 3U && op->input_present[3]) ? ib[3] : 0ULL,
        .w_scale = (op->num_inputs > 4U && op->input_present[4]) ? ib[4] : 0ULL,
        .y = ob[0],
        .rows = rows,
        .m = m,
        .k = k,
        .x_stride = xs,
        .w_stride = ws,
        .y_stride = ys,
        .flags = flags,
        .split_k = 1U,
    };

    /* Bias is optional. Keep masked reads of the two prompt shaders inside a
     * valid F32 allocation on software Vulkan subgroup implementations. */
    if (!args.bias &&
        (active_pipe_id == PIPE_GEMV_ROWS_F32 || active_pipe_id == PIPE_GEMM_SHORT_F32)) {
        args.bias = args.w;
    }

    uint32_t gx = 1U, gy = 1U, gz = 1U;
    if (active_pipe_id == PIPE_GEMV_ROWS_F32) {
        gx = velri_div_ceil_u32(m, warps_per_wg);
        gy = velri_div_ceil_u32(rows, 4U);
    } else if (active_pipe_id == PIPE_GEMV_W8A8) {
        gx = velri_div_ceil_u32(m, 2U * warps_per_wg);
        gy = rows;
    } else if (active_pipe_id == PIPE_GEMV_F32 || active_pipe_id == PIPE_GEMV_F16 ||
               active_pipe_id == PIPE_GEMV_BF16) {
        gx = velri_div_ceil_u32(m, warps_per_wg);
        gy = rows;
    } else if (active_pipe_id == PIPE_GEMM_SHORT_W8A8) {
        gx = m / 32U;
        gy = rows / 64U;
    } else if (active_pipe_id == PIPE_GEMM_COOPMAT_W8A8_128x64) {
        gx = velri_div_ceil_u32(m, 64U);
        gy = velri_div_ceil_u32(rows, 128U);
    } else if (active_pipe_id == PIPE_GEMM_F32_128x256) {
        gx = velri_div_ceil_u32(m, 256U);
        gy = velri_div_ceil_u32(rows, 128U);
    } else if (active_pipe_id == PIPE_GEMM_F32 || active_pipe_id == PIPE_GEMM_COOPMAT_F16 ||
               active_pipe_id == PIPE_GEMM_COOPMAT_BF16) {
        gx = velri_div_ceil_u32(m, 128U);
        gy = velri_div_ceil_u32(rows, 64U);
    } else if (active_pipe_id == PIPE_GEMM_SHORT_F32 || active_pipe_id == PIPE_GEMM_F32_AS_F16 ||
               active_pipe_id == PIPE_GEMM_COOPMAT_F16_64 ||
               active_pipe_id == PIPE_GEMM_COOPMAT_BF16_64 ||
               active_pipe_id == PIPE_GEMM_COOPMAT_W8A8_64 ||
               active_pipe_id == PIPE_GEMM_COOPMAT_W8A8_64_K128) {
        gx = velri_div_ceil_u32(m, 64U);
        gy = velri_div_ceil_u32(rows, 64U);
    } else {
        gx = velri_div_ceil_u32(m, 128U);
        gy = velri_div_ceil_u32(rows, 128U);
    }

    out->num_stages = 1U;
    const bool short_tile = active_pipe_id == PIPE_GEMM_SHORT_F32;
    uint32_t sk = 1U;
    int reduce_id = -1;
    if (w8a8_k128_selected && w8a8_sk > 1U) {
        sk = w8a8_sk;
        reduce_id = PIPE_SPLITK_REDUCE_W8A8;
    } else if (allow_splitk && (active_pipe_id == PIPE_GEMM_F32 || short_tile) &&
               plan->split_k > 1U && plan->reduce_pipe_id >= 0) {
        sk = short_tile
                 ? velri_vk_choose_split_k(rows, m, k, 64U, 64U, VK_SHORT_GEMM_TARGET_WGS, 16U)
                 : velri_vk_choose_split_k(rows, m, k, 64U, 128U, VK_TARGET_WGS, 16U);
        if (sk > plan->split_k) {
            sk = plan->split_k;
        }
        reduce_id = plan->reduce_pipe_id;
    }
    if (sk > 1U && reduce_id >= 0) {
        uint32_t part_stride = 0U;
        size_t need_bytes = 0U;
        if (velri_vk_splitk_layout(sk, rows, m, &part_stride, &need_bytes)) {
            VkPipeline reduce_pipe =
                (dev->splitk_buf && dev->splitk_buf->size >= need_bytes)
                    ? velri_vk_get_pipe_locked(dev, reduce_id)
                    : VK_NULL_HANDLE;
            if (reduce_pipe != VK_NULL_HANDLE) {
                uint64_t total_u4 = (uint64_t)rows * (uint64_t)(part_stride >> 2U);
                uint64_t rgx = (total_u4 + 255ULL) / 256ULL;
                if (rgx == 0ULL || rgx > dev->max_wg_count[0]) {
                    return VELRI_ERR_OVERFLOW;
                }
                args.y = (uint64_t)dev->splitk_buf->bda;
                args.y_stride = part_stride;
                args.split_k = sk;
                gz = sk;

                vk_split_k_reduce_args red = {
                    .partials = (uint64_t)dev->splitk_buf->bda,
                    .bias = args.bias,
                    .x_scale = args.x_scale,
                    .w_scale = args.w_scale,
                    .y = ob[0],
                    .rows = rows,
                    .m = m,
                    .part_stride_u4 = part_stride >> 2U,
                    .y_stride = ys,
                    .split_k = sk,
                    .flags = flags,
                };
                set_dispatch_stage(&out->stages[1], reduce_pipe, &red, sizeof(red), (uint32_t)rgx,
                                   1U, 1U);
                out->num_stages = 2U;
                out->splitk_kind = VK_SPLITK_GEMM;
                out->splitk_bytes = need_bytes;
            }
        }
    }
    set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, gy, gz);
    return VELRI_OK;
}

static velri_status encode_norm_rope_op(const velri_backend_device *dev,
                                        const velri_submit_item *item, VkPipeline pipe0,
                                        const uint64_t *ib, const uint64_t *ob,
                                        uint64_t step_params_bda, vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_RMSNORM: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        bool has_w = (op->num_inputs > 1U && op->input_present[1]);
        vk_rms_norm_args args = {
            .x = ib[0],
            .w = has_w ? ib[1] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .dim = (uint32_t)op->inputs[0].dims[1],
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .eps = op->raw.attr.rmsnorm.eps,
            .has_weight = has_w ? 1U : 0U,
            .unit_offset = op->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), args.rows, 1U, 1U);
        break;
    }
    case VELRI_OP_LAYERNORM: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        bool has_w = (op->num_inputs > 1U && op->input_present[1]);
        bool has_b = (op->num_inputs > 2U && op->input_present[2]);
        vk_layer_norm_args args = {
            .x = ib[0],
            .w = has_w ? ib[1] : 0ULL,
            .b = has_b ? ib[2] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .dim = (uint32_t)op->inputs[0].dims[1],
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .eps = op->raw.attr.layernorm.eps,
            .has_weight = has_w ? 1U : 0U,
            .has_bias = has_b ? 1U : 0U,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), args.rows, 1U, 1U);
        break;
    }
    case VELRI_OP_ROPE: {
        uint32_t pos = 0U, nt = 0U;
        st = velri_op_resolve_rope_step(op, item->params, &nt, &pos);
        if (st != VELRI_OK) {
            return st;
        }
        uint32_t nh = (uint32_t)op->inputs[0].dims[1];
        uint32_t hd = (uint32_t)op->inputs[0].dims[2];
        uint32_t rd = (uint32_t)op->raw.attr.rope.rotary_dim;
        uint32_t tsx = (uint32_t)op->inputs[0].strides[0];
        uint32_t hsx = (uint32_t)op->inputs[0].strides[1];
        uint32_t tsy = (uint32_t)op->outputs[0].strides[0];
        uint32_t hsy = (uint32_t)op->outputs[0].strides[1];
        uint32_t v_elems = (op->inputs[0].dtype == VELRI_DTYPE_F32) ? 4U : 8U;
        uint32_t half_rot = rd >> 1U;
        bool flat_fast =
            (op->raw.attr.rope.mode == VELRI_ROPE_HALF) && (rd == hd) && (half_rot > 0U) &&
            ((half_rot & (v_elems - 1U)) == 0U) && ((tsx & (v_elems - 1U)) == 0U) &&
            ((hsx & (v_elems - 1U)) == 0U) && ((tsy & (v_elems - 1U)) == 0U) &&
            ((hsy & (v_elems - 1U)) == 0U) && ((half_rot & 3U) == 0U) &&
            ((ib[0] & 15ULL) == 0ULL) && ((ob[0] & 15ULL) == 0ULL) &&
            ((ib[1] & 15ULL) == 0ULL) && ((ib[2] & 15ULL) == 0ULL);
        uint64_t flat_gx = 0ULL;
        if (flat_fast) {
            uint64_t total_vec = (uint64_t)nt * (uint64_t)nh * (uint64_t)(half_rot / v_elems);
            flat_gx = (total_vec + 255ULL) / 256ULL;
            if (flat_gx == 0ULL || flat_gx > dev->max_wg_count[0]) {
                flat_fast = false;
            }
        }
        vk_rope_args args = {
            .x = ib[0],
            .cos_tbl = ib[1],
            .sin_tbl = ib[2],
            .y = ob[0],
            .step_params = step_params_bda,
            .n_tokens = nt,
            .n_heads = nh,
            .head_dim = hd,
            .rotary_dim = rd,
            .pos_offset = pos,
            .tok_sx = tsx,
            .head_sx = hsx,
            .tok_sy = tsy,
            .head_sy = hsy,
            .mode = (uint32_t)op->raw.attr.rope.mode | (flat_fast ? 2U : 0U),
        };
        uint32_t gx = flat_fast ? (uint32_t)flat_gx : velri_div_ceil_u32(nh, 8U);
        uint32_t gy = flat_fast ? 1U : nt;
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, gy, 1U);
        break;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_batched_matmul_op(const velri_submit_item *item, VkPipeline pipe0,
                                             const uint64_t *ib, const uint64_t *ob,
                                             vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    velri_status st = VELRI_OK;
    uint32_t nh = op->raw.attr.batched_matmul.n_heads;
    uint32_t ng = op->raw.attr.batched_matmul.n_groups;
    uint32_t in_dim = op->raw.attr.batched_matmul.in_dim;
    uint32_t out_dim = op->raw.attr.batched_matmul.out_dim;
    float sc =
        (op->raw.attr.batched_matmul.scale != 0.0f) ? op->raw.attr.batched_matmul.scale : 1.0f;
    switch (op->raw.attr.batched_matmul.layout) {
    case VELRI_BMM_PACKED_2D: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        bool has_bias = (op->num_inputs >= 3U && op->input_present[2]);
        vk_batched_linear_args args = {
            .x = ib[0],
            .w = ib[1],
            .bias = has_bias ? ib[2] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .n_heads = nh,
            .n_groups = ng,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .w_stride = (uint32_t)op->inputs[1].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .flags = has_bias ? VELRI_EP_FLAG_BIAS : 0U,
            .scale = sc,
        };
        uint32_t gx = op->raw.attr.batched_matmul.b_transposed ? velri_div_ceil_u32(out_dim, 256U)
                                                               : velri_div_ceil_u32(out_dim, 4U);
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, rows, nh);
        break;
    }
    case VELRI_BMM_SEQ_NT: {
        uint32_t active_t = 0U, cols = out_dim;
        if (op->raw.attr.batched_matmul.dynamic_kv) {
            st = velri_op_resolve_kv_window(op, item->params, op->inputs[1].dims[1], &active_t,
                                            nullptr, &cols);
        } else {
            st = velri_op_active_rows(op, item->params, &active_t);
        }
        if (st != VELRI_OK) {
            return st;
        }
        vk_bmm_seq_args args = {
            .a = ib[0],
            .b = ib[1],
            .y = ob[0],
            .rows = active_t,
            .n_heads = nh,
            .n_groups = ng,
            .inner_dim = in_dim,
            .out_dim = cols,
            .a_t_stride = (uint32_t)op->inputs[0].strides[0],
            .a_h_stride = in_dim,
            .b_h_stride = (uint32_t)op->inputs[1].strides[0],
            .b_r_stride = (uint32_t)op->inputs[1].strides[1],
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_h_stride = (uint32_t)op->outputs[0].strides[1],
            .scale = sc,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args),
                           velri_div_ceil_u32(cols, 4U), active_t, nh);
        break;
    }
    case VELRI_BMM_SEQ_NN: {
        uint32_t active_t = 0U, inner = in_dim;
        if (op->raw.attr.batched_matmul.dynamic_kv) {
            st = velri_op_resolve_kv_window(op, item->params, op->inputs[1].dims[1], &active_t,
                                            nullptr, &inner);
        } else {
            st = velri_op_active_rows(op, item->params, &active_t);
        }
        if (st != VELRI_OK) {
            return st;
        }
        vk_bmm_seq_args args = {
            .a = ib[0],
            .b = ib[1],
            .y = ob[0],
            .rows = active_t,
            .n_heads = nh,
            .n_groups = ng,
            .inner_dim = inner,
            .out_dim = out_dim,
            .a_t_stride = (uint32_t)op->inputs[0].strides[0],
            .a_h_stride = (uint32_t)op->inputs[0].strides[1],
            .b_h_stride = (uint32_t)op->inputs[1].strides[0],
            .b_r_stride = (uint32_t)op->inputs[1].strides[1],
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_h_stride = out_dim,
            .scale = sc,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args),
                           velri_div_ceil_u32(out_dim, 256U), active_t, nh);
        break;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_elementwise_misc_op(const velri_submit_item *item, VkPipeline pipe0,
                                               const uint64_t *ib, const uint64_t *ob,
                                               uint64_t step_params_bda,
                                               vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_ACTIVATION: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) {
            return st;
        }
        vk_activation_args args = {
            .x = ib[0],
            .y = ob[0],
            .count = count,
            .clamp_limit = op->raw.attr.activation.clamp_limit,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), grid_x_vec4_256(count), 1U,
                           1U);
        break;
    }
    case VELRI_OP_VEC_AXPBY: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) {
            return st;
        }
        bool has_b = (op->num_inputs > 1U && op->input_present[1]) &&
                     (op->raw.attr.axpby.beta != 0.0f);
        vk_vec_axpby_args args = {
            .a = ib[0],
            .b = has_b ? ib[1] : 0ULL,
            .y = ob[0],
            .count = count,
            .alpha = op->raw.attr.axpby.alpha,
            .beta = op->raw.attr.axpby.beta,
            .has_b = has_b ? 1U : 0U,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), grid_x_vec4_256(count), 1U,
                           1U);
        break;
    }
    case VELRI_OP_VEC_MUL: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) {
            return st;
        }
        vk_vec_mul_args args = {.a = ib[0], .b = ib[1], .y = ob[0], .count = count, .pad = 0U};
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), grid_x_vec4_256(count), 1U,
                           1U);
        break;
    }
    case VELRI_OP_SOFTMAX: {
        if (op->inputs[0].rank == 3U) {
            uint32_t active_t = 0U, kv_end = 0U;
            if (op->raw.attr.softmax.dynamic_kv) {
                st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2], &active_t,
                                                nullptr, &kv_end);
            } else {
                st = velri_op_active_rows(op, item->params, &active_t);
                kv_end = (uint32_t)op->inputs[0].dims[2];
            }
            if (st != VELRI_OK) {
                return st;
            }
            uint32_t nh = (uint32_t)op->inputs[0].dims[1];
            vk_softmax_args args = {
                .x = ib[0],
                .y = ob[0],
                .rows = nh,
                .cols = kv_end,
                .x_stride = (uint32_t)op->inputs[0].strides[1],
                .y_stride = (uint32_t)op->outputs[0].strides[1],
                .t_count = active_t,
                .x_t_stride = (uint32_t)op->inputs[0].strides[0],
                .y_t_stride = (uint32_t)op->outputs[0].strides[0],
                .pad = 0U,
            };
            set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), nh, active_t, 1U);
        } else {
            uint32_t rows = 0U;
            st = velri_op_active_rows(op, item->params, &rows);
            if (st != VELRI_OK) {
                return st;
            }
            vk_softmax_args args = {
                .x = ib[0],
                .y = ob[0],
                .rows = rows,
                .cols = (uint32_t)op->inputs[0].dims[1],
                .x_stride = (uint32_t)op->inputs[0].strides[0],
                .y_stride = (uint32_t)op->outputs[0].strides[0],
                .t_count = 1U,
                .x_t_stride = 0U,
                .y_t_stride = 0U,
                .pad = 0U,
            };
            set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), args.rows, 1U, 1U);
        }
        break;
    }
    case VELRI_OP_MASK: {
        uint32_t active_t = 0U, kv_pos = 0U, kv_end = 0U;
        st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2], &active_t,
                                        &kv_pos, &kv_end);
        if (st != VELRI_OK) {
            return st;
        }
        uint32_t nh = (uint32_t)op->inputs[0].dims[1];
        vk_mask_args args = {
            .x = ib[0],
            .y = ob[0],
            .active_t = active_t,
            .n_heads = nh,
            .kv_end = kv_end,
            .kv_pos = kv_pos,
            .sliding_window = op->raw.attr.mask.sliding_window,
            .causal = op->raw.attr.mask.causal ? 1U : 0U,
            .x_t_stride = (uint32_t)op->inputs[0].strides[0],
            .x_h_stride = (uint32_t)op->inputs[0].strides[1],
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_h_stride = (uint32_t)op->outputs[0].strides[1],
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args),
                           velri_div_ceil_u32(kv_end, 256U), nh, active_t);
        break;
    }
    case VELRI_OP_QUANTIZE_ROW: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        vk_quantize_row_args args = {
            .x = ib[0],
            .x_i8 = ob[0],
            .scale_out = ob[1],
            .rows = rows,
            .k = (uint32_t)op->inputs[0].dims[1],
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .xi8_stride = (uint32_t)op->outputs[0].strides[0],
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), args.rows, 1U, 1U);
        break;
    }
    case VELRI_OP_GATHER: {
        uint32_t rows = 0U, pos_off = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        bool has_ids = velri_op_gather_has_indices(op);
        if (!has_ids) {
            st = velri_op_resolve_pos_offset(op->raw.attr.gather.pos_offset, item->params,
                                             &pos_off);
            if (st != VELRI_OK) {
                return st;
            }
        }
        uint32_t dim = (uint32_t)op->outputs[0].dims[1];
        vk_embedding_args args = {
            .table = ib[0],
            .ids = has_ids ? ib[1] : 0ULL,
            .y = ob[0],
            .step_params = has_ids ? 0ULL : step_params_bda,
            .rows = rows,
            .dim = dim,
            .vocab = (uint32_t)op->inputs[0].dims[0],
            .table_stride = (uint32_t)op->inputs[0].strides[0],
            .out_stride = (uint32_t)op->outputs[0].strides[0],
            .pos_offset = pos_off,
            .has_ids = has_ids ? 1U : 0U,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), grid_x_vec4_256(dim), rows,
                           1U);
        break;
    }
    case VELRI_OP_SLICE_READ: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) {
            return st;
        }
        size_t roff = op->raw.attr.slice_read.row_offset;
        if (roff >= (size_t)rows) {
            return VELRI_ERR_INVALID;
        }
        uint32_t src_row = op->raw.attr.slice_read.from_end ? (rows - 1U - (uint32_t)roff)
                                                            : (uint32_t)roff;
        uint32_t dim = (uint32_t)op->inputs[0].dims[1];
        vk_copy_last_row_args args = {
            .x = ib[0],
            .y = ob[0],
            .src_row = src_row,
            .dim = dim,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), grid_x_vec4_256(dim), 1U,
                           1U);
        break;
    }
    case VELRI_OP_SLICE_WRITE: {
        uint32_t active_t = 0U, kv_pos = 0U;
        st = velri_op_resolve_kv_window(op, item->params, op->outputs[0].dims[1], &active_t,
                                        &kv_pos, nullptr);
        if (st != VELRI_OK) {
            return st;
        }
        uint32_t nkvh = (uint32_t)op->outputs[0].dims[0];
        uint32_t max_ctx = (uint32_t)op->outputs[0].dims[1];
        uint32_t d = (uint32_t)op->outputs[0].dims[2];
        vk_kv_append_args args = {
            .k_in = ib[0],
            .v_in = ib[0],
            .k_cache = ob[0],
            .v_cache = ob[0],
            .step_params = step_params_bda,
            .rows = active_t,
            .n_kv_heads = nkvh,
            .d_k = d,
            .d_v = d,
            .max_ctx = max_ctx,
            .kv_pos = kv_pos,
            .k_stride = (uint32_t)op->inputs[0].strides[0],
            .v_stride = (uint32_t)op->inputs[0].strides[0],
            .k_head_stride = (uint32_t)op->outputs[0].strides[0],
            .k_row_stride = (uint32_t)op->outputs[0].strides[1],
            .v_head_stride = (uint32_t)op->outputs[0].strides[0],
            .v_row_stride = (uint32_t)op->outputs[0].strides[1],
            .same_kv_cache = 1U,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args),
                           velri_div_ceil_u32(nkvh * d, 256U), active_t, 1U);
        break;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_fwht_op_locked(velri_backend_device *dev,
                                          const velri_submit_item *item,
                                          const struct velri_prepared_op *plan,
                                          const uint64_t *ib, const uint64_t *ob,
                                          vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) {
        return st;
    }
    uint32_t suh_mode = velri_op_fwht_suh_mode(op);
    uint32_t bs = (uint32_t)op->raw.attr.fwht.block_size;
    uint32_t x_cols = (uint32_t)op->inputs[0].dims[1];
    uint32_t y_cols = (uint32_t)op->outputs[0].dims[1];

    VkPipeline pipe0 = velri_vk_get_pipe_locked(dev, plan->pipe_id);
    if (!pipe0) {
        return VELRI_ERR_UNSUPPORTED;
    }

    if (plan->pipe_id == PIPE_FWHT_F32) {
        vk_fwht_args args = {
            .x = ib[0],
            .suh = (suh_mode != VELRI_FWHT_SUH_NONE) ? ib[1] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .cols = x_cols,
            .block_size = bs,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .suh_mode = suh_mode,
            .inv_sqrt_b = 1.0f / sqrtf((float)bs),
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args),
                           velri_div_ceil_u32(args.cols, 1024U), args.rows, 1U);
        out->num_stages = 1U;
        return VELRI_OK;
    }

    uint32_t base_flags = op->raw.attr.fwht.inverse ? 1U : 0U;
    if (bs >= 1U) {
        vk_ortho_dct_fwht_args args = {
            .x = ib[0],
            .suh = (suh_mode != VELRI_FWHT_SUH_NONE) ? ib[1] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .x_cols = x_cols,
            .y_cols = y_cols,
            .p2 = 0U,
            .q = 1U,
            .b_stride = 1U,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .suh_mode = suh_mode,
            .flags = base_flags | 2U,
            .block_size = bs,
            .inv_sqrt = (bs > 1U) ? (1.0f / sqrtf((float)bs)) : 1.0f,
            .pad = 0U,
        };
        uint32_t gx = (bs == 1U) ? velri_div_ceil_u32(y_cols, 256U) : (y_cols / bs);
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, rows, 1U);
        out->num_stages = 1U;
        return VELRI_OK;
    }

    uint32_t p2 = y_cols & (~y_cols + 1U);
    uint32_t q = y_cols / p2;
    if (p2 <= 4096U) {
        vk_ortho_dct_fwht_args args = {
            .x = ib[0],
            .suh = (suh_mode != VELRI_FWHT_SUH_NONE) ? ib[1] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .x_cols = x_cols,
            .y_cols = y_cols,
            .p2 = p2,
            .q = q,
            .b_stride = 1U,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .suh_mode = suh_mode,
            .flags = base_flags,
            .block_size = 0U,
            .inv_sqrt = 1.0f / sqrtf((float)p2),
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), q, rows, 1U);
        out->num_stages = 1U;
        return VELRI_OK;
    }

    VkPipeline pipe1 = velri_vk_get_pipe_locked(dev, PIPE_ORTHO_HADAMARD_STRIDED_F32);
    if (!pipe1) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t b1 = 0U, b2 = 0U;
    velri_vk_factor_large_p2(p2, &b1, &b2);
    vk_ortho_dct_fwht_args s0 = {
        .x = ib[0],
        .suh = (suh_mode != VELRI_FWHT_SUH_NONE) ? ib[1] : 0ULL,
        .y = ob[0],
        .rows = rows,
        .x_cols = x_cols,
        .y_cols = y_cols,
        .p2 = b2,
        .q = q,
        .b_stride = b1,
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .suh_mode = suh_mode,
        .flags = base_flags | 4U, /* defer post-suh until stage 1 */
        .block_size = 0U,
        .inv_sqrt = 1.0f / sqrtf((float)b2),
        .pad = 0U,
    };
    vk_ortho_dct_fwht_args s1 = s0;
    s1.p2 = b1;
    s1.b_stride = b2;
    s1.flags = base_flags;
    s1.inv_sqrt = 1.0f / sqrtf((float)b1);

    set_dispatch_stage(&out->stages[0], pipe0, &s0, sizeof(s0), b1 * q, rows, 1U);
    set_dispatch_stage(&out->stages[1], pipe1, &s1, sizeof(s1), b2 * q, rows, 1U);
    out->num_stages = 2U;
    return VELRI_OK;
}

velri_status velri_vk_encode_item_locked(velri_backend_device *dev, const velri_submit_item *item,
                                         uint64_t step_params_bda, bool allow_splitk,
                                         uint32_t force_splitkv, vk_encoded_dispatch *out) {
    memset(out, 0, sizeof(*out));
    if (!velri_submit_item_header_valid(item)) {
        return VELRI_ERR_INVALID;
    }
    uint64_t ib[VELRI_OP_MAX_INPUTS] = {0};
    uint64_t ob[VELRI_OP_MAX_OUTPUTS] = {0};
    for (uint32_t i = 0U; i < item->num_inputs; ++i) {
        if (velri_submit_item_input_present(item, i) &&
            (!item->inputs || !binding_bda(&item->inputs[i], &ib[i]))) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t o = 0U; o < item->num_outputs; ++o) {
        if (!item->outputs || !binding_bda(&item->outputs[o], &ob[o])) {
            return VELRI_ERR_INVALID;
        }
    }

    velri_status st = VELRI_OK;
    if (item->region) {
        st = encode_sdpa_region_locked(dev, item, ib, ob, step_params_bda, allow_splitk,
                                       force_splitkv, out);
    } else {
        const velri_resolved_op *op = item->op;
        struct velri_prepared_op plan;
        if (item->prepared) {
            plan = *item->prepared;
        } else {
            st = velri_op_validate(op);
            if (st != VELRI_OK) {
                return st;
            }
            st = velri_vk_resolve_op_pipes(dev, op, &plan);
            if (st != VELRI_OK) {
                return st;
            }
        }
        if (op->kind == VELRI_OP_CUSTOM) {
            st = encode_custom_op_locked(dev, item, ib, ob, allow_splitk, out);
        } else if (op->kind == VELRI_OP_LINEAR) {
            st = encode_linear_op_locked(dev, item, &plan, ib, ob, allow_splitk, out);
        } else if (op->kind == VELRI_OP_FWHT) {
            st = encode_fwht_op_locked(dev, item, &plan, ib, ob, out);
        } else {
            VkPipeline pipe0 = velri_vk_get_pipe_locked(dev, plan.pipe_id);
            if (!pipe0) {
                return VELRI_ERR_UNSUPPORTED;
            }
            switch (op->kind) {
            case VELRI_OP_RMSNORM:
            case VELRI_OP_LAYERNORM:
            case VELRI_OP_ROPE:
                st = encode_norm_rope_op(dev, item, pipe0, ib, ob, step_params_bda, out);
                break;
            case VELRI_OP_BATCHED_MATMUL:
                st = encode_batched_matmul_op(item, pipe0, ib, ob, out);
                break;
            default:
                st = encode_elementwise_misc_op(item, pipe0, ib, ob, step_params_bda, out);
                break;
            }
        }
    }
    if (st != VELRI_OK) {
        return st;
    }

    for (uint32_t s = 0U; s < out->num_stages; ++s) {
        const vk_dispatch_stage *ds = &out->stages[s];
        if (!grid_fits(dev, ds->gx, ds->gy, ds->gz)) {
            return VELRI_ERR_OVERFLOW;
        }
    }
    return VELRI_OK;
}

velri_status velri_vk_ensure_enc_scratch_locked(velri_backend_device *dev, uint32_t count) {
    if (count <= dev->enc_scratch_cap) {
        return VELRI_OK;
    }
    uint32_t new_cap = dev->enc_scratch_cap ? dev->enc_scratch_cap : VK_ENC_SCRATCH_INIT_CAP;
    while (new_cap < count) {
        if (new_cap > UINT32_MAX / 2U) {
            new_cap = count;
            break;
        }
        new_cap *= 2U;
    }
    vk_encoded_dispatch *nb =
        (vk_encoded_dispatch *)realloc(dev->enc_scratch, (size_t)new_cap * sizeof(*nb));
    if (!nb) {
        return VELRI_ERR_NOMEM;
    }
    dev->enc_scratch = nb;
    dev->enc_scratch_cap = new_cap;
    return VELRI_OK;
}

/* If another fused projection already appends K/V, its first stage is a different pipeline.
 * The following sliced attention then reads the cache without writing the token a second time. */
static bool combine_sliced_append(const velri_backend_device *dev, const vk_encoded_dispatch *enc,
                                  vk_dispatch_stage *stage) {
    if (enc->num_stages != 2U || enc->stages[1].gy == 1U) {
        return false;
    }
    bool f32_pair = enc->stages[0].pipe == dev->pipes[PIPE_KV_APPEND_F32] &&
                    enc->stages[1].pipe == dev->pipes[PIPE_ATTENTION_DECODE_F32];
    bool f16_pair = enc->stages[0].pipe == dev->pipes[PIPE_KV_APPEND_F16KV] &&
                    enc->stages[1].pipe == dev->pipes[PIPE_ATTENTION_DECODE_F16KV];
    if (!f32_pair && !f16_pair) {
        return false;
    }
    vk_kv_append_args append;
    vk_attention_args attention;
    memcpy(&append, enc->stages[0].pc, sizeof(append));
    memcpy(&attention, enc->stages[1].pc, sizeof(attention));
    if (!attention.causal) {
        return false;
    }
    attention.k_new = append.k_in;
    attention.v_new = append.v_in;
    *stage = enc->stages[1];
    memcpy(stage->pc, &attention, sizeof(attention));
    return true;
}

static void record_dispatch_stage(velri_backend_device *dev, VkCommandBuffer cmd,
                                  const vk_dispatch_stage *ds) {
    dev->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ds->pipe);
    if (ds->pc_size > 0U) {
        dev->vkCmdPushConstants(cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                                ds->pc_size, ds->pc);
    }
    dev->vkCmdDispatch(cmd, ds->gx, ds->gy, ds->gz);
}

static size_t align256_size(size_t n) { return (n + 255U) & ~(size_t)255U; }

void velri_vk_record_encoded_batch(velri_backend_device *dev, VkCommandBuffer cmd,
                                   const velri_submit_item *items, const vk_encoded_dispatch *enc,
                                   uint32_t count) {
    bool previous_fused = false;
    bool any_dispatched = false;
    bool splitk_dirty = false;
    for (uint32_t i = 0U; i < count; ++i) {
        vk_encoded_dispatch combined;
        const uint32_t consumed = velri_vk_fuse_decode(dev, &items[i], &enc[i], count - i, &combined);
        const vk_encoded_dispatch *active = consumed ? &combined : &enc[i];

        /* Wave-schedule parallel independent ops (e.g., Q/K/V) that include Split-K GEMMs:
         * give each Split-K op a disjoint slice of splitk_buf so all Stage-0 GEMMs run concurrently
         * behind a single barrier before all Stage-1 reductions run concurrently. */
        if (!consumed && i + 1U < count && items[i + 1U].no_barrier_before && dev->splitk_buf &&
            ((active->splitk_kind == VK_SPLITK_NONE && active->num_stages == 1U) ||
             (active->splitk_kind == VK_SPLITK_GEMM && active->num_stages == 2U))) {
            size_t total_sk =
                (active->splitk_kind == VK_SPLITK_GEMM) ? align256_size(active->splitk_bytes) : 0U;
            uint32_t sk_count = (active->splitk_kind == VK_SPLITK_GEMM) ? 1U : 0U;
            uint32_t end = i + 1U;
            while (end < count && items[end].no_barrier_before) {
                const vk_encoded_dispatch *ek = &enc[end];
                if (ek->splitk_kind == VK_SPLITK_GEMM && ek->num_stages == 2U) {
                    size_t step = align256_size(ek->splitk_bytes);
                    if (step > dev->splitk_buf->size - total_sk) break;
                    total_sk += step;
                    sk_count++;
                    end++;
                } else if (ek->splitk_kind == VK_SPLITK_NONE && ek->num_stages == 1U) {
                    vk_encoded_dispatch probe;
                    if (velri_vk_fuse_decode(dev, &items[end], ek, count - end, &probe) != 0U) break;
                    end++;
                } else {
                    break;
                }
            }
            if (sk_count > 0U && end > i + 1U) {
                if (any_dispatched && (previous_fused || !items[i].no_barrier_before || splitk_dirty)) {
                    velri_vk_record_compute_barrier(dev, cmd);
                    splitk_dirty = false;
                }
                size_t sk_off = 0U;
                for (uint32_t k = i; k < end; ++k) {
                    if (enc[k].splitk_kind == VK_SPLITK_GEMM) {
                        vk_dispatch_stage st0 = enc[k].stages[0];
                        vk_linear_args la;
                        memcpy(&la, st0.pc, sizeof(la));
                        la.y += (uint64_t)sk_off;
                        memcpy(st0.pc, &la, sizeof(la));
                        record_dispatch_stage(dev, cmd, &st0);
                        sk_off += align256_size(enc[k].splitk_bytes);
                    } else {
                        record_dispatch_stage(dev, cmd, &enc[k].stages[0]);
                    }
                }
                velri_vk_record_compute_barrier(dev, cmd);
                sk_off = 0U;
                for (uint32_t k = i; k < end; ++k) {
                    if (enc[k].splitk_kind == VK_SPLITK_GEMM) {
                        vk_dispatch_stage st1 = enc[k].stages[1];
                        vk_split_k_reduce_args ra;
                        memcpy(&ra, st1.pc, sizeof(ra));
                        ra.partials += (uint64_t)sk_off;
                        memcpy(st1.pc, &ra, sizeof(ra));
                        record_dispatch_stage(dev, cmd, &st1);
                        sk_off += align256_size(enc[k].splitk_bytes);
                    }
                }
                any_dispatched = true;
                previous_fused = false;
                splitk_dirty = true;
                i = end - 1U;
                continue;
            }
        }

        bool item_uses_sk = (active->splitk_kind != VK_SPLITK_NONE);
        vk_dispatch_stage sliced;
        bool inline_append = combine_sliced_append(dev, active, &sliced);
        uint32_t stages = inline_append ? 1U : active->num_stages;
        for (uint32_t s = 0U; s < stages; ++s) {
            const vk_dispatch_stage *ds = inline_append ? &sliced : &active->stages[s];
            bool need_bar = false;
            if (s > 0U) {
                need_bar = true;
            } else if (any_dispatched) {
                if (consumed || previous_fused || !items[i].no_barrier_before || (item_uses_sk && splitk_dirty)) {
                    need_bar = true;
                }
            }
            if (need_bar) {
                velri_vk_record_compute_barrier(dev, cmd);
                splitk_dirty = false;
            }
            record_dispatch_stage(dev, cmd, ds);
            any_dispatched = true;
        }
        previous_fused = consumed != 0U;
        if (consumed) {
            i += consumed - 1U;
        }
        if (item_uses_sk) {
            splitk_dirty = true;
        }
    }
}

/* ---- 5. Execution Backend Contract ---- */

velri_status velri_vk_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, velri_completion **out_completion) {
    if (!out_completion) {
        return VELRI_ERR_INVALID;
    }
    *out_completion = nullptr;
    if (!dev || !items || count == 0U) {
        return VELRI_ERR_INVALID;
    }

    velri_os_mutex_lock(dev->mtx);

    velri_status st = velri_vk_ensure_enc_scratch_locked(dev, count);
    if (st != VELRI_OK) {
        velri_os_mutex_unlock(dev->mtx);
        return st;
    }
    vk_encoded_dispatch *enc = dev->enc_scratch;
    bool batch_uses_splitk = false;

    /* Validate and encode every item before touching GPU state (pre-accept safety). */
    for (uint32_t i = 0U; i < count; ++i) {
        st = velri_vk_encode_item_locked(dev, &items[i], 0ULL, true, 0U, &enc[i]);
        if (st != VELRI_OK) {
            velri_os_mutex_unlock(dev->mtx);
            return st;
        }
        if (enc[i].splitk_kind != VK_SPLITK_NONE) {
            batch_uses_splitk = true;
        }
    }

    /* Acquire a free ring slot (and split-K/split-KV exclusivity if needed). */
    struct velri_completion *slot = nullptr;
    bool waited = false;
    for (;;) {
        if (!batch_uses_splitk || !dev->splitk_busy) {
            for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
                if (!dev->ring[i].in_use) {
                    slot = &dev->ring[i];
                    break;
                }
            }
            if (slot) {
                break;
            }
        }
        waited = true;
        velri_os_cond_wait(dev->slot_cv, dev->mtx);
    }
    slot->in_use = true;
    slot->uses_splitk = batch_uses_splitk;
    slot->is_captured_graph = false;
    slot->waited = false;
    if (batch_uses_splitk) {
        dev->splitk_busy = true;
    }

    /*
     * If we slept in `cond_wait`, another thread may have overwritten `dev->enc_scratch`
     * or resized `dev->splitk_buf`. Now that we hold `dev->mtx` exclusively (plus
     * `dev->splitk_busy` if needed), re-encode cleanly before recording the command buffer.
     */
    if (waited) {
        st = velri_vk_ensure_enc_scratch_locked(dev, count);
        if (st == VELRI_OK) {
            enc = dev->enc_scratch;
            for (uint32_t i = 0U; i < count; ++i) {
                st = velri_vk_encode_item_locked(dev, &items[i], 0ULL, batch_uses_splitk, 0U,
                                                 &enc[i]);
                if (st != VELRI_OK) {
                    break;
                }
            }
        }
        if (st != VELRI_OK) {
            velri_vk_release_completion_locked(dev, slot);
            velri_os_mutex_unlock(dev->mtx);
            return st;
        }
    } else {
        enc = dev->enc_scratch;
    }

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    st = VELRI_OK;
    if (dev->vkResetCommandBuffer(slot->cmd, 0U) != VK_SUCCESS ||
        dev->vkBeginCommandBuffer(slot->cmd, &bi) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
    } else {
        velri_vk_record_encoded_batch(dev, slot->cmd, items, enc, count);
        if (dev->vkEndCommandBuffer(slot->cmd) != VK_SUCCESS ||
            dev->vkResetFences(dev->device, 1U, &slot->fence) != VK_SUCCESS) {
            st = VELRI_ERR_EXEC;
        } else {
            st = velri_vk_flush_uploads_locked(dev, false);
            if (st == VELRI_OK) {
                VkSubmitInfo si = {
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .commandBufferCount = 1U,
                    .pCommandBuffers = &slot->cmd,
                };
                if (dev->vkQueueSubmit(dev->queue, 1U, &si, slot->fence) != VK_SUCCESS) {
                    st = VELRI_ERR_EXEC;
                }
            }
        }
    }

    if (st != VELRI_OK) {
        velri_vk_release_completion_locked(dev, slot);
        velri_os_mutex_unlock(dev->mtx);
        return st;
    }

    *out_completion = slot;
    velri_os_mutex_unlock(dev->mtx);
    return VELRI_OK;
}

velri_status velri_vk_submit(velri_backend_device *dev, const velri_submit_item *item,
                             velri_completion **out_completion) {
    return velri_vk_submit_batch(dev, item, 1U, out_completion);
}

/* ---- 6. Completion Backend Contract ---- */

velri_status velri_vk_wait(velri_backend_device *dev, velri_completion *comp) {
    if (!dev || !comp) {
        return VELRI_ERR_INVALID;
    }
    /* Wait without holding `dev->mtx` so other threads can prepare/submit concurrently. */
    VkResult res = dev->vkWaitForFences(dev->device, 1U, &comp->fence, VK_TRUE, UINT64_MAX);
    if (res != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    comp->waited = true;
    return VELRI_OK;
}

void velri_vk_destroy_completion(velri_backend_device *dev, velri_completion *comp) {
    if (!dev || !comp) {
        return;
    }
    velri_os_mutex_lock(dev->mtx);
    if (comp->in_use && !comp->waited && comp->fence != VK_NULL_HANDLE) {
        VkFence fence = comp->fence;
        velri_os_mutex_unlock(dev->mtx);
        (void)dev->vkWaitForFences(dev->device, 1U, &fence, VK_TRUE, UINT64_MAX);
        velri_os_mutex_lock(dev->mtx);
    }
    velri_vk_release_completion_locked(dev, comp);
    velri_os_mutex_unlock(dev->mtx);
}
