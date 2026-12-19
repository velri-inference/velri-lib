#include "velri_vk_abi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vulkan Command Encoding (Zero pc[128] Mutation), Off-Mutex Per-Slot Parallel Batch Recording,
 * Grid-Stride 1D Clamping, Pooled Split-K Concurrency, and 2-Stage GPU Greedy Argmax.
 */

bool velri_vk_binding_bda(const velri_buffer_binding *b, uint64_t *out_bda) {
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

velri_status velri_vk_ensure_enc_scratch(vk_encoded_dispatch **buf, uint32_t *cap, uint32_t count) {
    if (count <= *cap) {
        return VELRI_OK;
    }
    uint32_t new_cap = *cap ? *cap : VK_ENC_SCRATCH_INIT_CAP;
    while (new_cap < count) {
        if (new_cap > UINT32_MAX / 2U) {
            new_cap = count;
            break;
        }
        new_cap *= 2U;
    }
    if (sizeof(vk_encoded_dispatch) > SIZE_MAX / new_cap) return VELRI_ERR_OVERFLOW;
    vk_encoded_dispatch *nb =
        (vk_encoded_dispatch *)realloc(*buf, (size_t)new_cap * sizeof(*nb));
    if (!nb) {
        return VELRI_ERR_NOMEM;
    }
    velri_vk_note_host_alloc();
    *buf = nb;
    *cap = new_cap;
    return VELRI_OK;
}

/* ---- 1. Typed Operation & Region Encoders ---- */

typedef struct {
    bool active;
    uint64_t pos_ids_bda;
    uint64_t phys_rows_bda;
    uint64_t tok_descs_bda;
    uint64_t block_table_bda;
    uint32_t block_shift;
    uint32_t block_mask;
} vk_paged_batch_bdas;

static bool stage_paged_batch_bdas(const velri_step_params *p, vk_arg_writer *args_w,
                                   vk_paged_batch_bdas *out) {
    memset(out, 0, sizeof(*out));
    if (!velri_step_is_paged_batch(p)) {
        return true;
    }
    if (!args_w || !args_w->buf) {
        return false;
    }
    const uint32_t total_t = (uint32_t)p->seq_len_override;
    const uint32_t shift = velri_u32_log2_pow2(p->kv_block_size);
    const uint32_t mask = p->kv_block_size - 1U;

    uint32_t *pos_ids = (uint32_t *)velri_vk_arg_writer_alloc(
        args_w, (size_t)total_t * sizeof(uint32_t), &out->pos_ids_bda);
    uint32_t *phys_rows = (uint32_t *)velri_vk_arg_writer_alloc(
        args_w, (size_t)total_t * sizeof(uint32_t), &out->phys_rows_bda);
    vk_paged_tok_desc *tok_descs = (vk_paged_tok_desc *)velri_vk_arg_writer_alloc(
        args_w, (size_t)total_t * sizeof(vk_paged_tok_desc), &out->tok_descs_bda);
    uint32_t *bt_dst = (uint32_t *)velri_vk_arg_writer_alloc(
        args_w, (size_t)p->block_table_len * sizeof(uint32_t), &out->block_table_bda);
    if (!pos_ids || !phys_rows || !tok_descs || !bt_dst) {
        return false;
    }
    memcpy(bt_dst, p->block_table, (size_t)p->block_table_len * sizeof(uint32_t));
    for (uint32_t b = 0U; b < p->num_seqs; ++b) {
        const velri_batch_seq_desc *sd = &p->seqs[b];
        for (uint32_t lt = 0U; lt < sd->seq_len; ++lt) {
            uint32_t t = sd->token_offset + lt;
            uint32_t lpos = sd->kv_len + lt;
            uint32_t blk_id = p->block_table[sd->block_table_off + (lpos >> shift)];
            pos_ids[t] = sd->pos_offset + lt;
            phys_rows[t] = (blk_id << shift) | (lpos & mask);
            tok_descs[t] = (vk_paged_tok_desc){
                .bt_off = sd->block_table_off,
                .kv_len_before = sd->kv_len,
                .local_t = lt,
                .seq_len = sd->seq_len,
            };
        }
    }
    out->block_shift = shift;
    out->block_mask = mask;
    out->active = true;
    return true;
}

static inline void set_opt_indirect_stage(vk_dispatch_stage *out, VkPipeline pipe, const void *pc,
                                          size_t pc_size, uint32_t gx, uint32_t gy,
                                          VkBuffer ind_buf, VkDeviceSize ind_off) {
    if (ind_buf != VK_NULL_HANDLE) {
        set_indirect_dispatch_stage(out, pipe, pc, pc_size, ind_buf, ind_off);
    } else {
        set_dispatch_stage(out, pipe, pc, pc_size, gx, gy, 1U);
    }
}

void velri_vk_fill_sdpa_kv_append_stage(const velri_backend_device *dev, VkPipeline pipe,
                                        const velri_resolved_region *reg,
                                        const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                        const uint64_t ob[3], uint64_t step_params,
                                        uint32_t same_kv, vk_dispatch_stage *out) {
    const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    const uint32_t cols =
        ((same_kv & 1U) || aa->d_k >= aa->d_v) ? (nkvh * aa->d_k) : (nkvh * aa->d_v);
    const uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(cols, 256U));
    vk_kv_append_args s1 = {
        .k_in = ib[1], .v_in = ib[2], .k_cache = ob[1], .v_cache = ob[2],
        .step_params = step_params,
        .rows = aa->active_t, .n_kv_heads = nkvh, .d_k = aa->d_k, .d_v = aa->d_v,
        .max_ctx = aa->max_ctx,
        .kv_pos = (step_params != 0ULL && (same_kv & 4U) == 0U) ? 0U : aa->kv_pos,
        .k_stride = (uint32_t)reg->inputs[1].strides[0],
        .v_stride = (uint32_t)reg->inputs[2].strides[0],
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .same_kv_cache = same_kv,
        .grid_x = gx,
    };
    set_dispatch_stage(out, pipe, &s1, sizeof(s1), gx, aa->active_t, 1U);
}

void velri_vk_fill_sdpa_attn_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                   const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                   const uint64_t ob[3], uint64_t step_params,
                                   uint32_t value_slices, uint64_t k_new, uint64_t v_new,
                                   uint32_t gx, uint32_t gy, VkBuffer ind_buf,
                                   VkDeviceSize ind_off, vk_dispatch_stage *out) {
    vk_attention_args s2 = {
        .q = ib[0], .k_cache = ob[1], .v_cache = ob[2], .y = ob[0],
        .step_params = step_params,
        .rows = aa->active_t, .n_heads = reg->raw.attr.sdpa.n_heads,
        .n_kv_heads = reg->raw.attr.sdpa.n_kv_heads, .d_k = aa->d_k, .d_v = aa->d_v,
        .max_ctx = aa->max_ctx, .kv_pos = step_params ? 0U : aa->kv_pos,
        .q_stride = (uint32_t)reg->inputs[0].strides[0],
        .o_stride = (uint32_t)reg->outputs[0].strides[0],
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .sliding_window = reg->raw.attr.sdpa.sliding_window,
        .causal = (reg->raw.attr.sdpa.causal ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U),
        .scale = aa->scale, .value_slices = value_slices, .k_new = k_new, .v_new = v_new,
    };
    set_opt_indirect_stage(out, pipe, &s2, sizeof(s2), gx, gy, ind_buf, ind_off);
}

void velri_vk_fill_splitkv_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                 const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                 const uint64_t ob[3], uint64_t partials, uint64_t step_params,
                                 uint64_t ind_entry, uint32_t part_stride, uint32_t n_splits,
                                 uint32_t group_heads, VkBuffer ind_buf, VkDeviceSize ind_off,
                                 vk_dispatch_stage *out) {
    const uint32_t nh = reg->raw.attr.sdpa.n_heads;
    vk_split_kv_args s2 = {
        .q = ib[0], .k_cache = ob[1], .v_cache = ob[2], .partials = partials,
        .step_params = step_params, .indirect_entry = ind_entry,
        .n_heads = nh, .n_kv_heads = reg->raw.attr.sdpa.n_kv_heads, .d_k = aa->d_k, .d_v = aa->d_v,
        .max_ctx = aa->max_ctx, .kv_pos = step_params ? 0U : aa->kv_pos,
        .part_stride = part_stride,
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .sliding_window = reg->raw.attr.sdpa.sliding_window,
        .causal = (reg->raw.attr.sdpa.causal ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U),
        .n_splits = n_splits, .group_heads = group_heads, .scale = aa->scale,
    };
    set_opt_indirect_stage(out, pipe, &s2, sizeof(s2), nh / group_heads, n_splits, ind_buf, ind_off);
}

void velri_vk_fill_splitkv_reduce_stage_gated(VkPipeline pipe, uint64_t partials, uint64_t out_bda,
                                              uint64_t ind_entry, uint32_t n_heads, uint32_t d_v,
                                              uint32_t part_stride, uint32_t n_splits,
                                              uint32_t value_slices, const vk_sdpa_gate_spec *gate,
                                              VkBuffer ind_buf, VkDeviceSize ind_off,
                                              vk_dispatch_stage *out) {
    vk_split_kv_reduce_args s3 = {
        .partials = partials,
        .out = (gate && gate->out_bda != 0ULL) ? gate->out_bda : out_bda,
        .indirect_entry = ind_entry,
        .gate = gate ? gate->bda : 0ULL,
        .n_heads = n_heads,
        .d_v = d_v,
        .part_stride = part_stride,
        .n_splits = n_splits,
        .value_slices = value_slices,
        .gate_head_stride = gate ? gate->head_stride : 0U,
        .gate_flags = gate ? gate->flags : 0U,
        .pad = 0U,
    };
    set_opt_indirect_stage(out, pipe, &s3, sizeof(s3), n_heads, value_slices ? value_slices : 1U,
                           ind_buf, ind_off);
}

void velri_vk_fill_splitkv_reduce_stage(VkPipeline pipe, uint64_t partials, uint64_t out_bda,
                                        uint64_t ind_entry, uint32_t n_heads, uint32_t d_v,
                                        uint32_t part_stride, uint32_t n_splits,
                                        uint32_t value_slices, VkBuffer ind_buf,
                                        VkDeviceSize ind_off, vk_dispatch_stage *out) {
    velri_vk_fill_splitkv_reduce_stage_gated(pipe, partials, out_bda, ind_entry, n_heads, d_v,
                                             part_stride, n_splits, value_slices, nullptr, ind_buf,
                                             ind_off, out);
}

bool velri_vk_fill_sparse_sdpa_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                     const velri_sdpa_step_args *aa,
                                     const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                     const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                     uint64_t step_params, uint64_t partials, uint32_t part_stride,
                                     uint64_t k_new, uint64_t v_new, bool same_kv,
                                     const vk_sdpa_gate_spec *gate, uint64_t counters,
                                     uint32_t gx, uint32_t gy, uint32_t gz, VkBuffer ind_buf,
                                     VkDeviceSize ind_off, vk_arg_writer *args_w,
                                     vk_dispatch_stage *out) {
    if (!args_w) return false;
    uint64_t slab_bda = 0ULL;
    vk_sparse_sdpa_slab *sa = (vk_sparse_sdpa_slab *)velri_vk_arg_writer_alloc(
        args_w, sizeof(*sa), &slab_bda);
    if (!sa) return false;
    const bool has_sb = (reg->num_inputs > 5U && reg->input_present[5]);
    *sa = (vk_sparse_sdpa_slab){
        .q = ib[0],
        .k_cache = ob[1],
        .v_cache = ob[2],
        .sparse_blocks = has_sb ? ib[5] : 0ULL,
        .y = (gate && gate->out_bda != 0ULL) ? gate->out_bda : ob[0],
        .partials = partials,
        .step_params = step_params,
        .k_new = k_new,
        .v_new = v_new,
        .gate = gate ? gate->bda : 0ULL,
        .counters = counters,
        .rows = aa->active_t,
        .n_heads = reg->raw.attr.sdpa.n_heads,
        .n_kv_heads = reg->raw.attr.sdpa.n_kv_heads,
        .d_k = aa->d_k,
        .d_v = aa->d_v,
        .max_ctx = aa->max_ctx,
        .kv_pos = step_params ? 0U : aa->kv_pos,
        .q_stride = (uint32_t)reg->inputs[0].strides[0],
        .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
        .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
        .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
        .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
        .out_stride = (gate && gate->out_bda != 0ULL) ? gate->out_stride
                                                      : (uint32_t)reg->outputs[0].strides[0],
        .part_stride = part_stride,
        .scale = aa->scale,
        .sliding_window = reg->raw.attr.sdpa.sliding_window,
        .causal_flags = (reg->raw.attr.sdpa.causal ? 1U : 0U) |
                        (reg->raw.attr.sdpa.ring_kv ? 2U : 0U) | (same_kv ? 4U : 0U),
        .sb_stride = has_sb ? (uint32_t)reg->inputs[5].strides[0] : 0U,
        .k_blocks = has_sb ? (uint32_t)reg->inputs[5].dims[1] : 0U,
        .block_size = reg->raw.attr.sdpa.sparse_block_size,
        .keep_tail = reg->raw.attr.sdpa.sparse_keep_tail ? 1U : 0U,
        .gate_tok_stride = gate ? gate->tok_stride : 0U,
        .gate_head_stride = gate ? gate->head_stride : 0U,
        .gate_flags = gate ? gate->flags : 0U,
        .pad0 = 0U,
        .pad1 = 0U,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    if (ind_buf != VK_NULL_HANDLE) {
        set_indirect_dispatch_stage(out, pipe, &push, sizeof(push), ind_buf, ind_off);
    } else {
        set_dispatch_stage(out, pipe, &push, sizeof(push), gx, gy, gz);
    }
    return true;
}

void velri_vk_fill_sdpa_indirect_setup_stage(VkPipeline pipe_setup, uint64_t step_bda,
                                             uint64_t layer_desc_bda, uint64_t indirect_bda,
                                             uint32_t n_layers, bool indirect_barrier_after,
                                             vk_dispatch_stage *out) {
    vk_sdpa_indirect_setup_args sa = {
        .step_params = step_bda,
        .descs = layer_desc_bda,
        .entries = indirect_bda,
        .num_layers = n_layers,
        .pad = 0U,
    };
    set_dispatch_stage(out, pipe_setup, &sa, sizeof(sa), velri_div_ceil_u32(n_layers, 64U), 1U, 1U);
    out->indirect_barrier_after = indirect_barrier_after;
}

void velri_vk_record_shared_host_barrier(velri_backend_device *dev, VkCommandBuffer cmd,
                                         const velri_submit_item *items, uint32_t count) {
    for (uint32_t i = 0U; i < count; ++i) {
        for (uint32_t o = 0U; o < items[i].num_outputs; ++o) {
            const vk_buf *vb = (const vk_buf *)items[i].outputs[o].mem_handle;
            if (vb && vb->is_shared_host) {
                VkMemoryBarrier host_bar = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                };
                dev->vkCmdPipelineBarrier(
                    cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, 0U, 1U, &host_bar, 0U, nullptr, 0U, nullptr);
                return;
            }
        }
    }
}

/* The subgroup reducer consumes two vec4 lanes per split for small grids,
 * one for wide grids. The workgroup fallback accepts arbitrary channel counts. */
static uint32_t splitkv_reduce_slices(const velri_backend_device *dev, uint32_t dv,
                                      uint32_t splits) {
    if (dev->subgroup_size != 32U || dv % 8U != 0U) return 0U;
    return dv / (splits >= 32U ? 4U : 8U);
}

static velri_status encode_sdpa_region(velri_backend_device *dev, const velri_submit_item *item,
                                       const uint64_t *ib, const uint64_t *ob,
                                       uint64_t step_params_bda,
                                       const vk_paged_batch_bdas *paged, bool allow_splitk,
                                       uint64_t splitk_bda, size_t splitk_cap,
                                       uint64_t atomic_ctr_bda, size_t atomic_ctr_cap,
                                       vk_arg_writer *args_w, bool skip_kv_append,
                                       const vk_sdpa_gate_spec *gate, vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    velri_status st = VELRI_OK;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        st = velri_region_validate(reg);
        if (st == VELRI_OK) st = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (st != VELRI_OK) return st;
    }
    VkPipeline pipe0 = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe0 || reg->kind != VELRI_REGION_SDPA) return VELRI_ERR_UNSUPPORTED;
    velri_sdpa_step_args aa;
    st = velri_region_resolve_sdpa_step(reg, item->params, &aa);
    if (st != VELRI_OK) return st;

    const uint32_t nh = reg->raw.attr.sdpa.n_heads;
    const uint32_t nkvh = reg->raw.attr.sdpa.n_kv_heads;
    const vk_splitkv_cfg skv_cfg = velri_vk_splitkv_config(dev, reg);
    const uint32_t same_kv = ((ob[1] == ob[2]) ? 1U : 0U) | (reg->raw.attr.sdpa.ring_kv ? 2U : 0U);
    const bool f16 = (reg->outputs[1].dtype == VELRI_DTYPE_F16);
    uint32_t s_base = 0U;

    /* Sparse block-selected SDPA path (`sparse_block_size > 0`). */
    if (reg->raw.attr.sdpa.sparse_block_size > 0U) {
        if (paged && paged->active) return VELRI_ERR_UNSUPPORTED;
        const bool has_sb = (reg->num_inputs > 5U && reg->input_present[5]);
        const uint64_t budget = has_sb ? (uint64_t)reg->inputs[5].dims[1] *
                                             (uint64_t)reg->raw.attr.sdpa.sparse_block_size
                                       : 0ULL;
        const uint64_t max_kv_end =
            step_params_bda ? (uint64_t)aa.max_ctx : ((uint64_t)aa.kv_pos + (uint64_t)aa.active_t);
        const bool dense_regime = !has_sb || (max_kv_end <= budget);
        const uint64_t out_bda = (gate && gate->out_bda != 0ULL) ? gate->out_bda : ob[0];
        const bool aligned_io = (ib[0] != out_bda && ((ib[0] | ob[1] | ob[2]) & 15ULL) == 0ULL);
        if (dense_regime && aa.active_t >= 16U && aligned_io &&
            velri_vk_fa2_layout_fits(dev, reg)) {
            VkPipeline pipe_fa2 = velri_vk_get_pipe(dev, velri_vk_fa2_pipe_id(dev, aa.d_k, f16));
            if (pipe_fa2) {
                if (!skip_kv_append) {
                    velri_vk_fill_sdpa_kv_append_stage(dev, pipe0, reg, &aa, ib, ob,
                                                       step_params_bda, same_kv,
                                                       &out->stages[s_base++]);
                }
                const uint32_t gate_vs = gate ? (1U | ((gate->flags & 1U) << 1U)) : 0U;
                const uint64_t gate_bda = gate ? gate->bda : 0ULL;
                const uint64_t gate_strides =
                    gate ? (((uint64_t)gate->tok_stride << 32ULL) | (uint64_t)gate->head_stride)
                         : 0ULL;
                uint64_t fa2_ob[3] = {out_bda, ob[1], ob[2]};
                velri_vk_fill_sdpa_attn_stage(pipe_fa2, reg, &aa, ib, fa2_ob, step_params_bda,
                                              gate_vs, gate_bda, gate_strides,
                                              velri_div_ceil_u32(aa.active_t,
                                                                 (aa.d_k == 256U) ? 32U : 64U),
                                              nh, VK_NULL_HANDLE, 0U, &out->stages[s_base++]);
                if (gate && gate->out_bda != 0ULL) {
                    vk_attention_args *ap = (vk_attention_args *)out->stages[s_base - 1U].pc;
                    ap->o_stride = gate->out_stride;
                }
                out->num_stages = s_base;
                return VELRI_OK;
            }
        }
        VkPipeline pipe_sp = velri_vk_get_pipe(dev, plan.stage2_decode_pipe_id);
        if (!pipe_sp) return VELRI_ERR_UNSUPPORTED;

        const bool inline_kv =
            velri_vk_sdpa_can_inline_kv_append(item, &aa, gate, skip_kv_append);
        if (!skip_kv_append && !inline_kv) {
            velri_vk_fill_sdpa_kv_append_stage(dev, pipe0, reg, &aa, ib, ob, step_params_bda,
                                               same_kv, &out->stages[s_base++]);
        }
        uint32_t splits = 1U, stride = 0U;
        size_t bytes = 0U;
        VkPipeline reduce = VK_NULL_HANDLE;
        if (allow_splitk && splitk_bda && aa.active_t == 1U &&
            plan.stage3_splitkv_reduce_pipe_id >= 0) {
            reduce = velri_vk_get_pipe(dev, plan.stage3_splitkv_reduce_pipe_id);
            if (reduce) {
                const uint32_t visible = step_params_bda ? aa.max_ctx : aa.kv_pos + 1U;
                splits = velri_vk_sparse_splits(dev, reg, visible, splitk_cap, &stride, &bytes);
            }
        }
        const uint32_t g_size = velri_vk_sparse_gqa_group(dev, nh, nkvh, aa.d_k, aa.d_v);
        const uint32_t n_q_groups = nh / g_size;
        const bool use_atomic_red =
            (splits > 1U && aa.active_t == 1U && atomic_ctr_bda != 0ULL &&
             (size_t)n_q_groups * sizeof(uint32_t) <= atomic_ctr_cap);
        if (!velri_vk_fill_sparse_sdpa_stage(
                pipe_sp, reg, &aa, ib, ob, step_params_bda, (splits > 1U) ? splitk_bda : 0ULL,
                (splits > 1U) ? stride : 0U, inline_kv ? ib[1] : 0ULL, inline_kv ? ib[2] : 0ULL,
                (ob[1] == ob[2]), gate, use_atomic_red ? atomic_ctr_bda : 0ULL, n_q_groups,
                aa.active_t, splits, VK_NULL_HANDLE, 0U, args_w, &out->stages[s_base++])) {
            return VELRI_ERR_NOMEM;
        }
        if (splits > 1U) {
            if (use_atomic_red) {
                out->uses_counters = true;
            } else {
                const uint32_t slices = splitkv_reduce_slices(dev, aa.d_v, splits);
                velri_vk_fill_splitkv_reduce_stage_gated(reduce, splitk_bda, ob[0], 0ULL, nh,
                                                         aa.d_v, stride, splits, slices, gate,
                                                         VK_NULL_HANDLE, 0U,
                                                         &out->stages[s_base++]);
            }
            out->splitk_kind = VK_SPLITK_ATTN;
            out->splitk_bytes = bytes;
        }
        out->num_stages = s_base;
        return VELRI_OK;
    }

    /* Block-paged ragged continuous-batch SDPA path (B >= 1 sequences in one forward pass). */
    if (paged && paged->active) {
        if (vk_attn_is_wide(aa.d_k, aa.d_v)) return VELRI_ERR_UNSUPPORTED;
        VkPipeline pipe_paged =
            velri_vk_get_pipe(dev, f16 ? PIPE_ATTENTION_PAGED_F16KV : PIPE_ATTENTION_PAGED_F32);
        if (!pipe_paged) return VELRI_ERR_UNSUPPORTED;
        if (!skip_kv_append) {
            velri_vk_fill_sdpa_kv_append_stage(dev, pipe0, reg, &aa, ib, ob, paged->phys_rows_bda,
                                               ((ob[1] == ob[2]) ? 1U : 0U) | 4U,
                                               &out->stages[s_base++]);
        }
        vk_paged_sdpa_args sp = {
            .q = ib[0], .k_cache = ob[1], .v_cache = ob[2], .out_buf = ob[0],
            .tok_descs = paged->tok_descs_bda, .block_table = paged->block_table_bda,
            .active_t = aa.active_t, .n_heads = nh, .n_kv_heads = nkvh, .d_k = aa.d_k, .d_v = aa.d_v,
            .q_stride = (uint32_t)reg->inputs[0].strides[0],
            .out_stride = (uint32_t)reg->outputs[0].strides[0],
            .k_head_stride = (uint32_t)reg->outputs[1].strides[1],
            .k_row_stride = (uint32_t)reg->outputs[1].strides[0],
            .v_head_stride = (uint32_t)reg->outputs[2].strides[1],
            .v_row_stride = (uint32_t)reg->outputs[2].strides[0],
            .sliding_window = reg->raw.attr.sdpa.sliding_window,
            .causal = reg->raw.attr.sdpa.causal ? 1U : 0U,
            .block_shift = paged->block_shift, .block_mask = paged->block_mask, .scale = aa.scale,
        };
        set_dispatch_stage(&out->stages[s_base++], pipe_paged, &sp, sizeof(sp), nh, aa.active_t, 1U);
        out->num_stages = s_base;
        return VELRI_OK;
    }

    /* FlashDecoding Split-KV fast path for long-context T=1 decode (D in {32, 64, 128, 256}). */
    if (allow_splitk && splitk_bda != 0ULL && aa.active_t == 1U && step_params_bda == 0ULL &&
        plan.stage2_splitkv_pipe_id >= 0 && plan.stage3_splitkv_reduce_pipe_id >= 0) {
        const uint32_t eff_kv_len =
            velri_vk_effective_splitkv_len(aa.kv_pos, aa.max_ctx, reg->raw.attr.sdpa.sliding_window);
        vk_splitkv_policy pol;
        velri_vk_init_splitkv_policy(dev, reg, ib[0] | ob[1] | ob[2], splitk_cap, true, &pol);
        uint32_t n_splits = velri_vk_choose_split_kv(&pol, eff_kv_len);
        uint32_t part_stride = 0U;
        size_t need_bytes = 0U;
        if (n_splits >= 2U &&
            velri_vk_splitkv_layout(n_splits, nh, aa.d_v, &part_stride, &need_bytes) &&
            splitk_cap >= need_bytes) {
            VkPipeline pipe_skv = velri_vk_get_pipe(
                dev,
                pol.group_heads > 1U ? PIPE_ATTENTION_GROUPED_F16KV : plan.stage2_splitkv_pipe_id);
            VkPipeline pipe_red = velri_vk_get_pipe(dev, plan.stage3_splitkv_reduce_pipe_id);
            if (pipe_skv != VK_NULL_HANDLE && pipe_red != VK_NULL_HANDLE) {
                if (!skip_kv_append) {
                    velri_vk_fill_sdpa_kv_append_stage(dev, pipe0, reg, &aa, ib, ob, 0ULL, same_kv,
                                                       &out->stages[s_base++]);
                }
                const uint32_t red_slices = splitkv_reduce_slices(dev, aa.d_v, n_splits);
                velri_vk_fill_splitkv_stage(pipe_skv, reg, &aa, ib, ob, splitk_bda, 0ULL, 0ULL,
                                            part_stride, n_splits, pol.group_heads, VK_NULL_HANDLE,
                                            0U, &out->stages[s_base++]);
                velri_vk_fill_splitkv_reduce_stage(pipe_red, splitk_bda, ob[0], 0ULL, nh, aa.d_v,
                                                   part_stride, n_splits, red_slices,
                                                   VK_NULL_HANDLE, 0U, &out->stages[s_base++]);
                out->num_stages = s_base;
                out->splitk_kind = VK_SPLITK_ATTN;
                out->splitk_bytes = need_bytes;
                return VELRI_OK;
            }
        }
    }

    int s2_pipe_id =
        (aa.active_t == 1U) ? plan.stage2_decode_pipe_id : plan.stage2_prefill_pipe_id;
    const bool decode = (s2_pipe_id == PIPE_ATTENTION_DECODE_F32 ||
                         s2_pipe_id == PIPE_ATTENTION_DECODE_F16KV);

    uint32_t gx2 = decode ? nh : aa.active_t;
    uint32_t gy2 = decode ? 1U : nh;
    uint32_t value_slices = 0U;
    uint64_t k_new = 0ULL, v_new = 0ULL;
    bool inline_append = false;
    if (decode && skv_cfg.mode == VK_SPLITKV_MODE_SLICED && ib[0] != ob[0] &&
        ((ib[0] | ib[1] | ib[2] | ob[1] | ob[2]) & 15ULL) == 0ULL) {
        value_slices = 2U;
        gy2 = 2U;
        if (!skip_kv_append && reg->raw.attr.sdpa.causal) {
            k_new = ib[1];
            v_new = ib[2];
            inline_append = true;
        }
    }

    /* Resolve prefill Stage-2 in strict priority order (KHR FA2 -> Flash -> prefill/wide fallback)
     * so we never touch/compile a lower-priority pipeline that will immediately be overridden. */
    VkPipeline pipe2 = VK_NULL_HANDLE;
    if (!decode) {
        const bool aligned_io = (ib[0] != ob[0] && ((ib[0] | ob[1] | ob[2]) & 15ULL) == 0ULL);
        if (aligned_io && velri_vk_fa2_fits(dev, reg, aa.active_t)) {
            pipe2 = velri_vk_get_pipe(dev, velri_vk_fa2_pipe_id(dev, aa.d_k, f16));
            if (pipe2) {
                gx2 = velri_div_ceil_u32(aa.active_t, (aa.d_k == 256U) ? 32U : 64U);
            }
        }
        if (!pipe2 && plan.flash_prefill && velri_vk_flash_fits(reg, aa.active_t) &&
            ((ib[0] | ob[1] | ob[2]) & 15ULL) == 0ULL) {
            pipe2 = velri_vk_get_pipe(dev, velri_vk_flash_pipe_id(dev, f16));
            if (pipe2) {
                gx2 = velri_div_ceil_u32(aa.active_t, velri_vk_flash_rows_per_wg(aa.d_k));
            }
        }
    }
    if (!pipe2) {
        pipe2 = velri_vk_get_pipe(dev, s2_pipe_id);
    }
    if (!pipe2) return VELRI_ERR_UNSUPPORTED;

    if (!skip_kv_append && !inline_append) {
        velri_vk_fill_sdpa_kv_append_stage(dev, pipe0, reg, &aa, ib, ob, step_params_bda, same_kv,
                                           &out->stages[s_base++]);
    }
    velri_vk_fill_sdpa_attn_stage(pipe2, reg, &aa, ib, ob, step_params_bda, value_slices, k_new,
                                  v_new, gx2, gy2, VK_NULL_HANDLE, 0U, &out->stages[s_base++]);
    out->num_stages = s_base;
    return VELRI_OK;
}

static velri_status encode_custom_op(velri_backend_device *dev, const velri_submit_item *item,
                                     const uint64_t *ib, const uint64_t *ob, bool allow_splitk,
                                     uint64_t splitk_bda, size_t splitk_cap,
                                     uint64_t atomic_ctr_bda, size_t atomic_ctr_cap,
                                     vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    const velri_ext_op_desc *ext = op->ext_op;
    const velri_ext_spirv_provider_v1 *prov =
        (item->prepared && item->prepared->ext_prov) ? item->prepared->ext_prov : nullptr;
    if (!prov) {
        size_t psize = 0U;
        prov = (const velri_ext_spirv_provider_v1 *)velri_ext_op_find_provider(
            ext, VELRI_EXT_ABI_SPIRV_BDA_V1, &psize);
        if (!prov || psize != sizeof(*prov)) {
            return VELRI_ERR_UNSUPPORTED;
        }
    }
    if (!prov->encode || !prov->shaders) {
        return VELRI_ERR_UNSUPPORTED;
    }
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) return st;

    velri_ext_spirv_encode_ctx ectx;
    memset(&ectx, 0, sizeof(ectx));
    ectx.op = op;
    for (uint32_t i = 0U; i < op->num_inputs; ++i) ectx.input_bda[i] = ib[i];
    for (uint32_t o = 0U; o < op->num_outputs; ++o) ectx.output_bda[o] = ob[o];
    ectx.active_rows = rows;
    ectx.allow_scratch = allow_splitk;
    if (allow_splitk && splitk_bda != 0ULL) {
        ectx.scratch_bda = splitk_bda;
        ectx.scratch_bytes = splitk_cap;
    }
    if (allow_splitk && atomic_ctr_bda != 0ULL && atomic_ctr_cap > 0U) {
        ectx.atomic_counters_bda = atomic_ctr_bda;
        ectx.atomic_counters_bytes = atomic_ctr_cap;
    }
    velri_vk_fill_ext_spirv_caps(dev, &ectx.caps);
    ectx.user_data = ext->user_data;

    velri_ext_spirv_stage stages[VELRI_EXT_SPIRV_MAX_STAGES];
    memset(stages, 0, sizeof(stages));
    uint32_t num_stages = 0U;
    size_t scratch_used = 0U;
    st = prov->encode(&ectx, stages, &num_stages, &scratch_used);
    if (st != VELRI_OK) return st;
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
            VkPipeline pipe = velri_vk_get_pipe(dev, PIPE_GEMM_F32X_F16W);
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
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
                .residual = 0ULL,
                .grid_x = stages[s].gx,
                .pad = 0U,
            };
            set_dispatch_stage(&out->stages[s], pipe, &la, sizeof(la), stages[s].gx, stages[s].gy,
                               stages[s].gz);
        } else {
            const uint32_t sh_idx = stages[s].shader_index;
            if (sh_idx >= prov->num_shaders ||
                stages[s].push_const_size > VK_MAX_PC_BYTES ||
                (stages[s].push_const_size & 3U) != 0U) {
                return VELRI_ERR_INVALID;
            }
            VkPipeline pipe = (item->prepared && sh_idx < VELRI_EXT_OP_MAX_SHADERS)
                                  ? item->prepared->ext_pipes[sh_idx]
                                  : VK_NULL_HANDLE;
            if (pipe == VK_NULL_HANDLE) {
                pipe = velri_vk_get_ext_pipe(dev, &prov->shaders[sh_idx]);
            }
            if (!pipe) return VELRI_ERR_UNSUPPORTED;
            set_dispatch_stage(&out->stages[s], pipe, stages[s].push_const,
                               stages[s].push_const_size, stages[s].gx, stages[s].gy, stages[s].gz);
        }
    }
    out->num_stages = num_stages;
    out->splitk_kind = (scratch_used > 0U) ? VK_SPLITK_EXT_SCRATCH : VK_SPLITK_NONE;
    out->splitk_bytes = scratch_used;
    return VELRI_OK;
}

static void linear_grid_for_pipe(const velri_backend_device *dev, int active_pipe_id, uint32_t rows,
                                 uint32_t m, uint32_t *out_gx, uint32_t *out_gy) {
    const uint32_t warps_per_wg = VK_GEMV_WG_SIZE / dev->subgroup_size;
    uint32_t gx = 1U, gy = 1U, tn = 128U, tm = 128U;
    bool supports_grid_stride = false;
    switch (active_pipe_id) {
    case PIPE_GEMV_ROWS_F32:
        gx = velri_div_ceil_u32(m, warps_per_wg);
        gy = velri_div_ceil_u32(rows, 4U);
        supports_grid_stride = true;
        break;
    case PIPE_GEMV_W8A8: case PIPE_GEMV_F32: case PIPE_GEMV_F16:
    case PIPE_GEMV_BF16: case PIPE_GEMV_F32X_F16W: case PIPE_GEMV_F32X_BF16W:
        gx = velri_div_ceil_u32(m, 2U * warps_per_wg);
        gy = rows;
        supports_grid_stride = true;
        break;
    case PIPE_GEMM_SHORT_W8A8:           tn = 32U;  tm = 64U;  break;
    case PIPE_GEMM_F32X_F16W_COMP_32x128: tn = 128U; tm = 32U; break;
    case PIPE_GEMM_COOPMAT_W8A8_128x64:  tn = 64U;  tm = 128U; break;
    case PIPE_GEMM_F32_128: case PIPE_GEMM_F32X_F16W_F32: case PIPE_GEMM_F32X_BF16W_F32:
        tn = 128U; tm = 128U; break;
    case PIPE_GEMM_F32: case PIPE_GEMM_COOPMAT_F16: case PIPE_GEMM_COOPMAT_BF16:
    case PIPE_GEMM_F32X_F16W_128: case PIPE_GEMM_F32X_BF16W_128:
    case PIPE_GEMM_F32X_F16W_COMP_128: case PIPE_GEMM_F32X_BF16W_COMP_128:
        tn = 128U; tm = 64U; break;
    case PIPE_GEMM_SHORT_F32: case PIPE_GEMM_F32_AS_F16:
    case PIPE_GEMM_F32X_F16W: case PIPE_GEMM_F32X_BF16W:
    case PIPE_GEMM_F32X_F16W_COMP: case PIPE_GEMM_F32X_BF16W_COMP:
    case PIPE_GEMM_COOPMAT_F16_64: case PIPE_GEMM_COOPMAT_BF16_64:
    case PIPE_GEMM_COOPMAT_W8A8_64: case PIPE_GEMM_COOPMAT_W8A8_64_K128:
        tn = 64U; tm = 64U; break;
    default: break;
    }
    if (supports_grid_stride) {
        gx = velri_vk_clamp_gx(dev, gx);
    } else {
        gx = velri_div_ceil_u32(m, tn);
        gy = velri_div_ceil_u32(rows, tm);
    }
    *out_gx = gx;
    *out_gy = gy;
}

static bool append_gemm_splitk_reduce(velri_backend_device *dev, int reduce_id,
                                      uint64_t splitk_bda, uint64_t bias, uint64_t x_scale,
                                      uint64_t w_scale, uint64_t dst_bda, uint32_t rows, uint32_t m,
                                      uint32_t part_stride, uint32_t y_stride, uint32_t sk,
                                      uint32_t flags, uint32_t pad, vk_dispatch_stage *out_stage) {
    VkPipeline reduce_pipe = velri_vk_get_pipe(dev, reduce_id);
    if (!reduce_pipe) return false;
    uint64_t total_u4 = (uint64_t)rows * (uint64_t)(part_stride >> 2U);
    uint64_t raw_rgx = (total_u4 + 255ULL) / 256ULL;
    uint32_t rgx = (raw_rgx > (uint64_t)dev->max_wg_count[0])
                       ? dev->max_wg_count[0]
                       : (raw_rgx == 0ULL ? 1U : (uint32_t)raw_rgx);
    vk_split_k_reduce_args red = {
        .partials = splitk_bda,
        .bias = bias,
        .x_scale = x_scale,
        .w_scale = w_scale,
        .y = dst_bda,
        .rows = rows,
        .m = m,
        .part_stride_u4 = part_stride >> 2U,
        .y_stride = y_stride,
        .split_k = sk,
        .flags = flags,
        .grid_x = rgx,
        .pad = pad,
    };
    set_dispatch_stage(out_stage, reduce_pipe, &red, sizeof(red), rgx, 1U, 1U);
    return true;
}

static velri_status encode_linear_op(velri_backend_device *dev, const velri_submit_item *item,
                                     const struct velri_prepared_op *plan, const uint64_t *ib,
                                     const uint64_t *ob, bool allow_splitk,
                                     bool reject_wanted_splitk, uint64_t splitk_bda,
                                     size_t splitk_cap, vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) return st;

    const uint32_t m = (uint32_t)op->inputs[1].dims[0];
    const uint32_t k = (uint32_t)op->inputs[0].dims[1];
    const uint32_t xs = (uint32_t)op->inputs[0].strides[0];
    const uint32_t ws = (uint32_t)op->inputs[1].strides[0];
    const uint32_t ys = (uint32_t)op->outputs[0].strides[0];
    const uint32_t flags = velri_op_linear_epilogue_flags(op);

    VkPipeline pipe0 = VK_NULL_HANDLE;
    int active_pipe_id = plan->pipe_id;
    if (rows <= 2U && plan->alt_pipe_id >= 0) {
        active_pipe_id = plan->alt_pipe_id;
    }
    bool w8a8_k128_selected = false;
    uint32_t w8a8_sk = 1U;
    if (plan->alt_pipe_id == PIPE_GEMV_W8A8 && rows >= 64U &&
        ((ib[0] | ib[1]) & 15ULL) == 0ULL && ((xs | ws) & 15U) == 0U) {
        int k128_pipe = -1;
        uint32_t sk_cand = 1U;
        if (velri_vk_select_w8a8_k128(dev, rows, m, k, allow_splitk || reject_wanted_splitk,
                                      &k128_pipe, &sk_cand)) {
            if (sk_cand > 1U && splitk_bda == 0ULL && reject_wanted_splitk) {
                out->splitk_kind = VK_SPLITK_GEMM;
                return VELRI_OK;
            }
            size_t sk_bytes = 0U;
            bool sk_ready =
                (sk_cand == 1U) ||
                (splitk_bda != 0ULL && velri_vk_splitk_layout(sk_cand, rows, m, nullptr, &sk_bytes) &&
                 splitk_cap >= sk_bytes &&
                 velri_vk_get_pipe(dev, PIPE_SPLITK_REDUCE_W8A8) != VK_NULL_HANDLE);
            if (sk_ready) {
                VkPipeline kp = velri_vk_get_pipe(dev, k128_pipe);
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
        ((ib[0] | ib[1]) & 15ULL) == 0ULL &&
        velri_vk_load_pipe(dev, PIPE_GEMM_SHORT_W8A8) != VK_NULL_HANDLE &&
        (rows == 64U || (uint64_t)(m / 64U) * (rows / 64U) < 70ULL)) {
        active_pipe_id = PIPE_GEMM_SHORT_W8A8;
    } else if (!w8a8_k128_selected && rows > 2U && plan->linear_mode != VELRI_LIN_F32 &&
               plan->linear_mode != VELRI_LIN_UNSUPPORTED) {
        int cm_pipe = velri_vk_select_coopmat_pipe(dev, plan->linear_mode, rows, m, k, nullptr,
                                                   nullptr, nullptr, nullptr);
        if (cm_pipe >= 0) {
            active_pipe_id = cm_pipe;
        }
    }
    if (active_pipe_id == PIPE_GEMM_F32 && dev->allow_f16_matmul &&
        velri_vk_load_pipe(dev, PIPE_GEMM_F32_AS_F16) != VK_NULL_HANDLE &&
        velri_vk_mixed_gemm_fits(dev, rows, m)) {
        active_pipe_id = PIPE_GEMM_F32_AS_F16;
    }
    if (active_pipe_id == PIPE_GEMM_F32 && rows >= 96U && m >= 128U &&
        velri_vk_load_pipe(dev, PIPE_GEMM_F32_128) != VK_NULL_HANDLE) {
        active_pipe_id = PIPE_GEMM_F32_128;
    }
    if (active_pipe_id == PIPE_GEMM_F32 && rows >= 3U && rows <= 32U) {
        const bool vector_inputs = !((ib[0] | ib[1]) & 15ULL) && !((k | xs | ws) & 3U);
        int prompt_pipe = active_pipe_id;
        if (rows <= 16U) {
            prompt_pipe = vector_inputs ? PIPE_GEMV_ROWS_F32 : PIPE_GEMV_F32;
        } else if (vector_inputs && k % 16U == 0U) {
            prompt_pipe = PIPE_GEMM_SHORT_F32;
        }
        if (prompt_pipe != active_pipe_id &&
            (prompt_pipe != PIPE_GEMM_SHORT_F32 ||
             velri_div_ceil_u32(m, 64U) <= dev->max_wg_count[0])) {
            pipe0 = velri_vk_load_pipe(dev, prompt_pipe);
            if (pipe0) active_pipe_id = prompt_pipe;
        }
    }
    if (!pipe0) pipe0 = velri_vk_load_pipe(dev, active_pipe_id);
    if (!pipe0) pipe0 = velri_vk_get_pipe(dev, active_pipe_id);
    if (!pipe0) return VELRI_ERR_UNSUPPORTED;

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
        .residual = 0ULL,
        .grid_x = 0U,
        .pad = 0U,
    };

    if (!args.bias &&
        (active_pipe_id == PIPE_GEMV_ROWS_F32 || active_pipe_id == PIPE_GEMM_SHORT_F32)) {
        args.bias = args.w;
    }

    uint32_t gx = 1U, gy = 1U, gz = 1U;
    linear_grid_for_pipe(dev, active_pipe_id, rows, m, &gx, &gy);
    args.grid_x = gx;

    out->num_stages = 1U;
    const bool short_tile = (active_pipe_id == PIPE_GEMM_SHORT_F32);
    const bool tile_128 = (active_pipe_id == PIPE_GEMM_F32_128 ||
                           active_pipe_id == PIPE_GEMM_F32X_F16W_F32 ||
                           active_pipe_id == PIPE_GEMM_F32X_BF16W_F32);
    const bool cm_f16_128 = (active_pipe_id == PIPE_GEMM_COOPMAT_F16 ||
                             active_pipe_id == PIPE_GEMM_COOPMAT_BF16 ||
                             active_pipe_id == PIPE_GEMM_F32X_F16W_128 ||
                             active_pipe_id == PIPE_GEMM_F32X_BF16W_128 ||
                             active_pipe_id == PIPE_GEMM_F32X_F16W_COMP_128 ||
                             active_pipe_id == PIPE_GEMM_F32X_BF16W_COMP_128);
    const bool cm_f16_64 = (active_pipe_id == PIPE_GEMM_COOPMAT_F16_64 ||
                            active_pipe_id == PIPE_GEMM_COOPMAT_BF16_64 ||
                            active_pipe_id == PIPE_GEMM_F32X_F16W ||
                            active_pipe_id == PIPE_GEMM_F32X_BF16W ||
                            active_pipe_id == PIPE_GEMM_F32X_F16W_COMP ||
                            active_pipe_id == PIPE_GEMM_F32X_BF16W_COMP);
    const bool cm_f16_32x128 = (active_pipe_id == PIPE_GEMM_F32X_F16W_COMP_32x128);
    uint32_t sk = 1U;
    int reduce_id = -1;
    if (w8a8_k128_selected && w8a8_sk > 1U) {
        sk = w8a8_sk;
        reduce_id = PIPE_SPLITK_REDUCE_W8A8;
    } else if ((allow_splitk || reject_wanted_splitk) &&
               active_pipe_id == PIPE_GEMV_F32X_BF16W &&
               (flags & VELRI_VK_LIN_FLAG_ACT_GELU) == 0U) {
        sk = velri_vk_choose_gemv_split_k(dev, rows, m, k);
        if (sk > 1U) {
            reduce_id = PIPE_SPLITK_REDUCE;
        }
    } else if ((allow_splitk || reject_wanted_splitk) &&
               (active_pipe_id == PIPE_GEMM_F32 || tile_128 || short_tile || cm_f16_128 ||
                cm_f16_64 || cm_f16_32x128) &&
               plan->split_k > 1U && plan->reduce_pipe_id >= 0) {
        const uint32_t sk_target_128 =
            dev->sm_count ? (dev->sm_count * 2U) : dev->target_wgs;
        if (short_tile) {
            sk = velri_vk_choose_split_k(rows, m, k, 64U, 64U, VK_SHORT_GEMM_TARGET_WGS, 16U);
        } else if (tile_128) {
            sk = velri_vk_choose_split_k(rows, m, k, 128U, 128U, sk_target_128, 16U);
        } else if (cm_f16_128 || cm_f16_64 || cm_f16_32x128) {
            sk = velri_vk_choose_split_k(rows, m, k, cm_f16_32x128 ? 32U : 64U,
                                         cm_f16_64 ? 64U : 128U,
                                         velri_vk_splitk_target_wgs(dev, active_pipe_id), 32U);
        } else {
            sk = velri_vk_choose_split_k(rows, m, k, 64U, 128U, dev->target_wgs, 16U);
        }
        if (sk > plan->split_k) sk = plan->split_k;
        reduce_id = plan->reduce_pipe_id;
    }
    if (sk > 1U && reduce_id >= 0 && splitk_bda == 0ULL && reject_wanted_splitk) {
        out->splitk_kind = VK_SPLITK_GEMM;
        return VELRI_OK;
    }
    if (sk > 1U && reduce_id >= 0 && splitk_bda != 0ULL) {
        uint32_t part_stride = 0U;
        size_t need_bytes = 0U;
        if (velri_vk_splitk_layout(sk, rows, m, &part_stride, &need_bytes) &&
            splitk_cap >= need_bytes) {
            if (append_gemm_splitk_reduce(dev, reduce_id, splitk_bda, args.bias, args.x_scale,
                                          args.w_scale, ob[0], rows, m, part_stride, ys, sk,
                                          flags, 0U, &out->stages[1])) {
                args.y = splitk_bda;
                args.y_stride = part_stride;
                args.split_k = sk;
                gz = sk;
                out->num_stages = 2U;
                out->splitk_kind = VK_SPLITK_GEMM;
                out->splitk_bytes = need_bytes;
            }
        }
    }
    set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, gy, gz);
    return VELRI_OK;
}

static velri_status validate_rope_table_bounds(const velri_tensor_view *cos_v,
                                               const velri_tensor_view *sin_v, size_t rotary_dim,
                                               size_t static_pos, uint32_t active_t, bool freq_mode,
                                               const velri_step_params *params, uint32_t *out_pos) {
    uint32_t pos = 0U;
    size_t end_pos = 0U;
    velri_status st = VELRI_OK;
    if (velri_step_is_paged_batch(params)) {
        st = velri_step_paged_max_pos_end(params, &end_pos);
        if (st != VELRI_OK) return st;
    } else {
        st = velri_op_resolve_pos_offset(static_pos, params, &pos);
        if (st != VELRI_OK) return st;
        if (velri_add_overflow_size((size_t)pos, (size_t)active_t, &end_pos)) {
            return VELRI_ERR_OVERFLOW;
        }
    }
    size_t ct_n = 0U, st_n = 0U;
    if (velri_tensor_view_num_elements(cos_v, &ct_n) != VELRI_OK ||
        velri_tensor_view_num_elements(sin_v, &st_n) != VELRI_OK) {
        return VELRI_ERR_INVALID;
    }
    if (freq_mode) {
        if (ct_n < rotary_dim || st_n < 2U) return VELRI_ERR_INVALID;
    } else {
        size_t need = 0U;
        if (velri_mul_overflow_size(end_pos, rotary_dim / 2U, &need)) {
            return VELRI_ERR_OVERFLOW;
        }
        if (ct_n < need || st_n < need) return VELRI_ERR_INVALID;
    }
    if (out_pos) *out_pos = pos;
    return VELRI_OK;
}

static void encode_rope_stage(const velri_backend_device *dev, VkPipeline pipe,
                              const velri_tensor_view *xv, const velri_tensor_view *yv,
                              uint64_t x_bda, uint64_t cos_bda, uint64_t sin_bda, uint64_t y_bda,
                              uint32_t nt, uint32_t pos, uint32_t rd, velri_rope_mode mode,
                              bool freq_mode, uint64_t step_params_bda,
                              const vk_paged_batch_bdas *paged, bool no_barrier_before,
                              vk_dispatch_stage *out_stage) {
    uint32_t nh = (uint32_t)xv->dims[1];
    uint32_t hd = (uint32_t)xv->dims[2];
    uint32_t tsx = (uint32_t)xv->strides[0];
    uint32_t hsx = (uint32_t)xv->strides[1];
    uint32_t tsy = (uint32_t)yv->strides[0];
    uint32_t hsy = (uint32_t)yv->strides[1];
    uint32_t v_elems = (xv->dtype == VELRI_DTYPE_F32) ? 4U : 8U;
    uint32_t half_rot = rd >> 1U;
    bool flat_fast =
        !freq_mode && (mode == VELRI_ROPE_HALF) && (rd == hd) && (half_rot > 0U) &&
        ((half_rot & (v_elems - 1U)) == 0U) && ((tsx & (v_elems - 1U)) == 0U) &&
        ((hsx & (v_elems - 1U)) == 0U) && ((tsy & (v_elems - 1U)) == 0U) &&
        ((hsy & (v_elems - 1U)) == 0U) && ((half_rot & 3U) == 0U) &&
        ((x_bda & 15ULL) == 0ULL) && ((y_bda & 15ULL) == 0ULL) &&
        ((cos_bda & 15ULL) == 0ULL) && ((sin_bda & 15ULL) == 0ULL);
    uint64_t flat_gx = 0ULL;
    if (flat_fast) {
        uint64_t total_vec = (uint64_t)nt * (uint64_t)nh * (uint64_t)(half_rot / v_elems);
        flat_gx = (total_vec + 255ULL) / 256ULL;
        if (flat_gx == 0ULL || flat_gx > dev->max_wg_count[0]) {
            flat_fast = false;
        }
    }
    bool use_paged_pos = (paged && paged->active);
    vk_rope_args args = {
        .x = x_bda,
        .cos_tbl = cos_bda,
        .sin_tbl = sin_bda,
        .y = y_bda,
        .step_params = use_paged_pos ? paged->pos_ids_bda : step_params_bda,
        .n_tokens = nt,
        .n_heads = nh,
        .head_dim = hd,
        .rotary_dim = rd,
        .pos_offset = pos,
        .tok_sx = tsx,
        .head_sx = hsx,
        .tok_sy = tsy,
        .head_sy = hsy,
        .mode = (uint32_t)mode | (flat_fast ? 2U : 0U) | (use_paged_pos ? 4U : 0U) |
                (freq_mode ? 8U : 0U),
    };
    uint32_t gx = flat_fast ? (uint32_t)flat_gx : velri_div_ceil_u32(nh, 8U);
    uint32_t gy = flat_fast ? 1U : nt;
    set_dispatch_stage(out_stage, pipe, &args, sizeof(args), gx, gy, 1U);
    out_stage->no_barrier_before = no_barrier_before;
}

static velri_status encode_norm_rope_op(const velri_backend_device *dev,
                                        const velri_submit_item *item, VkPipeline pipe0,
                                        const uint64_t *ib, const uint64_t *ob,
                                        uint64_t step_params_bda, const vk_paged_batch_bdas *paged,
                                        vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_RMSNORM: {
        uint32_t t_rows = 0U;
        st = velri_op_active_rows(op, item->params, &t_rows);
        if (st != VELRI_OK) return st;
        bool is_3d = (op->inputs[0].rank == 3U);
        uint32_t num_groups =
            (!is_3d && op->raw.attr.rmsnorm.num_groups > 1U) ? op->raw.attr.rmsnorm.num_groups : 1U;
        uint32_t rows = t_rows;
        uint32_t dim = is_3d ? (uint32_t)op->inputs[0].dims[2]
                             : (uint32_t)(op->inputs[0].dims[1] / num_groups);
        uint32_t xs = is_3d ? (uint32_t)op->inputs[0].strides[1]
                            : (num_groups > 1U ? dim : (uint32_t)op->inputs[0].strides[0]);
        uint32_t ys = is_3d ? (uint32_t)op->outputs[0].strides[1]
                            : (num_groups > 1U ? dim : (uint32_t)op->outputs[0].strides[0]);
        bool has_w = (op->num_inputs > 1U && op->input_present[1]);
        uint32_t nh = 0U, x_ts = 0U, y_ts = 0U, w_gs = 0U;
        if (is_3d) {
            uint32_t heads = (uint32_t)op->inputs[0].dims[1];
            uint64_t total = (uint64_t)t_rows * (uint64_t)heads;
            if (total > UINT32_MAX) return VELRI_ERR_OVERFLOW;
            rows = (uint32_t)total;
            size_t xs0 = op->inputs[0].strides[0];
            size_t ys0 = op->outputs[0].strides[0];
            if (xs0 != (size_t)heads * (size_t)xs || ys0 != (size_t)heads * (size_t)ys) {
                nh = heads;
                x_ts = (uint32_t)xs0;
                y_ts = (uint32_t)ys0;
            }
        } else if (num_groups > 1U) {
            uint64_t total = (uint64_t)t_rows * (uint64_t)num_groups;
            if (total > UINT32_MAX) return VELRI_ERR_OVERFLOW;
            rows = (uint32_t)total;
            nh = num_groups;
            x_ts = (uint32_t)op->inputs[0].strides[0];
            y_ts = (uint32_t)op->outputs[0].strides[0];
            if (has_w && op->inputs[1].dims[0] == op->inputs[0].dims[1]) {
                w_gs = dim;
            }
        }
        uint32_t gx = velri_vk_clamp_gx(dev, rows);
        vk_rms_norm_args args = {
            .x = ib[0],
            .w = has_w ? ib[1] : 0ULL,
            .y = ob[0],
            .rows = rows,
            .dim = dim,
            .x_stride = xs,
            .y_stride = ys,
            .eps = op->raw.attr.rmsnorm.eps,
            .has_weight = has_w ? 1U : 0U,
            .unit_offset = op->raw.attr.rmsnorm.unit_offset ? 1U : 0U,
            .grid_x = gx,
            .n_heads = nh,
            .x_tok_stride = x_ts,
            .y_tok_stride = y_ts,
            .w_group_stride = w_gs,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_LAYERNORM: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) return st;
        bool has_w = (op->num_inputs > 1U && op->input_present[1]);
        bool has_b = (op->num_inputs > 2U && op->input_present[2]);
        uint32_t gx = velri_vk_clamp_gx(dev, rows);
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
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_ROPE: {
        uint32_t pos = 0U, nt = 0U;
        st = velri_op_resolve_rope_step(op, item->params, &nt, &pos);
        if (st != VELRI_OK) return st;
        encode_rope_stage(dev, pipe0, &op->inputs[0], &op->outputs[0], ib[0], ib[1], ib[2], ob[0],
                          nt, pos, (uint32_t)op->raw.attr.rope.rotary_dim, op->raw.attr.rope.mode,
                          op->raw.attr.rope.freq_mode, step_params_bda, paged, false,
                          &out->stages[0]);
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
                                             uint64_t step_params_bda,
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
        if (st != VELRI_OK) return st;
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
    case VELRI_BMM_SEQ_NT:
    case VELRI_BMM_SEQ_NN: {
        const bool is_nn = (op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NN);
        const bool dyn_nt_captured =
            (!is_nn && op->raw.attr.batched_matmul.dynamic_kv && step_params_bda != 0ULL);
        uint32_t active_t = 0U, dyn_dim = is_nn ? in_dim : out_dim;
        uint32_t kv_div = (op->raw.attr.batched_matmul.kv_div > 1U)
                              ? op->raw.attr.batched_matmul.kv_div
                              : 1U;
        if (dyn_nt_captured) {
            st = velri_op_active_rows(op, item->params, &active_t);
            dyn_dim = (uint32_t)op->inputs[1].dims[0];
        } else if (op->raw.attr.batched_matmul.dynamic_kv) {
            st = velri_op_resolve_kv_window(op, item->params, velri_op_kv_logical_max_ctx(op),
                                            &active_t, nullptr, &dyn_dim);
            if (st == VELRI_OK && !is_nn && kv_div > 1U) {
                dyn_dim = dyn_dim / kv_div;
                if (dyn_dim > (uint32_t)op->inputs[1].dims[0]) {
                    dyn_dim = (uint32_t)op->inputs[1].dims[0];
                }
            } else if (st == VELRI_OK && op->raw.attr.batched_matmul.ring_kv &&
                       dyn_dim > (uint32_t)op->inputs[1].dims[0]) {
                dyn_dim = (uint32_t)op->inputs[1].dims[0];
            }
        } else {
            st = velri_op_active_rows(op, item->params, &active_t);
        }
        if (st != VELRI_OK) return st;
        if (!is_nn && !dyn_nt_captured && dyn_dim == 0U) {
            out->num_stages = 0U;
            return VELRI_OK;
        }
        vk_bmm_seq_args args = {
            .a = ib[0], .b = ib[1], .y = ob[0],
            .step_params = dyn_nt_captured ? step_params_bda : 0ULL,
            .rows = active_t, .n_heads = nh, .n_groups = ng,
            .inner_dim = is_nn ? dyn_dim : in_dim,
            .out_dim = is_nn ? out_dim : dyn_dim,
            .a_t_stride = (uint32_t)op->inputs[0].strides[0],
            .a_h_stride = is_nn ? (uint32_t)op->inputs[0].strides[1] : in_dim,
            .b_h_stride = (uint32_t)op->inputs[1].strides[1],
            .b_r_stride = (uint32_t)op->inputs[1].strides[0],
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_h_stride = is_nn ? out_dim : (uint32_t)op->outputs[0].strides[1],
            .scale = sc,
            .kv_pos = 0U,
            .kv_div = dyn_nt_captured ? kv_div : 1U,
            .out_scale = 0.0f,
            .fuse_flags = 0U,
        };
        uint32_t gx =
            is_nn ? velri_div_ceil_u32(out_dim, 256U) : velri_div_ceil_u32(dyn_dim, 4U);
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, active_t, nh);
        break;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_elementwise_misc_op(velri_backend_device *dev,
                                               const velri_submit_item *item,
                                               const struct velri_prepared_op *plan,
                                               VkPipeline pipe0,
                                               const uint64_t *ib, const uint64_t *ob,
                                               uint64_t step_params_bda,
                                               const vk_paged_batch_bdas *paged,
                                               vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    velri_status st = VELRI_OK;
    switch (op->kind) {
    case VELRI_OP_ACTIVATION: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) return st;
        uint32_t gx = velri_vk_clamp_gx(dev, grid_x_vec4_256(count));
        vk_activation_args args = {
            .x = ib[0],
            .y = ob[0],
            .count = count,
            .clamp_limit = op->raw.attr.activation.clamp_limit,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_VEC_AXPBY: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) return st;
        bool has_b = (op->num_inputs > 1U && op->input_present[1]) &&
                     (op->raw.attr.axpby.beta != 0.0f);
        uint32_t gx = velri_vk_clamp_gx(dev, grid_x_vec4_256(count));
        vk_vec_axpby_args args = {
            .a = ib[0],
            .b = has_b ? ib[1] : 0ULL,
            .y = ob[0],
            .count = count,
            .alpha = op->raw.attr.axpby.alpha,
            .beta = op->raw.attr.axpby.beta,
            .has_b = has_b ? 1U : 0U,
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_VEC_MUL: {
        uint32_t count = 0U;
        st = velri_op_effective_elemwise_count(op, &op->inputs[0], item->params, &count);
        if (st != VELRI_OK) return st;
        uint32_t gx = velri_vk_clamp_gx(dev, grid_x_vec4_256(count));
        vk_vec_mul_args args = {
            .a = ib[0],
            .b = ib[1],
            .y = ob[0],
            .count = count,
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_SOFTMAX: {
        const bool is_3d = (op->inputs[0].rank == 3U);
        uint32_t active_t = 0U, cols = (uint32_t)op->inputs[0].dims[is_3d ? 2U : 1U];
        if (is_3d && op->raw.attr.softmax.dynamic_kv) {
            st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2], &active_t,
                                            nullptr, &cols);
        } else {
            st = velri_op_active_rows(op, item->params, &active_t);
        }
        if (st != VELRI_OK) return st;
        const uint32_t rows = is_3d ? (uint32_t)op->inputs[0].dims[1] : active_t;
        const uint32_t t_cnt = is_3d ? active_t : 1U;
        const uint32_t gx = velri_vk_clamp_gx(dev, rows);
        vk_softmax_args args = {
            .x = ib[0], .y = ob[0], .rows = rows, .cols = cols,
            .x_stride = (uint32_t)op->inputs[0].strides[is_3d ? 1U : 0U],
            .y_stride = (uint32_t)op->outputs[0].strides[is_3d ? 1U : 0U],
            .t_count = t_cnt,
            .x_t_stride = is_3d ? (uint32_t)op->inputs[0].strides[0] : 0U,
            .y_t_stride = is_3d ? (uint32_t)op->outputs[0].strides[0] : 0U,
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, t_cnt, 1U);
        break;
    }
    case VELRI_OP_MASK: {
        if (paged && paged->active) return VELRI_ERR_UNSUPPORTED;
        uint32_t active_t = 0U, kv_pos = 0U, kv_end = 0U;
        st = velri_op_resolve_kv_window(op, item->params, op->inputs[0].dims[2], &active_t,
                                        &kv_pos, &kv_end);
        if (st != VELRI_OK) return st;
        uint32_t nh = (uint32_t)op->inputs[0].dims[1];
        uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(kv_end, 256U));
        bool has_sb = (op->raw.attr.mask.sparse_block_size > 0U && op->num_inputs > 1U &&
                       op->input_present[1]);
        vk_mask_args args = {
            .x = ib[0],
            .y = ob[0],
            .sparse_blocks = has_sb ? ib[1] : 0ULL,
            .active_t = active_t,
            .n_heads = nh,
            .kv_end = kv_end,
            .kv_pos = kv_pos,
            .sliding_window = op->raw.attr.mask.sliding_window,
            .causal = (op->raw.attr.mask.causal ? 1U : 0U) | (op->raw.attr.mask.ring_kv ? 2U : 0U),
            .x_t_stride = (uint32_t)op->inputs[0].strides[0],
            .x_h_stride = (uint32_t)op->inputs[0].strides[1],
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_h_stride = (uint32_t)op->outputs[0].strides[1],
            .grid_x = gx,
            .sb_stride = has_sb ? (uint32_t)op->inputs[1].strides[0] : 0U,
            .k_blocks = has_sb ? (uint32_t)op->inputs[1].dims[1] : 0U,
            .sparse_block_size = op->raw.attr.mask.sparse_block_size,
            .sparse_keep_tail = op->raw.attr.mask.sparse_keep_tail ? 1U : 0U,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, nh, active_t);
        break;
    }
    case VELRI_OP_QUANTIZE_ROW: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) return st;
        uint32_t gx = velri_vk_clamp_gx(dev, rows);
        vk_quantize_row_args args = {
            .x = ib[0],
            .x_i8 = ob[0],
            .scale_out = ob[1],
            .rows = rows,
            .k = (uint32_t)op->inputs[0].dims[1],
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .xi8_stride = (uint32_t)op->outputs[0].strides[0],
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_GATHER: {
        uint32_t rows = 0U, pos_off = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) return st;
        bool has_ids = velri_op_gather_has_indices(op);
        bool use_paged_pos = (!has_ids && paged && paged->active);
        if (!has_ids && !use_paged_pos) {
            st = velri_op_resolve_pos_offset(op->raw.attr.gather.pos_offset, item->params,
                                             &pos_off);
            if (st != VELRI_OK) return st;
        }
        uint32_t dim = (uint32_t)op->outputs[0].dims[1];
        uint32_t gx = velri_vk_clamp_gx(dev, grid_x_vec4_256(dim));
        vk_embedding_args args = {
            .table = ib[0],
            .ids = has_ids ? ib[1] : 0ULL,
            .y = ob[0],
            .step_params = has_ids ? 0ULL : (use_paged_pos ? paged->pos_ids_bda : step_params_bda),
            .rows = rows,
            .dim = dim,
            .vocab = (uint32_t)op->inputs[0].dims[0],
            .table_stride = (uint32_t)op->inputs[0].strides[0],
            .out_stride = (uint32_t)op->outputs[0].strides[0],
            .pos_offset = pos_off,
            .has_ids = has_ids ? 1U : (use_paged_pos ? 2U : 0U),
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, rows, 1U);
        break;
    }
    case VELRI_OP_SLICE_READ: {
        uint32_t rows = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) return st;
        size_t roff = op->raw.attr.slice_read.row_offset;
        if (roff >= (size_t)rows) return VELRI_ERR_INVALID;
        uint32_t src_row = op->raw.attr.slice_read.from_end ? (rows - 1U - (uint32_t)roff)
                                                            : (uint32_t)roff;
        uint32_t dim = (uint32_t)op->inputs[0].dims[1];
        uint32_t gx = velri_vk_clamp_gx(dev, grid_x_vec4_256(dim));
        vk_copy_last_row_args args = {
            .x = ib[0],
            .y = ob[0],
            .src_row = src_row,
            .dim = dim,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_SLICE_WRITE: {
        if (paged && paged->active) return VELRI_ERR_UNSUPPORTED;
        uint32_t active_t = 0U, kv_pos = 0U;
        st = velri_op_resolve_kv_window(op, item->params, velri_op_kv_logical_max_ctx(op),
                                        &active_t, &kv_pos, nullptr);
        if (st != VELRI_OK) return st;
        uint32_t max_ctx = (uint32_t)op->outputs[0].dims[0];
        uint32_t nkvh = (uint32_t)op->outputs[0].dims[1];
        uint32_t d = (uint32_t)op->outputs[0].dims[2];
        uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(nkvh * d, 256U));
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
            .k_head_stride = (uint32_t)op->outputs[0].strides[1],
            .k_row_stride = (uint32_t)op->outputs[0].strides[0],
            .v_head_stride = (uint32_t)op->outputs[0].strides[1],
            .v_row_stride = (uint32_t)op->outputs[0].strides[0],
            .same_kv_cache = 1U | (op->raw.attr.slice_write.ring_wrap ? 2U : 0U) |
                             ((op->raw.attr.slice_write.stride_div > 1U)
                                  ? (op->raw.attr.slice_write.stride_div << 16U)
                                  : 0U),
            .grid_x = gx,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, active_t, 1U);
        break;
    }
    case VELRI_OP_CONV1D: {
        uint32_t active_t = 0U;
        st = velri_op_active_rows(op, item->params, &active_t);
        if (st != VELRI_OK) return st;
        uint32_t channels = (uint32_t)op->inputs[0].dims[1];
        uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(channels, 256U));
        bool has_state = (op->num_inputs > 2U && op->input_present[2] && op->num_outputs > 1U);
        vk_conv1d_args args = {
            .x = ib[0],
            .w = ib[1],
            .state_in = has_state ? ib[2] : 0ULL,
            .y = ob[0],
            .state_out = has_state ? ob[1] : 0ULL,
            .active_t = active_t,
            .channels = channels,
            .x_stride = (uint32_t)op->inputs[0].strides[0],
            .w_stride = (uint32_t)op->inputs[1].strides[0],
            .si_stride = has_state ? (uint32_t)op->inputs[2].strides[0] : 0U,
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .so_stride = has_state ? (uint32_t)op->outputs[1].strides[0] : 0U,
            .kernel_size = op->raw.attr.conv1d.kernel_size,
            .dilation = op->raw.attr.conv1d.dilation,
            .grid_x = gx,
            .act_kind = 0U,
            .pad = 0U,
        };
        const uint32_t hist =
            (op->raw.attr.conv1d.kernel_size - 1U) * op->raw.attr.conv1d.dilation;
        const uint32_t gy = (active_t > 32U && hist <= 32U && ib[0] != ob[0])
                                ? velri_div_ceil_u32(active_t, 32U)
                                : 1U;
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, gy, 1U);
        break;
    }
    case VELRI_OP_DELTA_RULE: {
        uint32_t active_t = 0U;
        st = velri_op_active_rows(op, item->params, &active_t);
        if (st != VELRI_OK) return st;
        uint32_t dk = op->raw.attr.delta_rule.head_dim_k;
        uint32_t dv = op->raw.attr.delta_rule.head_dim_v;
        if (dk > 512U || dv > 512U) return VELRI_ERR_UNSUPPORTED;
        float eps = (op->raw.attr.delta_rule.eps > 0.0f) ? op->raw.attr.delta_rule.eps : 1e-6f;
        float q_scale = (op->raw.attr.delta_rule.q_scale != 0.0f)
                            ? op->raw.attr.delta_rule.q_scale
                            : (1.0f / sqrtf((float)dk));
        vk_delta_rule_args args = {
            .q = ib[0],
            .k = ib[1],
            .v = ib[2],
            .g = ib[3],
            .beta = ib[4],
            .state_in = ib[5],
            .y = ob[0],
            .state_out = ob[1],
            .active_t = active_t,
            .n_k_heads = op->raw.attr.delta_rule.n_k_heads,
            .n_v_heads = op->raw.attr.delta_rule.n_v_heads,
            .d_k = dk,
            .d_v = dv,
            .q_stride = (uint32_t)op->inputs[0].strides[0],
            .k_stride = (uint32_t)op->inputs[1].strides[0],
            .v_stride = (uint32_t)op->inputs[2].strides[0],
            .g_stride = (uint32_t)op->inputs[3].strides[0],
            .beta_stride = (uint32_t)op->inputs[4].strides[0],
            .y_stride = (uint32_t)op->outputs[0].strides[0],
            .eps = eps,
            .q_scale = q_scale,
            .l2_norm_qk = op->raw.attr.delta_rule.l2_norm_qk ? 1U : 0U,
        };
        uint32_t gx = op->raw.attr.delta_rule.n_v_heads;
        uint32_t gy = velri_div_ceil_u32(dv, 128U);
        VkPipeline dr_pipe = pipe0;
        if (active_t == 1U && dk <= 128U && (dv & 3U) == 0U && plan &&
            plan->alt_pipe_id == PIPE_DELTA_RULE_DECODE_F32) {
            VkPipeline dp = velri_vk_get_pipe(dev, PIPE_DELTA_RULE_DECODE_F32);
            if (dp != VK_NULL_HANDLE) {
                dr_pipe = dp;
                gy = velri_div_ceil_u32(dv, 16U);
            }
        } else if (active_t >= 16U && dk <= 128U && plan &&
                   (plan->stage2_prefill_pipe_id == PIPE_DELTA_RULE_PREFILL_CM_F32 ||
                    plan->stage2_prefill_pipe_id == PIPE_DELTA_RULE_PREFILL_CM_F16 ||
                    plan->stage2_prefill_pipe_id == PIPE_DELTA_RULE_PREFILL_F32)) {
            VkPipeline pp = velri_vk_get_pipe(dev, plan->stage2_prefill_pipe_id);
            if (pp != VK_NULL_HANDLE) {
                dr_pipe = pp;
                uint32_t v_tile =
                    (plan->stage2_prefill_pipe_id == PIPE_DELTA_RULE_PREFILL_F32) ? 16U : 32U;
                gy = velri_div_ceil_u32(dv, v_tile);
            }
        }
        set_dispatch_stage(&out->stages[0], dr_pipe, &args, sizeof(args), gx, gy, 1U);
        break;
    }
    case VELRI_OP_TOPK: {
        if (op->raw.attr.topk.dynamic_kv && paged && paged->active) {
            return VELRI_ERR_UNSUPPORTED;
        }
        uint32_t rows = 0U, kv_pos = 0U;
        st = velri_op_active_rows(op, item->params, &rows);
        if (st != VELRI_OK) return st;
        if (op->raw.attr.topk.dynamic_kv) {
            st = velri_op_resolve_kv_pos(item->params, &kv_pos);
            if (st != VELRI_OK) return st;
        }
        uint32_t gx = velri_vk_clamp_gx(dev, rows);
        vk_topk_args args = {
            .scores = ib[0],
            .indices = ob[0],
            .values = ob[1],
            .step_params = op->raw.attr.topk.dynamic_kv ? step_params_bda : 0ULL,
            .rows = rows,
            .cols = (uint32_t)op->inputs[0].dims[1],
            .k = op->raw.attr.topk.k,
            .scores_stride = (uint32_t)op->inputs[0].strides[0],
            .idx_stride = (uint32_t)op->outputs[0].strides[0],
            .val_stride = (uint32_t)op->outputs[1].strides[0],
            .pre_act = (uint32_t)op->raw.attr.topk.pre_act,
            .renormalize = op->raw.attr.topk.renormalize ? 1U : 0U,
            .dynamic_kv = op->raw.attr.topk.dynamic_kv ? 1U : 0U,
            .kv_pos = (op->raw.attr.topk.dynamic_kv && step_params_bda) ? 0U : kv_pos,
            .kv_block_div = op->raw.attr.topk.kv_block_div,
            .kv_causal = op->raw.attr.topk.kv_causal ? 1U : 0U,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_INDEXED_LINEAR: {
        uint32_t active_t = 0U;
        st = velri_op_active_rows(op, item->params, &active_t);
        if (st != VELRI_OK) return st;
        bool x_is_3d = (op->inputs[0].rank == 3U);
        bool red = op->raw.attr.indexed_linear.reduce_sum;
        bool has_wt = (op->num_inputs > 3U && op->input_present[3]);
        uint32_t r_cnt = (uint32_t)op->inputs[2].dims[1];
        uint32_t n_exp = (uint32_t)op->inputs[1].dims[0];
        uint32_t m_dim = (uint32_t)op->inputs[1].dims[1];
        uint32_t k_dim = (uint32_t)op->inputs[1].dims[2];
        uint64_t total_work =
            red ? ((uint64_t)active_t * (uint64_t)m_dim)
                : ((uint64_t)active_t * (uint64_t)r_cnt * (uint64_t)m_dim);
        uint32_t waves_per_wg = (dev->subgroup_size > 0U && dev->subgroup_size <= 128U)
                                    ? (128U / dev->subgroup_size)
                                    : 1U;
        uint64_t raw_gx = (total_work + (uint64_t)waves_per_wg - 1ULL) / (uint64_t)waves_per_wg;
        uint32_t gx = (raw_gx > (uint64_t)dev->max_wg_count[0])
                          ? dev->max_wg_count[0]
                          : (raw_gx == 0ULL ? 1U : (uint32_t)raw_gx);
        vk_indexed_linear_args args = {
            .x = ib[0],
            .w = ib[1],
            .indices = ib[2],
            .weights = has_wt ? ib[3] : 0ULL,
            .y = ob[0],
            .active_t = active_t,
            .r_count = r_cnt,
            .n_experts = n_exp,
            .m_dim = m_dim,
            .k_dim = k_dim,
            .x_t_stride = (uint32_t)op->inputs[0].strides[0],
            .x_r_stride = x_is_3d ? (uint32_t)op->inputs[0].strides[1] : 0U,
            .x_is_3d = x_is_3d ? 1U : 0U,
            .idx_stride = (uint32_t)op->inputs[2].strides[0],
            .wt_stride = has_wt ? (uint32_t)op->inputs[3].strides[0] : 0U,
            .y_t_stride = (uint32_t)op->outputs[0].strides[0],
            .y_r_stride = red ? 0U : (uint32_t)op->outputs[0].strides[1],
            .has_wt = has_wt ? 1U : 0U,
            .reduce_sum = red ? 1U : 0U,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    case VELRI_OP_AXIS_OP: {
        uint32_t active_t = 0U;
        st = velri_op_active_rows(op, item->params, &active_t);
        if (st != VELRI_OK) return st;
        bool has_b = (op->num_inputs > 1U && op->input_present[1]);
        uint32_t gy = (uint32_t)op->outputs[0].dims[1];
        uint32_t dy = (uint32_t)op->outputs[0].dims[2];
        uint32_t gx = 1U;
        if (op->raw.attr.axis_op.op == VELRI_AXIS_SUM_D) {
            uint64_t total_tg = (uint64_t)active_t * (uint64_t)gy;
            if (total_tg > (uint64_t)UINT32_MAX) return VELRI_ERR_OVERFLOW;
            gx = velri_vk_clamp_gx(dev, (uint32_t)total_tg);
        } else {
            uint64_t total = (uint64_t)active_t * (uint64_t)gy * (uint64_t)dy;
            uint64_t raw_gx = (total + 255ULL) / 256ULL;
            gx = (raw_gx > (uint64_t)dev->max_wg_count[0])
                     ? dev->max_wg_count[0]
                     : (raw_gx == 0ULL ? 1U : (uint32_t)raw_gx);
        }
        vk_axis_op_args args = {
            .a = ib[0],
            .b = has_b ? ib[1] : 0ULL,
            .y = ob[0],
            .op_kind = (uint32_t)op->raw.attr.axis_op.op,
            .active_t = active_t,
            .a_s0 = (uint32_t)op->inputs[0].strides[0],
            .a_s1 = (uint32_t)op->inputs[0].strides[1],
            .b_s0 = has_b ? (uint32_t)op->inputs[1].strides[0] : 0U,
            .b_s1 = has_b ? (uint32_t)op->inputs[1].strides[1] : 0U,
            .y_s0 = (uint32_t)op->outputs[0].strides[0],
            .y_s1 = (uint32_t)op->outputs[0].strides[1],
            .ga = (uint32_t)op->inputs[0].dims[1],
            .da = (uint32_t)op->inputs[0].dims[2],
            .tb = has_b ? (uint32_t)op->inputs[1].dims[0] : 0U,
            .gb = has_b ? (uint32_t)op->inputs[1].dims[1] : 0U,
            .db = has_b ? (uint32_t)op->inputs[1].dims[2] : 0U,
            .gy = gy,
            .dy = dy,
            .scale = op->raw.attr.axis_op.scale,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe0, &args, sizeof(args), gx, 1U, 1U);
        break;
    }
    default:
        return VELRI_ERR_UNSUPPORTED;
    }
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_fwht_op(velri_backend_device *dev, const velri_submit_item *item,
                                   const struct velri_prepared_op *plan, const uint64_t *ib,
                                   const uint64_t *ob, vk_encoded_dispatch *out) {
    const velri_resolved_op *op = item->op;
    uint32_t rows = 0U;
    velri_status st = velri_op_active_rows(op, item->params, &rows);
    if (st != VELRI_OK) return st;
    uint32_t suh_mode = velri_op_fwht_suh_mode(op);
    uint32_t bs = (uint32_t)op->raw.attr.fwht.block_size;
    uint32_t x_cols = (uint32_t)op->inputs[0].dims[1];
    uint32_t y_cols = (uint32_t)op->outputs[0].dims[1];

    VkPipeline pipe0 = velri_vk_get_pipe(dev, plan->pipe_id);
    if (!pipe0) return VELRI_ERR_UNSUPPORTED;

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
    vk_ortho_dct_fwht_args s0 = {
        .x = ib[0], .suh = (suh_mode != VELRI_FWHT_SUH_NONE) ? ib[1] : 0ULL, .y = ob[0],
        .rows = rows, .x_cols = x_cols, .y_cols = y_cols, .p2 = 0U, .q = 1U, .b_stride = 1U,
        .x_stride = (uint32_t)op->inputs[0].strides[0],
        .y_stride = (uint32_t)op->outputs[0].strides[0],
        .suh_mode = suh_mode, .flags = base_flags, .block_size = 0U, .inv_sqrt = 1.0f, .pad = 0U,
    };
    if (bs >= 1U) {
        s0.flags = base_flags | 2U;
        s0.block_size = bs;
        s0.inv_sqrt = (bs > 1U) ? (1.0f / sqrtf((float)bs)) : 1.0f;
        uint32_t gx = (bs == 1U) ? velri_div_ceil_u32(y_cols, 256U) : (y_cols / bs);
        set_dispatch_stage(&out->stages[0], pipe0, &s0, sizeof(s0), gx, rows, 1U);
        out->num_stages = 1U;
        return VELRI_OK;
    }

    uint32_t p2 = y_cols & (~y_cols + 1U);
    uint32_t q = y_cols / p2;
    s0.q = q;
    if (p2 <= 4096U) {
        s0.p2 = p2;
        s0.inv_sqrt = 1.0f / sqrtf((float)p2);
        set_dispatch_stage(&out->stages[0], pipe0, &s0, sizeof(s0), q, rows, 1U);
        out->num_stages = 1U;
        return VELRI_OK;
    }

    VkPipeline pipe1 = velri_vk_get_pipe(dev, PIPE_ORTHO_HADAMARD_STRIDED_F32);
    if (!pipe1) return VELRI_ERR_UNSUPPORTED;
    uint32_t b1 = 0U, b2 = 0U;
    velri_vk_factor_large_p2(p2, &b1, &b2);
    s0.p2 = b2;
    s0.b_stride = b1;
    s0.flags = base_flags | 4U;
    s0.inv_sqrt = 1.0f / sqrtf((float)b2);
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

static velri_status encode_add_rmsnorm_region(velri_backend_device *dev,
                                              const velri_submit_item *item,
                                              const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                              const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                              vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status st = velri_region_validate(reg);
        if (st != VELRI_OK) return st;
        st = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (st != VELRI_OK) return st;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;

    const uint32_t dim = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t ys = (uint32_t)reg->outputs[1].strides[0];
    const uint32_t gx = velri_vk_clamp_gx(dev, rows);
    const bool has_w = (reg->num_inputs > 2U && reg->input_present[2]);

    const bool use_fused_quant =
        (plan.pipe_id == PIPE_ADD_RMS_QUANT) && has_w &&
        (((ob[0] | ib[1] | ib[2] | ob[1]) & 15ULL) == 0ULL) && ((ob[2] & 3ULL) == 0ULL);
    if (use_fused_quant) {
        vk_add_rms_quant_args args = {
            .residual = ob[0],
            .delta = ib[1],
            .weight = ib[2],
            .normalized = ob[1],
            .quantized = ob[2],
            .scale = ob[3],
            .rows = rows,
            .dim = dim,
            .y_stride = ys,
            .xi8_stride = (uint32_t)reg->outputs[2].strides[0],
            .eps = reg->raw.attr.add_rmsnorm.eps,
            .unit_offset = reg->raw.attr.add_rmsnorm.unit_offset ? 1U : 0U,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
        out->num_stages = 1U;
    } else {
        const bool fallback_2stage = (plan.pipe_id == PIPE_ADD_RMS_QUANT);
        VkPipeline stage0_pipe =
            fallback_2stage ? velri_vk_get_pipe(dev, PIPE_FUSED_ADD_RMSNORM_F32) : pipe;
        if (!stage0_pipe) return VELRI_ERR_UNSUPPORTED;
        vk_fused_add_rms_norm_args args = {
            .residual_inout = ob[0],
            .x = ib[1],
            .w = has_w ? ib[2] : 0ULL,
            .y = ob[1],
            .rows = rows,
            .dim = dim,
            .r_stride = (uint32_t)reg->inputs[0].strides[0],
            .x_stride = (uint32_t)reg->inputs[1].strides[0],
            .y_stride = ys,
            .eps = reg->raw.attr.add_rmsnorm.eps,
            .has_weight = has_w ? 1U : 0U,
            .unit_offset = reg->raw.attr.add_rmsnorm.unit_offset ? 1U : 0U,
            .grid_x = gx,
            .pad = 0U,
            .residual_out = ob[0],
        };
        set_dispatch_stage(&out->stages[0], stage0_pipe, &args, sizeof(args), gx, 1U, 1U);
        out->num_stages = 1U;
        const int quant_pid =
            fallback_2stage ? PIPE_QUANTIZE_ROW_F32_I8 : plan.stage2_quant_pipe_id;
        if (quant_pid >= 0) {
            VkPipeline qpipe = velri_vk_get_pipe(dev, quant_pid);
            if (!qpipe) return VELRI_ERR_UNSUPPORTED;
            vk_quantize_row_args qargs = {
                .x = ob[1],
                .x_i8 = ob[2],
                .scale_out = ob[3],
                .rows = rows,
                .k = dim,
                .x_stride = ys,
                .xi8_stride = (uint32_t)reg->outputs[2].strides[0],
                .grid_x = gx,
            };
            set_dispatch_stage(&out->stages[1], qpipe, &qargs, sizeof(qargs), gx, 1U, 1U);
            out->num_stages = 2U;
        }
    }
    return VELRI_OK;
}

static velri_status encode_norm_quant_region(velri_backend_device *dev,
                                             const velri_submit_item *item,
                                             const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                             const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                             vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status st = velri_region_validate(reg);
        if (st != VELRI_OK) return st;
        st = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (st != VELRI_OK) return st;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;

    const bool has_w = (reg->num_inputs > 1U && reg->input_present[1]);
    if (!has_w || ((ib[0] | ib[1] | ob[0]) & 15ULL) != 0ULL || (ob[1] & 3ULL) != 0ULL) {
        return VELRI_ERR_INVALID;
    }
    const uint32_t gx = velri_vk_clamp_gx(dev, rows);
    vk_rms_quant_args args = {
        .x = ib[0],
        .weight = ib[1],
        .normalized = ob[0],
        .quantized = ob[1],
        .scale = ob[2],
        .rows = rows,
        .dim = (uint32_t)reg->inputs[0].dims[1],
        .x_stride = (uint32_t)reg->inputs[0].strides[0],
        .y_stride = (uint32_t)reg->outputs[0].strides[0],
        .xi8_stride = (uint32_t)reg->outputs[1].strides[0],
        .eps = reg->raw.attr.norm_quant.eps,
        .unit_offset = reg->raw.attr.norm_quant.unit_offset ? 1U : 0U,
        .grid_x = gx,
        .pad = 0U,
    };
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_gated_act_region(velri_backend_device *dev,
                                            const velri_submit_item *item,
                                            const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                            const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                            vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status st = velri_region_validate(reg);
        if (st != VELRI_OK) return st;
        st = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (st != VELRI_OK) return st;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    const bool use_fused_quant =
        (plan.pipe_id == PIPE_GATED_SILU_QUANT) &&
        (((ib[0] | ib[1] | ob[0]) & 15ULL) == 0ULL) && ((ob[1] & 3ULL) == 0ULL);
    if (use_fused_quant) {
        uint32_t rows = 0U;
        velri_status st = velri_region_active_rows(reg, item->params, &rows);
        if (st != VELRI_OK) return st;
        const uint32_t gx = velri_vk_clamp_gx(dev, rows);
        vk_gated_silu_quant_args args = {
            .gate = ib[0],
            .up = ib[1],
            .y = ob[0],
            .x_i8 = ob[1],
            .scale_out = ob[2],
            .rows = rows,
            .k = (uint32_t)reg->inputs[0].dims[1],
            .xi8_stride = (uint32_t)reg->outputs[1].strides[0],
            .clamp_limit = reg->raw.attr.gated_act.clamp_limit,
            .act_kind = (reg->raw.attr.gated_act.act_kind == VELRI_ACT_GELU_TANH) ? 1U : 0U,
            .grid_x = gx,
            .pad = 0U,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
        out->num_stages = 1U;
    } else {
        const bool fallback_2stage = (plan.pipe_id == PIPE_GATED_SILU_QUANT);
        VkPipeline stage0_pipe =
            fallback_2stage
                ? velri_vk_get_pipe(dev, (reg->raw.attr.gated_act.act_kind == VELRI_ACT_GELU_TANH)
                                             ? PIPE_GATED_GELU_F32
                                             : PIPE_GATED_SILU_F32)
                : pipe;
        if (!stage0_pipe) return VELRI_ERR_UNSUPPORTED;
        const bool is_strided_3d =
            reg->inputs[0].rank == 3U &&
            (!velri_tensor_view_is_contiguous(&reg->inputs[0]) ||
             !velri_tensor_view_is_contiguous(&reg->inputs[1]));
        uint32_t count = 0U;
        uint32_t gx = 1U;
        uint32_t col_dim = 0U;
        uint32_t g_rstride = 0U;
        uint32_t u_rstride = 0U;
        if (is_strided_3d) {
            uint32_t active_t = 0U;
            velri_status st = velri_region_active_rows(reg, item->params, &active_t);
            if (st != VELRI_OK) return st;
            const uint32_t r_cnt = (uint32_t)reg->inputs[0].dims[1];
            col_dim = (uint32_t)reg->inputs[0].dims[2];
            const uint64_t num_rows64 = (uint64_t)active_t * (uint64_t)r_cnt;
            const uint64_t count64 = num_rows64 * (uint64_t)col_dim;
            if (num_rows64 > UINT32_MAX || count64 > UINT32_MAX) return VELRI_ERR_OVERFLOW;
            count = (uint32_t)count64;
            const uint32_t col_n4 = velri_div_ceil_u32(col_dim, 4U);
            const uint64_t total_v4 = num_rows64 * (uint64_t)col_n4;
            if (total_v4 > UINT32_MAX) return VELRI_ERR_OVERFLOW;
            gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total_v4, 256U));
            g_rstride = (uint32_t)reg->inputs[0].strides[1];
            u_rstride = (uint32_t)reg->inputs[1].strides[1];
        } else {
            velri_status st =
                velri_region_effective_elemwise_count(reg, &reg->inputs[0], item->params, &count);
            if (st != VELRI_OK) return st;
            gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(velri_div_ceil_u32(count, 4U), 256U));
        }
        vk_gated_mlp_args args = {
            .gate = ib[0],
            .up = ib[1],
            .y = ob[0],
            .count = count,
            .clamp_limit = reg->raw.attr.gated_act.clamp_limit,
            .grid_x = gx,
            .col_dim = col_dim,
            .gate_row_stride = g_rstride,
            .up_row_stride = u_rstride,
        };
        set_dispatch_stage(&out->stages[0], stage0_pipe, &args, sizeof(args), gx, 1U, 1U);
        out->num_stages = 1U;
        const int quant_pid =
            fallback_2stage ? PIPE_QUANTIZE_ROW_F32_I8 : plan.stage2_quant_pipe_id;
        if (quant_pid >= 0) {
            VkPipeline qpipe = velri_vk_get_pipe(dev, quant_pid);
            if (!qpipe) return VELRI_ERR_UNSUPPORTED;
            uint32_t rows = 0U;
            velri_status st = velri_region_active_rows(reg, item->params, &rows);
            if (st != VELRI_OK) return st;
            const uint32_t qgx = velri_vk_clamp_gx(dev, rows);
            vk_quantize_row_args qargs = {
                .x = ob[0],
                .x_i8 = ob[1],
                .scale_out = ob[2],
                .rows = rows,
                .k = (uint32_t)reg->inputs[0].dims[1],
                .x_stride = (uint32_t)reg->outputs[0].strides[0],
                .xi8_stride = (uint32_t)reg->outputs[1].strides[0],
                .grid_x = qgx,
            };
            set_dispatch_stage(&out->stages[1], qpipe, &qargs, sizeof(qargs), qgx, 1U, 1U);
            out->num_stages = 2U;
        }
    }
    return VELRI_OK;
}

static velri_status encode_multi_linear_region(velri_backend_device *dev,
                                                 const velri_submit_item *item,
                                                 const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                 const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                 vk_arg_writer *args_w,
                                                 vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;

    const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.multi_linear.desc);
    const uint32_t np = reg->raw.attr.multi_linear.num_projs;
    const uint32_t k = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t xs = (uint32_t)reg->inputs[0].strides[0];
    const uint32_t ws0 = (uint32_t)reg->inputs[2].strides[0];

    /* Prefill W8A8 CoopMat Multi (single merged dispatch across 2-3 projections). */
    if (lm == VELRI_LIN_W8A8_F32 && args_w && rows >= 64U && k >= 128U && (k & 127U) == 0U &&
        ((xs | ws0) & 15U) == 0U && (ib[0] & 15ULL) == 0ULL) {
        bool aligned = true;
        uint32_t gx128[3] = {0U, 0U, 0U}, total_gx128 = 0U;
        for (uint32_t p = 0U; p < np; ++p) {
            const uint32_t wi = velri_region_proj_w_idx(p);
            const uint32_t mp = (uint32_t)reg->inputs[wi].dims[0];
            if (mp < 64U || (uint32_t)reg->inputs[wi].strides[0] != ws0 ||
                (ib[wi] & 15ULL) != 0ULL) {
                aligned = false;
                break;
            }
            gx128[p] = velri_div_ceil_u32(mp, 128U);
            total_gx128 += gx128[p];
        }
        if (aligned) {
            const uint32_t gy128 = velri_div_ceil_u32(rows, 128U);
            const uint64_t tiles128 = (uint64_t)total_gx128 * (uint64_t)gy128;
            uint64_t k128_ceil = ((uint64_t)dev->target_wgs * 2ULL) / 5ULL;
            if (k128_ceil < 64ULL) k128_ceil = 64ULL;

            int pipe_id = -1;
            uint32_t gx = 0U, gy = 0U, off1 = 0U, off2 = 0U;
            if (rows >= 128U && tiles128 >= k128_ceil &&
                velri_vk_get_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI) != VK_NULL_HANDLE) {
                pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI;
                gx = total_gx128; gy = gy128; off1 = gx128[0]; off2 = gx128[0] + gx128[1];
            } else if (rows >= 128U && tiles128 >= 48ULL &&
                       velri_vk_get_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_K128) != VK_NULL_HANDLE) {
                pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_K128;
                gx = total_gx128; gy = gy128; off1 = gx128[0]; off2 = gx128[0] + gx128[1];
            } else if (velri_vk_get_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128) !=
                       VK_NULL_HANDLE) {
                uint32_t gx64[3] = {0U, 0U, 0U}, total_gx64 = 0U;
                for (uint32_t p = 0U; p < np; ++p) {
                    gx64[p] = velri_div_ceil_u32(
                        (uint32_t)reg->inputs[velri_region_proj_w_idx(p)].dims[0], 64U);
                    total_gx64 += gx64[p];
                }
                uint32_t gy64 = velri_div_ceil_u32(rows, 64U);
                if ((uint64_t)total_gx64 * (uint64_t)gy64 >= 48ULL) {
                    pipe_id = PIPE_GEMM_COOPMAT_W8A8_MULTI_64_K128;
                    gx = total_gx64; gy = gy64; off1 = gx64[0]; off2 = gx64[0] + gx64[1];
                }
            }
            if (pipe_id >= 0 && gx > 0U && gy > 0U && gx <= dev->max_wg_count[0] &&
                gy <= dev->max_wg_count[1]) {
                uint64_t slab_bda = 0ULL;
                vk_w8_prefill_multi_slab *sa = (vk_w8_prefill_multi_slab *)
                    velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
                if (!sa) return VELRI_ERR_NOMEM;
                memset(sa, 0, sizeof(*sa));
                sa->x = ib[0];
                sa->x_scale = ib[1];
#define FILL_ML_PROJ(P)                                                                            \
    do {                                                                                           \
        const uint32_t wi_ = velri_region_proj_w_idx(P);                                           \
        const uint32_t bi_ = velri_region_proj_b_idx(P);                                           \
        const uint32_t wsi_ = velri_region_proj_ws_idx(P);                                         \
        const bool hb_ = reg->input_present[bi_];                                                  \
        sa->w##P = ib[wi_]; sa->ws##P = ib[wsi_]; sa->b##P = hb_ ? ib[bi_] : 0ULL;                 \
        sa->y##P = ob[P]; sa->m##P = (uint32_t)reg->inputs[wi_].dims[0];                           \
        sa->ys##P = (uint32_t)reg->outputs[P].strides[0];                                          \
        sa->fl##P = 6U | (hb_ ? 1U : 0U);                                                          \
    } while (0)
                FILL_ML_PROJ(0);
                FILL_ML_PROJ(1);
                if (np > 2U) FILL_ML_PROJ(2);
#undef FILL_ML_PROJ
                sa->rows = rows;
                sa->k = k;
                sa->x_stride = xs;
                sa->w_stride = ws0;
                sa->n_proj = np;
                sa->tile_off1 = off1;
                sa->tile_off2 = off2;
                sa->total_grid_x = gx;
                vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
                set_dispatch_stage(&out->stages[0], velri_vk_get_pipe(dev, pipe_id), &push,
                                   sizeof(push), gx, gy, 1U);
                out->num_stages = 1U;
                return VELRI_OK;
            }
        }
    }

    /* Concurrent single-stage projections across W8A8 and dense (F32 / F32xF16W / F32xBF16W). */
    for (uint32_t p = 0U; p < np; ++p) {
        const uint32_t wi = velri_region_proj_w_idx(p);
        const uint32_t bi = velri_region_proj_b_idx(p);
        const uint32_t wsi = velri_region_proj_ws_idx(p);
        const uint32_t mp = (uint32_t)reg->inputs[wi].dims[0];
        const uint32_t wsp = (uint32_t)reg->inputs[wi].strides[0];
        const uint32_t ysp = (uint32_t)reg->outputs[p].strides[0];
        const bool hb = reg->input_present[bi];
        const bool is_w8 = (lm == VELRI_LIN_W8A8_F32);
        const uint32_t fl = (is_w8 ? 6U : 0U) | (hb ? VELRI_EP_FLAG_BIAS : 0U);

        VkPipeline pipe = VK_NULL_HANDLE;
        int active_pipe_id = -1;
        uint32_t gx = 1U, gy = 1U;
        if (is_w8) {
            if (rows >= 33U && k >= 64U && ((k | xs | wsp) & 15U) == 0U &&
                ((ib[0] | ib[wi]) & 15ULL) == 0ULL &&
                velri_div_ceil_u32(mp, 64U) <= dev->max_wg_count[0] &&
                (pipe = velri_vk_get_pipe(dev, PIPE_GEMM_COOPMAT_W8A8_64)) != VK_NULL_HANDLE) {
                active_pipe_id = PIPE_GEMM_COOPMAT_W8A8_64;
            } else if (rows >= 2U && rows <= 32U && k >= 128U && (k & 127U) == 0U &&
                       (mp & 31U) == 0U && ((xs | wsp) & 15U) == 0U &&
                       ((ib[0] | ib[wi]) & 15ULL) == 0ULL &&
                       velri_div_ceil_u32(mp, 32U) <= dev->max_wg_count[0] &&
                       (pipe = velri_vk_get_pipe(dev, PIPE_GEMM_SHORT_W8A8)) != VK_NULL_HANDLE) {
                active_pipe_id = PIPE_GEMM_SHORT_W8A8;
            } else {
                active_pipe_id = PIPE_GEMV_W8A8;
                pipe = velri_vk_get_pipe(dev, PIPE_GEMV_W8A8);
            }
        } else if (lm == VELRI_LIN_F32) {
            active_pipe_id = (rows <= 2U) ? PIPE_GEMV_F32 : plan.pipe_id;
            if (active_pipe_id == PIPE_GEMM_F32 && dev->allow_f16_matmul &&
                velri_vk_load_pipe(dev, PIPE_GEMM_F32_AS_F16) != VK_NULL_HANDLE &&
                velri_vk_mixed_gemm_fits(dev, rows, mp)) {
                active_pipe_id = PIPE_GEMM_F32_AS_F16;
            }
            if (active_pipe_id == PIPE_GEMM_F32 && rows >= 96U && mp >= 128U &&
                velri_vk_load_pipe(dev, PIPE_GEMM_F32_128) != VK_NULL_HANDLE) {
                active_pipe_id = PIPE_GEMM_F32_128;
            }
            if (active_pipe_id == PIPE_GEMM_F32 && rows >= 3U && rows <= 32U) {
                const bool vector_inputs = !((ib[0] | ib[wi]) & 15ULL) && !((k | xs | wsp) & 3U);
                int prompt_pipe = active_pipe_id;
                if (rows <= 16U) {
                    prompt_pipe = vector_inputs ? PIPE_GEMV_ROWS_F32 : PIPE_GEMV_F32;
                } else if (vector_inputs && k % 16U == 0U &&
                           velri_div_ceil_u32(mp, 64U) <= dev->max_wg_count[0]) {
                    prompt_pipe = PIPE_GEMM_SHORT_F32;
                }
                if (prompt_pipe != active_pipe_id) {
                    pipe = velri_vk_load_pipe(dev, prompt_pipe);
                    if (pipe) active_pipe_id = prompt_pipe;
                }
            }
            if (!pipe) pipe = velri_vk_load_pipe(dev, active_pipe_id);
            if (!pipe) pipe = velri_vk_get_pipe(dev, active_pipe_id);
        } else if (lm == VELRI_LIN_F32X_F16W || lm == VELRI_LIN_F32X_BF16W) {
            active_pipe_id =
                velri_vk_select_coopmat_pipe(dev, lm, rows, mp, k, nullptr, nullptr, nullptr,
                                             nullptr);
            if (active_pipe_id >= 0) {
                pipe = velri_vk_load_pipe(dev, active_pipe_id);
                if (!pipe) pipe = velri_vk_get_pipe(dev, active_pipe_id);
            }
        } else {
            return VELRI_ERR_UNSUPPORTED;
        }
        if (!pipe || active_pipe_id < 0) return VELRI_ERR_UNSUPPORTED;
        linear_grid_for_pipe(dev, active_pipe_id, rows, mp, &gx, &gy);

        vk_linear_args args = {
            .x = ib[0], .w = ib[wi], .bias = hb ? ib[bi] : 0ULL,
            .x_scale = is_w8 ? ib[1] : 0ULL, .w_scale = is_w8 ? ib[wsi] : 0ULL, .y = ob[p],
            .rows = rows, .m = mp, .k = k, .x_stride = xs, .w_stride = wsp, .y_stride = ysp,
            .flags = fl, .split_k = 1U, .residual = 0ULL, .grid_x = gx, .pad = 0U,
        };
        if (!args.bias &&
            (active_pipe_id == PIPE_GEMV_ROWS_F32 || active_pipe_id == PIPE_GEMM_SHORT_F32)) {
            args.bias = args.w;
        }
        set_dispatch_stage(&out->stages[p], pipe, &args, sizeof(args), gx, gy, 1U);
        out->stages[p].no_barrier_before = (p > 0U);
    }
    out->num_stages = np;
    return VELRI_OK;
}

static velri_status encode_rope_qk_region(velri_backend_device *dev, const velri_submit_item *item,
                                          const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                          const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                          uint64_t step_params_bda,
                                          const vk_paged_batch_bdas *paged,
                                          vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;
    uint32_t nt = 0U, pos = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &nt);
    if (st == VELRI_OK) {
        st = validate_rope_table_bounds(&reg->inputs[2], &reg->inputs[3],
                                        reg->raw.attr.rope_qk.rotary_dim,
                                        reg->raw.attr.rope_qk.pos_offset, nt,
                                        reg->raw.attr.rope_qk.freq_mode, item->params, &pos);
    }
    if (st != VELRI_OK) return st;
    const uint32_t rd = (uint32_t)reg->raw.attr.rope_qk.rotary_dim;
    const velri_rope_mode mode = reg->raw.attr.rope_qk.mode;
    const bool fm = reg->raw.attr.rope_qk.freq_mode;
    encode_rope_stage(dev, pipe, &reg->inputs[0], &reg->outputs[0], ib[0], ib[2], ib[3], ob[0], nt,
                      pos, rd, mode, fm, step_params_bda, paged, false, &out->stages[0]);
    encode_rope_stage(dev, pipe, &reg->inputs[1], &reg->outputs[1], ib[1], ib[2], ib[3], ob[1], nt,
                      pos, rd, mode, fm, step_params_bda, paged, true, &out->stages[1]);
    out->num_stages = 2U;
    return VELRI_OK;
}

static velri_status encode_qkv_proj_region(velri_backend_device *dev, const velri_submit_item *item,
                                           const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                           const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                           uint64_t step_params_bda,
                                           const vk_paged_batch_bdas *paged, vk_arg_writer *args_w,
                                           vk_encoded_dispatch *out) {
    if (paged && paged->active) return VELRI_ERR_UNSUPPORTED;
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe || !args_w) return VELRI_ERR_UNSUPPORTED;
    uint32_t rows = 0U, pos = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    if (rows != 1U) return VELRI_ERR_UNSUPPORTED;
    if (((ib[0] | ib[2] | ib[5] | ib[8]) & 15ULL) != 0ULL) return VELRI_ERR_INVALID;
    st = validate_rope_table_bounds(&reg->inputs[11], &reg->inputs[12],
                                    reg->raw.attr.qkv_proj.rotary_dim,
                                    reg->raw.attr.qkv_proj.pos_offset, rows,
                                    reg->raw.attr.qkv_proj.freq_mode, item->params, &pos);
    if (st != VELRI_OK) return st;

    const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.qkv_proj.desc);
    const uint32_t w_fmt = (lm == VELRI_LIN_F32) ? 0U : ((lm == VELRI_LIN_F32X_F16W) ? 1U : 2U);
    const uint32_t k = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t qh = reg->raw.attr.qkv_proj.n_heads;
    const uint32_t kvh = reg->raw.attr.qkv_proj.n_kv_heads;
    const uint32_t hd = reg->raw.attr.qkv_proj.head_dim;

    const uint64_t pairs = ((uint64_t)qh + 2ULL * (uint64_t)kvh) * (uint64_t)(hd / 2U);
    if (pairs == 0ULL || pairs > (uint64_t)UINT32_MAX) return VELRI_ERR_OVERFLOW;
    const uint32_t gx = velri_vk_clamp_gx(
        dev, velri_div_ceil_u32((uint32_t)pairs, VK_ROW_WG_SIZE / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_qkv_slab_args *sa =
        (vk_qkv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return VELRI_ERR_NOMEM;
    *sa = (vk_qkv_slab_args){
        .x = ib[0], .qw = ib[2], .kw = ib[5], .vw = ib[8],
        .q_bias = reg->input_present[3] ? ib[3] : 0ULL,
        .k_bias = reg->input_present[6] ? ib[6] : 0ULL,
        .v_bias = reg->input_present[9] ? ib[9] : 0ULL,
        .q = ob[0], .k = ob[1], .v = ob[2],
        .c = ib[11], .s = ib[12],
        .k_cache = 0ULL, .v_cache = 0ULL,
        .step = step_params_bda,
        .norm_weight = 0ULL, .norm_y = 0ULL,
        .k4 = k / 4U, .q_heads = qh, .kv_heads = kvh, .head_dim = hd,
        .max_ctx = 0U, .pos = pos, .kv_pos = 0U,
        .w_fmt = w_fmt, .flags = reg->raw.attr.qkv_proj.freq_mode ? 16U : 0U, .eps = 0.0f,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_gated_mlp_region(velri_backend_device *dev,
                                            const velri_submit_item *item,
                                            const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                            const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                            vk_arg_writer *args_w, vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe || !args_w) return VELRI_ERR_UNSUPPORTED;
    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    if (rows != 1U) return VELRI_ERR_UNSUPPORTED;
    if (((ib[0] | ib[2] | ib[5]) & 15ULL) != 0ULL) return VELRI_ERR_INVALID;

    const velri_linear_mode lm = velri_linear_classify(&reg->raw.attr.gated_mlp.desc);
    const uint32_t w_fmt = (lm == VELRI_LIN_F32) ? 0U : ((lm == VELRI_LIN_F32X_F16W) ? 1U : 2U);
    const uint32_t m = (uint32_t)reg->inputs[2].dims[0];
    const uint32_t k = (uint32_t)reg->inputs[0].dims[1];
    size_t ws_bytes_sz = 0U;
    if (velri_mul_overflow_size(reg->inputs[2].strides[0], velri_dtype_bytes(reg->inputs[2].dtype),
                                &ws_bytes_sz) ||
        ws_bytes_sz > (size_t)UINT32_MAX) {
        return VELRI_ERR_OVERFLOW;
    }
    const uint32_t ws_bytes = (uint32_t)ws_bytes_sz;
    const uint32_t gx =
        velri_vk_clamp_gx(dev, velri_div_ceil_u32(m, VK_ROW_WG_SIZE / dev->subgroup_size));
    uint64_t slab_bda = 0ULL;
    vk_gated_gemv_slab_args *sa =
        (vk_gated_gemv_slab_args *)velri_vk_arg_writer_alloc(args_w, sizeof(*sa), &slab_bda);
    if (!sa) return VELRI_ERR_NOMEM;
    *sa = (vk_gated_gemv_slab_args){
        .x = ib[0], .gate_w = ib[2], .up_w = ib[5],
        .gate_bias = reg->input_present[3] ? ib[3] : 0ULL,
        .up_bias = reg->input_present[6] ? ib[6] : 0ULL,
        .up = 0ULL, .y = ob[0],
        .norm_weight = 0ULL, .norm_y = 0ULL,
        .m = m, .k4 = k / 4U, .w_stride_bytes = ws_bytes,
        .w_fmt = w_fmt,
        .flags = (reg->raw.attr.gated_mlp.act_kind == VELRI_ACT_GELU_TANH) ? 2U : 0U,
        .clamp_limit = reg->raw.attr.gated_mlp.clamp_limit,
        .eps = 0.0f, .pad = 0U,
    };
    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = gx, .pad = 0U};
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_linear_residual_region(velri_backend_device *dev,
                                                  const velri_submit_item *item,
                                                  const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                  const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                  vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;
    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    if (rows != 1U) return VELRI_ERR_UNSUPPORTED;

    const uint32_t m = (uint32_t)reg->inputs[1].dims[0];
    const uint32_t k = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t gx = velri_vk_gemv_grid_x(dev, m);
    const bool has_b = reg->input_present[2];
    const bool has_xs = reg->input_present[3];
    const bool has_ws = reg->input_present[4];
    const uint32_t flags = (has_b ? 1U : 0U) | (has_xs ? 2U : 0U) | (has_ws ? 4U : 0U);
    vk_linear_args args = {
        .x = ib[0], .w = ib[1], .bias = has_b ? ib[2] : 0ULL,
        .x_scale = has_xs ? ib[3] : 0ULL, .w_scale = has_ws ? ib[4] : 0ULL,
        .y = 0ULL, .rows = 1U, .m = m, .k = k,
        .x_stride = (uint32_t)reg->inputs[0].strides[0],
        .w_stride = (uint32_t)reg->inputs[1].strides[0],
        .y_stride = (uint32_t)reg->outputs[0].strides[0],
        .flags = flags, .grid_x = gx, .residual = ob[0],
    };
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static inline bool bda_ranges_overlap(uint64_t a0, size_t alen, uint64_t b0, size_t blen) {
    if (alen == 0U || blen == 0U) return false;
    if (a0 > UINT64_MAX - (uint64_t)alen || b0 > UINT64_MAX - (uint64_t)blen) return true;
    return (a0 < b0 + (uint64_t)blen) && (b0 < a0 + (uint64_t)alen);
}

velri_status velri_vk_encode_stream_mix_gated(velri_backend_device *dev,
                                              const velri_submit_item *mix_item,
                                              const velri_submit_item *combine_item,
                                              const vk_stream_mix_gate_info *gate_info,
                                              bool allow_splitk, uint64_t splitk_bda,
                                              size_t splitk_cap, vk_arg_writer *args_w,
                                              vk_encoded_dispatch *out) {
    if (!dev || !mix_item || !mix_item->region ||
        mix_item->region->kind != VELRI_REGION_STREAM_MIX || !combine_item || !gate_info || !out) {
        return VELRI_ERR_UNSUPPORTED;
    }
    if (dev->subgroup_size != 32U) return VELRI_ERR_UNSUPPORTED;

    const velri_resolved_region *reg = mix_item->region;
    uint32_t active_t = 0U;
    velri_status st = velri_region_active_rows(reg, mix_item->params, &active_t);
    if (st != VELRI_OK) return st;
    if (active_t == 0U || active_t > 8U) return VELRI_ERR_UNSUPPORTED;

    const uint32_t g = reg->raw.attr.stream_mix.num_streams;
    const uint32_t gd = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t d_dim = (g > 0U) ? (gd / g) : 0U;
    const uint32_t r_dim = (uint32_t)reg->inputs[2].dims[0];
    const bool has_inj = reg->raw.attr.stream_mix.has_inject;
    if (g == 0U || d_dim == 0U || r_dim == 0U) return VELRI_ERR_UNSUPPORTED;

    uint64_t ib[VELRI_REGION_MAX_INPUTS] = {0};
    uint64_t ob[VELRI_REGION_MAX_OUTPUTS] = {0};
    for (uint32_t i = 0U; i < reg->num_inputs; ++i) {
        if (!reg->input_present[i]) continue;
        if (!velri_vk_binding_bda(&mix_item->inputs[i], &ib[i])) return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < reg->num_outputs; ++i) {
        if (!velri_vk_binding_bda(&mix_item->outputs[i], &ob[i])) return VELRI_ERR_INVALID;
    }
    uint64_t comb_in = 0ULL, combine_inject = 0ULL;
    if (!velri_vk_binding_bda(&combine_item->inputs[0], &comb_in) ||
        !velri_vk_binding_bda(&combine_item->inputs[2], &combine_inject)) {
        return VELRI_ERR_INVALID;
    }
    const uint64_t comb_out = ib[0];
    if (((ib[2] | ib[3]) & 15ULL) != 0ULL || (has_inj && (ib[4] & 15ULL) != 0ULL)) {
        return VELRI_ERR_INVALID;
    }

    const size_t xn_bytes = velri_align_up((size_t)active_t * (size_t)gd * 4U, 256U);
    const size_t lo_bytes = velri_align_up((size_t)active_t * (size_t)r_dim * 4U, 256U);
    const size_t need_bytes = xn_bytes + lo_bytes;
    if (!allow_splitk || splitk_bda == 0ULL || splitk_cap < need_bytes) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const uint64_t xn_bda = splitk_bda;
    const uint64_t lo_bda = splitk_bda + xn_bytes;

    const velri_dtype w_dt = reg->inputs[2].dtype;
    const uint32_t w_fmt =
        (w_dt == VELRI_DTYPE_F32) ? 0U : ((w_dt == VELRI_DTYPE_F16) ? 1U : 2U);
    const uint32_t dn_gx = r_dim + (has_inj ? g : 0U);
    const uint32_t up_gx = velri_div_ceil_u32(d_dim, 2U);
    const uint32_t consumed_n = gate_info->total_consumed ? gate_info->total_consumed : 6U;

    /* Fast 2-stage T=1 fused Stage 0+1: [GATED_RESIDUAL + STREAM_COMBINE + RMSNORM + W_down/W_inject]. */
    const uint32_t cd_gx = velri_div_ceil_u32(dn_gx, 4U);
    VkPipeline p_cd = velri_vk_load_pipe(dev, PIPE_STREAM_MIX_COMBINE_DOWN_GATED_F32);
    VkPipeline p_up = velri_vk_load_pipe(dev, PIPE_STREAM_MIX_UP_MEAN_F32);
    if (active_t == 1U && p_cd && p_up && args_w && g <= 4U && d_dim >= 8U && d_dim <= 2048U &&
        (d_dim & 7U) == 0U && (w_dt == VELRI_DTYPE_F16 || w_dt == VELRI_DTYPE_BF16) &&
        (gate_info->k_dim & 3U) == 0U && grid_fits(dev, cd_gx, 1U, 1U) &&
        grid_fits(dev, up_gx, 1U, 1U) &&
        ((comb_in | comb_out | gate_info->x | gate_info->w | gate_info->shexp | ib[1] | ib[2] |
          xn_bda) &
         15ULL) == 0ULL &&
        (gate_info->res == 0ULL || (gate_info->res & 15ULL) == 0ULL) &&
        (!has_inj || (ib[4] & 15ULL) == 0ULL)) {
        const bool defer_streams_out = (comb_in == comb_out) || !gate_info->s0_streams_disjoint;
        const bool defer_out_inject = has_inj && !gate_info->out_inj_disjoint;
        size_t need2 = need_bytes;
        const uint64_t streams_tmp_bda = splitk_bda + need2;
        if (defer_streams_out) need2 += xn_bytes;
        const uint64_t inj_tmp_bda = splitk_bda + need2;
        if (defer_out_inject) need2 += 256U;
        if (splitk_cap >= need2) {
            uint64_t slab_bda = 0ULL;
            vk_stream_mix_combine_down_gated_slab *sa =
                (vk_stream_mix_combine_down_gated_slab *)velri_vk_arg_writer_alloc(
                    args_w, sizeof(*sa), &slab_bda);
            if (!sa) return VELRI_ERR_NOMEM;
            const uint32_t sm_flags =
                (reg->raw.attr.stream_mix.unit_offset ? 1U : 0U) | ((w_fmt & 3U) << 1U);
            const uint32_t g_flags = ((gate_info->w_fmt & 3U) << 1U) |
                                     ((gate_info->act_kind & 31U) << 3U) |
                                     (gate_info->has_bias ? 256U : 0U);
            *sa = (vk_stream_mix_combine_down_gated_slab){
                .streams_in = comb_in,
                .streams_dst = defer_streams_out ? streams_tmp_bda : comb_out,
                .combine_inject = combine_inject,
                .norm_w = ib[1],
                .xn = xn_bda,
                .w_down = ib[2],
                .w_inject = has_inj ? ib[4] : 0ULL,
                .lo = lo_bda,
                .out_inject = has_inj ? (defer_out_inject ? inj_tmp_bda : ob[1]) : 0ULL,
                .gate_x = gate_info->x,
                .gate_w = gate_info->w,
                .gate_bias = gate_info->has_bias ? gate_info->bias : 0ULL,
                .shexp = gate_info->shexp,
                .res = gate_info->res,
                .d_dim = d_dim,
                .r_dim = r_dim,
                .num_streams = g,
                .flags = sm_flags,
                .eps = reg->raw.attr.stream_mix.eps,
                .down_scale = reg->raw.attr.stream_mix.down_scale,
                .inject_in_scale = reg->raw.attr.stream_mix.inject_in_scale,
                .inject_out_scale = reg->raw.attr.stream_mix.inject_out_scale,
                .k_dim = gate_info->k_dim,
                .gate_flags = g_flags,
                .alpha = gate_info->alpha,
                .beta_scale = gate_info->beta_scale,
            };
            const vk_slab_dispatch_args s0_pc = {.slab = slab_bda, .grid_x = cd_gx, .pad = 0U};
            set_dispatch_stage(&out->stages[0], p_cd, &s0_pc, sizeof(s0_pc), cd_gx, 1U, 1U);

            const vk_stream_mix_up_args up_args = {
                .xn = xn_bda,
                .lo = lo_bda,
                .w_up = ib[3],
                .out_y = ob[0],
                .d_dim = d_dim,
                .r_dim = r_dim,
                .num_streams = g,
                .w_fmt = w_fmt,
                .out_stride = (uint32_t)reg->outputs[0].strides[0],
                .inv_streams = 1.0f / (float)g,
                .streams_src = defer_streams_out ? streams_tmp_bda : 0ULL,
                .streams_dst = defer_streams_out ? comb_out : 0ULL,
                .inj_src = defer_out_inject ? inj_tmp_bda : 0ULL,
                .inj_dst = defer_out_inject ? ob[1] : 0ULL,
            };
            set_dispatch_stage(&out->stages[1], p_up, &up_args, sizeof(up_args), up_gx, 1U, 1U);
            out->num_stages = 2U;
            out->splitk_kind = VK_SPLITK_EXT_SCRATCH;
            out->splitk_bytes = need2;
            out->consumed = consumed_n;
            out->fused = true;
            return VELRI_OK;
        }
    }

    if (!gate_info->s0_streams_disjoint) {
        return VELRI_ERR_UNSUPPORTED;
    }

    VkPipeline p_gar = velri_vk_load_pipe(dev, PIPE_FUSED_GATED_ADD_RMSNORM_F32);
    VkPipeline p_dn = velri_vk_load_pipe(dev, PIPE_STREAM_MIX_DOWN_F32);
    if (!p_gar || !p_dn || !p_up) return VELRI_ERR_UNSUPPORTED;

    const uint32_t rms_rows = active_t * g;
    const uint32_t rms_gx = velri_vk_clamp_gx(dev, rms_rows);
    const uint32_t gar_flags =
        (reg->raw.attr.stream_mix.unit_offset ? 1U : 0U) | ((gate_info->w_fmt & 3U) << 1U) |
        ((gate_info->act_kind & 31U) << 3U) | (gate_info->has_bias ? 256U : 0U);
    const vk_fused_gated_add_rmsnorm_args gar_args = {
        .streams = comb_in,
        .norm_w = ib[1],
        .xn = xn_bda,
        .inject = combine_inject,
        .gate_x = gate_info->x,
        .gate_w = gate_info->w,
        .gate_bias = gate_info->has_bias ? gate_info->bias : 0ULL,
        .shexp = gate_info->shexp,
        .res = gate_info->res,
        .rows = rms_rows,
        .dim = d_dim,
        .num_streams = g,
        .r_stride = (uint32_t)reg->inputs[0].strides[0],
        .inj_stride = (uint32_t)combine_item->region->inputs[2].strides[0],
        .eps = reg->raw.attr.stream_mix.eps,
        .k_dim = gate_info->k_dim,
        .x_stride = gate_info->x_stride,
        .flags = gar_flags,
        .alpha = gate_info->alpha,
        .beta_scale = gate_info->beta_scale,
        .grid_x = rms_gx,
        .streams_out = comb_out,
    };
    set_dispatch_stage(&out->stages[0], p_gar, &gar_args, sizeof(gar_args), rms_gx, 1U, 1U);

    const vk_stream_mix_down_args dn_args = {
        .xn = xn_bda,
        .w_down = ib[2],
        .w_inject = has_inj ? ib[4] : 0ULL,
        .lo = lo_bda,
        .out_inject = has_inj ? ob[1] : 0ULL,
        .gd = gd,
        .r_dim = r_dim,
        .pad = 0U,
        .w_fmt = w_fmt,
        .down_scale = reg->raw.attr.stream_mix.down_scale,
        .inject_in_scale = reg->raw.attr.stream_mix.inject_in_scale,
        .inject_out_scale = reg->raw.attr.stream_mix.inject_out_scale,
        .inj_stride = has_inj ? (uint32_t)reg->outputs[1].strides[0] : 0U,
    };
    set_dispatch_stage(&out->stages[1], p_dn, &dn_args, sizeof(dn_args), dn_gx, active_t, 1U);

    const vk_stream_mix_up_args up_args = {
        .xn = xn_bda,
        .lo = lo_bda,
        .w_up = ib[3],
        .out_y = ob[0],
        .d_dim = d_dim,
        .r_dim = r_dim,
        .num_streams = g,
        .w_fmt = w_fmt,
        .out_stride = (uint32_t)reg->outputs[0].strides[0],
        .inv_streams = 1.0f / (float)g,
    };
    set_dispatch_stage(&out->stages[2], p_up, &up_args, sizeof(up_args), up_gx, active_t, 1U);

    if (!grid_fits(dev, rms_gx, 1U, 1U) || !grid_fits(dev, dn_gx, active_t, 1U) ||
        !grid_fits(dev, up_gx, active_t, 1U)) {
        return VELRI_ERR_UNSUPPORTED;
    }

    out->num_stages = 3U;
    out->splitk_kind = VK_SPLITK_EXT_SCRATCH;
    out->splitk_bytes = need_bytes;
    out->consumed = consumed_n;
    out->fused = true;
    return VELRI_OK;
}

static velri_status encode_stream_mix_region(velri_backend_device *dev,
                                             const velri_submit_item *item,
                                             const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                             const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                             const velri_submit_item *combine,
                                             bool allow_splitk, uint64_t splitk_bda,
                                             size_t splitk_cap, vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    uint32_t active_t = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &active_t);
    if (st != VELRI_OK) return st;
    if (active_t == 0U) return VELRI_ERR_UNSUPPORTED;

    const uint32_t g = reg->raw.attr.stream_mix.num_streams;
    const uint32_t gd = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t d_dim = gd / g;
    const uint32_t r_dim = (uint32_t)reg->inputs[2].dims[0];
    const bool has_inj = reg->raw.attr.stream_mix.has_inject;
    if (((ib[2] | ib[3]) & 15ULL) != 0ULL || (has_inj && (ib[4] & 15ULL) != 0ULL)) {
        return VELRI_ERR_INVALID;
    }

    const size_t xn_bytes = velri_align_up((size_t)active_t * (size_t)gd * 4U, 256U);
    const size_t lo_bytes = velri_align_up((size_t)active_t * (size_t)r_dim * 4U, 256U);
    const size_t need_bytes = xn_bytes + lo_bytes;
    if (!allow_splitk || splitk_bda == 0ULL || splitk_cap < need_bytes) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const uint64_t xn_bda = splitk_bda;
    const uint64_t lo_bda = splitk_bda + xn_bytes;

    VkPipeline p_rms = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!p_rms) return VELRI_ERR_UNSUPPORTED;

    const velri_dtype w_dt = reg->inputs[2].dtype;
    const uint32_t w_fmt =
        (w_dt == VELRI_DTYPE_F32) ? 0U : ((w_dt == VELRI_DTYPE_F16) ? 1U : 2U);

    /* Validate Stage 1/2 pipelines before encoding Stage 0. */
    VkPipeline p_dn = VK_NULL_HANDLE;
    VkPipeline p_up = VK_NULL_HANDLE;
    VkPipeline p_inj = VK_NULL_HANDLE;
    VkPipeline p_up_pre = VK_NULL_HANDLE;
    int down_pid = -1;
    uint32_t sk = 1U;
    if (active_t <= 8U) {
        p_dn = velri_vk_get_pipe(dev, plan.stage2_decode_pipe_id);
        p_up = velri_vk_get_pipe(dev, plan.stage2_prefill_pipe_id);
        if (!p_dn || !p_up) return VELRI_ERR_UNSUPPORTED;
    } else {
        down_pid =
            velri_vk_select_stream_mix_down_pipe(dev, plan.linear_mode, active_t, r_dim, gd, &sk);
        if (down_pid < 0 || plan.stage3_splitkv_reduce_pipe_id < 0) return VELRI_ERR_UNSUPPORTED;
        p_dn = velri_vk_get_pipe(dev, down_pid);
        p_up_pre = velri_vk_get_pipe(dev, plan.stage3_splitkv_reduce_pipe_id);
        if (!p_dn || !p_up_pre) return VELRI_ERR_UNSUPPORTED;
        if (has_inj) {
            p_inj = velri_vk_get_pipe(dev, PIPE_STREAM_MIX_INJECT_PREFILL_F32);
            if (!p_inj) return VELRI_ERR_UNSUPPORTED;
        }
    }

    /* Fast 2-stage T=1 fused Stage 0+1: STREAM_COMBINE + grouped RMSNorm + W_down/W_inject. */
    if (combine && active_t == 1U && dev->subgroup_size == 32U && g >= 1U && g <= 4U &&
        d_dim >= 8U && d_dim <= 2048U && (d_dim & 7U) == 0U &&
        (w_dt == VELRI_DTYPE_F16 || w_dt == VELRI_DTYPE_BF16)) {
        uint64_t comb_in = 0ULL, block = 0ULL, inject = 0ULL;
        if (!velri_vk_binding_bda(&combine->inputs[0], &comb_in) ||
            !velri_vk_binding_bda(&combine->inputs[1], &block) ||
            !velri_vk_binding_bda(&combine->inputs[2], &inject)) {
            return VELRI_ERR_INVALID;
        }
        const uint64_t comb_out = ib[0];
        const uint32_t dn_gx = velri_div_ceil_u32(r_dim + (has_inj ? g : 0U), 4U);
        const uint32_t up_gx = velri_div_ceil_u32(d_dim, 2U);
        VkPipeline p_cd = velri_vk_load_pipe(dev, PIPE_STREAM_MIX_COMBINE_DOWN_F32);
        if (p_cd && grid_fits(dev, dn_gx, 1U, 1U) && grid_fits(dev, up_gx, 1U, 1U) &&
            ((comb_in | comb_out | block | ib[1] | ib[2] | xn_bda) & 15ULL) == 0ULL &&
            (!has_inj || (ib[4] & 15ULL) == 0ULL)) {
            const bool defer_streams_out =
                (comb_in == comb_out) ||
                bda_ranges_overlap(comb_out, (size_t)gd * 4U, block, (size_t)d_dim * 4U) ||
                bda_ranges_overlap(comb_out, (size_t)gd * 4U, inject, (size_t)g * 4U);
            bool defer_out_inject = false;
            if (has_inj) {
                const size_t oi_len = (size_t)g * 4U;
                defer_out_inject =
                    bda_ranges_overlap(ob[1], oi_len, comb_in, (size_t)gd * 4U) ||
                    bda_ranges_overlap(ob[1], oi_len, block, (size_t)d_dim * 4U) ||
                    bda_ranges_overlap(ob[1], oi_len, inject, oi_len) ||
                    bda_ranges_overlap(ob[1], oi_len, ib[1], (size_t)gd * 4U);
            }
            size_t need2 = need_bytes;
            const uint64_t streams_tmp_bda = splitk_bda + need2;
            if (defer_streams_out) need2 += xn_bytes;
            const uint64_t inj_tmp_bda = splitk_bda + need2;
            if (defer_out_inject) need2 += 256U;
            if (splitk_cap >= need2) {
                const uint32_t sm_flags =
                    (reg->raw.attr.stream_mix.unit_offset ? 1U : 0U) | ((w_fmt & 3U) << 1U);
                const vk_stream_mix_combine_down_args cd_args = {
                    .streams_in = comb_in,
                    .streams_dst = defer_streams_out ? streams_tmp_bda : comb_out,
                    .block_out = block,
                    .combine_inject = inject,
                    .norm_w = ib[1],
                    .xn = xn_bda,
                    .w_down = ib[2],
                    .w_inject = has_inj ? ib[4] : 0ULL,
                    .lo = lo_bda,
                    .out_inject = has_inj ? (defer_out_inject ? inj_tmp_bda : ob[1]) : 0ULL,
                    .d_dim = d_dim,
                    .r_dim = r_dim,
                    .num_streams = g,
                    .flags = sm_flags,
                    .eps = reg->raw.attr.stream_mix.eps,
                    .down_scale = reg->raw.attr.stream_mix.down_scale,
                    .inject_in_scale = reg->raw.attr.stream_mix.inject_in_scale,
                    .inject_out_scale = reg->raw.attr.stream_mix.inject_out_scale,
                };
                set_dispatch_stage(&out->stages[0], p_cd, &cd_args, sizeof(cd_args), dn_gx, 1U, 1U);

                const vk_stream_mix_up_args up_args = {
                    .xn = xn_bda,
                    .lo = lo_bda,
                    .w_up = ib[3],
                    .out_y = ob[0],
                    .d_dim = d_dim,
                    .r_dim = r_dim,
                    .num_streams = g,
                    .w_fmt = w_fmt,
                    .out_stride = (uint32_t)reg->outputs[0].strides[0],
                    .inv_streams = 1.0f / (float)g,
                    .streams_src = defer_streams_out ? streams_tmp_bda : 0ULL,
                    .streams_dst = defer_streams_out ? comb_out : 0ULL,
                    .inj_src = defer_out_inject ? inj_tmp_bda : 0ULL,
                    .inj_dst = defer_out_inject ? ob[1] : 0ULL,
                };
                set_dispatch_stage(&out->stages[1], p_up, &up_args, sizeof(up_args), up_gx, 1U, 1U);

                out->num_stages = 2U;
                out->splitk_kind = VK_SPLITK_EXT_SCRATCH;
                out->splitk_bytes = need2;
                out->consumed = 2U;
                out->fused = true;
                return VELRI_OK;
            }
        }
    }

    /* Stage 0: Grouped RMSNorm -> xn [active_t, G*D] in scratch. */
    const uint32_t rms_rows = active_t * g;
    const uint32_t rms_gx = velri_vk_clamp_gx(dev, rms_rows);
    if (combine) {
        uint64_t comb_in = 0ULL, block = 0ULL, inject = 0ULL;
        if (!velri_vk_binding_bda(&combine->inputs[0], &comb_in) ||
            !velri_vk_binding_bda(&combine->inputs[1], &block) ||
            !velri_vk_binding_bda(&combine->inputs[2], &inject)) return VELRI_ERR_INVALID;
        const uint64_t comb_out = ib[0];
        const uint32_t g2_wgs = active_t * (g >> 1U);
        const bool use_g2 = (active_t > 8U && g >= 2U && (g & 1U) == 0U && d_dim <= 2048U &&
                             (d_dim & 3U) == 0U && g2_wgs <= dev->max_wg_count[0] &&
                             ((comb_in | comb_out | block | ib[1] | xn_bda) & 15ULL) == 0ULL &&
                             (reg->inputs[0].strides[0] & 3U) == 0U &&
                             (combine->region->inputs[1].strides[0] & 3U) == 0U);
        VkPipeline pipe = use_g2 ? velri_vk_load_pipe(dev, PIPE_FUSED_ADD_RMSNORM_G2_F32)
                                 : VK_NULL_HANDLE;
        const bool g2_ok = (pipe != VK_NULL_HANDLE);
        if (!g2_ok) {
            pipe = velri_vk_load_pipe(dev, PIPE_FUSED_ADD_RMSNORM_F32);
        }
        if (!pipe) return VELRI_ERR_UNSUPPORTED;
        const vk_fused_add_rms_norm_args args = {
            .residual_inout = comb_in, .x = block, .w = ib[1], .y = xn_bda,
            .rows = g2_ok ? active_t : rms_rows, .dim = d_dim,
            .r_stride = (uint32_t)reg->inputs[0].strides[0],
            .y_stride = d_dim,
            .x_stride = (uint32_t)combine->region->inputs[1].strides[0],
            .eps = reg->raw.attr.stream_mix.eps, .has_weight = 1U,
            .unit_offset = reg->raw.attr.stream_mix.unit_offset ? 1U : 0U,
            .grid_x = g2_ok ? g2_wgs : rms_gx, .num_streams = g, .inject = inject,
            .inj_stride = (uint32_t)combine->region->inputs[2].strides[0],
            .pad = 0U,
            .residual_out = comb_out,
        };
        set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args),
                           g2_ok ? g2_wgs : rms_gx, 1U, 1U);
        out->consumed = 2U;
        out->fused = true;
    } else {
        vk_rms_norm_args rms_args = {
            .x = ib[0],
            .w = ib[1],
            .y = xn_bda,
            .rows = rms_rows,
            .dim = d_dim,
            .x_stride = d_dim,
            .y_stride = d_dim,
            .eps = reg->raw.attr.stream_mix.eps,
            .has_weight = 1U,
            .unit_offset = reg->raw.attr.stream_mix.unit_offset ? 1U : 0U,
            .grid_x = rms_gx,
            .n_heads = g,
            .x_tok_stride = (uint32_t)reg->inputs[0].strides[0],
            .y_tok_stride = gd,
            .w_group_stride = d_dim,
        };
        set_dispatch_stage(&out->stages[0], p_rms, &rms_args, sizeof(rms_args), rms_gx, 1U, 1U);
    }

    if (active_t <= 8U) {
        /* Stage 1 (decode): Fused down projection + optional inject gate. */
        const uint32_t dn_gx = r_dim + (has_inj ? g : 0U);
        vk_stream_mix_down_args dn_args = {
            .xn = xn_bda,
            .w_down = ib[2],
            .w_inject = has_inj ? ib[4] : 0ULL,
            .lo = lo_bda,
            .out_inject = has_inj ? ob[1] : 0ULL,
            .gd = gd,
            .r_dim = r_dim,
            .pad = 0U,
            .w_fmt = w_fmt,
            .down_scale = reg->raw.attr.stream_mix.down_scale,
            .inject_in_scale = reg->raw.attr.stream_mix.inject_in_scale,
            .inject_out_scale = reg->raw.attr.stream_mix.inject_out_scale,
            .inj_stride = has_inj ? (uint32_t)reg->outputs[1].strides[0] : 0U,
        };
        set_dispatch_stage(&out->stages[1], p_dn, &dn_args, sizeof(dn_args), dn_gx, active_t, 1U);

        /* Stage 2 (decode): Fused up projection + sigmoid + mul(xn) + stream mean. */
        const uint32_t up_gx = velri_div_ceil_u32(d_dim, 2U);
        vk_stream_mix_up_args up_args = {
            .xn = xn_bda,
            .lo = lo_bda,
            .w_up = ib[3],
            .out_y = ob[0],
            .d_dim = d_dim,
            .r_dim = r_dim,
            .num_streams = g,
            .w_fmt = w_fmt,
            .out_stride = (uint32_t)reg->outputs[0].strides[0],
            .inv_streams = 1.0f / (float)g,
        };
        set_dispatch_stage(&out->stages[2], p_up, &up_args, sizeof(up_args), up_gx, active_t, 1U);

        out->num_stages = 3U;
        out->splitk_kind = VK_SPLITK_EXT_SCRATCH;
        out->splitk_bytes = need_bytes;
        return VELRI_OK;
    }

    /* Prefill (active_t > 8): GEMM/CoopMat down + concurrent inject + CoopMat 32x128 up-mean. */
    uint32_t scale_bits = 0U;
    memcpy(&scale_bits, &reg->raw.attr.stream_mix.down_scale, sizeof(scale_bits));
    uint32_t dn_gx = 1U, dn_gy = 1U;
    linear_grid_for_pipe(dev, down_pid, active_t, r_dim, &dn_gx, &dn_gy);
    uint32_t part_stride = 0U;
    size_t down_sk_bytes = 0U;
    while (sk > 1U &&
           (plan.reduce_pipe_id < 0 ||
            !velri_vk_splitk_layout(sk, active_t, r_dim, &part_stride, &down_sk_bytes) ||
            down_sk_bytes > (splitk_cap - need_bytes))) {
        sk /= 2U;
    }
    const bool use_sk = (sk > 1U && plan.reduce_pipe_id >= 0);
    const uint64_t part_bda = splitk_bda + need_bytes;
    const vk_linear_args dn_args = {
        .x = xn_bda,
        .w = ib[2],
        .y = use_sk ? part_bda : lo_bda,
        .rows = active_t,
        .m = r_dim,
        .k = gd,
        .x_stride = gd,
        .w_stride = (uint32_t)reg->inputs[2].strides[0],
        .y_stride = use_sk ? part_stride : r_dim,
        .flags = use_sk ? 0U : VELRI_VK_LIN_FLAG_ACT_SILU_SCALE,
        .split_k = use_sk ? sk : 1U,
        .grid_x = dn_gx,
        .pad = use_sk ? 0U : scale_bits,
    };
    uint32_t s = 1U;
    set_dispatch_stage(&out->stages[s++], p_dn, &dn_args, sizeof(dn_args), dn_gx, dn_gy,
                       use_sk ? sk : 1U);
    if (use_sk &&
        !append_gemm_splitk_reduce(dev, plan.reduce_pipe_id, part_bda, 0ULL, 0ULL, 0ULL, lo_bda,
                                   active_t, r_dim, part_stride, r_dim, sk,
                                   VELRI_VK_LIN_FLAG_ACT_SILU_SCALE, scale_bits,
                                   &out->stages[s++])) {
        return VELRI_ERR_UNSUPPORTED;
    }
    const vk_stream_mix_up_prefill_args up_args = {
        .lo = lo_bda,
        .w_up = ib[3],
        .xn = xn_bda,
        .out_y = ob[0],
        .rows = active_t,
        .d_dim = d_dim,
        .r_dim = r_dim,
        .num_streams = g,
        .gd = gd,
        .out_stride = (uint32_t)reg->outputs[0].strides[0],
        .inv_streams = 1.0f / (float)g,
        .pad = 0U,
    };
    set_dispatch_stage(&out->stages[s++], p_up_pre, &up_args, sizeof(up_args),
                       velri_div_ceil_u32(d_dim, 128U), velri_div_ceil_u32(active_t, 32U), 1U);
    if (has_inj) {
        const vk_stream_mix_inject_args inj_args = {
            .xn = xn_bda,
            .w_inject = ib[4],
            .out_inject = ob[1],
            .rows = active_t,
            .gd = gd,
            .num_streams = g,
            .w_fmt = w_fmt,
            .inj_stride = (uint32_t)reg->outputs[1].strides[0],
            .inject_in_scale = reg->raw.attr.stream_mix.inject_in_scale,
            .inject_out_scale = reg->raw.attr.stream_mix.inject_out_scale,
        };
        set_dispatch_stage(&out->stages[s], p_inj, &inj_args, sizeof(inj_args), active_t, 1U, 1U);
        /* INJECT reads read-only xn_bda and writes ob[1], fully disjoint from UP_PREFILL (ob[0]). */
        out->stages[s].no_barrier_before = true;
        s++;
    }
    out->num_stages = s;
    out->splitk_kind = VK_SPLITK_EXT_SCRATCH;
    out->splitk_bytes = need_bytes + (use_sk ? down_sk_bytes : 0U);
    return VELRI_OK;
}

static velri_status encode_stream_combine_region(velri_backend_device *dev,
                                                 const velri_submit_item *item,
                                                 const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                 const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                 vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    const uint32_t g = reg->raw.attr.stream_combine.num_streams;
    const uint32_t dim = (uint32_t)reg->inputs[1].dims[1];
    const uint32_t n4 = velri_div_ceil_u32(dim, 4U);
    const uint64_t total64 = (uint64_t)rows * (uint64_t)g * (uint64_t)n4;
    if (total64 > UINT32_MAX) return VELRI_ERR_OVERFLOW;
    const uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32((uint32_t)total64, 256U));

    vk_stream_combine_args args = {
        .res_in = ib[0],
        .block_out = ib[1],
        .inject = ib[2],
        .rows = rows,
        .num_streams = g,
        .dim = dim,
        .res_stride = (uint32_t)reg->outputs[0].strides[0],
        .out_stride = (uint32_t)reg->inputs[1].strides[0],
        .inj_stride = (uint32_t)reg->inputs[2].strides[0],
        .grid_x = gx,
        .pad = 0U,
        .res_out = ob[0],
    };
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_recurrent_gate_region(velri_backend_device *dev,
                                                 const velri_submit_item *item,
                                                 const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                 const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                 vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    if (rows == 0U) return VELRI_ERR_UNSUPPORTED;
    if (((ib[0] | ib[1] | ib[2]) & 15ULL) != 0ULL) return VELRI_ERR_INVALID;

    const uint32_t d_dim = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t n_heads = (uint32_t)reg->inputs[1].dims[0];
    const velri_dtype w_dt = reg->raw.attr.recurrent_gate.w_dtype;
    const uint32_t w_fmt =
        (w_dt == VELRI_DTYPE_F32) ? 0U : ((w_dt == VELRI_DTYPE_F16) ? 1U : 2U);

    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    vk_recurrent_gate_args args = {
        .x = ib[0],
        .w_b = ib[1],
        .w_a = ib[2],
        .dt_bias = ib[3],
        .a_log = ib[4],
        .beta = ob[0],
        .g_out = ob[1],
        .d_dim = d_dim,
        .n_heads = n_heads,
        .w_fmt = w_fmt,
        .x_stride = (uint32_t)reg->inputs[0].strides[0],
        .wb_stride = (uint32_t)reg->inputs[1].strides[0],
        .wa_stride = (uint32_t)reg->inputs[2].strides[0],
        .beta_stride = (uint32_t)reg->outputs[0].strides[0],
        .g_stride = (uint32_t)reg->outputs[1].strides[0],
    };
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), 2U * n_heads, rows, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_conv1d_act_region(velri_backend_device *dev,
                                             const velri_submit_item *item,
                                             const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                             const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                             vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t active_t = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &active_t);
    if (st != VELRI_OK) return st;
    const uint32_t channels = (uint32_t)reg->inputs[0].dims[1];
    const uint32_t gx = velri_vk_clamp_gx(dev, velri_div_ceil_u32(channels, 256U));
    const bool has_state =
        (reg->num_inputs > 2U && reg->input_present[2] && reg->num_outputs > 1U);

    vk_conv1d_args args = {
        .x = ib[0],
        .w = ib[1],
        .state_in = has_state ? ib[2] : 0ULL,
        .y = ob[0],
        .state_out = has_state ? ob[1] : 0ULL,
        .active_t = active_t,
        .channels = channels,
        .x_stride = (uint32_t)reg->inputs[0].strides[0],
        .w_stride = (uint32_t)reg->inputs[1].strides[0],
        .si_stride = has_state ? (uint32_t)reg->inputs[2].strides[0] : 0U,
        .y_stride = (uint32_t)reg->outputs[0].strides[0],
        .so_stride = has_state ? (uint32_t)reg->outputs[1].strides[0] : 0U,
        .kernel_size = reg->raw.attr.conv1d_act.kernel_size,
        .dilation = reg->raw.attr.conv1d_act.dilation,
        .grid_x = gx,
        .act_kind = 1U + (uint32_t)reg->raw.attr.conv1d_act.act_kind,
        .pad = 0U,
    };
    const uint32_t hist =
        (reg->raw.attr.conv1d_act.kernel_size - 1U) * reg->raw.attr.conv1d_act.dilation;
    const uint32_t gy = (active_t > 32U && hist <= 32U && ib[0] != ob[0])
                            ? velri_div_ceil_u32(active_t, 32U)
                            : 1U;
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, gy, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_gated_rmsnorm_region(velri_backend_device *dev,
                                                const velri_submit_item *item,
                                                const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    struct velri_prepared_op plan;
    if (item->prepared) {
        plan = *item->prepared;
    } else {
        velri_status vst = velri_region_validate(reg);
        if (vst != VELRI_OK) return vst;
        vst = velri_vk_resolve_region_pipes(dev, reg, &plan);
        if (vst != VELRI_OK) return vst;
    }
    VkPipeline pipe = velri_vk_get_pipe(dev, plan.pipe_id);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t rows = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &rows);
    if (st != VELRI_OK) return st;
    const uint32_t num_groups = reg->raw.attr.gated_rmsnorm.num_groups;
    const uint32_t group_dim = (uint32_t)(reg->inputs[0].dims[1] / (size_t)num_groups);
    const uint64_t total_pairs64 = (uint64_t)rows * (uint64_t)num_groups;
    if (total_pairs64 > UINT32_MAX) return VELRI_ERR_OVERFLOW;
    const uint32_t total_pairs = (uint32_t)total_pairs64;

    const bool has_w = (reg->num_inputs > 2U && reg->input_present[2]);
    const bool use_warp = (dev->subgroup_size == 32U && group_dim <= 256U && total_pairs > 64U);
    const uint32_t gx =
        velri_vk_clamp_gx(dev, use_warp ? velri_div_ceil_u32(total_pairs, 8U) : total_pairs);
    const uint32_t flags = (has_w ? 1U : 0U) |
                           (reg->raw.attr.gated_rmsnorm.unit_offset ? 2U : 0U) |
                           (use_warp ? 4U : 0U);

    vk_gated_rmsnorm_args args = {
        .x = ib[0],
        .z = ib[1],
        .w = has_w ? ib[2] : 0ULL,
        .y = ob[0],
        .rows = rows,
        .num_groups = num_groups,
        .group_dim = group_dim,
        .x_stride = (uint32_t)reg->inputs[0].strides[0],
        .z_stride = (uint32_t)reg->inputs[1].strides[0],
        .y_stride = (uint32_t)reg->outputs[0].strides[0],
        .eps = reg->raw.attr.gated_rmsnorm.eps,
        .flags = flags,
        .act_kind = (uint32_t)reg->raw.attr.gated_rmsnorm.act_kind,
        .grid_x = gx,
    };
    set_dispatch_stage(&out->stages[0], pipe, &args, sizeof(args), gx, 1U, 1U);
    out->num_stages = 1U;
    return VELRI_OK;
}

static velri_status encode_sparse_index_topk_region(velri_backend_device *dev,
                                                    const velri_submit_item *item,
                                                    const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                                    const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                                    uint64_t step_params_bda, bool allow_splitk,
                                                    uint64_t splitk_bda, size_t splitk_cap,
                                                    uint64_t atomic_ctr_bda, size_t atomic_ctr_cap,
                                                    vk_arg_writer *args_w,
                                                    vk_encoded_dispatch *out) {
    const velri_resolved_region *reg = item->region;
    uint32_t active_t = 0U;
    velri_status st = velri_region_active_rows(reg, item->params, &active_t);
    if (st != VELRI_OK) return st;
    if (active_t == 0U || active_t > dev->max_wg_count[1]) return VELRI_ERR_INVALID;

    uint32_t kv_pos = 0U;
    st = velri_op_resolve_kv_pos(item->params, &kv_pos);
    if (st != VELRI_OK) return st;

    const uint32_t nh = reg->raw.attr.sparse_index_topk.n_heads;
    const uint32_t hd = reg->raw.attr.sparse_index_topk.head_dim;
    const uint32_t k = reg->raw.attr.sparse_index_topk.k;
    const uint32_t kv_div = reg->raw.attr.sparse_index_topk.kv_block_div;
    const uint32_t max_blocks = (uint32_t)reg->inputs[1].dims[0];
    const bool kv_causal = reg->raw.attr.sparse_index_topk.kv_causal;
    const bool skip_val = (reg->num_outputs < 2U);
    if (k == 0U || k > 512U) return VELRI_ERR_UNSUPPORTED;

    const int pid = (reg->inputs[1].dtype == VELRI_DTYPE_F16) ? PIPE_SPARSE_INDEX_TOPK_F16KV
                                                              : PIPE_SPARSE_INDEX_TOPK_F32;
    VkPipeline pipe = velri_vk_get_pipe(dev, pid);
    if (!pipe) return VELRI_ERR_UNSUPPORTED;

    uint32_t p_len = 1U;
    while (p_len < k && p_len < 512U) {
        p_len <<= 1U;
    }

    /* Adaptive Split-K: `rows * splits <= 64` -> `splits = 1` for prefill (`active_t >= 32`),
     * `splits = 64` for `T = 1` decode (fills all SMs using at most 256 KiB of `splitk_pool`). */
    uint32_t splits = 1U;
    size_t merge_bytes = 0U;
    const bool dyn_captured = (step_params_bda != 0ULL);
    if (allow_splitk && active_t < 32U && splitk_bda != 0ULL && atomic_ctr_bda != 0ULL &&
        (size_t)active_t * sizeof(uint32_t) <= atomic_ctr_cap) {
        uint32_t target = 64U / active_t;
        if (target > dev->max_wg_count[0]) target = dev->max_wg_count[0];
        if (!dyn_captured) {
            uint64_t tok_lim = (uint64_t)kv_pos + (uint64_t)active_t;
            uint64_t av = (kv_div > 0U) ? (tok_lim / (uint64_t)kv_div) : (uint64_t)max_blocks;
            if (av > (uint64_t)max_blocks) av = (uint64_t)max_blocks;
            if (av <= (uint64_t)k) {
                target = 1U;
            } else {
                uint64_t chunks = (av + (uint64_t)p_len - 1ULL) / (uint64_t)p_len;
                if (chunks < (uint64_t)target) target = (uint32_t)chunks;
            }
        }
        const size_t per_row_slot = (size_t)p_len * 8U;
        while (target > 1U) {
            size_t need = (size_t)active_t * (size_t)target * per_row_slot;
            if (need <= splitk_cap) {
                splits = target;
                merge_bytes = need;
                break;
            }
            target >>= 1U;
        }
    }

    uint64_t slab_bda = 0ULL;
    vk_sparse_index_topk_slab *sl =
        (vk_sparse_index_topk_slab *)velri_vk_arg_writer_alloc(args_w, sizeof(*sl), &slab_bda);
    if (!sl) return VELRI_ERR_NOMEM;

    const uint32_t flags = (kv_causal ? 1U : 0U) | (skip_val ? 2U : 0U);
    *sl = (vk_sparse_index_topk_slab){
        .q = ib[0],
        .k_pool = ib[1],
        .merge_buf = (splits > 1U) ? splitk_bda : 0ULL,
        .indices = ob[0],
        .values = skip_val ? 0ULL : ob[1],
        .step_params = step_params_bda,
        .counters = (splits > 1U) ? atomic_ctr_bda : 0ULL,
        .rows = active_t,
        .n_heads = nh,
        .head_dim = hd,
        .max_blocks = max_blocks,
        .k = k,
        .q_t_stride = (uint32_t)reg->inputs[0].strides[0],
        .q_h_stride = hd,
        .k_r_stride = (uint32_t)reg->inputs[1].strides[0],
        .idx_stride = (uint32_t)reg->outputs[0].strides[0],
        .val_stride = skip_val ? 0U : (uint32_t)reg->outputs[1].strides[0],
        .kv_pos = dyn_captured ? 0U : kv_pos,
        .kv_div = kv_div,
        .splits = splits,
        .flags = flags,
        .scale = reg->raw.attr.sparse_index_topk.scale,
        .out_scale = reg->raw.attr.sparse_index_topk.out_scale,
        .pad0 = 0U,
        .pad1 = 0U,
    };

    vk_slab_dispatch_args push = {.slab = slab_bda, .grid_x = splits, .pad = 0U};
    set_dispatch_stage(&out->stages[0], pipe, &push, sizeof(push), splits, active_t, 1U);
    out->num_stages = 1U;
    out->splitk_bytes = merge_bytes;
    out->uses_counters = (splits > 1U);
    return VELRI_OK;
}

static velri_status encode_item_ex(velri_backend_device *dev, const velri_submit_item *item,
                                   uint64_t step_params_bda, const vk_paged_batch_bdas *paged,
                                   bool allow_splitk, bool reject_wanted_splitk,
                                   uint64_t splitk_bda, size_t splitk_cap,
                                   uint64_t atomic_ctr_bda, size_t atomic_ctr_cap,
                                   vk_arg_writer *args_w, bool skip_kv_append,
                                   const velri_submit_item *combine,
                                   const vk_sdpa_gate_spec *sdpa_gate, vk_encoded_dispatch *out) {
    memset(out, 0, sizeof(*out));
    out->consumed = 1U;
    if (!velri_submit_item_header_valid(item)) {
        return VELRI_ERR_INVALID;
    }
    uint64_t ib[VELRI_REGION_MAX_INPUTS] = {0};
    uint64_t ob[VELRI_REGION_MAX_OUTPUTS] = {0};
    for (uint32_t i = 0U; i < item->num_inputs; ++i) {
        if (velri_submit_item_input_present(item, i) &&
            (!item->inputs || !velri_vk_binding_bda(&item->inputs[i], &ib[i]))) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t o = 0U; o < item->num_outputs; ++o) {
        if (!item->outputs || !velri_vk_binding_bda(&item->outputs[o], &ob[o])) {
            return VELRI_ERR_INVALID;
        }
    }

    velri_status st = VELRI_OK;
    if (item->region) {
        switch (item->region->kind) {
        case VELRI_REGION_SDPA:
            st = encode_sdpa_region(dev, item, ib, ob, step_params_bda, paged, allow_splitk,
                                    splitk_bda, splitk_cap, atomic_ctr_bda, atomic_ctr_cap, args_w,
                                    skip_kv_append, sdpa_gate, out);
            break;
        case VELRI_REGION_ADD_RMSNORM:
            st = encode_add_rmsnorm_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_NORM_QUANT:
            st = encode_norm_quant_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_GATED_ACT:
            st = encode_gated_act_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_MULTI_LINEAR:
            st = encode_multi_linear_region(dev, item, ib, ob, args_w, out);
            break;
        case VELRI_REGION_ROPE_QK:
            st = encode_rope_qk_region(dev, item, ib, ob, step_params_bda, paged, out);
            break;
        case VELRI_REGION_QKV_PROJ:
            st = encode_qkv_proj_region(dev, item, ib, ob, step_params_bda, paged, args_w, out);
            break;
        case VELRI_REGION_GATED_MLP:
            st = encode_gated_mlp_region(dev, item, ib, ob, args_w, out);
            break;
        case VELRI_REGION_LINEAR_RESIDUAL:
            st = encode_linear_residual_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_STREAM_MIX:
            st = encode_stream_mix_region(dev, item, ib, ob, combine, allow_splitk, splitk_bda,
                                          splitk_cap, out);
            break;
        case VELRI_REGION_STREAM_COMBINE:
            st = encode_stream_combine_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_RECURRENT_GATE:
            st = encode_recurrent_gate_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_CONV1D_ACT:
            st = encode_conv1d_act_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_GATED_RMSNORM:
            st = encode_gated_rmsnorm_region(dev, item, ib, ob, out);
            break;
        case VELRI_REGION_SPARSE_INDEX_TOPK:
            st = encode_sparse_index_topk_region(dev, item, ib, ob, step_params_bda, allow_splitk,
                                                 splitk_bda, splitk_cap, atomic_ctr_bda,
                                                 atomic_ctr_cap, args_w, out);
            break;
        default:
            st = VELRI_ERR_UNSUPPORTED;
            break;
        }
    } else {
        const velri_resolved_op *op = item->op;
        struct velri_prepared_op plan;
        if (item->prepared) {
            plan = *item->prepared;
        } else {
            st = velri_op_validate(op);
            if (st != VELRI_OK) return st;
            st = velri_vk_resolve_op_pipes(dev, op, &plan);
            if (st != VELRI_OK) return st;
        }
        if (op->kind == VELRI_OP_CUSTOM) {
            st = encode_custom_op(dev, item, ib, ob, allow_splitk, splitk_bda, splitk_cap,
                                  atomic_ctr_bda, atomic_ctr_cap, out);
        } else if (op->kind == VELRI_OP_LINEAR) {
            st = encode_linear_op(dev, item, &plan, ib, ob, allow_splitk, reject_wanted_splitk,
                                  splitk_bda, splitk_cap, out);
        } else if (op->kind == VELRI_OP_FWHT) {
            st = encode_fwht_op(dev, item, &plan, ib, ob, out);
        } else {
            VkPipeline pipe0 = velri_vk_get_pipe(dev, plan.pipe_id);
            if (!pipe0) return VELRI_ERR_UNSUPPORTED;
            switch (op->kind) {
            case VELRI_OP_RMSNORM:
            case VELRI_OP_LAYERNORM:
            case VELRI_OP_ROPE:
                st = encode_norm_rope_op(dev, item, pipe0, ib, ob, step_params_bda, paged, out);
                break;
            case VELRI_OP_BATCHED_MATMUL:
                if (paged && paged->active &&
                    op->raw.attr.batched_matmul.layout != VELRI_BMM_PACKED_2D) {
                    st = VELRI_ERR_UNSUPPORTED;
                } else {
                    st = encode_batched_matmul_op(item, pipe0, ib, ob, step_params_bda, out);
                }
                break;
            default:
                st = encode_elementwise_misc_op(dev, item, &plan, pipe0, ib, ob, step_params_bda,
                                                paged, out);
                break;
            }
        }
    }
    if (st != VELRI_OK) return st;

    for (uint32_t s = 0U; s < out->num_stages; ++s) {
        const vk_dispatch_stage *ds = &out->stages[s];
        if (!ds->is_indirect && !grid_fits(dev, ds->gx, ds->gy, ds->gz)) {
            return VELRI_ERR_OVERFLOW;
        }
    }
    return VELRI_OK;
}

/* Encode a batch with per-item typed fusions in lowering.c, assigning disjoint Split-K wave
 * offsets upfront so command recording NEVER touches or mutates push-constant bytes. */
velri_status velri_vk_encode_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                   bool reject_wanted_splitk, uint64_t splitk_bda,
                                   size_t splitk_cap, vk_arg_writer *args_w,
                                   vk_encode_item_override_fn override_fn, void *override_ctx,
                                   vk_encoded_dispatch *out_enc, uint32_t out_cap,
                                   uint32_t *out_num_enc, size_t *out_max_splitk) {
    uint32_t n = 0U;
    size_t max_sk = 0U;
    bool skip_next_append = false;
    size_t wave_sk_off = 0U;
    size_t wave_ctr_off = 0U;
    bool in_wave = false;
    bool wave_has_fused = false;
    uint32_t wave_start = 0U;
    const size_t k_ctr_slice = 16U * 1024U; /* 4096 uint32 counters per wave op (16 concurrent ops) */
    const uint64_t ctr_base = dev->atomic_counters_buf ? (uint64_t)dev->atomic_counters_buf->bda : 0ULL;
    const size_t ctr_total = dev->atomic_counters_buf ? dev->atomic_counters_buf->size : 0U;

    vk_paged_batch_bdas paged;
    memset(&paged, 0, sizeof(paged));
    if (count > 0U && items[0].params && velri_step_is_paged_batch(items[0].params)) {
        if (!stage_paged_batch_bdas(items[0].params, args_w, &paged)) {
            return VELRI_ERR_NOMEM;
        }
    }

    vk_qsa_gate_plan qsa_plans[VK_MAX_QSA_GATE_PLANS];
    const uint32_t num_qsa_plans =
        (!paged.active && count >= 2U)
            ? velri_vk_plan_qsa_gate_folds(items, count, qsa_plans, VK_MAX_QSA_GATE_PLANS)
            : 0U;
    bool pending_force_bar = false;

    for (uint32_t i = 0U; i < count;) {
        if (n >= out_cap) {
            return VELRI_ERR_OVERFLOW;
        }
        /* Validate item header before wave/fusion checks so malformed items always return INVALID. */
        if (!velri_submit_item_header_valid(&items[i])) {
            return VELRI_ERR_INVALID;
        }
        bool force_bar = pending_force_bar;
        pending_force_bar = false;
        if (!items[i].no_barrier_before || force_bar) {
            wave_sk_off = 0U;
            wave_ctr_off = 0U;
            in_wave = false;
            wave_has_fused = false;
            wave_start = i;
        }

        /* Elide AXIS_OP(REPEAT_G) + ACTIVATION(SIGMOID) (or standalone SIGMOID) folded into
         * downstream sparse SDPA. */
        uint32_t elide_cnt = 0U;
        const vk_sdpa_gate_spec *sdpa_gate = nullptr;
        for (uint32_t p = 0U; p < num_qsa_plans; ++p) {
            if (qsa_plans[p].axis_idx == i) {
                elide_cnt = 2U;
                break;
            }
            if (qsa_plans[p].axis_idx == UINT32_MAX && qsa_plans[p].act_idx == i) {
                elide_cnt = 1U;
                break;
            }
            if (qsa_plans[p].sdpa_idx == i) {
                sdpa_gate = &qsa_plans[p].gate;
                break;
            }
        }
        if (elide_cnt > 0U) {
            memset(&out_enc[n], 0, sizeof(out_enc[n]));
            out_enc[n].consumed = elide_cnt;
            pending_force_bar = force_bar || !items[i].no_barrier_before ||
                                (elide_cnt == 2U && !items[i + 1U].no_barrier_before);
            i += elide_cnt;
            n++;
            continue;
        }

        uint32_t max_fuse_count = count - i;
        for (uint32_t p = 0U; p < num_qsa_plans; ++p) {
            if (qsa_plans[p].axis_idx != UINT32_MAX && qsa_plans[p].axis_idx > i &&
                qsa_plans[p].axis_idx - i < max_fuse_count) {
                max_fuse_count = qsa_plans[p].axis_idx - i;
            }
            if (qsa_plans[p].act_idx != UINT32_MAX && qsa_plans[p].act_idx > i &&
                qsa_plans[p].act_idx - i < max_fuse_count) {
                max_fuse_count = qsa_plans[p].act_idx - i;
            }
            if (qsa_plans[p].sdpa_idx > i && qsa_plans[p].sdpa_idx - i < max_fuse_count) {
                max_fuse_count = qsa_plans[p].sdpa_idx - i;
            }
        }

        uint32_t consumed = 0U;
        uint64_t f_ctr_bda = ctr_base;
        const size_t fresh_ctr_cap = (ctr_total >= k_ctr_slice) ? k_ctr_slice : ctr_total;
        const size_t saved_args_used = args_w ? args_w->used : 0U;
        if (!paged.active && !skip_next_append && !sdpa_gate && max_fuse_count >= 2U) {
            size_t f_ctr_cap = fresh_ctr_cap;
            if (in_wave && ctr_base != 0ULL && wave_ctr_off + k_ctr_slice <= ctr_total) {
                f_ctr_bda = ctr_base + wave_ctr_off;
                f_ctr_cap = k_ctr_slice;
            }
            consumed = velri_vk_try_fuse_items_ex(dev, &items[i], count - i, max_fuse_count,
                                                  step_params_bda, allow_splitk, splitk_bda,
                                                  splitk_cap, f_ctr_bda, f_ctr_cap, args_w,
                                                  &out_enc[n]);
            if (args_w && args_w->failed) {
                return VELRI_ERR_NOMEM;
            }
        }
        if (consumed > 0U) {
            const bool can_wave = out_enc[n].wave_safe_fused && !out_enc[n].fused_sdpa_append &&
                                  out_enc[n].num_stages == 1U &&
                                  out_enc[n].splitk_kind == VK_SPLITK_NONE;
            bool join_wave = false;
            if (in_wave && can_wave && items[i].no_barrier_before && !force_bar &&
                (!out_enc[n].uses_counters ||
                 (ctr_base != 0ULL && f_ctr_bda == ctr_base + wave_ctr_off &&
                  wave_ctr_off + k_ctr_slice <= ctr_total))) {
                join_wave = true;
                for (uint32_t p = wave_start; p < i && join_wave; ++p) {
                    for (uint32_t k = 0U; k < consumed; ++k) {
                        if (!velri_vk_items_disjoint(&items[p], &items[i + k])) {
                            join_wave = false;
                            break;
                        }
                    }
                }
            }
            /* If we cannot join the active wave and encoded counters at a non-zero wave slice,
             * re-encode cleanly with fresh ctr_base so the new wave starts at slice 0. */
            if (!join_wave && out_enc[n].uses_counters && f_ctr_bda != ctr_base) {
                if (args_w) args_w->used = saved_args_used;
                consumed = velri_vk_try_fuse_items_ex(dev, &items[i], count - i, max_fuse_count,
                                                      step_params_bda, allow_splitk, splitk_bda,
                                                      splitk_cap, ctr_base, fresh_ctr_cap, args_w,
                                                      &out_enc[n]);
                if (args_w && args_w->failed) {
                    return VELRI_ERR_NOMEM;
                }
            }
            if (consumed > 0U) {
                for (uint32_t s = 0U; s < out_enc[n].num_stages; ++s) {
                    const vk_dispatch_stage *ds = &out_enc[n].stages[s];
                    if (!ds->is_indirect && !grid_fits(dev, ds->gx, ds->gy, ds->gz)) {
                        return VELRI_ERR_OVERFLOW;
                    }
                }
                if (out_enc[n].splitk_bytes > max_sk) {
                    max_sk = out_enc[n].splitk_bytes;
                }
                skip_next_append = out_enc[n].fused_sdpa_append;

                if (join_wave) {
                    out_enc[n].force_barrier_before = false;
                    if (out_enc[n].uses_counters) {
                        wave_ctr_off += k_ctr_slice;
                    }
                    wave_has_fused = true;
                } else {
                    const bool re_can_wave = out_enc[n].wave_safe_fused &&
                                             !out_enc[n].fused_sdpa_append &&
                                             out_enc[n].num_stages == 1U &&
                                             out_enc[n].splitk_kind == VK_SPLITK_NONE;
                    out_enc[n].force_barrier_before = (in_wave || force_bar);
                    wave_sk_off = 0U;
                    if (re_can_wave) {
                        wave_start = i;
                        wave_ctr_off = out_enc[n].uses_counters ? k_ctr_slice : 0U;
                        wave_has_fused = true;
                        in_wave = true;
                    } else {
                        out_enc[n].wave_safe_fused = false;
                        wave_start = i + consumed;
                        wave_ctr_off = 0U;
                        wave_has_fused = false;
                        in_wave = false;
                    }
                }
                i += consumed;
                n++;
                continue;
            }
        }

        /* Non-fused item in an active wave containing a fused op must verify disjointness
         * against every earlier item in [wave_start, i), because fused ops can bridge across
         * an internal barrier boundary that schedule.c treated as a fresh wave. */
        if (in_wave && wave_has_fused) {
            for (uint32_t p = wave_start; p < i; ++p) {
                if (!velri_vk_items_disjoint(&items[p], &items[i])) {
                    force_bar = true;
                    wave_sk_off = 0U;
                    wave_ctr_off = 0U;
                    in_wave = false;
                    wave_has_fused = false;
                    wave_start = i;
                    break;
                }
            }
        }

        if (override_fn) {
            bool handled = false;
            velri_status ost =
                override_fn(override_ctx, i, &items[i], skip_next_append, args_w, sdpa_gate,
                            sdpa_gate ? 2U : 1U, &handled, &out_enc[n]);
            if (ost != VELRI_OK) return ost;
            if (handled) {
                out_enc[n].force_barrier_before = (in_wave || force_bar);
                if (out_enc[n].uses_counters) {
                    pending_force_bar = true;
                }
                skip_next_append = false;
                wave_sk_off = 0U;
                wave_ctr_off = 0U;
                in_wave = false;
                wave_has_fused = false;
                const uint32_t adv = out_enc[n].consumed ? out_enc[n].consumed : 1U;
                wave_start = i + adv;
                i += adv;
                n++;
                continue;
            }
        }

        /* STREAM_MIX uses multi-stage custom internal scratch layout; do not wave sub-slice it.
         * 1-stage (atomic split-K) and 2-stage VELRI_OP_CUSTOM ops CAN share a wave when their
         * declared scratch and atomic-counter slice fit in the remaining wave space. */
        const bool pair = allow_splitk && !paged.active && !sdpa_gate && count - i >= 2U &&
                          velri_vk_can_combine_streams(&items[i], &items[i + 1U]) &&
                          (velri_vk_load_pipe(dev, PIPE_FUSED_ADD_RMSNORM_F32) != VK_NULL_HANDLE ||
                           velri_vk_load_pipe(dev, PIPE_STREAM_MIX_COMBINE_DOWN_F32) !=
                               VK_NULL_HANDLE);
        const velri_submit_item *current = &items[i + (pair ? 1U : 0U)];
        if (sdpa_gate || (current->region && current->region->kind == VELRI_REGION_STREAM_MIX)) {
            if (in_wave) force_bar = true;
            wave_sk_off = 0U;
            wave_ctr_off = 0U;
            in_wave = false;
            wave_has_fused = false;
            wave_start = i;
        }
        if (items[i].op && items[i].op->kind == VELRI_OP_CUSTOM && in_wave) {
            size_t need_est =
                items[i].prepared ? velri_align_up(items[i].prepared->splitk_bytes, 256U) : 0U;
            if ((splitk_bda != 0ULL && need_est > splitk_cap - wave_sk_off) ||
                (ctr_base != 0ULL && wave_ctr_off + k_ctr_slice > ctr_total)) {
                force_bar = true;
                wave_sk_off = 0U;
                wave_ctr_off = 0U;
                in_wave = false;
                wave_has_fused = false;
                wave_start = i;
            }
        }
        const bool item_wave_disjoint = in_wave;
        uint64_t item_sk_bda = splitk_bda;
        size_t item_sk_cap = splitk_cap;
        uint64_t item_ctr_bda = ctr_base;
        size_t item_ctr_cap = fresh_ctr_cap;
        if (in_wave) {
            if (splitk_bda != 0ULL && wave_sk_off < splitk_cap) {
                item_sk_bda = splitk_bda + wave_sk_off;
                item_sk_cap = splitk_cap - wave_sk_off;
            } else {
                item_sk_bda = 0ULL;
                item_sk_cap = 0U;
            }
            if (ctr_base != 0ULL && wave_ctr_off + k_ctr_slice <= ctr_total) {
                item_ctr_bda = ctr_base + wave_ctr_off;
                item_ctr_cap = k_ctr_slice;
            } else {
                item_ctr_bda = 0ULL;
                item_ctr_cap = 0U;
            }
        }
        velri_status st = encode_item_ex(dev, current, step_params_bda,
                                         paged.active ? &paged : nullptr, allow_splitk,
                                         reject_wanted_splitk, item_sk_bda, item_sk_cap,
                                         item_ctr_bda, item_ctr_cap, args_w, skip_next_append,
                                         pair ? &items[i] : nullptr, sdpa_gate, &out_enc[n]);
        if (st != VELRI_OK) return st;
        if (sdpa_gate) {
            out_enc[n].consumed = 2U;
            out_enc[n].fused = true;
        }
        out_enc[n].force_barrier_before = force_bar;
        if (reject_wanted_splitk && out_enc[n].splitk_kind != VK_SPLITK_NONE) {
            return VELRI_ERR_UNSUPPORTED;
        }
        skip_next_append = false;

        const bool is_wave_1stage_ext =
            (out_enc[n].splitk_kind == VK_SPLITK_EXT_SCRATCH && out_enc[n].num_stages == 1U);
        const bool is_wave_2stage =
            (out_enc[n].splitk_kind == VK_SPLITK_GEMM ||
             out_enc[n].splitk_kind == VK_SPLITK_EXT_SCRATCH) &&
            out_enc[n].num_stages == 2U && !out_enc[n].stages[1].no_barrier_before &&
            !out_enc[n].stages[0].indirect_barrier_after;
        if (out_enc[n].fused && !out_enc[n].wave_safe_fused) {
            if (out_enc[n].splitk_bytes > max_sk) {
                max_sk = out_enc[n].splitk_bytes;
            }
            wave_sk_off = 0U;
            wave_ctr_off = 0U;
            in_wave = false;
            wave_has_fused = false;
            wave_start = i + out_enc[n].consumed;
        } else if (is_wave_1stage_ext || is_wave_2stage) {
            out_enc[n].wave_disjoint_sk = (item_wave_disjoint && wave_sk_off > 0U);
            size_t step_sz = velri_align_up(out_enc[n].splitk_bytes, 256U);
            if (wave_sk_off + step_sz > max_sk) {
                max_sk = wave_sk_off + step_sz;
            }
            if (!in_wave) {
                wave_start = i;
                wave_has_fused = false;
            }
            wave_sk_off += step_sz;
            if (out_enc[n].splitk_kind == VK_SPLITK_EXT_SCRATCH || out_enc[n].uses_counters) {
                wave_ctr_off += k_ctr_slice;
            }
            in_wave = true;
        } else {
            if (out_enc[n].splitk_bytes > max_sk) {
                max_sk = out_enc[n].splitk_bytes;
            }
            if (out_enc[n].splitk_kind != VK_SPLITK_NONE) {
                if (out_enc[n].uses_counters) {
                    pending_force_bar = true;
                }
                wave_sk_off = 0U;
                wave_ctr_off = 0U;
                in_wave = false;
                wave_has_fused = false;
                wave_start = i + out_enc[n].consumed;
            } else {
                if (!in_wave) {
                    wave_start = i;
                    wave_has_fused = false;
                }
                if (out_enc[n].uses_counters) {
                    wave_ctr_off += k_ctr_slice;
                }
                in_wave = true;
            }
        }
        i += out_enc[n].consumed;
        n++;
    }
    *out_num_enc = n;
    if (out_max_splitk) *out_max_splitk = max_sk;
    return VELRI_OK;
}

/* ---- 2. Command Buffer Recording ---- */

static void record_stage_tracked(velri_backend_device *dev, VkCommandBuffer cmd,
                                 const vk_dispatch_stage *ds, VkPipeline *last_pipe) {
    if (!last_pipe || *last_pipe != ds->pipe) {
        dev->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ds->pipe);
        if (last_pipe) *last_pipe = ds->pipe;
    }
    if (ds->pc_size > 0U) {
        dev->vkCmdPushConstants(cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                                ds->pc_size, ds->pc);
    }
    if (ds->is_indirect) {
        dev->vkCmdDispatchIndirect(cmd, ds->indirect_buf, ds->indirect_offset);
    } else {
        dev->vkCmdDispatch(cmd, ds->gx, ds->gy, ds->gz);
    }
}

void velri_vk_record_stage(velri_backend_device *dev, VkCommandBuffer cmd,
                           const vk_dispatch_stage *ds) {
    record_stage_tracked(dev, cmd, ds, nullptr);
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

/*
 * Single Command-Buffer Recorder & Barrier Rules (used by both submit_batch and capture.c):
 *   1. Batch prologue: emit a COMPUTE -> COMPUTE barrier before the first dispatch so prior
 *      back-to-back queued compute batches are visible in FIFO order.
 *   2. Inter-dispatch barriers (stage s == 0 of dispatch e > 0): emit a COMPUTE -> COMPUTE
 *      barrier unless `items[item_idx].no_barrier_before` is true AND neither the previous nor
 *      current dispatch is fused AND the shared Split-K/Split-KV buffer is not dirty for a
 *      subsequent Split-K user (or an indirect+compute barrier was just emitted after e - 1).
 *   3. Intra-dispatch barriers (stage s > 0 of dispatch e): emit a COMPUTE -> COMPUTE barrier
 *      between stages unless `stages[s].no_barrier_before` is true (used for concurrent prologue
 *      stages like indirect-setup + embed and mutually exclusive indirect SDPA dispatches).
 *   4. Indirect setup barriers: when `stages[s].indirect_barrier_after` is true, emit a
 *      COMPUTE -> DRAW_INDIRECT | COMPUTE barrier immediately after recording stage s and
 *      suppress a redundant COMPUTE -> COMPUTE barrier before the next stage/dispatch.
 *   5. Split-K wave batching: consecutive non-fused `no_barrier_before` Split-K GEMMs whose
 *      partials occupy disjoint slices run all Stage-0 GEMMs concurrently, then ONE compute
 *      barrier, then all Stage-1 reduces.
 *   6. Shared-host epilogue: if any output buffer is host-visible shared memory (`is_shared_host`),
 *      emit a COMPUTE | TRANSFER -> HOST barrier after the final dispatch.
 */
void velri_vk_record_encoded_dispatches(velri_backend_device *dev, VkCommandBuffer cmd,
                                        const velri_submit_item *items, uint32_t num_items,
                                        const vk_encoded_dispatch *enc, uint32_t num_enc,
                                        uint64_t splitk_bda, size_t splitk_cap) {
    bool previous_blocks_wave = false;
    bool any_dispatched = false;
    bool splitk_dirty = false;
    bool after_full_barrier = false;
    uint32_t item_idx = 0U;
    VkPipeline last_pipe = VK_NULL_HANDLE;

    /* Rule 1: ensure visibility and FIFO ordering against any back-to-back queued compute batch. */
    if (num_enc > 0U) {
        velri_vk_record_compute_barrier(dev, cmd);
    }

    for (uint32_t e = 0U; e < num_enc; ++e) {
        const vk_encoded_dispatch *active = &enc[e];
        if (active->num_stages == 0U) {
            item_idx += active->consumed;
            continue;
        }
        const bool no_bar = (item_idx < num_items) ? items[item_idx].no_barrier_before : false;

        /* Rule 5: wave-schedule consecutive no_barrier_before 2-stage Split-K GEMMs / Custom ops
         * whose partials were already assigned disjoint slices during velri_vk_encode_batch. */
        const bool active_is_2sk =
            (active->splitk_kind == VK_SPLITK_GEMM ||
             active->splitk_kind == VK_SPLITK_EXT_SCRATCH) &&
            active->num_stages == 2U && !active->stages[1].no_barrier_before &&
            !active->stages[0].indirect_barrier_after;
        if (!active->fused && e + 1U < num_enc && splitk_bda != 0ULL &&
            ((active->splitk_kind == VK_SPLITK_NONE && active->num_stages == 1U) ||
             active_is_2sk)) {
            size_t total_sk = active_is_2sk ? velri_align_up(active->splitk_bytes, 256U) : 0U;
            uint32_t sk_count = active_is_2sk ? 1U : 0U;
            uint32_t end = e + 1U;
            uint32_t probe_item = item_idx + active->consumed;
            while (end < num_enc && probe_item < num_items && items[probe_item].no_barrier_before &&
                   !enc[end].fused && !enc[end].force_barrier_before) {
                const bool end_is_2sk =
                    (enc[end].splitk_kind == VK_SPLITK_GEMM ||
                     enc[end].splitk_kind == VK_SPLITK_EXT_SCRATCH) &&
                    enc[end].num_stages == 2U && !enc[end].stages[1].no_barrier_before &&
                    !enc[end].stages[0].indirect_barrier_after;
                if (end_is_2sk) {
                    if (sk_count > 0U && !enc[end].wave_disjoint_sk) break;
                    size_t step = velri_align_up(enc[end].splitk_bytes, 256U);
                    if (step > splitk_cap - total_sk) break;
                    total_sk += step;
                    sk_count++;
                } else if (enc[end].splitk_kind == VK_SPLITK_NONE && enc[end].num_stages == 1U) {
                    /* Independent 1-stage op overlaps with Stage-0 GEMMs. */
                } else {
                    break;
                }
                probe_item += enc[end].consumed;
                end++;
            }
            if (sk_count > 0U && end > e + 1U) {
                if (any_dispatched && !after_full_barrier &&
                    (previous_blocks_wave || active->force_barrier_before || !no_bar || splitk_dirty)) {
                    velri_vk_record_compute_barrier(dev, cmd);
                    splitk_dirty = false;
                }
                after_full_barrier = false;
                for (uint32_t k = e; k < end; ++k) {
                    record_stage_tracked(dev, cmd, &enc[k].stages[0], &last_pipe);
                }
                velri_vk_record_compute_barrier(dev, cmd);
                for (uint32_t k = e; k < end; ++k) {
                    if ((enc[k].splitk_kind == VK_SPLITK_GEMM ||
                         enc[k].splitk_kind == VK_SPLITK_EXT_SCRATCH) &&
                        enc[k].num_stages == 2U) {
                        record_stage_tracked(dev, cmd, &enc[k].stages[1], &last_pipe);
                    }
                }
                any_dispatched = true;
                previous_blocks_wave = false;
                splitk_dirty = true;
                item_idx = probe_item;
                e = end - 1U;
                continue;
            }
        }

        const bool item_uses_sk = (active->splitk_kind != VK_SPLITK_NONE);
        for (uint32_t s = 0U; s < active->num_stages; ++s) {
            bool need_bar = false;
            if (s > 0U) {
                /* Rule 3: intra-dispatch barrier unless explicitly suppressed. */
                need_bar = !active->stages[s].no_barrier_before;
            } else if (any_dispatched) {
                /* Rule 2: inter-dispatch barrier for fused/dependent/Split-K dispatches.
                 * Wave-safe 1-stage fused ops (e.g. FUSED_LINEAR_TOPK) and wave-disjoint custom
                 * ops hold disjoint scratch + counter slices so they overlap barrier-free. */
                if ((active->fused && !active->wave_safe_fused) || previous_blocks_wave ||
                    active->force_barrier_before || !no_bar ||
                    (item_uses_sk && splitk_dirty && !active->wave_disjoint_sk)) {
                    need_bar = true;
                }
            }
            if (need_bar && !after_full_barrier) {
                velri_vk_record_compute_barrier(dev, cmd);
                splitk_dirty = false;
            }
            after_full_barrier = false;
            record_stage_tracked(dev, cmd, &active->stages[s], &last_pipe);
            any_dispatched = true;
            if (active->stages[s].indirect_barrier_after) {
                /* Rule 4: indirect setup visibility barrier (covers COMPUTE + DRAW_INDIRECT). */
                record_indirect_compute_barrier(dev, cmd);
                splitk_dirty = false;
                after_full_barrier = true;
            }
        }
        previous_blocks_wave = (active->fused && !active->wave_safe_fused);
        if (item_uses_sk) splitk_dirty = true;
        item_idx += active->consumed;
    }

    /* Rule 6: host visibility barrier if any output resides in shared host memory. */
    if (any_dispatched) {
        velri_vk_record_shared_host_barrier(dev, cmd, items, num_items);
    }
}

/* ---- 3. GPU Greedy Argmax (2-Stage, 16-Byte Readback) ---- */

static void record_argmax_stage(velri_backend_device *dev, VkCommandBuffer cmd, VkPipeline pipe,
                                uint64_t x, uint64_t out_bda, uint32_t count, uint32_t stage,
                                uint32_t gx) {
    vk_argmax_args a = {
        .x = x, .out_buf = out_bda, .count = count, .stage = stage, .grid_x = gx, .pad = 0U,
    };
    vk_dispatch_stage ds;
    set_dispatch_stage(&ds, pipe, &a, sizeof(a), gx, 1U, 1U);
    velri_vk_record_stage(dev, cmd, &ds);
}

static struct velri_completion *acquire_ring_slot_locked(velri_backend_device *dev) {
    struct velri_completion *slot = nullptr;
    for (;;) {
        for (uint32_t i = 0U; i < VK_CMD_RING_SIZE; ++i) {
            if (!dev->ring[i].in_use) {
                slot = &dev->ring[i];
                break;
            }
        }
        if (slot) break;
        velri_os_cond_wait(dev->slot_cv, dev->mtx);
    }
    slot->in_use = true;
    slot->splitk_pool_idx = -1;
    slot->is_captured_graph = false;
    slot->waited = false;
    slot->pending_argmax_out = nullptr;
    slot->argmax_out_buf = nullptr;
    return slot;
}

void velri_vk_record_argmax(velri_backend_device *dev, VkCommandBuffer cmd, uint64_t logits_bda,
                            uint32_t count, const vk_buf *part_buf, const vk_buf *out_buf) {
    VkPipeline pipe = velri_vk_load_pipe(dev, PIPE_ARGMAX_F32);
    if (!pipe || !out_buf || count == 0U) return;
    VkMemoryBarrier before = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    dev->vkCmdPipelineBarrier(cmd,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &before, 0U, nullptr,
                              0U, nullptr);

    uint32_t gx0 = grid_x_vec4_256(count);
    if (gx0 > VK_ARGMAX_MAX_STAGE0_WGS) gx0 = VK_ARGMAX_MAX_STAGE0_WGS;
    gx0 = velri_vk_clamp_gx(dev, gx0);

    if (gx0 == 1U || !part_buf) {
        record_argmax_stage(dev, cmd, pipe, logits_bda, (uint64_t)out_buf->bda, count, 0U, 1U);
    } else {
        record_argmax_stage(dev, cmd, pipe, logits_bda, (uint64_t)part_buf->bda, count, 0U, gx0);
        velri_vk_record_compute_barrier(dev, cmd);
        record_argmax_stage(dev, cmd, pipe, (uint64_t)part_buf->bda, (uint64_t)out_buf->bda, gx0,
                            1U, 1U);
    }

    VkMemoryBarrier after = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              0U, 1U, &after, 0U, nullptr, 0U, nullptr);
}

velri_status velri_vk_argmax_f32(velri_backend_device *dev, const velri_buffer_binding *src,
                                 uint32_t count, int32_t *out_index) {
    if (!dev || !src || !src->mem_handle || count == 0U || !out_index) return VELRI_ERR_INVALID;
    *out_index = -1;
    const vk_buf *vb = (const vk_buf *)src->mem_handle;
    size_t req_bytes = (size_t)count * sizeof(float);
    if (src->byte_offset > vb->size || req_bytes > vb->size - src->byte_offset) {
        return VELRI_ERR_INVALID;
    }

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    if (st != VELRI_OK) return st;
    if (!velri_vk_load_pipe(dev, PIPE_ARGMAX_F32)) {
        return VELRI_ERR_UNSUPPORTED;
    }

    velri_os_mutex_lock(dev->readback_mtx);
    velri_os_mutex_lock(dev->mtx);
    struct velri_completion *slot = acquire_ring_slot_locked(dev);
    const vk_buf *part_buf = dev->argmax_part_buf;
    const vk_buf *out_buf = dev->argmax_out_buf;
    velri_os_mutex_unlock(dev->mtx);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    st = VELRI_OK;
    if (dev->vkResetCommandBuffer(slot->cmd, 0U) != VK_SUCCESS ||
        dev->vkBeginCommandBuffer(slot->cmd, &bi) != VK_SUCCESS) {
        st = VELRI_ERR_EXEC;
    } else {
        uint64_t logits_bda = (uint64_t)(vb->bda + (VkDeviceAddress)src->byte_offset);
        velri_vk_record_argmax(dev, slot->cmd, logits_bda, count, part_buf, out_buf);
        if (dev->vkEndCommandBuffer(slot->cmd) != VK_SUCCESS) st = VELRI_ERR_EXEC;
    }

    if (st == VELRI_OK) {
        velri_os_mutex_lock(dev->mtx);
        st = velri_vk_submit_compute_locked(dev, slot->cmd, slot->fence);
        velri_os_mutex_unlock(dev->mtx);
    }
    if (st == VELRI_OK) {
        if (dev->vkWaitForFences(dev->device, 1U, &slot->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            st = VELRI_ERR_EXEC;
        } else {
            velri_vk_decode_argmax_result(out_buf->host_map, out_index);
        }
    }

    velri_os_mutex_lock(dev->mtx);
    velri_vk_release_completion_locked(dev, slot);
    velri_os_mutex_unlock(dev->mtx);
    velri_os_mutex_unlock(dev->readback_mtx);
    return st;
}

/* ---- 4. Execution Backend Contract ---- */

static size_t estimate_batch_splitk_bytes(const velri_backend_device *dev,
                                          const velri_submit_item *items, uint32_t count) {
    size_t max_bytes = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (items[i].prepared) {
            if (items[i].prepared->splitk_bytes > max_bytes) {
                max_bytes = items[i].prepared->splitk_bytes;
            }
        } else if (items[i].region && (items[i].region->kind == VELRI_REGION_SDPA ||
                                       items[i].region->kind == VELRI_REGION_STREAM_MIX)) {
            struct velri_prepared_op tmp;
            if (velri_vk_resolve_region_pipes(dev, items[i].region, &tmp) == VELRI_OK &&
                tmp.splitk_bytes > max_bytes) {
                max_bytes = tmp.splitk_bytes;
            }
        } else if (items[i].op &&
                   (items[i].op->kind == VELRI_OP_LINEAR || items[i].op->kind == VELRI_OP_CUSTOM)) {
            struct velri_prepared_op tmp;
            if (velri_vk_resolve_op_pipes(dev, items[i].op, &tmp) == VELRI_OK &&
                tmp.splitk_bytes > max_bytes) {
                max_bytes = tmp.splitk_bytes;
            }
        }
    }
    return max_bytes;
}

static size_t estimate_batch_arg_bytes(const velri_submit_item *items, uint32_t count) {
    const size_t dense_slab =
        velri_align_up(sizeof(vk_qkv_slab_args) > sizeof(vk_gated_gemv_slab_args)
                           ? sizeof(vk_qkv_slab_args)
                           : sizeof(vk_gated_gemv_slab_args),
                       16U);
    const size_t multi_slab = velri_align_up(sizeof(vk_w8_prefill_multi_slab), 16U);
    const size_t ml_need = (multi_slab > dense_slab) ? multi_slab : dense_slab;
    const size_t sparse_sdpa_slab = velri_align_up(sizeof(vk_sparse_sdpa_slab), 16U);
    const size_t gdn_gate_slab = velri_align_up(sizeof(vk_gdn_gate_conv1d_slab), 16U);
    const size_t qsa_idx_slab = velri_align_up(sizeof(vk_qsa_idx_qk_prep_slab), 16U);
    const size_t bmm_topk_slab = velri_align_up(sizeof(vk_bmm_topk_slab), 16U);
    const size_t sparse_idx_slab = velri_align_up(sizeof(vk_sparse_index_topk_slab), 16U);
    const size_t smix_cd_slab = velri_align_up(sizeof(vk_stream_mix_combine_down_gated_slab), 16U);
    size_t need = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (items[i].op) {
            if (items[i].op->kind == VELRI_OP_RMSNORM) {
                need += qsa_idx_slab;
            } else if (items[i].op->kind == VELRI_OP_BATCHED_MATMUL &&
                       items[i].op->raw.attr.batched_matmul.layout == VELRI_BMM_SEQ_NT) {
                need += bmm_topk_slab;
            }
            continue;
        }
        if (!items[i].region) {
            continue;
        }
        switch (items[i].region->kind) {
        case VELRI_REGION_MULTI_LINEAR:
            need += ml_need;
            break;
        case VELRI_REGION_QKV_PROJ:
        case VELRI_REGION_GATED_MLP:
            need += dense_slab;
            break;
        case VELRI_REGION_STREAM_MIX:
            need += smix_cd_slab;
            break;
        case VELRI_REGION_RECURRENT_GATE:
            need += gdn_gate_slab;
            break;
        case VELRI_REGION_SDPA:
            if (items[i].region->raw.attr.sdpa.sparse_block_size > 0U) {
                need += sparse_sdpa_slab;
            }
            break;
        case VELRI_REGION_SPARSE_INDEX_TOPK:
            need += sparse_idx_slab;
            break;
        default:
            break;
        }
    }
    if (count > 0U && items[0].params && velri_step_is_paged_batch(items[0].params)) {
        size_t pt = items[0].params->seq_len_override;
        size_t bt = (size_t)items[0].params->block_table_len;
        need += velri_align_up(pt * sizeof(uint32_t), 16U) * 2U +
                velri_align_up(pt * sizeof(vk_paged_tok_desc), 16U) +
                velri_align_up(bt * sizeof(uint32_t), 16U);
    }
    return need;
}

velri_status velri_vk_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, velri_completion **out_completion) {
    if (!out_completion) return VELRI_ERR_INVALID;
    *out_completion = nullptr;
    if (!dev || !items || count == 0U) return VELRI_ERR_INVALID;

    const size_t need_sk_bytes = estimate_batch_splitk_bytes(dev, items, count);
    const size_t need_arg_bytes = estimate_batch_arg_bytes(items, count);

    velri_os_mutex_lock(dev->mtx);
    velri_status st = velri_vk_activate_locked(dev);
    if (st != VELRI_OK) {
        velri_os_mutex_unlock(dev->mtx);
        return st;
    }
    struct velri_completion *slot = acquire_ring_slot_locked(dev);

    if (slot->enc_scratch_cap < count || !slot->arg_buf || slot->arg_buf->size < need_arg_bytes) {
        st = VELRI_ERR_NOMEM;
    }
    vk_buf *sk_buf = nullptr;
    if (st == VELRI_OK && need_sk_bytes > 0U) {
        st = velri_vk_splitk_acquire_locked(dev, need_sk_bytes, &slot->splitk_pool_idx, &sk_buf);
    }
    if (st != VELRI_OK) {
        velri_vk_release_completion_locked(dev, slot);
        velri_os_mutex_unlock(dev->mtx);
        return st;
    }
    /* Release dev->mtx! Encode AND record this private ring slot completely in parallel! */
    velri_os_mutex_unlock(dev->mtx);

    vk_arg_writer arg_w = {
        .buf = slot->arg_buf,
        .used = 0U,
        .cap = slot->arg_buf ? slot->arg_buf->size : 0U,
        .failed = false,
    };
    const uint64_t sk_bda = sk_buf ? (uint64_t)sk_buf->bda : 0ULL;
    const size_t sk_cap = sk_buf ? sk_buf->size : 0U;
    uint32_t num_enc = 0U;
    st = velri_vk_encode_batch(dev, items, count, 0ULL, sk_bda != 0ULL, false, sk_bda, sk_cap,
                               &arg_w, nullptr, nullptr, slot->enc_scratch, slot->enc_scratch_cap,
                               &num_enc, nullptr);

    if (st == VELRI_OK) {
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (dev->vkResetCommandBuffer(slot->cmd, 0U) != VK_SUCCESS ||
            dev->vkBeginCommandBuffer(slot->cmd, &bi) != VK_SUCCESS) {
            st = VELRI_ERR_EXEC;
        } else {
            velri_vk_record_encoded_dispatches(dev, slot->cmd, items, count, slot->enc_scratch,
                                               num_enc, sk_bda, sk_cap);
            if (dev->vkEndCommandBuffer(slot->cmd) != VK_SUCCESS) {
                st = VELRI_ERR_EXEC;
            }
        }
    }

    velri_os_mutex_lock(dev->mtx);
    if (st == VELRI_OK) {
        st = velri_vk_submit_compute_locked(dev, slot->cmd, slot->fence);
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

/* ---- 5. Completion Backend Contract ---- */

static VkResult wait_captured_fence(velri_backend_device *dev, velri_completion *comp) {
    /* Discrete GPUs incur ~15-40 us Linux MSI-X IRQ/scheduler wakeup latency from blocking
     * vkWaitForFences. Sleep via timed vkWaitForFences until ~400 us before the adaptive EWMA
     * completion time, then poll vkGetFenceStatus for a strictly bounded <= 1 ms window before
     * falling back to blocking vkWaitForFences. */
    static const uint64_t k_lead_ns = 400000ULL;
    static const uint64_t k_min_est_ns = 500000ULL;
    static const uint64_t k_max_est_ns = 200000000ULL;
    static const uint64_t k_spin_cap_ns = 1000000ULL;

    VkResult res = dev->vkGetFenceStatus(dev->device, comp->fence);
    if (res == VK_NOT_READY) {
        const uint64_t est = comp->est_wait_ns;
        if (est >= k_min_est_ns && est <= k_max_est_ns) {
            const uint64_t now0 = velri_os_monotonic_ns();
            const uint64_t elapsed = (now0 >= comp->submit_ns) ? (now0 - comp->submit_ns) : 0ULL;
            if (est > k_lead_ns && elapsed < est - k_lead_ns) {
                const uint64_t sleep_ns = (est - k_lead_ns) - elapsed;
                res = dev->vkWaitForFences(dev->device, 1U, &comp->fence, VK_TRUE, sleep_ns);
            }
            if (res == VK_TIMEOUT || res == VK_NOT_READY) {
                const uint64_t spin_deadline = velri_os_monotonic_ns() + k_spin_cap_ns;
                for (;;) {
                    for (uint32_t k = 0U; k < 32U; ++k) {
                        res = dev->vkGetFenceStatus(dev->device, comp->fence);
                        if (res != VK_NOT_READY) {
                            break;
                        }
                        velri_os_cpu_relax();
                    }
                    if (res != VK_NOT_READY || velri_os_monotonic_ns() >= spin_deadline) {
                        break;
                    }
                }
            }
        }
        if (res == VK_NOT_READY || res == VK_TIMEOUT) {
            res = dev->vkWaitForFences(dev->device, 1U, &comp->fence, VK_TRUE, UINT64_MAX);
        }
    }
    if (res == VK_SUCCESS && comp->submit_ns != 0ULL) {
        const uint64_t done_ns = velri_os_monotonic_ns();
        if (done_ns > comp->submit_ns) {
            const uint64_t actual = done_ns - comp->submit_ns;
            if (comp->est_wait_ns == 0ULL) {
                comp->est_wait_ns = actual;
            } else if (actual < comp->est_wait_ns) {
                comp->est_wait_ns = (comp->est_wait_ns + actual) >> 1U;
            } else {
                comp->est_wait_ns = (comp->est_wait_ns * 3ULL + actual) >> 2U;
            }
        }
    }
    return res;
}

velri_status velri_vk_wait(velri_backend_device *dev, velri_completion *comp) {
    if (!dev || !comp) {
        return VELRI_ERR_INVALID;
    }
    VkResult res =
        (comp->is_captured_graph && !dev->caps.is_uma && dev->vkGetFenceStatus != nullptr)
            ? wait_captured_fence(dev, comp)
            : dev->vkWaitForFences(dev->device, 1U, &comp->fence, VK_TRUE, UINT64_MAX);
    if (res != VK_SUCCESS) {
        return VELRI_ERR_EXEC;
    }
    if (comp->pending_argmax_out && comp->argmax_out_buf) {
        velri_vk_decode_argmax_result(comp->argmax_out_buf->host_map, comp->pending_argmax_out);
        comp->pending_argmax_out = nullptr;
        comp->argmax_out_buf = nullptr;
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
