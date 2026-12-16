#ifndef VELRI_VK_ABI_TYPES_H
#define VELRI_VK_ABI_TYPES_H

/*
 * Single source of truth for all 68 Vulkan push-constant and host-BDA ABI structs.
 * Shared verbatim between C23 (`!defined(GL_core_profile)`) and GLSL 460 (`defined(GL_core_profile)`).
 * Under GL_EXT_scalar_block_layout, every scalar member (uint64_t=8, uint32_t=4, float=4)
 * has identical byte alignment and offset to C23 struct layout.
 */

#ifdef GL_core_profile

#define VK_F_U64(name) uint64_t name;
#define VK_F_U32(name) uint name;
#define VK_F_F32(name) float name;

#define VK_PUSH_CONST(fields_macro, var_name)                                                      \
    layout(push_constant, scalar) uniform VkPushConstBlock { fields_macro } var_name

#define VK_BDA_RO_STRUCT(ref_name, align_bytes, fields_macro)                                      \
    layout(buffer_reference, scalar, buffer_reference_align = align_bytes) readonly buffer         \
        ref_name {                                                                                 \
        fields_macro                                                                               \
    }

#define VK_BDA_RW_STRUCT(ref_name, align_bytes, fields_macro)                                      \
    layout(buffer_reference, scalar, buffer_reference_align = align_bytes) buffer ref_name {       \
        fields_macro                                                                               \
    }

#define VK_GLSL_STRUCT(struct_name, fields_macro)                                                  \
    struct struct_name {                                                                           \
        fields_macro                                                                               \
    }

#else /* C23 */

#include "backend.h"

#include <stddef.h>
#include <stdint.h>

#define VK_F_U64(name) alignas(8) uint64_t name;
#define VK_F_U32(name) alignas(4) uint32_t name;
#define VK_F_F32(name) alignas(4) float name;

#define VK_ABI_PC_STRUCT(c_name, fields_macro)                                                     \
    typedef struct {                                                                               \
        fields_macro                                                                               \
    } c_name;                                                                                      \
    static_assert(sizeof(c_name) <= VK_MAX_PC_BYTES)

#define VK_ABI_BDA_STRUCT(c_name, fields_macro)                                                    \
    typedef struct {                                                                               \
        fields_macro                                                                               \
    } c_name

#endif /* GL_core_profile */

/* ---- Field Definitions for All 68 ABI Structs (56 Push-Constant + 12 Host-BDA) ---- */

#define VK_FIELDS_rms_norm_args                                                                    \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(has_weight)                                                                           \
    VK_F_U32(unit_offset)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(x_tok_stride)                                                                         \
    VK_F_U32(y_tok_stride)                                                                         \
    VK_F_U32(w_group_stride)

#define VK_FIELDS_fused_add_rms_norm_args                                                          \
    VK_F_U64(residual_inout)                                                                       \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(r_stride)                                                                             \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(has_weight)                                                                           \
    VK_F_U32(unit_offset)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U64(inject)                                                                               \
    VK_F_U32(inj_stride)                                                                           \
    VK_F_U32(pad)                                                                                  \
    VK_F_U64(residual_out)

#define VK_FIELDS_layer_norm_args                                                                  \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(has_weight)                                                                           \
    VK_F_U32(has_bias)                                                                             \
    VK_F_U32(grid_x)

#define VK_FIELDS_rope_args                                                                        \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(cos_tbl)                                                                              \
    VK_F_U64(sin_tbl)                                                                              \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(n_tokens)                                                                             \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(rotary_dim)                                                                           \
    VK_F_U32(pos_offset)                                                                           \
    VK_F_U32(tok_sx)                                                                               \
    VK_F_U32(head_sx)                                                                              \
    VK_F_U32(tok_sy)                                                                               \
    VK_F_U32(head_sy)                                                                              \
    VK_F_U32(mode)

#define VK_FIELDS_activation_args                                                                  \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(count)                                                                                \
    VK_F_F32(clamp_limit)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_gated_mlp_args                                                                   \
    VK_F_U64(gate)                                                                                 \
    VK_F_U64(up)                                                                                   \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(count)                                                                                \
    VK_F_F32(clamp_limit)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(col_dim)                                                                              \
    VK_F_U32(gate_row_stride)                                                                      \
    VK_F_U32(up_row_stride)

#define VK_FIELDS_vec_axpby_args                                                                   \
    VK_F_U64(a)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(count)                                                                                \
    VK_F_F32(alpha)                                                                                \
    VK_F_F32(beta)                                                                                 \
    VK_F_U32(has_b)                                                                                \
    VK_F_U32(grid_x)

#define VK_FIELDS_vec_mul_args                                                                     \
    VK_F_U64(a)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(count)                                                                                \
    VK_F_U32(grid_x)

#define VK_FIELDS_mask_args                                                                        \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(sparse_blocks)                                                                        \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(kv_end)                                                                               \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal)                                                                               \
    VK_F_U32(x_t_stride)                                                                           \
    VK_F_U32(x_h_stride)                                                                           \
    VK_F_U32(y_t_stride)                                                                           \
    VK_F_U32(y_h_stride)                                                                           \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(sb_stride)                                                                            \
    VK_F_U32(k_blocks)                                                                             \
    VK_F_U32(sparse_block_size)                                                                    \
    VK_F_U32(sparse_keep_tail)                                                                     \
    VK_F_U32(pad)

#define VK_FIELDS_softmax_args                                                                     \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(cols)                                                                                 \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(t_count)                                                                              \
    VK_F_U32(x_t_stride)                                                                           \
    VK_F_U32(y_t_stride)                                                                           \
    VK_F_U32(grid_x)

#define VK_FIELDS_fwht_args                                                                        \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(suh)                                                                                  \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(cols)                                                                                 \
    VK_F_U32(block_size)                                                                           \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(suh_mode)                                                                             \
    VK_F_F32(inv_sqrt_b)                                                                           \
    VK_F_U32(pad)

#define VK_FIELDS_ortho_dct_fwht_args                                                              \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(suh)                                                                                  \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(x_cols)                                                                               \
    VK_F_U32(y_cols)                                                                               \
    VK_F_U32(p2)                                                                                   \
    VK_F_U32(q)                                                                                    \
    VK_F_U32(b_stride)                                                                             \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(suh_mode)                                                                             \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(block_size)                                                                           \
    VK_F_F32(inv_sqrt)                                                                             \
    VK_F_U32(pad)

#define VK_FIELDS_quantize_row_args                                                                \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(x_i8)                                                                                 \
    VK_F_U64(scale_out)                                                                            \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(xi8_stride)                                                                           \
    VK_F_U32(grid_x)

#define VK_FIELDS_argmax_args                                                                      \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(out_buf)                                                                              \
    VK_F_U32(count)                                                                                \
    VK_F_U32(stage)                                                                                \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_rms_quant_args                                                                   \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(weight)                                                                               \
    VK_F_U64(normalized)                                                                           \
    VK_F_U64(quantized)                                                                            \
    VK_F_U64(scale)                                                                                \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(xi8_stride)                                                                           \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(unit_offset)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_add_rms_quant_args                                                               \
    VK_F_U64(residual)                                                                             \
    VK_F_U64(delta)                                                                                \
    VK_F_U64(weight)                                                                               \
    VK_F_U64(normalized)                                                                           \
    VK_F_U64(quantized)                                                                            \
    VK_F_U64(scale)                                                                                \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(xi8_stride)                                                                           \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(unit_offset)                                                                          \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_gated_silu_quant_args                                                            \
    VK_F_U64(gate)                                                                                 \
    VK_F_U64(up)                                                                                   \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(x_i8)                                                                                 \
    VK_F_U64(scale_out)                                                                            \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(xi8_stride)                                                                           \
    VK_F_F32(clamp_limit)                                                                          \
    VK_F_U32(act_kind)                                                                             \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_prefill_rope_kv_args                                                             \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k)                                                                                    \
    VK_F_U64(v)                                                                                    \
    VK_F_U64(cos_tbl)                                                                              \
    VK_F_U64(sin_tbl)                                                                              \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_q_heads)                                                                            \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(pos_offset)                                                                           \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(q_stride)                                                                             \
    VK_F_U32(k_stride)                                                                             \
    VK_F_U32(v_stride)                                                                             \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(grid_x)

#define VK_FIELDS_linear_args                                                                      \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(x_scale)                                                                              \
    VK_F_U64(w_scale)                                                                              \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(split_k)                                                                              \
    VK_F_U64(residual)                                                                             \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_slab_dispatch_args                                                               \
    VK_F_U64(slab)                                                                                 \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_qkv_slab_args                                                                    \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(qw)                                                                                   \
    VK_F_U64(kw)                                                                                   \
    VK_F_U64(vw)                                                                                   \
    VK_F_U64(q_bias)                                                                               \
    VK_F_U64(k_bias)                                                                               \
    VK_F_U64(v_bias)                                                                               \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k)                                                                                    \
    VK_F_U64(v)                                                                                    \
    VK_F_U64(c)                                                                                    \
    VK_F_U64(s)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(step)                                                                                 \
    VK_F_U64(norm_weight)                                                                          \
    VK_F_U64(norm_y)                                                                               \
    VK_F_U32(k4)                                                                                   \
    VK_F_U32(q_heads)                                                                              \
    VK_F_U32(kv_heads)                                                                             \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(pos)                                                                                  \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)

#define VK_FIELDS_gated_gemv_slab_args                                                             \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(gate_w)                                                                               \
    VK_F_U64(up_w)                                                                                 \
    VK_F_U64(gate_bias)                                                                            \
    VK_F_U64(up_bias)                                                                              \
    VK_F_U64(up)                                                                                   \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(norm_weight)                                                                          \
    VK_F_U64(norm_y)                                                                               \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(k4)                                                                                   \
    VK_F_U32(w_stride_bytes)                                                                       \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(clamp_limit)                                                                          \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(pad)

#define VK_FIELDS_ln_gemv_args                                                                     \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(ln_w)                                                                                 \
    VK_F_U64(ln_b)                                                                                 \
    VK_F_U64(ln_y)                                                                                 \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(k4)                                                                                   \
    VK_F_U32(w_stride_bytes)                                                                       \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_split_k_reduce_args                                                              \
    VK_F_U64(partials)                                                                             \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(x_scale)                                                                              \
    VK_F_U64(w_scale)                                                                              \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(part_stride_u4)                                                                       \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(split_k)                                                                              \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_w8_prefill_multi_slab                                                            \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(x_scale)                                                                              \
    VK_F_U64(w0)                                                                                   \
    VK_F_U64(w1)                                                                                   \
    VK_F_U64(w2)                                                                                   \
    VK_F_U64(ws0)                                                                                  \
    VK_F_U64(ws1)                                                                                  \
    VK_F_U64(ws2)                                                                                  \
    VK_F_U64(b0)                                                                                   \
    VK_F_U64(b1)                                                                                   \
    VK_F_U64(b2)                                                                                   \
    VK_F_U64(y0)                                                                                   \
    VK_F_U64(y1)                                                                                   \
    VK_F_U64(y2)                                                                                   \
    VK_F_U32(m0)                                                                                   \
    VK_F_U32(m1)                                                                                   \
    VK_F_U32(m2)                                                                                   \
    VK_F_U32(ys0)                                                                                  \
    VK_F_U32(ys1)                                                                                  \
    VK_F_U32(ys2)                                                                                  \
    VK_F_U32(fl0)                                                                                  \
    VK_F_U32(fl1)                                                                                  \
    VK_F_U32(fl2)                                                                                  \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_stride)                                                                             \
    VK_F_U32(n_proj)                                                                               \
    VK_F_U32(tile_off1)                                                                            \
    VK_F_U32(tile_off2)                                                                            \
    VK_F_U32(total_grid_x)                                                                         \
    VK_F_U32(pad)

#define VK_FIELDS_embedding_args                                                                   \
    VK_F_U64(table)                                                                                \
    VK_F_U64(ids)                                                                                  \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(vocab)                                                                                \
    VK_F_U32(table_stride)                                                                         \
    VK_F_U32(out_stride)                                                                           \
    VK_F_U32(pos_offset)                                                                           \
    VK_F_U32(has_ids)                                                                              \
    VK_F_U32(grid_x)

#define VK_FIELDS_copy_last_row_args                                                               \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(src_row)                                                                              \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(grid_x)

#define VK_FIELDS_kv_append_args                                                                   \
    VK_F_U64(k_in)                                                                                 \
    VK_F_U64(v_in)                                                                                 \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(k_stride)                                                                             \
    VK_F_U32(v_stride)                                                                             \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(same_kv_cache)                                                                        \
    VK_F_U32(grid_x)

#define VK_FIELDS_attention_args                                                                   \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(q_stride)                                                                             \
    VK_F_U32(o_stride)                                                                             \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal)                                                                               \
    VK_F_F32(scale)                                                                                \
    VK_F_U32(value_slices)                                                                         \
    VK_F_U64(k_new)                                                                                \
    VK_F_U64(v_new)

#define VK_FIELDS_split_kv_args                                                                    \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(partials)                                                                             \
    VK_F_U64(step_params)                                                                          \
    VK_F_U64(indirect_entry)                                                                       \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(part_stride)                                                                          \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal)                                                                               \
    VK_F_U32(n_splits)                                                                             \
    VK_F_U32(group_heads)                                                                          \
    VK_F_F32(scale)

#define VK_FIELDS_split_kv_reduce_args                                                             \
    VK_F_U64(partials)                                                                             \
    VK_F_U64(out)                                                                                  \
    VK_F_U64(indirect_entry)                                                                       \
    VK_F_U64(gate)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(part_stride)                                                                          \
    VK_F_U32(n_splits)                                                                             \
    VK_F_U32(value_slices)                                                                         \
    VK_F_U32(gate_head_stride)                                                                     \
    VK_F_U32(gate_flags)                                                                           \
    VK_F_U32(pad)

#define VK_FIELDS_paged_sdpa_args                                                                  \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(out_buf)                                                                              \
    VK_F_U64(tok_descs)                                                                            \
    VK_F_U64(block_table)                                                                          \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(q_stride)                                                                             \
    VK_F_U32(out_stride)                                                                           \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal)                                                                               \
    VK_F_U32(block_shift)                                                                          \
    VK_F_U32(block_mask)                                                                           \
    VK_F_F32(scale)

#define VK_FIELDS_paged_tok_desc                                                                   \
    VK_F_U32(bt_off)                                                                               \
    VK_F_U32(kv_len_before)                                                                        \
    VK_F_U32(local_t)                                                                              \
    VK_F_U32(seq_len)

#define VK_FIELDS_sdpa_indirect_setup_args                                                         \
    VK_F_U64(step_params)                                                                          \
    VK_F_U64(descs)                                                                                \
    VK_F_U64(entries)                                                                              \
    VK_F_U32(num_layers)                                                                           \
    VK_F_U32(pad)

#define VK_FIELDS_sdpa_layer_desc                                                                  \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(min_len)                                                                              \
    VK_F_U32(split_limit)                                                                          \
    VK_F_U32(group_heads)                                                                          \
    VK_F_U32(target_wgs)                                                                           \
    VK_F_U32(keys_per_split)                                                                       \
    VK_F_U32(max_splits_cap)                                                                       \
    VK_F_U32(can_slice_decode)                                                                     \
    VK_F_U32(allow_reduce_slice)                                                                   \
    VK_F_U32(causal)                                                                               \
    VK_F_U32(pad) /* > 0 => sparse SDPA budget (0 => dense SDPA) */

#define VK_FIELDS_batched_linear_args                                                              \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_groups)                                                                             \
    VK_F_U32(in_dim)                                                                               \
    VK_F_U32(out_dim)                                                                              \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(scale)

#define VK_FIELDS_bmm_seq_args                                                                     \
    VK_F_U64(a)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_groups)                                                                             \
    VK_F_U32(inner_dim)                                                                            \
    VK_F_U32(out_dim)                                                                              \
    VK_F_U32(a_t_stride)                                                                           \
    VK_F_U32(a_h_stride)                                                                           \
    VK_F_U32(b_h_stride)                                                                           \
    VK_F_U32(b_r_stride)                                                                           \
    VK_F_U32(y_t_stride)                                                                           \
    VK_F_U32(y_h_stride)                                                                           \
    VK_F_F32(scale)                                                                                \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(kv_div)                                                                               \
    VK_F_F32(out_scale)                                                                            \
    VK_F_U32(fuse_flags)

#define VK_FIELDS_bmm_topk_slab                                                                    \
    VK_F_U64(a)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(scores_tmp)                                                                           \
    VK_F_U64(indices)                                                                              \
    VK_F_U64(values)                                                                               \
    VK_F_U64(step_params)                                                                          \
    VK_F_U64(counters)                                                                             \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(inner_dim)                                                                            \
    VK_F_U32(out_dim)                                                                              \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(a_t_stride)                                                                           \
    VK_F_U32(a_h_stride)                                                                           \
    VK_F_U32(b_r_stride)                                                                           \
    VK_F_U32(scores_stride)                                                                        \
    VK_F_U32(idx_stride)                                                                           \
    VK_F_U32(val_stride)                                                                           \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(kv_div)                                                                               \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(pre_act)                                                                              \
    VK_F_F32(scale)                                                                                \
    VK_F_F32(out_scale)                                                                            \
    VK_F_U32(pad0)

#define VK_FIELDS_sparse_index_topk_slab                                                           \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_pool)                                                                               \
    VK_F_U64(merge_buf)                                                                            \
    VK_F_U64(indices)                                                                              \
    VK_F_U64(values)                                                                               \
    VK_F_U64(step_params)                                                                          \
    VK_F_U64(counters)                                                                             \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(max_blocks)                                                                           \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(q_t_stride)                                                                           \
    VK_F_U32(q_h_stride)                                                                           \
    VK_F_U32(k_r_stride)                                                                           \
    VK_F_U32(idx_stride)                                                                           \
    VK_F_U32(val_stride)                                                                           \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(kv_div)                                                                               \
    VK_F_U32(splits)                                                                               \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(scale)                                                                                \
    VK_F_F32(out_scale)                                                                            \
    VK_F_U32(pad0)                                                                                 \
    VK_F_U32(pad1)

#define VK_FIELDS_fast_embed_args                                                                  \
    VK_F_U64(token_ids)                                                                            \
    VK_F_U64(embed_w)                                                                              \
    VK_F_U64(next_norm_w)                                                                          \
    VK_F_U64(x_out)                                                                                \
    VK_F_U64(meta_out)                                                                             \
    VK_F_U32(dim4)                                                                                 \
    VK_F_U32(vocab_size)                                                                           \
    VK_F_U32(embed_stride)                                                                         \
    VK_F_U32(embed_dtype)                                                                          \
    VK_F_U32(norm_flags)                                                                           \
    VK_F_F32(embed_scale)

#define VK_FIELDS_fast_premeta_rms_quant_args                                                      \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(meta_in)                                                                              \
    VK_F_U64(x_i8_out)                                                                             \
    VK_F_U64(x_scale_out)                                                                          \
    VK_F_U32(dim4)                                                                                 \
    VK_F_U32(meta_count)                                                                           \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)

#define VK_FIELDS_fast_qkv_direct_args                                                             \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(meta_in)                                                                              \
    VK_F_U64(qw)                                                                                   \
    VK_F_U64(kw)                                                                                   \
    VK_F_U64(vw)                                                                                   \
    VK_F_U64(ep)                                                                                   \
    VK_F_U32(q_pairs)                                                                              \
    VK_F_U32(kv_pairs)                                                                             \
    VK_F_U32(k16)                                                                                  \
    VK_F_U32(half_dim)                                                                             \
    VK_F_U32(meta_count)                                                                           \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(grid_x)

#define VK_FIELDS_fast_qkv_ep_slab                                                                 \
    VK_F_U64(q_scale)                                                                              \
    VK_F_U64(k_scale)                                                                              \
    VK_F_U64(v_scale)                                                                              \
    VK_F_U64(q_bias)                                                                               \
    VK_F_U64(k_bias)                                                                               \
    VK_F_U64(v_bias)                                                                               \
    VK_F_U64(q_out)                                                                                \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(cos_tbl)                                                                              \
    VK_F_U64(sin_tbl)                                                                              \
    VK_F_U64(step)                                                                                 \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(pad)

#define VK_FIELDS_fast_sdpa_args                                                                   \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(out_buf)                                                                              \
    VK_F_U64(meta_out)                                                                             \
    VK_F_U64(step)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(gqa_group)                                                                            \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal_flags)                                                                         \
    VK_F_F32(scale)                                                                                \
    VK_F_U32(pad)

#define VK_FIELDS_fast_sdpa_reduce_args                                                            \
    VK_F_U64(partials)                                                                             \
    VK_F_U64(attn_out)                                                                             \
    VK_F_U64(meta_out)                                                                             \
    VK_F_U64(indirect_entry)                                                                       \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(part_stride)                                                                          \
    VK_F_U32(pad)

#define VK_FIELDS_fast_gemv_res_direct_args                                                        \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(meta_in)                                                                              \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(w_scale)                                                                              \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(residual)                                                                             \
    VK_F_U64(next_norm_w)                                                                          \
    VK_F_U64(meta_out)                                                                             \
    VK_F_U32(channels)                                                                             \
    VK_F_U32(k16)                                                                                  \
    VK_F_U32(stride16)                                                                             \
    VK_F_U32(meta_count)                                                                           \
    VK_F_U32(next_norm_flags)                                                                      \
    VK_F_U32(grid_x)

#define VK_FIELDS_fast_gated_direct_args                                                           \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(meta_in)                                                                              \
    VK_F_U64(gate_w)                                                                               \
    VK_F_U64(up_w)                                                                                 \
    VK_F_U64(gate_scale)                                                                           \
    VK_F_U64(up_scale)                                                                             \
    VK_F_U64(gate_bias)                                                                            \
    VK_F_U64(up_bias)                                                                              \
    VK_F_U64(y_out)                                                                                \
    VK_F_U64(meta_out)                                                                             \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(k16)                                                                                  \
    VK_F_U32(meta_count)                                                                           \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)                                                                                  \
    VK_F_F32(clamp_limit)                                                                          \
    VK_F_U32(grid_x)

/* ---- C23 Struct Typedefs & Exact Layout Assertions ---- */

#ifndef GL_core_profile

VK_ABI_PC_STRUCT(vk_rms_norm_args, VK_FIELDS_rms_norm_args);
static_assert(sizeof(vk_rms_norm_args) == 72);
static_assert(offsetof(vk_rms_norm_args, x) == 0);
static_assert(offsetof(vk_rms_norm_args, w) == 8);
static_assert(offsetof(vk_rms_norm_args, y) == 16);
static_assert(offsetof(vk_rms_norm_args, rows) == 24);
static_assert(offsetof(vk_rms_norm_args, dim) == 28);
static_assert(offsetof(vk_rms_norm_args, x_stride) == 32);
static_assert(offsetof(vk_rms_norm_args, y_stride) == 36);
static_assert(offsetof(vk_rms_norm_args, eps) == 40);
static_assert(offsetof(vk_rms_norm_args, has_weight) == 44);
static_assert(offsetof(vk_rms_norm_args, unit_offset) == 48);
static_assert(offsetof(vk_rms_norm_args, grid_x) == 52);
static_assert(offsetof(vk_rms_norm_args, n_heads) == 56);
static_assert(offsetof(vk_rms_norm_args, x_tok_stride) == 60);
static_assert(offsetof(vk_rms_norm_args, y_tok_stride) == 64);
static_assert(offsetof(vk_rms_norm_args, w_group_stride) == 68);

VK_ABI_PC_STRUCT(vk_fused_add_rms_norm_args, VK_FIELDS_fused_add_rms_norm_args);
static_assert(sizeof(vk_fused_add_rms_norm_args) == 96);
static_assert(offsetof(vk_fused_add_rms_norm_args, residual_inout) == 0);
static_assert(offsetof(vk_fused_add_rms_norm_args, x) == 8);
static_assert(offsetof(vk_fused_add_rms_norm_args, w) == 16);
static_assert(offsetof(vk_fused_add_rms_norm_args, y) == 24);
static_assert(offsetof(vk_fused_add_rms_norm_args, rows) == 32);
static_assert(offsetof(vk_fused_add_rms_norm_args, dim) == 36);
static_assert(offsetof(vk_fused_add_rms_norm_args, r_stride) == 40);
static_assert(offsetof(vk_fused_add_rms_norm_args, x_stride) == 44);
static_assert(offsetof(vk_fused_add_rms_norm_args, y_stride) == 48);
static_assert(offsetof(vk_fused_add_rms_norm_args, eps) == 52);
static_assert(offsetof(vk_fused_add_rms_norm_args, has_weight) == 56);
static_assert(offsetof(vk_fused_add_rms_norm_args, unit_offset) == 60);
static_assert(offsetof(vk_fused_add_rms_norm_args, grid_x) == 64);
static_assert(offsetof(vk_fused_add_rms_norm_args, num_streams) == 68);
static_assert(offsetof(vk_fused_add_rms_norm_args, inject) == 72);
static_assert(offsetof(vk_fused_add_rms_norm_args, inj_stride) == 80);
static_assert(offsetof(vk_fused_add_rms_norm_args, pad) == 84);
static_assert(offsetof(vk_fused_add_rms_norm_args, residual_out) == 88);

VK_ABI_PC_STRUCT(vk_layer_norm_args, VK_FIELDS_layer_norm_args);
static_assert(sizeof(vk_layer_norm_args) == 64);
static_assert(offsetof(vk_layer_norm_args, x) == 0);
static_assert(offsetof(vk_layer_norm_args, w) == 8);
static_assert(offsetof(vk_layer_norm_args, b) == 16);
static_assert(offsetof(vk_layer_norm_args, y) == 24);
static_assert(offsetof(vk_layer_norm_args, rows) == 32);
static_assert(offsetof(vk_layer_norm_args, dim) == 36);
static_assert(offsetof(vk_layer_norm_args, x_stride) == 40);
static_assert(offsetof(vk_layer_norm_args, y_stride) == 44);
static_assert(offsetof(vk_layer_norm_args, eps) == 48);
static_assert(offsetof(vk_layer_norm_args, has_weight) == 52);
static_assert(offsetof(vk_layer_norm_args, has_bias) == 56);
static_assert(offsetof(vk_layer_norm_args, grid_x) == 60);

VK_ABI_PC_STRUCT(vk_rope_args, VK_FIELDS_rope_args);
static_assert(sizeof(vk_rope_args) == 80);
static_assert(offsetof(vk_rope_args, x) == 0);
static_assert(offsetof(vk_rope_args, cos_tbl) == 8);
static_assert(offsetof(vk_rope_args, sin_tbl) == 16);
static_assert(offsetof(vk_rope_args, y) == 24);
static_assert(offsetof(vk_rope_args, step_params) == 32);
static_assert(offsetof(vk_rope_args, n_tokens) == 40);
static_assert(offsetof(vk_rope_args, n_heads) == 44);
static_assert(offsetof(vk_rope_args, head_dim) == 48);
static_assert(offsetof(vk_rope_args, rotary_dim) == 52);
static_assert(offsetof(vk_rope_args, pos_offset) == 56);
static_assert(offsetof(vk_rope_args, tok_sx) == 60);
static_assert(offsetof(vk_rope_args, head_sx) == 64);
static_assert(offsetof(vk_rope_args, tok_sy) == 68);
static_assert(offsetof(vk_rope_args, head_sy) == 72);
static_assert(offsetof(vk_rope_args, mode) == 76);

VK_ABI_PC_STRUCT(vk_activation_args, VK_FIELDS_activation_args);
static_assert(sizeof(vk_activation_args) == 32);
static_assert(offsetof(vk_activation_args, x) == 0);
static_assert(offsetof(vk_activation_args, y) == 8);
static_assert(offsetof(vk_activation_args, count) == 16);
static_assert(offsetof(vk_activation_args, clamp_limit) == 20);
static_assert(offsetof(vk_activation_args, grid_x) == 24);
static_assert(offsetof(vk_activation_args, pad) == 28);

VK_ABI_PC_STRUCT(vk_gated_mlp_args, VK_FIELDS_gated_mlp_args);
static_assert(sizeof(vk_gated_mlp_args) == 48);
static_assert(offsetof(vk_gated_mlp_args, gate) == 0);
static_assert(offsetof(vk_gated_mlp_args, up) == 8);
static_assert(offsetof(vk_gated_mlp_args, y) == 16);
static_assert(offsetof(vk_gated_mlp_args, count) == 24);
static_assert(offsetof(vk_gated_mlp_args, clamp_limit) == 28);
static_assert(offsetof(vk_gated_mlp_args, grid_x) == 32);
static_assert(offsetof(vk_gated_mlp_args, col_dim) == 36);
static_assert(offsetof(vk_gated_mlp_args, gate_row_stride) == 40);
static_assert(offsetof(vk_gated_mlp_args, up_row_stride) == 44);

VK_ABI_PC_STRUCT(vk_vec_axpby_args, VK_FIELDS_vec_axpby_args);
static_assert(sizeof(vk_vec_axpby_args) == 48);
static_assert(offsetof(vk_vec_axpby_args, a) == 0);
static_assert(offsetof(vk_vec_axpby_args, b) == 8);
static_assert(offsetof(vk_vec_axpby_args, y) == 16);
static_assert(offsetof(vk_vec_axpby_args, count) == 24);
static_assert(offsetof(vk_vec_axpby_args, alpha) == 28);
static_assert(offsetof(vk_vec_axpby_args, beta) == 32);
static_assert(offsetof(vk_vec_axpby_args, has_b) == 36);
static_assert(offsetof(vk_vec_axpby_args, grid_x) == 40);

VK_ABI_PC_STRUCT(vk_vec_mul_args, VK_FIELDS_vec_mul_args);
static_assert(sizeof(vk_vec_mul_args) == 32);
static_assert(offsetof(vk_vec_mul_args, a) == 0);
static_assert(offsetof(vk_vec_mul_args, b) == 8);
static_assert(offsetof(vk_vec_mul_args, y) == 16);
static_assert(offsetof(vk_vec_mul_args, count) == 24);
static_assert(offsetof(vk_vec_mul_args, grid_x) == 28);

VK_ABI_PC_STRUCT(vk_mask_args, VK_FIELDS_mask_args);
static_assert(sizeof(vk_mask_args) == 88);
static_assert(offsetof(vk_mask_args, x) == 0);
static_assert(offsetof(vk_mask_args, y) == 8);
static_assert(offsetof(vk_mask_args, sparse_blocks) == 16);
static_assert(offsetof(vk_mask_args, active_t) == 24);
static_assert(offsetof(vk_mask_args, n_heads) == 28);
static_assert(offsetof(vk_mask_args, kv_end) == 32);
static_assert(offsetof(vk_mask_args, kv_pos) == 36);
static_assert(offsetof(vk_mask_args, sliding_window) == 40);
static_assert(offsetof(vk_mask_args, causal) == 44);
static_assert(offsetof(vk_mask_args, x_t_stride) == 48);
static_assert(offsetof(vk_mask_args, x_h_stride) == 52);
static_assert(offsetof(vk_mask_args, y_t_stride) == 56);
static_assert(offsetof(vk_mask_args, y_h_stride) == 60);
static_assert(offsetof(vk_mask_args, grid_x) == 64);
static_assert(offsetof(vk_mask_args, sb_stride) == 68);
static_assert(offsetof(vk_mask_args, k_blocks) == 72);
static_assert(offsetof(vk_mask_args, sparse_block_size) == 76);
static_assert(offsetof(vk_mask_args, sparse_keep_tail) == 80);
static_assert(offsetof(vk_mask_args, pad) == 84);

VK_ABI_PC_STRUCT(vk_softmax_args, VK_FIELDS_softmax_args);
static_assert(sizeof(vk_softmax_args) == 48);
static_assert(offsetof(vk_softmax_args, x) == 0);
static_assert(offsetof(vk_softmax_args, y) == 8);
static_assert(offsetof(vk_softmax_args, rows) == 16);
static_assert(offsetof(vk_softmax_args, cols) == 20);
static_assert(offsetof(vk_softmax_args, x_stride) == 24);
static_assert(offsetof(vk_softmax_args, y_stride) == 28);
static_assert(offsetof(vk_softmax_args, t_count) == 32);
static_assert(offsetof(vk_softmax_args, x_t_stride) == 36);
static_assert(offsetof(vk_softmax_args, y_t_stride) == 40);
static_assert(offsetof(vk_softmax_args, grid_x) == 44);

VK_ABI_PC_STRUCT(vk_fwht_args, VK_FIELDS_fwht_args);
static_assert(sizeof(vk_fwht_args) == 56);
static_assert(offsetof(vk_fwht_args, x) == 0);
static_assert(offsetof(vk_fwht_args, suh) == 8);
static_assert(offsetof(vk_fwht_args, y) == 16);
static_assert(offsetof(vk_fwht_args, rows) == 24);
static_assert(offsetof(vk_fwht_args, cols) == 28);
static_assert(offsetof(vk_fwht_args, block_size) == 32);
static_assert(offsetof(vk_fwht_args, x_stride) == 36);
static_assert(offsetof(vk_fwht_args, y_stride) == 40);
static_assert(offsetof(vk_fwht_args, suh_mode) == 44);
static_assert(offsetof(vk_fwht_args, inv_sqrt_b) == 48);
static_assert(offsetof(vk_fwht_args, pad) == 52);

VK_ABI_PC_STRUCT(vk_ortho_dct_fwht_args, VK_FIELDS_ortho_dct_fwht_args);
static_assert(sizeof(vk_ortho_dct_fwht_args) == 80);
static_assert(offsetof(vk_ortho_dct_fwht_args, x) == 0);
static_assert(offsetof(vk_ortho_dct_fwht_args, suh) == 8);
static_assert(offsetof(vk_ortho_dct_fwht_args, y) == 16);
static_assert(offsetof(vk_ortho_dct_fwht_args, rows) == 24);
static_assert(offsetof(vk_ortho_dct_fwht_args, x_cols) == 28);
static_assert(offsetof(vk_ortho_dct_fwht_args, y_cols) == 32);
static_assert(offsetof(vk_ortho_dct_fwht_args, p2) == 36);
static_assert(offsetof(vk_ortho_dct_fwht_args, q) == 40);
static_assert(offsetof(vk_ortho_dct_fwht_args, b_stride) == 44);
static_assert(offsetof(vk_ortho_dct_fwht_args, x_stride) == 48);
static_assert(offsetof(vk_ortho_dct_fwht_args, y_stride) == 52);
static_assert(offsetof(vk_ortho_dct_fwht_args, suh_mode) == 56);
static_assert(offsetof(vk_ortho_dct_fwht_args, flags) == 60);
static_assert(offsetof(vk_ortho_dct_fwht_args, block_size) == 64);
static_assert(offsetof(vk_ortho_dct_fwht_args, inv_sqrt) == 68);
static_assert(offsetof(vk_ortho_dct_fwht_args, pad) == 72);

VK_ABI_PC_STRUCT(vk_quantize_row_args, VK_FIELDS_quantize_row_args);
static_assert(sizeof(vk_quantize_row_args) == 48);
static_assert(offsetof(vk_quantize_row_args, x) == 0);
static_assert(offsetof(vk_quantize_row_args, x_i8) == 8);
static_assert(offsetof(vk_quantize_row_args, scale_out) == 16);
static_assert(offsetof(vk_quantize_row_args, rows) == 24);
static_assert(offsetof(vk_quantize_row_args, k) == 28);
static_assert(offsetof(vk_quantize_row_args, x_stride) == 32);
static_assert(offsetof(vk_quantize_row_args, xi8_stride) == 36);
static_assert(offsetof(vk_quantize_row_args, grid_x) == 40);

VK_ABI_PC_STRUCT(vk_argmax_args, VK_FIELDS_argmax_args);
static_assert(sizeof(vk_argmax_args) == 32);
static_assert(offsetof(vk_argmax_args, x) == 0);
static_assert(offsetof(vk_argmax_args, out_buf) == 8);
static_assert(offsetof(vk_argmax_args, count) == 16);
static_assert(offsetof(vk_argmax_args, stage) == 20);
static_assert(offsetof(vk_argmax_args, grid_x) == 24);
static_assert(offsetof(vk_argmax_args, pad) == 28);

VK_ABI_PC_STRUCT(vk_rms_quant_args, VK_FIELDS_rms_quant_args);
static_assert(sizeof(vk_rms_quant_args) == 80);
static_assert(offsetof(vk_rms_quant_args, x) == 0);
static_assert(offsetof(vk_rms_quant_args, weight) == 8);
static_assert(offsetof(vk_rms_quant_args, normalized) == 16);
static_assert(offsetof(vk_rms_quant_args, quantized) == 24);
static_assert(offsetof(vk_rms_quant_args, scale) == 32);
static_assert(offsetof(vk_rms_quant_args, rows) == 40);
static_assert(offsetof(vk_rms_quant_args, dim) == 44);
static_assert(offsetof(vk_rms_quant_args, x_stride) == 48);
static_assert(offsetof(vk_rms_quant_args, y_stride) == 52);
static_assert(offsetof(vk_rms_quant_args, xi8_stride) == 56);
static_assert(offsetof(vk_rms_quant_args, eps) == 60);
static_assert(offsetof(vk_rms_quant_args, unit_offset) == 64);
static_assert(offsetof(vk_rms_quant_args, grid_x) == 68);
static_assert(offsetof(vk_rms_quant_args, pad) == 72);

VK_ABI_PC_STRUCT(vk_add_rms_quant_args, VK_FIELDS_add_rms_quant_args);
static_assert(sizeof(vk_add_rms_quant_args) == 80);
static_assert(offsetof(vk_add_rms_quant_args, residual) == 0);
static_assert(offsetof(vk_add_rms_quant_args, delta) == 8);
static_assert(offsetof(vk_add_rms_quant_args, weight) == 16);
static_assert(offsetof(vk_add_rms_quant_args, normalized) == 24);
static_assert(offsetof(vk_add_rms_quant_args, quantized) == 32);
static_assert(offsetof(vk_add_rms_quant_args, scale) == 40);
static_assert(offsetof(vk_add_rms_quant_args, rows) == 48);
static_assert(offsetof(vk_add_rms_quant_args, dim) == 52);
static_assert(offsetof(vk_add_rms_quant_args, y_stride) == 56);
static_assert(offsetof(vk_add_rms_quant_args, xi8_stride) == 60);
static_assert(offsetof(vk_add_rms_quant_args, eps) == 64);
static_assert(offsetof(vk_add_rms_quant_args, unit_offset) == 68);
static_assert(offsetof(vk_add_rms_quant_args, grid_x) == 72);
static_assert(offsetof(vk_add_rms_quant_args, pad) == 76);

VK_ABI_PC_STRUCT(vk_gated_silu_quant_args, VK_FIELDS_gated_silu_quant_args);
static_assert(sizeof(vk_gated_silu_quant_args) == 72);
static_assert(offsetof(vk_gated_silu_quant_args, gate) == 0);
static_assert(offsetof(vk_gated_silu_quant_args, up) == 8);
static_assert(offsetof(vk_gated_silu_quant_args, y) == 16);
static_assert(offsetof(vk_gated_silu_quant_args, x_i8) == 24);
static_assert(offsetof(vk_gated_silu_quant_args, scale_out) == 32);
static_assert(offsetof(vk_gated_silu_quant_args, rows) == 40);
static_assert(offsetof(vk_gated_silu_quant_args, k) == 44);
static_assert(offsetof(vk_gated_silu_quant_args, xi8_stride) == 48);
static_assert(offsetof(vk_gated_silu_quant_args, clamp_limit) == 52);
static_assert(offsetof(vk_gated_silu_quant_args, act_kind) == 56);
static_assert(offsetof(vk_gated_silu_quant_args, grid_x) == 60);
static_assert(offsetof(vk_gated_silu_quant_args, pad) == 64);

VK_ABI_PC_STRUCT(vk_prefill_rope_kv_args, VK_FIELDS_prefill_rope_kv_args);
static_assert(sizeof(vk_prefill_rope_kv_args) == 120);
static_assert(offsetof(vk_prefill_rope_kv_args, q) == 0);
static_assert(offsetof(vk_prefill_rope_kv_args, k) == 8);
static_assert(offsetof(vk_prefill_rope_kv_args, v) == 16);
static_assert(offsetof(vk_prefill_rope_kv_args, cos_tbl) == 24);
static_assert(offsetof(vk_prefill_rope_kv_args, sin_tbl) == 32);
static_assert(offsetof(vk_prefill_rope_kv_args, k_cache) == 40);
static_assert(offsetof(vk_prefill_rope_kv_args, v_cache) == 48);
static_assert(offsetof(vk_prefill_rope_kv_args, rows) == 56);
static_assert(offsetof(vk_prefill_rope_kv_args, n_q_heads) == 60);
static_assert(offsetof(vk_prefill_rope_kv_args, n_kv_heads) == 64);
static_assert(offsetof(vk_prefill_rope_kv_args, head_dim) == 68);
static_assert(offsetof(vk_prefill_rope_kv_args, pos_offset) == 72);
static_assert(offsetof(vk_prefill_rope_kv_args, kv_pos) == 76);
static_assert(offsetof(vk_prefill_rope_kv_args, max_ctx) == 80);
static_assert(offsetof(vk_prefill_rope_kv_args, q_stride) == 84);
static_assert(offsetof(vk_prefill_rope_kv_args, k_stride) == 88);
static_assert(offsetof(vk_prefill_rope_kv_args, v_stride) == 92);
static_assert(offsetof(vk_prefill_rope_kv_args, k_head_stride) == 96);
static_assert(offsetof(vk_prefill_rope_kv_args, k_row_stride) == 100);
static_assert(offsetof(vk_prefill_rope_kv_args, v_head_stride) == 104);
static_assert(offsetof(vk_prefill_rope_kv_args, v_row_stride) == 108);
static_assert(offsetof(vk_prefill_rope_kv_args, flags) == 112);
static_assert(offsetof(vk_prefill_rope_kv_args, grid_x) == 116);

VK_ABI_PC_STRUCT(vk_linear_args, VK_FIELDS_linear_args);
static_assert(sizeof(vk_linear_args) == 96);
static_assert(offsetof(vk_linear_args, x) == 0);
static_assert(offsetof(vk_linear_args, w) == 8);
static_assert(offsetof(vk_linear_args, bias) == 16);
static_assert(offsetof(vk_linear_args, x_scale) == 24);
static_assert(offsetof(vk_linear_args, w_scale) == 32);
static_assert(offsetof(vk_linear_args, y) == 40);
static_assert(offsetof(vk_linear_args, rows) == 48);
static_assert(offsetof(vk_linear_args, m) == 52);
static_assert(offsetof(vk_linear_args, k) == 56);
static_assert(offsetof(vk_linear_args, x_stride) == 60);
static_assert(offsetof(vk_linear_args, w_stride) == 64);
static_assert(offsetof(vk_linear_args, y_stride) == 68);
static_assert(offsetof(vk_linear_args, flags) == 72);
static_assert(offsetof(vk_linear_args, split_k) == 76);
static_assert(offsetof(vk_linear_args, residual) == 80);
static_assert(offsetof(vk_linear_args, grid_x) == 88);
static_assert(offsetof(vk_linear_args, pad) == 92);

VK_ABI_PC_STRUCT(vk_slab_dispatch_args, VK_FIELDS_slab_dispatch_args);
static_assert(sizeof(vk_slab_dispatch_args) == 16);
static_assert(offsetof(vk_slab_dispatch_args, slab) == 0);
static_assert(offsetof(vk_slab_dispatch_args, grid_x) == 8);
static_assert(offsetof(vk_slab_dispatch_args, pad) == 12);

VK_ABI_BDA_STRUCT(vk_qkv_slab_args, VK_FIELDS_qkv_slab_args);
static_assert(sizeof(vk_qkv_slab_args) == 176);
static_assert(offsetof(vk_qkv_slab_args, x) == 0);
static_assert(offsetof(vk_qkv_slab_args, qw) == 8);
static_assert(offsetof(vk_qkv_slab_args, kw) == 16);
static_assert(offsetof(vk_qkv_slab_args, vw) == 24);
static_assert(offsetof(vk_qkv_slab_args, q_bias) == 32);
static_assert(offsetof(vk_qkv_slab_args, k_bias) == 40);
static_assert(offsetof(vk_qkv_slab_args, v_bias) == 48);
static_assert(offsetof(vk_qkv_slab_args, q) == 56);
static_assert(offsetof(vk_qkv_slab_args, k) == 64);
static_assert(offsetof(vk_qkv_slab_args, v) == 72);
static_assert(offsetof(vk_qkv_slab_args, c) == 80);
static_assert(offsetof(vk_qkv_slab_args, s) == 88);
static_assert(offsetof(vk_qkv_slab_args, k_cache) == 96);
static_assert(offsetof(vk_qkv_slab_args, v_cache) == 104);
static_assert(offsetof(vk_qkv_slab_args, step) == 112);
static_assert(offsetof(vk_qkv_slab_args, norm_weight) == 120);
static_assert(offsetof(vk_qkv_slab_args, norm_y) == 128);
static_assert(offsetof(vk_qkv_slab_args, k4) == 136);
static_assert(offsetof(vk_qkv_slab_args, q_heads) == 140);
static_assert(offsetof(vk_qkv_slab_args, kv_heads) == 144);
static_assert(offsetof(vk_qkv_slab_args, head_dim) == 148);
static_assert(offsetof(vk_qkv_slab_args, max_ctx) == 152);
static_assert(offsetof(vk_qkv_slab_args, pos) == 156);
static_assert(offsetof(vk_qkv_slab_args, kv_pos) == 160);
static_assert(offsetof(vk_qkv_slab_args, w_fmt) == 164);
static_assert(offsetof(vk_qkv_slab_args, flags) == 168);
static_assert(offsetof(vk_qkv_slab_args, eps) == 172);

VK_ABI_BDA_STRUCT(vk_gated_gemv_slab_args, VK_FIELDS_gated_gemv_slab_args);
static_assert(sizeof(vk_gated_gemv_slab_args) == 104);
static_assert(offsetof(vk_gated_gemv_slab_args, x) == 0);
static_assert(offsetof(vk_gated_gemv_slab_args, gate_w) == 8);
static_assert(offsetof(vk_gated_gemv_slab_args, up_w) == 16);
static_assert(offsetof(vk_gated_gemv_slab_args, gate_bias) == 24);
static_assert(offsetof(vk_gated_gemv_slab_args, up_bias) == 32);
static_assert(offsetof(vk_gated_gemv_slab_args, up) == 40);
static_assert(offsetof(vk_gated_gemv_slab_args, y) == 48);
static_assert(offsetof(vk_gated_gemv_slab_args, norm_weight) == 56);
static_assert(offsetof(vk_gated_gemv_slab_args, norm_y) == 64);
static_assert(offsetof(vk_gated_gemv_slab_args, m) == 72);
static_assert(offsetof(vk_gated_gemv_slab_args, k4) == 76);
static_assert(offsetof(vk_gated_gemv_slab_args, w_stride_bytes) == 80);
static_assert(offsetof(vk_gated_gemv_slab_args, w_fmt) == 84);
static_assert(offsetof(vk_gated_gemv_slab_args, flags) == 88);
static_assert(offsetof(vk_gated_gemv_slab_args, clamp_limit) == 92);
static_assert(offsetof(vk_gated_gemv_slab_args, eps) == 96);
static_assert(offsetof(vk_gated_gemv_slab_args, pad) == 100);

VK_ABI_PC_STRUCT(vk_ln_gemv_args, VK_FIELDS_ln_gemv_args);
static_assert(sizeof(vk_ln_gemv_args) == 88);
static_assert(offsetof(vk_ln_gemv_args, x) == 0);
static_assert(offsetof(vk_ln_gemv_args, ln_w) == 8);
static_assert(offsetof(vk_ln_gemv_args, ln_b) == 16);
static_assert(offsetof(vk_ln_gemv_args, ln_y) == 24);
static_assert(offsetof(vk_ln_gemv_args, w) == 32);
static_assert(offsetof(vk_ln_gemv_args, bias) == 40);
static_assert(offsetof(vk_ln_gemv_args, y) == 48);
static_assert(offsetof(vk_ln_gemv_args, m) == 56);
static_assert(offsetof(vk_ln_gemv_args, k4) == 60);
static_assert(offsetof(vk_ln_gemv_args, w_stride_bytes) == 64);
static_assert(offsetof(vk_ln_gemv_args, w_fmt) == 68);
static_assert(offsetof(vk_ln_gemv_args, flags) == 72);
static_assert(offsetof(vk_ln_gemv_args, eps) == 76);
static_assert(offsetof(vk_ln_gemv_args, grid_x) == 80);
static_assert(offsetof(vk_ln_gemv_args, pad) == 84);

VK_ABI_PC_STRUCT(vk_split_k_reduce_args, VK_FIELDS_split_k_reduce_args);
static_assert(sizeof(vk_split_k_reduce_args) == 72);
static_assert(offsetof(vk_split_k_reduce_args, partials) == 0);
static_assert(offsetof(vk_split_k_reduce_args, bias) == 8);
static_assert(offsetof(vk_split_k_reduce_args, x_scale) == 16);
static_assert(offsetof(vk_split_k_reduce_args, w_scale) == 24);
static_assert(offsetof(vk_split_k_reduce_args, y) == 32);
static_assert(offsetof(vk_split_k_reduce_args, rows) == 40);
static_assert(offsetof(vk_split_k_reduce_args, m) == 44);
static_assert(offsetof(vk_split_k_reduce_args, part_stride_u4) == 48);
static_assert(offsetof(vk_split_k_reduce_args, y_stride) == 52);
static_assert(offsetof(vk_split_k_reduce_args, split_k) == 56);
static_assert(offsetof(vk_split_k_reduce_args, flags) == 60);
static_assert(offsetof(vk_split_k_reduce_args, grid_x) == 64);
static_assert(offsetof(vk_split_k_reduce_args, pad) == 68);

VK_ABI_BDA_STRUCT(vk_w8_prefill_multi_slab, VK_FIELDS_w8_prefill_multi_slab);
static_assert(sizeof(vk_w8_prefill_multi_slab) == 184);
static_assert(offsetof(vk_w8_prefill_multi_slab, x) == 0);
static_assert(offsetof(vk_w8_prefill_multi_slab, x_scale) == 8);
static_assert(offsetof(vk_w8_prefill_multi_slab, w0) == 16);
static_assert(offsetof(vk_w8_prefill_multi_slab, w1) == 24);
static_assert(offsetof(vk_w8_prefill_multi_slab, w2) == 32);
static_assert(offsetof(vk_w8_prefill_multi_slab, ws0) == 40);
static_assert(offsetof(vk_w8_prefill_multi_slab, ws1) == 48);
static_assert(offsetof(vk_w8_prefill_multi_slab, ws2) == 56);
static_assert(offsetof(vk_w8_prefill_multi_slab, b0) == 64);
static_assert(offsetof(vk_w8_prefill_multi_slab, b1) == 72);
static_assert(offsetof(vk_w8_prefill_multi_slab, b2) == 80);
static_assert(offsetof(vk_w8_prefill_multi_slab, y0) == 88);
static_assert(offsetof(vk_w8_prefill_multi_slab, y1) == 96);
static_assert(offsetof(vk_w8_prefill_multi_slab, y2) == 104);
static_assert(offsetof(vk_w8_prefill_multi_slab, m0) == 112);
static_assert(offsetof(vk_w8_prefill_multi_slab, m1) == 116);
static_assert(offsetof(vk_w8_prefill_multi_slab, m2) == 120);
static_assert(offsetof(vk_w8_prefill_multi_slab, ys0) == 124);
static_assert(offsetof(vk_w8_prefill_multi_slab, ys1) == 128);
static_assert(offsetof(vk_w8_prefill_multi_slab, ys2) == 132);
static_assert(offsetof(vk_w8_prefill_multi_slab, fl0) == 136);
static_assert(offsetof(vk_w8_prefill_multi_slab, fl1) == 140);
static_assert(offsetof(vk_w8_prefill_multi_slab, fl2) == 144);
static_assert(offsetof(vk_w8_prefill_multi_slab, rows) == 148);
static_assert(offsetof(vk_w8_prefill_multi_slab, k) == 152);
static_assert(offsetof(vk_w8_prefill_multi_slab, x_stride) == 156);
static_assert(offsetof(vk_w8_prefill_multi_slab, w_stride) == 160);
static_assert(offsetof(vk_w8_prefill_multi_slab, n_proj) == 164);
static_assert(offsetof(vk_w8_prefill_multi_slab, tile_off1) == 168);
static_assert(offsetof(vk_w8_prefill_multi_slab, tile_off2) == 172);
static_assert(offsetof(vk_w8_prefill_multi_slab, total_grid_x) == 176);
static_assert(offsetof(vk_w8_prefill_multi_slab, pad) == 180);

VK_ABI_PC_STRUCT(vk_embedding_args, VK_FIELDS_embedding_args);
static_assert(sizeof(vk_embedding_args) == 64);
static_assert(offsetof(vk_embedding_args, table) == 0);
static_assert(offsetof(vk_embedding_args, ids) == 8);
static_assert(offsetof(vk_embedding_args, y) == 16);
static_assert(offsetof(vk_embedding_args, step_params) == 24);
static_assert(offsetof(vk_embedding_args, rows) == 32);
static_assert(offsetof(vk_embedding_args, dim) == 36);
static_assert(offsetof(vk_embedding_args, vocab) == 40);
static_assert(offsetof(vk_embedding_args, table_stride) == 44);
static_assert(offsetof(vk_embedding_args, out_stride) == 48);
static_assert(offsetof(vk_embedding_args, pos_offset) == 52);
static_assert(offsetof(vk_embedding_args, has_ids) == 56);
static_assert(offsetof(vk_embedding_args, grid_x) == 60);

VK_ABI_PC_STRUCT(vk_copy_last_row_args, VK_FIELDS_copy_last_row_args);
static_assert(sizeof(vk_copy_last_row_args) == 32);
static_assert(offsetof(vk_copy_last_row_args, x) == 0);
static_assert(offsetof(vk_copy_last_row_args, y) == 8);
static_assert(offsetof(vk_copy_last_row_args, src_row) == 16);
static_assert(offsetof(vk_copy_last_row_args, dim) == 20);
static_assert(offsetof(vk_copy_last_row_args, x_stride) == 24);
static_assert(offsetof(vk_copy_last_row_args, grid_x) == 28);

VK_ABI_PC_STRUCT(vk_kv_append_args, VK_FIELDS_kv_append_args);
static_assert(sizeof(vk_kv_append_args) == 96);
static_assert(offsetof(vk_kv_append_args, k_in) == 0);
static_assert(offsetof(vk_kv_append_args, v_in) == 8);
static_assert(offsetof(vk_kv_append_args, k_cache) == 16);
static_assert(offsetof(vk_kv_append_args, v_cache) == 24);
static_assert(offsetof(vk_kv_append_args, step_params) == 32);
static_assert(offsetof(vk_kv_append_args, rows) == 40);
static_assert(offsetof(vk_kv_append_args, n_kv_heads) == 44);
static_assert(offsetof(vk_kv_append_args, d_k) == 48);
static_assert(offsetof(vk_kv_append_args, d_v) == 52);
static_assert(offsetof(vk_kv_append_args, max_ctx) == 56);
static_assert(offsetof(vk_kv_append_args, kv_pos) == 60);
static_assert(offsetof(vk_kv_append_args, k_stride) == 64);
static_assert(offsetof(vk_kv_append_args, v_stride) == 68);
static_assert(offsetof(vk_kv_append_args, k_head_stride) == 72);
static_assert(offsetof(vk_kv_append_args, k_row_stride) == 76);
static_assert(offsetof(vk_kv_append_args, v_head_stride) == 80);
static_assert(offsetof(vk_kv_append_args, v_row_stride) == 84);
static_assert(offsetof(vk_kv_append_args, same_kv_cache) == 88);
static_assert(offsetof(vk_kv_append_args, grid_x) == 92);

VK_ABI_PC_STRUCT(vk_attention_args, VK_FIELDS_attention_args);
static_assert(sizeof(vk_attention_args) == 128);
static_assert(offsetof(vk_attention_args, q) == 0);
static_assert(offsetof(vk_attention_args, k_cache) == 8);
static_assert(offsetof(vk_attention_args, v_cache) == 16);
static_assert(offsetof(vk_attention_args, y) == 24);
static_assert(offsetof(vk_attention_args, step_params) == 32);
static_assert(offsetof(vk_attention_args, rows) == 40);
static_assert(offsetof(vk_attention_args, n_heads) == 44);
static_assert(offsetof(vk_attention_args, n_kv_heads) == 48);
static_assert(offsetof(vk_attention_args, d_k) == 52);
static_assert(offsetof(vk_attention_args, d_v) == 56);
static_assert(offsetof(vk_attention_args, max_ctx) == 60);
static_assert(offsetof(vk_attention_args, kv_pos) == 64);
static_assert(offsetof(vk_attention_args, q_stride) == 68);
static_assert(offsetof(vk_attention_args, o_stride) == 72);
static_assert(offsetof(vk_attention_args, k_head_stride) == 76);
static_assert(offsetof(vk_attention_args, k_row_stride) == 80);
static_assert(offsetof(vk_attention_args, v_head_stride) == 84);
static_assert(offsetof(vk_attention_args, v_row_stride) == 88);
static_assert(offsetof(vk_attention_args, sliding_window) == 92);
static_assert(offsetof(vk_attention_args, causal) == 96);
static_assert(offsetof(vk_attention_args, scale) == 100);
static_assert(offsetof(vk_attention_args, value_slices) == 104);
static_assert(offsetof(vk_attention_args, k_new) == 112);
static_assert(offsetof(vk_attention_args, v_new) == 120);

VK_ABI_PC_STRUCT(vk_split_kv_args, VK_FIELDS_split_kv_args);
static_assert(sizeof(vk_split_kv_args) == 112);
static_assert(offsetof(vk_split_kv_args, q) == 0);
static_assert(offsetof(vk_split_kv_args, k_cache) == 8);
static_assert(offsetof(vk_split_kv_args, v_cache) == 16);
static_assert(offsetof(vk_split_kv_args, partials) == 24);
static_assert(offsetof(vk_split_kv_args, step_params) == 32);
static_assert(offsetof(vk_split_kv_args, indirect_entry) == 40);
static_assert(offsetof(vk_split_kv_args, n_heads) == 48);
static_assert(offsetof(vk_split_kv_args, n_kv_heads) == 52);
static_assert(offsetof(vk_split_kv_args, d_k) == 56);
static_assert(offsetof(vk_split_kv_args, d_v) == 60);
static_assert(offsetof(vk_split_kv_args, max_ctx) == 64);
static_assert(offsetof(vk_split_kv_args, kv_pos) == 68);
static_assert(offsetof(vk_split_kv_args, part_stride) == 72);
static_assert(offsetof(vk_split_kv_args, k_head_stride) == 76);
static_assert(offsetof(vk_split_kv_args, k_row_stride) == 80);
static_assert(offsetof(vk_split_kv_args, v_head_stride) == 84);
static_assert(offsetof(vk_split_kv_args, v_row_stride) == 88);
static_assert(offsetof(vk_split_kv_args, sliding_window) == 92);
static_assert(offsetof(vk_split_kv_args, causal) == 96);
static_assert(offsetof(vk_split_kv_args, n_splits) == 100);
static_assert(offsetof(vk_split_kv_args, group_heads) == 104);
static_assert(offsetof(vk_split_kv_args, scale) == 108);

VK_ABI_PC_STRUCT(vk_split_kv_reduce_args, VK_FIELDS_split_kv_reduce_args);
static_assert(sizeof(vk_split_kv_reduce_args) == 64);
static_assert(offsetof(vk_split_kv_reduce_args, partials) == 0);
static_assert(offsetof(vk_split_kv_reduce_args, out) == 8);
static_assert(offsetof(vk_split_kv_reduce_args, indirect_entry) == 16);
static_assert(offsetof(vk_split_kv_reduce_args, gate) == 24);
static_assert(offsetof(vk_split_kv_reduce_args, n_heads) == 32);
static_assert(offsetof(vk_split_kv_reduce_args, d_v) == 36);
static_assert(offsetof(vk_split_kv_reduce_args, part_stride) == 40);
static_assert(offsetof(vk_split_kv_reduce_args, n_splits) == 44);
static_assert(offsetof(vk_split_kv_reduce_args, value_slices) == 48);
static_assert(offsetof(vk_split_kv_reduce_args, gate_head_stride) == 52);
static_assert(offsetof(vk_split_kv_reduce_args, gate_flags) == 56);
static_assert(offsetof(vk_split_kv_reduce_args, pad) == 60);

VK_ABI_PC_STRUCT(vk_paged_sdpa_args, VK_FIELDS_paged_sdpa_args);
static_assert(sizeof(vk_paged_sdpa_args) == 112);
static_assert(offsetof(vk_paged_sdpa_args, q) == 0);
static_assert(offsetof(vk_paged_sdpa_args, k_cache) == 8);
static_assert(offsetof(vk_paged_sdpa_args, v_cache) == 16);
static_assert(offsetof(vk_paged_sdpa_args, out_buf) == 24);
static_assert(offsetof(vk_paged_sdpa_args, tok_descs) == 32);
static_assert(offsetof(vk_paged_sdpa_args, block_table) == 40);
static_assert(offsetof(vk_paged_sdpa_args, active_t) == 48);
static_assert(offsetof(vk_paged_sdpa_args, n_heads) == 52);
static_assert(offsetof(vk_paged_sdpa_args, n_kv_heads) == 56);
static_assert(offsetof(vk_paged_sdpa_args, d_k) == 60);
static_assert(offsetof(vk_paged_sdpa_args, d_v) == 64);
static_assert(offsetof(vk_paged_sdpa_args, q_stride) == 68);
static_assert(offsetof(vk_paged_sdpa_args, out_stride) == 72);
static_assert(offsetof(vk_paged_sdpa_args, k_head_stride) == 76);
static_assert(offsetof(vk_paged_sdpa_args, k_row_stride) == 80);
static_assert(offsetof(vk_paged_sdpa_args, v_head_stride) == 84);
static_assert(offsetof(vk_paged_sdpa_args, v_row_stride) == 88);
static_assert(offsetof(vk_paged_sdpa_args, sliding_window) == 92);
static_assert(offsetof(vk_paged_sdpa_args, causal) == 96);
static_assert(offsetof(vk_paged_sdpa_args, block_shift) == 100);
static_assert(offsetof(vk_paged_sdpa_args, block_mask) == 104);
static_assert(offsetof(vk_paged_sdpa_args, scale) == 108);

VK_ABI_BDA_STRUCT(vk_paged_tok_desc, VK_FIELDS_paged_tok_desc);
static_assert(sizeof(vk_paged_tok_desc) == 16);
static_assert(offsetof(vk_paged_tok_desc, bt_off) == 0);
static_assert(offsetof(vk_paged_tok_desc, kv_len_before) == 4);
static_assert(offsetof(vk_paged_tok_desc, local_t) == 8);
static_assert(offsetof(vk_paged_tok_desc, seq_len) == 12);

VK_ABI_PC_STRUCT(vk_sdpa_indirect_setup_args, VK_FIELDS_sdpa_indirect_setup_args);
static_assert(sizeof(vk_sdpa_indirect_setup_args) == 32);
static_assert(offsetof(vk_sdpa_indirect_setup_args, step_params) == 0);
static_assert(offsetof(vk_sdpa_indirect_setup_args, descs) == 8);
static_assert(offsetof(vk_sdpa_indirect_setup_args, entries) == 16);
static_assert(offsetof(vk_sdpa_indirect_setup_args, num_layers) == 24);
static_assert(offsetof(vk_sdpa_indirect_setup_args, pad) == 28);

VK_ABI_BDA_STRUCT(vk_sdpa_layer_desc, VK_FIELDS_sdpa_layer_desc);
static_assert(sizeof(vk_sdpa_layer_desc) == 64);
static_assert(offsetof(vk_sdpa_layer_desc, n_heads) == 0);
static_assert(offsetof(vk_sdpa_layer_desc, n_kv_heads) == 4);
static_assert(offsetof(vk_sdpa_layer_desc, d_k) == 8);
static_assert(offsetof(vk_sdpa_layer_desc, d_v) == 12);
static_assert(offsetof(vk_sdpa_layer_desc, max_ctx) == 16);
static_assert(offsetof(vk_sdpa_layer_desc, sliding_window) == 20);
static_assert(offsetof(vk_sdpa_layer_desc, min_len) == 24);
static_assert(offsetof(vk_sdpa_layer_desc, split_limit) == 28);
static_assert(offsetof(vk_sdpa_layer_desc, group_heads) == 32);
static_assert(offsetof(vk_sdpa_layer_desc, target_wgs) == 36);
static_assert(offsetof(vk_sdpa_layer_desc, keys_per_split) == 40);
static_assert(offsetof(vk_sdpa_layer_desc, max_splits_cap) == 44);
static_assert(offsetof(vk_sdpa_layer_desc, can_slice_decode) == 48);
static_assert(offsetof(vk_sdpa_layer_desc, allow_reduce_slice) == 52);
static_assert(offsetof(vk_sdpa_layer_desc, causal) == 56);
static_assert(offsetof(vk_sdpa_layer_desc, pad) == 60);

VK_ABI_PC_STRUCT(vk_batched_linear_args, VK_FIELDS_batched_linear_args);
static_assert(sizeof(vk_batched_linear_args) == 72);
static_assert(offsetof(vk_batched_linear_args, x) == 0);
static_assert(offsetof(vk_batched_linear_args, w) == 8);
static_assert(offsetof(vk_batched_linear_args, bias) == 16);
static_assert(offsetof(vk_batched_linear_args, y) == 24);
static_assert(offsetof(vk_batched_linear_args, rows) == 32);
static_assert(offsetof(vk_batched_linear_args, n_heads) == 36);
static_assert(offsetof(vk_batched_linear_args, n_groups) == 40);
static_assert(offsetof(vk_batched_linear_args, in_dim) == 44);
static_assert(offsetof(vk_batched_linear_args, out_dim) == 48);
static_assert(offsetof(vk_batched_linear_args, x_stride) == 52);
static_assert(offsetof(vk_batched_linear_args, w_stride) == 56);
static_assert(offsetof(vk_batched_linear_args, y_stride) == 60);
static_assert(offsetof(vk_batched_linear_args, flags) == 64);
static_assert(offsetof(vk_batched_linear_args, scale) == 68);

VK_ABI_PC_STRUCT(vk_bmm_seq_args, VK_FIELDS_bmm_seq_args);
static_assert(sizeof(vk_bmm_seq_args) == 96);
static_assert(offsetof(vk_bmm_seq_args, a) == 0);
static_assert(offsetof(vk_bmm_seq_args, b) == 8);
static_assert(offsetof(vk_bmm_seq_args, y) == 16);
static_assert(offsetof(vk_bmm_seq_args, step_params) == 24);
static_assert(offsetof(vk_bmm_seq_args, rows) == 32);
static_assert(offsetof(vk_bmm_seq_args, n_heads) == 36);
static_assert(offsetof(vk_bmm_seq_args, n_groups) == 40);
static_assert(offsetof(vk_bmm_seq_args, inner_dim) == 44);
static_assert(offsetof(vk_bmm_seq_args, out_dim) == 48);
static_assert(offsetof(vk_bmm_seq_args, a_t_stride) == 52);
static_assert(offsetof(vk_bmm_seq_args, a_h_stride) == 56);
static_assert(offsetof(vk_bmm_seq_args, b_h_stride) == 60);
static_assert(offsetof(vk_bmm_seq_args, b_r_stride) == 64);
static_assert(offsetof(vk_bmm_seq_args, y_t_stride) == 68);
static_assert(offsetof(vk_bmm_seq_args, y_h_stride) == 72);
static_assert(offsetof(vk_bmm_seq_args, scale) == 76);
static_assert(offsetof(vk_bmm_seq_args, kv_pos) == 80);
static_assert(offsetof(vk_bmm_seq_args, kv_div) == 84);
static_assert(offsetof(vk_bmm_seq_args, out_scale) == 88);
static_assert(offsetof(vk_bmm_seq_args, fuse_flags) == 92);

VK_ABI_PC_STRUCT(vk_fast_embed_args, VK_FIELDS_fast_embed_args);
static_assert(sizeof(vk_fast_embed_args) == 64);
static_assert(offsetof(vk_fast_embed_args, token_ids) == 0);
static_assert(offsetof(vk_fast_embed_args, embed_w) == 8);
static_assert(offsetof(vk_fast_embed_args, next_norm_w) == 16);
static_assert(offsetof(vk_fast_embed_args, x_out) == 24);
static_assert(offsetof(vk_fast_embed_args, meta_out) == 32);
static_assert(offsetof(vk_fast_embed_args, dim4) == 40);
static_assert(offsetof(vk_fast_embed_args, vocab_size) == 44);
static_assert(offsetof(vk_fast_embed_args, embed_stride) == 48);
static_assert(offsetof(vk_fast_embed_args, embed_dtype) == 52);
static_assert(offsetof(vk_fast_embed_args, norm_flags) == 56);
static_assert(offsetof(vk_fast_embed_args, embed_scale) == 60);

VK_ABI_PC_STRUCT(vk_fast_premeta_rms_quant_args, VK_FIELDS_fast_premeta_rms_quant_args);
static_assert(sizeof(vk_fast_premeta_rms_quant_args) == 56);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, x) == 0);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, norm_w) == 8);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, meta_in) == 16);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, x_i8_out) == 24);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, x_scale_out) == 32);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, dim4) == 40);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, meta_count) == 44);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, flags) == 48);
static_assert(offsetof(vk_fast_premeta_rms_quant_args, eps) == 52);

VK_ABI_PC_STRUCT(vk_fast_qkv_direct_args, VK_FIELDS_fast_qkv_direct_args);
static_assert(sizeof(vk_fast_qkv_direct_args) == 88);
static_assert(offsetof(vk_fast_qkv_direct_args, x) == 0);
static_assert(offsetof(vk_fast_qkv_direct_args, norm_w) == 8);
static_assert(offsetof(vk_fast_qkv_direct_args, meta_in) == 16);
static_assert(offsetof(vk_fast_qkv_direct_args, qw) == 24);
static_assert(offsetof(vk_fast_qkv_direct_args, kw) == 32);
static_assert(offsetof(vk_fast_qkv_direct_args, vw) == 40);
static_assert(offsetof(vk_fast_qkv_direct_args, ep) == 48);
static_assert(offsetof(vk_fast_qkv_direct_args, q_pairs) == 56);
static_assert(offsetof(vk_fast_qkv_direct_args, kv_pairs) == 60);
static_assert(offsetof(vk_fast_qkv_direct_args, k16) == 64);
static_assert(offsetof(vk_fast_qkv_direct_args, half_dim) == 68);
static_assert(offsetof(vk_fast_qkv_direct_args, meta_count) == 72);
static_assert(offsetof(vk_fast_qkv_direct_args, flags) == 76);
static_assert(offsetof(vk_fast_qkv_direct_args, eps) == 80);
static_assert(offsetof(vk_fast_qkv_direct_args, grid_x) == 84);

VK_ABI_BDA_STRUCT(vk_fast_qkv_ep_slab, VK_FIELDS_fast_qkv_ep_slab);
static_assert(sizeof(vk_fast_qkv_ep_slab) == 120);
static_assert(offsetof(vk_fast_qkv_ep_slab, q_scale) == 0);
static_assert(offsetof(vk_fast_qkv_ep_slab, k_scale) == 8);
static_assert(offsetof(vk_fast_qkv_ep_slab, v_scale) == 16);
static_assert(offsetof(vk_fast_qkv_ep_slab, q_bias) == 24);
static_assert(offsetof(vk_fast_qkv_ep_slab, k_bias) == 32);
static_assert(offsetof(vk_fast_qkv_ep_slab, v_bias) == 40);
static_assert(offsetof(vk_fast_qkv_ep_slab, q_out) == 48);
static_assert(offsetof(vk_fast_qkv_ep_slab, k_cache) == 56);
static_assert(offsetof(vk_fast_qkv_ep_slab, v_cache) == 64);
static_assert(offsetof(vk_fast_qkv_ep_slab, cos_tbl) == 72);
static_assert(offsetof(vk_fast_qkv_ep_slab, sin_tbl) == 80);
static_assert(offsetof(vk_fast_qkv_ep_slab, step) == 88);
static_assert(offsetof(vk_fast_qkv_ep_slab, k_head_stride) == 96);
static_assert(offsetof(vk_fast_qkv_ep_slab, k_row_stride) == 100);
static_assert(offsetof(vk_fast_qkv_ep_slab, v_head_stride) == 104);
static_assert(offsetof(vk_fast_qkv_ep_slab, v_row_stride) == 108);
static_assert(offsetof(vk_fast_qkv_ep_slab, max_ctx) == 112);
static_assert(offsetof(vk_fast_qkv_ep_slab, pad) == 116);

VK_ABI_PC_STRUCT(vk_fast_sdpa_args, VK_FIELDS_fast_sdpa_args);
static_assert(sizeof(vk_fast_sdpa_args) == 96);
static_assert(offsetof(vk_fast_sdpa_args, q) == 0);
static_assert(offsetof(vk_fast_sdpa_args, k_cache) == 8);
static_assert(offsetof(vk_fast_sdpa_args, v_cache) == 16);
static_assert(offsetof(vk_fast_sdpa_args, out_buf) == 24);
static_assert(offsetof(vk_fast_sdpa_args, meta_out) == 32);
static_assert(offsetof(vk_fast_sdpa_args, step) == 40);
static_assert(offsetof(vk_fast_sdpa_args, n_heads) == 48);
static_assert(offsetof(vk_fast_sdpa_args, gqa_group) == 52);
static_assert(offsetof(vk_fast_sdpa_args, head_dim) == 56);
static_assert(offsetof(vk_fast_sdpa_args, k_head_stride) == 60);
static_assert(offsetof(vk_fast_sdpa_args, k_row_stride) == 64);
static_assert(offsetof(vk_fast_sdpa_args, v_head_stride) == 68);
static_assert(offsetof(vk_fast_sdpa_args, v_row_stride) == 72);
static_assert(offsetof(vk_fast_sdpa_args, max_ctx) == 76);
static_assert(offsetof(vk_fast_sdpa_args, sliding_window) == 80);
static_assert(offsetof(vk_fast_sdpa_args, causal_flags) == 84);
static_assert(offsetof(vk_fast_sdpa_args, scale) == 88);
static_assert(offsetof(vk_fast_sdpa_args, pad) == 92);

VK_ABI_PC_STRUCT(vk_fast_sdpa_reduce_args, VK_FIELDS_fast_sdpa_reduce_args);
static_assert(sizeof(vk_fast_sdpa_reduce_args) == 48);
static_assert(offsetof(vk_fast_sdpa_reduce_args, partials) == 0);
static_assert(offsetof(vk_fast_sdpa_reduce_args, attn_out) == 8);
static_assert(offsetof(vk_fast_sdpa_reduce_args, meta_out) == 16);
static_assert(offsetof(vk_fast_sdpa_reduce_args, indirect_entry) == 24);
static_assert(offsetof(vk_fast_sdpa_reduce_args, n_heads) == 32);
static_assert(offsetof(vk_fast_sdpa_reduce_args, head_dim) == 36);
static_assert(offsetof(vk_fast_sdpa_reduce_args, part_stride) == 40);
static_assert(offsetof(vk_fast_sdpa_reduce_args, pad) == 44);

VK_ABI_PC_STRUCT(vk_fast_gemv_res_direct_args, VK_FIELDS_fast_gemv_res_direct_args);
static_assert(sizeof(vk_fast_gemv_res_direct_args) == 88);
static_assert(offsetof(vk_fast_gemv_res_direct_args, x) == 0);
static_assert(offsetof(vk_fast_gemv_res_direct_args, meta_in) == 8);
static_assert(offsetof(vk_fast_gemv_res_direct_args, w) == 16);
static_assert(offsetof(vk_fast_gemv_res_direct_args, w_scale) == 24);
static_assert(offsetof(vk_fast_gemv_res_direct_args, bias) == 32);
static_assert(offsetof(vk_fast_gemv_res_direct_args, residual) == 40);
static_assert(offsetof(vk_fast_gemv_res_direct_args, next_norm_w) == 48);
static_assert(offsetof(vk_fast_gemv_res_direct_args, meta_out) == 56);
static_assert(offsetof(vk_fast_gemv_res_direct_args, channels) == 64);
static_assert(offsetof(vk_fast_gemv_res_direct_args, k16) == 68);
static_assert(offsetof(vk_fast_gemv_res_direct_args, stride16) == 72);
static_assert(offsetof(vk_fast_gemv_res_direct_args, meta_count) == 76);
static_assert(offsetof(vk_fast_gemv_res_direct_args, next_norm_flags) == 80);
static_assert(offsetof(vk_fast_gemv_res_direct_args, grid_x) == 84);

VK_ABI_PC_STRUCT(vk_fast_gated_direct_args, VK_FIELDS_fast_gated_direct_args);
static_assert(sizeof(vk_fast_gated_direct_args) == 120);
static_assert(offsetof(vk_fast_gated_direct_args, x) == 0);
static_assert(offsetof(vk_fast_gated_direct_args, norm_w) == 8);
static_assert(offsetof(vk_fast_gated_direct_args, meta_in) == 16);
static_assert(offsetof(vk_fast_gated_direct_args, gate_w) == 24);
static_assert(offsetof(vk_fast_gated_direct_args, up_w) == 32);
static_assert(offsetof(vk_fast_gated_direct_args, gate_scale) == 40);
static_assert(offsetof(vk_fast_gated_direct_args, up_scale) == 48);
static_assert(offsetof(vk_fast_gated_direct_args, gate_bias) == 56);
static_assert(offsetof(vk_fast_gated_direct_args, up_bias) == 64);
static_assert(offsetof(vk_fast_gated_direct_args, y_out) == 72);
static_assert(offsetof(vk_fast_gated_direct_args, meta_out) == 80);
static_assert(offsetof(vk_fast_gated_direct_args, m) == 88);
static_assert(offsetof(vk_fast_gated_direct_args, k16) == 92);
static_assert(offsetof(vk_fast_gated_direct_args, meta_count) == 96);
static_assert(offsetof(vk_fast_gated_direct_args, flags) == 100);
static_assert(offsetof(vk_fast_gated_direct_args, eps) == 104);
static_assert(offsetof(vk_fast_gated_direct_args, clamp_limit) == 108);
static_assert(offsetof(vk_fast_gated_direct_args, grid_x) == 112);

#endif /* !GL_core_profile */

#define VK_FIELDS_sparse_sdpa_slab                                                                 \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k_cache)                                                                              \
    VK_F_U64(v_cache)                                                                              \
    VK_F_U64(sparse_blocks)                                                                        \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(partials)                                                                             \
    VK_F_U64(step_params)                                                                          \
    VK_F_U64(k_new)                                                                                \
    VK_F_U64(v_new)                                                                                \
    VK_F_U64(gate)                                                                                 \
    VK_F_U64(counters)                                                                             \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(n_kv_heads)                                                                           \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(q_stride)                                                                             \
    VK_F_U32(k_head_stride)                                                                        \
    VK_F_U32(k_row_stride)                                                                         \
    VK_F_U32(v_head_stride)                                                                        \
    VK_F_U32(v_row_stride)                                                                         \
    VK_F_U32(out_stride)                                                                           \
    VK_F_U32(part_stride)                                                                          \
    VK_F_F32(scale)                                                                                \
    VK_F_U32(sliding_window)                                                                       \
    VK_F_U32(causal_flags)                                                                         \
    VK_F_U32(sb_stride)                                                                            \
    VK_F_U32(k_blocks)                                                                             \
    VK_F_U32(block_size)                                                                           \
    VK_F_U32(keep_tail)                                                                            \
    VK_F_U32(gate_tok_stride)                                                                      \
    VK_F_U32(gate_head_stride)                                                                     \
    VK_F_U32(gate_flags)                                                                           \
    VK_F_U32(pad0)                                                                                 \
    VK_F_U32(pad1)

#define VK_FIELDS_conv1d_args                                                                      \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(state_in)                                                                             \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(state_out)                                                                            \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(channels)                                                                             \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_stride)                                                                             \
    VK_F_U32(si_stride)                                                                            \
    VK_F_U32(y_stride)                                                                             \
    VK_F_U32(so_stride)                                                                            \
    VK_F_U32(kernel_size)                                                                          \
    VK_F_U32(dilation)                                                                             \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(act_kind)                                                                             \
    VK_F_U32(pad)

#define VK_FIELDS_delta_rule_decode_gated_args                                                     \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k)                                                                                    \
    VK_F_U64(v)                                                                                    \
    VK_F_U64(g)                                                                                    \
    VK_F_U64(beta)                                                                                 \
    VK_F_U64(state_in)                                                                             \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(state_out)                                                                            \
    VK_F_U64(z)                                                                                    \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(out_y)                                                                                \
    VK_F_U64(counters)                                                                             \
    VK_F_U32(nk_nv)                                                                                \
    VK_F_U32(dk_dv)                                                                                \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(pad)                                                                                  \
    VK_F_F32(eps)                                                                                  \
    VK_F_F32(q_scale)                                                                              \
    VK_F_F32(norm_eps)                                                                             \
    VK_F_U32(pad2)

#define VK_FIELDS_delta_rule_args                                                                  \
    VK_F_U64(q)                                                                                    \
    VK_F_U64(k)                                                                                    \
    VK_F_U64(v)                                                                                    \
    VK_F_U64(g)                                                                                    \
    VK_F_U64(beta)                                                                                 \
    VK_F_U64(state_in)                                                                             \
    VK_F_U64(y)                                                                                    \
    VK_F_U64(state_out)                                                                            \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(n_k_heads)                                                                            \
    VK_F_U32(n_v_heads)                                                                            \
    VK_F_U32(d_k)                                                                                  \
    VK_F_U32(d_v)                                                                                  \
    VK_F_U32(q_stride)                                                                             \
    VK_F_U32(k_stride)                                                                             \
    VK_F_U32(v_stride)                                                                             \
    VK_F_U32(g_stride)                                                                             \
    VK_F_U32(beta_stride)                                                                          \
    VK_F_U32(y_stride)                                                                             \
    VK_F_F32(eps)                                                                                  \
    VK_F_F32(q_scale)                                                                              \
    VK_F_U32(l2_norm_qk)

#define VK_FIELDS_topk_args                                                                        \
    VK_F_U64(scores)                                                                               \
    VK_F_U64(indices)                                                                              \
    VK_F_U64(values)                                                                               \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(cols)                                                                                 \
    VK_F_U32(k)                                                                                    \
    VK_F_U32(scores_stride)                                                                        \
    VK_F_U32(idx_stride)                                                                           \
    VK_F_U32(val_stride)                                                                           \
    VK_F_U32(pre_act)                                                                              \
    VK_F_U32(renormalize)                                                                          \
    VK_F_U32(dynamic_kv)                                                                           \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(kv_block_div)                                                                         \
    VK_F_U32(kv_causal)                                                                            \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_indexed_linear_args                                                              \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(indices)                                                                              \
    VK_F_U64(weights)                                                                              \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(r_count)                                                                              \
    VK_F_U32(n_experts)                                                                            \
    VK_F_U32(m_dim)                                                                                \
    VK_F_U32(k_dim)                                                                                \
    VK_F_U32(x_t_stride)                                                                           \
    VK_F_U32(x_r_stride)                                                                           \
    VK_F_U32(x_is_3d)                                                                              \
    VK_F_U32(idx_stride)                                                                           \
    VK_F_U32(wt_stride)                                                                            \
    VK_F_U32(y_t_stride)                                                                           \
    VK_F_U32(y_r_stride)                                                                           \
    VK_F_U32(has_wt)                                                                               \
    VK_F_U32(reduce_sum)                                                                           \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_axis_op_args                                                                     \
    VK_F_U64(a)                                                                                    \
    VK_F_U64(b)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(op_kind)                                                                              \
    VK_F_U32(active_t)                                                                             \
    VK_F_U32(a_s0)                                                                                 \
    VK_F_U32(a_s1)                                                                                 \
    VK_F_U32(b_s0)                                                                                 \
    VK_F_U32(b_s1)                                                                                 \
    VK_F_U32(y_s0)                                                                                 \
    VK_F_U32(y_s1)                                                                                 \
    VK_F_U32(ga)                                                                                   \
    VK_F_U32(da)                                                                                   \
    VK_F_U32(tb)                                                                                   \
    VK_F_U32(gb)                                                                                   \
    VK_F_U32(db)                                                                                   \
    VK_F_U32(gy)                                                                                   \
    VK_F_U32(dy)                                                                                   \
    VK_F_F32(scale)                                                                                \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)

#define VK_FIELDS_stream_mix_down_args                                                             \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(w_down)                                                                               \
    VK_F_U64(w_inject)                                                                             \
    VK_F_U64(lo)                                                                                   \
    VK_F_U64(out_inject)                                                                           \
    VK_F_U32(gd)                                                                                   \
    VK_F_U32(r_dim)                                                                                \
    VK_F_U32(pad)                                                                                  \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_F32(down_scale)                                                                           \
    VK_F_F32(inject_in_scale)                                                                      \
    VK_F_F32(inject_out_scale)                                                                     \
    VK_F_U32(inj_stride)

#define VK_FIELDS_stream_mix_up_args                                                               \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(lo)                                                                                   \
    VK_F_U64(w_up)                                                                                 \
    VK_F_U64(out_y)                                                                                \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(r_dim)                                                                                \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(out_stride)                                                                           \
    VK_F_F32(inv_streams)                                                                          \
    VK_F_U64(streams_src)                                                                          \
    VK_F_U64(streams_dst)                                                                          \
    VK_F_U64(inj_src)                                                                              \
    VK_F_U64(inj_dst)

#define VK_FIELDS_stream_mix_combine_down_args                                                     \
    VK_F_U64(streams_in)                                                                           \
    VK_F_U64(streams_dst)                                                                          \
    VK_F_U64(block_out)                                                                            \
    VK_F_U64(combine_inject)                                                                       \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(w_down)                                                                               \
    VK_F_U64(w_inject)                                                                             \
    VK_F_U64(lo)                                                                                   \
    VK_F_U64(out_inject)                                                                           \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(r_dim)                                                                                \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)                                                                                  \
    VK_F_F32(down_scale)                                                                           \
    VK_F_F32(inject_in_scale)                                                                      \
    VK_F_F32(inject_out_scale)

#define VK_FIELDS_stream_mix_combine_down_gated_slab                                               \
    VK_F_U64(streams_in)                                                                           \
    VK_F_U64(streams_dst)                                                                          \
    VK_F_U64(combine_inject)                                                                       \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(w_down)                                                                               \
    VK_F_U64(w_inject)                                                                             \
    VK_F_U64(lo)                                                                                   \
    VK_F_U64(out_inject)                                                                           \
    VK_F_U64(gate_x)                                                                               \
    VK_F_U64(gate_w)                                                                               \
    VK_F_U64(gate_bias)                                                                            \
    VK_F_U64(shexp)                                                                                \
    VK_F_U64(res)                                                                                  \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(r_dim)                                                                                \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps)                                                                                  \
    VK_F_F32(down_scale)                                                                           \
    VK_F_F32(inject_in_scale)                                                                      \
    VK_F_F32(inject_out_scale)                                                                     \
    VK_F_U32(k_dim)                                                                                \
    VK_F_U32(gate_flags)                                                                           \
    VK_F_F32(alpha)                                                                                \
    VK_F_F32(beta_scale)

#define VK_FIELDS_stream_mix_inject_args                                                           \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(w_inject)                                                                             \
    VK_F_U64(out_inject)                                                                           \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(gd)                                                                                   \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(inj_stride)                                                                           \
    VK_F_F32(inject_in_scale)                                                                      \
    VK_F_F32(inject_out_scale)                                                                     \
    VK_F_U32(pad)

#define VK_FIELDS_stream_mix_up_prefill_args                                                       \
    VK_F_U64(lo)                                                                                   \
    VK_F_U64(w_up)                                                                                 \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(out_y)                                                                                \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(r_dim)                                                                                \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(gd)                                                                                   \
    VK_F_U32(out_stride)                                                                           \
    VK_F_F32(inv_streams)                                                                          \
    VK_F_U32(pad)

#define VK_FIELDS_fused_gated_add_rmsnorm_args                                                     \
    VK_F_U64(streams)                                                                              \
    VK_F_U64(norm_w)                                                                               \
    VK_F_U64(xn)                                                                                   \
    VK_F_U64(inject)                                                                               \
    VK_F_U64(gate_x)                                                                               \
    VK_F_U64(gate_w)                                                                               \
    VK_F_U64(gate_bias)                                                                            \
    VK_F_U64(shexp)                                                                                \
    VK_F_U64(res)                                                                                  \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(r_stride)                                                                             \
    VK_F_U32(inj_stride)                                                                           \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(k_dim)                                                                                \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(alpha)                                                                                \
    VK_F_F32(beta_scale)                                                                           \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U64(streams_out)

#define VK_FIELDS_stream_combine_args                                                              \
    VK_F_U64(res_in)                                                                               \
    VK_F_U64(block_out)                                                                            \
    VK_F_U64(inject)                                                                               \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(num_streams)                                                                          \
    VK_F_U32(dim)                                                                                  \
    VK_F_U32(res_stride)                                                                           \
    VK_F_U32(out_stride)                                                                           \
    VK_F_U32(inj_stride)                                                                           \
    VK_F_U32(grid_x)                                                                               \
    VK_F_U32(pad)                                                                                  \
    VK_F_U64(res_out)

#define VK_FIELDS_recurrent_gate_args                                                              \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w_b)                                                                                  \
    VK_F_U64(w_a)                                                                                  \
    VK_F_U64(dt_bias)                                                                              \
    VK_F_U64(a_log)                                                                                \
    VK_F_U64(beta)                                                                                 \
    VK_F_U64(g_out)                                                                                \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(wb_stride)                                                                            \
    VK_F_U32(wa_stride)                                                                            \
    VK_F_U32(beta_stride)                                                                          \
    VK_F_U32(g_stride)

#define VK_FIELDS_gated_rmsnorm_args                                                               \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(z)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(y)                                                                                    \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(num_groups)                                                                           \
    VK_F_U32(group_dim)                                                                            \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(z_stride)                                                                             \
    VK_F_U32(y_stride)                                                                             \
    VK_F_F32(eps)                                                                                  \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(act_kind)                                                                             \
    VK_F_U32(grid_x)

#define VK_FIELDS_fused_gated_residual_args                                                        \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(shexp)                                                                                \
    VK_F_U64(res)                                                                                  \
    VK_F_U64(out_y)                                                                                \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(k_dim)                                                                                \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(act_kind)                                                                             \
    VK_F_F32(alpha)                                                                                \
    VK_F_F32(beta)                                                                                 \
    VK_F_F32(gate_scale)                                                                           \
    VK_F_U32(has_bias)

#define VK_FIELDS_fused_linear_topk_args                                                           \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w)                                                                                    \
    VK_F_U64(bias)                                                                                 \
    VK_F_U64(logits)                                                                               \
    VK_F_U64(indices)                                                                              \
    VK_F_U64(values)                                                                               \
    VK_F_U64(counters)                                                                             \
    VK_F_U32(rows)                                                                                 \
    VK_F_U32(m)                                                                                    \
    VK_F_U32(k_dim)                                                                                \
    VK_F_U32(topk)                                                                                 \
    VK_F_U32(x_stride)                                                                             \
    VK_F_U32(w_stride)                                                                             \
    VK_F_U32(logits_stride)                                                                        \
    VK_F_U32(idx_stride)                                                                           \
    VK_F_U32(val_stride)                                                                           \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(pre_act)                                                                              \
    VK_F_U32(renormalize)                                                                          \
    VK_F_U32(pad)

#define VK_FIELDS_fused_qk_norm_rope_slab                                                          \
    VK_F_U64(q_in)                                                                                 \
    VK_F_U64(q_w)                                                                                  \
    VK_F_U64(q_out)                                                                                \
    VK_F_U64(k_in)                                                                                 \
    VK_F_U64(k_w)                                                                                  \
    VK_F_U64(k_out)                                                                                \
    VK_F_U64(cos_tbl)                                                                              \
    VK_F_U64(sin_tbl)                                                                              \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(n_tokens)                                                                             \
    VK_F_U32(n_q_heads)                                                                            \
    VK_F_U32(n_k_heads)                                                                            \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(rotary_dim)                                                                           \
    VK_F_U32(pos_offset)                                                                           \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(q_tok_sx)                                                                             \
    VK_F_U32(q_head_sx)                                                                            \
    VK_F_U32(q_tok_sy)                                                                             \
    VK_F_U32(q_head_sy)                                                                            \
    VK_F_U32(q_w_gs)                                                                               \
    VK_F_U32(k_tok_sx)                                                                             \
    VK_F_U32(k_head_sx)                                                                            \
    VK_F_U32(k_tok_sy)                                                                             \
    VK_F_U32(k_head_sy)                                                                            \
    VK_F_U32(k_w_gs)                                                                               \
    VK_F_U32(flags)                                                                                \
    VK_F_U32(stride_div)                                                                           \
    VK_F_F32(eps_q)                                                                                \
    VK_F_F32(eps_k)

#define VK_FIELDS_gdn_gate_conv1d_slab                                                             \
    VK_F_U64(x)                                                                                    \
    VK_F_U64(w_b)                                                                                  \
    VK_F_U64(w_a)                                                                                  \
    VK_F_U64(dt_bias)                                                                              \
    VK_F_U64(a_log)                                                                                \
    VK_F_U64(beta)                                                                                 \
    VK_F_U64(g_out)                                                                                \
    VK_F_U64(cx)                                                                                   \
    VK_F_U64(cw)                                                                                   \
    VK_F_U64(state_in)                                                                             \
    VK_F_U64(cy)                                                                                   \
    VK_F_U64(state_out)                                                                            \
    VK_F_U32(d_dim)                                                                                \
    VK_F_U32(n_heads)                                                                              \
    VK_F_U32(w_fmt)                                                                                \
    VK_F_U32(wb_stride)                                                                            \
    VK_F_U32(wa_stride)                                                                            \
    VK_F_U32(channels)                                                                             \
    VK_F_U32(cw_stride)                                                                            \
    VK_F_U32(cw_fmt)                                                                               \
    VK_F_U32(si_stride)                                                                            \
    VK_F_U32(so_stride)                                                                            \
    VK_F_U32(kernel_size)                                                                          \
    VK_F_U32(act_kind)

#define VK_FIELDS_qsa_idx_qk_prep_slab                                                             \
    VK_F_U64(q_in)                                                                                 \
    VK_F_U64(q_w)                                                                                  \
    VK_F_U64(q_out)                                                                                \
    VK_F_U64(q_cos)                                                                                \
    VK_F_U64(q_sin)                                                                                \
    VK_F_U64(k_raw)                                                                                \
    VK_F_U64(cw)                                                                                   \
    VK_F_U64(state_in)                                                                             \
    VK_F_U64(state_out)                                                                            \
    VK_F_U64(k_w)                                                                                  \
    VK_F_U64(k_out)                                                                                \
    VK_F_U64(k_cos)                                                                                \
    VK_F_U64(k_sin)                                                                                \
    VK_F_U64(k_pool)                                                                               \
    VK_F_U64(step_params)                                                                          \
    VK_F_U32(n_q_heads)                                                                            \
    VK_F_U32(head_dim)                                                                             \
    VK_F_U32(q_rotary_dim)                                                                         \
    VK_F_U32(k_rotary_dim)                                                                         \
    VK_F_U32(q_pos_offset)                                                                         \
    VK_F_U32(k_pos_offset)                                                                         \
    VK_F_U32(kv_pos)                                                                               \
    VK_F_U32(max_ctx)                                                                              \
    VK_F_U32(q_head_sx)                                                                            \
    VK_F_U32(q_head_sy)                                                                            \
    VK_F_U32(q_w_gs)                                                                               \
    VK_F_U32(cw_stride)                                                                            \
    VK_F_U32(cw_fmt)                                                                               \
    VK_F_U32(si_stride)                                                                            \
    VK_F_U32(so_stride)                                                                            \
    VK_F_U32(kernel_size)                                                                          \
    VK_F_U32(pool_row_stride)                                                                      \
    VK_F_U32(stride_div)                                                                           \
    VK_F_U32(flags)                                                                                \
    VK_F_F32(eps_q)                                                                                \
    VK_F_F32(eps_k)                                                                                \
    VK_F_U32(pad)

#ifndef GL_core_profile

VK_ABI_BDA_STRUCT(vk_sparse_sdpa_slab, VK_FIELDS_sparse_sdpa_slab);
static_assert(sizeof(vk_sparse_sdpa_slab) == 192);
static_assert(offsetof(vk_sparse_sdpa_slab, sparse_blocks) == 24);
static_assert(offsetof(vk_sparse_sdpa_slab, partials) == 40);
static_assert(offsetof(vk_sparse_sdpa_slab, gate) == 72);
static_assert(offsetof(vk_sparse_sdpa_slab, counters) == 80);
static_assert(offsetof(vk_sparse_sdpa_slab, rows) == 88);
static_assert(offsetof(vk_sparse_sdpa_slab, gate_flags) == 180);

VK_ABI_PC_STRUCT(vk_conv1d_args, VK_FIELDS_conv1d_args);
static_assert(sizeof(vk_conv1d_args) == 88);
static_assert(offsetof(vk_conv1d_args, state_out) == 32);
static_assert(offsetof(vk_conv1d_args, grid_x) == 76);
static_assert(offsetof(vk_conv1d_args, act_kind) == 80);
static_assert(offsetof(vk_conv1d_args, pad) == 84);

VK_ABI_PC_STRUCT(vk_delta_rule_decode_gated_args, VK_FIELDS_delta_rule_decode_gated_args);
static_assert(sizeof(vk_delta_rule_decode_gated_args) == 128);
static_assert(offsetof(vk_delta_rule_decode_gated_args, counters) == 88);
static_assert(offsetof(vk_delta_rule_decode_gated_args, pad2) == 124);

VK_ABI_PC_STRUCT(vk_delta_rule_args, VK_FIELDS_delta_rule_args);
static_assert(sizeof(vk_delta_rule_args) == 120);
static_assert(offsetof(vk_delta_rule_args, state_out) == 56);
static_assert(offsetof(vk_delta_rule_args, l2_norm_qk) == 116);

VK_ABI_PC_STRUCT(vk_topk_args, VK_FIELDS_topk_args);
static_assert(sizeof(vk_topk_args) == 88);
static_assert(offsetof(vk_topk_args, step_params) == 24);
static_assert(offsetof(vk_topk_args, pad) == 84);

VK_ABI_BDA_STRUCT(vk_bmm_topk_slab, VK_FIELDS_bmm_topk_slab);
static_assert(sizeof(vk_bmm_topk_slab) == 128);
static_assert(offsetof(vk_bmm_topk_slab, counters) == 48);
static_assert(offsetof(vk_bmm_topk_slab, rows) == 56);
static_assert(offsetof(vk_bmm_topk_slab, flags) == 108);
static_assert(offsetof(vk_bmm_topk_slab, pad0) == 124);

VK_ABI_BDA_STRUCT(vk_sparse_index_topk_slab, VK_FIELDS_sparse_index_topk_slab);
static_assert(sizeof(vk_sparse_index_topk_slab) == 128);
static_assert(offsetof(vk_sparse_index_topk_slab, counters) == 48);
static_assert(offsetof(vk_sparse_index_topk_slab, rows) == 56);
static_assert(offsetof(vk_sparse_index_topk_slab, flags) == 108);
static_assert(offsetof(vk_sparse_index_topk_slab, pad1) == 124);

VK_ABI_PC_STRUCT(vk_indexed_linear_args, VK_FIELDS_indexed_linear_args);
static_assert(sizeof(vk_indexed_linear_args) == 104);
static_assert(offsetof(vk_indexed_linear_args, y) == 32);
static_assert(offsetof(vk_indexed_linear_args, pad) == 100);

VK_ABI_PC_STRUCT(vk_axis_op_args, VK_FIELDS_axis_op_args);
static_assert(sizeof(vk_axis_op_args) == 96);
static_assert(offsetof(vk_axis_op_args, y) == 16);
static_assert(offsetof(vk_axis_op_args, scale) == 84);
static_assert(offsetof(vk_axis_op_args, pad) == 92);

VK_ABI_PC_STRUCT(vk_stream_mix_down_args, VK_FIELDS_stream_mix_down_args);
static_assert(sizeof(vk_stream_mix_down_args) == 72);
static_assert(offsetof(vk_stream_mix_down_args, out_inject) == 32);
static_assert(offsetof(vk_stream_mix_down_args, inj_stride) == 68);

VK_ABI_PC_STRUCT(vk_stream_mix_up_args, VK_FIELDS_stream_mix_up_args);
static_assert(sizeof(vk_stream_mix_up_args) == 88);
static_assert(offsetof(vk_stream_mix_up_args, out_y) == 24);
static_assert(offsetof(vk_stream_mix_up_args, inv_streams) == 52);
static_assert(offsetof(vk_stream_mix_up_args, streams_src) == 56);
static_assert(offsetof(vk_stream_mix_up_args, inj_dst) == 80);

VK_ABI_PC_STRUCT(vk_stream_mix_combine_down_args, VK_FIELDS_stream_mix_combine_down_args);
static_assert(sizeof(vk_stream_mix_combine_down_args) == 112);
static_assert(offsetof(vk_stream_mix_combine_down_args, out_inject) == 72);
static_assert(offsetof(vk_stream_mix_combine_down_args, d_dim) == 80);
static_assert(offsetof(vk_stream_mix_combine_down_args, inject_out_scale) == 108);

VK_ABI_BDA_STRUCT(vk_stream_mix_combine_down_gated_slab,
                  VK_FIELDS_stream_mix_combine_down_gated_slab);
static_assert(sizeof(vk_stream_mix_combine_down_gated_slab) == 160);
static_assert(offsetof(vk_stream_mix_combine_down_gated_slab, res) == 104);
static_assert(offsetof(vk_stream_mix_combine_down_gated_slab, d_dim) == 112);
static_assert(offsetof(vk_stream_mix_combine_down_gated_slab, beta_scale) == 156);

VK_ABI_PC_STRUCT(vk_stream_mix_inject_args, VK_FIELDS_stream_mix_inject_args);
static_assert(sizeof(vk_stream_mix_inject_args) == 56);
static_assert(offsetof(vk_stream_mix_inject_args, out_inject) == 16);
static_assert(offsetof(vk_stream_mix_inject_args, pad) == 52);

VK_ABI_PC_STRUCT(vk_stream_mix_up_prefill_args, VK_FIELDS_stream_mix_up_prefill_args);
static_assert(sizeof(vk_stream_mix_up_prefill_args) == 64);
static_assert(offsetof(vk_stream_mix_up_prefill_args, out_y) == 24);
static_assert(offsetof(vk_stream_mix_up_prefill_args, pad) == 60);

VK_ABI_PC_STRUCT(vk_fused_gated_add_rmsnorm_args, VK_FIELDS_fused_gated_add_rmsnorm_args);
static_assert(sizeof(vk_fused_gated_add_rmsnorm_args) == 128);
static_assert(offsetof(vk_fused_gated_add_rmsnorm_args, rows) == 72);
static_assert(offsetof(vk_fused_gated_add_rmsnorm_args, grid_x) == 116);
static_assert(offsetof(vk_fused_gated_add_rmsnorm_args, streams_out) == 120);

VK_ABI_PC_STRUCT(vk_stream_combine_args, VK_FIELDS_stream_combine_args);
static_assert(sizeof(vk_stream_combine_args) == 64);
static_assert(offsetof(vk_stream_combine_args, inject) == 16);
static_assert(offsetof(vk_stream_combine_args, pad) == 52);
static_assert(offsetof(vk_stream_combine_args, res_out) == 56);

VK_ABI_PC_STRUCT(vk_recurrent_gate_args, VK_FIELDS_recurrent_gate_args);
static_assert(sizeof(vk_recurrent_gate_args) == 88);
static_assert(offsetof(vk_recurrent_gate_args, g_out) == 48);
static_assert(offsetof(vk_recurrent_gate_args, g_stride) == 84);

VK_ABI_PC_STRUCT(vk_gated_rmsnorm_args, VK_FIELDS_gated_rmsnorm_args);
static_assert(sizeof(vk_gated_rmsnorm_args) == 72);
static_assert(offsetof(vk_gated_rmsnorm_args, y) == 24);
static_assert(offsetof(vk_gated_rmsnorm_args, grid_x) == 68);

VK_ABI_PC_STRUCT(vk_fused_gated_residual_args, VK_FIELDS_fused_gated_residual_args);
static_assert(sizeof(vk_fused_gated_residual_args) == 88);
static_assert(offsetof(vk_fused_gated_residual_args, out_y) == 40);
static_assert(offsetof(vk_fused_gated_residual_args, alpha) == 72);
static_assert(offsetof(vk_fused_gated_residual_args, has_bias) == 84);

VK_ABI_PC_STRUCT(vk_fused_linear_topk_args, VK_FIELDS_fused_linear_topk_args);
static_assert(sizeof(vk_fused_linear_topk_args) == 112);
static_assert(offsetof(vk_fused_linear_topk_args, counters) == 48);
static_assert(offsetof(vk_fused_linear_topk_args, rows) == 56);
static_assert(offsetof(vk_fused_linear_topk_args, pad) == 108);

VK_ABI_BDA_STRUCT(vk_fused_qk_norm_rope_slab, VK_FIELDS_fused_qk_norm_rope_slab);
static_assert(sizeof(vk_fused_qk_norm_rope_slab) == 160);
static_assert(offsetof(vk_fused_qk_norm_rope_slab, step_params) == 64);
static_assert(offsetof(vk_fused_qk_norm_rope_slab, n_tokens) == 72);
static_assert(offsetof(vk_fused_qk_norm_rope_slab, eps_k) == 156);

VK_ABI_BDA_STRUCT(vk_gdn_gate_conv1d_slab, VK_FIELDS_gdn_gate_conv1d_slab);
static_assert(sizeof(vk_gdn_gate_conv1d_slab) == 144);
static_assert(offsetof(vk_gdn_gate_conv1d_slab, state_out) == 88);
static_assert(offsetof(vk_gdn_gate_conv1d_slab, d_dim) == 96);
static_assert(offsetof(vk_gdn_gate_conv1d_slab, act_kind) == 140);

VK_ABI_BDA_STRUCT(vk_qsa_idx_qk_prep_slab, VK_FIELDS_qsa_idx_qk_prep_slab);
static_assert(sizeof(vk_qsa_idx_qk_prep_slab) == 208);
static_assert(offsetof(vk_qsa_idx_qk_prep_slab, step_params) == 112);
static_assert(offsetof(vk_qsa_idx_qk_prep_slab, n_q_heads) == 120);
static_assert(offsetof(vk_qsa_idx_qk_prep_slab, pad) == 204);

#endif /* !GL_core_profile */

#endif /* VELRI_VK_ABI_TYPES_H */
