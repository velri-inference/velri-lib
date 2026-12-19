#ifndef VELRI_CPU_KERNELS_TABLE_H
#define VELRI_CPU_KERNELS_TABLE_H

/*
 * Single canonical X-macro kernel table for all 59 multi-ISA C23 CPU kernels.
 * Included by both `backend.h` (to define `cpu_kernel_vtable`) and `kernels/common.h`
 * (to declare `extern void VELRI_CPU_FN(NAME) SIG;` so every kernel TU is compile-time
 * prototype-checked against `cpu_kernel_vtable`).
 */

#include <stdint.h>

#define CPU_SIG_LINEAR(TX, TW, TY)                                                                 \
    (const TX *, uint32_t, const TW *, uint32_t, const TY *, uint32_t, TY *, uint32_t, uint32_t,   \
     uint32_t, uint32_t, uint32_t, uint32_t, uint8_t *)
#define CPU_SIG_RMSNORM(T)                                                                         \
    (const T *, uint32_t, const T *, uint32_t, T *, uint32_t, uint32_t, uint32_t, uint32_t, float, \
     uint32_t)
#define CPU_SIG_ROPE(T)                                                                            \
    (const T *, uint32_t, uint32_t, const float *, const float *, T *, uint32_t, uint32_t,         \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ACT (const float *, float *, uint32_t, uint32_t, float)
#define CPU_SIG_GATED (const float *, const float *, float *, uint32_t, uint32_t, float)
#define CPU_SIG_GATED_QUANT                                                                        \
    (const float *, const float *, float *, int8_t *, uint32_t, float *, uint32_t, uint32_t,       \
     uint32_t, float)
#define CPU_SIG_EMBED(T)                                                                           \
    (const T *, uint32_t, const int32_t *, uint32_t, uint32_t, uint32_t, float *, uint32_t,        \
     uint32_t, uint32_t, uint32_t)
#define CPU_SIG_KV_APPEND(T)                                                                       \
    (const float *, uint32_t, const float *, uint32_t, T *, uint32_t, uint32_t, T *, uint32_t,     \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN(T)                                                                            \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t,        \
     float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
     uint32_t, float, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN_SPLITKV(T)                                                                    \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t,        \
     float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,      \
     uint32_t, uint32_t, float, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_ATTN_PAGED(T)                                                                      \
    (const float *, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t, float *,         \
     const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,       \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t)
#define CPU_SIG_ATTN_SPARSE(T)                                                                     \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, const T *, uint32_t, uint32_t,        \
     const int32_t *, uint32_t, uint32_t, uint32_t, uint32_t, float *, uint32_t, uint32_t,         \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,        \
     uint32_t, uint32_t)
#define CPU_SIG_CONV1D(TW)                                                                         \
    (const float *, uint32_t, const TW *, uint32_t, const float *, uint32_t, float *, uint32_t,    \
     float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_INDEXED_LINEAR(TW)                                                                 \
    (const float *, uint32_t, uint32_t, uint32_t, const TW *, const int32_t *, uint32_t,           \
     const float *, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, \
     uint32_t, uint32_t, uint32_t, uint32_t)
#define CPU_SIG_BMM_NT(T)                                                                          \
    (const float *, uint32_t, const T *, uint32_t, uint32_t, float *, uint32_t, uint32_t,          \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float)
#define CPU_SIG_BMM_NN(T)                                                                          \
    (const float *, uint32_t, uint32_t, const T *, uint32_t, uint32_t, float *, uint32_t,          \
     uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float)

#define VELRI_CPU_KERNELS(X)                                                                       \
    X(tile_geometry, (uint32_t *, uint32_t *, uint32_t *))                                         \
    X(linear_f32, CPU_SIG_LINEAR(float, float, float))                                             \
    X(linear_f16_f32, CPU_SIG_LINEAR(uint16_t, uint16_t, float))                                   \
    X(linear_bf16_f32, CPU_SIG_LINEAR(uint16_t, uint16_t, float))                                  \
    X(linear_f32x_f16w, CPU_SIG_LINEAR(float, uint16_t, float))                                    \
    X(linear_f32x_bf16w, CPU_SIG_LINEAR(float, uint16_t, float))                                   \
    X(linear_f64, CPU_SIG_LINEAR(double, double, double))                                          \
    X(rmsnorm_f32, CPU_SIG_RMSNORM(float))                                                         \
    X(rmsnorm_bf16, CPU_SIG_RMSNORM(uint16_t))                                                     \
    X(rmsnorm_f16, CPU_SIG_RMSNORM(uint16_t))                                                      \
    X(fused_add_rmsnorm_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t, \
                              float *, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t))   \
    X(rms_quant_f32, (const float *, uint32_t, const float *, uint32_t, float *, uint32_t,         \
                      int8_t *, uint32_t, float *, uint32_t, uint32_t, uint32_t, float, uint32_t)) \
    X(add_rms_quant_f32, (float *, uint32_t, const float *, uint32_t, const float *, uint32_t,     \
                          float *, uint32_t, int8_t *, uint32_t, float *, uint32_t, uint32_t,      \
                          uint32_t, float, uint32_t))                                              \
    X(gated_silu_quant_f32, CPU_SIG_GATED_QUANT)                                                   \
    X(gated_gelu_quant_f32, CPU_SIG_GATED_QUANT)                                                   \
    X(layernorm_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,   \
                      float *, uint32_t, uint32_t, uint32_t, uint32_t, float))                     \
    X(layernorm_quant_f32, (const float *, uint32_t, const float *, uint32_t, const float *,       \
                            uint32_t, float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,    \
                            uint32_t, uint32_t, float))                                            \
    X(rope_f32, CPU_SIG_ROPE(float))                                                               \
    X(rope_bf16, CPU_SIG_ROPE(uint16_t))                                                           \
    X(activation_silu_f32, CPU_SIG_ACT)                                                            \
    X(activation_gelu_f32, CPU_SIG_ACT)                                                            \
    X(activation_gelu_exact_f32, CPU_SIG_ACT)                                                      \
    X(activation_relu_f32, CPU_SIG_ACT)                                                            \
    X(activation_relu2_f32, CPU_SIG_ACT)                                                           \
    X(activation_identity_f32, CPU_SIG_ACT)                                                        \
    X(activation_sigmoid_f32, CPU_SIG_ACT)                                                         \
    X(activation_softplus_f32, CPU_SIG_ACT)                                                        \
    X(activation_signed_sqrt_f32, CPU_SIG_ACT)                                                     \
    X(activation_exp_f32, CPU_SIG_ACT)                                                             \
    X(mask_scores_f32, (const float *, uint32_t, uint32_t, const int32_t *, uint32_t, uint32_t,    \
                        uint32_t, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t,       \
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))               \
    X(gated_silu_f32, CPU_SIG_GATED)                                                               \
    X(gated_gelu_f32, CPU_SIG_GATED)                                                               \
    X(softmax_f32, (const float *, uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t))     \
    X(softmax_chunk_stats_f32, (const float *, uint32_t, uint32_t, float *, float *))              \
    X(softmax_chunk_norm_f32, (const float *, float *, uint32_t, uint32_t, float, float))          \
    X(vec_axpby_f32, (float, const float *, float, const float *, float *, uint32_t, uint32_t))    \
    X(vec_mul_f32, (const float *, const float *, float *, uint32_t, uint32_t))                    \
    X(fwht_f32, (const float *, uint32_t, uint32_t, const uint8_t *, uint32_t, float *, uint32_t,  \
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float *))                 \
    X(quantize_row_f32_i8, (const float *, uint32_t, int8_t *, uint32_t, float *, uint32_t,        \
                            uint32_t, uint32_t))                                                   \
    X(embedding_f32, CPU_SIG_EMBED(float))                                                         \
    X(embedding_f16_f32, CPU_SIG_EMBED(uint16_t))                                                  \
    X(embedding_bf16_f32, CPU_SIG_EMBED(uint16_t))                                                 \
    X(copy_last_row_f32, (const float *, uint32_t, float *, uint32_t, uint32_t))                   \
    X(kv_append_f32, CPU_SIG_KV_APPEND(float))                                                     \
    X(kv_append_f16kv, CPU_SIG_KV_APPEND(uint16_t))                                                \
    X(attention_small_f32, CPU_SIG_ATTN(float))                                                    \
    X(attention_small_f16kv, CPU_SIG_ATTN(uint16_t))                                               \
    X(attention_wide_f32, CPU_SIG_ATTN(float))                                                     \
    X(attention_wide_f16kv, CPU_SIG_ATTN(uint16_t))                                                \
    X(attention_splitkv_small_f32, CPU_SIG_ATTN_SPLITKV(float))                                    \
    X(attention_splitkv_small_f16kv, CPU_SIG_ATTN_SPLITKV(uint16_t))                               \
    X(attention_splitkv_wide_f32, CPU_SIG_ATTN_SPLITKV(float))                                     \
    X(attention_splitkv_wide_f16kv, CPU_SIG_ATTN_SPLITKV(uint16_t))                                \
    X(attention_splitkv_reduce_f32, (const float *, uint32_t, float *, uint32_t, uint32_t,         \
                                     uint32_t, uint32_t, uint32_t, uint32_t))                      \
    X(attention_paged_small_f32, CPU_SIG_ATTN_PAGED(float))                                        \
    X(attention_paged_small_f16kv, CPU_SIG_ATTN_PAGED(uint16_t))                                   \
    X(attention_paged_wide_f32, CPU_SIG_ATTN_PAGED(float))                                         \
    X(attention_paged_wide_f16kv, CPU_SIG_ATTN_PAGED(uint16_t))                                    \
    X(attention_sparse_small_f32, CPU_SIG_ATTN_SPARSE(float))                                      \
    X(attention_sparse_small_f16kv, CPU_SIG_ATTN_SPARSE(uint16_t))                                 \
    X(attention_sparse_wide_f32, CPU_SIG_ATTN_SPARSE(float))                                       \
    X(attention_sparse_wide_f16kv, CPU_SIG_ATTN_SPARSE(uint16_t))                                  \
    X(batched_linear_f32, (const float *, uint32_t, const float *, uint32_t, const float *,        \
                           uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,    \
                           uint32_t, uint32_t, uint32_t, float))                                   \
    X(bmm_seq_nt_f32, CPU_SIG_BMM_NT(float))                                                       \
    X(bmm_seq_nt_f16kv, CPU_SIG_BMM_NT(uint16_t))                                                  \
    X(bmm_seq_nn_f32, CPU_SIG_BMM_NN(float))                                                       \
    X(bmm_seq_nn_f16kv, CPU_SIG_BMM_NN(uint16_t))                                                  \
    X(conv1d_f32, CPU_SIG_CONV1D(float))                                                           \
    X(conv1d_f16w, CPU_SIG_CONV1D(uint16_t))                                                       \
    X(conv1d_bf16w, CPU_SIG_CONV1D(uint16_t))                                                      \
    X(delta_rule_f32, (const float *, uint32_t, const float *, uint32_t, const float *, uint32_t,  \
                       const float *, uint32_t, const float *, uint32_t, const float *, float *,   \
                       uint32_t, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,        \
                       uint32_t, uint32_t, float, float, uint32_t))                                \
    X(topk_f32, (const float *, uint32_t, int32_t *, uint32_t, float *, uint32_t, uint32_t,        \
                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,   \
                 uint32_t, uint32_t))                                                              \
    X(indexed_linear_f32, CPU_SIG_INDEXED_LINEAR(float))                                           \
    X(indexed_linear_f16w, CPU_SIG_INDEXED_LINEAR(uint16_t))                                       \
    X(indexed_linear_bf16w, CPU_SIG_INDEXED_LINEAR(uint16_t))                                      \
    X(axis_op_f32, (const float *, uint32_t, uint32_t, const float *, uint32_t, uint32_t, float *, \
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,          \
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float))

#endif /* VELRI_CPU_KERNELS_TABLE_H */
