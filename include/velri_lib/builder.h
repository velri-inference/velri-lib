#ifndef VELRI_LIB_BUILDER_H
#define VELRI_LIB_BUILDER_H

#include "velri_lib/graph.h"

/*
 * Composable Neural Network Graph Builder & Semantic Region Emitters.
 *
 * Design guarantees:
 *   - Explicit device placement via `velri_b_set_devices(store_dev, compute_dev)`.
 *   - Numeric `logical_id` weight/state tags (zero model names or model vocabulary).
 *   - Sticky first-error propagation via `velri_b_status()` / `velri_b_set_error()`.
 *   - Pure MatOps and semantic region emitters (`velri_region_sdpa`).
 */

/* ---- Typed Tensor Handle ---- */

typedef struct {
    velri_storage_id storage_id;
    velri_view_id view_id;
    velri_dtype dtype;
    uint32_t rank;
    size_t dims[VELRI_MAX_RANK];
    size_t strides[VELRI_MAX_RANK];
    size_t byte_offset;
    velri_device_id device_id;
    bool is_seq_dynamic;
    bool valid;
} velri_tensor;

#define VELRI_TENSOR_NONE                                                                          \
    ((velri_tensor){.storage_id = VELRI_INVALID_ID, .view_id = VELRI_INVALID_ID, .valid = false})

/* ---- Opaque Graph Builder ---- */

typedef struct velri_builder velri_builder;

velri_status velri_b_create(velri_graph *graph, velri_device_id store_dev,
                            velri_device_id compute_dev, velri_builder **out_builder);
void velri_b_destroy(velri_builder *b);
velri_status velri_b_status(const velri_builder *b);
void velri_b_set_error(velri_builder *b, velri_status err);

/* Explicitly set the active `(store_dev, compute_dev)` devices for subsequent tensors and ops. */
void velri_b_set_devices(velri_builder *b, velri_device_id store_dev, velri_device_id compute_dev);
/* Read the active `(store_dev, compute_dev)` devices configured on the builder. */
void velri_b_devices(const velri_builder *b, velri_device_id *out_store,
                     velri_device_id *out_compute);

/* ---- Tensor Constructors & Views ---- */

velri_tensor velri_b_weight(velri_builder *b, uint64_t logical_id, velri_dtype dtype, uint32_t rank,
                            const size_t *dims);
velri_tensor velri_b_input(velri_builder *b, velri_dtype dtype, uint32_t rank, const size_t *dims);
velri_tensor velri_b_output(velri_builder *b, velri_dtype dtype, uint32_t rank,
                            const size_t *dims);
velri_tensor velri_b_state_ex(velri_builder *b, uint64_t logical_id, velri_dtype dtype,
                              uint32_t rank, const size_t *dims, uint32_t storage_flags);
velri_tensor velri_b_scratch(velri_builder *b, velri_dtype dtype, uint32_t rank,
                             const size_t *dims);
velri_tensor velri_b_subview_2d_cols(velri_builder *b, velri_tensor base, size_t col_offset,
                                     size_t num_cols);
velri_tensor velri_b_subview_3d_cols(velri_builder *b, velri_tensor base, size_t col_offset,
                                     size_t num_cols);
velri_tensor velri_b_subview_2d_rows(velri_builder *b, velri_tensor base, size_t row_offset,
                                     size_t num_rows);
velri_tensor velri_b_subview_1d(velri_builder *b, velri_tensor base, size_t offset, size_t len);
velri_tensor velri_b_reshape_2d_to_3d(velri_builder *b, velri_tensor base, size_t d1, size_t d2);
velri_tensor velri_b_reshape_3d_to_2d(velri_builder *b, velri_tensor base);

/* ---- Primitive Operation Builders ---- */

velri_tensor velri_b_gather(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
                            size_t pos_offset, size_t max_seq_len);
velri_tensor velri_b_gather_into(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
                                 size_t pos_offset, velri_tensor out);
velri_tensor velri_b_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                            velri_tensor bias_or_none);
velri_tensor velri_b_linear_into(velri_builder *b, velri_tensor x, velri_tensor w,
                                 velri_tensor bias_or_none, velri_tensor out);
velri_tensor velri_b_linear_scaled_into(velri_builder *b, velri_tensor x,
                                        velri_tensor x_scale_or_none, velri_tensor w,
                                        velri_tensor w_scale_or_none, velri_tensor bias_or_none,
                                        velri_tensor out);
bool velri_b_quantize_row(velri_builder *b, velri_tensor x, velri_tensor *out_q,
                          velri_tensor *out_scale);
velri_tensor velri_b_fwht(velri_builder *b, velri_tensor x, velri_tensor suh_or_none,
                          size_t block_size, size_t padded_cols, bool inverse);
velri_tensor velri_b_custom_op(velri_builder *b, velri_ext_op_id ext_op_id,
                               const velri_tensor *inputs, uint32_t num_inputs,
                               velri_tensor out, const void *params, uint32_t params_size,
                               bool dynamic_seq);
velri_tensor velri_b_batched_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                                    velri_tensor bias_or_none, uint32_t n_heads, uint32_t n_groups,
                                    uint32_t in_dim, uint32_t out_dim, bool weight_transposed);
velri_tensor velri_b_slice_write_strided(velri_builder *b, velri_tensor src, velri_tensor dst,
                                         uint32_t stride_div, uint32_t max_ctx);
velri_tensor velri_b_bmm_seq_nt_kv(velri_builder *b, velri_tensor a, velri_tensor b_in,
                                   uint32_t n_heads, uint32_t n_groups, float scale,
                                   uint32_t kv_div, uint32_t max_ctx);
velri_tensor velri_b_layernorm(velri_builder *b, velri_tensor x, velri_tensor w,
                               velri_tensor b_opt, float eps);
velri_tensor velri_b_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                             bool unit_offset);
velri_tensor velri_b_rmsnorm_inplace(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                                     bool unit_offset);
velri_tensor velri_b_rmsnorm_grouped(velri_builder *b, velri_tensor x, velri_tensor w,
                                     uint32_t num_groups, float eps, bool unit_offset);
velri_tensor velri_b_rmsnorm_grouped_inplace(velri_builder *b, velri_tensor x, velri_tensor w,
                                             uint32_t num_groups, float eps, bool unit_offset);
velri_tensor velri_b_conv1d(velri_builder *b, velri_tensor x, velri_tensor w,
                            velri_tensor state_inout, uint32_t kernel_size, uint32_t dilation);
velri_tensor velri_b_delta_rule(velri_builder *b, velri_tensor q, velri_tensor k, velri_tensor v,
                                velri_tensor g, velri_tensor beta, velri_tensor state_inout,
                                uint32_t n_k_heads, uint32_t n_v_heads, uint32_t head_dim_k,
                                uint32_t head_dim_v, float eps, float q_scale, bool l2_norm_qk);
/* Row-wise Top-K selection (`out_indices [N, K]` I32, `out_values [N, K]` F32).
 * Standard path sorts descending with deterministic lower-index tie-breaking.
 * When `dynamic_kv == true` and `active_v <= k`, emits unsorted identity `[0..active_v-1]` + `-1` pad. */
bool velri_b_topk(velri_builder *b, velri_tensor scores, uint32_t k, velri_topk_act pre_act,
                  bool renormalize, bool dynamic_kv, uint32_t kv_block_div, bool kv_causal,
                  velri_tensor *out_indices, velri_tensor *out_values);
velri_tensor velri_b_indexed_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                                    velri_tensor indices, velri_tensor weights_or_none,
                                    bool reduce_sum);
velri_tensor velri_b_axis_op(velri_builder *b, velri_tensor a, velri_tensor b_or_none,
                             velri_axis_op_kind op, uint32_t repeat_g, float scale);
velri_tensor velri_b_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                          velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                          velri_rope_mode mode);
velri_tensor velri_b_rope_inplace(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                                  velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                                  velri_rope_mode mode);
velri_tensor velri_b_rope_freq_inplace(velri_builder *b, velri_tensor x, velri_tensor freq_tbl,
                                       velri_tensor meta_tbl, size_t rotary_dim, size_t pos_offset,
                                       velri_rope_mode mode);
velri_tensor velri_b_activation(velri_builder *b, velri_tensor x, velri_act_kind act_kind);
velri_tensor velri_b_activation_inplace(velri_builder *b, velri_tensor x, velri_act_kind act_kind);
velri_tensor velri_b_add(velri_builder *b, velri_tensor a, velri_tensor b_in);
velri_tensor velri_b_add_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in);
velri_tensor velri_b_mul(velri_builder *b, velri_tensor a, velri_tensor b_in);
velri_tensor velri_b_mul_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in);
velri_tensor velri_b_scale_inplace(velri_builder *b, velri_tensor x, float scale);
velri_tensor velri_b_copy_last_row(velri_builder *b, velri_tensor x);

/* ---- Semantic Region Emitters (Canonical Pure-MatOp Subgraphs + Region Tags) ---- */

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim_k;     /* Key/query dim d_k (1..VELRI_ATTN_MAX_HEAD_DIM) */
    uint32_t head_dim_v;     /* Value/output dim d_v (0 => head_dim_k) */
    uint32_t sliding_window;
    uint32_t max_ctx;        /* Logical max_ctx when ring_kv==true (0 => cache_len) */
    float scale;             /* 0.0f => 1.0f / sqrt(head_dim_k) */
    bool causal;
    bool ring_kv;               /* True => KV cache is a ring buffer indexed mod cache_len */
    bool inplace_q;             /* Write output in-place into `q` when head_dim_k == head_dim_v */
    uint32_t sparse_block_size; /* 0 => dense; >0 => sparse block size B */
    bool sparse_keep_tail;      /* True => keep incomplete trailing positions [(lim/B)*B .. lim) */
} velri_sdpa_params;

/* Emit the canonical SDPA subgraph (SLICE_WRITE + BMM SEQ_NT + optional MASK + SOFTMAX +
 * BMM SEQ_NN) wrapped in a semantic `VELRI_REGION_SDPA` tag. */
velri_tensor velri_region_sdpa(velri_builder *b, velri_tensor q, velri_tensor k_in,
                               velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                               const velri_sdpa_params *params);

/* Emit sparse-block SDPA (`params->sparse_block_size > 0`, `sparse_blocks [T, K_blocks]` I32).
 * When `lim <= K_blocks * sparse_block_size`, the sparse budget is saturated and dense attention runs. */
velri_tensor velri_region_sdpa_sparse(velri_builder *b, velri_tensor q, velri_tensor k_in,
                                      velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                                      velri_tensor sparse_blocks, const velri_sdpa_params *params);

typedef struct {
    float eps;
    bool unit_offset;
    bool quantize_out; /* True => also emit trailing F32->I8 QUANTIZE_ROW epilogue */
} velri_add_rmsnorm_params;

/* Emit in-place residual add (`residual += delta`) -> RMSNorm -> optional F32->I8 QUANTIZE_ROW,
 * wrapped in `VELRI_REGION_ADD_RMSNORM`. Updates `residual` in place (and writes the updated
 * residual handle with merged `is_seq_dynamic` into optional `out_residual`), returns the
 * normalized F32 tensor, and when `params->quantize_out` is true writes quantized I8 + F32 row
 * scales into `out_q` and `out_scale` (both required non-null). */
velri_tensor velri_region_add_rmsnorm(velri_builder *b, velri_tensor residual, velri_tensor delta,
                                      velri_tensor weight_or_none,
                                      const velri_add_rmsnorm_params *params,
                                      velri_tensor *out_residual, velri_tensor *out_q,
                                      velri_tensor *out_scale);

typedef struct {
    bool is_layernorm; /* False => RMSNORM, true => LAYERNORM */
    float eps;
    bool unit_offset;  /* RMSNORM only (must be false when is_layernorm is true) */
    bool inplace;      /* Reuse `x` for normalized F32 output when on compute_dev */
} velri_norm_quant_params;

/* Emit RMSNorm or LayerNorm -> F32->I8 QUANTIZE_ROW, wrapped in `VELRI_REGION_NORM_QUANT`.
 * Returns normalized F32 and writes quantized I8 + F32 row scales into `out_q` and `out_scale`. */
velri_tensor velri_region_norm_quant(velri_builder *b, velri_tensor x,
                                     velri_tensor weight_or_none, velri_tensor bias_or_none,
                                     const velri_norm_quant_params *params,
                                     velri_tensor *out_q, velri_tensor *out_scale);

typedef struct {
    velri_act_kind act_kind;
    float clamp_limit; /* 0.0f => unclamped; > 0 => symmetric [-limit, +limit] on gate & up */
    bool inplace_gate; /* Reuse `gate` for F32 output when on compute_dev */
    bool quantize_out; /* True => also emit trailing F32->I8 QUANTIZE_ROW epilogue */
} velri_gated_act_params;

/* Emit gated activation (`act(clamp(gate)) * clamp(up)`) -> optional F32->I8 QUANTIZE_ROW,
 * wrapped in `VELRI_REGION_GATED_ACT`. Returns activated F32 and when `params->quantize_out` is
 * true writes quantized I8 + F32 row scales into `out_q` and `out_scale`. */
velri_tensor velri_region_gated_act(velri_builder *b, velri_tensor gate, velri_tensor up,
                                    const velri_gated_act_params *params,
                                    velri_tensor *out_q, velri_tensor *out_scale);

typedef struct {
    velri_tensor w;
    velri_tensor bias_or_none;
    velri_tensor w_scale_or_none;
} velri_linear_proj_arg;

/* Emit 2 or 3 parallel LINEAR projections sharing `x` (and optional `x_scale_or_none`),
 * wrapped in `VELRI_REGION_MULTI_LINEAR`. Writes outputs into `out_ys[0..num_projs-1]`. */
bool velri_region_multi_linear(velri_builder *b, velri_tensor x, velri_tensor x_scale_or_none,
                               const velri_linear_proj_arg *projs, uint32_t num_projs,
                               velri_tensor *out_ys);

typedef struct {
    size_t rotary_dim;
    size_t pos_offset;
    velri_rope_mode mode;
    bool inplace;   /* Reuse `q`/`k` storages when on compute_dev */
    bool freq_mode; /* True => on-the-fly frequency mode ([2, half] + [1, 2]) */
} velri_rope_qk_params;

/* Emit RoPE(Q) + RoPE(K) sharing `cos_tbl`/`sin_tbl`, wrapped in `VELRI_REGION_ROPE_QK`.
 * `q` and `k` are 3D `[T, heads, head_dim]` F32 views; writes outputs to `out_q`/`out_k`. */
bool velri_region_rope_qk(velri_builder *b, velri_tensor q, velri_tensor k,
                          velri_tensor cos_tbl, velri_tensor sin_tbl,
                          const velri_rope_qk_params *params, velri_tensor *out_q,
                          velri_tensor *out_k);

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    bool has_rope;
    size_t rotary_dim;
    size_t pos_offset;
    velri_rope_mode rope_mode;
    bool freq_mode; /* True => on-the-fly frequency mode ([2, half] + [1, 2]) */
} velri_qkv_proj_params;

/* Emit Q/K/V projections (+ optional in-place RoPE on Q and K when `params->has_rope`),
 * wrapped in `VELRI_REGION_QKV_PROJ`. When `has_rope` is true, also wraps inner
 * `VELRI_REGION_MULTI_LINEAR` + `VELRI_REGION_ROPE_QK` for hierarchical fallback. */
bool velri_region_qkv_proj(velri_builder *b, velri_tensor x, velri_tensor x_scale_or_none,
                           const velri_linear_proj_arg projs[3], velri_tensor cos_or_none,
                           velri_tensor sin_or_none, const velri_qkv_proj_params *params,
                           velri_tensor *out_q, velri_tensor *out_k, velri_tensor *out_v);

typedef struct {
    velri_act_kind act_kind;
    float clamp_limit;
    bool quantize_out;
} velri_gated_mlp_params;

/* Emit Gate + Up projections (inner `VELRI_REGION_MULTI_LINEAR`) + gated activation
 * (inner `VELRI_REGION_GATED_ACT`), wrapped in outer `VELRI_REGION_GATED_MLP`. */
velri_tensor velri_region_gated_mlp(velri_builder *b, velri_tensor x,
                                    velri_tensor x_scale_or_none,
                                    const velri_linear_proj_arg *gate_proj,
                                    const velri_linear_proj_arg *up_proj,
                                    const velri_gated_mlp_params *params,
                                    velri_tensor *out_q, velri_tensor *out_scale);

/* Emit `tmp = LINEAR(x, w, ...)` + in-place `residual += tmp`, wrapped in
 * `VELRI_REGION_LINEAR_RESIDUAL`. Updates `residual` in place and returns it. */
velri_tensor velri_region_linear_residual(velri_builder *b, velri_tensor x,
                                          velri_tensor x_scale_or_none,
                                          const velri_linear_proj_arg *proj,
                                          velri_tensor residual);

typedef struct {
    uint32_t num_streams;   /* Number of parallel streams G >= 1 */
    float eps;              /* Grouped RMSNorm epsilon (> 0) */
    bool unit_offset;       /* Grouped RMSNorm weight unit_offset */
    float down_scale;       /* Pre-SiLU scale on w_down @ xn (e.g. 1/G) */
    float inject_in_scale;  /* Pre-sigmoid scale on w_inject @ xn (e.g. 1/G) */
    float inject_out_scale; /* Post-sigmoid scale on inject gate (e.g. 2.0f) */
    bool has_inject;        /* True => also compute out_inject from w_inject_or_none */
} velri_stream_mix_params;

/* Emit grouped RMSNorm + low-rank gated stream mean + optional residual injection gate,
 * wrapped in `VELRI_REGION_STREAM_MIX`. Returns `[T, D]` F32 mixed stream output and
 * writes optional `[T, G]` F32 injection weights into `out_inject_or_null`. */
velri_tensor velri_region_stream_mix(velri_builder *b, velri_tensor x, velri_tensor norm_w,
                                     velri_tensor w_down, velri_tensor w_up,
                                     velri_tensor w_inject_or_none,
                                     const velri_stream_mix_params *params,
                                     velri_tensor *out_inject_or_null);

/* Emit multi-stream residual combine:
 * `out_streams[t, g*D + d] = res_streams[t, g*D + d] + inject[t, g] * block_out[t, d]`,
 * wrapped in `VELRI_REGION_STREAM_COMBINE`. Updates `res_streams` in place for `T > 1` or
 * `STATE` storage; allocates a fresh out-of-place scratch tensor for `T == 1` on non-`STATE`
 * storage so backends can fuse combine + downstream norm/mix without cross-WG races. Always
 * returns the updated streams tensor. */
velri_tensor velri_region_stream_combine(velri_builder *b, velri_tensor res_streams,
                                         velri_tensor block_out, velri_tensor inject,
                                         uint32_t num_streams);

/* Emit recurrent gate projections:
 *   `beta[t, h] = sigmoid(dot(x[t], w_b[h]))`
 *   `g[t, h]    = -exp(a_log[h]) * softplus(dot(x[t], w_a[h]) + dt_bias[h])`
 * wrapped in `VELRI_REGION_RECURRENT_GATE`. `dt_bias` and `a_log` may be 1D `[H]` or 3D `[1, 1, H]`. */
bool velri_region_recurrent_gate(velri_builder *b, velri_tensor x, velri_tensor w_b,
                                 velri_tensor w_a, velri_tensor dt_bias, velri_tensor a_log,
                                 velri_tensor *out_beta, velri_tensor *out_g);

/* Emit depthwise causal 1D convolution with optional persistent state + fused activation,
 * wrapped in `VELRI_REGION_CONV1D_ACT`. Updates `state_or_none` in place when valid. */
velri_tensor velri_region_conv1d_act(velri_builder *b, velri_tensor x, velri_tensor w,
                                     velri_tensor state_or_none, uint32_t kernel_size,
                                     uint32_t dilation, velri_act_kind act_kind);

typedef struct {
    uint32_t num_groups;     /* Number of normalized groups/heads G >= 1 */
    float eps;               /* Per-group RMSNorm epsilon (> 0) */
    bool unit_offset;        /* RMSNorm weight unit_offset */
    velri_act_kind act_kind; /* Gate activation applied to z */
    bool inplace_x;          /* Reuse `x` storage for output when on compute_dev */
} velri_gated_rmsnorm_params;

/* Emit per-group RMSNorm on `x [T, G*D]` with optional `weight_or_none [D]` multiplied by
 * `act(z [T, G*D])`, wrapped in `VELRI_REGION_GATED_RMSNORM`. */
velri_tensor velri_region_gated_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor z,
                                        velri_tensor weight_or_none,
                                        const velri_gated_rmsnorm_params *params);

typedef struct {
    uint32_t n_heads;      /* Indexer query heads (>= 1) */
    uint32_t head_dim;     /* Indexer head dim (>= 1) */
    uint32_t k;            /* Top-K blocks to select (>= 1) */
    uint32_t kv_block_div; /* Compression ratio (>= 1) */
    uint32_t max_ctx;      /* Logical max_ctx (0 => k_pool.dims[0] * kv_block_div) */
    float scale;           /* Dot-product scale (0.0f => 1.0f / sqrtf(head_dim)) */
    float out_scale;       /* Mean scale (0.0f => 1.0f / n_heads) */
    bool kv_causal;        /* Per-token causal active block limit */
} velri_sparse_index_topk_params;

/* Emit streaming sparse indexer scoring (`BMM_SEQ_NT + ReLU + AXIS_MEAN_G + TOPK`) over
 * `q [T, n_heads * head_dim]` F32 and `k_pool [max_blocks, 1, head_dim]` F32/F16, wrapped in
 * `VELRI_REGION_SPARSE_INDEX_TOPK`. Outputs `[T, k]` I32 indices and `[T, k]` F32 values. */
bool velri_region_sparse_index_topk(velri_builder *b, velri_tensor q, velri_tensor k_pool,
                                    const velri_sparse_index_topk_params *params,
                                    velri_tensor *out_indices, velri_tensor *out_values);

#endif /* VELRI_LIB_BUILDER_H */
