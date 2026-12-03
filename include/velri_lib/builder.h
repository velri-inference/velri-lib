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
velri_tensor velri_b_subview_2d_rows(velri_builder *b, velri_tensor base, size_t row_offset,
                                     size_t num_rows);
velri_tensor velri_b_subview_1d(velri_builder *b, velri_tensor base, size_t offset, size_t len);
velri_tensor velri_b_reshape_2d_to_3d(velri_builder *b, velri_tensor base, size_t d1, size_t d2);
velri_tensor velri_b_reshape_3d_to_2d(velri_builder *b, velri_tensor base);

/* ---- Primitive Operation Builders ---- */

velri_tensor velri_b_gather(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
                            size_t pos_offset, size_t max_seq_len);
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
velri_tensor velri_b_layernorm(velri_builder *b, velri_tensor x, velri_tensor w,
                               velri_tensor b_opt, float eps);
velri_tensor velri_b_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                             bool unit_offset);
velri_tensor velri_b_rmsnorm_inplace(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                                     bool unit_offset);
velri_tensor velri_b_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                          velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                          velri_rope_mode mode);
velri_tensor velri_b_rope_inplace(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                                  velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                                  velri_rope_mode mode);
velri_tensor velri_b_activation(velri_builder *b, velri_tensor x, velri_act_kind act_kind);
velri_tensor velri_b_activation_inplace(velri_builder *b, velri_tensor x, velri_act_kind act_kind);
velri_tensor velri_b_gated_act_inplace(velri_builder *b, velri_tensor gate, velri_tensor up,
                                       velri_act_kind act_kind, float clamp_limit);
velri_tensor velri_b_add(velri_builder *b, velri_tensor a, velri_tensor b_in);
velri_tensor velri_b_add_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in);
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
    bool ring_kv;            /* True => KV cache is a ring buffer indexed mod cache_len */
    bool inplace_q;          /* Write output in-place into `q` when head_dim_k == head_dim_v */
} velri_sdpa_params;

/* Emit the canonical SDPA subgraph (SLICE_WRITE + BMM SEQ_NT + optional MASK + SOFTMAX +
 * BMM SEQ_NN) wrapped in a semantic `VELRI_REGION_SDPA` tag. */
velri_tensor velri_region_sdpa(velri_builder *b, velri_tensor q, velri_tensor k_in,
                               velri_tensor v_in, velri_tensor k_cache, velri_tensor v_cache,
                               const velri_sdpa_params *params);

typedef struct {
    float eps;
    bool unit_offset;
    bool quantize_out; /* True => also emit trailing F32->I8 QUANTIZE_ROW epilogue */
} velri_add_rmsnorm_params;

/* Emit in-place residual add (`residual += delta`) -> RMSNorm -> optional F32->I8 QUANTIZE_ROW,
 * wrapped in `VELRI_REGION_ADD_RMSNORM`. Updates `residual` in place, returns the normalized F32
 * tensor, and when `params->quantize_out` is true writes quantized I8 + F32 row scales into
 * `out_q` and `out_scale` (both required non-null). */
velri_tensor velri_region_add_rmsnorm(velri_builder *b, velri_tensor residual, velri_tensor delta,
                                      velri_tensor weight_or_none,
                                      const velri_add_rmsnorm_params *params,
                                      velri_tensor *out_q, velri_tensor *out_scale);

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

#endif /* VELRI_LIB_BUILDER_H */
