#ifndef VELRI_LIB_BLOCKS_H
#define VELRI_LIB_BLOCKS_H

#include "velri_lib/graph.h"

/*
 * Composable Neural Network Graph Builder, Named Manifest, and Reusable Blocks.
 *
 * Composition hierarchy:
 *   Operations (graph.h) -> Builder & Reusable Blocks (blocks.h)
 *     -> Engine Layer Helpers & Model Architectures (Velri `src/models/`)
 *
 * Design guarantees:
 *   - Zero model-family branches (`if (family == ...)`) and zero engine config/scope hardcoding.
 *   - Automatic named weight & state registration in `velri_manifest` (rejects duplicate names).
 *   - Scope & layer stack with optional `velri_placement_resolve_fn` callback for cascading
 *     per-component/per-layer `(store, compute)` device placement.
 *   - Memory-efficient by default: zero-copy QKV views, in-place activations, residual adds,
 *     and attention outputs, automatic tied-weight sharing, and optional last-row slicing.
 */

enum {
    VELRI_BUILDER_MAX_SCOPE_DEPTH = 8,
    VELRI_BUILDER_MAX_SCOPE_PATH = 256,
    VELRI_MANIFEST_NAME_MAX = 128
};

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

/* ---- Named Weight & State Manifest (populated automatically by blocks) ---- */

typedef struct {
    const char *name;        /* Logical tensor name (e.g. "transformer.wte.weight") */
    const char *source_name; /* Canonical weight name for a replica on another device ("" if canonical) */
    uint64_t logical_id;     /* Deterministic 64-bit ID matching storage_desc.logical_id */
    velri_storage_id storage_id;
    velri_view_id view_id;
    velri_dtype dtype;
    uint32_t rank;
    size_t dims[VELRI_MAX_RANK];
    velri_device_id device_id;
} velri_manifest_entry;

static inline const char *velri_manifest_weight_source(const velri_manifest_entry *entry) {
    if (!entry) {
        return "";
    }
    return (entry->source_name && entry->source_name[0]) ? entry->source_name
                                                         : (entry->name ? entry->name : "");
}

typedef struct {
    velri_storage_id token_ids_in;
    velri_storage_id logits_out;

    velri_manifest_entry *weights;
    uint32_t num_weights;
    uint32_t cap_weights;

    velri_manifest_entry *states;
    uint32_t num_states;
    uint32_t cap_states;

    struct velri_manifest_index *index; /* O(1) hash tables, alias table & string arena. */
} velri_manifest;

void velri_manifest_init(velri_manifest *m);
void velri_manifest_destroy(velri_manifest *m);
/* weights[] lists one binding per source and device. Remote tied names also resolve here. */
const velri_manifest_entry *velri_manifest_find_weight(const velri_manifest *m, const char *name);
const velri_manifest_entry *velri_manifest_find_state(const velri_manifest *m, const char *name);

/* ---- Placement Callback & Opaque Graph Builder ---- */

/* Checked placement resolver: only the requested placement outputs are non-null.
 * A failing resolver aborts the tensor or operation being built and sets the builder error. */
typedef velri_status (*velri_placement_resolve_fn)(
    const char *scope_path, int32_t layer_idx, void *user, velri_device_id *out_store,
    velri_device_id *out_compute);

typedef struct velri_builder velri_builder;

velri_status velri_b_create(velri_graph *graph, velri_manifest *manifest,
                            velri_device_id default_store_dev, velri_device_id default_compute_dev,
                            velri_placement_resolve_fn resolve_fn, void *resolve_user,
                            velri_builder **out_builder);
void velri_b_destroy(velri_builder *b);
bool velri_b_has_manifest(const velri_builder *b);
velri_status velri_b_status(const velri_builder *b);
void velri_b_set_error(velri_builder *b, velri_status err);

void velri_b_push_scope(velri_builder *b, const char *name);
void velri_b_pop_scope(velri_builder *b);
void velri_b_push_layer(velri_builder *b, int32_t layer_idx);
void velri_b_pop_layer(velri_builder *b);
/* Read the current scope's placement, returning defaults when the resolver fails. */
void velri_b_devices(const velri_builder *b, velri_device_id *out_store,
                     velri_device_id *out_compute);
/* Resolve placement for graph construction and retain a failure as the builder's first error. */
velri_status velri_b_resolve_devices(velri_builder *b, velri_device_id *out_store,
                                     velri_device_id *out_compute);

/* ---- Tensor Constructors & Named Registration ---- */

velri_tensor velri_b_weight(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                            const size_t *dims);
velri_tensor velri_b_weight_shared(velri_builder *b, const char *name, velri_dtype dtype,
                                   uint32_t rank, const size_t *dims);
velri_tensor velri_b_weight_tied(velri_builder *b, const char *name, const char *tie_to,
                                 velri_dtype dtype, uint32_t rank, const size_t *dims);
velri_tensor velri_b_input(velri_builder *b, velri_dtype dtype, uint32_t rank, const size_t *dims);
velri_tensor velri_b_output(velri_builder *b, velri_dtype dtype, uint32_t rank,
                            const size_t *dims);
velri_tensor velri_b_state(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                           const size_t *dims);
velri_tensor velri_b_state_ex(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                              const size_t *dims, uint32_t storage_flags);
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

velri_tensor velri_b_embedding(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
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
velri_tensor velri_b_gated_mlp_act(velri_builder *b, velri_tensor gate, velri_tensor up,
                                   velri_act_kind act_kind, float clamp_limit);
velri_tensor velri_b_gated_mlp_act_inplace(velri_builder *b, velri_tensor gate, velri_tensor up,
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

#endif /* VELRI_LIB_BLOCKS_H */
