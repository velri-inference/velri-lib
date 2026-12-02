#ifndef VELRI_BLOCKS_INTERNAL_H
#define VELRI_BLOCKS_INTERNAL_H

#include "ops_internal.h"
#include "util_internal.h"
#include "velri_lib/blocks.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/*
 * Private helpers shared across `velri-lib/src/blocks/` and `velri-lib/src/layers/`.
 * Eliminates duplicated naming, weight registration, dtype promotion, and norm validation.
 */

struct velri_builder {
    velri_graph *graph;
    velri_manifest *manifest; /* Optional; when non-null, named weights/states/IO are recorded */
    velri_status err;

    velri_device_id default_store_dev;
    velri_device_id default_compute_dev;
    velri_placement_resolve_fn resolve_fn;
    void *resolve_user;

    const char *scopes[VELRI_BUILDER_MAX_SCOPE_DEPTH];
    uint32_t scope_depth;
    uint32_t skipped_scope_pushes;
    int32_t current_layer;
    int32_t layer_stack[VELRI_BUILDER_MAX_SCOPE_DEPTH];
    uint32_t layer_depth;
    uint32_t skipped_layer_pushes;
    velri_custom_linear_fn custom_linear_fn;
    void *custom_linear_user;
    velri_custom_gather_fn custom_gather_fn;
    void *custom_gather_user;
};

static inline bool velri_blocks_format_name(velri_builder *b, char out[VELRI_MANIFEST_NAME_MAX],
                                            const char *prefix, const char *sub,
                                            const char *suffix) {
    if (!sub || sub[0] == '\0') {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    const char *suf = suffix ? suffix : "";
    int n = 0;
    if (prefix && prefix[0] != '\0') {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s.%s%s", prefix, sub, suf);
    } else {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s%s", sub, suf);
    }
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return false;
    }
    return true;
}

static inline bool velri_blocks_format_layer_prefix(velri_builder *b,
                                                    char out[VELRI_MANIFEST_NAME_MAX],
                                                    const char *prefix, uint32_t layer_idx) {
    int n = 0;
    if (prefix && prefix[0] != '\0') {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%s.%u", prefix, layer_idx);
    } else {
        n = snprintf(out, VELRI_MANIFEST_NAME_MAX, "%u", layer_idx);
    }
    if (n < 0 || (size_t)n >= VELRI_MANIFEST_NAME_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return false;
    }
    return true;
}

/* Prepared lazily for projections that share the same unmodified activation.
 * For W8A8 weights, QUANTIZE_ROW is deferred until the first non-custom linear
 * consumes the input so `custom_linear_fn` never leaves a dead quantization op. */
typedef struct {
    velri_tensor values;
    velri_tensor scale;
    velri_tensor f32_values;
    velri_dtype target_w_dtype;
    bool quantized;
} velri_projection_input;

velri_projection_input velri_blocks_projection_input(velri_builder *b, velri_tensor x,
                                                     velri_dtype w_dtype);
bool velri_blocks_materialize_projection_input(velri_builder *b, velri_projection_input *input);
velri_tensor velri_blocks_project(velri_builder *b, velri_projection_input *input,
                                  const char *prefix, const char *name, velri_dtype w_dtype,
                                  size_t out_dim, bool bias);
velri_tensor velri_blocks_linear_into(velri_builder *b, velri_projection_input input, velri_tensor w,
                                      velri_tensor bias, velri_tensor weight_scale, velri_tensor out);

/* Shared builder primitives across `builder.c`, `manifest.c`, and `attention.c`. */
velri_tensor velri_blocks_tensor_from_view(const velri_tensor_view *v, velri_view_id vid,
                                           velri_device_id device_id, bool is_seq_dynamic);
velri_tensor velri_blocks_alloc_tensor(velri_builder *b, velri_storage_kind kind,
                                       velri_device_id device_id, velri_dtype dtype, uint32_t rank,
                                       const size_t *dims);
velri_tensor velri_blocks_alloc_tensor_ex(velri_builder *b, velri_storage_kind kind,
                                          velri_device_id device_id, velri_dtype dtype,
                                          uint32_t rank, const size_t *dims, uint32_t flags,
                                          uint64_t logical_id);
bool velri_blocks_emit_op_on(velri_builder *b, const velri_op_desc *op, velri_device_id dev);

static inline velri_op_desc velri_blocks_init_op_desc(velri_op_kind kind, uint32_t num_inputs,
                                                      uint32_t num_outputs) {
    velri_op_desc op;
    memset(&op, 0, sizeof(op));
    op.kind = kind;
    op.num_inputs = num_inputs;
    op.num_outputs = num_outputs;
    for (uint32_t i = 0U; i < VELRI_OP_MAX_INPUTS; ++i) {
        op.inputs[i] = VELRI_INVALID_ID;
    }
    for (uint32_t i = 0U; i < VELRI_OP_MAX_OUTPUTS; ++i) {
        op.outputs[i] = VELRI_INVALID_ID;
    }
    return op;
}

static inline velri_tensor velri_blocks_weight_scale(velri_builder *b, const char *prefix,
                                                      const char *name, const char *suffix,
                                                      velri_tensor weight) {
    if (weight.dtype != VELRI_DTYPE_I8) return VELRI_TENSOR_NONE;
    char scale_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(b, scale_name, prefix, name, suffix)) return VELRI_TENSOR_NONE;
    return velri_b_weight(b, scale_name, VELRI_DTYPE_F32, 1U, weight.dims);
}

/* Central activation/output dtype promotion contract for Linear projections. */
static inline velri_dtype velri_blocks_linear_out_dtype(velri_dtype x_dtype, velri_dtype w_dtype) {
    return (x_dtype == VELRI_DTYPE_F64 && w_dtype == VELRI_DTYPE_F64) ? VELRI_DTYPE_F64
                                                                      : VELRI_DTYPE_F32;
}

static inline bool velri_blocks_validate_norm_spec(velri_builder *b, const velri_norm_spec *norm) {
    if (!norm || !(norm->eps > 0.0f) || !isfinite(norm->eps)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    if (norm->kind != VELRI_NORM_LAYER && norm->kind != VELRI_NORM_RMS) {
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return false;
    }
    if (norm->kind == VELRI_NORM_RMS && norm->has_bias) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    return true;
}

/* Null-safe weight + optional bias registration for linear projections (`<prefix>.<proj>.weight/bias`). */
static inline bool velri_blocks_make_proj_weights(velri_builder *b, const char *prefix,
                                                  const char *proj_name, velri_dtype w_dtype,
                                                  velri_dtype b_dtype, size_t out_dim,
                                                  size_t in_dim, bool has_bias,
                                                  velri_tensor *out_w, velri_tensor *out_b) {
    *out_w = VELRI_TENSOR_NONE;
    if (out_b) {
        *out_b = VELRI_TENSOR_NONE;
    }

    char w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(b, w_name, prefix, proj_name, ".weight")) {
        return false;
    }
    const size_t dim_w[2] = {out_dim, in_dim};
    *out_w = velri_b_weight(b, w_name, w_dtype, 2U, dim_w);
    if (!out_w->valid) {
        return false;
    }

    if (has_bias) {
        if (!out_b) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return false;
        }
        char b_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(b, b_name, prefix, proj_name, ".bias")) {
            return false;
        }
        const size_t dim_b[1] = {out_dim};
        *out_b = velri_b_weight(b, b_name, b_dtype, 1U, dim_b);
        if (!out_b->valid) {
            return false;
        }
    }
    return true;
}

#endif /* VELRI_BLOCKS_INTERNAL_H */
