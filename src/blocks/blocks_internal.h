#ifndef VELRI_BLOCKS_INTERNAL_H
#define VELRI_BLOCKS_INTERNAL_H

#include "ops_internal.h"
#include "util_internal.h"
#include "velri_lib/blocks.h"

#include <math.h>
#include <string.h>

/*
 * Private helpers shared across `velri-lib/src/blocks/` and `velri-lib/src/graph/regions.c`.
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
};

/* Shared builder primitives across `builder.c`, `manifest.c`, and `regions.c`. */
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

/* Central activation/output dtype promotion contract for Linear projections. */
static inline velri_dtype velri_blocks_linear_out_dtype(velri_dtype x_dtype, velri_dtype w_dtype) {
    return (x_dtype == VELRI_DTYPE_F64 && w_dtype == VELRI_DTYPE_F64) ? VELRI_DTYPE_F64
                                                                      : VELRI_DTYPE_F32;
}

#endif /* VELRI_BLOCKS_INTERNAL_H */
