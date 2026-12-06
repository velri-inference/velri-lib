#ifndef VELRI_GRAPH_BUILDER_INTERNAL_H
#define VELRI_GRAPH_BUILDER_INTERNAL_H

#include "ops_internal.h"
#include "util_internal.h"
#include "velri_lib/builder.h"

#include <math.h>
#include <string.h>

/*
 * Private helpers shared across `velri-lib/src/graph/builder.c` and `regions.c`.
 */

struct velri_builder {
    velri_graph *graph;
    velri_status err;

    velri_device_id store_dev;
    velri_device_id compute_dev;
};

/* Shared builder primitives across `builder.c` and `regions.c`. */
velri_tensor velri_b_int_alloc_tensor(velri_builder *b, velri_storage_kind kind,
                                      velri_device_id device_id, velri_dtype dtype, uint32_t rank,
                                      const size_t *dims);
bool velri_b_int_emit_op_on(velri_builder *b, const velri_op_desc *op, velri_device_id dev);

static inline velri_op_desc velri_b_int_init_op_desc(velri_op_kind kind, uint32_t num_inputs,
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

static inline velri_graph_region velri_b_int_init_region_desc(velri_region_kind kind,
                                                              velri_node_id first_node,
                                                              velri_node_id last_node,
                                                              uint32_t num_inputs,
                                                              uint32_t num_outputs,
                                                              bool dynamic_seq) {
    velri_graph_region reg;
    memset(&reg, 0, sizeof(reg));
    reg.kind = kind;
    reg.first_node = first_node;
    reg.last_node = last_node;
    reg.num_inputs = num_inputs;
    reg.num_outputs = num_outputs;
    reg.dynamic_seq = dynamic_seq;
    for (uint32_t i = 0U; i < VELRI_REGION_MAX_INPUTS; ++i) {
        reg.inputs[i] = VELRI_INVALID_ID;
    }
    for (uint32_t o = 0U; o < VELRI_REGION_MAX_OUTPUTS; ++o) {
        reg.outputs[o] = VELRI_INVALID_ID;
    }
    return reg;
}

#endif /* VELRI_GRAPH_BUILDER_INTERNAL_H */
