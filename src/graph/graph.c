#include "core_internal.h"
#include <string.h>

velri_status velri_graph_create(velri_graph **out_graph) {
    if (!out_graph) {
        return VELRI_ERR_INVALID;
    }
    *out_graph = nullptr;
    velri_graph *g = (velri_graph *)calloc(1U, sizeof(*g));
    if (!g) {
        return VELRI_ERR_NOMEM;
    }
    *out_graph = g;
    return VELRI_OK;
}

void velri_graph_destroy(velri_graph *graph) {
    if (!graph) {
        return;
    }
    free(graph->storages);
    free(graph->views);
    free(graph->nodes);
    free(graph->regions);
    free(graph);
}

static bool valid_storage_kind(velri_storage_kind kind) {
    return kind == VELRI_STORAGE_WEIGHT || kind == VELRI_STORAGE_INPUT ||
           kind == VELRI_STORAGE_OUTPUT || kind == VELRI_STORAGE_STATE ||
           kind == VELRI_STORAGE_SCRATCH;
}

velri_status velri_graph_add_storage(velri_graph *graph, const velri_storage_desc *desc,
                                     velri_storage_id *out_id) {
    if (!graph || !desc || !out_id || desc->byte_size == 0U || !valid_storage_kind(desc->kind)) {
        return VELRI_ERR_INVALID;
    }
    if (velri_dtype_bytes(desc->dtype) == 0U) {
        return VELRI_ERR_INVALID;
    }
    if (desc->align != 0U && !velri_is_pow2(desc->align)) {
        return VELRI_ERR_INVALID;
    }
    if ((desc->flags & ~(uint32_t)VELRI_STORAGE_FLAG_NO_ZERO_INIT) != 0U) {
        return VELRI_ERR_INVALID;
    }

    void *buf = nullptr;
    if (!velri_vec_ensure(graph->storages, &buf, &graph->cap_storages, graph->num_storages, 1U,
                          sizeof(velri_storage_desc))) {
        return VELRI_ERR_NOMEM;
    }
    graph->storages = (velri_storage_desc *)buf;

    uint32_t id = graph->num_storages++;
    graph->storages[id] = *desc;
    if (graph->storages[id].align < 64U) {
        graph->storages[id].align = 64U;
    }
    *out_id = id;
    return VELRI_OK;
}

velri_status velri_graph_add_view(velri_graph *graph, const velri_tensor_view *view,
                                  velri_view_id *out_id) {
    if (!graph || !view || !out_id || view->storage_id >= graph->num_storages) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = velri_tensor_view_validate(view, &graph->storages[view->storage_id]);
    if (st != VELRI_OK) {
        return st;
    }

    void *buf = nullptr;
    if (!velri_vec_ensure(graph->views, &buf, &graph->cap_views, graph->num_views, 1U,
                          sizeof(velri_tensor_view))) {
        return VELRI_ERR_NOMEM;
    }
    graph->views = (velri_tensor_view *)buf;

    uint32_t id = graph->num_views++;
    graph->views[id] = *view;
    *out_id = id;
    return VELRI_OK;
}

static velri_status validate_io_views(const velri_graph *graph, uint32_t num_inputs,
                                      const velri_view_id *inputs, uint32_t num_outputs,
                                      const velri_view_id *outputs) {
    if (num_inputs > VELRI_OP_MAX_INPUTS || num_outputs == 0U ||
        num_outputs > VELRI_OP_MAX_OUTPUTS) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < num_inputs; ++i) {
        velri_view_id vid = inputs[i];
        if (vid != VELRI_INVALID_ID && vid >= graph->num_views) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t o = 0U; o < num_outputs; ++o) {
        velri_view_id vid = outputs[o];
        if (vid >= graph->num_views) {
            return VELRI_ERR_INVALID;
        }
        velri_storage_kind sk = graph->storages[graph->views[vid].storage_id].kind;
        if (sk == VELRI_STORAGE_WEIGHT || sk == VELRI_STORAGE_INPUT) {
            return VELRI_ERR_INVALID;
        }
    }
    return VELRI_OK;
}

static void resolve_io_views(const velri_graph *graph, uint32_t num_inputs,
                             const velri_view_id *in_ids, uint32_t num_outputs,
                             const velri_view_id *out_ids, bool *out_present,
                             velri_tensor_view *out_inputs, velri_tensor_view *out_outputs) {
    for (uint32_t i = 0U; i < num_inputs; ++i) {
        velri_view_id vid = in_ids[i];
        if (vid != VELRI_INVALID_ID) {
            out_present[i] = true;
            out_inputs[i] = graph->views[vid];
        }
    }
    for (uint32_t o = 0U; o < num_outputs; ++o) {
        out_outputs[o] = graph->views[out_ids[o]];
    }
}

void velri_graph_resolve_node(const velri_graph *graph, const velri_op_desc *op,
                              velri_resolved_op *out) {
    memset(out, 0, sizeof(*out));
    out->kind = op->kind;
    out->num_inputs = op->num_inputs;
    out->num_outputs = op->num_outputs;
    out->raw = *op;
    resolve_io_views(graph, op->num_inputs, op->inputs, op->num_outputs, op->outputs,
                     out->input_present, out->inputs, out->outputs);
}

velri_status velri_graph_add_op(velri_graph *graph, const velri_op_desc *op,
                                velri_device_id device_id, velri_node_id *out_node_id) {
    if (!graph || !op) {
        return VELRI_ERR_INVALID;
    }
    velri_status st =
        validate_io_views(graph, op->num_inputs, op->inputs, op->num_outputs, op->outputs);
    if (st != VELRI_OK) {
        return st;
    }

    velri_resolved_op resolved;
    velri_graph_resolve_node(graph, op, &resolved);
    if (resolved.kind == VELRI_OP_CUSTOM) {
        if (resolved.num_inputs == 0U || resolved.num_outputs == 0U ||
            resolved.raw.attr.custom.params_size > VELRI_EXT_OP_PARAMS_MAX ||
            resolved.outputs[0].rank == 0U || resolved.outputs[0].dims[0] == 0U ||
            resolved.outputs[0].dims[0] > (size_t)UINT32_MAX) {
            return VELRI_ERR_INVALID;
        }
        for (uint32_t o = 0U; o < resolved.num_outputs; ++o) {
            for (uint32_t i = 0U; i < resolved.num_inputs; ++i) {
                if (resolved.input_present[i] &&
                    velri_tensor_view_overlaps(&resolved.inputs[i], &resolved.outputs[o])) {
                    return VELRI_ERR_INVALID;
                }
            }
            for (uint32_t o2 = o + 1U; o2 < resolved.num_outputs; ++o2) {
                if (velri_tensor_view_overlaps(&resolved.outputs[o], &resolved.outputs[o2])) {
                    return VELRI_ERR_INVALID;
                }
            }
        }
    } else {
        st = velri_op_validate(&resolved);
        if (st != VELRI_OK) {
            return st;
        }
    }

    void *buf = nullptr;
    if (!velri_vec_ensure(graph->nodes, &buf, &graph->cap_nodes, graph->num_nodes, 1U,
                          sizeof(velri_graph_node))) {
        return VELRI_ERR_NOMEM;
    }
    graph->nodes = (velri_graph_node *)buf;

    uint32_t nid = graph->num_nodes++;
    graph->nodes[nid].desc = *op;
    graph->nodes[nid].device_id = device_id;
    if (out_node_id) {
        *out_node_id = nid;
    }
    return VELRI_OK;
}

void velri_graph_resolve_region(const velri_graph *graph, const velri_graph_region *reg,
                                velri_resolved_region *out) {
    memset(out, 0, sizeof(*out));
    out->kind = reg->kind;
    out->num_inputs = reg->num_inputs;
    out->num_outputs = reg->num_outputs;
    out->raw = *reg;
    resolve_io_views(graph, reg->num_inputs, reg->inputs, reg->num_outputs, reg->outputs,
                     out->input_present, out->inputs, out->outputs);
}

velri_status velri_graph_add_region(velri_graph *graph, const velri_graph_region *region) {
    if (!graph || !region || region->first_node > region->last_node ||
        region->last_node >= graph->num_nodes) {
        return VELRI_ERR_INVALID;
    }
    if (graph->num_regions > 0U &&
        region->first_node <= graph->regions[graph->num_regions - 1U].last_node) {
        return VELRI_ERR_INVALID;
    }
    velri_status st = validate_io_views(graph, region->num_inputs, region->inputs,
                                        region->num_outputs, region->outputs);
    if (st != VELRI_OK) {
        return st;
    }

    velri_resolved_region resolved;
    velri_graph_resolve_region(graph, region, &resolved);
    st = velri_region_validate(&resolved);
    if (st != VELRI_OK) {
        return st;
    }

    /* Validate region encapsulation: every output written by internal nodes that is NOT a
     * region-private scratch buffer must be declared in `region->outputs[]`, and every
     * declared region output must be produced by at least one node in `[first..last]`. */
    for (uint32_t o = 0U; o < resolved.num_outputs; ++o) {
        velri_storage_id out_sid = resolved.outputs[o].storage_id;
        bool produced = false;
        for (uint32_t n = region->first_node; n <= region->last_node && !produced; ++n) {
            const velri_op_desc *nd = &graph->nodes[n].desc;
            for (uint32_t no = 0U; no < nd->num_outputs; ++no) {
                if (graph->views[nd->outputs[no]].storage_id == out_sid) {
                    produced = true;
                    break;
                }
            }
        }
        if (!produced) {
            return VELRI_ERR_INVALID;
        }
    }
    for (uint32_t n = region->first_node; n <= region->last_node; ++n) {
        const velri_op_desc *nd = &graph->nodes[n].desc;
        for (uint32_t no = 0U; no < nd->num_outputs; ++no) {
            velri_storage_id sid = graph->views[nd->outputs[no]].storage_id;
            if (graph->storages[sid].kind == VELRI_STORAGE_SCRATCH) {
                continue;
            }
            bool declared = false;
            for (uint32_t o = 0U; o < resolved.num_outputs; ++o) {
                if (resolved.outputs[o].storage_id == sid) {
                    declared = true;
                    break;
                }
            }
            if (!declared) {
                return VELRI_ERR_INVALID;
            }
        }
    }

    void *buf = nullptr;
    if (!velri_vec_ensure(graph->regions, &buf, &graph->cap_regions, graph->num_regions, 1U,
                          sizeof(velri_graph_region))) {
        return VELRI_ERR_NOMEM;
    }
    graph->regions = (velri_graph_region *)buf;
    graph->regions[graph->num_regions++] = *region;
    return VELRI_OK;
}

uint32_t velri_graph_storage_count(const velri_graph *graph) {
    return graph ? graph->num_storages : 0U;
}

uint32_t velri_graph_view_count(const velri_graph *graph) {
    return graph ? graph->num_views : 0U;
}

uint32_t velri_graph_node_count(const velri_graph *graph) {
    return graph ? graph->num_nodes : 0U;
}

uint32_t velri_graph_region_count(const velri_graph *graph) {
    return graph ? graph->num_regions : 0U;
}
