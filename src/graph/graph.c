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
    uint32_t allowed = VELRI_STORAGE_FLAG_NO_ZERO_INIT;
    if (desc->kind == VELRI_STORAGE_INPUT) allowed |= VELRI_STORAGE_FLAG_STREAM_INPUT;
    if ((desc->flags & ~allowed) != 0U) {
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

velri_status velri_graph_stream_input(velri_graph *graph, velri_storage_id id) {
    if (!graph || id >= graph->num_storages || graph->storages[id].kind != VELRI_STORAGE_INPUT)
        return VELRI_ERR_INVALID;
    graph->storages[id].flags |= VELRI_STORAGE_FLAG_STREAM_INPUT;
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

static velri_status validate_io_views(const velri_graph *graph, uint32_t max_inputs,
                                      uint32_t max_outputs, uint32_t num_inputs,
                                      const velri_view_id *inputs, uint32_t num_outputs,
                                      const velri_view_id *outputs) {
    if (num_inputs > max_inputs || num_outputs == 0U || num_outputs > max_outputs) {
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
    velri_status st = validate_io_views(graph, VELRI_OP_MAX_INPUTS, VELRI_OP_MAX_OUTPUTS,
                                        op->num_inputs, op->inputs, op->num_outputs, op->outputs);
    if (st != VELRI_OK) {
        return st;
    }

    velri_resolved_op resolved;
    velri_graph_resolve_node(graph, op, &resolved);
    st = (resolved.kind == VELRI_OP_CUSTOM) ? velri_op_validate_custom_layout(&resolved)
                                            : velri_op_validate(&resolved);
    if (st != VELRI_OK) {
        return st;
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
    /* Enforce strict tree nesting (disjoint or strictly nested, never partially overlapping or
     * identical span) and locate the preorder insertion slot (ascending first_node, descending
     * last_node so outer enclosing regions precede their inner children). */
    const velri_node_id a = region->first_node;
    const velri_node_id b = region->last_node;
    uint32_t ins = graph->num_regions;
    for (uint32_t i = 0U; i < graph->num_regions; ++i) {
        const velri_node_id ea = graph->regions[i].first_node;
        const velri_node_id eb = graph->regions[i].last_node;
        const bool disjoint = (b < ea || a > eb);
        const bool r_encloses_e = (a <= ea && eb <= b && (a < ea || eb < b));
        const bool e_encloses_r = (ea <= a && b <= eb && (ea < a || b < eb));
        if (!disjoint && !r_encloses_e && !e_encloses_r) {
            return VELRI_ERR_INVALID;
        }
        if (ins == graph->num_regions && (ea > a || (ea == a && eb < b))) {
            ins = i;
        }
    }
    velri_status st =
        validate_io_views(graph, VELRI_REGION_MAX_INPUTS, VELRI_REGION_MAX_OUTPUTS,
                          region->num_inputs, region->inputs, region->num_outputs, region->outputs);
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
    if (ins < graph->num_regions) {
        memmove(&graph->regions[ins + 1U], &graph->regions[ins],
                (size_t)(graph->num_regions - ins) * sizeof(velri_graph_region));
    }
    graph->regions[ins] = *region;
    graph->num_regions++;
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
