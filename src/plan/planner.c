#include "plan_internal.h"
#include <string.h>

/*
 * Memory/Placement Planner & Launch-Graph Preparation Orchestrator.
 *
 * Delegates coherence & region lowering to `lowering.c`, weight packing to `weight_packing.c`,
 * dynamic BFD slab packing & hot-table construction to `arenas.c`, and scratch/DAG analysis to
 * `schedule.c`. Graph lowering executes BEFORE any GPU slab allocation so invalid/unsupported
 * graphs fail with 0 B device allocations.
 */

static velri_status init_user_storages(velri_plan_builder *pb, const velri_graph *graph,
                                       bool allocate_weight_bindings) {
    velri_plan *plan = pb->plan;
    if (graph->num_storages == 0U) {
        return VELRI_OK;
    }

    void *buf = nullptr;
    if (!velri_vec_ensure(plan->storages, &buf, &pb->storage_cap, 0U, graph->num_storages,
                          sizeof(velri_plan_storage))) {
        return VELRI_ERR_NOMEM;
    }
    plan->storages = (velri_plan_storage *)buf;

    if (allocate_weight_bindings) {
        plan->weight_bindings = (velri_plan_weight_binding *)calloc(
            graph->num_storages, sizeof(*plan->weight_bindings));
        if (!plan->weight_bindings) {
            return VELRI_ERR_NOMEM;
        }
    }

    for (uint32_t i = 0U; i < graph->num_storages; ++i) {
        const velri_storage_desc *sd = &graph->storages[i];
        velri_plan_storage *ps = &plan->storages[i];
        memset(ps, 0, sizeof(*ps));
        ps->kind = sd->kind;
        ps->dtype = sd->dtype;
        ps->device_id = sd->device_id;
        ps->byte_size = sd->byte_size;
        ps->align = sd->align;
        ps->flags = sd->flags;
        ps->logical_id = sd->logical_id;
        ps->uva_peer_dev = VELRI_INVALID_ID;
    }
    plan->num_storages = graph->num_storages;
    return VELRI_OK;
}

velri_status velri_plan_prepare(velri_context *ctx, const velri_graph *graph,
                                const velri_plan_options *opts, velri_plan **out_plan) {
    return velri_plan_prepare_ex(ctx, graph, opts, 0U, out_plan);
}

velri_status velri_plan_prepare_ex(velri_context *ctx, const velri_graph *graph,
                                   const velri_plan_options *opts, uint32_t flags,
                                   velri_plan **out_plan) {
    if (!ctx || !graph || !out_plan) {
        return VELRI_ERR_INVALID;
    }
    *out_plan = nullptr;
    if ((flags & ~((uint32_t)VELRI_PLAN_PACK_WEIGHTS | (uint32_t)VELRI_PLAN_DRY_RUN)) != 0U) {
        return VELRI_ERR_INVALID;
    }

    bool allow_host_fallback = opts ? opts->allow_host_fallback : false;
    bool dry_run = (flags & VELRI_PLAN_DRY_RUN) != 0U;
    velri_plan *share_owner = nullptr;
    if (opts && opts->share_weights_from) {
        share_owner = opts->share_weights_from->weight_owner ? opts->share_weights_from->weight_owner
                                                             : opts->share_weights_from;
        if (share_owner->ctx != ctx || (share_owner->dry_run && !dry_run)) {
            return VELRI_ERR_INVALID;
        }
    }

    for (uint32_t i = 0U; i < graph->num_storages; ++i) {
        if (graph->storages[i].device_id >= ctx->num_devices) {
            return VELRI_ERR_NOT_FOUND;
        }
    }

    velri_plan *plan = (velri_plan *)calloc(1U, sizeof(*plan));
    if (!plan) {
        return VELRI_ERR_NOMEM;
    }
    atomic_init(&plan->refcount, 1U);
    velri_context_retain(ctx);
    plan->ctx = ctx;
    plan->dry_run = dry_run;
    plan->num_user_storages = graph->num_storages;

    velri_plan_builder pb = {.plan = plan, .storage_cap = 0U, .step_cap = 0U};

    velri_status st = init_user_storages(&pb, graph, share_owner == nullptr);
    /* Lower graph BEFORE allocating GPU weight slabs so invalid/unsupported graphs fail with 0 B allocs. */
    if (st == VELRI_OK) {
        st = velri_plan_lower_graph(&pb, graph, allow_host_fallback);
    }
    if (st == VELRI_OK) {
        st = velri_plan_pack_weight_slabs(plan, !dry_run && share_owner == nullptr);
    }
    if (st == VELRI_OK && share_owner != nullptr) {
        st = velri_plan_bind_shared_weights(plan, share_owner);
    }
    if (st == VELRI_OK) {
        st = velri_plan_pack_state_and_io(plan);
    }

    bool inspect_weights = share_owner ? share_owner->has_packed_weights
                                       : ((flags & VELRI_PLAN_PACK_WEIGHTS) != 0U);
    if (st == VELRI_OK && inspect_weights) {
        st = velri_plan_prepare_host_weights(plan);
    }
    if (st == VELRI_OK) {
        st = velri_plan_pack_scratch_arenas(plan);
    }
    if (st == VELRI_OK) {
        st = velri_plan_analyze_dag(plan);
    }
    if (st == VELRI_OK) {
        st = velri_plan_build_hot_tables(plan);
    }
    if (st == VELRI_OK && share_owner != nullptr) {
        st = velri_plan_propagate_shared_weight_uva(plan, share_owner);
    }
    if (st != VELRI_OK) {
        velri_plan_release(plan);
        return st;
    }

    velri_plan_output_readback(plan);
    velri_plan_compute_memory_report(plan);
    *out_plan = plan;
    return VELRI_OK;
}

void velri_plan_retain(velri_plan *plan) {
    if (plan) {
        velri_ref_inc(&plan->refcount);
    }
}

void velri_plan_release(velri_plan *plan) {
    if (!plan || !velri_ref_dec(&plan->refcount)) {
        return;
    }
    if (plan->ctx) {
        if (plan->steps) {
            for (uint32_t i = 0U; i < plan->num_steps; ++i) {
                velri_launch_step *step = &plan->steps[i];
                if (step->kind == VELRI_STEP_OP && step->u.op.prepared) {
                    velri_device_entry *de = &plan->ctx->devices[step->u.op.device_id];
                    if (de->vt->destroy_prepared_op) {
                        de->vt->destroy_prepared_op(de->dev, step->u.op.prepared);
                    }
                }
            }
        }
        if (!plan->weight_owner) {
            for (uint32_t i = 0U; plan->weight_bindings && i < plan->num_user_storages; ++i) {
                free(plan->weight_bindings[i].bind_snapshot);
                plan->weight_bindings[i].bind_snapshot = nullptr;
                void *packed = plan->weight_bindings[i].packed_mem;
                if (packed) {
                    velri_device_entry *de = &plan->ctx->devices[plan->storages[i].device_id];
                    de->vt->free(de->dev, packed);
                }
                for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
                    if (plan->weight_bindings[i].uva_handles[d]) {
                        velri_device_entry *ude = &plan->ctx->devices[d];
                        ude->vt->free(ude->dev, plan->weight_bindings[i].uva_handles[d]);
                        plan->weight_bindings[i].uva_handles[d] = nullptr;
                    }
                }
                velri_os_aligned_free(plan->weight_bindings[i].promoted_host_mem);
                plan->weight_bindings[i].promoted_host_mem = nullptr;
            }
            for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
                velri_device_entry *de = &plan->ctx->devices[d];
                velri_slab_list *wsl = &plan->weight_slabs[d];
                for (uint32_t s = 0U; s < wsl->count; ++s) {
                    if (wsl->entries[s].handle) {
                        de->vt->free(de->dev, wsl->entries[s].handle);
                    }
                }
            }
        }
        for (uint32_t d = 0U; d < plan->ctx->num_devices; ++d) {
            velri_slab_list_free_meta(&plan->weight_slabs[d]);
            velri_slab_list_free_meta(&plan->state_slabs[d]);
        }
        if (plan->weight_owner) {
            velri_plan_release(plan->weight_owner);
        }
        velri_context_release(plan->ctx);
    }
    free(plan->input_sids);
    free(plan->output_sids);
    free(plan->state_sids);
    free(plan->custom_bind_offsets);
    free(plan->custom_bind_refs);
    free(plan->weight_needs_snapshot);
    free(plan->weight_peer_sid);
    free(plan->weight_bindings);
    free(plan->steps);
    free(plan->storages);
    free(plan);
}

void velri_plan_destroy(velri_plan *plan) { velri_plan_release(plan); }

velri_status velri_plan_memory_report(const velri_plan *plan, velri_memory_report *out_report) {
    if (!plan || !out_report) {
        return VELRI_ERR_INVALID;
    }
    *out_report = plan->report;
    return VELRI_OK;
}

uint32_t velri_plan_launch_step_count(const velri_plan *plan) {
    return plan ? plan->num_steps : 0U;
}

uint32_t velri_plan_region_step_count(const velri_plan *plan) {
    if (!plan) {
        return 0U;
    }
    uint32_t n = 0U;
    for (uint32_t i = 0U; i < plan->num_steps; ++i) {
        if (plan->steps[i].kind == VELRI_STEP_OP && plan->steps[i].u.op.is_region) {
            n++;
        }
    }
    return n;
}

velri_status velri_plan_barrier_stats(const velri_plan *plan, uint32_t *out_total_ops,
                                      uint32_t *out_elided_barriers) {
    if (!plan) {
        return VELRI_ERR_INVALID;
    }
    if (out_total_ops) {
        *out_total_ops = plan->dag_total_ops;
    }
    if (out_elided_barriers) {
        *out_elided_barriers = plan->dag_elided_barriers;
    }
    return VELRI_OK;
}
