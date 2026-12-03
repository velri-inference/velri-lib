#ifndef VELRI_PLAN_INTERNAL_H
#define VELRI_PLAN_INTERNAL_H

#include "core_internal.h"

/*
 * Private planner declarations shared across `src/plan/{planner,arenas,lowering,schedule}.c`.
 */

typedef struct {
    velri_plan *plan;
    uint32_t storage_cap;
    uint32_t step_cap;
} velri_plan_builder;

/* `src/plan/arenas.c` */
size_t velri_plan_effective_align(const velri_context *ctx, velri_device_id d, size_t req_align);
size_t velri_plan_device_hard_limit(const velri_device_caps *caps);
velri_status velri_plan_pack_weight_slabs(velri_plan *plan, bool allocate_slabs);
velri_status velri_plan_bind_shared_weights(velri_plan *plan, velri_plan *owner);
velri_status velri_plan_propagate_shared_weight_uva(velri_plan *plan, velri_plan *owner);
velri_status velri_plan_pack_state_and_io(velri_plan *plan);
void velri_plan_output_readback(velri_plan *plan);
void velri_plan_compute_memory_report(velri_plan *plan);
velri_status velri_plan_build_hot_tables(velri_plan *plan);

/* `src/plan/lowering.c` */
velri_status velri_plan_lower_graph(velri_plan_builder *pb, const velri_graph *graph,
                                    bool allow_host_fallback);

/* `src/plan/schedule.c` */
velri_status velri_plan_pack_scratch_arenas(velri_plan *plan);
velri_status velri_plan_analyze_dag(velri_plan *plan);

#endif /* VELRI_PLAN_INTERNAL_H */
