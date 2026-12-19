#ifndef VELRI_LIB_GRAPH_H
#define VELRI_LIB_GRAPH_H

#include "velri_lib/backend.h"

/*
 * Device-agnostic Operation Graph, Memory/Placement Planner, Prepared Launch Plan,
 * and Independent Execution Slots (`velri-lib/docs/EN/architecture.md §4` & `execution.md`).
 *
 * Ownership & Lifecycle:
 *   1. Build a `velri_graph` (storages, zero-copy views, op nodes).
 *   2. `velri_plan_prepare(ctx, graph, &opts, &plan)` validates everything, checks backend
 *      capabilities (no silent CPU fallback), caches cross-device transfers, packs scratch
 *      arenas by liveness, allocates shared `VELRI_STORAGE_WEIGHT` device buffers, and
 *      computes an exact memory report.
 *   3. Bind immutable weights ONCE on the plan (`velri_plan_bind_weight_host`). All
 *      `velri_slot`s created from the plan share weights read-only with zero duplication.
 *   4. Create independent `velri_slot`s, bind per-slot INPUT/OUTPUT/STATE buffers via
 *      `velri_slot_bind_host`, and call `velri_slot_run` (0 B hot-path allocations).
 *      `VELRI_STORAGE_STATE` remains resident on its device across steps; use
 *      `velri_slot_sync_state_from_host` / `velri_slot_sync_state_to_host` explicitly.
 */

typedef struct velri_graph velri_graph;
typedef struct velri_plan velri_plan;
typedef struct velri_slot velri_slot;

/* ---- Operation Graph Builder ---- */

velri_status velri_graph_create(velri_graph **out_graph);
void velri_graph_destroy(velri_graph *graph);

velri_status velri_graph_add_storage(velri_graph *graph, const velri_storage_desc *desc,
                                     velri_storage_id *out_id);
/* Mark a late-bound INPUT before preparation. Ordinary inputs never split batches. */
velri_status velri_graph_stream_input(velri_graph *graph, velri_storage_id id);
velri_status velri_graph_add_view(velri_graph *graph, const velri_tensor_view *view,
                                  velri_view_id *out_id);
velri_status velri_graph_add_op(velri_graph *graph, const velri_op_desc *op,
                                velri_device_id device_id, velri_node_id *out_node_id);
velri_status velri_graph_add_region(velri_graph *graph, const velri_graph_region *region);

uint32_t velri_graph_storage_count(const velri_graph *graph);
uint32_t velri_graph_view_count(const velri_graph *graph);
uint32_t velri_graph_node_count(const velri_graph *graph);
uint32_t velri_graph_region_count(const velri_graph *graph);

/* ---- Plan Preparation & Memory Budget Report ---- */

enum { VELRI_MAX_REPORT_DEVICES = 16 };

typedef struct {
    velri_device_id device_id;
    bool is_uma;
    size_t weight_bytes;           /* Shared once per plan across all slots */
    size_t input_output_bytes;     /* Per-slot external input/output storage */
    size_t state_bytes;            /* Per-slot persistent state (KV, GDN, conv) */
    size_t scratch_unpacked_bytes; /* Sum of declared scratch storages on this device */
    size_t scratch_packed_bytes;   /* Actual liveness-packed scratch arena per slot */
    size_t allocator_overhead_bytes; /* Arena padding and optional backend output staging. */
    size_t state_overhead_bytes;   /* STATE arena alignment subset of `allocator_overhead_bytes` */
} velri_device_memory_report;

typedef struct {
    uint32_t num_devices;
    velri_device_memory_report devices[VELRI_MAX_REPORT_DEVICES];
    size_t ram_staging_bytes;   /* Host RAM staging buffer budget for cross-backend transfers */
    uint32_t num_ram_transfers; /* Count of explicit cross-device RAM transfers in launch plan */
    size_t total_physical_bytes;
} velri_memory_report;

typedef struct {
    bool allow_host_fallback;       /* Default false: unsupported op on chosen device returns UNSUPPORTED */
    velri_plan *share_weights_from; /* Optional: share immutable WEIGHT slabs & host bindings from
                                     * an existing plan on the same context (0 duplicate weight memory
                                     * across dual prefill/decode plans with matching weight layout). */
} velri_plan_options;

velri_status velri_plan_prepare(velri_context *ctx, const velri_graph *graph,
                                const velri_plan_options *opts, velri_plan **out_plan);
enum {
    /* Pack dedicated immutable matrices at bind time where the owning backend supports it. */
    VELRI_PLAN_PACK_WEIGHTS = 1U,
    /* Lower graph and compute exact memory/placement report with 0 B device allocations. */
    VELRI_PLAN_DRY_RUN = 2U
};

/* Existing prepare() uses flags=0. Shared plans inherit the owner's weight layout. */
velri_status velri_plan_prepare_ex(velri_context *ctx, const velri_graph *graph,
                                   const velri_plan_options *opts, uint32_t flags,
                                   velri_plan **out_plan);
void velri_plan_destroy(velri_plan *plan);

/* Bind immutable host weight data ONCE on the plan (shared read-only across all slots). */
velri_status velri_plan_bind_weight_host(velri_plan *plan, velri_storage_id storage_id,
                                         const void *host_ptr, size_t byte_size);

/* Stream immutable weight bytes into a non-host device storage in disjoint chunks summing to
 * `byte_size` without requiring a full-tensor host buffer (e.g. O_DIRECT disk-order streaming or
 * on-the-fly conversion). Returns `VELRI_ERR_UNSUPPORTED` when the target storage resides in host
 * memory, requires host weight packing, or requires a full-buffer custom-op bind validation
 * snapshot. */
typedef velri_status (*velri_weight_write_fn)(void *write_ctx, size_t dst_offset, const void *data,
                                              size_t bytes);
typedef velri_status (*velri_weight_stream_fn)(void *user_ctx, size_t total_bytes,
                                               velri_weight_write_fn write_chunk, void *write_ctx);

velri_status velri_plan_bind_weight_stream(velri_plan *plan, velri_storage_id storage_id,
                                           size_t byte_size, velri_weight_stream_fn stream_fn,
                                           void *user_ctx);

/* For a packed storage, bind_weight_host copies the entire logical matrix and the caller
 * may release the source after a successful bind. Unpacked CPU weights are borrowed. */
bool velri_plan_weight_is_packed(const velri_plan *plan, velri_storage_id storage_id);

/* True when a host-memory weight was zero-copy imported into an accelerator address space (UVA). */
bool velri_plan_weight_is_uva_imported(const velri_plan *plan, velri_storage_id storage_id);
/* True when the plan still borrows the caller's bound `host_ptr` (false if off-host, packed, or copied). */
bool velri_plan_weight_is_borrowed(const velri_plan *plan, velri_storage_id storage_id);

velri_status velri_plan_memory_report(const velri_plan *plan, velri_memory_report *out_report);
uint32_t velri_plan_launch_step_count(const velri_plan *plan);
/* Count of launch steps representing natively lowered semantic regions (collapsed from MatOps). */
uint32_t velri_plan_region_step_count(const velri_plan *plan);
velri_status velri_plan_barrier_stats(const velri_plan *plan, uint32_t *out_total_ops,
                                      uint32_t *out_elided_barriers);

/* ---- Execution Slots (Independent, Reusable, 0 B Hot-Path Allocation) ---- */

enum {
    /* Skip decode launch-graph capture (e.g. for prefill-only slots in dual-plan engines). */
    VELRI_SLOT_NO_CAPTURE = 1U << 0
};

velri_status velri_slot_create(velri_plan *plan, velri_slot **out_slot);

/* Create an execution slot sharing persistent `VELRI_STORAGE_STATE` arenas with `state_owner`
 * (0 duplicate state memory across dual prefill/decode slots on matching per-device STATE layouts).
 * Slots sharing STATE must not execute concurrently; destruction order is arbitrary (refcounted). */
velri_status velri_slot_create_shared_state(velri_plan *plan, velri_slot *state_owner,
                                            velri_slot **out_slot);

/* Extended slot creation supporting optional `state_owner` (may be nullptr) and `VELRI_SLOT_*` flags. */
velri_status velri_slot_create_ex(velri_plan *plan, velri_slot *state_owner, uint32_t flags,
                                  velri_slot **out_slot);
void velri_slot_destroy(velri_slot *slot);

/* Bind host buffer to per-slot INPUT, OUTPUT, or STATE storage (use plan API for WEIGHT). */
velri_status velri_slot_bind_host(velri_slot *slot, velri_storage_id storage_id, void *host_ptr,
                                  size_t byte_size);

/* Explicit host <-> device synchronization for resident VELRI_STORAGE_STATE buffers. */
velri_status velri_slot_sync_state_from_host(velri_slot *slot, velri_storage_id storage_id);
velri_status velri_slot_sync_state_to_host(velri_slot *slot, velri_storage_id storage_id);
velri_status velri_slot_sync_state_range_from_host(velri_slot *slot, velri_storage_id storage_id,
                                                   size_t byte_offset, size_t byte_size);
velri_status velri_slot_sync_state_range_to_host(velri_slot *slot, velri_storage_id storage_id,
                                                 size_t byte_offset, size_t byte_size);

struct velri_sys_row_table;
/* Bind a stream INPUT to slot-owned host staging filled before its first use.
 * The table and IDs are borrowed; provide rows_per_item IDs per active item
 * (full input if seq_len is absent). All tables on a slot share a reader.
 * Do not reenter the reader in callbacks or rebind these inputs via bind_host.
 * Binding persists across runs. Rebind the same input to change its table/IDs. */
velri_status velri_slot_bind_rows(velri_slot *slot, velri_storage_id id,
                                  struct velri_sys_row_table *table, const int32_t *ids,
                                  size_t rows_per_item);

/* Execute the prepared launch plan synchronously on this slot with 0 B device/heap allocs. */
velri_status velri_slot_run(velri_slot *slot, const velri_step_params *params,
                            velri_cancel_token *cancel);

bool velri_slot_needs_reset(const velri_slot *slot);
velri_status velri_slot_reset(velri_slot *slot);

/* Real count of backend device allocations performed during the last `velri_slot_run`. */
uint64_t velri_slot_last_run_allocs(const velri_slot *slot);

/* Count of persistent captured launch-graph replays executed during the last `velri_slot_run`. */
uint64_t velri_slot_last_run_graph_replays(const velri_slot *slot);

/* Total host <-> device transfer bytes moved during the last `velri_slot_run` (0 on UVA hit). */
uint64_t velri_slot_last_run_transfer_bytes(const velri_slot *slot);
/* Host wall time inside completion waits. Includes device work, not just idle time. */
uint64_t velri_slot_last_run_wait_ns(const velri_slot *slot);

#endif /* VELRI_LIB_GRAPH_H */
