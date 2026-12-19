#ifndef VELRI_LIB_RUNTIME_INTERNAL_H
#define VELRI_LIB_RUNTIME_INTERNAL_H

#include "core_internal.h"
#include "rows.h"

/*
 * Private runtime declarations shared between `src/runtime/slot_state.c` and `executor.c`.
 */

typedef struct {
    void *host_ptr;
    size_t bound_bytes;
    bool is_bound;
} velri_slot_storage_binding;

/* Refcounted persistent STATE ownership shared across dual prefill/decode slots without pinning
 * the creator slot's SCRATCH, IO, ram_staging, or captured command buffers. */
typedef struct {
    _Atomic uint32_t refcount;
    velri_context *ctx;
    velri_slab_list slabs[VELRI_MAX_DEVICES];
    uint32_t num_state_storages;
    bool *state_initialized; /* [num_state_storages] by canonical (device, order) ordinal */
    bool needs_reset;
    bool state_clean; /* True when zero-init STATE slabs are freshly zeroed */
} velri_state_group;

typedef struct {
    velri_device_id device_id;
    velri_captured_graph *graph;
    const void *readback; /* Snapshot at plan->readback.offset after successful replay and wait. */
} velri_slot_captured_batch;

typedef struct {
    void *handle;
    size_t offset;
    velri_device_id dev;
} velri_peer_uva_entry;

typedef struct {
    uint32_t sid;
    size_t rows_per_item;
} velri_slot_stream;

struct velri_slot {
    velri_slot_stream *streams;
    velri_sys_row_request *reads;
    uint32_t num_streams;
    velri_plan *plan;
    velri_state_group *state_group; /* Retained shared or private STATE slab group */
    uint32_t *state_ordinal;        /* [num_user_storages] -> ordinal in state_group (or UINT32_MAX) */
    void *arenas[VELRI_SLOT_ARENA_COUNT][VELRI_MAX_DEVICES];
    void *ram_staging;
    size_t ram_staging_cap;
    velri_slot_storage_binding *user_bindings;
    uint32_t unbound_io_count;      /* Decremented on first bind of each INPUT/OUTPUT storage */

    /* Pre-allocated batch scratch (sized to plan->max_batch_len => 0 B hot-path allocs). */
    velri_submit_item *batch_items;
    velri_buffer_binding (*batch_in)[VELRI_REGION_MAX_INPUTS];
    velri_buffer_binding (*batch_out)[VELRI_REGION_MAX_OUTPUTS];
    uint32_t batch_cap;

    /* Optional pre-recorded persistent decode launch graphs (captured in velri_slot_create). */
    velri_slot_captured_batch *captured;

    /* Optional zero-copy UVA handles importing a CPU-owned state_group slab for a GPU peer plan. */
    velri_peer_uva_entry *peer_state_uva[VELRI_MAX_DEVICES];
    uint32_t peer_state_uva_counts[VELRI_MAX_DEVICES];

    bool needs_reset;
    uint64_t last_run_allocs;
    uint64_t last_run_graph_replays;
    uint64_t last_run_transfer_bytes;
    uint64_t last_run_wait_ns;
};

/* `src/runtime/executor.c` */
velri_buffer_binding velri_slot_resolve_storage_binding(const velri_slot *slot,
                                                        uint32_t plan_storage_idx,
                                                        size_t view_byte_offset);
velri_buffer_binding velri_slot_resolve_storage_binding_for_dev(const velri_slot *slot,
                                                                uint32_t plan_storage_idx,
                                                                size_t view_byte_offset,
                                                                velri_device_id consumer_dev);
velri_status velri_slot_copy_host_to_storage_range(const velri_slot *slot, uint32_t storage_id,
                                                   size_t byte_offset, const void *src_host,
                                                   size_t byte_size);
velri_status velri_slot_copy_storage_to_host_range(const velri_slot *slot, uint32_t storage_id,
                                                   size_t byte_offset, void *dst_host,
                                                   size_t byte_size);
velri_status velri_slot_copy_host_to_storage(const velri_slot *slot, uint32_t storage_id,
                                             const void *src_host);
velri_status velri_slot_copy_storage_to_host(const velri_slot *slot, uint32_t storage_id,
                                             void *dst_host);
void velri_slot_capture_decode_graphs(velri_slot *slot);

#endif /* VELRI_LIB_RUNTIME_INTERNAL_H */
