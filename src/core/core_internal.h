#ifndef VELRI_CORE_INTERNAL_H
#define VELRI_CORE_INTERNAL_H

#include "ops_internal.h"
#include "os.h"
#include "util_internal.h"
#include "velri_lib/graph.h"

/*
 * Core Runtime, Graph, Plan, and Slot Internal Data Structures.
 * Zero concrete backend symbols or side-tables live here: built-in backends are
 * discovered solely through the CMake-generated `k_velri_builtin_backends[]` table.
 */

enum {
    VELRI_MAX_DEVICES = VELRI_MAX_REPORT_DEVICES,
    VELRI_MAX_BACKENDS = 16,
    VELRI_MAX_WEIGHT_SLABS = 64
};

/* Pack non-host weights into slabs up to 512 MiB each (avoids per-tensor device allocations). */
#define VELRI_WEIGHT_SLAB_LIMIT ((size_t)512U * 1024U * 1024U)

typedef enum {
    VELRI_SLOT_ARENA_SCRATCH = 0,
    VELRI_SLOT_ARENA_STATE = 1,
    VELRI_SLOT_ARENA_IO = 2,
    VELRI_SLOT_ARENA_COUNT = 3
} velri_slot_arena_id;

/* ---- Buffer Binding Pointer Helpers (shared by executor & host-memory backends) ---- */

static inline void *velri_binding_ptr(const velri_buffer_binding *b) {
    return (void *)((uint8_t *)b->mem_handle + b->byte_offset);
}

static inline const void *velri_binding_cptr(const velri_buffer_binding *b) {
    return (const void *)((const uint8_t *)b->mem_handle + b->byte_offset);
}

static inline bool velri_binding_range_valid(const velri_buffer_binding *b, size_t bytes) {
    return b && b->mem_handle && b->byte_offset <= b->byte_size &&
           bytes <= b->byte_size - b->byte_offset;
}

/* ---- Internal Tensor-View Predicates (implemented in `src/core/tensor.c`) ---- */

bool velri_tensor_view_overlaps(const velri_tensor_view *a, const velri_tensor_view *b);
bool velri_tensor_view_identical_layout(const velri_tensor_view *a, const velri_tensor_view *b);
bool velri_tensor_view_no_partial_overlap(const velri_tensor_view *in,
                                          const velri_tensor_view *out);
bool velri_tensor_view_covers_storage(const velri_tensor_view *v, size_t storage_bytes);

/* ---- Context & Registered Backends ---- */

typedef const velri_backend_vtable *(*velri_backend_getter)(void);
extern const velri_backend_getter k_velri_builtin_backends[];

typedef struct {
    const velri_backend_vtable *vt;
    velri_backend_device *dev;
    velri_device_caps caps;
} velri_device_entry;

typedef struct {
    char name[VELRI_EXT_OP_NAME_MAX];
    char entry_names[VELRI_EXT_OP_MAX_SHADERS][VELRI_EXT_OP_NAME_MAX];
    velri_ext_spirv_shader shaders[VELRI_EXT_OP_MAX_SHADERS];
    velri_ext_op_desc desc;
} velri_ext_op_entry;

struct velri_context {
    _Atomic uint32_t refcount;
    _Atomic uint64_t total_allocs;
    const velri_backend_vtable *backends[VELRI_MAX_BACKENDS];
    uint32_t num_backends;
    velri_device_entry devices[VELRI_MAX_DEVICES];
    uint32_t num_devices;
    velri_os_mutex *ext_ops_mtx;
    velri_ext_op_entry ext_ops[VELRI_EXT_OP_MAX_REGISTERED];
    _Atomic uint32_t num_ext_ops;
};

const velri_ext_op_desc *velri_context_get_ext_op(const velri_context *ctx, velri_ext_op_id id);

void velri_context_retain(velri_context *ctx);
void velri_context_release(velri_context *ctx);
velri_status velri_device_alloc_tracked(velri_context *ctx, velri_device_id dev_id, size_t bytes,
                                        size_t align, velri_arena_kind kind, void **out_handle);
uint64_t velri_thread_device_allocs(void);

/* ---- Operation Graph ---- */

typedef struct {
    velri_op_desc desc;
    velri_device_id device_id;
} velri_graph_node;

struct velri_graph {
    velri_storage_desc *storages;
    uint32_t num_storages;
    uint32_t cap_storages;

    velri_tensor_view *views;
    uint32_t num_views;
    uint32_t cap_views;

    velri_graph_node *nodes;
    uint32_t num_nodes;
    uint32_t cap_nodes;

    velri_graph_region *regions;
    uint32_t num_regions;
    uint32_t cap_regions;
};

void velri_graph_resolve_node(const velri_graph *graph, const velri_op_desc *op,
                              velri_resolved_op *out);
void velri_graph_resolve_region(const velri_graph *graph, const velri_graph_region *reg,
                                velri_resolved_region *out);

/* ---- Prepared Launch Plan ---- */

typedef enum {
    VELRI_STEP_OP = 0,
    VELRI_STEP_RAM_TRANSFER = 1
} velri_launch_step_kind;

typedef struct {
    velri_storage_kind kind;
    velri_dtype dtype;
    velri_device_id device_id;
    size_t byte_size;
    size_t align;
    velri_arena_kind arena_kind;
    uint32_t slab_idx;
    size_t arena_offset;
    velri_weight_packing packing;
} velri_plan_storage;

typedef struct {
    const void *host_ptr;
    size_t bound_bytes;
    void *packed_mem;
    uint8_t *bind_snapshot;
    size_t bind_snapshot_bytes;
    bool is_bound;
} velri_plan_weight_binding;

typedef struct {
    uint32_t count;
    uint32_t capture_index;
    bool static_t1;
} velri_launch_batch;

typedef struct {
    velri_launch_step_kind kind;
    union {
        struct {
            velri_device_id device_id;
            bool is_region;
            velri_resolved_op resolved;
            velri_resolved_region region;
            velri_prepared_op *prepared;
            uint32_t in_storage_idx[VELRI_OP_MAX_INPUTS];
            uint32_t out_storage_idx[VELRI_OP_MAX_OUTPUTS];
            velri_launch_batch batch;
            bool uses_packed_weight;
            bool no_barrier_before;
        } op;
        struct {
            velri_device_id src_device_id;
            velri_device_id dst_device_id;
            uint32_t src_plan_storage_idx;
            uint32_t dst_plan_storage_idx;
            size_t byte_size;
        } transfer;
    } u;
} velri_launch_step;

struct velri_plan {
    _Atomic uint32_t refcount;
    velri_context *ctx;
    uint32_t num_user_storages;
    velri_plan_storage *storages;
    uint32_t num_storages;

    velri_plan_weight_binding *weight_bindings;
    velri_plan *weight_owner;
    bool has_packed_weights;
    uint32_t *weight_peer_sid;

    void *weight_slabs[VELRI_MAX_DEVICES][VELRI_MAX_WEIGHT_SLABS];
    size_t weight_slab_bytes[VELRI_MAX_DEVICES][VELRI_MAX_WEIGHT_SLABS];
    size_t weight_slab_align[VELRI_MAX_DEVICES][VELRI_MAX_WEIGHT_SLABS];
    uint32_t num_weight_slabs[VELRI_MAX_DEVICES];

    size_t slot_arena_bytes[VELRI_SLOT_ARENA_COUNT][VELRI_MAX_DEVICES];
    size_t slot_arena_align[VELRI_SLOT_ARENA_COUNT][VELRI_MAX_DEVICES];
    size_t ram_staging_bytes;
    velri_io_range readback;

    velri_launch_step *steps;
    uint32_t num_steps;
    uint32_t max_batch_len;
    uint32_t num_capture_batches;
    uint32_t dag_total_ops;
    uint32_t dag_elided_barriers;

    velri_memory_report report;
};

velri_status velri_plan_prepare_host_weights(velri_plan *plan);
velri_status velri_plan_layout_match(const velri_plan *plan, const velri_plan *owner,
                                     velri_storage_kind kind, uint32_t *out_peer_sid);
void velri_plan_retain(velri_plan *plan);
void velri_plan_release(velri_plan *plan);

#endif /* VELRI_CORE_INTERNAL_H */
