#ifndef VELRI_LIB_EXT_OP_H
#define VELRI_LIB_EXT_OP_H

#include "velri_lib/types.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Generic External / Custom Operation Plugin ABI for Velri-lib.
 *
 * Strictly separates backend-agnostic op registration (`velri_ext_op_desc`) from
 * backend-specific execution providers registered by execution-ABI tag via
 * `velri_context_register_ext_op_provider`.
 *
 * Concrete execution provider ABIs live exclusively in backend-owned public headers
 * installed by each enabled backend brick (e.g. `<velri_lib/backend_cpu_ext.h>`,
 * `<velri_lib/backend_vulkan_ext.h>`), so deleting `src/backend/<name>/` leaves
 * zero broken includes or symbols in core or any other brick.
 */

typedef uint32_t velri_ext_op_id;

#define VELRI_EXT_OP_INVALID_ID ((velri_ext_op_id)0xFFFFFFFFU)

enum {
    VELRI_EXT_OP_MAX_REGISTERED = 64U,
    VELRI_EXT_OP_MAX_PROVIDERS  = 8U,
    VELRI_EXT_PROVIDER_ABI_MAX  = 64U,
    VELRI_EXT_OP_PARAMS_MAX     = 64U,
    VELRI_EXT_OP_NAME_MAX       = 64U,
    VELRI_EXT_BIND_SNAPSHOT_MAX = 4194304U,

    /* `velri_ext_op_desc.flags` */
    VELRI_EXT_OP_FLAG_DYNAMIC_SEQ = 1U << 0
};

struct velri_resolved_op;
struct velri_context;

/* ---- Core Backend-Agnostic External Operation Descriptor ---- */

/* Host pointers passed to `validate_bind` are already offset by `op->inputs[i].byte_offset`
 * with `byte_sizes[i]` set to the remaining bytes from that offset. On non-host devices,
 * only the currently bound input and previously bound inputs in `validate_bind_mask`
 * (<= VELRI_EXT_BIND_SNAPSHOT_MAX bytes, snapshotted by the plan) are non-null. */
typedef struct {
    const struct velri_resolved_op *op;
    const void *host_ptrs[VELRI_OP_MAX_INPUTS];
    size_t byte_sizes[VELRI_OP_MAX_INPUTS];
    uint32_t binding_input_idx; /* Input index currently being bound */
    void *user_data;
} velri_ext_bind_check_ctx;

typedef struct velri_ext_op_desc {
    const char *name; /* Unique plugin operation name (< 64 bytes, copied by value) */
    void *user_data;
    uint32_t flags;               /* Bitmask of VELRI_EXT_OP_FLAG_* */
    uint32_t weight_storage_mask; /* Bit i => inputs[i] MUST have VELRI_STORAGE_WEIGHT */
    uint32_t validate_bind_mask;  /* Subset of weight_storage_mask to snapshot for cross-input validate_bind */

    /* Required structural validator invoked during plan preparation. */
    velri_status (*validate_op)(const struct velri_resolved_op *op, void *user_data);

    /* Optional host weight validator invoked in `velri_plan_bind_weight_host` BEFORE upload. */
    velri_status (*validate_bind)(const velri_ext_bind_check_ctx *ctx);
} velri_ext_op_desc;

/* Register a backend-agnostic custom op on `ctx`, then attach one or more execution providers
 * with `velri_context_register_ext_op_provider`. Re-registering identical descriptors/providers
 * is idempotent and returns `VELRI_OK`. */
velri_status velri_context_register_ext_op(struct velri_context *ctx,
                                           const velri_ext_op_desc *desc,
                                           velri_ext_op_id *out_id);
velri_status velri_context_register_ext_op_provider(struct velri_context *ctx, velri_ext_op_id id,
                                                    const char *provider_abi,
                                                    const void *provider_ptr, size_t provider_size);
velri_status velri_context_find_ext_op(const struct velri_context *ctx, const char *name,
                                       velri_ext_op_id *out_id);
const void *velri_ext_op_find_provider(const velri_ext_op_desc *ext, const char *provider_abi,
                                       size_t *out_size);

#endif /* VELRI_LIB_EXT_OP_H */
