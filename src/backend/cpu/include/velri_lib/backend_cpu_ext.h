#ifndef VELRI_LIB_BACKEND_CPU_EXT_H
#define VELRI_LIB_BACKEND_CPU_EXT_H

#include "velri_lib/ext_op.h"

#include <stddef.h>
#include <stdint.h>

/*
 * CPU / Host-Memory External Operation Execution Provider ABI (`VELRI_EXT_ABI_HOST_V1`).
 *
 * Owned and installed exclusively by the CPU backend brick (`src/backend/cpu/`).
 * Deleting `src/backend/cpu/` removes this header cleanly without affecting core or other bricks.
 */

#define VELRI_EXT_ABI_HOST_V1 "velri.ext.host.v1"

enum {
    /* `velri_ext_host_exec_ctx.host_isa_mask` */
    VELRI_EXT_HOST_ISA_AVX2        = 1U << 0,
    VELRI_EXT_HOST_ISA_AVX512      = 1U << 1,
    VELRI_EXT_HOST_ISA_NEON        = 1U << 2,
    VELRI_EXT_HOST_ISA_AVX512_VNNI = 1U << 3
};

typedef struct {
    const struct velri_resolved_op *op;
    const void *inputs[VELRI_OP_MAX_INPUTS];
    void *outputs[VELRI_OP_MAX_OUTPUTS];
    uint32_t active_rows;
    uint32_t host_isa_mask; /* Bitmask of VELRI_EXT_HOST_ISA_* */
    void *user_data;
} velri_ext_host_exec_ctx;

typedef struct {
    velri_status (*query)(const struct velri_resolved_op *op, void *user_data);
    void (*exec)(const velri_ext_host_exec_ctx *ctx, size_t worker_id, size_t num_workers);
} velri_ext_host_provider_v1;

#endif /* VELRI_LIB_BACKEND_CPU_EXT_H */
