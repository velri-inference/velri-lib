#ifndef VELRI_TEST_MINIMAL_MATOPS_BACKEND_H
#define VELRI_TEST_MINIMAL_MATOPS_BACKEND_H

#include "velri_lib/backend.h"

/*
 * Minimal Pure-MatOps Reference Backend (Contract v4) for architectural verification:
 *   - Implements ONLY the 15 pure mathematical operations (`velri_op_kind`).
 *   - Sets `prepare_region = nullptr`, `prepare_op = nullptr`, `submit_batch = nullptr`,
 *     `capture_graph = nullptr`, `describe_weight_pack = nullptr`, `pack_weight = nullptr`.
 *   - Proves that 100% of `velri-lib` atomic blocks and layers (including dense/GQA/sliding-window
 *     attention, F16 KV cache, latent weight-absorbed attention, gated/clamped MLP, RoPE, LM head)
 *     execute accurately on a brand-new backend without a single model-specific or fused kernel.
 */
const velri_backend_vtable *velri_minimal_matops_backend_vtable(void);

#endif /* VELRI_TEST_MINIMAL_MATOPS_BACKEND_H */
