#ifndef VELRI_OPS_INTERNAL_H
#define VELRI_OPS_INTERNAL_H

#include "math_constants.h"
#include "util_internal.h"
#include "velri_lib/backend_util.h"

/*
 * Private Core/Plan Operation Helpers.
 *
 * Public backend-authoring helpers (`velri_op_validate`, `velri_linear_classify`,
 * step-parameter semantics, and epilogue/FWHT ABI constants) live in
 * `velri_lib/backend_util.h`. Here we statically assert parity with Slang's
 * `math_constants.h` so C and Slang can never drift.
 */

static_assert(VELRI_EP_FLAG_BIAS == VELRI_MATH_EP_FLAG_BIAS, "epilogue bias flag mismatch");
static_assert(VELRI_EP_FLAG_X_SCALE == VELRI_MATH_EP_FLAG_X_SCALE, "epilogue x_scale flag mismatch");
static_assert(VELRI_EP_FLAG_W_SCALE == VELRI_MATH_EP_FLAG_W_SCALE, "epilogue w_scale flag mismatch");
static_assert(VELRI_FWHT_SUH_NONE == VELRI_MATH_FWHT_SUH_NONE, "fwht suh_none mismatch");
static_assert(VELRI_FWHT_SUH_F32 == VELRI_MATH_FWHT_SUH_F32, "fwht suh_f32 mismatch");
static_assert(VELRI_FWHT_SUH_F16 == VELRI_MATH_FWHT_SUH_F16, "fwht suh_f16 mismatch");
static_assert(VELRI_FWHT_MAX_ODD_Q == VELRI_MATH_FWHT_MAX_ODD_Q, "fwht max_odd_q mismatch");

velri_status velri_op_validate_step_params(const velri_resolved_op *op,
                                           const velri_step_params *params);
velri_status velri_region_validate_step_params(const velri_resolved_region *region,
                                               const velri_step_params *params);

#endif /* VELRI_OPS_INTERNAL_H */
