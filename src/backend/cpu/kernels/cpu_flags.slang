// CPU backend linear execution constants (sourced from cpu_constants.h).
module cpu_flags;

#include "cpu_constants.h"

public static const uint kGemvRowThreshold = VELRI_CPU_GEMV_ROW_THRESHOLD;
public static const uint kLinearFlagStreamWeights = VELRI_CPU_LINEAR_FLAG_STREAM_WEIGHTS;
public static const uint kLinearFlagAlignedWeights = VELRI_CPU_LINEAR_FLAG_ALIGNED_WEIGHTS;
