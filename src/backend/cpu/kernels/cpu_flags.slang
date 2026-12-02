// CPU backend linear execution flags (mirrored in dispatch.c).
module cpu_flags;

public static const uint kLinearFlagDirectOrder = 1u << 3u;
public static const uint kLinearFlagStreamWeights = 1u << 4u;
public static const uint kLinearFlagAlignedWeights = 1u << 5u;
