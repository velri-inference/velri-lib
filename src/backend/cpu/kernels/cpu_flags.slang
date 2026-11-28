// CPU backend linear execution flags and W8A8 streaming heuristics (mirrored in dispatch.c).
module cpu_flags;

public static const uint kLinearFlagDirectOrder = 1u << 3u;
public static const uint kLinearFlagStreamWeights = 1u << 4u;
public static const uint kLinearFlagAlignedWeights = 1u << 5u;

// Raw W8A8 decode switches to sequential single-channel streaming above this slice size.
public static const uint kW8A8StreamMinK = 1024u;
public static const uint kW8A8StreamMinBytes = 131072u;

[ForceInline] public bool w8a8_should_stream_rows(bool direct_order, uint width, uint k) {
    return !direct_order && k >= kW8A8StreamMinK && width > (kW8A8StreamMinBytes / k);
}
