// Shared push-constant layouts and IEEE constants for optional Vulkan fused SDPA shaders.
module sdpa_args;

import vk_common;

public static const float kNegInf = asfloat(0xFF800000u);
public static const float kLowest = -3.40282346e38f;
public static const float kLog2E = 1.4426950408889634f;

public struct AttentionArgs {
    public Ptr<float, Access.Read> q;
    public Ptr<CacheScalar> k_cache;
    public Ptr<CacheScalar> v_cache;
    public Ptr<float> y;
    public Ptr<uint, Access.Read> step_params; // optional [seq_len, pos_offset, kv_pos] for captured graphs
    public uint rows;
    public uint n_heads;
    public uint n_kv_heads;
    public uint d_k;
    public uint d_v;
    public uint max_ctx;
    public uint kv_pos;
    public uint q_stride;
    public uint o_stride;
    public uint k_head_stride;
    public uint k_row_stride;
    public uint v_head_stride;
    public uint v_row_stride;
    public uint sliding_window;
    public uint causal;
    public float scale;
    public uint value_slices;
    public Ptr<float, Access.Read> k_new;
    public Ptr<float, Access.Read> v_new;
};

public uint attention_kv_pos(AttentionArgs a) {
    // Fused append reads the new key while writing the cache; regular attention only reads it.
#ifdef VELRI_F16_KV
    return cache_step_pos(a.step_params, a.kv_pos, Ptr<CacheScalar, Access.Read>(a.k_cache));
#else
    Ptr<float, Access.Read> key = a.k_new != nullptr ? a.k_new : Ptr<float, Access.Read>(a.k_cache);
    return step_word_or(a.step_params, 2u, a.kv_pos, key);
#endif
}

public struct SplitKvArgs {
    public Ptr<float, Access.Read> q;
    public Ptr<CacheScalar, Access.Read> k_cache;
    public Ptr<CacheScalar, Access.Read> v_cache;
    public Ptr<float> partials; // per (h, sp): [m, l, unnormalized_acc[0..d_v-1]], stride = part_stride
    public Ptr<uint, Access.Read> step_params;    // optional [seq_len, pos_offset, kv_pos] for captured graphs
    public Ptr<uint, Access.Read> indirect_entry; // optional vk_sdpa_indirect_entry (word 9 = runtime n_splits)
    public uint n_heads;
    public uint n_kv_heads;
    public uint d_k;
    public uint d_v;
    public uint max_ctx;
    public uint kv_pos;
    public uint part_stride;
    public uint k_head_stride;
    public uint k_row_stride;
    public uint v_head_stride;
    public uint v_row_stride;
    public uint sliding_window;
    public uint causal;
    public uint n_splits;
    public uint group_heads;
    public float scale;
};

// Reconstruct the rounded half's F32 bits explicitly. Native float(half(x)) can
// contract inside x - float(half(x)) and discard the low part on some drivers.
public float widen_half(uint bits) {
    uint h = bits & 65535u, fraction = h & 1023u, exponent = (h >> 10u) & 31u;
    uint sign = (h & 32768u) << 16u;
    if (exponent == 0u) return asfloat(sign | 0x3f800000u) * float(fraction) * 5.960464477539063e-8f;
    uint f32_exponent = exponent == 31u ? 255u : exponent + 112u;
    return asfloat(sign | (f32_exponent << 23u) | (fraction << 13u));
}
