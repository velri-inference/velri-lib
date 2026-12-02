// Shared push-constant layouts and IEEE constants for optional Vulkan fused SDPA shaders.
module sdpa_args;

import vk_common;
import key_iter;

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
    public Ptr<float> partials; // per (h, sp): [m, l, pad, pad, unnormalized_acc[0..d_v-1]], stride = part_stride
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

public bool is_neg_inf(float x) {
    return asuint(x) == 0xFF800000u;
}

public uint pack_half2_hi(float x, float y) {
    return f32tof16(x) | (f32tof16(y) << 16u);
}

public uint pack_half2_lo(float x, float y, uint hi) {
    float hx = widen_half(hi);
    float hy = widen_half(hi >> 16u);
    float rx = isfinite(hx) ? (x - hx) * 2048.0f : 0.0f;
    float ry = isfinite(hy) ? (y - hy) * 2048.0f : 0.0f;
    return f32tof16(rx) | (f32tof16(ry) << 16u);
}

// Two-pass exact F32 fallback row repair when a masked non-finite V poisoned CoopMat accumulation.
public void repair_row_to_out<let D : uint>(
    AttentionArgs a, Ptr<float4, Access.Read> q4, Ptr<float> y_row,
    Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
    DenseRangeIter range, uint side)
{
    static const uint kHalves = D / 32u;
    float high = kNegInf, mass = 0.0f;
    for (uint t = 0u; t < range.len; ++t) {
        uint pos = range.start + t;
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
        float d = 0.0f;
        for (uint i = 0u; i < D / 4u; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
        float s = d * (a.scale * kLog2E);
        float nh = max(high, s);
        bool neg_inf_max = is_neg_inf(nh);
        float carry = (mass == 0.0f) ? 0.0f : (neg_inf_max ? 1.0f : exp2(high - nh));
        float w = !neg_inf_max ? exp2(s - nh) : ((s != s) ? s : 0.0f);
        mass = mass * carry + w;
        high = nh;
    }
    float inv_mass = (mass == 0.0f) ? 0.0f : (1.0f / mass);
    for (uint h = 0u; h < kHalves; ++h) {
        float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        uint c4 = h * 8u + side * 4u;
        for (uint t = 0u; t < range.len; ++t) {
            uint pos = range.start + t;
            Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
            float d = 0.0f;
            for (uint i = 0u; i < D / 4u; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
            float s = d * (a.scale * kLog2E);
            float w = !is_neg_inf(high) ? exp2(s - high) : ((s != s) ? s : 0.0f);
            Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos) * a.v_row_stride);
            [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                acc[u] = fma(float4(w), load_cache4(vr + c4 + u), acc[u]);
            }
        }
        uint base_col = h * 32u + side * 16u;
        [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
            store_f32x4_maybe_a16(y_row + base_col + u * 4u, acc[u] * inv_mass);
        }
    }
}

// ============================================================================
// Shared Online-Softmax & 2-Slice Decode Core (reused by sdpa_decode & w8_fast_decode)
// ============================================================================
[ForceInline] public void online_softmax_step2(
    float d0, float d1, float scale_log2, inout float m, inout float l,
    out float alpha, out float p0, out float p1)
{
    float s0 = d0 * scale_log2, s1 = d1 * scale_log2;
    float m_new = max(m, max(s0, s1));
    alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
    p0 = exp2(s0 - m_new);
    p1 = exp2(s1 - m_new);
    l = l * alpha + (p0 + p1);
    m = m_new;
}

[ForceInline] public void online_softmax_step1(
    float d, float scale_log2, inout float m, inout float l,
    out float alpha, out float p)
{
    float s = d * scale_log2;
    float m_new = max(m, s);
    alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
    p = exp2(s - m_new);
    l = l * alpha + p;
    m = m_new;
}

[ForceInline] public void warp_merge_lse<let V : uint>(
    uint lane, uint step, inout float m, inout float l, inout float4 acc[V])
{
    float om = WaveReadLaneAt(m, lane ^ step);
    float ol = WaveReadLaneAt(l, lane ^ step);
    float hi = max(m, om);
    float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
    float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
    m = hi;
    l = l * fa + ol * fb;
    [ForceUnroll] for (uint u = 0u; u < V; ++u) {
        acc[u] = acc[u] * fa + WaveReadLaneAt(acc[u], lane ^ step) * fb;
    }
}

[ForceInline] public void warp_merge_lse1(
    uint lane, uint step, inout float m, inout float l, inout float4 acc)
{
    float om = WaveReadLaneAt(m, lane ^ step);
    float ol = WaveReadLaneAt(l, lane ^ step);
    float hi = max(m, om);
    float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
    float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
    m = hi;
    l = l * fa + ol * fb;
    acc = acc * fa + WaveReadLaneAt(acc, lane ^ step) * fb;
}

public interface ISdpaSmem {
    static void storeMeta(uint w, float m, float l);
    static float loadM(uint w);
    static float loadL(uint w);
    static void storeVal(uint idx, float4 v);
    static float4 loadVal(uint idx);
}

// 256-thread (8-warp) 2-slice single-barrier decode attention for D in {32, 64, 128, 256}.
// Compile-time specialized for optional fused KV-append (sdpa_decode) or pre-meta amax (w8_fast_decode).
public void sdpa_decode_2slice_core<let D : uint, let ALLOW_APPEND : bool, let WRITE_META : bool, S : ISdpaSmem>(
    Ptr<float, Access.Read> q_head, Ptr<CacheScalar> k_head, Ptr<CacheScalar> v_head,
    Ptr<float> y_head, Ptr<float2> meta_out, Ptr<float, Access.Read> k_new_head,
    Ptr<float, Access.Read> v_new_head, bool do_append_store, bool kv_aliased,
    uint k_row_stride, uint v_row_stride, float scale,
    uint head, uint slice, DenseRangeIter keys, uint tid, uint lane, uint wave)
{
    static const uint slice_vecs = D / 8u;                            // 4, 8, 16, 32 float4s/half
    static const uint lanes_per_key = (D == 256u) ? 16u : slice_vecs; // 4, 8, 16, 16
    static const uint vecs_per_lane = slice_vecs / lanes_per_key;     // 1, 1, 1, 2
    static const uint keys_per_wg = 256u / lanes_per_key;             // 64, 32, 16, 16

    uint channel = lane % lanes_per_key;
    uint key_in_wg = tid / lanes_per_key;
    Ptr<float4, Access.Read> query = Ptr<float4, Access.Read>(q_head);

    float4 q0[vecs_per_lane], q1[vecs_per_lane], acc[vecs_per_lane];
    [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
        uint c_lo = u * lanes_per_key + channel;
        q0[u] = load_a16(query + c_lo);
        q1[u] = load_a16(query + slice_vecs + c_lo);
        acc[u] = float4(0.0f);
    }

    bool append = ALLOW_APPEND && (k_new_head != nullptr);
    if (append && do_append_store && tid < D) {
        uint current = keys.key_index(keys.len - 1u);
        k_head[uint64_t(current) * k_row_stride + tid] = CacheScalar(k_new_head[tid]);
        if (!kv_aliased) {
            v_head[uint64_t(current) * v_row_stride + tid] = CacheScalar(v_new_head[tid]);
        }
    }

    float scale_log2 = scale * kLog2E;
    float m = kNegInf, l = 0.0f;
    uint cached_len = append ? (keys.len - 1u) : keys.len;
    uint t = key_in_wg;
    for (; t + keys_per_wg < cached_len; t += 2u * keys_per_wg) {
        uint pos0 = keys.key_index(t);
        uint pos1 = keys.key_index(t + keys_per_wg);
        Ptr<CacheVector, Access.Read> kr0 = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos0) * k_row_stride);
        Ptr<CacheVector, Access.Read> kr1 = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos1) * k_row_stride);
        float d0 = 0.0f, d1 = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint c_lo = u * lanes_per_key + channel;
            d0 += dot(q0[u], load_cache4(kr0 + c_lo)) + dot(q1[u], load_cache4(kr0 + slice_vecs + c_lo));
            d1 += dot(q0[u], load_cache4(kr1 + c_lo)) + dot(q1[u], load_cache4(kr1 + slice_vecs + c_lo));
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            d0 += WaveReadLaneAt(d0, lane ^ step);
            d1 += WaveReadLaneAt(d1, lane ^ step);
        }
        float alpha, p0, p1;
        online_softmax_step2(d0, d1, scale_log2, m, l, alpha, p0, p1);
        Ptr<CacheVector, Access.Read> vr0 = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos0) * v_row_stride);
        Ptr<CacheVector, Access.Read> vr1 = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos1) * v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p1), load_cache4(vr1 + v_idx),
                         fma(float4(p0), load_cache4(vr0 + v_idx), acc[u] * alpha));
        }
    }
    if (t < cached_len) {
        uint pos = keys.key_index(t);
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos) * k_row_stride);
        float dot_qk = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint c_lo = u * lanes_per_key + channel;
            dot_qk += dot(q0[u], load_cache4(kr + c_lo)) + dot(q1[u], load_cache4(kr + slice_vecs + c_lo));
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            dot_qk += WaveReadLaneAt(dot_qk, lane ^ step);
        }
        float alpha, p;
        online_softmax_step1(dot_qk, scale_log2, m, l, alpha, p);
        Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos) * v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p), load_cache4(vr + v_idx), acc[u] * alpha);
        }
    }

    if (append && wave == 0u) {
        Ptr<float4, Access.Read> k_new4 = Ptr<float4, Access.Read>(k_new_head);
        float dot_qk = 0.0f;
        if (lane < lanes_per_key) {
            [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
                uint c_lo = u * lanes_per_key + channel;
                float4 k0 = float4(CacheVector(load_a16(k_new4 + c_lo)));
                float4 k1 = float4(CacheVector(load_a16(k_new4 + slice_vecs + c_lo)));
                dot_qk += dot(q0[u], k0) + dot(q1[u], k1);
            }
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            dot_qk += WaveReadLaneAt(dot_qk, lane ^ step);
        }
        if (lane < lanes_per_key) {
            float alpha, p;
            online_softmax_step1(dot_qk, scale_log2, m, l, alpha, p);
            Ptr<float4, Access.Read> v_new4 = Ptr<float4, Access.Read>(v_new_head);
            [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
                uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
                float4 vv = float4(CacheVector(load_a16(v_new4 + v_idx)));
                acc[u] = fma(float4(p), vv, acc[u] * alpha);
            }
        }
    }

    [ForceUnroll] for (uint step = lanes_per_key; step < 32u; step <<= 1u) {
        warp_merge_lse<vecs_per_lane>(lane, step, m, l, acc);
    }

    if (lane == 0u) S::storeMeta(wave, m, l);
    if (lane < lanes_per_key) {
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            S::storeVal(wave * slice_vecs + u * lanes_per_key + lane, acc[u]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        float la = 0.0f;
        if (lane < slice_vecs) {
            float m_tot = kNegInf;
            [ForceUnroll] for (uint w = 0u; w < 8u; ++w) m_tot = max(m_tot, S::loadM(w));
            float l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            [ForceUnroll] for (uint w = 0u; w < 8u; ++w) {
                float lw = S::loadL(w);
                if (lw > 0.0f) {
                    float fb = exp2(S::loadM(w) - m_tot);
                    l_tot = fma(lw, fb, l_tot);
                    a_tot = fma(float4(fb), S::loadVal(w * slice_vecs + lane), a_tot);
                }
            }
            float4 ov = (l_tot > 0.0f) ? (a_tot / l_tot) : float4(0.0f);
            if (WRITE_META) {
                store_a16(Ptr<float4>(y_head) + slice * slice_vecs + lane, ov);
                la = max4(abs(ov));
            } else {
                store_f32x4_maybe_a16(y_head + (slice * slice_vecs + lane) * 4u, ov);
            }
        }
        if (WRITE_META) {
            float samax = WaveActiveMax(la);
            if (lane == 0u) meta_out[head * 2u + slice] = float2(samax, 0.0f);
        }
    }
}
