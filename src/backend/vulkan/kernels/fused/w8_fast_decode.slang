// Pre-Meta Direct-Push-Constant 256-Thread W8A8 T=1 Decode Suite (Vulkan 1.3 / SPIR-V 1.6).
// Combines cycle-0 4x LDG.128 weight prefetch, 0-barrier warp meta loads (<=128 WGs),
// lock-free ping-pong pre-meta, 2-key unrolled 1-barrier GQA-2 4-slice SDPA, and
// 16-byte-aligned Split-KV partials for ultra-long contexts (>4096).
import vk_common;
import numeric;
import activations;
import epilogue;
import key_iter;

#ifdef VELRI_F16_KV
typealias FastKvScalar = half;
typealias FastKvVec4 = uint2;
[ForceInline] static float4 load_fkv4(Ptr<FastKvVec4, Access.Read> p) {
    uint2 r = spirv_asm { result : $$uint2 = OpLoad $p Aligned 8; };
    return float4(f16tof32(r.x & 0xFFFFu), f16tof32(r.x >> 16u),
                  f16tof32(r.y & 0xFFFFu), f16tof32(r.y >> 16u));
}
[ForceInline] static void store_fkv1(Ptr<FastKvScalar> p, float v) {
    p[0] = half(v);
}
#else
typealias FastKvScalar = float;
typealias FastKvVec4 = float4;
[ForceInline] static float4 load_fkv4(Ptr<FastKvVec4, Access.Read> p) {
    return load_a16(p);
}
[ForceInline] static void store_fkv1(Ptr<FastKvScalar> p, float v) {
    p[0] = v;
}
#endif

static const uint kFastWg256 = 256u;
static const uint kFastWarps8 = 8u;
static const uint kFastWg512 = 512u;
static const uint kFastWarps16 = 16u;
static const uint kFastSmall16 = 256u; // 4 KiB SMEM = K <= 4096 (covers 7B/8B/9B d<=4096 in 1 tile)
static const uint kFastLarge16 = 960u; // 15 KiB SMEM = K <= 15360 (covers 7B/8B/9B ff<=14336 in 1 tile)
static const float kFastNegInf = asfloat(0xFF800000u);
static const float kFastLog2E = 1.4426950408889634f;

// Separate groupshared arrays per entry family so Slang strips unused arrays per .spv!
groupshared float s_m8_a[16];
groupshared float s_m8_b[16];
groupshared uint4 s_xi8_s[kFastSmall16]; // 4 KiB: QKV, O-proj (K<=4096), Gated
groupshared uint4 s_xi8_l[kFastLarge16]; // 15 KiB: Down-proj / wide K (K<=15360)
groupshared float s_sdpa_m[8];
groupshared float s_sdpa_l[8];
groupshared float s_sdpa_m2[8];
groupshared float s_sdpa_l2[8];
groupshared float4 s_sdpa_gval[128];     // 2 KiB: GQA-2 4-slice
groupshared float4 s_sdpa_lval[512];     // 8 KiB: 2-slice, online SDPA & reduce (8 warps up to D=256)
groupshared float4 s_sdpa_lval2[256];    // 4 KiB: GQA-2 Split-KV SDPA (h1)

// ---- 256-thread (8-warp) & 512-thread (16-warp) meta loaders ----
void load_rms_meta_8w(Ptr<float2, Access.Read> meta, uint count, uint dim, float eps,
                      uint tid, uint lane, uint wave, out float out_scale, out float out_mul) {
    float ts, tm;
    if (count <= 32u) {
        float2 mv = (lane < count) ? meta[lane] : float2(0.0f, 0.0f);
        ts = WaveActiveSum(mv.x);
        tm = WaveActiveMax(mv.y);
    } else {
        float ls = 0.0f, lm = 0.0f;
        for (uint i = tid; i < count; i += kFastWg256) {
            float2 mv = meta[i];
            ls += mv.x;
            lm = max(lm, mv.y);
        }
        float ws = WaveActiveSum(ls);
        float wm = WaveActiveMax(lm);
        if (lane == 0u) { s_m8_a[wave] = ws; s_m8_b[wave] = wm; }
        GroupMemoryBarrierWithGroupSync();
        ts = (s_m8_a[0] + s_m8_a[1]) + (s_m8_a[2] + s_m8_a[3]) +
             (s_m8_a[4] + s_m8_a[5]) + (s_m8_a[6] + s_m8_a[7]);
        tm = max(max(max(s_m8_b[0], s_m8_b[1]), max(s_m8_b[2], s_m8_b[3])),
                 max(max(s_m8_b[4], s_m8_b[5]), max(s_m8_b[6], s_m8_b[7])));
    }
    float inv_rms = rsqrt(ts / float(dim) + eps);
    float sc, isc;
    compute_sym_i8_scale(inv_rms * tm, sc, isc);
    out_scale = sc;
    out_mul = inv_rms * isc;
}

void load_amax_meta_8w(Ptr<float2, Access.Read> meta, uint count,
                       uint tid, uint lane, uint wave, out float out_scale, out float out_inv_scale) {
    float tm;
    if (count <= 64u) {
        float lm = 0.0f;
        for (uint i = lane; i < count; i += 32u) {
            lm = max(lm, meta[i].x);
        }
        tm = WaveActiveMax(lm);
    } else {
        float lm = 0.0f;
        for (uint i = tid; i < count; i += kFastWg256) {
            lm = max(lm, meta[i].x);
        }
        float wm = WaveActiveMax(lm);
        if (lane == 0u) s_m8_a[wave] = wm;
        GroupMemoryBarrierWithGroupSync();
        tm = max(max(max(s_m8_a[0], s_m8_a[1]), max(s_m8_a[2], s_m8_a[3])),
                 max(max(s_m8_a[4], s_m8_a[5]), max(s_m8_a[6], s_m8_a[7])));
    }
    compute_sym_i8_scale(tm, out_scale, out_inv_scale);
}

void load_amax_meta_16w(Ptr<float2, Access.Read> meta, uint count,
                        uint tid, uint lane, uint wave, out float out_scale, out float out_inv_scale) {
    float tm;
    if (count <= 64u) {
        float lm = 0.0f;
        for (uint i = lane; i < count; i += 32u) {
            lm = max(lm, meta[i].x);
        }
        tm = WaveActiveMax(lm);
    } else {
        float lm = 0.0f;
        for (uint i = tid; i < count; i += kFastWg512) {
            lm = max(lm, meta[i].x);
        }
        float wm = WaveActiveMax(lm);
        if (lane == 0u) s_m8_a[wave] = wm;
        GroupMemoryBarrierWithGroupSync();
        float vm = (lane < 16u) ? s_m8_a[lane] : 0.0f;
        tm = WaveActiveMax(vm);
    }
    compute_sym_i8_scale(tm, out_scale, out_inv_scale);
}

// ---- Contiguous SM-Balanced Work Slice Helper (zero 64-bit div) ----
[ForceInline] void wg_slice_range(uint total, uint gx, uint gid_x, out uint start, out uint end) {
    uint q = total / gx;
    uint r = total - q * gx;
    start = gid_x * q + min(gid_x, r);
    end = start + q + ((gid_x < r) ? 1u : 0u);
}

// ---- Single-Pass Coalesced SMEM Quantizers ----
[ForceInline] void pack_s_quad(uint p, uint i4, uint lane) {
    uint p1 = WaveReadLaneAt(p, lane | 1u);
    uint p2 = WaveReadLaneAt(p, lane | 2u);
    uint p3 = WaveReadLaneAt(p, lane | 3u);
    if ((lane & 3u) == 0u) s_xi8_s[i4 >> 2u] = uint4(p, p1, p2, p3);
}

[ForceInline] void pack_l_quad(uint p, uint i4, uint lane) {
    uint p1 = WaveReadLaneAt(p, lane | 1u);
    uint p2 = WaveReadLaneAt(p, lane | 2u);
    uint p3 = WaveReadLaneAt(p, lane | 3u);
    if ((lane & 3u) == 0u) s_xi8_l[i4 >> 2u] = uint4(p, p1, p2, p3);
}

void fill_rms_s(Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> nw,
                uint t4, uint len4, float mul, bool has_w, float uoff, uint tid, uint lane) {
    for (uint i = tid; i < len4; i += kFastWg256) {
        uint g = t4 + i;
        float4 v = load_a16(x + g);
        if (has_w) v *= (load_a16(nw + g) + float4(uoff));
        uint p = (mul == 0.0f) ? 0u : pack_i8x4_scaled(v * mul);
        pack_s_quad(p, i, lane);
    }
    GroupMemoryBarrierWithGroupSync();
}

void fill_quant_s(Ptr<float4, Access.Read> x, uint t4, uint len4, float isc, uint tid, uint lane) {
    for (uint i = tid; i < len4; i += kFastWg256) {
        uint p = (isc == 0.0f) ? 0u : pack_i8x4_scaled(load_a16(x + t4 + i) * isc);
        pack_s_quad(p, i, lane);
    }
    GroupMemoryBarrierWithGroupSync();
}

void fill_quant_l_512(Ptr<float4, Access.Read> x, uint t4, uint len4, float isc, uint tid, uint lane) {
    for (uint i = tid; i < len4; i += kFastWg512) {
        uint p = (isc == 0.0f) ? 0u : pack_i8x4_scaled(load_a16(x + t4 + i) * isc);
        pack_l_quad(p, i, lane);
    }
    GroupMemoryBarrierWithGroupSync();
}

// ---- Pure Zero-ALU SMEM + Software-Pipelined 2-Row/Warp (K<=2048) & 1-Row/Warp (Down) Loops ----
void dot_pair_s_pref2(Ptr<uint4, Access.Read> fa, Ptr<uint4, Access.Read> fb,
                      uint4 p0a, uint4 p0b, uint4 p1a, uint4 p1b,
                      uint k16, uint lane, inout int2 sum) {
    uint i = lane + 64u;
    uint4 na0 = (i < k16) ? load_a16(fa + i) : uint4(0u);
    uint4 nb0 = (i < k16) ? load_a16(fb + i) : uint4(0u);
    uint4 na1 = (i + 32u < k16) ? load_a16(fa + i + 32u) : uint4(0u);
    uint4 nb1 = (i + 32u < k16) ? load_a16(fb + i + 32u) : uint4(0u);

    if (lane < k16) {
        uint4 x0 = s_xi8_s[lane];
        sum.x = dot_i8x16(x0, p0a, sum.x); sum.y = dot_i8x16(x0, p0b, sum.y);
    }
    if (lane + 32u < k16) {
        uint4 x1 = s_xi8_s[lane + 32u];
        sum.x = dot_i8x16(x1, p1a, sum.x); sum.y = dot_i8x16(x1, p1b, sum.y);
    }
    if (i < k16) {
        uint4 x2 = s_xi8_s[i];
        sum.x = dot_i8x16(x2, na0, sum.x); sum.y = dot_i8x16(x2, nb0, sum.y);
    }
    if (i + 32u < k16) {
        uint4 x3 = s_xi8_s[i + 32u];
        sum.x = dot_i8x16(x3, na1, sum.x); sum.y = dot_i8x16(x3, nb1, sum.y);
    }
    if (k16 > 128u) {
        uint j = lane + 128u;
        for (; j + 32u < k16; j += 64u) {
            uint4 a0 = load_a16(fa + j);
            uint4 b0 = load_a16(fb + j);
            uint4 a1 = load_a16(fa + j + 32u);
            uint4 b1 = load_a16(fb + j + 32u);
            uint4 x0 = s_xi8_s[j];
            uint4 x1 = s_xi8_s[j + 32u];
            sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
            sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
        }
        for (; j < k16; j += 32u) {
            uint4 xv = s_xi8_s[j];
            sum.x = dot_i8x16(xv, load_a16(fa + j), sum.x);
            sum.y = dot_i8x16(xv, load_a16(fb + j), sum.y);
        }
    }
}

void dot_pair_s_full(Ptr<uint4, Access.Read> fa, Ptr<uint4, Access.Read> fb,
                     uint k16, uint lane, inout int2 sum) {
    uint4 p0a = (lane < k16) ? load_a16(fa + lane) : uint4(0u);
    uint4 p0b = (lane < k16) ? load_a16(fb + lane) : uint4(0u);
    uint4 p1a = (lane + 32u < k16) ? load_a16(fa + lane + 32u) : uint4(0u);
    uint4 p1b = (lane + 32u < k16) ? load_a16(fb + lane + 32u) : uint4(0u);
    dot_pair_s_pref2(fa, fb, p0a, p0b, p1a, p1b, k16, lane, sum);
}

void dot_pair_s_tile(Ptr<uint4, Access.Read> fa, Ptr<uint4, Access.Read> fb,
                     uint t16, uint len16, uint lane, inout int2 sum) {
    Ptr<uint4, Access.Read> a = fa + t16;
    Ptr<uint4, Access.Read> b = fb + t16;
    uint i = lane;
    for (; i + 32u < len16; i += 64u) {
        uint4 a0 = load_a16(a + i);
        uint4 b0 = load_a16(b + i);
        uint4 a1 = load_a16(a + i + 32u);
        uint4 b1 = load_a16(b + i + 32u);
        uint4 x0 = s_xi8_s[i];
        uint4 x1 = s_xi8_s[i + 32u];
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < len16; i += 32u) {
        uint4 xv = s_xi8_s[i];
        sum.x = dot_i8x16(xv, load_a16(a + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(b + i), sum.y);
    }
}

int dot_single_l_pref4(Ptr<uint4, Access.Read> fa,
                       uint4 p0, uint4 p1, uint4 p2, uint4 p3,
                       uint k16, uint lane) {
    int sum = 0;
    if (lane < k16) sum = dot_i8x16(s_xi8_l[lane], p0, sum);
    if (lane + 32u < k16) sum = dot_i8x16(s_xi8_l[lane + 32u], p1, sum);
    if (lane + 64u < k16) sum = dot_i8x16(s_xi8_l[lane + 64u], p2, sum);
    if (lane + 96u < k16) sum = dot_i8x16(s_xi8_l[lane + 96u], p3, sum);
    uint i = lane + 128u;
    for (; i + 96u < k16; i += 128u) {
        uint4 a0 = load_a16(fa + i);
        uint4 a1 = load_a16(fa + i + 32u);
        uint4 a2 = load_a16(fa + i + 64u);
        uint4 a3 = load_a16(fa + i + 96u);
        sum = dot_i8x16(s_xi8_l[i], a0, sum);
        sum = dot_i8x16(s_xi8_l[i + 32u], a1, sum);
        sum = dot_i8x16(s_xi8_l[i + 64u], a2, sum);
        sum = dot_i8x16(s_xi8_l[i + 96u], a3, sum);
    }
    for (; i + 32u < k16; i += 64u) {
        uint4 a0 = load_a16(fa + i);
        uint4 a1 = load_a16(fa + i + 32u);
        sum = dot_i8x16(s_xi8_l[i], a0, sum);
        sum = dot_i8x16(s_xi8_l[i + 32u], a1, sum);
    }
    for (; i < k16; i += 32u) {
        sum = dot_i8x16(s_xi8_l[i], load_a16(fa + i), sum);
    }
    return sum;
}

void dot_single_l_tile(Ptr<uint4, Access.Read> fa, uint t16, uint len16, uint lane, inout int sum) {
    Ptr<uint4, Access.Read> a = fa + t16;
    uint i = lane;
    for (; i + 32u < len16; i += 64u) {
        uint4 a0 = load_a16(a + i);
        uint4 a1 = load_a16(a + i + 32u);
        sum = dot_i8x16(s_xi8_l[i], a0, sum);
        sum = dot_i8x16(s_xi8_l[i + 32u], a1, sum);
    }
    for (; i < len16; i += 32u) {
        sum = dot_i8x16(s_xi8_l[i], load_a16(a + i), sum);
    }
}

// ============================================================================
// 1. Fast Embedding + Layer-0 Pre-Meta (1 WG) & Final Pre-Meta RMS-Quant (for LM-Head)
// ============================================================================
struct FastEmbedArgs {
    Ptr<int32_t, Access.Read> token_ids;
    Ptr<uint8_t, Access.Read> embed_w;
    Ptr<float4, Access.Read> next_norm_w;
    Ptr<float4> x_out;
    Ptr<float2> meta_out;
    uint dim4;
    uint vocab_size;
    uint embed_stride;
    uint embed_dtype;
    uint norm_flags;
    float embed_scale;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_embed(uniform FastEmbedArgs a, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    bool has_w = (a.norm_flags & 2u) != 0u;
    float uoff = ((a.norm_flags & 1u) != 0u) ? 1.0f : 0.0f;
    float escale = (a.embed_scale != 0.0f) ? a.embed_scale : 1.0f;

    uint tok = 0u;
    if (a.embed_dtype != 0u) {
        int raw = a.token_ids[0];
        tok = (raw >= 0 && uint(raw) < a.vocab_size) ? uint(raw) : 0u;
    }

    float ls = 0.0f, lm = 0.0f;
    for (uint i = tid; i < a.dim4; i += kFastWg256) {
        float4 v;
        if (a.embed_dtype == 0u) {
            Ptr<float4, Access.Read> src = (a.embed_w != nullptr)
                ? Ptr<float4, Access.Read>(a.embed_w)
                : Ptr<float4, Access.Read>(a.x_out);
            v = load_a16(src + i);
            if (a.embed_w != nullptr) store_a16(a.x_out + i, v);
        } else if (a.embed_dtype == 1u) {
            Ptr<float4, Access.Read> er = Ptr<float4, Access.Read>(
                a.embed_w + uint64_t(tok) * uint64_t(a.embed_stride) * 4ULL);
            v = load_a16(er + i) * escale;
            store_a16(a.x_out + i, v);
        } else {
            Ptr<uint2, Access.Read> er = Ptr<uint2, Access.Read>(
                a.embed_w + uint64_t(tok) * uint64_t(a.embed_stride) * 2ULL);
            uint2 r = er[i];
            v = (a.embed_dtype == 2u)
                ? float4(f16tof32(r.x & 0xFFFFu), f16tof32(r.x >> 16u),
                         f16tof32(r.y & 0xFFFFu), f16tof32(r.y >> 16u))
                : float4(asfloat((r.x & 0xFFFFu) << 16u), asfloat(r.x & 0xFFFF0000u),
                         asfloat((r.y & 0xFFFFu) << 16u), asfloat(r.y & 0xFFFF0000u));
            v *= escale;
            store_a16(a.x_out + i, v);
        }
        ls += dot(v, v);
        float4 nw = has_w ? (load_a16(a.next_norm_w + i) + float4(uoff)) : float4(1.0f);
        float4 av = abs(v * nw);
        lm = max(lm, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float ws = WaveActiveSum(ls);
    float wm = WaveActiveMax(lm);
    if (lane == 0u) { s_m8_a[wave] = ws; s_m8_b[wave] = wm; }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float ts = (s_m8_a[0] + s_m8_a[1]) + (s_m8_a[2] + s_m8_a[3]) +
                   (s_m8_a[4] + s_m8_a[5]) + (s_m8_a[6] + s_m8_a[7]);
        float tm = max(max(max(s_m8_b[0], s_m8_b[1]), max(s_m8_b[2], s_m8_b[3])),
                       max(max(s_m8_b[4], s_m8_b[5]), max(s_m8_b[6], s_m8_b[7])));
        a.meta_out[0] = float2(ts, tm);
    }
}

struct FastPremetaRmsQuantArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float2, Access.Read> meta_in;
    Ptr<uint> x_i8_out;
    Ptr<float> x_scale_out;
    uint dim4;
    uint meta_count;
    uint flags;
    float eps;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_premeta_rms_quant(uniform FastPremetaRmsQuantArgs a, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    float ls = 0.0f, lm = 0.0f;
    for (uint i = tid; i < a.meta_count; i += kFastWg256) {
        float2 mv = a.meta_in[i];
        ls += mv.x;
        lm = max(lm, mv.y);
    }
    float ws = WaveActiveSum(ls);
    float wm = WaveActiveMax(lm);
    if (lane == 0u) { s_m8_a[wave] = ws; s_m8_b[wave] = wm; }
    GroupMemoryBarrierWithGroupSync();
    float ts = (s_m8_a[0] + s_m8_a[1]) + (s_m8_a[2] + s_m8_a[3]) +
               (s_m8_a[4] + s_m8_a[5]) + (s_m8_a[6] + s_m8_a[7]);
    float tm = max(max(max(s_m8_b[0], s_m8_b[1]), max(s_m8_b[2], s_m8_b[3])),
                   max(max(s_m8_b[4], s_m8_b[5]), max(s_m8_b[6], s_m8_b[7])));
    float inv_rms = rsqrt(ts / float(a.dim4 << 2u) + a.eps);
    float sc, isc;
    compute_sym_i8_scale(inv_rms * tm, sc, isc);
    if (tid == 0u) a.x_scale_out[0] = sc;
    float mul = inv_rms * isc;
    bool has_w = (a.flags & 2u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;
    for (uint g = tid; g < a.dim4; g += kFastWg256) {
        float4 v = load_a16(a.x + g);
        if (has_w) v *= (load_a16(a.norm_w + g) + float4(uoff));
        a.x_i8_out[g] = (mul == 0.0f) ? 0u : pack_i8x4_scaled(v * mul);
    }
}

// ============================================================================
// 2. Direct-Push-Constant 256-Thread 2 KiB SMEM QKV + RoPE + Direct KV Write
//    Hot pointers in 88 B push constants (cycle-0 4x LDG.128 prefetch!) + 0-barrier meta!
// ============================================================================
struct FastQkvEpSlab {
    Ptr<float, Access.Read> q_scale;
    Ptr<float, Access.Read> k_scale;
    Ptr<float, Access.Read> v_scale;
    Ptr<float, Access.Read> q_bias;
    Ptr<float, Access.Read> k_bias;
    Ptr<float, Access.Read> v_bias;
    Ptr<float> q_out;
    Ptr<FastKvScalar> k_cache;
    Ptr<FastKvScalar> v_cache;
    Ptr<float, Access.Read> cos_tbl;
    Ptr<float, Access.Read> sin_tbl;
    Ptr<uint, Access.Read> step;
    uint k_head_stride;
    uint k_row_stride;
    uint v_head_stride;
    uint v_row_stride;
    uint max_ctx;
    uint pad;
};

struct FastQkvDirectArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float2, Access.Read> meta_in;
    Ptr<uint4, Access.Read> qw;
    Ptr<uint4, Access.Read> kw;
    Ptr<uint4, Access.Read> vw;
    Ptr<FastQkvEpSlab, Access.Read> ep;
    uint q_pairs;
    uint kv_pairs;
    uint k16;
    uint half_dim;
    uint meta_count;
    uint flags;
    float eps;
    uint grid_x;
};

void write_fast_qkv_ep(Ptr<FastQkvEpSlab, Access.Read> ep, uint flags, uint half_dim,
                       bool is_q, bool is_v, uint h, uint d, uint row, int2 tot, float scale) {
    Ptr<float, Access.Read> ws = is_q ? ep[0].q_scale : (is_v ? ep[0].v_scale : ep[0].k_scale);
    Ptr<float, Access.Read> bs = is_q ? ep[0].q_bias : (is_v ? ep[0].v_bias : ep[0].k_bias);
    float y0 = EpQuantScale::apply_scales(float(tot.x), ws[row], scale);
    float y1 = EpQuantScale::apply_scales(float(tot.y), ws[row + half_dim], scale);
    if (bs != nullptr) { y0 += bs[row]; y1 += bs[row + half_dim]; }
    if (!is_v) {
        uint pos = ep[0].step[1];
        uint64_t ridx = uint64_t(pos) * half_dim + d;
        float ry0, ry1;
        rope_rotate_pair(y0, y1, ep[0].cos_tbl[ridx], ep[0].sin_tbl[ridx], ry0, ry1);
        y0 = ry0; y1 = ry1;
    }
    if (is_q) {
        ep[0].q_out[row] = y0;
        ep[0].q_out[row + half_dim] = y1;
    } else {
        uint kv_pos = ep[0].step[2];
        uint kv_slot = ((flags & 4u) != 0u) ? (kv_pos % ep[0].max_ctx) : kv_pos;
        if (!is_v) {
            Ptr<FastKvScalar> kd = ep[0].k_cache + uint64_t(h) * ep[0].k_head_stride +
                                   uint64_t(kv_slot) * ep[0].k_row_stride;
            store_fkv1(kd + d, y0);
            store_fkv1(kd + d + half_dim, y1);
        } else {
            Ptr<FastKvScalar> vd = ep[0].v_cache + uint64_t(h) * ep[0].v_head_stride +
                                   uint64_t(kv_slot) * ep[0].v_row_stride;
            store_fkv1(vd + d, y0);
            store_fkv1(vd + d + half_dim, y1);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_qkv_f32(uniform FastQkvDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint total_pairs = a.q_pairs + 2u * a.kv_pairs;
    uint gx = a.grid_x;
    uint start, end;
    wg_slice_range(total_pairs, gx, gid.x, start, end);

    uint job0 = start + wave;
    bool v0 = (job0 < end) && (a.k16 <= kFastSmall16);
    bool is_q0 = job0 < a.q_pairs;
    bool is_v0 = job0 >= a.q_pairs + a.kv_pairs;
    uint pair0 = is_q0 ? job0 : (job0 - a.q_pairs - (is_v0 ? a.kv_pairs : 0u));
    uint d0 = v0 ? (pair0 % a.half_dim) : 0u;
    uint h0 = v0 ? (pair0 / a.half_dim) : 0u;
    uint row0 = h0 * (2u * a.half_dim) + d0;
    Ptr<uint4, Access.Read> w0 = is_q0 ? a.qw : (is_v0 ? a.vw : a.kw);
    Ptr<uint4, Access.Read> lo0 = w0 + uint64_t(row0) * a.k16;
    Ptr<uint4, Access.Read> hi0 = lo0 + uint64_t(a.half_dim) * a.k16;
    uint4 plo0 = (v0 && lane < a.k16) ? load_a16(lo0 + lane) : uint4(0u);
    uint4 phi0 = (v0 && lane < a.k16) ? load_a16(hi0 + lane) : uint4(0u);
    uint4 plo1 = (v0 && lane + 32u < a.k16) ? load_a16(lo0 + lane + 32u) : uint4(0u);
    uint4 phi1 = (v0 && lane + 32u < a.k16) ? load_a16(hi0 + lane + 32u) : uint4(0u);

    float scale = 0.0f, mul = 0.0f;
    load_rms_meta_8w(a.meta_in, a.meta_count, a.k16 << 4u, a.eps, tid, lane, wave, scale, mul);
    bool has_w = (a.flags & 2u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;

    if (a.k16 <= kFastSmall16) {
        fill_rms_s(a.x, a.norm_w, 0u, a.k16 << 2u, mul, has_w, uoff, tid, lane);
        if (v0) {
            int2 sum = int2(0, 0);
            dot_pair_s_pref2(lo0, hi0, plo0, phi0, plo1, phi1, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_qkv_ep(a.ep, a.flags, a.half_dim, is_q0, is_v0, h0, d0, row0, sum, scale);
        }
        for (uint job = start + kFastWarps8 + wave; job < end; job += kFastWarps8) {
            bool is_q = job < a.q_pairs;
            bool is_v = job >= a.q_pairs + a.kv_pairs;
            uint pair = is_q ? job : (job - a.q_pairs - (is_v ? a.kv_pairs : 0u));
            uint d = pair % a.half_dim;
            uint h = pair / a.half_dim;
            uint row = h * (2u * a.half_dim) + d;
            Ptr<uint4, Access.Read> w = is_q ? a.qw : (is_v ? a.vw : a.kw);
            Ptr<uint4, Access.Read> lo = w + uint64_t(row) * a.k16;
            Ptr<uint4, Access.Read> hi = lo + uint64_t(a.half_dim) * a.k16;
            int2 sum = int2(0, 0);
            dot_pair_s_full(lo, hi, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_qkv_ep(a.ep, a.flags, a.half_dim, is_q, is_v, h, d, row, sum, scale);
        }
        return;
    }

    for (uint base = start; base < end; base += kFastWarps8) {
        uint job = base + wave;
        bool valid = job < end;
        bool is_q = job < a.q_pairs;
        bool is_v = job >= a.q_pairs + a.kv_pairs;
        uint pair = is_q ? job : (job - a.q_pairs - (is_v ? a.kv_pairs : 0u));
        uint d = valid ? (pair % a.half_dim) : 0u;
        uint h = valid ? (pair / a.half_dim) : 0u;
        uint row = h * (2u * a.half_dim) + d;
        Ptr<uint4, Access.Read> w = is_q ? a.qw : (is_v ? a.vw : a.kw);
        Ptr<uint4, Access.Read> lo = w + uint64_t(row) * a.k16;
        Ptr<uint4, Access.Read> hi = lo + uint64_t(a.half_dim) * a.k16;
        int2 sum = int2(0, 0);
        for (uint t16 = 0u; t16 < a.k16; t16 += kFastSmall16) {
            uint len16 = min(kFastSmall16, a.k16 - t16);
            fill_rms_s(a.x, a.norm_w, t16 << 2u, len16 << 2u, mul, has_w, uoff, tid, lane);
            if (valid) dot_pair_s_tile(lo, hi, t16, len16, lane, sum);
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_qkv_ep(a.ep, a.flags, a.half_dim, is_q, is_v, h, d, row, sum, scale);
        }
    }
}

// ============================================================================
// 3. Direct-Push-Constant 1-Barrier SDPA (2-Key Unrolled GQA-2 4-Slice + Aligned Split-KV)
// ============================================================================
struct FastSdpaArgs {
    Ptr<float, Access.Read> q;
    Ptr<FastKvScalar, Access.Read> k_cache;
    Ptr<FastKvScalar, Access.Read> v_cache;
    Ptr<float> out_buf;
    Ptr<float2> meta_out;
    Ptr<uint, Access.Read> step;
    Ptr<uint, Access.Read> indirect_entry;
    uint n_heads;
    uint gqa_group;
    uint head_dim;
    uint k_head_stride;
    uint k_row_stride;
    uint v_head_stride;
    uint v_row_stride;
    uint max_ctx;
    uint sliding_window;
    uint causal_flags;
    uint part_stride;
    uint is_split_stage;
    float scale;
    uint pad;
};

void fast_sdpa_gqa2_4slice<let D : uint>(FastSdpaArgs a, uint pair_idx, uint slice,
                                         DenseRangeIter keys, uint tid, uint lane, uint wave) {
    static const uint slice_vecs = D / 16u;
    static const uint lanes_per_key = slice_vecs;
    static const uint keys_per_wg = kFastWg256 / lanes_per_key;

    uint channel = lane % lanes_per_key;
    uint key_in_wg = tid / lanes_per_key;
    uint h0 = pair_idx * 2u;
    uint h1 = h0 + 1u;
    uint kvh = h0 / a.gqa_group;
    Ptr<float4, Access.Read> q0p = Ptr<float4, Access.Read>(a.q + uint64_t(h0) * D);
    Ptr<float4, Access.Read> q1p = Ptr<float4, Access.Read>(a.q + uint64_t(h1) * D);
    Ptr<FastKvScalar, Access.Read> k_head = a.k_cache + uint64_t(kvh) * a.k_head_stride;
    Ptr<FastKvScalar, Access.Read> v_head = a.v_cache + uint64_t(kvh) * a.v_head_stride;

    float4 qa0 = load_a16(q0p + channel);
    float4 qa1 = load_a16(q0p + slice_vecs + channel);
    float4 qa2 = load_a16(q0p + 2u * slice_vecs + channel);
    float4 qa3 = load_a16(q0p + 3u * slice_vecs + channel);
    float4 qb0 = load_a16(q1p + channel);
    float4 qb1 = load_a16(q1p + slice_vecs + channel);
    float4 qb2 = load_a16(q1p + 2u * slice_vecs + channel);
    float4 qb3 = load_a16(q1p + 3u * slice_vecs + channel);

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float ma = kFastNegInf, la = 0.0f;
    float mb = kFastNegInf, lb = 0.0f;
    float scale_log2 = a.scale * kFastLog2E;
    uint count = keys.count();
    uint v_off = slice * slice_vecs + channel;

    // 2-key unrolled loop: doubles in-flight K/V LDG latency hiding and cuts exp2 rescaling by 2x!
    uint t = key_in_wg;
    for (; t + keys_per_wg < count; t += 2u * keys_per_wg) {
        uint pos0 = keys.key_index(t);
        uint pos1 = keys.key_index(t + keys_per_wg);
        Ptr<FastKvVec4, Access.Read> kr0 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos0) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> kr1 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos1) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr0 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos0) * a.v_row_stride);
        Ptr<FastKvVec4, Access.Read> vr1 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos1) * a.v_row_stride);

        float4 k00 = load_fkv4(kr0 + channel);
        float4 k01 = load_fkv4(kr0 + slice_vecs + channel);
        float4 k02 = load_fkv4(kr0 + 2u * slice_vecs + channel);
        float4 k03 = load_fkv4(kr0 + 3u * slice_vecs + channel);
        float4 k10 = load_fkv4(kr1 + channel);
        float4 k11 = load_fkv4(kr1 + slice_vecs + channel);
        float4 k12 = load_fkv4(kr1 + 2u * slice_vecs + channel);
        float4 k13 = load_fkv4(kr1 + 3u * slice_vecs + channel);
        float4 vv0 = load_fkv4(vr0 + v_off);
        float4 vv1 = load_fkv4(vr1 + v_off);

        float da0 = dot(qa0, k00) + dot(qa1, k01) + dot(qa2, k02) + dot(qa3, k03);
        float db0 = dot(qb0, k00) + dot(qb1, k01) + dot(qb2, k02) + dot(qb3, k03);
        float da1 = dot(qa0, k10) + dot(qa1, k11) + dot(qa2, k12) + dot(qa3, k13);
        float db1 = dot(qb0, k10) + dot(qb1, k11) + dot(qb2, k12) + dot(qb3, k13);
        [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) {
            da0 += WaveReadLaneAt(da0, lane ^ sh);
            db0 += WaveReadLaneAt(db0, lane ^ sh);
            da1 += WaveReadLaneAt(da1, lane ^ sh);
            db1 += WaveReadLaneAt(db1, lane ^ sh);
        }

        float sa0 = da0 * scale_log2, sa1 = da1 * scale_log2;
        float ma_n = max(ma, max(sa0, sa1));
        float aa = (la > 0.0f) ? exp2(ma - ma_n) : 0.0f;
        float pa0 = exp2(sa0 - ma_n), pa1 = exp2(sa1 - ma_n);
        la = la * aa + (pa0 + pa1); ma = ma_n;

        float sb0 = db0 * scale_log2, sb1 = db1 * scale_log2;
        float mb_n = max(mb, max(sb0, sb1));
        float ab = (lb > 0.0f) ? exp2(mb - mb_n) : 0.0f;
        float pb0 = exp2(sb0 - mb_n), pb1 = exp2(sb1 - mb_n);
        lb = lb * ab + (pb0 + pb1); mb = mb_n;

        acc0 = fma(float4(pa1), vv1, fma(float4(pa0), vv0, acc0 * aa));
        acc1 = fma(float4(pb1), vv1, fma(float4(pb0), vv0, acc1 * ab));
    }
    if (t < count) {
        uint pos = keys.key_index(t);
        Ptr<FastKvVec4, Access.Read> kr = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos) * a.v_row_stride);
        float4 k0 = load_fkv4(kr + channel);
        float4 k1 = load_fkv4(kr + slice_vecs + channel);
        float4 k2 = load_fkv4(kr + 2u * slice_vecs + channel);
        float4 k3 = load_fkv4(kr + 3u * slice_vecs + channel);
        float4 vv = load_fkv4(vr + v_off);

        float da = dot(qa0, k0) + dot(qa1, k1) + dot(qa2, k2) + dot(qa3, k3);
        float db = dot(qb0, k0) + dot(qb1, k1) + dot(qb2, k2) + dot(qb3, k3);
        [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) {
            da += WaveReadLaneAt(da, lane ^ sh);
            db += WaveReadLaneAt(db, lane ^ sh);
        }
        float sa = da * scale_log2;
        float ma_n = max(ma, sa);
        float aa = (la > 0.0f) ? exp2(ma - ma_n) : 0.0f;
        float pa = exp2(sa - ma_n);
        la = la * aa + pa; ma = ma_n;

        float sb = db * scale_log2;
        float mb_n = max(mb, sb);
        float ab = (lb > 0.0f) ? exp2(mb - mb_n) : 0.0f;
        float pb = exp2(sb - mb_n);
        lb = lb * ab + pb; mb = mb_n;

        acc0 = fma(float4(pa), vv, acc0 * aa);
        acc1 = fma(float4(pb), vv, acc1 * ab);
    }

    [ForceUnroll] for (uint sh = lanes_per_key; sh < 32u; sh <<= 1u) {
        float oma = WaveReadLaneAt(ma, lane ^ sh);
        float ola = WaveReadLaneAt(la, lane ^ sh);
        float hia = max(ma, oma);
        float fa0 = (la > 0.0f) ? exp2(ma - hia) : 0.0f;
        float fa1 = (ola > 0.0f) ? exp2(oma - hia) : 0.0f;
        ma = hia; la = la * fa0 + ola * fa1;
        acc0 = acc0 * fa0 + WaveReadLaneAt(acc0, lane ^ sh) * fa1;

        float omb = WaveReadLaneAt(mb, lane ^ sh);
        float olb = WaveReadLaneAt(lb, lane ^ sh);
        float hib = max(mb, omb);
        float fb0 = (lb > 0.0f) ? exp2(mb - hib) : 0.0f;
        float fb1 = (olb > 0.0f) ? exp2(omb - hib) : 0.0f;
        mb = hib; lb = lb * fb0 + olb * fb1;
        acc1 = acc1 * fb0 + WaveReadLaneAt(acc1, lane ^ sh) * fb1;
    }

    if (lane == 0u) { s_sdpa_m[wave] = ma; s_sdpa_l[wave] = la; s_sdpa_m2[wave] = mb; s_sdpa_l2[wave] = lb; }
    if (lane < slice_vecs) {
        s_sdpa_gval[wave * slice_vecs + lane] = acc0;
        s_sdpa_gval[(8u + wave) * slice_vecs + lane] = acc1;
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        float lmax = 0.0f;
        if (lane < slice_vecs) {
            float mta = kFastNegInf, mtb = kFastNegInf;
            [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
                mta = max(mta, s_sdpa_m[w]); mtb = max(mtb, s_sdpa_m2[w]);
            }
            float lta = 0.0f, ltb = 0.0f;
            float4 ata = float4(0.0f), atb = float4(0.0f);
            [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
                float lwa = s_sdpa_l[w];
                if (lwa > 0.0f) {
                    float fa = exp2(s_sdpa_m[w] - mta);
                    lta = fma(lwa, fa, lta);
                    ata = fma(float4(fa), s_sdpa_gval[w * slice_vecs + lane], ata);
                }
                float lwb = s_sdpa_l2[w];
                if (lwb > 0.0f) {
                    float fb = exp2(s_sdpa_m2[w] - mtb);
                    ltb = fma(lwb, fb, ltb);
                    atb = fma(float4(fb), s_sdpa_gval[(8u + w) * slice_vecs + lane], atb);
                }
            }
            float4 ova = (lta > 0.0f) ? (ata / lta) : float4(0.0f);
            float4 ovb = (ltb > 0.0f) ? (atb / ltb) : float4(0.0f);
            store_a16(Ptr<float4>(a.out_buf + uint64_t(h0) * D) + slice * slice_vecs + lane, ova);
            store_a16(Ptr<float4>(a.out_buf + uint64_t(h1) * D) + slice * slice_vecs + lane, ovb);
            float4 av = max(abs(ova), abs(ovb));
            lmax = max(max(av.x, av.y), max(av.z, av.w));
        }
        float samax = WaveActiveMax(lmax);
        if (lane == 0u) a.meta_out[pair_idx * 4u + slice] = float2(samax, 0.0f);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_gqa2_f32(uniform FastSdpaArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint pair_idx = gid.x;
    uint slice = gid.y;
    if (pair_idx * 2u + 1u >= a.n_heads || slice >= 4u) return;
    uint kv_pos = a.step[2];
    DenseRangeIter iter = make_dense_range_iter(
        kv_pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal_flags);
    if (iter.count() == 0u) {
        uint q_hd = a.head_dim >> 2u;
        Ptr<float> d0 = a.out_buf + uint64_t(pair_idx * 2u) * a.head_dim + uint64_t(slice) * q_hd;
        Ptr<float> d1 = d0 + a.head_dim;
        for (uint d = gtid.x; d < q_hd; d += kFastWg256) { d0[d] = 0.0f; d1[d] = 0.0f; }
        if (gtid.x == 0u) a.meta_out[pair_idx * 4u + slice] = float2(0.0f, 0.0f);
        return;
    }
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    if (a.head_dim == 64u) fast_sdpa_gqa2_4slice<64u>(a, pair_idx, slice, iter, tid, lane, wave);
    else fast_sdpa_gqa2_4slice<128u>(a, pair_idx, slice, iter, tid, lane, wave);
}

void fast_sdpa_slice_core<let D : uint>(FastSdpaArgs a, uint h, uint slice,
                                        DenseRangeIter keys, uint tid, uint lane, uint wave) {
    static const uint slice_vecs = D / 8u;
    static const uint lanes_per_key = (D == 256u) ? 16u : slice_vecs;
    static const uint vecs_per_lane = slice_vecs / lanes_per_key;
    static const uint keys_per_wg = kFastWg256 / lanes_per_key;

    uint channel = lane % lanes_per_key;
    uint key_in_wg = tid / lanes_per_key;
    uint kvh = h / a.gqa_group;
    Ptr<float4, Access.Read> query = Ptr<float4, Access.Read>(a.q + uint64_t(h) * D);
    Ptr<FastKvScalar, Access.Read> k_head = a.k_cache + uint64_t(kvh) * a.k_head_stride;
    Ptr<FastKvScalar, Access.Read> v_head = a.v_cache + uint64_t(kvh) * a.v_head_stride;

    float4 q0[vecs_per_lane], q1[vecs_per_lane], acc[vecs_per_lane];
    [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
        uint c_lo = u * lanes_per_key + channel;
        q0[u] = load_a16(query + c_lo);
        q1[u] = load_a16(query + slice_vecs + c_lo);
        acc[u] = float4(0.0f);
    }

    float scale_log2 = a.scale * kFastLog2E;
    float m = kFastNegInf;
    float l = 0.0f;
    uint count = keys.count();
    uint t = key_in_wg;
    for (; t + keys_per_wg < count; t += 2u * keys_per_wg) {
        uint pos0 = keys.key_index(t);
        uint pos1 = keys.key_index(t + keys_per_wg);
        Ptr<FastKvVec4, Access.Read> kr0 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos0) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> kr1 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos1) * a.k_row_stride);
        float d0 = 0.0f, d1 = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint c_lo = u * lanes_per_key + channel;
            d0 += dot(q0[u], load_fkv4(kr0 + c_lo)) + dot(q1[u], load_fkv4(kr0 + slice_vecs + c_lo));
            d1 += dot(q0[u], load_fkv4(kr1 + c_lo)) + dot(q1[u], load_fkv4(kr1 + slice_vecs + c_lo));
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            d0 += WaveReadLaneAt(d0, lane ^ step);
            d1 += WaveReadLaneAt(d1, lane ^ step);
        }
        float s0 = d0 * scale_log2, s1 = d1 * scale_log2;
        float m_new = max(m, max(s0, s1));
        float alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
        float p0 = exp2(s0 - m_new), p1 = exp2(s1 - m_new);
        l = l * alpha + (p0 + p1); m = m_new;
        Ptr<FastKvVec4, Access.Read> vr0 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos0) * a.v_row_stride);
        Ptr<FastKvVec4, Access.Read> vr1 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos1) * a.v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p1), load_fkv4(vr1 + v_idx),
                         fma(float4(p0), load_fkv4(vr0 + v_idx), acc[u] * alpha));
        }
    }
    if (t < count) {
        uint pos = keys.key_index(t);
        Ptr<FastKvVec4, Access.Read> kr = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos) * a.k_row_stride);
        float dot_qk = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint c_lo = u * lanes_per_key + channel;
            dot_qk += dot(q0[u], load_fkv4(kr + c_lo)) + dot(q1[u], load_fkv4(kr + slice_vecs + c_lo));
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            dot_qk += WaveReadLaneAt(dot_qk, lane ^ step);
        }
        float score = dot_qk * scale_log2;
        float m_new = max(m, score);
        float alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
        float p = exp2(score - m_new);
        l = l * alpha + p; m = m_new;
        Ptr<FastKvVec4, Access.Read> vr = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos) * a.v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p), load_fkv4(vr + v_idx), acc[u] * alpha);
        }
    }

    [ForceUnroll] for (uint step = lanes_per_key; step < 32u; step <<= 1u) {
        float om = WaveReadLaneAt(m, lane ^ step);
        float ol = WaveReadLaneAt(l, lane ^ step);
        float hi = max(m, om);
        float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
        float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
        m = hi; l = l * fa + ol * fb;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            acc[u] = acc[u] * fa + WaveReadLaneAt(acc[u], lane ^ step) * fb;
        }
    }

    if (lane == 0u) { s_sdpa_m[wave] = m; s_sdpa_l[wave] = l; }
    if (lane < lanes_per_key) {
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            s_sdpa_lval[wave * slice_vecs + u * lanes_per_key + lane] = acc[u];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        float la = 0.0f;
        if (lane < slice_vecs) {
            float m_tot = kFastNegInf;
            [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) m_tot = max(m_tot, s_sdpa_m[w]);
            float l_tot = 0.0f;
            float4 a_tot = float4(0.0f);
            [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
                float lw = s_sdpa_l[w];
                if (lw > 0.0f) {
                    float fb = exp2(s_sdpa_m[w] - m_tot);
                    l_tot = fma(lw, fb, l_tot);
                    a_tot = fma(float4(fb), s_sdpa_lval[w * slice_vecs + lane], a_tot);
                }
            }
            float4 ov = (l_tot > 0.0f) ? (a_tot / l_tot) : float4(0.0f);
            store_a16(Ptr<float4>(a.out_buf + uint64_t(h) * D) + slice * slice_vecs + lane, ov);
            float4 av = abs(ov);
            la = max(max(av.x, av.y), max(av.z, av.w));
        }
        float samax = WaveActiveMax(la);
        if (lane == 0u) a.meta_out[h * 2u + slice] = float2(samax, 0.0f);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_short_f32(uniform FastSdpaArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x;
    uint slice = gid.y;
    if (h >= a.n_heads || slice >= 2u) return;
    uint kv_pos = a.step[2];
    DenseRangeIter iter = make_dense_range_iter(
        kv_pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal_flags);
    if (iter.count() == 0u) {
        uint half_hd = a.head_dim >> 1u;
        Ptr<float> dst = a.out_buf + uint64_t(h) * a.head_dim + uint64_t(slice) * half_hd;
        for (uint d = gtid.x; d < half_hd; d += kFastWg256) dst[d] = 0.0f;
        if (gtid.x == 0u) a.meta_out[h * 2u + slice] = float2(0.0f, 0.0f);
        return;
    }
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    if (a.head_dim == 64u) fast_sdpa_slice_core<64u>(a, h, slice, iter, tid, lane, wave);
    else if (a.head_dim == 128u) fast_sdpa_slice_core<128u>(a, h, slice, iter, tid, lane, wave);
    else if (a.head_dim == 32u) fast_sdpa_slice_core<32u>(a, h, slice, iter, tid, lane, wave);
    else fast_sdpa_slice_core<256u>(a, h, slice, iter, tid, lane, wave);
}

void fast_sdpa_online<let D : uint>(FastSdpaArgs a, uint h, uint sp,
                                    uint n_splits, DenseRangeIter keys, uint lane, uint wave) {
    static const uint active_warps = kFastWarps8; // All 8 warps active up to D=256 (8 KiB SMEM)
    static const uint lanes_per_key = (D >= 128u) ? 16u : 8u;
    static const uint keys_per_wave = 32u / lanes_per_key;
    static const uint vecs_per_lane = D / (4u * lanes_per_key);
    static const uint tile_keys = active_warps * keys_per_wave;

    uint kvh = h / a.gqa_group;
    Ptr<float4, Access.Read> q4 = Ptr<float4, Access.Read>(a.q + uint64_t(h) * D);
    Ptr<FastKvScalar, Access.Read> k_head = a.k_cache + uint64_t(kvh) * a.k_head_stride;
    Ptr<FastKvScalar, Access.Read> v_head = a.v_cache + uint64_t(kvh) * a.v_head_stride;

    uint channel = lane % lanes_per_key;
    uint key = lane / lanes_per_key;
    uint key_in_wg = wave * keys_per_wave + key;
    float4 qv[vecs_per_lane], acc[vecs_per_lane];
    [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
        qv[j] = load_a16(q4 + channel + j * lanes_per_key);
        acc[j] = float4(0.0f);
    }
    float scale_log2 = a.scale * kFastLog2E;
    float high = kFastNegInf;
    float mass = 0.0f;
    uint total = keys.count();

    // 2-key unrolled per-lane online softmax: doubles KV LDG overlap & halves exp2 rescaling!
    uint t = key_in_wg;
    for (; t + tile_keys < total; t += 2u * tile_keys) {
        uint ki0 = keys.key_index(t);
        uint ki1 = keys.key_index(t + tile_keys);
        Ptr<FastKvVec4, Access.Read> kr0 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(ki0) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> kr1 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(ki1) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr0 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(ki0) * a.v_row_stride);
        Ptr<FastKvVec4, Access.Read> vr1 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(ki1) * a.v_row_stride);
        float4 k0[vecs_per_lane], k1[vecs_per_lane], v0[vecs_per_lane], v1[vecs_per_lane];
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            uint off = channel + j * lanes_per_key;
            k0[j] = load_fkv4(kr0 + off);
            k1[j] = load_fkv4(kr1 + off);
            v0[j] = load_fkv4(vr0 + off);
            v1[j] = load_fkv4(vr1 + off);
        }
        float d0 = 0.0f, d1 = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            d0 += dot(qv[j], k0[j]);
            d1 += dot(qv[j], k1[j]);
        }
        [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) {
            d0 += WaveReadLaneAt(d0, lane ^ sh);
            d1 += WaveReadLaneAt(d1, lane ^ sh);
        }
        float s0 = d0 * scale_log2, s1 = d1 * scale_log2;
        float nh = max(high, max(s0, s1));
        float alpha = (mass > 0.0f) ? exp2(high - nh) : 0.0f;
        float p0 = exp2(s0 - nh), p1 = exp2(s1 - nh);
        mass = mass * alpha + (p0 + p1);
        high = nh;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc[j] = fma(float4(p1), v1[j], fma(float4(p0), v0[j], acc[j] * alpha));
        }
    }
    if (t < total) {
        uint ki = keys.key_index(t);
        Ptr<FastKvVec4, Access.Read> kr = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(ki) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(ki) * a.v_row_stride);
        float d0 = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            d0 += dot(qv[j], load_fkv4(kr + channel + j * lanes_per_key));
        }
        [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) {
            d0 += WaveReadLaneAt(d0, lane ^ sh);
        }
        float sc = d0 * scale_log2;
        float nh = max(high, sc);
        float alpha = (mass > 0.0f) ? exp2(high - nh) : 0.0f;
        float p0 = exp2(sc - nh);
        mass = mass * alpha + p0;
        high = nh;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc[j] = fma(float4(p0), load_fkv4(vr + channel + j * lanes_per_key), acc[j] * alpha);
        }
    }
    // Exact online log-sum-exp merge across the keys_per_wave groups in each warp.
    [ForceUnroll] for (uint sh = lanes_per_key; sh < 32u; sh <<= 1u) {
        float om = WaveReadLaneAt(high, lane ^ sh);
        float ol = WaveReadLaneAt(mass, lane ^ sh);
        float hi = max(high, om);
        float fa = (mass > 0.0f) ? exp2(high - hi) : 0.0f;
        float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
        high = hi;
        mass = mass * fa + ol * fb;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc[j] = acc[j] * fa + WaveReadLaneAt(acc[j], lane ^ sh) * fb;
        }
    }
    if (lane == 0u) { s_sdpa_m[wave] = high; s_sdpa_l[wave] = mass; }
    if (key == 0u) {
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            s_sdpa_lval[wave * (D / 4u) + channel + j * lanes_per_key] = acc[j];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        float high_all = kFastNegInf;
        [ForceUnroll] for (uint w = 0u; w < active_warps; ++w) high_all = max(high_all, s_sdpa_m[w]);
        float mass_all = 0.0f;
        [ForceUnroll] for (uint w = 0u; w < active_warps; ++w) {
            float fw = (s_sdpa_l[w] == 0.0f) ? 0.0f : exp2(s_sdpa_m[w] - high_all);
            s_m8_a[w] = fw;
            mass_all += s_sdpa_l[w] * fw;
        }
        Ptr<float> dst = a.out_buf + (uint64_t(h) * n_splits + sp) * a.part_stride;
        if (lane == 0u) { dst[0] = high_all; dst[1] = mass_all; }
        Ptr<float4> dst4 = Ptr<float4>(dst + 4u);
        for (uint vi = lane; vi < D / 4u; vi += 32u) {
            float4 val = float4(0.0f);
            [ForceUnroll] for (uint w = 0u; w < active_warps; ++w) {
                val = fma(s_sdpa_lval[w * (D / 4u) + vi], float4(s_m8_a[w]), val);
            }
            store_a16(dst4 + vi, val);
        }
    }
}

void fast_sdpa_gqa2_split<let D : uint>(FastSdpaArgs a, uint pair_idx, uint sp,
                                        uint n_splits, DenseRangeIter keys, uint lane, uint wave) {
    static const uint lanes_per_key = 16u;
    static const uint keys_per_wave = 2u;
    static const uint vecs_per_lane = D / 64u; // 1 for D=64, 2 for D=128
    static const uint tile_keys = kFastWarps8 * keys_per_wave; // 16 keys/iter

    uint h0 = pair_idx * 2u;
    uint h1 = h0 + 1u;
    uint kvh = h0 / a.gqa_group;
    Ptr<float4, Access.Read> q0p = Ptr<float4, Access.Read>(a.q + uint64_t(h0) * D);
    Ptr<float4, Access.Read> q1p = Ptr<float4, Access.Read>(a.q + uint64_t(h1) * D);
    Ptr<FastKvScalar, Access.Read> k_head = a.k_cache + uint64_t(kvh) * a.k_head_stride;
    Ptr<FastKvScalar, Access.Read> v_head = a.v_cache + uint64_t(kvh) * a.v_head_stride;

    uint channel = lane & 15u;
    uint ksub = lane >> 4u;
    uint key_in_wg = wave * keys_per_wave + ksub;

    float4 qa[vecs_per_lane], qb[vecs_per_lane], acc0[vecs_per_lane], acc1[vecs_per_lane];
    [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
        qa[j] = load_a16(q0p + channel + j * lanes_per_key);
        qb[j] = load_a16(q1p + channel + j * lanes_per_key);
        acc0[j] = float4(0.0f);
        acc1[j] = float4(0.0f);
    }

    float scale_log2 = a.scale * kFastLog2E;
    float ma = kFastNegInf, la = 0.0f;
    float mb = kFastNegInf, lb = 0.0f;
    uint count = keys.count();

    uint t = key_in_wg;
    for (; t + tile_keys < count; t += 2u * tile_keys) {
        uint pos0 = keys.key_index(t);
        uint pos1 = keys.key_index(t + tile_keys);
        Ptr<FastKvVec4, Access.Read> kr0 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos0) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> kr1 = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos1) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr0 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos0) * a.v_row_stride);
        Ptr<FastKvVec4, Access.Read> vr1 = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos1) * a.v_row_stride);

        float4 k0[vecs_per_lane], k1[vecs_per_lane], v0[vecs_per_lane], v1[vecs_per_lane];
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            uint off = channel + j * lanes_per_key;
            k0[j] = load_fkv4(kr0 + off);
            k1[j] = load_fkv4(kr1 + off);
            v0[j] = load_fkv4(vr0 + off);
            v1[j] = load_fkv4(vr1 + off);
        }

        float da0 = 0.0f, db0 = 0.0f, da1 = 0.0f, db1 = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            da0 += dot(qa[j], k0[j]); db0 += dot(qb[j], k0[j]);
            da1 += dot(qa[j], k1[j]); db1 += dot(qb[j], k1[j]);
        }
        [ForceUnroll] for (uint sh = 8u; sh > 0u; sh >>= 1u) {
            da0 += WaveReadLaneAt(da0, lane ^ sh);
            db0 += WaveReadLaneAt(db0, lane ^ sh);
            da1 += WaveReadLaneAt(da1, lane ^ sh);
            db1 += WaveReadLaneAt(db1, lane ^ sh);
        }

        float sa0 = da0 * scale_log2, sa1 = da1 * scale_log2;
        float ma_n = max(ma, max(sa0, sa1));
        float aa = (la > 0.0f) ? exp2(ma - ma_n) : 0.0f;
        float pa0 = exp2(sa0 - ma_n), pa1 = exp2(sa1 - ma_n);
        la = la * aa + (pa0 + pa1); ma = ma_n;

        float sb0 = db0 * scale_log2, sb1 = db1 * scale_log2;
        float mb_n = max(mb, max(sb0, sb1));
        float ab = (lb > 0.0f) ? exp2(mb - mb_n) : 0.0f;
        float pb0 = exp2(sb0 - mb_n), pb1 = exp2(sb1 - mb_n);
        lb = lb * ab + (pb0 + pb1); mb = mb_n;

        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc0[j] = fma(float4(pa1), v1[j], fma(float4(pa0), v0[j], acc0[j] * aa));
            acc1[j] = fma(float4(pb1), v1[j], fma(float4(pb0), v0[j], acc1[j] * ab));
        }
    }
    if (t < count) {
        uint pos = keys.key_index(t);
        Ptr<FastKvVec4, Access.Read> kr = Ptr<FastKvVec4, Access.Read>(k_head + uint64_t(pos) * a.k_row_stride);
        Ptr<FastKvVec4, Access.Read> vr = Ptr<FastKvVec4, Access.Read>(v_head + uint64_t(pos) * a.v_row_stride);
        float4 kv[vecs_per_lane], vv[vecs_per_lane];
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            uint off = channel + j * lanes_per_key;
            kv[j] = load_fkv4(kr + off);
            vv[j] = load_fkv4(vr + off);
        }
        float da = 0.0f, db = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            da += dot(qa[j], kv[j]); db += dot(qb[j], kv[j]);
        }
        [ForceUnroll] for (uint sh = 8u; sh > 0u; sh >>= 1u) {
            da += WaveReadLaneAt(da, lane ^ sh);
            db += WaveReadLaneAt(db, lane ^ sh);
        }
        float sa = da * scale_log2;
        float ma_n = max(ma, sa);
        float aa = (la > 0.0f) ? exp2(ma - ma_n) : 0.0f;
        float pa = exp2(sa - ma_n);
        la = la * aa + pa; ma = ma_n;

        float sb = db * scale_log2;
        float mb_n = max(mb, sb);
        float ab = (lb > 0.0f) ? exp2(mb - mb_n) : 0.0f;
        float pb = exp2(sb - mb_n);
        lb = lb * ab + pb; mb = mb_n;

        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc0[j] = fma(float4(pa), vv[j], acc0[j] * aa);
            acc1[j] = fma(float4(pb), vv[j], acc1[j] * ab);
        }
    }

    // Merge the 2 keys inside each warp (single shuffle step: lane ^ 16u).
    {
        float oma = WaveReadLaneAt(ma, lane ^ 16u);
        float ola = WaveReadLaneAt(la, lane ^ 16u);
        float hia = max(ma, oma);
        float fa0 = (la > 0.0f) ? exp2(ma - hia) : 0.0f;
        float fa1 = (ola > 0.0f) ? exp2(oma - hia) : 0.0f;
        ma = hia; la = la * fa0 + ola * fa1;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc0[j] = acc0[j] * fa0 + WaveReadLaneAt(acc0[j], lane ^ 16u) * fa1;
        }

        float omb = WaveReadLaneAt(mb, lane ^ 16u);
        float olb = WaveReadLaneAt(lb, lane ^ 16u);
        float hib = max(mb, omb);
        float fb0 = (lb > 0.0f) ? exp2(mb - hib) : 0.0f;
        float fb1 = (olb > 0.0f) ? exp2(omb - hib) : 0.0f;
        mb = hib; lb = lb * fb0 + olb * fb1;
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            acc1[j] = acc1[j] * fb0 + WaveReadLaneAt(acc1[j], lane ^ 16u) * fb1;
        }
    }

    if (lane == 0u) {
        s_sdpa_m[wave] = ma; s_sdpa_l[wave] = la;
        s_sdpa_m2[wave] = mb; s_sdpa_l2[wave] = lb;
    }
    if (ksub == 0u) {
        [ForceUnroll] for (uint j = 0u; j < vecs_per_lane; ++j) {
            uint idx = wave * (D / 4u) + channel + j * lanes_per_key;
            s_sdpa_lval[idx] = acc0[j];
            s_sdpa_lval2[idx] = acc1[j];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Warp 0 reduces & writes h0; Warp 1 reduces & writes h1 simultaneously!
    if (wave < 2u) {
        uint h = (wave == 0u) ? h0 : h1;
        float high_all = kFastNegInf;
        [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
            high_all = max(high_all, (wave == 0u) ? s_sdpa_m[w] : s_sdpa_m2[w]);
        }
        float mass_all = 0.0f;
        float fw_arr[8];
        [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
            float lw = (wave == 0u) ? s_sdpa_l[w] : s_sdpa_l2[w];
            float mw = (wave == 0u) ? s_sdpa_m[w] : s_sdpa_m2[w];
            float fw = (lw == 0.0f) ? 0.0f : exp2(mw - high_all);
            fw_arr[w] = fw;
            mass_all += lw * fw;
        }
        Ptr<float> dst = a.out_buf + (uint64_t(h) * n_splits + sp) * a.part_stride;
        if (lane == 0u) { dst[0] = high_all; dst[1] = mass_all; }
        Ptr<float4> dst4 = Ptr<float4>(dst + 4u);
        for (uint vi = lane; vi < D / 4u; vi += 32u) {
            float4 val = float4(0.0f);
            [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
                float4 sv = (wave == 0u) ? s_sdpa_lval[w * (D / 4u) + vi] : s_sdpa_lval2[w * (D / 4u) + vi];
                val = fma(sv, float4(fw_arr[w]), val);
            }
            store_a16(dst4 + vi, val);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_f32(uniform FastSdpaArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint g_heads = a.indirect_entry[11];
    uint n_splits = a.indirect_entry[9];
    uint sp = gid.y;
    if (sp >= n_splits) return;

    uint kv_pos = a.step[2];
    DenseRangeIter full_iter = make_dense_range_iter(
        kv_pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal_flags);
    uint total_kv = full_iter.count();
    uint per_split = (total_kv > 0u) ? (((total_kv - 1u) / n_splits) + 1u) : 0u;
    uint sp_start = sp * per_split;
    uint sp_end = min(sp_start + per_split, total_kv);
    uint sp_len = (sp_start < sp_end) ? (sp_end - sp_start) : 0u;

    if (g_heads == 2u) {
        uint pair_idx = gid.x;
        if (pair_idx * 2u + 1u >= a.n_heads) return;
        if (sp_len == 0u) {
            if (gtid.x == 0u) {
                Ptr<float> d0 = a.out_buf + (uint64_t(pair_idx * 2u) * n_splits + sp) * a.part_stride;
                Ptr<float> d1 = a.out_buf + (uint64_t(pair_idx * 2u + 1u) * n_splits + sp) * a.part_stride;
                d0[0] = kFastNegInf; d0[1] = 0.0f;
                d1[0] = kFastNegInf; d1[1] = 0.0f;
            }
            return;
        }
        DenseRangeIter sub = full_iter.sub_range(sp_start, sp_len);
        uint lane = WaveGetLaneIndex();
        uint wave = WaveGetWaveIndex();
        if (a.head_dim == 64u) fast_sdpa_gqa2_split<64u>(a, pair_idx, sp, n_splits, sub, lane, wave);
        else fast_sdpa_gqa2_split<128u>(a, pair_idx, sp, n_splits, sub, lane, wave);
        return;
    }

    uint h = gid.x;
    if (h >= a.n_heads) return;
    if (sp_len == 0u) {
        Ptr<float> dst = a.out_buf + (uint64_t(h) * n_splits + sp) * a.part_stride;
        if (gtid.x == 0u) { dst[0] = kFastNegInf; dst[1] = 0.0f; }
        return;
    }
    DenseRangeIter sub = full_iter.sub_range(sp_start, sp_len);
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    if (a.head_dim == 64u) fast_sdpa_online<64u>(a, h, sp, n_splits, sub, lane, wave);
    else if (a.head_dim == 128u) fast_sdpa_online<128u>(a, h, sp, n_splits, sub, lane, wave);
    else if (a.head_dim == 32u) fast_sdpa_online<32u>(a, h, sp, n_splits, sub, lane, wave);
    else fast_sdpa_online<256u>(a, h, sp, n_splits, sub, lane, wave);
}

struct FastSdpaReduceArgs {
    Ptr<float, Access.Read> partials;
    Ptr<float> attn_out;
    Ptr<float2> meta_out;
    Ptr<uint, Access.Read> indirect_entry;
    uint n_heads;
    uint head_dim;
    uint part_stride;
    uint pad;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_reduce_f32(uniform FastSdpaReduceArgs a, uint3 gid : SV_GroupID) {
    uint h = gid.x;
    if (h >= a.n_heads) return;
    uint n_splits = a.indirect_entry[9];
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    Ptr<float, Access.Read> base_p = a.partials + uint64_t(h) * n_splits * a.part_stride;

    float mh = kFastNegInf, lh = 0.0f;
    if (lane < n_splits) {
        Ptr<float, Access.Read> sp = base_p + uint64_t(lane) * a.part_stride;
        lh = sp[1];
        mh = (lh > 0.0f) ? sp[0] : kFastNegInf;
    }
    float max_m = WaveActiveMax(mh);
    float w_sp = (lh > 0.0f) ? exp2(mh - max_m) : 0.0f;
    float total_l = WaveActiveSum(lh * w_sp);
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float my_w = (lane < n_splits) ? (w_sp * inv_l) : 0.0f;

    uint d4 = a.head_dim >> 2u;
    uint r_warps = (d4 <= 64u) ? kFastWarps8 : 4u;
    if (wave < r_warps) {
        for (uint vi = lane; vi < d4; vi += 32u) {
            float4 acc = float4(0.0f);
            for (uint s = wave; s < n_splits; s += r_warps) {
                float ws = WaveReadLaneAt(my_w, s);
                if (ws > 0.0f) {
                    Ptr<float4, Access.Read> p4 = Ptr<float4, Access.Read>(
                        base_p + uint64_t(s) * a.part_stride + 4u);
                    acc = fma(load_a16(p4 + vi), float4(ws), acc);
                }
            }
            s_sdpa_lval[wave * d4 + vi] = acc;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        Ptr<float4> dst4 = Ptr<float4>(a.attn_out + uint64_t(h) * a.head_dim);
        float local_amax = 0.0f;
        for (uint vi = lane; vi < d4; vi += 32u) {
            float4 acc = float4(0.0f);
            for (uint w = 0u; w < r_warps; ++w) {
                acc += s_sdpa_lval[w * d4 + vi];
            }
            store_a16(dst4 + vi, acc);
            float4 av = abs(acc);
            local_amax = max(local_amax, max(max(av.x, av.y), max(av.z, av.w)));
        }
        float hamax = WaveActiveMax(local_amax);
        if (lane == 0u) {
            a.meta_out[h * 2u] = float2(hamax, 0.0f);
            a.meta_out[h * 2u + 1u] = float2(0.0f, 0.0f);
        }
    }
}

// ============================================================================
// 4. Direct-Push-Constant 256-Thread Pre-Meta Quant + GEMV + Residual + Meta
//    88 B Push Constants + 4x LDG.128 cycle-0 prefetch + 0-barrier meta (<=128)!
// ============================================================================
struct FastGemvResDirectArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float2, Access.Read> meta_in;
    Ptr<uint4, Access.Read> w;
    Ptr<float, Access.Read> w_scale;
    Ptr<float, Access.Read> bias;
    Ptr<float> residual;
    Ptr<float, Access.Read> next_norm_w;
    Ptr<float2> meta_out;
    uint channels;
    uint k16;
    uint stride16;
    uint meta_count;
    uint next_norm_flags;
    uint grid_x;
};

void write_fast_gemv_pair(FastGemvResDirectArgs a, uint col0, uint col1, bool has1, int2 tot,
                          float scale, bool write_meta, bool next_has_w, float next_uoff,
                          inout float wg_sq, inout float wg_amax) {
    precise float y0 = EpQuantScale::apply_scales(float(tot.x), a.w_scale[col0], scale);
    if (a.bias != nullptr) y0 += a.bias[col0];
    float xv0 = a.residual[col0] + y0;
    a.residual[col0] = xv0;
    if (write_meta) {
        wg_sq += xv0 * xv0;
        float nw0 = next_has_w ? (a.next_norm_w[col0] + next_uoff) : 1.0f;
        wg_amax = max(wg_amax, abs(xv0 * nw0));
    }
    if (has1) {
        precise float y1 = EpQuantScale::apply_scales(float(tot.y), a.w_scale[col1], scale);
        if (a.bias != nullptr) y1 += a.bias[col1];
        float xv1 = a.residual[col1] + y1;
        a.residual[col1] = xv1;
        if (write_meta) {
            wg_sq += xv1 * xv1;
            float nw1 = next_has_w ? (a.next_norm_w[col1] + next_uoff) : 1.0f;
            wg_amax = max(wg_amax, abs(xv1 * nw1));
        }
    }
}

void write_fast_gemv_one(FastGemvResDirectArgs a, uint col, int tot, float scale,
                         bool write_meta, bool next_has_w, float next_uoff,
                         inout float wg_sq, inout float wg_amax) {
    precise float y = EpQuantScale::apply_scales(float(tot), a.w_scale[col], scale);
    if (a.bias != nullptr) y += a.bias[col];
    float xv = a.residual[col] + y;
    a.residual[col] = xv;
    if (write_meta) {
        wg_sq += xv * xv;
        float nw = next_has_w ? (a.next_norm_w[col] + next_uoff) : 1.0f;
        wg_amax = max(wg_amax, abs(xv * nw));
    }
}

// 256-thread (8-warp, 2 rows/warp) straight-line O-proj (K<=2048, end-start<=16, SM-balanced!).
[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_gemv_res_s(uniform FastGemvResDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint start, end;
    wg_slice_range(a.channels, a.grid_x, gid.x, start, end);
    uint col0 = start + wave * 2u;
    uint col1 = col0 + 1u;
    bool has0 = col0 < end;
    bool has1 = col1 < end;
    Ptr<uint4, Access.Read> w0 = a.w + uint64_t(has0 ? col0 : 0u) * a.stride16;
    Ptr<uint4, Access.Read> w1 = has1 ? (a.w + uint64_t(col1) * a.stride16) : w0;

    uint4 pw0a = (has0 && lane < a.k16) ? load_a16(w0 + lane) : uint4(0u);
    uint4 pw1a = (has0 && lane < a.k16) ? load_a16(w1 + lane) : uint4(0u);
    uint4 pw0b = (has0 && lane + 32u < a.k16) ? load_a16(w0 + lane + 32u) : uint4(0u);
    uint4 pw1b = (has0 && lane + 32u < a.k16) ? load_a16(w1 + lane + 32u) : uint4(0u);

    float scale = 0.0f, inv_scale = 0.0f;
    load_amax_meta_8w(a.meta_in, a.meta_count, tid, lane, wave, scale, inv_scale);
    fill_quant_s(a.x, 0u, a.k16 << 2u, inv_scale, tid, lane);

    bool next_has_w = (a.next_norm_flags & 2u) != 0u;
    float next_uoff = ((a.next_norm_flags & 1u) != 0u) ? 1.0f : 0.0f;
    bool write_meta = (a.next_norm_flags & 4u) != 0u;
    float wg_sq = 0.0f, wg_amax = 0.0f;

    if (has0) {
        int2 sum = int2(0, 0);
        dot_pair_s_pref2(w0, w1, pw0a, pw1a, pw0b, pw1b, a.k16, lane, sum);
        sum = WaveActiveSum(sum);
        if (lane == 0u) {
            write_fast_gemv_pair(a, col0, col1, has1, sum, scale,
                                 write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
        }
    }
    if (write_meta) {
        if (lane == 0u) { s_m8_a[wave] = wg_sq; s_m8_b[wave] = wg_amax; }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) {
            float ts = (s_m8_a[0] + s_m8_a[1]) + (s_m8_a[2] + s_m8_a[3]) +
                       (s_m8_a[4] + s_m8_a[5]) + (s_m8_a[6] + s_m8_a[7]);
            float tm = max(max(max(s_m8_b[0], s_m8_b[1]), max(s_m8_b[2], s_m8_b[3])),
                           max(max(s_m8_b[4], s_m8_b[5]), max(s_m8_b[6], s_m8_b[7])));
            a.meta_out[gid.x] = float2(ts, tm);
        }
    }
}

// 512-thread (16-warp, 1 row/warp) SM-balanced Down-proj / wide-K GEMV + Residual + Meta.
[shader("compute")] [numthreads(512, 1, 1)]
void vk_w8_fast_gemv_res(uniform FastGemvResDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint start, end;
    wg_slice_range(a.channels, a.grid_x, gid.x, start, end);

    uint col0 = start + wave;
    bool has0 = (col0 < end) && (a.k16 <= kFastLarge16);
    Ptr<uint4, Access.Read> w0 = a.w + uint64_t(has0 ? col0 : 0u) * a.stride16;

    uint4 p0 = (has0 && lane < a.k16) ? load_a16(w0 + lane) : uint4(0u);
    uint4 p1 = (has0 && lane + 32u < a.k16) ? load_a16(w0 + lane + 32u) : uint4(0u);
    uint4 p2 = (has0 && lane + 64u < a.k16) ? load_a16(w0 + lane + 64u) : uint4(0u);
    uint4 p3 = (has0 && lane + 96u < a.k16) ? load_a16(w0 + lane + 96u) : uint4(0u);

    float scale = 0.0f, inv_scale = 0.0f;
    load_amax_meta_16w(a.meta_in, a.meta_count, tid, lane, wave, scale, inv_scale);

    bool next_has_w = (a.next_norm_flags & 2u) != 0u;
    float next_uoff = ((a.next_norm_flags & 1u) != 0u) ? 1.0f : 0.0f;
    bool write_meta = (a.next_norm_flags & 4u) != 0u;
    float wg_sq = 0.0f, wg_amax = 0.0f;

    if (a.k16 <= kFastLarge16) {
        fill_quant_l_512(a.x, 0u, a.k16 << 2u, inv_scale, tid, lane);
        if (has0) {
            int sum = dot_single_l_pref4(w0, p0, p1, p2, p3, a.k16, lane);
            sum = WaveActiveSum(sum);
            if (lane == 0u) {
                write_fast_gemv_one(a, col0, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
            }
        }
        for (uint col = start + kFastWarps16 + wave; col < end; col += kFastWarps16) {
            int sum = 0;
            dot_single_l_tile(a.w + uint64_t(col) * a.stride16, 0u, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) {
                write_fast_gemv_one(a, col, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
            }
        }
    } else {
        for (uint base = start; base < end; base += kFastWarps16) {
            uint col = base + wave;
            bool h = col < end;
            Ptr<uint4, Access.Read> wr = a.w + uint64_t(h ? col : 0u) * a.stride16;
            int sum = 0;
            for (uint t16 = 0u; t16 < a.k16; t16 += kFastLarge16) {
                uint len16 = min(kFastLarge16, a.k16 - t16);
                fill_quant_l_512(a.x, t16 << 2u, len16 << 2u, inv_scale, tid, lane);
                if (h) dot_single_l_tile(wr, t16, len16, lane, sum);
                GroupMemoryBarrierWithGroupSync();
            }
            if (h) {
                sum = WaveActiveSum(sum);
                if (lane == 0u) {
                    write_fast_gemv_one(a, col, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
                }
            }
        }
    }
    if (write_meta) {
        if (lane == 0u) { s_m8_a[wave] = wg_sq; s_m8_b[wave] = wg_amax; }
        GroupMemoryBarrierWithGroupSync();
        if (wave == 0u) {
            float vs = (lane < 16u) ? s_m8_a[lane] : 0.0f;
            float vm = (lane < 16u) ? s_m8_b[lane] : 0.0f;
            float ts = WaveActiveSum(vs);
            float tm = WaveActiveMax(vm);
            if (lane == 0u) a.meta_out[gid.x] = float2(ts, tm);
        }
    }
}

// ============================================================================
// 5. Direct-Push-Constant 256-Thread SM-Balanced Gate/Up + SiLU/GeGLU
//    2 pairs/warp (1-wave resident 6 WGs/SM = 100% occupancy + 40% fewer fill_rms_s!)
// ============================================================================
struct FastGatedDirectArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float2, Access.Read> meta_in;
    Ptr<uint4, Access.Read> gate_w;
    Ptr<uint4, Access.Read> up_w;
    Ptr<float, Access.Read> gate_scale;
    Ptr<float, Access.Read> up_scale;
    Ptr<float, Access.Read> gate_bias;
    Ptr<float, Access.Read> up_bias;
    Ptr<float> y_out;
    Ptr<float2> meta_out;
    uint m;
    uint k16;
    uint meta_count;
    uint flags;
    float eps;
    float clamp_limit;
    uint grid_x;
};

void write_fast_gated(FastGatedDirectArgs a, uint ch, int2 tot, float scale, bool is_geglu,
                      inout float wg_amax) {
    float g = EpQuantScale::apply_scales(float(tot.x), a.gate_scale[ch], scale);
    float u = EpQuantScale::apply_scales(float(tot.y), a.up_scale[ch], scale);
    if (a.gate_bias != nullptr) g += a.gate_bias[ch];
    if (a.up_bias != nullptr) u += a.up_bias[ch];
    float gc = apply_symmetric_clamp(g, a.clamp_limit);
    float uc = apply_symmetric_clamp(u, a.clamp_limit);
    float ag = is_geglu ? ActGeluTanh::apply(gc) : ActSiLU::apply(gc);
    float out_v = ag * uc;
    a.y_out[ch] = out_v;
    wg_amax = max(wg_amax, abs(out_v));
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_gated(uniform FastGatedDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint start, end;
    wg_slice_range(a.m, a.grid_x, gid.x, start, end);

    uint ch0 = start + wave;
    bool v0 = (ch0 < end) && (a.k16 <= kFastSmall16);
    uint64_t b0 = uint64_t(v0 ? ch0 : 0u) * a.k16;
    Ptr<uint4, Access.Read> gw0 = a.gate_w + b0;
    Ptr<uint4, Access.Read> uw0 = a.up_w + b0;
    uint4 pg0 = (v0 && lane < a.k16) ? load_a16(gw0 + lane) : uint4(0u);
    uint4 pu0 = (v0 && lane < a.k16) ? load_a16(uw0 + lane) : uint4(0u);
    uint4 pg1 = (v0 && lane + 32u < a.k16) ? load_a16(gw0 + lane + 32u) : uint4(0u);
    uint4 pu1 = (v0 && lane + 32u < a.k16) ? load_a16(uw0 + lane + 32u) : uint4(0u);

    float scale = 0.0f, mul = 0.0f;
    load_rms_meta_8w(a.meta_in, a.meta_count, a.k16 << 4u, a.eps, tid, lane, wave, scale, mul);
    bool has_w = (a.flags & 2u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;
    bool is_geglu = (a.flags & 4u) != 0u;

    float wg_amax = 0.0f;
    if (a.k16 <= kFastSmall16) {
        fill_rms_s(a.x, a.norm_w, 0u, a.k16 << 2u, mul, has_w, uoff, tid, lane);
        if (v0) {
            int2 sum = int2(0, 0);
            dot_pair_s_pref2(gw0, uw0, pg0, pu0, pg1, pu1, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_gated(a, ch0, sum, scale, is_geglu, wg_amax);
        }
        for (uint ch = start + kFastWarps8 + wave; ch < end; ch += kFastWarps8) {
            uint64_t base = uint64_t(ch) * a.k16;
            int2 sum = int2(0, 0);
            dot_pair_s_full(a.gate_w + base, a.up_w + base, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_gated(a, ch, sum, scale, is_geglu, wg_amax);
        }
    } else {
        for (uint base = start; base < end; base += kFastWarps8) {
            uint ch = base + wave;
            bool valid = ch < end;
            uint64_t off = uint64_t(valid ? ch : 0u) * a.k16;
            int2 sum = int2(0, 0);
            for (uint t16 = 0u; t16 < a.k16; t16 += kFastSmall16) {
                uint len16 = min(kFastSmall16, a.k16 - t16);
                fill_rms_s(a.x, a.norm_w, t16 << 2u, len16 << 2u, mul, has_w, uoff, tid, lane);
                if (valid) dot_pair_s_tile(a.gate_w + off, a.up_w + off, t16, len16, lane, sum);
                GroupMemoryBarrierWithGroupSync();
            }
            if (valid) {
                sum = WaveActiveSum(sum);
                if (lane == 0u) write_fast_gated(a, ch, sum, scale, is_geglu, wg_amax);
            }
        }
    }
    if (lane == 0u) s_m8_a[wave] = wg_amax;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float tm = max(max(max(s_m8_a[0], s_m8_a[1]), max(s_m8_a[2], s_m8_a[3])),
                       max(max(s_m8_a[4], s_m8_a[5]), max(s_m8_a[6], s_m8_a[7])));
        a.meta_out[gid.x] = float2(tm, 0.0f);
    }
}
