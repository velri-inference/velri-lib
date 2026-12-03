// Pre-Meta Direct-Push-Constant 256-Thread W8A8 T=1 Decode Suite (Vulkan 1.3 / SPIR-V 1.6).
// Combines cycle-0 4x LDG.128 weight prefetch, 0-barrier warp meta loads (<=128 WGs),
// lock-free ping-pong pre-meta, 2-key unrolled 1-barrier GQA-2 4-slice SDPA, and
// 16-byte-aligned Split-KV partials for ultra-long contexts (>4096).
import vk_common;
import sdpa_args;
import numeric;
import activations;
import epilogue;
import key_iter;
#include "vk_constants.h"

static const uint kFastWg256 = 256u;
static const uint kFastWarps8 = 8u;
static const uint kFastWg512 = 512u;
static const uint kFastWarps16 = 16u;
static const uint kFastSmall16 = 256u; // 4 KiB SMEM = K <= 4096 (covers 7B/8B/9B d<=4096 in 1 tile)
static const uint kFastLarge16 = 960u; // 15 KiB SMEM = K <= 15360 (covers 7B/8B/9B ff<=14336 in 1 tile)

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

// ---- 256-thread (8-warp) & 512-thread (16-warp) meta loaders ----
float2 publish_and_reduce_meta_8w(float ws, float wm, uint lane, uint wave) {
    if (lane == 0u) { s_m8_a[wave] = ws; s_m8_b[wave] = wm; }
    GroupMemoryBarrierWithGroupSync();
    return float2(
        (s_m8_a[0] + s_m8_a[1]) + (s_m8_a[2] + s_m8_a[3]) +
        (s_m8_a[4] + s_m8_a[5]) + (s_m8_a[6] + s_m8_a[7]),
        max(max(max(s_m8_b[0], s_m8_b[1]), max(s_m8_b[2], s_m8_b[3])),
            max(max(s_m8_b[4], s_m8_b[5]), max(s_m8_b[6], s_m8_b[7]))));
}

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
        float2 tot = publish_and_reduce_meta_8w(WaveActiveSum(ls), WaveActiveMax(lm), lane, wave);
        ts = tot.x; tm = tot.y;
    }
    float inv_rms = rsqrt(ts / float(dim) + eps);
    float sc, isc;
    compute_sym_i8_scale(inv_rms * tm, sc, isc);
    out_scale = sc;
    out_mul = inv_rms * isc;
}

void load_amax_meta<let WARPS : uint>(Ptr<float2, Access.Read> meta, uint count,
                                      uint tid, uint lane, uint wave,
                                      out float out_scale, out float out_inv_scale) {
    float tm;
    if (count <= 64u) {
        float lm = 0.0f;
        for (uint i = lane; i < count; i += 32u) lm = max(lm, meta[i].x);
        tm = WaveActiveMax(lm);
    } else {
        float lm = 0.0f;
        for (uint i = tid; i < count; i += WARPS * 32u) lm = max(lm, meta[i].x);
        float wm = WaveActiveMax(lm);
        if (lane == 0u) s_m8_a[wave] = wm;
        GroupMemoryBarrierWithGroupSync();
        tm = WaveActiveMax((lane < WARPS) ? s_m8_a[lane] : 0.0f);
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
[ForceInline] uint4 gather_quad(uint p, uint lane) {
    return uint4(p, WaveReadLaneAt(p, lane | 1u),
                    WaveReadLaneAt(p, lane | 2u),
                    WaveReadLaneAt(p, lane | 3u));
}

void fill_rms_s(Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> nw,
                uint t4, uint len4, float mul, bool has_w, float uoff, uint tid, uint lane) {
    for (uint i = tid; i < len4; i += kFastWg256) {
        uint g = t4 + i;
        float4 v = load_a16(x + g);
        if (has_w) v *= (load_a16(nw + g) + float4(uoff));
        uint4 q = gather_quad((mul == 0.0f) ? 0u : pack_i8x4_scaled(v * mul), lane);
        if ((lane & 3u) == 0u) s_xi8_s[i >> 2u] = q;
    }
    GroupMemoryBarrierWithGroupSync();
}

void fill_quant_smem<let LARGE : bool, let WG : uint>(
    Ptr<float4, Access.Read> x, uint t4, uint len4, float isc, uint tid, uint lane) {
    for (uint i = tid; i < len4; i += WG) {
        uint4 q = gather_quad((isc == 0.0f) ? 0u : pack_i8x4_scaled(load_a16(x + t4 + i) * isc), lane);
        if ((lane & 3u) == 0u) {
            if (LARGE) s_xi8_l[i >> 2u] = q;
            else s_xi8_s[i >> 2u] = q;
        }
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
        lm = max(lm, max4(abs(v * nw)));
    }
    float2 tot = publish_and_reduce_meta_8w(WaveActiveSum(ls), WaveActiveMax(lm), lane, wave);
    if (tid == 0u) a.meta_out[0] = tot;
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
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    float sc = 0.0f, mul = 0.0f;
    load_rms_meta_8w(a.meta_in, a.meta_count, a.dim4 << 2u, a.eps, tid, lane, wave, sc, mul);
    if (tid == 0u) a.x_scale_out[0] = sc;
    bool has_w = (a.flags & 2u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;
    for (uint g = tid; g < a.dim4; g += kFastWg256) {
        float4 v = load_a16(a.x + g);
        if (has_w) v *= (load_a16(a.norm_w + g) + float4(uoff));
        a.x_i8_out[g] = (mul == 0.0f) ? 0u : pack_i8x4_scaled(v * mul);
    }
}

// ============================================================================
// 2. Direct-Push-Constant 256-Thread Pre-Meta Pair-GEMV Engine (QKV + Gated)
//    Hot pointers in push constants + cycle-0 4x LDG.128 prefetch hoisted BEFORE meta load!
// ============================================================================
interface IFastRmsPairOp {
    uint totalJobs();
    void resolve(uint job, bool valid, out Ptr<uint4, Access.Read> lo, out Ptr<uint4, Access.Read> hi);
    [mutating] void write(uint job, int2 sum, float scale);
}

void fast_rms_pair_impl<Op : IFastRmsPairOp>(
    inout Op op, Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> norm_w,
    Ptr<float2, Access.Read> meta_in, uint k16, uint meta_count, uint flags,
    float eps, uint grid_x, uint3 gid, uint3 gtid)
{
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint start, end;
    wg_slice_range(op.totalJobs(), grid_x, gid.x, start, end);

    uint job0 = start + wave;
    bool v0 = (job0 < end) && (k16 <= kFastSmall16);
    Ptr<uint4, Access.Read> lo0, hi0;
    op.resolve(job0, v0, lo0, hi0);
    uint4 plo0 = (v0 && lane < k16) ? load_a16(lo0 + lane) : uint4(0u);
    uint4 phi0 = (v0 && lane < k16) ? load_a16(hi0 + lane) : uint4(0u);
    uint4 plo1 = (v0 && lane + 32u < k16) ? load_a16(lo0 + lane + 32u) : uint4(0u);
    uint4 phi1 = (v0 && lane + 32u < k16) ? load_a16(hi0 + lane + 32u) : uint4(0u);

    float scale = 0.0f, mul = 0.0f;
    load_rms_meta_8w(meta_in, meta_count, k16 << 4u, eps, tid, lane, wave, scale, mul);
    bool has_w = (flags & 2u) != 0u;
    float uoff = ((flags & 1u) != 0u) ? 1.0f : 0.0f;

    if (k16 <= kFastSmall16) {
        fill_rms_s(x, norm_w, 0u, k16 << 2u, mul, has_w, uoff, tid, lane);
        if (v0) {
            int2 sum = int2(0, 0);
            dot_pair_s_pref2(lo0, hi0, plo0, phi0, plo1, phi1, k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) op.write(job0, sum, scale);
        }
        for (uint job = start + kFastWarps8 + wave; job < end; job += kFastWarps8) {
            Ptr<uint4, Access.Read> lo, hi;
            op.resolve(job, true, lo, hi);
            int2 sum = int2(0, 0);
            dot_pair_s_full(lo, hi, k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) op.write(job, sum, scale);
        }
        return;
    }

    for (uint base = start; base < end; base += kFastWarps8) {
        uint job = base + wave;
        bool valid = job < end;
        Ptr<uint4, Access.Read> lo, hi;
        op.resolve(job, valid, lo, hi);
        int2 sum = int2(0, 0);
        for (uint t16 = 0u; t16 < k16; t16 += kFastSmall16) {
            uint len16 = min(kFastSmall16, k16 - t16);
            fill_rms_s(x, norm_w, t16 << 2u, len16 << 2u, mul, has_w, uoff, tid, lane);
            if (valid) dot_pair_s_tile(lo, hi, t16, len16, lane, sum);
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            sum = WaveActiveSum(sum);
            if (lane == 0u) op.write(job, sum, scale);
        }
    }
}

struct FastQkvEpSlab {
    Ptr<float, Access.Read> q_scale;
    Ptr<float, Access.Read> k_scale;
    Ptr<float, Access.Read> v_scale;
    Ptr<float, Access.Read> q_bias;
    Ptr<float, Access.Read> k_bias;
    Ptr<float, Access.Read> v_bias;
    Ptr<float> q_out;
    Ptr<CacheScalar> k_cache;
    Ptr<CacheScalar> v_cache;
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

struct FastQkvOp : IFastRmsPairOp {
    FastQkvDirectArgs a;
    uint totalJobs() { return a.q_pairs + 2u * a.kv_pairs; }
    void decode(uint job, bool valid, out bool is_q, out bool is_v, out uint h, out uint d, out uint row) {
        is_q = job < a.q_pairs;
        is_v = job >= a.q_pairs + a.kv_pairs;
        uint pair = is_q ? job : (job - a.q_pairs - (is_v ? a.kv_pairs : 0u));
        d = valid ? (pair % a.half_dim) : 0u;
        h = valid ? (pair / a.half_dim) : 0u;
        row = h * (2u * a.half_dim) + d;
    }
    void resolve(uint job, bool valid, out Ptr<uint4, Access.Read> lo, out Ptr<uint4, Access.Read> hi) {
        bool is_q, is_v; uint h, d, row;
        decode(job, valid, is_q, is_v, h, d, row);
        Ptr<uint4, Access.Read> w = is_q ? a.qw : (is_v ? a.vw : a.kw);
        lo = w + uint64_t(row) * a.k16;
        hi = lo + uint64_t(a.half_dim) * a.k16;
    }
    [mutating] void write(uint job, int2 tot, float scale) {
        bool is_q, is_v; uint h, d, row;
        decode(job, true, is_q, is_v, h, d, row);
        FastQkvEpSlab e = a.ep[0];
        Ptr<float, Access.Read> ws = is_q ? e.q_scale : (is_v ? e.v_scale : e.k_scale);
        Ptr<float, Access.Read> bs = is_q ? e.q_bias : (is_v ? e.v_bias : e.k_bias);
        float y0 = EpQuantScale::apply_scales(float(tot.x), ws[row], scale);
        float y1 = EpQuantScale::apply_scales(float(tot.y), ws[row + a.half_dim], scale);
        if (bs != nullptr) { y0 += bs[row]; y1 += bs[row + a.half_dim]; }
        if (!is_v) {
            uint64_t ridx = uint64_t(e.step[1]) * a.half_dim + d;
            float ry0, ry1;
            rope_rotate_pair(y0, y1, e.cos_tbl[ridx], e.sin_tbl[ridx], ry0, ry1);
            y0 = ry0; y1 = ry1;
        }
        if (is_q) {
            e.q_out[row] = y0;
            e.q_out[row + a.half_dim] = y1;
        } else {
            uint kv_pos = e.step[2];
            uint kv_slot = ((a.flags & 4u) != 0u) ? (kv_pos % e.max_ctx) : kv_pos;
            Ptr<CacheScalar> dst = is_v
                ? (e.v_cache + uint64_t(h) * e.v_head_stride + uint64_t(kv_slot) * e.v_row_stride)
                : (e.k_cache + uint64_t(h) * e.k_head_stride + uint64_t(kv_slot) * e.k_row_stride);
            dst[d] = CacheScalar(y0);
            dst[d + a.half_dim] = CacheScalar(y1);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_qkv_f32(uniform FastQkvDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    FastQkvOp op = { a };
    fast_rms_pair_impl<FastQkvOp>(op, a.x, a.norm_w, a.meta_in, a.k16, a.meta_count,
                                  a.flags, a.eps, a.grid_x, gid, gtid);
}

// ============================================================================
// 3. Direct-Push-Constant 1-Barrier SDPA (2-Key Unrolled GQA-2 4-Slice + 2-Slice Short
//    + 64-Split Natural-Exp Pre-Meta Reduce Consuming Canonical Split-KV Partials)
// ============================================================================
struct FastSdpaArgs {
    Ptr<float, Access.Read> q;
    Ptr<CacheScalar, Access.Read> k_cache;
    Ptr<CacheScalar, Access.Read> v_cache;
    Ptr<float> out_buf;
    Ptr<float2> meta_out;
    Ptr<uint, Access.Read> step;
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
    uint kvh = h0 / a.gqa_group;
    Ptr<CacheScalar, Access.Read> k_head = a.k_cache + uint64_t(kvh) * a.k_head_stride;
    Ptr<CacheScalar, Access.Read> v_head = a.v_cache + uint64_t(kvh) * a.v_head_stride;

    float4 q[2][4];
    float4 acc[2] = { float4(0.0f), float4(0.0f) };
    float m[2] = { kNegInf, kNegInf }, l[2] = { 0.0f, 0.0f };
    [ForceUnroll] for (uint g = 0u; g < 2u; ++g) {
        Ptr<float4, Access.Read> qp = Ptr<float4, Access.Read>(a.q + uint64_t(h0 + g) * D);
        [ForceUnroll] for (uint s = 0u; s < 4u; ++s) q[g][s] = load_a16(qp + s * slice_vecs + channel);
    }

    float scale_log2 = a.scale * kLog2E;
    uint count = keys.count();
    uint v_off = slice * slice_vecs + channel;

    uint t = key_in_wg;
    for (; t + keys_per_wg < count; t += 2u * keys_per_wg) {
        uint pos0 = keys.key_index(t), pos1 = keys.key_index(t + keys_per_wg);
        Ptr<CacheVector, Access.Read> kr0 = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos0) * a.k_row_stride);
        Ptr<CacheVector, Access.Read> kr1 = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos1) * a.k_row_stride);
        Ptr<CacheVector, Access.Read> vr0 = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos0) * a.v_row_stride);
        Ptr<CacheVector, Access.Read> vr1 = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos1) * a.v_row_stride);

        float4 k0[4], k1[4];
        [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
            k0[s] = load_cache4(kr0 + s * slice_vecs + channel);
            k1[s] = load_cache4(kr1 + s * slice_vecs + channel);
        }
        float4 vv0 = load_cache4(vr0 + v_off), vv1 = load_cache4(vr1 + v_off);

        [ForceUnroll] for (uint g = 0u; g < 2u; ++g) {
            float d0 = dot(q[g][0], k0[0]) + dot(q[g][1], k0[1]) + dot(q[g][2], k0[2]) + dot(q[g][3], k0[3]);
            float d1 = dot(q[g][0], k1[0]) + dot(q[g][1], k1[1]) + dot(q[g][2], k1[2]) + dot(q[g][3], k1[3]);
            [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) {
                d0 += WaveReadLaneAt(d0, lane ^ sh);
                d1 += WaveReadLaneAt(d1, lane ^ sh);
            }
            float alpha, p0, p1;
            online_softmax_step2(d0, d1, scale_log2, m[g], l[g], alpha, p0, p1);
            acc[g] = fma(float4(p1), vv1, fma(float4(p0), vv0, acc[g] * alpha));
        }
    }
    if (t < count) {
        uint pos = keys.key_index(t);
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_head + uint64_t(pos) * a.k_row_stride);
        Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_head + uint64_t(pos) * a.v_row_stride);
        float4 k0[4];
        [ForceUnroll] for (uint s = 0u; s < 4u; ++s) k0[s] = load_cache4(kr + s * slice_vecs + channel);
        float4 vv = load_cache4(vr + v_off);
        [ForceUnroll] for (uint g = 0u; g < 2u; ++g) {
            float d = dot(q[g][0], k0[0]) + dot(q[g][1], k0[1]) + dot(q[g][2], k0[2]) + dot(q[g][3], k0[3]);
            [ForceUnroll] for (uint sh = lanes_per_key / 2u; sh > 0u; sh >>= 1u) d += WaveReadLaneAt(d, lane ^ sh);
            float alpha, p;
            online_softmax_step1(d, scale_log2, m[g], l[g], alpha, p);
            acc[g] = fma(float4(p), vv, acc[g] * alpha);
        }
    }

    [ForceUnroll] for (uint sh = lanes_per_key; sh < 32u; sh <<= 1u) {
        [ForceUnroll] for (uint g = 0u; g < 2u; ++g) warp_merge_lse1(lane, sh, m[g], l[g], acc[g]);
    }

    if (lane == 0u) { s_sdpa_m[wave] = m[0]; s_sdpa_l[wave] = l[0]; s_sdpa_m2[wave] = m[1]; s_sdpa_l2[wave] = l[1]; }
    if (lane < slice_vecs) {
        s_sdpa_gval[wave * slice_vecs + lane] = acc[0];
        s_sdpa_gval[(8u + wave) * slice_vecs + lane] = acc[1];
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave == 0u) {
        float lmax = 0.0f;
        if (lane < slice_vecs) {
            float4 ov[2];
            [ForceUnroll] for (uint g = 0u; g < 2u; ++g) {
                float mt = kNegInf, lt = 0.0f;
                float4 at = float4(0.0f);
                [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) mt = max(mt, g == 0u ? s_sdpa_m[w] : s_sdpa_m2[w]);
                [ForceUnroll] for (uint w = 0u; w < kFastWarps8; ++w) {
                    float lw = g == 0u ? s_sdpa_l[w] : s_sdpa_l2[w];
                    if (lw > 0.0f) {
                        float f = exp2((g == 0u ? s_sdpa_m[w] : s_sdpa_m2[w]) - mt);
                        lt = fma(lw, f, lt);
                        at = fma(float4(f), s_sdpa_gval[(g * 8u + w) * slice_vecs + lane], at);
                    }
                }
                ov[g] = (lt > 0.0f) ? (at / lt) : float4(0.0f);
                store_a16(Ptr<float4>(a.out_buf + uint64_t(h0 + g) * D) + slice * slice_vecs + lane, ov[g]);
            }
            lmax = max4(max(abs(ov[0]), abs(ov[1])));
        }
        float samax = WaveActiveMax(lmax);
        if (lane == 0u) a.meta_out[pair_idx * 4u + slice] = float2(samax, 0.0f);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_gqa2_f32(uniform FastSdpaArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint pair_idx = gid.x, slice = gid.y;
    if (pair_idx * 2u + 1u >= a.n_heads || slice >= 4u) return;
    DenseRangeIter iter = make_dense_range_iter(a.step[2], 0u, 1u, a.max_ctx, a.sliding_window, a.causal_flags);
    if (iter.count() == 0u) {
        uint q_hd = a.head_dim >> 2u;
        Ptr<float> d0 = a.out_buf + uint64_t(pair_idx * 2u) * a.head_dim + uint64_t(slice) * q_hd;
        Ptr<float> d1 = d0 + a.head_dim;
        for (uint d = gtid.x; d < q_hd; d += kFastWg256) { d0[d] = 0.0f; d1[d] = 0.0f; }
        if (gtid.x == 0u) a.meta_out[pair_idx * 4u + slice] = float2(0.0f, 0.0f);
        return;
    }
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    if (a.head_dim == 64u) fast_sdpa_gqa2_4slice<64u>(a, pair_idx, slice, iter, tid, lane, wave);
    else fast_sdpa_gqa2_4slice<128u>(a, pair_idx, slice, iter, tid, lane, wave);
}

struct FastSdpaSmem : ISdpaSmem {
    static void storeMeta(uint w, float m, float l) { s_sdpa_m[w] = m; s_sdpa_l[w] = l; }
    static float loadM(uint w) { return s_sdpa_m[w]; }
    static float loadL(uint w) { return s_sdpa_l[w]; }
    static void storeVal(uint idx, float4 v) { s_sdpa_lval[idx] = v; }
    static float4 loadVal(uint idx) { return s_sdpa_lval[idx]; }
}

void fast_sdpa_slice_core<let D : uint>(FastSdpaArgs a, uint h, uint slice,
                                        DenseRangeIter keys, uint tid, uint lane, uint wave) {
    uint kvh = h / a.gqa_group;
    sdpa_decode_2slice_core<D, false, true, FastSdpaSmem>(
        a.q + uint64_t(h) * D,
        Ptr<CacheScalar>(a.k_cache + uint64_t(kvh) * a.k_head_stride),
        Ptr<CacheScalar>(a.v_cache + uint64_t(kvh) * a.v_head_stride),
        a.out_buf + uint64_t(h) * D, a.meta_out, nullptr, nullptr, false, false,
        a.k_row_stride, a.v_row_stride, a.scale, h, slice, keys, tid, lane, wave);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_short_f32(uniform FastSdpaArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint h = gid.x, slice = gid.y;
    if (h >= a.n_heads || slice >= 2u) return;
    DenseRangeIter iter = make_dense_range_iter(a.step[2], 0u, 1u, a.max_ctx, a.sliding_window, a.causal_flags);
    if (iter.count() == 0u) {
        uint half_hd = a.head_dim >> 1u;
        Ptr<float> dst = a.out_buf + uint64_t(h) * a.head_dim + uint64_t(slice) * half_hd;
        for (uint d = gtid.x; d < half_hd; d += kFastWg256) dst[d] = 0.0f;
        if (gtid.x == 0u) a.meta_out[h * 2u + slice] = float2(0.0f, 0.0f);
        return;
    }
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    if (a.head_dim == 64u) fast_sdpa_slice_core<64u>(a, h, slice, iter, tid, lane, wave);
    else if (a.head_dim == 128u) fast_sdpa_slice_core<128u>(a, h, slice, iter, tid, lane, wave);
    else if (a.head_dim == 32u) fast_sdpa_slice_core<32u>(a, h, slice, iter, tid, lane, wave);
    else fast_sdpa_slice_core<256u>(a, h, slice, iter, tid, lane, wave);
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

// Reduces natural-exp Split-KV partials (up to 64 splits) produced by the canonical
// `vk_attention_splitkv_*` / `vk_attention_grouped_f16kv` kernels and emits O-proj pre-meta.
// When `vs = indirect_entry[SLICES] > 0` (`allow_reduce_slice == 2`, `vs = head_dim / 32`),
// each 8-warp WG reduces one 8-vec4 (128 B cache-line) slice: 1 float4 per warp, 0 SMEM spill.
[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_sdpa_reduce_f32(uniform FastSdpaReduceArgs a, uint3 gid : SV_GroupID) {
    uint h = gid.x;
    if (h >= a.n_heads) return;
    uint n_splits = min(a.indirect_entry[VELRI_VK_SDPA_IND_SPLITS_WORD], 64u);
    uint vs = a.indirect_entry[VELRI_VK_SDPA_IND_SLICES_WORD];
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint d4 = a.head_dim >> 2u;
    Ptr<float, Access.Read> base_p = a.partials + uint64_t(h) * n_splits * a.part_stride;
    Ptr<float4> dst4 = Ptr<float4>(a.attn_out + uint64_t(h) * a.head_dim);

    if (vs > 0u) {
        uint slice = gid.y;
        if (slice >= vs) return;
        uint vi = slice * 8u + wave;
        float mh0 = kNegInf, lh0 = 0.0f;
        float4 v0 = float4(0.0f);
        if (lane < n_splits) {
            Ptr<float, Access.Read> sp = base_p + uint64_t(lane) * a.part_stride;
            lh0 = sp[1];
            if (lh0 > 0.0f) {
                mh0 = sp[0];
                v0 = load_a16(Ptr<float4, Access.Read>(sp + 4u) + vi);
            }
        }
        float mh1 = kNegInf, lh1 = 0.0f;
        float4 v1 = float4(0.0f);
        if (n_splits > 32u && (lane + 32u) < n_splits) {
            Ptr<float, Access.Read> sp = base_p + uint64_t(lane + 32u) * a.part_stride;
            lh1 = sp[1];
            if (lh1 > 0.0f) {
                mh1 = sp[0];
                v1 = load_a16(Ptr<float4, Access.Read>(sp + 4u) + vi);
            }
        }
        float max_m = WaveActiveMax(max(mh0, mh1));
        bool valid_max = !is_neg_inf(max_m);
        float w0 = (lh0 > 0.0f && valid_max) ? exp(mh0 - max_m) : 0.0f;
        float w1 = (lh1 > 0.0f && valid_max) ? exp(mh1 - max_m) : 0.0f;
        float total_l = WaveActiveSum(lh0 * w0 + lh1 * w1);
        float4 sum_v = WaveActiveSum(fma(v1, float4(w1), v0 * float4(w0)));
        float4 acc = (total_l > 0.0f) ? (sum_v * (1.0f / total_l)) : float4(0.0f);
        if (lane == 0u) {
            store_a16(dst4 + vi, acc);
            s_m8_a[wave] = max4(abs(acc));
        }
        GroupMemoryBarrierWithGroupSync();
        if (wave == 0u) {
            float amax = WaveActiveMax((lane < kFastWarps8) ? s_m8_a[lane] : 0.0f);
            if (lane == 0u) a.meta_out[h * vs + slice] = float2(amax, 0.0f);
        }
        return;
    }

    float mh0 = kNegInf, lh0 = 0.0f;
    float mh1 = kNegInf, lh1 = 0.0f;
    if (lane < n_splits) {
        Ptr<float, Access.Read> sp = base_p + uint64_t(lane) * a.part_stride;
        lh0 = sp[1];
        mh0 = (lh0 > 0.0f) ? sp[0] : kNegInf;
    }
    if (n_splits > 32u && (lane + 32u) < n_splits) {
        Ptr<float, Access.Read> sp = base_p + uint64_t(lane + 32u) * a.part_stride;
        lh1 = sp[1];
        mh1 = (lh1 > 0.0f) ? sp[0] : kNegInf;
    }
    float max_m = WaveActiveMax(max(mh0, mh1));
    bool valid_max = !is_neg_inf(max_m);
    float w0 = (lh0 > 0.0f && valid_max) ? exp(mh0 - max_m) : 0.0f;
    float w1 = (lh1 > 0.0f && valid_max) ? exp(mh1 - max_m) : 0.0f;
    float total_l = WaveActiveSum(lh0 * w0 + lh1 * w1);
    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    float rw0 = w0 * inv_l;
    float rw1 = w1 * inv_l;

    float wave_amax = 0.0f;
    for (uint vi = wave; vi < d4; vi += kFastWarps8) {
        float4 v0 = float4(0.0f);
        float4 v1 = float4(0.0f);
        if (lh0 > 0.0f) {
            Ptr<float4, Access.Read> p0 = Ptr<float4, Access.Read>(base_p + uint64_t(lane) * a.part_stride + 4u);
            v0 = load_a16(p0 + vi);
        }
        if (lh1 > 0.0f) {
            Ptr<float4, Access.Read> p1 = Ptr<float4, Access.Read>(base_p + uint64_t(lane + 32u) * a.part_stride + 4u);
            v1 = load_a16(p1 + vi);
        }
        float4 acc = WaveActiveSum(fma(v1, float4(rw1), v0 * float4(rw0)));
        if (lane == 0u) {
            store_a16(dst4 + vi, acc);
            wave_amax = max(wave_amax, max4(abs(acc)));
        }
    }
    if (lane == 0u) s_m8_a[wave] = wave_amax;
    GroupMemoryBarrierWithGroupSync();
    if (wave == 0u) {
        float hamax = WaveActiveMax((lane < kFastWarps8) ? s_m8_a[lane] : 0.0f);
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
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint start, end;
    wg_slice_range(a.channels, a.grid_x, gid.x, start, end);
    uint col0 = start + wave * 2u, col1 = col0 + 1u;
    bool has0 = col0 < end, has1 = col1 < end;
    Ptr<uint4, Access.Read> w0 = a.w + uint64_t(has0 ? col0 : 0u) * a.stride16;
    Ptr<uint4, Access.Read> w1 = has1 ? (a.w + uint64_t(col1) * a.stride16) : w0;

    uint4 pw0a = (has0 && lane < a.k16) ? load_a16(w0 + lane) : uint4(0u);
    uint4 pw1a = (has0 && lane < a.k16) ? load_a16(w1 + lane) : uint4(0u);
    uint4 pw0b = (has0 && lane + 32u < a.k16) ? load_a16(w0 + lane + 32u) : uint4(0u);
    uint4 pw1b = (has0 && lane + 32u < a.k16) ? load_a16(w1 + lane + 32u) : uint4(0u);

    float scale = 0.0f, inv_scale = 0.0f;
    load_amax_meta<8u>(a.meta_in, a.meta_count, tid, lane, wave, scale, inv_scale);
    fill_quant_smem<false, kFastWg256>(a.x, 0u, a.k16 << 2u, inv_scale, tid, lane);

    bool next_has_w = (a.next_norm_flags & 2u) != 0u;
    float next_uoff = ((a.next_norm_flags & 1u) != 0u) ? 1.0f : 0.0f;
    bool write_meta = (a.next_norm_flags & 4u) != 0u;
    float wg_sq = 0.0f, wg_amax = 0.0f;

    if (has0) {
        int2 sum = int2(0, 0);
        dot_pair_s_pref2(w0, w1, pw0a, pw1a, pw0b, pw1b, a.k16, lane, sum);
        sum = WaveActiveSum(sum);
        if (lane == 0u) {
            write_fast_gemv_one(a, col0, sum.x, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
            if (has1) write_fast_gemv_one(a, col1, sum.y, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
        }
    }
    if (write_meta) {
        float2 tot = publish_and_reduce_meta_8w(wg_sq, wg_amax, lane, wave);
        if (tid == 0u) a.meta_out[gid.x] = tot;
    }
}

// 512-thread (16-warp, 1 row/warp) SM-balanced Down-proj / wide-K GEMV + Residual + Meta.
[shader("compute")] [numthreads(512, 1, 1)]
void vk_w8_fast_gemv_res(uniform FastGemvResDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x, lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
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
    load_amax_meta<16u>(a.meta_in, a.meta_count, tid, lane, wave, scale, inv_scale);

    bool next_has_w = (a.next_norm_flags & 2u) != 0u;
    float next_uoff = ((a.next_norm_flags & 1u) != 0u) ? 1.0f : 0.0f;
    bool write_meta = (a.next_norm_flags & 4u) != 0u;
    float wg_sq = 0.0f, wg_amax = 0.0f;

    if (a.k16 <= kFastLarge16) {
        fill_quant_smem<true, kFastWg512>(a.x, 0u, a.k16 << 2u, inv_scale, tid, lane);
        if (has0) {
            int sum = WaveActiveSum(dot_single_l_pref4(w0, p0, p1, p2, p3, a.k16, lane));
            if (lane == 0u) write_fast_gemv_one(a, col0, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
        }
        for (uint col = start + kFastWarps16 + wave; col < end; col += kFastWarps16) {
            int sum = 0;
            dot_single_l_tile(a.w + uint64_t(col) * a.stride16, 0u, a.k16, lane, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_fast_gemv_one(a, col, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
        }
    } else {
        for (uint base = start; base < end; base += kFastWarps16) {
            uint col = base + wave;
            bool h = col < end;
            Ptr<uint4, Access.Read> wr = a.w + uint64_t(h ? col : 0u) * a.stride16;
            int sum = 0;
            for (uint t16 = 0u; t16 < a.k16; t16 += kFastLarge16) {
                uint len16 = min(kFastLarge16, a.k16 - t16);
                fill_quant_smem<true, kFastWg512>(a.x, t16 << 2u, len16 << 2u, inv_scale, tid, lane);
                if (h) dot_single_l_tile(wr, t16, len16, lane, sum);
                GroupMemoryBarrierWithGroupSync();
            }
            if (h) {
                sum = WaveActiveSum(sum);
                if (lane == 0u) write_fast_gemv_one(a, col, sum, scale, write_meta, next_has_w, next_uoff, wg_sq, wg_amax);
            }
        }
    }
    if (write_meta) {
        if (lane == 0u) { s_m8_a[wave] = wg_sq; s_m8_b[wave] = wg_amax; }
        GroupMemoryBarrierWithGroupSync();
        if (wave == 0u) {
            float ts = WaveActiveSum((lane < 16u) ? s_m8_a[lane] : 0.0f);
            float tm = WaveActiveMax((lane < 16u) ? s_m8_b[lane] : 0.0f);
            if (lane == 0u) a.meta_out[gid.x] = float2(ts, tm);
        }
    }
}

// ============================================================================
// 5. Direct-Push-Constant 256-Thread SM-Balanced Gate/Up + SiLU/GeGLU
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

struct FastGatedOp : IFastRmsPairOp {
    FastGatedDirectArgs a;
    bool is_geglu;
    float wg_amax;
    uint totalJobs() { return a.m; }
    void resolve(uint job, bool valid, out Ptr<uint4, Access.Read> lo, out Ptr<uint4, Access.Read> hi) {
        uint64_t off = uint64_t(valid ? job : 0u) * a.k16;
        lo = a.gate_w + off;
        hi = a.up_w + off;
    }
    [mutating] void write(uint ch, int2 tot, float scale) {
        float g = EpQuantScale::apply_scales(float(tot.x), a.gate_scale[ch], scale);
        float u = EpQuantScale::apply_scales(float(tot.y), a.up_scale[ch], scale);
        if (a.gate_bias != nullptr) g += a.gate_bias[ch];
        if (a.up_bias != nullptr) u += a.up_bias[ch];
        float gc = apply_symmetric_clamp(g, a.clamp_limit);
        float uc = apply_symmetric_clamp(u, a.clamp_limit);
        float out_v = (is_geglu ? ActGeluTanh::apply(gc) : ActSiLU::apply(gc)) * uc;
        a.y_out[ch] = out_v;
        wg_amax = max(wg_amax, abs(out_v));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_w8_fast_gated(uniform FastGatedDirectArgs a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    FastGatedOp op = { a, (a.flags & 4u) != 0u, 0.0f };
    fast_rms_pair_impl<FastGatedOp>(op, a.x, a.norm_w, a.meta_in, a.k16, a.meta_count,
                                    a.flags, a.eps, a.grid_x, gid, gtid);
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    if (lane == 0u) s_m8_a[wave] = op.wg_amax;
    GroupMemoryBarrierWithGroupSync();
    if (wave == 0u) {
        float tm = WaveActiveMax((lane < 8u) ? s_m8_a[lane] : 0.0f);
        if (lane == 0u) a.meta_out[gid.x] = float2(tm, 0.0f);
    }
}
