import vk_common;
import numeric;
import activations;
import epilogue;

int dot_i8x16(uint4 x, uint4 w, int acc) {
    acc = dot4add_i8packed(x.x, w.x, acc);
    acc = dot4add_i8packed(x.y, w.y, acc);
    acc = dot4add_i8packed(x.z, w.z, acc);
    return dot4add_i8packed(x.w, w.w, acc);
}

// A subgroup computes two independent signed dots using each activation load twice,
// issuing 2 K-steps in flight to hide VRAM latency without reducing warp occupancy.
float2 project_pair(Ptr<uint4, Access.Read> x, Ptr<uint4, Access.Read> first,
                    Ptr<uint4, Access.Read> second, uint k16) {
    uint lanes = WaveGetLaneCount();
    uint i = WaveGetLaneIndex();
    int2 sum = 0;
    for (; i + lanes < k16; i += 2u * lanes) {
        uint4 x0 = load_a16(x + i);
        uint4 x1 = load_a16(x + i + lanes);
        uint4 a0 = load_a16(first + i);
        uint4 b0 = load_a16(second + i);
        uint4 a1 = load_a16(first + i + lanes);
        uint4 b1 = load_a16(second + i + lanes);
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < k16; i += lanes) {
        uint4 input = load_a16(x + i);
        uint4 a0 = load_a16(first + i);
        uint4 b0 = load_a16(second + i);
        sum.x = dot_i8x16(input, a0, sum.x);
        sum.y = dot_i8x16(input, b0, sum.y);
    }
    return float2(WaveActiveSum(sum));
}

struct GatedW8Args {
    Ptr<uint4, Access.Read> x;
    Ptr<uint4, Access.Read> gate_w;
    Ptr<uint4, Access.Read> up_w;
    Ptr<float, Access.Read> x_scale;
    Ptr<float, Access.Read> gate_scale;
    Ptr<float, Access.Read> up_scale;
    Ptr<float> up;
    Ptr<float> y;
    uint m;
    uint k16;
    float clamp_limit;
    uint pad;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gated_w8a8(uniform GatedW8Args a, uint3 gid : SV_GroupID) {
    uint lane = WaveGetLaneIndex(), lanes = WaveGetLaneCount();
    uint ch = gid.x * (kGemvWgSize / lanes) + WaveGetWaveIndex();
    if (ch >= a.m) return;
    uint64_t base = uint64_t(ch) * a.k16;
    float2 totals = project_pair(a.x, a.gate_w + base, a.up_w + base, a.k16);
    if (lane == 0u) {
        float g = EpQuantScale::apply_scales(totals.x, a.gate_scale[ch], a.x_scale[0]);
        float u = EpQuantScale::apply_scales(totals.y, a.up_scale[ch], a.x_scale[0]);
        a.up[ch] = u;
        a.y[ch] = ActSiLU::apply(apply_symmetric_clamp(g, a.clamp_limit)) * apply_symmetric_clamp(u, a.clamp_limit);
    }
}

struct RmsGatedW8Args {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float4> norm_y;
    Ptr<uint> x_i8;
    Ptr<float> x_scale;
    Ptr<uint4, Access.Read> gate_w;
    Ptr<uint4, Access.Read> up_w;
    Ptr<float, Access.Read> gate_scale;
    Ptr<float, Access.Read> up_scale;
    Ptr<float> up;
    Ptr<float> y;
    uint m;
    uint k16;
    float eps;
    float clamp_limit;
};

groupshared float s_rg_sum[8];
groupshared float s_rg_max[8];
groupshared uint4 s_rg_x[128];
groupshared uint4 s_qg8_x[512]; // 8 KiB SMEM for 2048 < K <= 8192

// Shared RMSNorm + symmetric I8 quantization into s_rg_x[128] for K <= 2048 (256 threads).
// Workgroup 0 publishes norm_y, x_i8, and x_scale so all intermediate graph outputs stay observable.
float cache_rms_quant_i8(Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> norm_w,
                         Ptr<float4> norm_y, Ptr<uint> x_i8, Ptr<float> x_scale,
                         uint k16, float eps, uint tid, uint gid_x) {
    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint k4 = k16 << 2u;
    float4 values[2], weights[2];
    float energy = 0.0f;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < k4) {
            values[j] = load_a16(x + i);
            float4 w = load_a16(norm_w + i);
            weights[j] = select(w == float4(0.0f), float4(0.0f), w);
            energy += dot(values[j], values[j]);
        }
    }
    float w_energy = WaveActiveSum(energy);
    if (lane == 0u) s_rg_sum[wave] = w_energy;
    GroupMemoryBarrierWithGroupSync();

    float inv_rms = rsqrt(WaveActiveSum(lane < 8u ? s_rg_sum[lane] : 0.0f) / float(k4 * 4u) + eps);
    float peak = 0.0f;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < k4) {
            values[j] *= inv_rms * weights[j];
            if (gid_x == 0u) store_a16(norm_y + i, values[j]);
            float4 av = abs(values[j]);
            peak = max(peak, max(max(av.x, av.y), max(av.z, av.w)));
        }
    }
    float w_peak = WaveActiveMax(peak);
    if (lane == 0u) s_rg_max[wave] = w_peak;
    GroupMemoryBarrierWithGroupSync();

    float scale, inv_scale;
    compute_sym_i8_scale(WaveActiveMax(lane < 8u ? s_rg_max[lane] : 0.0f), scale, inv_scale);
    if (gid_x == 0u && tid == 0u) x_scale[0] = scale;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < k4) {
            uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(values[j] * inv_scale);
            if (gid_x == 0u) x_i8[i] = p;
            uint p1 = WaveReadLaneAt(p, lane | 1u);
            uint p2 = WaveReadLaneAt(p, lane | 2u);
            uint p3 = WaveReadLaneAt(p, lane | 3u);
            if ((lane & 3u) == 0u) s_rg_x[i >> 2u] = uint4(p, p1, p2, p3);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    return scale;
}

int2 project_pair_smem<let LARGE_K : bool>(Ptr<uint4, Access.Read> first,
                                           Ptr<uint4, Access.Read> second,
                                           uint4 p0a, uint4 p1a, uint4 p0b, uint4 p1b,
                                           uint k16, uint lane, uint lanes) {
    int2 sum = int2(0, 0);
    if (lane < k16) {
        uint4 x0 = LARGE_K ? s_qg8_x[lane] : s_rg_x[lane];
        sum.x = dot_i8x16(x0, p0a, sum.x);
        sum.y = dot_i8x16(x0, p1a, sum.y);
    }
    if (lane + lanes < k16) {
        uint4 x1 = LARGE_K ? s_qg8_x[lane + lanes] : s_rg_x[lane + lanes];
        sum.x = dot_i8x16(x1, p0b, sum.x);
        sum.y = dot_i8x16(x1, p1b, sum.y);
    }
    uint i = lane + 2u * lanes;
    for (; i + lanes < k16; i += 2u * lanes) {
        uint4 a0 = load_a16(first + i);
        uint4 b0 = load_a16(second + i);
        uint4 a1 = load_a16(first + i + lanes);
        uint4 b1 = load_a16(second + i + lanes);
        uint4 x0 = LARGE_K ? s_qg8_x[i] : s_rg_x[i];
        uint4 x1 = LARGE_K ? s_qg8_x[i + lanes] : s_rg_x[i + lanes];
        sum.x = dot_i8x16(x0, a0, sum.x);
        sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x);
        sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < k16; i += lanes) {
        uint4 xv = LARGE_K ? s_qg8_x[i] : s_rg_x[i];
        sum.x = dot_i8x16(xv, load_a16(first + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(second + i), sum.y);
    }
    return WaveActiveSum(sum);
}

// Fuses RMSNorm + symmetric I8 quantization + Gate/Up W8A8 GEMV + SiLU for T=1 decode (K <= 2048).
[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_gated_w8a8(uniform RmsGatedW8Args a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint ch = gid.x * (kRowWgSize / lanes) + wave;
    bool valid = ch < a.m;
    uint64_t base = uint64_t(ch) * a.k16;
    Ptr<uint4, Access.Read> gw = a.gate_w + base;
    Ptr<uint4, Access.Read> uw = a.up_w + base;

    uint4 pg0 = (valid && lane < a.k16) ? load_a16(gw + lane) : uint4(0u);
    uint4 pu0 = (valid && lane < a.k16) ? load_a16(uw + lane) : uint4(0u);
    uint4 pg1 = (valid && lane + lanes < a.k16) ? load_a16(gw + lane + lanes) : uint4(0u);
    uint4 pu1 = (valid && lane + lanes < a.k16) ? load_a16(uw + lane + lanes) : uint4(0u);

    float scale = cache_rms_quant_i8(a.x, a.norm_w, a.norm_y, a.x_i8, a.x_scale,
                                     a.k16, a.eps, tid, gid.x);
    if (!valid) return;
    float2 totals = float2(project_pair_smem<false>(gw, uw, pg0, pu0, pg1, pu1, a.k16, lane, lanes));
    if (lane == 0u) {
        float g = EpQuantScale::apply_scales(totals.x, a.gate_scale[ch], scale);
        float u = EpQuantScale::apply_scales(totals.y, a.up_scale[ch], scale);
        a.up[ch] = u;
        a.y[ch] = ActSiLU::apply(apply_symmetric_clamp(g, a.clamp_limit)) * apply_symmetric_clamp(u, a.clamp_limit);
    }
}

struct QkvRopeW8Args {
    Ptr<uint4, Access.Read> x;
    Ptr<uint4, Access.Read> qw;
    Ptr<uint4, Access.Read> kw;
    Ptr<uint4, Access.Read> vw;
    Ptr<float, Access.Read> x_scale;
    Ptr<float, Access.Read> q_scale;
    Ptr<float, Access.Read> k_scale;
    Ptr<float, Access.Read> v_scale;
    Ptr<float> q;
    Ptr<float> k;
    Ptr<float> v;
    Ptr<float, Access.Read> cos_tbl;
    Ptr<float, Access.Read> sin_tbl;
    Ptr<uint, Access.Read> step;
    uint q_rows;
    uint kv_rows;
    uint dims; // k16 | (half rotary dimension << 16), to fit the 128-byte push constant range.
    uint pos;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_qkv_rope_w8a8(uniform QkvRopeW8Args a, uint3 gid : SV_GroupID) {
    uint lane = WaveGetLaneIndex(), lanes = WaveGetLaneCount();
    uint job = gid.x * (kGemvWgSize / lanes) + WaveGetWaveIndex();
    uint q_pairs = a.q_rows / 2u, kv_pairs = a.kv_rows / 2u;
    bool value = job >= q_pairs + kv_pairs;
    bool query = job < q_pairs;
    uint pair = query ? job : job - q_pairs - (value ? kv_pairs : 0u);
    if (value && pair >= kv_pairs) return;
    uint half_dim = a.dims >> 16u, k16 = a.dims & 65535u;
    uint dim = pair % half_dim, row = (pair / half_dim) * (2u * half_dim) + dim;
    Ptr<uint4, Access.Read> weights = query ? a.qw : (value ? a.vw : a.kw);
    Ptr<uint4, Access.Read> lo = weights + uint64_t(row) * k16;
    Ptr<uint4, Access.Read> hi = lo + uint64_t(half_dim) * k16;
    float2 sum = project_pair(a.x, lo, hi, k16);
    if (lane == 0u) {
        Ptr<float, Access.Read> scale = query ? a.q_scale : (value ? a.v_scale : a.k_scale);
        float2 y = float2(EpQuantScale::apply_scales(sum.x, scale[row], a.x_scale[0]),
                          EpQuantScale::apply_scales(sum.y, scale[row + half_dim], a.x_scale[0]));
        if (!value) {
            uint pos = step_word_or(a.step, 1u, a.pos, a.cos_tbl);
            uint64_t idx = uint64_t(pos) * half_dim + dim;
            float y0, y1;
            rope_rotate_pair(y.x, y.y, a.cos_tbl[idx], a.sin_tbl[idx], y0, y1);
            y = float2(y0, y1);
        }
        Ptr<float> output = query ? a.q : (value ? a.v : a.k);
        output[row] = y.x;
        output[row + half_dim] = y.y;
    }
}

struct RmsQkvW8Args {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<uint4, Access.Read> qw;
    Ptr<uint4, Access.Read> kw;
    Ptr<uint4, Access.Read> vw;
    Ptr<float, Access.Read> q_scale;
    Ptr<uint8_t> out_base;
    Ptr<float, Access.Read> cos_tbl;
    Ptr<uint, Access.Read> step;
    uint sin_off;
    uint k_scale_off;
    uint v_scale_off;
    uint norm_y_off;
    uint xi8_off;
    uint xscale_off;
    uint q_off;
    uint k_off;
    uint v_off;
    uint q_kv_pairs; // q_pairs | (kv_pairs << 16)
    uint dims;       // k16 | (half_dim << 16)
    uint pos;
    float eps;
};

// Fuses RMSNorm + symmetric I8 quantization + Q/K/V W8A8 GEMV + Q/K RoPE for T=1 decode (K <= 2048).
[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_qkv_w8a8(uniform RmsQkvW8Args a, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint job = gid.x * (kRowWgSize / lanes) + wave;
    uint q_pairs = a.q_kv_pairs & 0xffffu;
    uint kv_pairs = a.q_kv_pairs >> 16u;
    bool value = job >= q_pairs + kv_pairs;
    bool query = job < q_pairs;
    uint pair = query ? job : job - q_pairs - (value ? kv_pairs : 0u);
    bool valid = !value || pair < kv_pairs;

    uint half_dim = a.dims >> 16u;
    uint k16 = a.dims & 0xffffu;
    uint dim = valid ? (pair % half_dim) : 0u;
    uint row = valid ? ((pair / half_dim) * (2u * half_dim) + dim) : 0u;
    Ptr<uint4, Access.Read> weights = query ? a.qw : (value ? a.vw : a.kw);
    Ptr<uint4, Access.Read> lo = weights + uint64_t(row) * k16;
    Ptr<uint4, Access.Read> hi = lo + uint64_t(half_dim) * k16;

    uint4 plo0 = (valid && lane < k16) ? load_a16(lo + lane) : uint4(0u);
    uint4 phi0 = (valid && lane < k16) ? load_a16(hi + lane) : uint4(0u);
    uint4 plo1 = (valid && lane + lanes < k16) ? load_a16(lo + lane + lanes) : uint4(0u);
    uint4 phi1 = (valid && lane + lanes < k16) ? load_a16(hi + lane + lanes) : uint4(0u);

    float scale = cache_rms_quant_i8(
        a.x, a.norm_w, Ptr<float4>(a.out_base + a.norm_y_off),
        Ptr<uint>(a.out_base + a.xi8_off), Ptr<float>(a.out_base + a.xscale_off),
        k16, a.eps, tid, gid.x);
    if (!valid) return;
    float2 totals = float2(project_pair_smem<false>(lo, hi, plo0, phi0, plo1, phi1, k16, lane, lanes));
    if (lane == 0u) {
        Ptr<float, Access.Read> wscale = query ? a.q_scale
            : (value ? (a.q_scale + int64_t(int(a.v_scale_off))) : (a.q_scale + int64_t(int(a.k_scale_off))));
        float2 y = float2(EpQuantScale::apply_scales(totals.x, wscale[row], scale),
                          EpQuantScale::apply_scales(totals.y, wscale[row + half_dim], scale));
        if (!value) {
            uint pos = step_word_or(a.step, 1u, a.pos, a.cos_tbl);
            uint64_t idx = uint64_t(pos) * half_dim + dim;
            Ptr<float, Access.Read> sin_tbl = a.cos_tbl + int64_t(int(a.sin_off));
            float y0, y1;
            rope_rotate_pair(y.x, y.y, a.cos_tbl[idx], sin_tbl[idx], y0, y1);
            y = float2(y0, y1);
        }
        Ptr<float> output = Ptr<float>(a.out_base + (query ? a.q_off : (value ? a.v_off : a.k_off)));
        output[row] = y.x;
        output[row + half_dim] = y.y;
    }
}

struct QuantGemvArgs {
    Ptr<float4, Access.Read> x;
    Ptr<uint> x_i8;
    Ptr<float> scale_out;
    Ptr<uint4, Access.Read> weights;
    Ptr<float, Access.Read> weight_scale;
    Ptr<float> y;
    Ptr<float> residual;
    uint channels;
    uint k4;
    uint stride16;
};

void quant_cache_reg<let LARGE_K : bool, let CHUNKS : uint>(
    QuantGemvArgs a, uint tid, uint lane, uint wave, uint group_x,
    out float scale, out float inv_scale) {
    float4 reg[CHUNKS];
    float peak = 0.0f;
    [ForceUnroll] for (uint j = 0u; j < CHUNKS; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < a.k4) {
            reg[j] = load_a16(a.x + i);
            float4 v = abs(reg[j]);
            peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
        } else {
            reg[j] = float4(0.0f);
        }
    }
    float w_peak = WaveActiveMax(peak);
    if (lane == 0u) s_rg_max[wave] = w_peak;
    GroupMemoryBarrierWithGroupSync();
    compute_sym_i8_scale(WaveActiveMax(lane < 8u ? s_rg_max[lane] : 0.0f), scale, inv_scale);
    if (group_x == 0u && tid == 0u) a.scale_out[0] = scale;
    [ForceUnroll] for (uint j = 0u; j < CHUNKS; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < a.k4) {
            uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(reg[j] * inv_scale);
            if (group_x == 0u) a.x_i8[i] = p;
            uint p1 = WaveReadLaneAt(p, lane | 1u);
            uint p2 = WaveReadLaneAt(p, lane | 2u);
            uint p3 = WaveReadLaneAt(p, lane | 3u);
            if ((lane & 3u) == 0u) {
                if (LARGE_K) s_qg8_x[i >> 2u] = uint4(p, p1, p2, p3);
                else         s_rg_x[i >> 2u] = uint4(p, p1, p2, p3);
            }
        }
    }
}

void quant_gemv_w8a8_impl<let LARGE_K : bool>(QuantGemvArgs a, uint3 group, uint3 gtid) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint col0 = group.x * 2u * (kRowWgSize / lanes) + wave * 2u;
    uint col1 = col0 + 1u;
    uint n16 = a.k4 >> 2u;
    bool has0 = col0 < a.channels, has1 = col1 < a.channels;
    Ptr<uint4, Access.Read> w0_ptr = a.weights + uint64_t(has0 ? col0 : 0u) * a.stride16;
    Ptr<uint4, Access.Read> w1_ptr = has1 ? (a.weights + uint64_t(col1) * a.stride16) : w0_ptr;

    uint4 pw0a = (has0 && lane < n16) ? load_a16(w0_ptr + lane) : uint4(0u);
    uint4 pw1a = (has0 && lane < n16) ? load_a16(w1_ptr + lane) : uint4(0u);
    uint4 pw0b = (has0 && lane + lanes < n16) ? load_a16(w0_ptr + lane + lanes) : uint4(0u);
    uint4 pw1b = (has0 && lane + lanes < n16) ? load_a16(w1_ptr + lane + lanes) : uint4(0u);

    float scale, inv_scale;
    if (!LARGE_K) {
        quant_cache_reg<false, 2u>(a, tid, lane, wave, group.x, scale, inv_scale);
    } else if (a.k4 <= 1536u) {
        quant_cache_reg<true, 6u>(a, tid, lane, wave, group.x, scale, inv_scale);
    } else {
        float peak = 0.0f;
        for (uint i = tid; i < a.k4; i += kRowWgSize) {
            float4 v = abs(load_a16(a.x + i));
            peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
        }
        float w_peak = WaveActiveMax(peak);
        if (lane == 0u) s_rg_max[wave] = w_peak;
        GroupMemoryBarrierWithGroupSync();
        compute_sym_i8_scale(WaveActiveMax(lane < 8u ? s_rg_max[lane] : 0.0f), scale, inv_scale);
        if (group.x == 0u && tid == 0u) a.scale_out[0] = scale;
        for (uint i = tid; i < a.k4; i += kRowWgSize) {
            uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(load_a16(a.x + i) * inv_scale);
            if (group.x == 0u) a.x_i8[i] = p;
            uint p1 = WaveReadLaneAt(p, lane | 1u);
            uint p2 = WaveReadLaneAt(p, lane | 2u);
            uint p3 = WaveReadLaneAt(p, lane | 3u);
            if ((lane & 3u) == 0u) s_qg8_x[i >> 2u] = uint4(p, p1, p2, p3);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!has0) return;
    int2 sum = project_pair_smem<LARGE_K>(w0_ptr, w1_ptr, pw0a, pw1a, pw0b, pw1b, n16, lane, lanes);
    if (lane == 0u) {
        precise float y0 = float(sum.x) * (a.weight_scale[col0] * scale);
        a.y[col0] = y0;
        if (a.residual != nullptr) a.residual[col0] = a.residual[col0] + y0;
        if (has1) {
            precise float y1 = float(sum.y) * (a.weight_scale[col1] * scale);
            a.y[col1] = y1;
            if (a.residual != nullptr) a.residual[col1] = a.residual[col1] + y1;
        }
    }
}

// Fuses dynamic row quantization with W8A8 GEMV (+ optional residual add) for K <= 2048.
[shader("compute")] [numthreads(256, 1, 1)]
void vk_quant_gemv_w8a8(uniform QuantGemvArgs a, uint3 group : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    quant_gemv_w8a8_impl<false>(a, group, gtid);
}

// Fuses dynamic row quantization with W8A8 GEMV (+ optional residual add) for 2048 < K <= 8192.
[shader("compute")] [numthreads(256, 1, 1)]
void vk_quant_gemv_w8a8_8k(uniform QuantGemvArgs a, uint3 group : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    quant_gemv_w8a8_impl<true>(a, group, gtid);
}
