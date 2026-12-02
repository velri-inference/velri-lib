// Optional fused Vulkan W8A8 T=1 decode projection shaders
// (Gated W8A8, RMS+Gated W8A8, QKV+RoPE W8A8, RMS+QKV+RoPE W8A8, Quant+GEMV W8A8).
// Per-entry minimal SMEM (4 KiB for RMS+Gated/QKV, 6 KiB for Quant+GEMV -> 5-7 WGs/SM!),
// 128-thread high-parallelism QKV & Quant+GEMV, wave-tail-free grid-stride loops,
// full 64-bit BDA arg slabs, bias, unit_offset, SiLU/GeGLU, clamp_limit, pre-barrier LDG.128 prefetch.
import vk_common;
import numeric;
import activations;
import epilogue;
import reductions;

// Separate groupshared arrays per shader family so Slang strips unused arrays per .spv:
// - s_w8_rms[256] (4 KiB): used only by RMS+Gated and RMS+QKV (K <= 4096 fast path, streams above)
// - s_w8_q[384]   (6 KiB): used only by Quant+GEMV (K <= 6144 fast path, streams above)
static const uint kW8RmsTile16 = 256u; // 4 KiB SMEM = 4096 int8 elements (7 WGs/SM on 32 KiB SMEM)
static const uint kW8QTile16   = 384u; // 6 KiB SMEM = 6144 int8 elements (5 WGs/SM on 32 KiB SMEM)
groupshared uint4 s_w8_rms[kW8RmsTile16];
groupshared uint4 s_w8_q[kW8QTile16];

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

void pack_quad_rms(uint p, uint local_i4, uint global_i4, uint lane, Ptr<uint> x_i8, bool publish) {
    if (publish) x_i8[global_i4] = p;
    uint p1 = WaveReadLaneAt(p, lane | 1u);
    uint p2 = WaveReadLaneAt(p, lane | 2u);
    uint p3 = WaveReadLaneAt(p, lane | 3u);
    if ((lane & 3u) == 0u) s_w8_rms[local_i4 >> 2u] = uint4(p, p1, p2, p3);
}

void pack_quad_q(uint p, uint local_i4, uint global_i4, uint lane, Ptr<uint> x_i8, bool publish) {
    if (publish) x_i8[global_i4] = p;
    uint p1 = WaveReadLaneAt(p, lane | 1u);
    uint p2 = WaveReadLaneAt(p, lane | 2u);
    uint p3 = WaveReadLaneAt(p, lane | 3u);
    if ((lane & 3u) == 0u) s_w8_q[local_i4 >> 2u] = uint4(p, p1, p2, p3);
}

void project_pair_rms_tile(Ptr<uint4, Access.Read> first, Ptr<uint4, Access.Read> second,
                           uint tile_start16, uint tile_len16, uint lane, uint lanes, inout int2 sum) {
    Ptr<uint4, Access.Read> f0 = first + tile_start16;
    Ptr<uint4, Access.Read> s0 = second + tile_start16;
    uint i = lane;
    for (; i + lanes < tile_len16; i += 2u * lanes) {
        uint4 a0 = load_a16(f0 + i);
        uint4 b0 = load_a16(s0 + i);
        uint4 a1 = load_a16(f0 + i + lanes);
        uint4 b1 = load_a16(s0 + i + lanes);
        uint4 x0 = s_w8_rms[i];
        uint4 x1 = s_w8_rms[i + lanes];
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < tile_len16; i += lanes) {
        uint4 xv = s_w8_rms[i];
        sum.x = dot_i8x16(xv, load_a16(f0 + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(s0 + i), sum.y);
    }
}

void project_pair_rms_prefetched(Ptr<uint4, Access.Read> first, Ptr<uint4, Access.Read> second,
                                 uint4 p0a, uint4 p0b, uint4 p1a, uint4 p1b,
                                 uint k16, uint lane, uint lanes, inout int2 sum) {
    if (lane < k16) {
        uint4 x0 = s_w8_rms[lane];
        sum.x = dot_i8x16(x0, p0a, sum.x); sum.y = dot_i8x16(x0, p0b, sum.y);
    }
    if (lane + lanes < k16) {
        uint4 x1 = s_w8_rms[lane + lanes];
        sum.x = dot_i8x16(x1, p1a, sum.x); sum.y = dot_i8x16(x1, p1b, sum.y);
    }
    uint i = lane + 2u * lanes;
    for (; i + lanes < k16; i += 2u * lanes) {
        uint4 a0 = load_a16(first + i);
        uint4 b0 = load_a16(second + i);
        uint4 a1 = load_a16(first + i + lanes);
        uint4 b1 = load_a16(second + i + lanes);
        uint4 x0 = s_w8_rms[i];
        uint4 x1 = s_w8_rms[i + lanes];
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < k16; i += lanes) {
        uint4 xv = s_w8_rms[i];
        sum.x = dot_i8x16(xv, load_a16(first + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(second + i), sum.y);
    }
}

void project_pair_q_tile(Ptr<uint4, Access.Read> first, Ptr<uint4, Access.Read> second,
                         uint tile_start16, uint tile_len16, uint lane, uint lanes, inout int2 sum) {
    Ptr<uint4, Access.Read> f0 = first + tile_start16;
    Ptr<uint4, Access.Read> s0 = second + tile_start16;
    uint i = lane;
    for (; i + lanes < tile_len16; i += 2u * lanes) {
        uint4 a0 = load_a16(f0 + i);
        uint4 b0 = load_a16(s0 + i);
        uint4 a1 = load_a16(f0 + i + lanes);
        uint4 b1 = load_a16(s0 + i + lanes);
        uint4 x0 = s_w8_q[i];
        uint4 x1 = s_w8_q[i + lanes];
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < tile_len16; i += lanes) {
        uint4 xv = s_w8_q[i];
        sum.x = dot_i8x16(xv, load_a16(f0 + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(s0 + i), sum.y);
    }
}

void project_pair_q_prefetched(Ptr<uint4, Access.Read> first, Ptr<uint4, Access.Read> second,
                               uint4 p0a, uint4 p0b, uint4 p1a, uint4 p1b,
                               uint k16, uint lane, uint lanes, inout int2 sum) {
    if (lane < k16) {
        uint4 x0 = s_w8_q[lane];
        sum.x = dot_i8x16(x0, p0a, sum.x); sum.y = dot_i8x16(x0, p0b, sum.y);
    }
    if (lane + lanes < k16) {
        uint4 x1 = s_w8_q[lane + lanes];
        sum.x = dot_i8x16(x1, p1a, sum.x); sum.y = dot_i8x16(x1, p1b, sum.y);
    }
    uint i = lane + 2u * lanes;
    for (; i + lanes < k16; i += 2u * lanes) {
        uint4 a0 = load_a16(first + i);
        uint4 b0 = load_a16(second + i);
        uint4 a1 = load_a16(first + i + lanes);
        uint4 b1 = load_a16(second + i + lanes);
        uint4 x0 = s_w8_q[i];
        uint4 x1 = s_w8_q[i + lanes];
        sum.x = dot_i8x16(x0, a0, sum.x); sum.y = dot_i8x16(x0, b0, sum.y);
        sum.x = dot_i8x16(x1, a1, sum.x); sum.y = dot_i8x16(x1, b1, sum.y);
    }
    for (; i < k16; i += lanes) {
        uint4 xv = s_w8_q[i];
        sum.x = dot_i8x16(xv, load_a16(first + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(second + i), sum.y);
    }
}

void prepare_rms_quant_rms<let WG : uint>(
    Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> norm_w,
    Ptr<float4> norm_y, Ptr<uint> x_i8, Ptr<float> x_scale,
    uint k16, float eps, bool has_weight, float uoff,
    uint tid, uint lane, bool publish,
    out float out_inv_rms, out float out_scale, out float out_inv_scale,
    out bool out_smem_ready) {
    uint k4 = k16 << 2u;
    if (k4 <= 4u * WG && k16 <= kW8RmsTile16) {
        static const uint kReg = (WG == 256u) ? 2u : 4u;
        if (k4 <= kReg * WG) {
            float4 values[kReg];
            float energy = 0.0f;
            [ForceUnroll] for (uint j = 0u; j < kReg; ++j) {
                uint i = tid + j * WG;
                if (i < k4) {
                    values[j] = load_a16(x + i);
                    energy += dot(values[j], values[j]);
                } else {
                    values[j] = float4(0.0f);
                }
            }
            float inv_rms = rsqrt(wg_reduce_sum(energy, tid, WG) / float(k4 * 4u) + eps);
            float peak = 0.0f;
            [ForceUnroll] for (uint j = 0u; j < kReg; ++j) {
                uint i = tid + j * WG;
                if (i < k4) {
                    float4 w = float4(1.0f);
                    if (has_weight) {
                        w = load_a16(norm_w + i) + float4(uoff);
                        w = select(w == float4(0.0f), float4(0.0f), w);
                    }
                    values[j] *= inv_rms * w;
                    if (publish) store_a16(norm_y + i, values[j]);
                    float4 av = abs(values[j]);
                    peak = max(peak, max(max(av.x, av.y), max(av.z, av.w)));
                }
            }
            float scale, inv_scale;
            compute_sym_i8_scale(wg_reduce_max_once(peak, tid, WG), scale, inv_scale);
            if (publish && tid == 0u) x_scale[0] = scale;
            [ForceUnroll] for (uint j = 0u; j < kReg; ++j) {
                uint i = tid + j * WG;
                if (i < k4) {
                    uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(values[j] * inv_scale);
                    pack_quad_rms(p, i, i, lane, x_i8, publish);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            out_inv_rms = inv_rms;
            out_scale = scale;
            out_inv_scale = inv_scale;
            out_smem_ready = true;
            return;
        }
    }

    float energy = 0.0f;
    for (uint i = tid; i < k4; i += WG) {
        float4 v = load_a16(x + i);
        energy += dot(v, v);
    }
    float inv_rms = rsqrt(wg_reduce_sum(energy, tid, WG) / float(k4 * 4u) + eps);
    float peak = 0.0f;
    for (uint i = tid; i < k4; i += WG) {
        float4 w = float4(1.0f);
        if (has_weight) {
            w = load_a16(norm_w + i) + float4(uoff);
            w = select(w == float4(0.0f), float4(0.0f), w);
        }
        float4 nv = load_a16(x + i) * (inv_rms * w);
        if (publish) store_a16(norm_y + i, nv);
        float4 av = abs(nv);
        peak = max(peak, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float scale, inv_scale;
    compute_sym_i8_scale(wg_reduce_max_once(peak, tid, WG), scale, inv_scale);
    if (publish && tid == 0u) x_scale[0] = scale;
    out_inv_rms = inv_rms;
    out_scale = scale;
    out_inv_scale = inv_scale;
    out_smem_ready = false;

    if (k16 <= kW8RmsTile16) {
        for (uint i = tid; i < k4; i += WG) {
            float4 w = float4(1.0f);
            if (has_weight) {
                w = load_a16(norm_w + i) + float4(uoff);
                w = select(w == float4(0.0f), float4(0.0f), w);
            }
            float4 nv = load_a16(x + i) * (inv_rms * w);
            uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(nv * inv_scale);
            pack_quad_rms(p, i, i, lane, x_i8, publish);
        }
        GroupMemoryBarrierWithGroupSync();
        out_smem_ready = true;
    }
}

void fill_rms_quant_tile<let WG : uint>(Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> norm_w,
                                        Ptr<uint> x_i8, uint tile_start4, uint tile_len4,
                                        float inv_rms, float inv_scale, bool has_weight, float uoff,
                                        uint tid, uint lane, bool publish) {
    for (uint i = tid; i < tile_len4; i += WG) {
        uint g = tile_start4 + i;
        float4 w = float4(1.0f);
        if (has_weight) {
            w = load_a16(norm_w + g) + float4(uoff);
            w = select(w == float4(0.0f), float4(0.0f), w);
        }
        float4 nv = load_a16(x + g) * (inv_rms * w);
        uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(nv * inv_scale);
        pack_quad_rms(p, i, g, lane, x_i8, publish);
    }
    GroupMemoryBarrierWithGroupSync();
}

// ============================================================================
// 1. Gated W8A8 & RMS + Quant + Gated W8A8
// ============================================================================
struct GatedW8SlabArgs {
    Ptr<uint4, Access.Read> x;
    Ptr<uint4, Access.Read> gate_w;
    Ptr<uint4, Access.Read> up_w;
    Ptr<float, Access.Read> x_scale;
    Ptr<float, Access.Read> gate_scale;
    Ptr<float, Access.Read> up_scale;
    Ptr<float, Access.Read> gate_bias;
    Ptr<float, Access.Read> up_bias;
    Ptr<float> up;
    Ptr<float> y;
    uint m;
    uint k16;
    float clamp_limit;
    uint flags;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gated_w8a8(uniform SlabDispatchArgs push, uint3 gid : SV_GroupID) {
    GatedW8SlabArgs a = Ptr<GatedW8SlabArgs, Access.Read>(push.slab)[0];
    uint lane = WaveGetLaneIndex(), lanes = WaveGetLaneCount();
    uint warps_per_wg = kGemvWgSize / lanes;
    uint stride_cols = (push.grid_x > 0u ? push.grid_x : 1u) * warps_per_wg;

    for (uint ch = gid.x * warps_per_wg + WaveGetWaveIndex(); ch < a.m; ch += stride_cols) {
        uint64_t base = uint64_t(ch) * a.k16;
        float2 totals = project_pair(a.x, a.gate_w + base, a.up_w + base, a.k16);
        if (lane == 0u) {
            float g = EpQuantScale::apply_scales(totals.x, a.gate_scale[ch], a.x_scale[0]);
            float u = EpQuantScale::apply_scales(totals.y, a.up_scale[ch], a.x_scale[0]);
            if (a.gate_bias != nullptr) g += a.gate_bias[ch];
            if (a.up_bias != nullptr) u += a.up_bias[ch];
            a.up[ch] = u;
            float gc = apply_symmetric_clamp(g, a.clamp_limit);
            float uc = apply_symmetric_clamp(u, a.clamp_limit);
            float ag = ((a.flags & 2u) != 0u) ? ActGeluTanh::apply(gc) : ActSiLU::apply(gc);
            a.y[ch] = ag * uc;
        }
    }
}

struct RmsGatedW8SlabArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float4> norm_y;
    Ptr<uint> x_i8;
    Ptr<float> x_scale;
    Ptr<uint4, Access.Read> gate_w;
    Ptr<uint4, Access.Read> up_w;
    Ptr<float, Access.Read> gate_scale;
    Ptr<float, Access.Read> up_scale;
    Ptr<float, Access.Read> gate_bias;
    Ptr<float, Access.Read> up_bias;
    Ptr<float> up;
    Ptr<float> y;
    uint m;
    uint k16;
    float eps;
    float clamp_limit;
    uint flags;
    uint pad;
};

void write_rms_gated_out(RmsGatedW8SlabArgs a, uint ch, float2 totals, float scale) {
    float g = EpQuantScale::apply_scales(totals.x, a.gate_scale[ch], scale);
    float u = EpQuantScale::apply_scales(totals.y, a.up_scale[ch], scale);
    if (a.gate_bias != nullptr) g += a.gate_bias[ch];
    if (a.up_bias != nullptr) u += a.up_bias[ch];
    a.up[ch] = u;
    float gc = apply_symmetric_clamp(g, a.clamp_limit);
    float uc = apply_symmetric_clamp(u, a.clamp_limit);
    float ag = ((a.flags & 2u) != 0u) ? ActGeluTanh::apply(gc) : ActSiLU::apply(gc);
    a.y[ch] = ag * uc;
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_gated_w8a8(uniform SlabDispatchArgs push, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    RmsGatedW8SlabArgs a = Ptr<RmsGatedW8SlabArgs, Access.Read>(push.slab)[0];
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint warps_per_wg = kRowWgSize / lanes;
    uint total_wgs = (a.m + warps_per_wg - 1u) / warps_per_wg;
    uint gx = push.grid_x > 0u ? push.grid_x : total_wgs;
    bool has_weight = (a.flags & 4u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;

    uint first_ch = gid.x * warps_per_wg + wave;
    bool first_valid = (gid.x < total_wgs) && (first_ch < a.m) && (a.k16 <= kW8RmsTile16);
    uint64_t first_base = uint64_t(first_valid ? first_ch : 0u) * a.k16;
    Ptr<uint4, Access.Read> gw0 = a.gate_w + first_base;
    Ptr<uint4, Access.Read> uw0 = a.up_w + first_base;
    uint4 pg0 = (first_valid && lane < a.k16) ? load_a16(gw0 + lane) : uint4(0u);
    uint4 pu0 = (first_valid && lane < a.k16) ? load_a16(uw0 + lane) : uint4(0u);
    uint4 pg1 = (first_valid && lane + lanes < a.k16) ? load_a16(gw0 + lane + lanes) : uint4(0u);
    uint4 pu1 = (first_valid && lane + lanes < a.k16) ? load_a16(uw0 + lane + lanes) : uint4(0u);

    float inv_rms = 0.0f, scale = 0.0f, inv_scale = 0.0f;
    bool smem_ready = false;
    prepare_rms_quant_rms<kRowWgSize>(a.x, a.norm_w, a.norm_y, a.x_i8, a.x_scale,
                                      a.k16, a.eps, has_weight, uoff, tid, lane, gid.x == 0u,
                                      inv_rms, scale, inv_scale, smem_ready);
    if (smem_ready) {
        if (first_valid) {
            int2 sum = int2(0, 0);
            project_pair_rms_prefetched(gw0, uw0, pg0, pu0, pg1, pu1, a.k16, lane, lanes, sum);
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_gated_out(a, first_ch, totals, scale);
        }
        for (uint wg = gid.x + gx; wg < total_wgs; wg += gx) {
            uint ch = wg * warps_per_wg + wave;
            if (ch >= a.m) continue;
            uint64_t base = uint64_t(ch) * a.k16;
            int2 sum = int2(0, 0);
            project_pair_rms_tile(a.gate_w + base, a.up_w + base, 0u, a.k16, lane, lanes, sum);
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_gated_out(a, ch, totals, scale);
        }
        return;
    }

    for (uint wg = gid.x; wg < total_wgs; wg += gx) {
        uint ch = wg * warps_per_wg + wave;
        bool valid = ch < a.m;
        uint64_t base = uint64_t(valid ? ch : 0u) * a.k16;
        int2 sum = int2(0, 0);
        for (uint tile16 = 0u; tile16 < a.k16; tile16 += kW8RmsTile16) {
            uint len16 = min(kW8RmsTile16, a.k16 - tile16);
            fill_rms_quant_tile<kRowWgSize>(a.x, a.norm_w, a.x_i8, tile16 << 2u, len16 << 2u,
                                            inv_rms, inv_scale, has_weight, uoff, tid, lane, wg == 0u);
            if (valid) {
                project_pair_rms_tile(a.gate_w + base, a.up_w + base, tile16, len16, lane, lanes, sum);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_gated_out(a, ch, totals, scale);
        }
    }
}

// ============================================================================
// 2. QKV + RoPE W8A8 & RMS + Quant + QKV + RoPE W8A8 (128-thread, 4 KiB SMEM!)
// ============================================================================
struct QkvRopeW8SlabArgs {
    Ptr<uint4, Access.Read> x;
    Ptr<uint4, Access.Read> qw;
    Ptr<uint4, Access.Read> kw;
    Ptr<uint4, Access.Read> vw;
    Ptr<float, Access.Read> x_scale;
    Ptr<float, Access.Read> q_scale;
    Ptr<float, Access.Read> k_scale;
    Ptr<float, Access.Read> v_scale;
    Ptr<float, Access.Read> q_bias;
    Ptr<float, Access.Read> k_bias;
    Ptr<float, Access.Read> v_bias;
    Ptr<float> q;
    Ptr<float> k;
    Ptr<float> v;
    Ptr<float, Access.Read> cos_tbl;
    Ptr<float, Access.Read> sin_tbl;
    Ptr<uint, Access.Read> step;
    uint q_rows;
    uint kv_rows;
    uint k16;
    uint half_dim;
    uint pos;
    uint pad;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_qkv_rope_w8a8(uniform SlabDispatchArgs push, uint3 gid : SV_GroupID) {
    QkvRopeW8SlabArgs a = Ptr<QkvRopeW8SlabArgs, Access.Read>(push.slab)[0];
    uint lane = WaveGetLaneIndex(), lanes = WaveGetLaneCount();
    uint warps_per_wg = kGemvWgSize / lanes;
    uint q_pairs = a.q_rows / 2u;
    uint kv_pairs = a.kv_rows / 2u;
    uint total_pairs = q_pairs + 2u * kv_pairs;
    uint stride_pairs = (push.grid_x > 0u ? push.grid_x : 1u) * warps_per_wg;

    for (uint job = gid.x * warps_per_wg + WaveGetWaveIndex(); job < total_pairs; job += stride_pairs) {
        bool value = job >= q_pairs + kv_pairs;
        bool query = job < q_pairs;
        uint pair = query ? job : (job - q_pairs - (value ? kv_pairs : 0u));
        uint dim = pair % a.half_dim;
        uint row = (pair / a.half_dim) * (2u * a.half_dim) + dim;
        Ptr<uint4, Access.Read> weights = query ? a.qw : (value ? a.vw : a.kw);
        Ptr<uint4, Access.Read> lo = weights + uint64_t(row) * a.k16;
        Ptr<uint4, Access.Read> hi = lo + uint64_t(a.half_dim) * a.k16;
        float2 totals = project_pair(a.x, lo, hi, a.k16);
        if (lane == 0u) {
            Ptr<float, Access.Read> wscale = query ? a.q_scale : (value ? a.v_scale : a.k_scale);
            Ptr<float, Access.Read> bias = query ? a.q_bias : (value ? a.v_bias : a.k_bias);
            float xs = a.x_scale[0];
            float2 y = float2(EpQuantScale::apply_scales(totals.x, wscale[row], xs),
                              EpQuantScale::apply_scales(totals.y, wscale[row + a.half_dim], xs));
            if (bias != nullptr) { y.x += bias[row]; y.y += bias[row + a.half_dim]; }
            if (!value) {
                uint pos = step_word_or(a.step, 1u, a.pos, a.cos_tbl);
                uint64_t idx = uint64_t(pos) * a.half_dim + dim;
                float y0, y1;
                rope_rotate_pair(y.x, y.y, a.cos_tbl[idx], a.sin_tbl[idx], y0, y1);
                y = float2(y0, y1);
            }
            Ptr<float> output = query ? a.q : (value ? a.v : a.k);
            output[row] = y.x;
            output[row + a.half_dim] = y.y;
        }
    }
}

struct RmsQkvW8SlabArgs {
    Ptr<float4, Access.Read> x;
    Ptr<float4, Access.Read> norm_w;
    Ptr<float4> norm_y;
    Ptr<uint> x_i8;
    Ptr<float> x_scale;
    Ptr<uint4, Access.Read> qw;
    Ptr<uint4, Access.Read> kw;
    Ptr<uint4, Access.Read> vw;
    Ptr<float, Access.Read> q_scale;
    Ptr<float, Access.Read> k_scale;
    Ptr<float, Access.Read> v_scale;
    Ptr<float, Access.Read> q_bias;
    Ptr<float, Access.Read> k_bias;
    Ptr<float, Access.Read> v_bias;
    Ptr<float> q;
    Ptr<float> k;
    Ptr<float> v;
    Ptr<float, Access.Read> cos_tbl;
    Ptr<float, Access.Read> sin_tbl;
    Ptr<uint, Access.Read> step;
    uint q_pairs;
    uint kv_pairs;
    uint k16;
    uint half_dim;
    uint pos;
    uint flags;
    float eps;
    uint pad;
};

void write_rms_qkv_w8_pair(RmsQkvW8SlabArgs a, bool query, bool value, uint row, uint dim,
                           float2 totals, float x_scale) {
    Ptr<float, Access.Read> wscale = query ? a.q_scale : (value ? a.v_scale : a.k_scale);
    Ptr<float, Access.Read> bias = query ? a.q_bias : (value ? a.v_bias : a.k_bias);
    float2 y = float2(EpQuantScale::apply_scales(totals.x, wscale[row], x_scale),
                      EpQuantScale::apply_scales(totals.y, wscale[row + a.half_dim], x_scale));
    if (bias != nullptr) { y.x += bias[row]; y.y += bias[row + a.half_dim]; }
    if (!value) {
        uint pos = step_word_or(a.step, 1u, a.pos, a.cos_tbl);
        uint64_t idx = uint64_t(pos) * a.half_dim + dim;
        float y0, y1;
        rope_rotate_pair(y.x, y.y, a.cos_tbl[idx], a.sin_tbl[idx], y0, y1);
        y = float2(y0, y1);
    }
    Ptr<float> output = query ? a.q : (value ? a.v : a.k);
    output[row] = y.x;
    output[row + a.half_dim] = y.y;
}

// 128-thread (4 warps/WG) + 4 KiB SMEM -> 320 WGs on TinyLlama QKV, ALL fit in 1 wave!
[shader("compute")] [numthreads(128, 1, 1)]
void vk_rms_qkv_w8a8(uniform SlabDispatchArgs push, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    RmsQkvW8SlabArgs a = Ptr<RmsQkvW8SlabArgs, Access.Read>(push.slab)[0];
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint warps_per_wg = kGemvWgSize / lanes;
    uint total_pairs = a.q_pairs + 2u * a.kv_pairs;
    uint total_wgs = (total_pairs + warps_per_wg - 1u) / warps_per_wg;
    uint gx = push.grid_x > 0u ? push.grid_x : total_wgs;
    bool has_weight = (a.flags & 4u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;

    uint job0 = gid.x * warps_per_wg + wave;
    bool first_valid = (gid.x < total_wgs) && (job0 < total_pairs) && (a.k16 <= kW8RmsTile16);
    bool value0 = job0 >= a.q_pairs + a.kv_pairs;
    bool query0 = job0 < a.q_pairs;
    uint pair0 = query0 ? job0 : (job0 - a.q_pairs - (value0 ? a.kv_pairs : 0u));
    uint dim0 = first_valid ? (pair0 % a.half_dim) : 0u;
    uint row0 = first_valid ? ((pair0 / a.half_dim) * (2u * a.half_dim) + dim0) : 0u;
    Ptr<uint4, Access.Read> w0 = query0 ? a.qw : (value0 ? a.vw : a.kw);
    Ptr<uint4, Access.Read> lo0 = w0 + uint64_t(row0) * a.k16;
    Ptr<uint4, Access.Read> hi0 = lo0 + uint64_t(a.half_dim) * a.k16;
    uint4 plo0 = (first_valid && lane < a.k16) ? load_a16(lo0 + lane) : uint4(0u);
    uint4 phi0 = (first_valid && lane < a.k16) ? load_a16(hi0 + lane) : uint4(0u);
    uint4 plo1 = (first_valid && lane + lanes < a.k16) ? load_a16(lo0 + lane + lanes) : uint4(0u);
    uint4 phi1 = (first_valid && lane + lanes < a.k16) ? load_a16(hi0 + lane + lanes) : uint4(0u);

    float inv_rms = 0.0f, scale = 0.0f, inv_scale = 0.0f;
    bool smem_ready = false;
    prepare_rms_quant_rms<kGemvWgSize>(a.x, a.norm_w, a.norm_y, a.x_i8, a.x_scale,
                                       a.k16, a.eps, has_weight, uoff, tid, lane, gid.x == 0u,
                                       inv_rms, scale, inv_scale, smem_ready);
    if (smem_ready) {
        if (first_valid) {
            int2 sum = int2(0, 0);
            project_pair_rms_prefetched(lo0, hi0, plo0, phi0, plo1, phi1, a.k16, lane, lanes, sum);
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_qkv_w8_pair(a, query0, value0, row0, dim0, totals, scale);
        }
        for (uint wg = gid.x + gx; wg < total_wgs; wg += gx) {
            uint job = wg * warps_per_wg + wave;
            if (job >= total_pairs) continue;
            bool value = job >= a.q_pairs + a.kv_pairs;
            bool query = job < a.q_pairs;
            uint pair = query ? job : (job - a.q_pairs - (value ? a.kv_pairs : 0u));
            uint dim = pair % a.half_dim;
            uint row = (pair / a.half_dim) * (2u * a.half_dim) + dim;
            Ptr<uint4, Access.Read> weights = query ? a.qw : (value ? a.vw : a.kw);
            Ptr<uint4, Access.Read> lo = weights + uint64_t(row) * a.k16;
            Ptr<uint4, Access.Read> hi = lo + uint64_t(a.half_dim) * a.k16;
            int2 sum = int2(0, 0);
            project_pair_rms_tile(lo, hi, 0u, a.k16, lane, lanes, sum);
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_qkv_w8_pair(a, query, value, row, dim, totals, scale);
        }
        return;
    }

    for (uint wg = gid.x; wg < total_wgs; wg += gx) {
        uint job = wg * warps_per_wg + wave;
        bool valid = job < total_pairs;
        bool value = job >= a.q_pairs + a.kv_pairs;
        bool query = job < a.q_pairs;
        uint pair = query ? job : (job - a.q_pairs - (value ? a.kv_pairs : 0u));
        uint dim = valid ? (pair % a.half_dim) : 0u;
        uint row = valid ? ((pair / a.half_dim) * (2u * a.half_dim) + dim) : 0u;
        Ptr<uint4, Access.Read> weights = query ? a.qw : (value ? a.vw : a.kw);
        Ptr<uint4, Access.Read> lo = weights + uint64_t(row) * a.k16;
        Ptr<uint4, Access.Read> hi = lo + uint64_t(a.half_dim) * a.k16;
        int2 sum = int2(0, 0);
        for (uint tile16 = 0u; tile16 < a.k16; tile16 += kW8RmsTile16) {
            uint len16 = min(kW8RmsTile16, a.k16 - tile16);
            fill_rms_quant_tile<kGemvWgSize>(a.x, a.norm_w, a.x_i8, tile16 << 2u, len16 << 2u,
                                             inv_rms, inv_scale, has_weight, uoff, tid, lane, wg == 0u);
            if (valid) {
                project_pair_rms_tile(lo, hi, tile16, len16, lane, lanes, sum);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            float2 totals = float2(WaveActiveSum(sum));
            if (lane == 0u) write_rms_qkv_w8_pair(a, query, value, row, dim, totals, scale);
        }
    }
}

// ============================================================================
// 3. Unified Arbitrary-K Quant + W8A8 GEMV (128-thread, 6 KiB SMEM, 0 spill!)
// ============================================================================
struct QuantGemvArgs {
    Ptr<float4, Access.Read> x;
    Ptr<uint> x_i8;
    Ptr<float> scale_out;
    Ptr<uint4, Access.Read> weights;
    Ptr<float, Access.Read> weight_scale;
    Ptr<float, Access.Read> bias;
    Ptr<float> y;
    Ptr<float> residual;
    uint channels;
    uint k4;
    uint stride16;
    uint grid_x;
};

void write_quant_gemv_pair(QuantGemvArgs a, uint col0, uint col1, bool has1, int2 sum, float scale) {
    precise float y0 = float(sum.x) * (a.weight_scale[col0] * scale);
    if (a.bias != nullptr) y0 += a.bias[col0];
    a.y[col0] = y0;
    if (a.residual != nullptr) a.residual[col0] = a.residual[col0] + y0;
    if (has1) {
        precise float y1 = float(sum.y) * (a.weight_scale[col1] * scale);
        if (a.bias != nullptr) y1 += a.bias[col1];
        a.y[col1] = y1;
        if (a.residual != nullptr) a.residual[col1] = a.residual[col1] + y1;
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_quant_gemv_w8a8(uniform QuantGemvArgs a, uint3 group : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint wave = WaveGetWaveIndex();
    uint warps_per_wg = kGemvWgSize / lanes;
    uint cols_per_wg = 2u * warps_per_wg;
    uint total_wgs = (a.channels + cols_per_wg - 1u) / cols_per_wg;
    uint gx = a.grid_x > 0u ? a.grid_x : total_wgs;
    uint n16 = a.k4 >> 2u;

    uint col0_0 = group.x * cols_per_wg + wave * 2u;
    uint col1_0 = col0_0 + 1u;
    bool has0_0 = (group.x < total_wgs) && (col0_0 < a.channels) && (n16 <= kW8QTile16);
    bool has1_0 = has0_0 && (col1_0 < a.channels);
    Ptr<uint4, Access.Read> w0_0 = a.weights + uint64_t(has0_0 ? col0_0 : 0u) * a.stride16;
    Ptr<uint4, Access.Read> w1_0 = has1_0 ? (a.weights + uint64_t(col1_0) * a.stride16) : w0_0;
    uint4 pw0a = (has0_0 && lane < n16) ? load_a16(w0_0 + lane) : uint4(0u);
    uint4 pw1a = (has0_0 && lane < n16) ? load_a16(w1_0 + lane) : uint4(0u);
    uint4 pw0b = (has0_0 && lane + lanes < n16) ? load_a16(w0_0 + lane + lanes) : uint4(0u);
    uint4 pw1b = (has0_0 && lane + lanes < n16) ? load_a16(w1_0 + lane + lanes) : uint4(0u);

    float scale = 0.0f, inv_scale = 0.0f;
    if (n16 <= kW8QTile16) {
        if (a.k4 <= 4u * kGemvWgSize) {
            float4 reg[4];
            float peak = 0.0f;
            [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
                uint i = tid + j * kGemvWgSize;
                if (i < a.k4) {
                    reg[j] = load_a16(a.x + i);
                    float4 v = abs(reg[j]);
                    peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
                } else {
                    reg[j] = float4(0.0f);
                }
            }
            compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kGemvWgSize), scale, inv_scale);
            if (group.x == 0u && tid == 0u) a.scale_out[0] = scale;
            [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
                uint i = tid + j * kGemvWgSize;
                if (i < a.k4) {
                    uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(reg[j] * inv_scale);
                    pack_quad_q(p, i, i, lane, a.x_i8, group.x == 0u);
                }
            }
        } else {
            float peak = 0.0f;
            for (uint i = tid; i < a.k4; i += kGemvWgSize) {
                float4 v = abs(load_a16(a.x + i));
                peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
            }
            compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kGemvWgSize), scale, inv_scale);
            if (group.x == 0u && tid == 0u) a.scale_out[0] = scale;
            for (uint i = tid; i < a.k4; i += kGemvWgSize) {
                uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(load_a16(a.x + i) * inv_scale);
                pack_quad_q(p, i, i, lane, a.x_i8, group.x == 0u);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (has0_0) {
            int2 sum = int2(0, 0);
            project_pair_q_prefetched(w0_0, w1_0, pw0a, pw1a, pw0b, pw1b, n16, lane, lanes, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_quant_gemv_pair(a, col0_0, col1_0, has1_0, sum, scale);
        }
        for (uint wg = group.x + gx; wg < total_wgs; wg += gx) {
            uint col0 = wg * cols_per_wg + wave * 2u;
            uint col1 = col0 + 1u;
            if (col0 >= a.channels) continue;
            bool has1 = col1 < a.channels;
            Ptr<uint4, Access.Read> w0_ptr = a.weights + uint64_t(col0) * a.stride16;
            Ptr<uint4, Access.Read> w1_ptr = has1 ? (a.weights + uint64_t(col1) * a.stride16) : w0_ptr;
            int2 sum = int2(0, 0);
            project_pair_q_tile(w0_ptr, w1_ptr, 0u, n16, lane, lanes, sum);
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_quant_gemv_pair(a, col0, col1, has1, sum, scale);
        }
        return;
    }

    // Arbitrary K > 6144: stream K in 6144-element tiles.
    float peak = 0.0f;
    for (uint i = tid; i < a.k4; i += kGemvWgSize) {
        float4 v = abs(load_a16(a.x + i));
        peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
    }
    compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kGemvWgSize), scale, inv_scale);
    if (group.x == 0u && tid == 0u) a.scale_out[0] = scale;

    for (uint wg = group.x; wg < total_wgs; wg += gx) {
        uint col0 = wg * cols_per_wg + wave * 2u;
        uint col1 = col0 + 1u;
        bool has0 = col0 < a.channels;
        bool has1 = col1 < a.channels;
        Ptr<uint4, Access.Read> w0_ptr = a.weights + uint64_t(has0 ? col0 : 0u) * a.stride16;
        Ptr<uint4, Access.Read> w1_ptr = has1 ? (a.weights + uint64_t(col1) * a.stride16) : w0_ptr;
        int2 sum = int2(0, 0);
        for (uint tile16 = 0u; tile16 < n16; tile16 += kW8QTile16) {
            uint len16 = min(kW8QTile16, n16 - tile16);
            uint t4 = tile16 << 2u;
            uint len4 = len16 << 2u;
            for (uint i = tid; i < len4; i += kGemvWgSize) {
                uint g = t4 + i;
                uint p = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(load_a16(a.x + g) * inv_scale);
                pack_quad_q(p, i, g, lane, a.x_i8, wg == 0u);
            }
            GroupMemoryBarrierWithGroupSync();
            if (has0) {
                project_pair_q_tile(w0_ptr, w1_ptr, tile16, len16, lane, lanes, sum);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (has0) {
            sum = WaveActiveSum(sum);
            if (lane == 0u) write_quant_gemv_pair(a, col0, col1, has1, sum, scale);
        }
    }
}
