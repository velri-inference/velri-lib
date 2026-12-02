// Optional fused Vulkan T=1 dense decode projection shaders (unified [RMS+]QKV+RoPE+KV & [RMS+]GatedGEMV).
// Supports arbitrary dim/K via tiled groupshared caching, F32/F16/BF16 weights, bias, unit_offset,
// SiLU/GeGLU, clamp_limit, ring KV, and full 64-bit BDA via persistent host-BDA argument slabs.
import vk_common;
import sdpa_args;
import activations;
import numeric;
import reductions;

static const uint kNormTile4 = 1024u; // 16 KiB SMEM = 4096 F32 elements per tile
groupshared float4 normalized_input[kNormTile4];

// Full 64-bit BDA slab layout for [RMS+]QKV+RoPE+KV (184 bytes, 8-byte aligned).
struct QkvSlabArgs {
    Ptr<float4, Access.Read> x;
    Ptr<uint8_t, Access.Read> qw;
    Ptr<uint8_t, Access.Read> kw;
    Ptr<uint8_t, Access.Read> vw;
    Ptr<float, Access.Read> q_bias;
    Ptr<float, Access.Read> k_bias;
    Ptr<float, Access.Read> v_bias;
    Ptr<float> q;
    Ptr<float> k;
    Ptr<float> v;
    Ptr<float, Access.Read> c;
    Ptr<float, Access.Read> s;
    Ptr<CacheScalar> k_cache;
    Ptr<CacheScalar> v_cache;
    Ptr<uint, Access.Read> step;
    Ptr<float4, Access.Read> norm_weight;
    Ptr<float4> norm_y;
    uint k4;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint max_ctx;
    uint pos;
    uint kv_pos;
    uint w_fmt;    // 0 = F32, 1 = F16, 2 = BF16
    uint flags;    // bit 0: unit_offset, bit 1: ring_kv, bit 2: has_norm_weight, bit 3: do_rms
    float eps;
    uint pad;
};

// Full 64-bit BDA slab layout for [RMS+]GatedGEMV (104 bytes, 8-byte aligned).
struct GatedGemvSlabArgs {
    Ptr<float4, Access.Read> x;
    Ptr<uint8_t, Access.Read> gate_w;
    Ptr<uint8_t, Access.Read> up_w;
    Ptr<float, Access.Read> gate_bias;
    Ptr<float, Access.Read> up_bias;
    Ptr<float> up;
    Ptr<float> y;
    Ptr<float4, Access.Read> norm_weight;
    Ptr<float4> norm_y;
    uint m;
    uint k4;
    uint w_stride_bytes;
    uint w_fmt;       // 0 = F32, 1 = F16, 2 = BF16
    uint flags;       // bit 0: unit_offset, bit 1: GeGLU (1) vs SiLU (0), bit 2: has_norm_weight, bit 3: do_rms
    float clamp_limit;
    float eps;
    uint pad;
};

float compute_rms_scale(Ptr<float4, Access.Read> x, uint k4, float eps, uint tid) {
    float partial = 0.0f;
    for (uint i = tid; i < k4; i += kRowWgSize) {
        float4 v = load_a16(x + i);
        partial += dot(v, v);
    }
    return rsqrt(wg_reduce_sum(partial, tid, kRowWgSize) / float(k4 * 4u) + eps);
}

void fill_norm_tile(Ptr<float4, Access.Read> x, Ptr<float4, Access.Read> weight,
                    Ptr<float4> output, uint tile_start, uint tile_len,
                    float scale, bool has_weight, float uoff, bool publish, uint tid) {
    for (uint i = tid; i < tile_len; i += kRowWgSize) {
        uint g = tile_start + i;
        float4 v = load_a16(x + g) * scale;
        if (has_weight) {
            v *= (load_a16(weight + g) + float4(uoff));
        }
        normalized_input[i] = v;
        if (publish) store_a16(output + g, v);
    }
    GroupMemoryBarrierWithGroupSync();
}

float2 dot_pair_unnorm(Ptr<float4, Access.Read> x, Ptr<uint8_t, Access.Read> first,
                       Ptr<uint8_t, Access.Read> second, uint k4, uint w_fmt,
                       uint lane, uint lanes) {
    float2 sums = float2(0.0f);
    if (w_fmt == 0u) {
        Ptr<float4, Access.Read> f4 = Ptr<float4, Access.Read>(first);
        Ptr<float4, Access.Read> s4 = Ptr<float4, Access.Read>(second);
        uint i = lane;
        for (; i + lanes < k4; i += 2u * lanes) {
            float4 x0 = load_a16(x + i);
            float4 x1 = load_a16(x + i + lanes);
            float4 fa0 = load_a16(f4 + i), fa1 = load_a16(f4 + i + lanes);
            float4 sa0 = load_a16(s4 + i), sa1 = load_a16(s4 + i + lanes);
            sums.x += dot(x0, fa0) + dot(x1, fa1);
            sums.y += dot(x0, sa0) + dot(x1, sa1);
        }
        for (; i < k4; i += lanes) {
            float4 inp = load_a16(x + i);
            sums.x += dot(inp, load_a16(f4 + i));
            sums.y += dot(inp, load_a16(s4 + i));
        }
    } else {
        uint k8 = k4 >> 1u;
        Ptr<uint4, Access.Read> f8 = Ptr<uint4, Access.Read>(first);
        Ptr<uint4, Access.Read> s8 = Ptr<uint4, Access.Read>(second);
        uint i = lane;
        for (; i + lanes < k8; i += 2u * lanes) {
            uint i1 = i + lanes;
            float4 x0lo = load_a16(x + (i << 1u)), x0hi = load_a16(x + (i << 1u) + 1u);
            float4 x1lo = load_a16(x + (i1 << 1u)), x1hi = load_a16(x + (i1 << 1u) + 1u);
            uint4 f0r = load_a16(f8 + i), f1r = load_a16(f8 + i1);
            uint4 s0r = load_a16(s8 + i), s1r = load_a16(s8 + i1);
            float4 f0lo, f0hi, f1lo, f1hi, s0lo, s0hi, s1lo, s1hi;
            if (w_fmt == 1u) {
                unpack_f16x8_u4(f0r, f0lo, f0hi); unpack_f16x8_u4(f1r, f1lo, f1hi);
                unpack_f16x8_u4(s0r, s0lo, s0hi); unpack_f16x8_u4(s1r, s1lo, s1hi);
            } else {
                unpack_bf16x8_u4(f0r, f0lo, f0hi); unpack_bf16x8_u4(f1r, f1lo, f1hi);
                unpack_bf16x8_u4(s0r, s0lo, s0hi); unpack_bf16x8_u4(s1r, s1lo, s1hi);
            }
            sums.x += dot(x0lo, f0lo) + dot(x0hi, f0hi) + dot(x1lo, f1lo) + dot(x1hi, f1hi);
            sums.y += dot(x0lo, s0lo) + dot(x0hi, s0hi) + dot(x1lo, s1lo) + dot(x1hi, s1hi);
        }
        for (; i < k8; i += lanes) {
            float4 xlo = load_a16(x + (i << 1u));
            float4 xhi = load_a16(x + (i << 1u) + 1u);
            float4 flo, fhi, slo, shi;
            if (w_fmt == 1u) {
                unpack_f16x8_u4(load_a16(f8 + i), flo, fhi);
                unpack_f16x8_u4(load_a16(s8 + i), slo, shi);
            } else {
                unpack_bf16x8_u4(load_a16(f8 + i), flo, fhi);
                unpack_bf16x8_u4(load_a16(s8 + i), slo, shi);
            }
            sums.x += dot(xlo, flo) + dot(xhi, fhi);
            sums.y += dot(xlo, slo) + dot(xhi, shi);
        }
        if ((k4 & 1u) != 0u && lane == 0u) {
            uint last = k4 - 1u;
            float4 inp = load_a16(x + last);
            sums.x += dot(inp, load_w4_typed(first, last, w_fmt));
            sums.y += dot(inp, load_w4_typed(second, last, w_fmt));
        }
    }
    return WaveActiveSum(sums);
}

void dot_pair_smem_tile(Ptr<uint8_t, Access.Read> first, Ptr<uint8_t, Access.Read> second,
                        uint tile_start, uint tile_len, uint w_fmt,
                        uint lane, uint lanes, inout float2 sums) {
    if (w_fmt == 0u) {
        Ptr<float4, Access.Read> f4 = Ptr<float4, Access.Read>(first) + tile_start;
        Ptr<float4, Access.Read> s4 = Ptr<float4, Access.Read>(second) + tile_start;
        uint i = lane;
        for (; i + lanes < tile_len; i += 2u * lanes) {
            float4 x0 = normalized_input[i];
            float4 x1 = normalized_input[i + lanes];
            float4 fa0 = load_a16(f4 + i), fa1 = load_a16(f4 + i + lanes);
            float4 sa0 = load_a16(s4 + i), sa1 = load_a16(s4 + i + lanes);
            sums.x += dot(x0, fa0) + dot(x1, fa1);
            sums.y += dot(x0, sa0) + dot(x1, sa1);
        }
        for (; i < tile_len; i += lanes) {
            float4 inp = normalized_input[i];
            sums.x += dot(inp, load_a16(f4 + i));
            sums.y += dot(inp, load_a16(s4 + i));
        }
    } else {
        uint tile_start8 = tile_start >> 1u;
        uint tile_len8 = tile_len >> 1u;
        Ptr<uint4, Access.Read> f8 = Ptr<uint4, Access.Read>(first) + tile_start8;
        Ptr<uint4, Access.Read> s8 = Ptr<uint4, Access.Read>(second) + tile_start8;
        uint i = lane;
        for (; i + lanes < tile_len8; i += 2u * lanes) {
            uint i1 = i + lanes;
            float4 x0lo = normalized_input[i << 1u], x0hi = normalized_input[(i << 1u) + 1u];
            float4 x1lo = normalized_input[i1 << 1u], x1hi = normalized_input[(i1 << 1u) + 1u];
            uint4 f0r = load_a16(f8 + i), f1r = load_a16(f8 + i1);
            uint4 s0r = load_a16(s8 + i), s1r = load_a16(s8 + i1);
            float4 f0lo, f0hi, f1lo, f1hi, s0lo, s0hi, s1lo, s1hi;
            if (w_fmt == 1u) {
                unpack_f16x8_u4(f0r, f0lo, f0hi); unpack_f16x8_u4(f1r, f1lo, f1hi);
                unpack_f16x8_u4(s0r, s0lo, s0hi); unpack_f16x8_u4(s1r, s1lo, s1hi);
            } else {
                unpack_bf16x8_u4(f0r, f0lo, f0hi); unpack_bf16x8_u4(f1r, f1lo, f1hi);
                unpack_bf16x8_u4(s0r, s0lo, s0hi); unpack_bf16x8_u4(s1r, s1lo, s1hi);
            }
            sums.x += dot(x0lo, f0lo) + dot(x0hi, f0hi) + dot(x1lo, f1lo) + dot(x1hi, f1hi);
            sums.y += dot(x0lo, s0lo) + dot(x0hi, s0hi) + dot(x1lo, s1lo) + dot(x1hi, s1hi);
        }
        for (; i < tile_len8; i += lanes) {
            float4 xlo = normalized_input[i << 1u];
            float4 xhi = normalized_input[(i << 1u) + 1u];
            float4 flo, fhi, slo, shi;
            if (w_fmt == 1u) {
                unpack_f16x8_u4(load_a16(f8 + i), flo, fhi);
                unpack_f16x8_u4(load_a16(s8 + i), slo, shi);
            } else {
                unpack_bf16x8_u4(load_a16(f8 + i), flo, fhi);
                unpack_bf16x8_u4(load_a16(s8 + i), slo, shi);
            }
            sums.x += dot(xlo, flo) + dot(xhi, fhi);
            sums.y += dot(xlo, slo) + dot(xhi, shi);
        }
        if ((tile_len & 1u) != 0u && lane == 0u) {
            uint last = tile_len - 1u;
            float4 inp = normalized_input[last];
            sums.x += dot(inp, load_w4_typed(first, tile_start + last, w_fmt));
            sums.y += dot(inp, load_w4_typed(second, tile_start + last, w_fmt));
        }
    }
}

void write_qkv_pair(QkvSlabArgs a, bool cache, bool value, uint head, uint dim, uint col,
                    uint half_dim, float2 projected) {
    Ptr<float, Access.Read> bias = value ? a.v_bias : (cache ? a.k_bias : a.q_bias);
    if (bias != nullptr) {
        projected.x += bias[col];
        projected.y += bias[col + half_dim];
    }
    if (!value) {
        uint pos = step_word_or(a.step, 1u, a.pos, a.c);
        uint64_t index = uint64_t(pos) * half_dim + dim;
        float lo, hi;
        rope_rotate_pair(projected.x, projected.y, a.c[index], a.s[index], lo, hi);
        projected = float2(lo, hi);
    }
    Ptr<float> dst = value ? a.v : (cache ? a.k : a.q);
    dst[col] = projected.x;
    dst[col + half_dim] = projected.y;
    uint kv_pos = step_word_or(a.step, 2u, a.kv_pos, a.c);
    if (cache && a.max_ctx > 0u) {
        bool ring_kv = (a.flags & 2u) != 0u;
        uint slot = ring_kv ? (kv_pos % a.max_ctx) : kv_pos;
        if (ring_kv || kv_pos < a.max_ctx) {
            Ptr<CacheScalar> kv = value ? a.v_cache : a.k_cache;
            uint64_t offset = (uint64_t(slot) * a.kv_heads + head) * a.head_dim + dim;
            kv[offset] = CacheScalar(projected.x);
            kv[offset + half_dim] = CacheScalar(projected.y);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_qkv_f32(uniform SlabDispatchArgs push, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    QkvSlabArgs a = Ptr<QkvSlabArgs, Access.Read>(push.slab)[0];
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint warps_per_wg = kRowWgSize / lanes;
    uint half_dim = a.head_dim / 2u;
    uint q_pairs = a.q_heads * half_dim;
    uint kv_pairs = a.kv_heads * half_dim;
    uint total_pairs = q_pairs + 2u * kv_pairs;
    uint total_wgs = (total_pairs + warps_per_wg - 1u) / warps_per_wg;
    uint gx = push.grid_x > 0u ? push.grid_x : total_wgs;
    uint64_t row_bytes = uint64_t(a.k4) * (a.w_fmt == 0u ? 16ull : 8ull);

    if ((a.flags & 8u) == 0u) {
        uint stride_jobs = gx * warps_per_wg;
        for (uint job = gid.x * warps_per_wg + WaveGetWaveIndex(); job < total_pairs; job += stride_jobs) {
            bool cache = job >= q_pairs;
            bool value = job >= q_pairs + kv_pairs;
            uint pair = value ? (job - q_pairs - kv_pairs) : (cache ? (job - q_pairs) : job);
            uint head = pair / half_dim;
            uint dim = pair % half_dim;
            uint col = head * a.head_dim + dim;
            Ptr<uint8_t, Access.Read> weights = value ? a.vw : (cache ? a.kw : a.qw);
            Ptr<uint8_t, Access.Read> first = weights + uint64_t(col) * row_bytes;
            Ptr<uint8_t, Access.Read> second = first + uint64_t(half_dim) * row_bytes;
            float2 projected = dot_pair_unnorm(a.x, first, second, a.k4, a.w_fmt, lane, lanes);
            if (lane == 0u) {
                write_qkv_pair(a, cache, value, head, dim, col, half_dim, projected);
            }
        }
        return;
    }

    bool has_weight = (a.flags & 4u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;
    float scale = compute_rms_scale(a.x, a.k4, a.eps, tid);

    if (a.k4 <= kNormTile4) {
        fill_norm_tile(a.x, a.norm_weight, a.norm_y, 0u, a.k4, scale, has_weight, uoff, gid.x == 0u, tid);
        for (uint wg = gid.x; wg < total_wgs; wg += gx) {
            uint job = wg * warps_per_wg + WaveGetWaveIndex();
            if (job >= total_pairs) continue;
            bool cache = job >= q_pairs;
            bool value = job >= q_pairs + kv_pairs;
            uint pair = value ? (job - q_pairs - kv_pairs) : (cache ? (job - q_pairs) : job);
            uint head = pair / half_dim;
            uint dim = pair % half_dim;
            uint col = head * a.head_dim + dim;
            Ptr<uint8_t, Access.Read> weights = value ? a.vw : (cache ? a.kw : a.qw);
            Ptr<uint8_t, Access.Read> first = weights + uint64_t(col) * row_bytes;
            Ptr<uint8_t, Access.Read> second = first + uint64_t(half_dim) * row_bytes;
            float2 sums = float2(0.0f);
            dot_pair_smem_tile(first, second, 0u, a.k4, a.w_fmt, lane, lanes, sums);
            sums = WaveActiveSum(sums);
            if (lane == 0u) {
                write_qkv_pair(a, cache, value, head, dim, col, half_dim, sums);
            }
        }
        return;
    }

    // Tiled arbitrary-dim path (dim > 4096, e.g. 5120 / 8192).
    for (uint wg = gid.x; wg < total_wgs; wg += gx) {
        uint job = wg * warps_per_wg + WaveGetWaveIndex();
        bool valid = job < total_pairs;
        bool cache = job >= q_pairs;
        bool value = job >= q_pairs + kv_pairs;
        uint pair = value ? (job - q_pairs - kv_pairs) : (cache ? (job - q_pairs) : job);
        uint head = valid ? (pair / half_dim) : 0u;
        uint dim = valid ? (pair % half_dim) : 0u;
        uint col = head * a.head_dim + dim;
        Ptr<uint8_t, Access.Read> weights = value ? a.vw : (cache ? a.kw : a.qw);
        Ptr<uint8_t, Access.Read> first = weights + uint64_t(col) * row_bytes;
        Ptr<uint8_t, Access.Read> second = first + uint64_t(half_dim) * row_bytes;

        float2 sums = float2(0.0f);
        for (uint tile = 0u; tile < a.k4; tile += kNormTile4) {
            uint tile_len = min(kNormTile4, a.k4 - tile);
            fill_norm_tile(a.x, a.norm_weight, a.norm_y, tile, tile_len, scale, has_weight, uoff,
                           wg == 0u, tid);
            if (valid) {
                dot_pair_smem_tile(first, second, tile, tile_len, a.w_fmt, lane, lanes, sums);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            sums = WaveActiveSum(sums);
            if (lane == 0u) {
                write_qkv_pair(a, cache, value, head, dim, col, half_dim, sums);
            }
        }
    }
}

void write_gated_pair(GatedGemvSlabArgs a, uint col, float2 projected) {
    if (a.gate_bias != nullptr) projected.x += a.gate_bias[col];
    if (a.up_bias != nullptr) projected.y += a.up_bias[col];
    a.up[col] = projected.y;
    float g = apply_symmetric_clamp(projected.x, a.clamp_limit);
    float u = apply_symmetric_clamp(projected.y, a.clamp_limit);
    float ag = ((a.flags & 2u) != 0u) ? ActGeluTanh::apply(g) : ActSiLU::apply(g);
    a.y[col] = ag * u;
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_gated_gemv_f32(uniform SlabDispatchArgs push, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    GatedGemvSlabArgs a = Ptr<GatedGemvSlabArgs, Access.Read>(push.slab)[0];
    uint tid = gtid.x;
    uint lane = WaveGetLaneIndex();
    uint lanes = WaveGetLaneCount();
    uint warps_per_wg = kRowWgSize / lanes;
    uint total_wgs = (a.m + warps_per_wg - 1u) / warps_per_wg;
    uint gx = push.grid_x > 0u ? push.grid_x : total_wgs;

    if ((a.flags & 8u) == 0u) {
        uint stride_cols = gx * warps_per_wg;
        for (uint col = gid.x * warps_per_wg + WaveGetWaveIndex(); col < a.m; col += stride_cols) {
            uint64_t offset = uint64_t(col) * uint64_t(a.w_stride_bytes);
            float2 projected = dot_pair_unnorm(a.x, a.gate_w + offset, a.up_w + offset, a.k4, a.w_fmt,
                                               lane, lanes);
            if (lane == 0u) {
                write_gated_pair(a, col, projected);
            }
        }
        return;
    }

    bool has_weight = (a.flags & 4u) != 0u;
    float uoff = ((a.flags & 1u) != 0u) ? 1.0f : 0.0f;
    float scale = compute_rms_scale(a.x, a.k4, a.eps, tid);

    if (a.k4 <= kNormTile4) {
        fill_norm_tile(a.x, a.norm_weight, a.norm_y, 0u, a.k4, scale, has_weight, uoff, gid.x == 0u, tid);
        for (uint wg = gid.x; wg < total_wgs; wg += gx) {
            uint col = wg * warps_per_wg + WaveGetWaveIndex();
            if (col >= a.m) continue;
            uint64_t offset = uint64_t(col) * uint64_t(a.w_stride_bytes);
            float2 sums = float2(0.0f);
            dot_pair_smem_tile(a.gate_w + offset, a.up_w + offset, 0u, a.k4, a.w_fmt, lane, lanes, sums);
            sums = WaveActiveSum(sums);
            if (lane == 0u) {
                write_gated_pair(a, col, sums);
            }
        }
        return;
    }

    for (uint wg = gid.x; wg < total_wgs; wg += gx) {
        uint col = wg * warps_per_wg + WaveGetWaveIndex();
        bool valid = col < a.m;
        uint64_t offset = uint64_t(valid ? col : 0u) * uint64_t(a.w_stride_bytes);
        float2 sums = float2(0.0f);
        for (uint tile = 0u; tile < a.k4; tile += kNormTile4) {
            uint tile_len = min(kNormTile4, a.k4 - tile);
            fill_norm_tile(a.x, a.norm_weight, a.norm_y, tile, tile_len, scale, has_weight, uoff,
                           wg == 0u, tid);
            if (valid) {
                dot_pair_smem_tile(a.gate_w + offset, a.up_w + offset, tile, tile_len, a.w_fmt,
                                   lane, lanes, sums);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (valid) {
            sums = WaveActiveSum(sums);
            if (lane == 0u) {
                write_gated_pair(a, col, sums);
            }
        }
    }
}
