// Q-tiled FlashAttention-2 using KHR CooperativeMatrix (16x16x16 FP16 -> FP32).
// Four warps own four disjoint 16-row query tiles (64 queries/WG) and share one 32-key
// KV tile staged in shared memory, eliminating cross-warp softmax merges and 4x redundant
// KV global traffic. Supports both mixed-precision F16 KV and compensated FP32 KV (~2e-7).
import attention_args;
import flash_attention_half;
import key_iter;
import vk_common;

typealias LeftTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixA>;
typealias RightTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixB>;
typealias AccTile = linalg::CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;

static const float kLog2E = 1.4426950408889634f;
static const uint kKvStrideU = 36u;       // 72 halfs per row (32 keys * 36 uint = 4.5 KiB)
static const uint kScoreStride = 36u;     // 36 floats per row (16 rows * 36 = 576 uints/warp)
static const uint kProbStrideU = 20u;     // 40 halfs per row (16 rows * 20 = 320 uints/warp)
static const uint kProbWaveU = 16u * kProbStrideU;

#if defined(VELRI_F16_KV) && !defined(VELRI_F16_KV_COMP)
static const bool kCompensated = false;
#else
static const bool kCompensated = true;
#endif

// Alias per-warp score tile (576 u32) with prob_hi (+ prob_lo when compensated: 640 u32)
// in one scratch buffer -> 19,456 B total SMEM (2 WGs/SM on 48 KiB SMEM GPUs).
static const uint kWaveScratchU = kCompensated ? (2u * kProbWaveU) : (16u * kScoreStride);

groupshared uint s_kv[32u * kKvStrideU];
#ifdef VELRI_F16_KV
groupshared uint s_v[32u * kKvStrideU];
groupshared uint s_kv_lo[1u];
#else
groupshared uint s_v[1u];
groupshared uint s_kv_lo[32u * kKvStrideU];
#endif
groupshared uint s_scratch[4u * kWaveScratchU];

LeftTile load_prob(uint offset) {
    uint layout = 0u, stride = kProbStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_scratch $offset;
        result : $$LeftTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

RightTile load_kv_hi<let LAYOUT : uint>(uint offset) {
    uint layout = LAYOUT, stride = kKvStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_kv $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

RightTile load_v_f16(uint offset) {
    uint layout = 0u, stride = kKvStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_v $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

RightTile load_kv_lo<let LAYOUT : uint>(uint offset) {
    uint layout = LAYOUT, stride = kKvStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_kv_lo $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

void store_score_tile(AccTile tile, uint offset) {
    uint layout = 0u, stride = kScoreStride;
    spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_scratch $offset;
        OpCooperativeMatrixStoreKHR %ptr $tile $layout $stride;
    };
}

AccTile load_broadcast_carry(uint offset) {
    uint layout = 1u, stride = 0u; // ColumnMajor stride 0 broadcasts [row] across all columns.
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_scratch $offset;
        result : $$AccTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

uint pack_half2_hi(float x, float y) {
    return f32tof16(x) | (f32tof16(y) << 16u);
}

uint pack_half2_lo(float x, float y, uint hi) {
    float hx = widen_half(hi);
    float hy = widen_half(hi >> 16u);
    float rx = isfinite(hx) ? (x - hx) * 2048.0f : 0.0f;
    float ry = isfinite(hy) ? (y - hy) * 2048.0f : 0.0f;
    return f32tof16(rx) | (f32tof16(ry) << 16u);
}

#ifdef VELRI_F16_KV
void stage_kv_pair_f16(Ptr<CacheScalar, Access.Read> k_src, uint k_row_stride,
                       Ptr<CacheScalar, Access.Read> v_src, uint v_row_stride,
                       uint base, uint count, uint tid) {
    uint r = tid >> 2u;
    uint q4 = tid & 3u;
    uint dst = r * kKvStrideU + q4 * 8u;
    if (r < count) {
        Ptr<uint4, Access.Read> pk = Ptr<uint4, Access.Read>(k_src + uint64_t(base + r) * k_row_stride) + q4 * 2u;
        Ptr<uint4, Access.Read> pv = Ptr<uint4, Access.Read>(v_src + uint64_t(base + r) * v_row_stride) + q4 * 2u;
        uint4 k0 = load_a16(pk), k1 = load_a16(pk + 1u);
        uint4 v0 = load_a16(pv), v1 = load_a16(pv + 1u);
        s_kv[dst + 0u] = k0.x; s_kv[dst + 1u] = k0.y; s_kv[dst + 2u] = k0.z; s_kv[dst + 3u] = k0.w;
        s_kv[dst + 4u] = k1.x; s_kv[dst + 5u] = k1.y; s_kv[dst + 6u] = k1.z; s_kv[dst + 7u] = k1.w;
        s_v[dst + 0u] = v0.x; s_v[dst + 1u] = v0.y; s_v[dst + 2u] = v0.z; s_v[dst + 3u] = v0.w;
        s_v[dst + 4u] = v1.x; s_v[dst + 5u] = v1.y; s_v[dst + 6u] = v1.z; s_v[dst + 7u] = v1.w;
    } else {
        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            s_kv[dst + u] = 0u;
            s_v[dst + u] = 0u;
        }
    }
}
#endif

void stage_kv_tile(Ptr<CacheScalar, Access.Read> src, uint row_stride, uint base, uint count, uint tid) {
    // 128 threads cooperatively load 32 rows x 64 elems = 2048 elems (16 elems = 4 float4s / 2 uint4s per thread).
    // Each thread owns 1 row-quarter: r = tid / 4 (0..31), q4 = tid % 4 (0..3 -> 16 elems = 8 uints).
    uint r = tid >> 2u;
    uint q4 = tid & 3u;
    uint dst = r * kKvStrideU + q4 * 8u;
    if (r < count) {
#ifdef VELRI_F16_KV
        Ptr<uint4, Access.Read> p = Ptr<uint4, Access.Read>(src + uint64_t(base + r) * row_stride) + q4 * 2u;
        uint4 v0 = load_a16(p);
        uint4 v1 = load_a16(p + 1u);
        s_kv[dst + 0u] = v0.x; s_kv[dst + 1u] = v0.y; s_kv[dst + 2u] = v0.z; s_kv[dst + 3u] = v0.w;
        s_kv[dst + 4u] = v1.x; s_kv[dst + 5u] = v1.y; s_kv[dst + 6u] = v1.z; s_kv[dst + 7u] = v1.w;
#else
        Ptr<float4, Access.Read> p = Ptr<float4, Access.Read>(src + uint64_t(base + r) * row_stride) + q4 * 4u;
        [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
            float4 v = load_a16(p + u);
            uint h0 = pack_half2_hi(v.x, v.y);
            uint h1 = pack_half2_hi(v.z, v.w);
            s_kv[dst + u * 2u] = h0;
            s_kv[dst + u * 2u + 1u] = h1;
            s_kv_lo[dst + u * 2u] = pack_half2_lo(v.x, v.y, h0);
            s_kv_lo[dst + u * 2u + 1u] = pack_half2_lo(v.z, v.w, h1);
        }
#endif
    } else {
        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            s_kv[dst + u] = 0u;
#ifndef VELRI_F16_KV
            s_kv_lo[dst + u] = 0u;
#endif
        }
    }
}

void repair_row_lane(AttentionArgs a, Ptr<float4, Access.Read> q4,
                     Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
                     DenseRangeIter range, uint side, out float4 out_v[8]) {
    float high = asfloat(0xff800000u), mass = 0.0f;
    float4 acc[8];
    [ForceUnroll] for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    for (uint t = 0u; t < range.len; ++t) {
        uint pos = range.start + t;
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
        float d = 0.0f;
        for (uint i = 0u; i < 16u; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
        float s = d * (a.scale * kLog2E);
        float nh = max(high, s);
        bool neg_inf_max = (nh == asfloat(0xff800000u));
        float carry = (mass != 0.0f) ? (neg_inf_max ? 1.0f : exp2(high - nh)) : 0.0f;
        float w = (neg_inf_max && s == asfloat(0xff800000u)) ? 0.0f : exp2(s - nh);
        mass = mass * carry + w;
        high = nh;
        Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos) * a.v_row_stride);
        [ForceUnroll] for (uint h = 0u; h < 2u; ++h) {
            uint c4 = h * 8u + side * 4u;
            [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                acc[h * 4u + u] = fma(float4(w), load_cache4(vr + c4 + u), acc[h * 4u + u] * carry);
            }
        }
    }
    [ForceUnroll] for (uint i = 0u; i < 8u; ++i) {
        out_v[i] = (mass != 0.0f) ? (acc[i] / mass) : float4(0.0f);
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_fa2_f32(uniform AttentionArgs a, uint3 group : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint tid = wave * 32u + lane;
    uint num_q_blocks = (a.rows + 63u) >> 6u;
    uint bx = (a.causal != 0u) ? (num_q_blocks - 1u - group.x) : group.x;
    uint wg_first = bx * 64u;
    uint head = group.y;
    uint kv_head = head / (a.n_heads / a.n_kv_heads);
    uint warp_first = wg_first + wave * 16u;
    uint row = lane >> 1u;   // 0..15 within warp's 16 query rows
    uint side = lane & 1u;   // 0 -> cols 0..15, 1 -> cols 16..31
    uint q_row = min(warp_first + row, a.rows - 1u);
    uint pos = attention_kv_pos(a);

    DenseRangeIter range = make_dense_range_iter(pos, q_row, a.rows, a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter wg_first_range = make_dense_range_iter(pos, min(wg_first, a.rows - 1u), a.rows,
                                                          a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter wg_last_range = make_dense_range_iter(pos, min(wg_first + 63u, a.rows - 1u), a.rows,
                                                         a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter w_first_range = make_dense_range_iter(pos, min(warp_first, a.rows - 1u), a.rows,
                                                         a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter w_last_range = make_dense_range_iter(pos, min(warp_first + 15u, a.rows - 1u), a.rows,
                                                        a.max_ctx, a.sliding_window, a.causal);
    uint wg_start = wg_first_range.start;
    uint wg_end = wg_last_range.start + wg_last_range.len;
    uint w_start = w_first_range.start;
    uint w_end = w_last_range.start + w_last_range.len;

    Ptr<float4, Access.Read> q4 = Ptr<float4, Access.Read>(a.q + uint64_t(q_row) * a.q_stride + uint64_t(head) * 64u);
    Ptr<CacheScalar, Access.Read> k_cache = Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kv_head) * a.k_head_stride);
    Ptr<CacheScalar, Access.Read> v_cache = Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kv_head) * a.v_head_stride);

    // Load 16x64 Q per warp into registers (LeftTile[4]) using per-warp s_prob in two 16x32 halves.
    float q_scale = 0.0f;
    float4 q_lo_half[4], q_hi_half[4];
    [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
        q_lo_half[i] = load_a16(q4 + side * 4u + i);
        q_hi_half[i] = load_a16(q4 + 8u + side * 4u + i);
        float4 a0 = abs(q_lo_half[i]), a1 = abs(q_hi_half[i]);
        float4 am = max(a0, a1);
        q_scale = max(q_scale, max(max(am.x, am.y), max(am.z, am.w)));
    }
    q_scale = max(q_scale, WaveReadLaneAt(q_scale, lane ^ 1u));
    if (q_scale == 0.0f) q_scale = 1.0f;
    float inv_q_scale = 1.0f / q_scale;

    LeftTile q_tile[4], q_lo[4];
    uint wave_base = wave * kWaveScratchU;
    uint prob_hi_base = wave_base;
    uint prob_lo_base = wave_base + kProbWaveU;
    [ForceUnroll] for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
            float4 v = (half_idx == 0u ? q_lo_half[i] : q_hi_half[i]) * inv_q_scale;
            uint slot = row * kProbStrideU + side * 8u + i * 2u;
            uint h0 = pack_half2_hi(v.x, v.y);
            uint h1 = pack_half2_hi(v.z, v.w);
            s_scratch[prob_hi_base + slot] = h0;
            s_scratch[prob_hi_base + slot + 1u] = h1;
            if (kCompensated) {
                s_scratch[prob_lo_base + slot] = pack_half2_lo(v.x, v.y, h0);
                s_scratch[prob_lo_base + slot + 1u] = pack_half2_lo(v.z, v.w, h1);
            }
        }
        subgroup_smem_barrier();
        q_tile[half_idx * 2u + 0u] = load_prob(prob_hi_base + 0u);
        q_tile[half_idx * 2u + 1u] = load_prob(prob_hi_base + 8u);
        if (kCompensated) {
            q_lo[half_idx * 2u + 0u] = load_prob(prob_lo_base + 0u);
            q_lo[half_idx * 2u + 1u] = load_prob(prob_lo_base + 8u);
        }
        subgroup_smem_barrier();
    }

    float score_mul = q_scale * (a.scale * kLog2E);
    float high = asfloat(0xff800000u), mass = 0.0f;
    AccTile out_acc[4];
    [ForceUnroll] for (uint c = 0u; c < 4u; ++c) out_acc[c] = AccTile(0.0f);

    for (uint base = wg_start; base < wg_end; base += 32u) {
        uint count = min(32u, wg_end - base);
#ifdef VELRI_F16_KV
        stage_kv_pair_f16(k_cache, a.k_row_stride, v_cache, a.v_row_stride, base, count, tid);
#else
        stage_kv_tile(k_cache, a.k_row_stride, base, count, tid);
#endif
        GroupMemoryBarrierWithGroupSync();

        bool warp_active = (base + count > w_start) && (base < w_end);
        if (warp_active) {
            [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
                AccTile dot_hi = AccTile(0.0f);
                AccTile dot_lo = AccTile(0.0f);
                [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
                    uint kv_off = (t * 16u) * kKvStrideU + i * 8u;
                    RightTile kh = load_kv_hi<1u>(kv_off);
                    dot_hi = linalg::coopMatMulAdd<float, false>(q_tile[i], kh, dot_hi);
                    if (kCompensated) {
#ifndef VELRI_F16_KV
                        RightTile kl = load_kv_lo<1u>(kv_off);
                        dot_lo = linalg::coopMatMulAdd<float, false>(q_tile[i], kl, dot_lo);
#endif
                        dot_lo = linalg::coopMatMulAdd<float, false>(q_lo[i], kh, dot_lo);
                    }
                }
                if (kCompensated) dot_hi = dot_hi + dot_lo * (1.0f / 2048.0f);
                store_score_tile(dot_hi, wave_base + t * 16u);
            }
            subgroup_smem_barrier();

            bool interior = (count == 32u) && (base >= w_last_range.start) &&
                            (base + 32u <= w_first_range.start + w_first_range.len);
            float sc[16];
            float next_high = high;
            uint r_lo = range.start, r_hi = range.start + range.len;
            uint s_row_off = wave_base + row * kScoreStride + side * 16u;
            [ForceUnroll] for (uint j = 0u; j < 16u; ++j) {
                uint key = base + side * 16u + j;
                bool vis = interior || (key >= r_lo && key < r_hi);
                sc[j] = vis ? (asfloat(s_scratch[s_row_off + j]) * score_mul) : asfloat(0xff800000u);
                next_high = max(next_high, sc[j]);
            }
            subgroup_smem_barrier();

            next_high = max(next_high, WaveReadLaneAt(next_high, lane ^ 1u));
            bool neg_inf_max = (next_high == asfloat(0xff800000u));
            float carry = (mass != 0.0f) ? (neg_inf_max ? 1.0f : exp2(high - next_high)) : 1.0f;

            // Rescale out_acc before overwriting aliased s_scratch with probabilities.
            if (!WaveActiveAllTrue(carry == 1.0f)) {
                if (side == 0u) s_scratch[wave_base + row] = asuint(carry);
                subgroup_smem_barrier();
                AccTile alpha = load_broadcast_carry(wave_base);
                [ForceUnroll] for (uint c = 0u; c < 4u; ++c) out_acc[c] = out_acc[c] * alpha;
                subgroup_smem_barrier();
            }

            float tile_mass = 0.0f;
            uint p_slot = row * kProbStrideU + side * 8u;
            [ForceUnroll] for (uint pair = 0u; pair < 8u; ++pair) {
                uint j = pair * 2u;
                uint k0 = base + side * 16u + j;
                float p0 = (interior || (k0 >= r_lo && k0 < r_hi))
                               ? ((neg_inf_max && sc[j] == asfloat(0xff800000u)) ? 0.0f : exp2(sc[j] - next_high))
                               : 0.0f;
                float p1 = (interior || (k0 + 1u >= r_lo && k0 + 1u < r_hi))
                               ? ((neg_inf_max && sc[j + 1u] == asfloat(0xff800000u)) ? 0.0f : exp2(sc[j + 1u] - next_high))
                               : 0.0f;
                uint h = pack_half2_hi(p0, p1);
                s_scratch[prob_hi_base + p_slot + pair] = h;
                if (kCompensated) s_scratch[prob_lo_base + p_slot + pair] = pack_half2_lo(p0, p1, h);
                tile_mass += p0 + p1;
            }
            mass = mass * carry + (tile_mass + WaveReadLaneAt(tile_mass, lane ^ 1u));
            high = next_high;
#ifdef VELRI_F16_KV
            subgroup_smem_barrier();
#endif
        }
#ifndef VELRI_F16_KV
        GroupMemoryBarrierWithGroupSync();
        stage_kv_tile(v_cache, a.v_row_stride, base, count, tid);
        GroupMemoryBarrierWithGroupSync();
#endif

        if (warp_active) {
            AccTile corr[4];
            [ForceUnroll] for (uint c = 0u; c < 4u; ++c) corr[c] = AccTile(0.0f);
            [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
                LeftTile ph = load_prob(prob_hi_base + t * 8u);
                LeftTile pl = kCompensated ? load_prob(prob_lo_base + t * 8u) : ph;
                [ForceUnroll] for (uint c = 0u; c < 4u; ++c) {
                    uint kv_off = (t * 16u) * kKvStrideU + c * 8u;
#ifdef VELRI_F16_KV
                    RightTile vh = load_v_f16(kv_off);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    if (kCompensated) corr[c] = linalg::coopMatMulAdd<float, false>(pl, vh, corr[c]);
#else
                    RightTile vh = load_kv_hi<0u>(kv_off);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    RightTile vl = load_kv_lo<0u>(kv_off);
                    corr[c] = linalg::coopMatMulAdd<float, false>(ph, vl, corr[c]);
                    corr[c] = linalg::coopMatMulAdd<float, false>(pl, vh, corr[c]);
#endif
                }
            }
            if (kCompensated) {
                [ForceUnroll] for (uint c = 0u; c < 4u; ++c)
                    out_acc[c] = out_acc[c] + corr[c] * (1.0f / 2048.0f);
            }
            subgroup_smem_barrier();
        }
        if (base + 32u < wg_end) GroupMemoryBarrierWithGroupSync();
    }

    // Write each warp's 16x64 output in two 16x32 halves through s_scratch (zero cross-warp merge!).
    // Buffer outputs in registers before writing y_row so in-place y == q stays intact if repair runs.
    float inv_mass = (mass != 0.0f) ? (1.0f / mass) : 0.0f;
    bool valid_row = (warp_first + row < a.rows);
    Ptr<float> y_row = a.y + uint64_t(q_row) * a.o_stride + uint64_t(head) * 64u;
    float4 out_v[8];
    bool need_repair = false;
    [ForceUnroll] for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
        store_score_tile(out_acc[half_idx * 2u + 0u], wave_base + 0u);
        store_score_tile(out_acc[half_idx * 2u + 1u], wave_base + 16u);
        subgroup_smem_barrier();
        uint s_off = wave_base + row * kScoreStride + side * 16u;
        [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
            float4 v4 = float4(asfloat(s_scratch[s_off + u * 4u + 0u]),
                               asfloat(s_scratch[s_off + u * 4u + 1u]),
                               asfloat(s_scratch[s_off + u * 4u + 2u]),
                               asfloat(s_scratch[s_off + u * 4u + 3u])) * inv_mass;
            out_v[half_idx * 4u + u] = v4;
            if (!all(isfinite(v4))) need_repair = true;
        }
        if (half_idx == 0u) subgroup_smem_barrier();
    }
    bool row_repair = need_repair || WaveReadLaneAt(need_repair, lane ^ 1u);
    if (valid_row && row_repair) {
        repair_row_lane(a, q4, k_cache, v_cache, range, side, out_v);
    }
    subgroup_smem_barrier();
    if (valid_row) {
        [ForceUnroll] for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint base_col = half_idx * 32u + side * 16u;
            [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                store_f32x4_maybe_a16(y_row + base_col + u * 4u, out_v[half_idx * 4u + u]);
            }
        }
    }
}
