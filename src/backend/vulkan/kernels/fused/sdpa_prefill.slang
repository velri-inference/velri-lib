// Optional fused Vulkan SDPA Prefill shaders for VELRI_REGION_SDPA lowering:
//   1. Subgroup Flash SDPA (d_k = 32/64/128/256)
//   2. Parameterized Q-tiled FlashAttention-2 (KHR CooperativeMatrix, d_k = 64/128/256, F32 & F16KV)
//   3. NV CooperativeMatrix2 Long-Prefix Prefill (F16KV)
import sdpa_args;
import key_iter;
import vk_common;

bool is_neg_inf(float x) {
    return asuint(x) == 0xFF800000u;
}

// --- 1. Subgroup Flash SDPA (d_k = 32/64/128/256) ---
// Dense Flash SDPA prefill. A workgroup computes several query rows of one head
// while streaming the K/V cache. Score tiles, normalization and values stay on-chip.

groupshared float partial_high[4][4], partial_mass[4][4];
groupshared float4 partial_values[256]; // 4 KiB: fits 4*4*16 (d=64), 2*4*32 (d=128), 1*4*64 (d=256)

void update_flash_tile<let D : uint, let Rows : uint, let Lanes : uint, let Rounds : uint, let Masked : bool>(
    AttentionArgs a, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v, uint base, uint remaining,
    uint start[Rows], uint end[Rows], float4 q[Rows][D/(4u*Lanes)],
    inout float high[Rows], inout float mass[Rows], inout float4 values[Rows][D/(4u*Lanes)])
{
    static const uint keys_per_wave = 32u / Lanes;
    static const uint vectors = D / (4u * Lanes);
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % Lanes, key = lane / Lanes;
    float scores[Rows][Rounds], maxima[Rows];
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) maxima[r] = high[r];
    [ForceUnroll] for (uint i = 0u; i < Rounds; ++i) {
        uint index = (4u * i + wave) * keys_per_wave + key;
        uint t = base + (Masked ? min(index, remaining - 1u) : index);
        Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(k + uint64_t(t) * a.k_row_stride);
        float dots[Rows];
        [ForceUnroll] for (uint r = 0u; r < Rows; ++r) dots[r] = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
            float4 key_vec = load_cache4(row + channel + j * Lanes);
            [ForceUnroll] for (uint r = 0u; r < Rows; ++r) dots[r] += dot(q[r][j], key_vec);
        }
        [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
            [ForceUnroll] for (uint mask = Lanes / 2u; mask > 0u; mask >>= 1u) {
                dots[r] += WaveReadLaneAt(dots[r], lane ^ mask);
            }
            bool valid = !Masked || (index < remaining && t >= start[r] && t < end[r]);
            scores[r][i] = valid ? dots[r] * a.scale : kNegInf;
            maxima[r] = max(maxima[r], scores[r][i]);
        }
    }
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        float next_high = WaveActiveMax(maxima[r]);
        float factor = !is_neg_inf(high[r]) ? exp(high[r] - next_high) : 0.0f;
        mass[r] *= factor;
        [ForceUnroll] for (uint j = 0u; j < vectors; ++j) values[r][j] *= factor;
        high[r] = next_high;
    }
    [ForceUnroll] for (uint i = 0u; i < Rounds; ++i) {
        uint index = (4u * i + wave) * keys_per_wave + key;
        uint t = base + (Masked ? min(index, remaining - 1u) : index);
        Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(v + uint64_t(t) * a.v_row_stride);
        float weights[Rows];
        [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
            bool valid = !Masked || (index < remaining && t >= start[r] && t < end[r]);
            bool h_neginf = is_neg_inf(high[r]);
            weights[r] = (valid && !h_neginf)
                             ? exp(scores[r][i] - high[r])
                             : ((valid && (scores[r][i] != scores[r][i])) ? scores[r][i] : 0.0f);
            mass[r] += weights[r];
        }
        [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
            float4 value = load_cache4(row + channel + j * Lanes);
            [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
                if (!Masked || (index < remaining && t >= start[r] && t < end[r])) {
                    values[r][j] = fma(float4(weights[r]), value, values[r][j]);
                }
            }
        }
    }
}

void flash_attention<let D : uint, let Rows : uint, let Lanes : uint, let Rounds : uint>(
    AttentionArgs a, uint first_row, uint head)
{
    static const uint keys_per_wave = 32u / Lanes;
    static const uint vectors = D / (4u * Lanes);
    static const uint tile_keys = 4u * keys_per_wave * Rounds;
    static const uint d4 = D / 4u;
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % Lanes, key = lane / Lanes;
    uint kv_head = head / (a.n_heads / a.n_kv_heads);
    Ptr<CacheScalar, Access.Read> k = Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kv_head) * a.k_head_stride);
    Ptr<CacheScalar, Access.Read> v = Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kv_head) * a.v_head_stride);
    float4 q[Rows][vectors], values[Rows][vectors];
    float high[Rows], mass[Rows];
    uint start[Rows], end[Rows];
    uint pos = attention_kv_pos(a);
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        uint row = first_row + min(r, a.rows - 1u - first_row);
        DenseRangeIter range = make_dense_range_iter(pos, row, a.rows, a.max_ctx, a.sliding_window, a.causal);
        start[r] = range.start;
        end[r] = range.start + range.len;
        Ptr<float4, Access.Read> query = Ptr<float4, Access.Read>(
            a.q + uint64_t(row) * a.q_stride + uint64_t(head) * D);
        [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
            q[r][j] = load_a16(query + channel + j * Lanes);
            values[r][j] = 0.0f;
        }
        high[r] = kNegInf;
        mass[r] = 0.0f;
    }

    uint base = start[0];
    uint remaining = end[Rows - 1u] - base;
    while (remaining != 0u) {
        bool interior = base >= start[Rows - 1u] && remaining >= tile_keys && end[0] - base >= tile_keys && base < end[0];
        if (interior) {
            update_flash_tile<D, Rows, Lanes, Rounds, false>(a, k, v, base, remaining, start, end, q, high, mass, values);
        } else {
            update_flash_tile<D, Rows, Lanes, Rounds, true>(a, k, v, base, remaining, start, end, q, high, mass, values);
        }
        if (remaining <= tile_keys) break;
        remaining -= tile_keys;
        base += tile_keys;
    }

    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        [ForceUnroll] for (uint mask = Lanes; mask < 32u; mask <<= 1u) {
            mass[r] += WaveReadLaneAt(mass[r], lane ^ mask);
            [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
                values[r][j] += WaveReadLaneAt(values[r][j], lane ^ mask);
            }
        }
        if (lane == 0u) {
            partial_high[r][wave] = high[r];
            partial_mass[r][wave] = mass[r];
        }
        if (key == 0u) {
            [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
                partial_values[(r * 4u + wave) * d4 + channel + j * Lanes] = values[r][j];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint tid = wave * 32u + lane;
    uint r = tid / d4, vector = tid % d4;
    if (r < Rows && r < a.rows - first_row) {
        float largest = max(max(partial_high[r][0], partial_high[r][1]),
                            max(partial_high[r][2], partial_high[r][3]));
        float total = 0.0f;
        float4 value = 0.0f;
        [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
            float factor = partial_mass[r][w] == 0.0f ? 0.0f : exp(partial_high[r][w] - largest);
            total += partial_mass[r][w] * factor;
            value += partial_values[(r * 4u + w) * d4 + vector] * factor;
        }
        Ptr<float> out_row = a.y + uint64_t(first_row + r) * a.o_stride + uint64_t(head) * D;
        store_f32x4_maybe_a16(out_row + vector * 4u, start[r] < end[r] ? value / total : float4(0.0f));
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_flash_attention_f32(uniform AttentionArgs a, uint3 gid : SV_GroupID) {
    if (a.d_k == 32u) flash_attention<32u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y);
    else if (a.d_k == 64u) flash_attention<64u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y);
    else if (a.d_k == 128u) flash_attention<128u, 2u, 8u, 4u>(a, gid.x * 2u, gid.y);
    else flash_attention<256u, 1u, 16u, 4u>(a, gid.x, gid.y);
}

// --- 2. Parameterized Q-tiled FlashAttention-2 (KHR CoopMat, D in {64, 128, 256}) ---
// Four warps own four disjoint 16-row query tiles (64 queries/WG) and share one KV tile
// (32 keys for d=64/128, 16 keys for d=256) staged in <= 27 KiB shared memory.

typealias LeftTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixA>;
typealias RightTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixB>;
typealias AccTile = linalg::CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;

static const uint kMaxKvSmemU = 2176u;    // max(32*36, 32*68, 16*132) = 2176 uints (8.5 KiB)
static const uint kScoreStride = 36u;     // 36 floats per row (16 rows * 36 = 576 uints/warp)
static const uint kProbStrideU = 20u;     // 40 halfs per row (16 rows * 20 = 320 uints/warp)
static const uint kProbWaveU = 16u * kProbStrideU;

#if defined(VELRI_F16_KV) && !defined(VELRI_F16_KV_COMP)
static const bool kCompensated = false;
#else
static const bool kCompensated = true;
#endif

// Total SMEM: 2 * 8704 + 4 * 2560 = 27,648 B (< 32 KiB, gated on VK_CAP_SHARED_32K).
static const uint kWaveScratchU = kCompensated ? (2u * kProbWaveU) : (16u * kScoreStride);

groupshared uint s_kv[kMaxKvSmemU];
#ifdef VELRI_F16_KV
groupshared uint s_v[kMaxKvSmemU];
#else
groupshared uint s_kv_lo[kMaxKvSmemU];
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

RightTile load_kv_hi<let LAYOUT : uint>(uint offset, uint stride_u) {
    uint layout = LAYOUT;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_kv $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride_u;
    };
}

#ifdef VELRI_F16_KV
RightTile load_v_f16(uint offset, uint stride_u) {
    uint layout = 0u;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_v $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride_u;
    };
}
#else
RightTile load_kv_lo<let LAYOUT : uint>(uint offset, uint stride_u) {
    uint layout = LAYOUT;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_kv_lo $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride_u;
    };
}
#endif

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
    uint layout = 1u, stride = 0u;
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
void stage_kv_pair_f16<let D : uint, let TILE_K : uint, let STRIDE_U : uint>(
    Ptr<CacheScalar, Access.Read> k_src, uint k_row_stride,
    Ptr<CacheScalar, Access.Read> v_src, uint v_row_stride,
    uint base, uint count, uint tid)
{
    static const uint kThreadsPerRow = 128u / TILE_K;          // 4 (TK=32), 8 (TK=16)
    static const uint kU4PerThread = (D / 8u) / kThreadsPerRow; // 2 (d=64), 4 (d=128), 4 (d=256)
    uint r = tid / kThreadsPerRow;
    uint c = tid % kThreadsPerRow;
    uint dst = r * STRIDE_U + c * (kU4PerThread * 4u);
    if (r < count) {
        Ptr<uint4, Access.Read> pk = Ptr<uint4, Access.Read>(k_src + uint64_t(base + r) * k_row_stride) + c * kU4PerThread;
        Ptr<uint4, Access.Read> pv = Ptr<uint4, Access.Read>(v_src + uint64_t(base + r) * v_row_stride) + c * kU4PerThread;
        [ForceUnroll] for (uint u = 0u; u < kU4PerThread; ++u) {
            uint4 kv = load_a16(pk + u);
            uint4 vv = load_a16(pv + u);
            uint off = dst + u * 4u;
            s_kv[off + 0u] = kv.x; s_kv[off + 1u] = kv.y; s_kv[off + 2u] = kv.z; s_kv[off + 3u] = kv.w;
            s_v[off + 0u] = vv.x;  s_v[off + 1u] = vv.y;  s_v[off + 2u] = vv.z;  s_v[off + 3u] = vv.w;
        }
    } else {
        [ForceUnroll] for (uint u = 0u; u < kU4PerThread * 4u; ++u) {
            s_kv[dst + u] = 0u;
            s_v[dst + u] = 0u;
        }
    }
}
#else
void stage_kv_tile<let D : uint, let TILE_K : uint, let STRIDE_U : uint>(
    Ptr<CacheScalar, Access.Read> src, uint row_stride, uint base, uint count, uint tid)
{
    static const uint kThreadsPerRow = 128u / TILE_K;          // 4 (TK=32), 8 (TK=16)
    static const uint kF4PerThread = (D / 4u) / kThreadsPerRow; // 4 (d=64), 8 (d=128), 8 (d=256)
    uint r = tid / kThreadsPerRow;
    uint c = tid % kThreadsPerRow;
    uint dst = r * STRIDE_U + c * (kF4PerThread * 2u);
    if (r < count) {
        Ptr<float4, Access.Read> p = Ptr<float4, Access.Read>(src + uint64_t(base + r) * row_stride) + c * kF4PerThread;
        [ForceUnroll] for (uint u = 0u; u < kF4PerThread; ++u) {
            float4 v = load_a16(p + u);
            uint h0 = pack_half2_hi(v.x, v.y);
            uint h1 = pack_half2_hi(v.z, v.w);
            s_kv[dst + u * 2u] = h0;
            s_kv[dst + u * 2u + 1u] = h1;
            s_kv_lo[dst + u * 2u] = pack_half2_lo(v.x, v.y, h0);
            s_kv_lo[dst + u * 2u + 1u] = pack_half2_lo(v.z, v.w, h1);
        }
    } else {
        [ForceUnroll] for (uint u = 0u; u < kF4PerThread * 2u; ++u) {
            s_kv[dst + u] = 0u;
            s_kv_lo[dst + u] = 0u;
        }
    }
}
#endif

void repair_row_to_out<let D : uint>(
    AttentionArgs a, Ptr<float4, Access.Read> q4, Ptr<float> y_row,
    Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
    DenseRangeIter range, uint side)
{
    static const uint kHalves = D / 32u;
    float high = kNegInf, mass = 0.0f;
    // Pass 1: find exact softmax (high, mass) over visible keys without mutating y_row (safe if y==q).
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
    // Pass 2: compute 16-channel slices and write directly to y_row (zero large register array).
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

void prefill_fa2_impl<let D : uint, let TILE_K : uint, let STRIDE_U : uint>(
    AttentionArgs a, uint3 group)
{
    static const uint kDTiles = D / 16u;      // 4 (d=64), 8 (d=128), 16 (d=256)
    static const uint kHalves = D / 32u;      // 2 (d=64), 4 (d=128), 8 (d=256)
    static const uint kKTiles = TILE_K / 16u; // 2 (TK=32), 1 (TK=16)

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

    Ptr<float4, Access.Read> q4 = Ptr<float4, Access.Read>(a.q + uint64_t(q_row) * a.q_stride + uint64_t(head) * D);
    Ptr<CacheScalar, Access.Read> k_cache = Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kv_head) * a.k_head_stride);
    Ptr<CacheScalar, Access.Read> v_cache = Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kv_head) * a.v_head_stride);

    // Pass 1: find per-row max abs across all D query channels.
    float q_scale = 0.0f;
    [ForceUnroll] for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
        [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
            float4 av = abs(load_a16(q4 + half_idx * 8u + side * 4u + i));
            q_scale = max(q_scale, max(max(av.x, av.y), max(av.z, av.w)));
        }
    }
    q_scale = max(q_scale, WaveReadLaneAt(q_scale, lane ^ 1u));
    if (q_scale == 0.0f) q_scale = 1.0f;
    float inv_q_scale = 1.0f / q_scale;

    static const bool kCacheQ = (D == 64u);
    static const uint kQCacheTiles = kCacheQ ? kDTiles : 1u;
    LeftTile q_tile[kQCacheTiles], q_lo[kQCacheTiles];
    [ForceUnroll] for (uint qi = 0u; qi < kQCacheTiles; ++qi) {
        q_tile[qi] = LeftTile(0.0h);
        q_lo[qi] = LeftTile(0.0h);
    }
    uint wave_base = wave * kWaveScratchU;
    uint prob_hi_base = wave_base;
    uint prob_lo_base = wave_base + kProbWaveU;
    if (kCacheQ) {
        [ForceUnroll] for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
            [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
                float4 v = load_a16(q4 + half_idx * 8u + side * 4u + i) * inv_q_scale;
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
    }

    float score_mul = q_scale * (a.scale * kLog2E);
    float high = kNegInf, mass = 0.0f;
    AccTile out_acc[kDTiles];
    [ForceUnroll] for (uint c = 0u; c < kDTiles; ++c) out_acc[c] = AccTile(0.0f);

    for (uint base = wg_start; base < wg_end; base += TILE_K) {
        uint count = min(TILE_K, wg_end - base);
#ifdef VELRI_F16_KV
        stage_kv_pair_f16<D, TILE_K, STRIDE_U>(k_cache, a.k_row_stride, v_cache, a.v_row_stride, base, count, tid);
#else
        stage_kv_tile<D, TILE_K, STRIDE_U>(k_cache, a.k_row_stride, base, count, tid);
#endif
        GroupMemoryBarrierWithGroupSync();

        bool warp_active = (base + count > w_start) && (base < w_end);
        if (warp_active) {
            AccTile dot_hi[kKTiles], dot_lo[kKTiles];
            [ForceUnroll] for (uint t = 0u; t < kKTiles; ++t) {
                dot_hi[t] = AccTile(0.0f);
                dot_lo[t] = AccTile(0.0f);
            }
            if (kCacheQ) {
                [ForceUnroll] for (uint i = 0u; i < kDTiles; ++i) {
                    [ForceUnroll] for (uint t = 0u; t < kKTiles; ++t) {
                        uint kv_off = (t * 16u) * STRIDE_U + i * 8u;
                        RightTile kh = load_kv_hi<1u>(kv_off, STRIDE_U);
                        dot_hi[t] = linalg::coopMatMulAdd<float, false>(q_tile[i], kh, dot_hi[t]);
                        if (kCompensated) {
#ifndef VELRI_F16_KV
                            RightTile kl = load_kv_lo<1u>(kv_off, STRIDE_U);
                            dot_lo[t] = linalg::coopMatMulAdd<float, false>(q_tile[i], kl, dot_lo[t]);
#endif
                            dot_lo[t] = linalg::coopMatMulAdd<float, false>(q_lo[i], kh, dot_lo[t]);
                        }
                    }
                }
            } else {
                // Stream 32-column Q pairs (2 LeftTiles) through s_scratch for D=128/256 (<=152 regs).
                for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
                    [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                        float4 v = load_a16(q4 + half_idx * 8u + side * 4u + u) * inv_q_scale;
                        uint slot = row * kProbStrideU + side * 8u + u * 2u;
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
                    [ForceUnroll] for (uint sub = 0u; sub < 2u; ++sub) {
                        uint i = half_idx * 2u + sub;
                        LeftTile qh = load_prob(prob_hi_base + sub * 8u);
                        LeftTile ql = kCompensated ? load_prob(prob_lo_base + sub * 8u) : qh;
                        [ForceUnroll] for (uint t = 0u; t < kKTiles; ++t) {
                            uint kv_off = (t * 16u) * STRIDE_U + i * 8u;
                            RightTile kh = load_kv_hi<1u>(kv_off, STRIDE_U);
                            dot_hi[t] = linalg::coopMatMulAdd<float, false>(qh, kh, dot_hi[t]);
                            if (kCompensated) {
#ifndef VELRI_F16_KV
                                RightTile kl = load_kv_lo<1u>(kv_off, STRIDE_U);
                                dot_lo[t] = linalg::coopMatMulAdd<float, false>(qh, kl, dot_lo[t]);
#endif
                                dot_lo[t] = linalg::coopMatMulAdd<float, false>(ql, kh, dot_lo[t]);
                            }
                        }
                    }
                    subgroup_smem_barrier();
                }
            }
            [ForceUnroll] for (uint t = 0u; t < kKTiles; ++t) {
                if (kCompensated) dot_hi[t] = dot_hi[t] + dot_lo[t] * (1.0f / 2048.0f);
                store_score_tile(dot_hi[t], wave_base + t * 16u);
            }
            subgroup_smem_barrier();

            bool interior = (count == TILE_K) && (base >= w_last_range.start) &&
                            (base + TILE_K <= w_first_range.start + w_first_range.len);
            bool side_active = (TILE_K == 32u) || (side == 0u);
            float sc[16];
            float next_high = high;
            uint r_lo = range.start, r_hi = range.start + range.len;
            uint s_row_off = wave_base + row * kScoreStride + side * 16u;
            [ForceUnroll] for (uint j = 0u; j < 16u; ++j) {
                uint key = base + side * 16u + j;
                bool vis = side_active && (interior || (key >= r_lo && key < r_hi));
                sc[j] = vis ? (asfloat(s_scratch[s_row_off + j]) * score_mul) : kNegInf;
                next_high = max(next_high, sc[j]);
            }
            subgroup_smem_barrier();

            next_high = max(next_high, WaveReadLaneAt(next_high, lane ^ 1u));
            bool neg_inf_max = is_neg_inf(next_high);
            float carry = (mass == 0.0f) ? 1.0f : (neg_inf_max ? 1.0f : exp2(high - next_high));

            if (!WaveActiveAllTrue(carry == 1.0f)) {
                if (side == 0u) s_scratch[wave_base + row] = asuint(carry);
                subgroup_smem_barrier();
                AccTile alpha = load_broadcast_carry(wave_base);
                [ForceUnroll] for (uint c = 0u; c < kDTiles; ++c) out_acc[c] = out_acc[c] * alpha;
                subgroup_smem_barrier();
            }

            float tile_mass = 0.0f;
            uint p_slot = row * kProbStrideU + side * 8u;
            [ForceUnroll] for (uint pair = 0u; pair < 8u; ++pair) {
                uint j = pair * 2u;
                uint k0 = base + side * 16u + j;
                float p0 = (side_active && (interior || (k0 >= r_lo && k0 < r_hi)))
                               ? (!neg_inf_max ? exp2(sc[j] - next_high) : ((sc[j] != sc[j]) ? sc[j] : 0.0f))
                               : 0.0f;
                float p1 = (side_active && (interior || (k0 + 1u >= r_lo && k0 + 1u < r_hi)))
                               ? (!neg_inf_max ? exp2(sc[j + 1u] - next_high) : ((sc[j + 1u] != sc[j + 1u]) ? sc[j + 1u] : 0.0f))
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
        stage_kv_tile<D, TILE_K, STRIDE_U>(v_cache, a.v_row_stride, base, count, tid);
        GroupMemoryBarrierWithGroupSync();
#endif

        if (warp_active) {
            [ForceUnroll] for (uint c = 0u; c < kDTiles; ++c) {
                AccTile corr_c = AccTile(0.0f);
                [ForceUnroll] for (uint t = 0u; t < kKTiles; ++t) {
                    LeftTile ph = load_prob(prob_hi_base + t * 8u);
                    LeftTile pl = kCompensated ? load_prob(prob_lo_base + t * 8u) : ph;
                    uint kv_off = (t * 16u) * STRIDE_U + c * 8u;
#ifdef VELRI_F16_KV
                    RightTile vh = load_v_f16(kv_off, STRIDE_U);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    if (kCompensated) corr_c = linalg::coopMatMulAdd<float, false>(pl, vh, corr_c);
#else
                    RightTile vh = load_kv_hi<0u>(kv_off, STRIDE_U);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    RightTile vl = load_kv_lo<0u>(kv_off, STRIDE_U);
                    corr_c = linalg::coopMatMulAdd<float, false>(ph, vl, corr_c);
                    corr_c = linalg::coopMatMulAdd<float, false>(pl, vh, corr_c);
#endif
                }
                if (kCompensated) {
                    out_acc[c] = out_acc[c] + corr_c * (1.0f / 2048.0f);
                }
            }
            subgroup_smem_barrier();
        }
        if (base + TILE_K < wg_end) GroupMemoryBarrierWithGroupSync();
    }

    // Two-pass zero-register-array epilogue: verify finiteness before touching y_row
    // (preserves Q when y == q if a masked non-finite V triggered repair).
    float inv_mass = (mass == 0.0f) ? 0.0f : (1.0f / mass);
    bool valid_row = (warp_first + row < a.rows);
    Ptr<float> y_row = a.y + uint64_t(q_row) * a.o_stride + uint64_t(head) * D;

    bool need_repair = !isfinite(inv_mass) || !isfinite(mass);
    [ForceUnroll] for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
        store_score_tile(out_acc[half_idx * 2u + 0u], wave_base + 0u);
        store_score_tile(out_acc[half_idx * 2u + 1u], wave_base + 16u);
        subgroup_smem_barrier();
        uint s_off = wave_base + row * kScoreStride + side * 16u;
        [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
            float4 v4 = float4(asfloat(s_scratch[s_off + u * 4u + 0u]),
                               asfloat(s_scratch[s_off + u * 4u + 1u]),
                               asfloat(s_scratch[s_off + u * 4u + 2u]),
                               asfloat(s_scratch[s_off + u * 4u + 3u])) * inv_mass;
            if (!all(isfinite(v4))) need_repair = true;
        }
        subgroup_smem_barrier();
    }
    bool row_repair = need_repair || WaveReadLaneAt(need_repair, lane ^ 1u);
    [ForceUnroll] for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
        store_score_tile(out_acc[half_idx * 2u + 0u], wave_base + 0u);
        store_score_tile(out_acc[half_idx * 2u + 1u], wave_base + 16u);
        subgroup_smem_barrier();
        if (valid_row && !row_repair) {
            uint s_off = wave_base + row * kScoreStride + side * 16u;
            uint base_col = half_idx * 32u + side * 16u;
            [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                float4 v4 = float4(asfloat(s_scratch[s_off + u * 4u + 0u]),
                                   asfloat(s_scratch[s_off + u * 4u + 1u]),
                                   asfloat(s_scratch[s_off + u * 4u + 2u]),
                                   asfloat(s_scratch[s_off + u * 4u + 3u])) * inv_mass;
                store_f32x4_maybe_a16(y_row + base_col + u * 4u, v4);
            }
        }
        if (half_idx + 1u < kHalves) subgroup_smem_barrier();
    }
    if (valid_row && row_repair) {
        repair_row_to_out<D>(a, q4, y_row, k_cache, v_cache, range, side);
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_fa2_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    if (a.d_k == 64u) prefill_fa2_impl<64u, 32u, 36u>(a, group);
    else if (a.d_k == 128u) prefill_fa2_impl<128u, 32u, 68u>(a, group);
    else prefill_fa2_impl<256u, 16u, 132u>(a, group);
}

// --- 3. NV CoopMat2 Long-Prefix Prefill (F16KV) ---
#ifdef VELRI_F16_KV
static const uint kWaves = 8u, kTileKeys = 32u;

float max_value(float x, float y) { return max(x, y); }
float add_value(float x, float y) { return x + y; }
float max_element(uint row, uint col, float x, float y) { return max(x, y); }
float max_abs_element(uint row, uint col, float x, float y) { return max(x, abs(y)); }
float nonzero_scale(uint row, uint col, float x) { return x == 0.0f ? 1.0f : x; }
float exp2_element(uint row, uint col, float x) { return exp2(x); }

struct CausalMask : IFunc<float, uint, uint, float> {
    uint first_query, first_key;
    float operator()(uint row, uint col, float value) {
        return first_key + col <= first_query + row ? value : kNegInf;
    }
}

static const uint kWaveFloats = 1024u + 256u + 256u;
groupshared float partials[kWaves * kWaveFloats];

void publish_tile(AccTile tile, uint offset, uint stride) {
    uint row_major = 0u;
    spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %p : $$Ptr<float, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &partials $offset;
        OpCooperativeMatrixStoreKHR %p $tile $row_major $stride;
    };
}

float repair_score(AttentionArgs a, Ptr<float> q, Ptr<half> keys, uint key, float scale) {
    float dot = 0.0f;
    for (uint j = 0u; j < 64u; ++j) {
        float qh = widen_half(f32tof16(q[j] / scale));
        dot = fma(qh, float(keys[uint64_t(key) * a.k_row_stride + j]), dot);
    }
    return dot * scale * (a.scale * kLog2E);
}

float repair_channel(AttentionArgs a, Ptr<float> q, Ptr<half> keys, Ptr<half> values,
                     uint channel, uint end) {
    float scale = 0.0f;
    for (uint j = 0u; j < 64u; ++j) scale = max(scale, abs(q[j]));
    if (scale == 0.0f) scale = 1.0f;
    float high = kLowest, total = 0.0f, sum = 0.0f;
    for (uint w = 0u; w < kWaves; ++w) {
        float wave_high = kLowest, wave_mass = 0.0f, wave_sum = 0.0f;
        for (uint start = kTileKeys * w; start < end; start += kTileKeys * kWaves) {
            float next_high = wave_high;
            uint count = min(kTileKeys, end - start);
            for (uint n = 0u; n < count; ++n) {
                next_high = max(next_high, repair_score(a, q, keys, start + n, scale));
            }
            float carry = exp2(wave_high - next_high);
            wave_mass *= carry;
            wave_sum *= carry;
            for (uint n = 0u; n < count; ++n) {
                float p = exp2(repair_score(a, q, keys, start + n, scale) - next_high);
                float value = float(values[uint64_t(start + n) * a.v_row_stride + channel]);
                wave_sum = fma(widen_half(f32tof16(p)), value, wave_sum);
                wave_mass += p;
            }
            wave_high = next_high;
        }
        if (wave_mass != 0.0f) {
            float next_high = max(high, wave_high);
            float carry = exp2(high - next_high), weight = exp2(wave_high - next_high);
            sum = sum * carry + wave_sum * weight;
            total = total * carry + wave_mass * weight;
            high = next_high;
        }
    }
    return sum / total;
}

void load_panel<let layout : linalg::CoopMatMatrixLayout>(
    Ptr<half> cache, uint first, uint stride, out RightTile panel[2][4]) {
    [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
        [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
            panel[t][j] = RightTile.Load<layout>(
                cache + uint64_t(first + 16u * t) * stride + 16u * j, 0u, stride);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_coop_nv_f32(uniform AttentionArgs a, uint3 group : SV_GroupID, uint tid : SV_GroupIndex) {
    uint first = group.x * 32u, head = group.y, kv_head = head / (a.n_heads / a.n_kv_heads);
    uint pos = attention_kv_pos(a), wave = WaveGetWaveIndex();
    Ptr<float> query = Ptr<float>(a.q + uint64_t(first) * a.q_stride + uint64_t(head) * 64u);
    Ptr<half> keys = a.k_cache + uint64_t(kv_head) * a.k_head_stride;
    Ptr<half> values = a.v_cache + uint64_t(kv_head) * a.v_head_stride;

    LeftTile queries[2][4];
    AccTile scales[2], highs[2], masses[2], outputs[2][4];
    [ForceUnroll] for (uint z = 0u; z < 2u; ++z) {
        AccTile q[4], magnitude = AccTile(0.0f);
        [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
            q[j] = AccTile.Load<linalg::CoopMatMatrixLayout.RowMajor>(
                query + uint64_t(16u * z) * a.q_stride + 16u * j, 0u, a.q_stride);
            magnitude = Tuple<AccTile, AccTile>(magnitude, q[j]).MapElement(max_abs_element);
        }
        scales[z] = magnitude.ReduceRow<16>(max_value).MapElement(nonzero_scale);
        [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
            queries[z][j] = LeftTile(q[j] / scales[z]);
            outputs[z][j] = AccTile(0.0f);
        }
        highs[z] = AccTile(kLowest);
        masses[z] = AccTile(0.0f);
    }

    uint limit = pos + first + 32u;
    uint first_panel = wave * kTileKeys < limit ? wave * kTileKeys : 0u;
    RightTile key_panel[2][4];
    load_panel<linalg::CoopMatMatrixLayout.ColumnMajor>(keys, first_panel, a.k_row_stride, key_panel);
    for (uint base = wave * kTileKeys; base < limit; base += kWaves * kTileKeys) {
        AccTile scores[2][2];
        [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
            uint start = base + 16u * t;
            AccTile dot[2] = {AccTile(0.0f), AccTile(0.0f)};
            [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
                [ForceUnroll] for (uint z = 0u; z < 2u; ++z)
                    dot[z] = linalg::coopMatMulAdd<float, false>(queries[z][j], key_panel[t][j], dot[z]);
            }
            [ForceUnroll] for (uint z = 0u; z < 2u; ++z) {
                uint first_query = pos + first + 16u * z;
                scores[z][t] = (dot[z] * scales[z]) * (a.scale * kLog2E);
                if (start + 15u > first_query) {
                    CausalMask mask = {first_query, start};
                    scores[z][t] = scores[z][t].MapElement(mask);
                }
            }
        }
        RightTile value_panel[2][4];
        load_panel<linalg::CoopMatMatrixLayout.RowMajor>(values, base, a.v_row_stride, value_panel);
        if (limit - base > kWaves * kTileKeys) {
            load_panel<linalg::CoopMatMatrixLayout.ColumnMajor>(
                keys, base + kWaves * kTileKeys, a.k_row_stride, key_panel);
        }
        LeftTile probs[2][2];
        [ForceUnroll] for (uint z = 0u; z < 2u; ++z) {
            AccTile next_high = highs[z];
            [ForceUnroll] for (uint t = 0u; t < 2u; ++t)
                next_high = Tuple<AccTile, AccTile>(next_high, scores[z][t]).MapElement(max_element);
            next_high = next_high.ReduceRow<16>(max_value);
            AccTile carry = (highs[z] - next_high).MapElement(exp2_element);
            [ForceUnroll] for (uint j = 0u; j < 4u; ++j)
                outputs[z][j] = outputs[z][j] * carry;
            AccTile panel_mass = AccTile(0.0f);
            [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
                AccTile p = (scores[z][t] - next_high).MapElement(exp2_element);
                panel_mass = panel_mass + p;
                probs[z][t] = LeftTile(p);
            }
            masses[z] = masses[z] * carry + panel_mass;
            highs[z] = next_high;
        }
        [ForceUnroll] for (uint t = 0u; t < 2u; ++t) {
            [ForceUnroll] for (uint j = 0u; j < 4u; ++j) {
                [ForceUnroll] for (uint z = 0u; z < 2u; ++z)
                    outputs[z][j] = linalg::coopMatMulAdd<float, false>(probs[z][t], value_panel[t][j], outputs[z][j]);
            }
        }
    }

    [ForceUnroll] for (uint z = 0u; z < 2u; ++z) {
        [ForceUnroll] for (uint j = 0u; j < 4u; ++j)
            publish_tile(outputs[z][j], wave * kWaveFloats + 16u * j, 64u);
        publish_tile(highs[z], wave * kWaveFloats + 1024u, 16u);
        publish_tile(masses[z].ReduceRow<16>(add_value), wave * kWaveFloats + 1280u, 16u);
        GroupMemoryBarrierWithGroupSync();
        float results[4];
        [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 256u, row = idx / 64u, col = idx % 64u;
            float high = kLowest, mass = 0.0f, sum = 0.0f;
            [ForceUnroll] for (uint w = 0u; w < kWaves; ++w)
                high = max(high, partials[w * kWaveFloats + 1024u + row * 16u]);
            [ForceUnroll] for (uint w = 0u; w < kWaves; ++w) {
                float weight = exp2(partials[w * kWaveFloats + 1024u + row * 16u] - high);
                mass += weight * partials[w * kWaveFloats + 1280u + row * 16u];
                sum += weight * partials[w * kWaveFloats + idx];
            }
            results[i] = sum / mass;
            if (!isfinite(results[i])) {
                uint qrow = 16u * z + row;
                results[i] = repair_channel(a, query + uint64_t(qrow) * a.q_stride,
                                            keys, values, col, pos + first + qrow + 1u);
            }
        }
        AllMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 256u;
            a.y[uint64_t(first + 16u * z + idx / 64u) * a.o_stride + uint64_t(head) * 64u + idx % 64u] = results[i];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif
