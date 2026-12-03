// Optional fused Vulkan SDPA Prefill shaders for VELRI_REGION_SDPA lowering:
//   1. Subgroup Flash SDPA (d_k = 32/64/128/256)
//   2. Per-head-dim Q-tiled FlashAttention-2 (KHR CooperativeMatrix, D=64/128/256, F32 & F16KV)
import sdpa_args;
import key_iter;
import vk_common;

// --- 1. Subgroup Flash SDPA (d_k = 32/64/128/256, subgroup size SG in {16, 32, 64}) ---
// Dense Flash SDPA prefill. A workgroup computes several query rows of one head
// while streaming the K/V cache. Score tiles, normalization and values stay on-chip.
// All lane/wave layout parameters derive from VELRI_FLASH_SG (pinned via Vulkan 1.3
// subgroupSizeControl / REQUIRE_FULL_SUBGROUPS).

#ifndef VELRI_FLASH_SG
#define VELRI_FLASH_SG 32
#endif

static const uint kFlashWg = 128u;
static const uint kFlashSg = uint(VELRI_FLASH_SG);
static const uint kFlashWaves = kFlashWg / kFlashSg;

groupshared float partial_high[4][kFlashWaves], partial_mass[4][kFlashWaves];
groupshared float4 partial_values[64u * kFlashWaves]; // 8/4/2 KiB for SG=16/32/64: fits 4*Waves*16 (d=64), 2*Waves*32 (d=128), 1*Waves*64 (d=256)

void update_flash_tile<let SG : uint, let D : uint, let Rows : uint, let Lanes : uint, let Rounds : uint, let Masked : bool>(
    AttentionArgs a, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    DenseRangeIter tile_iter, uint base, uint remaining,
    uint start[Rows], uint end[Rows], float4 q[Rows][D/(4u*Lanes)], float scale_log2,
    inout float high[Rows], inout float mass[Rows], inout float4 values[Rows][D/(4u*Lanes)])
{
    static const uint waves = kFlashWg / SG;
    static const uint keys_per_wave = SG / Lanes;
    static const uint vectors = D / (4u * Lanes);
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % Lanes, key = lane / Lanes;
    float scores[Rows][Rounds], maxima[Rows];
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) maxima[r] = high[r];
    [ForceUnroll] for (uint i = 0u; i < Rounds; ++i) {
        uint index = (waves * i + wave) * keys_per_wave + key;
        uint off = Masked ? min(index, remaining - 1u) : index;
        uint t = base + off;
        uint phys = Masked ? tile_iter.key_index(off) : (tile_iter.start + index);
        Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(k + uint64_t(phys) * a.k_row_stride);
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
            scores[r][i] = valid ? dots[r] * scale_log2 : kNegInf;
            maxima[r] = max(maxima[r], scores[r][i]);
        }
    }
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        float next_high = WaveActiveMax(maxima[r]);
        if (next_high > high[r]) {
            float factor = !is_neg_inf(high[r]) ? exp2(high[r] - next_high) : 0.0f;
            mass[r] *= factor;
            [ForceUnroll] for (uint j = 0u; j < vectors; ++j) values[r][j] *= factor;
            high[r] = next_high;
        }
    }
    [ForceUnroll] for (uint i = 0u; i < Rounds; ++i) {
        uint index = (waves * i + wave) * keys_per_wave + key;
        uint off = Masked ? min(index, remaining - 1u) : index;
        uint t = base + off;
        uint phys = Masked ? tile_iter.key_index(off) : (tile_iter.start + index);
        Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(v + uint64_t(phys) * a.v_row_stride);
        float weights[Rows];
        [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
            bool valid = !Masked || (index < remaining && t >= start[r] && t < end[r]);
            bool h_neginf = is_neg_inf(high[r]);
            weights[r] = (valid && !h_neginf)
                             ? exp2(scores[r][i] - high[r])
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

void flash_attention<let SG : uint, let D : uint, let Rows : uint, let Lanes : uint, let Rounds : uint>(
    AttentionArgs a, uint first_row, uint head, uint tid)
{
    static const uint waves = kFlashWg / SG;
    static const uint keys_per_wave = SG / Lanes;
    static const uint vectors = D / (4u * Lanes);
    static const uint tile_keys = waves * keys_per_wave * Rounds;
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
    float scale_log2 = a.scale * kLog2E;
    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        uint row = first_row + min(r, a.rows - 1u - first_row);
        LogicalKeyRange range = make_logical_key_range(pos, row, a.rows, a.max_ctx, a.sliding_window, a.causal);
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
    uint ring_mod = ((a.causal & 2u) != 0u && a.max_ctx > 0u) ? a.max_ctx : 0u;
    DenseRangeIter tile_iter;
    tile_iter.start = (ring_mod != 0u) ? (base % ring_mod) : base;
    tile_iter.len = remaining;
    tile_iter.wrap_mod = ring_mod;
    while (remaining != 0u) {
        uint tile_len = min(remaining, tile_keys);
        bool wraps = (ring_mod != 0u) && (tile_iter.start + tile_len > ring_mod);
        bool interior = !wraps && base >= start[Rows - 1u] && remaining >= tile_keys && end[0] - base >= tile_keys && base < end[0];
        if (interior) {
            update_flash_tile<SG, D, Rows, Lanes, Rounds, false>(a, k, v, tile_iter, base, remaining, start, end, q, scale_log2, high, mass, values);
        } else {
            update_flash_tile<SG, D, Rows, Lanes, Rounds, true>(a, k, v, tile_iter, base, remaining, start, end, q, scale_log2, high, mass, values);
        }
        if (remaining <= tile_keys) break;
        remaining -= tile_keys;
        base += tile_keys;
        tile_iter = tile_iter.sub_range(tile_keys, remaining);
    }

    [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
        [ForceUnroll] for (uint mask = Lanes; mask < SG; mask <<= 1u) {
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
                partial_values[(r * waves + wave) * d4 + channel + j * Lanes] = values[r][j];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint r = tid / d4, vector = tid % d4;
    if (r < Rows && r < a.rows - first_row) {
        float largest = partial_high[r][0];
        [ForceUnroll] for (uint w = 1u; w < waves; ++w) {
            largest = max(largest, partial_high[r][w]);
        }
        float total = 0.0f;
        float4 value = 0.0f;
        [ForceUnroll] for (uint w = 0u; w < waves; ++w) {
            float factor = partial_mass[r][w] == 0.0f ? 0.0f : exp2(partial_high[r][w] - largest);
            total += partial_mass[r][w] * factor;
            value += partial_values[(r * waves + w) * d4 + vector] * factor;
        }
        Ptr<float> out_row = a.y + uint64_t(first_row + r) * a.o_stride + uint64_t(head) * D;
        store_f32x4_maybe_a16(out_row + vector * 4u, start[r] < end[r] ? value / total : float4(0.0f));
    }
}

[shader("compute")] [numthreads(kFlashWg, 1, 1)]
void vk_flash_attention_f32(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    if (a.d_k == 32u) flash_attention<kFlashSg, 32u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y, gtid.x);
    else if (a.d_k == 64u) flash_attention<kFlashSg, 64u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y, gtid.x);
    else if (a.d_k == 128u) flash_attention<kFlashSg, 128u, 2u, 8u, 4u>(a, gid.x * 2u, gid.y, gtid.x);
    else flash_attention<kFlashSg, 256u, 1u, 16u, 4u>(a, gid.x, gid.y, gtid.x);
}

// --- 2. Parameterized Q-tiled FlashAttention-2 (KHR CoopMat, D in {64, 128, 256}) ---
// Four warps own four disjoint 16-row query tiles (64 queries/WG) and share one KV tile
// (32 keys for d=64/128, 16 keys for d=256) staged in <= 27 KiB shared memory.

typealias LeftTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixA>;
typealias RightTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixB>;
typealias AccTile = linalg::CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;

static const uint kKvSmemU64  = 32u * 36u;  // 1152 uints (4.5 KiB -> total < 20 KiB -> 2 WGs/SM!)
static const uint kKvSmemU128 = 32u * 68u;  // 2176 uints (8.5 KiB -> total < 28 KiB)
static const uint kKvSmemU256 = 16u * 132u; // 2112 uints (8.25 KiB -> total < 28 KiB)
static const uint kScoreStride = 36u;       // 36 floats per row (16 rows * 36 = 576 uints/warp)
static const uint kProbStrideU = 20u;       // 40 halfs per row (16 rows * 20 = 320 uints/warp)
static const uint kProbWaveU = 16u * kProbStrideU;

#if defined(VELRI_F16_KV) && !defined(VELRI_F16_KV_COMP)
static const bool kCompensated = false;
#else
static const bool kCompensated = true;
#endif

static const uint kWaveScratchU = kCompensated ? (2u * kProbWaveU) : (16u * kScoreStride);

groupshared uint s_kv64[kKvSmemU64];
groupshared uint s_kv128[kKvSmemU128];
groupshared uint s_kv256[kKvSmemU256];
#ifdef VELRI_F16_KV
groupshared uint s_v64[kKvSmemU64];
groupshared uint s_v128[kKvSmemU128];
groupshared uint s_v256[kKvSmemU256];
#else
groupshared uint s_kv64_lo[kKvSmemU64];
groupshared uint s_kv128_lo[kKvSmemU128];
groupshared uint s_kv256_lo[kKvSmemU256];
#endif
groupshared uint s_scratch[4u * kWaveScratchU];

interface IFa2KvSmem {
    static void storeHi(uint idx, uint v);
    static void storeAux(uint idx, uint v);
    static RightTile loadHi<let LAYOUT : uint>(uint offset, uint stride_u);
    static RightTile loadAux<let LAYOUT : uint>(uint offset, uint stride_u);
}

#define DEFINE_FA2_KV_SMEM(NAME, ARR_HI, ARR_AUX)                                                  \
struct NAME : IFa2KvSmem {                                                                         \
    static void storeHi(uint idx, uint v) { ARR_HI[idx] = v; }                                     \
    static void storeAux(uint idx, uint v) { ARR_AUX[idx] = v; }                                   \
    static RightTile loadHi<let LAYOUT : uint>(uint offset, uint stride_u) {                       \
        uint layout = LAYOUT;                                                                      \
        return spirv_asm {                                                                         \
            OpExtension "SPV_KHR_cooperative_matrix";                                              \
            OpCapability CooperativeMatrixKHR;                                                     \
            %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> =                       \
                OpAccessChain &ARR_HI $offset;                                                     \
            result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride_u;              \
        };                                                                                         \
    }                                                                                              \
    static RightTile loadAux<let LAYOUT : uint>(uint offset, uint stride_u) {                      \
        uint layout = LAYOUT;                                                                      \
        return spirv_asm {                                                                         \
            OpExtension "SPV_KHR_cooperative_matrix";                                              \
            OpCapability CooperativeMatrixKHR;                                                     \
            %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> =                       \
                OpAccessChain &ARR_AUX $offset;                                                    \
            result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride_u;              \
        };                                                                                         \
    }                                                                                              \
}

#ifdef VELRI_F16_KV
DEFINE_FA2_KV_SMEM(Fa2KvSmem64,  s_kv64,  s_v64)
DEFINE_FA2_KV_SMEM(Fa2KvSmem128, s_kv128, s_v128)
DEFINE_FA2_KV_SMEM(Fa2KvSmem256, s_kv256, s_v256)
#else
DEFINE_FA2_KV_SMEM(Fa2KvSmem64,  s_kv64,  s_kv64_lo)
DEFINE_FA2_KV_SMEM(Fa2KvSmem128, s_kv128, s_kv128_lo)
DEFINE_FA2_KV_SMEM(Fa2KvSmem256, s_kv256, s_kv256_lo)
#endif

LeftTile load_prob(uint offset) {
    uint layout = 0u, stride = kProbStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_scratch $offset;
        result : $$LeftTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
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
    uint layout = 1u, stride = 0u;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_scratch $offset;
        result : $$AccTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}

void stage_q_half_tile(Ptr<float4, Access.Read> q4, uint half_idx, uint side, uint row,
                       float inv_q_scale, uint prob_hi_base, uint prob_lo_base)
{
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
}

void accum_qk_tile<let KTILES : uint, let STRIDE_U : uint, KS : IFa2KvSmem>(
    uint i, LeftTile qh, LeftTile ql,
    inout AccTile dot_hi[KTILES], inout AccTile dot_lo[KTILES])
{
    [ForceUnroll] for (uint t = 0u; t < KTILES; ++t) {
        uint kv_off = (t * 16u) * STRIDE_U + i * 8u;
        RightTile kh = KS::loadHi<1u>(kv_off, STRIDE_U);
        dot_hi[t] = linalg::coopMatMulAdd<float, false>(qh, kh, dot_hi[t]);
        if (kCompensated) {
#ifndef VELRI_F16_KV
            RightTile kl = KS::loadAux<1u>(kv_off, STRIDE_U);
            dot_lo[t] = linalg::coopMatMulAdd<float, false>(qh, kl, dot_lo[t]);
#endif
            dot_lo[t] = linalg::coopMatMulAdd<float, false>(ql, kh, dot_lo[t]);
        }
    }
}

float4 read_scratch_f4(uint s_off, uint u) {
    uint base = s_off + u * 4u;
    return float4(asfloat(s_scratch[base + 0u]), asfloat(s_scratch[base + 1u]),
                  asfloat(s_scratch[base + 2u]), asfloat(s_scratch[base + 3u]));
}

#ifdef VELRI_F16_KV
void stage_kv_pair_f16<let D : uint, let TILE_K : uint, let STRIDE_U : uint, KS : IFa2KvSmem>(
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
            KS::storeHi(off + 0u, kv.x);  KS::storeHi(off + 1u, kv.y);  KS::storeHi(off + 2u, kv.z);  KS::storeHi(off + 3u, kv.w);
            KS::storeAux(off + 0u, vv.x); KS::storeAux(off + 1u, vv.y); KS::storeAux(off + 2u, vv.z); KS::storeAux(off + 3u, vv.w);
        }
    } else {
        [ForceUnroll] for (uint u = 0u; u < kU4PerThread * 4u; ++u) {
            KS::storeHi(dst + u, 0u);
            KS::storeAux(dst + u, 0u);
        }
    }
}
#else
void stage_kv_tile<let D : uint, let TILE_K : uint, let STRIDE_U : uint, KS : IFa2KvSmem>(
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
            KS::storeHi(dst + u * 2u, h0);
            KS::storeHi(dst + u * 2u + 1u, h1);
            KS::storeAux(dst + u * 2u, pack_half2_lo(v.x, v.y, h0));
            KS::storeAux(dst + u * 2u + 1u, pack_half2_lo(v.z, v.w, h1));
        }
    } else {
        [ForceUnroll] for (uint u = 0u; u < kF4PerThread * 2u; ++u) {
            KS::storeHi(dst + u, 0u);
            KS::storeAux(dst + u, 0u);
        }
    }
}
#endif

void prefill_fa2_impl<let D : uint, let TILE_K : uint, let STRIDE_U : uint, KS : IFa2KvSmem>(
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
            stage_q_half_tile(q4, half_idx, side, row, inv_q_scale, prob_hi_base, prob_lo_base);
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
        stage_kv_pair_f16<D, TILE_K, STRIDE_U, KS>(k_cache, a.k_row_stride, v_cache, a.v_row_stride, base, count, tid);
#else
        stage_kv_tile<D, TILE_K, STRIDE_U, KS>(k_cache, a.k_row_stride, base, count, tid);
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
                    accum_qk_tile<kKTiles, STRIDE_U, KS>(i, q_tile[i], q_lo[i], dot_hi, dot_lo);
                }
            } else {
                // Stream 32-column Q pairs (2 LeftTiles) through s_scratch for D=128/256 (<=152 regs).
                for (uint half_idx = 0u; half_idx < kHalves; ++half_idx) {
                    stage_q_half_tile(q4, half_idx, side, row, inv_q_scale, prob_hi_base, prob_lo_base);
                    subgroup_smem_barrier();
                    [ForceUnroll] for (uint sub = 0u; sub < 2u; ++sub) {
                        LeftTile qh = load_prob(prob_hi_base + sub * 8u);
                        LeftTile ql = kCompensated ? load_prob(prob_lo_base + sub * 8u) : qh;
                        accum_qk_tile<kKTiles, STRIDE_U, KS>(half_idx * 2u + sub, qh, ql, dot_hi, dot_lo);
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
        stage_kv_tile<D, TILE_K, STRIDE_U, KS>(v_cache, a.v_row_stride, base, count, tid);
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
                    RightTile vh = KS::loadAux<0u>(kv_off, STRIDE_U);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    if (kCompensated) corr_c = linalg::coopMatMulAdd<float, false>(pl, vh, corr_c);
#else
                    RightTile vh = KS::loadHi<0u>(kv_off, STRIDE_U);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph, vh, out_acc[c]);
                    RightTile vl = KS::loadAux<0u>(kv_off, STRIDE_U);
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
            if (!all(isfinite(read_scratch_f4(s_off, u) * inv_mass))) need_repair = true;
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
                store_f32x4_maybe_a16(y_row + base_col + u * 4u, read_scratch_f4(s_off, u) * inv_mass);
            }
        }
        if (half_idx + 1u < kHalves) subgroup_smem_barrier();
    }
    if (valid_row && row_repair) {
        repair_row_to_out<D>(a, q4, y_row, k_cache, v_cache, range, side);
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_fa2_d64_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    prefill_fa2_impl<64u, 32u, 36u, Fa2KvSmem64>(a, group);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_fa2_d128_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    prefill_fa2_impl<128u, 32u, 68u, Fa2KvSmem128>(a, group);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_fa2_d256_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    prefill_fa2_impl<256u, 16u, 132u, Fa2KvSmem256>(a, group);
}
