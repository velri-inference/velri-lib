// Optional fused Vulkan SDPA Prefill shaders for VELRI_REGION_SDPA lowering:
//   1. Subgroup Flash SDPA (d_k = 32/64/128)
//   2. Split-KV / Tiled Prefill + Merge (short-Q long-KV & non-CoopMat F32)
//   3. Q-tiled FlashAttention-2 (KHR CooperativeMatrix, F32 & F16KV)
//   4. NV CooperativeMatrix2 Long-Prefix Prefill (F16KV)
import sdpa_args;
import key_iter;
import vk_common;

// --- 1. Subgroup Flash SDPA ---
// Dense Flash SDPA prefill. A workgroup computes several query rows of one head
// while streaming the K/V cache. Score tiles, normalization and values stay on-chip.

groupshared float partial_high[4][4], partial_mass[4][4];
groupshared float4 partial_values[4][4][32];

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
        float factor = high[r] > kNegInf ? exp(high[r] - next_high) : 0.0f;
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
            weights[r] = valid ? exp(scores[r][i] - high[r]) : 0.0f;
            mass[r] += weights[r];
        }
        [ForceUnroll] for (uint j = 0u; j < vectors; ++j) {
            float4 value = load_cache4(row + channel + j * Lanes);
            [ForceUnroll] for (uint r = 0u; r < Rows; ++r) {
                // A masked value can contain a NaN. Only the admissible keys affect this row.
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
        // Every query can consume all keys in an interior tile.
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

    // Each subgroup has an independently normalized subset of keys. Merge the four
    // partials once, using their running maxima to restore a common softmax scale.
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
                partial_values[r][wave][channel + j * Lanes] = values[r][j];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint tid = wave * 32u + lane;
    uint r = tid / (D / 4u), vector = tid % (D / 4u);
    if (r < Rows && r < a.rows - first_row) {
        float largest = max(max(partial_high[r][0], partial_high[r][1]),
                            max(partial_high[r][2], partial_high[r][3]));
        float total = 0.0f;
        float4 value = 0.0f;
        [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
            float factor = partial_mass[r][w] == 0.0f ? 0.0f : exp(partial_high[r][w] - largest);
            total += partial_mass[r][w] * factor;
            value += partial_values[r][w][vector] * factor;
        }
        Ptr<float> out_row = a.y + uint64_t(first_row + r) * a.o_stride + uint64_t(head) * D;
        store_f32x4_maybe_a16(out_row + vector * 4u, start[r] < end[r] ? value / total : float4(0.0f));
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_flash_attention_f32(uniform AttentionArgs a, uint3 gid : SV_GroupID) {
    if (a.d_k == 32u) flash_attention<32u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y);
    else if (a.d_k == 64u) flash_attention<64u, 4u, 4u, 8u>(a, gid.x * 4u, gid.y);
    else flash_attention<128u, 2u, 8u, 4u>(a, gid.x * 2u, gid.y);
}

// --- 2. Split-KV & Tiled Prefill ---
// Each subgroup holds four queries in registers. The workgroup shares one 32-key tile
// across neighboring queries. Wide grids write the normalized output directly.
// Short grids distribute the KV history across additional workgroups and merge their partials.
groupshared float4 prefill_keys[32][17];
groupshared float4 prefill_values[32][16];

struct PrefillTileLoad<let Loads : uint> {
    float4 keys[Loads];
    float4 values[Loads];
};

PrefillTileLoad<16u / Waves> load_prefill_tile<let Waves : uint>(AttentionArgs a, Ptr<CacheScalar> k, Ptr<CacheScalar> v,
                                  uint base, uint limit, uint tid) {
    PrefillTileLoad<16u / Waves> tile;
    [ForceUnroll] for (uint j = 0u; j < 16u / Waves; ++j) {
        uint i = tid + j * (Waves * 32u), token = i / 16u, channel = i % 16u;
        tile.keys[j] = 0.0f;
        tile.values[j] = 0.0f;
        if (token < limit - base) {
            tile.keys[j] = load_cache4(Ptr<CacheVector, Access.Read>(k + uint64_t(base + token) * a.k_row_stride) + channel);
            tile.values[j] = load_cache4(Ptr<CacheVector, Access.Read>(v + uint64_t(base + token) * a.v_row_stride) + channel);
        }
    }
    return tile;
}

void update_prefill_split_tile<let Masked : bool, let DotLanes : uint>(float scale, uint base, uint count, uint4 low, uint4 end,
    float4 query[4][16u / DotLanes], inout float4 high, inout float4 mass, inout float4 output[4]) {
    uint lane = WaveGetLaneIndex();
    // Each score contains four queries. Neighboring lanes cooperate on their 64 channels.
    static const uint keys_per_round = 32u / DotLanes;
    float4 scores[DotLanes], next = high, local_mass = 0.0f;
    [ForceUnroll] for (uint round = 0u; round < DotLanes; ++round) {
        uint token = keys_per_round * round + lane / DotLanes;
        float4 score = 0.0f;
        [ForceUnroll] for (uint j = 0u; j < 16u / DotLanes; ++j) {
            float4 key = prefill_keys[token][j * DotLanes + lane % DotLanes];
            [ForceUnroll] for (uint r = 0u; r < 4u; ++r) score[r] += dot(key, query[r][j]);
        }
        [ForceUnroll] for (uint mask = 1u; mask < DotLanes; mask <<= 1u)
            score += WaveReadLaneAt(score, lane ^ mask);
        scores[round] = score * scale;
        if (Masked) {
            bool4 visible = (token < count) & (uint4(base + token) >= low) & (uint4(base + token) < end);
            scores[round] = select(visible, scores[round], float4(kNegInf));
        }
        next = max(next, scores[round]);
    }
    next = WaveActiveMax(next);
    bool4 seen = DotLanes == 2u ? mass != 0.0f : high != float4(kNegInf);
    float4 carry = select(seen, exp(high - next), float4(0.0f));
    [ForceUnroll] for (uint round = 0u; round < DotLanes; ++round) {
        scores[round] = exp(scores[round] - next);
        if (Masked) {
            uint token = keys_per_round * round + lane / DotLanes;
            bool4 visible = (token < count) & (uint4(base + token) >= low) & (uint4(base + token) < end);
            scores[round] = select(visible, scores[round], float4(0.0f));
        }
        local_mass += scores[round];
    }
    if (DotLanes == 2u) {
        [ForceUnroll] for (uint mask = DotLanes; mask < 32u; mask <<= 1u)
            local_mass += WaveReadLaneAt(local_mass, lane ^ mask);
    }
    mass = mass * carry + local_mass;
    high = next;
    [ForceUnroll] for (uint r = 0u; r < 4u; ++r) output[r] *= carry[r];
    [ForceUnroll] for (uint t = 0u; t < 32u; t += 2u) {
        uint token = t + lane / 16u;
        float4 w = WaveReadLaneAt(scores[t / keys_per_round], (token % keys_per_round) * DotLanes);
        float4 value = prefill_values[token][lane % 16u];
        [ForceUnroll] for (uint r = 0u; r < 4u; ++r) {
            bool visible = !Masked || (token < count && base + token >= low[r] && base + token < end[r]);
            output[r] = fma(float4(w[r]), visible ? value : float4(0.0f), output[r]);
        }
    }
}

void prefill_tiled<let Waves : uint, let Direct : bool, let DotLanes : uint>(AttentionArgs a, uint3 group) {
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint tid = wave * 32u + lane;
    uint first = group.x * (Waves * 4u);
    uint pos = Direct ? attention_kv_pos(a) : a.kv_pos;
    uint row0 = first + wave * 4u;
    uint head = group.y, split = group.z;
    uint kv_head = head / (a.n_heads / a.n_kv_heads);
    Ptr<CacheScalar> k = a.k_cache + uint64_t(kv_head) * a.k_head_stride;
    Ptr<CacheScalar> v = a.v_cache + uint64_t(kv_head) * a.v_head_stride;

    float4 query[4][16u / DotLanes];
    uint4 low, end;
    [ForceUnroll] for (uint r = 0u; r < 4u; ++r) {
        uint row = min(row0 + r, a.rows - 1u);
        DenseRangeIter keys = make_dense_range_iter(pos, row, a.rows, a.max_ctx,
                                                    a.sliding_window, a.causal);
        low[r] = keys.start;
        end[r] = keys.start + keys.len;
        Ptr<float4, Access.Read> q = Ptr<float4, Access.Read>(
            a.q + uint64_t(row) * a.q_stride + uint64_t(head) * 64u);
        [ForceUnroll] for (uint j = 0u; j < 16u / DotLanes; ++j) query[r][j] = load_a16(q + j * DotLanes + lane % DotLanes);
    }
    DenseRangeIter first_keys = make_dense_range_iter(pos, first, a.rows, a.max_ctx,
                                                      a.sliding_window, a.causal);
    DenseRangeIter last_keys = make_dense_range_iter(pos, min(first + (Waves * 4u - 1u), a.rows - 1u),
                                                     a.rows, a.max_ctx, a.sliding_window, a.causal);
    uint span = last_keys.start + last_keys.len - first_keys.start;
    uint partitions = Direct ? 1u : a.value_slices;
    uint per_split = span / partitions + uint(span % partitions != 0u);
    uint begin = first_keys.start + uint(min(uint64_t(split) * per_split, uint64_t(span)));
    uint limit = first_keys.start + uint(min(uint64_t(split + 1u) * per_split, uint64_t(span)));
    // A leading tile of negative infinities contributes zero before the first finite score.
    float4 high = kLowest, mass = 0.0f, output[4];
    [ForceUnroll] for (uint r = 0u; r < 4u; ++r) output[r] = 0.0f;

    PrefillTileLoad<16u / Waves> tile = load_prefill_tile<Waves>(a, k, v, begin, limit, tid);
    for (uint base = begin; base < limit;) {
        uint count = min(32u, limit - base);
        [ForceUnroll] for (uint j = 0u; j < 16u / Waves; ++j) {
            uint i = tid + j * (Waves * 32u);
            prefill_keys[i / 16u][i % 16u] = tile.keys[j];
            prefill_values[i / 16u][i % 16u] = tile.values[j];
        }
        GroupMemoryBarrierWithGroupSync();
        // Fetch the next KV tile while the subgroups compute scores and values for this one.
        tile = load_prefill_tile<Waves>(a, k, v, base + count, limit, tid);

        if (count == 32u && base >= low[3] && base + count <= end[0])
            update_prefill_split_tile<false, DotLanes>(a.scale, base, count, low, end, query, high, mass, output);
        else
            update_prefill_split_tile<true, DotLanes>(a.scale, base, count, low, end, query, high, mass, output);
        if (limit - base == count) break;
        GroupMemoryBarrierWithGroupSync();
        base += count;
    }
    if (DotLanes == 4u) {
        // The rescale is identical on all lanes. Sum their contributions once after the KV loop.
        [ForceUnroll] for (uint mask = DotLanes; mask < 32u; mask <<= 1u)
            mass += WaveReadLaneAt(mass, lane ^ mask);
    }
    [ForceUnroll] for (uint r = 0u; r < 4u; ++r) {
        float4 sum = output[r] + WaveReadLaneAt(output[r], lane ^ 16u);
        if (lane < 16u && row0 + r < a.rows) {
            if (Direct) {
                Ptr<float> y = a.y + uint64_t(row0 + r) * a.o_stride + uint64_t(head) * 64u;
                store_f32x4_maybe_a16(y + lane * 4u, mass[r] != 0.0f ? sum / mass[r] : float4(0.0f));
                continue;
            }
            uint row_head = (row0 + r) * a.n_heads + head;
            Ptr<float> partial = a.y + (uint64_t(row_head) * a.value_slices + split) * 68u;
            if (lane == 0u) { partial[0] = high[r]; partial[1] = mass[r]; }
            store_a16(Ptr<float4>(partial + 4u) + lane, sum);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_split_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    prefill_tiled<8u, false, 2u>(a, group);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_tile_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
    prefill_tiled<4u, true, 4u>(a, group);
}

struct PrefillMergeArgs {
    Ptr<float, Access.Read> partials;
    Ptr<float> output;
    uint row_heads;
    uint heads;
    uint output_stride;
    uint splits;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_prefill_merge_f32(uniform PrefillMergeArgs a, uint3 group : SV_GroupID) {
    uint row_head = group.x * 8u + WaveGetWaveIndex() * 2u + WaveGetLaneIndex() / 16u;
    if (row_head >= a.row_heads) return;
    uint lane = WaveGetLaneIndex(), col = lane % 16u;
    Ptr<float, Access.Read> p = a.partials + uint64_t(row_head) * a.splits * 68u;
    float high = kNegInf, mass = 0.0f;
    if (col < a.splits) {
        Ptr<float, Access.Read> part = p + col * 68u;
        mass = part[1];
        if (mass != 0.0f) high = part[0];
    }
    float largest = high;
    [ForceUnroll] for (uint mask = 8u; mask > 0u; mask >>= 1u)
        largest = max(largest, WaveReadLaneAt(largest, lane ^ mask));
    float factor = mass != 0.0f ? exp(high - largest) : 0.0f;
    mass *= factor;
    [ForceUnroll] for (uint mask = 8u; mask > 0u; mask >>= 1u)
        mass += WaveReadLaneAt(mass, lane ^ mask);
    float4 sum = 0.0f;
    for (uint split = 0u; split < a.splits; ++split) {
        float weight = WaveReadLaneAt(factor, (lane & 16u) + split);
        sum = fma(float4(weight), load_a16(Ptr<float4, Access.Read>(p + 68u * split + 4u) + col), sum);
    }
    uint row = row_head / a.heads, head = row_head % a.heads;
    store_f32x4_maybe_a16(a.output + uint64_t(row) * a.output_stride + uint64_t(head) * 64u + col * 4u,
                          mass != 0.0f ? sum / mass : float4(0.0f));
}

// --- 3. Q-tiled FlashAttention-2 (KHR CoopMat) ---
// Q-tiled FlashAttention-2 using KHR CooperativeMatrix (16x16x16 FP16 -> FP32).
// Four warps own four disjoint 16-row query tiles (64 queries/WG) and share one 32-key
// KV tile staged in shared memory, eliminating cross-warp softmax merges and 4x redundant
// KV global traffic. Supports both mixed-precision F16 KV and compensated FP32 KV (~2e-7).

typealias LeftTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixA>;
typealias RightTile = linalg::CoopMat<half, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixB>;
typealias AccTile = linalg::CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;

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
#else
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

#ifdef VELRI_F16_KV
RightTile load_v_f16(uint offset) {
    uint layout = 0u, stride = kKvStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_v $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
    };
}
#else
RightTile load_kv_lo<let LAYOUT : uint>(uint offset) {
    uint layout = LAYOUT, stride = kKvStrideU;
    return spirv_asm {
        OpExtension "SPV_KHR_cooperative_matrix";
        OpCapability CooperativeMatrixKHR;
        %ptr : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &s_kv_lo $offset;
        result : $$RightTile = OpCooperativeMatrixLoadKHR %ptr $layout $stride;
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
#else
void stage_kv_tile(Ptr<CacheScalar, Access.Read> src, uint row_stride, uint base, uint count, uint tid) {
    // 128 threads cooperatively load 32 rows x 64 elems = 2048 elems (16 elems = 4 float4s per thread).
    // Each thread owns 1 row-quarter: r = tid / 4 (0..31), q4 = tid % 4 (0..3 -> 16 elems = 8 uints).
    uint r = tid >> 2u;
    uint q4 = tid & 3u;
    uint dst = r * kKvStrideU + q4 * 8u;
    if (r < count) {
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
    } else {
        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            s_kv[dst + u] = 0u;
            s_kv_lo[dst + u] = 0u;
        }
    }
}
#endif

void repair_row_lane(AttentionArgs a, Ptr<float4, Access.Read> q4,
                     Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
                     DenseRangeIter range, uint side, out float4 out_v[8]) {
    float high = kNegInf, mass = 0.0f;
    float4 acc[8];
    [ForceUnroll] for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;
    for (uint t = 0u; t < range.len; ++t) {
        uint pos = range.start + t;
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
        float d = 0.0f;
        for (uint i = 0u; i < 16u; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
        float s = d * (a.scale * kLog2E);
        float nh = max(high, s);
        bool neg_inf_max = (nh == kNegInf);
        float carry = (mass != 0.0f) ? (neg_inf_max ? 1.0f : exp2(high - nh)) : 0.0f;
        float w = (neg_inf_max && s == kNegInf) ? 0.0f : exp2(s - nh);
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
void vk_prefill_fa2_f32(uniform AttentionArgs a, uint3 group : SV_GroupID) {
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
    float high = kNegInf, mass = 0.0f;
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
                sc[j] = vis ? (asfloat(s_scratch[s_row_off + j]) * score_mul) : kNegInf;
                next_high = max(next_high, sc[j]);
            }
            subgroup_smem_barrier();

            next_high = max(next_high, WaveReadLaneAt(next_high, lane ^ 1u));
            bool neg_inf_max = (next_high == kNegInf);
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
                               ? ((neg_inf_max && sc[j] == kNegInf) ? 0.0f : exp2(sc[j] - next_high))
                               : 0.0f;
                float p1 = (interior || (k0 + 1u >= r_lo && k0 + 1u < r_hi))
                               ? ((neg_inf_max && sc[j + 1u] == kNegInf) ? 0.0f : exp2(sc[j + 1u] - next_high))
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

// --- 4. NV CoopMat2 Long-Prefix Prefill (F16KV) ---
#ifdef VELRI_F16_KV
// Dense causal mixed-precision attention, 32 queries by 256 keys per workgroup.
// Each subgroup loads two KV tiles once and applies them to both query tiles.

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

// Each subgroup publishes a 16x64 output and two broadcast 16x16 row reductions.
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

// A masked non-finite V can contaminate an entire output channel in an MMA.
// Repeat the same panel reductions for that channel over the visible keys only.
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
            // Recompute scores in the rare repair path to avoid a private array per lane.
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
        // Issue global loads before the softmax arithmetic that can hide their latency.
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
            // carry is constant along each row, so reduce the accumulated columns once after the loop.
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
        // Channels in the same workgroup may still read Q during repair when Q aliases Y.
        AllMemoryBarrierWithGroupSync();
        [ForceUnroll] for (uint i = 0u; i < 4u; ++i) {
            uint idx = tid + i * 256u;
            a.y[uint64_t(first + 16u * z + idx / 64u) * a.o_stride + uint64_t(head) * 64u + idx % 64u] = results[i];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif
