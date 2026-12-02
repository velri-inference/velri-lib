// Optional fused Vulkan SDPA Decode, Wide, FlashDecoding Split-KV (d=32/64/128/256),
// Grouped F16-KV 64-Split Decode (d=64/128/256), and GPU Indirect Dispatch Setup
// for single-command-buffer captured decode graphs across hybrid sliding-window + global models.
import numeric;
import sdpa_args;
import key_iter;
import reductions_wide;
import vk_common;

// ============================================================================
// 1. Unified Online-Softmax SDPA (d_k, d_v <= 256 fast & <= 2048 wide)
// ============================================================================
groupshared float s_q[kAttnFastHeadDim];
groupshared float s_m[8];
groupshared float s_l[8];

// Store one bounded score tile per workgroup. Each lane reads four adjacent head channels.
static const uint kDecodeTileKeys = 256u;
groupshared float s_scores[kDecodeTileKeys];
groupshared float s_mass;
groupshared float4 s_value_sums[256];

void attention_score_tile<let D : uint, let WG : uint, TIter : IKeyIter>(
    Ptr<float, Access.Read> q, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    uint k_stride, uint v_stride, float scale, Ptr<float> output, TIter iter)
{
    static const uint lanes_per_key = D / 4u;
    static const uint keys_per_group = WG / lanes_per_key;
    uint lane = WaveGetLaneIndex();
    uint tid = WaveGetWaveIndex() * 32u + lane;
    uint channel = tid % lanes_per_key;
    uint key_in_group = tid / lanes_per_key;
    uint count = iter.count();
    float4 query = load_a16(Ptr<float4, Access.Read>(q) + channel);
    for (uint base = 0u; base < count; base += keys_per_group) {
        uint index = base + key_in_group;
        float score = 0.0f;
        if (index < count) {
            Ptr<CacheScalar, Access.Read> key = k + uint64_t(iter.key_index(index)) * k_stride;
            score = dot(query, load_cache4(Ptr<CacheVector, Access.Read>(key) + channel));
        }
        [ForceUnroll] for (uint mask = lanes_per_key / 2u; mask > 0u; mask >>= 1u) {
            score += WaveReadLaneAt(score, lane ^ mask);
        }
        if (channel == 0u && index < count) s_scores[index] = score * scale;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < 32u) {
        float largest = kNegInf;
        for (uint i = lane; i < count; i += 32u) largest = max(largest, s_scores[i]);
        largest = WaveActiveMax(largest);
        float mass = 0.0f;
        for (uint i = lane; i < count; i += 32u) {
            float weight = exp(s_scores[i] - largest);
            s_scores[i] = weight;
            mass += weight;
        }
        mass = WaveActiveSum(mass);
        if (lane == 0u) s_mass = mass;
    }
    GroupMemoryBarrierWithGroupSync();

    float4 acc = float4(0.0f);
    for (uint i = key_in_group; i < count; i += keys_per_group) {
        Ptr<CacheScalar, Access.Read> value = v + uint64_t(iter.key_index(i)) * v_stride;
        acc = fma(float4(s_scores[i]), load_cache4(Ptr<CacheVector, Access.Read>(value) + channel), acc);
    }
    s_value_sums[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (key_in_group == 0u) {
        [ForceUnroll] for (uint i = lanes_per_key; i < WG; i += lanes_per_key) {
            acc += s_value_sums[i + channel];
        }
        store_f32x4_maybe_a16(output + channel * 4u, acc / s_mass);
    }
}

// Each subgroup computes a softmax over its own keys. Only the final maxima,
// masses and value sums cross subgroup boundaries. Supports D in {32, 64, 128, 256}.
void attention_warp_partition<let D : uint, let Partial : bool, TIter : IKeyIter>(
    Ptr<float, Access.Read> query, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    uint k_stride, uint v_stride, float scale, TIter keys, Ptr<float> output)
{
    static const uint lanes_per_key = 8u;
    static const uint keys_per_wave = 32u / lanes_per_key;
    static const uint vectors_per_lane = D / (4u * lanes_per_key);
    static const uint rounds = (D == 256u) ? 4u : (Partial ? 8u : 4u);
    static const uint tile_keys = 4u * keys_per_wave * rounds;

    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % lanes_per_key, key = lane / lanes_per_key;
    float4 q[vectors_per_lane], acc[vectors_per_lane];
    [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
        q[j] = load_a16(Ptr<float4, Access.Read>(query) + channel + j * lanes_per_key);
        acc[j] = 0.0f;
    }
    float high = kNegInf;
    float mass = 0.0f;
    for (uint base = 0u; ; base += tile_keys) {
        uint left = keys.count() - base;
        float scores[rounds];
        float tile_high = kNegInf;
        [ForceUnroll] for (uint i = 0u; i < rounds; ++i) {
            uint t = (4u * i + wave) * keys_per_wave + key;
            float score = 0.0f;
            if (t < left) {
                Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(
                    k + uint64_t(keys.key_index(base + t)) * k_stride);
                [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
                    score += dot(q[j], load_cache4(row + channel + j * lanes_per_key));
                }
            }
            [ForceUnroll] for (uint shift = lanes_per_key / 2u; shift > 0u; shift >>= 1u) {
                score += WaveReadLaneAt(score, lane ^ shift);
            }
            scores[i] = t < left ? score * scale : kNegInf;
            tile_high = max(tile_high, scores[i]);
        }
        tile_high = WaveActiveMax(tile_high);
        if (base != 0u) {
            tile_high = max(high, tile_high);
            float factor = (asuint(high) != 0xFF800000u) ? exp(high - tile_high) : 0.0f;
            mass *= factor;
            [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) acc[j] *= factor;
        }
        high = tile_high;
        bool h_neginf = (asuint(high) == 0xFF800000u);
        [ForceUnroll] for (uint i = 0u; i < rounds; ++i) {
            uint t = (4u * i + wave) * keys_per_wave + key;
            if (t < left) {
                float weight = !h_neginf
                                   ? exp(scores[i] - high)
                                   : ((scores[i] != scores[i]) ? scores[i] : 0.0f);
                mass += weight;
                Ptr<CacheVector, Access.Read> row = Ptr<CacheVector, Access.Read>(
                    v + uint64_t(keys.key_index(base + t)) * v_stride);
                [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
                    acc[j] = fma(float4(weight), load_cache4(row + channel + j * lanes_per_key), acc[j]);
                }
            }
        }
        if (left <= tile_keys) break;
    }
    [ForceUnroll] for (uint shift = lanes_per_key; shift < 32u; shift <<= 1u) {
        mass += WaveReadLaneAt(mass, lane ^ shift);
        [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
            acc[j] += WaveReadLaneAt(acc[j], lane ^ shift);
        }
    }
    if (lane == 0u) { s_m[wave] = high; s_l[wave] = mass; }
    if (key == 0u) {
        [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
            s_value_sums[wave * (D / 4u) + channel + j * lanes_per_key] = acc[j];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (wave == 0u) {
        float high_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float mass_all = 0.0f;
        float factors[4];
        [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
            factors[w] = (s_l[w] == 0.0f) ? 0.0f : exp(s_m[w] - high_all);
            mass_all += s_l[w] * factors[w];
        }
        if (Partial && lane == 0u) { output[0] = high_all; output[1] = mass_all; }
        for (uint v_idx = lane; v_idx < D / 4u; v_idx += 32u) {
            float4 value = 0.0f;
            [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
                value += s_value_sums[w * (D / 4u) + v_idx] * factors[w];
            }
            store_f32x4_maybe_a16(output + (Partial ? 2u : 0u) + v_idx * 4u,
                                  Partial ? value : ((mass_all == 0.0f) ? float4(0.0f) : (value / mass_all)));
        }
    }
}

void attention_aligned_partition<let D : uint, let P : uint, TIter : IKeyIter>(
    Ptr<float, Access.Read> q, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    uint k_stride, uint v_stride, float scale, Ptr<float> output, TIter keys)
{
    if (P == 4u) {
        attention_warp_partition<D, false, TIter>(q, k, v, k_stride, v_stride, scale, keys, output);
    } else if (D <= 128u) {
        attention_score_tile<D, P * 32u, TIter>(q, k, v, k_stride, v_stride, scale, output, keys);
    }
}

// Fast partition-parallel path for d_k <= 256 && d_v <= 256 (0 barriers per key on Wave32).
// Split-KV stores [max, sum of weights, unnormalized values] for the reduction shader.
void attention_partition<let P : uint, let Partial : bool, TIter : IKeyIter>(
    Ptr<float, Access.Read> q_ptr, Ptr<CacheScalar, Access.Read> k_head, Ptr<CacheScalar, Access.Read> v_head,
    uint d_k, uint d_v, uint k_row_stride, uint v_row_stride, float scale,
    Ptr<float> output, uint tid, TIter iter)
{
    static const uint kWgSize = P << 5u;
    uint kv_len = iter.count();
    if (!Partial && WaveGetLaneCount() == 32u && kv_len > 0u &&
        (P == 4u || (kv_len <= kDecodeTileKeys && d_k <= 128u)) &&
        d_k == d_v && (d_k == 32u || d_k == 64u || d_k == 128u || (d_k == 256u && P == 4u)) &&
        ((k_row_stride | v_row_stride) & 3u) == 0u &&
        is_ptr_aligned16(q_ptr) && is_ptr_aligned16(k_head) && is_ptr_aligned16(v_head)) {
        if (d_k == 32u) {
            attention_aligned_partition<32u, P, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else if (d_k == 64u) {
            attention_aligned_partition<64u, P, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else if (d_k == 128u) {
            attention_aligned_partition<128u, P, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else {
            attention_warp_partition<256u, false, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, iter, output);
        }
        return;
    }

    for (uint d = tid; d < d_k; d += kWgSize) {
        s_q[d] = q_ptr[d];
    }
    GroupMemoryBarrierWithGroupSync();

    uint part = tid >> 5u;
    uint lane = tid & 31u;

    float q_reg[8];
    float acc[8];
    [ForceUnroll] for (uint j = 0u; j < 8u; ++j) {
        uint d = lane + (j << 5u);
        q_reg[j] = (d < d_k) ? s_q[d] : 0.0f;
        acc[j] = 0.0f;
    }

    uint64_t krs64 = uint64_t(k_row_stride);
    uint64_t vrs64 = uint64_t(v_row_stride);

    float m_p = kNegInfSentinel;
    float l_p = 0.0f;
    uint n_iters = (kv_len - 1u) / P + 1u;

    for (uint it = 0u; it < n_iters; ++it) {
        uint64_t k_rel = uint64_t(it) * uint64_t(P) + uint64_t(part);
        bool valid = (k_rel < uint64_t(kv_len));
        uint k_idx = valid ? iter.key_index(uint(k_rel)) : 0u;

        float partial_dot = 0.0f;
        if (valid) {
            Ptr<CacheScalar, Access.Read> k_row = k_head + uint64_t(k_idx) * krs64;
            [ForceUnroll] for (uint j = 0u; j < 8u; ++j) {
                if ((j << 5u) < d_k) {
                    uint d = lane + (j << 5u);
                    if (d < d_k) {
                        partial_dot = fma(q_reg[j], float(k_row[d]), partial_dot);
                    }
                }
            }
        }

        float score = part32_reduce_sum(partial_dot, tid, part, lane) * scale;

        if (valid) {
            float alpha = 1.0f;
            float p_w = 1.0f;
            if (l_p == 0.0f) {
                alpha = 0.0f;
                m_p = score;
                p_w = score == kNegInf ? 0.0f : 1.0f;
                l_p = p_w;
            } else if (score > m_p) {
                alpha = exp(m_p - score);
                l_p = l_p * alpha + 1.0f;
                m_p = score;
            } else {
                p_w = exp(score - m_p);
                l_p += p_w;
            }

            Ptr<CacheScalar, Access.Read> v_row = v_head + uint64_t(k_idx) * vrs64;
            [ForceUnroll] for (uint j = 0u; j < 8u; ++j) {
                if ((j << 5u) < d_v) {
                    uint d = lane + (j << 5u);
                    if (d < d_v) {
                        acc[j] = fma(acc[j], alpha, p_w * float(v_row[d]));
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        s_m[part] = m_p;
        s_l[part] = l_p;
    }
    GroupMemoryBarrierWithGroupSync();

    float m_all = s_m[0];
    [ForceUnroll] for (uint p = 1u; p < P; ++p) {
        if (!(s_l[p] == 0.0f)) {
            m_all = max(m_all, s_m[p]);
        }
    }

    float l_all = 0.0f;
    [ForceUnroll] for (uint p = 0u; p < P; ++p) {
        if (!(s_l[p] == 0.0f)) {
            l_all += s_l[p] * exp(s_m[p] - m_all);
        }
    }

    if (Partial && tid == 0u) {
        output[0] = m_all;
        output[1] = l_all;
    }
    float w_p = (l_p == 0.0f) ? 0.0f : exp(m_p - m_all);
    float inv_l = (l_all == 0.0f) ? 0.0f : (1.0f / l_all);

    [ForceUnroll] for (uint j = 0u; j < 8u; ++j) {
        if ((j << 5u) < d_v) {
            uint d = lane + (j << 5u);
            float sum = part32_cross_sum<P>((d < d_v) ? (acc[j] * w_p) : 0.0f, tid, part, lane);
            if (part == 0u && d < d_v) {
                if (Partial) output[2u + d] = sum;
                else output[d] = sum * inv_l;
            }
        }
    }
}

void attention_online_impl<let P : uint, TIter : IKeyIter>(
    AttentionArgs a, uint q_row, uint h, uint tid, TIter iter)
{
    if (q_row >= a.rows || h >= a.n_heads) return;
    Ptr<float> output = a.y + uint64_t(q_row) * a.o_stride + uint64_t(h) * a.d_v;
    if (iter.count() == 0u) {
        for (uint d = tid; d < a.d_v; d += P << 5u) output[d] = 0.0f;
        return;
    }
    uint kvh = h / (a.n_heads / a.n_kv_heads);
    attention_partition<P, false, TIter>(
        a.q + uint64_t(q_row) * a.q_stride + uint64_t(h) * a.d_k,
        Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kvh) * a.k_head_stride),
        Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kvh) * a.v_head_stride),
        a.d_k, a.d_v, a.k_row_stride, a.v_row_stride, a.scale, output, tid, iter);
}

// Wide path for d_k > 256 || d_v > 256 (up to 2048): 4-key tiled online softmax, 0 spills.
void attention_wide_impl<TIter : IKeyIter>(
    AttentionArgs a, uint q_row, uint h, uint tid, TIter iter)
{
    if (q_row >= a.rows || h >= a.n_heads) return;

    uint kv_len = iter.count();
    Ptr<float> o_ptr =
        a.y + uint64_t(q_row) * uint64_t(a.o_stride) + uint64_t(h) * uint64_t(a.d_v);
    if (kv_len == 0u) {
        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            if ((u << 8u) < a.d_v) {
                uint d = tid + (u << 8u);
                if (d < a.d_v) {
                    o_ptr[d] = 0.0f;
                }
            }
        }
        return;
    }

    Ptr<float, Access.Read> q_ptr =
        a.q + uint64_t(q_row) * uint64_t(a.q_stride) + uint64_t(h) * uint64_t(a.d_k);

    float qt[8];
    float acc[8];
    [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
        uint d = tid + (u << 8u);
        qt[u] = (d < a.d_k) ? q_ptr[d] : 0.0f;
        acc[u] = 0.0f;
    }

    uint group_size = a.n_heads / a.n_kv_heads;
    uint kvh = h / group_size;
    Ptr<CacheScalar, Access.Read> k_head = Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kvh) * uint64_t(a.k_head_stride));
    Ptr<CacheScalar, Access.Read> v_head = Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kvh) * uint64_t(a.v_head_stride));
    uint64_t krs64 = uint64_t(a.k_row_stride);
    uint64_t vrs64 = uint64_t(a.v_row_stride);

    float m = kNegInfSentinel;
    float l = 0.0f;

    uint j = 0u;
    while (j < kv_len) {
        uint cnt = min(4u, kv_len - j);
        uint idx0 = iter.key_index(j);
        uint idx1 = (cnt > 1u) ? iter.key_index(j + 1u) : idx0;
        uint idx2 = (cnt > 2u) ? iter.key_index(j + 2u) : idx0;
        uint idx3 = (cnt > 3u) ? iter.key_index(j + 3u) : idx0;

        Ptr<CacheScalar, Access.Read> kj0 = k_head + uint64_t(idx0) * krs64;
        Ptr<CacheScalar, Access.Read> kj1 = k_head + uint64_t(idx1) * krs64;
        Ptr<CacheScalar, Access.Read> kj2 = k_head + uint64_t(idx2) * krs64;
        Ptr<CacheScalar, Access.Read> kj3 = k_head + uint64_t(idx3) * krs64;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            if ((u << 8u) < a.d_k) {
                uint d = tid + (u << 8u);
                if (d < a.d_k) {
                    float qtu = qt[u];
                    d0 = fma(qtu, float(kj0[d]), d0);
                    if (cnt > 1u) d1 = fma(qtu, float(kj1[d]), d1);
                    if (cnt > 2u) d2 = fma(qtu, float(kj2[d]), d2);
                    if (cnt > 3u) d3 = fma(qtu, float(kj3[d]), d3);
                }
            }
        }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        wg_reduce_sum4(d0, d1, d2, d3, tid, s0, s1, s2, s3);
        s0 *= a.scale;
        s1 *= a.scale;
        s2 *= a.scale;
        s3 *= a.scale;

        float m_tile = s0;
        if (cnt > 1u) m_tile = max(m_tile, s1);
        if (cnt > 2u) m_tile = max(m_tile, s2);
        if (cnt > 3u) m_tile = max(m_tile, s3);

        float m_new = (l > 0.0f) ? max(m, m_tile) : m_tile;
        float alpha = (l > 0.0f) ? exp(m - m_new) : 0.0f;
        float p0 = exp(s0 - m_new);
        float p1 = (cnt > 1u) ? exp(s1 - m_new) : 0.0f;
        float p2 = (cnt > 2u) ? exp(s2 - m_new) : 0.0f;
        float p3 = (cnt > 3u) ? exp(s3 - m_new) : 0.0f;
        l = l * alpha + (p0 + p1 + p2 + p3);
        m = m_new;

        Ptr<CacheScalar, Access.Read> vj0 = v_head + uint64_t(idx0) * vrs64;
        Ptr<CacheScalar, Access.Read> vj1 = v_head + uint64_t(idx1) * vrs64;
        Ptr<CacheScalar, Access.Read> vj2 = v_head + uint64_t(idx2) * vrs64;
        Ptr<CacheScalar, Access.Read> vj3 = v_head + uint64_t(idx3) * vrs64;

        [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
            if ((u << 8u) < a.d_v) {
                uint d = tid + (u << 8u);
                if (d < a.d_v) {
                    float v_acc = fma(acc[u], alpha, p0 * float(vj0[d]));
                    if (cnt > 1u) v_acc = fma(p1, float(vj1[d]), v_acc);
                    if (cnt > 2u) v_acc = fma(p2, float(vj2[d]), v_acc);
                    if (cnt > 3u) v_acc = fma(p3, float(vj3[d]), v_acc);
                    acc[u] = v_acc;
                }
            }
        }
        j += cnt;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
        if ((u << 8u) < a.d_v) {
            uint d = tid + (u << 8u);
            if (d < a.d_v) {
                o_ptr[d] = acc[u] * inv_l;
            }
        }
    }
}

// Each workgroup computes one half of the output channels (value_slices = 2) for one query head
// using register-resident online softmax across 8 warps and a single workgroup barrier.
// Parameterized cleanly over D in {32, 64, 128, 256} (Gemma d=256 uses 2 float4s/lane/slice).
void attention_decode_slice<let D : uint>(AttentionArgs a, uint head, uint slice,
                                           DenseRangeIter keys) {
    static const uint slice_vecs = D / 8u;                      // 4, 8, 16, 32 float4s per half
    static const uint lanes_per_key = (D == 256u) ? 16u : slice_vecs; // 4, 8, 16, 16
    static const uint vecs_per_lane = slice_vecs / lanes_per_key;     // 1, 1, 1, 2
    static const uint keys_per_wg = 256u / lanes_per_key;       // 64, 32, 16, 16

    uint lane = WaveGetLaneIndex();
    uint wave = WaveGetWaveIndex();
    uint tid = wave * 32u + lane;
    uint channel = lane % lanes_per_key;
    uint key_in_wg = tid / lanes_per_key;
    uint kv_head = head / (a.n_heads / a.n_kv_heads);
    Ptr<float4, Access.Read> query = Ptr<float4, Access.Read>(a.q + uint64_t(head) * D);
    Ptr<CacheScalar> k_cache = a.k_cache + uint64_t(kv_head) * a.k_head_stride;
    Ptr<CacheScalar> v_cache = a.v_cache + uint64_t(kv_head) * a.v_head_stride;

    float4 q0[vecs_per_lane], q1[vecs_per_lane], acc[vecs_per_lane];
    [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
        uint c_lo = u * lanes_per_key + channel;
        q0[u] = load_a16(query + c_lo);
        q1[u] = load_a16(query + slice_vecs + c_lo);
        acc[u] = float4(0.0f);
    }

    uint current = keys.key_index(keys.len - 1u);
    bool append = a.k_new != nullptr;
    Ptr<float, Access.Read> k_new = a.k_new;
    Ptr<float, Access.Read> v_new = a.v_new;
    if (append) {
        k_new = k_new + uint64_t(kv_head) * D;
        v_new = (a.k_cache == a.v_cache) ? k_new : v_new + uint64_t(kv_head) * D;
        if (slice == 0u && head % (a.n_heads / a.n_kv_heads) == 0u && tid < D) {
            k_cache[uint64_t(current) * a.k_row_stride + tid] = CacheScalar(k_new[tid]);
            if (a.k_cache != a.v_cache) {
                v_cache[uint64_t(current) * a.v_row_stride + tid] = CacheScalar(v_new[tid]);
            }
        }
    }

    float scale_log2 = a.scale * kLog2E;
    float m = kNegInf;
    float l = 0.0f;
    uint cached_len = append ? (keys.len - 1u) : keys.len;
    uint t = key_in_wg;
    for (; t + keys_per_wg < cached_len; t += 2u * keys_per_wg) {
        uint pos0 = keys.key_index(t);
        uint pos1 = keys.key_index(t + keys_per_wg);
        Ptr<CacheVector, Access.Read> kr0 = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos0) * a.k_row_stride);
        Ptr<CacheVector, Access.Read> kr1 = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos1) * a.k_row_stride);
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
        float s0 = d0 * scale_log2;
        float s1 = d1 * scale_log2;
        float m_new = max(m, max(s0, s1));
        float alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
        float p0 = exp2(s0 - m_new);
        float p1 = exp2(s1 - m_new);
        l = l * alpha + (p0 + p1);
        m = m_new;
        Ptr<CacheVector, Access.Read> vr0 = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos0) * a.v_row_stride);
        Ptr<CacheVector, Access.Read> vr1 = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos1) * a.v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p1), load_cache4(vr1 + v_idx),
                         fma(float4(p0), load_cache4(vr0 + v_idx), acc[u] * alpha));
        }
    }
    if (t < cached_len) {
        uint pos = keys.key_index(t);
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
        float dot_qk = 0.0f;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint c_lo = u * lanes_per_key + channel;
            dot_qk += dot(q0[u], load_cache4(kr + c_lo)) + dot(q1[u], load_cache4(kr + slice_vecs + c_lo));
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            dot_qk += WaveReadLaneAt(dot_qk, lane ^ step);
        }
        float score = dot_qk * scale_log2;
        float m_new = max(m, score);
        float alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
        float p = exp2(score - m_new);
        l = l * alpha + p;
        m = m_new;
        Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos) * a.v_row_stride);
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
            acc[u] = fma(float4(p), load_cache4(vr + v_idx), acc[u] * alpha);
        }
    }

    if (append && wave == 0u) {
        Ptr<float4, Access.Read> k_new4 = Ptr<float4, Access.Read>(k_new);
        float dot_qk = 0.0f;
        if (lane < lanes_per_key) {
            [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
                uint c_lo = u * lanes_per_key + channel;
                float4 k0 = float4(vector<CacheScalar, 4>(load_a16(k_new4 + c_lo)));
                float4 k1 = float4(vector<CacheScalar, 4>(load_a16(k_new4 + slice_vecs + c_lo)));
                dot_qk += dot(q0[u], k0) + dot(q1[u], k1);
            }
        }
        [ForceUnroll] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {
            dot_qk += WaveReadLaneAt(dot_qk, lane ^ step);
        }
        if (lane < lanes_per_key) {
            float score = dot_qk * scale_log2;
            float m_new = max(m, score);
            float alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
            float p = exp2(score - m_new);
            l = l * alpha + p;
            m = m_new;
            Ptr<float4, Access.Read> v_new4 = Ptr<float4, Access.Read>(v_new);
            [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
                uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;
                float4 vv = float4(vector<CacheScalar, 4>(load_a16(v_new4 + v_idx)));
                acc[u] = fma(float4(p), vv, acc[u] * alpha);
            }
        }
    }

    [ForceUnroll] for (uint step = lanes_per_key; step < 32u; step <<= 1u) {
        float om = WaveReadLaneAt(m, lane ^ step);
        float ol = WaveReadLaneAt(l, lane ^ step);
        float hi = max(m, om);
        float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
        float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
        m = hi;
        l = l * fa + ol * fb;
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            float4 oa = WaveReadLaneAt(acc[u], lane ^ step);
            acc[u] = acc[u] * fa + oa * fb;
        }
    }

    if (lane == 0u) {
        s_m[wave] = m;
        s_l[wave] = l;
    }
    if (lane < lanes_per_key) {
        [ForceUnroll] for (uint u = 0u; u < vecs_per_lane; ++u) {
            s_value_sums[wave * slice_vecs + u * lanes_per_key + lane] = acc[u];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < slice_vecs) {
        float m_tot = kNegInf;
        [ForceUnroll] for (uint w = 0u; w < 8u; ++w) {
            m_tot = max(m_tot, s_m[w]);
        }
        float l_tot = 0.0f;
        float4 a_tot = float4(0.0f);
        [ForceUnroll] for (uint w = 0u; w < 8u; ++w) {
            float lw = s_l[w];
            if (lw > 0.0f) {
                float fb = exp2(s_m[w] - m_tot);
                l_tot = fma(lw, fb, l_tot);
                a_tot = fma(float4(fb), s_value_sums[w * slice_vecs + tid], a_tot);
            }
        }
        store_f32x4_maybe_a16(a.y + uint64_t(head) * D + (slice * slice_vecs + tid) * 4u,
                              (l_tot > 0.0f) ? (a_tot / l_tot) : float4(0.0f));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_attention_decode_f32(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint eff_kv_pos = attention_kv_pos(a);
    DenseRangeIter iter = make_dense_range_iter(eff_kv_pos, 0u, a.rows, a.max_ctx, a.sliding_window, a.causal);
    if (a.value_slices > 1u && iter.len > 0u) {
        if (a.d_k == 32u) attention_decode_slice<32u>(a, gid.x, gid.y, iter);
        else if (a.d_k == 64u) attention_decode_slice<64u>(a, gid.x, gid.y, iter);
        else if (a.d_k == 128u) attention_decode_slice<128u>(a, gid.x, gid.y, iter);
        else attention_decode_slice<256u>(a, gid.x, gid.y, iter);
        return;
    }
    if (gid.y != 0u) return;
    attention_online_impl<8u, DenseRangeIter>(a, 0u, gid.x, gtid.x, iter);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_attention_prefill_f32(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint eff_kv_pos = attention_kv_pos(a);
    DenseRangeIter iter = make_dense_range_iter(eff_kv_pos, gid.x, a.rows, a.max_ctx, a.sliding_window, a.causal);
    attention_online_impl<4u, DenseRangeIter>(a, gid.x, gid.y, gtid.x, iter);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_attention_wide_f32(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint eff_kv_pos = attention_kv_pos(a);
    DenseRangeIter iter = make_dense_range_iter(eff_kv_pos, gid.x, a.rows, a.max_ctx, a.sliding_window, a.causal);
    attention_wide_impl<DenseRangeIter>(a, gid.x, gid.y, gtid.x, iter);
}

// ============================================================================
// 2. FlashDecoding Split-KV Decode (saturates high-SM GPUs on long contexts)
// ============================================================================

[shader("compute")] [numthreads(128, 1, 1)]
void vk_attention_splitkv_f32(uniform SplitKvArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint h = gid.x;
    uint sp = gid.y;
    uint tid = gtid.x;
    uint n_splits = step_word_or(a.indirect_entry, 9u, a.n_splits, a.q);
    if (h >= a.n_heads || sp >= n_splits) return;

    uint eff_kv_pos = cache_step_pos(a.step_params, a.kv_pos, a.k_cache);
    DenseRangeIter full = make_dense_range_iter(eff_kv_pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal);
    uint total_kv = full.count();
    uint per_split = (total_kv > 0u) ? (((total_kv - 1u) / n_splits) + 1u) : 0u;
    uint sp_start = sp * per_split;
    uint sp_end = min(sp_start + per_split, total_kv);
    uint sp_len = (sp_start < sp_end) ? (sp_end - sp_start) : 0u;

    Ptr<float> slot_ptr =
        a.partials + (uint64_t(h) * uint64_t(n_splits) + uint64_t(sp)) * uint64_t(a.part_stride);
    if (sp_len == 0u) {
        if (tid == 0u) {
            slot_ptr[0] = kNegInfSentinel;
            slot_ptr[1] = 0.0f;
        }
        return;
    }
    DenseRangeIter iter = full.sub_range(sp_start, sp_len);
    uint kvh = h / (a.n_heads / a.n_kv_heads);
    if (WaveGetLaneCount() == 32u && a.d_k == a.d_v &&
        (a.d_k == 32u || a.d_k == 64u || a.d_k == 128u || a.d_k == 256u) &&
        ((a.k_row_stride | a.v_row_stride) & 3u) == 0u && is_ptr_aligned16(a.q) &&
        is_ptr_aligned16(a.k_cache + uint64_t(kvh) * a.k_head_stride) &&
        is_ptr_aligned16(a.v_cache + uint64_t(kvh) * a.v_head_stride)) {
        Ptr<float, Access.Read> q = a.q + uint64_t(h) * a.d_k;
        Ptr<CacheScalar, Access.Read> k = a.k_cache + uint64_t(kvh) * a.k_head_stride;
        Ptr<CacheScalar, Access.Read> v = a.v_cache + uint64_t(kvh) * a.v_head_stride;
        if (a.d_k == 32u) {
            attention_warp_partition<32u, true, DenseRangeIter>(q, k, v, a.k_row_stride, a.v_row_stride, a.scale, iter, slot_ptr);
        } else if (a.d_k == 64u) {
            attention_warp_partition<64u, true, DenseRangeIter>(q, k, v, a.k_row_stride, a.v_row_stride, a.scale, iter, slot_ptr);
        } else if (a.d_k == 128u) {
            attention_warp_partition<128u, true, DenseRangeIter>(q, k, v, a.k_row_stride, a.v_row_stride, a.scale, iter, slot_ptr);
        } else {
            attention_warp_partition<256u, true, DenseRangeIter>(q, k, v, a.k_row_stride, a.v_row_stride, a.scale, iter, slot_ptr);
        }
        return;
    }
    attention_partition<4u, true, DenseRangeIter>(
        a.q + uint64_t(h) * a.d_k,
        Ptr<CacheScalar, Access.Read>(a.k_cache + uint64_t(kvh) * a.k_head_stride),
        Ptr<CacheScalar, Access.Read>(a.v_cache + uint64_t(kvh) * a.v_head_stride),
        a.d_k, a.d_v, a.k_row_stride, a.v_row_stride, a.scale, slot_ptr, tid, iter);
}

struct SplitKvReduceArgs {
    Ptr<float, Access.Read> partials;
    Ptr<float> out;
    Ptr<uint, Access.Read> indirect_entry; // optional vk_sdpa_indirect_entry (word 9=n_splits, 10=value_slices)
    uint n_heads;
    uint d_v;
    uint part_stride;
    uint n_splits;
    uint value_slices;
};

static const uint kMaxKvSplits = 64u;
groupshared float s_skv_m[kMaxKvSplits];
groupshared float s_skv_l[kMaxKvSplits];

// A subgroup merges a full set of partitions (up to 64 splits) for one slice of the output head.
// Consolidates legacy vk_attention_merge64_f32 into the single unified reduce shader.
void attention_reduce_slice(SplitKvReduceArgs a, uint head, uint slice, uint n_splits) {
    uint lane = WaveGetLaneIndex();
    if (n_splits == 64u) {
        Ptr<float, Access.Read> p = a.partials + (uint64_t(head) * 64u + lane) * a.part_stride;
        float mass[2], high[2];
        [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
            Ptr<float, Access.Read> part = p + uint64_t(i * 32u) * a.part_stride;
            mass[i] = part[1];
            high[i] = mass[i] > 0.0f ? part[0] : kNegInf;
        }
        float largest = WaveActiveMax(max(high[0], high[1]));
        float total = 0.0f;
        float4 value = 0.0f;
        [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
            if (mass[i] > 0.0f) {
                float factor = exp(high[i] - largest);
                total += mass[i] * factor;
                value = fma(float4(factor),
                            load_f32x4_maybe_a16(p + uint64_t(i * 32u) * a.part_stride + 2u + slice * 4u),
                            value);
            }
        }
        total = WaveActiveSum(total);
        value = WaveActiveSum(value);
        if (lane == 0u) {
            store_f32x4_maybe_a16(a.out + uint64_t(head) * a.d_v + 4u * slice,
                                  total > 0.0f ? value / total : float4(0.0f));
        }
        return;
    }
    if (n_splits == 32u) {
        Ptr<float, Access.Read> p = a.partials + (uint64_t(head) * 32u + lane) * a.part_stride;
        float mass = p[1];
        float high = mass > 0.0f ? p[0] : kNegInf;
        float largest = WaveActiveMax(high);
        float4 value = 0.0f;
        if (mass > 0.0f) {
            float weight = exp(high - largest);
            mass *= weight;
            value = load_f32x4_maybe_a16(p + 2u + slice * 4u) * weight;
        }
        mass = WaveActiveSum(mass);
        value = WaveActiveSum(value);
        if (lane == 0u) {
            store_f32x4_maybe_a16(a.out + uint64_t(head) * a.d_v + slice * 4u,
                                  mass > 0.0f ? value / mass : float4(0.0f));
        }
        return;
    }
    uint split = lane / 2u;
    uint channel = slice * 8u + (lane % 2u) * 4u;
    Ptr<float, Access.Read> partial = a.partials + uint64_t(head) * n_splits * a.part_stride;
    float high = kNegInf;
    float mass = 0.0f;
    if (split < n_splits) {
        partial = partial + uint64_t(split) * a.part_stride;
        if (partial[1] > 0.0f) {
            mass = partial[1];
            high = partial[0];
        }
    }
    float largest = WaveActiveMax(high);
    float4 acc = float4(0.0f);
    if (mass > 0.0f) {
        float weight = exp(high - largest);
        mass *= weight;
        acc = load_f32x4_maybe_a16(partial + 2u + channel) * weight;
    }
    [ForceUnroll] for (uint step = 2u; step < 32u; step <<= 1u) {
        acc += WaveReadLaneAt(acc, lane ^ step);
        mass += WaveReadLaneAt(mass, lane ^ step);
    }
    if (split == 0u) {
        store_f32x4_maybe_a16(a.out + uint64_t(head) * a.d_v + channel,
                              mass > 0.0f ? acc / mass : float4(0.0f));
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_attention_splitkv_reduce_f32(uniform SplitKvReduceArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint n_splits = step_word_or(a.indirect_entry, 9u, a.n_splits, a.partials);
    uint value_slices = step_word_or(a.indirect_entry, 10u, a.value_slices, a.partials);
    if (value_slices > 0u) {
        if (WaveGetWaveIndex() == 0u) attention_reduce_slice(a, gid.x, gid.y, n_splits);
        return;
    }
    uint h = gid.x;
    uint tid = gtid.x;
    if (h >= a.n_heads) return;

    uint eff_splits = min(n_splits, kMaxKvSplits);
    uint64_t head_base = uint64_t(h) * uint64_t(n_splits) * uint64_t(a.part_stride);
    uint64_t stride64 = uint64_t(a.part_stride);
    if (tid < eff_splits) {
        Ptr<float, Access.Read> sp_ptr = a.partials + head_base + uint64_t(tid) * stride64;
        s_skv_m[tid] = sp_ptr[0];
        s_skv_l[tid] = sp_ptr[1];
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid >= a.d_v) return;

    float m_all = kNegInfSentinel;
    bool any_valid = false;
    for (uint sp = 0u; sp < eff_splits; ++sp) {
        if (s_skv_l[sp] > 0.0f) {
            m_all = any_valid ? max(m_all, s_skv_m[sp]) : s_skv_m[sp];
            any_valid = true;
        }
    }

    Ptr<float> o_ptr = a.out + uint64_t(h) * uint64_t(a.d_v);
    if (!any_valid) {
        o_ptr[tid] = 0.0f;
        return;
    }

    float l_all = 0.0f;
    float acc = 0.0f;
    for (uint sp = 0u; sp < eff_splits; ++sp) {
        float l_sp = s_skv_l[sp];
        if (l_sp > 0.0f) {
            float w = exp(s_skv_m[sp] - m_all);
            l_all += l_sp * w;
            acc = fma(a.partials[head_base + uint64_t(sp) * stride64 + 2u + uint64_t(tid)], w, acc);
        }
    }
    o_ptr[tid] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

// ============================================================================
// 3. Parameterized Grouped F16-KV Split-KV Decode (D in {64, 128, 256})
//    Shares every F16 KV load across `Heads` Q heads (2, 3, or 4) for any n_splits in 2..64.
// ============================================================================
groupshared float group_high[4][4], group_mass[4][4];
groupshared float4 group_value[4][4][16];

void update_group_tile<let Heads : uint, let D : uint, let Full : bool>(
    SplitKvArgs a, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    DenseRangeIter keys, uint base_off, uint count,
    float4 query[Heads][D / 32u], inout vector<float, Heads> high,
    inout vector<float, Heads> mass, inout float4 acc[Heads][D / 32u])
{
    static const uint kSlabs = D / 64u; // 1 (d=64), 2 (d=128), 4 (d=256)
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % 8u, key = wave * 4u + lane / 8u;
    vector<float, Heads> scores[2], next = high;
    [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
        uint row = i * 16u + key;
        vector<float, Heads> score = 0.0f;
        if (Full || row < count) {
            uint kpos = keys.key_index(base_off + row);
            Ptr<uint4, Access.Read> src = Ptr<uint4, Access.Read>(k + uint64_t(kpos) * a.k_row_stride);
            [ForceUnroll] for (uint s = 0u; s < kSlabs; ++s) {
                uint4 packed = load_a16(src + s * 8u + channel);
                float4 k0 = float4(bit_cast<half4>(packed.xy));
                float4 k1 = float4(bit_cast<half4>(packed.zw));
                [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
                    score[g] += dot(query[g][s * 2u + 0u], k0) + dot(query[g][s * 2u + 1u], k1);
                }
            }
        }
        [ForceUnroll] for (uint mask = 4u; mask > 0u; mask >>= 1u) {
            score += WaveReadLaneAt(score, lane ^ mask);
        }
        scores[i] = (Full || row < count) ? score * a.scale : vector<float, Heads>(kNegInf);
        next = max(next, scores[i]);
    }
    next = WaveActiveMax(next);
    vector<float, Heads> carry = select(mass > 0.0f, exp(high - next), vector<float, Heads>(0.0f));
    high = next;
    mass *= carry;
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        [ForceUnroll] for (uint j = 0u; j < 2u * kSlabs; ++j) acc[g][j] *= carry[g];
    }
    [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
        uint row = i * 16u + key;
        if (Full || row < count) {
            vector<float, Heads> weights = exp(scores[i] - high);
            mass += weights;
            uint vpos = keys.key_index(base_off + row);
            Ptr<uint4, Access.Read> src = Ptr<uint4, Access.Read>(v + uint64_t(vpos) * a.v_row_stride);
            [ForceUnroll] for (uint s = 0u; s < kSlabs; ++s) {
                uint4 packed = load_a16(src + s * 8u + channel);
                float4 v0 = float4(bit_cast<half4>(packed.xy));
                float4 v1 = float4(bit_cast<half4>(packed.zw));
                [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
                    acc[g][s * 2u + 0u] = fma(float4(weights[g]), v0, acc[g][s * 2u + 0u]);
                    acc[g][s * 2u + 1u] = fma(float4(weights[g]), v1, acc[g][s * 2u + 1u]);
                }
            }
        }
    }
}

void grouped_decode_partition<let Heads : uint, let D : uint>(
    SplitKvArgs a, uint group, uint split, uint n_splits, DenseRangeIter keys)
{
    static const uint kSlabs = D / 64u;
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint first_head = group * Heads, kv_head = first_head / (a.n_heads / a.n_kv_heads);
    Ptr<CacheScalar, Access.Read> k = a.k_cache + uint64_t(kv_head) * a.k_head_stride;
    Ptr<CacheScalar, Access.Read> v = a.v_cache + uint64_t(kv_head) * a.v_head_stride;

    uint strips = keys.len / 16u, extra = strips % n_splits, per_split = strips / n_splits;
    uint begin = (per_split * split + min(split, extra)) * 16u;
    uint count = (split + 1u == n_splits) ? (keys.len > begin ? keys.len - begin : 0u)
                                          : (per_split + uint(split < extra)) * 16u;
    if (count == 0u) {
        if (wave < Heads && lane == 0u) {
            Ptr<float> dst = a.partials + (uint64_t(first_head + wave) * n_splits + split) * a.part_stride;
            dst[0] = kNegInfSentinel;
            dst[1] = 0.0f;
        }
        return;
    }

    uint base_off = begin;
    float4 query[Heads][D / 32u], acc[Heads][D / 32u];
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        Ptr<float4, Access.Read> q = Ptr<float4, Access.Read>(a.q + uint64_t(first_head + g) * D);
        [ForceUnroll] for (uint s = 0u; s < kSlabs; ++s) {
            query[g][s * 2u + 0u] = load_a16(q + s * 16u + (lane % 8u) * 2u + 0u);
            query[g][s * 2u + 1u] = load_a16(q + s * 16u + (lane % 8u) * 2u + 1u);
            acc[g][s * 2u + 0u] = 0.0f;
            acc[g][s * 2u + 1u] = 0.0f;
        }
    }
    vector<float, Heads> high = kNegInf, mass = 0.0f;
    while (count >= 32u) {
        update_group_tile<Heads, D, true>(a, k, v, keys, base_off, 32u, query, high, mass, acc);
        base_off += 32u; count -= 32u;
    }
    if (count != 0u) {
        update_group_tile<Heads, D, false>(a, k, v, keys, base_off, count, query, high, mass, acc);
    }

    [ForceUnroll] for (uint mask = 8u; mask < 32u; mask *= 2u) {
        mass += WaveReadLaneAt(mass, lane ^ mask);
        [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
            [ForceUnroll] for (uint j = 0u; j < 2u * kSlabs; ++j) {
                acc[g][j] += WaveReadLaneAt(acc[g][j], lane ^ mask);
            }
        }
    }
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        if (lane == 0u) { group_high[g][wave] = high[g]; group_mass[g][wave] = mass[g]; }
    }

    // Reduce 64-channel slabs sequentially through the 4 KiB group_value buffer (constant SMEM for all D).
    [ForceUnroll] for (uint s = 0u; s < kSlabs; ++s) {
        [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
            if (lane < 8u) {
                group_value[g][wave][2u * lane] = acc[g][s * 2u + 0u];
                group_value[g][wave][2u * lane + 1u] = acc[g][s * 2u + 1u];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (wave < Heads && lane < 16u) {
            float largest = kNegInf, total = 0.0f;
            float4 value = 0.0f;
            [ForceUnroll] for (uint w = 0u; w < 4u; ++w) largest = max(largest, group_high[wave][w]);
            [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
                float factor = group_mass[wave][w] > 0.0f ? exp(group_high[wave][w] - largest) : 0.0f;
                total += group_mass[wave][w] * factor;
                value += group_value[wave][w][lane] * factor;
            }
            Ptr<float> dst = a.partials + (uint64_t(first_head + wave) * n_splits + split) * a.part_stride;
            if (s == 0u && lane == 0u) { dst[0] = largest; dst[1] = total; }
            store_f32x4_maybe_a16(dst + 2u + (s * 16u + lane) * 4u, value);
        }
        if (s + 1u < kSlabs) GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_attention_grouped_f32(uniform SplitKvArgs a, uint3 gid : SV_GroupID) {
    uint n_splits = step_word_or(a.indirect_entry, 9u, a.n_splits, a.q);
    if (gid.y >= n_splits) return;
    uint pos = cache_step_pos(a.step_params, a.kv_pos, a.k_cache);
    DenseRangeIter keys = make_dense_range_iter(pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal);
    if (a.d_k == 64u) {
        if (a.group_heads == 3u) grouped_decode_partition<3u, 64u>(a, gid.x, gid.y, n_splits, keys);
        else if (a.group_heads == 2u) grouped_decode_partition<2u, 64u>(a, gid.x, gid.y, n_splits, keys);
        else grouped_decode_partition<4u, 64u>(a, gid.x, gid.y, n_splits, keys);
    } else if (a.d_k == 128u) {
        if (a.group_heads == 3u) grouped_decode_partition<3u, 128u>(a, gid.x, gid.y, n_splits, keys);
        else if (a.group_heads == 2u) grouped_decode_partition<2u, 128u>(a, gid.x, gid.y, n_splits, keys);
        else grouped_decode_partition<4u, 128u>(a, gid.x, gid.y, n_splits, keys);
    } else {
        grouped_decode_partition<2u, 256u>(a, gid.x, gid.y, n_splits, keys);
    }
}

// ============================================================================
// 4. GPU Indirect Dispatch Setup for Single-CmdBuf Captured Decode Graphs
//    Computes per-layer Split-KV vs Single-Decode VkDispatchIndirectCommand triples
//    independently for every layer (supports hybrid sliding-window + global models).
// ============================================================================
struct SdpaLayerDesc {
    uint n_heads;
    uint n_kv_heads;
    uint d_k;
    uint d_v;
    uint max_ctx;
    uint sliding_window;
    uint min_len;
    uint split_limit;
    uint group_heads;       // 1 = ungrouped Split-KV, 2/3/4 = grouped F16KV Split-KV
    uint target_wgs;
    uint keys_per_split;    // 16 or 64
    uint max_splits_cap;    // max power-of-2 splits fitting cg->splitkv_buf
    uint can_slice_decode;  // 1 => single-decode uses gy=2 slices; 0 => gy=1
    uint allow_reduce_slice;// 1 => reduce uses Wave32 value_slices; 0 => portable 1-WG/head
    uint causal;
    uint pad;
};

struct SdpaIndirectSetupArgs {
    Ptr<uint, Access.Read> step_params; // [seq_len, pos_offset, kv_pos]
    Ptr<SdpaLayerDesc, Access.Read> descs;
    Ptr<uint> entries;                  // num_layers * 12 uints (48 B per layer)
    uint num_layers;
    uint pad;
};

[shader("compute")] [numthreads(64, 1, 1)]
void vk_sdpa_indirect_setup(uniform SdpaIndirectSetupArgs a, uint3 tid : SV_DispatchThreadID) {
    uint r = tid.x;
    if (r >= a.num_layers) return;

    SdpaLayerDesc d = a.descs[r];
    uint kv_pos = a.step_params[2];
    uint kv_end = (kv_pos + 1u < d.max_ctx) ? (kv_pos + 1u) : d.max_ctx;
    uint eff_kv = (d.sliding_window > 0u && kv_end > d.sliding_window) ? d.sliding_window : kv_end;

    uint sp = 1u;
    if (d.max_splits_cap >= 2u && eff_kv >= d.min_len) {
        uint target_wgs = (eff_kv >= 1024u) ? (d.target_wgs * 2u) : d.target_wgs;
        uint lim = d.split_limit;
        if (lim > 16u && eff_kv >= 1024u) target_wgs *= 2u;
        else lim = min(lim, 16u);
        if (lim == 64u) {
            if (eff_kv >= 4096u) target_wgs *= 2u;
            else lim = 32u;
        }
        uint g_est = max(d.group_heads, 1u);
        uint n_groups = max(d.n_heads / g_est, 1u);
        uint cand = (target_wgs + n_groups - 1u) / n_groups;
        uint by_len = eff_kv / max(d.keys_per_split, 1u);
        if (cand > by_len) cand = by_len;
        if (cand > lim) cand = lim;
        if (cand > d.max_splits_cap) cand = d.max_splits_cap;
        if (cand >= 2u) {
            uint p2 = 64u;
            while (p2 > cand && p2 > 1u) p2 >>= 1u;
            sp = p2;
        }
    }

    uint base = r * 12u;
    if (sp >= 2u) {
        uint g = max(d.group_heads, 1u);
        uint vs = 0u;
        if (d.allow_reduce_slice != 0u && (d.d_v % 8u) == 0u) {
            vs = d.d_v / ((sp >= 32u) ? 4u : 8u);
        }
        // split_cmd (offset 0)
        a.entries[base + 0u] = d.n_heads / g;
        a.entries[base + 1u] = sp;
        a.entries[base + 2u] = 1u;
        // reduce_cmd (offset 12)
        a.entries[base + 3u] = d.n_heads;
        a.entries[base + 4u] = (vs > 0u) ? vs : 1u;
        a.entries[base + 5u] = 1u;
        // single_cmd (offset 24): disabled (0, 0, 0)
        a.entries[base + 6u] = 0u;
        a.entries[base + 7u] = 0u;
        a.entries[base + 8u] = 0u;
        // runtime words (offset 36..44)
        a.entries[base + 9u] = sp;
        a.entries[base + 10u] = vs;
        a.entries[base + 11u] = g;
    } else {
        // split_cmd & reduce_cmd disabled (0, 0, 0)
        a.entries[base + 0u] = 0u;
        a.entries[base + 1u] = 0u;
        a.entries[base + 2u] = 0u;
        a.entries[base + 3u] = 0u;
        a.entries[base + 4u] = 0u;
        a.entries[base + 5u] = 0u;
        // single_cmd (offset 24): can_slice_decode == 2 => GQA-2 4-slice
        if (d.can_slice_decode == 2u) {
            a.entries[base + 6u] = d.n_heads / 2u;
            a.entries[base + 7u] = 4u;
            a.entries[base + 8u] = 1u;
        } else {
            a.entries[base + 6u] = d.n_heads;
            a.entries[base + 7u] = (d.can_slice_decode != 0u) ? 2u : 1u;
            a.entries[base + 8u] = 1u;
        }
        // runtime words
        a.entries[base + 9u] = 1u;
        a.entries[base + 10u] = 0u;
        a.entries[base + 11u] = 1u;
    }
}

// ============================================================================
// 5. Block-Paged Ragged Continuous-Batch SDPA (uses shared PagedKeyIter)
// ============================================================================
struct PagedTokDesc {
    uint bt_off;
    uint kv_len_before;
    uint local_t;
    uint seq_len;
};

struct PagedSdpaArgs {
    Ptr<float, Access.Read> q;
    Ptr<CacheScalar, Access.Read> k_cache;
    Ptr<CacheScalar, Access.Read> v_cache;
    Ptr<float> out_buf;
    Ptr<PagedTokDesc, Access.Read> tok_descs;
    Ptr<uint, Access.Read> block_table;
    uint active_t;
    uint n_heads;
    uint n_kv_heads;
    uint d_k;
    uint d_v;
    uint q_stride;
    uint out_stride;
    uint k_head_stride;
    uint k_row_stride;
    uint v_head_stride;
    uint v_row_stride;
    uint sliding_window;
    uint causal;
    uint block_shift;
    uint block_mask;
    float scale;
};

[shader("compute")] [numthreads(128, 1, 1)]
void vk_attention_paged_f32(uniform PagedSdpaArgs a, uint3 gtid : SV_GroupThreadID,
                            uint3 gid : SV_GroupID) {
    uint h = gid.x;
    uint t = gid.y;
    if (h >= a.n_heads || t >= a.active_t) return;

    PagedTokDesc td = a.tok_descs[t];
    PagedKeyIter iter = make_paged_key_iter(
        a.block_table + uint64_t(td.bt_off), td.kv_len_before, td.local_t, td.seq_len,
        a.sliding_window, a.causal, a.block_shift, a.block_mask);

    Ptr<float> out_ptr = a.out_buf + uint64_t(t) * uint64_t(a.out_stride) + uint64_t(h) * uint64_t(a.d_v);
    if (iter.count() == 0u) {
        for (uint d = gtid.x; d < a.d_v; d += 128u) {
            out_ptr[d] = 0.0f;
        }
        return;
    }

    uint kvh = h / (a.n_heads / a.n_kv_heads);
    Ptr<float, Access.Read> q_ptr =
        a.q + uint64_t(t) * uint64_t(a.q_stride) + uint64_t(h) * uint64_t(a.d_k);
    Ptr<CacheScalar, Access.Read> k_head =
        a.k_cache + uint64_t(kvh) * uint64_t(a.k_head_stride);
    Ptr<CacheScalar, Access.Read> v_head =
        a.v_cache + uint64_t(kvh) * uint64_t(a.v_head_stride);

    attention_partition<4u, false, PagedKeyIter>(
        q_ptr, k_head, v_head, a.d_k, a.d_v, a.k_row_stride, a.v_row_stride, a.scale, out_ptr,
        gtid.x, iter);
}
