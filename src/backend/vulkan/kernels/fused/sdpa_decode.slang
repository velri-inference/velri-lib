// Optional fused Vulkan SDPA Decode, Wide, FlashDecoding Split-KV (d=32/64/128/256),
// Grouped F16-KV 64-Split Decode (d=64/128/256), and GPU Indirect Dispatch Setup
// for single-command-buffer captured decode graphs across hybrid sliding-window + global models.
import numeric;
import sdpa_args;
import key_iter;
import reductions_wide;
import vk_common;
#include "vk_constants.h"

// ============================================================================
// 1. Unified Online-Softmax SDPA (d_k, d_v <= 256 fast & <= 2048 wide)
// ============================================================================
groupshared float s_q[kAttnFastHeadDim];
groupshared float s_m[8];
groupshared float s_l[8];

// Store one bounded score tile per workgroup. Each lane reads four adjacent head channels.
static const uint kDecodeTileKeys = 256u;
static const float kLn2 = 0.6931471805599453f;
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
    static const uint rounds = 4u;
    static const uint tile_keys = 4u * keys_per_wave * rounds;

    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane % lanes_per_key, key = lane / lanes_per_key;
    float4 q[vectors_per_lane], acc[vectors_per_lane];
    [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) {
        q[j] = load_a16(Ptr<float4, Access.Read>(query) + channel + j * lanes_per_key);
        acc[j] = 0.0f;
    }
    float scale_log2 = scale * kLog2E;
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
            scores[i] = t < left ? score * scale_log2 : kNegInf;
            tile_high = max(tile_high, scores[i]);
        }
        tile_high = WaveActiveMax(tile_high);
        if (base != 0u) {
            tile_high = max(high, tile_high);
            float factor = !is_neg_inf(high) ? exp2(high - tile_high) : 0.0f;
            mass *= factor;
            [ForceUnroll] for (uint j = 0u; j < vectors_per_lane; ++j) acc[j] *= factor;
        }
        high = tile_high;
        bool h_neginf = is_neg_inf(high);
        [ForceUnroll] for (uint i = 0u; i < rounds; ++i) {
            uint t = (4u * i + wave) * keys_per_wave + key;
            if (t < left) {
                float weight = !h_neginf
                                   ? exp2(scores[i] - high)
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
            factors[w] = (s_l[w] == 0.0f) ? 0.0f : exp2(s_m[w] - high_all);
            mass_all += s_l[w] * factors[w];
        }
        if (Partial && lane == 0u) {
            output[0] = !is_neg_inf(high_all) ? (high_all * kLn2) : kNegInfSentinel;
            output[1] = mass_all;
        }
        for (uint v_idx = lane; v_idx < D / 4u; v_idx += 32u) {
            float4 value = 0.0f;
            [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
                value += s_value_sums[w * (D / 4u) + v_idx] * factors[w];
            }
            store_f32x4_maybe_a16(output + (Partial ? 4u : 0u) + v_idx * 4u,
                                  Partial ? value : ((mass_all == 0.0f) ? float4(0.0f) : (value / mass_all)));
        }
    }
}

void attention_aligned_partition<let D : uint, let P : uint, let Partial : bool, TIter : IKeyIter>(
    Ptr<float, Access.Read> q, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    uint k_stride, uint v_stride, float scale, Ptr<float> output, TIter keys)
{
    if (P == 4u) {
        attention_warp_partition<D, Partial, TIter>(q, k, v, k_stride, v_stride, scale, keys, output);
    } else if (!Partial && D <= 128u) {
        attention_score_tile<D, P * 32u, TIter>(q, k, v, k_stride, v_stride, scale, output, keys);
    }
}

// Fast partition-parallel path for d_k <= 256 && d_v <= 256 (0 barriers per key on Wave32).
// Split-KV stores [max, sum of weights, pad, pad, unnormalized values] for the reduction shader.
void attention_partition<let P : uint, let Partial : bool, TIter : IKeyIter>(
    Ptr<float, Access.Read> q_ptr, Ptr<CacheScalar, Access.Read> k_head, Ptr<CacheScalar, Access.Read> v_head,
    uint d_k, uint d_v, uint k_row_stride, uint v_row_stride, float scale,
    Ptr<float> output, uint tid, TIter iter)
{
    static const uint kWgSize = P << 5u;
    uint kv_len = iter.count();
    if (WaveGetLaneCount() == 32u && kv_len > 0u &&
        (P == 4u || (!Partial && kv_len <= kDecodeTileKeys && d_k <= 128u)) &&
        d_k == d_v && (d_k == 32u || d_k == 64u || d_k == 128u || (d_k == 256u && P == 4u)) &&
        ((k_row_stride | v_row_stride) & 3u) == 0u &&
        is_ptr_aligned16(q_ptr) && is_ptr_aligned16(k_head) && is_ptr_aligned16(v_head)) {
        if (d_k == 32u) {
            attention_aligned_partition<32u, P, Partial, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else if (d_k == 64u) {
            attention_aligned_partition<64u, P, Partial, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else if (d_k == 128u) {
            attention_aligned_partition<128u, P, Partial, TIter>(
                q_ptr, k_head, v_head, k_row_stride, v_row_stride, scale, output, iter);
        } else {
            attention_warp_partition<256u, Partial, TIter>(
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
                if (Partial) output[4u + d] = sum;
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

        float m_new = (l != 0.0f) ? max(m, m_tile) : m_tile;
        bool m_neginf = is_neg_inf(m_new);
        float alpha = (l != 0.0f && !m_neginf) ? exp(m - m_new) : 0.0f;
        float p0 = !m_neginf ? exp(s0 - m_new) : ((s0 != s0) ? s0 : 0.0f);
        float p1 = (cnt > 1u) ? (!m_neginf ? exp(s1 - m_new) : ((s1 != s1) ? s1 : 0.0f)) : 0.0f;
        float p2 = (cnt > 2u) ? (!m_neginf ? exp(s2 - m_new) : ((s2 != s2) ? s2 : 0.0f)) : 0.0f;
        float p3 = (cnt > 3u) ? (!m_neginf ? exp(s3 - m_new) : ((s3 != s3) ? s3 : 0.0f)) : 0.0f;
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

    float inv_l = (l == 0.0f) ? 0.0f : (1.0f / l);
    [ForceUnroll] for (uint u = 0u; u < 8u; ++u) {
        if ((u << 8u) < a.d_v) {
            uint d = tid + (u << 8u);
            if (d < a.d_v) {
                o_ptr[d] = acc[u] * inv_l;
            }
        }
    }
}

struct DecodeSdpaSmem : ISdpaSmem {
    static void storeMeta(uint w, float m, float l) { s_m[w] = m; s_l[w] = l; }
    static float loadM(uint w) { return s_m[w]; }
    static float loadL(uint w) { return s_l[w]; }
    static void storeVal(uint idx, float4 v) { s_value_sums[idx] = v; }
    static float4 loadVal(uint idx) { return s_value_sums[idx]; }
}

void attention_decode_slice<let D : uint>(AttentionArgs a, uint head, uint slice, DenseRangeIter keys) {
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint tid = wave * 32u + lane;
    uint gqa = a.n_heads / a.n_kv_heads;
    uint kv_head = head / gqa;
    bool kv_aliased = (a.k_cache == a.v_cache);
    Ptr<float, Access.Read> k_new_h = a.k_new;
    Ptr<float, Access.Read> v_new_h = a.v_new;
    if (a.k_new != nullptr) {
        k_new_h = a.k_new + uint64_t(kv_head) * D;
        v_new_h = kv_aliased ? k_new_h : (a.v_new + uint64_t(kv_head) * D);
    }
    bool do_store = (slice == 0u) && ((head % gqa) == 0u);
    sdpa_decode_2slice_core<D, true, false, DecodeSdpaSmem>(
        a.q + uint64_t(head) * D,
        a.k_cache + uint64_t(kv_head) * a.k_head_stride,
        a.v_cache + uint64_t(kv_head) * a.v_head_stride,
        a.y + uint64_t(head) * D, nullptr, k_new_h, v_new_h, do_store, kv_aliased,
        a.k_row_stride, a.v_row_stride, a.scale, head, slice, keys, tid, lane, wave);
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
    uint n_splits = step_word_or(a.indirect_entry, VELRI_VK_SDPA_IND_SPLITS_WORD, a.n_splits, a.q);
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

void attention_reduce_slice_wide<let CHUNKS : uint>(SplitKvReduceArgs a, uint head, uint slice) {
    uint lane = WaveGetLaneIndex();
    Ptr<float, Access.Read> p = a.partials + (uint64_t(head) * (CHUNKS * 32u) + lane) * a.part_stride;
    float mass[CHUNKS], high[CHUNKS];
    float m_local = kNegInf;
    [ForceUnroll] for (uint i = 0u; i < CHUNKS; ++i) {
        Ptr<float, Access.Read> part = p + uint64_t(i * 32u) * a.part_stride;
        mass[i] = part[1];
        high[i] = mass[i] > 0.0f ? part[0] : kNegInf;
        m_local = max(m_local, high[i]);
    }
    float largest = WaveActiveMax(m_local);
    float total = 0.0f;
    float4 value = 0.0f;
    [ForceUnroll] for (uint i = 0u; i < CHUNKS; ++i) {
        if (mass[i] > 0.0f) {
            float factor = exp(high[i] - largest);
            total += mass[i] * factor;
            value = fma(float4(factor),
                        load_f32x4_maybe_a16(p + uint64_t(i * 32u) * a.part_stride + 4u + slice * 4u),
                        value);
        }
    }
    total = WaveActiveSum(total);
    value = WaveActiveSum(value);
    if (lane == 0u) {
        store_f32x4_maybe_a16(a.out + uint64_t(head) * a.d_v + 4u * slice,
                              total > 0.0f ? value / total : float4(0.0f));
    }
}

// A subgroup merges a full set of partitions (up to 64 splits) for one slice of the output head.
void attention_reduce_slice(SplitKvReduceArgs a, uint head, uint slice, uint n_splits) {
    if (n_splits == 64u) { attention_reduce_slice_wide<2u>(a, head, slice); return; }
    if (n_splits == 32u) { attention_reduce_slice_wide<1u>(a, head, slice); return; }
    uint lane = WaveGetLaneIndex();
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
        acc = load_f32x4_maybe_a16(partial + 4u + channel) * weight;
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
    uint n_splits = step_word_or(a.indirect_entry, VELRI_VK_SDPA_IND_SPLITS_WORD, a.n_splits, a.partials);
    uint value_slices = step_word_or(a.indirect_entry, VELRI_VK_SDPA_IND_SLICES_WORD, a.value_slices, a.partials);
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
            acc = fma(a.partials[head_base + uint64_t(sp) * stride64 + 4u + uint64_t(tid)], w, acc);
        }
    }
    o_ptr[tid] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

// ============================================================================
// 3. Parameterized Grouped F16-KV Split-KV Decode (D in {64, 128, 256})
//    Shares every F16 KV load across `Heads` Q heads (2, 3, or 4) for any n_splits in 2..64.
// ============================================================================
groupshared float group_high[4][4], group_mass[4][4];
groupshared float4 group_value[4][4][32];

void update_group_d128<let Heads : uint, let Full : bool>(
    SplitKvArgs a, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    DenseRangeIter keys, uint base_off, uint count, float scale_log2,
    float4 q0[Heads], float4 q1[Heads], inout vector<float, Heads> high,
    inout vector<float, Heads> mass, inout float4 acc0[Heads], inout float4 acc1[Heads])
{
    uint lane = WaveGetLaneIndex(), wave = WaveGetWaveIndex();
    uint channel = lane & 15u, key = wave * 2u + (lane >> 4u);
    vector<float, Heads> scores[2], next = high;
    [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
        uint row = i * 8u + key;
        vector<float, Heads> score = 0.0f;
        if (Full || row < count) {
            uint kpos = keys.key_index(base_off + row);
            Ptr<uint4, Access.Read> src = Ptr<uint4, Access.Read>(k + uint64_t(kpos) * a.k_row_stride);
            uint4 packed = load_a16(src + channel);
            float4 k0 = float4(bit_cast<half4>(packed.xy));
            float4 k1 = float4(bit_cast<half4>(packed.zw));
            [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
                score[g] = dot(q0[g], k0) + dot(q1[g], k1);
            }
        }
        [ForceUnroll] for (uint mask = 8u; mask > 0u; mask >>= 1u) {
            score += WaveReadLaneAt(score, lane ^ mask);
        }
        scores[i] = (Full || row < count) ? (score * scale_log2) : vector<float, Heads>(kNegInf);
        next = max(next, scores[i]);
    }
    next = WaveActiveMax(next);
    vector<float, Heads> carry = select(mass > 0.0f, exp2(high - next), vector<float, Heads>(0.0f));
    high = next;
    mass *= carry;
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        acc0[g] *= carry[g];
        acc1[g] *= carry[g];
    }
    [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
        uint row = i * 8u + key;
        if (Full || row < count) {
            vector<float, Heads> weights = exp2(scores[i] - high);
            mass += weights;
            uint vpos = keys.key_index(base_off + row);
            Ptr<uint4, Access.Read> src = Ptr<uint4, Access.Read>(v + uint64_t(vpos) * a.v_row_stride);
            uint4 packed = load_a16(src + channel);
            float4 v0 = float4(bit_cast<half4>(packed.xy));
            float4 v1 = float4(bit_cast<half4>(packed.zw));
            [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
                acc0[g] = fma(float4(weights[g]), v0, acc0[g]);
                acc1[g] = fma(float4(weights[g]), v1, acc1[g]);
            }
        }
    }
}

void grouped_decode_d128<let Heads : uint>(
    SplitKvArgs a, uint group, uint split, uint n_splits, DenseRangeIter keys)
{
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

    uint channel = lane & 15u;
    float4 q0[Heads], q1[Heads], acc0[Heads], acc1[Heads];
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        Ptr<float4, Access.Read> q = Ptr<float4, Access.Read>(a.q + uint64_t(first_head + g) * 128u);
        q0[g] = load_a16(q + channel * 2u + 0u);
        q1[g] = load_a16(q + channel * 2u + 1u);
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }
    float scale_log2 = a.scale * kLog2E;
    uint base_off = begin;
    vector<float, Heads> high = kNegInf, mass = 0.0f;
    while (count >= 16u) {
        update_group_d128<Heads, true>(a, k, v, keys, base_off, 16u, scale_log2, q0, q1, high, mass, acc0, acc1);
        base_off += 16u; count -= 16u;
    }
    if (count != 0u) {
        update_group_d128<Heads, false>(a, k, v, keys, base_off, count, scale_log2, q0, q1, high, mass, acc0, acc1);
    }

    mass += WaveReadLaneAt(mass, lane ^ 16u);
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        acc0[g] += WaveReadLaneAt(acc0[g], lane ^ 16u);
        acc1[g] += WaveReadLaneAt(acc1[g], lane ^ 16u);
        if (lane == 0u) { group_high[g][wave] = high[g]; group_mass[g][wave] = mass[g]; }
        if (lane < 16u) {
            group_value[g][wave][2u * lane + 0u] = acc0[g];
            group_value[g][wave][2u * lane + 1u] = acc1[g];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave < Heads) {
        float largest = kNegInf, total = 0.0f;
        float4 value = 0.0f;
        [ForceUnroll] for (uint w = 0u; w < 4u; ++w) largest = max(largest, group_high[wave][w]);
        bool valid = !is_neg_inf(largest);
        [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
            float gm = group_mass[wave][w];
            float factor = (gm > 0.0f && valid) ? exp2(group_high[wave][w] - largest) : 0.0f;
            total += gm * factor;
            value = fma(float4(factor), group_value[wave][w][lane], value);
        }
        Ptr<float> dst = a.partials + (uint64_t(first_head + wave) * n_splits + split) * a.part_stride;
        if (lane == 0u) {
            dst[0] = valid ? (largest * kLn2) : kNegInfSentinel;
            dst[1] = total;
        }
        store_f32x4_maybe_a16(dst + 4u + lane * 4u, value);
    }
}

void update_group_tile<let Heads : uint, let D : uint, let Full : bool>(
    SplitKvArgs a, Ptr<CacheScalar, Access.Read> k, Ptr<CacheScalar, Access.Read> v,
    DenseRangeIter keys, uint base_off, uint count, float scale_log2,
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
        scores[i] = (Full || row < count) ? score * scale_log2 : vector<float, Heads>(kNegInf);
        next = max(next, scores[i]);
    }
    next = WaveActiveMax(next);
    vector<float, Heads> carry = select(mass > 0.0f, exp2(high - next), vector<float, Heads>(0.0f));
    high = next;
    mass *= carry;
    [ForceUnroll] for (uint g = 0u; g < Heads; ++g) {
        [ForceUnroll] for (uint j = 0u; j < 2u * kSlabs; ++j) acc[g][j] *= carry[g];
    }
    [ForceUnroll] for (uint i = 0u; i < 2u; ++i) {
        uint row = i * 16u + key;
        if (Full || row < count) {
            vector<float, Heads> weights = exp2(scores[i] - high);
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
    float scale_log2 = a.scale * kLog2E;
    vector<float, Heads> high = kNegInf, mass = 0.0f;
    while (count >= 32u) {
        update_group_tile<Heads, D, true>(a, k, v, keys, base_off, 32u, scale_log2, query, high, mass, acc);
        base_off += 32u; count -= 32u;
    }
    if (count != 0u) {
        update_group_tile<Heads, D, false>(a, k, v, keys, base_off, count, scale_log2, query, high, mass, acc);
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
            bool valid = !is_neg_inf(largest);
            [ForceUnroll] for (uint w = 0u; w < 4u; ++w) {
                float gm = group_mass[wave][w];
                float factor = (gm > 0.0f && valid) ? exp2(group_high[wave][w] - largest) : 0.0f;
                total += gm * factor;
                value += group_value[wave][w][lane] * factor;
            }
            Ptr<float> dst = a.partials + (uint64_t(first_head + wave) * n_splits + split) * a.part_stride;
            if (s == 0u && lane == 0u) {
                dst[0] = valid ? (largest * kLn2) : kNegInfSentinel;
                dst[1] = total;
            }
            store_f32x4_maybe_a16(dst + 4u + (s * 16u + lane) * 4u, value);
        }
        if (s + 1u < kSlabs) GroupMemoryBarrierWithGroupSync();
    }
}

void dispatch_grouped_dim<let D : uint>(SplitKvArgs a, uint3 gid, uint n_splits, DenseRangeIter keys) {
    if (a.group_heads == 3u) grouped_decode_partition<3u, D>(a, gid.x, gid.y, n_splits, keys);
    else if (a.group_heads == 2u) grouped_decode_partition<2u, D>(a, gid.x, gid.y, n_splits, keys);
    else grouped_decode_partition<4u, D>(a, gid.x, gid.y, n_splits, keys);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_attention_grouped_f32(uniform SplitKvArgs a, uint3 gid : SV_GroupID) {
    uint n_splits = step_word_or(a.indirect_entry, VELRI_VK_SDPA_IND_SPLITS_WORD, a.n_splits, a.q);
    if (gid.y >= n_splits) return;
    uint pos = cache_step_pos(a.step_params, a.kv_pos, a.k_cache);
    DenseRangeIter keys = make_dense_range_iter(pos, 0u, 1u, a.max_ctx, a.sliding_window, a.causal);
    if (a.d_k == 64u) dispatch_grouped_dim<64u>(a, gid, n_splits, keys);
    else if (a.d_k == 128u) {
        if (a.group_heads == 3u) grouped_decode_d128<3u>(a, gid.x, gid.y, n_splits, keys);
        else if (a.group_heads == 2u) {
            if (keys.len > 4096u) grouped_decode_partition<2u, 128u>(a, gid.x, gid.y, n_splits, keys);
            else grouped_decode_d128<2u>(a, gid.x, gid.y, n_splits, keys);
        }
        else grouped_decode_d128<4u>(a, gid.x, gid.y, n_splits, keys);
    }
    else grouped_decode_partition<2u, 256u>(a, gid.x, gid.y, n_splits, keys);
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
        if (lim > 16u && (eff_kv >= 2048u || (d.group_heads >= 2u && eff_kv >= 1024u) ||
                          (d.group_heads >= 4u && eff_kv >= 512u))) {
            target_wgs *= 2u;
        }
        if (lim > 16u && eff_kv < 1024u) lim = 16u;
        if (lim == 64u) {
            if (eff_kv >= 4096u) target_wgs *= 2u;
            else lim = 32u;
        }
        uint cand = (target_wgs + d.n_heads - 1u) / d.n_heads;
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

    uint base = r * VELRI_VK_SDPA_IND_ENTRY_UINTS;
    if (sp >= 2u) {
        uint g = max(d.group_heads, 1u);
        uint vs = (d.allow_reduce_slice != 0u && (d.d_v % 8u) == 0u)
                      ? (d.d_v / ((sp >= 32u) ? 4u : 8u))
                      : 0u;
        // split_cmd
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 0u] = d.n_heads / g;
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 1u] = sp;
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 2u] = 1u;
        // reduce_cmd
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 0u] = d.n_heads;
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 1u] = (vs > 0u) ? vs : 1u;
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 2u] = 1u;
        // single_cmd: disabled (0, 0, 0)
        a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 0u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 1u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 2u] = 0u;
        // runtime words
        a.entries[base + VELRI_VK_SDPA_IND_SPLITS_WORD] = sp;
        a.entries[base + VELRI_VK_SDPA_IND_SLICES_WORD] = vs;
        a.entries[base + VELRI_VK_SDPA_IND_GROUP_WORD] = g;
    } else {
        // split_cmd & reduce_cmd disabled (0, 0, 0)
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 0u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 1u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_SPLIT_UINTS + 2u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 0u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 1u] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_REDUCE_UINTS + 2u] = 0u;
        // single_cmd: can_slice_decode == 2 => GQA-2 4-slice
        if (d.can_slice_decode == 2u) {
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 0u] = d.n_heads / 2u;
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 1u] = 4u;
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 2u] = 1u;
        } else {
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 0u] = d.n_heads;
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 1u] = (d.can_slice_decode != 0u) ? 2u : 1u;
            a.entries[base + VELRI_VK_SDPA_IND_SINGLE_UINTS + 2u] = 1u;
        }
        // runtime words
        a.entries[base + VELRI_VK_SDPA_IND_SPLITS_WORD] = 1u;
        a.entries[base + VELRI_VK_SDPA_IND_SLICES_WORD] = 0u;
        a.entries[base + VELRI_VK_SDPA_IND_GROUP_WORD] = 1u;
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
