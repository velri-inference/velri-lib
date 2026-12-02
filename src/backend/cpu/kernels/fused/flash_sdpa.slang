// Optional fused CPU Flash SDPA kernel for VELRI_REGION_SDPA lowering.
// Unified Online-Softmax Scaled Dot-Product Attention (MHA / GQA / MQA / wide latent / MLA,
// d_k & d_v up to 2048, compile-time IKeyIter).
module flash_sdpa;

import numeric;
import activations;
import key_iter;
import linear;

void attention_online_core_cpu<let MAX_DK : uint, let MAX_DV : uint,
                               TIter : IKeyIter, TKV : IElement, let PARTIAL : bool = false>(
    Ptr<float, Access.Read> q_ptr,
    Ptr<TKV.Storage, Access.Read> k_head, uint64_t krs64,
    Ptr<TKV.Storage, Access.Read> v_head, uint64_t vrs64,
    Ptr<float> o_ptr,
    uint d_k, uint d_v, float scale, TIter iter)
{
    uint n_keys = iter.count();
    if (n_keys == 0u) {
        for (uint d = 0u; d < d_v; ++d) {
            o_ptr[d] = 0.0f;
        }
        if (PARTIAL) {
            o_ptr[d_v] = kNegInfSentinel;
            o_ptr[d_v + 1u] = 0.0f;
        }
        return;
    }

    // Direct array indexing (never take &qv[0] as Ptr) so Slang DSE preserves stores.
    float qv[MAX_DK];
    float acc[MAX_DV];
    float scores[16];
    float probs[16];

    for (uint d = 0u; d < d_k; ++d) {
        qv[d] = q_ptr[d];
    }
    for (uint d = 0u; d < d_v; ++d) {
        acc[d] = 0.0f;
    }

    // Finite sentinel (never -INFINITY).
    float m = kNegInfSentinel;
    float l = 0.0f;

    // Block-16 tiled online softmax (B_k = 16): amortizes acc rescaling across 16 keys
    // and vectorizes fast_expf cleanly across 16 AVX-512 lanes.
    uint pos = 0u;
    while (pos < n_keys) {
        uint bk = min(16u, n_keys - pos);

        // 1. Compute up to 16 QK^T scores (4-way key-unrolled dot products reusing qv) & blk_max.
        float blk_max = kNegInfSentinel;
        uint kj = 0u;
        for (; kj + 4u <= bk; kj += 4u) {
            Ptr<TKV.Storage, Access.Read> k0 = k_head + uint64_t(iter.key_index(pos + kj + 0u)) * krs64;
            Ptr<TKV.Storage, Access.Read> k1 = k_head + uint64_t(iter.key_index(pos + kj + 1u)) * krs64;
            Ptr<TKV.Storage, Access.Read> k2 = k_head + uint64_t(iter.key_index(pos + kj + 2u)) * krs64;
            Ptr<TKV.Storage, Access.Read> k3 = k_head + uint64_t(iter.key_index(pos + kj + 3u)) * krs64;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint d = 0u; d < d_k; ++d) {
                float qd = qv[d];
                d0 += qd * TKV::toF32(k0[d]);
                d1 += qd * TKV::toF32(k1[d]);
                d2 += qd * TKV::toF32(k2[d]);
                d3 += qd * TKV::toF32(k3[d]);
            }
            float s0 = d0 * scale;
            float s1 = d1 * scale;
            float s2 = d2 * scale;
            float s3 = d3 * scale;
            scores[kj + 0u] = s0;
            scores[kj + 1u] = s1;
            scores[kj + 2u] = s2;
            scores[kj + 3u] = s3;
            float m01 = select(s0 > s1, s0, s1);
            float m23 = select(s2 > s3, s2, s3);
            float m0123 = select(m01 > m23, m01, m23);
            blk_max = select(m0123 > blk_max, m0123, blk_max);
        }
        for (; kj < bk; ++kj) {
            Ptr<TKV.Storage, Access.Read> k_row = k_head + uint64_t(iter.key_index(pos + kj)) * krs64;
            float dot = 0.0f;
            for (uint d = 0u; d < d_k; ++d) {
                dot += qv[d] * TKV::toF32(k_row[d]);
            }
            float s = dot * scale;
            scores[kj] = s;
            blk_max = select(s > blk_max, s, blk_max);
        }

        // 2. Block-wide running maximum.
        float m_new = select(blk_max > m, blk_max, m);

        // 3. Rescale existing accumulator ONCE for the entire block of up to 16 keys.
        if (l > 0.0f && m_new > m) {
            float alpha = fast_expf(m - m_new);
            l *= alpha;
            for (uint d = 0u; d < d_v; ++d) {
                acc[d] *= alpha;
            }
        }

        // 4. Vectorizable fast_expf across 16 AVX-512 lanes + 4-way unrolled V accumulation.
        float blk_l = 0.0f;
        if (bk == 16u) {
            for (uint j = 0u; j < 16u; ++j) {
                float p = fast_expf(scores[j] - m_new);
                probs[j] = p;
                blk_l += p;
            }
        } else {
            for (uint j = 0u; j < bk; ++j) {
                float p = fast_expf(scores[j] - m_new);
                probs[j] = p;
                blk_l += p;
            }
        }
        l += blk_l;

        uint vj = 0u;
        for (; vj + 4u <= bk; vj += 4u) {
            float p0 = probs[vj + 0u];
            float p1 = probs[vj + 1u];
            float p2 = probs[vj + 2u];
            float p3 = probs[vj + 3u];
            Ptr<TKV.Storage, Access.Read> v0 = v_head + uint64_t(iter.key_index(pos + vj + 0u)) * vrs64;
            Ptr<TKV.Storage, Access.Read> v1 = v_head + uint64_t(iter.key_index(pos + vj + 1u)) * vrs64;
            Ptr<TKV.Storage, Access.Read> v2 = v_head + uint64_t(iter.key_index(pos + vj + 2u)) * vrs64;
            Ptr<TKV.Storage, Access.Read> v3 = v_head + uint64_t(iter.key_index(pos + vj + 3u)) * vrs64;
            for (uint d = 0u; d < d_v; ++d) {
                float a = acc[d];
                a += p0 * TKV::toF32(v0[d]);
                a += p1 * TKV::toF32(v1[d]);
                a += p2 * TKV::toF32(v2[d]);
                a += p3 * TKV::toF32(v3[d]);
                acc[d] = a;
            }
        }
        for (; vj < bk; ++vj) {
            float pj = probs[vj];
            Ptr<TKV.Storage, Access.Read> v_row = v_head + uint64_t(iter.key_index(pos + vj)) * vrs64;
            for (uint d = 0u; d < d_v; ++d) {
                acc[d] += pj * TKV::toF32(v_row[d]);
            }
        }

        m = m_new;
        pos += bk;
    }

    if (PARTIAL) {
        for (uint d = 0u; d < d_v; ++d) {
            o_ptr[d] = acc[d];
        }
        o_ptr[d_v] = m;
        o_ptr[d_v + 1u] = l;
    } else {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint d = 0u; d < d_v; ++d) {
            o_ptr[d] = acc[d] * inv_l;
        }
    }
}

float softmax_tile_row_cpu(
    float scores[32], out float probs[32], uint bk,
    uint pos, uint r_start, uint r_len, bool interior,
    inout float m, inout float l)
{
    if (interior) {
        float blk_max = kNegInfSentinel;
        if (bk == 32u) {
            for (uint j = 0u; j < 32u; ++j) {
                float s = scores[j];
                blk_max = select(s > blk_max, s, blk_max);
            }
        } else {
            for (uint j = 0u; j < bk; ++j) {
                float s = scores[j];
                blk_max = select(s > blk_max, s, blk_max);
            }
        }
        float m_new = select(blk_max > m, blk_max, m);
        float alpha = (l > 0.0f && m_new > m) ? fast_expf(m - m_new) : 1.0f;
        l *= alpha;
        float blk_l = 0.0f;
        if (bk == 32u) {
            for (uint j = 0u; j < 32u; ++j) {
                float p = fast_expf(scores[j] - m_new);
                probs[j] = p;
                blk_l += p;
            }
        } else {
            for (uint j = 0u; j < bk; ++j) {
                float p = fast_expf(scores[j] - m_new);
                probs[j] = p;
                blk_l += p;
            }
        }
        l += blk_l;
        m = m_new;
        return alpha;
    }

    uint r_end = r_start + r_len;
    float blk_max = kNegInfSentinel;
    bool any_vis = false;
    for (uint j = 0u; j < bk; ++j) {
        uint key = pos + j;
        if (key >= r_start && key < r_end) {
            float s = scores[j];
            blk_max = select(s > blk_max, s, blk_max);
            any_vis = true;
        }
    }
    if (!any_vis) {
        for (uint j = 0u; j < bk; ++j) probs[j] = 0.0f;
        return 1.0f;
    }
    float m_new = select(blk_max > m, blk_max, m);
    float alpha = (l > 0.0f && m_new > m) ? fast_expf(m - m_new) : 1.0f;
    l *= alpha;
    float blk_l = 0.0f;
    for (uint j = 0u; j < bk; ++j) {
        uint key = pos + j;
        float p = (key >= r_start && key < r_end) ? fast_expf(scores[j] - m_new) : 0.0f;
        probs[j] = p;
        blk_l += p;
    }
    l += blk_l;
    m = m_new;
    return alpha;
}

// Q-tiled (MR=4, BK=32) online Flash SDPA microkernel for head_dim == 64.
// Reuses every K and V vector across 4 query rows and holds all 4x64 outputs in 16 ZMM regs.
void attention_online_q4_fixed<let DK : uint, let DV : uint, TKV : IElement>(
    Ptr<float, Access.Read> q0_ptr, Ptr<float, Access.Read> q1_ptr,
    Ptr<float, Access.Read> q2_ptr, Ptr<float, Access.Read> q3_ptr,
    Ptr<TKV.Storage, Access.Read> k_head, uint64_t krs64,
    Ptr<TKV.Storage, Access.Read> v_head, uint64_t vrs64,
    Ptr<float> o0_ptr, Ptr<float> o1_ptr, Ptr<float> o2_ptr, Ptr<float> o3_ptr,
    float scale, DenseRangeIter r0, DenseRangeIter r1, DenseRangeIter r2, DenseRangeIter r3)
{
    uint start_all = r0.start;
    uint end_all = r3.start + r3.len;
    if (start_all >= end_all) {
        for (uint d = 0u; d < DV; ++d) {
            o0_ptr[d] = 0.0f; o1_ptr[d] = 0.0f; o2_ptr[d] = 0.0f; o3_ptr[d] = 0.0f;
        }
        return;
    }
    uint common_start = r3.start;
    uint common_end = r0.start + r0.len;

    float q0[DK], q1[DK], q2[DK], q3[DK];
    float acc0[DV], acc1[DV], acc2[DV], acc3[DV];
    for (uint d = 0u; d < DK; ++d) {
        q0[d] = q0_ptr[d]; q1[d] = q1_ptr[d]; q2[d] = q2_ptr[d]; q3[d] = q3_ptr[d];
    }
    for (uint d = 0u; d < DV; ++d) {
        acc0[d] = 0.0f; acc1[d] = 0.0f; acc2[d] = 0.0f; acc3[d] = 0.0f;
    }

    float m0 = kNegInfSentinel, m1 = kNegInfSentinel, m2 = kNegInfSentinel, m3 = kNegInfSentinel;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float s0[32], s1[32], s2[32], s3[32];
    float p0[32], p1[32], p2[32], p3[32];

    for (uint pos = start_all; pos < end_all;) {
        uint bk = min(32u, end_all - pos);
        uint kj = 0u;
        // 2-key unroll: 16 Q ZMMs + 8 dot ZMMs + 2 K ZMMs = 26 <= 32 ZMMs (zero stack spills).
        for (; kj + 2u <= bk; kj += 2u) {
            Ptr<TKV.Storage, Access.Read> k0 = k_head + uint64_t(pos + kj + 0u) * krs64;
            Ptr<TKV.Storage, Access.Read> k1 = k_head + uint64_t(pos + kj + 1u) * krs64;
            float d00 = 0.0f, d01 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f;
            float d30 = 0.0f, d31 = 0.0f;
            for (uint d = 0u; d < DK; ++d) {
                float qa = q0[d], qb = q1[d], qc = q2[d], qd = q3[d];
                float ka = TKV::toF32(k0[d]), kb = TKV::toF32(k1[d]);
                d00 += qa * ka; d01 += qa * kb;
                d10 += qb * ka; d11 += qb * kb;
                d20 += qc * ka; d21 += qc * kb;
                d30 += qd * ka; d31 += qd * kb;
            }
            s0[kj + 0u] = d00 * scale; s0[kj + 1u] = d01 * scale;
            s1[kj + 0u] = d10 * scale; s1[kj + 1u] = d11 * scale;
            s2[kj + 0u] = d20 * scale; s2[kj + 1u] = d21 * scale;
            s3[kj + 0u] = d30 * scale; s3[kj + 1u] = d31 * scale;
        }
        for (; kj < bk; ++kj) {
            Ptr<TKV.Storage, Access.Read> kk = k_head + uint64_t(pos + kj) * krs64;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint d = 0u; d < DK; ++d) {
                float kv = TKV::toF32(kk[d]);
                d0 += q0[d] * kv; d1 += q1[d] * kv; d2 += q2[d] * kv; d3 += q3[d] * kv;
            }
            s0[kj] = d0 * scale; s1[kj] = d1 * scale; s2[kj] = d2 * scale; s3[kj] = d3 * scale;
        }

        bool interior = (pos >= common_start) && (pos + bk <= common_end);
        float a0 = softmax_tile_row_cpu(s0, p0, bk, pos, r0.start, r0.len, interior, m0, l0);
        float a1 = softmax_tile_row_cpu(s1, p1, bk, pos, r1.start, r1.len, interior, m1, l1);
        float a2 = softmax_tile_row_cpu(s2, p2, bk, pos, r2.start, r2.len, interior, m2, l2);
        float a3 = softmax_tile_row_cpu(s3, p3, bk, pos, r3.start, r3.len, interior, m3, l3);
        if (a0 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc0[d] *= a0; }
        if (a1 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc1[d] *= a1; }
        if (a2 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc2[d] *= a2; }
        if (a3 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc3[d] *= a3; }

        uint vj = 0u;
        for (; vj + 2u <= bk; vj += 2u) {
            float w0a = p0[vj + 0u], w1a = p1[vj + 0u], w2a = p2[vj + 0u], w3a = p3[vj + 0u];
            float w0b = p0[vj + 1u], w1b = p1[vj + 1u], w2b = p2[vj + 1u], w3b = p3[vj + 1u];
            Ptr<TKV.Storage, Access.Read> va = v_head + uint64_t(pos + vj + 0u) * vrs64;
            Ptr<TKV.Storage, Access.Read> vb = v_head + uint64_t(pos + vj + 1u) * vrs64;
            for (uint d = 0u; d < DV; ++d) {
                float vda = TKV::toF32(va[d]);
                float vdb = TKV::toF32(vb[d]);
                acc0[d] += w0a * vda + w0b * vdb;
                acc1[d] += w1a * vda + w1b * vdb;
                acc2[d] += w2a * vda + w2b * vdb;
                acc3[d] += w3a * vda + w3b * vdb;
            }
        }
        for (; vj < bk; ++vj) {
            float w0 = p0[vj], w1 = p1[vj], w2 = p2[vj], w3 = p3[vj];
            Ptr<TKV.Storage, Access.Read> vrow = v_head + uint64_t(pos + vj) * vrs64;
            for (uint d = 0u; d < DV; ++d) {
                float vd = TKV::toF32(vrow[d]);
                acc0[d] += w0 * vd;
                acc1[d] += w1 * vd;
                acc2[d] += w2 * vd;
                acc3[d] += w3 * vd;
            }
        }
        pos += bk;
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float inv2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
    float inv3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
    for (uint d = 0u; d < DV; ++d) {
        o0_ptr[d] = acc0[d] * inv0;
        o1_ptr[d] = acc1[d] * inv1;
        o2_ptr[d] = acc2[d] * inv2;
        o3_ptr[d] = acc3[d] * inv3;
    }
}

// Q-tiled (MR=2, BK=32) online Flash SDPA microkernel for head_dim == 128 (2x128 = 16 ZMM regs).
void attention_online_q2_fixed<let DK : uint, let DV : uint, TKV : IElement>(
    Ptr<float, Access.Read> q0_ptr, Ptr<float, Access.Read> q1_ptr,
    Ptr<TKV.Storage, Access.Read> k_head, uint64_t krs64,
    Ptr<TKV.Storage, Access.Read> v_head, uint64_t vrs64,
    Ptr<float> o0_ptr, Ptr<float> o1_ptr,
    float scale, DenseRangeIter r0, DenseRangeIter r1)
{
    uint start_all = r0.start;
    uint end_all = r1.start + r1.len;
    if (start_all >= end_all) {
        for (uint d = 0u; d < DV; ++d) { o0_ptr[d] = 0.0f; o1_ptr[d] = 0.0f; }
        return;
    }
    uint common_start = r1.start;
    uint common_end = r0.start + r0.len;

    float q0[DK], q1[DK];
    float acc0[DV], acc1[DV];
    for (uint d = 0u; d < DK; ++d) { q0[d] = q0_ptr[d]; q1[d] = q1_ptr[d]; }
    for (uint d = 0u; d < DV; ++d) { acc0[d] = 0.0f; acc1[d] = 0.0f; }

    float m0 = kNegInfSentinel, m1 = kNegInfSentinel;
    float l0 = 0.0f, l1 = 0.0f;
    float s0[32], s1[32], p0[32], p1[32];

    for (uint pos = start_all; pos < end_all;) {
        uint bk = min(32u, end_all - pos);
        uint kj = 0u;
        for (; kj + 4u <= bk; kj += 4u) {
            Ptr<TKV.Storage, Access.Read> k0 = k_head + uint64_t(pos + kj + 0u) * krs64;
            Ptr<TKV.Storage, Access.Read> k1 = k_head + uint64_t(pos + kj + 1u) * krs64;
            Ptr<TKV.Storage, Access.Read> k2 = k_head + uint64_t(pos + kj + 2u) * krs64;
            Ptr<TKV.Storage, Access.Read> k3 = k_head + uint64_t(pos + kj + 3u) * krs64;
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            for (uint d = 0u; d < DK; ++d) {
                float qa = q0[d], qb = q1[d];
                float ka = TKV::toF32(k0[d]), kb = TKV::toF32(k1[d]);
                float kc = TKV::toF32(k2[d]), kd = TKV::toF32(k3[d]);
                d00 += qa * ka; d01 += qa * kb; d02 += qa * kc; d03 += qa * kd;
                d10 += qb * ka; d11 += qb * kb; d12 += qb * kc; d13 += qb * kd;
            }
            s0[kj + 0u] = d00 * scale; s0[kj + 1u] = d01 * scale; s0[kj + 2u] = d02 * scale; s0[kj + 3u] = d03 * scale;
            s1[kj + 0u] = d10 * scale; s1[kj + 1u] = d11 * scale; s1[kj + 2u] = d12 * scale; s1[kj + 3u] = d13 * scale;
        }
        for (; kj < bk; ++kj) {
            Ptr<TKV.Storage, Access.Read> kk = k_head + uint64_t(pos + kj) * krs64;
            float d0 = 0.0f, d1 = 0.0f;
            for (uint d = 0u; d < DK; ++d) {
                float kv = TKV::toF32(kk[d]);
                d0 += q0[d] * kv; d1 += q1[d] * kv;
            }
            s0[kj] = d0 * scale; s1[kj] = d1 * scale;
        }

        bool interior = (pos >= common_start) && (pos + bk <= common_end);
        float a0 = softmax_tile_row_cpu(s0, p0, bk, pos, r0.start, r0.len, interior, m0, l0);
        float a1 = softmax_tile_row_cpu(s1, p1, bk, pos, r1.start, r1.len, interior, m1, l1);
        if (a0 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc0[d] *= a0; }
        if (a1 != 1.0f) { for (uint d = 0u; d < DV; ++d) acc1[d] *= a1; }

        for (uint j = 0u; j < bk; ++j) {
            float w0 = p0[j], w1 = p1[j];
            Ptr<TKV.Storage, Access.Read> vj = v_head + uint64_t(pos + j) * vrs64;
            for (uint d = 0u; d < DV; ++d) {
                float vd = TKV::toF32(vj[d]);
                acc0[d] += w0 * vd;
                acc1[d] += w1 * vd;
            }
        }
        pos += bk;
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    for (uint d = 0u; d < DV; ++d) {
        o0_ptr[d] = acc0[d] * inv0;
        o1_ptr[d] = acc1[d] * inv1;
    }
}

[ForceInline] float softmax_inplace_interior(
    Ptr<float> sp, uint count, float scale, inout float m, inout float l)
{
    float blk_max = kNegInfSentinel;
    for (uint j = 0u; j < count; ++j) {
        float s = sp[j] * scale;
        blk_max = select(s > blk_max, s, blk_max);
    }
    float m_new = select(blk_max > m, blk_max, m);
    float alpha = (l > 0.0f && m_new > m) ? fast_expf(m - m_new) : 1.0f;
    l *= alpha;
    float blk_l = 0.0f;
    for (uint j = 0u; j < count; ++j) {
        float p = fast_expf(sp[j] * scale - m_new);
        sp[j] = p;
        blk_l += p;
    }
    l += blk_l;
    m = m_new;
    return alpha;
}

[ForceInline] float softmax_tile_row_inplace_cpu<let BK : uint>(
    Ptr<float> sp, uint bk, float scale,
    uint pos, uint r_start, uint r_len, bool interior,
    inout float m, inout float l)
{
    if (interior) {
        return (bk == BK) ? softmax_inplace_interior(sp, BK, scale, m, l)
                          : softmax_inplace_interior(sp, bk, scale, m, l);
    }

    uint r_end = r_start + r_len;
    float blk_max = kNegInfSentinel;
    bool any_vis = false;
    for (uint j = 0u; j < bk; ++j) {
        uint key = pos + j;
        if (key >= r_start && key < r_end) {
            float s = sp[j] * scale;
            blk_max = select(s > blk_max, s, blk_max);
            any_vis = true;
        }
    }
    if (!any_vis) {
        for (uint j = 0u; j < bk; ++j) sp[j] = 0.0f;
        return 1.0f;
    }
    float m_new = select(blk_max > m, blk_max, m);
    float alpha = (l > 0.0f && m_new > m) ? fast_expf(m - m_new) : 1.0f;
    l *= alpha;
    float blk_l = 0.0f;
    for (uint j = 0u; j < bk; ++j) {
        uint key = pos + j;
        float p = (key >= r_start && key < r_end) ? fast_expf(sp[j] * scale - m_new) : 0.0f;
        sp[j] = p;
        blk_l += p;
    }
    l += blk_l;
    m = m_new;
    return alpha;
}

[ForceInline] void attn_run_gemm_rows<let QT : uint, let NR : int, let ZERO_INIT : bool>(
    Ptr<float, Access.Read> a, uint lda, Ptr<float, Access.Read> b,
    Ptr<float, Access.Read> c_src, uint lds, Ptr<float> c_dst, uint ldd, uint kc)
{
    if (QT == 32u) {
        // 4 x 6 + 2 x 4 = 32 queries (6-row microkernel maximizes B reuse in 24 ZMMs).
        [ForceUnroll] for (uint rb = 0u; rb < 24u; rb += 6u) {
            gemm_mk_f32<6, NR, ZERO_INIT>(
                a + rb * lda, lda, b, c_src + rb * lds, lds, c_dst + rb * ldd, ldd, kc);
        }
        [ForceUnroll] for (uint rb = 24u; rb < 32u; rb += 4u) {
            gemm_mk_f32<4, NR, ZERO_INIT>(
                a + rb * lda, lda, b, c_src + rb * lds, lds, c_dst + rb * ldd, ldd, kc);
        }
    } else {
        [ForceUnroll] for (uint rb = 0u; rb < QT; rb += 4u) {
            gemm_mk_f32<4, NR, ZERO_INIT>(
                a + rb * lda, lda, b, c_src + rb * lds, lds, c_dst + rb * ldd, ldd, kc);
        }
    }
}

// BLIS-GEMM online Flash SDPA microkernel (QT = 32 on AVX-512 D=64, 16 on D=128 / AVX2).
// Reuses linear.slang's pack_b_f32 + gemm_mk_f32 (zero gathers/scatters, zero horizontal
// dot reductions, direct zero-copy PV on contiguous F32 V when DV == 64 on AVX-512).
void attention_online_gemm_fixed<let DK : uint, let DV : uint, let BK : uint, let QT : uint,
                                 TKV : IElement>(
    Ptr<float, Access.Read> q_base, uint64_t qs64,
    Ptr<TKV.Storage, Access.Read> k_head, uint64_t krs64,
    Ptr<TKV.Storage, Access.Read> v_head, uint64_t vrs64,
    Ptr<float> o_base, uint64_t os64,
    float scale, uint kv_pos, uint t0, uint active_t, uint sliding_window, uint causal)
{
    uint r_start[QT];
    uint r_len[QT];
    uint start_all = 0xFFFFFFFFu;
    uint end_all = 0u;
    uint common_start = 0u;
    uint common_end = 0xFFFFFFFFu;
    for (uint q = 0u; q < QT; ++q) {
        DenseRangeIter it =
            make_dense_range_iter(kv_pos, t0 + q, active_t, 0xFFFFFFFFu, sliding_window, causal);
        uint rs = it.start;
        uint re = it.start + it.len;
        r_start[q] = rs;
        r_len[q] = it.len;
        if (it.len > 0u) {
            if (rs < start_all) start_all = rs;
            if (re > end_all) end_all = re;
        }
        if (rs > common_start) common_start = rs;
        if (re < common_end) common_end = re;
    }
    if (start_all >= end_all) {
        for (uint q = 0u; q < QT; ++q) {
            Ptr<float> op = o_base + uint64_t(q) * os64;
            for (uint d = 0u; d < DV; ++d) op[d] = 0.0f;
        }
        return;
    }

    // Copy QT Q rows into contiguous L1D buffer; reuse one sp[QT * BK] buffer in-place for
    // scores -> probs so QT=32, BK=64 stays within 40 KiB (< 48 KiB L1D).
    float q_buf[QT * DK];
    float4 kt4[DK * (BK / 4u)];
    float sp[QT * BK];
    float acc[QT * DV];
    q_buf[0] = 0.0f; kt4[0] = float4(0.0f); sp[0] = 0.0f; acc[0] = 0.0f;

    Ptr<float> q_wr = &q_buf[0];
    Ptr<float, Access.Read> q_rd = Ptr<float, Access.Read>(&q_buf[0]);
    Ptr<float> kt_wr = Ptr<float>(&kt4[0]);
    Ptr<float, Access.Read> kt_rd = Ptr<float, Access.Read>(&kt4[0]);
    Ptr<float> sp_wr = &sp[0];
    Ptr<float, Access.Read> sp_rd = Ptr<float, Access.Read>(&sp[0]);
    Ptr<float> acc_wr = &acc[0];
    Ptr<float, Access.Read> acc_rd = Ptr<float, Access.Read>(&acc[0]);

    for (uint q = 0u; q < QT; ++q) {
        Ptr<float, Access.Read> qp = q_base + uint64_t(q) * qs64;
        Ptr<float> dst = q_wr + q * DK;
        for (uint d = 0u; d < DK; ++d) dst[d] = qp[d];
    }

    float m[QT];
    float l[QT];
    for (uint q = 0u; q < QT; ++q) {
        m[q] = kNegInfSentinel;
        l[q] = 0.0f;
    }

    static const uint kPvNr = (BK >= 32u) ? 64u : 16u;
    bool direct_v = TKV.kIsNativeF32 && (BK >= 32u) && (DV == 64u) && (vrs64 == 64ULL);

    for (uint pos = start_all; pos < end_all;) {
        uint bk = min(BK, end_all - pos);
        bool first_tile = (pos == start_all);

        // 1. Pack K[pos..pos+bk) into kt4[DK x BK] and compute S[QT x BK] = Q[QT x DK] * kt.
        pack_b_f32<TKV, int(BK), false>(k_head, uint(krs64), pos, bk, 0u, DK, &kt4[0], false);
        attn_run_gemm_rows<QT, int(BK), true>(
            q_rd, DK, kt_rd, sp_rd, BK, sp_wr, BK, DK);

        // 2. Online softmax per query row (in-place scores -> probs, vectorized across BK lanes).
        bool interior = (pos >= common_start) && (pos + bk <= common_end);
        for (uint r = 0u; r < QT; ++r) {
            float alpha = softmax_tile_row_inplace_cpu<BK>(
                sp_wr + r * BK, bk, scale,
                pos, r_start[r], r_len[r], interior, m[r], l[r]);
            if (!first_tile && alpha != 1.0f) {
                Ptr<float> ar = acc_wr + r * DV;
                for (uint d = 0u; d < DV; ++d) ar[d] *= alpha;
            }
        }

        // 3. PV: acc[QT x DV] += probs[QT x bk] * V[pos..pos+bk, 0..DV).
        if (direct_v) {
            Ptr<float, Access.Read> vp = Ptr<float, Access.Read>(v_head) + uint64_t(pos) * vrs64;
            if (first_tile) {
                attn_run_gemm_rows<QT, 64, true>(sp_rd, BK, vp, acc_rd, DV, acc_wr, DV, bk);
            } else {
                attn_run_gemm_rows<QT, 64, false>(sp_rd, BK, vp, acc_rd, DV, acc_wr, DV, bk);
            }
        } else {
            for (uint d0 = 0u; d0 < DV; d0 += kPvNr) {
                for (uint j = 0u; j < bk; ++j) {
                    Ptr<TKV.Storage, Access.Read> vj = v_head + uint64_t(pos + j) * vrs64 + d0;
                    Ptr<float> vt = kt_wr + j * kPvNr;
                    for (uint d = 0u; d < kPvNr; ++d) vt[d] = TKV::toF32(vj[d]);
                }
                if (first_tile) {
                    attn_run_gemm_rows<QT, int(kPvNr), true>(
                        sp_rd, BK, kt_rd, acc_rd + d0, DV, acc_wr + d0, DV, bk);
                } else {
                    attn_run_gemm_rows<QT, int(kPvNr), false>(
                        sp_rd, BK, kt_rd, acc_rd + d0, DV, acc_wr + d0, DV, bk);
                }
            }
        }
        pos += bk;
    }

    for (uint q = 0u; q < QT; ++q) {
        float inv = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;
        Ptr<float, Access.Read> ar = acc_rd + q * DV;
        Ptr<float> op = o_base + uint64_t(q) * os64;
        for (uint d = 0u; d < DV; ++d) {
            op[d] = ar[d] * inv;
        }
    }
}

public void attention_rows_cpu_impl<let MAX_DK : uint, let MAX_DV : uint,
                                    TKV : IElement = ElemF32, let BK : uint = 32u>(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<TKV.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<TKV.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal_flags, uint cache_cap)
{
    if (d_k == 0u || d_k > MAX_DK || d_v == 0u || d_v > MAX_DV ||
        n_heads == 0u || n_kv_heads == 0u || active_t == 0u) {
        return;
    }

    uint causal_bit = causal_flags & 1u;
    bool ring_wrapped = ((causal_flags & 2u) != 0u) && (cache_cap > 0u) &&
                        (uint64_t(kv_pos) + uint64_t(active_t) > uint64_t(cache_cap));
    uint iter_cap = ((causal_flags & 2u) != 0u) ? cache_cap : 0xFFFFFFFFu;
    uint heads_per_kv = n_heads / n_kv_heads;
    uint64_t qs64 = uint64_t(q_stride);
    uint64_t os64 = uint64_t(o_stride);
    uint64_t khs64 = uint64_t(k_head_stride);
    uint64_t krs64 = uint64_t(k_row_stride);
    uint64_t vhs64 = uint64_t(v_head_stride);
    uint64_t vrs64 = uint64_t(v_row_stride);
    uint64_t dk64 = uint64_t(d_k);
    uint64_t dv64 = uint64_t(d_v);

    // Head-major work partitioning (w = h * active_t + t) balances causal triangular work
    // evenly across threads and keeps one KV head resident in each core's private L2 cache.
    uint w = w0;
    while (w < w1) {
        uint h = w / active_t;
        uint t_lo = w - h * active_t;
        uint count = min(active_t - t_lo, w1 - w);
        uint t_hi = t_lo + count;
        uint kvh = h / heads_per_kv;

        Ptr<TKV.Storage, Access.Read> k_head = k_cache + uint64_t(kvh) * khs64;
        Ptr<TKV.Storage, Access.Read> v_head = v_cache + uint64_t(kvh) * vhs64;
        uint64_t q_h_off = uint64_t(h) * dk64;
        uint64_t o_h_off = uint64_t(h) * dv64;

        uint t = t_lo;
        if (!ring_wrapped && MAX_DK == 256u && d_k == 64u && d_v == 64u) {
            if (BK >= 32u) {
                for (; t_hi - t >= 32u; t += 32u) {
                    attention_online_gemm_fixed<64u, 64u, BK, 32u, TKV>(
                        q + uint64_t(t) * qs64 + q_h_off, qs64,
                        k_head, krs64, v_head, vrs64,
                        out + uint64_t(t) * os64 + o_h_off, os64,
                        scale, kv_pos, t, active_t, sliding_window, causal_bit);
                }
                for (; t_hi - t >= 16u; t += 16u) {
                    attention_online_gemm_fixed<64u, 64u, BK, 16u, TKV>(
                        q + uint64_t(t) * qs64 + q_h_off, qs64,
                        k_head, krs64, v_head, vrs64,
                        out + uint64_t(t) * os64 + o_h_off, os64,
                        scale, kv_pos, t, active_t, sliding_window, causal_bit);
                }
            }
            for (; t_hi - t >= 4u; t += 4u) {
                DenseRangeIter r0 = make_dense_range_iter(kv_pos, t + 0u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                DenseRangeIter r1 = make_dense_range_iter(kv_pos, t + 1u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                DenseRangeIter r2 = make_dense_range_iter(kv_pos, t + 2u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                DenseRangeIter r3 = make_dense_range_iter(kv_pos, t + 3u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                attention_online_q4_fixed<64u, 64u, TKV>(
                    q + uint64_t(t + 0u) * qs64 + q_h_off,
                    q + uint64_t(t + 1u) * qs64 + q_h_off,
                    q + uint64_t(t + 2u) * qs64 + q_h_off,
                    q + uint64_t(t + 3u) * qs64 + q_h_off,
                    k_head, krs64, v_head, vrs64,
                    out + uint64_t(t + 0u) * os64 + o_h_off,
                    out + uint64_t(t + 1u) * os64 + o_h_off,
                    out + uint64_t(t + 2u) * os64 + o_h_off,
                    out + uint64_t(t + 3u) * os64 + o_h_off,
                    scale, r0, r1, r2, r3);
            }
        } else if (!ring_wrapped && MAX_DK == 256u && d_k == 128u && d_v == 128u) {
            if (BK >= 32u) {
                static const uint kBk128 = (BK >= 32u) ? 32u : BK;
                for (; t_hi - t >= 16u; t += 16u) {
                    attention_online_gemm_fixed<128u, 128u, kBk128, 16u, TKV>(
                        q + uint64_t(t) * qs64 + q_h_off, qs64,
                        k_head, krs64, v_head, vrs64,
                        out + uint64_t(t) * os64 + o_h_off, os64,
                        scale, kv_pos, t, active_t, sliding_window, causal_bit);
                }
            }
            for (; t_hi - t >= 2u; t += 2u) {
                DenseRangeIter r0 = make_dense_range_iter(kv_pos, t + 0u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                DenseRangeIter r1 = make_dense_range_iter(kv_pos, t + 1u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                attention_online_q2_fixed<128u, 128u, TKV>(
                    q + uint64_t(t + 0u) * qs64 + q_h_off,
                    q + uint64_t(t + 1u) * qs64 + q_h_off,
                    k_head, krs64, v_head, vrs64,
                    out + uint64_t(t + 0u) * os64 + o_h_off,
                    out + uint64_t(t + 1u) * os64 + o_h_off,
                    scale, r0, r1);
            }
        } else if (!ring_wrapped && MAX_DK == 256u && d_k == 256u && d_v == 256u) {
            if (BK >= 32u) {
                static const uint kBk256 = (BK >= 32u) ? 32u : BK;
                for (; t_hi - t >= 8u; t += 8u) {
                    attention_online_gemm_fixed<256u, 256u, kBk256, 8u, TKV>(
                        q + uint64_t(t) * qs64 + q_h_off, qs64,
                        k_head, krs64, v_head, vrs64,
                        out + uint64_t(t) * os64 + o_h_off, os64,
                        scale, kv_pos, t, active_t, sliding_window, causal_bit);
                }
            }
            for (; t_hi - t >= 2u; t += 2u) {
                DenseRangeIter r0 = make_dense_range_iter(kv_pos, t + 0u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                DenseRangeIter r1 = make_dense_range_iter(kv_pos, t + 1u, active_t, 0xFFFFFFFFu, sliding_window, causal_bit);
                attention_online_q2_fixed<256u, 256u, TKV>(
                    q + uint64_t(t + 0u) * qs64 + q_h_off,
                    q + uint64_t(t + 1u) * qs64 + q_h_off,
                    k_head, krs64, v_head, vrs64,
                    out + uint64_t(t + 0u) * os64 + o_h_off,
                    out + uint64_t(t + 1u) * os64 + o_h_off,
                    scale, r0, r1);
            }
        }
        for (; t < t_hi; ++t) {
            DenseRangeIter iter =
                make_dense_range_iter(kv_pos, t, active_t, iter_cap, sliding_window, causal_flags);
            attention_online_core_cpu<MAX_DK, MAX_DV, DenseRangeIter, TKV, false>(
                q + uint64_t(t) * qs64 + q_h_off, k_head, krs64, v_head, vrs64,
                out + uint64_t(t) * os64 + o_h_off, d_k, d_v, scale, iter);
        }
        w += count;
    }
}

// FlashDecoding Split-KV Phase 1: partition each (h, t) key sequence across `n_splits` chunks
// and emit unnormalized (acc[0..d_v-1], m, l) partials at `partials[task * partial_stride]`.
public void attention_splitkv_cpu_impl<let MAX_DK : uint, let MAX_DV : uint, TKV : IElement>(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<TKV.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<TKV.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> partials, uint partial_stride,
    uint task0, uint task1, uint n_splits,
    uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal_flags, uint cache_cap)
{
    if (d_k == 0u || d_k > MAX_DK || d_v == 0u || d_v > MAX_DV ||
        n_heads == 0u || n_kv_heads == 0u || active_t == 0u || n_splits == 0u) {
        return;
    }

    uint iter_cap = ((causal_flags & 2u) != 0u) ? cache_cap : 0xFFFFFFFFu;
    uint heads_per_kv = n_heads / n_kv_heads;
    uint64_t qs64 = uint64_t(q_stride);
    uint64_t khs64 = uint64_t(k_head_stride);
    uint64_t krs64 = uint64_t(k_row_stride);
    uint64_t vhs64 = uint64_t(v_head_stride);
    uint64_t vrs64 = uint64_t(v_row_stride);
    uint64_t dk64 = uint64_t(d_k);
    uint64_t ps64 = uint64_t(partial_stride);

    for (uint task = task0; task < task1; ++task) {
        uint qh = task / n_splits;
        uint split = task - qh * n_splits;
        uint h = qh / active_t;
        uint t = qh - h * active_t;
        uint kvh = h / heads_per_kv;

        DenseRangeIter full =
            make_dense_range_iter(kv_pos, t, active_t, iter_cap, sliding_window, causal_flags);
        uint k0 = uint((uint64_t(full.len) * uint64_t(split)) / uint64_t(n_splits));
        uint k1 = uint((uint64_t(full.len) * uint64_t(split + 1u)) / uint64_t(n_splits));
        DenseRangeIter sub = full.sub_range(k0, k1 - k0);

        Ptr<TKV.Storage, Access.Read> k_head = k_cache + uint64_t(kvh) * khs64;
        Ptr<TKV.Storage, Access.Read> v_head = v_cache + uint64_t(kvh) * vhs64;
        Ptr<float> p_slot = partials + uint64_t(task) * ps64;
        attention_online_core_cpu<MAX_DK, MAX_DV, DenseRangeIter, TKV, true>(
            q + uint64_t(t) * qs64 + uint64_t(h) * dk64,
            k_head, krs64, v_head, vrs64, p_slot, d_k, d_v, scale, sub);
    }
}

// FlashDecoding Split-KV Phase 2: exact online log-sum-exp combine over `n_splits` partials.
public void attention_splitkv_reduce_cpu(
    Ptr<float, Access.Read> partials, uint partial_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint n_splits, uint active_t, uint d_v)
{
    if (active_t == 0u || n_splits == 0u || d_v == 0u) {
        return;
    }
    uint64_t ps64 = uint64_t(partial_stride);
    uint64_t os64 = uint64_t(o_stride);
    uint64_t dv64 = uint64_t(d_v);

    for (uint w = w0; w < w1; ++w) {
        uint h = w / active_t;
        uint t = w - h * active_t;
        Ptr<float> op = out + uint64_t(t) * os64 + uint64_t(h) * dv64;
        uint64_t base_task = uint64_t(w) * uint64_t(n_splits);

        float global_m = kNegInfSentinel;
        bool any_valid = false;
        for (uint s = 0u; s < n_splits; ++s) {
            Ptr<float, Access.Read> ps = partials + (base_task + uint64_t(s)) * ps64;
            if (ps[d_v + 1u] > 0.0f) {
                float ms = ps[d_v];
                global_m = select(ms > global_m, ms, global_m);
                any_valid = true;
            }
        }
        if (!any_valid) {
            for (uint d = 0u; d < d_v; ++d) {
                op[d] = 0.0f;
            }
            continue;
        }
        for (uint d = 0u; d < d_v; ++d) {
            op[d] = 0.0f;
        }
        float total_l = 0.0f;
        for (uint s = 0u; s < n_splits; ++s) {
            Ptr<float, Access.Read> ps = partials + (base_task + uint64_t(s)) * ps64;
            float ls = ps[d_v + 1u];
            if (ls <= 0.0f) {
                continue;
            }
            float ms = ps[d_v];
            float ws = (ms == global_m) ? 1.0f : fast_expf(ms - global_m);
            total_l += ls * ws;
            for (uint d = 0u; d < d_v; ++d) {
                op[d] += ps[d] * ws;
            }
        }
        float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
        for (uint d = 0u; d < d_v; ++d) {
            op[d] *= inv_l;
        }
    }
}

// Block-paged ragged-batch attention over a single query row `q` (`[n_heads * d_k]`) and head range `[h0, h1)`.
public void attention_paged_cpu_impl<let MAX_DK : uint, let MAX_DV : uint, TKV : IElement>(
    Ptr<float, Access.Read> q_row,
    Ptr<TKV.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<TKV.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out_row,
    Ptr<uint, Access.Read> block_table, uint bt_off,
    uint kv_len_before, uint local_t, uint seq_len,
    uint block_shift, uint block_mask,
    uint h0, uint h1, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, float scale, uint sliding_window, uint causal)
{
    if (d_k == 0u || d_k > MAX_DK || d_v == 0u || d_v > MAX_DV ||
        n_heads == 0u || n_kv_heads == 0u || h0 >= h1) {
        return;
    }
    uint heads_per_kv = n_heads / n_kv_heads;
    uint64_t khs64 = uint64_t(k_head_stride);
    uint64_t krs64 = uint64_t(k_row_stride);
    uint64_t vhs64 = uint64_t(v_head_stride);
    uint64_t vrs64 = uint64_t(v_row_stride);
    uint64_t dk64 = uint64_t(d_k);
    uint64_t dv64 = uint64_t(d_v);

    PagedKeyIter iter = make_paged_key_iter(
        block_table + uint64_t(bt_off), kv_len_before, local_t, seq_len,
        sliding_window, causal, block_shift, block_mask);

    for (uint h = h0; h < h1; ++h) {
        uint kvh = h / heads_per_kv;
        attention_online_core_cpu<MAX_DK, MAX_DV, PagedKeyIter, TKV, false>(
            q_row + uint64_t(h) * dk64,
            k_cache + uint64_t(kvh) * khs64, krs64,
            v_cache + uint64_t(kvh) * vhs64, vrs64,
            out_row + uint64_t(h) * dv64, d_k, d_v, scale, iter);
    }
}
