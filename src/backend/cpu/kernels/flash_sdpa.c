#include "linear_shared.h"

/*
 * Portable multi-ISA C23 Flash SDPA, FlashDecoding Split-KV (Phase 1 + Phase 2 Reduce),
 * and Block-Paged SDPA kernels for F32 and F16 KV caches (`small` MAX_D=256 and `wide` MAX_D=2048).
 *
 * Strictly zero heap allocations, bounded per-callee stack frames (noinline prevents sibling
 * stack-frame merging), and zero ISA intrinsic headers.
 */

#if defined(_MSC_VER)
#define VELRI_ATTN_NOINLINE __declspec(noinline)
#else
#define VELRI_ATTN_NOINLINE __attribute__((noinline))
#endif

#if VELRI_NR_F32 >= 64
#define VELRI_ATTN_BK_SMALL 64u
#elif VELRI_NR_F32 >= 32
#define VELRI_ATTN_BK_SMALL 32u
#else
#define VELRI_ATTN_BK_SMALL 16u
#endif

static inline float attn_id_f32(float x) {
    return x;
}

/* ============================================================================
 * 1. Vectorized In-Place Tile Softmax (Prefill GEMM & Q-Tiled Kernels)
 * ============================================================================ */

static inline float softmax_inplace_interior(float *sp, uint32_t count, float scale, float *m_io,
                                             float *l_io) {
    vf32_t vsc = v_splat_f32(scale);
    vf32_t vmax = v_splat_f32(VELRI_MATH_NEG_INF_SENTINEL);
    uint32_t j = 0u;
    for (; j + VELRI_VEC_F32 <= count; j += VELRI_VEC_F32) {
        vf32_t vs = v_load_f32(sp + j) * vsc;
        vmax = v_select_f32(vs > vmax, vs, vmax);
    }
    float blk_max = hmax_f32(vmax);
    for (; j < count; ++j) {
        float s = sp[j] * scale;
        if (s > blk_max) {
            blk_max = s;
        }
    }

    float m = *m_io;
    float l = *l_io;
    float m_new = (blk_max > m) ? blk_max : m;
    float alpha = (l > 0.0f && m_new > m) ? fast_expf(m - m_new) : 1.0f;
    l *= alpha;

    vf32_t vm_new = v_splat_f32(m_new);
    vf32_t vsum = v_splat_f32(0.0f);
    j = 0u;
    for (; j + VELRI_VEC_F32 <= count; j += VELRI_VEC_F32) {
        vf32_t vp = v_fast_expf(v_load_f32(sp + j) * vsc - vm_new);
        v_store_f32(sp + j, vp);
        vsum = vsum + vp;
    }
    float blk_l = hsum_f32(vsum);
    for (; j < count; ++j) {
        float p = fast_expf(sp[j] * scale - m_new);
        sp[j] = p;
        blk_l += p;
    }

    *l_io = l + blk_l;
    *m_io = m_new;
    return alpha;
}

static inline float softmax_tile_row_inplace(float *sp, uint32_t bk, uint32_t full_bk, float scale,
                                             uint32_t pos, uint32_t r_start, uint32_t r_len,
                                             bool interior, float *m_io, float *l_io) {
    if (interior) {
        return (bk == full_bk) ? softmax_inplace_interior(sp, full_bk, scale, m_io, l_io)
                               : softmax_inplace_interior(sp, bk, scale, m_io, l_io);
    }

    uint64_t r_end = (uint64_t)r_start + (uint64_t)r_len;
    uint64_t pos64 = (uint64_t)pos;
    uint64_t vis_lo64 = ((uint64_t)r_start > pos64) ? ((uint64_t)r_start - pos64) : 0ull;
    uint64_t vis_hi64 = (r_end > pos64) ? (r_end - pos64) : 0ull;
    if (vis_hi64 > (uint64_t)bk) {
        vis_hi64 = (uint64_t)bk;
    }
    if (vis_lo64 >= vis_hi64) {
        if (bk > 0u) {
            memset(sp, 0, (size_t)bk * sizeof(float));
        }
        return 1.0f;
    }

    uint32_t vis_lo = (uint32_t)vis_lo64;
    uint32_t vis_hi = (uint32_t)vis_hi64;
    if (vis_lo > 0u) {
        memset(sp, 0, (size_t)vis_lo * sizeof(float));
    }
    float alpha = softmax_inplace_interior(sp + vis_lo, vis_hi - vis_lo, scale, m_io, l_io);
    if (vis_hi < bk) {
        memset(sp + vis_hi, 0, (size_t)(bk - vis_hi) * sizeof(float));
    }
    return alpha;
}

/* ============================================================================
 * 2. Single-Query Online Softmax Core (Decode / Wide / Split-KV / Paged)
 *    Block-16 tiled online softmax: 4-way key-unrolled QK^T + vectorized exp
 *    + 4-way unrolled V accumulation. Zero stack copy of Q (safe for Q == O).
 * ============================================================================ */

#define VELRI_DEFINE_ATTN_ONLINE_CORE(FN_NAME, MAX_DV, ITER_T, KEY_IDX_FN, KV_T, VLOAD_KV,         \
                                      SLOAD_KV)                                                    \
    static VELRI_ATTN_NOINLINE void FN_NAME(const float *q_ptr, const KV_T *k_head,                \
                                            uint64_t krs64, const KV_T *v_head, uint64_t vrs64,    \
                                            float *o_ptr, uint32_t d_k, uint32_t d_v, float scale, \
                                            ITER_T iter, bool partial) {                           \
        uint32_t n_keys = iter.len;                                                                \
        if (n_keys == 0u) {                                                                        \
            if (d_v > 0u) {                                                                        \
                memset(o_ptr, 0, (size_t)d_v * sizeof(float));                                     \
            }                                                                                      \
            if (partial) {                                                                         \
                o_ptr[d_v] = VELRI_MATH_NEG_INF_SENTINEL;                                          \
                o_ptr[d_v + 1u] = 0.0f;                                                            \
            }                                                                                      \
            return;                                                                                \
        }                                                                                          \
                                                                                                   \
        alignas(64) float acc[MAX_DV];                                                             \
        alignas(64) float scores[16];                                                              \
        alignas(64) float probs[16];                                                               \
        memset(acc, 0, (size_t)d_v * sizeof(float));                                               \
                                                                                                   \
        float m = VELRI_MATH_NEG_INF_SENTINEL;                                                     \
        float l = 0.0f;                                                                            \
                                                                                                   \
        uint32_t pos = 0u;                                                                         \
        while (pos < n_keys) {                                                                     \
            uint32_t bk = (n_keys - pos < 16u) ? (n_keys - pos) : 16u;                             \
                                                                                                   \
            /* 1. 4-way key-unrolled QK^T dot products & block max. */                             \
            float blk_max = VELRI_MATH_NEG_INF_SENTINEL;                                           \
            uint32_t kj = 0u;                                                                      \
            for (; kj + 4u <= bk; kj += 4u) {                                                      \
                const KV_T *k0 = k_head + (uint64_t)KEY_IDX_FN(iter, pos + kj + 0u) * krs64;       \
                const KV_T *k1 = k_head + (uint64_t)KEY_IDX_FN(iter, pos + kj + 1u) * krs64;       \
                const KV_T *k2 = k_head + (uint64_t)KEY_IDX_FN(iter, pos + kj + 2u) * krs64;       \
                const KV_T *k3 = k_head + (uint64_t)KEY_IDX_FN(iter, pos + kj + 3u) * krs64;       \
                vf32_t vd0 = v_splat_f32(0.0f);                                                    \
                vf32_t vd1 = v_splat_f32(0.0f);                                                    \
                vf32_t vd2 = v_splat_f32(0.0f);                                                    \
                vf32_t vd3 = v_splat_f32(0.0f);                                                    \
                uint32_t d = 0u;                                                                   \
                for (; d + VELRI_VEC_F32 <= d_k; d += VELRI_VEC_F32) {                             \
                    vf32_t vq = v_load_f32(q_ptr + d);                                             \
                    vd0 = vd0 + vq * VLOAD_KV(k0 + d);                                             \
                    vd1 = vd1 + vq * VLOAD_KV(k1 + d);                                             \
                    vd2 = vd2 + vq * VLOAD_KV(k2 + d);                                             \
                    vd3 = vd3 + vq * VLOAD_KV(k3 + d);                                             \
                }                                                                                  \
                float d0 = hsum_f32(vd0);                                                          \
                float d1 = hsum_f32(vd1);                                                          \
                float d2 = hsum_f32(vd2);                                                          \
                float d3 = hsum_f32(vd3);                                                          \
                for (; d < d_k; ++d) {                                                             \
                    float qd = q_ptr[d];                                                           \
                    d0 += qd * SLOAD_KV(k0[d]);                                                    \
                    d1 += qd * SLOAD_KV(k1[d]);                                                    \
                    d2 += qd * SLOAD_KV(k2[d]);                                                    \
                    d3 += qd * SLOAD_KV(k3[d]);                                                    \
                }                                                                                  \
                float s0 = d0 * scale;                                                             \
                float s1 = d1 * scale;                                                             \
                float s2 = d2 * scale;                                                             \
                float s3 = d3 * scale;                                                             \
                scores[kj + 0u] = s0;                                                              \
                scores[kj + 1u] = s1;                                                              \
                scores[kj + 2u] = s2;                                                              \
                scores[kj + 3u] = s3;                                                              \
                float m01 = (s0 > s1) ? s0 : s1;                                                   \
                float m23 = (s2 > s3) ? s2 : s3;                                                   \
                float m0123 = (m01 > m23) ? m01 : m23;                                             \
                if (m0123 > blk_max) {                                                             \
                    blk_max = m0123;                                                               \
                }                                                                                  \
            }                                                                                      \
            for (; kj < bk; ++kj) {                                                                \
                const KV_T *k_row = k_head + (uint64_t)KEY_IDX_FN(iter, pos + kj) * krs64;         \
                vf32_t va0 = v_splat_f32(0.0f);                                                    \
                vf32_t va1 = v_splat_f32(0.0f);                                                    \
                uint32_t d = 0u;                                                                   \
                for (; d + 2u * VELRI_VEC_F32 <= d_k; d += 2u * VELRI_VEC_F32) {                   \
                    va0 = va0 + v_load_f32(q_ptr + d) * VLOAD_KV(k_row + d);                       \
                    va1 = va1 + v_load_f32(q_ptr + d + VELRI_VEC_F32) *                            \
                                    VLOAD_KV(k_row + d + VELRI_VEC_F32);                           \
                }                                                                                  \
                for (; d + VELRI_VEC_F32 <= d_k; d += VELRI_VEC_F32) {                             \
                    va0 = va0 + v_load_f32(q_ptr + d) * VLOAD_KV(k_row + d);                       \
                }                                                                                  \
                float dot = hsum_f32(va0 + va1);                                                   \
                for (; d < d_k; ++d) {                                                             \
                    dot += q_ptr[d] * SLOAD_KV(k_row[d]);                                          \
                }                                                                                  \
                float s = dot * scale;                                                             \
                scores[kj] = s;                                                                    \
                if (s > blk_max) {                                                                 \
                    blk_max = s;                                                                   \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            /* 2-3. Running maximum & one-shot accumulator rescale for the block. */               \
            float m_new = (blk_max > m) ? blk_max : m;                                             \
            if (l > 0.0f && m_new > m) {                                                           \
                float alpha = fast_expf(m - m_new);                                                \
                l *= alpha;                                                                        \
                vf32_t va = v_splat_f32(alpha);                                                    \
                uint32_t d = 0u;                                                                   \
                for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                             \
                    v_store_f32(acc + d, v_load_f32(acc + d) * va);                                \
                }                                                                                  \
                for (; d < d_v; ++d) {                                                             \
                    acc[d] *= alpha;                                                               \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            /* 4. Vectorized fast_expf over scores[0..bk) -> probs[0..bk). */                      \
            float blk_l = 0.0f;                                                                    \
            vf32_t vm_new = v_splat_f32(m_new);                                                    \
            if (bk == 16u) {                                                                       \
                vf32_t vsum = v_splat_f32(0.0f);                                                   \
                for (uint32_t j = 0u; j < 16u; j += VELRI_VEC_F32) {                               \
                    vf32_t vp = v_fast_expf(v_load_f32(scores + j) - vm_new);                      \
                    v_store_f32(probs + j, vp);                                                    \
                    vsum = vsum + vp;                                                              \
                }                                                                                  \
                blk_l = hsum_f32(vsum);                                                            \
            } else {                                                                               \
                vf32_t vsum = v_splat_f32(0.0f);                                                   \
                uint32_t j = 0u;                                                                   \
                for (; j + VELRI_VEC_F32 <= bk; j += VELRI_VEC_F32) {                              \
                    vf32_t vp = v_fast_expf(v_load_f32(scores + j) - vm_new);                      \
                    v_store_f32(probs + j, vp);                                                    \
                    vsum = vsum + vp;                                                              \
                }                                                                                  \
                blk_l = hsum_f32(vsum);                                                            \
                for (; j < bk; ++j) {                                                              \
                    float p = fast_expf(scores[j] - m_new);                                        \
                    probs[j] = p;                                                                  \
                    blk_l += p;                                                                    \
                }                                                                                  \
            }                                                                                      \
            l += blk_l;                                                                            \
                                                                                                   \
            /* 5. 4-way unrolled vectorized V accumulation. */                                     \
            uint32_t vj = 0u;                                                                      \
            for (; vj + 4u <= bk; vj += 4u) {                                                      \
                float p0 = probs[vj + 0u];                                                         \
                float p1 = probs[vj + 1u];                                                         \
                float p2 = probs[vj + 2u];                                                         \
                float p3 = probs[vj + 3u];                                                         \
                vf32_t vp0 = v_splat_f32(p0);                                                      \
                vf32_t vp1 = v_splat_f32(p1);                                                      \
                vf32_t vp2 = v_splat_f32(p2);                                                      \
                vf32_t vp3 = v_splat_f32(p3);                                                      \
                const KV_T *v0 = v_head + (uint64_t)KEY_IDX_FN(iter, pos + vj + 0u) * vrs64;       \
                const KV_T *v1 = v_head + (uint64_t)KEY_IDX_FN(iter, pos + vj + 1u) * vrs64;       \
                const KV_T *v2 = v_head + (uint64_t)KEY_IDX_FN(iter, pos + vj + 2u) * vrs64;       \
                const KV_T *v3 = v_head + (uint64_t)KEY_IDX_FN(iter, pos + vj + 3u) * vrs64;       \
                uint32_t d = 0u;                                                                   \
                for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                             \
                    vf32_t a = v_load_f32(acc + d);                                                \
                    a = a + vp0 * VLOAD_KV(v0 + d);                                                \
                    a = a + vp1 * VLOAD_KV(v1 + d);                                                \
                    a = a + vp2 * VLOAD_KV(v2 + d);                                                \
                    a = a + vp3 * VLOAD_KV(v3 + d);                                                \
                    v_store_f32(acc + d, a);                                                       \
                }                                                                                  \
                for (; d < d_v; ++d) {                                                             \
                    float a = acc[d];                                                              \
                    a += p0 * SLOAD_KV(v0[d]);                                                     \
                    a += p1 * SLOAD_KV(v1[d]);                                                     \
                    a += p2 * SLOAD_KV(v2[d]);                                                     \
                    a += p3 * SLOAD_KV(v3[d]);                                                     \
                    acc[d] = a;                                                                    \
                }                                                                                  \
            }                                                                                      \
            for (; vj < bk; ++vj) {                                                                \
                float pj = probs[vj];                                                              \
                vf32_t vpj = v_splat_f32(pj);                                                      \
                const KV_T *v_row = v_head + (uint64_t)KEY_IDX_FN(iter, pos + vj) * vrs64;         \
                uint32_t d = 0u;                                                                   \
                for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                             \
                    v_store_f32(acc + d, v_load_f32(acc + d) + vpj * VLOAD_KV(v_row + d));         \
                }                                                                                  \
                for (; d < d_v; ++d) {                                                             \
                    acc[d] += pj * SLOAD_KV(v_row[d]);                                             \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            m = m_new;                                                                             \
            pos += bk;                                                                             \
        }                                                                                          \
                                                                                                   \
        if (partial) {                                                                             \
            memcpy(o_ptr, acc, (size_t)d_v * sizeof(float));                                       \
            o_ptr[d_v] = m;                                                                        \
            o_ptr[d_v + 1u] = l;                                                                   \
        } else {                                                                                   \
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;                                          \
            vf32_t vinv = v_splat_f32(inv_l);                                                      \
            uint32_t d = 0u;                                                                       \
            for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                                 \
                v_store_f32(o_ptr + d, v_load_f32(acc + d) * vinv);                                \
            }                                                                                      \
            for (; d < d_v; ++d) {                                                                 \
                o_ptr[d] = acc[d] * inv_l;                                                         \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_dense_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM,
                              velri_dense_key_iter, velri_dense_key_index, float, v_load_f32,
                              attn_id_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_dense_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM,
                              velri_dense_key_iter, velri_dense_key_index, uint16_t, v_load_f16_f32,
                              f16_to_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_dense_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM,
                              velri_dense_key_iter, velri_dense_key_index, float, v_load_f32,
                              attn_id_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_dense_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM,
                              velri_dense_key_iter, velri_dense_key_index, uint16_t, v_load_f16_f32,
                              f16_to_f32)

VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_paged_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM,
                              velri_paged_key_iter, velri_paged_key_index, float, v_load_f32,
                              attn_id_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_paged_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM,
                              velri_paged_key_iter, velri_paged_key_index, uint16_t, v_load_f16_f32,
                              f16_to_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_paged_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM,
                              velri_paged_key_iter, velri_paged_key_index, float, v_load_f32,
                              attn_id_f32)
VELRI_DEFINE_ATTN_ONLINE_CORE(attn_core_paged_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM,
                              velri_paged_key_iter, velri_paged_key_index, uint16_t, v_load_f16_f32,
                              f16_to_f32)

#undef VELRI_DEFINE_ATTN_ONLINE_CORE

/* ============================================================================
 * 3. Q-Tiled Online Flash SDPA Microkernels (MQ=4 for D=64; MQ=2 for D=128/256)
 *    Reuses each loaded K/V vector across MQ query rows with zero reg spills.
 * ============================================================================ */

#define VELRI_DEFINE_ATTN_QM_M4_K2_V2(FN_NAME, DK, DV, KV_T, VLOAD_KV)                             \
    static VELRI_ATTN_NOINLINE void FN_NAME(const float *q_base, uint64_t qs64,                    \
                                            const KV_T *k_head, uint64_t krs64,                    \
                                            const KV_T *v_head, uint64_t vrs64, float *o_base,     \
                                            uint64_t os64, float scale, uint32_t kv_pos,           \
                                            uint32_t t0, uint32_t active_t,                        \
                                            uint32_t sliding_window, uint32_t causal) {            \
        static_assert(((DK) % VELRI_VEC_F32) == 0u);                                               \
        static_assert(((DV) % VELRI_VEC_F32) == 0u);                                               \
        velri_dense_key_iter rr[4];                                                                \
        for (uint32_t r = 0u; r < 4u; ++r) {                                                       \
            rr[r] = velri_make_dense_key_iter(kv_pos, t0 + r, active_t, 0xFFFFFFFFu,               \
                                              sliding_window, causal);                             \
        }                                                                                          \
        uint32_t start_all = rr[0].start;                                                          \
        uint32_t end_all = rr[3].start + rr[3].len;                                                \
        if (start_all >= end_all) {                                                                \
            for (uint32_t r = 0u; r < 4u; ++r) {                                                   \
                memset(o_base + (uint64_t)r * os64, 0, (size_t)(DV) * sizeof(float));              \
            }                                                                                      \
            return;                                                                                \
        }                                                                                          \
        uint32_t common_start = rr[3].start;                                                       \
        uint32_t common_end = rr[0].start + rr[0].len;                                             \
                                                                                                   \
        alignas(64) float q[4u * (DK)];                                                            \
        alignas(64) float acc[4u * (DV)];                                                          \
        alignas(64) float sp[4u * 32u];                                                            \
        for (uint32_t r = 0u; r < 4u; ++r) {                                                       \
            const float *qp = q_base + (uint64_t)r * qs64;                                         \
            float *qd = q + (size_t)r * (DK);                                                      \
            for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                                  \
                v_store_f32(qd + d, v_load_f32(qp + d));                                           \
            }                                                                                      \
        }                                                                                          \
        memset(acc, 0, sizeof(acc));                                                               \
        float m[4] = {VELRI_MATH_NEG_INF_SENTINEL, VELRI_MATH_NEG_INF_SENTINEL,                    \
                      VELRI_MATH_NEG_INF_SENTINEL, VELRI_MATH_NEG_INF_SENTINEL};                   \
        float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};                                                     \
                                                                                                   \
        for (uint32_t pos = start_all; pos < end_all;) {                                           \
            uint32_t bk = (end_all - pos < 32u) ? (end_all - pos) : 32u;                           \
            uint32_t kj = 0u;                                                                      \
            for (; kj + 2u <= bk; kj += 2u) {                                                      \
                const KV_T *k0 = k_head + (uint64_t)(pos + kj + 0u) * krs64;                       \
                const KV_T *k1 = k_head + (uint64_t)(pos + kj + 1u) * krs64;                       \
                vf32_t d00 = v_splat_f32(0.0f), d01 = v_splat_f32(0.0f);                           \
                vf32_t d10 = v_splat_f32(0.0f), d11 = v_splat_f32(0.0f);                           \
                vf32_t d20 = v_splat_f32(0.0f), d21 = v_splat_f32(0.0f);                           \
                vf32_t d30 = v_splat_f32(0.0f), d31 = v_splat_f32(0.0f);                           \
                for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                              \
                    vf32_t vk0 = VLOAD_KV(k0 + d);                                                 \
                    vf32_t vk1 = VLOAD_KV(k1 + d);                                                 \
                    vf32_t vq0 = v_load_f32(q + 0u * (DK) + d);                                    \
                    d00 = d00 + vq0 * vk0;                                                         \
                    d01 = d01 + vq0 * vk1;                                                         \
                    vf32_t vq1 = v_load_f32(q + 1u * (DK) + d);                                    \
                    d10 = d10 + vq1 * vk0;                                                         \
                    d11 = d11 + vq1 * vk1;                                                         \
                    vf32_t vq2 = v_load_f32(q + 2u * (DK) + d);                                    \
                    d20 = d20 + vq2 * vk0;                                                         \
                    d21 = d21 + vq2 * vk1;                                                         \
                    vf32_t vq3 = v_load_f32(q + 3u * (DK) + d);                                    \
                    d30 = d30 + vq3 * vk0;                                                         \
                    d31 = d31 + vq3 * vk1;                                                         \
                }                                                                                  \
                sp[0u * 32u + kj + 0u] = hsum_f32(d00);                                            \
                sp[0u * 32u + kj + 1u] = hsum_f32(d01);                                            \
                sp[1u * 32u + kj + 0u] = hsum_f32(d10);                                            \
                sp[1u * 32u + kj + 1u] = hsum_f32(d11);                                            \
                sp[2u * 32u + kj + 0u] = hsum_f32(d20);                                            \
                sp[2u * 32u + kj + 1u] = hsum_f32(d21);                                            \
                sp[3u * 32u + kj + 0u] = hsum_f32(d30);                                            \
                sp[3u * 32u + kj + 1u] = hsum_f32(d31);                                            \
            }                                                                                      \
            for (; kj < bk; ++kj) {                                                                \
                const KV_T *kk = k_head + (uint64_t)(pos + kj) * krs64;                            \
                vf32_t d0 = v_splat_f32(0.0f);                                                     \
                vf32_t d1 = v_splat_f32(0.0f);                                                     \
                vf32_t d2 = v_splat_f32(0.0f);                                                     \
                vf32_t d3 = v_splat_f32(0.0f);                                                     \
                for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                              \
                    vf32_t vk = VLOAD_KV(kk + d);                                                  \
                    d0 = d0 + v_load_f32(q + 0u * (DK) + d) * vk;                                  \
                    d1 = d1 + v_load_f32(q + 1u * (DK) + d) * vk;                                  \
                    d2 = d2 + v_load_f32(q + 2u * (DK) + d) * vk;                                  \
                    d3 = d3 + v_load_f32(q + 3u * (DK) + d) * vk;                                  \
                }                                                                                  \
                sp[0u * 32u + kj] = hsum_f32(d0);                                                  \
                sp[1u * 32u + kj] = hsum_f32(d1);                                                  \
                sp[2u * 32u + kj] = hsum_f32(d2);                                                  \
                sp[3u * 32u + kj] = hsum_f32(d3);                                                  \
            }                                                                                      \
                                                                                                   \
            bool interior = (pos >= common_start) && (pos + bk <= common_end);                     \
            for (uint32_t r = 0u; r < 4u; ++r) {                                                   \
                float alpha = softmax_tile_row_inplace(sp + (size_t)r * 32u, bk, 32u, scale, pos,  \
                                                       rr[r].start, rr[r].len, interior, &m[r],    \
                                                       &l[r]);                                     \
                if (alpha != 1.0f) {                                                               \
                    float *ar = acc + (size_t)r * (DV);                                            \
                    vf32_t va = v_splat_f32(alpha);                                                \
                    for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                          \
                        v_store_f32(ar + d, v_load_f32(ar + d) * va);                              \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            uint32_t vj = 0u;                                                                      \
            for (; vj + 2u <= bk; vj += 2u) {                                                      \
                const KV_T *v0 = v_head + (uint64_t)(pos + vj + 0u) * vrs64;                       \
                const KV_T *v1 = v_head + (uint64_t)(pos + vj + 1u) * vrs64;                       \
                vf32_t w00 = v_splat_f32(sp[0u * 32u + vj + 0u]);                                  \
                vf32_t w01 = v_splat_f32(sp[0u * 32u + vj + 1u]);                                  \
                vf32_t w10 = v_splat_f32(sp[1u * 32u + vj + 0u]);                                  \
                vf32_t w11 = v_splat_f32(sp[1u * 32u + vj + 1u]);                                  \
                vf32_t w20 = v_splat_f32(sp[2u * 32u + vj + 0u]);                                  \
                vf32_t w21 = v_splat_f32(sp[2u * 32u + vj + 1u]);                                  \
                vf32_t w30 = v_splat_f32(sp[3u * 32u + vj + 0u]);                                  \
                vf32_t w31 = v_splat_f32(sp[3u * 32u + vj + 1u]);                                  \
                for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                              \
                    vf32_t vv0 = VLOAD_KV(v0 + d);                                                 \
                    vf32_t vv1 = VLOAD_KV(v1 + d);                                                 \
                    v_store_f32(acc + 0u * (DV) + d,                                               \
                                v_load_f32(acc + 0u * (DV) + d) + w00 * vv0 + w01 * vv1);          \
                    v_store_f32(acc + 1u * (DV) + d,                                               \
                                v_load_f32(acc + 1u * (DV) + d) + w10 * vv0 + w11 * vv1);          \
                    v_store_f32(acc + 2u * (DV) + d,                                               \
                                v_load_f32(acc + 2u * (DV) + d) + w20 * vv0 + w21 * vv1);          \
                    v_store_f32(acc + 3u * (DV) + d,                                               \
                                v_load_f32(acc + 3u * (DV) + d) + w30 * vv0 + w31 * vv1);          \
                }                                                                                  \
            }                                                                                      \
            for (; vj < bk; ++vj) {                                                                \
                const KV_T *vrow = v_head + (uint64_t)(pos + vj) * vrs64;                          \
                vf32_t w0 = v_splat_f32(sp[0u * 32u + vj]);                                        \
                vf32_t w1 = v_splat_f32(sp[1u * 32u + vj]);                                        \
                vf32_t w2 = v_splat_f32(sp[2u * 32u + vj]);                                        \
                vf32_t w3 = v_splat_f32(sp[3u * 32u + vj]);                                        \
                for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                              \
                    vf32_t vd = VLOAD_KV(vrow + d);                                                \
                    v_store_f32(acc + 0u * (DV) + d, v_load_f32(acc + 0u * (DV) + d) + w0 * vd);   \
                    v_store_f32(acc + 1u * (DV) + d, v_load_f32(acc + 1u * (DV) + d) + w1 * vd);   \
                    v_store_f32(acc + 2u * (DV) + d, v_load_f32(acc + 2u * (DV) + d) + w2 * vd);   \
                    v_store_f32(acc + 3u * (DV) + d, v_load_f32(acc + 3u * (DV) + d) + w3 * vd);   \
                }                                                                                  \
            }                                                                                      \
            pos += bk;                                                                             \
        }                                                                                          \
                                                                                                   \
        for (uint32_t r = 0u; r < 4u; ++r) {                                                       \
            float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;                                      \
            vf32_t vinv = v_splat_f32(inv);                                                        \
            const float *ar = acc + (size_t)r * (DV);                                              \
            float *op = o_base + (uint64_t)r * os64;                                               \
            for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                                  \
                v_store_f32(op + d, v_load_f32(ar + d) * vinv);                                    \
            }                                                                                      \
        }                                                                                          \
    }

#define VELRI_DEFINE_ATTN_QM_M2_K4(FN_NAME, DK, DV, KV_T, VLOAD_KV)                                \
    static VELRI_ATTN_NOINLINE void FN_NAME(const float *q_base, uint64_t qs64,                    \
                                            const KV_T *k_head, uint64_t krs64,                    \
                                            const KV_T *v_head, uint64_t vrs64, float *o_base,     \
                                            uint64_t os64, float scale, uint32_t kv_pos,           \
                                            uint32_t t0, uint32_t active_t,                        \
                                            uint32_t sliding_window, uint32_t causal) {            \
        static_assert(((DK) % VELRI_VEC_F32) == 0u);                                               \
        static_assert(((DV) % VELRI_VEC_F32) == 0u);                                               \
        velri_dense_key_iter rr[2];                                                                \
        rr[0] = velri_make_dense_key_iter(kv_pos, t0 + 0u, active_t, 0xFFFFFFFFu, sliding_window,  \
                                          causal);                                                 \
        rr[1] = velri_make_dense_key_iter(kv_pos, t0 + 1u, active_t, 0xFFFFFFFFu, sliding_window,  \
                                          causal);                                                 \
        uint32_t start_all = rr[0].start;                                                          \
        uint32_t end_all = rr[1].start + rr[1].len;                                                \
        if (start_all >= end_all) {                                                                \
            memset(o_base, 0, (size_t)(DV) * sizeof(float));                                       \
            memset(o_base + os64, 0, (size_t)(DV) * sizeof(float));                                \
            return;                                                                                \
        }                                                                                          \
        uint32_t common_start = rr[1].start;                                                       \
        uint32_t common_end = rr[0].start + rr[0].len;                                             \
                                                                                                   \
        alignas(64) float q[2u * (DK)];                                                            \
        alignas(64) float acc[2u * (DV)];                                                          \
        alignas(64) float sp[2u * 32u];                                                            \
        for (uint32_t r = 0u; r < 2u; ++r) {                                                       \
            const float *qp = q_base + (uint64_t)r * qs64;                                         \
            float *qd = q + (size_t)r * (DK);                                                      \
            for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                                  \
                v_store_f32(qd + d, v_load_f32(qp + d));                                           \
            }                                                                                      \
        }                                                                                          \
        memset(acc, 0, sizeof(acc));                                                               \
        float m[2] = {VELRI_MATH_NEG_INF_SENTINEL, VELRI_MATH_NEG_INF_SENTINEL};                   \
        float l[2] = {0.0f, 0.0f};                                                                 \
                                                                                                   \
        for (uint32_t pos = start_all; pos < end_all;) {                                           \
            uint32_t bk = (end_all - pos < 32u) ? (end_all - pos) : 32u;                           \
            uint32_t kj = 0u;                                                                      \
            for (; kj + 4u <= bk; kj += 4u) {                                                      \
                const KV_T *k0 = k_head + (uint64_t)(pos + kj + 0u) * krs64;                       \
                const KV_T *k1 = k_head + (uint64_t)(pos + kj + 1u) * krs64;                       \
                const KV_T *k2 = k_head + (uint64_t)(pos + kj + 2u) * krs64;                       \
                const KV_T *k3 = k_head + (uint64_t)(pos + kj + 3u) * krs64;                       \
                vf32_t d00 = v_splat_f32(0.0f), d01 = v_splat_f32(0.0f);                           \
                vf32_t d02 = v_splat_f32(0.0f), d03 = v_splat_f32(0.0f);                           \
                vf32_t d10 = v_splat_f32(0.0f), d11 = v_splat_f32(0.0f);                           \
                vf32_t d12 = v_splat_f32(0.0f), d13 = v_splat_f32(0.0f);                           \
                for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                              \
                    vf32_t vq0 = v_load_f32(q + 0u * (DK) + d);                                    \
                    vf32_t vq1 = v_load_f32(q + 1u * (DK) + d);                                    \
                    vf32_t vk0 = VLOAD_KV(k0 + d);                                                 \
                    d00 = d00 + vq0 * vk0;                                                         \
                    d10 = d10 + vq1 * vk0;                                                         \
                    vf32_t vk1 = VLOAD_KV(k1 + d);                                                 \
                    d01 = d01 + vq0 * vk1;                                                         \
                    d11 = d11 + vq1 * vk1;                                                         \
                    vf32_t vk2 = VLOAD_KV(k2 + d);                                                 \
                    d02 = d02 + vq0 * vk2;                                                         \
                    d12 = d12 + vq1 * vk2;                                                         \
                    vf32_t vk3 = VLOAD_KV(k3 + d);                                                 \
                    d03 = d03 + vq0 * vk3;                                                         \
                    d13 = d13 + vq1 * vk3;                                                         \
                }                                                                                  \
                sp[0u * 32u + kj + 0u] = hsum_f32(d00);                                            \
                sp[0u * 32u + kj + 1u] = hsum_f32(d01);                                            \
                sp[0u * 32u + kj + 2u] = hsum_f32(d02);                                            \
                sp[0u * 32u + kj + 3u] = hsum_f32(d03);                                            \
                sp[1u * 32u + kj + 0u] = hsum_f32(d10);                                            \
                sp[1u * 32u + kj + 1u] = hsum_f32(d11);                                            \
                sp[1u * 32u + kj + 2u] = hsum_f32(d12);                                            \
                sp[1u * 32u + kj + 3u] = hsum_f32(d13);                                            \
            }                                                                                      \
            for (; kj < bk; ++kj) {                                                                \
                const KV_T *kk = k_head + (uint64_t)(pos + kj) * krs64;                            \
                vf32_t d0 = v_splat_f32(0.0f);                                                     \
                vf32_t d1 = v_splat_f32(0.0f);                                                     \
                for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                              \
                    vf32_t vk = VLOAD_KV(kk + d);                                                  \
                    d0 = d0 + v_load_f32(q + 0u * (DK) + d) * vk;                                  \
                    d1 = d1 + v_load_f32(q + 1u * (DK) + d) * vk;                                  \
                }                                                                                  \
                sp[0u * 32u + kj] = hsum_f32(d0);                                                  \
                sp[1u * 32u + kj] = hsum_f32(d1);                                                  \
            }                                                                                      \
                                                                                                   \
            bool interior = (pos >= common_start) && (pos + bk <= common_end);                     \
            for (uint32_t r = 0u; r < 2u; ++r) {                                                   \
                float alpha = softmax_tile_row_inplace(sp + (size_t)r * 32u, bk, 32u, scale, pos,  \
                                                       rr[r].start, rr[r].len, interior, &m[r],    \
                                                       &l[r]);                                     \
                if (alpha != 1.0f) {                                                               \
                    float *ar = acc + (size_t)r * (DV);                                            \
                    vf32_t va = v_splat_f32(alpha);                                                \
                    for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                          \
                        v_store_f32(ar + d, v_load_f32(ar + d) * va);                              \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            uint32_t vj = 0u;                                                                      \
            for (; vj + 2u <= bk; vj += 2u) {                                                      \
                const KV_T *v0 = v_head + (uint64_t)(pos + vj + 0u) * vrs64;                       \
                const KV_T *v1 = v_head + (uint64_t)(pos + vj + 1u) * vrs64;                       \
                vf32_t w00 = v_splat_f32(sp[0u * 32u + vj + 0u]);                                  \
                vf32_t w01 = v_splat_f32(sp[0u * 32u + vj + 1u]);                                  \
                vf32_t w10 = v_splat_f32(sp[1u * 32u + vj + 0u]);                                  \
                vf32_t w11 = v_splat_f32(sp[1u * 32u + vj + 1u]);                                  \
                for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                              \
                    vf32_t vv0 = VLOAD_KV(v0 + d);                                                 \
                    vf32_t vv1 = VLOAD_KV(v1 + d);                                                 \
                    v_store_f32(acc + 0u * (DV) + d,                                               \
                                v_load_f32(acc + 0u * (DV) + d) + w00 * vv0 + w01 * vv1);          \
                    v_store_f32(acc + 1u * (DV) + d,                                               \
                                v_load_f32(acc + 1u * (DV) + d) + w10 * vv0 + w11 * vv1);          \
                }                                                                                  \
            }                                                                                      \
            for (; vj < bk; ++vj) {                                                                \
                const KV_T *vrow = v_head + (uint64_t)(pos + vj) * vrs64;                          \
                vf32_t w0 = v_splat_f32(sp[0u * 32u + vj]);                                        \
                vf32_t w1 = v_splat_f32(sp[1u * 32u + vj]);                                        \
                for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                              \
                    vf32_t vd = VLOAD_KV(vrow + d);                                                \
                    v_store_f32(acc + 0u * (DV) + d, v_load_f32(acc + 0u * (DV) + d) + w0 * vd);   \
                    v_store_f32(acc + 1u * (DV) + d, v_load_f32(acc + 1u * (DV) + d) + w1 * vd);   \
                }                                                                                  \
            }                                                                                      \
            pos += bk;                                                                             \
        }                                                                                          \
                                                                                                   \
        for (uint32_t r = 0u; r < 2u; ++r) {                                                       \
            float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;                                      \
            vf32_t vinv = v_splat_f32(inv);                                                        \
            const float *ar = acc + (size_t)r * (DV);                                              \
            float *op = o_base + (uint64_t)r * os64;                                               \
            for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                                  \
                v_store_f32(op + d, v_load_f32(ar + d) * vinv);                                    \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_QM_M4_K2_V2(attn_qm_d64_f32, 64u, 64u, float, v_load_f32)
VELRI_DEFINE_ATTN_QM_M4_K2_V2(attn_qm_d64_f16kv, 64u, 64u, uint16_t, v_load_f16_f32)
VELRI_DEFINE_ATTN_QM_M2_K4(attn_qm_d128_f32, 128u, 128u, float, v_load_f32)
VELRI_DEFINE_ATTN_QM_M2_K4(attn_qm_d128_f16kv, 128u, 128u, uint16_t, v_load_f16_f32)
VELRI_DEFINE_ATTN_QM_M2_K4(attn_qm_d256_f32, 256u, 256u, float, v_load_f32)
VELRI_DEFINE_ATTN_QM_M2_K4(attn_qm_d256_f16kv, 256u, 256u, uint16_t, v_load_f16_f32)

#undef VELRI_DEFINE_ATTN_QM_M4_K2_V2
#undef VELRI_DEFINE_ATTN_QM_M2_K4

/* ============================================================================
 * 4. BLIS-GEMM Prefill Flash SDPA Microkernels (AVX2 / AVX-512)
 *    Reuses `linear_shared.h`'s `pack_b_*` + zero-spill `gemm_mk_f32` for both
 *    QK^T and PV, keeping Q/Kt/SP/Acc resident inside L1D (<= 49 KiB).
 * ============================================================================ */

#if VELRI_NR_F32 >= 32

#define VELRI_DEFINE_ATTN_GEMM_FIXED(FN_NAME, DK, DV, BK, QT, KV_T, PACK_B_FN, VLOAD_KV, IS_F16)   \
    static VELRI_ATTN_NOINLINE void FN_NAME(const float *q_base, uint64_t qs64,                    \
                                            const KV_T *k_head, uint64_t krs64,                    \
                                            const KV_T *v_head, uint64_t vrs64, float *o_base,     \
                                            uint64_t os64, float scale, uint32_t kv_pos,           \
                                            uint32_t t0, uint32_t active_t,                        \
                                            uint32_t sliding_window, uint32_t causal) {            \
        static_assert(((DK) % VELRI_VEC_F32) == 0u);                                               \
        static_assert(((DV) % VELRI_NR_F32) == 0u);                                                \
        static_assert(((BK) % VELRI_VEC_F32) == 0u);                                               \
        static_assert((DK) >= VELRI_NR_F32);                                                       \
        uint32_t r_start[QT];                                                                      \
        uint32_t r_len[QT];                                                                        \
        uint32_t start_all = 0xFFFFFFFFu;                                                          \
        uint32_t end_all = 0u;                                                                     \
        uint32_t common_start = 0u;                                                                \
        uint32_t common_end = 0xFFFFFFFFu;                                                         \
        for (uint32_t q = 0u; q < (QT); ++q) {                                                     \
            velri_dense_key_iter it = velri_make_dense_key_iter(                                   \
                kv_pos, t0 + q, active_t, 0xFFFFFFFFu, sliding_window, causal);                    \
            uint32_t rs = it.start;                                                                \
            uint32_t re = it.start + it.len;                                                       \
            r_start[q] = rs;                                                                       \
            r_len[q] = it.len;                                                                     \
            if (it.len > 0u) {                                                                     \
                if (rs < start_all) start_all = rs;                                                \
                if (re > end_all) end_all = re;                                                    \
            }                                                                                      \
            if (rs > common_start) common_start = rs;                                              \
            if (re < common_end) common_end = re;                                                  \
        }                                                                                          \
        if (start_all >= end_all) {                                                                \
            for (uint32_t q = 0u; q < (QT); ++q) {                                                 \
                memset(o_base + (uint64_t)q * os64, 0, (size_t)(DV) * sizeof(float));              \
            }                                                                                      \
            return;                                                                                \
        }                                                                                          \
                                                                                                   \
        alignas(64) float q_buf[(QT) * (DK)];                                                      \
        alignas(64) float kt[(DK) * (BK)];                                                         \
        alignas(64) float sp[(QT) * (BK)];                                                         \
        alignas(64) float acc[(QT) * (DV)];                                                        \
                                                                                                   \
        for (uint32_t q = 0u; q < (QT); ++q) {                                                     \
            const float *qp = q_base + (uint64_t)q * qs64;                                         \
            float *dst = q_buf + (size_t)q * (DK);                                                 \
            for (uint32_t d = 0u; d < (DK); d += VELRI_VEC_F32) {                                  \
                v_store_f32(dst + d, v_load_f32(qp + d));                                          \
            }                                                                                      \
        }                                                                                          \
                                                                                                   \
        float m[QT];                                                                               \
        float l[QT];                                                                               \
        for (uint32_t q = 0u; q < (QT); ++q) {                                                     \
            m[q] = VELRI_MATH_NEG_INF_SENTINEL;                                                    \
            l[q] = 0.0f;                                                                           \
        }                                                                                          \
                                                                                                   \
        const uint32_t k_pv_nr = (uint32_t)VELRI_NR_F32;                                           \
        const bool direct_v = (!(IS_F16)) && ((DV) <= 128u) && (vrs64 == (uint64_t)(DV));          \
                                                                                                   \
        for (uint32_t pos = start_all; pos < end_all;) {                                           \
            uint32_t bk = (end_all - pos < (BK)) ? (end_all - pos) : (BK);                         \
            bool first_tile = (pos == start_all);                                                  \
                                                                                                   \
            /* 1. Pack K[pos..pos+bk) into kt[DK x BK] and compute S[QT x BK] = Q * K^T. */        \
            PACK_B_FN(k_head, (uint32_t)krs64, pos, bk, 0u, DK, kt, BK);                           \
            gemm_mk_f32(QT, BK, q_buf, DK, kt, BK, sp, BK, sp, BK, DK, true);                      \
                                                                                                   \
            /* 2. Online softmax per query row (in-place scores -> probs). */                      \
            bool interior = (pos >= common_start) && (pos + bk <= common_end);                     \
            for (uint32_t r = 0u; r < (QT); ++r) {                                                 \
                float alpha = softmax_tile_row_inplace(sp + (size_t)r * (BK), bk, BK, scale, pos,  \
                                                       r_start[r], r_len[r], interior, &m[r],      \
                                                       &l[r]);                                     \
                if (!first_tile && alpha != 1.0f) {                                                \
                    float *ar = acc + (size_t)r * (DV);                                            \
                    vf32_t va = v_splat_f32(alpha);                                                \
                    for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                          \
                        v_store_f32(ar + d, v_load_f32(ar + d) * va);                              \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            /* 3. PV: acc[QT x DV] += probs[QT x bk] * V[pos..pos+bk, 0..DV). */                   \
            if (direct_v) {                                                                        \
                const float *vp =                                                                  \
                    (const float *)(const void *)v_head + (uint64_t)pos * vrs64;                   \
                gemm_mk_f32(QT, DV, sp, BK, vp, (uint32_t)vrs64, acc, DV, acc, DV, bk,             \
                            first_tile);                                                           \
            } else {                                                                               \
                for (uint32_t d0 = 0u; d0 < (DV); d0 += k_pv_nr) {                                 \
                    for (uint32_t j = 0u; j < bk; ++j) {                                           \
                        const KV_T *vj = v_head + (uint64_t)(pos + j) * vrs64 + d0;                \
                        float *vt = kt + (size_t)j * k_pv_nr;                                      \
                        for (uint32_t d = 0u; d < k_pv_nr; d += VELRI_VEC_F32) {                   \
                            v_store_f32(vt + d, VLOAD_KV(vj + d));                                 \
                        }                                                                          \
                    }                                                                              \
                    gemm_mk_f32(QT, k_pv_nr, sp, BK, kt, k_pv_nr, acc + d0, DV, acc + d0, DV, bk,  \
                                first_tile);                                                       \
                }                                                                                  \
            }                                                                                      \
            pos += bk;                                                                             \
        }                                                                                          \
                                                                                                   \
        for (uint32_t q = 0u; q < (QT); ++q) {                                                     \
            float inv = (l[q] > 0.0f) ? (1.0f / l[q]) : 0.0f;                                      \
            vf32_t vinv = v_splat_f32(inv);                                                        \
            const float *ar = acc + (size_t)q * (DV);                                              \
            float *op = o_base + (uint64_t)q * os64;                                               \
            for (uint32_t d = 0u; d < (DV); d += VELRI_VEC_F32) {                                  \
                v_store_f32(op + d, v_load_f32(ar + d) * vinv);                                    \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d64_qt32_f32, 64u, 64u, VELRI_ATTN_BK_SMALL, 32u, float,
                             pack_b_f32, v_load_f32, 0)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d64_qt16_f32, 64u, 64u, VELRI_ATTN_BK_SMALL, 16u, float,
                             pack_b_f32, v_load_f32, 0)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d128_qt16_f32, 128u, 128u, 32u, 16u, float, pack_b_f32,
                             v_load_f32, 0)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d256_qt8_f32, 256u, 256u, 32u, 8u, float, pack_b_f32,
                             v_load_f32, 0)

VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d64_qt32_f16kv, 64u, 64u, VELRI_ATTN_BK_SMALL, 32u, uint16_t,
                             pack_b_f16_f32, v_load_f16_f32, 1)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d64_qt16_f16kv, 64u, 64u, VELRI_ATTN_BK_SMALL, 16u, uint16_t,
                             pack_b_f16_f32, v_load_f16_f32, 1)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d128_qt16_f16kv, 128u, 128u, 32u, 16u, uint16_t,
                             pack_b_f16_f32, v_load_f16_f32, 1)
VELRI_DEFINE_ATTN_GEMM_FIXED(attn_gemm_d256_qt8_f16kv, 256u, 256u, 32u, 8u, uint16_t,
                             pack_b_f16_f32, v_load_f16_f32, 1)

#undef VELRI_DEFINE_ATTN_GEMM_FIXED
#endif /* VELRI_NR_F32 >= 32 */

/* ============================================================================
 * 5. Exported Dense Flash SDPA Entrypoints (4 symbols)
 * ============================================================================ */

#if VELRI_NR_F32 >= 32
#define VELRI_ATTN_RUN_FIXED_D(SUFFIX, q_head, qs64, k_head, krs64, v_head, vrs64, o_head, os64,   \
                               t_var, t_hi, active_t, kv_pos, scale, sw, causal_bit, dk)           \
    do {                                                                                           \
        if ((dk) == 64u) {                                                                         \
            for (; (t_hi) - (t_var) >= 32u; (t_var) += 32u) {                                      \
                attn_gemm_d64_qt32_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64),         \
                                            (k_head), (krs64), (v_head), (vrs64),                  \
                                            (o_head) + (uint64_t)(t_var) * (os64), (os64),         \
                                            (scale), (kv_pos), (t_var), (active_t), (sw),          \
                                            (causal_bit));                                         \
            }                                                                                      \
            for (; (t_hi) - (t_var) >= 16u; (t_var) += 16u) {                                      \
                attn_gemm_d64_qt16_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64),         \
                                            (k_head), (krs64), (v_head), (vrs64),                  \
                                            (o_head) + (uint64_t)(t_var) * (os64), (os64),         \
                                            (scale), (kv_pos), (t_var), (active_t), (sw),          \
                                            (causal_bit));                                         \
            }                                                                                      \
            for (; (t_hi) - (t_var) >= 4u; (t_var) += 4u) {                                        \
                attn_qm_d64_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),      \
                                     (krs64), (v_head), (vrs64),                                   \
                                     (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),       \
                                     (kv_pos), (t_var), (active_t), (sw), (causal_bit));           \
            }                                                                                      \
        } else if ((dk) == 128u) {                                                                 \
            for (; (t_hi) - (t_var) >= 16u; (t_var) += 16u) {                                      \
                attn_gemm_d128_qt16_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64),        \
                                             (k_head), (krs64), (v_head), (vrs64),                 \
                                             (o_head) + (uint64_t)(t_var) * (os64), (os64),        \
                                             (scale), (kv_pos), (t_var), (active_t), (sw),         \
                                             (causal_bit));                                        \
            }                                                                                      \
            for (; (t_hi) - (t_var) >= 2u; (t_var) += 2u) {                                        \
                attn_qm_d128_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),     \
                                      (krs64), (v_head), (vrs64),                                  \
                                      (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),      \
                                      (kv_pos), (t_var), (active_t), (sw), (causal_bit));          \
            }                                                                                      \
        } else if ((dk) == 256u) {                                                                 \
            for (; (t_hi) - (t_var) >= 8u; (t_var) += 8u) {                                        \
                attn_gemm_d256_qt8_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64),         \
                                            (k_head), (krs64), (v_head), (vrs64),                  \
                                            (o_head) + (uint64_t)(t_var) * (os64), (os64),         \
                                            (scale), (kv_pos), (t_var), (active_t), (sw),          \
                                            (causal_bit));                                         \
            }                                                                                      \
            for (; (t_hi) - (t_var) >= 2u; (t_var) += 2u) {                                        \
                attn_qm_d256_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),     \
                                      (krs64), (v_head), (vrs64),                                  \
                                      (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),      \
                                      (kv_pos), (t_var), (active_t), (sw), (causal_bit));          \
            }                                                                                      \
        }                                                                                          \
    } while (0)
#else
#define VELRI_ATTN_RUN_FIXED_D(SUFFIX, q_head, qs64, k_head, krs64, v_head, vrs64, o_head, os64,   \
                               t_var, t_hi, active_t, kv_pos, scale, sw, causal_bit, dk)           \
    do {                                                                                           \
        if ((dk) == 64u) {                                                                         \
            for (; (t_hi) - (t_var) >= 4u; (t_var) += 4u) {                                        \
                attn_qm_d64_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),      \
                                     (krs64), (v_head), (vrs64),                                   \
                                     (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),       \
                                     (kv_pos), (t_var), (active_t), (sw), (causal_bit));           \
            }                                                                                      \
        } else if ((dk) == 128u) {                                                                 \
            for (; (t_hi) - (t_var) >= 2u; (t_var) += 2u) {                                        \
                attn_qm_d128_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),     \
                                      (krs64), (v_head), (vrs64),                                  \
                                      (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),      \
                                      (kv_pos), (t_var), (active_t), (sw), (causal_bit));          \
            }                                                                                      \
        } else if ((dk) == 256u) {                                                                 \
            for (; (t_hi) - (t_var) >= 2u; (t_var) += 2u) {                                        \
                attn_qm_d256_##SUFFIX((q_head) + (uint64_t)(t_var) * (qs64), (qs64), (k_head),     \
                                      (krs64), (v_head), (vrs64),                                  \
                                      (o_head) + (uint64_t)(t_var) * (os64), (os64), (scale),      \
                                      (kv_pos), (t_var), (active_t), (sw), (causal_bit));          \
            }                                                                                      \
        }                                                                                          \
    } while (0)
#endif

#define VELRI_DEFINE_ATTN_DENSE(EXPORT_NAME, MAX_D, USE_FIXED_D, KV_T, CORE_FN, SUFFIX)            \
    void VELRI_CPU_FN(EXPORT_NAME)(                                                                \
        const float *q, uint32_t q_stride, const KV_T *k_cache, uint32_t k_head_stride,            \
        uint32_t k_row_stride, const KV_T *v_cache, uint32_t v_head_stride, uint32_t v_row_stride, \
        float *out, uint32_t o_stride, uint32_t w0, uint32_t w1, uint32_t active_t,                \
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t d_k, uint32_t d_v, uint32_t kv_pos,        \
        float scale, uint32_t sliding_window, uint32_t causal_flags, uint32_t cache_cap) {         \
        if (d_k == 0u || d_k > (MAX_D) || d_v == 0u || d_v > (MAX_D) || n_heads == 0u ||           \
            n_kv_heads == 0u || n_heads < n_kv_heads || active_t == 0u) {                          \
            return;                                                                                \
        }                                                                                          \
        uint32_t causal_bit = causal_flags & 1u;                                                   \
        bool ring_wrapped = ((causal_flags & 2u) != 0u) && (cache_cap > 0u) &&                     \
                            ((uint64_t)kv_pos + (uint64_t)active_t > (uint64_t)cache_cap);         \
        uint32_t iter_cap = ((causal_flags & 2u) != 0u) ? cache_cap : 0xFFFFFFFFu;                 \
        uint32_t heads_per_kv = n_heads / n_kv_heads;                                              \
        uint64_t qs64 = (uint64_t)q_stride;                                                        \
        uint64_t os64 = (uint64_t)o_stride;                                                        \
        uint64_t khs64 = (uint64_t)k_head_stride;                                                  \
        uint64_t krs64 = (uint64_t)k_row_stride;                                                   \
        uint64_t vhs64 = (uint64_t)v_head_stride;                                                  \
        uint64_t vrs64 = (uint64_t)v_row_stride;                                                   \
        uint64_t dk64 = (uint64_t)d_k;                                                             \
        uint64_t dv64 = (uint64_t)d_v;                                                             \
                                                                                                   \
        uint32_t w = w0;                                                                           \
        while (w < w1) {                                                                           \
            uint32_t h = w / active_t;                                                             \
            uint32_t t_lo = w - h * active_t;                                                      \
            uint32_t rem_t = active_t - t_lo;                                                      \
            uint32_t count = (rem_t < (w1 - w)) ? rem_t : (w1 - w);                                \
            uint32_t t_hi = t_lo + count;                                                          \
            uint32_t kvh = h / heads_per_kv;                                                       \
                                                                                                   \
            const KV_T *k_head = k_cache + (uint64_t)kvh * khs64;                                  \
            const KV_T *v_head = v_cache + (uint64_t)kvh * vhs64;                                  \
            uint64_t q_h_off = (uint64_t)h * dk64;                                                 \
            uint64_t o_h_off = (uint64_t)h * dv64;                                                 \
                                                                                                   \
            uint32_t t = t_lo;                                                                     \
            if ((USE_FIXED_D) && !ring_wrapped && d_k == d_v) {                                    \
                VELRI_ATTN_RUN_FIXED_D(SUFFIX, q + q_h_off, qs64, k_head, krs64, v_head, vrs64,    \
                                       out + o_h_off, os64, t, t_hi, active_t, kv_pos, scale,      \
                                       sliding_window, causal_bit, d_k);                           \
            } else {                                                                               \
                (void)causal_bit;                                                                  \
            }                                                                                      \
            for (; t < t_hi; ++t) {                                                                \
                velri_dense_key_iter iter = velri_make_dense_key_iter(                             \
                    kv_pos, t, active_t, iter_cap, sliding_window, causal_flags);                  \
                CORE_FN(q + (uint64_t)t * qs64 + q_h_off, k_head, krs64, v_head, vrs64,            \
                        out + (uint64_t)t * os64 + o_h_off, d_k, d_v, scale, iter, false);         \
            }                                                                                      \
            w += count;                                                                            \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_DENSE(attention_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM, 1, float,
                        attn_core_dense_small_f32, f32)
VELRI_DEFINE_ATTN_DENSE(attention_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM, 1, uint16_t,
                        attn_core_dense_small_f16kv, f16kv)
VELRI_DEFINE_ATTN_DENSE(attention_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM, 0, float,
                        attn_core_dense_wide_f32, f32)
VELRI_DEFINE_ATTN_DENSE(attention_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM, 0, uint16_t,
                        attn_core_dense_wide_f16kv, f16kv)

#undef VELRI_ATTN_RUN_FIXED_D
#undef VELRI_DEFINE_ATTN_DENSE

/* ============================================================================
 * 6. Exported FlashDecoding Split-KV Phase 1 & Phase 2 Reduce (5 symbols)
 * ============================================================================ */

#define VELRI_DEFINE_ATTN_SPLITKV(EXPORT_NAME, MAX_D, KV_T, CORE_FN)                               \
    void VELRI_CPU_FN(EXPORT_NAME)(                                                                \
        const float *q, uint32_t q_stride, const KV_T *k_cache, uint32_t k_head_stride,            \
        uint32_t k_row_stride, const KV_T *v_cache, uint32_t v_head_stride, uint32_t v_row_stride, \
        float *partials, uint32_t partial_stride, uint32_t task0, uint32_t task1,                  \
        uint32_t n_splits, uint32_t active_t, uint32_t n_heads, uint32_t n_kv_heads,               \
        uint32_t d_k, uint32_t d_v, uint32_t kv_pos, float scale, uint32_t sliding_window,         \
        uint32_t causal_flags, uint32_t cache_cap) {                                               \
        if (d_k == 0u || d_k > (MAX_D) || d_v == 0u || d_v > (MAX_D) || n_heads == 0u ||           \
            n_kv_heads == 0u || n_heads < n_kv_heads || active_t == 0u || n_splits == 0u) {        \
            return;                                                                                \
        }                                                                                          \
        uint32_t iter_cap = ((causal_flags & 2u) != 0u) ? cache_cap : 0xFFFFFFFFu;                 \
        uint32_t heads_per_kv = n_heads / n_kv_heads;                                              \
        uint64_t qs64 = (uint64_t)q_stride;                                                        \
        uint64_t khs64 = (uint64_t)k_head_stride;                                                  \
        uint64_t krs64 = (uint64_t)k_row_stride;                                                   \
        uint64_t vhs64 = (uint64_t)v_head_stride;                                                  \
        uint64_t vrs64 = (uint64_t)v_row_stride;                                                   \
        uint64_t dk64 = (uint64_t)d_k;                                                             \
        uint64_t ps64 = (uint64_t)partial_stride;                                                  \
                                                                                                   \
        for (uint32_t task = task0; task < task1; ++task) {                                        \
            uint32_t qh = task / n_splits;                                                         \
            uint32_t split = task - qh * n_splits;                                                 \
            uint32_t h = qh / active_t;                                                            \
            uint32_t t = qh - h * active_t;                                                        \
            uint32_t kvh = h / heads_per_kv;                                                       \
                                                                                                   \
            velri_dense_key_iter full = velri_make_dense_key_iter(                                 \
                kv_pos, t, active_t, iter_cap, sliding_window, causal_flags);                      \
            uint32_t k0 =                                                                          \
                (uint32_t)(((uint64_t)full.len * (uint64_t)split) / (uint64_t)n_splits);           \
            uint32_t k1 =                                                                          \
                (uint32_t)(((uint64_t)full.len * (uint64_t)(split + 1u)) / (uint64_t)n_splits);    \
            velri_dense_key_iter sub = velri_dense_key_sub_range(full, k0, k1 - k0);               \
                                                                                                   \
            const KV_T *k_head = k_cache + (uint64_t)kvh * khs64;                                  \
            const KV_T *v_head = v_cache + (uint64_t)kvh * vhs64;                                  \
            float *p_slot = partials + (uint64_t)task * ps64;                                      \
            CORE_FN(q + (uint64_t)t * qs64 + (uint64_t)h * dk64, k_head, krs64, v_head, vrs64,     \
                    p_slot, d_k, d_v, scale, sub, true);                                           \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_SPLITKV(attention_splitkv_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM, float,
                          attn_core_dense_small_f32)
VELRI_DEFINE_ATTN_SPLITKV(attention_splitkv_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM, uint16_t,
                          attn_core_dense_small_f16kv)
VELRI_DEFINE_ATTN_SPLITKV(attention_splitkv_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM, float,
                          attn_core_dense_wide_f32)
VELRI_DEFINE_ATTN_SPLITKV(attention_splitkv_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM, uint16_t,
                          attn_core_dense_wide_f16kv)

#undef VELRI_DEFINE_ATTN_SPLITKV

void VELRI_CPU_FN(attention_splitkv_reduce_f32)(const float *partials, uint32_t partial_stride,
                                                float *out, uint32_t o_stride, uint32_t w0,
                                                uint32_t w1, uint32_t n_splits, uint32_t active_t,
                                                uint32_t d_v) {
    if (active_t == 0u || n_splits == 0u || d_v == 0u) {
        return;
    }
    uint64_t ps64 = (uint64_t)partial_stride;
    uint64_t os64 = (uint64_t)o_stride;
    uint64_t dv64 = (uint64_t)d_v;

    for (uint32_t w = w0; w < w1; ++w) {
        uint32_t h = w / active_t;
        uint32_t t = w - h * active_t;
        float *op = out + (uint64_t)t * os64 + (uint64_t)h * dv64;
        uint64_t base_task = (uint64_t)w * (uint64_t)n_splits;

        float global_m = VELRI_MATH_NEG_INF_SENTINEL;
        bool any_valid = false;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float *ps = partials + (base_task + (uint64_t)s) * ps64;
            float ms = ps[d_v];
            float ls = ps[d_v + 1u];
            if (ls > 0.0f && ms > VELRI_MATH_NEG_INF_CUTOFF) {
                if (ms > global_m) {
                    global_m = ms;
                }
                any_valid = true;
            }
        }
        memset(op, 0, (size_t)d_v * sizeof(float));
        if (!any_valid) {
            continue;
        }

        float total_l = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float *ps = partials + (base_task + (uint64_t)s) * ps64;
            float ms = ps[d_v];
            float ls = ps[d_v + 1u];
            if (ls <= 0.0f || ms <= VELRI_MATH_NEG_INF_CUTOFF) {
                continue;
            }
            float ws = (ms == global_m) ? 1.0f : fast_expf(ms - global_m);
            total_l += ls * ws;
            vf32_t vws = v_splat_f32(ws);
            uint32_t d = 0u;
            for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {
                v_store_f32(op + d, v_load_f32(op + d) + v_load_f32(ps + d) * vws);
            }
            for (; d < d_v; ++d) {
                op[d] += ps[d] * ws;
            }
        }

        float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
        vf32_t vinv = v_splat_f32(inv_l);
        uint32_t d = 0u;
        for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {
            v_store_f32(op + d, v_load_f32(op + d) * vinv);
        }
        for (; d < d_v; ++d) {
            op[d] *= inv_l;
        }
    }
}

/* ============================================================================
 * 7. Exported Block-Paged Ragged-Batch Attention Entrypoints (4 symbols)
 * ============================================================================ */

#define VELRI_DEFINE_ATTN_PAGED(EXPORT_NAME, MAX_D, KV_T, CORE_FN)                                 \
    void VELRI_CPU_FN(EXPORT_NAME)(                                                                \
        const float *q_row, const KV_T *k_cache, uint32_t k_head_stride, uint32_t k_row_stride,    \
        const KV_T *v_cache, uint32_t v_head_stride, uint32_t v_row_stride, float *out_row,        \
        const uint32_t *block_table, uint32_t bt_off, uint32_t kv_len_before, uint32_t local_t,    \
        uint32_t seq_len, uint32_t block_shift, uint32_t block_mask, uint32_t h0, uint32_t h1,     \
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t d_k, uint32_t d_v, float scale,            \
        uint32_t sliding_window, uint32_t causal) {                                                \
        if (d_k == 0u || d_k > (MAX_D) || d_v == 0u || d_v > (MAX_D) || n_heads == 0u ||           \
            n_kv_heads == 0u || n_heads < n_kv_heads || h0 >= h1) {                                \
            return;                                                                                \
        }                                                                                          \
        uint32_t heads_per_kv = n_heads / n_kv_heads;                                              \
        uint64_t khs64 = (uint64_t)k_head_stride;                                                  \
        uint64_t krs64 = (uint64_t)k_row_stride;                                                   \
        uint64_t vhs64 = (uint64_t)v_head_stride;                                                  \
        uint64_t vrs64 = (uint64_t)v_row_stride;                                                   \
        uint64_t dk64 = (uint64_t)d_k;                                                             \
        uint64_t dv64 = (uint64_t)d_v;                                                             \
                                                                                                   \
        velri_paged_key_iter iter = velri_make_paged_key_iter(                                     \
            block_table ? (block_table + (uint64_t)bt_off) : nullptr, kv_len_before, local_t,      \
            seq_len, sliding_window, causal, block_shift, block_mask);                             \
                                                                                                   \
        for (uint32_t h = h0; h < h1; ++h) {                                                       \
            uint32_t kvh = h / heads_per_kv;                                                       \
            CORE_FN(q_row + (uint64_t)h * dk64, k_cache + (uint64_t)kvh * khs64, krs64,            \
                    v_cache + (uint64_t)kvh * vhs64, vrs64, out_row + (uint64_t)h * dv64, d_k,     \
                    d_v, scale, iter, false);                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_PAGED(attention_paged_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM, float,
                        attn_core_paged_small_f32)
VELRI_DEFINE_ATTN_PAGED(attention_paged_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM, uint16_t,
                        attn_core_paged_small_f16kv)
VELRI_DEFINE_ATTN_PAGED(attention_paged_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM, float,
                        attn_core_paged_wide_f32)
VELRI_DEFINE_ATTN_PAGED(attention_paged_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM, uint16_t,
                        attn_core_paged_wide_f16kv)

#undef VELRI_DEFINE_ATTN_PAGED

/* ============================================================================
 * 8. Exported Sparse-Block Flash Attention Entrypoints (4 symbols)
 * ============================================================================ */

enum { CPU_SPARSE_DEDUP_CAP = 1024u };

static inline bool sparse_block_seen_before(const int32_t *sb_row, uint32_t k, int32_t b) {
    for (uint32_t p = 0u; p < k; ++p) {
        if (sb_row[p] == b) {
            return true;
        }
    }
    return false;
}

/* Filter valid visible blocks into `out_blks`, sort ascending with 0-alloc heapsort, and
 * compact duplicates in O(K log K). Returns count of unique valid blocks (`<= cap`). */
static uint32_t sparse_dedup_blocks(const int32_t *sb_row, uint32_t k_blocks, uint32_t block_size,
                                    uint32_t min_j, uint32_t eff_lim, uint32_t *out_blks) {
    uint32_t n = 0u;
    for (uint32_t k = 0u; k < k_blocks; ++k) {
        int32_t b = sb_row[k];
        if (b < 0) continue;
        uint32_t ub = (uint32_t)b;
        uint64_t b_start = (uint64_t)ub * (uint64_t)block_size;
        if (b_start >= (uint64_t)eff_lim) continue;
        uint64_t b_end = b_start + (uint64_t)block_size;
        if (b_end <= (uint64_t)min_j) continue;
        out_blks[n++] = ub;
    }
    if (n <= 1u) {
        return n;
    }
    /* In-place max-heapsort ascending (0 B heap alloc, O(n log n) worst-case). */
    for (uint32_t i = n / 2u; i > 0u; --i) {
        uint32_t p = i - 1u;
        for (;;) {
            uint32_t l = 2u * p + 1u;
            if (l >= n) break;
            uint32_t r = l + 1u;
            uint32_t best = (r < n && out_blks[r] > out_blks[l]) ? r : l;
            if (out_blks[p] >= out_blks[best]) break;
            uint32_t tmp = out_blks[p];
            out_blks[p] = out_blks[best];
            out_blks[best] = tmp;
            p = best;
        }
    }
    for (uint32_t end = n; end > 1u; --end) {
        uint32_t tmp = out_blks[0];
        out_blks[0] = out_blks[end - 1u];
        out_blks[end - 1u] = tmp;
        uint32_t m = end - 1u;
        uint32_t p = 0u;
        for (;;) {
            uint32_t l = 2u * p + 1u;
            if (l >= m) break;
            uint32_t r = l + 1u;
            uint32_t best = (r < m && out_blks[r] > out_blks[l]) ? r : l;
            if (out_blks[p] >= out_blks[best]) break;
            uint32_t t2 = out_blks[p];
            out_blks[p] = out_blks[best];
            out_blks[best] = t2;
            p = best;
        }
    }
    /* Adjacent compaction of duplicates. */
    uint32_t uniq = 1u;
    for (uint32_t i = 1u; i < n; ++i) {
        if (out_blks[i] != out_blks[uniq - 1u]) {
            out_blks[uniq++] = out_blks[i];
        }
    }
    return uniq;
}

#define VELRI_DEFINE_ATTN_SPARSE_BATCH(BATCH_FN, KV_T, VLOAD_KV, SLOAD_KV)                         \
    static inline void BATCH_FN(const float *q_ptr, const KV_T *k_head, uint64_t krs64,            \
                                const KV_T *v_head, uint64_t vrs64, const uint32_t *key_ids,       \
                                uint32_t bk, uint32_t d_k, uint32_t d_v, float scale, float *acc,  \
                                float *m_io, float *l_io) {                                        \
        alignas(64) float scores[16];                                                              \
        alignas(64) float probs[16];                                                               \
        float blk_max = VELRI_MATH_NEG_INF_SENTINEL;                                               \
        for (uint32_t kj = 0u; kj < bk; ++kj) {                                                    \
            const KV_T *k_row = k_head + (uint64_t)key_ids[kj] * krs64;                            \
            vf32_t va0 = v_splat_f32(0.0f);                                                        \
            vf32_t va1 = v_splat_f32(0.0f);                                                        \
            uint32_t d = 0u;                                                                       \
            for (; d + 2u * VELRI_VEC_F32 <= d_k; d += 2u * VELRI_VEC_F32) {                       \
                va0 = va0 + v_load_f32(q_ptr + d) * VLOAD_KV(k_row + d);                           \
                va1 = va1 + v_load_f32(q_ptr + d + VELRI_VEC_F32) *                                \
                                VLOAD_KV(k_row + d + VELRI_VEC_F32);                               \
            }                                                                                      \
            for (; d + VELRI_VEC_F32 <= d_k; d += VELRI_VEC_F32) {                                 \
                va0 = va0 + v_load_f32(q_ptr + d) * VLOAD_KV(k_row + d);                           \
            }                                                                                      \
            float dot = hsum_f32(va0 + va1);                                                       \
            for (; d < d_k; ++d) {                                                                 \
                dot += q_ptr[d] * SLOAD_KV(k_row[d]);                                              \
            }                                                                                      \
            float s = dot * scale;                                                                 \
            scores[kj] = s;                                                                        \
            if (s > blk_max) blk_max = s;                                                          \
        }                                                                                          \
        float m = *m_io;                                                                           \
        float l = *l_io;                                                                           \
        float m_new = (blk_max > m) ? blk_max : m;                                                 \
        if (l > 0.0f && m_new > m) {                                                               \
            float alpha = fast_expf(m - m_new);                                                    \
            l *= alpha;                                                                            \
            vf32_t va = v_splat_f32(alpha);                                                        \
            uint32_t d = 0u;                                                                       \
            for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                                 \
                v_store_f32(acc + d, v_load_f32(acc + d) * va);                                    \
            }                                                                                      \
            for (; d < d_v; ++d) acc[d] *= alpha;                                                  \
        }                                                                                          \
        vf32_t vm_new = v_splat_f32(m_new);                                                        \
        vf32_t vsum = v_splat_f32(0.0f);                                                           \
        uint32_t j = 0u;                                                                           \
        for (; j + VELRI_VEC_F32 <= bk; j += VELRI_VEC_F32) {                                      \
            vf32_t vp = v_fast_expf(v_load_f32(scores + j) - vm_new);                              \
            v_store_f32(probs + j, vp);                                                            \
            vsum = vsum + vp;                                                                      \
        }                                                                                          \
        float blk_l = hsum_f32(vsum);                                                              \
        for (; j < bk; ++j) {                                                                      \
            float p = fast_expf(scores[j] - m_new);                                                \
            probs[j] = p;                                                                          \
            blk_l += p;                                                                            \
        }                                                                                          \
        l += blk_l;                                                                                \
        for (uint32_t vj = 0u; vj < bk; ++vj) {                                                    \
            float pj = probs[vj];                                                                  \
            vf32_t vpj = v_splat_f32(pj);                                                          \
            const KV_T *v_row = v_head + (uint64_t)key_ids[vj] * vrs64;                            \
            uint32_t d = 0u;                                                                       \
            for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                                 \
                v_store_f32(acc + d, v_load_f32(acc + d) + vpj * VLOAD_KV(v_row + d));             \
            }                                                                                      \
            for (; d < d_v; ++d) acc[d] += pj * SLOAD_KV(v_row[d]);                                \
        }                                                                                          \
        *m_io = m_new;                                                                             \
        *l_io = l;                                                                                 \
    }

VELRI_DEFINE_ATTN_SPARSE_BATCH(attn_sparse_batch_f32, float, v_load_f32, attn_id_f32)
VELRI_DEFINE_ATTN_SPARSE_BATCH(attn_sparse_batch_f16kv, uint16_t, v_load_f16_f32, f16_to_f32)
#undef VELRI_DEFINE_ATTN_SPARSE_BATCH

#define VELRI_DEFINE_ATTN_SPARSE(EXPORT_NAME, MAX_D, KV_T, DENSE_CORE, BATCH_FN)                   \
    static VELRI_ATTN_NOINLINE void EXPORT_NAME##_row(                                             \
        const float *q_ptr, const KV_T *k_head, uint64_t krs64, const KV_T *v_head,                \
        uint64_t vrs64, const int32_t *sb_row, uint32_t k_blocks, const uint32_t *uniq_blks,       \
        uint32_t n_uniq, uint32_t block_size, bool keep_tail, uint32_t min_j, uint32_t lim,        \
        uint32_t d_k, uint32_t d_v, float scale, float *o_ptr) {                                   \
        alignas(64) float acc[MAX_D];                                                              \
        memset(acc, 0, (size_t)d_v * sizeof(float));                                               \
        float m = VELRI_MATH_NEG_INF_SENTINEL;                                                     \
        float l = 0.0f;                                                                            \
        uint32_t tail_start = (lim / block_size) * block_size;                                     \
        uint32_t eff_lim = keep_tail ? tail_start : lim;                                           \
        uint32_t key_ids[16];                                                                      \
        uint32_t bk = 0u;                                                                          \
        if (uniq_blks) {                                                                           \
            for (uint32_t ui = 0u; ui < n_uniq; ++ui) {                                            \
                uint64_t b_start = (uint64_t)uniq_blks[ui] * (uint64_t)block_size;                 \
                uint64_t b_end = b_start + (uint64_t)block_size;                                   \
                if (b_end > (uint64_t)eff_lim) b_end = (uint64_t)eff_lim;                          \
                uint32_t j0 = (b_start < (uint64_t)min_j) ? min_j : (uint32_t)b_start;             \
                uint32_t j1 = (uint32_t)b_end;                                                     \
                for (uint32_t j = j0; j < j1; ++j) {                                               \
                    key_ids[bk++] = j;                                                             \
                    if (bk == 16u) {                                                               \
                        BATCH_FN(q_ptr, k_head, krs64, v_head, vrs64, key_ids, bk, d_k, d_v,       \
                                 scale, acc, &m, &l);                                              \
                        bk = 0u;                                                                   \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
        } else {                                                                                   \
            for (uint32_t k = 0u; k < k_blocks; ++k) {                                             \
                int32_t b = sb_row[k];                                                             \
                if (b < 0) continue;                                                               \
                uint64_t b_start = (uint64_t)(uint32_t)b * (uint64_t)block_size;                   \
                if (b_start >= (uint64_t)eff_lim) continue;                                        \
                uint64_t b_end = b_start + (uint64_t)block_size;                                   \
                if (b_end > (uint64_t)eff_lim) b_end = (uint64_t)eff_lim;                          \
                if (b_end <= (uint64_t)min_j) continue;                                            \
                if (sparse_block_seen_before(sb_row, k, b)) continue;                              \
                uint32_t j0 = (b_start < (uint64_t)min_j) ? min_j : (uint32_t)b_start;             \
                uint32_t j1 = (uint32_t)b_end;                                                     \
                for (uint32_t j = j0; j < j1; ++j) {                                               \
                    key_ids[bk++] = j;                                                             \
                    if (bk == 16u) {                                                               \
                        BATCH_FN(q_ptr, k_head, krs64, v_head, vrs64, key_ids, bk, d_k, d_v,       \
                                 scale, acc, &m, &l);                                              \
                        bk = 0u;                                                                   \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        if (keep_tail && lim > tail_start) {                                                       \
            uint32_t j0 = (tail_start < min_j) ? min_j : tail_start;                               \
            for (uint32_t j = j0; j < lim; ++j) {                                                  \
                key_ids[bk++] = j;                                                                 \
                if (bk == 16u) {                                                                   \
                    BATCH_FN(q_ptr, k_head, krs64, v_head, vrs64, key_ids, bk, d_k, d_v, scale,    \
                             acc, &m, &l);                                                         \
                    bk = 0u;                                                                       \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        if (bk > 0u) {                                                                             \
            BATCH_FN(q_ptr, k_head, krs64, v_head, vrs64, key_ids, bk, d_k, d_v, scale, acc, &m,   \
                     &l);                                                                          \
        }                                                                                          \
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;                                              \
        vf32_t vinv = v_splat_f32(inv_l);                                                          \
        uint32_t d = 0u;                                                                           \
        for (; d + VELRI_VEC_F32 <= d_v; d += VELRI_VEC_F32) {                                     \
            v_store_f32(o_ptr + d, v_load_f32(acc + d) * vinv);                                    \
        }                                                                                          \
        for (; d < d_v; ++d) o_ptr[d] = acc[d] * inv_l;                                            \
    }                                                                                              \
    void VELRI_CPU_FN(EXPORT_NAME)(                                                                \
        const float *q, uint32_t q_stride, const KV_T *k_cache, uint32_t k_head_stride,            \
        uint32_t k_row_stride, const KV_T *v_cache, uint32_t v_head_stride,                        \
        uint32_t v_row_stride, const int32_t *sparse_blocks, uint32_t sb_stride,                   \
        uint32_t k_blocks, uint32_t block_size, uint32_t keep_tail, float *out,                    \
        uint32_t out_stride, uint32_t work0, uint32_t work1, uint32_t active_rows,                 \
        uint32_t n_heads, uint32_t n_kv_heads, uint32_t d_k, uint32_t d_v, uint32_t kv_pos,        \
        float scale, uint32_t sliding_window, uint32_t causal_flags, uint32_t cache_cap) {         \
        if (d_k == 0u || d_k > (MAX_D) || d_v == 0u || d_v > (MAX_D) || n_heads == 0u ||           \
            n_kv_heads == 0u || n_heads < n_kv_heads || work0 >= work1) {                          \
            return;                                                                                \
        }                                                                                          \
        uint32_t heads_per_kv = n_heads / n_kv_heads;                                              \
        uint64_t qs64 = (uint64_t)q_stride;                                                        \
        uint64_t os64 = (uint64_t)out_stride;                                                      \
        uint64_t khs64 = (uint64_t)k_head_stride;                                                  \
        uint64_t krs64 = (uint64_t)k_row_stride;                                                   \
        uint64_t vhs64 = (uint64_t)v_head_stride;                                                  \
        uint64_t vrs64 = (uint64_t)v_row_stride;                                                   \
        uint64_t dk64 = (uint64_t)d_k;                                                             \
        uint64_t dv64 = (uint64_t)d_v;                                                             \
        uint64_t budget = (uint64_t)k_blocks * (uint64_t)block_size;                               \
        uint32_t uniq_buf[CPU_SPARSE_DEDUP_CAP];                                                   \
        uint32_t cached_t = UINT32_MAX;                                                            \
        uint32_t cached_n_uniq = 0u;                                                               \
        for (uint32_t w = work0; w < work1; ++w) {                                                 \
            uint32_t t = w / n_heads;                                                              \
            uint32_t h = w - t * n_heads;                                                          \
            uint32_t kvh = h / heads_per_kv;                                                       \
            const float *qp = q + (uint64_t)t * qs64 + (uint64_t)h * dk64;                         \
            float *op = out + (uint64_t)t * os64 + (uint64_t)h * dv64;                             \
            const KV_T *kh = k_cache + (uint64_t)kvh * khs64;                                      \
            const KV_T *vh = v_cache + (uint64_t)kvh * vhs64;                                      \
            velri_logical_key_range r = velri_make_logical_key_range(                              \
                kv_pos, t, active_rows, cache_cap, sliding_window, causal_flags);                  \
            uint32_t lim = r.start + r.len;                                                        \
            if (block_size == 0u || !sparse_blocks || (uint64_t)lim <= budget) {                   \
                velri_dense_key_iter it = velri_make_dense_key_iter(                               \
                    kv_pos, t, active_rows, cache_cap, sliding_window, causal_flags);              \
                DENSE_CORE(qp, kh, krs64, vh, vrs64, op, d_k, d_v, scale, it, false);              \
            } else {                                                                               \
                const int32_t *sb_row = sparse_blocks + (uint64_t)t * (uint64_t)sb_stride;         \
                const uint32_t *u_ptr = nullptr;                                                   \
                if (k_blocks <= CPU_SPARSE_DEDUP_CAP) {                                            \
                    if (t != cached_t) {                                                           \
                        uint32_t tail_start = (lim / block_size) * block_size;                     \
                        uint32_t eff_lim = (keep_tail != 0u) ? tail_start : lim;                   \
                        cached_n_uniq = sparse_dedup_blocks(sb_row, k_blocks, block_size, r.start, \
                                                            eff_lim, uniq_buf);                    \
                        cached_t = t;                                                              \
                    }                                                                              \
                    u_ptr = uniq_buf;                                                              \
                }                                                                                  \
                EXPORT_NAME##_row(qp, kh, krs64, vh, vrs64, sb_row, k_blocks, u_ptr,               \
                                  cached_n_uniq, block_size, keep_tail != 0u, r.start, lim, d_k,   \
                                  d_v, scale, op);                                                 \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_ATTN_SPARSE(attention_sparse_small_f32, VELRI_MATH_ATTN_FAST_HEAD_DIM, float,
                         attn_core_dense_small_f32, attn_sparse_batch_f32)
VELRI_DEFINE_ATTN_SPARSE(attention_sparse_small_f16kv, VELRI_MATH_ATTN_FAST_HEAD_DIM, uint16_t,
                         attn_core_dense_small_f16kv, attn_sparse_batch_f16kv)
VELRI_DEFINE_ATTN_SPARSE(attention_sparse_wide_f32, VELRI_MATH_ATTN_MAX_HEAD_DIM, float,
                         attn_core_dense_wide_f32, attn_sparse_batch_f32)
VELRI_DEFINE_ATTN_SPARSE(attention_sparse_wide_f16kv, VELRI_MATH_ATTN_MAX_HEAD_DIM, uint16_t,
                         attn_core_dense_wide_f16kv, attn_sparse_batch_f16kv)
#undef VELRI_DEFINE_ATTN_SPARSE
