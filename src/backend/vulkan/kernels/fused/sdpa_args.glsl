#ifndef VELRI_VK_SDPA_ARGS_GLSL
#define VELRI_VK_SDPA_ARGS_GLSL

/*
 * Shared Vulkan GLSL 460 SDPA constants, KV-cache load/store helpers, half-precision
 * split-packing, exact F32 row repair, online-softmax primitives, and 2-slice decode core.
 * Included by `sdpa_decode.comp`, `sdpa_prefill.comp`, and `w8_fast_decode.comp`.
 *
 * Capability hygiene: callers define only the `VK_NEED_*` macros they require BEFORE
 * `#include "sdpa_args.glsl"`. `VELRI_F16_KV` automatically requires `VK_NEED_F16`.
 */

#ifdef VELRI_F16_KV
#ifndef VK_NEED_F16
#define VK_NEED_F16 1
#endif
#endif

#include "vk_common.glsl"
#include "key_iter.glsl"

layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer PtrF32v2RO { vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer PtrF32v2 { vec2 v[]; };

#define kNegInf uintBitsToFloat(0xFF800000u)
const float kLowest = -3.40282346e38f;
const float kLog2E = VELRI_MATH_LOG2E;
const float kLn2 = 0.6931471805599453f;

/* ---- KV-Cache Element Specialization (F32 vs F16) ---- */

#ifdef VELRI_F16_KV
const uint64_t kCacheElemBytes = 2ul;
const uint64_t kCacheVec4Bytes = 8ul;

float load_cache1(uint64_t base, uint idx) {
    return float(PtrF16RO(base).v[idx]);
}

void store_cache1(uint64_t base, uint idx, float val) {
    PtrF16(base).v[idx] = float16_t(val);
}

vec4 load_cache4(uint64_t addr) {
    return vec4(PtrF16v4RO(addr).v[0]);
}

vec4 round_to_cache4(vec4 v) {
    return vec4(f16vec4(v));
}
#else
const uint64_t kCacheElemBytes = 4ul;
const uint64_t kCacheVec4Bytes = 16ul;

float load_cache1(uint64_t base, uint idx) {
    return PtrF32RO(base).v[idx];
}

void store_cache1(uint64_t base, uint idx, float val) {
    PtrF32(base).v[idx] = val;
}

vec4 load_cache4(uint64_t addr) {
    return load_f32x4_a16(addr);
}

vec4 round_to_cache4(vec4 v) {
    return v;
}
#endif

uint sdpa_step_kv_pos(uint64_t step_params, uint kv_pos, uint64_t fallback_f32_ro) {
    return step_word_or(step_params, 2u, kv_pos, fallback_f32_ro);
}

/* ---- IEEE-754 Classification & Half-Precision Split Packing ---- */

bool is_neg_inf(float x) {
    return floatBitsToUint(x) == 0xFF800000u;
}

bool is_finite_f32(float x) {
    return !isnan(x) && !isinf(x);
}

bool is_finite_vec4(vec4 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

/* Reconstruct the rounded half's F32 bits explicitly. Native float(float16_t(x)) can
 * contract inside x - float(float16_t(x)) and discard the low part on some drivers. */
float widen_half(uint bits) {
    uint h = bits & 65535u;
    uint fraction = h & 1023u;
    uint exponent = (h >> 10u) & 31u;
    uint sign = (h & 32768u) << 16u;
    if (exponent == 0u) {
        return uintBitsToFloat(sign | 0x3f800000u) * float(fraction) * 5.960464477539063e-8f;
    }
    uint f32_exponent = (exponent == 31u) ? 255u : (exponent + 112u);
    return uintBitsToFloat(sign | (f32_exponent << 23u) | (fraction << 13u));
}

uint pack_half2_hi(float x, float y) {
    return packHalf2x16(vec2(x, y));
}

uint pack_half2_lo(float x, float y, uint hi) {
    float hx = widen_half(hi);
    float hy = widen_half(hi >> 16u);
    float rx = is_finite_f32(hx) ? (x - hx) * 2048.0f : 0.0f;
    float ry = is_finite_f32(hy) ? (y - hy) * 2048.0f : 0.0f;
    return packHalf2x16(vec2(rx, ry));
}

/* Two-pass exact F32 fallback row repair when a masked non-finite V poisoned CoopMat accumulation. */
#define DEFINE_REPAIR_ROW_TO_OUT(FN_NAME, D_VAL)                                                   \
void FN_NAME(uint64_t q4, uint64_t y_row, uint64_t k_cache, uint64_t v_cache,                      \
             uint k_row_stride, uint v_row_stride, float scale,                                    \
             DenseRangeIter range, uint side)                                                      \
{                                                                                                  \
    const uint kHalves = (D_VAL) / 32u;                                                            \
    float high = kNegInf, mass = 0.0f;                                                             \
    for (uint t = 0u; t < range.len; ++t) {                                                        \
        uint pos = range.start + t;                                                                \
        uint64_t kr = k_cache + uint64_t(pos) * uint64_t(k_row_stride) * kCacheElemBytes;          \
        float d = 0.0f;                                                                            \
        for (uint i = 0u; i < (D_VAL) / 4u; ++i) {                                                 \
            d += dot(load_f32x4_a16(q4 + uint64_t(i) * 16ul),                                      \
                     load_cache4(kr + uint64_t(i) * kCacheVec4Bytes));                             \
        }                                                                                          \
        float s = d * (scale * kLog2E);                                                            \
        float nh = max(high, s);                                                                   \
        bool neg_inf_max = is_neg_inf(nh);                                                         \
        float carry = (mass == 0.0f) ? 0.0f : (neg_inf_max ? 1.0f : exp2(high - nh));              \
        float w = !neg_inf_max ? exp2(s - nh) : ((s != s) ? s : 0.0f);                             \
        mass = mass * carry + w;                                                                   \
        high = nh;                                                                                 \
    }                                                                                              \
    float inv_mass = (mass == 0.0f) ? 0.0f : (1.0f / mass);                                        \
    for (uint h = 0u; h < kHalves; ++h) {                                                          \
        vec4 acc[4];                                                                               \
        acc[0] = vec4(0.0f); acc[1] = vec4(0.0f); acc[2] = vec4(0.0f); acc[3] = vec4(0.0f);        \
        uint c4 = h * 8u + side * 4u;                                                              \
        for (uint t = 0u; t < range.len; ++t) {                                                    \
            uint pos = range.start + t;                                                            \
            uint64_t kr = k_cache + uint64_t(pos) * uint64_t(k_row_stride) * kCacheElemBytes;      \
            float d = 0.0f;                                                                        \
            for (uint i = 0u; i < (D_VAL) / 4u; ++i) {                                             \
                d += dot(load_f32x4_a16(q4 + uint64_t(i) * 16ul),                                  \
                         load_cache4(kr + uint64_t(i) * kCacheVec4Bytes));                         \
            }                                                                                      \
            float s = d * (scale * kLog2E);                                                        \
            float w = !is_neg_inf(high) ? exp2(s - high) : ((s != s) ? s : 0.0f);                  \
            uint64_t vr = v_cache + uint64_t(pos) * uint64_t(v_row_stride) * kCacheElemBytes;      \
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {                                            \
                acc[u] = fma(vec4(w), load_cache4(vr + uint64_t(c4 + u) * kCacheVec4Bytes), acc[u]); \
            }                                                                                      \
        }                                                                                          \
        uint base_col = h * 32u + side * 16u;                                                      \
        [[unroll]] for (uint u = 0u; u < 4u; ++u) {                                                \
            store_f32x4_maybe_a16(y_row + uint64_t(base_col + u * 4u) * 4ul, acc[u] * inv_mass);   \
        }                                                                                          \
    }                                                                                              \
}

/* ---- Shared Online-Softmax & Warp LSE Merge ---- */

void online_softmax_step2(
    float d0, float d1, float scale_log2, inout float m, inout float l,
    out float alpha, out float p0, out float p1)
{
    float s0 = d0 * scale_log2;
    float s1 = d1 * scale_log2;
    float m_new = max(m, max(s0, s1));
    alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
    p0 = exp2(s0 - m_new);
    p1 = exp2(s1 - m_new);
    l = l * alpha + (p0 + p1);
    m = m_new;
}

void online_softmax_step1(
    float d, float scale_log2, inout float m, inout float l,
    out float alpha, out float p)
{
    float s = d * scale_log2;
    float m_new = max(m, s);
    alpha = (l > 0.0f) ? exp2(m - m_new) : 0.0f;
    p = exp2(s - m_new);
    l = l * alpha + p;
    m = m_new;
}

#ifdef VK_NEED_SUBGROUP_SHUFFLE
void warp_merge_lse1(uint step, inout float m, inout float l, inout vec4 acc) {
    float om = subgroupShuffleXor(m, step);
    float ol = subgroupShuffleXor(l, step);
    float hi = max(m, om);
    float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
    float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
    m = hi;
    l = l * fa + ol * fb;
    acc = acc * fa + subgroupShuffleXor(acc, step) * fb;
}

void warp_merge_lse2(uint step, inout float m, inout float l, inout vec4 acc0, inout vec4 acc1) {
    float om = subgroupShuffleXor(m, step);
    float ol = subgroupShuffleXor(l, step);
    float hi = max(m, om);
    float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;
    float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;
    m = hi;
    l = l * fa + ol * fb;
    acc0 = acc0 * fa + subgroupShuffleXor(acc0, step) * fb;
    acc1 = acc1 * fa + subgroupShuffleXor(acc1, step) * fb;
}
#endif

/*
 * 256-thread (8-warp) 2-slice single-barrier decode attention for D in {32, 64, 128, 256}.
 * Compile-time specialized for optional fused KV-append (sdpa_decode) or pre-meta amax
 * (w8_fast_decode). Always requires VK_NEED_SUBGROUP_SHUFFLE and VK_NEED_SUBGROUP_ARITH.
 */
#define DEFINE_SDPA_DECODE_2SLICE_CORE(FN_NAME, D_VAL, ALLOW_APPEND, WRITE_META, SMEM_M, SMEM_L, SMEM_VAL) \
void FN_NAME(                                                                                      \
    uint64_t q_head, uint64_t k_head, uint64_t v_head,                                             \
    uint64_t y_head, uint64_t meta_out, uint64_t k_new_head, uint64_t v_new_head,                  \
    bool do_append_store, bool kv_aliased,                                                         \
    uint k_row_stride, uint v_row_stride, float scale,                                             \
    uint head, uint slice, DenseRangeIter keys, uint tid, uint lane, uint wave)                    \
{                                                                                                  \
    const uint slice_vecs = (D_VAL) / 8u;                                                          \
    const uint lanes_per_key = ((D_VAL) == 256u) ? 16u : slice_vecs;                               \
    const uint vecs_per_lane = slice_vecs / lanes_per_key;                                         \
    const uint keys_per_wg = 256u / lanes_per_key;                                                 \
                                                                                                   \
    uint channel = lane % lanes_per_key;                                                           \
    uint key_in_wg = tid / lanes_per_key;                                                          \
                                                                                                   \
    vec4 q0[vecs_per_lane];                                                                        \
    vec4 q1[vecs_per_lane];                                                                        \
    vec4 acc[vecs_per_lane];                                                                       \
    [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                         \
        uint c_lo = u * lanes_per_key + channel;                                                   \
        q0[u] = load_f32x4_a16(q_head + uint64_t(c_lo) * 16ul);                                    \
        q1[u] = load_f32x4_a16(q_head + uint64_t(slice_vecs + c_lo) * 16ul);                       \
        acc[u] = vec4(0.0f);                                                                       \
    }                                                                                              \
                                                                                                   \
    bool append = ((ALLOW_APPEND) != 0) && (k_new_head != 0ul);                                    \
    if (append && do_append_store && tid < (D_VAL)) {                                              \
        uint current = dense_iter_key_index(keys, keys.len - 1u);                                  \
        store_cache1(k_head + uint64_t(current) * uint64_t(k_row_stride) * kCacheElemBytes,        \
                     tid, PtrF32RO(k_new_head).v[tid]);                                            \
        if (!kv_aliased) {                                                                         \
            store_cache1(v_head + uint64_t(current) * uint64_t(v_row_stride) * kCacheElemBytes,    \
                         tid, PtrF32RO(v_new_head).v[tid]);                                        \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    float scale_log2 = scale * kLog2E;                                                             \
    float m = kNegInf, l = 0.0f;                                                                   \
    uint cached_len = append ? (keys.len - 1u) : keys.len;                                         \
    uint t = key_in_wg;                                                                            \
    for (; t + keys_per_wg < cached_len; t += 2u * keys_per_wg) {                                  \
        uint pos0 = dense_iter_key_index(keys, t);                                                 \
        uint pos1 = dense_iter_key_index(keys, t + keys_per_wg);                                   \
        uint64_t kr0 = k_head + uint64_t(pos0) * uint64_t(k_row_stride) * kCacheElemBytes;         \
        uint64_t kr1 = k_head + uint64_t(pos1) * uint64_t(k_row_stride) * kCacheElemBytes;         \
        float d0 = 0.0f, d1 = 0.0f;                                                                \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            uint c_lo = u * lanes_per_key + channel;                                               \
            d0 += dot(q0[u], load_cache4(kr0 + uint64_t(c_lo) * kCacheVec4Bytes)) +                \
                  dot(q1[u], load_cache4(kr0 + uint64_t(slice_vecs + c_lo) * kCacheVec4Bytes));    \
            d1 += dot(q0[u], load_cache4(kr1 + uint64_t(c_lo) * kCacheVec4Bytes)) +                \
                  dot(q1[u], load_cache4(kr1 + uint64_t(slice_vecs + c_lo) * kCacheVec4Bytes));    \
        }                                                                                          \
        [[unroll]] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {                  \
            d0 += subgroupShuffleXor(d0, step);                                                    \
            d1 += subgroupShuffleXor(d1, step);                                                    \
        }                                                                                          \
        float alpha, p0, p1;                                                                       \
        online_softmax_step2(d0, d1, scale_log2, m, l, alpha, p0, p1);                             \
        uint64_t vr0 = v_head + uint64_t(pos0) * uint64_t(v_row_stride) * kCacheElemBytes;         \
        uint64_t vr1 = v_head + uint64_t(pos1) * uint64_t(v_row_stride) * kCacheElemBytes;         \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;                         \
            acc[u] = fma(vec4(p1), load_cache4(vr1 + uint64_t(v_idx) * kCacheVec4Bytes),           \
                         fma(vec4(p0), load_cache4(vr0 + uint64_t(v_idx) * kCacheVec4Bytes),       \
                             acc[u] * alpha));                                                     \
        }                                                                                          \
    }                                                                                              \
    if (t < cached_len) {                                                                          \
        uint pos = dense_iter_key_index(keys, t);                                                  \
        uint64_t kr = k_head + uint64_t(pos) * uint64_t(k_row_stride) * kCacheElemBytes;           \
        float dot_qk = 0.0f;                                                                       \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            uint c_lo = u * lanes_per_key + channel;                                               \
            dot_qk += dot(q0[u], load_cache4(kr + uint64_t(c_lo) * kCacheVec4Bytes)) +             \
                      dot(q1[u], load_cache4(kr + uint64_t(slice_vecs + c_lo) * kCacheVec4Bytes)); \
        }                                                                                          \
        [[unroll]] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {                  \
            dot_qk += subgroupShuffleXor(dot_qk, step);                                            \
        }                                                                                          \
        float alpha, p;                                                                            \
        online_softmax_step1(dot_qk, scale_log2, m, l, alpha, p);                                  \
        uint64_t vr = v_head + uint64_t(pos) * uint64_t(v_row_stride) * kCacheElemBytes;           \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;                         \
            acc[u] = fma(vec4(p), load_cache4(vr + uint64_t(v_idx) * kCacheVec4Bytes),             \
                         acc[u] * alpha);                                                          \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    if (append && wave == 0u) {                                                                    \
        float dot_qk = 0.0f;                                                                       \
        if (lane < lanes_per_key) {                                                                \
            [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                 \
                uint c_lo = u * lanes_per_key + channel;                                           \
                vec4 k0 = round_to_cache4(load_f32x4_a16(k_new_head + uint64_t(c_lo) * 16ul));     \
                vec4 k1 = round_to_cache4(                                                         \
                    load_f32x4_a16(k_new_head + uint64_t(slice_vecs + c_lo) * 16ul));              \
                dot_qk += dot(q0[u], k0) + dot(q1[u], k1);                                         \
            }                                                                                      \
        }                                                                                          \
        [[unroll]] for (uint step = lanes_per_key / 2u; step > 0u; step >>= 1u) {                  \
            dot_qk += subgroupShuffleXor(dot_qk, step);                                            \
        }                                                                                          \
        if (lane < lanes_per_key) {                                                                \
            float alpha, p;                                                                        \
            online_softmax_step1(dot_qk, scale_log2, m, l, alpha, p);                              \
            [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                 \
                uint v_idx = slice * slice_vecs + u * lanes_per_key + channel;                     \
                vec4 vv = round_to_cache4(load_f32x4_a16(v_new_head + uint64_t(v_idx) * 16ul));    \
                acc[u] = fma(vec4(p), vv, acc[u] * alpha);                                         \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    [[unroll]] for (uint step = lanes_per_key; step < 32u; step <<= 1u) {                          \
        float om = subgroupShuffleXor(m, step);                                                    \
        float ol = subgroupShuffleXor(l, step);                                                    \
        float hi = max(m, om);                                                                     \
        float fa = (l > 0.0f) ? exp2(m - hi) : 0.0f;                                               \
        float fb = (ol > 0.0f) ? exp2(om - hi) : 0.0f;                                             \
        m = hi;                                                                                    \
        l = l * fa + ol * fb;                                                                      \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            acc[u] = acc[u] * fa + subgroupShuffleXor(acc[u], step) * fb;                          \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    if (lane == 0u) {                                                                              \
        SMEM_M[wave] = m;                                                                          \
        SMEM_L[wave] = l;                                                                          \
    }                                                                                              \
    if (lane < lanes_per_key) {                                                                    \
        [[unroll]] for (uint u = 0u; u < vecs_per_lane; ++u) {                                     \
            SMEM_VAL[wave * slice_vecs + u * lanes_per_key + lane] = acc[u];                       \
        }                                                                                          \
    }                                                                                              \
    wg_barrier();                                                                                  \
                                                                                                   \
    if (wave == 0u) {                                                                              \
        float la = 0.0f;                                                                           \
        if (lane < slice_vecs) {                                                                   \
            float m_tot = kNegInf;                                                                 \
            [[unroll]] for (uint w = 0u; w < 8u; ++w) m_tot = max(m_tot, SMEM_M[w]);               \
            float l_tot = 0.0f;                                                                    \
            vec4 a_tot = vec4(0.0f);                                                               \
            [[unroll]] for (uint w = 0u; w < 8u; ++w) {                                            \
                float lw = SMEM_L[w];                                                              \
                if (lw > 0.0f) {                                                                   \
                    float fb = exp2(SMEM_M[w] - m_tot);                                            \
                    l_tot = fma(lw, fb, l_tot);                                                    \
                    a_tot = fma(vec4(fb), SMEM_VAL[w * slice_vecs + lane], a_tot);                 \
                }                                                                                  \
            }                                                                                      \
            vec4 ov = (l_tot > 0.0f) ? (a_tot / l_tot) : vec4(0.0f);                               \
            if ((WRITE_META) != 0) {                                                               \
                store_f32x4_a16(y_head + uint64_t(slice * slice_vecs + lane) * 16ul, ov);          \
                la = max4(abs(ov));                                                                \
            } else {                                                                               \
                store_f32x4_maybe_a16(y_head + uint64_t((slice * slice_vecs + lane) * 4u) * 4ul,   \
                                      ov);                                                         \
            }                                                                                      \
        }                                                                                          \
        if ((WRITE_META) != 0) {                                                                   \
            float samax = subgroupMax(la);                                                         \
            if (lane == 0u) PtrF32v2(meta_out).v[head * 2u + slice] = vec2(samax, 0.0f);           \
        }                                                                                          \
    }                                                                                              \
}

#endif /* VELRI_VK_SDPA_ARGS_GLSL */
