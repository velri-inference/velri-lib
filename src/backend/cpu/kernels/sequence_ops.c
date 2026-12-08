#include "common.h"

/*
 * Portable multi-ISA C23 kernels for Conv1D, DeltaRule, TopK, IndexedLinear, and AxisOp.
 * Zero heap allocations, zero ISA intrinsic headers.
 */

/* ---- Depthwise Causal 1D Convolution with Persistent History State ---- */

static inline float seq_id_f32(float x) {
    return x;
}

#define DEFINE_CONV1D(FN_NAME, TW, SLOAD_W)                                                        \
    void VELRI_CPU_FN(FN_NAME)(                                                                    \
        const float *x, uint32_t x_stride, const TW *w, uint32_t w_stride, const float *state_in,  \
        uint32_t si_stride, float *y, uint32_t y_stride, float *state_out, uint32_t so_stride,     \
        uint32_t c0, uint32_t c1, uint32_t active_t, uint32_t kernel_size, uint32_t dilation) {    \
        if (c0 >= c1 || active_t == 0u || kernel_size == 0u || kernel_size > 16u ||                \
            dilation == 0u) {                                                                      \
            return;                                                                                \
        }                                                                                          \
        const uint32_t hist = (kernel_size - 1u) * dilation;                                       \
        const uint64_t xs64 = (uint64_t)x_stride;                                                  \
        const uint64_t ys64 = (uint64_t)y_stride;                                                  \
        for (uint32_t c = c0; c < c1; ++c) {                                                       \
            const TW *wc = w + (uint64_t)c * (uint64_t)w_stride;                                   \
            float wk[16];                                                                          \
            for (uint32_t k = 0u; k < kernel_size; ++k) {                                          \
                wk[k] = SLOAD_W(wc[k]);                                                            \
            }                                                                                      \
            const float *si =                                                                      \
                (hist > 0u && state_in) ? (state_in + (uint64_t)c * (uint64_t)si_stride) : nullptr;\
            for (uint32_t t = 0u; t < active_t; ++t) {                                             \
                float acc = 0.0f;                                                                  \
                for (uint32_t k = 0u; k < kernel_size; ++k) {                                      \
                    uint32_t pos = t + k * dilation;                                               \
                    float xv = (pos < hist) ? si[pos] : x[(uint64_t)(pos - hist) * xs64 + c];      \
                    acc += wk[k] * xv;                                                             \
                }                                                                                  \
                y[(uint64_t)t * ys64 + c] = acc;                                                   \
            }                                                                                      \
            if (hist > 0u && state_out) {                                                          \
                float *so = state_out + (uint64_t)c * (uint64_t)so_stride;                         \
                for (uint32_t h = 0u; h < hist; ++h) {                                             \
                    uint32_t pos = active_t + h;                                                   \
                    so[h] = (pos < hist) ? si[pos] : x[(uint64_t)(pos - hist) * xs64 + c];         \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
    }

DEFINE_CONV1D(conv1d_f32, float, seq_id_f32)
DEFINE_CONV1D(conv1d_f16w, uint16_t, f16_to_f32)
DEFINE_CONV1D(conv1d_bf16w, uint16_t, bf16_to_f32)
#undef DEFINE_CONV1D

/* ---- Gated Delta Rule Linear Recurrence ---- */

void VELRI_CPU_FN(delta_rule_f32)(const float *q, uint32_t q_stride, const float *k,
                                  uint32_t k_stride, const float *v, uint32_t v_stride,
                                  const float *g, uint32_t g_stride, const float *beta,
                                  uint32_t beta_stride, const float *state_in, float *y,
                                  uint32_t y_stride, float *state_out, uint32_t hv0, uint32_t hv1,
                                  uint32_t active_t, uint32_t n_k_heads, uint32_t n_v_heads,
                                  uint32_t d_k, uint32_t d_v, float eps, float q_scale,
                                  uint32_t l2_norm_qk) {
    if (hv0 >= hv1 || active_t == 0u || n_k_heads == 0u || n_v_heads == 0u || d_k == 0u ||
        d_k > 512u || d_v == 0u || d_v > 512u) {
        return;
    }
    const uint32_t gqa = n_v_heads / n_k_heads;
    const uint64_t state_head_elems = (uint64_t)d_k * (uint64_t)d_v;
    alignas(64) float q_t[512];
    alignas(64) float k_t[512];
    alignas(64) float kv_mem[512];
    alignas(64) float delta[512];

    for (uint32_t hv = hv0; hv < hv1; ++hv) {
        const uint32_t hk = hv / gqa;
        const float *s_src = state_in + (uint64_t)hv * state_head_elems;
        float *s_dst = state_out + (uint64_t)hv * state_head_elems;
        if (s_dst != s_src) {
            memcpy(s_dst, s_src, (size_t)state_head_elems * sizeof(float));
        }

        for (uint32_t t = 0u; t < active_t; ++t) {
            const float *qr = q + (uint64_t)t * (uint64_t)q_stride + (uint64_t)hk * (uint64_t)d_k;
            const float *kr = k + (uint64_t)t * (uint64_t)k_stride + (uint64_t)hk * (uint64_t)d_k;
            const float *vr = v + (uint64_t)t * (uint64_t)v_stride + (uint64_t)hv * (uint64_t)d_v;
            float *yr = y + (uint64_t)t * (uint64_t)y_stride + (uint64_t)hv * (uint64_t)d_v;

            float q_mult = q_scale;
            float k_mult = 1.0f;
            if (l2_norm_qk != 0u) {
                vf32_t vqq = v_splat_f32(0.0f);
                vf32_t vkk = v_splat_f32(0.0f);
                uint32_t i = 0u;
                for (; i + VELRI_VEC_F32 <= d_k; i += VELRI_VEC_F32) {
                    vf32_t vq = v_load_f32(qr + i);
                    vf32_t vk = v_load_f32(kr + i);
                    vqq = vqq + vq * vq;
                    vkk = vkk + vk * vk;
                }
                float qq = hsum_f32(vqq);
                float kk = hsum_f32(vkk);
                for (; i < d_k; ++i) {
                    qq += qr[i] * qr[i];
                    kk += kr[i] * kr[i];
                }
                q_mult = q_scale / sqrtf(qq + eps);
                k_mult = 1.0f / sqrtf(kk + eps);
            }
            {
                vf32_t vqm = v_splat_f32(q_mult);
                vf32_t vkm = v_splat_f32(k_mult);
                uint32_t i = 0u;
                for (; i + VELRI_VEC_F32 <= d_k; i += VELRI_VEC_F32) {
                    v_store_f32(q_t + i, v_load_f32(qr + i) * vqm);
                    v_store_f32(k_t + i, v_load_f32(kr + i) * vkm);
                }
                for (; i < d_k; ++i) {
                    q_t[i] = qr[i] * q_mult;
                    k_t[i] = kr[i] * k_mult;
                }
            }

            const float decay = expf(g[(uint64_t)t * (uint64_t)g_stride + hv]);
            const float b = beta[(uint64_t)t * (uint64_t)beta_stride + hv];
            const vf32_t vdec = v_splat_f32(decay);

            memset(kv_mem, 0, (size_t)d_v * sizeof(float));
            for (uint32_t i = 0u; i < d_k; ++i) {
                float *sr = s_dst + (uint64_t)i * (uint64_t)d_v;
                const float ki = k_t[i];
                const vf32_t vki = v_splat_f32(ki);
                uint32_t j = 0u;
                for (; j + VELRI_VEC_F32 <= d_v; j += VELRI_VEC_F32) {
                    vf32_t sv = v_load_f32(sr + j) * vdec;
                    v_store_f32(sr + j, sv);
                    v_store_f32(kv_mem + j, v_load_f32(kv_mem + j) + sv * vki);
                }
                for (; j < d_v; ++j) {
                    float sv = sr[j] * decay;
                    sr[j] = sv;
                    kv_mem[j] += sv * ki;
                }
            }

            {
                const vf32_t vb = v_splat_f32(b);
                uint32_t j = 0u;
                for (; j + VELRI_VEC_F32 <= d_v; j += VELRI_VEC_F32) {
                    v_store_f32(delta + j, (v_load_f32(vr + j) - v_load_f32(kv_mem + j)) * vb);
                }
                for (; j < d_v; ++j) {
                    delta[j] = (vr[j] - kv_mem[j]) * b;
                }
            }

            memset(yr, 0, (size_t)d_v * sizeof(float));
            for (uint32_t i = 0u; i < d_k; ++i) {
                float *sr = s_dst + (uint64_t)i * (uint64_t)d_v;
                const float ki = k_t[i];
                const float qi = q_t[i];
                const vf32_t vki = v_splat_f32(ki);
                const vf32_t vqi = v_splat_f32(qi);
                uint32_t j = 0u;
                for (; j + VELRI_VEC_F32 <= d_v; j += VELRI_VEC_F32) {
                    vf32_t sv = v_load_f32(sr + j) + vki * v_load_f32(delta + j);
                    v_store_f32(sr + j, sv);
                    v_store_f32(yr + j, v_load_f32(yr + j) + sv * vqi);
                }
                for (; j < d_v; ++j) {
                    float sv = sr[j] + ki * delta[j];
                    sr[j] = sv;
                    yr[j] += sv * qi;
                }
            }
        }
    }
}

/* ---- Row-Wise Top-K Selection (0 B heap/stack allocs via in-place min-heap) ---- */

static inline bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    bool a_nan = !(va == va);
    bool b_nan = !(vb == vb);
    if (a_nan != b_nan) return !a_nan;
    if (a_nan) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

static inline void topk_sift_down(float *vals, int32_t *idxs, uint32_t n, uint32_t i) {
    for (;;) {
        uint32_t l = 2u * i + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        /* Min-heap keeps the WORST element at root (`!better(child, parent)`). */
        uint32_t worst = l;
        if (r < n && topk_better(vals[l], idxs[l], vals[r], idxs[r])) {
            worst = r;
        }
        if (topk_better(vals[worst], idxs[worst], vals[i], idxs[i])) {
            break;
        }
        float tv = vals[i];
        int32_t ti = idxs[i];
        vals[i] = vals[worst];
        idxs[i] = idxs[worst];
        vals[worst] = tv;
        idxs[worst] = ti;
        i = worst;
    }
}

static inline float topk_eval_score(float raw, uint32_t pre_act, float row_max, float inv_sum) {
    if (pre_act == 1u) {
        return (raw > VELRI_MATH_NEG_INF_CUTOFF) ? (expf(raw - row_max) * inv_sum) : 0.0f;
    }
    if (pre_act == 2u) {
        return act_sigmoid(raw);
    }
    return raw;
}

void VELRI_CPU_FN(topk_f32)(const float *scores, uint32_t scores_stride, int32_t *indices,
                            uint32_t idx_stride, float *values, uint32_t val_stride, uint32_t r0,
                            uint32_t r1, uint32_t active_n, uint32_t cols, uint32_t k,
                            uint32_t pre_act, uint32_t renormalize, uint32_t dynamic_kv,
                            uint32_t kv_pos, uint32_t kv_block_div, uint32_t kv_causal) {
    if (r0 >= r1 || cols == 0u || k == 0u) {
        return;
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float *sr = scores + (uint64_t)r * (uint64_t)scores_stride;
        int32_t *ir = indices + (uint64_t)r * (uint64_t)idx_stride;
        float *vr = values + (uint64_t)r * (uint64_t)val_stride;

        uint32_t active_v = cols;
        if (dynamic_kv != 0u && kv_block_div > 0u) {
            uint64_t tok_lim = (kv_causal != 0u)
                                   ? ((uint64_t)kv_pos + (uint64_t)r + 1ull)
                                   : ((uint64_t)kv_pos + (uint64_t)active_n);
            uint64_t av = tok_lim / (uint64_t)kv_block_div;
            active_v = (av < (uint64_t)cols) ? (uint32_t)av : cols;
        }

        float row_max = VELRI_MATH_NEG_INF_SENTINEL;
        float inv_sum = 0.0f;
        if (pre_act == 1u && active_v > 0u) {
            for (uint32_t c = 0u; c < active_v; ++c) {
                if (sr[c] > row_max) row_max = sr[c];
            }
            if (row_max > VELRI_MATH_NEG_INF_CUTOFF) {
                float sum = 0.0f;
                for (uint32_t c = 0u; c < active_v; ++c) {
                    if (sr[c] > VELRI_MATH_NEG_INF_CUTOFF) {
                        sum += expf(sr[c] - row_max);
                    }
                }
                inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            }
        }

        if (dynamic_kv != 0u && active_v <= k) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < active_v; ++j) {
                float v = topk_eval_score(sr[j], pre_act, row_max, inv_sum);
                ir[j] = (int32_t)j;
                vr[j] = v;
                sum += v;
            }
            for (uint32_t j = active_v; j < k; ++j) {
                ir[j] = -1;
                vr[j] = 0.0f;
            }
            if (renormalize != 0u && active_v > 0u && sum > 0.0f) {
                float inv = 1.0f / sum;
                for (uint32_t j = 0u; j < active_v; ++j) {
                    vr[j] *= inv;
                }
            }
            continue;
        }

        const uint32_t eff_k = (k < active_v) ? k : active_v;
        for (uint32_t j = 0u; j < eff_k; ++j) {
            vr[j] = topk_eval_score(sr[j], pre_act, row_max, inv_sum);
            ir[j] = (int32_t)j;
        }
        for (uint32_t i = eff_k / 2u; i > 0u; --i) {
            topk_sift_down(vr, ir, eff_k, i - 1u);
        }
        for (uint32_t c = eff_k; c < active_v; ++c) {
            float vc = topk_eval_score(sr[c], pre_act, row_max, inv_sum);
            if (topk_better(vc, (int32_t)c, vr[0], ir[0])) {
                vr[0] = vc;
                ir[0] = (int32_t)c;
                topk_sift_down(vr, ir, eff_k, 0u);
            }
        }
        /* Pop worst elements to back -> descending order (best at index 0). */
        for (uint32_t end = eff_k; end > 1u; --end) {
            float tv = vr[0];
            int32_t ti = ir[0];
            vr[0] = vr[end - 1u];
            ir[0] = ir[end - 1u];
            vr[end - 1u] = tv;
            ir[end - 1u] = ti;
            topk_sift_down(vr, ir, end - 1u, 0u);
        }
        for (uint32_t j = eff_k; j < k; ++j) {
            ir[j] = -1;
            vr[j] = 0.0f;
        }
        if (renormalize != 0u) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < eff_k; ++j) {
                sum += vr[j];
            }
            if (sum > 0.0f) {
                float inv = 1.0f / sum;
                for (uint32_t j = 0u; j < eff_k; ++j) {
                    vr[j] *= inv;
                }
            }
        }
    }
}

/* ---- Expert-Indexed Linear Projection ---- */

#define DEFINE_INDEXED_LINEAR(FN_NAME, TW, VLOAD_W, SLOAD_W)                                       \
    static inline float FN_NAME##_dot(const float *xr, const TW *wr, uint32_t k) {                 \
        vf32_t a0 = v_splat_f32(0.0f);                                                             \
        vf32_t a1 = v_splat_f32(0.0f);                                                             \
        uint32_t j = 0u;                                                                           \
        for (; j + 2u * VELRI_VEC_F32 <= k; j += 2u * VELRI_VEC_F32) {                             \
            a0 = a0 + v_load_f32(xr + j) * VLOAD_W(wr + j);                                        \
            a1 = a1 + v_load_f32(xr + j + VELRI_VEC_F32) * VLOAD_W(wr + j + VELRI_VEC_F32);        \
        }                                                                                          \
        for (; j + VELRI_VEC_F32 <= k; j += VELRI_VEC_F32) {                                       \
            a0 = a0 + v_load_f32(xr + j) * VLOAD_W(wr + j);                                        \
        }                                                                                          \
        float sum = hsum_f32(a0 + a1);                                                             \
        for (; j < k; ++j) {                                                                       \
            sum += xr[j] * SLOAD_W(wr[j]);                                                         \
        }                                                                                          \
        return sum;                                                                                \
    }                                                                                              \
    void VELRI_CPU_FN(FN_NAME)(                                                                    \
        const float *x, uint32_t x_t_stride, uint32_t x_r_stride, uint32_t x_is_3d, const TW *w,   \
        const int32_t *indices, uint32_t idx_stride, const float *weights, uint32_t wt_stride,     \
        float *y, uint32_t y_t_stride, uint32_t y_r_stride, uint32_t work0, uint32_t work1,        \
        uint32_t r_count, uint32_t n_experts, uint32_t m_dim, uint32_t k_dim, uint32_t has_wt,     \
        uint32_t reduce_sum) {                                                                     \
        if (work0 >= work1 || r_count == 0u || n_experts == 0u || m_dim == 0u || k_dim == 0u) {    \
            return;                                                                                \
        }                                                                                          \
        const uint64_t exp_stride = (uint64_t)m_dim * (uint64_t)k_dim;                             \
        if (reduce_sum != 0u) {                                                                    \
            for (uint32_t work = work0; work < work1; ++work) {                                    \
                uint32_t t = work / m_dim;                                                         \
                uint32_t m = work - t * m_dim;                                                     \
                const int32_t *id_row = indices + (uint64_t)t * (uint64_t)idx_stride;              \
                const float *wt_row = weights + (uint64_t)t * (uint64_t)wt_stride;                 \
                float acc = 0.0f;                                                                  \
                for (uint32_t r = 0u; r < r_count; ++r) {                                          \
                    int32_t e = id_row[r];                                                         \
                    if (e < 0 || (uint32_t)e >= n_experts) continue;                               \
                    const float *xr = x + (uint64_t)t * (uint64_t)x_t_stride +                     \
                                      (x_is_3d ? ((uint64_t)r * (uint64_t)x_r_stride) : 0ull);     \
                    const TW *wr = w + (uint64_t)(uint32_t)e * exp_stride +                        \
                                   (uint64_t)m * (uint64_t)k_dim;                                  \
                    acc += wt_row[r] * FN_NAME##_dot(xr, wr, k_dim);                               \
                }                                                                                  \
                y[(uint64_t)t * (uint64_t)y_t_stride + m] = acc;                                   \
            }                                                                                      \
        } else {                                                                                   \
            const uint64_t rm = (uint64_t)r_count * (uint64_t)m_dim;                               \
            for (uint32_t work = work0; work < work1; ++work) {                                    \
                uint32_t t = (uint32_t)((uint64_t)work / rm);                                      \
                uint32_t rem = (uint32_t)((uint64_t)work - (uint64_t)t * rm);                      \
                uint32_t r = rem / m_dim;                                                          \
                uint32_t m = rem - r * m_dim;                                                      \
                int32_t e = indices[(uint64_t)t * (uint64_t)idx_stride + r];                       \
                float out_v = 0.0f;                                                                \
                if (e >= 0 && (uint32_t)e < n_experts) {                                           \
                    const float *xr = x + (uint64_t)t * (uint64_t)x_t_stride +                     \
                                      (x_is_3d ? ((uint64_t)r * (uint64_t)x_r_stride) : 0ull);     \
                    const TW *wr = w + (uint64_t)(uint32_t)e * exp_stride +                        \
                                   (uint64_t)m * (uint64_t)k_dim;                                  \
                    out_v = FN_NAME##_dot(xr, wr, k_dim);                                          \
                    if (has_wt != 0u) {                                                            \
                        out_v *= weights[(uint64_t)t * (uint64_t)wt_stride + r];                   \
                    }                                                                              \
                }                                                                                  \
                y[(uint64_t)t * (uint64_t)y_t_stride + (uint64_t)r * (uint64_t)y_r_stride + m] =   \
                    out_v;                                                                         \
            }                                                                                      \
        }                                                                                          \
    }

DEFINE_INDEXED_LINEAR(indexed_linear_f32, float, v_load_f32, seq_id_f32)
DEFINE_INDEXED_LINEAR(indexed_linear_f16w, uint16_t, v_load_f16_f32, f16_to_f32)
DEFINE_INDEXED_LINEAR(indexed_linear_bf16w, uint16_t, v_load_bf16_f32, bf16_to_f32)
#undef DEFINE_INDEXED_LINEAR

/* ---- Generic 3D Axis Reduction & Broadcast Elementwise ---- */

void VELRI_CPU_FN(axis_op_f32)(const float *a, uint32_t a_s0, uint32_t a_s1, const float *b,
                               uint32_t b_s0, uint32_t b_s1, float *y, uint32_t y_s0, uint32_t y_s1,
                               uint32_t op_kind, uint32_t tg0, uint32_t tg1, uint32_t ga,
                               uint32_t da, uint32_t tb, uint32_t gb, uint32_t db, uint32_t gy,
                               uint32_t dy, uint32_t active_t, float scale) {
    (void)active_t;
    if (tg0 >= tg1 || gy == 0u || dy == 0u) {
        return;
    }
    const float eff_scale = (scale == 0.0f) ? 1.0f : scale;
    for (uint32_t tg = tg0; tg < tg1; ++tg) {
        uint32_t t = tg / gy;
        uint32_t g = tg - t * gy;
        float *yr = y + (uint64_t)t * (uint64_t)y_s0 + (uint64_t)g * (uint64_t)y_s1;

        if (op_kind == 0u) { /* VELRI_AXIS_SUM_D */
            const float *ar = a + (uint64_t)t * (uint64_t)a_s0 + (uint64_t)g * (uint64_t)a_s1;
            vf32_t vacc = v_splat_f32(0.0f);
            uint32_t d = 0u;
            for (; d + VELRI_VEC_F32 <= da; d += VELRI_VEC_F32) {
                vacc = vacc + v_load_f32(ar + d);
            }
            float sum = hsum_f32(vacc);
            for (; d < da; ++d) sum += ar[d];
            yr[0] = sum * eff_scale;
        } else if (op_kind == 1u) { /* VELRI_AXIS_MEAN_G */
            const float inv_g = eff_scale / (float)ga;
            const vf32_t vinv = v_splat_f32(inv_g);
            const float *a0 = a + (uint64_t)t * (uint64_t)a_s0;
            uint32_t d = 0u;
            for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                vf32_t acc = v_load_f32(a0 + d);
                for (uint32_t gi = 1u; gi < ga; ++gi) {
                    acc = acc + v_load_f32(a0 + (uint64_t)gi * (uint64_t)a_s1 + d);
                }
                v_store_f32(yr + d, acc * vinv);
            }
            for (; d < dy; ++d) {
                float acc = a0[d];
                for (uint32_t gi = 1u; gi < ga; ++gi) {
                    acc += a0[(uint64_t)gi * (uint64_t)a_s1 + d];
                }
                yr[d] = acc * inv_g;
            }
        } else if (op_kind == 4u) { /* VELRI_AXIS_REPEAT_G */
            const uint32_t a_gi = (ga == 1u) ? 0u : g;
            const float *ar = a + (uint64_t)t * (uint64_t)a_s0 + (uint64_t)a_gi * (uint64_t)a_s1;
            uint32_t d = 0u;
            if (eff_scale == 1.0f) {
                for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                    v_store_f32(yr + d, v_load_f32(ar + d));
                }
                for (; d < dy; ++d) yr[d] = ar[d];
            } else {
                const vf32_t vsc = v_splat_f32(eff_scale);
                for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                    v_store_f32(yr + d, v_load_f32(ar + d) * vsc);
                }
                for (; d < dy; ++d) yr[d] = ar[d] * eff_scale;
            }
        } else { /* BCAST_MUL (2) or BCAST_ADD (3) */
            const uint32_t a_gi = (ga == 1u) ? 0u : g;
            const uint32_t b_ti = (tb == 1u) ? 0u : t;
            const uint32_t b_gi = (gb == 1u) ? 0u : g;
            const float *ar = a + (uint64_t)t * (uint64_t)a_s0 + (uint64_t)a_gi * (uint64_t)a_s1;
            const float *br = b + (uint64_t)b_ti * (uint64_t)b_s0 + (uint64_t)b_gi * (uint64_t)b_s1;
            const bool is_mul = (op_kind == 2u);
            if (da == dy && db == dy) {
                const vf32_t vsc = v_splat_f32(eff_scale);
                uint32_t d = 0u;
                if (is_mul) {
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, v_load_f32(ar + d) * v_load_f32(br + d) * vsc);
                    }
                    for (; d < dy; ++d) yr[d] = ar[d] * br[d] * eff_scale;
                } else {
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, v_load_f32(ar + d) + vsc * v_load_f32(br + d));
                    }
                    for (; d < dy; ++d) yr[d] = ar[d] + eff_scale * br[d];
                }
            } else if (da == dy && db == 1u) {
                const float bv = br[0] * eff_scale;
                const vf32_t vbv = v_splat_f32(bv);
                uint32_t d = 0u;
                if (is_mul) {
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, v_load_f32(ar + d) * vbv);
                    }
                    for (; d < dy; ++d) yr[d] = ar[d] * bv;
                } else {
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, v_load_f32(ar + d) + vbv);
                    }
                    for (; d < dy; ++d) yr[d] = ar[d] + bv;
                }
            } else if (da == 1u && db == dy) {
                const float av = ar[0];
                const vf32_t vav = v_splat_f32(av);
                const vf32_t vsc = v_splat_f32(eff_scale);
                uint32_t d = 0u;
                if (is_mul) {
                    const vf32_t vasc = v_splat_f32(av * eff_scale);
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, vasc * v_load_f32(br + d));
                    }
                    for (; d < dy; ++d) yr[d] = av * eff_scale * br[d];
                } else {
                    for (; d + VELRI_VEC_F32 <= dy; d += VELRI_VEC_F32) {
                        v_store_f32(yr + d, vav + vsc * v_load_f32(br + d));
                    }
                    for (; d < dy; ++d) yr[d] = av + eff_scale * br[d];
                }
            } else {
                const float av = ar[0];
                const float bv = br[0];
                yr[0] = is_mul ? (av * bv * eff_scale) : (av + eff_scale * bv);
            }
        }
    }
}
