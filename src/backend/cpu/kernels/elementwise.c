#include "common.h"

/* ---- Activations (6) ---- */

#define DEFINE_ACTIVATION(NAME, V_ACT, S_ACT)                                                      \
    void VELRI_CPU_FN(NAME)(const float *x, float *y, uint32_t i0, uint32_t i1,                    \
                            float clamp_limit) {                                                   \
        if (i0 >= i1) return;                                                                      \
        uint32_t i = i0;                                                                           \
        if (clamp_limit > 0.0f) {                                                                  \
            vf32_t v_lo = v_splat_f32(-clamp_limit);                                               \
            vf32_t v_hi = v_splat_f32(clamp_limit);                                                \
            for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {                                  \
                vf32_t v = v_fast_clampf(v_load_f32(x + i), v_lo, v_hi);                           \
                v_store_f32(y + i, V_ACT(v));                                                      \
            }                                                                                      \
            for (; i < i1; ++i) {                                                                  \
                y[i] = S_ACT(fast_clampf(x[i], -clamp_limit, clamp_limit));                        \
            }                                                                                      \
        } else {                                                                                   \
            for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {                                  \
                v_store_f32(y + i, V_ACT(v_load_f32(x + i)));                                      \
            }                                                                                      \
            for (; i < i1; ++i) {                                                                  \
                y[i] = S_ACT(x[i]);                                                                \
            }                                                                                      \
        }                                                                                          \
    }

DEFINE_ACTIVATION(activation_silu_f32, v_act_silu, act_silu)
DEFINE_ACTIVATION(activation_gelu_f32, v_act_gelu_tanh, act_gelu_tanh)
DEFINE_ACTIVATION(activation_gelu_exact_f32, v_act_gelu_exact, act_gelu_exact)
DEFINE_ACTIVATION(activation_relu_f32, v_act_relu, act_relu)
DEFINE_ACTIVATION(activation_relu2_f32, v_act_relu2, act_relu2)
DEFINE_ACTIVATION(activation_identity_f32, v_act_identity, act_identity)
DEFINE_ACTIVATION(activation_sigmoid_f32, v_act_sigmoid, act_sigmoid)
DEFINE_ACTIVATION(activation_softplus_f32, v_act_softplus, act_softplus)
DEFINE_ACTIVATION(activation_signed_sqrt_f32, v_act_signed_sqrt, act_signed_sqrt)
DEFINE_ACTIVATION(activation_exp_f32, v_act_exp, act_exp)

/* ---- Mask Scores ---- */

static inline void fill_range_f32(float *dst, uint32_t start, uint32_t end, float val) {
    if (start >= end) return;
    vf32_t vv = v_splat_f32(val);
    uint32_t j = start;
    for (; end - j >= VELRI_VEC_F32; j += VELRI_VEC_F32) {
        v_store_f32(dst + j, vv);
    }
    for (; j < end; ++j) {
        dst[j] = val;
    }
}

static inline void copy_range_f32(const float *src, float *dst, uint32_t start, uint32_t end) {
    if (start >= end) return;
    uint32_t j = start;
    for (; end - j >= VELRI_VEC_F32; j += VELRI_VEC_F32) {
        v_store_f32(dst + j, v_load_f32(src + j));
    }
    for (; j < end; ++j) {
        dst[j] = src[j];
    }
}

static inline void mask_ring_segment_f32(const float *xr, float *yr, uint32_t s_lo, uint32_t s_hi,
                                         uint32_t logical_off, uint32_t min_j, uint32_t max_j,
                                         bool inplace) {
    if (s_lo >= s_hi) return;
    uint32_t lo_j = logical_off + s_lo;
    uint32_t hi_j = logical_off + s_hi;
    uint32_t vis_start =
        (min_j <= lo_j) ? s_lo : ((min_j >= hi_j) ? s_hi : (min_j - logical_off));
    uint32_t vis_end =
        (max_j <= lo_j) ? s_lo : ((max_j >= hi_j) ? s_hi : (max_j - logical_off));
    if (vis_end < vis_start) vis_end = vis_start;

    fill_range_f32(yr, s_lo, vis_start, VELRI_MATH_NEG_INF_SENTINEL);
    if (!inplace) {
        copy_range_f32(xr, yr, vis_start, vis_end);
    }
    fill_range_f32(yr, vis_end, s_hi, VELRI_MATH_NEG_INF_SENTINEL);
}

static inline bool sparse_pos_visible(uint32_t logical_j, uint32_t max_j,
                                      const int32_t *sb_row, uint32_t k_blocks,
                                      uint32_t block_size, bool keep_tail) {
    if (keep_tail) {
        uint32_t tail_start = (max_j / block_size) * block_size;
        if (logical_j >= tail_start) {
            return true;
        }
    }
    int32_t blk = (int32_t)(logical_j / block_size);
    for (uint32_t k = 0u; k < k_blocks; ++k) {
        if (sb_row[k] == blk) {
            return true;
        }
    }
    return false;
}

void VELRI_CPU_FN(mask_scores_f32)(const float *x, uint32_t tsx, uint32_t hsx,
                                   const int32_t *sparse_blocks, uint32_t sb_stride,
                                   uint32_t k_blocks, uint32_t sparse_block_size,
                                   uint32_t sparse_keep_tail, float *y, uint32_t tsy,
                                   uint32_t hsy, uint32_t t0, uint32_t t1, uint32_t n_heads,
                                   uint32_t kv_pos, uint32_t kv_end, uint32_t total_kv,
                                   uint32_t sliding_window, uint32_t causal_flags) {
    bool inplace = (y == x) && (tsx == tsy) && (hsx == hsy);
    bool is_causal = (causal_flags & 1u) != 0u;
    bool ring_wrapped = ((causal_flags & 2u) != 0u) && (kv_end > 0u) && (total_kv > kv_end);
    uint32_t rem = ring_wrapped ? (total_kv % kv_end) : 0u;
    uint32_t base = total_kv - rem;
    uint32_t limit_kv = ring_wrapped ? total_kv : kv_end;
    uint64_t sparse_budget = (uint64_t)k_blocks * (uint64_t)sparse_block_size;

    for (uint32_t t = t0; t < t1; ++t) {
        uint32_t q_pos = kv_pos + t;
        uint32_t max_j = (is_causal && (q_pos + 1u) < limit_kv) ? (q_pos + 1u) : limit_kv;
        uint32_t min_j =
            (sliding_window > 0u && max_j > sliding_window) ? (max_j - sliding_window) : 0u;
        bool use_sparse = (sparse_block_size > 0u && sparse_blocks != nullptr &&
                           (uint64_t)max_j > sparse_budget);
        const int32_t *sb_row =
            use_sparse ? (sparse_blocks + (uint64_t)t * (uint64_t)sb_stride) : nullptr;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float *xr = x + (uint64_t)t * (uint64_t)tsx + (uint64_t)h * (uint64_t)hsx;
            float *yr = y + (uint64_t)t * (uint64_t)tsy + (uint64_t)h * (uint64_t)hsy;
            if (use_sparse) {
                for (uint32_t k = 0u; k < kv_end; ++k) {
                    uint32_t lj =
                        ring_wrapped ? ((k < rem) ? (base + k) : (base - kv_end + k)) : k;
                    bool vis = (lj >= min_j && lj < max_j) &&
                               sparse_pos_visible(lj, max_j, sb_row, k_blocks, sparse_block_size,
                                                  sparse_keep_tail != 0u);
                    yr[k] = vis ? xr[k] : VELRI_MATH_NEG_INF_SENTINEL;
                }
            } else if (ring_wrapped) {
                mask_ring_segment_f32(xr, yr, 0u, rem, base, min_j, max_j, inplace);
                mask_ring_segment_f32(xr, yr, rem, kv_end, base - kv_end, min_j, max_j, inplace);
            } else {
                uint32_t lo_fill = (min_j < kv_end) ? min_j : kv_end;
                fill_range_f32(yr, 0u, lo_fill, VELRI_MATH_NEG_INF_SENTINEL);
                if (!inplace) {
                    copy_range_f32(xr, yr, min_j, max_j);
                }
                fill_range_f32(yr, max_j, kv_end, VELRI_MATH_NEG_INF_SENTINEL);
            }
        }
    }
}

/* ---- Softmax (Full Row + 2-Pass Parallel Chunks) ---- */

static inline float row_max_f32(const float *xr, uint32_t c0, uint32_t c1) {
    if (c0 >= c1) return VELRI_MATH_NEG_INF_SENTINEL;
    vf32_t vm0 = v_splat_f32(VELRI_MATH_NEG_INF_SENTINEL);
    vf32_t vm1 = v_splat_f32(VELRI_MATH_NEG_INF_SENTINEL);
    uint32_t c = c0;
    for (; c1 - c >= 2u * VELRI_VEC_F32; c += 2u * VELRI_VEC_F32) {
        vf32_t v0 = v_load_f32(xr + c);
        vf32_t v1 = v_load_f32(xr + c + VELRI_VEC_F32);
        vm0 = v_select_f32(v0 > vm0, v0, vm0);
        vm1 = v_select_f32(v1 > vm1, v1, vm1);
    }
    for (; c1 - c >= VELRI_VEC_F32; c += VELRI_VEC_F32) {
        vf32_t v0 = v_load_f32(xr + c);
        vm0 = v_select_f32(v0 > vm0, v0, vm0);
    }
    vm0 = v_select_f32(vm1 > vm0, vm1, vm0);
    float m = hmax_f32(vm0);
    for (; c < c1; ++c) {
        float v = xr[c];
        if (v > m) m = v;
    }
    return m;
}

static void softmax_rows_small(const float *x, uint32_t x_stride, float *y, uint32_t y_stride,
                               uint32_t r0, uint32_t r1, uint32_t cols) {
    alignas(64) float tmp[1024];
    vf32_t v_cut = v_splat_f32(VELRI_MATH_NEG_INF_CUTOFF);
    vf32_t v_zero = v_splat_f32(0.0f);
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        float m = row_max_f32(xr, 0u, cols);
        if (!(m > VELRI_MATH_NEG_INF_CUTOFF)) {
            fill_range_f32(yr, 0u, cols, 0.0f);
            continue;
        }
        vf32_t vm = v_splat_f32(m);
        vf32_t vsum = v_splat_f32(0.0f);
        uint32_t c = 0u;
        for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
            vf32_t v = v_load_f32(xr + c);
            vf32_t e = v_select_f32(v > v_cut, v_fast_expf(v - vm), v_zero);
            v_store_f32(tmp + c, e);
            vsum = vsum + e;
        }
        float sum = hsum_f32(vsum);
        for (; c < cols; ++c) {
            float v = xr[c];
            float e = (v > VELRI_MATH_NEG_INF_CUTOFF) ? fast_expf(v - m) : 0.0f;
            tmp[c] = e;
            sum += e;
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        vf32_t v_inv = v_splat_f32(inv_sum);
        c = 0u;
        for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
            v_store_f32(yr + c, v_load_f32(tmp + c) * v_inv);
        }
        for (; c < cols; ++c) {
            yr[c] = tmp[c] * inv_sum;
        }
    }
}

static void softmax_rows_large(const float *x, uint32_t x_stride, float *y, uint32_t y_stride,
                               uint32_t r0, uint32_t r1, uint32_t cols) {
    vf32_t v_cut = v_splat_f32(VELRI_MATH_NEG_INF_CUTOFF);
    vf32_t v_zero = v_splat_f32(0.0f);
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        float m = row_max_f32(xr, 0u, cols);
        if (!(m > VELRI_MATH_NEG_INF_CUTOFF)) {
            fill_range_f32(yr, 0u, cols, 0.0f);
            continue;
        }
        vf32_t vm = v_splat_f32(m);
        vf32_t vsum = v_splat_f32(0.0f);
        uint32_t c = 0u;
        for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
            vf32_t v = v_load_f32(xr + c);
            vf32_t e = v_select_f32(v > v_cut, v_fast_expf(v - vm), v_zero);
            v_store_f32(yr + c, e);
            vsum = vsum + e;
        }
        float sum = hsum_f32(vsum);
        for (; c < cols; ++c) {
            float v = xr[c];
            float e = (v > VELRI_MATH_NEG_INF_CUTOFF) ? fast_expf(v - m) : 0.0f;
            yr[c] = e;
            sum += e;
        }
        float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        vf32_t v_inv = v_splat_f32(inv_sum);
        c = 0u;
        for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
            v_store_f32(yr + c, v_load_f32(yr + c) * v_inv);
        }
        for (; c < cols; ++c) {
            yr[c] *= inv_sum;
        }
    }
}

void VELRI_CPU_FN(softmax_f32)(const float *x, uint32_t x_stride, float *y, uint32_t y_stride,
                               uint32_t r0, uint32_t r1, uint32_t cols) {
    if (cols <= 1024u) {
        softmax_rows_small(x, x_stride, y, y_stride, r0, r1, cols);
    } else {
        softmax_rows_large(x, x_stride, y, y_stride, r0, r1, cols);
    }
}

void VELRI_CPU_FN(softmax_chunk_stats_f32)(const float *xr, uint32_t c0, uint32_t c1,
                                           float *out_max, float *out_sum) {
    if (c0 >= c1) {
        out_max[0] = VELRI_MATH_NEG_INF_SENTINEL;
        out_sum[0] = 0.0f;
        return;
    }
    float m = row_max_f32(xr, c0, c1);
    if (!(m > VELRI_MATH_NEG_INF_CUTOFF)) {
        out_max[0] = VELRI_MATH_NEG_INF_SENTINEL;
        out_sum[0] = 0.0f;
        return;
    }
    vf32_t vm = v_splat_f32(m);
    vf32_t v_cut = v_splat_f32(VELRI_MATH_NEG_INF_CUTOFF);
    vf32_t v_zero = v_splat_f32(0.0f);
    vf32_t vsum = v_splat_f32(0.0f);
    uint32_t c = c0;
    for (; c1 - c >= VELRI_VEC_F32; c += VELRI_VEC_F32) {
        vf32_t v = v_load_f32(xr + c);
        vsum = vsum + v_select_f32(v > v_cut, v_fast_expf(v - vm), v_zero);
    }
    float sum = hsum_f32(vsum);
    for (; c < c1; ++c) {
        float v = xr[c];
        sum += (v > VELRI_MATH_NEG_INF_CUTOFF) ? fast_expf(v - m) : 0.0f;
    }
    out_max[0] = m;
    out_sum[0] = sum;
}

void VELRI_CPU_FN(softmax_chunk_norm_f32)(const float *xr, float *yr, uint32_t c0, uint32_t c1,
                                          float global_max, float inv_sum) {
    if (c0 >= c1) return;
    if (!(global_max > VELRI_MATH_NEG_INF_CUTOFF) || inv_sum == 0.0f) {
        fill_range_f32(yr, c0, c1, 0.0f);
        return;
    }
    vf32_t vm = v_splat_f32(global_max);
    vf32_t v_inv = v_splat_f32(inv_sum);
    vf32_t v_cut = v_splat_f32(VELRI_MATH_NEG_INF_CUTOFF);
    vf32_t v_zero = v_splat_f32(0.0f);
    uint32_t c = c0;
    for (; c1 - c >= VELRI_VEC_F32; c += VELRI_VEC_F32) {
        vf32_t v = v_load_f32(xr + c);
        v_store_f32(yr + c, v_select_f32(v > v_cut, v_fast_expf(v - vm) * v_inv, v_zero));
    }
    for (; c < c1; ++c) {
        float v = xr[c];
        yr[c] = (v > VELRI_MATH_NEG_INF_CUTOFF) ? (fast_expf(v - global_max) * inv_sum) : 0.0f;
    }
}

/* ---- Vector AXPBY & MUL ---- */

void VELRI_CPU_FN(vec_axpby_f32)(float alpha, const float *a, float beta, const float *b, float *y,
                                 uint32_t i0, uint32_t i1) {
    if (i0 >= i1) return;
    uint32_t i = i0;
    if (beta == 0.0f) {
        vf32_t va = v_splat_f32(alpha);
        for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {
            v_store_f32(y + i, va * v_load_f32(a + i));
        }
        for (; i < i1; ++i) {
            y[i] = alpha * a[i];
        }
    } else if (alpha == 1.0f && beta == 1.0f) {
        for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {
            v_store_f32(y + i, v_load_f32(a + i) + v_load_f32(b + i));
        }
        for (; i < i1; ++i) {
            y[i] = a[i] + b[i];
        }
    } else {
        vf32_t va = v_splat_f32(alpha);
        vf32_t vb = v_splat_f32(beta);
        for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {
            v_store_f32(y + i, va * v_load_f32(a + i) + vb * v_load_f32(b + i));
        }
        for (; i < i1; ++i) {
            y[i] = alpha * a[i] + beta * b[i];
        }
    }
}

void VELRI_CPU_FN(vec_mul_f32)(const float *a, const float *b, float *y, uint32_t i0, uint32_t i1) {
    if (i0 >= i1) return;
    uint32_t i = i0;
    for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {
        v_store_f32(y + i, v_load_f32(a + i) * v_load_f32(b + i));
    }
    for (; i < i1; ++i) {
        y[i] = a[i] * b[i];
    }
}

/* ---- FWHT (Radix-4/2 Stockham + Kronecker DCT-II) ---- */

static inline void stockham_r4(const float *src, float *dst, uint32_t block_size) {
    uint32_t kq = block_size >> 2u;
    uint32_t k = 0u;
    for (; k + VELRI_VEC_F32 <= kq; k += VELRI_VEC_F32) {
        float t0[VELRI_VEC_F32], t1[VELRI_VEC_F32], t2[VELRI_VEC_F32], t3[VELRI_VEC_F32];
        for (uint32_t j = 0u; j < VELRI_VEC_F32; ++j) {
            uint32_t base = (k + j) << 2u;
            t0[j] = src[base + 0u];
            t1[j] = src[base + 1u];
            t2[j] = src[base + 2u];
            t3[j] = src[base + 3u];
        }
        vf32_t y0, y1, y2, y3;
        v_hadamard4(v_load_f32(t0), v_load_f32(t1), v_load_f32(t2), v_load_f32(t3), &y0, &y1, &y2,
                    &y3);
        v_store_f32(dst + k + 0u * kq, y0);
        v_store_f32(dst + k + 1u * kq, y1);
        v_store_f32(dst + k + 2u * kq, y2);
        v_store_f32(dst + k + 3u * kq, y3);
    }
    for (; k < kq; ++k) {
        vf32_4 h = hadamard4(v_load4_f32(src + (k << 2u)));
        dst[k + 0u * kq] = h[0];
        dst[k + 1u * kq] = h[1];
        dst[k + 2u * kq] = h[2];
        dst[k + 3u * kq] = h[3];
    }
}

static inline void stockham_r2(const float *src, float *dst, uint32_t block_size) {
    uint32_t kh = block_size >> 1u;
    uint32_t k = 0u;
    for (; k + VELRI_VEC_F32 <= kh; k += VELRI_VEC_F32) {
        float ta[VELRI_VEC_F32], tb[VELRI_VEC_F32];
        for (uint32_t j = 0u; j < VELRI_VEC_F32; ++j) {
            uint32_t base = (k + j) << 1u;
            ta[j] = src[base];
            tb[j] = src[base + 1u];
        }
        vf32_t va = v_load_f32(ta);
        vf32_t vb = v_load_f32(tb);
        v_store_f32(dst + k, va + vb);
        v_store_f32(dst + k + kh, va - vb);
    }
    for (; k < kh; ++k) {
        float a = src[k << 1u];
        float b = src[(k << 1u) + 1u];
        dst[k] = a + b;
        dst[k + kh] = a - b;
    }
}

static inline void scale_by_suh_f32(const float *src, float *dst, const uint8_t *suh,
                                    uint32_t suh_mode, uint32_t start, uint32_t count) {
    if (suh_mode == VELRI_MATH_FWHT_SUH_F32) {
        const float *sf = (const float *)suh + start;
        uint32_t c = 0u;
        for (; c + VELRI_VEC_F32 <= count; c += VELRI_VEC_F32) {
            v_store_f32(dst + c, v_load_f32(src + c) * v_load_f32(sf + c));
        }
        for (; c < count; ++c) {
            dst[c] = src[c] * sf[c];
        }
    } else if (suh_mode == VELRI_MATH_FWHT_SUH_F16) {
        const uint16_t *sh = (const uint16_t *)suh + start;
        uint32_t c = 0u;
        for (; c + VELRI_VEC_F32 <= count; c += VELRI_VEC_F32) {
            v_store_f32(dst + c, v_load_f32(src + c) * v_load_f16_f32(sh + c));
        }
        for (; c < count; ++c) {
            dst[c] = src[c] * f16_to_f32(sh[c]);
        }
    } else if (dst != src) {
        copy_range_f32(src, dst, 0u, count);
    }
}

static inline vf32_4 load4_suh(const uint8_t *suh, uint32_t suh_mode, uint32_t offset) {
    if (suh_mode == VELRI_MATH_FWHT_SUH_F32) {
        return v_load4_f32((const float *)suh + offset);
    }
    return v_load4_f16_f32((const uint16_t *)suh + offset);
}

static void fwht_rows_block(const float *x, uint32_t x_stride, uint32_t x_cols, const uint8_t *suh,
                            uint32_t suh_mode, float *y, uint32_t y_stride, uint32_t y_cols,
                            uint32_t r0, uint32_t r1, uint32_t block_size, uint32_t inverse) {
    uint32_t kq = block_size >> 2u;
    float norm = 1.0f / sqrtf((float)block_size);
    vf32_4 v_norm4 = (vf32_4){norm, norm, norm, norm};
    bool has_suh = (suh_mode == VELRI_MATH_FWHT_SUH_F32 || suh_mode == VELRI_MATH_FWHT_SUH_F16);
    bool pre_suh = has_suh && (inverse == 0u);
    bool post_suh = has_suh && (inverse != 0u);

    alignas(64) float buf_a[256];
    alignas(64) float buf_b[256];

    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        for (uint32_t c0 = 0u; c0 < y_cols; c0 += block_size) {
            if (c0 >= x_cols) {
                fill_range_f32(yr, c0, c0 + block_size, 0.0f);
                continue;
            }
            if (c0 + block_size <= x_cols) {
                for (uint32_t k = 0u; k < kq; ++k) {
                    uint32_t base = c0 + (k << 2u);
                    vf32_4 a = v_load4_f32(xr + base) * v_norm4;
                    if (pre_suh) {
                        a = a * load4_suh(suh, suh_mode, base);
                    }
                    vf32_4 h = hadamard4(a);
                    buf_a[k + 0u * kq] = h[0];
                    buf_a[k + 1u * kq] = h[1];
                    buf_a[k + 2u * kq] = h[2];
                    buf_a[k + 3u * kq] = h[3];
                }
            } else {
                for (uint32_t k = 0u; k < kq; ++k) {
                    uint32_t base = c0 + (k << 2u);
                    float v0 = (base + 0u < x_cols) ? xr[base + 0u] : 0.0f;
                    float v1 = (base + 1u < x_cols) ? xr[base + 1u] : 0.0f;
                    float v2 = (base + 2u < x_cols) ? xr[base + 2u] : 0.0f;
                    float v3 = (base + 3u < x_cols) ? xr[base + 3u] : 0.0f;
                    vf32_4 a = (vf32_4){v0, v1, v2, v3} * v_norm4;
                    if (pre_suh) {
                        a = a * load4_suh(suh, suh_mode, base);
                    }
                    vf32_4 h = hadamard4(a);
                    buf_a[k + 0u * kq] = h[0];
                    buf_a[k + 1u * kq] = h[1];
                    buf_a[k + 2u * kq] = h[2];
                    buf_a[k + 3u * kq] = h[3];
                }
            }

            if (block_size == 16u) {
                stockham_r4(buf_a, yr + c0, 16u);
            } else if (block_size == 32u) {
                stockham_r4(buf_a, buf_b, 32u);
                stockham_r2(buf_b, yr + c0, 32u);
            } else if (block_size == 64u) {
                stockham_r4(buf_a, buf_b, 64u);
                stockham_r4(buf_b, yr + c0, 64u);
            } else if (block_size == 128u) {
                stockham_r4(buf_a, buf_b, 128u);
                stockham_r4(buf_b, buf_a, 128u);
                stockham_r2(buf_a, yr + c0, 128u);
            } else {
                stockham_r4(buf_a, buf_b, 256u);
                stockham_r4(buf_b, buf_a, 256u);
                stockham_r4(buf_a, yr + c0, 256u);
            }

            if (post_suh) {
                scale_by_suh_f32(yr + c0, yr + c0, suh, suh_mode, c0, block_size);
            }
        }
    }
}

static void dct_ii_rows(float *yr, uint32_t p2, uint32_t q, const float *dct_tbl,
                        uint32_t inverse) {
    alignas(64) float tmp[VELRI_MATH_FWHT_MAX_ODD_Q];
    for (uint32_t p = 0u; p < p2; ++p) {
        float *seg = yr + (uint64_t)p * (uint64_t)q;
        if (inverse != 0u) {
            fill_range_f32(tmp, 0u, q, 0.0f);
            for (uint32_t j = 0u; j < q; ++j) {
                float sj = seg[j];
                vf32_t vsj = v_splat_f32(sj);
                const float *row = dct_tbl + (uint64_t)j * (uint64_t)q;
                uint32_t i = 0u;
                for (; i + VELRI_VEC_F32 <= q; i += VELRI_VEC_F32) {
                    v_store_f32(tmp + i, v_load_f32(tmp + i) + v_load_f32(row + i) * vsj);
                }
                for (; i < q; ++i) {
                    tmp[i] += row[i] * sj;
                }
            }
        } else {
            for (uint32_t i = 0u; i < q; ++i) {
                const float *row = dct_tbl + (uint64_t)i * (uint64_t)q;
                vf32_t acc = v_splat_f32(0.0f);
                uint32_t j = 0u;
                for (; j + VELRI_VEC_F32 <= q; j += VELRI_VEC_F32) {
                    acc = acc + v_load_f32(row + j) * v_load_f32(seg + j);
                }
                float sum = hsum_f32(acc);
                for (; j < q; ++j) {
                    sum += row[j] * seg[j];
                }
                tmp[i] = sum;
            }
        }
        copy_range_f32(tmp, seg, 0u, q);
    }
}

static void fwht_strided_inplace(float *buf, uint32_t n_pow2, uint32_t stride) {
    for (uint32_t h = 1u; h < n_pow2; h <<= 1u) {
        uint32_t step = h << 1u;
        for (uint32_t p = 0u; p < n_pow2; p += step) {
            for (uint32_t i = 0u; i < h; ++i) {
                float *a = buf + (uint64_t)(p + i) * (uint64_t)stride;
                float *b = buf + (uint64_t)(p + i + h) * (uint64_t)stride;
                uint32_t m = 0u;
                for (; m + VELRI_VEC_F32 <= stride; m += VELRI_VEC_F32) {
                    vf32_t vu = v_load_f32(a + m);
                    vf32_t vv = v_load_f32(b + m);
                    v_store_f32(a + m, vu + vv);
                    v_store_f32(b + m, vu - vv);
                }
                for (; m < stride; ++m) {
                    float u = a[m];
                    float v = b[m];
                    a[m] = u + v;
                    b[m] = u - v;
                }
            }
        }
    }
    float inv_sqrt = 1.0f / sqrtf((float)n_pow2);
    vf32_t v_inv = v_splat_f32(inv_sqrt);
    uint32_t total = n_pow2 * stride;
    uint32_t i = 0u;
    for (; i + VELRI_VEC_F32 <= total; i += VELRI_VEC_F32) {
        v_store_f32(buf + i, v_load_f32(buf + i) * v_inv);
    }
    for (; i < total; ++i) {
        buf[i] *= inv_sqrt;
    }
}

static void ortho_kronecker_rows(const float *x, uint32_t x_stride, uint32_t x_cols,
                                 const uint8_t *suh, uint32_t suh_mode, float *y, uint32_t y_stride,
                                 uint32_t y_cols, uint32_t r0, uint32_t r1, uint32_t inverse,
                                 const float *dct_tbl) {
    uint32_t p2 = y_cols & (~y_cols + 1u);
    uint32_t q = y_cols / p2;
    bool has_suh = (suh_mode == VELRI_MATH_FWHT_SUH_F32 || suh_mode == VELRI_MATH_FWHT_SUH_F16);
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        if (inverse == 0u && has_suh) {
            scale_by_suh_f32(xr, yr, suh, suh_mode, 0u, x_cols);
        } else if (yr != xr) {
            copy_range_f32(xr, yr, 0u, x_cols);
        }
        fill_range_f32(yr, x_cols, y_cols, 0.0f);
        if (q > 1u) {
            dct_ii_rows(yr, p2, q, dct_tbl, inverse);
        }
        fwht_strided_inplace(yr, p2, q);
        if (inverse != 0u && has_suh) {
            scale_by_suh_f32(yr, yr, suh, suh_mode, 0u, y_cols);
        }
    }
}

void VELRI_CPU_FN(fwht_f32)(const float *x, uint32_t x_stride, uint32_t x_cols, const uint8_t *suh,
                            uint32_t suh_mode, float *y, uint32_t y_stride, uint32_t y_cols,
                            uint32_t r0, uint32_t r1, uint32_t block_size, uint32_t inverse,
                            const float *dct_tbl) {
    if (r0 >= r1 || y_cols == 0u || (block_size != 1u && x_cols > y_cols)) {
        return;
    }
    if (block_size == 0u) {
        ortho_kronecker_rows(x, x_stride, x_cols, suh, suh_mode, y, y_stride, y_cols, r0, r1,
                             inverse, dct_tbl);
    } else if (block_size == 1u) {
        uint32_t copy_cols = (x_cols < y_cols) ? x_cols : y_cols;
        for (uint32_t r = r0; r < r1; ++r) {
            const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
            float *yr = y + (uint64_t)r * (uint64_t)y_stride;
            scale_by_suh_f32(xr, yr, suh, suh_mode, 0u, copy_cols);
            fill_range_f32(yr, copy_cols, y_cols, 0.0f);
        }
    } else {
        uint32_t b = (block_size == 256u || block_size == 128u || block_size == 64u ||
                      block_size == 32u)
                         ? block_size
                         : 16u;
        fwht_rows_block(x, x_stride, x_cols, suh, suh_mode, y, y_stride, y_cols, r0, r1, b,
                        inverse);
    }
}

/* ---- Per-Row Symmetric INT8 Quantization ---- */

void VELRI_CPU_FN(quantize_row_f32_i8)(const float *x, uint32_t x_stride, int8_t *x_i8,
                                       uint32_t xi8_stride, float *scale_out, uint32_t r0,
                                       uint32_t r1, uint32_t cols) {
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        int8_t *qr = x_i8 + (uint64_t)r * (uint64_t)xi8_stride;
        float amax = row_max_abs_f32(xr, cols);
        quantize_hot_row_f32_i8(xr, qr, scale_out, r, cols, amax);
    }
}
