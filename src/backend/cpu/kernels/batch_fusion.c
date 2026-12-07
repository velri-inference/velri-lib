#include "common.h"

static inline float rmsnorm_apply_amax_f32(const float *src, const float *weight,
                                           uint32_t has_weight, float *dst, uint32_t dim,
                                           float inv_rms, uint32_t unit_offset) {
    vf32_t v_inv = v_splat_f32(inv_rms);
    vf32_t v_amax = v_splat_f32(0.0f);
    uint32_t d = 0u;
    float amax = 0.0f;

    if (has_weight != 0u) {
        if (unit_offset != 0u) {
            vf32_t v_one = v_splat_f32(1.0f);
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = (v_load_f32(src + d) * v_inv) * (v_one + v_load_f32(weight + d));
                v_store_f32(dst + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = src[d] * inv_rms * (1.0f + weight[d]);
                dst[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = (v_load_f32(src + d) * v_inv) * v_load_f32(weight + d);
                v_store_f32(dst + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = src[d] * inv_rms * weight[d];
                dst[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        }
    } else {
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            vf32_t v = v_load_f32(src + d) * v_inv;
            v_store_f32(dst + d, v);
            vf32_t a = v_abs_f32(v);
            v_amax = v_select_f32(a > v_amax, a, v_amax);
        }
        amax = hmax_f32(v_amax);
        for (; d < dim; ++d) {
            float v = src[d] * inv_rms;
            dst[d] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
    }
    return amax;
}

static inline float add_sum_sq_row_f32(float *rr, const float *xr, uint32_t dim) {
    vf32_t acc0 = v_splat_f32(0.0f);
    vf32_t acc1 = v_splat_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
        vf32_t s0 = v_load_f32(rr + d) + v_load_f32(xr + d);
        vf32_t s1 = v_load_f32(rr + d + VELRI_VEC_F32) + v_load_f32(xr + d + VELRI_VEC_F32);
        v_store_f32(rr + d, s0);
        v_store_f32(rr + d + VELRI_VEC_F32, s1);
        acc0 = acc0 + s0 * s0;
        acc1 = acc1 + s1 * s1;
    }
    for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
        vf32_t s0 = v_load_f32(rr + d) + v_load_f32(xr + d);
        v_store_f32(rr + d, s0);
        acc0 = acc0 + s0 * s0;
    }
    float sum_sq = hsum_f32(acc0 + acc1);
    for (; d < dim; ++d) {
        float s = rr[d] + xr[d];
        rr[d] = s;
        sum_sq += s * s;
    }
    return sum_sq;
}

static inline float sum_sq_row_f32(const float *xr, uint32_t dim) {
    vf32_t acc0 = v_splat_f32(0.0f);
    vf32_t acc1 = v_splat_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
        vf32_t v0 = v_load_f32(xr + d);
        vf32_t v1 = v_load_f32(xr + d + VELRI_VEC_F32);
        acc0 = acc0 + v0 * v0;
        acc1 = acc1 + v1 * v1;
    }
    for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
        vf32_t v0 = v_load_f32(xr + d);
        acc0 = acc0 + v0 * v0;
    }
    float sum_sq = hsum_f32(acc0 + acc1);
    for (; d < dim; ++d) {
        float v = xr[d];
        sum_sq += v * v;
    }
    return sum_sq;
}

void VELRI_CPU_FN(fused_add_rmsnorm_f32)(float *residual_inout, uint32_t r_stride, const float *x,
                                         uint32_t x_stride, const float *weight,
                                         uint32_t has_weight, float *y, uint32_t y_stride,
                                         uint32_t r0, uint32_t r1, uint32_t dim, float eps,
                                         uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        float *rr = residual_inout + (uint64_t)r * (uint64_t)r_stride;
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        float sum_sq = add_sum_sq_row_f32(rr, xr, dim);
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        vf32_t v_inv = v_splat_f32(inv_rms);
        uint32_t d = 0u;
        if (has_weight != 0u) {
            if (unit_offset != 0u) {
                vf32_t v_one = v_splat_f32(1.0f);
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    v_store_f32(yr + d, (v_load_f32(rr + d) * v_inv) *
                                            (v_one + v_load_f32(weight + d)));
                }
                for (; d < dim; ++d) {
                    yr[d] = rr[d] * inv_rms * (1.0f + weight[d]);
                }
            } else {
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    v_store_f32(yr + d, (v_load_f32(rr + d) * v_inv) * v_load_f32(weight + d));
                }
                for (; d < dim; ++d) {
                    yr[d] = rr[d] * inv_rms * weight[d];
                }
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                v_store_f32(yr + d, v_load_f32(rr + d) * v_inv);
            }
            for (; d < dim; ++d) {
                yr[d] = rr[d] * inv_rms;
            }
        }
    }
}

void VELRI_CPU_FN(rms_quant_f32)(const float *x, uint32_t x_stride, const float *weight,
                                 uint32_t has_weight, float *y, uint32_t y_stride, int8_t *x_i8,
                                 uint32_t xi8_stride, float *scale_out, uint32_t r0, uint32_t r1,
                                 uint32_t dim, float eps, uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        int8_t *qr = x_i8 + (uint64_t)r * (uint64_t)xi8_stride;
        float sum_sq = sum_sq_row_f32(xr, dim);
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        float amax = rmsnorm_apply_amax_f32(xr, weight, has_weight, yr, dim, inv_rms, unit_offset);
        quantize_hot_row_f32_i8(yr, qr, scale_out, r, dim, amax);
    }
}

void VELRI_CPU_FN(add_rms_quant_f32)(float *residual_inout, uint32_t r_stride, const float *delta,
                                     uint32_t d_stride, const float *weight, uint32_t has_weight,
                                     float *y, uint32_t y_stride, int8_t *x_i8, uint32_t xi8_stride,
                                     float *scale_out, uint32_t r0, uint32_t r1, uint32_t dim,
                                     float eps, uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        float *rr = residual_inout + (uint64_t)r * (uint64_t)r_stride;
        const float *dr = delta + (uint64_t)r * (uint64_t)d_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        int8_t *qr = x_i8 + (uint64_t)r * (uint64_t)xi8_stride;
        float sum_sq = add_sum_sq_row_f32(rr, dr, dim);
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        float amax = rmsnorm_apply_amax_f32(rr, weight, has_weight, yr, dim, inv_rms, unit_offset);
        quantize_hot_row_f32_i8(yr, qr, scale_out, r, dim, amax);
    }
}

void VELRI_CPU_FN(layernorm_quant_f32)(const float *x, uint32_t x_stride, const float *weight,
                                       uint32_t has_weight, const float *bias, uint32_t has_bias,
                                       float *y, uint32_t y_stride, int8_t *x_i8,
                                       uint32_t xi8_stride, float *scale_out, uint32_t r0,
                                       uint32_t r1, uint32_t dim, float eps) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
        int8_t *qr = x_i8 + (uint64_t)r * (uint64_t)xi8_stride;

        vf32_t s0 = v_splat_f32(0.0f);
        vf32_t s1 = v_splat_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
            s0 = s0 + v_load_f32(xr + d);
            s1 = s1 + v_load_f32(xr + d + VELRI_VEC_F32);
        }
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            s0 = s0 + v_load_f32(xr + d);
        }
        float sum = hsum_f32(s0 + s1);
        for (; d < dim; ++d) {
            sum += xr[d];
        }
        float mean = sum * inv_dim;
        vf32_t v_mean = v_splat_f32(mean);

        vf32_t v0 = v_splat_f32(0.0f);
        vf32_t v1 = v_splat_f32(0.0f);
        d = 0u;
        for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
            vf32_t df0 = v_load_f32(xr + d) - v_mean;
            vf32_t df1 = v_load_f32(xr + d + VELRI_VEC_F32) - v_mean;
            v0 = v0 + df0 * df0;
            v1 = v1 + df1 * df1;
        }
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            vf32_t df0 = v_load_f32(xr + d) - v_mean;
            v0 = v0 + df0 * df0;
        }
        float var_sum = hsum_f32(v0 + v1);
        for (; d < dim; ++d) {
            float df = xr[d] - mean;
            var_sum += df * df;
        }
        float inv_std = 1.0f / sqrtf(var_sum * inv_dim + eps);
        vf32_t v_inv = v_splat_f32(inv_std);
        vf32_t v_amax = v_splat_f32(0.0f);
        float amax = 0.0f;

        d = 0u;
        if (has_weight != 0u && has_bias != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = ((v_load_f32(xr + d) - v_mean) * v_inv) * v_load_f32(weight + d) +
                           v_load_f32(bias + d);
                v_store_f32(yr + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = ((xr[d] - mean) * inv_std) * weight[d] + bias[d];
                yr[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        } else if (has_weight != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = ((v_load_f32(xr + d) - v_mean) * v_inv) * v_load_f32(weight + d);
                v_store_f32(yr + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = (xr[d] - mean) * inv_std * weight[d];
                yr[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        } else if (has_bias != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = (v_load_f32(xr + d) - v_mean) * v_inv + v_load_f32(bias + d);
                v_store_f32(yr + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = (xr[d] - mean) * inv_std + bias[d];
                yr[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t v = (v_load_f32(xr + d) - v_mean) * v_inv;
                v_store_f32(yr + d, v);
                vf32_t a = v_abs_f32(v);
                v_amax = v_select_f32(a > v_amax, a, v_amax);
            }
            amax = hmax_f32(v_amax);
            for (; d < dim; ++d) {
                float v = (xr[d] - mean) * inv_std;
                yr[d] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
        }
        quantize_hot_row_f32_i8(yr, qr, scale_out, r, dim, amax);
    }
}

#define DEFINE_GATED_ACT(NAME, V_ACT, S_ACT)                                                       \
    void VELRI_CPU_FN(NAME)(const float *gate, const float *up, float *y, uint32_t i0,             \
                            uint32_t i1, float clamp_limit) {                                      \
        if (i0 >= i1) return;                                                                      \
        uint32_t i = i0;                                                                           \
        if (clamp_limit > 0.0f) {                                                                  \
            vf32_t v_lo = v_splat_f32(-clamp_limit);                                               \
            vf32_t v_hi = v_splat_f32(clamp_limit);                                                \
            for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {                                  \
                vf32_t g = v_fast_clampf(v_load_f32(gate + i), v_lo, v_hi);                        \
                vf32_t u = v_fast_clampf(v_load_f32(up + i), v_lo, v_hi);                          \
                v_store_f32(y + i, V_ACT(g) * u);                                                  \
            }                                                                                      \
            for (; i < i1; ++i) {                                                                  \
                float g = fast_clampf(gate[i], -clamp_limit, clamp_limit);                         \
                float u = fast_clampf(up[i], -clamp_limit, clamp_limit);                           \
                y[i] = S_ACT(g) * u;                                                               \
            }                                                                                      \
        } else {                                                                                   \
            for (; i1 - i >= VELRI_VEC_F32; i += VELRI_VEC_F32) {                                  \
                vf32_t g = v_load_f32(gate + i);                                                   \
                vf32_t u = v_load_f32(up + i);                                                     \
                v_store_f32(y + i, V_ACT(g) * u);                                                  \
            }                                                                                      \
            for (; i < i1; ++i) {                                                                  \
                y[i] = S_ACT(gate[i]) * up[i];                                                     \
            }                                                                                      \
        }                                                                                          \
    }

#define DEFINE_GATED_ACT_QUANT(NAME, V_ACT, S_ACT)                                                 \
    void VELRI_CPU_FN(NAME)(const float *gate, const float *up, float *y, int8_t *x_i8,            \
                            uint32_t xi8_stride, float *scale_out, uint32_t r0, uint32_t r1,       \
                            uint32_t cols, float clamp_limit) {                                    \
        bool do_clamp = (clamp_limit > 0.0f);                                                      \
        vf32_t v_lo = v_splat_f32(-clamp_limit);                                                   \
        vf32_t v_hi = v_splat_f32(clamp_limit);                                                    \
        for (uint32_t r = r0; r < r1; ++r) {                                                       \
            uint64_t row_off = (uint64_t)r * (uint64_t)cols;                                       \
            const float *gr = gate + row_off;                                                      \
            const float *ur = up + row_off;                                                        \
            float *yr = y + row_off;                                                               \
            int8_t *qr = x_i8 + (uint64_t)r * (uint64_t)xi8_stride;                                \
            vf32_t v_amax = v_splat_f32(0.0f);                                                     \
            uint32_t c = 0u;                                                                       \
            float amax = 0.0f;                                                                     \
            if (do_clamp) {                                                                        \
                for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {                            \
                    vf32_t g = v_fast_clampf(v_load_f32(gr + c), v_lo, v_hi);                      \
                    vf32_t u = v_fast_clampf(v_load_f32(ur + c), v_lo, v_hi);                      \
                    vf32_t v = V_ACT(g) * u;                                                       \
                    v_store_f32(yr + c, v);                                                        \
                    vf32_t a = v_abs_f32(v);                                                       \
                    v_amax = v_select_f32(a > v_amax, a, v_amax);                                  \
                }                                                                                  \
                amax = hmax_f32(v_amax);                                                           \
                for (; c < cols; ++c) {                                                            \
                    float g = fast_clampf(gr[c], -clamp_limit, clamp_limit);                       \
                    float u = fast_clampf(ur[c], -clamp_limit, clamp_limit);                       \
                    float v = S_ACT(g) * u;                                                        \
                    yr[c] = v;                                                                     \
                    float a = fabsf(v);                                                            \
                    if (a > amax) amax = a;                                                        \
                }                                                                                  \
            } else {                                                                               \
                for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {                            \
                    vf32_t v = V_ACT(v_load_f32(gr + c)) * v_load_f32(ur + c);                     \
                    v_store_f32(yr + c, v);                                                        \
                    vf32_t a = v_abs_f32(v);                                                       \
                    v_amax = v_select_f32(a > v_amax, a, v_amax);                                  \
                }                                                                                  \
                amax = hmax_f32(v_amax);                                                           \
                for (; c < cols; ++c) {                                                            \
                    float v = S_ACT(gr[c]) * ur[c];                                                \
                    yr[c] = v;                                                                     \
                    float a = fabsf(v);                                                            \
                    if (a > amax) amax = a;                                                        \
                }                                                                                  \
            }                                                                                      \
            quantize_hot_row_f32_i8(yr, qr, scale_out, r, cols, amax);                             \
        }                                                                                          \
    }

DEFINE_GATED_ACT(gated_silu_f32, v_act_silu, act_silu)
DEFINE_GATED_ACT(gated_gelu_f32, v_act_gelu_tanh, act_gelu_tanh)
DEFINE_GATED_ACT_QUANT(gated_silu_quant_f32, v_act_silu, act_silu)
DEFINE_GATED_ACT_QUANT(gated_gelu_quant_f32, v_act_gelu_tanh, act_gelu_tanh)
