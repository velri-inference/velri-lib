#include "common.h"

static inline void rmsnorm_apply_row_f32(const float *src, const float *weight, uint32_t has_weight,
                                         float *dst, uint32_t dim, float inv_rms,
                                         uint32_t unit_offset) {
    vf32_t v_inv = v_splat_f32(inv_rms);
    uint32_t d = 0u;
    if (has_weight != 0u) {
        if (unit_offset != 0u) {
            vf32_t v_one = v_splat_f32(1.0f);
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t vx = v_load_f32(src + d);
                vf32_t vw = v_one + v_load_f32(weight + d);
                v_store_f32(dst + d, (vx * v_inv) * vw);
            }
            for (; d < dim; ++d) {
                dst[d] = src[d] * inv_rms * (1.0f + weight[d]);
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t vx = v_load_f32(src + d);
                vf32_t vw = v_load_f32(weight + d);
                v_store_f32(dst + d, (vx * v_inv) * vw);
            }
            for (; d < dim; ++d) {
                dst[d] = src[d] * inv_rms * weight[d];
            }
        }
    } else {
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            v_store_f32(dst + d, v_load_f32(src + d) * v_inv);
        }
        for (; d < dim; ++d) {
            dst[d] = src[d] * inv_rms;
        }
    }
}

void VELRI_CPU_FN(rmsnorm_f32)(const float *x, uint32_t x_stride, const float *weight,
                               uint32_t has_weight, float *y, uint32_t y_stride, uint32_t r0,
                               uint32_t r1, uint32_t dim, float eps, uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;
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
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        rmsnorm_apply_row_f32(xr, weight, has_weight, yr, dim, inv_rms, unit_offset);
    }
}

void VELRI_CPU_FN(rmsnorm_bf16)(const uint16_t *x, uint32_t x_stride, const uint16_t *weight,
                                uint32_t has_weight, uint16_t *y, uint32_t y_stride, uint32_t r0,
                                uint32_t r1, uint32_t dim, float eps, uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t *xr = x + (uint64_t)r * (uint64_t)x_stride;
        uint16_t *yr = y + (uint64_t)r * (uint64_t)y_stride;
        vf32_t acc0 = v_splat_f32(0.0f);
        vf32_t acc1 = v_splat_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
            vf32_t v0 = v_load_bf16_f32(xr + d);
            vf32_t v1 = v_load_bf16_f32(xr + d + VELRI_VEC_F32);
            acc0 = acc0 + v0 * v0;
            acc1 = acc1 + v1 * v1;
        }
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            vf32_t v0 = v_load_bf16_f32(xr + d);
            acc0 = acc0 + v0 * v0;
        }
        float sum_sq = hsum_f32(acc0 + acc1);
        for (; d < dim; ++d) {
            float v = bf16_to_f32(xr[d]);
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        vf32_t v_inv = v_splat_f32(inv_rms);
        d = 0u;
        if (has_weight != 0u) {
            if (unit_offset != 0u) {
                vf32_t v_one = v_splat_f32(1.0f);
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    vf32_t vx = v_load_bf16_f32(xr + d);
                    vf32_t vw = v_one + v_load_bf16_f32(weight + d);
                    v_store_f32_bf16(yr + d, (vx * v_inv) * vw);
                }
                for (; d < dim; ++d) {
                    yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv_rms *
                                        (1.0f + bf16_to_f32(weight[d])));
                }
            } else {
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    vf32_t vx = v_load_bf16_f32(xr + d);
                    vf32_t vw = v_load_bf16_f32(weight + d);
                    v_store_f32_bf16(yr + d, (vx * v_inv) * vw);
                }
                for (; d < dim; ++d) {
                    yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv_rms * bf16_to_f32(weight[d]));
                }
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                v_store_f32_bf16(yr + d, v_load_bf16_f32(xr + d) * v_inv);
            }
            for (; d < dim; ++d) {
                yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv_rms);
            }
        }
    }
}

void VELRI_CPU_FN(rmsnorm_f16)(const uint16_t *x, uint32_t x_stride, const uint16_t *weight,
                               uint32_t has_weight, uint16_t *y, uint32_t y_stride, uint32_t r0,
                               uint32_t r1, uint32_t dim, float eps, uint32_t unit_offset) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t *xr = x + (uint64_t)r * (uint64_t)x_stride;
        uint16_t *yr = y + (uint64_t)r * (uint64_t)y_stride;
        vf32_t acc0 = v_splat_f32(0.0f);
        vf32_t acc1 = v_splat_f32(0.0f);
        uint32_t d = 0u;
        for (; d + 2u * VELRI_VEC_F32 <= dim; d += 2u * VELRI_VEC_F32) {
            vf32_t v0 = v_load_f16_f32(xr + d);
            vf32_t v1 = v_load_f16_f32(xr + d + VELRI_VEC_F32);
            acc0 = acc0 + v0 * v0;
            acc1 = acc1 + v1 * v1;
        }
        for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
            vf32_t v0 = v_load_f16_f32(xr + d);
            acc0 = acc0 + v0 * v0;
        }
        float sum_sq = hsum_f32(acc0 + acc1);
        for (; d < dim; ++d) {
            float v = f16_to_f32(xr[d]);
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrtf(sum_sq * inv_dim + eps);
        vf32_t v_inv = v_splat_f32(inv_rms);
        d = 0u;
        if (has_weight != 0u) {
            if (unit_offset != 0u) {
                vf32_t v_one = v_splat_f32(1.0f);
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    vf32_t vx = v_load_f16_f32(xr + d);
                    vf32_t vw = v_one + v_load_f16_f32(weight + d);
                    v_store_f32_f16(yr + d, (vx * v_inv) * vw);
                }
                for (; d < dim; ++d) {
                    yr[d] = f32_to_f16(f16_to_f32(xr[d]) * inv_rms *
                                       (1.0f + f16_to_f32(weight[d])));
                }
            } else {
                for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                    vf32_t vx = v_load_f16_f32(xr + d);
                    vf32_t vw = v_load_f16_f32(weight + d);
                    v_store_f32_f16(yr + d, (vx * v_inv) * vw);
                }
                for (; d < dim; ++d) {
                    yr[d] = f32_to_f16(f16_to_f32(xr[d]) * inv_rms * f16_to_f32(weight[d]));
                }
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                v_store_f32_f16(yr + d, v_load_f16_f32(xr + d) * v_inv);
            }
            for (; d < dim; ++d) {
                yr[d] = f32_to_f16(f16_to_f32(xr[d]) * inv_rms);
            }
        }
    }
}

void VELRI_CPU_FN(layernorm_f32)(const float *x, uint32_t x_stride, const float *weight,
                                 uint32_t has_weight, const float *bias, uint32_t has_bias,
                                 float *y, uint32_t y_stride, uint32_t r0, uint32_t r1,
                                 uint32_t dim, float eps) {
    if (r0 >= r1 || dim == 0u) return;
    float inv_dim = 1.0f / (float)dim;
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (uint64_t)r * (uint64_t)x_stride;
        float *yr = y + (uint64_t)r * (uint64_t)y_stride;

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

        d = 0u;
        if (has_weight != 0u && has_bias != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t norm = (v_load_f32(xr + d) - v_mean) * v_inv;
                v_store_f32(yr + d, norm * v_load_f32(weight + d) + v_load_f32(bias + d));
            }
            for (; d < dim; ++d) {
                yr[d] = ((xr[d] - mean) * inv_std) * weight[d] + bias[d];
            }
        } else if (has_weight != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t norm = (v_load_f32(xr + d) - v_mean) * v_inv;
                v_store_f32(yr + d, norm * v_load_f32(weight + d));
            }
            for (; d < dim; ++d) {
                yr[d] = (xr[d] - mean) * inv_std * weight[d];
            }
        } else if (has_bias != 0u) {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                vf32_t df = v_load_f32(xr + d) - v_mean;
                v_store_f32(yr + d, df * v_inv + v_load_f32(bias + d));
            }
            for (; d < dim; ++d) {
                yr[d] = (xr[d] - mean) * inv_std + bias[d];
            }
        } else {
            for (; d + VELRI_VEC_F32 <= dim; d += VELRI_VEC_F32) {
                v_store_f32(yr + d, (v_load_f32(xr + d) - v_mean) * v_inv);
            }
            for (; d < dim; ++d) {
                yr[d] = (xr[d] - mean) * inv_std;
            }
        }
    }
}
