#include "backend.h"

#include <math.h>
#include <string.h>

/*
 * CPU Backend Portable C23 Kernel for Generalized Orthogonal FWHT / Inner-DCT:
 *   - `block_size == 0`: Full Kronecker Inner-DCT `R_K = H_{2^a} (x) DCT-II_q`
 *   - `block_size == 1`: Elementwise `suh` scaling + optional zero-padding
 *   - `block_size >= 16`: Block-diagonal normalized FWHT (with optional zero-padding / inverse)
 *
 * Strictly zero heap allocations on hot path; all scratch fits in stack L1d.
 */

enum {
    CPU_ORTHO_F16_EXP_BIAS = 15U,
    CPU_DCT_TABLE_MAX_Q = 64U
};

static inline float cpu_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15U) << 31U;
    uint32_t exp = (uint32_t)((h >> 10U) & 0x1FU);
    uint32_t mant = (uint32_t)(h & 0x3FFU);
    uint32_t bits = 0U;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            exp = 1U;
            while ((mant & 0x400U) == 0U) {
                mant <<= 1U;
                exp--;
            }
            mant &= 0x3FFU;
            bits = sign | ((exp + (127U - CPU_ORTHO_F16_EXP_BIAS)) << 23U) | (mant << 13U);
        }
    } else if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + (127U - CPU_ORTHO_F16_EXP_BIAS)) << 23U) | (mant << 13U);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float load_suh_elem(const uint8_t *suh, uint32_t suh_mode, uint32_t idx) {
    if (suh_mode == VELRI_FWHT_SUH_F32) {
        const float *sf = (const float *)suh;
        return sf[idx];
    }
    if (suh_mode == VELRI_FWHT_SUH_F16) {
        uint16_t bits = 0U;
        memcpy(&bits, suh + (size_t)idx * 2U, sizeof(bits));
        return cpu_f16_bits_to_f32(bits);
    }
    return 1.0f;
}

static void fwht_strided_inplace(float *buf, uint32_t n_pow2, uint32_t stride) {
    for (uint32_t h = 1U; h < n_pow2; h <<= 1U) {
        uint32_t step = h << 1U;
        for (uint32_t p = 0U; p < n_pow2; p += step) {
            for (uint32_t i = 0U; i < h; ++i) {
                float *a = buf + (size_t)(p + i) * stride;
                float *b = buf + (size_t)(p + i + h) * stride;
                for (uint32_t m = 0U; m < stride; ++m) {
                    float u = a[m];
                    float v = b[m];
                    a[m] = u + v;
                    b[m] = u - v;
                }
            }
        }
    }
    const float inv_sqrt = 1.0f / sqrtf((float)n_pow2);
    const size_t total = (size_t)n_pow2 * (size_t)stride;
    for (size_t i = 0U; i < total; ++i) {
        buf[i] *= inv_sqrt;
    }
}

static void dct_ii_apply_rows(float *yr, uint32_t p2, uint32_t q, bool inverse,
                              const float *dct_tbl) {
    const double pi_over_2q = 3.14159265358979323846 / (2.0 * (double)q);
    const float c0 = (float)sqrt(1.0 / (double)q);
    const float c1 = (float)sqrt(2.0 / (double)q);
    float tmp[VELRI_FWHT_MAX_ODD_Q];

    for (uint32_t p = 0U; p < p2; ++p) {
        float *seg = yr + (size_t)p * q;
        if (dct_tbl) {
            if (!inverse) {
                for (uint32_t m = 0U; m < q; ++m) {
                    const float *row = dct_tbl + (size_t)m * q;
                    float acc = 0.0f;
                    for (uint32_t n = 0U; n < q; ++n) {
                        acc += row[n] * seg[n];
                    }
                    tmp[m] = acc;
                }
            } else {
                for (uint32_t n = 0U; n < q; ++n) {
                    float acc = 0.0f;
                    for (uint32_t m = 0U; m < q; ++m) {
                        acc += dct_tbl[(size_t)m * q + n] * seg[m];
                    }
                    tmp[n] = acc;
                }
            }
        } else {
            if (!inverse) {
                for (uint32_t m = 0U; m < q; ++m) {
                    float scale = (m == 0U) ? c0 : c1;
                    float acc = 0.0f;
                    for (uint32_t n = 0U; n < q; ++n) {
                        float w = scale * (float)cos(pi_over_2q * (double)m * (double)(2U * n + 1U));
                        acc += w * seg[n];
                    }
                    tmp[m] = acc;
                }
            } else {
                for (uint32_t n = 0U; n < q; ++n) {
                    float acc = c0 * seg[0];
                    for (uint32_t m = 1U; m < q; ++m) {
                        float w = c1 * (float)cos(pi_over_2q * (double)m * (double)(2U * n + 1U));
                        acc += w * seg[m];
                    }
                    tmp[n] = acc;
                }
            }
        }
        memcpy(seg, tmp, (size_t)q * sizeof(float));
    }
}

static void build_dct_table(uint32_t q, float *dct_tbl_buf) {
    const double pi_over_2q = 3.14159265358979323846 / (2.0 * (double)q);
    const double c0 = sqrt(1.0 / (double)q);
    const double c1 = sqrt(2.0 / (double)q);
    for (uint32_t m = 0U; m < q; ++m) {
        double sc = (m == 0U) ? c0 : c1;
        for (uint32_t n = 0U; n < q; ++n) {
            dct_tbl_buf[(size_t)m * q + n] =
                (float)(sc * cos(pi_over_2q * (double)m * (double)(2U * n + 1U)));
        }
    }
}

void velri_cpu_ortho_fwht_f32(const float *x, uint32_t x_stride, uint32_t x_cols,
                              const uint8_t *suh, uint32_t suh_mode, float *y, uint32_t y_stride,
                              uint32_t y_cols, uint32_t r0, uint32_t r1, uint32_t block_size,
                              bool inverse) {
    if (r0 >= r1 || y_cols == 0U || (block_size != 1U && x_cols > y_cols)) {
        return;
    }

    uint32_t p2 = 0U;
    uint32_t q = 1U;
    if (block_size == 0U) {
        p2 = y_cols & (~y_cols + 1U);
        q = y_cols / p2;
    }
    const uint32_t copy_cols = (x_cols < y_cols) ? x_cols : y_cols;

    /* Hoist O(q^2) cos() table precomputation ONCE outside the r0..r1 row loop. */
    float dct_tbl_buf[CPU_DCT_TABLE_MAX_Q * CPU_DCT_TABLE_MAX_Q];
    const float *dct_tbl = nullptr;
    if (block_size == 0U && q > 1U && q <= CPU_DCT_TABLE_MAX_Q) {
        build_dct_table(q, dct_tbl_buf);
        dct_tbl = dct_tbl_buf;
    }

    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + (size_t)r * x_stride;
        float *yr = y + (size_t)r * y_stride;

        if (!inverse && suh_mode != VELRI_FWHT_SUH_NONE) {
            for (uint32_t c = 0U; c < copy_cols; ++c) {
                yr[c] = xr[c] * load_suh_elem(suh, suh_mode, c);
            }
        } else if (xr != yr) {
            memcpy(yr, xr, (size_t)copy_cols * sizeof(float));
        }
        if (y_cols > copy_cols) {
            memset(yr + copy_cols, 0, (size_t)(y_cols - copy_cols) * sizeof(float));
        }

        if (block_size == 0U) {
            if (q > 1U) {
                dct_ii_apply_rows(yr, p2, q, inverse, dct_tbl);
            }
            fwht_strided_inplace(yr, p2, q);
        } else if (block_size > 1U) {
            for (uint32_t off = 0U; off < y_cols; off += block_size) {
                fwht_strided_inplace(yr + off, block_size, 1U);
            }
        }

        if (inverse && suh_mode != VELRI_FWHT_SUH_NONE) {
            for (uint32_t c = 0U; c < y_cols; ++c) {
                yr[c] *= load_suh_elem(suh, suh_mode, c);
            }
        }
    }
}
