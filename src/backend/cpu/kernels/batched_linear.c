#include "common.h"

/*
 * Portable multi-ISA C23 Grouped Batched Linear & 3D Sequence Batched MatMul kernels
 * (`batched_linear_f32`, `bmm_seq_nt_{f32,f16kv}`, `bmm_seq_nn_{f32,f16kv}`).
 *
 * Strictly zero heap allocations and zero ISA intrinsic headers.
 */

static inline float velri_bmm_id_f32(float x) {
    return x;
}

void VELRI_CPU_FN(batched_linear_f32)(const float *x, uint32_t x_stride, const float *w,
                                      uint32_t w_stride, const float *bias, uint32_t has_bias,
                                      float *y, uint32_t y_stride, uint32_t w0, uint32_t w1,
                                      uint32_t n_heads, uint32_t n_groups, uint32_t in_dim,
                                      uint32_t out_dim, uint32_t weight_transposed, float scale) {
    if (n_heads == 0u || n_groups == 0u || n_groups > n_heads || in_dim == 0u || out_dim == 0u ||
        w0 >= w1) {
        return;
    }

    uint32_t heads_per_group = n_heads / n_groups;
    uint64_t xs64 = (uint64_t)x_stride;
    uint64_t ws64 = (uint64_t)w_stride;
    uint64_t ys64 = (uint64_t)y_stride;
    uint64_t k64 = (uint64_t)in_dim;
    uint64_t m64 = (uint64_t)out_dim;
    uint32_t out_dim4 = out_dim & ~3u;
    uint32_t in_dim4 = in_dim & ~3u;

    for (uint32_t work = w0; work < w1; ++work) {
        uint32_t t = work / n_heads;
        uint32_t h = work - t * n_heads;
        uint32_t g = h / heads_per_group;

        const float *x_ptr = x + (uint64_t)t * xs64 + (uint64_t)h * k64;
        float *y_ptr = y + (uint64_t)t * ys64 + (uint64_t)h * m64;
        const float *b_ptr = (has_bias != 0u) ? (bias + (uint64_t)g * m64) : nullptr;

        if (weight_transposed == 0u) {
            /* Y = scale * (X @ W^T) + bias, W is [G * out_dim, in_dim] */
            const float *w_grp = w + ((uint64_t)g * m64) * ws64;
            uint32_t m = 0u;
            for (; m < out_dim4; m += 4u) {
                const float *w0p = w_grp + (uint64_t)(m + 0u) * ws64;
                const float *w1p = w_grp + (uint64_t)(m + 1u) * ws64;
                const float *w2p = w_grp + (uint64_t)(m + 2u) * ws64;
                const float *w3p = w_grp + (uint64_t)(m + 3u) * ws64;
                vf32_t va0 = v_splat_f32(0.0f);
                vf32_t va1 = v_splat_f32(0.0f);
                vf32_t va2 = v_splat_f32(0.0f);
                vf32_t va3 = v_splat_f32(0.0f);
                uint32_t k = 0u;
                for (; k + VELRI_VEC_F32 <= in_dim; k += VELRI_VEC_F32) {
                    vf32_t vx = v_load_f32(x_ptr + k);
                    va0 = va0 + vx * v_load_f32(w0p + k);
                    va1 = va1 + vx * v_load_f32(w1p + k);
                    va2 = va2 + vx * v_load_f32(w2p + k);
                    va3 = va3 + vx * v_load_f32(w3p + k);
                }
                float a0 = hsum_f32(va0);
                float a1 = hsum_f32(va1);
                float a2 = hsum_f32(va2);
                float a3 = hsum_f32(va3);
                for (; k < in_dim; ++k) {
                    float xv = x_ptr[k];
                    a0 += xv * w0p[k];
                    a1 += xv * w1p[k];
                    a2 += xv * w2p[k];
                    a3 += xv * w3p[k];
                }
                a0 *= scale;
                a1 *= scale;
                a2 *= scale;
                a3 *= scale;
                if (has_bias != 0u) {
                    a0 += b_ptr[m + 0u];
                    a1 += b_ptr[m + 1u];
                    a2 += b_ptr[m + 2u];
                    a3 += b_ptr[m + 3u];
                }
                y_ptr[m + 0u] = a0;
                y_ptr[m + 1u] = a1;
                y_ptr[m + 2u] = a2;
                y_ptr[m + 3u] = a3;
            }
            for (; m < out_dim; ++m) {
                const float *wm = w_grp + (uint64_t)m * ws64;
                vf32_t va0 = v_splat_f32(0.0f);
                vf32_t va1 = v_splat_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 2u * VELRI_VEC_F32 <= in_dim; k += 2u * VELRI_VEC_F32) {
                    va0 = va0 + v_load_f32(x_ptr + k) * v_load_f32(wm + k);
                    va1 = va1 + v_load_f32(x_ptr + k + VELRI_VEC_F32) *
                                    v_load_f32(wm + k + VELRI_VEC_F32);
                }
                for (; k + VELRI_VEC_F32 <= in_dim; k += VELRI_VEC_F32) {
                    va0 = va0 + v_load_f32(x_ptr + k) * v_load_f32(wm + k);
                }
                float acc = hsum_f32(va0 + va1);
                for (; k < in_dim; ++k) {
                    acc += x_ptr[k] * wm[k];
                }
                acc *= scale;
                if (has_bias != 0u) {
                    acc += b_ptr[m];
                }
                y_ptr[m] = acc;
            }
        } else {
            /* Y = scale * (X @ W) + bias, W is [G * in_dim, out_dim] (unit-stride AXPY) */
            memset(y_ptr, 0, (size_t)out_dim * sizeof(float));
            const float *w_grp = w + ((uint64_t)g * k64) * ws64;
            uint32_t k = 0u;
            for (; k < in_dim4; k += 4u) {
                float x0 = x_ptr[k + 0u];
                float x1 = x_ptr[k + 1u];
                float x2 = x_ptr[k + 2u];
                float x3 = x_ptr[k + 3u];
                vf32_t vx0 = v_splat_f32(x0);
                vf32_t vx1 = v_splat_f32(x1);
                vf32_t vx2 = v_splat_f32(x2);
                vf32_t vx3 = v_splat_f32(x3);
                const float *wk0 = w_grp + (uint64_t)(k + 0u) * ws64;
                const float *wk1 = w_grp + (uint64_t)(k + 1u) * ws64;
                const float *wk2 = w_grp + (uint64_t)(k + 2u) * ws64;
                const float *wk3 = w_grp + (uint64_t)(k + 3u) * ws64;
                uint32_t m = 0u;
                for (; m + VELRI_VEC_F32 <= out_dim; m += VELRI_VEC_F32) {
                    vf32_t a = v_load_f32(y_ptr + m);
                    a = a + vx0 * v_load_f32(wk0 + m);
                    a = a + vx1 * v_load_f32(wk1 + m);
                    a = a + vx2 * v_load_f32(wk2 + m);
                    a = a + vx3 * v_load_f32(wk3 + m);
                    v_store_f32(y_ptr + m, a);
                }
                for (; m < out_dim; ++m) {
                    float a = y_ptr[m];
                    a += x0 * wk0[m];
                    a += x1 * wk1[m];
                    a += x2 * wk2[m];
                    a += x3 * wk3[m];
                    y_ptr[m] = a;
                }
            }
            for (; k < in_dim; ++k) {
                float xk = x_ptr[k];
                vf32_t vxk = v_splat_f32(xk);
                const float *wkp = w_grp + (uint64_t)k * ws64;
                uint32_t m = 0u;
                for (; m + VELRI_VEC_F32 <= out_dim; m += VELRI_VEC_F32) {
                    v_store_f32(y_ptr + m, v_load_f32(y_ptr + m) + vxk * v_load_f32(wkp + m));
                }
                for (; m < out_dim; ++m) {
                    y_ptr[m] += xk * wkp[m];
                }
            }
            if (has_bias != 0u) {
                vf32_t vsc = v_splat_f32(scale);
                uint32_t m = 0u;
                for (; m + VELRI_VEC_F32 <= out_dim; m += VELRI_VEC_F32) {
                    v_store_f32(y_ptr + m, v_load_f32(y_ptr + m) * vsc + v_load_f32(b_ptr + m));
                }
                for (; m < out_dim; ++m) {
                    y_ptr[m] = y_ptr[m] * scale + b_ptr[m];
                }
            } else if (scale != 1.0f) {
                vf32_t vsc = v_splat_f32(scale);
                uint32_t m = 0u;
                for (; m + VELRI_VEC_F32 <= out_dim; m += VELRI_VEC_F32) {
                    v_store_f32(y_ptr + m, v_load_f32(y_ptr + m) * vsc);
                }
                for (; m < out_dim; ++m) {
                    y_ptr[m] *= scale;
                }
            }
        }
    }
}

/* 3D Sequence NT Batched Matmul: S[t, h, j] = scale * dot(A[t, h, :], B[g, j, :]) */
#define VELRI_DEFINE_BMM_SEQ_NT(NAME, TB_T, VLOAD_B, SLOAD_B)                                      \
    void VELRI_CPU_FN(NAME)(const float *a, uint32_t a_stride, const TB_T *b,                      \
                            uint32_t b_head_stride, uint32_t b_row_stride, float *y,               \
                            uint32_t y_tok_stride, uint32_t y_head_stride, uint32_t w0,            \
                            uint32_t w1, uint32_t n_heads, uint32_t n_groups, uint32_t in_dim,     \
                            uint32_t active_cols, float scale) {                                   \
        if (n_heads == 0u || n_groups == 0u || n_groups > n_heads || w0 >= w1) {                   \
            return;                                                                                \
        }                                                                                          \
        uint32_t hpg = n_heads / n_groups;                                                         \
        uint64_t as64 = (uint64_t)a_stride;                                                        \
        uint64_t bhs64 = (uint64_t)b_head_stride;                                                  \
        uint64_t brs64 = (uint64_t)b_row_stride;                                                   \
        uint64_t yts64 = (uint64_t)y_tok_stride;                                                   \
        uint64_t yhs64 = (uint64_t)y_head_stride;                                                  \
        uint64_t k64 = (uint64_t)in_dim;                                                           \
        uint32_t cols4 = active_cols & ~3u;                                                        \
        for (uint32_t work = w0; work < w1; ++work) {                                              \
            uint32_t t = work / n_heads;                                                           \
            uint32_t h = work - t * n_heads;                                                       \
            uint32_t g = h / hpg;                                                                  \
            const float *ap = a + (uint64_t)t * as64 + (uint64_t)h * k64;                          \
            const TB_T *bg = b + (uint64_t)g * bhs64;                                              \
            float *yp = y + (uint64_t)t * yts64 + (uint64_t)h * yhs64;                             \
            uint32_t j = 0u;                                                                       \
            for (; j < cols4; j += 4u) {                                                           \
                const TB_T *b0 = bg + (uint64_t)(j + 0u) * brs64;                                  \
                const TB_T *b1 = bg + (uint64_t)(j + 1u) * brs64;                                  \
                const TB_T *b2 = bg + (uint64_t)(j + 2u) * brs64;                                  \
                const TB_T *b3 = bg + (uint64_t)(j + 3u) * brs64;                                  \
                vf32_t va0 = v_splat_f32(0.0f);                                                    \
                vf32_t va1 = v_splat_f32(0.0f);                                                    \
                vf32_t va2 = v_splat_f32(0.0f);                                                    \
                vf32_t va3 = v_splat_f32(0.0f);                                                    \
                uint32_t k = 0u;                                                                   \
                for (; k + VELRI_VEC_F32 <= in_dim; k += VELRI_VEC_F32) {                          \
                    vf32_t va = v_load_f32(ap + k);                                                \
                    va0 = va0 + va * VLOAD_B(b0 + k);                                              \
                    va1 = va1 + va * VLOAD_B(b1 + k);                                              \
                    va2 = va2 + va * VLOAD_B(b2 + k);                                              \
                    va3 = va3 + va * VLOAD_B(b3 + k);                                              \
                }                                                                                  \
                float s0 = hsum_f32(va0);                                                          \
                float s1 = hsum_f32(va1);                                                          \
                float s2 = hsum_f32(va2);                                                          \
                float s3 = hsum_f32(va3);                                                          \
                for (; k < in_dim; ++k) {                                                          \
                    float av = ap[k];                                                              \
                    s0 += av * SLOAD_B(b0[k]);                                                     \
                    s1 += av * SLOAD_B(b1[k]);                                                     \
                    s2 += av * SLOAD_B(b2[k]);                                                     \
                    s3 += av * SLOAD_B(b3[k]);                                                     \
                }                                                                                  \
                yp[j + 0u] = s0 * scale;                                                           \
                yp[j + 1u] = s1 * scale;                                                           \
                yp[j + 2u] = s2 * scale;                                                           \
                yp[j + 3u] = s3 * scale;                                                           \
            }                                                                                      \
            for (; j < active_cols; ++j) {                                                         \
                const TB_T *bp = bg + (uint64_t)j * brs64;                                         \
                vf32_t va0 = v_splat_f32(0.0f);                                                    \
                vf32_t va1 = v_splat_f32(0.0f);                                                    \
                uint32_t k = 0u;                                                                   \
                for (; k + 2u * VELRI_VEC_F32 <= in_dim; k += 2u * VELRI_VEC_F32) {                \
                    va0 = va0 + v_load_f32(ap + k) * VLOAD_B(bp + k);                              \
                    va1 = va1 + v_load_f32(ap + k + VELRI_VEC_F32) *                               \
                                    VLOAD_B(bp + k + VELRI_VEC_F32);                               \
                }                                                                                  \
                for (; k + VELRI_VEC_F32 <= in_dim; k += VELRI_VEC_F32) {                          \
                    va0 = va0 + v_load_f32(ap + k) * VLOAD_B(bp + k);                              \
                }                                                                                  \
                float acc = hsum_f32(va0 + va1);                                                   \
                for (; k < in_dim; ++k) {                                                          \
                    acc += ap[k] * SLOAD_B(bp[k]);                                                 \
                }                                                                                  \
                yp[j] = acc * scale;                                                               \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_BMM_SEQ_NT(bmm_seq_nt_f32, float, v_load_f32, velri_bmm_id_f32)
VELRI_DEFINE_BMM_SEQ_NT(bmm_seq_nt_f16kv, uint16_t, v_load_f16_f32, f16_to_f32)

#undef VELRI_DEFINE_BMM_SEQ_NT

/* 3D Sequence NN Batched Matmul: O[t, h, d] = scale * sum_j A[t, h, j] * B[g, j, d] */
#define VELRI_DEFINE_BMM_SEQ_NN(NAME, TB_T, VLOAD_B, SLOAD_B)                                      \
    void VELRI_CPU_FN(NAME)(const float *a, uint32_t a_tok_stride, uint32_t a_head_stride,         \
                            const TB_T *b, uint32_t b_head_stride, uint32_t b_row_stride,          \
                            float *y, uint32_t y_stride, uint32_t w0, uint32_t w1,                 \
                            uint32_t n_heads, uint32_t n_groups, uint32_t active_in,               \
                            uint32_t out_dim, float scale) {                                       \
        if (n_heads == 0u || n_groups == 0u || n_groups > n_heads || w0 >= w1) {                   \
            return;                                                                                \
        }                                                                                          \
        uint32_t hpg = n_heads / n_groups;                                                         \
        uint64_t ats64 = (uint64_t)a_tok_stride;                                                   \
        uint64_t ahs64 = (uint64_t)a_head_stride;                                                  \
        uint64_t bhs64 = (uint64_t)b_head_stride;                                                  \
        uint64_t brs64 = (uint64_t)b_row_stride;                                                   \
        uint64_t ys64 = (uint64_t)y_stride;                                                        \
        uint64_t m64 = (uint64_t)out_dim;                                                          \
        for (uint32_t work = w0; work < w1; ++work) {                                              \
            uint32_t t = work / n_heads;                                                           \
            uint32_t h = work - t * n_heads;                                                       \
            uint32_t g = h / hpg;                                                                  \
            const float *ap = a + (uint64_t)t * ats64 + (uint64_t)h * ahs64;                       \
            const TB_T *bg = b + (uint64_t)g * bhs64;                                              \
            float *yp = y + (uint64_t)t * ys64 + (uint64_t)h * m64;                                \
            if (out_dim > 0u) {                                                                    \
                memset(yp, 0, (size_t)out_dim * sizeof(float));                                    \
            }                                                                                      \
            float wv_buf[4];                                                                       \
            const TB_T *bp_buf[4];                                                                 \
            uint32_t nb = 0u;                                                                      \
            for (uint32_t j = 0u; j < active_in; ++j) {                                            \
                float wv = ap[j] * scale;                                                          \
                if (wv == 0.0f) continue;                                                          \
                wv_buf[nb] = wv;                                                                   \
                bp_buf[nb] = bg + (uint64_t)j * brs64;                                             \
                ++nb;                                                                              \
                if (nb == 4u) {                                                                    \
                    vf32_t vw0 = v_splat_f32(wv_buf[0]);                                           \
                    vf32_t vw1 = v_splat_f32(wv_buf[1]);                                           \
                    vf32_t vw2 = v_splat_f32(wv_buf[2]);                                           \
                    vf32_t vw3 = v_splat_f32(wv_buf[3]);                                           \
                    const TB_T *b0 = bp_buf[0];                                                    \
                    const TB_T *b1 = bp_buf[1];                                                    \
                    const TB_T *b2 = bp_buf[2];                                                    \
                    const TB_T *b3 = bp_buf[3];                                                    \
                    uint32_t d = 0u;                                                               \
                    for (; d + VELRI_VEC_F32 <= out_dim; d += VELRI_VEC_F32) {                     \
                        vf32_t acc = v_load_f32(yp + d);                                           \
                        acc = acc + vw0 * VLOAD_B(b0 + d);                                         \
                        acc = acc + vw1 * VLOAD_B(b1 + d);                                         \
                        acc = acc + vw2 * VLOAD_B(b2 + d);                                         \
                        acc = acc + vw3 * VLOAD_B(b3 + d);                                         \
                        v_store_f32(yp + d, acc);                                                  \
                    }                                                                              \
                    for (; d < out_dim; ++d) {                                                     \
                        float acc = yp[d];                                                         \
                        acc += wv_buf[0] * SLOAD_B(b0[d]);                                         \
                        acc += wv_buf[1] * SLOAD_B(b1[d]);                                         \
                        acc += wv_buf[2] * SLOAD_B(b2[d]);                                         \
                        acc += wv_buf[3] * SLOAD_B(b3[d]);                                         \
                        yp[d] = acc;                                                               \
                    }                                                                              \
                    nb = 0u;                                                                       \
                }                                                                                  \
            }                                                                                      \
            for (uint32_t bi = 0u; bi < nb; ++bi) {                                                \
                float wv = wv_buf[bi];                                                             \
                vf32_t vw = v_splat_f32(wv);                                                       \
                const TB_T *bp = bp_buf[bi];                                                       \
                uint32_t d = 0u;                                                                   \
                for (; d + VELRI_VEC_F32 <= out_dim; d += VELRI_VEC_F32) {                         \
                    v_store_f32(yp + d, v_load_f32(yp + d) + vw * VLOAD_B(bp + d));                \
                }                                                                                  \
                for (; d < out_dim; ++d) {                                                         \
                    yp[d] += wv * SLOAD_B(bp[d]);                                                  \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
    }

VELRI_DEFINE_BMM_SEQ_NN(bmm_seq_nn_f32, float, v_load_f32, velri_bmm_id_f32)
VELRI_DEFINE_BMM_SEQ_NN(bmm_seq_nn_f16kv, uint16_t, v_load_f16_f32, f16_to_f32)

#undef VELRI_DEFINE_BMM_SEQ_NN
