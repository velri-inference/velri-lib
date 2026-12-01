/* Six activation rows by 64 output channels, using unsigned weights and signed activations.
 * Supports arbitrary channels >= 1 and arbitrary depth >= 0 with zero OOB reads. */
#include <immintrin.h>

enum { MR = 6 };
static_assert(MR <= 8, "GCC unroll bound covers MR rows");
static_assert(NR == 64, "Each bit of the output mask selects one panel channel");
static_assert(KC % 64 == 0, "KC must be a multiple of 64 for 16-byte K-unrolled VNNI tiles");

static uint32_t row_correction(const int8_t *x, size_t depth) {
    const __m512i c128 = _mm512_set1_epi8((char)128);
    __m512i s0 = _mm512_setzero_si512();
    __m512i s1 = _mm512_setzero_si512();
    __m512i s2 = _mm512_setzero_si512();
    __m512i s3 = _mm512_setzero_si512();
    size_t k = 0;
    for (; k + 256 <= depth; k += 256) {
        s0 = _mm512_dpbusd_epi32(s0, c128, _mm512_loadu_si512(x + k + 0));
        s1 = _mm512_dpbusd_epi32(s1, c128, _mm512_loadu_si512(x + k + 64));
        s2 = _mm512_dpbusd_epi32(s2, c128, _mm512_loadu_si512(x + k + 128));
        s3 = _mm512_dpbusd_epi32(s3, c128, _mm512_loadu_si512(x + k + 192));
    }
    for (; k + 64 <= depth; k += 64) {
        s0 = _mm512_dpbusd_epi32(s0, c128, _mm512_loadu_si512(x + k));
    }
    s0 = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
    /* Reduce modulo 2^32 using vector adds to avoid signed-int overflow UB under UBSan. */
    __m256i sum256 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti32x8_epi32(s0, 1));
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum256), _mm256_extracti128_si256(sum256, 1));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4E));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0xB1));
    uint32_t total = (uint32_t)_mm_cvtsi128_si32(sum128);
    for (; k < depth; ++k) {
        total += (uint32_t)(128 * (int32_t)x[k]);
    }
    return total;
}

static inline void transpose16(__m512i rows[16], uint8_t *dst, size_t stride, __m512i flip) {
    __m512i a[16], b[16];
    for (int i = 0; i < 8; ++i) {
        a[2 * i] = _mm512_unpacklo_epi32(rows[2 * i], rows[2 * i + 1]);
        a[2 * i + 1] = _mm512_unpackhi_epi32(rows[2 * i], rows[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        b[4 * i] = _mm512_unpacklo_epi64(a[4 * i], a[4 * i + 2]);
        b[4 * i + 1] = _mm512_unpackhi_epi64(a[4 * i], a[4 * i + 2]);
        b[4 * i + 2] = _mm512_unpacklo_epi64(a[4 * i + 1], a[4 * i + 3]);
        b[4 * i + 3] = _mm512_unpackhi_epi64(a[4 * i + 1], a[4 * i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        __m512i lo = _mm512_shuffle_i32x4(b[i], b[4 + i], 0x44);
        __m512i hi = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0x44);
        _mm512_storeu_si512(dst + (i * stride),
                            _mm512_xor_si512(_mm512_shuffle_i32x4(lo, hi, 0x88), flip));
        _mm512_storeu_si512(dst + ((4 + i) * stride),
                            _mm512_xor_si512(_mm512_shuffle_i32x4(lo, hi, 0xdd), flip));
        lo = _mm512_shuffle_i32x4(b[i], b[4 + i], 0xee);
        hi = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0xee);
        _mm512_storeu_si512(dst + ((8 + i) * stride),
                            _mm512_xor_si512(_mm512_shuffle_i32x4(lo, hi, 0x88), flip));
        _mm512_storeu_si512(dst + ((12 + i) * stride),
                            _mm512_xor_si512(_mm512_shuffle_i32x4(lo, hi, 0xdd), flip));
    }
}

static void pack_panel(const int8_t *w, size_t ws, size_t valid_ch, uint8_t *dst, size_t n) {
    const size_t k_pad = (n + 3U) & ~(size_t)3U;
    size_t k_vec = 0U;
    if (valid_ch == NR && n >= 64U) {
        const __m512i flip = _mm512_set1_epi8((char)128);
        k_vec = n & ~(size_t)63U;
        for (size_t j = 0; j < NR; j += 16) {
            for (size_t q = 0; q < k_vec; q += 64) {
                __m512i v[16];
                for (size_t i = 0; i < 16; ++i)
                    v[i] = _mm512_loadu_si512(w + (j + i) * ws + q);
                transpose16(v, dst + q * NR + 4 * j, 4 * NR, flip);
            }
        }
    }
    for (size_t k = k_vec; k < k_pad; k += 4) {
        for (size_t j = 0; j < NR; ++j) {
            uint8_t *d4 = dst + k * NR + 4 * j;
            for (size_t u = 0; u < 4; ++u) {
                if (k + u < n) {
                    d4[u] = (j < valid_ch)
                                ? (uint8_t)((uint32_t)(uint8_t)w[j * ws + k + u] ^ 128U)
                                : 128U;
                } else {
                    d4[u] = 0U;
                }
            }
        }
    }
}

typedef struct {
    float *dst;
    size_t stride;
    const float *row_scale;
    const float *column_scale;
    const float *bias;
    const uint32_t *correction;
    uint64_t lanes;
} panel_output;

static inline void store_output_row(__m512i a0, __m512i a1, __m512i a2, __m512i a3,
                                    const panel_output *out, size_t row) {
    __m512i acc[4] = {a0, a1, a2, a3};
    __m512i correction = _mm512_set1_epi32((int)(int32_t)out->correction[row]);
    __m512 row_scale = _mm512_set1_ps(out->row_scale[row]);
    float *dst_row = out->dst + row * out->stride;
    const bool full = out->lanes == UINT64_MAX;
    for (size_t j = 0; j < 4; ++j) {
        const __mmask16 mask = (__mmask16)(out->lanes >> (j * 16));
        if (!full && !mask) continue;
        __m512 value = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[j], correction));
        __m512 cscale = full ? _mm512_loadu_ps(out->column_scale + j * 16)
                             : _mm512_maskz_loadu_ps(mask, out->column_scale + j * 16);
        value = _mm512_mul_ps(value, _mm512_mul_ps(cscale, row_scale));
        if (out->bias) {
            __m512 b = full ? _mm512_loadu_ps(out->bias + j * 16)
                            : _mm512_maskz_loadu_ps(mask, out->bias + j * 16);
            value = _mm512_add_ps(value, b);
        }
        if (full) {
            _mm512_storeu_ps(dst_row + j * 16, value);
        } else {
            _mm512_mask_storeu_ps(dst_row + j * 16, mask, value);
        }
    }
}

#if defined(__clang__)
#define VELRI_VNNI_UNROLL_FULL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define VELRI_VNNI_UNROLL_FULL _Pragma("GCC unroll 8")
#else
#define VELRI_VNNI_UNROLL_FULL
#endif

static inline int32_t load_x_tail4(const int8_t *xp, size_t rem) {
    int32_t word = 0;
    memcpy(&word, xp, rem);
    return word;
}

VELRI_W8A8_NOINLINE static void tile_6x64(const int8_t *x0, const int8_t *x1, const int8_t *x2,
                                        const int8_t *x3, const int8_t *x4, const int8_t *x5,
                                        const uint8_t *panel, size_t n, uint32_t *y, size_t ys,
                                        bool first, const panel_output *out, size_t row) {
    __m512i a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
    __m512i a30, a31, a32, a33, a40, a41, a42, a43, a50, a51, a52, a53;
    if (first) {
        a00 = a01 = a02 = a03 = _mm512_setzero_si512();
        a10 = a11 = a12 = a13 = _mm512_setzero_si512();
        a20 = a21 = a22 = a23 = _mm512_setzero_si512();
        a30 = a31 = a32 = a33 = _mm512_setzero_si512();
        a40 = a41 = a42 = a43 = _mm512_setzero_si512();
        a50 = a51 = a52 = a53 = _mm512_setzero_si512();
    } else {
#define VELRI_LOAD_ACC_ROW(R, q0, q1, q2, q3)         \
    do {                                              \
        (q0) = _mm512_loadu_si512(y + (R) * ys + 0);  \
        (q1) = _mm512_loadu_si512(y + (R) * ys + 16); \
        (q2) = _mm512_loadu_si512(y + (R) * ys + 32); \
        (q3) = _mm512_loadu_si512(y + (R) * ys + 48); \
    } while (0)
        VELRI_LOAD_ACC_ROW(0, a00, a01, a02, a03);
        VELRI_LOAD_ACC_ROW(1, a10, a11, a12, a13);
        VELRI_LOAD_ACC_ROW(2, a20, a21, a22, a23);
        VELRI_LOAD_ACC_ROW(3, a30, a31, a32, a33);
        VELRI_LOAD_ACC_ROW(4, a40, a41, a42, a43);
        VELRI_LOAD_ACC_ROW(5, a50, a51, a52, a53);
#undef VELRI_LOAD_ACC_ROW
    }
    const uint8_t *p = panel;
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        VELRI_VNNI_UNROLL_FULL
        for (size_t u = 0; u < 8; u += 4) {
            int32_t v0, v1, v2, v3, v4, v5;
            memcpy(&v0, x0 + u, 4);
            memcpy(&v1, x1 + u, 4);
            memcpy(&v2, x2 + u, 4);
            memcpy(&v3, x3 + u, 4);
            memcpy(&v4, x4 + u, 4);
            memcpy(&v5, x5 + u, 4);
            __m512i b0 = _mm512_set1_epi32(v0);
            __m512i b1 = _mm512_set1_epi32(v1);
            __m512i b2 = _mm512_set1_epi32(v2);
            __m512i b3 = _mm512_set1_epi32(v3);
            __m512i b4 = _mm512_set1_epi32(v4);
            __m512i b5 = _mm512_set1_epi32(v5);
            __m512i w0 = _mm512_loadu_si512(p + 0);
            __m512i w1 = _mm512_loadu_si512(p + 64);
            a00 = _mm512_dpbusd_epi32(a00, w0, b0);
            a10 = _mm512_dpbusd_epi32(a10, w0, b1);
            a20 = _mm512_dpbusd_epi32(a20, w0, b2);
            a30 = _mm512_dpbusd_epi32(a30, w0, b3);
            a40 = _mm512_dpbusd_epi32(a40, w0, b4);
            a50 = _mm512_dpbusd_epi32(a50, w0, b5);
            w0 = _mm512_loadu_si512(p + 128);
            a01 = _mm512_dpbusd_epi32(a01, w1, b0);
            a11 = _mm512_dpbusd_epi32(a11, w1, b1);
            a21 = _mm512_dpbusd_epi32(a21, w1, b2);
            a31 = _mm512_dpbusd_epi32(a31, w1, b3);
            a41 = _mm512_dpbusd_epi32(a41, w1, b4);
            a51 = _mm512_dpbusd_epi32(a51, w1, b5);
            w1 = _mm512_loadu_si512(p + 192);
            a02 = _mm512_dpbusd_epi32(a02, w0, b0);
            a12 = _mm512_dpbusd_epi32(a12, w0, b1);
            a22 = _mm512_dpbusd_epi32(a22, w0, b2);
            a32 = _mm512_dpbusd_epi32(a32, w0, b3);
            a42 = _mm512_dpbusd_epi32(a42, w0, b4);
            a52 = _mm512_dpbusd_epi32(a52, w0, b5);
            a03 = _mm512_dpbusd_epi32(a03, w1, b0);
            a13 = _mm512_dpbusd_epi32(a13, w1, b1);
            a23 = _mm512_dpbusd_epi32(a23, w1, b2);
            a33 = _mm512_dpbusd_epi32(a33, w1, b3);
            a43 = _mm512_dpbusd_epi32(a43, w1, b4);
            a53 = _mm512_dpbusd_epi32(a53, w1, b5);
            p += 4 * NR;
        }
        x0 += 8; x1 += 8; x2 += 8; x3 += 8; x4 += 8; x5 += 8;
    }
    for (; k < n;) {
        size_t rem = (n - k >= 4U) ? 4U : (n - k);
        __m512i b0 = _mm512_set1_epi32(load_x_tail4(x0, rem));
        __m512i b1 = _mm512_set1_epi32(load_x_tail4(x1, rem));
        __m512i b2 = _mm512_set1_epi32(load_x_tail4(x2, rem));
        __m512i b3 = _mm512_set1_epi32(load_x_tail4(x3, rem));
        __m512i b4 = _mm512_set1_epi32(load_x_tail4(x4, rem));
        __m512i b5 = _mm512_set1_epi32(load_x_tail4(x5, rem));
        __m512i w0 = _mm512_loadu_si512(p + 0);
        __m512i w1 = _mm512_loadu_si512(p + 64);
        a00 = _mm512_dpbusd_epi32(a00, w0, b0);
        a10 = _mm512_dpbusd_epi32(a10, w0, b1);
        a20 = _mm512_dpbusd_epi32(a20, w0, b2);
        a30 = _mm512_dpbusd_epi32(a30, w0, b3);
        a40 = _mm512_dpbusd_epi32(a40, w0, b4);
        a50 = _mm512_dpbusd_epi32(a50, w0, b5);
        w0 = _mm512_loadu_si512(p + 128);
        a01 = _mm512_dpbusd_epi32(a01, w1, b0);
        a11 = _mm512_dpbusd_epi32(a11, w1, b1);
        a21 = _mm512_dpbusd_epi32(a21, w1, b2);
        a31 = _mm512_dpbusd_epi32(a31, w1, b3);
        a41 = _mm512_dpbusd_epi32(a41, w1, b4);
        a51 = _mm512_dpbusd_epi32(a51, w1, b5);
        w1 = _mm512_loadu_si512(p + 192);
        a02 = _mm512_dpbusd_epi32(a02, w0, b0);
        a12 = _mm512_dpbusd_epi32(a12, w0, b1);
        a22 = _mm512_dpbusd_epi32(a22, w0, b2);
        a32 = _mm512_dpbusd_epi32(a32, w0, b3);
        a42 = _mm512_dpbusd_epi32(a42, w0, b4);
        a52 = _mm512_dpbusd_epi32(a52, w0, b5);
        a03 = _mm512_dpbusd_epi32(a03, w1, b0);
        a13 = _mm512_dpbusd_epi32(a13, w1, b1);
        a23 = _mm512_dpbusd_epi32(a23, w1, b2);
        a33 = _mm512_dpbusd_epi32(a33, w1, b3);
        a43 = _mm512_dpbusd_epi32(a43, w1, b4);
        a53 = _mm512_dpbusd_epi32(a53, w1, b5);
        p += 4 * NR;
        x0 += rem; x1 += rem; x2 += rem; x3 += rem; x4 += rem; x5 += rem;
        k += rem;
    }
    if (out) {
        if (out->lanes == UINT64_MAX) {
            __m512 c0 = _mm512_loadu_ps(out->column_scale + 0);
            __m512 c1 = _mm512_loadu_ps(out->column_scale + 16);
            __m512 c2 = _mm512_loadu_ps(out->column_scale + 32);
            __m512 c3 = _mm512_loadu_ps(out->column_scale + 48);
            float *dst = out->dst + row * out->stride;
            const size_t ds = out->stride;
#define VELRI_SCALE_VEC(q, cr, c, rs) \
    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32((q), (cr))), _mm512_mul_ps((c), (rs)))
#define VELRI_STORE_ROW(R, q0, q1, q2, q3, APPLY_BIAS)                                   \
    do {                                                                                 \
        __m512i cr = _mm512_set1_epi32((int)(int32_t)out->correction[row + (R)]);        \
        __m512 rs = _mm512_set1_ps(out->row_scale[row + (R)]);                           \
        float *dr = dst + (R) * ds;                                                      \
        _mm512_storeu_ps(dr + 0, APPLY_BIAS(VELRI_SCALE_VEC((q0), cr, c0, rs), bias0));  \
        _mm512_storeu_ps(dr + 16, APPLY_BIAS(VELRI_SCALE_VEC((q1), cr, c1, rs), bias1)); \
        _mm512_storeu_ps(dr + 32, APPLY_BIAS(VELRI_SCALE_VEC((q2), cr, c2, rs), bias2)); \
        _mm512_storeu_ps(dr + 48, APPLY_BIAS(VELRI_SCALE_VEC((q3), cr, c3, rs), bias3)); \
    } while (0)
#define VELRI_WITH_BIAS(v, b) _mm512_add_ps((v), (b))
#define VELRI_NO_BIAS(v, b) (v)
            if (out->bias) {
                __m512 bias0 = _mm512_loadu_ps(out->bias + 0);
                __m512 bias1 = _mm512_loadu_ps(out->bias + 16);
                __m512 bias2 = _mm512_loadu_ps(out->bias + 32);
                __m512 bias3 = _mm512_loadu_ps(out->bias + 48);
                VELRI_STORE_ROW(0, a00, a01, a02, a03, VELRI_WITH_BIAS);
                VELRI_STORE_ROW(1, a10, a11, a12, a13, VELRI_WITH_BIAS);
                VELRI_STORE_ROW(2, a20, a21, a22, a23, VELRI_WITH_BIAS);
                VELRI_STORE_ROW(3, a30, a31, a32, a33, VELRI_WITH_BIAS);
                VELRI_STORE_ROW(4, a40, a41, a42, a43, VELRI_WITH_BIAS);
                VELRI_STORE_ROW(5, a50, a51, a52, a53, VELRI_WITH_BIAS);
            } else {
                VELRI_STORE_ROW(0, a00, a01, a02, a03, VELRI_NO_BIAS);
                VELRI_STORE_ROW(1, a10, a11, a12, a13, VELRI_NO_BIAS);
                VELRI_STORE_ROW(2, a20, a21, a22, a23, VELRI_NO_BIAS);
                VELRI_STORE_ROW(3, a30, a31, a32, a33, VELRI_NO_BIAS);
                VELRI_STORE_ROW(4, a40, a41, a42, a43, VELRI_NO_BIAS);
                VELRI_STORE_ROW(5, a50, a51, a52, a53, VELRI_NO_BIAS);
            }
#undef VELRI_NO_BIAS
#undef VELRI_WITH_BIAS
#undef VELRI_STORE_ROW
#undef VELRI_SCALE_VEC
        } else {
            store_output_row(a00, a01, a02, a03, out, row + 0);
            store_output_row(a10, a11, a12, a13, out, row + 1);
            store_output_row(a20, a21, a22, a23, out, row + 2);
            store_output_row(a30, a31, a32, a33, out, row + 3);
            store_output_row(a40, a41, a42, a43, out, row + 4);
            store_output_row(a50, a51, a52, a53, out, row + 5);
        }
    } else {
#define VELRI_STORE_ACC_ROW(R, q0, q1, q2, q3)         \
    do {                                               \
        _mm512_storeu_si512(y + (R) * ys + 0, (q0));   \
        _mm512_storeu_si512(y + (R) * ys + 16, (q1));  \
        _mm512_storeu_si512(y + (R) * ys + 32, (q2));  \
        _mm512_storeu_si512(y + (R) * ys + 48, (q3));  \
    } while (0)
        VELRI_STORE_ACC_ROW(0, a00, a01, a02, a03);
        VELRI_STORE_ACC_ROW(1, a10, a11, a12, a13);
        VELRI_STORE_ACC_ROW(2, a20, a21, a22, a23);
        VELRI_STORE_ACC_ROW(3, a30, a31, a32, a33);
        VELRI_STORE_ACC_ROW(4, a40, a41, a42, a43);
        VELRI_STORE_ACC_ROW(5, a50, a51, a52, a53);
#undef VELRI_STORE_ACC_ROW
    }
}

#define DEFINE_VNNI_TILE(NAME, ROWS)                                                               \
    VELRI_W8A8_NOINLINE static void NAME(const int8_t *x, size_t xs, const uint8_t *panel, size_t n, \
                                       uint32_t *y, size_t ys, bool first,                         \
                                       const panel_output *out, size_t row) {                      \
        __m512i acc[ROWS][NR / 16];                                                                \
        if (first) {                                                                               \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r)                                                    \
                for (size_t j = 0; j < NR / 16; ++j) acc[r][j] = _mm512_setzero_si512();           \
        } else {                                                                                   \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r)                                                    \
                for (size_t j = 0; j < NR / 16; ++j)                                               \
                    acc[r][j] = _mm512_loadu_si512(y + r * ys + j * 16);                           \
        }                                                                                          \
        const int8_t *xp[ROWS];                                                                    \
        VELRI_VNNI_UNROLL_FULL                                                                     \
        for (size_t r = 0; r < (ROWS); ++r) xp[r] = x + r * xs;                                    \
        const uint8_t *p = panel;                                                                  \
        size_t k = 0;                                                                              \
        for (; k + 16 <= n; k += 16) {                                                             \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t u = 0; u < 16; u += 4) {                                                   \
                __m512i w0 = _mm512_loadu_si512(p + 0);                                            \
                __m512i w1 = _mm512_loadu_si512(p + 64);                                           \
                __m512i w2 = _mm512_loadu_si512(p + 128);                                          \
                __m512i w3 = _mm512_loadu_si512(p + 192);                                          \
                VELRI_VNNI_UNROLL_FULL                                                             \
                for (size_t r = 0; r < (ROWS); ++r) {                                              \
                    int32_t word;                                                                  \
                    memcpy(&word, xp[r] + u, 4);                                                   \
                    __m512i a = _mm512_set1_epi32(word);                                           \
                    acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], w0, a);                             \
                    acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], w1, a);                             \
                    acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], w2, a);                             \
                    acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], w3, a);                             \
                }                                                                                  \
                p += 4 * NR;                                                                       \
            }                                                                                      \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r) xp[r] += 16;                                       \
        }                                                                                          \
        for (; k < n;) {                                                                           \
            size_t rem = (n - k >= 4U) ? 4U : (n - k);                                             \
            __m512i w0 = _mm512_loadu_si512(p + 0);                                                \
            __m512i w1 = _mm512_loadu_si512(p + 64);                                               \
            __m512i w2 = _mm512_loadu_si512(p + 128);                                              \
            __m512i w3 = _mm512_loadu_si512(p + 192);                                              \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r) {                                                  \
                __m512i a = _mm512_set1_epi32(load_x_tail4(xp[r], rem));                           \
                acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], w0, a);                                 \
                acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], w1, a);                                 \
                acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], w2, a);                                 \
                acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], w3, a);                                 \
                xp[r] += rem;                                                                      \
            }                                                                                      \
            p += 4 * NR;                                                                           \
            k += rem;                                                                              \
        }                                                                                          \
        if (out) {                                                                                 \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r)                                                    \
                store_output_row(acc[r][0], acc[r][1], acc[r][2], acc[r][3], out, row + r);        \
        } else {                                                                                   \
            VELRI_VNNI_UNROLL_FULL                                                                 \
            for (size_t r = 0; r < (ROWS); ++r)                                                    \
                for (size_t j = 0; j < NR / 16; ++j)                                               \
                    _mm512_storeu_si512(y + r * ys + j * 16, acc[r][j]);                           \
        }                                                                                          \
    }

DEFINE_VNNI_TILE(tile_4x64, 4)
DEFINE_VNNI_TILE(tile_2x64, 2)
DEFINE_VNNI_TILE(tile_1x64, 1)

#undef DEFINE_VNNI_TILE
#undef VELRI_VNNI_UNROLL_FULL

static inline void multiply_panel(const int8_t *x, size_t xs, const uint8_t *panel, size_t depth,
                                  uint32_t *y, size_t ys, size_t rows, bool first,
                                  const panel_output *out) {
    const size_t rem = rows % MR;
    const size_t m6 = (rem == 2U && rows >= 8U) ? (rows - 8U) : (rows - rem);
    size_t r = 0;
    for (; r < m6; r += MR) {
        const int8_t *xr = x + r * xs;
        tile_6x64(xr, xr + xs, xr + 2 * xs, xr + 3 * xs, xr + 4 * xs, xr + 5 * xs, panel, depth,
                  y ? y + r * ys : nullptr, ys, first, out, r);
    }
    for (; rows - r >= 4U; r += 4U)
        tile_4x64(x + r * xs, xs, panel, depth, y ? y + r * ys : nullptr, ys, first, out, r);
    for (; rows - r >= 2U; r += 2U)
        tile_2x64(x + r * xs, xs, panel, depth, y ? y + r * ys : nullptr, ys, first, out, r);
    if (r < rows)
        tile_1x64(x + r * xs, xs, panel, depth, y ? y + r * ys : nullptr, ys, first, out, r);
}
