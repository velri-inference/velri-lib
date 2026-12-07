/*
 * Runtime-dispatched AVX-512 BF16 (`vdpbf16ps`) GEMM kernel for `VELRI_LIN_BF16_F32`
 * (BF16 activations x BF16 weights -> F32 output, 2x FP32 FMA throughput on Zen 5 / Sapphire Rapids+).
 *
 * Compiled strictly inside the CPU backend brick when `VELRI_X86_VARIANTS=1` and dispatched
 * only when CPUID leaf 7 subleaf 1 EAX bit 5 (AVX512_BF16) + OS ZMM state are verified.
 * Zero heap allocations, zero OOB reads on odd K/M/rows/strides.
 */
#include "backend.h"
#include "cpu_constants.h"
#include "math_constants.h"

#include <immintrin.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define VELRI_BF16_NOINLINE __attribute__((noinline))
#else
#define VELRI_BF16_NOINLINE
#endif

enum {
    BF16_MR = 6U,
    BF16_NR = 64U,
    BF16_KC = 256U, /* 256 x 64 x 2B = 32 KiB packed B panel (100% L1d-resident on Zen 5) */
    BF16_MC = 516U, /* 516 x 64 x 4B = 132 KiB contiguous C accumulator in L2 */
    BF16_MC_BUF_ROWS = BF16_MC + 3U
};

static inline void bf16_transpose16_u32(__m512i rows[16], uint16_t *dst, size_t dst_u16_stride) {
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
        _mm512_storeu_si512(dst + (size_t)i * dst_u16_stride, _mm512_shuffle_i32x4(lo, hi, 0x88));
        _mm512_storeu_si512(dst + (size_t)(4 + i) * dst_u16_stride,
                            _mm512_shuffle_i32x4(lo, hi, 0xdd));
        lo = _mm512_shuffle_i32x4(b[i], b[4 + i], 0xee);
        hi = _mm512_shuffle_i32x4(b[8 + i], b[12 + i], 0xee);
        _mm512_storeu_si512(dst + (size_t)(8 + i) * dst_u16_stride,
                            _mm512_shuffle_i32x4(lo, hi, 0x88));
        _mm512_storeu_si512(dst + (size_t)(12 + i) * dst_u16_stride,
                            _mm512_shuffle_i32x4(lo, hi, 0xdd));
    }
}

/* Pack `nr <= 64` rows x `kc` BF16 weights into K-pair interleaved layout:
 * for each K-pair `p = 0 .. ceil(kc/2)-1`, `dst[p * 128 + 2*j + 0..1]` holds
 * `{W[col0+j, k0+2p], W[col0+j, k0+2p+1]}` (zero-padded for odd K and `j >= nr`). */
static void pack_b_bf16_pairs(const uint16_t *w, uint32_t w_stride, uint32_t col0, uint32_t nr,
                              uint32_t k0, uint32_t kc, uint16_t *dst) {
    const uint64_t ws64 = (uint64_t)w_stride;
    const uint64_t k64 = (uint64_t)k0;
    const uint32_t kc_pad = (kc + 1U) & ~1U;
    uint32_t k_vec = 0U;
    if (nr == BF16_NR && kc >= 32U) {
        k_vec = kc & ~31U;
        for (uint32_t j = 0U; j < BF16_NR; j += 16U) {
            for (uint32_t q = 0U; q < k_vec; q += 32U) {
                __m512i v[16];
                for (uint32_t i = 0U; i < 16U; ++i) {
                    v[i] = _mm512_loadu_si512(w + (uint64_t)(col0 + j + i) * ws64 + k64 + q);
                }
                bf16_transpose16_u32(v, dst + (size_t)(q >> 1U) * (2U * BF16_NR) + 2U * j,
                                     2U * BF16_NR);
            }
        }
    }
    for (uint32_t k = k_vec; k < kc_pad; k += 2U) {
        uint16_t *dp = dst + (size_t)(k >> 1U) * (2U * BF16_NR);
        for (uint32_t j = 0U; j < BF16_NR; ++j) {
            if (j < nr) {
                const uint16_t *wj = w + (uint64_t)(col0 + j) * ws64 + k64;
                dp[2U * j + 0U] = wj[k];
                dp[2U * j + 1U] = (k + 1U < kc) ? wj[k + 1U] : 0U;
            } else {
                dp[2U * j + 0U] = 0U;
                dp[2U * j + 1U] = 0U;
            }
        }
    }
}

static inline int32_t load_bf16_pair_u32(const uint16_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

#define VELRI_BF16_MK_STEP(R0, R1, R2, R3, A_EXPR)                                                 \
    do {                                                                                           \
        __m512bh a_ = (__m512bh)_mm512_set1_epi32((A_EXPR));                                       \
        (R0) = _mm512_dpbf16_ps((R0), a_, b0);                                                     \
        (R1) = _mm512_dpbf16_ps((R1), a_, b1);                                                     \
        (R2) = _mm512_dpbf16_ps((R2), a_, b2);                                                     \
        (R3) = _mm512_dpbf16_ps((R3), a_, b3);                                                     \
    } while (0)

static VELRI_BF16_NOINLINE void bf16_mk_6x64(const uint16_t *x, uint32_t ldx, const uint16_t *bp,
                                             const float *c_src, uint32_t lds, float *c_dst,
                                             uint32_t ldd, uint32_t kc, bool zero_init) {
    __m512 c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23;
    __m512 c30, c31, c32, c33, c40, c41, c42, c43, c50, c51, c52, c53;
    if (zero_init) {
        c00 = c01 = c02 = c03 = _mm512_setzero_ps();
        c10 = c11 = c12 = c13 = _mm512_setzero_ps();
        c20 = c21 = c22 = c23 = _mm512_setzero_ps();
        c30 = c31 = c32 = c33 = _mm512_setzero_ps();
        c40 = c41 = c42 = c43 = _mm512_setzero_ps();
        c50 = c51 = c52 = c53 = _mm512_setzero_ps();
    } else {
        const size_t s = (size_t)lds;
        c00 = _mm512_loadu_ps(c_src + 0U * s + 0U);  c01 = _mm512_loadu_ps(c_src + 0U * s + 16U);
        c02 = _mm512_loadu_ps(c_src + 0U * s + 32U); c03 = _mm512_loadu_ps(c_src + 0U * s + 48U);
        c10 = _mm512_loadu_ps(c_src + 1U * s + 0U);  c11 = _mm512_loadu_ps(c_src + 1U * s + 16U);
        c12 = _mm512_loadu_ps(c_src + 1U * s + 32U); c13 = _mm512_loadu_ps(c_src + 1U * s + 48U);
        c20 = _mm512_loadu_ps(c_src + 2U * s + 0U);  c21 = _mm512_loadu_ps(c_src + 2U * s + 16U);
        c22 = _mm512_loadu_ps(c_src + 2U * s + 32U); c23 = _mm512_loadu_ps(c_src + 2U * s + 48U);
        c30 = _mm512_loadu_ps(c_src + 3U * s + 0U);  c31 = _mm512_loadu_ps(c_src + 3U * s + 16U);
        c32 = _mm512_loadu_ps(c_src + 3U * s + 32U); c33 = _mm512_loadu_ps(c_src + 3U * s + 48U);
        c40 = _mm512_loadu_ps(c_src + 4U * s + 0U);  c41 = _mm512_loadu_ps(c_src + 4U * s + 16U);
        c42 = _mm512_loadu_ps(c_src + 4U * s + 32U); c43 = _mm512_loadu_ps(c_src + 4U * s + 48U);
        c50 = _mm512_loadu_ps(c_src + 5U * s + 0U);  c51 = _mm512_loadu_ps(c_src + 5U * s + 16U);
        c52 = _mm512_loadu_ps(c_src + 5U * s + 32U); c53 = _mm512_loadu_ps(c_src + 5U * s + 48U);
    }

    const size_t xs = (size_t)ldx;
    const uint16_t *a0 = x + 0U * xs;
    const uint16_t *a1 = x + 1U * xs;
    const uint16_t *a2 = x + 2U * xs;
    const uint16_t *a3 = x + 3U * xs;
    const uint16_t *a4 = x + 4U * xs;
    const uint16_t *a5 = x + 5U * xs;
    const uint16_t *b = bp;

    uint32_t p = 0U;
    for (; p + 2U <= kc; p += 2U) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0U);
        __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32U);
        __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64U);
        __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96U);
        VELRI_BF16_MK_STEP(c00, c01, c02, c03, load_bf16_pair_u32(a0 + p));
        VELRI_BF16_MK_STEP(c10, c11, c12, c13, load_bf16_pair_u32(a1 + p));
        VELRI_BF16_MK_STEP(c20, c21, c22, c23, load_bf16_pair_u32(a2 + p));
        VELRI_BF16_MK_STEP(c30, c31, c32, c33, load_bf16_pair_u32(a3 + p));
        VELRI_BF16_MK_STEP(c40, c41, c42, c43, load_bf16_pair_u32(a4 + p));
        VELRI_BF16_MK_STEP(c50, c51, c52, c53, load_bf16_pair_u32(a5 + p));
        b += 128U;
    }
    if (p < kc) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0U);
        __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32U);
        __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64U);
        __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96U);
        VELRI_BF16_MK_STEP(c00, c01, c02, c03, (int32_t)(uint32_t)a0[p]);
        VELRI_BF16_MK_STEP(c10, c11, c12, c13, (int32_t)(uint32_t)a1[p]);
        VELRI_BF16_MK_STEP(c20, c21, c22, c23, (int32_t)(uint32_t)a2[p]);
        VELRI_BF16_MK_STEP(c30, c31, c32, c33, (int32_t)(uint32_t)a3[p]);
        VELRI_BF16_MK_STEP(c40, c41, c42, c43, (int32_t)(uint32_t)a4[p]);
        VELRI_BF16_MK_STEP(c50, c51, c52, c53, (int32_t)(uint32_t)a5[p]);
    }

    const size_t d = (size_t)ldd;
    _mm512_storeu_ps(c_dst + 0U * d + 0U, c00);  _mm512_storeu_ps(c_dst + 0U * d + 16U, c01);
    _mm512_storeu_ps(c_dst + 0U * d + 32U, c02); _mm512_storeu_ps(c_dst + 0U * d + 48U, c03);
    _mm512_storeu_ps(c_dst + 1U * d + 0U, c10);  _mm512_storeu_ps(c_dst + 1U * d + 16U, c11);
    _mm512_storeu_ps(c_dst + 1U * d + 32U, c12); _mm512_storeu_ps(c_dst + 1U * d + 48U, c13);
    _mm512_storeu_ps(c_dst + 2U * d + 0U, c20);  _mm512_storeu_ps(c_dst + 2U * d + 16U, c21);
    _mm512_storeu_ps(c_dst + 2U * d + 32U, c22); _mm512_storeu_ps(c_dst + 2U * d + 48U, c23);
    _mm512_storeu_ps(c_dst + 3U * d + 0U, c30);  _mm512_storeu_ps(c_dst + 3U * d + 16U, c31);
    _mm512_storeu_ps(c_dst + 3U * d + 32U, c32); _mm512_storeu_ps(c_dst + 3U * d + 48U, c33);
    _mm512_storeu_ps(c_dst + 4U * d + 0U, c40);  _mm512_storeu_ps(c_dst + 4U * d + 16U, c41);
    _mm512_storeu_ps(c_dst + 4U * d + 32U, c42); _mm512_storeu_ps(c_dst + 4U * d + 48U, c43);
    _mm512_storeu_ps(c_dst + 5U * d + 0U, c50);  _mm512_storeu_ps(c_dst + 5U * d + 16U, c51);
    _mm512_storeu_ps(c_dst + 5U * d + 32U, c52); _mm512_storeu_ps(c_dst + 5U * d + 48U, c53);
}

#define DEFINE_BF16_MK_TAIL(NAME, ROWS)                                                            \
    static VELRI_BF16_NOINLINE void NAME(const uint16_t *x, uint32_t ldx, const uint16_t *bp,      \
                                         const float *c_src, uint32_t lds, float *c_dst,           \
                                         uint32_t ldd, uint32_t kc, bool zero_init) {              \
        __m512 c[ROWS][4];                                                                         \
        const size_t s = (size_t)lds;                                                              \
        for (uint32_t r = 0U; r < (ROWS); ++r) {                                                   \
            for (uint32_t j = 0U; j < 4U; ++j) {                                                   \
                c[r][j] = zero_init ? _mm512_setzero_ps()                                          \
                                    : _mm512_loadu_ps(c_src + (size_t)r * s + (size_t)j * 16U);    \
            }                                                                                      \
        }                                                                                          \
        const uint16_t *b = bp;                                                                    \
        uint32_t p = 0U;                                                                           \
        for (; p + 2U <= kc; p += 2U) {                                                            \
            __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0U);                                    \
            __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32U);                                   \
            __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64U);                                   \
            __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96U);                                   \
            for (uint32_t r = 0U; r < (ROWS); ++r) {                                               \
                VELRI_BF16_MK_STEP(c[r][0], c[r][1], c[r][2], c[r][3],                             \
                                   load_bf16_pair_u32(x + (size_t)r * (size_t)ldx + p));           \
            }                                                                                      \
            b += 128U;                                                                             \
        }                                                                                          \
        if (p < kc) {                                                                              \
            __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0U);                                    \
            __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32U);                                   \
            __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64U);                                   \
            __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96U);                                   \
            for (uint32_t r = 0U; r < (ROWS); ++r) {                                               \
                VELRI_BF16_MK_STEP(c[r][0], c[r][1], c[r][2], c[r][3],                             \
                                   (int32_t)(uint32_t)x[(size_t)r * (size_t)ldx + p]);             \
            }                                                                                      \
        }                                                                                          \
        const size_t d = (size_t)ldd;                                                              \
        for (uint32_t r = 0U; r < (ROWS); ++r) {                                                   \
            for (uint32_t j = 0U; j < 4U; ++j) {                                                   \
                _mm512_storeu_ps(c_dst + (size_t)r * d + (size_t)j * 16U, c[r][j]);                \
            }                                                                                      \
        }                                                                                          \
    }

DEFINE_BF16_MK_TAIL(bf16_mk_4x64, 4U)
DEFINE_BF16_MK_TAIL(bf16_mk_3x64, 3U)
DEFINE_BF16_MK_TAIL(bf16_mk_2x64, 2U)
DEFINE_BF16_MK_TAIL(bf16_mk_1x64, 1U)

#undef DEFINE_BF16_MK_TAIL
#undef VELRI_BF16_MK_STEP

static inline void bf16_epilogue_store(const float *c_tile, float *y, uint32_t y_stride,
                                       uint32_t row0, uint32_t mr, uint32_t col0, uint32_t nr,
                                       const float *bias, bool has_bias) {
    const uint64_t ys64 = (uint64_t)y_stride;
    const float *bc = has_bias ? (bias + col0) : nullptr;
    for (uint32_t r = 0U; r < mr; ++r) {
        const float *cr = c_tile + (size_t)r * BF16_NR;
        float *yr = y + (uint64_t)(row0 + r) * ys64 + (uint64_t)col0;
        uint32_t j = 0U;
        if (has_bias) {
            for (; j + 16U <= nr; j += 16U) {
                _mm512_storeu_ps(yr + j, _mm512_add_ps(_mm512_loadu_ps(cr + j),
                                                       _mm512_loadu_ps(bc + j)));
            }
            for (; j < nr; ++j) yr[j] = cr[j] + bc[j];
        } else {
            for (; j + 16U <= nr; j += 16U) {
                _mm512_storeu_ps(yr + j, _mm512_loadu_ps(cr + j));
            }
            for (; j < nr; ++j) yr[j] = cr[j];
        }
    }
}

static inline void bf16_run_mk(uint32_t mr, const uint16_t *xp, uint32_t xs, const uint16_t *bp,
                               float *c_tile, float *y, uint32_t y_stride, uint32_t row0,
                               uint32_t col0, uint32_t nr, uint32_t kc, bool first, bool last,
                               const float *bias, bool has_bias) {
    const bool direct_y = last && !has_bias && (nr == BF16_NR);
    float *c_dst =
        direct_y ? (y + (uint64_t)row0 * (uint64_t)y_stride + (uint64_t)col0) : c_tile;
    const uint32_t ldd = direct_y ? y_stride : BF16_NR;
    switch (mr) {
    case 6U: bf16_mk_6x64(xp, xs, bp, c_tile, BF16_NR, c_dst, ldd, kc, first); break;
    case 4U: bf16_mk_4x64(xp, xs, bp, c_tile, BF16_NR, c_dst, ldd, kc, first); break;
    case 3U: bf16_mk_3x64(xp, xs, bp, c_tile, BF16_NR, c_dst, ldd, kc, first); break;
    case 2U: bf16_mk_2x64(xp, xs, bp, c_tile, BF16_NR, c_dst, ldd, kc, first); break;
    case 1U: bf16_mk_1x64(xp, xs, bp, c_tile, BF16_NR, c_dst, ldd, kc, first); break;
    default: return;
    }
    if (last && !direct_y) {
        bf16_epilogue_store(c_tile, y, y_stride, row0, mr, col0, nr, bias, has_bias);
    }
}

void velri_cpu_avx512bf16_linear_bf16_f32(const uint16_t *x, uint32_t x_stride, const uint16_t *w,
                                          uint32_t w_stride, const float *bias, uint32_t flags,
                                          float *y, uint32_t y_stride, uint32_t r0, uint32_t r1,
                                          uint32_t c0, uint32_t c1, uint32_t k, uint8_t *scratch) {
    if (r0 >= r1 || c0 >= c1) return;
    const bool has_bias = (flags & VELRI_MATH_EP_FLAG_BIAS) != 0U;
    if (k == 0U) {
        for (uint32_t r = r0; r < r1; ++r) {
            float *yr = y + (uint64_t)r * (uint64_t)y_stride;
            for (uint32_t c = c0; c < c1; ++c) yr[c] = has_bias ? bias[c] : 0.0f;
        }
        return;
    }

    enum {
        kBpBytes = BF16_KC * BF16_NR * (uint32_t)sizeof(uint16_t),
        kCbBytes = BF16_MC_BUF_ROWS * BF16_NR * (uint32_t)sizeof(float)
    };
    static_assert(kBpBytes + kCbBytes <= VELRI_CPU_SCRATCH_BYTES);
    uint16_t *bp = (uint16_t *)(void *)scratch;
    float *cb_ptr = (float *)(void *)(scratch + kBpBytes);
    const uint64_t xs64 = (uint64_t)x_stride;

    for (uint32_t cb = c0; cb < c1;) {
        const uint32_t nr = ((c1 - cb) < BF16_NR) ? (c1 - cb) : BF16_NR;
        for (uint32_t rb = r0; rb < r1;) {
            const uint32_t mc = ((r1 - rb) < BF16_MC) ? (r1 - rb) : BF16_MC;
            const uint32_t rem = mc % BF16_MR;
            const uint32_t m6 = (rem == 2U && mc >= 8U) ? (mc - 8U) : (mc - rem);
            for (uint32_t k0 = 0U; k0 < k;) {
                const uint32_t kc = ((k - k0) < BF16_KC) ? (k - k0) : BF16_KC;
                pack_b_bf16_pairs(w, w_stride, cb, nr, k0, kc, bp);
                const bool first = (k0 == 0U);
                const bool last = (k0 + kc == k);
                uint32_t rm = 0U;
                for (; rm < m6; rm += 6U) {
                    const uint32_t row0 = rb + rm;
                    bf16_run_mk(6U, x + (uint64_t)row0 * xs64 + (uint64_t)k0, x_stride, bp,
                                cb_ptr + (size_t)rm * BF16_NR, y, y_stride, row0, cb, nr, kc,
                                first, last, bias, has_bias);
                }
                for (; rm < mc;) {
                    const uint32_t mr = ((mc - rm) < 4U) ? (mc - rm) : 4U;
                    const uint32_t row0 = rb + rm;
                    bf16_run_mk(mr, x + (uint64_t)row0 * xs64 + (uint64_t)k0, x_stride, bp,
                                cb_ptr + (size_t)rm * BF16_NR, y, y_stride, row0, cb, nr, kc,
                                first, last, bias, has_bias);
                    rm += mr;
                }
                k0 += kc;
            }
            rb += mc;
        }
        cb += nr;
    }
}
