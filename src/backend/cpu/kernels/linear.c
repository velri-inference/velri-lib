#include "cpu_constants.h"

#if defined(VELRI_CPU_ONLY_BF16_DP) && defined(__AVX512BF16__)
#define VELRI_HAS_BF16_DP 1
#define VELRI_KC          256u /* 256 x 64 x 2B = 32 KiB packed B panel (L1d-resident) */
#else
#define VELRI_HAS_BF16_DP 0
#endif

#include "linear_shared.h"

#if VELRI_HAS_BF16_DP
#include <immintrin.h>
#endif

/*
 * Portable multi-ISA C23 dense Linear kernels (GEMV + L1-packed BLIS GEMM +
 * 5-loop L2-resident BLIS large-batch GEMM) for F32, F16, BF16, mixed F32x{F16,BF16}, and F64,
 * plus optional single-TU AVX-512 BF16 (`vdpbf16ps`) specialization when compiled with
 * `VELRI_CPU_ONLY_BF16_DP=1` and `-mavx512bf16`.
 *
 * Strictly zero heap allocations and zero large stack buffers; base/avx2/avx512 builds stay
 * 100% free of ISA intrinsic headers.
 */

#if !defined(VELRI_CPU_ONLY_BF16_DP)
void VELRI_CPU_FN(tile_geometry)(uint32_t *out_mr, uint32_t *out_nr_f32, uint32_t *out_nr_f64) {
    *out_mr = (uint32_t)VELRI_MR;
    *out_nr_f32 = (uint32_t)VELRI_NR_F32;
    *out_nr_f64 = (uint32_t)VELRI_NR_F64;
}
#endif

/* ============================================================================
 * 1. Vectorized Pack-A & Epilogue Helpers
 * ============================================================================ */

#if !defined(VELRI_CPU_ONLY_BF16_DP)
static inline void pack_a_rows_f16_f32(const uint16_t *src, uint32_t stride, uint32_t row0,
                                       uint32_t rows, uint32_t k0, uint32_t kc, float *dst,
                                       uint32_t ap_stride) {
    uint64_t s64 = (uint64_t)stride;
    uint64_t k64 = (uint64_t)k0;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t *sr = src + (uint64_t)(row0 + r) * s64 + k64;
        float *dr = dst + (size_t)r * (size_t)ap_stride;
        uint32_t p = 0u;
        for (; p + VELRI_VEC_F32 <= kc; p += VELRI_VEC_F32) {
            v_store_f32(dr + p, v_load_f16_f32(sr + p));
        }
        for (; p < kc; ++p) {
            dr[p] = f16_to_f32(sr[p]);
        }
    }
}
#endif

#if !VELRI_HAS_BF16_DP
static inline void pack_a_rows_bf16_f32(const uint16_t *src, uint32_t stride, uint32_t row0,
                                        uint32_t rows, uint32_t k0, uint32_t kc, float *dst,
                                        uint32_t ap_stride) {
    uint64_t s64 = (uint64_t)stride;
    uint64_t k64 = (uint64_t)k0;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t *sr = src + (uint64_t)(row0 + r) * s64 + k64;
        float *dr = dst + (size_t)r * (size_t)ap_stride;
        uint32_t p = 0u;
        for (; p + VELRI_VEC_F32 <= kc; p += VELRI_VEC_F32) {
            v_store_f32(dr + p, v_load_bf16_f32(sr + p));
        }
        for (; p < kc; ++p) {
            dr[p] = bf16_to_f32(sr[p]);
        }
    }
}
#endif

static inline void epilogue_store_f32(const float *c_tile, uint32_t nr_stride, float *y,
                                      uint32_t y_stride, uint32_t row0, uint32_t mr, uint32_t col0,
                                      uint32_t nr, const float *bias, bool has_bias) {
    uint64_t ys64 = (uint64_t)y_stride;
    const float *bc = has_bias ? (bias + col0) : nullptr;
    for (uint32_t r = 0u; r < mr; ++r) {
        const float *cr = c_tile + (size_t)r * (size_t)nr_stride;
        float *yr = y + (uint64_t)(row0 + r) * ys64 + (uint64_t)col0;
        uint32_t j = 0u;
        if (has_bias) {
            for (; j + VELRI_VEC_F32 <= nr; j += VELRI_VEC_F32) {
                v_store_f32(yr + j, v_load_f32(cr + j) + v_load_f32(bc + j));
            }
            for (; j < nr; ++j) {
                yr[j] = cr[j] + bc[j];
            }
        } else {
            for (; j + VELRI_VEC_F32 <= nr; j += VELRI_VEC_F32) {
                v_store_f32(yr + j, v_load_f32(cr + j));
            }
            for (; j < nr; ++j) {
                yr[j] = cr[j];
            }
        }
    }
}

#if !defined(VELRI_CPU_ONLY_BF16_DP)
static inline void epilogue_store_f64(const double *c_tile, uint32_t nr_stride, double *y,
                                      uint32_t y_stride, uint32_t row0, uint32_t mr, uint32_t col0,
                                      uint32_t nr, const double *bias, bool has_bias) {
    uint64_t ys64 = (uint64_t)y_stride;
    const double *bc = has_bias ? (bias + col0) : nullptr;
    for (uint32_t r = 0u; r < mr; ++r) {
        const double *cr = c_tile + (size_t)r * (size_t)nr_stride;
        double *yr = y + (uint64_t)(row0 + r) * ys64 + (uint64_t)col0;
        uint32_t j = 0u;
        if (has_bias) {
            for (; j + VELRI_VEC_F64 <= nr; j += VELRI_VEC_F64) {
                v_store_f64(yr + j, v_load_f64(cr + j) + v_load_f64(bc + j));
            }
            for (; j < nr; ++j) {
                yr[j] = cr[j] + bc[j];
            }
        } else {
            for (; j + VELRI_VEC_F64 <= nr; j += VELRI_VEC_F64) {
                v_store_f64(yr + j, v_load_f64(cr + j));
            }
            for (; j < nr; ++j) {
                yr[j] = cr[j];
            }
        }
    }
}
#endif

#if !VELRI_HAS_BF16_DP
static inline void epilogue_add_bias_inplace_f32(float *ytile, uint32_t y_stride, uint32_t mr,
                                                 const float *bc, uint32_t nr) {
    uint64_t ys64 = (uint64_t)y_stride;
    for (uint32_t r = 0u; r < mr; ++r) {
        float *yr = ytile + (uint64_t)r * ys64;
        uint32_t j = 0u;
        for (; j + VELRI_VEC_F32 <= nr; j += VELRI_VEC_F32) {
            v_store_f32(yr + j, v_load_f32(yr + j) + v_load_f32(bc + j));
        }
        for (; j < nr; ++j) {
            yr[j] += bc[j];
        }
    }
}
#endif

#if !defined(VELRI_CPU_ONLY_BF16_DP) && VELRI_MR == 6
static inline void epilogue_add_bias_inplace_f64(double *ytile, uint32_t y_stride, uint32_t mr,
                                                 const double *bc, uint32_t nr) {
    uint64_t ys64 = (uint64_t)y_stride;
    for (uint32_t r = 0u; r < mr; ++r) {
        double *yr = ytile + (uint64_t)r * ys64;
        uint32_t j = 0u;
        for (; j + VELRI_VEC_F64 <= nr; j += VELRI_VEC_F64) {
            v_store_f64(yr + j, v_load_f64(yr + j) + v_load_f64(bc + j));
        }
        for (; j < nr; ++j) {
            yr[j] += bc[j];
        }
    }
}
#endif

#if VELRI_HAS_BF16_DP
/* ============================================================================
 * 1b. AVX-512 BF16 (`vdpbf16ps`) K-Pair B Packer & Zero-Spill Microkernels
 * ============================================================================ */

static_assert(VELRI_MR == 6);
static_assert(VELRI_NR_F32 == 64u);

#if defined(_MSC_VER)
#define VELRI_BF16_NOINLINE __declspec(noinline)
#else
#define VELRI_BF16_NOINLINE __attribute__((noinline))
#endif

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
 * `dst[p * 128 + 2*j + 0..1] = {W[col0+j, k0+2p], W[col0+j, k0+2p+1]}` (zero-padded for odd K/tail). */
static void pack_b_bf16_pairs(const uint16_t *w, uint32_t w_stride, uint32_t col0, uint32_t nr,
                              uint32_t k0, uint32_t kc, uint16_t *dst, uint32_t nr_stride) {
    (void)nr_stride;
    const uint64_t ws64 = (uint64_t)w_stride;
    const uint64_t k64 = (uint64_t)k0;
    const uint32_t kc_pad = (kc + 1u) & ~1u;
    uint32_t k_vec = 0u;
    if (nr == (uint32_t)VELRI_NR_F32 && kc >= 32u) {
        k_vec = kc & ~31u;
        for (uint32_t j = 0u; j < (uint32_t)VELRI_NR_F32; j += 16u) {
            for (uint32_t q = 0u; q < k_vec; q += 32u) {
                __m512i v[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    v[i] = _mm512_loadu_si512(w + (uint64_t)(col0 + j + i) * ws64 + k64 + q);
                }
                bf16_transpose16_u32(v, dst + (size_t)(q >> 1u) * (2u * VELRI_NR_F32) + 2u * j,
                                     2u * VELRI_NR_F32);
            }
        }
    }
    for (uint32_t k = k_vec; k < kc_pad; k += 2u) {
        uint16_t *dp = dst + (size_t)(k >> 1u) * (2u * VELRI_NR_F32);
        for (uint32_t j = 0u; j < (uint32_t)VELRI_NR_F32; ++j) {
            if (j < nr) {
                const uint16_t *wj = w + (uint64_t)(col0 + j) * ws64 + k64;
                dp[2u * j + 0u] = wj[k];
                dp[2u * j + 1u] = (k + 1u < kc) ? wj[k + 1u] : 0u;
            } else {
                dp[2u * j + 0u] = 0u;
                dp[2u * j + 1u] = 0u;
            }
        }
    }
}

static inline int32_t load_bf16_pair_u32(const uint16_t *p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

#define VELRI_BF16_FOR_R1(M, ...) M(0, __VA_ARGS__)
#define VELRI_BF16_FOR_R2(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__)
#define VELRI_BF16_FOR_R3(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__)
#define VELRI_BF16_FOR_R4(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__)
#define VELRI_BF16_FOR_R6(M, ...)                                                                  \
    M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__) M(4, __VA_ARGS__)      \
    M(5, __VA_ARGS__)

#define VELRI_BF16_DECL_PTR(r, x, xs) const uint16_t *a##r = (x) + (size_t)(r) * (size_t)(xs);
#define VELRI_BF16_DECL_C4(r, unused) __m512 c##r##0, c##r##1, c##r##2, c##r##3;
#define VELRI_BF16_ZERO_C4(r, z)      c##r##0 = (z); c##r##1 = (z); c##r##2 = (z); c##r##3 = (z);
#define VELRI_BF16_LOAD_C4(r, cs, s)                                                               \
    do {                                                                                           \
        const float *cr_ = (cs) + (size_t)(r) * (size_t)(s);                                       \
        c##r##0 = _mm512_loadu_ps(cr_ + 0u);  c##r##1 = _mm512_loadu_ps(cr_ + 16u);                \
        c##r##2 = _mm512_loadu_ps(cr_ + 32u); c##r##3 = _mm512_loadu_ps(cr_ + 48u);                \
    } while (0);
#define VELRI_BF16_STORE_C4(r, cd, d)                                                              \
    do {                                                                                           \
        float *cr_ = (cd) + (size_t)(r) * (size_t)(d);                                             \
        _mm512_storeu_ps(cr_ + 0u, c##r##0);  _mm512_storeu_ps(cr_ + 16u, c##r##1);                \
        _mm512_storeu_ps(cr_ + 32u, c##r##2); _mm512_storeu_ps(cr_ + 48u, c##r##3);                \
    } while (0);
#define VELRI_BF16_STEP_PAIR(r, p_idx)                                                             \
    do {                                                                                           \
        __m512bh a_ = (__m512bh)_mm512_set1_epi32(load_bf16_pair_u32(a##r + (p_idx)));             \
        c##r##0 = _mm512_dpbf16_ps(c##r##0, a_, b0);                                               \
        c##r##1 = _mm512_dpbf16_ps(c##r##1, a_, b1);                                               \
        c##r##2 = _mm512_dpbf16_ps(c##r##2, a_, b2);                                               \
        c##r##3 = _mm512_dpbf16_ps(c##r##3, a_, b3);                                               \
    } while (0);
#define VELRI_BF16_STEP_ODD(r, p_idx)                                                              \
    do {                                                                                           \
        __m512bh a_ = (__m512bh)_mm512_set1_epi32((int32_t)(uint32_t)a##r[(p_idx)]);               \
        c##r##0 = _mm512_dpbf16_ps(c##r##0, a_, b0);                                               \
        c##r##1 = _mm512_dpbf16_ps(c##r##1, a_, b1);                                               \
        c##r##2 = _mm512_dpbf16_ps(c##r##2, a_, b2);                                               \
        c##r##3 = _mm512_dpbf16_ps(c##r##3, a_, b3);                                               \
    } while (0);

#define VELRI_DEFINE_BF16_DP_MK(M, FOR_R)                                                          \
    static VELRI_BF16_NOINLINE void bf16_dp_mk_m##M(const uint16_t *x, uint32_t ldx,               \
                                                    const uint16_t *bp, const float *c_src,        \
                                                    uint32_t lds, float *c_dst, uint32_t ldd,      \
                                                    uint32_t kc, bool zero_init) {                 \
        FOR_R(VELRI_BF16_DECL_C4, 0)                                                               \
        if (zero_init) {                                                                           \
            __m512 z_ = _mm512_setzero_ps();                                                       \
            FOR_R(VELRI_BF16_ZERO_C4, z_)                                                          \
        } else {                                                                                   \
            FOR_R(VELRI_BF16_LOAD_C4, c_src, lds)                                                  \
        }                                                                                          \
        FOR_R(VELRI_BF16_DECL_PTR, x, ldx)                                                         \
        const uint16_t *b = bp;                                                                    \
        uint32_t p = 0u;                                                                           \
        for (; p + 2u <= kc; p += 2u) {                                                            \
            __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0u);                                    \
            __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32u);                                   \
            __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64u);                                   \
            __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96u);                                   \
            FOR_R(VELRI_BF16_STEP_PAIR, p)                                                         \
            b += 128u;                                                                             \
        }                                                                                          \
        if (p < kc) {                                                                              \
            __m512bh b0 = (__m512bh)_mm512_loadu_si512(b + 0u);                                    \
            __m512bh b1 = (__m512bh)_mm512_loadu_si512(b + 32u);                                   \
            __m512bh b2 = (__m512bh)_mm512_loadu_si512(b + 64u);                                   \
            __m512bh b3 = (__m512bh)_mm512_loadu_si512(b + 96u);                                   \
            FOR_R(VELRI_BF16_STEP_ODD, p)                                                          \
        }                                                                                          \
        FOR_R(VELRI_BF16_STORE_C4, c_dst, ldd)                                                     \
    }

VELRI_DEFINE_BF16_DP_MK(6, VELRI_BF16_FOR_R6)
VELRI_DEFINE_BF16_DP_MK(4, VELRI_BF16_FOR_R4)
VELRI_DEFINE_BF16_DP_MK(3, VELRI_BF16_FOR_R3)
VELRI_DEFINE_BF16_DP_MK(2, VELRI_BF16_FOR_R2)
VELRI_DEFINE_BF16_DP_MK(1, VELRI_BF16_FOR_R1)

#undef VELRI_DEFINE_BF16_DP_MK
#undef VELRI_BF16_STEP_ODD
#undef VELRI_BF16_STEP_PAIR
#undef VELRI_BF16_STORE_C4
#undef VELRI_BF16_LOAD_C4
#undef VELRI_BF16_ZERO_C4
#undef VELRI_BF16_DECL_C4
#undef VELRI_BF16_DECL_PTR
#undef VELRI_BF16_FOR_R6
#undef VELRI_BF16_FOR_R4
#undef VELRI_BF16_FOR_R3
#undef VELRI_BF16_FOR_R2
#undef VELRI_BF16_FOR_R1
#undef VELRI_BF16_NOINLINE

static inline void bf16_dp_mk(uint32_t mr, const uint16_t *xp, uint32_t xs, const uint16_t *bp,
                              const float *c_src, uint32_t lds, float *c_dst, uint32_t ldd,
                              uint32_t kc, bool zero_init) {
    switch (mr) {
    case 6u: bf16_dp_mk_m6(xp, xs, bp, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 4u: bf16_dp_mk_m4(xp, xs, bp, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 3u: bf16_dp_mk_m3(xp, xs, bp, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 2u: bf16_dp_mk_m2(xp, xs, bp, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 1u: bf16_dp_mk_m1(xp, xs, bp, c_src, lds, c_dst, ldd, kc, zero_init); return;
    default: return;
    }
}
#endif /* VELRI_HAS_BF16_DP */

/* ============================================================================
 * 2. Unified F32-Accumulator Linear Family (5 Exported Variants)
 * ============================================================================ */

#if defined(__GNUC__) || defined(__clang__)
#define VELRI_LINEAR_PREFETCH_L2(ptr) __builtin_prefetch((ptr), 0, 2)
#else
#define VELRI_LINEAR_PREFETCH_L2(ptr) ((void)(ptr))
#endif

#if VELRI_HAS_BF16_DP
#define VELRI_BP_ELEM_T     uint16_t
#define VELRI_AP_BYTES_VAL  0u
#define VELRI_MC_STEP_CALL(TX_NATIVE, PACK_A_FN, x, x_stride, ap, bp, c_tile, c_dst, ldd, row0,    \
                           mr, k0, kc, first)                                                      \
    do {                                                                                           \
        (void)(ap);                                                                                \
        bf16_dp_mk((mr), (x) + (uint64_t)(row0) * (uint64_t)(x_stride) + (uint64_t)(k0),           \
                   (x_stride), (bp), (c_tile), VELRI_NR_F32, (c_dst), (ldd), (kc), (first));       \
    } while (0)
#define VELRI_DEFINE_BLIS_LARGE(NAME, TX_T, TW_T, TX_NATIVE, PACK_A_FN, PACK_B_FN)
#define VELRI_TRY_BLIS_LARGE(NAME, TX_NATIVE, nrows, x, x_stride, w, w_stride, y, y_stride, r0,    \
                             r1, c0, c1, k, bias, has_bias, scratch)                               \
    do {                                                                                           \
    } while (0)
#else
#define VELRI_BP_ELEM_T float
#define VELRI_AP_BYTES_VAL                                                                         \
    ((((uint32_t)VELRI_MR * VELRI_AP_STRIDE_F32 * (uint32_t)sizeof(float)) + 63u) & ~63u)
#define VELRI_MC_STEP_CALL(TX_NATIVE, PACK_A_FN, x, x_stride, ap, bp, c_tile, c_dst, ldd, row0,    \
                           mr, k0, kc, first)                                                      \
    do {                                                                                           \
        if (TX_NATIVE) {                                                                           \
            const float *xp = (const float *)(const void *)(x) +                                   \
                              (uint64_t)(row0) * (uint64_t)(x_stride) + (uint64_t)(k0);            \
            gemm_mk_f32_4v((mr), xp, (x_stride), (bp), VELRI_NR_F32, (c_tile), VELRI_NR_F32,       \
                           (c_dst), (ldd), (kc), (first));                                         \
        } else {                                                                                   \
            PACK_A_FN((x), (x_stride), (row0), (mr), (k0), (kc), (ap), VELRI_AP_STRIDE_F32);       \
            gemm_mk_f32_4v((mr), (ap), VELRI_AP_STRIDE_F32, (bp), VELRI_NR_F32, (c_tile),          \
                           VELRI_NR_F32, (c_dst), (ldd), (kc), (first));                           \
        }                                                                                          \
    } while (0)
#define VELRI_DEFINE_BLIS_LARGE(NAME, TX_T, TW_T, TX_NATIVE, PACK_A_FN, PACK_B_FN)                 \
    static inline void NAME##_blis_large(                                                          \
        const TX_T *x, uint32_t x_stride, const TW_T *w, uint32_t w_stride, float *y,              \
        uint32_t y_stride, uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, uint32_t k,         \
        const float *bias, bool has_bias, uint8_t *scratch) {                                      \
        (void)x; (void)x_stride; (void)w; (void)w_stride; (void)y; (void)y_stride;                 \
        (void)r0; (void)r1; (void)c0; (void)c1; (void)k; (void)bias; (void)has_bias;               \
        (void)scratch;                                                                             \
        /* 5-loop L2-resident BLIS active only for AVX-512 (MR == 6). */                           \
        if (VELRI_MR == 6) {                                                                       \
            enum {                                                                                 \
                kNcTiles = (TX_NATIVE) ? 1u : 2u,                                                  \
                kNC = kNcTiles * (uint32_t)VELRI_NR_F32,                                           \
                kMcBlis = 192u,                                                                    \
                kMbBlis = 1024u,                                                                   \
                kBpBytes = kNcTiles * VELRI_KC * (uint32_t)VELRI_NR_F32 * (uint32_t)sizeof(float), \
                kApBytes = (TX_NATIVE)                                                             \
                               ? 0u                                                                \
                               : (((kMcBlis * VELRI_AP_STRIDE_F32 * (uint32_t)sizeof(float)) +     \
                                   63u) &                                                          \
                                  ~63u),                                                           \
                kCTailBytes = 6u * (uint32_t)VELRI_NR_F32 * (uint32_t)sizeof(float)                \
            };                                                                                     \
            static_assert(kBpBytes + kApBytes + kCTailBytes <= VELRI_CPU_SCRATCH_BYTES);           \
            float *bp_base = (float *)(void *)scratch;                                             \
            float *ap_buf = (float *)(void *)(scratch + kBpBytes);                                 \
            float *c_tail = (float *)(void *)(scratch + kBpBytes + kApBytes);                      \
            uint64_t xs64 = (uint64_t)x_stride;                                                    \
            uint64_t ys64 = (uint64_t)y_stride;                                                    \
            for (uint32_t jc = c0; jc < c1;) {                                                     \
                uint32_t nc = ((c1 - jc) < kNC) ? (c1 - jc) : kNC;                                 \
                uint32_t n_tiles = (nc + (uint32_t)VELRI_NR_F32 - 1u) / (uint32_t)VELRI_NR_F32;    \
                for (uint32_t rb = r0; rb < r1;) {                                                 \
                    uint32_t mb = ((r1 - rb) < kMbBlis) ? (r1 - rb) : kMbBlis;                     \
                    for (uint32_t k0 = 0u; k0 < k;) {                                              \
                        uint32_t kc = ((k - k0) < VELRI_KC) ? (k - k0) : VELRI_KC;                 \
                        bool first = (k0 == 0u);                                                   \
                        bool last = (k0 + kc == k);                                                \
                        for (uint32_t t = 0u; t < n_tiles; ++t) {                                  \
                            uint32_t cb = jc + t * (uint32_t)VELRI_NR_F32;                         \
                            uint32_t nr = ((c1 - cb) < (uint32_t)VELRI_NR_F32)                     \
                                              ? (c1 - cb)                                          \
                                              : (uint32_t)VELRI_NR_F32;                            \
                            PACK_B_FN(w, w_stride, cb, nr, k0, kc,                                 \
                                      bp_base + (size_t)t * VELRI_KC * VELRI_NR_F32,               \
                                      VELRI_NR_F32);                                               \
                        }                                                                          \
                        for (uint32_t ic = 0u; ic < mb;) {                                         \
                            uint32_t mc = ((mb - ic) < kMcBlis) ? (mb - ic) : kMcBlis;             \
                            uint32_t row_base = rb + ic;                                           \
                            if (!(TX_NATIVE)) {                                                    \
                                PACK_A_FN(x, x_stride, row_base, mc, k0, kc, ap_buf,               \
                                          VELRI_AP_STRIDE_F32);                                    \
                            }                                                                      \
                            uint32_t m6 = velri_mc_split_m6(mc);                                   \
                            for (uint32_t t = 0u; t < n_tiles; ++t) {                              \
                                uint32_t cb = jc + t * (uint32_t)VELRI_NR_F32;                     \
                                uint32_t nr = ((c1 - cb) < (uint32_t)VELRI_NR_F32)                 \
                                                  ? (c1 - cb)                                      \
                                                  : (uint32_t)VELRI_NR_F32;                        \
                                const float *bp = bp_base + (size_t)t * VELRI_KC * VELRI_NR_F32;   \
                                uint32_t rm = 0u;                                                  \
                                if (nr == (uint32_t)VELRI_NR_F32) {                                \
                                    for (; rm < m6; rm += 6u) {                                    \
                                        uint32_t row0 = row_base + rm;                             \
                                        float *yt = y + (uint64_t)row0 * ys64 + (uint64_t)cb;      \
                                        const float *aptr =                                        \
                                            (TX_NATIVE)                                            \
                                                ? ((const float *)(const void *)x +                \
                                                   (uint64_t)row0 * xs64 + (uint64_t)k0)           \
                                                : (ap_buf + (size_t)rm * VELRI_AP_STRIDE_F32);     \
                                        uint32_t lda = (TX_NATIVE) ? x_stride : VELRI_AP_STRIDE_F32; \
                                        gemm_mk_f32_4v(6u, aptr, lda, bp, VELRI_NR_F32, yt,        \
                                                       y_stride, yt, y_stride, kc, first);         \
                                        if (last && has_bias) {                                    \
                                            epilogue_add_bias_inplace_f32(yt, y_stride, 6u,        \
                                                                          bias + cb, VELRI_NR_F32);\
                                        }                                                          \
                                    }                                                              \
                                    for (; rm < mc;) {                                             \
                                        uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;           \
                                        uint32_t row0 = row_base + rm;                             \
                                        float *yt = y + (uint64_t)row0 * ys64 + (uint64_t)cb;      \
                                        const float *aptr =                                        \
                                            (TX_NATIVE)                                            \
                                                ? ((const float *)(const void *)x +                \
                                                   (uint64_t)row0 * xs64 + (uint64_t)k0)           \
                                                : (ap_buf + (size_t)rm * VELRI_AP_STRIDE_F32);     \
                                        uint32_t lda = (TX_NATIVE) ? x_stride : VELRI_AP_STRIDE_F32; \
                                        gemm_mk_f32_4v(mr, aptr, lda, bp, VELRI_NR_F32, yt,        \
                                                       y_stride, yt, y_stride, kc, first);         \
                                        if (last && has_bias) {                                    \
                                            epilogue_add_bias_inplace_f32(yt, y_stride, mr,        \
                                                                          bias + cb, VELRI_NR_F32);\
                                        }                                                          \
                                        rm += mr;                                                  \
                                    }                                                              \
                                } else {                                                           \
                                    for (; rm < mc;) {                                             \
                                        uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;           \
                                        uint32_t row0 = row_base + rm;                             \
                                        if (!first) {                                              \
                                            size_t pad_b =                                         \
                                                (size_t)((uint32_t)VELRI_NR_F32 - nr) *            \
                                                sizeof(float);                                     \
                                            for (uint32_t r = 0u; r < mr; ++r) {                   \
                                                const float *yr =                                  \
                                                    y + (uint64_t)(row0 + r) * ys64 +              \
                                                    (uint64_t)cb;                                  \
                                                float *ct = c_tail + (size_t)r * VELRI_NR_F32;     \
                                                memcpy(ct, yr, (size_t)nr * sizeof(float));        \
                                                memset(ct + nr, 0, pad_b);                         \
                                            }                                                      \
                                        }                                                          \
                                        const float *aptr =                                        \
                                            (TX_NATIVE)                                            \
                                                ? ((const float *)(const void *)x +                \
                                                   (uint64_t)row0 * xs64 + (uint64_t)k0)           \
                                                : (ap_buf + (size_t)rm * VELRI_AP_STRIDE_F32);     \
                                        uint32_t lda = (TX_NATIVE) ? x_stride : VELRI_AP_STRIDE_F32; \
                                        gemm_mk_f32_4v(mr, aptr, lda, bp, VELRI_NR_F32, c_tail,    \
                                                       VELRI_NR_F32, c_tail, VELRI_NR_F32, kc,     \
                                                       first);                                     \
                                        epilogue_store_f32(c_tail, VELRI_NR_F32, y, y_stride,      \
                                                           row0, mr, cb, nr, bias,                 \
                                                           last && has_bias);                      \
                                        rm += mr;                                                  \
                                    }                                                              \
                                }                                                                  \
                            }                                                                      \
                            ic += mc;                                                              \
                        }                                                                          \
                        k0 += kc;                                                                  \
                    }                                                                              \
                    rb += mb;                                                                      \
                }                                                                                  \
                jc += nc;                                                                          \
            }                                                                                      \
        }                                                                                          \
    }
#define VELRI_TRY_BLIS_LARGE(NAME, TX_NATIVE, nrows, x, x_stride, w, w_stride, y, y_stride, r0,    \
                             r1, c0, c1, k, bias, has_bias, scratch)                               \
    do {                                                                                           \
        if (VELRI_MR == 6 && ((!(TX_NATIVE) && (nrows) > 264u) || ((TX_NATIVE) && (nrows) > 1024u))) { \
            NAME##_blis_large((x), (x_stride), (w), (w_stride), (y), (y_stride), (r0), (r1),       \
                              (c0), (c1), (k), (bias), (has_bias), (scratch));                     \
            return;                                                                                \
        }                                                                                          \
    } while (0)
#endif

#define VELRI_DEFINE_LINEAR_F32_FAMILY(NAME, TX_T, TW_T, TX_NATIVE, VLOAD_X, SLOAD_X, VLOAD_W,     \
                                       SLOAD_W, PACK_A_FN, PACK_B_FN)                              \
    static void NAME##_gemv_1row(const TX_T *xr, const TW_T *wc, float *yr, uint32_t col,          \
                                 uint32_t k, const float *bias, bool has_bias) {                   \
        vf32_t s0 = v_splat_f32(0.0f);                                                             \
        vf32_t s1 = v_splat_f32(0.0f);                                                             \
        vf32_t s2 = v_splat_f32(0.0f);                                                             \
        vf32_t s3 = v_splat_f32(0.0f);                                                             \
        uint32_t i = 0u;                                                                           \
        for (; i + 4u * VELRI_VEC_F32 <= k; i += 4u * VELRI_VEC_F32) {                             \
            s0 = s0 + VLOAD_X(xr + i + 0u * VELRI_VEC_F32) * VLOAD_W(wc + i + 0u * VELRI_VEC_F32); \
            s1 = s1 + VLOAD_X(xr + i + 1u * VELRI_VEC_F32) * VLOAD_W(wc + i + 1u * VELRI_VEC_F32); \
            s2 = s2 + VLOAD_X(xr + i + 2u * VELRI_VEC_F32) * VLOAD_W(wc + i + 2u * VELRI_VEC_F32); \
            s3 = s3 + VLOAD_X(xr + i + 3u * VELRI_VEC_F32) * VLOAD_W(wc + i + 3u * VELRI_VEC_F32); \
        }                                                                                          \
        for (; i + VELRI_VEC_F32 <= k; i += VELRI_VEC_F32) {                                       \
            s0 = s0 + VLOAD_X(xr + i) * VLOAD_W(wc + i);                                           \
        }                                                                                          \
        float sum = hsum_f32((s0 + s1) + (s2 + s3));                                               \
        for (; i < k; ++i) {                                                                       \
            sum += SLOAD_X(xr[i]) * SLOAD_W(wc[i]);                                                \
        }                                                                                          \
        if (has_bias) {                                                                            \
            sum += bias[col];                                                                      \
        }                                                                                          \
        yr[col] = sum;                                                                             \
    }                                                                                              \
                                                                                                   \
    static void NAME##_gemv_4rows(const TX_T *xr, const TW_T *w, uint32_t w_stride, float *yr,     \
                                  uint32_t col, uint32_t k, const float *bias, bool has_bias) {    \
        uint64_t ws = (uint64_t)w_stride;                                                          \
        const TW_T *w0 = w + (uint64_t)(col + 0u) * ws;                                            \
        const TW_T *w1 = w + (uint64_t)(col + 1u) * ws;                                            \
        const TW_T *w2 = w + (uint64_t)(col + 2u) * ws;                                            \
        const TW_T *w3 = w + (uint64_t)(col + 3u) * ws;                                            \
        vf32_t s0a = v_splat_f32(0.0f), s0b = v_splat_f32(0.0f);                                   \
        vf32_t s1a = v_splat_f32(0.0f), s1b = v_splat_f32(0.0f);                                   \
        vf32_t s2a = v_splat_f32(0.0f), s2b = v_splat_f32(0.0f);                                   \
        vf32_t s3a = v_splat_f32(0.0f), s3b = v_splat_f32(0.0f);                                   \
        uint32_t i = 0u;                                                                           \
        for (; i + 2u * VELRI_VEC_F32 <= k; i += 2u * VELRI_VEC_F32) {                             \
            vf32_t xa = VLOAD_X(xr + i);                                                           \
            vf32_t xb = VLOAD_X(xr + i + VELRI_VEC_F32);                                           \
            s0a = s0a + xa * VLOAD_W(w0 + i);                                                      \
            s0b = s0b + xb * VLOAD_W(w0 + i + VELRI_VEC_F32);                                      \
            s1a = s1a + xa * VLOAD_W(w1 + i);                                                      \
            s1b = s1b + xb * VLOAD_W(w1 + i + VELRI_VEC_F32);                                      \
            s2a = s2a + xa * VLOAD_W(w2 + i);                                                      \
            s2b = s2b + xb * VLOAD_W(w2 + i + VELRI_VEC_F32);                                      \
            s3a = s3a + xa * VLOAD_W(w3 + i);                                                      \
            s3b = s3b + xb * VLOAD_W(w3 + i + VELRI_VEC_F32);                                      \
        }                                                                                          \
        for (; i + VELRI_VEC_F32 <= k; i += VELRI_VEC_F32) {                                       \
            vf32_t xa = VLOAD_X(xr + i);                                                           \
            s0a = s0a + xa * VLOAD_W(w0 + i);                                                      \
            s1a = s1a + xa * VLOAD_W(w1 + i);                                                      \
            s2a = s2a + xa * VLOAD_W(w2 + i);                                                      \
            s3a = s3a + xa * VLOAD_W(w3 + i);                                                      \
        }                                                                                          \
        float r0 = hsum_f32(s0a + s0b);                                                            \
        float r1 = hsum_f32(s1a + s1b);                                                            \
        float r2 = hsum_f32(s2a + s2b);                                                            \
        float r3 = hsum_f32(s3a + s3b);                                                            \
        for (; i < k; ++i) {                                                                       \
            float xv = SLOAD_X(xr[i]);                                                             \
            r0 += xv * SLOAD_W(w0[i]);                                                             \
            r1 += xv * SLOAD_W(w1[i]);                                                             \
            r2 += xv * SLOAD_W(w2[i]);                                                             \
            r3 += xv * SLOAD_W(w3[i]);                                                             \
        }                                                                                          \
        if (has_bias) {                                                                            \
            r0 += bias[col + 0u];                                                                  \
            r1 += bias[col + 1u];                                                                  \
            r2 += bias[col + 2u];                                                                  \
            r3 += bias[col + 3u];                                                                  \
        }                                                                                          \
        yr[col + 0u] = r0;                                                                         \
        yr[col + 1u] = r1;                                                                         \
        yr[col + 2u] = r2;                                                                         \
        yr[col + 3u] = r3;                                                                         \
    }                                                                                              \
                                                                                                   \
    static inline void NAME##_mc_step(const TX_T *x, uint32_t x_stride, float *ap,                 \
                                      const VELRI_BP_ELEM_T *bp, float *c_tile, float *y,          \
                                      uint32_t y_stride, uint32_t row0, uint32_t mr,               \
                                      uint32_t col0, uint32_t nr, uint32_t k0, uint32_t kc,        \
                                      bool first, bool last, const float *bias, bool has_bias) {   \
        bool direct_y = last && !has_bias && (nr == (uint32_t)VELRI_NR_F32);                       \
        float *c_dst =                                                                             \
            direct_y ? (y + (uint64_t)row0 * (uint64_t)y_stride + (uint64_t)col0) : c_tile;        \
        uint32_t ldd = direct_y ? y_stride : (uint32_t)VELRI_NR_F32;                               \
        VELRI_MC_STEP_CALL(TX_NATIVE, PACK_A_FN, x, x_stride, ap, bp, c_tile, c_dst, ldd, row0,    \
                           mr, k0, kc, first);                                                     \
        if (last && !direct_y) {                                                                   \
            epilogue_store_f32(c_tile, VELRI_NR_F32, y, y_stride, row0, mr, col0, nr, bias,        \
                               has_bias);                                                          \
        }                                                                                          \
    }                                                                                              \
                                                                                                   \
    VELRI_DEFINE_BLIS_LARGE(NAME, TX_T, TW_T, TX_NATIVE, PACK_A_FN, PACK_B_FN)                     \
                                                                                                   \
    void VELRI_CPU_FN(NAME)(const TX_T *x, uint32_t x_stride, const TW_T *w, uint32_t w_stride,    \
                            const float *bias, uint32_t flags, float *y, uint32_t y_stride,        \
                            uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, uint32_t k,        \
                            uint8_t *scratch) {                                                    \
        if (r0 >= r1 || c0 >= c1) return;                                                          \
        bool has_bias = (flags & VELRI_MATH_EP_FLAG_BIAS) != 0u;                                   \
        bool direct_order = (flags & VELRI_CPU_LINEAR_FLAG_DIRECT_ORDER) != 0u;                    \
        bool stream_weights = (flags & VELRI_CPU_LINEAR_FLAG_STREAM_WEIGHTS) != 0u;                \
        uint32_t nrows = r1 - r0;                                                                  \
        if (nrows < VELRI_CPU_GEMV_ROW_THRESHOLD || k == 0u || direct_order || !scratch) {         \
            for (uint32_t r = r0; r < r1; ++r) {                                                   \
                const TX_T *xr = x + (uint64_t)r * (uint64_t)x_stride;                             \
                float *yr = y + (uint64_t)r * (uint64_t)y_stride;                                  \
                if (stream_weights) {                                                              \
                    for (uint32_t c = c0; c < c1; ++c) {                                           \
                        NAME##_gemv_1row(xr, w + (uint64_t)c * (uint64_t)w_stride, yr, c, k, bias, \
                                         has_bias);                                                \
                    }                                                                              \
                    continue;                                                                      \
                }                                                                                  \
                uint32_t c = c0;                                                                   \
                for (; c1 - c >= 4u; c += 4u) {                                                    \
                    NAME##_gemv_4rows(xr, w, w_stride, yr, c, k, bias, has_bias);                  \
                }                                                                                  \
                for (; c < c1; ++c) {                                                              \
                    NAME##_gemv_1row(xr, w + (uint64_t)c * (uint64_t)w_stride, yr, c, k, bias,     \
                                     has_bias);                                                    \
                }                                                                                  \
            }                                                                                      \
            return;                                                                                \
        }                                                                                          \
        VELRI_TRY_BLIS_LARGE(NAME, TX_NATIVE, nrows, x, x_stride, w, w_stride, y, y_stride, r0,    \
                             r1, c0, c1, k, bias, has_bias, scratch);                              \
        enum {                                                                                     \
            kBpBytes = VELRI_KC * (uint32_t)VELRI_NR_F32 * (uint32_t)sizeof(VELRI_BP_ELEM_T),      \
            kApBytes = VELRI_AP_BYTES_VAL,                                                         \
            kCbBytes = VELRI_MC_BUF_ROWS * (uint32_t)VELRI_NR_F32 * (uint32_t)sizeof(float)        \
        };                                                                                         \
        static_assert(kBpBytes + kApBytes + kCbBytes <= VELRI_CPU_SCRATCH_BYTES);                  \
        VELRI_BP_ELEM_T *bp = (VELRI_BP_ELEM_T *)(void *)scratch;                                  \
        float *ap = (float *)(void *)(scratch + kBpBytes);                                         \
        float *cb_ptr = (float *)(void *)(scratch + kBpBytes + kApBytes);                          \
        for (uint32_t cb = c0; cb < c1;) {                                                         \
            uint32_t nr = ((c1 - cb) < (uint32_t)VELRI_NR_F32) ? (c1 - cb)                         \
                                                               : (uint32_t)VELRI_NR_F32;           \
            for (uint32_t rb = r0; rb < r1;) {                                                     \
                uint32_t mc = ((r1 - rb) < VELRI_MC) ? (r1 - rb) : VELRI_MC;                       \
                for (uint32_t k0 = 0u; k0 < k;) {                                                  \
                    uint32_t kc = ((k - k0) < VELRI_KC) ? (k - k0) : VELRI_KC;                     \
                    PACK_B_FN(w, w_stride, cb, nr, k0, kc, bp, VELRI_NR_F32);                      \
                    bool first = (k0 == 0u);                                                       \
                    bool last = (k0 + kc == k);                                                    \
                    if (VELRI_MR == 6) {                                                           \
                        uint32_t m6 = velri_mc_split_m6(mc);                                       \
                        uint32_t n_steps = m6 / 6u;                                                \
                        uint32_t pf_per = (n_steps > 0u) ? ((nr + n_steps - 1u) / n_steps) : 0u;   \
                        uint32_t pf_k0 = last ? 0u : (k0 + kc);                                    \
                        uint32_t pf_cb = last ? (cb + nr) : cb;                                    \
                        bool do_pf = (!VELRI_HAS_BF16_DP) && (n_steps >= 4u) && (!last || pf_cb < c1); \
                        uint32_t pf_nr =                                                           \
                            (pf_cb < c1) ? (((c1 - pf_cb) < (uint32_t)VELRI_NR_F32)                \
                                                ? (c1 - pf_cb)                                     \
                                                : (uint32_t)VELRI_NR_F32)                          \
                                         : 0u;                                                     \
                        uint32_t pf_kc = ((k - pf_k0) < VELRI_KC) ? (k - pf_k0) : VELRI_KC;        \
                        uint32_t pf_stride = (uint32_t)(64u / sizeof(TW_T));                       \
                        uint32_t rm = 0u;                                                          \
                        uint32_t step = 0u;                                                        \
                        for (; rm < m6; rm += 6u, ++step) {                                        \
                            if (do_pf) {                                                           \
                                uint32_t j0 = step * pf_per;                                       \
                                uint32_t j1 = j0 + pf_per;                                         \
                                if (j1 > pf_nr) j1 = pf_nr;                                        \
                                for (uint32_t pj = j0; pj < j1; ++pj) {                            \
                                    const TW_T *wp =                                               \
                                        w + (uint64_t)(pf_cb + pj) * (uint64_t)w_stride +          \
                                        (uint64_t)pf_k0;                                           \
                                    for (uint32_t po = 0u; po < pf_kc; po += pf_stride) {          \
                                        VELRI_LINEAR_PREFETCH_L2(wp + po);                         \
                                    }                                                              \
                                }                                                                  \
                            }                                                                      \
                            NAME##_mc_step(x, x_stride, ap, bp,                                    \
                                           cb_ptr + (size_t)rm * VELRI_NR_F32, y, y_stride,        \
                                           rb + rm, 6u, cb, nr, k0, kc, first, last, bias,         \
                                           has_bias);                                              \
                        }                                                                          \
                        for (; rm < mc;) {                                                         \
                            uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;                       \
                            NAME##_mc_step(x, x_stride, ap, bp,                                    \
                                           cb_ptr + (size_t)rm * VELRI_NR_F32, y, y_stride,        \
                                           rb + rm, mr, cb, nr, k0, kc, first, last, bias,         \
                                           has_bias);                                              \
                            rm += mr;                                                              \
                        }                                                                          \
                    } else {                                                                       \
                        for (uint32_t rm = 0u; rm < mc;) {                                         \
                            uint32_t mr = ((mc - rm) < (uint32_t)VELRI_MR)                         \
                                              ? (mc - rm)                                          \
                                              : (uint32_t)VELRI_MR;                                \
                            NAME##_mc_step(x, x_stride, ap, bp,                                    \
                                           cb_ptr + (size_t)rm * VELRI_NR_F32, y, y_stride,        \
                                           rb + rm, mr, cb, nr, k0, kc, first, last, bias,         \
                                           has_bias);                                              \
                            rm += mr;                                                              \
                        }                                                                          \
                    }                                                                              \
                    k0 += kc;                                                                      \
                }                                                                                  \
                rb += mc;                                                                          \
            }                                                                                      \
            cb += nr;                                                                              \
        }                                                                                          \
    }

#if VELRI_HAS_BF16_DP
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_bf16_f32, uint16_t, uint16_t, 0, v_load_bf16_f32, bf16_to_f32,
                               v_load_bf16_f32, bf16_to_f32, 0, pack_b_bf16_pairs)
#elif defined(VELRI_CPU_ONLY_BF16_DP)
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_bf16_f32, uint16_t, uint16_t, 0, v_load_bf16_f32, bf16_to_f32,
                               v_load_bf16_f32, bf16_to_f32, pack_a_rows_bf16_f32, pack_b_bf16_f32)
#else
static inline void velri_pack_a_noop(const float *src, uint32_t stride, uint32_t row0,
                                     uint32_t rows, uint32_t k0, uint32_t kc, float *dst,
                                     uint32_t ap_stride) {
    (void)src; (void)stride; (void)row0; (void)rows; (void)k0; (void)kc; (void)dst; (void)ap_stride;
}

VELRI_DEFINE_LINEAR_F32_FAMILY(linear_f32, float, float, 1, v_load_f32, velri_id_f32, v_load_f32,
                               velri_id_f32, velri_pack_a_noop, pack_b_f32)
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_f16_f32, uint16_t, uint16_t, 0, v_load_f16_f32, f16_to_f32,
                               v_load_f16_f32, f16_to_f32, pack_a_rows_f16_f32, pack_b_f16_f32)
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_bf16_f32, uint16_t, uint16_t, 0, v_load_bf16_f32, bf16_to_f32,
                               v_load_bf16_f32, bf16_to_f32, pack_a_rows_bf16_f32, pack_b_bf16_f32)
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_f32x_f16w, float, uint16_t, 1, v_load_f32, velri_id_f32,
                               v_load_f16_f32, f16_to_f32, velri_pack_a_noop, pack_b_f16_f32)
VELRI_DEFINE_LINEAR_F32_FAMILY(linear_f32x_bf16w, float, uint16_t, 1, v_load_f32, velri_id_f32,
                               v_load_bf16_f32, bf16_to_f32, velri_pack_a_noop, pack_b_bf16_f32)
#endif

#undef VELRI_DEFINE_LINEAR_F32_FAMILY
#undef VELRI_TRY_BLIS_LARGE
#undef VELRI_DEFINE_BLIS_LARGE
#undef VELRI_MC_STEP_CALL
#undef VELRI_AP_BYTES_VAL
#undef VELRI_BP_ELEM_T

#if !defined(VELRI_CPU_ONLY_BF16_DP)
/* ============================================================================
 * 3. FP64 Linear (`linear_f64`)
 * ============================================================================ */

static void linear_f64_gemv_1row(const double *xr, const double *wc, double *yr, uint32_t col,
                                 uint32_t k, const double *bias, bool has_bias) {
    vf64_t s0 = v_splat_f64(0.0);
    vf64_t s1 = v_splat_f64(0.0);
    vf64_t s2 = v_splat_f64(0.0);
    vf64_t s3 = v_splat_f64(0.0);
    uint32_t i = 0u;
    for (; i + 4u * VELRI_VEC_F64 <= k; i += 4u * VELRI_VEC_F64) {
        s0 = s0 + v_load_f64(xr + i + 0u * VELRI_VEC_F64) * v_load_f64(wc + i + 0u * VELRI_VEC_F64);
        s1 = s1 + v_load_f64(xr + i + 1u * VELRI_VEC_F64) * v_load_f64(wc + i + 1u * VELRI_VEC_F64);
        s2 = s2 + v_load_f64(xr + i + 2u * VELRI_VEC_F64) * v_load_f64(wc + i + 2u * VELRI_VEC_F64);
        s3 = s3 + v_load_f64(xr + i + 3u * VELRI_VEC_F64) * v_load_f64(wc + i + 3u * VELRI_VEC_F64);
    }
    for (; i + VELRI_VEC_F64 <= k; i += VELRI_VEC_F64) {
        s0 = s0 + v_load_f64(xr + i) * v_load_f64(wc + i);
    }
    double sum = hsum_f64((s0 + s1) + (s2 + s3));
    for (; i < k; ++i) {
        sum += xr[i] * wc[i];
    }
    if (has_bias) {
        sum += bias[col];
    }
    yr[col] = sum;
}

static void linear_f64_gemv_4rows(const double *xr, const double *w, uint32_t w_stride, double *yr,
                                  uint32_t col, uint32_t k, const double *bias, bool has_bias) {
    uint64_t ws = (uint64_t)w_stride;
    const double *w0 = w + (uint64_t)(col + 0u) * ws;
    const double *w1 = w + (uint64_t)(col + 1u) * ws;
    const double *w2 = w + (uint64_t)(col + 2u) * ws;
    const double *w3 = w + (uint64_t)(col + 3u) * ws;
    vf64_t s0a = v_splat_f64(0.0), s0b = v_splat_f64(0.0);
    vf64_t s1a = v_splat_f64(0.0), s1b = v_splat_f64(0.0);
    vf64_t s2a = v_splat_f64(0.0), s2b = v_splat_f64(0.0);
    vf64_t s3a = v_splat_f64(0.0), s3b = v_splat_f64(0.0);
    uint32_t i = 0u;
    for (; i + 2u * VELRI_VEC_F64 <= k; i += 2u * VELRI_VEC_F64) {
        vf64_t xa = v_load_f64(xr + i);
        vf64_t xb = v_load_f64(xr + i + VELRI_VEC_F64);
        s0a = s0a + xa * v_load_f64(w0 + i);
        s0b = s0b + xb * v_load_f64(w0 + i + VELRI_VEC_F64);
        s1a = s1a + xa * v_load_f64(w1 + i);
        s1b = s1b + xb * v_load_f64(w1 + i + VELRI_VEC_F64);
        s2a = s2a + xa * v_load_f64(w2 + i);
        s2b = s2b + xb * v_load_f64(w2 + i + VELRI_VEC_F64);
        s3a = s3a + xa * v_load_f64(w3 + i);
        s3b = s3b + xb * v_load_f64(w3 + i + VELRI_VEC_F64);
    }
    for (; i + VELRI_VEC_F64 <= k; i += VELRI_VEC_F64) {
        vf64_t xa = v_load_f64(xr + i);
        s0a = s0a + xa * v_load_f64(w0 + i);
        s1a = s1a + xa * v_load_f64(w1 + i);
        s2a = s2a + xa * v_load_f64(w2 + i);
        s3a = s3a + xa * v_load_f64(w3 + i);
    }
    double r0 = hsum_f64(s0a + s0b);
    double r1 = hsum_f64(s1a + s1b);
    double r2 = hsum_f64(s2a + s2b);
    double r3 = hsum_f64(s3a + s3b);
    for (; i < k; ++i) {
        double xv = xr[i];
        r0 += xv * w0[i];
        r1 += xv * w1[i];
        r2 += xv * w2[i];
        r3 += xv * w3[i];
    }
    if (has_bias) {
        r0 += bias[col + 0u];
        r1 += bias[col + 1u];
        r2 += bias[col + 2u];
        r3 += bias[col + 3u];
    }
    yr[col + 0u] = r0;
    yr[col + 1u] = r1;
    yr[col + 2u] = r2;
    yr[col + 3u] = r3;
}

static inline void linear_f64_mc_step(const double *x, uint32_t x_stride, const double *bp,
                                      double *c_tile, double *y, uint32_t y_stride, uint32_t row0,
                                      uint32_t mr, uint32_t col0, uint32_t nr, uint32_t k0,
                                      uint32_t kc, bool first, bool last, const double *bias,
                                      bool has_bias) {
    bool direct_y = last && !has_bias && (nr == (uint32_t)VELRI_NR_F64);
    double *c_dst =
        direct_y ? (y + (uint64_t)row0 * (uint64_t)y_stride + (uint64_t)col0) : c_tile;
    uint32_t ldd = direct_y ? y_stride : (uint32_t)VELRI_NR_F64;
    const double *xp = x + (uint64_t)row0 * (uint64_t)x_stride + (uint64_t)k0;
    gemm_mk_f64_4v(mr, xp, x_stride, bp, VELRI_NR_F64, c_tile, VELRI_NR_F64, c_dst, ldd, kc, first);
    if (last && !direct_y) {
        epilogue_store_f64(c_tile, VELRI_NR_F64, y, y_stride, row0, mr, col0, nr, bias, has_bias);
    }
}

#if VELRI_MR == 6
static void linear_f64_blis_large(const double *x, uint32_t x_stride, const double *w,
                                  uint32_t w_stride, double *y, uint32_t y_stride, uint32_t r0,
                                  uint32_t r1, uint32_t c0, uint32_t c1, uint32_t k,
                                  const double *bias, bool has_bias, uint8_t *scratch) {
    enum {
        kNcTiles = 2u,
        kNC = kNcTiles * (uint32_t)VELRI_NR_F64,
        kMcBlis = 192u,
        kMbBlis = 1024u,
        kBpBytes = kNcTiles * VELRI_KC * (uint32_t)VELRI_NR_F64 * (uint32_t)sizeof(double),
        kCTailBytes = 6u * (uint32_t)VELRI_NR_F64 * (uint32_t)sizeof(double)
    };
    static_assert(kBpBytes + kCTailBytes <= VELRI_CPU_SCRATCH_BYTES);
    double *bp_base = (double *)(void *)scratch;
    double *c_tail = (double *)(void *)(scratch + kBpBytes);
    uint64_t xs64 = (uint64_t)x_stride;
    uint64_t ys64 = (uint64_t)y_stride;
    for (uint32_t jc = c0; jc < c1;) {
        uint32_t nc = ((c1 - jc) < kNC) ? (c1 - jc) : kNC;
        uint32_t n_tiles = (nc + (uint32_t)VELRI_NR_F64 - 1u) / (uint32_t)VELRI_NR_F64;
        for (uint32_t rb = r0; rb < r1;) {
            uint32_t mb = ((r1 - rb) < kMbBlis) ? (r1 - rb) : kMbBlis;
            for (uint32_t k0 = 0u; k0 < k;) {
                uint32_t kc = ((k - k0) < VELRI_KC) ? (k - k0) : VELRI_KC;
                bool first = (k0 == 0u);
                bool last = (k0 + kc == k);
                for (uint32_t t = 0u; t < n_tiles; ++t) {
                    uint32_t cb = jc + t * (uint32_t)VELRI_NR_F64;
                    uint32_t nr =
                        ((c1 - cb) < (uint32_t)VELRI_NR_F64) ? (c1 - cb) : (uint32_t)VELRI_NR_F64;
                    pack_b_f64(w, w_stride, cb, nr, k0, kc,
                               bp_base + (size_t)t * VELRI_KC * VELRI_NR_F64, VELRI_NR_F64);
                }
                for (uint32_t ic = 0u; ic < mb;) {
                    uint32_t mc = ((mb - ic) < kMcBlis) ? (mb - ic) : kMcBlis;
                    uint32_t row_base = rb + ic;
                    uint32_t m6 = velri_mc_split_m6(mc);
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        uint32_t cb = jc + t * (uint32_t)VELRI_NR_F64;
                        uint32_t nr = ((c1 - cb) < (uint32_t)VELRI_NR_F64) ? (c1 - cb)
                                                                           : (uint32_t)VELRI_NR_F64;
                        const double *bp = bp_base + (size_t)t * VELRI_KC * VELRI_NR_F64;
                        uint32_t rm = 0u;
                        if (nr == (uint32_t)VELRI_NR_F64) {
                            for (; rm < m6; rm += 6u) {
                                uint32_t row0 = row_base + rm;
                                double *yt = y + (uint64_t)row0 * ys64 + (uint64_t)cb;
                                const double *aptr = x + (uint64_t)row0 * xs64 + (uint64_t)k0;
                                gemm_mk_f64_4v(6u, aptr, x_stride, bp, VELRI_NR_F64, yt, y_stride,
                                               yt, y_stride, kc, first);
                                if (last && has_bias) {
                                    epilogue_add_bias_inplace_f64(yt, y_stride, 6u, bias + cb,
                                                                  VELRI_NR_F64);
                                }
                            }
                            for (; rm < mc;) {
                                uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;
                                uint32_t row0 = row_base + rm;
                                double *yt = y + (uint64_t)row0 * ys64 + (uint64_t)cb;
                                const double *aptr = x + (uint64_t)row0 * xs64 + (uint64_t)k0;
                                gemm_mk_f64_4v(mr, aptr, x_stride, bp, VELRI_NR_F64, yt, y_stride,
                                               yt, y_stride, kc, first);
                                if (last && has_bias) {
                                    epilogue_add_bias_inplace_f64(yt, y_stride, mr, bias + cb,
                                                                  VELRI_NR_F64);
                                }
                                rm += mr;
                            }
                        } else {
                            for (; rm < mc;) {
                                uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;
                                uint32_t row0 = row_base + rm;
                                if (!first) {
                                    size_t pad_b =
                                        (size_t)((uint32_t)VELRI_NR_F64 - nr) * sizeof(double);
                                    for (uint32_t r = 0u; r < mr; ++r) {
                                        const double *yr =
                                            y + (uint64_t)(row0 + r) * ys64 + (uint64_t)cb;
                                        double *ct = c_tail + (size_t)r * VELRI_NR_F64;
                                        memcpy(ct, yr, (size_t)nr * sizeof(double));
                                        memset(ct + nr, 0, pad_b);
                                    }
                                }
                                const double *aptr = x + (uint64_t)row0 * xs64 + (uint64_t)k0;
                                gemm_mk_f64_4v(mr, aptr, x_stride, bp, VELRI_NR_F64, c_tail,
                                               VELRI_NR_F64, c_tail, VELRI_NR_F64, kc, first);
                                epilogue_store_f64(c_tail, VELRI_NR_F64, y, y_stride, row0, mr, cb,
                                                   nr, bias, last && has_bias);
                                rm += mr;
                            }
                        }
                    }
                    ic += mc;
                }
                k0 += kc;
            }
            rb += mb;
        }
        jc += nc;
    }
}
#endif

void VELRI_CPU_FN(linear_f64)(const double *x, uint32_t x_stride, const double *w,
                              uint32_t w_stride, const double *bias, uint32_t flags, double *y,
                              uint32_t y_stride, uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1,
                              uint32_t k, uint8_t *scratch) {
    if (r0 >= r1 || c0 >= c1) return;
    bool has_bias = (flags & VELRI_MATH_EP_FLAG_BIAS) != 0u;
    bool direct_order = (flags & VELRI_CPU_LINEAR_FLAG_DIRECT_ORDER) != 0u;
    bool stream_weights = (flags & VELRI_CPU_LINEAR_FLAG_STREAM_WEIGHTS) != 0u;
    uint32_t nrows = r1 - r0;
    if (nrows < VELRI_CPU_GEMV_ROW_THRESHOLD || k == 0u || direct_order || !scratch) {
        for (uint32_t r = r0; r < r1; ++r) {
            const double *xr = x + (uint64_t)r * (uint64_t)x_stride;
            double *yr = y + (uint64_t)r * (uint64_t)y_stride;
            if (stream_weights) {
                for (uint32_t c = c0; c < c1; ++c) {
                    linear_f64_gemv_1row(xr, w + (uint64_t)c * (uint64_t)w_stride, yr, c, k, bias,
                                         has_bias);
                }
                continue;
            }
            uint32_t c = c0;
            for (; c1 - c >= 4u; c += 4u) {
                linear_f64_gemv_4rows(xr, w, w_stride, yr, c, k, bias, has_bias);
            }
            for (; c < c1; ++c) {
                linear_f64_gemv_1row(xr, w + (uint64_t)c * (uint64_t)w_stride, yr, c, k, bias,
                                     has_bias);
            }
        }
        return;
    }
#if VELRI_MR == 6
    if (nrows > VELRI_MC) {
        linear_f64_blis_large(x, x_stride, w, w_stride, y, y_stride, r0, r1, c0, c1, k, bias,
                              has_bias, scratch);
        return;
    }
#endif
    enum {
        kBpBytes = VELRI_KC * (uint32_t)VELRI_NR_F64 * (uint32_t)sizeof(double),
        kApBytes =
            ((((uint32_t)VELRI_MR * VELRI_AP_STRIDE_F64 * (uint32_t)sizeof(double)) + 63u) & ~63u),
        kCbBytes = VELRI_MC_BUF_ROWS * (uint32_t)VELRI_NR_F64 * (uint32_t)sizeof(double)
    };
    static_assert(kBpBytes + kApBytes + kCbBytes <= VELRI_CPU_SCRATCH_BYTES);
    double *bp = (double *)(void *)scratch;
    double *cb_ptr = (double *)(void *)(scratch + kBpBytes + kApBytes);
    for (uint32_t cb = c0; cb < c1;) {
        uint32_t nr = ((c1 - cb) < (uint32_t)VELRI_NR_F64) ? (c1 - cb) : (uint32_t)VELRI_NR_F64;
        for (uint32_t rb = r0; rb < r1;) {
            uint32_t mc = ((r1 - rb) < VELRI_MC) ? (r1 - rb) : VELRI_MC;
            for (uint32_t k0 = 0u; k0 < k;) {
                uint32_t kc = ((k - k0) < VELRI_KC) ? (k - k0) : VELRI_KC;
                pack_b_f64(w, w_stride, cb, nr, k0, kc, bp, VELRI_NR_F64);
                bool first = (k0 == 0u);
                bool last = (k0 + kc == k);
#if VELRI_MR == 6
                uint32_t m6 = velri_mc_split_m6(mc);
                uint32_t rm = 0u;
                for (; rm < m6; rm += 6u) {
                    linear_f64_mc_step(x, x_stride, bp, cb_ptr + (size_t)rm * VELRI_NR_F64, y,
                                       y_stride, rb + rm, 6u, cb, nr, k0, kc, first, last, bias,
                                       has_bias);
                }
                for (; rm < mc;) {
                    uint32_t mr = ((mc - rm) < 4u) ? (mc - rm) : 4u;
                    linear_f64_mc_step(x, x_stride, bp, cb_ptr + (size_t)rm * VELRI_NR_F64, y,
                                       y_stride, rb + rm, mr, cb, nr, k0, kc, first, last, bias,
                                       has_bias);
                    rm += mr;
                }
#else
                for (uint32_t rm = 0u; rm < mc;) {
                    uint32_t mr =
                        ((mc - rm) < (uint32_t)VELRI_MR) ? (mc - rm) : (uint32_t)VELRI_MR;
                    linear_f64_mc_step(x, x_stride, bp, cb_ptr + (size_t)rm * VELRI_NR_F64, y,
                                       y_stride, rb + rm, mr, cb, nr, k0, kc, first, last, bias,
                                       has_bias);
                    rm += mr;
                }
#endif
                k0 += kc;
            }
            rb += mc;
        }
        cb += nr;
    }
}
#endif /* !defined(VELRI_CPU_ONLY_BF16_DP) */
