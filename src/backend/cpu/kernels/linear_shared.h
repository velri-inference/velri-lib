#ifndef VELRI_CPU_KERNELS_LINEAR_SHARED_H
#define VELRI_CPU_KERNELS_LINEAR_SHARED_H

/*
 * Shared portable multi-ISA C23 BLIS packing and zero-spill outer-product microkernels
 * reused by both dense Linear (`linear.c`) and Flash SDPA (`flash_sdpa.c`).
 *
 * Register budget across all ISAs (zero spills in inner k loop):
 *   NV = 4 vector accumulators per row on every ISA:
 *     - base (SSE2 / NEON):  VELRI_VEC_F32=4,  VELRI_NR_F32=16 (MR=3 -> 12 XMM; AArch64 MR=4 -> 16 NEON)
 *                            VELRI_VEC_F64=2,  VELRI_NR_F64=8  (MR=3 -> 12 XMM; AArch64 MR=4 -> 16 NEON)
 *     - avx2 (16 YMM):       VELRI_VEC_F32=8,  VELRI_NR_F32=32 (MR=3 -> 12 YMM + 3 a + 1 b = 16 YMM)
 *                            VELRI_VEC_F64=4,  VELRI_NR_F64=16 (MR=3 -> 12 YMM + 3 a + 1 b = 16 YMM)
 *     - avx512 (32 ZMM):     VELRI_VEC_F32=16, VELRI_NR_F32=64 (MR=6 -> 24 ZMM + 4 b + 1 a = 29 ZMM)
 *                            VELRI_VEC_F64=8,  VELRI_NR_F64=32 (MR=6 -> 24 ZMM + 4 b + 1 a = 29 ZMM)
 *
 * Strictly zero ISA intrinsic headers (<immintrin.h> / <arm_neon.h>).
 */

#include "common.h"

#ifndef VELRI_KC
#define VELRI_KC 128u
#endif
#define VELRI_MC            516u
#define VELRI_MC_BUF_ROWS   (VELRI_MC + 3u)
#define VELRI_AP_PAD_F32    16u
#define VELRI_AP_PAD_F64    8u
#define VELRI_AP_STRIDE_F32 (VELRI_KC + VELRI_AP_PAD_F32)
#define VELRI_AP_STRIDE_F64 (VELRI_KC + VELRI_AP_PAD_F64)

static_assert(VELRI_NR_F32 == 4u * VELRI_VEC_F32);
static_assert(VELRI_NR_F64 == 4u * VELRI_VEC_F64);
static_assert((VELRI_MC % VELRI_MR) == 0u);

typedef double vf64_2 __attribute__((vector_size(16)));

static inline vf64_2 v_load2_f64(const double *p) {
    vf64_2 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store2_f64(double *p, vf64_2 v) {
    memcpy(p, &v, sizeof(v));
}

/* Split an MC panel for MR == 6 into 6-row tiles + 4-row tail tiles (rem==2 -> 4+4). */
static inline uint32_t velri_mc_split_m6(uint32_t mc) {
    uint32_t rem = mc % 6u;
    return (rem == 2u && mc >= 8u) ? (mc - 8u) : (mc - rem);
}

#if !(defined(VELRI_CPU_ONLY_BF16_DP) && defined(__AVX512BF16__))

/* ============================================================================
 * 1. Scatter-Free & Gather-Free Register-Blocked B Packers
 * ============================================================================ */

static inline void velri_transpose4x4_f32_store(vf32_4 r0, vf32_4 r1, vf32_4 r2, vf32_4 r3,
                                                float *dst, uint32_t nr_stride, uint32_t p,
                                                uint32_t j) {
    vf32_4 c0 = (vf32_4){r0[0], r1[0], r2[0], r3[0]};
    vf32_4 c1 = (vf32_4){r0[1], r1[1], r2[1], r3[1]};
    vf32_4 c2 = (vf32_4){r0[2], r1[2], r2[2], r3[2]};
    vf32_4 c3 = (vf32_4){r0[3], r1[3], r2[3], r3[3]};
    size_t ns = (size_t)nr_stride;
    v_store4_f32(dst + (size_t)(p + 0u) * ns + j, c0);
    v_store4_f32(dst + (size_t)(p + 1u) * ns + j, c1);
    v_store4_f32(dst + (size_t)(p + 2u) * ns + j, c2);
    v_store4_f32(dst + (size_t)(p + 3u) * ns + j, c3);
}

#if VELRI_VEC_F32 >= 8U
static inline void velri_transpose8x8_f32_store(vf32_8 r0, vf32_8 r1, vf32_8 r2, vf32_8 r3,
                                                vf32_8 r4, vf32_8 r5, vf32_8 r6, vf32_8 r7,
                                                float *dst, uint32_t nr_stride, uint32_t p,
                                                uint32_t j) {
    vf32_8 t0 = __builtin_shufflevector(r0, r1, 0, 8, 1, 9, 4, 12, 5, 13);
    vf32_8 t1 = __builtin_shufflevector(r0, r1, 2, 10, 3, 11, 6, 14, 7, 15);
    vf32_8 t2 = __builtin_shufflevector(r2, r3, 0, 8, 1, 9, 4, 12, 5, 13);
    vf32_8 t3 = __builtin_shufflevector(r2, r3, 2, 10, 3, 11, 6, 14, 7, 15);
    vf32_8 t4 = __builtin_shufflevector(r4, r5, 0, 8, 1, 9, 4, 12, 5, 13);
    vf32_8 t5 = __builtin_shufflevector(r4, r5, 2, 10, 3, 11, 6, 14, 7, 15);
    vf32_8 t6 = __builtin_shufflevector(r6, r7, 0, 8, 1, 9, 4, 12, 5, 13);
    vf32_8 t7 = __builtin_shufflevector(r6, r7, 2, 10, 3, 11, 6, 14, 7, 15);
    vf32_8 q0 = __builtin_shufflevector(t0, t2, 0, 1, 8, 9, 4, 5, 12, 13);
    vf32_8 q1 = __builtin_shufflevector(t0, t2, 2, 3, 10, 11, 6, 7, 14, 15);
    vf32_8 q2 = __builtin_shufflevector(t1, t3, 0, 1, 8, 9, 4, 5, 12, 13);
    vf32_8 q3 = __builtin_shufflevector(t1, t3, 2, 3, 10, 11, 6, 7, 14, 15);
    vf32_8 q4 = __builtin_shufflevector(t4, t6, 0, 1, 8, 9, 4, 5, 12, 13);
    vf32_8 q5 = __builtin_shufflevector(t4, t6, 2, 3, 10, 11, 6, 7, 14, 15);
    vf32_8 q6 = __builtin_shufflevector(t5, t7, 0, 1, 8, 9, 4, 5, 12, 13);
    vf32_8 q7 = __builtin_shufflevector(t5, t7, 2, 3, 10, 11, 6, 7, 14, 15);
    size_t ns = (size_t)nr_stride;
    v_store8_f32(dst + (size_t)(p + 0u) * ns + j,
                 __builtin_shufflevector(q0, q4, 0, 1, 2, 3, 8, 9, 10, 11));
    v_store8_f32(dst + (size_t)(p + 1u) * ns + j,
                 __builtin_shufflevector(q1, q5, 0, 1, 2, 3, 8, 9, 10, 11));
    v_store8_f32(dst + (size_t)(p + 2u) * ns + j,
                 __builtin_shufflevector(q2, q6, 0, 1, 2, 3, 8, 9, 10, 11));
    v_store8_f32(dst + (size_t)(p + 3u) * ns + j,
                 __builtin_shufflevector(q3, q7, 0, 1, 2, 3, 8, 9, 10, 11));
    v_store8_f32(dst + (size_t)(p + 4u) * ns + j,
                 __builtin_shufflevector(q0, q4, 4, 5, 6, 7, 12, 13, 14, 15));
    v_store8_f32(dst + (size_t)(p + 5u) * ns + j,
                 __builtin_shufflevector(q1, q5, 4, 5, 6, 7, 12, 13, 14, 15));
    v_store8_f32(dst + (size_t)(p + 6u) * ns + j,
                 __builtin_shufflevector(q2, q6, 4, 5, 6, 7, 12, 13, 14, 15));
    v_store8_f32(dst + (size_t)(p + 7u) * ns + j,
                 __builtin_shufflevector(q3, q7, 4, 5, 6, 7, 12, 13, 14, 15));
}
#endif

static inline void velri_transpose2x2_f64_store(vf64_2 r0, vf64_2 r1, double *dst,
                                                uint32_t nr_stride, uint32_t p, uint32_t j) {
    vf64_2 c0 = (vf64_2){r0[0], r1[0]};
    vf64_2 c1 = (vf64_2){r0[1], r1[1]};
    size_t ns = (size_t)nr_stride;
    v_store2_f64(dst + (size_t)(p + 0u) * ns + j, c0);
    v_store2_f64(dst + (size_t)(p + 1u) * ns + j, c1);
}

#if VELRI_VEC_F32 >= 8U
#define VELRI_PACK_B_8ROWS_BODY(LOAD8_FN, LOAD4_FN)                                                \
    uint32_t kc8 = kc & ~7u;                                                                       \
    for (; p < kc8; p += 8u) {                                                                     \
        velri_transpose8x8_f32_store(LOAD8_FN(s0 + p), LOAD8_FN(s1 + p), LOAD8_FN(s2 + p),         \
                                     LOAD8_FN(s3 + p), LOAD8_FN(s4 + p), LOAD8_FN(s5 + p),         \
                                     LOAD8_FN(s6 + p), LOAD8_FN(s7 + p), dst, nr_stride, p, j);    \
    }                                                                                              \
    for (; p < kc4; p += 4u) {                                                                     \
        velri_transpose4x4_f32_store(LOAD4_FN(s0 + p), LOAD4_FN(s1 + p), LOAD4_FN(s2 + p),         \
                                     LOAD4_FN(s3 + p), dst, nr_stride, p, j);                      \
        velri_transpose4x4_f32_store(LOAD4_FN(s4 + p), LOAD4_FN(s5 + p), LOAD4_FN(s6 + p),         \
                                     LOAD4_FN(s7 + p), dst, nr_stride, p, j + 4u);                 \
    }
#else
#define VELRI_PACK_B_8ROWS_BODY(LOAD8_FN, LOAD4_FN)                                                \
    for (; p < kc4; p += 4u) {                                                                     \
        velri_transpose4x4_f32_store(LOAD4_FN(s0 + p), LOAD4_FN(s1 + p), LOAD4_FN(s2 + p),         \
                                     LOAD4_FN(s3 + p), dst, nr_stride, p, j);                      \
        velri_transpose4x4_f32_store(LOAD4_FN(s4 + p), LOAD4_FN(s5 + p), LOAD4_FN(s6 + p),         \
                                     LOAD4_FN(s7 + p), dst, nr_stride, p, j + 4u);                 \
    }
#endif

#define VELRI_DEFINE_PACK_B_F32(FN_NAME, SRC_T, LOAD8_FN, LOAD4_FN, LOAD1_FN)                      \
    static inline void FN_NAME(const SRC_T *src, uint32_t stride, uint32_t col0, uint32_t nr,      \
                               uint32_t k0, uint32_t kc, float *dst, uint32_t nr_stride) {         \
        uint64_t s64 = (uint64_t)stride;                                                           \
        uint64_t k64 = (uint64_t)k0;                                                               \
        size_t ns = (size_t)nr_stride;                                                             \
        uint32_t kc4 = kc & ~3u;                                                                   \
        uint32_t j = 0u;                                                                           \
        for (; nr - j >= 8u; j += 8u) {                                                            \
            const SRC_T *s0 = src + (uint64_t)(col0 + j + 0u) * s64 + k64;                         \
            const SRC_T *s1 = src + (uint64_t)(col0 + j + 1u) * s64 + k64;                         \
            const SRC_T *s2 = src + (uint64_t)(col0 + j + 2u) * s64 + k64;                         \
            const SRC_T *s3 = src + (uint64_t)(col0 + j + 3u) * s64 + k64;                         \
            const SRC_T *s4 = src + (uint64_t)(col0 + j + 4u) * s64 + k64;                         \
            const SRC_T *s5 = src + (uint64_t)(col0 + j + 5u) * s64 + k64;                         \
            const SRC_T *s6 = src + (uint64_t)(col0 + j + 6u) * s64 + k64;                         \
            const SRC_T *s7 = src + (uint64_t)(col0 + j + 7u) * s64 + k64;                         \
            uint32_t p = 0u;                                                                       \
            VELRI_PACK_B_8ROWS_BODY(LOAD8_FN, LOAD4_FN)                                            \
            for (; p < kc; ++p) {                                                                  \
                vf32_4 v0 = (vf32_4){LOAD1_FN(s0[p]), LOAD1_FN(s1[p]), LOAD1_FN(s2[p]),            \
                                     LOAD1_FN(s3[p])};                                             \
                vf32_4 v1 = (vf32_4){LOAD1_FN(s4[p]), LOAD1_FN(s5[p]), LOAD1_FN(s6[p]),            \
                                     LOAD1_FN(s7[p])};                                             \
                v_store4_f32(dst + (size_t)p * ns + j, v0);                                        \
                v_store4_f32(dst + (size_t)p * ns + j + 4u, v1);                                   \
            }                                                                                      \
        }                                                                                          \
        for (; nr - j >= 4u; j += 4u) {                                                            \
            const SRC_T *s0 = src + (uint64_t)(col0 + j + 0u) * s64 + k64;                         \
            const SRC_T *s1 = src + (uint64_t)(col0 + j + 1u) * s64 + k64;                         \
            const SRC_T *s2 = src + (uint64_t)(col0 + j + 2u) * s64 + k64;                         \
            const SRC_T *s3 = src + (uint64_t)(col0 + j + 3u) * s64 + k64;                         \
            uint32_t p = 0u;                                                                       \
            for (; p < kc4; p += 4u) {                                                             \
                velri_transpose4x4_f32_store(LOAD4_FN(s0 + p), LOAD4_FN(s1 + p), LOAD4_FN(s2 + p), \
                                             LOAD4_FN(s3 + p), dst, nr_stride, p, j);              \
            }                                                                                      \
            for (; p < kc; ++p) {                                                                  \
                vf32_4 v0 = (vf32_4){LOAD1_FN(s0[p]), LOAD1_FN(s1[p]), LOAD1_FN(s2[p]),            \
                                     LOAD1_FN(s3[p])};                                             \
                v_store4_f32(dst + (size_t)p * ns + j, v0);                                        \
            }                                                                                      \
        }                                                                                          \
        for (; j < nr; ++j) {                                                                      \
            const SRC_T *sj = src + (uint64_t)(col0 + j) * s64 + k64;                              \
            for (uint32_t p = 0u; p < kc; ++p) {                                                   \
                dst[(size_t)p * ns + j] = LOAD1_FN(sj[p]);                                         \
            }                                                                                      \
        }                                                                                          \
        if (nr < nr_stride) {                                                                      \
            size_t pad_bytes = (size_t)(nr_stride - nr) * sizeof(float);                           \
            for (uint32_t p = 0u; p < kc; ++p) {                                                   \
                memset(dst + (size_t)p * ns + nr, 0, pad_bytes);                                   \
            }                                                                                      \
        }                                                                                          \
    }

static inline float velri_id_f32(float x) {
    return x;
}

VELRI_DEFINE_PACK_B_F32(pack_b_f32, float, v_load8_f32, v_load4_f32, velri_id_f32)
VELRI_DEFINE_PACK_B_F32(pack_b_f16_f32, uint16_t, v_load8_f16_f32, v_load4_f16_f32, f16_to_f32)
VELRI_DEFINE_PACK_B_F32(pack_b_bf16_f32, uint16_t, v_load8_bf16_f32, v_load4_bf16_f32, bf16_to_f32)

#undef VELRI_DEFINE_PACK_B_F32
#undef VELRI_PACK_B_8ROWS_BODY

static inline void pack_b_f64(const double *src, uint32_t stride, uint32_t col0, uint32_t nr,
                              uint32_t k0, uint32_t kc, double *dst, uint32_t nr_stride) {
    uint64_t s64 = (uint64_t)stride;
    uint64_t k64 = (uint64_t)k0;
    size_t ns = (size_t)nr_stride;
    uint32_t kc2 = kc & ~1u;
    uint32_t j = 0u;
    for (; nr - j >= 4u; j += 4u) {
        const double *s0 = src + (uint64_t)(col0 + j + 0u) * s64 + k64;
        const double *s1 = src + (uint64_t)(col0 + j + 1u) * s64 + k64;
        const double *s2 = src + (uint64_t)(col0 + j + 2u) * s64 + k64;
        const double *s3 = src + (uint64_t)(col0 + j + 3u) * s64 + k64;
        uint32_t p = 0u;
        for (; p < kc2; p += 2u) {
            velri_transpose2x2_f64_store(v_load2_f64(s0 + p), v_load2_f64(s1 + p), dst, nr_stride,
                                         p, j);
            velri_transpose2x2_f64_store(v_load2_f64(s2 + p), v_load2_f64(s3 + p), dst, nr_stride,
                                         p, j + 2u);
        }
        for (; p < kc; ++p) {
            v_store2_f64(dst + (size_t)p * ns + j, (vf64_2){s0[p], s1[p]});
            v_store2_f64(dst + (size_t)p * ns + j + 2u, (vf64_2){s2[p], s3[p]});
        }
    }
    for (; nr - j >= 2u; j += 2u) {
        const double *s0 = src + (uint64_t)(col0 + j + 0u) * s64 + k64;
        const double *s1 = src + (uint64_t)(col0 + j + 1u) * s64 + k64;
        uint32_t p = 0u;
        for (; p < kc2; p += 2u) {
            velri_transpose2x2_f64_store(v_load2_f64(s0 + p), v_load2_f64(s1 + p), dst, nr_stride,
                                         p, j);
        }
        for (; p < kc; ++p) {
            v_store2_f64(dst + (size_t)p * ns + j, (vf64_2){s0[p], s1[p]});
        }
    }
    for (; j < nr; ++j) {
        const double *sj = src + (uint64_t)(col0 + j) * s64 + k64;
        for (uint32_t p = 0u; p < kc; ++p) {
            dst[(size_t)p * ns + j] = sj[p];
        }
    }
    if (nr < nr_stride) {
        size_t pad_bytes = (size_t)(nr_stride - nr) * sizeof(double);
        for (uint32_t p = 0u; p < kc; ++p) {
            memset(dst + (size_t)p * ns + nr, 0, pad_bytes);
        }
    }
}

/* ============================================================================
 * 2. Zero-Spill Portable Vector Outer-Product Microkernels (F32 & F64)
 * ============================================================================ */

/* --- Row-count unroll helpers for 4-vector (NR = 4 * VEC) microkernels --- */

#define VELRI_FOR_R1(M, ...) M(0, __VA_ARGS__)
#define VELRI_FOR_R2(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__)
#define VELRI_FOR_R3(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__)
#define VELRI_FOR_R4(M, ...) M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__)
#define VELRI_FOR_R5(M, ...) \
    M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__) M(4, __VA_ARGS__)
#define VELRI_FOR_R6(M, ...) \
    M(0, __VA_ARGS__) M(1, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__) M(4, __VA_ARGS__) \
    M(5, __VA_ARGS__)

#define VELRI_MK_DECL_ROW_PTR(r, ap, lda) const float *ar##r = (ap) + (size_t)(r) * (size_t)(lda);
#define VELRI_MK_DECL_C4(r, unused)       vf32_t c##r##0, c##r##1, c##r##2, c##r##3;
#define VELRI_MK_ZERO_C4(r, z)            c##r##0 = (z); c##r##1 = (z); c##r##2 = (z); c##r##3 = (z);
#define VELRI_MK_LOAD_C4(r, cs, lds)                                                               \
    do {                                                                                           \
        const float *cr_ = (cs) + (size_t)(r) * (size_t)(lds);                                     \
        c##r##0 = v_load_f32(cr_ + 0u * VELRI_VEC_F32);                                            \
        c##r##1 = v_load_f32(cr_ + 1u * VELRI_VEC_F32);                                            \
        c##r##2 = v_load_f32(cr_ + 2u * VELRI_VEC_F32);                                            \
        c##r##3 = v_load_f32(cr_ + 3u * VELRI_VEC_F32);                                            \
    } while (0);
#define VELRI_MK_STORE_C4(r, cd, ldd)                                                              \
    do {                                                                                           \
        float *cr_ = (cd) + (size_t)(r) * (size_t)(ldd);                                           \
        v_store_f32(cr_ + 0u * VELRI_VEC_F32, c##r##0);                                            \
        v_store_f32(cr_ + 1u * VELRI_VEC_F32, c##r##1);                                            \
        v_store_f32(cr_ + 2u * VELRI_VEC_F32, c##r##2);                                            \
        v_store_f32(cr_ + 3u * VELRI_VEC_F32, c##r##3);                                            \
    } while (0);

/* Order A (AVX-512, 32 ZMMs): hold b0..b3 in 4 ZMMs, broadcast a_r per row (embedded {1to16}). */
#define VELRI_MK_F32_FMA_4V_ROW_A(r, p_idx)                                                        \
    do {                                                                                           \
        vf32_t a_ = v_splat_f32(ar##r[p_idx]);                                                     \
        c##r##0 = c##r##0 + a_ * b0_;                                                              \
        c##r##1 = c##r##1 + a_ * b1_;                                                              \
        c##r##2 = c##r##2 + a_ * b2_;                                                              \
        c##r##3 = c##r##3 + a_ * b3_;                                                              \
    } while (0);

/* Order B (AVX2 / AArch64): hold a[0..MR-1] in MR regs, stream b_j one vector at a time. */
#define VELRI_MK_F32_LOAD_A_B(r, p_idx) vf32_t a##r = v_splat_f32(ar##r[p_idx]);
#define VELRI_MK_F32_FMA_COL_B(r, j)    c##r##j = c##r##j + a##r * bj_;

/* Order C (SSE2 base, no FMA, 16 XMMs): stream b_j one vector at a time, splat a_r inline (<= 14 XMMs). */
#define VELRI_MK_F32_FMA_COL_C(r, j, p_idx) c##r##j = c##r##j + v_splat_f32(ar##r[p_idx]) * bj_;

#if VELRI_VEC_F32 >= 16U
#define VELRI_MK_F32_RANK1_4V(FOR_R, bp, ldb, p_idx)                                               \
    do {                                                                                           \
        const float *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                               \
        vf32_t b0_ = v_load_f32(brow_ + 0u * VELRI_VEC_F32);                                       \
        vf32_t b1_ = v_load_f32(brow_ + 1u * VELRI_VEC_F32);                                       \
        vf32_t b2_ = v_load_f32(brow_ + 2u * VELRI_VEC_F32);                                       \
        vf32_t b3_ = v_load_f32(brow_ + 3u * VELRI_VEC_F32);                                       \
        FOR_R(VELRI_MK_F32_FMA_4V_ROW_A, p_idx)                                                    \
    } while (0)
#elif VELRI_VEC_F32 >= 8U || defined(__aarch64__)
#define VELRI_MK_F32_RANK1_4V(FOR_R, bp, ldb, p_idx)                                               \
    do {                                                                                           \
        const float *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                               \
        FOR_R(VELRI_MK_F32_LOAD_A_B, p_idx)                                                        \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 0u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_B, 0)                                                       \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 1u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_B, 1)                                                       \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 2u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_B, 2)                                                       \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 3u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_B, 3)                                                       \
        }                                                                                          \
    } while (0)
#else
#define VELRI_MK_F32_RANK1_4V(FOR_R, bp, ldb, p_idx)                                               \
    do {                                                                                           \
        const float *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                               \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 0u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_C, 0, p_idx)                                                \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 1u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_C, 1, p_idx)                                                \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 2u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_C, 2, p_idx)                                                \
        }                                                                                          \
        {                                                                                          \
            vf32_t bj_ = v_load_f32(brow_ + 3u * VELRI_VEC_F32);                                   \
            FOR_R(VELRI_MK_F32_FMA_COL_C, 3, p_idx)                                                \
        }                                                                                          \
    } while (0)
#endif

#if defined(_MSC_VER)
#define VELRI_MK_HOT_NOINLINE __declspec(noinline)
#else
#define VELRI_MK_HOT_NOINLINE __attribute__((noinline))
#endif

#define VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(M, FOR_R, ATTR)                                           \
    static ATTR void gemm_mk_f32_4v_m##M(const float *ap, uint32_t lda, const float *bp,           \
                                         uint32_t ldb, const float *c_src, uint32_t lds,           \
                                         float *c_dst, uint32_t ldd, uint32_t kc,                  \
                                         bool zero_init) {                                         \
        FOR_R(VELRI_MK_DECL_ROW_PTR, ap, lda)                                                      \
        FOR_R(VELRI_MK_DECL_C4, 0)                                                                 \
        if (zero_init) {                                                                           \
            vf32_t z_ = v_splat_f32(0.0f);                                                         \
            FOR_R(VELRI_MK_ZERO_C4, z_)                                                            \
        } else {                                                                                   \
            FOR_R(VELRI_MK_LOAD_C4, c_src, lds)                                                    \
        }                                                                                          \
        for (uint32_t p = 0u; p < kc; ++p) {                                                       \
            VELRI_MK_F32_RANK1_4V(FOR_R, bp, ldb, p);                                              \
        }                                                                                          \
        FOR_R(VELRI_MK_STORE_C4, c_dst, ldd)                                                       \
    }

VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(1, VELRI_FOR_R1, inline)
VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(2, VELRI_FOR_R2, inline)
VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(3, VELRI_FOR_R3, inline)
#if VELRI_MR >= 4
VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(4, VELRI_FOR_R4, inline)
#endif
#if VELRI_MR >= 6
VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(5, VELRI_FOR_R5, inline)
VELRI_DEFINE_GEMM_MK_F32_4V_ATTR(6, VELRI_FOR_R6, VELRI_MK_HOT_NOINLINE)
#endif

static inline void gemm_mk_f32_4v(uint32_t mr, const float *ap, uint32_t lda, const float *bp,
                                  uint32_t ldb, const float *c_src, uint32_t lds, float *c_dst,
                                  uint32_t ldd, uint32_t kc, bool zero_init) {
    switch (mr) {
#if VELRI_MR >= 6
    case 6u: gemm_mk_f32_4v_m6(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 5u: gemm_mk_f32_4v_m5(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
#endif
#if VELRI_MR >= 4
    case 4u: gemm_mk_f32_4v_m4(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
#endif
    case 3u: gemm_mk_f32_4v_m3(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 2u: gemm_mk_f32_4v_m2(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 1u: gemm_mk_f32_4v_m1(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    default: return;
    }
}

/* --- 2-vector (2 * VELRI_VEC_F32) and 1-vector (VELRI_VEC_F32) microkernels for Flash SDPA --- */

#define VELRI_MK_DECL_C2(r, unused) vf32_t c##r##0, c##r##1;
#define VELRI_MK_ZERO_C2(r, z)      c##r##0 = (z); c##r##1 = (z);
#define VELRI_MK_LOAD_C2(r, cs, lds)                                                               \
    do {                                                                                           \
        const float *cr_ = (cs) + (size_t)(r) * (size_t)(lds);                                     \
        c##r##0 = v_load_f32(cr_ + 0u * VELRI_VEC_F32);                                            \
        c##r##1 = v_load_f32(cr_ + 1u * VELRI_VEC_F32);                                            \
    } while (0);
#define VELRI_MK_STORE_C2(r, cd, ldd)                                                              \
    do {                                                                                           \
        float *cr_ = (cd) + (size_t)(r) * (size_t)(ldd);                                           \
        v_store_f32(cr_ + 0u * VELRI_VEC_F32, c##r##0);                                            \
        v_store_f32(cr_ + 1u * VELRI_VEC_F32, c##r##1);                                            \
    } while (0);
#define VELRI_MK_F32_FMA_2V_ROW(r, p_idx)                                                          \
    do {                                                                                           \
        vf32_t a_ = v_splat_f32(ar##r[p_idx]);                                                     \
        c##r##0 = c##r##0 + a_ * b0_;                                                              \
        c##r##1 = c##r##1 + a_ * b1_;                                                              \
    } while (0);
#define VELRI_MK_F32_RANK1_2V(FOR_R, bp, ldb, p_idx)                                               \
    do {                                                                                           \
        const float *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                               \
        vf32_t b0_ = v_load_f32(brow_ + 0u * VELRI_VEC_F32);                                       \
        vf32_t b1_ = v_load_f32(brow_ + 1u * VELRI_VEC_F32);                                       \
        FOR_R(VELRI_MK_F32_FMA_2V_ROW, p_idx)                                                      \
    } while (0)

#define VELRI_DEFINE_GEMM_MK_F32_2V(M, FOR_R)                                                      \
    static inline void gemm_mk_f32_2v_m##M(const float *ap, uint32_t lda, const float *bp,         \
                                           uint32_t ldb, const float *c_src, uint32_t lds,         \
                                           float *c_dst, uint32_t ldd, uint32_t kc,                \
                                           bool zero_init) {                                       \
        FOR_R(VELRI_MK_DECL_ROW_PTR, ap, lda)                                                      \
        FOR_R(VELRI_MK_DECL_C2, 0)                                                                 \
        if (zero_init) {                                                                           \
            vf32_t z_ = v_splat_f32(0.0f);                                                         \
            FOR_R(VELRI_MK_ZERO_C2, z_)                                                            \
        } else {                                                                                   \
            FOR_R(VELRI_MK_LOAD_C2, c_src, lds)                                                    \
        }                                                                                          \
        for (uint32_t p = 0u; p < kc; ++p) {                                                       \
            VELRI_MK_F32_RANK1_2V(FOR_R, bp, ldb, p);                                              \
        }                                                                                          \
        FOR_R(VELRI_MK_STORE_C2, c_dst, ldd)                                                       \
    }

VELRI_DEFINE_GEMM_MK_F32_2V(1, VELRI_FOR_R1)
VELRI_DEFINE_GEMM_MK_F32_2V(2, VELRI_FOR_R2)
VELRI_DEFINE_GEMM_MK_F32_2V(3, VELRI_FOR_R3)
VELRI_DEFINE_GEMM_MK_F32_2V(4, VELRI_FOR_R4)
#if VELRI_MR >= 6
VELRI_DEFINE_GEMM_MK_F32_2V(6, VELRI_FOR_R6)
#endif

static inline void gemm_mk_f32_1v_m(uint32_t mr, const float *ap, uint32_t lda, const float *bp,
                                    uint32_t ldb, const float *c_src, uint32_t lds, float *c_dst,
                                    uint32_t ldd, uint32_t kc, bool zero_init) {
    for (uint32_t r = 0u; r < mr; ++r) {
        const float *ar = ap + (size_t)r * (size_t)lda;
        vf32_t c0 = zero_init ? v_splat_f32(0.0f) : v_load_f32(c_src + (size_t)r * (size_t)lds);
        for (uint32_t p = 0u; p < kc; ++p) {
            c0 = c0 + v_splat_f32(ar[p]) * v_load_f32(bp + (size_t)p * (size_t)ldb);
        }
        v_store_f32(c_dst + (size_t)r * (size_t)ldd, c0);
    }
}

/*
 * General F32 panel GEMM (`rows x nr`) for Flash SDPA (`nr` a multiple of `VELRI_VEC_F32`,
 * e.g. 16, 32, or 64) tiling automatically into zero-spill `4v` / `2v` / `1v` microkernels.
 */
static inline void gemm_mk_f32(uint32_t rows, uint32_t nr, const float *ap, uint32_t lda,
                               const float *bp, uint32_t ldb, const float *c_src, uint32_t lds,
                               float *c_dst, uint32_t ldd, uint32_t kc, bool zero_init) {
    uint32_t j = 0u;
    for (; j + VELRI_NR_F32 <= nr; j += VELRI_NR_F32) {
        uint32_t r = 0u;
#if VELRI_MR >= 6
        uint32_t m6 = velri_mc_split_m6(rows);
        for (; r < m6; r += 6u) {
            gemm_mk_f32_4v_m6(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        }
        for (; r < rows;) {
            uint32_t mr = (rows - r >= 4u) ? 4u : (rows - r);
            gemm_mk_f32_4v(mr, ap + (size_t)r * lda, lda, bp + j, ldb,
                           zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                           c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
            r += mr;
        }
#else
        for (; r < rows;) {
            uint32_t mr = (rows - r >= (uint32_t)VELRI_MR) ? (uint32_t)VELRI_MR : (rows - r);
            gemm_mk_f32_4v(mr, ap + (size_t)r * lda, lda, bp + j, ldb,
                           zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                           c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
            r += mr;
        }
#endif
    }
    for (; j + 2u * VELRI_VEC_F32 <= nr; j += 2u * VELRI_VEC_F32) {
        uint32_t r = 0u;
#if VELRI_MR >= 6
        uint32_t m6 = velri_mc_split_m6(rows);
        for (; r < m6; r += 6u) {
            gemm_mk_f32_2v_m6(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        }
#endif
        for (; r + 4u <= rows; r += 4u) {
            gemm_mk_f32_2v_m4(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        }
        if (rows - r == 3u) {
            gemm_mk_f32_2v_m3(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        } else if (rows - r == 2u) {
            gemm_mk_f32_2v_m2(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        } else if (rows - r == 1u) {
            gemm_mk_f32_2v_m1(ap + (size_t)r * lda, lda, bp + j, ldb,
                              zero_init ? nullptr : (c_src + (size_t)r * lds + j), lds,
                              c_dst + (size_t)r * ldd + j, ldd, kc, zero_init);
        }
    }
    for (; j + VELRI_VEC_F32 <= nr; j += VELRI_VEC_F32) {
        gemm_mk_f32_1v_m(rows, ap, lda, bp + j, ldb, zero_init ? nullptr : (c_src + j), lds,
                         c_dst + j, ldd, kc, zero_init);
    }
}

/* --- F64 4-vector (NR = 4 * VELRI_VEC_F64) microkernels --- */

#define VELRI_MK64_DECL_ROW_PTR(r, ap, lda) const double *ar##r = (ap) + (size_t)(r) * (size_t)(lda);
#define VELRI_MK64_DECL_C4(r, unused)       vf64_t c##r##0, c##r##1, c##r##2, c##r##3;
#define VELRI_MK64_ZERO_C4(r, z)            c##r##0 = (z); c##r##1 = (z); c##r##2 = (z); c##r##3 = (z);
#define VELRI_MK64_LOAD_C4(r, cs, lds)                                                             \
    do {                                                                                           \
        const double *cr_ = (cs) + (size_t)(r) * (size_t)(lds);                                    \
        c##r##0 = v_load_f64(cr_ + 0u * VELRI_VEC_F64);                                            \
        c##r##1 = v_load_f64(cr_ + 1u * VELRI_VEC_F64);                                            \
        c##r##2 = v_load_f64(cr_ + 2u * VELRI_VEC_F64);                                            \
        c##r##3 = v_load_f64(cr_ + 3u * VELRI_VEC_F64);                                            \
    } while (0);
#define VELRI_MK64_STORE_C4(r, cd, ldd)                                                            \
    do {                                                                                           \
        double *cr_ = (cd) + (size_t)(r) * (size_t)(ldd);                                          \
        v_store_f64(cr_ + 0u * VELRI_VEC_F64, c##r##0);                                            \
        v_store_f64(cr_ + 1u * VELRI_VEC_F64, c##r##1);                                            \
        v_store_f64(cr_ + 2u * VELRI_VEC_F64, c##r##2);                                            \
        v_store_f64(cr_ + 3u * VELRI_VEC_F64, c##r##3);                                            \
    } while (0);

#define VELRI_MK64_FMA_4V_ROW_A(r, p_idx)                                                          \
    do {                                                                                           \
        vf64_t a_ = v_splat_f64(ar##r[p_idx]);                                                     \
        c##r##0 = c##r##0 + a_ * b0_;                                                              \
        c##r##1 = c##r##1 + a_ * b1_;                                                              \
        c##r##2 = c##r##2 + a_ * b2_;                                                              \
        c##r##3 = c##r##3 + a_ * b3_;                                                              \
    } while (0);
#define VELRI_MK64_LOAD_A_B(r, p_idx)   vf64_t a##r = v_splat_f64(ar##r[p_idx]);
#define VELRI_MK64_FMA_COL_B(r, j)      c##r##j = c##r##j + a##r * bj_;
#define VELRI_MK64_FMA_COL_C(r, j, p_i) c##r##j = c##r##j + v_splat_f64(ar##r[p_i]) * bj_;

#if VELRI_VEC_F64 >= 8U
#define VELRI_MK64_RANK1_4V(FOR_R, bp, ldb, p_idx)                                                 \
    do {                                                                                           \
        const double *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                              \
        vf64_t b0_ = v_load_f64(brow_ + 0u * VELRI_VEC_F64);                                       \
        vf64_t b1_ = v_load_f64(brow_ + 1u * VELRI_VEC_F64);                                       \
        vf64_t b2_ = v_load_f64(brow_ + 2u * VELRI_VEC_F64);                                       \
        vf64_t b3_ = v_load_f64(brow_ + 3u * VELRI_VEC_F64);                                       \
        FOR_R(VELRI_MK64_FMA_4V_ROW_A, p_idx)                                                      \
    } while (0)
#elif VELRI_VEC_F64 >= 4U || defined(__aarch64__)
#define VELRI_MK64_RANK1_4V(FOR_R, bp, ldb, p_idx)                                                 \
    do {                                                                                           \
        const double *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                              \
        FOR_R(VELRI_MK64_LOAD_A_B, p_idx)                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 0u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_B, 0)                                                         \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 1u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_B, 1)                                                         \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 2u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_B, 2)                                                         \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 3u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_B, 3)                                                         \
        }                                                                                          \
    } while (0)
#else
#define VELRI_MK64_RANK1_4V(FOR_R, bp, ldb, p_idx)                                                 \
    do {                                                                                           \
        const double *brow_ = (bp) + (size_t)(p_idx) * (size_t)(ldb);                              \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 0u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_C, 0, p_idx)                                                  \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 1u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_C, 1, p_idx)                                                  \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 2u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_C, 2, p_idx)                                                  \
        }                                                                                          \
        {                                                                                          \
            vf64_t bj_ = v_load_f64(brow_ + 3u * VELRI_VEC_F64);                                   \
            FOR_R(VELRI_MK64_FMA_COL_C, 3, p_idx)                                                  \
        }                                                                                          \
    } while (0)
#endif

#define VELRI_DEFINE_GEMM_MK_F64_4V(M, FOR_R)                                                      \
    static inline void gemm_mk_f64_4v_m##M(const double *ap, uint32_t lda, const double *bp,       \
                                           uint32_t ldb, const double *c_src, uint32_t lds,        \
                                           double *c_dst, uint32_t ldd, uint32_t kc,               \
                                           bool zero_init) {                                       \
        FOR_R(VELRI_MK64_DECL_ROW_PTR, ap, lda)                                                    \
        FOR_R(VELRI_MK64_DECL_C4, 0)                                                               \
        if (zero_init) {                                                                           \
            vf64_t z_ = v_splat_f64(0.0);                                                          \
            FOR_R(VELRI_MK64_ZERO_C4, z_)                                                          \
        } else {                                                                                   \
            FOR_R(VELRI_MK64_LOAD_C4, c_src, lds)                                                  \
        }                                                                                          \
        for (uint32_t p = 0u; p < kc; ++p) {                                                       \
            VELRI_MK64_RANK1_4V(FOR_R, bp, ldb, p);                                                \
        }                                                                                          \
        FOR_R(VELRI_MK64_STORE_C4, c_dst, ldd)                                                     \
    }

VELRI_DEFINE_GEMM_MK_F64_4V(1, VELRI_FOR_R1)
VELRI_DEFINE_GEMM_MK_F64_4V(2, VELRI_FOR_R2)
VELRI_DEFINE_GEMM_MK_F64_4V(3, VELRI_FOR_R3)
#if VELRI_MR >= 4
VELRI_DEFINE_GEMM_MK_F64_4V(4, VELRI_FOR_R4)
#endif
#if VELRI_MR >= 6
VELRI_DEFINE_GEMM_MK_F64_4V(5, VELRI_FOR_R5)
VELRI_DEFINE_GEMM_MK_F64_4V(6, VELRI_FOR_R6)
#endif

static inline void gemm_mk_f64_4v(uint32_t mr, const double *ap, uint32_t lda, const double *bp,
                                  uint32_t ldb, const double *c_src, uint32_t lds, double *c_dst,
                                  uint32_t ldd, uint32_t kc, bool zero_init) {
    switch (mr) {
#if VELRI_MR >= 6
    case 6u: gemm_mk_f64_4v_m6(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 5u: gemm_mk_f64_4v_m5(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
#endif
#if VELRI_MR >= 4
    case 4u: gemm_mk_f64_4v_m4(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
#endif
    case 3u: gemm_mk_f64_4v_m3(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 2u: gemm_mk_f64_4v_m2(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    case 1u: gemm_mk_f64_4v_m1(ap, lda, bp, ldb, c_src, lds, c_dst, ldd, kc, zero_init); return;
    default: return;
    }
}

#undef VELRI_FOR_R1
#undef VELRI_FOR_R2
#undef VELRI_FOR_R3
#undef VELRI_FOR_R4
#undef VELRI_FOR_R5
#undef VELRI_FOR_R6
#undef VELRI_MK_DECL_ROW_PTR
#undef VELRI_MK_DECL_C4
#undef VELRI_MK_ZERO_C4
#undef VELRI_MK_LOAD_C4
#undef VELRI_MK_STORE_C4
#undef VELRI_MK_F32_FMA_4V_ROW_A
#undef VELRI_MK_F32_LOAD_A_B
#undef VELRI_MK_F32_FMA_COL_B
#undef VELRI_MK_F32_FMA_COL_C
#undef VELRI_MK_F32_RANK1_4V
#undef VELRI_DEFINE_GEMM_MK_F32_4V_ATTR
#undef VELRI_MK_HOT_NOINLINE
#undef VELRI_MK_DECL_C2
#undef VELRI_MK_ZERO_C2
#undef VELRI_MK_LOAD_C2
#undef VELRI_MK_STORE_C2
#undef VELRI_MK_F32_FMA_2V_ROW
#undef VELRI_MK_F32_RANK1_2V
#undef VELRI_DEFINE_GEMM_MK_F32_2V
#undef VELRI_MK64_DECL_ROW_PTR
#undef VELRI_MK64_DECL_C4
#undef VELRI_MK64_ZERO_C4
#undef VELRI_MK64_LOAD_C4
#undef VELRI_MK64_STORE_C4
#undef VELRI_MK64_FMA_4V_ROW_A
#undef VELRI_MK64_LOAD_A_B
#undef VELRI_MK64_FMA_COL_B
#undef VELRI_MK64_FMA_COL_C
#undef VELRI_MK64_RANK1_4V
#undef VELRI_DEFINE_GEMM_MK_F64_4V

#endif /* !(defined(VELRI_CPU_ONLY_BF16_DP) && defined(__AVX512BF16__)) */

#endif /* VELRI_CPU_KERNELS_LINEAR_SHARED_H */
