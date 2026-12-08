#ifndef VELRI_CPU_KERNELS_COMMON_H
#define VELRI_CPU_KERNELS_COMMON_H

/*
 * Portable multi-ISA C23 math, SIMD vector, conversion, activation, quantization,
 * and KV key-iterator helpers for CPU kernels (`base` / `avx2` / `avx512` / AArch64).
 *
 * Strictly zero ISA intrinsic headers (<immintrin.h> / <arm_neon.h>).
 */

#include "math_constants.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define VELRI_CPU_CAT2(a, b) a##b
#define VELRI_CPU_CAT(a, b) VELRI_CPU_CAT2(a, b)

#ifndef VELRI_ISA
#define VELRI_ISA base
#endif
#ifndef VELRI_MR
#define VELRI_MR 3
#endif
#ifndef VELRI_NR_F32
#define VELRI_NR_F32 16
#endif
#ifndef VELRI_NR_F64
#define VELRI_NR_F64 8
#endif

#define VELRI_CPU_FN(name) VELRI_CPU_CAT(VELRI_CPU_CAT(velri_cpu_, VELRI_ISA), VELRI_CPU_CAT(_, name))

/* Compile-time prototype check for all 59 CPU kernels against `cpu_kernel_vtable`. */
#include "kernel_table.h"
#define VELRI_CPU_DECL_PROTO(NAME, SIG) extern void VELRI_CPU_FN(NAME) SIG;
VELRI_CPU_KERNELS(VELRI_CPU_DECL_PROTO)
#undef VELRI_CPU_DECL_PROTO

#if VELRI_NR_F32 >= 64
#define VELRI_VEC_F32 16U
#define VELRI_VEC_F64 8U
#elif VELRI_NR_F32 >= 32
#define VELRI_VEC_F32 8U
#define VELRI_VEC_F64 4U
#else
#define VELRI_VEC_F32 4U
#define VELRI_VEC_F64 2U
#endif

typedef float vf32_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(float))));
typedef int32_t vi32_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(int32_t))));
typedef uint32_t vu32_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(uint32_t))));
typedef uint16_t vu16_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(uint16_t))));
typedef int8_t vi8_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(int8_t))));
typedef double vf64_t __attribute__((vector_size(VELRI_VEC_F64 * sizeof(double))));

/* Fixed 4-lane (and 8-lane for AVX2/AVX-512) vector types for hadamard4, pack_b, and narrow tails. */
typedef float vf32_4 __attribute__((vector_size(16)));
typedef uint32_t vu32_4 __attribute__((vector_size(16)));
typedef uint16_t vu16_4 __attribute__((vector_size(8)));
#if VELRI_VEC_F32 >= 8U
typedef float vf32_8 __attribute__((vector_size(32)));
typedef uint32_t vu32_8 __attribute__((vector_size(32)));
typedef uint16_t vu16_8 __attribute__((vector_size(16)));
#endif

#if !defined(VELRI_SOFT_F16)
typedef _Float16 vf16_t __attribute__((vector_size(VELRI_VEC_F32 * sizeof(_Float16))));
typedef _Float16 vf16_4 __attribute__((vector_size(8)));
#if VELRI_VEC_F32 >= 8U
typedef _Float16 vf16_8 __attribute__((vector_size(16)));
#endif
#endif

static_assert(sizeof(vf32_t) == VELRI_VEC_F32 * sizeof(float));
static_assert(sizeof(vf64_t) == VELRI_VEC_F64 * sizeof(double));

/* ---- Splat, Unaligned Load/Store, and Bitcast Helpers (0 UB) ---- */

static inline vf32_t v_splat_f32(float s) {
#if VELRI_VEC_F32 == 16U
    return (vf32_t){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
#elif VELRI_VEC_F32 == 8U
    return (vf32_t){s, s, s, s, s, s, s, s};
#else
    return (vf32_t){s, s, s, s};
#endif
}

static inline vu32_t v_splat_u32(uint32_t s) {
#if VELRI_VEC_F32 == 16U
    return (vu32_t){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
#elif VELRI_VEC_F32 == 8U
    return (vu32_t){s, s, s, s, s, s, s, s};
#else
    return (vu32_t){s, s, s, s};
#endif
}

static inline vi32_t v_splat_i32(int32_t s) {
#if VELRI_VEC_F32 == 16U
    return (vi32_t){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
#elif VELRI_VEC_F32 == 8U
    return (vi32_t){s, s, s, s, s, s, s, s};
#else
    return (vi32_t){s, s, s, s};
#endif
}

static inline vf64_t v_splat_f64(double s) {
#if VELRI_VEC_F64 == 8U
    return (vf64_t){s, s, s, s, s, s, s, s};
#elif VELRI_VEC_F64 == 4U
    return (vf64_t){s, s, s, s};
#else
    return (vf64_t){s, s};
#endif
}

static inline vf32_t v_load_f32(const float *p) {
    vf32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store_f32(float *p, vf32_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline vf32_4 v_load4_f32(const float *p) {
    vf32_4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store4_f32(float *p, vf32_4 v) {
    memcpy(p, &v, sizeof(v));
}

#if VELRI_VEC_F32 >= 8U
static inline vf32_8 v_load8_f32(const float *p) {
    vf32_8 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store8_f32(float *p, vf32_8 v) {
    memcpy(p, &v, sizeof(v));
}
#endif

static inline vf64_t v_load_f64(const double *p) {
    vf64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void v_store_f64(double *p, vf64_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline void v_store_i8(int8_t *p, vi8_t v) {
    memcpy(p, &v, sizeof(v));
}

static inline uint32_t f32_to_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline vu32_t v_f32_to_u32(vf32_t x) {
    vu32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline vf32_t v_u32_to_f32(vu32_t u) {
    vf32_t x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline vu32_t v_i32_to_u32(vi32_t i) {
    vu32_t u;
    memcpy(&u, &i, sizeof(u));
    return u;
}

static inline vi32_t v_u32_to_i32(vu32_t u) {
    vi32_t i;
    memcpy(&i, &u, sizeof(i));
    return i;
}

static inline vf32_t v_select_f32(vi32_t mask, vf32_t a, vf32_t b) {
    vu32_t m = v_i32_to_u32(mask);
    return v_u32_to_f32((v_f32_to_u32(a) & m) | (v_f32_to_u32(b) & ~m));
}

static inline vu32_t v_select_u32(vi32_t mask, vu32_t a, vu32_t b) {
    vu32_t m = v_i32_to_u32(mask);
    return (a & m) | (b & ~m);
}

static inline vf32_t v_abs_f32(vf32_t x) {
    return v_u32_to_f32(v_f32_to_u32(x) & v_splat_u32(0x7FFFFFFFu));
}

/* ---- Horizontal Reductions ---- */

static inline float hsum_f32(vf32_t v) {
    float a[VELRI_VEC_F32];
    memcpy(a, &v, sizeof(a));
#if VELRI_VEC_F32 == 16U
    float s0 = (a[0] + a[8]) + (a[4] + a[12]);
    float s1 = (a[1] + a[9]) + (a[5] + a[13]);
    float s2 = (a[2] + a[10]) + (a[6] + a[14]);
    float s3 = (a[3] + a[11]) + (a[7] + a[15]);
    return (s0 + s2) + (s1 + s3);
#elif VELRI_VEC_F32 == 8U
    float s0 = a[0] + a[4];
    float s1 = a[1] + a[5];
    float s2 = a[2] + a[6];
    float s3 = a[3] + a[7];
    return (s0 + s2) + (s1 + s3);
#else
    return (a[0] + a[2]) + (a[1] + a[3]);
#endif
}

static inline float hmax_f32(vf32_t v) {
    float a[VELRI_VEC_F32];
    memcpy(a, &v, sizeof(a));
    float m = a[0];
    for (uint32_t i = 1u; i < VELRI_VEC_F32; ++i) {
        m = (a[i] > m) ? a[i] : m;
    }
    return m;
}

static inline double hsum_f64(vf64_t v) {
    double a[VELRI_VEC_F64];
    memcpy(a, &v, sizeof(a));
#if VELRI_VEC_F64 == 8U
    return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
#elif VELRI_VEC_F64 == 4U
    return (a[0] + a[2]) + (a[1] + a[3]);
#else
    return a[0] + a[1];
#endif
}

/* ---- IEEE-754 Binary16 (FP16) & BFloat16 Conversions ---- */

#if defined(VELRI_SOFT_F16)
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    uint32_t exp = ((uint32_t)h >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_f32(sign);
        uint32_t e = 127u - 14u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            e -= 1u;
        }
        mant &= 0x03FFu;
        return bits_to_f32(sign | (e << 23u) | (mant << 13u));
    }
    if (exp == 0x1Fu) {
        if (mant == 0u) return bits_to_f32(sign | 0x7F800000u);
        return bits_to_f32(sign | 0x7FC00000u | (mant << 13u));
    }
    return bits_to_f32(sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u));
}

static inline uint16_t f32_to_f16(float x) {
    uint32_t u = f32_to_bits(x);
    uint32_t sign = (u >> 16u) & 0x8000u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return (uint16_t)(sign | 0x7E00u | ((abs_u >> 13u) & 0x03FFu));
    }
    if (abs_u >= 0x477FF000u) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (abs_u < 0x33000000u) return (uint16_t)sign;
    if (abs_u < 0x38800000u) {
        uint32_t f_exp = abs_u >> 23u;
        uint32_t sig = (abs_u & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - f_exp;
        uint32_t q = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half_b = 1u << (shift - 1u);
        if (rem > half_b || (rem == half_b && (q & 1u) != 0u)) q += 1u;
        return (uint16_t)(sign | q);
    }
    uint32_t exp = (abs_u >> 23u) - (127u - 15u);
    uint32_t mant = abs_u & 0x007FFFFFu;
    uint32_t rounded = mant + 0x0FFFu + ((mant >> 13u) & 1u);
    if (rounded >= 0x00800000u) {
        rounded -= 0x00800000u;
        exp += 1u;
        if (exp >= 31u) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | (exp << 10u) | (rounded >> 13u));
}

static inline vf32_t v_load_f16_f32(const uint16_t *p) {
    float tmp[VELRI_VEC_F32];
    for (uint32_t i = 0u; i < VELRI_VEC_F32; ++i) {
        tmp[i] = f16_to_f32(p[i]);
    }
    return v_load_f32(tmp);
}

static inline void v_store_f32_f16(uint16_t *p, vf32_t v) {
    float tmp[VELRI_VEC_F32];
    v_store_f32(tmp, v);
    for (uint32_t i = 0u; i < VELRI_VEC_F32; ++i) {
        p[i] = f32_to_f16(tmp[i]);
    }
}

static inline vf32_4 v_load4_f16_f32(const uint16_t *p) {
    return (vf32_4){f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3])};
}
#if VELRI_VEC_F32 >= 8U
static inline vf32_8 v_load8_f16_f32(const uint16_t *p) {
    return (vf32_8){f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3]),
                    f16_to_f32(p[4]), f16_to_f32(p[5]), f16_to_f32(p[6]), f16_to_f32(p[7])};
}
#endif
#else
static inline float f16_to_f32(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, sizeof(f));
    return (float)f;
}

static inline uint16_t f32_to_f16(float x) {
    _Float16 f = (_Float16)x;
    uint16_t h;
    memcpy(&h, &f, sizeof(h));
    return h;
}

static inline vf32_t v_load_f16_f32(const uint16_t *p) {
    vf16_t h;
    memcpy(&h, p, sizeof(h));
    return __builtin_convertvector(h, vf32_t);
}

static inline void v_store_f32_f16(uint16_t *p, vf32_t v) {
    vf16_t h = __builtin_convertvector(v, vf16_t);
    memcpy(p, &h, sizeof(h));
}

static inline vf32_4 v_load4_f16_f32(const uint16_t *p) {
    vf16_4 h;
    memcpy(&h, p, sizeof(h));
    return __builtin_convertvector(h, vf32_4);
}

#if VELRI_VEC_F32 >= 8U
static inline vf32_8 v_load8_f16_f32(const uint16_t *p) {
    vf16_8 h;
    memcpy(&h, p, sizeof(h));
    return __builtin_convertvector(h, vf32_8);
}
#endif
#endif

static inline float bf16_to_f32(uint16_t v) {
    return bits_to_f32((uint32_t)v << 16u);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t bits = f32_to_bits(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    uint32_t rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return (uint16_t)((bits + rounding) >> 16u);
}

static inline vf32_t v_load_bf16_f32(const uint16_t *p) {
    vu16_t h;
    memcpy(&h, p, sizeof(h));
    vu32_t u = __builtin_convertvector(h, vu32_t);
    return v_u32_to_f32(u << 16u);
}

static inline void v_store_f32_bf16(uint16_t *p, vf32_t v) {
    vu32_t bits = v_f32_to_u32(v);
    vi32_t is_nan = ((bits & v_splat_u32(0x7FFFFFFFu)) > v_splat_u32(0x7F800000u));
    vu32_t rounding = v_splat_u32(0x7FFFu) + ((bits >> 16u) & v_splat_u32(1u));
    vu32_t rounded = (bits + rounding) >> 16u;
    vu32_t res = v_select_u32(is_nan, v_splat_u32(0x7FC0u), rounded);
    vu16_t h = __builtin_convertvector(res, vu16_t);
    memcpy(p, &h, sizeof(h));
}

static inline vf32_4 v_load4_bf16_f32(const uint16_t *p) {
    vu16_4 h;
    memcpy(&h, p, sizeof(h));
    vu32_4 u = __builtin_convertvector(h, vu32_4) << 16u;
    vf32_4 f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

#if VELRI_VEC_F32 >= 8U
static inline vf32_8 v_load8_bf16_f32(const uint16_t *p) {
    vu16_8 h;
    memcpy(&h, p, sizeof(h));
    vu32_8 u = __builtin_convertvector(h, vu32_8) << 16u;
    vf32_8 f;
    memcpy(&f, &u, sizeof(f));
    return f;
}
#endif

/* ---- Scalar & Vector Elementary Math + Activations ---- */

static inline float fast_clampf(float x, float lo, float hi) {
    float t = (x < lo) ? lo : x;
    return (t > hi) ? hi : t;
}

static inline vf32_t v_fast_clampf(vf32_t x, vf32_t lo, vf32_t hi) {
    vf32_t t = v_select_f32(x < lo, lo, x);
    return v_select_f32(t > hi, hi, t);
}

static inline float fast_exp2f(float z) {
    float zc = fast_clampf(z, -126.0f, 126.0f);
    float zc_safe = (zc == zc) ? zc : 0.0f;
    float shifted = zc_safe + 0.5f;
    int32_t ki = (int32_t)shifted;
    if (shifted < (float)ki) ki -= 1;
    float f = zc - (float)ki;
    float p = f * VELRI_MATH_EXP2_C0 + VELRI_MATH_EXP2_C1;
    p = p * f + VELRI_MATH_EXP2_C2;
    p = p * f + VELRI_MATH_EXP2_C3;
    p = p * f + VELRI_MATH_EXP2_C4;
    p = p * f + VELRI_MATH_EXP2_C5;
    return p * bits_to_f32((uint32_t)(ki + 127) << 23u);
}

static inline vf32_t v_fast_exp2f(vf32_t z) {
    vf32_t zc = v_fast_clampf(z, v_splat_f32(-126.0f), v_splat_f32(126.0f));
    vf32_t zc_safe = v_select_f32(zc == zc, zc, v_splat_f32(0.0f));
    vf32_t shifted = zc_safe + v_splat_f32(0.5f);
    vi32_t ki = __builtin_convertvector(shifted, vi32_t);
    vf32_t kf = __builtin_convertvector(ki, vf32_t);
    vi32_t neg_adj = (shifted < kf);
    ki = ki + neg_adj;
    kf = __builtin_convertvector(ki, vf32_t);
    vf32_t f = zc - kf;
    vf32_t p = f * v_splat_f32(VELRI_MATH_EXP2_C0) + v_splat_f32(VELRI_MATH_EXP2_C1);
    p = p * f + v_splat_f32(VELRI_MATH_EXP2_C2);
    p = p * f + v_splat_f32(VELRI_MATH_EXP2_C3);
    p = p * f + v_splat_f32(VELRI_MATH_EXP2_C4);
    p = p * f + v_splat_f32(VELRI_MATH_EXP2_C5);
    vu32_t exp_bits = v_i32_to_u32(ki + v_splat_i32(127)) << 23u;
    return p * v_u32_to_f32(exp_bits);
}

static inline float fast_expf(float x) {
    return fast_exp2f(x * VELRI_MATH_LOG2E);
}

static inline vf32_t v_fast_expf(vf32_t x) {
    return v_fast_exp2f(x * v_splat_f32(VELRI_MATH_LOG2E));
}

static inline float act_silu(float x) {
    float y = x / (1.0f + fast_exp2f(x * (-VELRI_MATH_LOG2E)));
    return (x < VELRI_MATH_SILU_FLUSH_LO) ? 0.0f : y;
}

static inline vf32_t v_act_silu(vf32_t x) {
    vf32_t y = x / (v_splat_f32(1.0f) + v_fast_exp2f(x * v_splat_f32(-VELRI_MATH_LOG2E)));
    return v_select_f32(x < v_splat_f32(VELRI_MATH_SILU_FLUSH_LO), v_splat_f32(0.0f), y);
}

static inline float act_gelu_tanh(float x) {
    float a = (x * VELRI_MATH_GELU_TANH_K) * ((VELRI_MATH_GELU_TANH_C * x) * x + 1.0f);
    float y = x / (1.0f + fast_exp2f(a));
    return (x < VELRI_MATH_GELU_FLUSH_LO) ? 0.0f : y;
}

static inline vf32_t v_act_gelu_tanh(vf32_t x) {
    vf32_t a = (x * v_splat_f32(VELRI_MATH_GELU_TANH_K)) *
               ((v_splat_f32(VELRI_MATH_GELU_TANH_C) * x) * x + v_splat_f32(1.0f));
    vf32_t y = x / (v_splat_f32(1.0f) + v_fast_exp2f(a));
    return v_select_f32(x < v_splat_f32(VELRI_MATH_GELU_FLUSH_LO), v_splat_f32(0.0f), y);
}

static inline float act_gelu_exact(float x) {
    float z = fabsf(x) * VELRI_MATH_INV_SQRT2;
    float t = 1.0f / (1.0f + VELRI_MATH_ERF_P * z);
    float p = t * VELRI_MATH_ERF_A5 + VELRI_MATH_ERF_A4;
    p = p * t + VELRI_MATH_ERF_A3;
    p = p * t + VELRI_MATH_ERF_A2;
    p = p * t + VELRI_MATH_ERF_A1;
    float erfc_z = p * t * fast_expf(-(z * z));
    float cdf = (x >= 0.0f) ? (1.0f - 0.5f * erfc_z) : (0.5f * erfc_z);
    float y = x * cdf;
    float hi_sel = (x > VELRI_MATH_GELU_FLUSH_HI) ? x : y;
    return (x < VELRI_MATH_GELU_FLUSH_LO) ? 0.0f : hi_sel;
}

static inline vf32_t v_act_gelu_exact(vf32_t x) {
    vf32_t zero = v_splat_f32(0.0f);
    vf32_t one = v_splat_f32(1.0f);
    vf32_t half = v_splat_f32(0.5f);
    vf32_t z = v_abs_f32(x) * v_splat_f32(VELRI_MATH_INV_SQRT2);
    vf32_t t = one / (one + v_splat_f32(VELRI_MATH_ERF_P) * z);
    vf32_t p = t * v_splat_f32(VELRI_MATH_ERF_A5) + v_splat_f32(VELRI_MATH_ERF_A4);
    p = p * t + v_splat_f32(VELRI_MATH_ERF_A3);
    p = p * t + v_splat_f32(VELRI_MATH_ERF_A2);
    p = p * t + v_splat_f32(VELRI_MATH_ERF_A1);
    vf32_t erfc_z = p * t * v_fast_expf(-(z * z));
    vf32_t cdf = v_select_f32(x >= zero, one - half * erfc_z, half * erfc_z);
    vf32_t y = x * cdf;
    vf32_t hi_sel = v_select_f32(x > v_splat_f32(VELRI_MATH_GELU_FLUSH_HI), x, y);
    return v_select_f32(x < v_splat_f32(VELRI_MATH_GELU_FLUSH_LO), zero, hi_sel);
}

static inline float act_relu(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

static inline vf32_t v_act_relu(vf32_t x) {
    vf32_t zero = v_splat_f32(0.0f);
    return v_select_f32(x > zero, x, zero);
}

static inline float act_relu2(float x) {
    float r = act_relu(x);
    return r * r;
}

static inline vf32_t v_act_relu2(vf32_t x) {
    vf32_t r = v_act_relu(x);
    return r * r;
}

static inline float act_identity(float x) {
    return x;
}

static inline vf32_t v_act_identity(vf32_t x) {
    return x;
}

static inline float act_sigmoid(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 87.0f) return 1.0f;
    return 1.0f / (1.0f + fast_exp2f(x * (-VELRI_MATH_LOG2E)));
}

static inline vf32_t v_act_sigmoid(vf32_t x) {
    vf32_t y = v_splat_f32(1.0f) /
               (v_splat_f32(1.0f) + v_fast_exp2f(x * v_splat_f32(-VELRI_MATH_LOG2E)));
    y = v_select_f32(x < v_splat_f32(-87.0f), v_splat_f32(0.0f), y);
    return v_select_f32(x > v_splat_f32(87.0f), v_splat_f32(1.0f), y);
}

static inline float act_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -88.0f) return 0.0f;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static inline vf32_t v_act_softplus(vf32_t x) {
    float a[VELRI_VEC_F32];
    memcpy(a, &x, sizeof(a));
    for (uint32_t i = 0u; i < VELRI_VEC_F32; ++i) {
        a[i] = act_softplus(a[i]);
    }
    return v_load_f32(a);
}

static inline float act_signed_sqrt(float x) {
    if (!(x == x)) return x;
    float s = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    float ax = fabsf(x);
    return s * sqrtf(ax > 1e-6f ? ax : 1e-6f);
}

static inline vf32_t v_act_signed_sqrt(vf32_t x) {
    float a[VELRI_VEC_F32];
    memcpy(a, &x, sizeof(a));
    for (uint32_t i = 0u; i < VELRI_VEC_F32; ++i) {
        a[i] = act_signed_sqrt(a[i]);
    }
    return v_load_f32(a);
}

static inline float act_exp(float x) {
    return expf(x);
}

static inline vf32_t v_act_exp(vf32_t x) {
    float a[VELRI_VEC_F32];
    memcpy(a, &x, sizeof(a));
    for (uint32_t i = 0u; i < VELRI_VEC_F32; ++i) {
        a[i] = expf(a[i]);
    }
    return v_load_f32(a);
}

static inline float apply_symmetric_clamp(float x, float limit) {
    if (limit > 0.0f) {
        return fast_clampf(x, -limit, limit);
    }
    return x;
}

static inline vf32_t v_apply_symmetric_clamp(vf32_t v, float limit) {
    if (limit > 0.0f) {
        return v_fast_clampf(v, v_splat_f32(-limit), v_splat_f32(limit));
    }
    return v;
}

/* ---- Symmetric Per-Row INT8 Quantization ---- */

static inline void compute_sym_i8_scale(float amax, float *out_scale, float *out_inv_scale) {
    if (amax >= VELRI_MATH_SYM_I8_EPS) {
        *out_scale = amax / VELRI_MATH_SYM_I8_MAX_Q;
        *out_inv_scale = VELRI_MATH_SYM_I8_MAX_Q / amax;
    } else if (amax > 0.0f) {
        float s = amax / VELRI_MATH_SYM_I8_MAX_Q;
        if (s < VELRI_MATH_SYM_I8_MIN_SCALE) s = VELRI_MATH_SYM_I8_MIN_SCALE;
        *out_scale = s;
        *out_inv_scale = 1.0f / s;
    } else {
        *out_scale = 1.0f;
        *out_inv_scale = 0.0f;
    }
}

static inline int8_t quantize_sym_i8(float v, float inv_scale) {
    float c = fast_clampf(v * inv_scale, -VELRI_MATH_SYM_I8_MAX_Q, VELRI_MATH_SYM_I8_MAX_Q);
    if (!(c == c)) {
        return 0;
    }
    float ax = fabsf(c);
    int32_t trunc_ax = (int32_t)ax;
    int32_t mag = trunc_ax + ((ax - (float)trunc_ax) >= 0.5f ? 1 : 0);
    int32_t q = (c < 0.0f) ? -mag : mag;
    return (int8_t)q;
}

static inline vi8_t v_quantize_sym_i8(vf32_t v, vf32_t inv_scale) {
    vf32_t c = v_fast_clampf(v * inv_scale, v_splat_f32(-VELRI_MATH_SYM_I8_MAX_Q),
                             v_splat_f32(VELRI_MATH_SYM_I8_MAX_Q));
    c = v_select_f32(c == c, c, v_splat_f32(0.0f));
    vf32_t ax = v_abs_f32(c);
    vi32_t trunc_ax = __builtin_convertvector(ax, vi32_t);
    vf32_t frac = ax - __builtin_convertvector(trunc_ax, vf32_t);
    vi32_t mag = trunc_ax - (frac >= v_splat_f32(0.5f));
    vi32_t is_neg = (c < v_splat_f32(0.0f));
    vi32_t q = (mag ^ is_neg) - is_neg;
    return __builtin_convertvector(q, vi8_t);
}

static inline float row_max_abs_f32(const float *xr, uint32_t cols) {
    vf32_t vm = v_splat_f32(0.0f);
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
        vf32_t a = v_abs_f32(v_load_f32(xr + c));
        vm = v_select_f32(a > vm, a, vm);
    }
    float m = hmax_f32(vm);
    for (; c < cols; ++c) {
        float a = fabsf(xr[c]);
        if (a > m) m = a;
    }
    return m;
}

static inline void quantize_hot_row_f32_i8(const float *yr, int8_t *qr, float *scale_out,
                                           uint32_t r, uint32_t cols, float amax) {
    float scale = 1.0f;
    float inv_scale = 0.0f;
    compute_sym_i8_scale(amax, &scale, &inv_scale);
    scale_out[r] = scale;
    if (inv_scale == 0.0f) {
        if (cols > 0u) {
            memset(qr, 0, (size_t)cols);
        }
        return;
    }
    vf32_t v_inv = v_splat_f32(inv_scale);
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= cols; c += VELRI_VEC_F32) {
        v_store_i8(qr + c, v_quantize_sym_i8(v_load_f32(yr + c), v_inv));
    }
    for (; c < cols; ++c) {
        qr[c] = quantize_sym_i8(yr[c], inv_scale);
    }
}

/* ---- Hadamard-4 & Rotary Helpers ---- */

static inline vf32_4 hadamard4(vf32_4 v) {
    float t0 = v[0] + v[1];
    float t1 = v[0] - v[1];
    float t2 = v[2] + v[3];
    float t3 = v[2] - v[3];
    return (vf32_4){t0 + t2, t1 + t3, t0 - t2, t1 - t3};
}

static inline void v_hadamard4(vf32_t x0, vf32_t x1, vf32_t x2, vf32_t x3, vf32_t *y0, vf32_t *y1,
                               vf32_t *y2, vf32_t *y3) {
    vf32_t t0 = x0 + x1;
    vf32_t t1 = x0 - x1;
    vf32_t t2 = x2 + x3;
    vf32_t t3 = x2 - x3;
    *y0 = t0 + t2;
    *y1 = t1 + t3;
    *y2 = t0 - t2;
    *y3 = t1 - t3;
}

static inline void rope_rotate_pair(float x0, float x1, float c, float s, float *y0, float *y1) {
    *y0 = x0 * c - x1 * s;
    *y1 = x1 * c + x0 * s;
}

static inline void v_rope_rotate_pair(vf32_t x0, vf32_t x1, vf32_t c, vf32_t s, vf32_t *y0,
                                      vf32_t *y1) {
    *y0 = x0 * c - x1 * s;
    *y1 = x1 * c + x0 * s;
}

/* ---- Attention Key-Index Iterators (Dense / Ring / Paged) ---- */

typedef struct {
    uint32_t start;
    uint32_t len;
} velri_logical_key_range;

typedef struct {
    uint32_t start;
    uint32_t len;
    uint32_t wrap_mod;
} velri_dense_key_iter;

typedef struct {
    const uint32_t *block_table;
    uint32_t start;
    uint32_t len;
    uint32_t block_shift;
    uint32_t block_mask;
} velri_paged_key_iter;

static inline velri_logical_key_range velri_make_logical_key_range(uint32_t kv_pos, uint32_t q_row,
                                                                   uint32_t active_rows,
                                                                   uint32_t cache_cap,
                                                                   uint32_t sliding_window,
                                                                   uint32_t causal_flags) {
    uint32_t causal = causal_flags & 1u;
    uint32_t ring_kv = causal_flags & 2u;
    uint64_t kv_end64 = (causal != 0u) ? ((uint64_t)kv_pos + (uint64_t)q_row + 1ull)
                                       : ((uint64_t)kv_pos + (uint64_t)active_rows);
    uint32_t kv_end = (ring_kv != 0u)
                          ? (uint32_t)kv_end64
                          : (uint32_t)((kv_end64 < (uint64_t)cache_cap) ? kv_end64
                                                                        : (uint64_t)cache_cap);
    uint32_t kv_start =
        (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;
    uint32_t len = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    if (ring_kv != 0u && cache_cap > 0u && len > cache_cap) {
        len = cache_cap;
    }
    velri_logical_key_range r = {kv_start, len};
    return r;
}

static inline velri_dense_key_iter velri_make_dense_key_iter(uint32_t kv_pos, uint32_t q_row,
                                                             uint32_t active_rows,
                                                             uint32_t cache_cap,
                                                             uint32_t sliding_window,
                                                             uint32_t causal_flags) {
    uint32_t ring_kv = causal_flags & 2u;
    velri_logical_key_range r = velri_make_logical_key_range(kv_pos, q_row, active_rows, cache_cap,
                                                             sliding_window, causal_flags);
    velri_dense_key_iter it;
    if (ring_kv != 0u && cache_cap > 0u) {
        it.start = r.start % cache_cap;
        it.len = r.len;
        it.wrap_mod = ((uint64_t)it.start + (uint64_t)r.len > (uint64_t)cache_cap) ? cache_cap : 0u;
    } else {
        it.start = r.start;
        it.len = r.len;
        it.wrap_mod = 0u;
    }
    return it;
}

static inline uint32_t velri_dense_key_index(velri_dense_key_iter it, uint32_t i) {
    uint32_t idx = it.start + i;
    return (it.wrap_mod != 0u && idx >= it.wrap_mod) ? (idx - it.wrap_mod) : idx;
}

static inline velri_dense_key_iter velri_dense_key_sub_range(velri_dense_key_iter it,
                                                             uint32_t offset, uint32_t sub_len) {
    uint32_t ns = it.start + offset;
    velri_dense_key_iter s;
    s.start = (it.wrap_mod != 0u && ns >= it.wrap_mod) ? (ns - it.wrap_mod) : ns;
    s.len = sub_len;
    s.wrap_mod = it.wrap_mod;
    return s;
}

static inline velri_paged_key_iter velri_make_paged_key_iter(const uint32_t *block_table,
                                                             uint32_t kv_len_before,
                                                             uint32_t local_t, uint32_t seq_len,
                                                             uint32_t sliding_window,
                                                             uint32_t causal, uint32_t block_shift,
                                                             uint32_t block_mask) {
    uint32_t kv_end =
        (causal != 0u) ? (kv_len_before + local_t + 1u) : (kv_len_before + seq_len);
    uint32_t kv_start =
        (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;
    velri_paged_key_iter it;
    it.block_table = block_table;
    it.start = kv_start;
    it.len = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    it.block_shift = block_shift;
    it.block_mask = block_mask;
    return it;
}

static inline uint32_t velri_paged_key_index(velri_paged_key_iter it, uint32_t i) {
    uint32_t pos = it.start + i;
    uint32_t blk = it.block_table[pos >> it.block_shift];
    return (blk << it.block_shift) | (pos & it.block_mask);
}

static inline velri_paged_key_iter velri_paged_key_sub_range(velri_paged_key_iter it,
                                                             uint32_t offset, uint32_t sub_len) {
    velri_paged_key_iter s = it;
    s.start = it.start + offset;
    s.len = sub_len;
    return s;
}

#endif /* VELRI_CPU_KERNELS_COMMON_H */
