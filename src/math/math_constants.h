#ifndef VELRI_MATH_CONSTANTS_H
#define VELRI_MATH_CONSTANTS_H

/* Single source of truth for cross-language (C23 / GLSL 460 / Slang) math constants.
 * Preprocessor #define macros only (u/f suffixes, zero C typedefs). */

/* Epilogue bitflags for Linear & BatchedMatmul. */
#define VELRI_MATH_EP_FLAG_BIAS    (1u << 0u)
#define VELRI_MATH_EP_FLAG_X_SCALE (1u << 1u)
#define VELRI_MATH_EP_FLAG_W_SCALE (1u << 2u)

/* FWHT sign-vector modes and maximum Kronecker odd factor. */
#define VELRI_MATH_FWHT_SUH_NONE   0u
#define VELRI_MATH_FWHT_SUH_F32    1u
#define VELRI_MATH_FWHT_SUH_F16    2u
#define VELRI_MATH_FWHT_MAX_ODD_Q  512u

/* Finite negative-infinity sentinel and cutoff for softmax/attention. */
#define VELRI_MATH_NEG_INF_SENTINEL (-3.4028234e38f)
#define VELRI_MATH_NEG_INF_CUTOFF   (-3.4e38f)

/* Attention head-dimension tiers (fast partition-parallel vs. wide path). */
#define VELRI_MATH_ATTN_FAST_HEAD_DIM 256u
#define VELRI_MATH_ATTN_MAX_HEAD_DIM  2048u

/* Symmetric per-row INT8 quantization constants. */
#define VELRI_MATH_SYM_I8_EPS       1.0e-35f
#define VELRI_MATH_SYM_I8_MIN_SCALE 1.17549435e-38f
#define VELRI_MATH_SYM_I8_MAX_Q     127.0f

/* Elementary math & minimax polynomial constants. */
#define VELRI_MATH_LOG2E     1.4426950408889634f
#define VELRI_MATH_INV_SQRT2 0.7071067811865475f

/* Degree-5 minimax approximation of 2^f on [-0.5, 0.5]. */
#define VELRI_MATH_EXP2_C0 0.0018775767f
#define VELRI_MATH_EXP2_C1 0.0096181291f
#define VELRI_MATH_EXP2_C2 0.0555041087f
#define VELRI_MATH_EXP2_C3 0.2402265070f
#define VELRI_MATH_EXP2_C4 0.6931471806f
#define VELRI_MATH_EXP2_C5 1.0f

/* Activation flush thresholds and polynomial coefficients. */
#define VELRI_MATH_SILU_FLUSH_LO (-87.0f)
#define VELRI_MATH_GELU_TANH_K   (-2.30220781f)
#define VELRI_MATH_GELU_TANH_C   0.044715f
#define VELRI_MATH_GELU_FLUSH_LO (-10.5f)
#define VELRI_MATH_GELU_FLUSH_HI 10.5f

/* Abramowitz-Stegun 7.1.26 erf approximation coefficients. */
#define VELRI_MATH_ERF_P  0.3275911f
#define VELRI_MATH_ERF_A1 0.254829592f
#define VELRI_MATH_ERF_A2 (-0.284496736f)
#define VELRI_MATH_ERF_A3 1.421413741f
#define VELRI_MATH_ERF_A4 (-1.453152027f)
#define VELRI_MATH_ERF_A5 1.061405429f

#endif /* VELRI_MATH_CONSTANTS_H */
