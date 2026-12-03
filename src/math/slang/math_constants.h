#ifndef VELRI_MATH_CONSTANTS_H
#define VELRI_MATH_CONSTANTS_H

/* Single source of truth for cross-language (C23 <-> Slang) math ABI constants. */

/* Epilogue bitflags for Linear & BatchedMatmul. */
#define VELRI_MATH_EP_FLAG_BIAS    (1u << 0u)
#define VELRI_MATH_EP_FLAG_X_SCALE (1u << 1u)
#define VELRI_MATH_EP_FLAG_W_SCALE (1u << 2u)

/* FWHT sign-vector modes and maximum Kronecker odd factor. */
#define VELRI_MATH_FWHT_SUH_NONE   0u
#define VELRI_MATH_FWHT_SUH_F32    1u
#define VELRI_MATH_FWHT_SUH_F16    2u
#define VELRI_MATH_FWHT_MAX_ODD_Q  512u

/* Finite -ffast-math safe negative-infinity sentinel and cutoff for softmax/attention. */
#define VELRI_MATH_NEG_INF_SENTINEL (-3.4028234e38f)
#define VELRI_MATH_NEG_INF_CUTOFF   (-3.4e38f)

/* Attention fast-path head dimension ceiling (shared across C dispatch and Slang kernels). */
#define VELRI_MATH_ATTN_FAST_HEAD_DIM 256u

#endif /* VELRI_MATH_CONSTANTS_H */
