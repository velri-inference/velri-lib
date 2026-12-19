#ifndef VELRI_LIB_TYPES_H
#define VELRI_LIB_TYPES_H

#include <stddef.h>
#include <stdint.h>

/*
 * Portable C23 primitive types and backend-agnostic enums for Velri-lib.
 *
 * Explicit 16-bit floating-point storage representations:
 *   - velri_fp16: IEEE-754 binary16 (1 sign, 5 exponent, 10 fraction bits)
 *   - velri_bf16: Brain Float 16    (1 sign, 8 exponent,  7 fraction bits)
 */
typedef uint16_t velri_fp16;
typedef uint16_t velri_bf16;

typedef enum {
    VELRI_OK = 0,
    VELRI_ERR_INVALID = 1,
    VELRI_ERR_OVERFLOW = 2,
    VELRI_ERR_UNSUPPORTED = 3,
    VELRI_ERR_NOMEM = 4,
    VELRI_ERR_CANCELLED = 5,
    VELRI_ERR_EXEC = 6,
    VELRI_ERR_BUSY = 7,
    VELRI_ERR_NOT_FOUND = 8,
    VELRI_ERR_IO = 9
} velri_status;

typedef enum {
    VELRI_DTYPE_F32 = 0,
    VELRI_DTYPE_F64 = 1,
    VELRI_DTYPE_F16 = 2,
    VELRI_DTYPE_BF16 = 3,
    VELRI_DTYPE_I8 = 4,
    VELRI_DTYPE_I32 = 5,
    VELRI_DTYPE_U8 = 6
} velri_dtype;

typedef enum {
    VELRI_ROPE_HALF = 0,
    VELRI_ROPE_INTERLEAVED = 1
} velri_rope_mode;

typedef enum {
    VELRI_ACT_SILU = 0,
    VELRI_ACT_GELU_TANH = 1,
    VELRI_ACT_RELU2 = 2,
    VELRI_ACT_IDENTITY = 3,
    VELRI_ACT_GELU_EXACT = 4,
    VELRI_ACT_RELU = 5,
    VELRI_ACT_SIGMOID = 6,
    VELRI_ACT_SOFTPLUS = 7,
    VELRI_ACT_SIGNED_SQRT = 8,
    VELRI_ACT_EXP = 9
} velri_act_kind;

typedef enum {
    VELRI_TOPK_ACT_NONE = 0,
    VELRI_TOPK_ACT_SOFTMAX = 1,
    VELRI_TOPK_ACT_SIGMOID = 2
} velri_topk_act;

typedef enum {
    VELRI_AXIS_SUM_D = 0,
    VELRI_AXIS_MEAN_G = 1,
    VELRI_AXIS_BCAST_MUL = 2,
    VELRI_AXIS_BCAST_ADD = 3,
    VELRI_AXIS_REPEAT_G = 4
} velri_axis_op_kind;

/*
 * Typed Linear operation descriptor:
 *   Y[rows, M] = X[rows, K] * W[M, K]^T + bias[M] (or scaled W8A8 form).
 */
typedef struct {
    velri_dtype x_dtype;
    velri_dtype w_dtype;
    velri_dtype y_dtype;
    bool has_x_scale; /* Per-row float scale[rows] (for W8A8 -> F32) */
    bool has_w_scale; /* Per-output float scale[M] (for W8A8 -> F32) */
} velri_linear_desc;

static inline velri_linear_desc velri_desc_f32(void) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_F32, .w_dtype = VELRI_DTYPE_F32, .y_dtype = VELRI_DTYPE_F32};
}
static inline velri_linear_desc velri_desc_f64(void) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_F64, .w_dtype = VELRI_DTYPE_F64, .y_dtype = VELRI_DTYPE_F64};
}
static inline velri_linear_desc velri_desc_f16(velri_dtype y_dtype) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_F16, .w_dtype = VELRI_DTYPE_F16, .y_dtype = y_dtype};
}
static inline velri_linear_desc velri_desc_bf16(velri_dtype y_dtype) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_BF16, .w_dtype = VELRI_DTYPE_BF16, .y_dtype = y_dtype};
}
static inline velri_linear_desc velri_desc_f32x_f16w(void) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_F32, .w_dtype = VELRI_DTYPE_F16, .y_dtype = VELRI_DTYPE_F32};
}
static inline velri_linear_desc velri_desc_f32x_bf16w(void) {
    return (velri_linear_desc){.x_dtype = VELRI_DTYPE_F32, .w_dtype = VELRI_DTYPE_BF16, .y_dtype = VELRI_DTYPE_F32};
}
static inline velri_linear_desc velri_desc_w8a8_f32(void) {
    return (velri_linear_desc){
        .x_dtype = VELRI_DTYPE_I8,
        .w_dtype = VELRI_DTYPE_I8,
        .y_dtype = VELRI_DTYPE_F32,
        .has_x_scale = true,
        .has_w_scale = true,
    };
}

enum {
    VELRI_OP_MAX_INPUTS = 6,
    VELRI_OP_MAX_OUTPUTS = 4,
    VELRI_REGION_MAX_INPUTS = 16,
    VELRI_REGION_MAX_OUTPUTS = 4
};

/* Query element storage size in bytes (returns 0 for unknown enum values). */
size_t velri_dtype_bytes(velri_dtype dtype);

/* Query required natural alignment in bytes for a dtype. */
size_t velri_dtype_align(velri_dtype dtype);

#endif /* VELRI_LIB_TYPES_H */
