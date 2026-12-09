#ifndef VELRI_VK_ACTIVATIONS_GLSL
#define VELRI_VK_ACTIVATIONS_GLSL

/*
 * Shared activation functions and minimax fast_exp2f / fast_expf for Vulkan GLSL 460.
 * Uses canonical constants from `math_constants.h` (included via `vk_common.glsl`).
 */

float fast_clampf(float x, float lo, float hi) {
    float t = (x < lo) ? lo : x;
    return (t > hi) ? hi : t;
}

float fast_exp2f(float z) {
    float zc = fast_clampf(z, -126.0f, 126.0f);
    float k = floor(zc + 0.5f);
    float f = zc - k;
    float p = fma(f, VELRI_MATH_EXP2_C0, VELRI_MATH_EXP2_C1);
    p = fma(p, f, VELRI_MATH_EXP2_C2);
    p = fma(p, f, VELRI_MATH_EXP2_C3);
    p = fma(p, f, VELRI_MATH_EXP2_C4);
    p = fma(p, f, VELRI_MATH_EXP2_C5);
    int ki = int(k);
    return p * intBitsToFloat((ki + 127) << 23);
}

float fast_expf(float x) {
    return fast_exp2f(x * VELRI_MATH_LOG2E);
}

float act_silu(float x) {
    float y = x / (1.0f + fast_exp2f(x * (-VELRI_MATH_LOG2E)));
    return (x < VELRI_MATH_SILU_FLUSH_LO) ? 0.0f : y;
}

float act_gelu_tanh(float x) {
    float a = (x * VELRI_MATH_GELU_TANH_K) * fma(VELRI_MATH_GELU_TANH_C * x, x, 1.0f);
    float y = x / (1.0f + fast_exp2f(a));
    return (x < VELRI_MATH_GELU_FLUSH_LO) ? 0.0f : y;
}

float act_gelu_exact(float x) {
    float z = abs(x) * VELRI_MATH_INV_SQRT2;
    float t = 1.0f / (1.0f + VELRI_MATH_ERF_P * z);
    float p = fma(t, VELRI_MATH_ERF_A5, VELRI_MATH_ERF_A4);
    p = fma(p, t, VELRI_MATH_ERF_A3);
    p = fma(p, t, VELRI_MATH_ERF_A2);
    p = fma(p, t, VELRI_MATH_ERF_A1);
    float erfc_z = p * t * fast_expf(-(z * z));
    float cdf = (x >= 0.0f) ? (1.0f - 0.5f * erfc_z) : (0.5f * erfc_z);
    float y = x * cdf;
    return (x < VELRI_MATH_GELU_FLUSH_LO) ? 0.0f : ((x > VELRI_MATH_GELU_FLUSH_HI) ? x : y);
}

float act_relu(float x) {
    return max(x, 0.0f);
}

float act_relu2(float x) {
    float r = max(x, 0.0f);
    return r * r;
}

float act_identity(float x) {
    return x;
}

float act_sigmoid(float x) {
    float y = 1.0f / (1.0f + fast_exp2f(x * (-VELRI_MATH_LOG2E)));
    return (x < -87.0f) ? 0.0f : ((x > 87.0f) ? 1.0f : y);
}

float act_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -88.0f) return 0.0f;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

float act_signed_sqrt(float x) {
    if (isnan(x)) return x;
    float s = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    return s * sqrt(max(abs(x), 1.0e-6f));
}

float act_exp(float x) {
    return exp(x);
}

float apply_symmetric_clamp(float x, float limit) {
    if (limit > 0.0f) {
        return fast_clampf(x, -limit, limit);
    }
    return x;
}

vec4 apply_symmetric_clamp4(vec4 v, float lim) {
    if (lim > 0.0f) {
        vec4 lo = vec4(-lim);
        vec4 hi = vec4(lim);
        vec4 t = mix(v, lo, lessThan(v, lo));
        return mix(t, hi, greaterThan(t, hi));
    }
    return v;
}

float act_apply_by_kind(float x, uint kind) {
    if (kind == 0u) return act_silu(x);
    if (kind == 1u) return act_gelu_tanh(x);
    if (kind == 2u) return act_relu2(x);
    if (kind == 3u) return act_identity(x);
    if (kind == 4u) return act_gelu_exact(x);
    if (kind == 5u) return act_relu(x);
    if (kind == 6u) return act_sigmoid(x);
    if (kind == 7u) return act_softplus(x);
    if (kind == 8u) return act_signed_sqrt(x);
    if (kind == 9u) return act_exp(x);
    return x;
}

vec4 act_apply_by_kind4(vec4 v, uint kind) {
    if (kind == 0u) return vec4(act_silu(v.x), act_silu(v.y), act_silu(v.z), act_silu(v.w));
    if (kind == 1u) return vec4(act_gelu_tanh(v.x), act_gelu_tanh(v.y), act_gelu_tanh(v.z), act_gelu_tanh(v.w));
    if (kind == 6u) return vec4(act_sigmoid(v.x), act_sigmoid(v.y), act_sigmoid(v.z), act_sigmoid(v.w));
    return vec4(act_apply_by_kind(v.x, kind), act_apply_by_kind(v.y, kind),
                act_apply_by_kind(v.z, kind), act_apply_by_kind(v.w, kind));
}

#endif /* VELRI_VK_ACTIVATIONS_GLSL */
