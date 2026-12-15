#ifndef VELRI_VK_EPILOGUE_GLSL
#define VELRI_VK_EPILOGUE_GLSL

/*
 * Shared Linear / BatchedMatmul epilogue helpers for Vulkan GLSL 460.
 * Depends on `vk_common.glsl` (`PtrF32RO`, `VELRI_MATH_EP_FLAG_*`).
 */

struct EpilogueParams {
    uint64_t bias;
    uint64_t x_scale;
    uint64_t w_scale;
    uint has_bias;
    uint has_x_scale;
    uint has_w_scale;
    uint has_silu_scale;
    float act_scale;
};

EpilogueParams make_epilogue_params_ex(uint64_t bias, uint64_t x_scale, uint64_t w_scale,
                                       uint flags, uint act_pad) {
    EpilogueParams ep;
    ep.bias = bias;
    ep.x_scale = x_scale;
    ep.w_scale = w_scale;
    ep.has_bias = flags & VELRI_MATH_EP_FLAG_BIAS;
    ep.has_x_scale = flags & VELRI_MATH_EP_FLAG_X_SCALE;
    ep.has_w_scale = flags & VELRI_MATH_EP_FLAG_W_SCALE;
    ep.has_silu_scale = flags & VELRI_VK_LIN_FLAG_ACT_SILU_SCALE;
    ep.act_scale = (ep.has_silu_scale != 0u) ? uintBitsToFloat(act_pad) : 1.0f;
    return ep;
}

EpilogueParams make_epilogue_params(uint64_t bias, uint64_t x_scale, uint64_t w_scale, uint flags) {
    return make_epilogue_params_ex(bias, x_scale, w_scale, flags, 0u);
}

float ep_apply_bias(float acc, uint col, EpilogueParams ep) {
    if (ep.has_bias != 0u) {
        acc += PtrF32RO(ep.bias).v[col];
    }
    return acc;
}

float ep_apply_quant_scale(float acc, uint row, uint col, EpilogueParams ep) {
    float s = 1.0f;
    if (ep.has_w_scale != 0u) {
        s *= PtrF32RO(ep.w_scale).v[col];
    }
    if (ep.has_x_scale != 0u) {
        acc *= (s * PtrF32RO(ep.x_scale).v[row]);
    } else {
        acc *= s;
    }
    return ep_apply_bias(acc, col, ep);
}

#ifdef VELRI_VK_ACTIVATIONS_GLSL
float ep_post_f32(float v, EpilogueParams ep) {
    return (ep.has_silu_scale != 0u) ? act_silu(v * ep.act_scale) : v;
}

vec4 ep_post_vec4(vec4 v, EpilogueParams ep) {
    if (ep.has_silu_scale != 0u) {
        vec4 sv = v * ep.act_scale;
        return vec4(act_silu(sv.x), act_silu(sv.y), act_silu(sv.z), act_silu(sv.w));
    }
    return v;
}
#endif

#endif /* VELRI_VK_EPILOGUE_GLSL */
