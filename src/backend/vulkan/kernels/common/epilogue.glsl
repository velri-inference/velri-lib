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
};

EpilogueParams make_epilogue_params(uint64_t bias, uint64_t x_scale, uint64_t w_scale, uint flags) {
    EpilogueParams ep;
    ep.bias = bias;
    ep.x_scale = x_scale;
    ep.w_scale = w_scale;
    ep.has_bias = flags & VELRI_MATH_EP_FLAG_BIAS;
    ep.has_x_scale = flags & VELRI_MATH_EP_FLAG_X_SCALE;
    ep.has_w_scale = flags & VELRI_MATH_EP_FLAG_W_SCALE;
    return ep;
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

#endif /* VELRI_VK_EPILOGUE_GLSL */
