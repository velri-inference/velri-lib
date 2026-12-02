// Optional CPU batch-lowering fusion kernels (Add+RMSNorm, RMSNorm+Quant, GatedAct+Quant).
// Pure MatOp execution does not depend on this file; dispatch falls back cleanly if not fused.
module batch_fusion;

import numeric;
import activations;
import norm;
import elementwise;

public void fused_add_rmsnorm_rows_cpu(
    Ptr<float> residual_inout, uint r_stride,
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float> rr = residual_inout + uint64_t(r) * uint64_t(r_stride);
        Ptr<float, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        float sum_sq = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float s = rr[d] + xr[d];
            rr[d] = s;
            sum_sq += s * s;
        }
        float inv_rms = 1.0f / sqrt(sum_sq * inv_dim + eps);
        rmsnorm_apply_row_cpu<ElemF32, ElemF32>(
            Ptr<float, Access.Read>(rr), weight, has_weight, yr, dim, inv_rms, unit_offset);
    }
}

float rmsnorm_apply_amax_impl<let HAS_W : bool, let UNIT_OFF : bool, let INPLACE : bool>(
    Ptr<float, Access.Read> src, Ptr<float, Access.Read> weight, Ptr<float> dst,
    uint dim, float inv_rms)
{
    float amax = 0.0f;
    for (uint d = 0u; d < dim; ++d) {
        float v = (INPLACE ? dst[d] : src[d]) * inv_rms;
        if (HAS_W) v *= UNIT_OFF ? (1.0f + weight[d]) : weight[d];
        dst[d] = v;
        float a = abs(v);
        amax = select(a > amax, a, amax);
    }
    return amax;
}

float rmsnorm_apply_amax_w<let HAS_W : bool, let UNIT_OFF : bool>(
    Ptr<float, Access.Read> src, Ptr<float, Access.Read> weight, Ptr<float> dst,
    uint dim, float inv_rms, bool inplace)
{
    return inplace
        ? rmsnorm_apply_amax_impl<HAS_W, UNIT_OFF, true>(src, weight, dst, dim, inv_rms)
        : rmsnorm_apply_amax_impl<HAS_W, UNIT_OFF, false>(src, weight, dst, dim, inv_rms);
}

float rmsnorm_apply_amax_f32_cpu(
    Ptr<float, Access.Read> src, Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> dst, uint dim, float inv_rms, uint unit_offset)
{
    bool inplace = (Ptr<float, Access.Read>(dst) == src);
    if (has_weight == 0u) return rmsnorm_apply_amax_w<false, false>(src, weight, dst, dim, inv_rms, inplace);
    if (unit_offset != 0u) return rmsnorm_apply_amax_w<true, true>(src, weight, dst, dim, inv_rms, inplace);
    return rmsnorm_apply_amax_w<true, false>(src, weight, dst, dim, inv_rms, inplace);
}

void rms_quant_rows_impl<let WITH_ADD : bool>(
    Ptr<float> res_mut, Ptr<float, Access.Read> x_ro, uint x_stride,
    Ptr<float, Access.Read> delta, uint d_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        Ptr<int8_t> qr = x_i8 + uint64_t(r) * uint64_t(xi8_stride);
        Ptr<float, Access.Read> src = x_ro;
        float sum_sq = 0.0f;
        if (WITH_ADD) {
            Ptr<float> rr = res_mut + uint64_t(r) * uint64_t(x_stride);
            Ptr<float, Access.Read> dr = delta + uint64_t(r) * uint64_t(d_stride);
            for (uint d = 0u; d < dim; ++d) {
                float s = rr[d] + dr[d];
                rr[d] = s;
                sum_sq += s * s;
            }
            src = Ptr<float, Access.Read>(rr);
        } else {
            src = x_ro + uint64_t(r) * uint64_t(x_stride);
            for (uint d = 0u; d < dim; ++d) {
                float v = src[d];
                sum_sq += v * v;
            }
        }
        float inv_rms = 1.0f / sqrt(sum_sq * inv_dim + eps);
        float amax = rmsnorm_apply_amax_f32_cpu(src, weight, has_weight, yr, dim, inv_rms, unit_offset);
        quantize_hot_row_f32_i8_cpu(Ptr<float, Access.Read>(yr), qr, scale_out, r, dim, amax);
    }
}

public void rms_quant_rows_cpu(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rms_quant_rows_impl<false>(y, x, x_stride, x, 0u, weight, has_weight, y, y_stride,
                               x_i8, xi8_stride, scale_out, r0, r1, dim, eps, unit_offset);
}

public void add_rms_quant_rows_cpu(
    Ptr<float> residual_inout, uint r_stride,
    Ptr<float, Access.Read> delta, uint d_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rms_quant_rows_impl<true>(residual_inout, delta, r_stride, delta, d_stride, weight, has_weight,
                              y, y_stride, x_i8, xi8_stride, scale_out, r0, r1, dim, eps, unit_offset);
}

float layernorm_apply_amax_impl<let HAS_W : bool, let HAS_B : bool, let INPLACE : bool>(
    Ptr<float, Access.Read> xr, Ptr<float, Access.Read> weight, Ptr<float, Access.Read> bias,
    Ptr<float> yr, uint dim, float mean, float inv_std)
{
    float amax = 0.0f;
    for (uint d = 0u; d < dim; ++d) {
        float c = (INPLACE ? yr[d] : xr[d]) - mean;
        float v = 0.0f;
        if (HAS_W && HAS_B) v = fma(c * inv_std, weight[d], bias[d]);
        else if (HAS_W)     v = c * inv_std * weight[d];
        else if (HAS_B)     v = fma(c, inv_std, bias[d]);
        else                v = c * inv_std;
        yr[d] = v;
        float a = abs(v);
        amax = select(a > amax, a, amax);
    }
    return amax;
}

void layernorm_quant_rows_impl<let INPLACE : bool>(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float, Access.Read> bias, uint has_bias,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        Ptr<int8_t> qr = x_i8 + uint64_t(r) * uint64_t(xi8_stride);
        float sum = 0.0f;
        for (uint d = 0u; d < dim; ++d) sum += INPLACE ? yr[d] : xr[d];
        float mean = sum * inv_dim;
        float var_sum = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float df = (INPLACE ? yr[d] : xr[d]) - mean;
            var_sum += df * df;
        }
        float inv_std = 1.0f / sqrt(var_sum * inv_dim + eps);
        float amax = 0.0f;
        if (has_weight != 0u && has_bias != 0u)
            amax = layernorm_apply_amax_impl<true, true, INPLACE>(xr, weight, bias, yr, dim, mean, inv_std);
        else if (has_weight != 0u)
            amax = layernorm_apply_amax_impl<true, false, INPLACE>(xr, weight, bias, yr, dim, mean, inv_std);
        else if (has_bias != 0u)
            amax = layernorm_apply_amax_impl<false, true, INPLACE>(xr, weight, bias, yr, dim, mean, inv_std);
        else
            amax = layernorm_apply_amax_impl<false, false, INPLACE>(xr, weight, bias, yr, dim, mean, inv_std);
        quantize_hot_row_f32_i8_cpu(Ptr<float, Access.Read>(yr), qr, scale_out, r, dim, amax);
    }
}

public void layernorm_quant_rows_cpu(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float, Access.Read> bias, uint has_bias,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps)
{
    bool inplace = (Ptr<float, Access.Read>(y) == x && x_stride == y_stride);
    if (inplace)
        layernorm_quant_rows_impl<true>(x, x_stride, weight, has_weight, bias, has_bias,
                                        y, y_stride, x_i8, xi8_stride, scale_out, r0, r1, dim, eps);
    else
        layernorm_quant_rows_impl<false>(x, x_stride, weight, has_weight, bias, has_bias,
                                         y, y_stride, x_i8, xi8_stride, scale_out, r0, r1, dim, eps);
}

float gated_act_range_impl<A : IActivation, let CLAMP : bool, let INPLACE : bool, let TRACK_AMAX : bool>(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up,
    Ptr<float> y, Ptr<float> up_clamped_out, uint i0, uint i1, float clamp_limit)
{
    float amax = 0.0f;
    for (uint i = i0; i < i1; ++i) {
        float g = INPLACE ? y[i] : gate[i];
        float u = up[i];
        if (CLAMP) {
            g = apply_symmetric_clamp(g, clamp_limit);
            u = apply_symmetric_clamp(u, clamp_limit);
            up_clamped_out[i] = u;
        }
        float v = A::apply(g) * u;
        y[i] = v;
        if (TRACK_AMAX) {
            float a = abs(v);
            amax = select(a > amax, a, amax);
        }
    }
    return amax;
}

float gated_act_range<A : IActivation, let TRACK_AMAX : bool>(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up,
    Ptr<float> y, Ptr<float> up_clamped_out, uint i0, uint i1, float clamp_limit, bool inplace)
{
    if (clamp_limit > 0.0f) {
        return inplace
            ? gated_act_range_impl<A, true, true, TRACK_AMAX>(gate, up, y, up_clamped_out, i0, i1, clamp_limit)
            : gated_act_range_impl<A, true, false, TRACK_AMAX>(gate, up, y, up_clamped_out, i0, i1, clamp_limit);
    }
    return inplace
        ? gated_act_range_impl<A, false, true, TRACK_AMAX>(gate, up, y, up_clamped_out, i0, i1, clamp_limit)
        : gated_act_range_impl<A, false, false, TRACK_AMAX>(gate, up, y, up_clamped_out, i0, i1, clamp_limit);
}

public void gated_mlp_cpu<A : IActivation>(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up,
    Ptr<float> y, Ptr<float> up_clamped_out, uint i0, uint i1, float clamp_limit)
{
    gated_act_range<A, false>(gate, up, y, up_clamped_out, i0, i1, clamp_limit,
                              Ptr<float, Access.Read>(y) == gate);
}

public void gated_act_quant_rows_cpu<A : IActivation>(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up,
    Ptr<float> y, Ptr<float> up_clamped_out,
    Ptr<int8_t> x_i8, uint xi8_stride, Ptr<float> scale_out,
    uint r0, uint r1, uint cols, float clamp_limit)
{
    bool inplace_gate = (Ptr<float, Access.Read>(y) == gate);
    for (uint r = r0; r < r1; ++r) {
        uint64_t row_off = uint64_t(r) * uint64_t(cols);
        Ptr<float> yr = y + row_off;
        Ptr<float> uor = (clamp_limit > 0.0f) ? (up_clamped_out + row_off) : up_clamped_out;
        float amax = gated_act_range<A, true>(
            gate + row_off, up + row_off, yr, uor, 0u, cols, clamp_limit, inplace_gate);
        quantize_hot_row_f32_i8_cpu(
            Ptr<float, Access.Read>(yr), x_i8 + uint64_t(r) * uint64_t(xi8_stride),
            scale_out, r, cols, amax);
    }
}
