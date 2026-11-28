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

float rmsnorm_apply_amax_f32_cpu(
    Ptr<float, Access.Read> src,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> dst,
    uint dim, float inv_rms, uint unit_offset)
{
    float amax = 0.0f;
    bool inplace = (Ptr<float, Access.Read>(dst) == src);
    if (has_weight != 0u) {
        if (unit_offset != 0u) {
            if (inplace) {
                for (uint d = 0u; d < dim; ++d) {
                    float v = dst[d] * inv_rms * (1.0f + weight[d]);
                    dst[d] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            } else {
                for (uint d = 0u; d < dim; ++d) {
                    float v = src[d] * inv_rms * (1.0f + weight[d]);
                    dst[d] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            }
        } else {
            if (inplace) {
                for (uint d = 0u; d < dim; ++d) {
                    float v = dst[d] * inv_rms * weight[d];
                    dst[d] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            } else {
                for (uint d = 0u; d < dim; ++d) {
                    float v = src[d] * inv_rms * weight[d];
                    dst[d] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            }
        }
    } else {
        if (inplace) {
            for (uint d = 0u; d < dim; ++d) {
                float v = dst[d] * inv_rms;
                dst[d] = v;
                float a = abs(v);
                amax = select(a > amax, a, amax);
            }
        } else {
            for (uint d = 0u; d < dim; ++d) {
                float v = src[d] * inv_rms;
                dst[d] = v;
                float a = abs(v);
                amax = select(a > amax, a, amax);
            }
        }
    }
    return amax;
}

public void rms_quant_rows_cpu(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride,
    Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        Ptr<int8_t> qr = x_i8 + uint64_t(r) * uint64_t(xi8_stride);
        float sum_sq = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float v = xr[d];
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrt(sum_sq * inv_dim + eps);
        float amax = rmsnorm_apply_amax_f32_cpu(xr, weight, has_weight, yr, dim, inv_rms, unit_offset);
        quantize_hot_row_f32_i8_cpu(Ptr<float, Access.Read>(yr), qr, scale_out, r, dim, amax);
    }
}

public void add_rms_quant_rows_cpu(
    Ptr<float> residual_inout, uint r_stride,
    Ptr<float, Access.Read> delta, uint d_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float> y, uint y_stride,
    Ptr<int8_t> x_i8, uint xi8_stride,
    Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float> rr = residual_inout + uint64_t(r) * uint64_t(r_stride);
        Ptr<float, Access.Read> dr = delta + uint64_t(r) * uint64_t(d_stride);
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        Ptr<int8_t> qr = x_i8 + uint64_t(r) * uint64_t(xi8_stride);
        float sum_sq = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float s = rr[d] + dr[d];
            rr[d] = s;
            sum_sq += s * s;
        }
        float inv_rms = 1.0f / sqrt(sum_sq * inv_dim + eps);
        float amax = rmsnorm_apply_amax_f32_cpu(
            Ptr<float, Access.Read>(rr), weight, has_weight, yr, dim, inv_rms, unit_offset);
        quantize_hot_row_f32_i8_cpu(Ptr<float, Access.Read>(yr), qr, scale_out, r, dim, amax);
    }
}

public void gated_mlp_cpu<A : IActivation>(
    Ptr<float, Access.Read> gate,
    Ptr<float, Access.Read> up,
    Ptr<float> y,
    uint i0, uint i1, float clamp_limit)
{
    bool inplace_gate = (Ptr<float, Access.Read>(y) == gate);
    if (clamp_limit > 0.0f) {
        if (inplace_gate) {
            for (uint i = i0; i < i1; ++i) {
                float g = apply_symmetric_clamp(y[i], clamp_limit);
                float u = apply_symmetric_clamp(up[i], clamp_limit);
                y[i] = A::apply(g) * u;
            }
        } else {
            for (uint i = i0; i < i1; ++i) {
                float g = apply_symmetric_clamp(gate[i], clamp_limit);
                float u = apply_symmetric_clamp(up[i], clamp_limit);
                y[i] = A::apply(g) * u;
            }
        }
    } else {
        if (inplace_gate) {
            for (uint i = i0; i < i1; ++i) {
                y[i] = A::apply(y[i]) * up[i];
            }
        } else {
            for (uint i = i0; i < i1; ++i) {
                y[i] = A::apply(gate[i]) * up[i];
            }
        }
    }
}

public void gated_silu_quant_rows_cpu(
    Ptr<float, Access.Read> gate,
    Ptr<float, Access.Read> up,
    Ptr<float> y,
    Ptr<int8_t> x_i8, uint xi8_stride,
    Ptr<float> scale_out,
    uint r0, uint r1, uint cols, float clamp_limit)
{
    bool inplace_gate = (Ptr<float, Access.Read>(y) == gate);
    for (uint r = r0; r < r1; ++r) {
        uint64_t row_off = uint64_t(r) * uint64_t(cols);
        Ptr<float, Access.Read> gr = gate + row_off;
        Ptr<float, Access.Read> ur = up + row_off;
        Ptr<float> yr = y + row_off;
        Ptr<int8_t> qr = x_i8 + uint64_t(r) * uint64_t(xi8_stride);
        float amax = 0.0f;
        if (clamp_limit > 0.0f) {
            if (inplace_gate) {
                for (uint c = 0u; c < cols; ++c) {
                    float g = apply_symmetric_clamp(yr[c], clamp_limit);
                    float u = apply_symmetric_clamp(ur[c], clamp_limit);
                    float v = ActSiLU::apply(g) * u;
                    yr[c] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            } else {
                for (uint c = 0u; c < cols; ++c) {
                    float g = apply_symmetric_clamp(gr[c], clamp_limit);
                    float u = apply_symmetric_clamp(ur[c], clamp_limit);
                    float v = ActSiLU::apply(g) * u;
                    yr[c] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            }
        } else {
            if (inplace_gate) {
                for (uint c = 0u; c < cols; ++c) {
                    float v = ActSiLU::apply(yr[c]) * ur[c];
                    yr[c] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            } else {
                for (uint c = 0u; c < cols; ++c) {
                    float v = ActSiLU::apply(gr[c]) * ur[c];
                    yr[c] = v;
                    float a = abs(v);
                    amax = select(a > amax, a, amax);
                }
            }
        }
        quantize_hot_row_f32_i8_cpu(Ptr<float, Access.Read>(yr), qr, scale_out, r, cols, amax);
    }
}
