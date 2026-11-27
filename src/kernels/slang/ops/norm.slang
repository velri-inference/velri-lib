// Shared RMSNorm, Fused Residual+RMSNorm, and LayerNorm math for CPU.
// Reuses common/numeric.slang (IElement) across all dtypes.
module norm;

import numeric;

void rmsnorm_apply_row_cpu<TIO : IElement, TW : IElement>(
    Ptr<TIO.Storage, Access.Read> src,
    Ptr<TW.Storage, Access.Read> weight, uint has_weight,
    Ptr<TIO.Storage> dst,
    uint dim, float inv_rms, uint unit_offset)
{
    if (has_weight != 0u) {
        if (unit_offset != 0u) {
            for (uint d = 0u; d < dim; ++d) {
                float v = TIO::toF32(src[d]) * inv_rms * (1.0f + TW::toF32(weight[d]));
                dst[d] = TIO::fromF32(v);
            }
        } else {
            for (uint d = 0u; d < dim; ++d) {
                float v = TIO::toF32(src[d]) * inv_rms * TW::toF32(weight[d]);
                dst[d] = TIO::fromF32(v);
            }
        }
    } else {
        for (uint d = 0u; d < dim; ++d) {
            dst[d] = TIO::fromF32(TIO::toF32(src[d]) * inv_rms);
        }
    }
}

public void rmsnorm_rows_cpu<TIO : IElement, TW : IElement>(
    Ptr<TIO.Storage, Access.Read> x, uint x_stride,
    Ptr<TW.Storage, Access.Read> weight, uint has_weight,
    Ptr<TIO.Storage> y, uint y_stride,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<TIO.Storage, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
        Ptr<TIO.Storage> yr = y + uint64_t(r) * uint64_t(y_stride);
        float sum_sq = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float v = TIO::toF32(xr[d]);
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / sqrt(sum_sq * inv_dim + eps);
        rmsnorm_apply_row_cpu<TIO, TW>(xr, weight, has_weight, yr, dim, inv_rms, unit_offset);
    }
}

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

public void layernorm_rows_cpu(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> weight, uint has_weight,
    Ptr<float, Access.Read> bias, uint has_bias,
    Ptr<float> y, uint y_stride,
    uint r0, uint r1, uint dim, float eps)
{
    float inv_dim = 1.0f / float(dim);
    for (uint r = r0; r < r1; ++r) {
        Ptr<float, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
        Ptr<float> yr = y + uint64_t(r) * uint64_t(y_stride);
        float sum = 0.0f;
        for (uint d = 0u; d < dim; ++d) sum += xr[d];
        float mean = sum * inv_dim;
        float var_sum = 0.0f;
        for (uint d = 0u; d < dim; ++d) {
            float df = xr[d] - mean;
            var_sum += df * df;
        }
        float inv_std = 1.0f / sqrt(var_sum * inv_dim + eps);
        if (has_weight != 0u && has_bias != 0u) {
            for (uint d = 0u; d < dim; ++d) yr[d] = fma((xr[d] - mean) * inv_std, weight[d], bias[d]);
        } else if (has_weight != 0u) {
            for (uint d = 0u; d < dim; ++d) yr[d] = (xr[d] - mean) * inv_std * weight[d];
        } else if (has_bias != 0u) {
            for (uint d = 0u; d < dim; ++d) yr[d] = fma(xr[d] - mean, inv_std, bias[d]);
        } else {
            for (uint d = 0u; d < dim; ++d) yr[d] = (xr[d] - mean) * inv_std;
        }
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

void quantize_hot_row_f32_i8_cpu(
    Ptr<float, Access.Read> yr, Ptr<int8_t> qr, Ptr<float> scale_out,
    uint r, uint cols, float amax)
{
    float scale, inv_scale;
    compute_sym_i8_scale(amax, scale, inv_scale);
    scale_out[r] = scale;
    if (inv_scale == 0.0f) {
        for (uint c = 0u; c < cols; ++c) {
            qr[c] = int8_t(0);
        }
    } else {
        for (uint c = 0u; c < cols; ++c) {
            qr[c] = quantize_sym_i8(yr[c], inv_scale);
        }
    }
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
