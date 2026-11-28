// Optional Vulkan batch-lowering fusion shaders (Add+RMS, GatedAct, RMS+Quant, Add+RMS+Quant, GatedSiLU+Quant).
// Pure MatOp execution does not depend on this file; dispatch falls back cleanly if not fused.
import numeric;
import activations;
import reductions;
import vk_common;
import norm;

struct FusedAddRmsNormArgs {
    Ptr<float> residual_inout;
    Ptr<float, Access.Read> x;
    Ptr<float, Access.Read> w;
    Ptr<float> y;
    uint rows;
    uint dim;
    uint r_stride;
    uint x_stride;
    uint y_stride;
    float eps;
    uint has_weight;
    uint unit_offset;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_fused_add_rmsnorm_f32(uniform FusedAddRmsNormArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.x;
    if (row >= a.rows) return;
    Ptr<float> rr = a.residual_inout + uint64_t(row) * uint64_t(a.r_stride);
    Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    Ptr<float> yr = a.y + uint64_t(row) * uint64_t(a.y_stride);
    rmsnorm_gpu_impl<ElemF32, ElemF32, VecIOF32, VecIOF32, true>(
        rr, xr, a.w, yr, a.dim, a.eps, a.has_weight, a.unit_offset, gtid.x);
}

struct GatedMlpArgs {
    Ptr<float, Access.Read> gate;
    Ptr<float, Access.Read> up;
    Ptr<float> y;
    uint count;
    float clamp_limit;
};

void gated_mlp_gpu_impl<A : IActivation>(GatedMlpArgs a, uint tid) {
    uint base = tid << 2u;
    if (base + 4u <= a.count && is_ptr_aligned16(a.gate) &&
        is_ptr_aligned16(a.up) && is_ptr_aligned16(a.y)) {
        float4 g = apply_symmetric_clamp4(load_a16(Ptr<float4, Access.Read>(a.gate) + tid), a.clamp_limit);
        float4 u = apply_symmetric_clamp4(load_a16(Ptr<float4, Access.Read>(a.up) + tid), a.clamp_limit);
        store_a16(Ptr<float4>(a.y) + tid, apply_act4<A>(g) * u);
    } else {
        uint end = min(base + 4u, a.count);
        for (uint i = base; i < end; ++i) {
            float g = apply_symmetric_clamp(a.gate[i], a.clamp_limit);
            float u = apply_symmetric_clamp(a.up[i], a.clamp_limit);
            a.y[i] = A::apply(g) * u;
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gated_silu_f32(uniform GatedMlpArgs a, uint3 tid : SV_DispatchThreadID) {
    gated_mlp_gpu_impl<ActSiLU>(a, tid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gated_gelu_f32(uniform GatedMlpArgs a, uint3 tid : SV_DispatchThreadID) {
    gated_mlp_gpu_impl<ActGeluTanh>(a, tid.x);
}

struct RmsQuantArgs {
    Ptr<float, Access.Read> x;
    Ptr<float4, Access.Read> weight;
    Ptr<float> normalized;
    Ptr<int8_t> quantized;
    Ptr<float> scale;
    uint rows;
    uint dim;
    uint x_stride;
    uint y_stride;
    uint xi8_stride;
    float eps;
    uint pad;
};

void rms_quant_core<let HAS_RESIDUAL : bool>(
    Ptr<float> residual, Ptr<float, Access.Read> x_or_delta, Ptr<float4, Access.Read> weight,
    Ptr<float> normalized, Ptr<int8_t> quantized, Ptr<float> scale_out,
    uint rows, uint dim, uint x_stride, uint y_stride, uint xi8_stride, float eps,
    uint3 gtid, uint3 gid)
{
    uint row = gid.x;
    if (row >= rows) return;
    uint tid = gtid.x, count = dim >> 2u;
    Ptr<float4> rr = HAS_RESIDUAL ? Ptr<float4>(residual + uint64_t(row) * uint64_t(dim)) : Ptr<float4>(normalized);
    Ptr<float4, Access.Read> xr = Ptr<float4, Access.Read>(x_or_delta + uint64_t(row) * uint64_t(x_stride));
    Ptr<float4> yr = Ptr<float4>(normalized + uint64_t(row) * uint64_t(y_stride));
    Ptr<uint> qr = Ptr<uint>(quantized + uint64_t(row) * uint64_t(xi8_stride));
    float4 values[2], weights[2];
    float energy = 0.0f;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < count) {
            float4 v = load_a16(xr + i);
            if (HAS_RESIDUAL) {
                v = load_a16(Ptr<float4, Access.Read>(rr) + i) + v;
                store_a16(rr + i, v);
            }
            values[j] = v;
            // Standalone RMS adds +0 to gamma when unit_offset is disabled, mapping -0 to +0.
            float4 w = load_a16(weight + i);
            weights[j] = select(w == float4(0.0f), float4(0.0f), w);
            energy += dot(v, v);
        }
    }
    float inv_rms = rsqrt(wg_reduce_sum(energy, tid, kRowWgSize) / float(dim) + eps);
    float peak = 0.0f;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < count) {
            values[j] *= inv_rms * weights[j];
            store_a16(yr + i, values[j]);
            float4 v = abs(values[j]);
            peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    float scale, inv_scale;
    compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kRowWgSize), scale, inv_scale);
    if (tid == 0u) scale_out[row] = scale;
    [ForceUnroll] for (uint j = 0u; j < 2u; ++j) {
        uint i = tid + j * kRowWgSize;
        if (i < count) qr[i] = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(values[j] * inv_scale);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rms_quant(uniform RmsQuantArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    rms_quant_core<false>(a.normalized, a.x, a.weight, a.normalized, a.quantized, a.scale,
                          a.rows, a.dim, a.x_stride, a.y_stride, a.xi8_stride, a.eps, gtid, gid);
}

struct AddRmsQuantArgs {
    Ptr<float> residual;
    Ptr<float, Access.Read> delta;
    Ptr<float4, Access.Read> weight;
    Ptr<float> normalized;
    Ptr<int8_t> quantized;
    Ptr<float> scale;
    uint rows;
    uint dim;
    uint y_stride;
    uint xi8_stride;
    float eps;
    uint pad;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_add_rms_quant(uniform AddRmsQuantArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    rms_quant_core<true>(a.residual, a.delta, a.weight, a.normalized, a.quantized, a.scale,
                         a.rows, a.dim, a.dim, a.y_stride, a.xi8_stride, a.eps, gtid, gid);
}

struct GatedSiluQuantArgs {
    Ptr<float, Access.Read> gate;
    Ptr<float, Access.Read> up;
    Ptr<float> y;
    Ptr<int8_t> x_i8;
    Ptr<float> scale_out;
    uint rows;
    uint k;
    uint xi8_stride;
    float clamp_limit;
    uint pad;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gated_silu_quant(uniform GatedSiluQuantArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.x;
    if (row >= a.rows) return;
    uint tid = gtid.x;
    uint n4 = a.k >> 2u;
    uint64_t row_off = uint64_t(row) * uint64_t(a.k);
    Ptr<float4, Access.Read> gr = Ptr<float4, Access.Read>(a.gate + row_off);
    Ptr<float4, Access.Read> ur = Ptr<float4, Access.Read>(a.up + row_off);
    Ptr<float4> yr = Ptr<float4>(a.y + row_off);
    Ptr<uint> qr = Ptr<uint>(a.x_i8 + uint64_t(row) * uint64_t(a.xi8_stride));

    static const uint chunks = 8u;
    if (a.k <= chunks * 4u * kRowWgSize) {
        float4 reg[chunks];
        float peak = 0.0f;
        [ForceUnroll] for (uint s = 0u; s < chunks; ++s) {
            uint idx = s * kRowWgSize + tid;
            if (idx < n4) {
                float4 g = apply_symmetric_clamp4(load_a16(gr + idx), a.clamp_limit);
                float4 u = apply_symmetric_clamp4(load_a16(ur + idx), a.clamp_limit);
                float4 v = apply_act4<ActSiLU>(g) * u;
                store_a16(yr + idx, v);
                reg[s] = v;
                float4 av = abs(v);
                peak = max(peak, max(max(av.x, av.y), max(av.z, av.w)));
            }
        }
        float scale, inv_scale;
        compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kRowWgSize), scale, inv_scale);
        if (tid == 0u) a.scale_out[row] = scale;
        [ForceUnroll] for (uint s = 0u; s < chunks; ++s) {
            uint idx = s * kRowWgSize + tid;
            if (idx < n4) qr[idx] = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(reg[s] * inv_scale);
        }
        return;
    }

    float peak = 0.0f;
    for (uint idx = tid; idx < n4; idx += kRowWgSize) {
        float4 g = apply_symmetric_clamp4(load_a16(gr + idx), a.clamp_limit);
        float4 u = apply_symmetric_clamp4(load_a16(ur + idx), a.clamp_limit);
        float4 v = apply_act4<ActSiLU>(g) * u;
        store_a16(yr + idx, v);
        float4 av = abs(v);
        peak = max(peak, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float scale, inv_scale;
    compute_sym_i8_scale(wg_reduce_max_once(peak, tid, kRowWgSize), scale, inv_scale);
    if (tid == 0u) a.scale_out[row] = scale;
    for (uint idx = tid; idx < n4; idx += kRowWgSize) {
        float4 v = load_a16(Ptr<float4, Access.Read>(yr) + idx);
        qr[idx] = inv_scale == 0.0f ? 0u : pack_i8x4_scaled(v * inv_scale);
    }
}
