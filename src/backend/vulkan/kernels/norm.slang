// Vulkan Normalization pure MatOp kernels: RMSNorm (F32/BF16/F16), LayerNorm (F32).
import numeric;
import reductions;
import vk_common;

public float rmsnorm_scale_w<TW : IElement>(
    Ptr<TW.Storage, Access.Read> weight, uint has_weight, uint unit_offset, uint d)
{
    if (has_weight == 0u) return 1.0f;
    float w = TW::toF32(weight[d]);
    return (unit_offset != 0u) ? (w + 1.0f) : w;
}

struct RmsNormArgs<TIO : IElement, TW : IElement> {
    Ptr<TIO.Storage, Access.Read> x;
    Ptr<TW.Storage, Access.Read> w;
    Ptr<TIO.Storage> y;
    uint rows;
    uint dim;
    uint x_stride;
    uint y_stride;
    float eps;
    uint has_weight;
    uint unit_offset;
    uint grid_x;
    uint n_heads;
    uint x_tok_stride;
    uint y_tok_stride;
};

void rmsnorm_load_vec<TIO : IElement, VIO : IVecIO128<TIO>, let FUSED_ADD : bool>(
    Ptr<uint4, Access.Read> xr4, Ptr<uint4, Access.Read> rr4_r, Ptr<uint4> rr4,
    uint idx, out float4 lo, out float4 hi, inout float partial)
{
    VIO::unpack(load_a16(xr4 + idx), lo, hi);
    if (FUSED_ADD) {
        float4 rlo, rhi;
        VIO::unpack(load_a16(rr4_r + idx), rlo, rhi);
        lo += rlo;
        if (VIO.kElems == 8u) hi += rhi;
        store_a16(rr4 + idx, VIO::pack(lo, hi));
    }
    partial += dot(lo, lo);
    if (VIO.kElems == 8u) partial += dot(hi, hi);
}

void rmsnorm_store_vec<TIO : IElement, TW : IElement, VIO : IVecIO128<TIO>, VW : IVecIO128<TW>>(
    Ptr<uint4, Access.Read> w4, Ptr<uint4> yr4, uint idx,
    float4 lo, float4 hi, float inv_rms, float uoff, uint has_weight)
{
    float4 wlo = float4(1.0f), whi = float4(1.0f);
    if (has_weight != 0u) {
        VW::unpack(load_a16(w4 + idx), wlo, whi);
        wlo += float4(uoff);
        if (VIO.kElems == 8u) whi += float4(uoff);
    }
    store_a16(yr4 + idx, VIO::pack(lo * (inv_rms * wlo),
                                   (VIO.kElems == 8u) ? (hi * (inv_rms * whi)) : float4(0.0f)));
}

public void rmsnorm_gpu_impl<TIO : IElement, TW : IElement,
                             VIO : IVecIO128<TIO>, VW : IVecIO128<TW>,
                             let FUSED_ADD : bool>(
    Ptr<TIO.Storage> rr,
    Ptr<TIO.Storage, Access.Read> xr,
    Ptr<TW.Storage, Access.Read> w,
    Ptr<TIO.Storage> yr,
    uint dim, float eps, uint has_weight, uint unit_offset,
    uint tid)
{
    uint vec_elems = VIO.kElems;
    bool aligned_vec = ((dim & (vec_elems - 1u)) == 0u) &&
                       is_ptr_aligned16(xr) && is_ptr_aligned16(yr) &&
                       ((has_weight == 0u) || is_ptr_aligned16(w)) &&
                       (!FUSED_ADD || is_ptr_aligned16(rr));

    if (aligned_vec) {
        static const uint kWide = VIO.kElems == 8u ? 1u : 0u;
        uint n_vec = dim / vec_elems;
        Ptr<uint4, Access.Read> xr4 = Ptr<uint4, Access.Read>(xr);
        Ptr<uint4, Access.Read> rr4_r = Ptr<uint4, Access.Read>(rr);
        Ptr<uint4> rr4 = Ptr<uint4>(rr);
        Ptr<uint4, Access.Read> w4 = Ptr<uint4, Access.Read>(w);
        Ptr<uint4> yr4 = Ptr<uint4>(yr);
        float uoff = (unit_offset != 0u) ? 1.0f : 0.0f;

        if (dim <= kRowRegCacheMaxDim) {
            static const uint kSteps = 16u / VIO.kElems; // 4 for F32, 2 for F16/BF16
            float4 reg[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
            float partial = 0.0f;
            [ForceUnroll] for (uint s = 0u; s < kSteps; ++s) {
                uint idx = s * kRowWgSize + tid;
                if (idx < n_vec) {
                    float4 lo, hi;
                    rmsnorm_load_vec<TIO, VIO, FUSED_ADD>(xr4, rr4_r, rr4, idx, lo, hi, partial);
                    if (kWide != 0u) { reg[s * 2u] = lo; reg[s * 2u + 1u] = hi; }
                    else reg[s] = lo;
                }
            }
            float inv_rms = rsqrt(wg_reduce_sum(partial, tid, kRowWgSize) / float(dim) + eps);
            [ForceUnroll] for (uint s = 0u; s < kSteps; ++s) {
                uint idx = s * kRowWgSize + tid;
                if (idx < n_vec) {
                    float4 lo = (kWide != 0u) ? reg[s * 2u] : reg[s];
                    float4 hi = (kWide != 0u) ? reg[s * 2u + 1u] : float4(0.0f);
                    rmsnorm_store_vec<TIO, TW, VIO, VW>(w4, yr4, idx, lo, hi, inv_rms, uoff, has_weight);
                }
            }
            return;
        }

        // Vectorized 2-pass 128-bit path for arbitrary dim > 4096 (e.g. 32B dim=5120, 70B dim=8192).
        float partial = 0.0f;
        for (uint idx = tid; idx < n_vec; idx += kRowWgSize) {
            float4 lo, hi;
            rmsnorm_load_vec<TIO, VIO, FUSED_ADD>(xr4, rr4_r, rr4, idx, lo, hi, partial);
        }
        float inv_rms = rsqrt(wg_reduce_sum(partial, tid, kRowWgSize) / float(dim) + eps);
        Ptr<uint4, Access.Read> src4 = FUSED_ADD ? rr4_r : xr4;
        for (uint idx = tid; idx < n_vec; idx += kRowWgSize) {
            float4 lo, hi;
            VIO::unpack(load_a16(src4 + idx), lo, hi);
            rmsnorm_store_vec<TIO, TW, VIO, VW>(w4, yr4, idx, lo, hi, inv_rms, uoff, has_weight);
        }
        return;
    }

    float partial = 0.0f;
    for (uint d = tid; d < dim; d += kRowWgSize) {
        float v = TIO::toF32(xr[d]);
        if (FUSED_ADD) {
            v += TIO::toF32(rr[d]);
            rr[d] = TIO::fromF32(v);
        }
        partial += v * v;
    }
    float inv_rms = rsqrt(wg_reduce_sum(partial, tid, kRowWgSize) / float(dim) + eps);
    for (uint d = tid; d < dim; d += kRowWgSize) {
        float val = FUSED_ADD ? TIO::toF32(rr[d]) : TIO::toF32(xr[d]);
        float wv = rmsnorm_scale_w<TW>(w, has_weight, unit_offset, d);
        yr[d] = TIO::fromF32(val * inv_rms * wv);
    }
}

void rmsnorm_dispatch<TIO : IElement, TW : IElement, VIO : IVecIO128<TIO>, VW : IVecIO128<TW>>(
    RmsNormArgs<TIO, TW> a, uint gid_x, uint tid)
{
    uint step = a.grid_x > 0u ? a.grid_x : a.rows;
    for (uint row = gid_x; row < a.rows; row += step) {
        uint64_t xoff, yoff;
        if (a.n_heads > 0u) {
            uint t = row / a.n_heads;
            uint h = row - t * a.n_heads;
            xoff = uint64_t(t) * uint64_t(a.x_tok_stride) + uint64_t(h) * uint64_t(a.x_stride);
            yoff = uint64_t(t) * uint64_t(a.y_tok_stride) + uint64_t(h) * uint64_t(a.y_stride);
        } else {
            xoff = uint64_t(row) * uint64_t(a.x_stride);
            yoff = uint64_t(row) * uint64_t(a.y_stride);
        }
        Ptr<TIO.Storage, Access.Read> xr = a.x + xoff;
        Ptr<TIO.Storage> yr = a.y + yoff;
        rmsnorm_gpu_impl<TIO, TW, VIO, VW, false>(
            yr, xr, a.w, yr, a.dim, a.eps, a.has_weight, a.unit_offset, tid);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rmsnorm_f32(uniform RmsNormArgs<ElemF32, ElemF32> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    rmsnorm_dispatch<ElemF32, ElemF32, VecIOF32, VecIOF32>(a, gid.x, gtid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rmsnorm_bf16(uniform RmsNormArgs<ElemBF16, ElemBF16> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    rmsnorm_dispatch<ElemBF16, ElemBF16, VecIOBF16, VecIOBF16>(a, gid.x, gtid.x);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_rmsnorm_f16(uniform RmsNormArgs<ElemF16, ElemF16> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    rmsnorm_dispatch<ElemF16, ElemF16, VecIOF16, VecIOF16>(a, gid.x, gtid.x);
}

struct LayerNormArgs {
    Ptr<float, Access.Read> x;
    Ptr<float, Access.Read> w;
    Ptr<float, Access.Read> b;
    Ptr<float> y;
    uint rows;
    uint dim;
    uint x_stride;
    uint y_stride;
    float eps;
    uint has_weight;
    uint has_bias;
    uint grid_x;
};

void layernorm_store4(Ptr<float4> yr4, Ptr<float4, Access.Read> w4, Ptr<float4, Access.Read> b4,
                      uint idx, float4 diff, float inv_std, uint has_weight, uint has_bias)
{
    float4 outv = diff * inv_std;
    if (has_weight != 0u) outv *= load_a16(w4 + idx);
    if (has_bias != 0u) outv += load_a16(b4 + idx);
    store_a16(yr4 + idx, outv);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_layernorm_f32(uniform LayerNormArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    float inv_n = 1.0f / float(a.dim);
    uint step = a.grid_x > 0u ? a.grid_x : a.rows;
    for (uint row = gid.x; row < a.rows; row += step) {
        Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
        Ptr<float> yr = a.y + uint64_t(row) * uint64_t(a.y_stride);

        bool aligned = ((a.dim & 3u) == 0u) && is_ptr_aligned16(xr) && is_ptr_aligned16(yr) &&
                       ((a.has_weight == 0u) || is_ptr_aligned16(a.w)) &&
                       ((a.has_bias == 0u) || is_ptr_aligned16(a.b));
        if (aligned) {
            uint n4 = a.dim >> 2u;
            Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);
            Ptr<float4, Access.Read> w4 = Ptr<float4, Access.Read>(a.w);
            Ptr<float4, Access.Read> b4 = Ptr<float4, Access.Read>(a.b);
            Ptr<float4> yr4 = Ptr<float4>(yr);

            if (a.dim <= kRowRegCacheMaxDim) {
                float4 reg[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
                float psum = 0.0f, pvar = 0.0f;
                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) { reg[s] = load_a16(xr4 + idx); psum += dot(reg[s], float4(1.0f)); }
                }
                float mean = wg_reduce_sum(psum, tid, kRowWgSize) * inv_n;
                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) { reg[s] -= float4(mean); pvar += dot(reg[s], reg[s]); }
                }
                float inv_std = rsqrt(wg_reduce_sum(pvar, tid, kRowWgSize) * inv_n + a.eps);
                [ForceUnroll] for (uint s = 0u; s < 4u; ++s) {
                    uint idx = s * kRowWgSize + tid;
                    if (idx < n4) layernorm_store4(yr4, w4, b4, idx, reg[s], inv_std, a.has_weight, a.has_bias);
                }
                continue;
            }

            float psum = 0.0f, pvar = 0.0f;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) psum += dot(load_a16(xr4 + idx), float4(1.0f));
            float mean = wg_reduce_sum(psum, tid, kRowWgSize) * inv_n;
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                float4 d = load_a16(xr4 + idx) - float4(mean);
                pvar += dot(d, d);
            }
            float inv_std = rsqrt(wg_reduce_sum(pvar, tid, kRowWgSize) * inv_n + a.eps);
            for (uint idx = tid; idx < n4; idx += kRowWgSize) {
                layernorm_store4(yr4, w4, b4, idx, load_a16(xr4 + idx) - float4(mean),
                                 inv_std, a.has_weight, a.has_bias);
            }
            continue;
        }

        float psum = 0.0f;
        for (uint d = tid; d < a.dim; d += kRowWgSize) psum += xr[d];
        float mean = wg_reduce_sum(psum, tid, kRowWgSize) * inv_n;
        float pvar = 0.0f;
        for (uint d = tid; d < a.dim; d += kRowWgSize) {
            float diff = xr[d] - mean;
            pvar += diff * diff;
        }
        float inv_std = rsqrt(wg_reduce_sum(pvar, tid, kRowWgSize) * inv_n + a.eps);
        for (uint d = tid; d < a.dim; d += kRowWgSize) {
            float v = (xr[d] - mean) * inv_std;
            if (a.has_weight != 0u) v *= a.w[d];
            if (a.has_bias != 0u) v += a.b[d];
            yr[d] = v;
        }
    }
}
