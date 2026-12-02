// Vulkan High-Bandwidth GEMV kernels (F32, F16, BF16, W8A8 -> F32).
// Reuses IVecIO128::unpack and unified LinearArgs from vk_common.
import numeric;
import epilogue;
import vk_common;

void gemv_float_gpu_impl<T : IElement, VIO : IVecIO128<T>, Ep : IEpilogue>(
    LinearArgs<T.Storage, T.Storage, float> a, uint3 gtid, uint3 gid)
{
    uint lane = WaveGetLaneIndex();
    uint lane_cnt = WaveGetLaneCount();
    uint warp_in_wg = gtid.x / lane_cnt;
    uint warps_per_wg = kGemvWgSize / lane_cnt;
    uint row = gid.y;
    if (row >= a.rows) return;

    uint col_stride = (a.grid_x > 0u ? a.grid_x : 1u) * (2u * warps_per_wg);
    Ptr<T.Storage, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    uint mask = VIO.kElems - 1u;
    bool xr_a16 = is_ptr_aligned16(xr);
    uint k_vec = a.k & ~mask;
    uint n_vec = k_vec / VIO.kElems;
    Ptr<uint4, Access.Read> xr4 = Ptr<uint4, Access.Read>(xr);

    for (uint col0 = gid.x * (2u * warps_per_wg) + warp_in_wg * 2u; col0 < a.m; col0 += col_stride) {
        uint col1 = col0 + 1u;
        bool has1 = col1 < a.m;
        Ptr<T.Storage, Access.Read> wc0 = a.w + uint64_t(col0) * uint64_t(a.w_stride);
        Ptr<T.Storage, Access.Read> wc1 = has1 ? (a.w + uint64_t(col1) * uint64_t(a.w_stride)) : wc0;
        float2 acc = float2(0.0f);
        if (xr_a16 && is_ptr_aligned16(wc0) && (!has1 || is_ptr_aligned16(wc1))) {
            Ptr<uint4, Access.Read> w0_4 = Ptr<uint4, Access.Read>(wc0);
            Ptr<uint4, Access.Read> w1_4 = Ptr<uint4, Access.Read>(wc1);
            uint i = lane;
            for (; i + lane_cnt < n_vec; i += 2u * lane_cnt) {
                uint4 x0_r = load_a16(xr4 + i);
                uint4 x1_r = load_a16(xr4 + i + lane_cnt);
                uint4 w0a_r = load_a16(w0_4 + i);
                uint4 w0b_r = load_a16(w0_4 + i + lane_cnt);
                uint4 w1a_r = load_a16(w1_4 + i);
                uint4 w1b_r = load_a16(w1_4 + i + lane_cnt);
                float4 x0lo, x0hi, x1lo, x1hi, w0alo, w0ahi, w0blo, w0bhi, w1alo, w1ahi, w1blo, w1bhi;
                VIO::unpack(x0_r, x0lo, x0hi);
                VIO::unpack(x1_r, x1lo, x1hi);
                VIO::unpack(w0a_r, w0alo, w0ahi);
                VIO::unpack(w0b_r, w0blo, w0bhi);
                VIO::unpack(w1a_r, w1alo, w1ahi);
                VIO::unpack(w1b_r, w1blo, w1bhi);
                acc.x += dot(x0lo, w0alo) + dot(x1lo, w0blo);
                acc.y += dot(x0lo, w1alo) + dot(x1lo, w1blo);
                if (VIO.kElems == 8u) {
                    acc.x += dot(x0hi, w0ahi) + dot(x1hi, w0bhi);
                    acc.y += dot(x0hi, w1ahi) + dot(x1hi, w1bhi);
                }
            }
            for (; i < n_vec; i += lane_cnt) {
                float4 xlo, xhi, w0lo, w0hi, w1lo, w1hi;
                VIO::unpack(load_a16(xr4 + i), xlo, xhi);
                VIO::unpack(load_a16(w0_4 + i), w0lo, w0hi);
                VIO::unpack(load_a16(w1_4 + i), w1lo, w1hi);
                acc.x += dot(xlo, w0lo);
                acc.y += dot(xlo, w1lo);
                if (VIO.kElems == 8u) {
                    acc.x += dot(xhi, w0hi);
                    acc.y += dot(xhi, w1hi);
                }
            }
            for (uint j = k_vec + lane; j < a.k; j += lane_cnt) {
                float xv = T::toF32(xr[j]);
                acc.x = fma(xv, T::toF32(wc0[j]), acc.x);
                acc.y = fma(xv, T::toF32(wc1[j]), acc.y);
            }
        } else {
            for (uint i = lane; i < a.k; i += lane_cnt) {
                float xv = T::toF32(xr[i]);
                acc.x = fma(xv, T::toF32(wc0[i]), acc.x);
                acc.y = fma(xv, T::toF32(wc1[i]), acc.y);
            }
        }
        float2 total = WaveActiveSum(acc);
        if (lane == 0u) {
            EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
            uint64_t y_row = uint64_t(row) * uint64_t(a.y_stride);
            float y0 = Ep::apply(total.x, row, col0, ep);
            a.y[y_row + col0] = y0;
            if (a.residual != nullptr) a.residual[col0] += y0;
            if (has1) {
                float y1 = Ep::apply(total.y, row, col1, ep);
                a.y[y_row + col1] = y1;
                if (a.residual != nullptr) a.residual[col1] += y1;
            }
        }
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32(uniform LinearArgs<float, float, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_float_gpu_impl<ElemF32, VecIOF32, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f16(uniform LinearArgs<ElemF16.Storage, ElemF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_float_gpu_impl<ElemF16, VecIOF16, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_bf16(uniform LinearArgs<ElemBF16.Storage, ElemBF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_float_gpu_impl<ElemBF16, VecIOBF16, EpBias>(a, gtid, gid);
}

void gemv_mixed_f32x16_gpu_impl<TW : IElement, VIOW : IVecIO128<TW>, Ep : IEpilogue>(
    LinearArgs<float, TW.Storage, float> a, uint3 gtid, uint3 gid)
{
    uint lane = WaveGetLaneIndex();
    uint lane_cnt = WaveGetLaneCount();
    uint warp_in_wg = gtid.x / lane_cnt;
    uint warps_per_wg = kGemvWgSize / lane_cnt;
    uint row = gid.y;
    if (row >= a.rows) return;

    uint col_stride = (a.grid_x > 0u ? a.grid_x : 1u) * (2u * warps_per_wg);
    Ptr<float, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    bool xr_a16 = is_ptr_aligned16(xr);
    uint k_vec = a.k & ~7u;
    uint n_vec = k_vec >> 3u;
    Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);

    for (uint col0 = gid.x * (2u * warps_per_wg) + warp_in_wg * 2u; col0 < a.m; col0 += col_stride) {
        uint col1 = col0 + 1u;
        bool has1 = col1 < a.m;
        Ptr<TW.Storage, Access.Read> wc0 = a.w + uint64_t(col0) * uint64_t(a.w_stride);
        Ptr<TW.Storage, Access.Read> wc1 = has1 ? (a.w + uint64_t(col1) * uint64_t(a.w_stride)) : wc0;
        float2 acc = float2(0.0f);
        if (xr_a16 && is_ptr_aligned16(wc0) && (!has1 || is_ptr_aligned16(wc1))) {
            Ptr<uint4, Access.Read> w0_4 = Ptr<uint4, Access.Read>(wc0);
            Ptr<uint4, Access.Read> w1_4 = Ptr<uint4, Access.Read>(wc1);
            uint i = lane;
            for (; i + lane_cnt < n_vec; i += 2u * lane_cnt) {
                uint i1 = i + lane_cnt;
                uint4 w0a_r = load_a16(w0_4 + i);
                uint4 w0b_r = load_a16(w0_4 + i1);
                uint4 w1a_r = load_a16(w1_4 + i);
                uint4 w1b_r = load_a16(w1_4 + i1);
                float4 x0lo = load_a16(xr4 + (i << 1u));
                float4 x0hi = load_a16(xr4 + (i << 1u) + 1u);
                float4 x1lo = load_a16(xr4 + (i1 << 1u));
                float4 x1hi = load_a16(xr4 + (i1 << 1u) + 1u);
                float4 w0alo, w0ahi, w0blo, w0bhi, w1alo, w1ahi, w1blo, w1bhi;
                VIOW::unpack(w0a_r, w0alo, w0ahi);
                VIOW::unpack(w0b_r, w0blo, w0bhi);
                VIOW::unpack(w1a_r, w1alo, w1ahi);
                VIOW::unpack(w1b_r, w1blo, w1bhi);
                acc.x += dot(x0lo, w0alo) + dot(x0hi, w0ahi) + dot(x1lo, w0blo) + dot(x1hi, w0bhi);
                acc.y += dot(x0lo, w1alo) + dot(x0hi, w1ahi) + dot(x1lo, w1blo) + dot(x1hi, w1bhi);
            }
            for (; i < n_vec; i += lane_cnt) {
                float4 w0lo, w0hi, w1lo, w1hi;
                VIOW::unpack(load_a16(w0_4 + i), w0lo, w0hi);
                VIOW::unpack(load_a16(w1_4 + i), w1lo, w1hi);
                float4 xlo = load_a16(xr4 + (i << 1u));
                float4 xhi = load_a16(xr4 + (i << 1u) + 1u);
                acc.x += dot(xlo, w0lo) + dot(xhi, w0hi);
                acc.y += dot(xlo, w1lo) + dot(xhi, w1hi);
            }
            for (uint j = k_vec + lane; j < a.k; j += lane_cnt) {
                float xv = xr[j];
                acc.x = fma(xv, TW::toF32(wc0[j]), acc.x);
                acc.y = fma(xv, TW::toF32(wc1[j]), acc.y);
            }
        } else {
            for (uint i = lane; i < a.k; i += lane_cnt) {
                float xv = xr[i];
                acc.x = fma(xv, TW::toF32(wc0[i]), acc.x);
                acc.y = fma(xv, TW::toF32(wc1[i]), acc.y);
            }
        }
        float2 total = WaveActiveSum(acc);
        if (lane == 0u) {
            EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
            uint64_t y_row = uint64_t(row) * uint64_t(a.y_stride);
            float y0 = Ep::apply(total.x, row, col0, ep);
            a.y[y_row + col0] = y0;
            if (a.residual != nullptr) a.residual[col0] += y0;
            if (has1) {
                float y1 = Ep::apply(total.y, row, col1, ep);
                a.y[y_row + col1] = y1;
                if (a.residual != nullptr) a.residual[col1] += y1;
            }
        }
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32x_f16w(uniform LinearArgs<float, ElemF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_mixed_f32x16_gpu_impl<ElemF16, VecIOF16, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32x_bf16w(uniform LinearArgs<float, ElemBF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_mixed_f32x16_gpu_impl<ElemBF16, VecIOBF16, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_w8a8(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint lane = WaveGetLaneIndex();
    uint lane_cnt = WaveGetLaneCount();
    uint warp_in_wg = gtid.x / lane_cnt;
    uint warps_per_wg = kGemvWgSize / lane_cnt;
    uint row = gid.y;
    if (row >= a.rows) return;

    uint col_stride = (a.grid_x > 0u ? a.grid_x : 1u) * (2u * warps_per_wg);
    Ptr<int8_t, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    uint k16 = a.k & ~15u;
    bool xr_a16 = is_ptr_aligned16(xr);

    for (uint col0 = gid.x * (2u * warps_per_wg) + warp_in_wg * 2u; col0 < a.m; col0 += col_stride) {
        uint col1 = col0 + 1u;
        bool has1 = col1 < a.m;

        Ptr<int8_t, Access.Read> wc0 = a.w + uint64_t(col0) * uint64_t(a.w_stride);
        Ptr<int8_t, Access.Read> wc1 = has1 ? (a.w + uint64_t(col1) * uint64_t(a.w_stride)) : wc0;
        int2 sum = int2(0, 0);
        if (xr_a16 && is_ptr_aligned16(wc0) && (!has1 || is_ptr_aligned16(wc1))) {
            Ptr<uint4, Access.Read> xr16 = Ptr<uint4, Access.Read>(xr);
            Ptr<uint4, Access.Read> w0_ptr = Ptr<uint4, Access.Read>(wc0);
            Ptr<uint4, Access.Read> w1_ptr = Ptr<uint4, Access.Read>(wc1);
            uint n16 = k16 >> 4u;
            uint i = lane;
            for (; i + lane_cnt < n16; i += 2u * lane_cnt) {
                uint4 x0 = load_a16(xr16 + i);
                uint4 x1 = load_a16(xr16 + i + lane_cnt);
                uint4 w0a = load_a16(w0_ptr + i);
                uint4 w0b = load_a16(w0_ptr + i + lane_cnt);
                uint4 w1a = load_a16(w1_ptr + i);
                uint4 w1b = load_a16(w1_ptr + i + lane_cnt);
                sum.x = dot_i8x16(x0, w0a, sum.x);
                sum.x = dot_i8x16(x1, w0b, sum.x);
                sum.y = dot_i8x16(x0, w1a, sum.y);
                sum.y = dot_i8x16(x1, w1b, sum.y);
            }
            for (; i < n16; i += lane_cnt) {
                uint4 xv = load_a16(xr16 + i);
                sum.x = dot_i8x16(xv, load_a16(w0_ptr + i), sum.x);
                sum.y = dot_i8x16(xv, load_a16(w1_ptr + i), sum.y);
            }
            for (uint j = k16 + lane; j < a.k; j += lane_cnt) {
                int32_t xv = int32_t(xr[j]);
                sum.x += xv * int32_t(wc0[j]);
                sum.y += xv * int32_t(wc1[j]);
            }
        } else {
            for (uint i = lane; i < a.k; i += lane_cnt) {
                int32_t xv = int32_t(xr[i]);
                sum.x += xv * int32_t(wc0[i]);
                sum.y += xv * int32_t(wc1[i]);
            }
        }
        sum = WaveActiveSum(sum);
        if (lane == 0u) {
            EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
            uint64_t y_row = uint64_t(row) * uint64_t(a.y_stride);
            precise float y0 = EpQuantScale::apply(float(sum.x), row, col0, ep);
            a.y[y_row + col0] = y0;
            if (a.residual != nullptr) a.residual[col0] += y0;
            if (has1) {
                precise float y1 = EpQuantScale::apply(float(sum.y), row, col1, ep);
                a.y[y_row + col1] = y1;
                if (a.residual != nullptr) a.residual[col1] += y1;
            }
        }
    }
}

// Reuse each aligned weight vector across four prompt rows. A subgroup owns
// one output channel and masks unused rows of the final group.
[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_rows_f32(uniform LinearArgs<float, float, float> a, uint3 group : SV_GroupID) {
    uint lanes = WaveGetLaneCount(), lane = WaveGetLaneIndex();
    uint warps_per_wg = kGemvWgSize / lanes;
    uint col_stride = (a.grid_x > 0u ? a.grid_x : 1u) * warps_per_wg;
    uint first = group.y * 4u;
    for (uint col = group.x * warps_per_wg + WaveGetWaveIndex(); col < a.m; col += col_stride) {
        Ptr<float4, Access.Read> weights = Ptr<float4, Access.Read>(a.w + uint64_t(col) * a.w_stride);
        float4 sums = float4(0.0f);
        for (uint k = lane; k < a.k / 4u; k += lanes) {
            float4 weight = load_a16(weights + k);
            [ForceUnroll] for (uint r = 0u; r < 4u; ++r) {
                if (first + r < a.rows) {
                    Ptr<float4, Access.Read> x = Ptr<float4, Access.Read>(
                        a.x + uint64_t(first + r) * a.x_stride);
                    sums[r] += dot(load_a16(x + k), weight);
                }
            }
        }
        sums = WaveActiveSum(sums);
        if (lane == 0u) {
            float bias = ((a.flags & kEpFlagBias) != 0u) ? a.bias[col] : 0.0f;
            [ForceUnroll] for (uint r = 0u; r < 4u; ++r) {
                if (first + r < a.rows) a.y[uint64_t(first + r) * a.y_stride + col] = sums[r] + bias;
            }
        }
    }
}
