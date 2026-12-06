// Vulkan High-Bandwidth GEMV kernels (F32, F16, BF16, W8A8 -> F32).
// Reuses IVecIO128::unpack and unified LinearArgs from vk_common.
import numeric;
import epilogue;
import vk_common;

interface IGemvDot {
    associatedtype TXStorage;
    associatedtype TWStorage;
    associatedtype TAcc;
    static const uint kVecElems; // 4 (F32), 8 (F16/BF16), 16 (I8)
    static TAcc zero();
    static void dot2(Ptr<TXStorage, Access.Read> xr, Ptr<TWStorage, Access.Read> wc0,
                     Ptr<TWStorage, Access.Read> wc1, uint i, uint lane_cnt, inout TAcc acc);
    static void dot1(Ptr<TXStorage, Access.Read> xr, Ptr<TWStorage, Access.Read> wc0,
                     Ptr<TWStorage, Access.Read> wc1, uint i, inout TAcc acc);
    static void dotScalar(Ptr<TXStorage, Access.Read> xr, Ptr<TWStorage, Access.Read> wc0,
                          Ptr<TWStorage, Access.Read> wc1, uint j, inout TAcc acc);
    static float2 reduce(TAcc acc);
}

struct GemvDotFloat<T : IElement, VIO : IVecIO128<T>> : IGemvDot {
    typealias TXStorage = T.Storage;
    typealias TWStorage = T.Storage;
    typealias TAcc = float2;
    static const uint kVecElems = VIO.kElems;
    static float2 zero() { return float2(0.0f); }
    static void dot2(Ptr<T.Storage, Access.Read> xr, Ptr<T.Storage, Access.Read> wc0,
                     Ptr<T.Storage, Access.Read> wc1, uint i, uint lane_cnt, inout float2 acc) {
        Ptr<uint4, Access.Read> x4 = Ptr<uint4, Access.Read>(xr);
        Ptr<uint4, Access.Read> w0 = Ptr<uint4, Access.Read>(wc0);
        Ptr<uint4, Access.Read> w1 = Ptr<uint4, Access.Read>(wc1);
        uint4 x0_r = load_a16(x4 + i), x1_r = load_a16(x4 + i + lane_cnt);
        uint4 w0a_r = load_a16(w0 + i), w0b_r = load_a16(w0 + i + lane_cnt);
        uint4 w1a_r = load_a16(w1 + i), w1b_r = load_a16(w1 + i + lane_cnt);
        float4 x0lo, x0hi, x1lo, x1hi, w0alo, w0ahi, w0blo, w0bhi, w1alo, w1ahi, w1blo, w1bhi;
        VIO::unpack(x0_r, x0lo, x0hi);   VIO::unpack(x1_r, x1lo, x1hi);
        VIO::unpack(w0a_r, w0alo, w0ahi); VIO::unpack(w0b_r, w0blo, w0bhi);
        VIO::unpack(w1a_r, w1alo, w1ahi); VIO::unpack(w1b_r, w1blo, w1bhi);
        acc.x += dot(x0lo, w0alo) + dot(x1lo, w0blo);
        acc.y += dot(x0lo, w1alo) + dot(x1lo, w1blo);
        if (VIO.kElems == 8u) {
            acc.x += dot(x0hi, w0ahi) + dot(x1hi, w0bhi);
            acc.y += dot(x0hi, w1ahi) + dot(x1hi, w1bhi);
        }
    }
    static void dot1(Ptr<T.Storage, Access.Read> xr, Ptr<T.Storage, Access.Read> wc0,
                     Ptr<T.Storage, Access.Read> wc1, uint i, inout float2 acc) {
        float4 xlo, xhi, w0lo, w0hi, w1lo, w1hi;
        VIO::unpack(load_a16(Ptr<uint4, Access.Read>(xr) + i), xlo, xhi);
        VIO::unpack(load_a16(Ptr<uint4, Access.Read>(wc0) + i), w0lo, w0hi);
        VIO::unpack(load_a16(Ptr<uint4, Access.Read>(wc1) + i), w1lo, w1hi);
        acc.x += dot(xlo, w0lo); acc.y += dot(xlo, w1lo);
        if (VIO.kElems == 8u) { acc.x += dot(xhi, w0hi); acc.y += dot(xhi, w1hi); }
    }
    static void dotScalar(Ptr<T.Storage, Access.Read> xr, Ptr<T.Storage, Access.Read> wc0,
                          Ptr<T.Storage, Access.Read> wc1, uint j, inout float2 acc) {
        float xv = T::toF32(xr[j]);
        acc.x = fma(xv, T::toF32(wc0[j]), acc.x);
        acc.y = fma(xv, T::toF32(wc1[j]), acc.y);
    }
    static float2 reduce(float2 acc) { return WaveActiveSum(acc); }
}

struct GemvDotMixed<TW : IElement, VIOW : IVecIO128<TW>> : IGemvDot {
    typealias TXStorage = float;
    typealias TWStorage = TW.Storage;
    typealias TAcc = float2;
    static const uint kVecElems = 8u;
    static float2 zero() { return float2(0.0f); }
    static void dot2(Ptr<float, Access.Read> xr, Ptr<TW.Storage, Access.Read> wc0,
                     Ptr<TW.Storage, Access.Read> wc1, uint i, uint lane_cnt, inout float2 acc) {
        uint i1 = i + lane_cnt;
        Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);
        Ptr<uint4, Access.Read> w0 = Ptr<uint4, Access.Read>(wc0);
        Ptr<uint4, Access.Read> w1 = Ptr<uint4, Access.Read>(wc1);
        uint4 w0a_r = load_a16(w0 + i), w0b_r = load_a16(w0 + i1);
        uint4 w1a_r = load_a16(w1 + i), w1b_r = load_a16(w1 + i1);
        float4 x0lo = load_a16(xr4 + (i << 1u)), x0hi = load_a16(xr4 + (i << 1u) + 1u);
        float4 x1lo = load_a16(xr4 + (i1 << 1u)), x1hi = load_a16(xr4 + (i1 << 1u) + 1u);
        float4 w0alo, w0ahi, w0blo, w0bhi, w1alo, w1ahi, w1blo, w1bhi;
        VIOW::unpack(w0a_r, w0alo, w0ahi); VIOW::unpack(w0b_r, w0blo, w0bhi);
        VIOW::unpack(w1a_r, w1alo, w1ahi); VIOW::unpack(w1b_r, w1blo, w1bhi);
        acc.x += dot(x0lo, w0alo) + dot(x0hi, w0ahi) + dot(x1lo, w0blo) + dot(x1hi, w0bhi);
        acc.y += dot(x0lo, w1alo) + dot(x0hi, w1ahi) + dot(x1lo, w1blo) + dot(x1hi, w1bhi);
    }
    static void dot1(Ptr<float, Access.Read> xr, Ptr<TW.Storage, Access.Read> wc0,
                     Ptr<TW.Storage, Access.Read> wc1, uint i, inout float2 acc) {
        Ptr<float4, Access.Read> xr4 = Ptr<float4, Access.Read>(xr);
        float4 w0lo, w0hi, w1lo, w1hi;
        VIOW::unpack(load_a16(Ptr<uint4, Access.Read>(wc0) + i), w0lo, w0hi);
        VIOW::unpack(load_a16(Ptr<uint4, Access.Read>(wc1) + i), w1lo, w1hi);
        float4 xlo = load_a16(xr4 + (i << 1u)), xhi = load_a16(xr4 + (i << 1u) + 1u);
        acc.x += dot(xlo, w0lo) + dot(xhi, w0hi);
        acc.y += dot(xlo, w1lo) + dot(xhi, w1hi);
    }
    static void dotScalar(Ptr<float, Access.Read> xr, Ptr<TW.Storage, Access.Read> wc0,
                          Ptr<TW.Storage, Access.Read> wc1, uint j, inout float2 acc) {
        float xv = xr[j];
        acc.x = fma(xv, TW::toF32(wc0[j]), acc.x);
        acc.y = fma(xv, TW::toF32(wc1[j]), acc.y);
    }
    static float2 reduce(float2 acc) { return WaveActiveSum(acc); }
}

struct GemvDotW8A8 : IGemvDot {
    typealias TXStorage = int8_t;
    typealias TWStorage = int8_t;
    typealias TAcc = int2;
    static const uint kVecElems = 16u;
    static int2 zero() { return int2(0, 0); }
    static void dot2(Ptr<int8_t, Access.Read> xr, Ptr<int8_t, Access.Read> wc0,
                     Ptr<int8_t, Access.Read> wc1, uint i, uint lane_cnt, inout int2 sum) {
        Ptr<uint4, Access.Read> x16 = Ptr<uint4, Access.Read>(xr);
        Ptr<uint4, Access.Read> w0 = Ptr<uint4, Access.Read>(wc0);
        Ptr<uint4, Access.Read> w1 = Ptr<uint4, Access.Read>(wc1);
        uint4 x0 = load_a16(x16 + i), x1 = load_a16(x16 + i + lane_cnt);
        uint4 w0a = load_a16(w0 + i), w0b = load_a16(w0 + i + lane_cnt);
        uint4 w1a = load_a16(w1 + i), w1b = load_a16(w1 + i + lane_cnt);
        sum.x = dot_i8x16(x0, w0a, sum.x); sum.x = dot_i8x16(x1, w0b, sum.x);
        sum.y = dot_i8x16(x0, w1a, sum.y); sum.y = dot_i8x16(x1, w1b, sum.y);
    }
    static void dot1(Ptr<int8_t, Access.Read> xr, Ptr<int8_t, Access.Read> wc0,
                     Ptr<int8_t, Access.Read> wc1, uint i, inout int2 sum) {
        uint4 xv = load_a16(Ptr<uint4, Access.Read>(xr) + i);
        sum.x = dot_i8x16(xv, load_a16(Ptr<uint4, Access.Read>(wc0) + i), sum.x);
        sum.y = dot_i8x16(xv, load_a16(Ptr<uint4, Access.Read>(wc1) + i), sum.y);
    }
    static void dotScalar(Ptr<int8_t, Access.Read> xr, Ptr<int8_t, Access.Read> wc0,
                          Ptr<int8_t, Access.Read> wc1, uint j, inout int2 sum) {
        int32_t xv = int32_t(xr[j]);
        sum.x += xv * int32_t(wc0[j]);
        sum.y += xv * int32_t(wc1[j]);
    }
    static float2 reduce(int2 sum) { int2 s = WaveActiveSum(sum); return float2(float(s.x), float(s.y)); }
}

void gemv_2row_impl<Dot : IGemvDot, Ep : IEpilogue>(
    LinearArgs<Dot.TXStorage, Dot.TWStorage, float> a, uint3 gtid, uint3 gid)
{
    uint lane = WaveGetLaneIndex();
    uint lane_cnt = WaveGetLaneCount();
    uint warp_in_wg = gtid.x / lane_cnt;
    uint warps_per_wg = kGemvWgSize / lane_cnt;
    uint row = gid.y;
    if (row >= a.rows) return;

    uint col_stride = (a.grid_x > 0u ? a.grid_x : 1u) * (2u * warps_per_wg);
    Ptr<Dot.TXStorage, Access.Read> xr = a.x + uint64_t(row) * uint64_t(a.x_stride);
    bool xr_a16 = is_ptr_aligned16(xr);
    uint k_vec = a.k & ~(Dot.kVecElems - 1u);
    uint n_vec = k_vec / Dot.kVecElems;

    for (uint col0 = gid.x * (2u * warps_per_wg) + warp_in_wg * 2u; col0 < a.m; col0 += col_stride) {
        uint col1 = col0 + 1u;
        bool has1 = col1 < a.m;
        Ptr<Dot.TWStorage, Access.Read> wc0 = a.w + uint64_t(col0) * uint64_t(a.w_stride);
        Ptr<Dot.TWStorage, Access.Read> wc1 = has1 ? (a.w + uint64_t(col1) * uint64_t(a.w_stride)) : wc0;
        Dot.TAcc acc = Dot::zero();
        if (xr_a16 && is_ptr_aligned16(wc0) && (!has1 || is_ptr_aligned16(wc1))) {
            uint i = lane;
            for (; i + lane_cnt < n_vec; i += 2u * lane_cnt) Dot::dot2(xr, wc0, wc1, i, lane_cnt, acc);
            for (; i < n_vec; i += lane_cnt) Dot::dot1(xr, wc0, wc1, i, acc);
            for (uint j = k_vec + lane; j < a.k; j += lane_cnt) Dot::dotScalar(xr, wc0, wc1, j, acc);
        } else {
            for (uint j = lane; j < a.k; j += lane_cnt) Dot::dotScalar(xr, wc0, wc1, j, acc);
        }
        float2 total = Dot::reduce(acc);
        if (lane == 0u) {
            EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
            uint64_t y_row = uint64_t(row) * uint64_t(a.y_stride);
            precise float y0 = Ep::apply(total.x, row, col0, ep);
            if (a.y != nullptr) a.y[y_row + col0] = y0;
            if (a.residual != nullptr) a.residual[col0] += y0;
            if (has1) {
                precise float y1 = Ep::apply(total.y, row, col1, ep);
                if (a.y != nullptr) a.y[y_row + col1] = y1;
                if (a.residual != nullptr) a.residual[col1] += y1;
            }
        }
    }
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32(uniform LinearArgs<float, float, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotFloat<ElemF32, VecIOF32>, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f16(uniform LinearArgs<ElemF16.Storage, ElemF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotFloat<ElemF16, VecIOF16>, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_bf16(uniform LinearArgs<ElemBF16.Storage, ElemBF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotFloat<ElemBF16, VecIOBF16>, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32x_f16w(uniform LinearArgs<float, ElemF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotMixed<ElemF16, VecIOF16>, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_f32x_bf16w(uniform LinearArgs<float, ElemBF16.Storage, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotMixed<ElemBF16, VecIOBF16>, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemv_w8a8(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    gemv_2row_impl<GemvDotW8A8, EpQuantScale>(a, gtid, gid);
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
