// Unified generic CPU Linear (GEMV + L1-packed BLIS outer-product GEMM) in Slang.
// ONE parameterized source compiles across baseline, AVX2, and AVX-512 via
// compiler flags and across F32, F16->F32, BF16->F32, F32xBF16, F64, and W8A8->F32.
module linear;

import numeric;
import epilogue;
import cpu_flags;

#ifndef VELRI_KC
#define VELRI_KC 128
#endif
#define VELRI_MC 264
// Reserve +3 rows so MR==6's 4-row tail microkernel stays in-bounds at mc == VELRI_MC - 1.
#define VELRI_MC_BUF_ROWS (VELRI_MC + 3)
#define VELRI_AP_PAD_F32 16
#define VELRI_AP_PAD_F64 8
static const uint kKC = uint(VELRI_KC);
static const uint kMC = uint(VELRI_MC);
static const uint kApStrideF32 = uint(VELRI_KC + VELRI_AP_PAD_F32);
static const uint kApStrideF64 = uint(VELRI_KC + VELRI_AP_PAD_F64);
static const uint kGemvRowThreshold = 4u;

// ============================================================================
// 0. CPU-Local Precision & Epilogue Traits (Unifies F32/F16/BF16 and FP64)
// ============================================================================
public interface ILinearElem<Acc : __BuiltinFloatingPointType> {
    associatedtype Storage;
    static const bool kIsNative;
    static Acc toAcc(Storage v);
    static Storage fromAcc(Acc v);
    static vector<Acc, 4> load4(Ptr<Storage, Access.Read> p);
    static vector<Acc, 4> load4Aligned(Ptr<Storage, Access.Read> p);
}

#define DEFINE_LIN_F32(NAME, E)                                                                    \
    public struct NAME : ILinearElem<float> {                                                      \
        public typealias Storage = E.Storage;                                                      \
        public static const bool kIsNative = E.kIsNativeF32;                                       \
        [ForceInline] public static float toAcc(E.Storage v) { return E::toF32(v); }               \
        [ForceInline] public static E.Storage fromAcc(float v) { return E::fromF32(v); }           \
        [ForceInline] public static float4 load4(Ptr<E.Storage, Access.Read> p) {                  \
            return E::load4F32(p);                                                                 \
        }                                                                                          \
        [ForceInline] public static float4 load4Aligned(Ptr<E.Storage, Access.Read> p) {           \
            return E::load4F32Aligned(p);                                                          \
        }                                                                                          \
    }

DEFINE_LIN_F32(LinF32, ElemF32)
DEFINE_LIN_F32(LinF16, ElemF16)
DEFINE_LIN_F32(LinBF16, ElemBF16)

struct LinF64 : ILinearElem<double> {
    typealias Storage = double;
    static const bool kIsNative = true;
    [ForceInline] static double toAcc(double v) { return v; }
    [ForceInline] static double fromAcc(double v) { return v; }
    [ForceInline] static double4 load4(Ptr<double, Access.Read> p) {
        return double4(p[0], p[1], p[2], p[3]);
    }
    [ForceInline] static double4 load4Aligned(Ptr<double, Access.Read> p) {
        return Ptr<double4, Access.Read>(p)[0];
    }
}

interface ILinearEp<Acc : __BuiltinFloatingPointType> {
    associatedtype Params;
    static bool isIdentity(Params p);
    static Acc apply(Acc v, uint row, uint col, Params p);
}

struct LinEpF32 : ILinearEp<float> {
    typealias Params = EpilogueParams;
    [ForceInline] static bool isIdentity(EpilogueParams p) { return EpBias::isIdentity(p); }
    [ForceInline] static float apply(float v, uint row, uint col, EpilogueParams p) {
        return EpBias::apply(v, row, col, p);
    }
}

struct F64BiasParams {
    Ptr<double, Access.Read> bias;
    uint has_bias;
}

struct LinEpF64 : ILinearEp<double> {
    typealias Params = F64BiasParams;
    [ForceInline] static bool isIdentity(F64BiasParams p) { return p.has_bias == 0u; }
    [ForceInline] static double apply(double v, uint row, uint col, F64BiasParams p) {
        return (p.has_bias != 0u) ? (v + p.bias[col]) : v;
    }
}

// ============================================================================
// 1. Streaming GEMV (rows < 4): 4-col register blocking, zero packing overhead
// ============================================================================
void gemv_4rows<Acc : __BuiltinFloatingPointType,
                TX : ILinearElem<Acc>, TW : ILinearElem<Acc>, TY : ILinearElem<Acc>,
                Ep : ILinearEp<Acc>>(
    Ptr<TX.Storage, Access.Read> xr,
    Ptr<TW.Storage, Access.Read> w, uint w_stride,
    Ptr<TY.Storage> yr,
    uint row, uint col, uint k, Ep.Params ep)
{
    uint64_t ws = uint64_t(w_stride);
    Ptr<TW.Storage, Access.Read> w0 = w + uint64_t(col + 0u) * ws;
    Ptr<TW.Storage, Access.Read> w1 = w + uint64_t(col + 1u) * ws;
    Ptr<TW.Storage, Access.Read> w2 = w + uint64_t(col + 2u) * ws;
    Ptr<TW.Storage, Access.Read> w3 = w + uint64_t(col + 3u) * ws;
    Acc s0 = Acc(0), s1 = Acc(0), s2 = Acc(0), s3 = Acc(0);
    for (uint i = 0u; i < k; ++i) {
        Acc xv = TX::toAcc(xr[i]);
        s0 += xv * TW::toAcc(w0[i]);
        s1 += xv * TW::toAcc(w1[i]);
        s2 += xv * TW::toAcc(w2[i]);
        s3 += xv * TW::toAcc(w3[i]);
    }
    yr[col + 0u] = TY::fromAcc(Ep::apply(s0, row, col + 0u, ep));
    yr[col + 1u] = TY::fromAcc(Ep::apply(s1, row, col + 1u, ep));
    yr[col + 2u] = TY::fromAcc(Ep::apply(s2, row, col + 2u, ep));
    yr[col + 3u] = TY::fromAcc(Ep::apply(s3, row, col + 3u, ep));
}

void gemv_1row<Acc : __BuiltinFloatingPointType,
               TX : ILinearElem<Acc>, TW : ILinearElem<Acc>, TY : ILinearElem<Acc>,
               Ep : ILinearEp<Acc>>(
    Ptr<TX.Storage, Access.Read> xr,
    Ptr<TW.Storage, Access.Read> wc,
    Ptr<TY.Storage> yr,
    uint row, uint col, uint k, Ep.Params ep)
{
    Acc s = Acc(0);
    for (uint i = 0u; i < k; ++i) s += TX::toAcc(xr[i]) * TW::toAcc(wc[i]);
    yr[col] = TY::fromAcc(Ep::apply(s, row, col, ep));
}

// ============================================================================
// 2. Scatter-Free & Gather-Free Register-Blocked Packers
// ============================================================================
[ForceInline] void transpose4x4_store<T : __BuiltinFloatingPointType>(
    vector<T, 4> r0, vector<T, 4> r1, vector<T, 4> r2, vector<T, 4> r3,
    Ptr<vector<T, 4>> dst4, uint p, uint W4, uint j4)
{
    dst4[(p + 0u) * W4 + j4] = vector<T, 4>(r0.x, r1.x, r2.x, r3.x);
    dst4[(p + 1u) * W4 + j4] = vector<T, 4>(r0.y, r1.y, r2.y, r3.y);
    dst4[(p + 2u) * W4 + j4] = vector<T, 4>(r0.z, r1.z, r2.z, r3.z);
    dst4[(p + 3u) * W4 + j4] = vector<T, 4>(r0.w, r1.w, r2.w, r3.w);
}

[ForceInline] void transpose4x8_store<T : __BuiltinFloatingPointType>(
    vector<T, 4> a0, vector<T, 4> a1, vector<T, 4> a2, vector<T, 4> a3,
    vector<T, 4> a4, vector<T, 4> a5, vector<T, 4> a6, vector<T, 4> a7,
    Ptr<vector<T, 4>> dst4, uint p, uint W4, uint j4)
{
    dst4[(p + 0u) * W4 + j4]      = vector<T, 4>(a0.x, a1.x, a2.x, a3.x);
    dst4[(p + 0u) * W4 + j4 + 1u] = vector<T, 4>(a4.x, a5.x, a6.x, a7.x);
    dst4[(p + 1u) * W4 + j4]      = vector<T, 4>(a0.y, a1.y, a2.y, a3.y);
    dst4[(p + 1u) * W4 + j4 + 1u] = vector<T, 4>(a4.y, a5.y, a6.y, a7.y);
    dst4[(p + 2u) * W4 + j4]      = vector<T, 4>(a0.z, a1.z, a2.z, a3.z);
    dst4[(p + 2u) * W4 + j4 + 1u] = vector<T, 4>(a4.z, a5.z, a6.z, a7.z);
    dst4[(p + 3u) * W4 + j4]      = vector<T, 4>(a0.w, a1.w, a2.w, a3.w);
    dst4[(p + 3u) * W4 + j4 + 1u] = vector<T, 4>(a4.w, a5.w, a6.w, a7.w);
}

[ForceInline] vector<Acc, 4> load4_opt<Acc : __BuiltinFloatingPointType,
                                       T : ILinearElem<Acc>, let ALIGNED : bool>(
    Ptr<T.Storage, Access.Read> p)
{
    if (ALIGNED) return T::load4Aligned(p);
    return T::load4(p);
}

[ForceInline] uint pack_b_vec<Acc : __BuiltinFloatingPointType, T : ILinearElem<Acc>,
                              let NR : int, let ALIGNED : bool>(
    Ptr<T.Storage, Access.Read> src, uint64_t s64, uint col0, uint nr,
    uint64_t k64, uint kc, Ptr<vector<Acc, 4>> dst4)
{
    static const uint W4 = uint(NR) >> 2u;
    uint kc8 = kc & ~7u;
    uint kc4 = kc & ~3u;
    uint j = 0u;
    for (; nr - j >= 8u; j += 8u) {
        Ptr<T.Storage, Access.Read> s0 = src + uint64_t(col0 + j + 0u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s1 = src + uint64_t(col0 + j + 1u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s2 = src + uint64_t(col0 + j + 2u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s3 = src + uint64_t(col0 + j + 3u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s4 = src + uint64_t(col0 + j + 4u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s5 = src + uint64_t(col0 + j + 5u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s6 = src + uint64_t(col0 + j + 6u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s7 = src + uint64_t(col0 + j + 7u) * s64 + k64;
        uint j4 = j >> 2u;
        uint p = 0u;
        for (; p < kc8; p += 8u) {
            vector<Acc, 4> a0 = load4_opt<Acc, T, ALIGNED>(s0 + p), a1 = load4_opt<Acc, T, ALIGNED>(s1 + p);
            vector<Acc, 4> a2 = load4_opt<Acc, T, ALIGNED>(s2 + p), a3 = load4_opt<Acc, T, ALIGNED>(s3 + p);
            vector<Acc, 4> a4 = load4_opt<Acc, T, ALIGNED>(s4 + p), a5 = load4_opt<Acc, T, ALIGNED>(s5 + p);
            vector<Acc, 4> a6 = load4_opt<Acc, T, ALIGNED>(s6 + p), a7 = load4_opt<Acc, T, ALIGNED>(s7 + p);
            vector<Acc, 4> b0 = load4_opt<Acc, T, ALIGNED>(s0 + p + 4u), b1 = load4_opt<Acc, T, ALIGNED>(s1 + p + 4u);
            vector<Acc, 4> b2 = load4_opt<Acc, T, ALIGNED>(s2 + p + 4u), b3 = load4_opt<Acc, T, ALIGNED>(s3 + p + 4u);
            vector<Acc, 4> b4 = load4_opt<Acc, T, ALIGNED>(s4 + p + 4u), b5 = load4_opt<Acc, T, ALIGNED>(s5 + p + 4u);
            vector<Acc, 4> b6 = load4_opt<Acc, T, ALIGNED>(s6 + p + 4u), b7 = load4_opt<Acc, T, ALIGNED>(s7 + p + 4u);
            transpose4x8_store<Acc>(a0, a1, a2, a3, a4, a5, a6, a7, dst4, p, W4, j4);
            transpose4x8_store<Acc>(b0, b1, b2, b3, b4, b5, b6, b7, dst4, p + 4u, W4, j4);
        }
        for (; p < kc4; p += 4u) {
            transpose4x8_store<Acc>(
                load4_opt<Acc, T, ALIGNED>(s0 + p), load4_opt<Acc, T, ALIGNED>(s1 + p),
                load4_opt<Acc, T, ALIGNED>(s2 + p), load4_opt<Acc, T, ALIGNED>(s3 + p),
                load4_opt<Acc, T, ALIGNED>(s4 + p), load4_opt<Acc, T, ALIGNED>(s5 + p),
                load4_opt<Acc, T, ALIGNED>(s6 + p), load4_opt<Acc, T, ALIGNED>(s7 + p),
                dst4, p, W4, j4);
        }
        for (; p < kc; ++p) {
            dst4[p * W4 + j4]      = vector<Acc, 4>(T::toAcc(s0[p]), T::toAcc(s1[p]),
                                                    T::toAcc(s2[p]), T::toAcc(s3[p]));
            dst4[p * W4 + j4 + 1u] = vector<Acc, 4>(T::toAcc(s4[p]), T::toAcc(s5[p]),
                                                    T::toAcc(s6[p]), T::toAcc(s7[p]));
        }
    }
    for (; nr - j >= 4u; j += 4u) {
        Ptr<T.Storage, Access.Read> s0 = src + uint64_t(col0 + j + 0u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s1 = src + uint64_t(col0 + j + 1u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s2 = src + uint64_t(col0 + j + 2u) * s64 + k64;
        Ptr<T.Storage, Access.Read> s3 = src + uint64_t(col0 + j + 3u) * s64 + k64;
        uint j4 = j >> 2u;
        uint p = 0u;
        for (; p < kc4; p += 4u) {
            transpose4x4_store<Acc>(
                load4_opt<Acc, T, ALIGNED>(s0 + p), load4_opt<Acc, T, ALIGNED>(s1 + p),
                load4_opt<Acc, T, ALIGNED>(s2 + p), load4_opt<Acc, T, ALIGNED>(s3 + p),
                dst4, p, W4, j4);
        }
        for (; p < kc; ++p) {
            dst4[p * W4 + j4] = vector<Acc, 4>(T::toAcc(s0[p]), T::toAcc(s1[p]),
                                               T::toAcc(s2[p]), T::toAcc(s3[p]));
        }
    }
    return j;
}

public void pack_b_impl<Acc : __BuiltinFloatingPointType, T : ILinearElem<Acc>,
                        let NR : int, let ALLOW_ALIGNED : bool = true>(
    Ptr<T.Storage, Access.Read> src, uint stride, uint col0, uint nr,
    uint k0, uint kc, Ptr<vector<Acc, 4>> dst4, bool aligned_src = false)
{
    uint64_t s64 = uint64_t(stride);
    uint64_t k64 = uint64_t(k0);
    Ptr<Acc> dst = Ptr<Acc>(dst4);
    uint j = (ALLOW_ALIGNED && aligned_src && (k0 & 3u) == 0u && (stride & 3u) == 0u)
                 ? pack_b_vec<Acc, T, NR, true>(src, s64, col0, nr, k64, kc, dst4)
                 : pack_b_vec<Acc, T, NR, false>(src, s64, col0, nr, k64, kc, dst4);
    for (; j < nr; ++j) {
        Ptr<T.Storage, Access.Read> sj = src + uint64_t(col0 + j) * s64 + k64;
        for (uint p = 0u; p < kc; ++p) dst[p * uint(NR) + j] = T::toAcc(sj[p]);
    }
    if (nr < uint(NR)) {
        for (uint p = 0u; p < kc; ++p) {
            for (uint jj = nr; jj < uint(NR); ++jj) dst[p * uint(NR) + jj] = Acc(0);
        }
    }
}

void pack_a_rows<Acc : __BuiltinFloatingPointType, T : ILinearElem<Acc>, let AP_STRIDE : uint>(
    Ptr<T.Storage, Access.Read> src, uint stride, uint row0, uint rows, uint pad_to,
    uint k0, uint kc, Ptr<Acc> dst)
{
    uint64_t s64 = uint64_t(stride);
    uint64_t k64 = uint64_t(k0);
    for (uint r = 0u; r < rows; ++r) {
        Ptr<T.Storage, Access.Read> sr = src + uint64_t(row0 + r) * s64 + k64;
        Ptr<Acc> dr = dst + r * AP_STRIDE;
        for (uint p = 0u; p < kc; ++p) dr[p] = T::toAcc(sr[p]);
    }
    for (uint r = rows; r < pad_to; ++r) {
        Ptr<Acc> dr = dst + r * AP_STRIDE;
        for (uint p = 0u; p < kc; ++p) dr[p] = Acc(0);
    }
}

// ============================================================================
// 3. Unified Zero-Spill L1-Packed BLIS Outer-Product Microkernels
// ============================================================================
[ForceInline] void gemm_mk_rank1<Acc : __BuiltinFloatingPointType, let MR : int, let NR : int>(
    Ptr<Acc, Access.Read> arow[MR], Ptr<Acc, Access.Read> bp, uint64_t p, inout Acc c[MR * NR])
{
    Ptr<Acc, Access.Read> brow = bp + p * uint64_t(NR);
    [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) {
        Acc av = arow[r][p];
        for (uint j = 0u; j < uint(NR); ++j) {
            c[r * uint(NR) + j] += av * brow[j];
        }
    }
}

void gemm_mk_impl<Acc : __BuiltinFloatingPointType, let MR : int, let NR : int,
                  let ZERO_INIT : bool, let IS_F64 : bool>(
    Ptr<Acc, Access.Read> ap, uint lda, Ptr<Acc, Access.Read> bp,
    Ptr<Acc, Access.Read> c_src, uint lds, Ptr<Acc> c_dst, uint ldd, uint kc)
{
    uint64_t lda64 = uint64_t(lda);
    uint64_t lds64 = uint64_t(lds);
    uint64_t ldd64 = uint64_t(ldd);
    uint64_t kc64 = uint64_t(kc);
    Ptr<Acc, Access.Read> arow[MR];
    [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) arow[r] = ap + uint64_t(r) * lda64;
    if (IS_F64 && NR < 32) {
        static const uint W4 = uint(NR) >> 2u;
        vector<Acc, 4> c[MR * (NR / 4)];
        if (ZERO_INIT) {
            [ForceUnroll] for (uint i = 0u; i < uint(MR) * W4; ++i) c[i] = vector<Acc, 4>(Acc(0));
        } else {
            [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) {
                Ptr<Acc, Access.Read> cr = c_src + uint64_t(r) * lds64;
                [ForceUnroll] for (uint j = 0u; j < W4; ++j)
                    c[r * W4 + j] = vector<Acc, 4>(cr[j*4u], cr[j*4u+1u], cr[j*4u+2u], cr[j*4u+3u]);
            }
        }
        Ptr<vector<Acc, 4>, Access.Read> bp4 = Ptr<vector<Acc, 4>, Access.Read>(bp);
        for (uint p = 0u; p < kc; ++p) {
            Ptr<vector<Acc, 4>, Access.Read> brow4 = bp4 + p * W4;
            Acc a[MR];
            [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) a[r] = arow[r][p];
            [ForceUnroll] for (uint j = 0u; j < W4; ++j) {
                vector<Acc, 4> b = brow4[j];
                [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) {
                    c[r * W4 + j] += a[r] * b;
                }
            }
        }
        [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) {
            Ptr<Acc> cr = c_dst + uint64_t(r) * ldd64;
            [ForceUnroll] for (uint j = 0u; j < W4; ++j) {
                vector<Acc, 4> v = c[r * W4 + j];
                cr[j*4u+0u] = v.x; cr[j*4u+1u] = v.y; cr[j*4u+2u] = v.z; cr[j*4u+3u] = v.w;
            }
        }
        return;
    }

    Acc c[MR * NR];
    if (ZERO_INIT) {
        for (uint i = 0u; i < uint(MR * NR); ++i) c[i] = Acc(0);
    } else {
        for (uint r = 0u; r < uint(MR); ++r) {
            Ptr<Acc, Access.Read> cr = c_src + uint64_t(r) * lds64;
            for (uint j = 0u; j < uint(NR); ++j) c[r * uint(NR) + j] = cr[j];
        }
    }
    if (!IS_F64 && NR >= 64) {
        uint64_t p = 0ULL;
        for (; kc64 - p >= 4ULL; p += 4ULL) {
            [ForceUnroll] for (uint64_t u = 0ULL; u < 4ULL; ++u) {
                gemm_mk_rank1<Acc, MR, NR>(arow, bp, p + u, c);
            }
        }
        for (; p < kc64; ++p) {
            gemm_mk_rank1<Acc, MR, NR>(arow, bp, p, c);
        }
    } else {
        for (uint64_t p = 0ULL; p < kc64; ++p) {
            Ptr<Acc, Access.Read> brow = bp + p * uint64_t(NR);
            Acc a[MR];
            [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) a[r] = arow[r][p];
            for (uint j = 0u; j < uint(NR); ++j) {
                Acc b = brow[j];
                [ForceUnroll] for (uint r = 0u; r < uint(MR); ++r) {
                    c[r * uint(NR) + j] += a[r] * b;
                }
            }
        }
    }
    for (uint r = 0u; r < uint(MR); ++r) {
        Ptr<Acc> cr = c_dst + uint64_t(r) * ldd64;
        for (uint j = 0u; j < uint(NR); ++j) cr[j] = c[r * uint(NR) + j];
    }
}

public void gemm_mk_f32<let MR : int, let NR : int, let ZERO_INIT : bool>(
    Ptr<float, Access.Read> ap, uint lda, Ptr<float, Access.Read> bp,
    Ptr<float, Access.Read> c_src, uint lds, Ptr<float> c_dst, uint ldd, uint kc)
{
    gemm_mk_impl<float, MR, NR, ZERO_INIT, false>(ap, lda, bp, c_src, lds, c_dst, ldd, kc);
}

// Split an MC panel for MR == 6 into 6-row tiles + 4-row tail tiles (rem==2 -> 4+4).
[ForceInline] uint mc_split_m6(uint mc) {
    uint rem = mc % 6u;
    return (rem == 2u && mc >= 8u) ? (mc - 8u) : (mc - rem);
}

void linear_mc_step<Acc : __BuiltinFloatingPointType, let TILE_MR : int, let NR : int,
                    let AP_STRIDE : uint, let IS_F64 : bool,
                    TX : ILinearElem<Acc>, TY : ILinearElem<Acc>, Ep : ILinearEp<Acc>,
                    let ZERO_INIT : bool>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<Acc> ap, Ptr<Acc, Access.Read> ap_rd, Ptr<Acc> bp, Ptr<Acc> c_tile,
    Ptr<TY.Storage> y, uint y_stride,
    uint row0, uint mr, uint col0, uint nr, uint k0, uint kc, bool last_k, Ep.Params ep)
{
    bool direct_y = last_k && TY.kIsNative && Ep::isIdentity(ep) &&
                    mr == uint(TILE_MR) && nr == uint(NR);
    Ptr<Acc> c_dst = direct_y
        ? (Ptr<Acc>(y) + uint64_t(row0) * uint64_t(y_stride) + uint64_t(col0))
        : c_tile;
    uint ldd = direct_y ? y_stride : uint(NR);

    Ptr<Acc, Access.Read> bp_rd = Ptr<Acc, Access.Read>(bp);
    Ptr<Acc, Access.Read> ct_rd = Ptr<Acc, Access.Read>(c_tile);
    if (TX.kIsNative && mr == uint(TILE_MR)) {
        Ptr<Acc, Access.Read> xp =
            Ptr<Acc, Access.Read>(x) + uint64_t(row0) * uint64_t(x_stride) + uint64_t(k0);
        gemm_mk_impl<Acc, TILE_MR, NR, ZERO_INIT, IS_F64>(
            xp, x_stride, bp_rd, ct_rd, uint(NR), c_dst, ldd, kc);
    } else {
        pack_a_rows<Acc, TX, AP_STRIDE>(x, x_stride, row0, mr, uint(TILE_MR), k0, kc, ap);
        gemm_mk_impl<Acc, TILE_MR, NR, ZERO_INIT, IS_F64>(
            ap_rd, AP_STRIDE, bp_rd, ct_rd, uint(NR), c_dst, ldd, kc);
    }
    if (last_k && !direct_y) {
        for (uint r = 0u; r < mr; ++r) {
            uint rr = row0 + r;
            Ptr<TY.Storage> yr = y + uint64_t(rr) * uint64_t(y_stride) + uint64_t(col0);
            for (uint j = 0u; j < nr; ++j)
                yr[j] = TY::fromAcc(Ep::apply(c_tile[r * uint(NR) + j], rr, col0 + j, ep));
        }
    }
}

void linear_mc_panel<Acc : __BuiltinFloatingPointType, let MR : int, let NR : int,
                     let AP_STRIDE : uint, let IS_F64 : bool,
                     TX : ILinearElem<Acc>, TY : ILinearElem<Acc>, Ep : ILinearEp<Acc>,
                     let ZERO_INIT : bool>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<Acc> ap, Ptr<Acc, Access.Read> ap_rd, Ptr<Acc> bp, Ptr<Acc> c_buf,
    Ptr<TY.Storage> y, uint y_stride,
    uint rb, uint mc, uint cb, uint nr, uint k0, uint kc, bool last_k, Ep.Params ep)
{
    if (MR == 6) {
        uint m6 = mc_split_m6(mc);
        uint rm = 0u;
        for (; rm < m6; rm += 6u) {
            linear_mc_step<Acc, 6, NR, AP_STRIDE, IS_F64, TX, TY, Ep, ZERO_INIT>(
                x, x_stride, ap, ap_rd, bp, c_buf + rm * uint(NR), y, y_stride,
                rb + rm, 6u, cb, nr, k0, kc, last_k, ep);
        }
        for (; rm < mc; rm += 4u) {
            uint mr = min(4u, mc - rm);
            linear_mc_step<Acc, 4, NR, AP_STRIDE, IS_F64, TX, TY, Ep, ZERO_INIT>(
                x, x_stride, ap, ap_rd, bp, c_buf + rm * uint(NR), y, y_stride,
                rb + rm, mr, cb, nr, k0, kc, last_k, ep);
        }
    } else {
        for (uint rm = 0u; rm < mc; rm += uint(MR)) {
            uint mr = min(uint(MR), mc - rm);
            linear_mc_step<Acc, MR, NR, AP_STRIDE, IS_F64, TX, TY, Ep, ZERO_INIT>(
                x, x_stride, ap, ap_rd, bp, c_buf + rm * uint(NR), y, y_stride,
                rb + rm, mr, cb, nr, k0, kc, last_k, ep);
        }
    }
}

// ============================================================================
// 4. Unified 5-Loop Large-Batch BLIS + Top-Level Floating-Point Linear
// ============================================================================
[ForceInline] void blis_step<Acc : __BuiltinFloatingPointType, let TILE_MR : int, let NR : int,
                             let AP_STRIDE : uint, let IS_F64 : bool,
                             TX : ILinearElem<Acc>, TY : ILinearElem<Acc>, Ep : ILinearEp<Acc>,
                             let PACK_A : bool>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<Acc> ap_wr, Ptr<Acc, Access.Read> ap_rd, Ptr<Acc> bp, Ptr<Acc> ct_ptr,
    Ptr<TY.Storage> y, uint y_stride,
    uint row0, uint rm, uint mr, uint cb, uint nr, uint k0, uint kc,
    bool first, bool last, Ep.Params ep)
{
    Ptr<Acc, Access.Read> bp_rd = Ptr<Acc, Access.Read>(bp);
    if (mr == uint(TILE_MR) && nr == uint(NR)) {
        Ptr<Acc> ytile = Ptr<Acc>(y) + uint64_t(row0) * uint64_t(y_stride) + uint64_t(cb);
        Ptr<Acc, Access.Read> yt_rd = Ptr<Acc, Access.Read>(ytile);
        Ptr<Acc, Access.Read> aptr = PACK_A
            ? (ap_rd + rm * AP_STRIDE)
            : (Ptr<Acc, Access.Read>(x) + uint64_t(row0) * uint64_t(x_stride) + uint64_t(k0));
        uint lda = PACK_A ? AP_STRIDE : x_stride;
        if (first) gemm_mk_impl<Acc, TILE_MR, NR, true, IS_F64>(aptr, lda, bp_rd, yt_rd, y_stride, ytile, y_stride, kc);
        else       gemm_mk_impl<Acc, TILE_MR, NR, false, IS_F64>(aptr, lda, bp_rd, yt_rd, y_stride, ytile, y_stride, kc);
        if (last && !Ep::isIdentity(ep)) {
            for (uint r = 0u; r < uint(TILE_MR); ++r) {
                Ptr<Acc> yr = ytile + uint64_t(r) * uint64_t(y_stride);
                for (uint j = 0u; j < uint(NR); ++j) yr[j] = Ep::apply(yr[j], row0 + r, cb + j, ep);
            }
        }
        return;
    }
    if (!first) {
        for (uint r = 0u; r < mr; ++r) {
            Ptr<Acc> yr = Ptr<Acc>(y) + uint64_t(row0 + r) * uint64_t(y_stride) + uint64_t(cb);
            for (uint j = 0u; j < nr; ++j) ct_ptr[r * uint(NR) + j] = yr[j];
            for (uint j = nr; j < uint(NR); ++j) ct_ptr[r * uint(NR) + j] = Acc(0);
        }
    }
    Ptr<Acc, Access.Read> aptr = ap_rd + rm * AP_STRIDE;
    if (!PACK_A) {
        pack_a_rows<Acc, TX, AP_STRIDE>(x, x_stride, row0, mr, uint(TILE_MR), k0, kc, ap_wr);
        aptr = ap_rd;
    }
    Ptr<Acc, Access.Read> ct_rd = Ptr<Acc, Access.Read>(ct_ptr);
    if (first) gemm_mk_impl<Acc, TILE_MR, NR, true, IS_F64>(aptr, AP_STRIDE, bp_rd, ct_rd, uint(NR), ct_ptr, uint(NR), kc);
    else       gemm_mk_impl<Acc, TILE_MR, NR, false, IS_F64>(aptr, AP_STRIDE, bp_rd, ct_rd, uint(NR), ct_ptr, uint(NR), kc);
    for (uint r = 0u; r < mr; ++r) {
        Ptr<Acc> yr = Ptr<Acc>(y) + uint64_t(row0 + r) * uint64_t(y_stride) + uint64_t(cb);
        if (last && !Ep::isIdentity(ep)) {
            for (uint j = 0u; j < nr; ++j) yr[j] = Ep::apply(ct_ptr[r * uint(NR) + j], row0 + r, cb + j, ep);
        } else {
            for (uint j = 0u; j < nr; ++j) yr[j] = ct_ptr[r * uint(NR) + j];
        }
    }
}

void blis_large<Acc : __BuiltinFloatingPointType, let MR : int, let NR : int,
                let AP_STRIDE : uint, let IS_F64 : bool,
                TX : ILinearElem<Acc>, TW : ILinearElem<Acc>, TY : ILinearElem<Acc>,
                Ep : ILinearEp<Acc>>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<TW.Storage, Access.Read> w, uint w_stride,
    Ptr<TY.Storage> y, uint y_stride,
    uint r0, uint r1, uint c0, uint c1, uint k,
    Ep.Params ep, bool aligned_w, Ptr<uint8_t> scratch)
{
    static const int kNcTiles = (IS_F64 || !TX.kIsNative) ? 2 : 1;
    static const uint kNC = uint(kNcTiles * NR);
    static const uint kMcBlis = 192u;
    static const uint kMbBlis = 1024u;
    static const bool kPackA = !TX.kIsNative;
    static const uint kElemBytes = IS_F64 ? 8u : 4u;
    static const uint kBpBytes = uint(kNcTiles) * kKC * uint(NR) * kElemBytes;
    Ptr<vector<Acc, 4>> bp_all = Ptr<vector<Acc, 4>>(scratch);
    Ptr<Acc> bp_base = Ptr<Acc>(scratch);
    Ptr<Acc> ap_wr = Ptr<Acc>(scratch + kBpBytes);
    Ptr<Acc, Access.Read> ap_rd = Ptr<Acc, Access.Read>(scratch + kBpBytes);
    Acc c_tail[MR * NR];
    c_tail[0] = Acc(0);
    Ptr<Acc> ct_ptr = &c_tail[0];

    for (uint jc = c0; jc < c1;) {
        uint nc = min(kNC, c1 - jc);
        uint n_tiles = (nc + uint(NR) - 1u) / uint(NR);
        for (uint rb = r0; rb < r1;) {
            uint mb = min(kMbBlis, r1 - rb);
            for (uint k0 = 0u; k0 < k;) {
                uint kc = min(kKC, k - k0);
                bool first = (k0 == 0u);
                bool last = (k0 + kc == k);
                for (uint t = 0u; t < n_tiles; ++t) {
                    uint cb = jc + t * uint(NR);
                    uint nr = min(uint(NR), c1 - cb);
                    pack_b_impl<Acc, TW, NR>(w, w_stride, cb, nr, k0, kc,
                                             bp_all + t * kKC * (uint(NR) >> 2u), aligned_w);
                }
                for (uint ic = 0u; ic < mb;) {
                    uint mc = min(kMcBlis, mb - ic);
                    uint row_base = rb + ic;
                    if (kPackA)
                        pack_a_rows<Acc, TX, AP_STRIDE>(x, x_stride, row_base, mc, mc + 3u, k0, kc, ap_wr);
                    uint m6 = mc_split_m6(mc);
                    for (uint t = 0u; t < n_tiles; ++t) {
                        uint cb = jc + t * uint(NR);
                        uint nr = min(uint(NR), c1 - cb);
                        Ptr<Acc> bp = bp_base + t * kKC * uint(NR);
                        uint rm = 0u;
                        if (nr == uint(NR)) {
                            for (; rm < m6; rm += 6u) {
                                blis_step<Acc, 6, NR, AP_STRIDE, IS_F64, TX, TY, Ep, kPackA>(
                                    x, x_stride, ap_wr, ap_rd, bp, ct_ptr, y, y_stride,
                                    row_base + rm, rm, 6u, cb, nr, k0, kc, first, last, ep);
                            }
                        }
                        for (; rm < mc;) {
                            uint mr = min(4u, mc - rm);
                            blis_step<Acc, 4, NR, AP_STRIDE, IS_F64, TX, TY, Ep, kPackA>(
                                x, x_stride, ap_wr, ap_rd, bp, ct_ptr, y, y_stride,
                                row_base + rm, rm, mr, cb, nr, k0, kc, first, last, ep);
                            rm += mr;
                        }
                    }
                    ic += mc;
                }
                k0 += kc;
            }
            rb += mb;
        }
        jc += nc;
    }
}

void linear_slice_impl<Acc : __BuiltinFloatingPointType, let MR : int, let NR : int,
                       let AP_STRIDE : uint, let IS_F64 : bool,
                       TX : ILinearElem<Acc>, TW : ILinearElem<Acc>, TY : ILinearElem<Acc>,
                       Ep : ILinearEp<Acc>>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<TW.Storage, Access.Read> w, uint w_stride,
    Ptr<TY.Storage> y, uint y_stride,
    uint r0, uint r1, uint c0, uint c1, uint k,
    Ep.Params ep, Ptr<uint8_t> scratch,
    bool stream_weights, bool aligned_w)
{
    static_assert(NR > 0 && (NR % 4) == 0, "NR must be a positive multiple of 4");
    static_assert(VELRI_MC % MR == 0, "VELRI_MC must be divisible by MR");
    if (r0 >= r1 || c0 >= c1) return;
    uint nrows = r1 - r0;
    if (nrows < kGemvRowThreshold || k == 0u) {
        for (uint r = r0; r < r1; ++r) {
            Ptr<TX.Storage, Access.Read> xr = x + uint64_t(r) * uint64_t(x_stride);
            Ptr<TY.Storage> yr = y + uint64_t(r) * uint64_t(y_stride);
            if (stream_weights) {
                for (uint c = c0; c < c1; ++c)
                    gemv_1row<Acc, TX, TW, TY, Ep>(
                        xr, w + uint64_t(c) * uint64_t(w_stride), yr, r, c, k, ep);
                continue;
            }
            uint c = c0;
            for (; c1 - c >= 4u; c += 4u)
                gemv_4rows<Acc, TX, TW, TY, Ep>(xr, w, w_stride, yr, r, c, k, ep);
            for (; c < c1; ++c)
                gemv_1row<Acc, TX, TW, TY, Ep>(
                    xr, w + uint64_t(c) * uint64_t(w_stride), yr, r, c, k, ep);
        }
        return;
    }
    if (MR == 6 && TY.kIsNative && nrows > kMC) {
        blis_large<Acc, MR, NR, AP_STRIDE, IS_F64, TX, TW, TY, Ep>(
            x, x_stride, w, w_stride, y, y_stride, r0, r1, c0, c1, k, ep, aligned_w, scratch);
        return;
    }

    static const uint kElemBytes = IS_F64 ? 8u : 4u;
    static const uint kBpBytes = kKC * uint(NR) * kElemBytes;
    static const uint kApBytes = ((uint(MR) * AP_STRIDE * kElemBytes) + 63u) & ~63u;
    Ptr<vector<Acc, 4>> bp4 = Ptr<vector<Acc, 4>>(scratch);
    Ptr<Acc> bp = Ptr<Acc>(scratch);
    Ptr<Acc> ap_wr = Ptr<Acc>(scratch + kBpBytes);
    Ptr<Acc, Access.Read> ap_rd = Ptr<Acc, Access.Read>(scratch + kBpBytes);
    Ptr<Acc> cb_ptr = Ptr<Acc>(scratch + kBpBytes + kApBytes);

    for (uint cb = c0; cb < c1;) {
        uint nr = min(uint(NR), c1 - cb);
        for (uint rb = r0; rb < r1;) {
            uint mc = min(kMC, r1 - rb);
            for (uint k0 = 0u; k0 < k;) {
                uint kc = min(kKC, k - k0);
                pack_b_impl<Acc, TW, NR>(w, w_stride, cb, nr, k0, kc, bp4, aligned_w);
                bool last = (k0 + kc == k);
                if (k0 == 0u) {
                    linear_mc_panel<Acc, MR, NR, AP_STRIDE, IS_F64, TX, TY, Ep, true>(
                        x, x_stride, ap_wr, ap_rd, bp, cb_ptr, y, y_stride,
                        rb, mc, cb, nr, k0, kc, last, ep);
                } else {
                    linear_mc_panel<Acc, MR, NR, AP_STRIDE, IS_F64, TX, TY, Ep, false>(
                        x, x_stride, ap_wr, ap_rd, bp, cb_ptr, y, y_stride,
                        rb, mc, cb, nr, k0, kc, last, ep);
                }
                k0 += kc;
            }
            rb += mc;
        }
        cb += nr;
    }
}

public void linear_slice_cpu<let MR : int, let NR : int,
                             TX : ILinearElem<float>, TW : ILinearElem<float>>(
    Ptr<TX.Storage, Access.Read> x, uint x_stride,
    Ptr<TW.Storage, Access.Read> w, uint w_stride,
    Ptr<float> y, uint y_stride,
    uint r0, uint r1, uint c0, uint c1, uint k,
    EpilogueParams ep, Ptr<uint8_t> scratch,
    bool stream_weights = false, bool aligned_w = false)
{
    linear_slice_impl<float, MR, NR, kApStrideF32, false, TX, TW, LinF32, LinEpF32>(
        x, x_stride, w, w_stride, y, y_stride, r0, r1, c0, c1, k,
        ep, scratch, stream_weights, aligned_w);
}

public void linear_f64_slice_cpu<let MR : int, let NR : int>(
    Ptr<double, Access.Read> x, uint x_stride,
    Ptr<double, Access.Read> w, uint w_stride,
    Ptr<double, Access.Read> bias, uint flags,
    Ptr<double> y, uint y_stride,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch,
    bool stream_weights = false, bool aligned_w = false)
{
    F64BiasParams ep;
    ep.bias = bias;
    ep.has_bias = flags & kEpFlagBias;
    linear_slice_impl<double, MR, NR, kApStrideF64, true, LinF64, LinF64, LinF64, LinEpF64>(
        x, x_stride, w, w_stride, y, y_stride, r0, r1, c0, c1, k,
        ep, scratch, stream_weights, aligned_w);
}
