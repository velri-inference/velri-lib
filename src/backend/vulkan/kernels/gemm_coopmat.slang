// Vulkan cooperative matrix shared-memory GEMM for FP16, BF16 and W8A8.
// Requires 32-lane subgroups (gated on subgroup_size == 32 in device.c).
import numeric;
import epilogue;
import vk_common;

// One extra uint4 per row avoids bank conflicts in subgroup matrix loads.
static const uint kCmShortStrideU4 = 9u;
static const uint kCmSmemStrideU4 = 5u;

// Unified A+B shared-memory buffers allow EP_BATCH=2 epilogue staging without
// adding extra groupshared footprint on top of the mainloop tile.
groupshared uint4 s_cm128_ab[(128u + 128u) * kCmSmemStrideU4];
groupshared uint4 s_cm128_k128_ab[(128u + 128u) * kCmShortStrideU4];
groupshared uint4 s_cm64x128_ab[(64u + 128u) * kCmSmemStrideU4];
groupshared uint4 s_cm128x64_k128_ab[(128u + 64u) * kCmShortStrideU4];
groupshared uint4 s_cm64_ab[(64u + 64u) * kCmSmemStrideU4];
groupshared uint4 s_cm64_k128_ab[(64u + 64u) * kCmShortStrideU4];
groupshared uint4 s_short_ab[(64u + 32u) * kCmShortStrideU4];

// A tile of eight elements occupies one uint4 after packing. With F32 inputs
// the global tile is twice as large; conversion happens in registers.
uint4 load_coop_tile<let PACK_F32 : bool, let PACK_BF16 : bool = false>(Ptr<uint4, Access.Read> base, uint64_t tile) {
    if (PACK_F32) {
        Ptr<float4, Access.Read> p = Ptr<float4, Access.Read>(base) + tile * 2u;
        float4 lo = load_a16(p);
        float4 hi = load_a16(p + 1u);
        if (PACK_BF16) {
            return VecIOBF16::pack(lo, hi);
        }
        uint4 a = f32tof16(lo);
        uint4 b = f32tof16(hi);
        return uint4(a.x | (a.y << 16u), a.z | (a.w << 16u),
                     b.x | (b.y << 16u), b.z | (b.w << 16u));
    }
    return load_a16(base + tile);
}

uint4 load_u4_safe<let ELEM_BYTES : int, let PACK_F32 : bool, let PACK_BF16 : bool = false>(
    Ptr<uint8_t, Access.Read> base_b, uint row, uint row_lim,
    uint k_elem, uint k_lim, uint stride_elems, bool aligned16)
{
    if (row >= row_lim || k_elem >= k_lim) return uint4(0u);
    if (PACK_F32) {
        Ptr<float, Access.Read> p = Ptr<float, Access.Read>(base_b) + uint64_t(row) * stride_elems + k_elem;
        uint4 packed = 0u;
        [ForceUnroll] for (uint i = 0u; i < 8u; ++i) {
            if (i < k_lim - k_elem) {
                uint bits16 = PACK_BF16 ? uint(ElemBF16::fromF32(p[i])) : f32tof16(p[i]);
                packed[i / 2u] |= bits16 << ((i % 2u) * 16u);
            }
        }
        return packed;
    }
    uint elems_per_u4 = uint(16 / ELEM_BYTES);
    uint64_t byte_off = (uint64_t(row) * uint64_t(stride_elems) + uint64_t(k_elem)) * uint64_t(ELEM_BYTES);
    if (aligned16 && (k_elem + elems_per_u4 <= k_lim)) {
        return load_a16(Ptr<uint4, Access.Read>(base_b + byte_off));
    }
    uint max_bytes = min(16u, (k_lim - k_elem) * uint(ELEM_BYTES));
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    [ForceUnroll] for (uint b = 0u; b < 16u; ++b) {
        if (b < max_bytes) {
            uint v = uint(base_b[byte_off + uint64_t(b)]) << ((b & 3u) << 3u);
            if (b < 4u) w0 |= v;
            else if (b < 8u) w1 |= v;
            else if (b < 12u) w2 |= v;
            else w3 |= v;
        }
    }
    return uint4(w0, w1, w2, w3);
}

interface ICoopSmemTile<let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int> {
    static const uint kStrideU4;
    static void storeA(uint idx, uint4 v);
    static void storeB(uint idx, uint4 v);
    static uint4 readA(uint idx);
    static linalg::CoopMat<T, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA>
        loadMatA<T : ICoopElement, let K_STEP : int>(uint off_u4);
    static linalg::CoopMat<T, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB>
        loadMatB<T : ICoopElement, let K_STEP : int>(uint off_u4);
    static void storeAcc<TAcc : ICoopElement>(
        linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator> mat,
        uint off_u4);
}

#define DEFINE_COOP_SMEM(NAME, SMEM_AB, WGM, WGN, WM, WN, STRIDE)                                 \
struct NAME : ICoopSmemTile<WGM, WGN, WM, WN> {                                                    \
    static const uint kStrideU4 = STRIDE;                                                          \
    static const uint kBaseB = uint(WGM) * STRIDE;                                                 \
    static void storeA(uint idx, uint4 v) { SMEM_AB[idx] = v; }                                    \
    static void storeB(uint idx, uint4 v) { SMEM_AB[kBaseB + idx] = v; }                           \
    static uint4 readA(uint idx) { return SMEM_AB[idx]; }                                          \
    static linalg::CoopMat<T, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA>  \
        loadMatA<T : ICoopElement, let K_STEP : int>(uint off_u4)                                  \
    {                                                                                              \
        uint lay = 0u, str = kStrideU4;                                                            \
        return spirv_asm {                                                                         \
            OpExtension "SPV_KHR_cooperative_matrix";                                              \
            OpCapability CooperativeMatrixKHR;                                                     \
            %ptr : $$Ptr<uint4, Access.ReadWrite, AddressSpace.GroupShared> =                      \
                OpAccessChain &SMEM_AB $off_u4;                                                    \
            result : $$linalg::CoopMat<T, MemoryScope.Subgroup, 16, K_STEP,                        \
                                       linalg::CoopMatMatrixUse.MatrixA> =                         \
                OpCooperativeMatrixLoadKHR %ptr $lay $str;                                         \
        };                                                                                         \
    }                                                                                              \
    static linalg::CoopMat<T, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB>  \
        loadMatB<T : ICoopElement, let K_STEP : int>(uint off_u4)                                  \
    {                                                                                              \
        uint lay = 1u, str = kStrideU4;                                                            \
        uint off = kBaseB + off_u4;                                                                \
        return spirv_asm {                                                                         \
            OpExtension "SPV_KHR_cooperative_matrix";                                              \
            OpCapability CooperativeMatrixKHR;                                                     \
            %ptr : $$Ptr<uint4, Access.ReadWrite, AddressSpace.GroupShared> =                      \
                OpAccessChain &SMEM_AB $off;                                                       \
            result : $$linalg::CoopMat<T, MemoryScope.Subgroup, K_STEP, 16,                        \
                                       linalg::CoopMatMatrixUse.MatrixB> =                         \
                OpCooperativeMatrixLoadKHR %ptr $lay $str;                                         \
        };                                                                                         \
    }                                                                                              \
    static void storeAcc<TAcc : ICoopElement>(                                                     \
        linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16,                                        \
                        linalg::CoopMatMatrixUse.MatrixAccumulator> mat,                           \
        uint off_u4)                                                                               \
    {                                                                                              \
        uint lay = 0u, str = 4u;                                                                   \
        spirv_asm {                                                                                \
            OpExtension "SPV_KHR_cooperative_matrix";                                              \
            OpCapability CooperativeMatrixKHR;                                                     \
            %ptr : $$Ptr<uint4, Access.ReadWrite, AddressSpace.GroupShared> =                      \
                OpAccessChain &SMEM_AB $off_u4;                                                    \
            OpCooperativeMatrixStoreKHR %ptr $mat $lay $str;                                       \
        };                                                                                         \
    }                                                                                              \
}

DEFINE_COOP_SMEM(CoopSmem128,         s_cm128_ab,         128, 128, 4, 2, kCmSmemStrideU4)
DEFINE_COOP_SMEM(CoopSmem128_K128,    s_cm128_k128_ab,    128, 128, 2, 2, kCmShortStrideU4)
DEFINE_COOP_SMEM(CoopSmem64x128_4w,   s_cm64x128_ab,       64, 128, 2, 4, kCmSmemStrideU4)
DEFINE_COOP_SMEM(CoopSmem128x64_K128, s_cm128x64_k128_ab, 128,  64, 2, 2, kCmShortStrideU4)
DEFINE_COOP_SMEM(CoopSmem64,          s_cm64_ab,           64,  64, 2, 2, kCmSmemStrideU4)
DEFINE_COOP_SMEM(CoopSmem64_K128,     s_cm64_k128_ab,      64,  64, 2, 1, kCmShortStrideU4)
DEFINE_COOP_SMEM(CoopSmemShort,       s_short_ab,          64,  32, 1, 1, kCmShortStrideU4)

void write_staged_ep_tile<let IS_QUANT : int, Ep : IEpilogue,
                          let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                          S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>,
                          let ALLOW_SPLITK : bool = false>(
    uint base_u4, Ptr<float> y, uint y_stride, uint rows, uint m,
    uint tr, uint tc, uint lane_id, bool y_aligned4, bool raw_splitk, EpilogueParams ep)
{
    if (tr >= rows || tc >= m) return;
    [ForceUnroll] for (uint u = 0u; u < 2u; ++u) {
        uint idx_u4 = u * 32u + lane_id;
        uint gr = tr + (idx_u4 >> 2u);
        uint gc = tc + ((idx_u4 & 3u) << 2u);
        if (gr >= rows) continue;
        uint4 raw = S::readA(base_u4 + idx_u4);
        Ptr<float> yr = y + uint64_t(gr) * uint64_t(y_stride);
        if (ALLOW_SPLITK && raw_splitk) {
            if (y_aligned4 && (gc + 4u <= m)) {
                store_a16(Ptr<uint4>(yr + gc), raw);
            } else {
                Ptr<uint> yu = Ptr<uint>(yr);
                if (gc + 0u < m) yu[gc + 0u] = raw.x;
                if (gc + 1u < m) yu[gc + 1u] = raw.y;
                if (gc + 2u < m) yu[gc + 2u] = raw.z;
                if (gc + 3u < m) yu[gc + 3u] = raw.w;
            }
        } else {
            float4 fv = (IS_QUANT != 0) ? float4(int4(raw)) : asfloat(raw);
            store_epilogue_f32x4<Ep>(yr, gr, gc, m, y_aligned4, fv, ep);
        }
    }
}

void coopmat_load_ab<TMat : ICoopElement, let K_STEP : int,
                     let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                     S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>>(
    out linalg::CoopMat<TMat, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA> mA[WARP_M],
    out linalg::CoopMat<TMat, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB> mB[WARP_N],
    uint wr, uint wc, uint kk_u4)
{
    [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i)
        mA[i] = S::loadMatA<TMat, K_STEP>((wr * uint(WARP_M * 16) + i * 16u) * S::kStrideU4 + kk_u4);
    [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j)
        mB[j] = S::loadMatB<TMat, K_STEP>((wc * uint(WARP_N * 16) + j * 16u) * S::kStrideU4 + kk_u4);
}

void coopmat_fma<TMat : ICoopElement, TAcc : ICoopElement, let K_STEP : int,
                 let WARP_M : int, let WARP_N : int>(
    inout linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator> acc[WARP_M][WARP_N],
    linalg::CoopMat<TMat, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA> mA[WARP_M],
    linalg::CoopMat<TMat, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB> mB[WARP_N])
{
    [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i)
        [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j)
            acc[i][j] = linalg::coopMatMulAdd<TAcc, false>(mA[i], mB[j], acc[i][j]);
}

void coopmat_mma_step<TMat : ICoopElement, TAcc : ICoopElement, let K_STEP : int,
                      let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                      S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>>(
    inout linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator> acc[WARP_M][WARP_N],
    uint wr, uint wc, uint kk_u4)
{
    linalg::CoopMat<TMat, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA> mA[WARP_M];
    linalg::CoopMat<TMat, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB> mB[WARP_N];
    coopmat_load_ab<TMat, K_STEP, WG_M, WG_N, WARP_M, WARP_N, S>(mA, mB, wr, wc, kk_u4);
    coopmat_fma<TMat, TAcc, K_STEP, WARP_M, WARP_N>(acc, mA, mB);
}

void coopmat_gemm_smem_tile<TStorageA : ICoopElement, TStorageB : ICoopElement,
                            TMat : ICoopElement, TAcc : ICoopElement, Ep : IEpilogue,
                            let K_STEP : int, let ELEM_BYTES : int, let IS_QUANT : int,
                            let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                            let NTHREADS : int,
                            S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>,
                            let SHORT_W8A8 : bool = false, let EP_BATCH : int = 1,
                            let ALLOW_SPLITK : bool = false, let PACK_BF16 : bool = false>(
    LinearArgs<TStorageA, TStorageB, float> a, TAcc zero_acc, uint3 gtid, uint2 tile, uint split_z)
{
    static const bool pack_a_f32 = sizeof(TStorageA) == 4;
    static const bool pack_b_f32 = sizeof(TStorageB) == 4;
    uint tid = gtid.x;
    uint warp_id = tid >> 5u;
    uint lane_id = tid & 31u;
    uint n_col_warps = uint(WG_N / (WARP_N * 16));
    uint wr = warp_id / n_col_warps;
    uint wc = warp_id - wr * n_col_warps;

    uint wg_m_u = uint(WG_M);
    uint wg_n_u = uint(WG_N);
    uint row0 = tile.y * wg_m_u;
    uint col0 = tile.x * wg_n_u;
    if (row0 >= a.rows || col0 >= a.m) return;

    linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator> acc[WARP_M][WARP_N];
    [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i)
        [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j)
            acc[i][j] = linalg::CoopMat<TAcc, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>(zero_acc);

    Ptr<uint8_t, Access.Read> xb = Ptr<uint8_t, Access.Read>(a.x);
    Ptr<uint8_t, Access.Read> wb = Ptr<uint8_t, Access.Read>(a.w);
    uint elems_per_u4 = uint(16 / ELEM_BYTES);
    static const uint kDepthU4 = S::kStrideU4 - 1u;
    uint bk_elems = elems_per_u4 * kDepthU4;
    uint num_k_tiles = (a.k + bk_elems - 1u) / bk_elems;
    uint sk = ALLOW_SPLITK ? max(a.split_k, 1u) : 1u;
    uint kt0 = 0u, kt1 = num_k_tiles;
    if (ALLOW_SPLITK && sk > 1u) {
        uint kt_per = (num_k_tiles + sk - 1u) / sk;
        kt0 = split_z * kt_per;
        kt1 = min(num_k_tiles, kt0 + kt_per);
    }
    bool aligned16 = is_ptr_aligned16(a.x) && is_ptr_aligned16(a.w) &&
                     (((a.x_stride * uint(sizeof(TStorageA))) & 15u) == 0u) &&
                     (((a.w_stride * uint(sizeof(TStorageB))) & 15u) == 0u);
    bool fast_aligned = aligned16 && ((a.k & (bk_elems - 1u)) == 0u);

    static const uint kVecA = uint((WG_M * kDepthU4) / NTHREADS);
    static const uint kVecB = uint((WG_N * kDepthU4) / NTHREADS);
    static const uint kRowStep = uint(NTHREADS / kDepthU4);
    uint lr0 = tid / kDepthU4;
    uint lu0 = tid % kDepthU4;

    // Precomputing clamped row/col pointers xp[v]/wp[v] keeps BOTH interior tiles AND
    // border tiles (e.g. rows=448) on the register-prefetched Tensor Core path while
    // eliminating per-iteration v*step multiplies inside the K-loop.
    if (kt0 < kt1) {
        if (SHORT_W8A8 || fast_aligned) {
            Ptr<uint4, Access.Read> xp[kVecA];
            Ptr<uint4, Access.Read> wp[kVecB];
            [ForceUnroll] for (uint v = 0u; v < kVecA; ++v) {
                uint ra = min(row0 + lr0 + v * kRowStep, a.rows - 1u);
                uint64_t x_off = (uint64_t(ra) * uint64_t(a.x_stride) + uint64_t(lu0 * elems_per_u4)) * uint64_t(sizeof(TStorageA));
                xp[v] = Ptr<uint4, Access.Read>(xb + x_off);
            }
            [ForceUnroll] for (uint v = 0u; v < kVecB; ++v) {
                uint cb = min(col0 + lr0 + v * kRowStep, a.m - 1u);
                uint64_t w_off = (uint64_t(cb) * uint64_t(a.w_stride) + uint64_t(lu0 * elems_per_u4)) * uint64_t(sizeof(TStorageB));
                wp[v] = Ptr<uint4, Access.Read>(wb + w_off);
            }
            bool split_slice = ALLOW_SPLITK && (sk > 1u);
            // Spread simultaneous reads across K panels for integer projections (exact int32 sum).
            uint first_tile = split_slice ? kt0 : (SHORT_W8A8 ? ((tile.x * 5u) % num_k_tiles) : 0u);
            uint n_iters = kt1 - kt0;
            uint64_t first_u4 = uint64_t(first_tile) * kDepthU4;
            uint s0 = lr0 * S::kStrideU4 + lu0;

            [ForceUnroll] for (uint v = 0u; v < kVecA; ++v)
                S::storeA(s0 + v * (kRowStep * S::kStrideU4), load_coop_tile<pack_a_f32, PACK_BF16>(xp[v], first_u4));
            [ForceUnroll] for (uint v = 0u; v < kVecB; ++v)
                S::storeB(s0 + v * (kRowStep * S::kStrideU4), load_coop_tile<pack_b_f32, PACK_BF16>(wp[v], first_u4));
            GroupMemoryBarrierWithGroupSync();

            for (uint kt = 0u; kt < n_iters; ++kt) {
                uint4 pA[kVecA];
                uint4 pB[kVecB];
                [ForceUnroll] for (uint v = 0u; v < kVecA; ++v) pA[v] = uint4(0u);
                [ForceUnroll] for (uint v = 0u; v < kVecB; ++v) pB[v] = uint4(0u);
                bool has_next = (kt + 1u < n_iters);
                if (has_next) {
                    uint next_tile = kt + 1u + first_tile;
                    if (!split_slice && SHORT_W8A8 && next_tile >= num_k_tiles) next_tile -= num_k_tiles;
                    uint64_t k_u4 = uint64_t(next_tile) * kDepthU4;
                    [ForceUnroll] for (uint v = 0u; v < kVecA; ++v)
                        pA[v] = load_coop_tile<pack_a_f32, PACK_BF16>(xp[v], k_u4);
                    [ForceUnroll] for (uint v = 0u; v < kVecB; ++v)
                        pB[v] = load_coop_tile<pack_b_f32, PACK_BF16>(wp[v], k_u4);
                }
                [ForceUnroll] for (uint offset = 0u; offset < kDepthU4 - 2u; offset += 2u) {
                    coopmat_mma_step<TMat, TAcc, K_STEP, WG_M, WG_N, WARP_M, WARP_N, S>(
                        acc, wr, wc, offset);
                }
                linalg::CoopMat<TMat, MemoryScope.Subgroup, 16, K_STEP, linalg::CoopMatMatrixUse.MatrixA> mA1[WARP_M];
                linalg::CoopMat<TMat, MemoryScope.Subgroup, K_STEP, 16, linalg::CoopMatMatrixUse.MatrixB> mB1[WARP_N];
                coopmat_load_ab<TMat, K_STEP, WG_M, WG_N, WARP_M, WARP_N, S>(mA1, mB1, wr, wc, kDepthU4 - 2u);
                if (has_next) {
                    GroupMemoryBarrierWithGroupSync();
                    [ForceUnroll] for (uint v = 0u; v < kVecA; ++v)
                        S::storeA(s0 + v * (kRowStep * S::kStrideU4), pA[v]);
                    [ForceUnroll] for (uint v = 0u; v < kVecB; ++v)
                        S::storeB(s0 + v * (kRowStep * S::kStrideU4), pB[v]);
                }
                coopmat_fma<TMat, TAcc, K_STEP, WARP_M, WARP_N>(acc, mA1, mB1);
                if (has_next) {
                    GroupMemoryBarrierWithGroupSync();
                }
            }
        } else {
            for (uint kt = kt0; kt < kt1; ++kt) {
                uint k0 = kt * bk_elems;
                [ForceUnroll] for (uint v = 0u; v < kVecA; ++v) {
                    uint lr = lr0 + v * kRowStep;
                    S::storeA(lr * S::kStrideU4 + lu0,
                              load_u4_safe<ELEM_BYTES, pack_a_f32, PACK_BF16>(xb, row0 + lr, a.rows, k0 + lu0 * elems_per_u4, a.k, a.x_stride, aligned16));
                }
                [ForceUnroll] for (uint v = 0u; v < kVecB; ++v) {
                    uint lr = lr0 + v * kRowStep;
                    S::storeB(lr * S::kStrideU4 + lu0,
                              load_u4_safe<ELEM_BYTES, pack_b_f32, PACK_BF16>(wb, col0 + lr, a.m, k0 + lu0 * elems_per_u4, a.k, a.w_stride, aligned16));
                }
                GroupMemoryBarrierWithGroupSync();
                [ForceUnroll] for (uint offset = 0u; offset < kDepthU4; offset += 2u) {
                    coopmat_mma_step<TMat, TAcc, K_STEP, WG_M, WG_N, WARP_M, WARP_N, S>(acc, wr, wc, offset);
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    bool raw_splitk = ALLOW_SPLITK && (IS_QUANT != 0) && (sk > 1u);
    Ptr<float> y_out = raw_splitk ? (a.y + uint64_t(split_z) * uint64_t(a.rows) * uint64_t(a.y_stride)) : a.y;
    EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
    bool y_aligned4 = is_ptr_aligned16(y_out) && ((a.y_stride & 3u) == 0u);
    if ((IS_QUANT == 0) && (a.flags == 0u) && y_aligned4 && (row0 + wg_m_u <= a.rows) && (col0 + wg_n_u <= a.m)) {
        [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i) {
            [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j) {
                uint tr = row0 + wr * uint(WARP_M * 16) + i * 16u;
                uint tc = col0 + wc * uint(WARP_N * 16) + j * 16u;
                Ptr<TAcc> y_tile = Ptr<TAcc>(y_out + uint64_t(tr) * uint64_t(a.y_stride) + uint64_t(tc));
                acc[i][j].Store<linalg::CoopMatMatrixLayout.RowMajor>(y_tile, 0u, a.y_stride);
            }
        }
    } else if (EP_BATCH == 2) {
        GroupMemoryBarrierWithGroupSync();
        uint warp_ep_base = warp_id * 128u;
        [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i) {
            uint tr = row0 + wr * uint(WARP_M * 16) + i * 16u;
            [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j) {
                uint tc = col0 + wc * uint(WARP_N * 16) + j * 16u;
                if (tr < a.rows && tc < a.m) {
                    S::storeAcc<TAcc>(acc[i][j], warp_ep_base + j * 64u);
                }
            }
            subgroup_smem_barrier();
            [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j) {
                uint tc = col0 + wc * uint(WARP_N * 16) + j * 16u;
                if (tr < a.rows && tc < a.m) {
                    write_staged_ep_tile<IS_QUANT, Ep, WG_M, WG_N, WARP_M, WARP_N, S, ALLOW_SPLITK>(
                        warp_ep_base + j * 64u, y_out, a.y_stride, a.rows, a.m, tr, tc, lane_id, y_aligned4, raw_splitk, ep);
                }
            }
            if (i + 1u < uint(WARP_M)) subgroup_smem_barrier();
        }
    } else {
        GroupMemoryBarrierWithGroupSync();
        uint warp_ep_base = warp_id * 64u;
        [ForceUnroll] for (uint i = 0u; i < uint(WARP_M); ++i) {
            uint tr = row0 + wr * uint(WARP_M * 16) + i * 16u;
            [ForceUnroll] for (uint j = 0u; j < uint(WARP_N); ++j) {
                uint tc = col0 + wc * uint(WARP_N * 16) + j * 16u;
                if (tr < a.rows && tc < a.m) {
                    S::storeAcc<TAcc>(acc[i][j], warp_ep_base);
                    subgroup_smem_barrier();
                    write_staged_ep_tile<IS_QUANT, Ep, WG_M, WG_N, WARP_M, WARP_N, S, ALLOW_SPLITK>(
                        warp_ep_base, y_out, a.y_stride, a.rows, a.m, tr, tc, lane_id, y_aligned4, raw_splitk, ep);
                    if (i + 1u < uint(WARP_M) || j + 1u < uint(WARP_N)) subgroup_smem_barrier();
                }
            }
        }
    }
}

void coopmat_gemm_smem<TStorageA : ICoopElement, TStorageB : ICoopElement,
                       TMat : ICoopElement, TAcc : ICoopElement, Ep : IEpilogue,
                       let K_STEP : int, let ELEM_BYTES : int, let IS_QUANT : int,
                       let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                       let NTHREADS : int,
                       S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>,
                       let SHORT_W8A8 : bool = false, let EP_BATCH : int = 1,
                       let SWIZ_ROWS : uint = 8u, let ALLOW_SPLITK : bool = false,
                       let PACK_BF16 : bool = false>(
    LinearArgs<TStorageA, TStorageB, float> a, TAcc zero_acc, uint3 gtid, uint3 gid)
{
    uint grid_x = (a.m + uint(WG_N) - 1u) / uint(WG_N);
    uint grid_y = (a.rows + uint(WG_M) - 1u) / uint(WG_M);
    uint2 tile = swizzle_tile_rows(gid, grid_x, grid_y, SWIZ_ROWS);
    coopmat_gemm_smem_tile<TStorageA, TStorageB, TMat, TAcc, Ep, K_STEP, ELEM_BYTES, IS_QUANT,
                           WG_M, WG_N, WARP_M, WARP_N, NTHREADS, S, SHORT_W8A8, EP_BATCH,
                           ALLOW_SPLITK, PACK_BF16>(a, zero_acc, gtid, tile, gid.z);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_coopmat_f16(uniform LinearArgs<half, half, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<half, half, half, float, EpBias, 16, 2, 0, 64, 128, 2, 4, 128, CoopSmem64x128_4w, false, 1, 8u>(a, 0.0f, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_coopmat_bf16(uniform LinearArgs<BFloat16, BFloat16, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<BFloat16, BFloat16, BFloat16, float, EpBias, 16, 2, 0, 64, 128, 2, 4, 128, CoopSmem64x128_4w, false, 1, 8u>(a, 0.0f, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_coopmat_w8a8(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 128, 128, 4, 2, 256, CoopSmem128, false, 2, 4u>(a, 0, gtid, gid);
}

[shader("compute")] [numthreads(512, 1, 1)]
void vk_gemm_coopmat_w8a8_128_k128(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 128, 128, 2, 2, 512, CoopSmem128_K128, false, 1, 4u, true>(a, 0, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_coopmat_w8a8_128x64(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 128, 64, 2, 2, 256, CoopSmem128x64_K128, false, 2, 4u>(a, 0, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_coopmat_w8a8_64_k128(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 64, 64, 2, 1, 256, CoopSmem64_K128, false, 1, 4u, true>(a, 0, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_coopmat_f16_64(uniform LinearArgs<half, half, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<half, half, half, float, EpBias, 16, 2, 0, 64, 64, 2, 2, 128, CoopSmem64, false, 2>(a, 0.0f, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_coopmat_bf16_64(uniform LinearArgs<BFloat16, BFloat16, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<BFloat16, BFloat16, BFloat16, float, EpBias, 16, 2, 0, 64, 64, 2, 2, 128, CoopSmem64, false, 2>(a, 0.0f, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_coopmat_w8a8_64(uniform LinearArgs<int8_t, int8_t, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 64, 64, 2, 2, 128, CoopSmem64, false, 2>(a, 0, gtid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_f32_as_f16(uniform LinearArgs<float, float, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<float, float, half, float, EpBias, 16, 2, 0, 64, 64, 2, 2, 128, CoopSmem64, false, 2>(a, 0.0f, tid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_f32x_f16w(uniform LinearArgs<float, half, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<float, half, half, float, EpBias, 16, 2, 0, 64, 64, 2, 2, 128, CoopSmem64, false, 2>(a, 0.0f, tid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_f32x_f16w_128(uniform LinearArgs<float, half, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<float, half, half, float, EpBias, 16, 2, 0, 64, 128, 2, 4, 128, CoopSmem64x128_4w, false, 1, 8u>(a, 0.0f, tid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_f32x_bf16w(uniform LinearArgs<float, BFloat16, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<float, BFloat16, BFloat16, float, EpBias, 16, 2, 0, 64, 64, 2, 2, 128, CoopSmem64, false, 2, 8u, false, true>(a, 0.0f, tid, gid);
}

[shader("compute")] [numthreads(128, 1, 1)]
void vk_gemm_f32x_bf16w_128(uniform LinearArgs<float, BFloat16, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<float, BFloat16, BFloat16, float, EpBias, 16, 2, 0, 64, 128, 2, 4, 128, CoopSmem64x128_4w, false, 1, 8u, false, true>(a, 0.0f, tid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_short_w8a8(uniform LinearArgs<int8_t, int8_t, float> a, uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_gemm_smem<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1, 64, 32, 1, 1, 256, CoopSmemShort, true, 1>(a, 0, tid, gid);
}

// Multi-output W8A8 Prefill GEMM (fuses Q+K+V or Gate+Up sharing x/x_scale into 1 dispatch).
// Eliminates K/V Split-K+reduce dispatches and Gate/Up wave-tail quantization while keeping
// the shared quantized activation tensor hot in L2 cache.
struct W8PrefillMultiSlab {
    Ptr<int8_t, Access.Read> x;
    Ptr<float, Access.Read> x_scale;
    Ptr<int8_t, Access.Read> w0;
    Ptr<int8_t, Access.Read> w1;
    Ptr<int8_t, Access.Read> w2;
    Ptr<float, Access.Read> ws0;
    Ptr<float, Access.Read> ws1;
    Ptr<float, Access.Read> ws2;
    Ptr<float, Access.Read> b0;
    Ptr<float, Access.Read> b1;
    Ptr<float, Access.Read> b2;
    Ptr<float> y0;
    Ptr<float> y1;
    Ptr<float> y2;
    uint m0;
    uint m1;
    uint m2;
    uint ys0;
    uint ys1;
    uint ys2;
    uint fl0;
    uint fl1;
    uint fl2;
    uint rows;
    uint k;
    uint x_stride;
    uint w_stride;
    uint n_proj;
    uint tile_off1;
    uint tile_off2;
    uint total_grid_x;
    uint pad;
};

void coopmat_w8a8_multi_dispatch<let WG_M : int, let WG_N : int, let WARP_M : int, let WARP_N : int,
                                 let NTHREADS : int, S : ICoopSmemTile<WG_M, WG_N, WARP_M, WARP_N>,
                                 let EP_BATCH : int>(
    SlabDispatchArgs push, uint3 gtid, uint3 gid)
{
    Ptr<W8PrefillMultiSlab, Access.Read> sp = Ptr<W8PrefillMultiSlab, Access.Read>(push.slab);
    W8PrefillMultiSlab s = sp[0];
    uint grid_y = (s.rows + uint(WG_M) - 1u) / uint(WG_M);
    uint2 tile = swizzle_tile_rows(gid, s.total_grid_x, grid_y, 4u);
    uint local_tx = tile.x;
    LinearArgs<int8_t, int8_t, float> la;
    la.x = s.x;
    la.x_scale = s.x_scale;
    la.rows = s.rows;
    la.k = s.k;
    la.x_stride = s.x_stride;
    la.w_stride = s.w_stride;
    la.split_k = 1u;
    la.residual = nullptr;
    la.grid_x = 0u;
    la.pad = 0u;
    if (s.n_proj > 2u && tile.x >= s.tile_off2) {
        local_tx = tile.x - s.tile_off2;
        la.w = s.w2; la.w_scale = s.ws2; la.bias = s.b2; la.y = s.y2;
        la.m = s.m2; la.y_stride = s.ys2; la.flags = s.fl2;
    } else if (tile.x >= s.tile_off1) {
        local_tx = tile.x - s.tile_off1;
        la.w = s.w1; la.w_scale = s.ws1; la.bias = s.b1; la.y = s.y1;
        la.m = s.m1; la.y_stride = s.ys1; la.flags = s.fl1;
    } else {
        la.w = s.w0; la.w_scale = s.ws0; la.bias = s.b0; la.y = s.y0;
        la.m = s.m0; la.y_stride = s.ys0; la.flags = s.fl0;
    }
    coopmat_gemm_smem_tile<int8_t, int8_t, int8_t, int32_t, EpQuantScale, 32, 1, 1,
                           WG_M, WG_N, WARP_M, WARP_N, NTHREADS, S, false, EP_BATCH, false, false>(
        la, 0, gtid, uint2(local_tx, tile.y), 0u);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_coopmat_w8a8_multi(uniform SlabDispatchArgs push, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_w8a8_multi_dispatch<128, 128, 4, 2, 256, CoopSmem128, 2>(push, gtid, gid);
}

[shader("compute")] [numthreads(512, 1, 1)]
void vk_gemm_coopmat_w8a8_multi_k128(uniform SlabDispatchArgs push, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_w8a8_multi_dispatch<128, 128, 2, 2, 512, CoopSmem128_K128, 1>(push, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_coopmat_w8a8_multi_64_k128(uniform SlabDispatchArgs push, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    coopmat_w8a8_multi_dispatch<64, 64, 2, 1, 256, CoopSmem64_K128, 1>(push, gtid, gid);
}
