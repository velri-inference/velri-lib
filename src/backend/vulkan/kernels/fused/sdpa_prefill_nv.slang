// Optional Vulkan NV CooperativeMatrix2 GQA-adaptive FlashAttention-2 (D=64, 128, 256; F32KV & F16KV).
// Strictly gated on VK_CAP_NV_ATTENTION (SPV_NV_cooperative_matrix2) in a dedicated file so
// KHR-only shaders never inherit NV capabilities.
// Compiled per head-dim via `-DVELRI_NV_D=64|128|256` so each specialization allocates exact SMEM
// (18 KiB for D=64 => 2 WGs/SM; 34 KiB for D=128 BK=32; 33 KiB for D=256 BK=16).
import sdpa_args;
import key_iter;
import vk_common;

#ifndef VELRI_NV_D
#define VELRI_NV_D 64
#endif

typealias LeftTile  = linalg::CoopMat<half,  MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixA>;
typealias RightTile = linalg::CoopMat<half,  MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixB>;
typealias AccTile   = linalg::CoopMat<float, MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;
typealias HalfAcc   = linalg::CoopMat<half,  MemoryScope.Subgroup, 16, 16, linalg::CoopMatMatrixUse.MatrixAccumulator>;

static const uint kNvD       = uint(VELRI_NV_D);
static const uint kNvND      = kNvD / 16u;               // 4 (D=64), 8 (D=128), 16 (D=256)
static const uint kNvBK      = (kNvD == 256u) ? 16u : 32u;
static const uint kNvKTiles  = kNvBK / 16u;              // 2 (BK=32), 1 (BK=16)
static const uint kNvHalfU   = kNvD / 2u;                // uints (half2s) per row: 32, 64, 128
static const uint kNvStrideU = kNvHalfU + 4u;            // +4 uint bank-conflict pad: 36, 68, 132
static const uint kNvStageU  = kNvBK * kNvStrideU;       // 1152 (D64), 2176 (D128), 2112 (D256)
static const uint kNvVecsPerThread = kNvHalfU / (256u / kNvBK) / 4u; // uint4s/thread: 1 (D64), 2 (D128, D256)

// Double-buffered F16 KV staging (18 KiB D64, 34 KiB D128, 33 KiB D256).
groupshared uint s_nv_db_k[2u * kNvStageU];
groupshared uint s_nv_db_v[2u * kNvStageU];

// Compensated F32 KV staging (hi + lo for K and V; 18 KiB D64, 34 KiB D128, 33 KiB D256).
groupshared uint s_nv_khi[kNvStageU];
groupshared uint s_nv_klo[kNvStageU];
groupshared uint s_nv_vhi[kNvStageU];
groupshared uint s_nv_vlo[kNvStageU];

float nv_max_val(float x, float y) { return max(x, y); }
float nv_add_val(float x, float y) { return x + y; }
float nv_max_el(uint r, uint c, float x, float y) { return max(x, y); }
float nv_max_abs_el(uint r, uint c, float x, float y) { return max(x, abs(y)); }
float nv_nz_scale(uint r, uint c, float x) { return x == 0.0f ? 1.0f : x; }
float nv_exp2_el(uint r, uint c, float x) { return exp2(x); }
float nv_not_finite_el(uint r, uint c, float x) { return isfinite(x) ? 0.0f : 1.0f; }
float nv_or_nonfinite_el(uint r, uint c, float acc, float v) { return acc + (isfinite(v) ? 0.0f : 1.0f); }
float nv_residual_f16_lo(uint r, uint c, float x) {
    float h = widen_half(f32tof16(x));
    return isfinite(h) ? (x - h) * 2048.0f : 0.0f;
}

struct RangeMaskNV : IFunc<float, uint, uint, float> {
    uint pos;
    uint q_first;
    uint rows;
    uint max_ctx;
    uint sw;
    uint causal;
    uint k0;
    float operator()(uint row, uint col, float v) {
        DenseRangeIter it = make_dense_range_iter(pos, q_first + row, rows, max_ctx, sw, causal);
        uint k = k0 + col;
        return (k >= it.start && k < it.start + it.len) ? v : kNegInf;
    }
}

#define NV_LOAD_RT(ARR, LAY, OFF) spirv_asm { \
    OpExtension "SPV_KHR_cooperative_matrix"; \
    OpCapability CooperativeMatrixKHR; \
    %p : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &ARR $(OFF); \
    result : $$RightTile = OpCooperativeMatrixLoadKHR %p $(LAY) $(kNvStrideU); }

#define NV_STORE_ACC16(ARR, TILE, OFF) do { \
    uint _lay = 0u; uint _str = 16u; \
    spirv_asm { \
        OpExtension "SPV_KHR_cooperative_matrix"; \
        OpCapability CooperativeMatrixKHR; \
        %p : $$Ptr<uint, Access.ReadWrite, AddressSpace.GroupShared> = OpAccessChain &ARR $(OFF); \
        OpCooperativeMatrixStoreKHR %p $(TILE) $_lay $_str; \
    }; } while (false)

void nv_load_q<let COMP : bool>(
    Ptr<float> q_base, uint q_stride, float scale,
    out LeftTile q_hi[kNvND], out LeftTile q_lo[kNvND], out AccTile score_mul)
{
    AccTile q_mag = AccTile(0.0f);
    AccTile q_f32[kNvND];
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        q_f32[j] = AccTile.Load<linalg::CoopMatMatrixLayout.RowMajor>(q_base + j * 16u, 0u, q_stride);
        q_mag = Tuple<AccTile, AccTile>(q_mag, q_f32[j]).MapElement(nv_max_abs_el);
    }
    AccTile q_scale = q_mag.ReduceRow<16>(nv_max_val).MapElement(nv_nz_scale);
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        AccTile qn = q_f32[j] / q_scale;
        q_hi[j] = LeftTile(qn);
        if (COMP) q_lo[j] = LeftTile(qn.MapElement(nv_residual_f16_lo));
        else q_lo[j] = q_hi[j];
    }
    score_mul = q_scale * (scale * kLog2E);
}

void nv_online_softmax<let COMP : bool>(
    AttentionArgs a, uint pos, uint q_first, uint base, uint w_last_start, uint w_first_end,
    inout AccTile sc[kNvKTiles], inout AccTile high, inout AccTile mass,
    inout AccTile out_acc[kNvND], out LeftTile ph[kNvKTiles], out LeftTile pl[kNvKTiles])
{
    if (base < w_last_start || base + kNvBK > w_first_end) {
        [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
            uint k0 = base + kt * 16u;
            if (k0 < w_last_start || k0 + 16u > w_first_end) {
                RangeMaskNV rm = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, k0 };
                sc[kt] = sc[kt].MapElement(rm);
            }
        }
    }
    AccTile m = high;
    [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
        m = Tuple<AccTile, AccTile>(m, sc[kt]).MapElement(nv_max_el);
    }
    AccTile nh = m.ReduceRow<16>(nv_max_val);
    AccTile carry = (high - nh).MapElement(nv_exp2_el);
    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = out_acc[c] * carry;
    AccTile p_sum = AccTile(0.0f);
    [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
        sc[kt] = (sc[kt] - nh).MapElement(nv_exp2_el);
        p_sum = (kt == 0u) ? sc[kt] : (p_sum + sc[kt]);
        ph[kt] = LeftTile(sc[kt]);
        if (COMP) pl[kt] = LeftTile(sc[kt].MapElement(nv_residual_f16_lo));
        else pl[kt] = ph[kt];
    }
    mass = mass * carry + p_sum;
    high = nh;
}

#ifdef VELRI_F16_KV
void nv_store_db_u4(uint d_off, uint4 kv, uint4 vv) {
    s_nv_db_k[d_off+0u]=kv.x; s_nv_db_k[d_off+1u]=kv.y; s_nv_db_k[d_off+2u]=kv.z; s_nv_db_k[d_off+3u]=kv.w;
    s_nv_db_v[d_off+0u]=vv.x; s_nv_db_v[d_off+1u]=vv.y; s_nv_db_v[d_off+2u]=vv.z; s_nv_db_v[d_off+3u]=vv.w;
}
#else
void nv_store_db_f32(uint d_off, float4 k0, float4 k1, float4 v0, float4 v1) {
    s_nv_db_k[d_off+0u]=pack_half2_hi(k0.x,k0.y); s_nv_db_k[d_off+1u]=pack_half2_hi(k0.z,k0.w);
    s_nv_db_k[d_off+2u]=pack_half2_hi(k1.x,k1.y); s_nv_db_k[d_off+3u]=pack_half2_hi(k1.z,k1.w);
    s_nv_db_v[d_off+0u]=pack_half2_hi(v0.x,v0.y); s_nv_db_v[d_off+1u]=pack_half2_hi(v0.z,v0.w);
    s_nv_db_v[d_off+2u]=pack_half2_hi(v1.x,v1.y); s_nv_db_v[d_off+3u]=pack_half2_hi(v1.z,v1.w);
}
#endif

void nv_finalize_and_repair<let USE_SPLIT_SMEM : bool>(
    AttentionArgs a, uint wave, uint lane, uint pos, uint q_first, uint head,
    Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
    AccTile mass, inout AccTile out_acc[kNvND])
{
    AccTile inv_m = AccTile(1.0f) / mass.ReduceRow<16>(nv_add_val);
    AccTile bad = inv_m.MapElement(nv_not_finite_el);
    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
        out_acc[c] = out_acc[c] * inv_m;
        bad = Tuple<AccTile, AccTile>(bad, out_acc[c]).MapElement(nv_or_nonfinite_el);
    }
    AccTile row_bad_tile = bad.ReduceRow<16>(nv_add_val);

    // Publish 16x16 per-row finiteness flags into recycled KV SMEM (256 uints/warp <= 2048 uints).
    GroupMemoryBarrierWithGroupSync();
    uint row = lane >> 1u;
    uint side = lane & 1u;
    bool row_bad = false;
    if (USE_SPLIT_SMEM) {
        uint sub_off = (wave & 3u) * 256u;
        if (wave < 4u) {
            NV_STORE_ACC16(s_nv_khi, row_bad_tile, sub_off);
            subgroup_smem_barrier();
            row_bad = (asfloat(s_nv_khi[sub_off + row * 16u]) != 0.0f);
        } else {
            NV_STORE_ACC16(s_nv_klo, row_bad_tile, sub_off);
            subgroup_smem_barrier();
            row_bad = (asfloat(s_nv_klo[sub_off + row * 16u]) != 0.0f);
        }
    } else {
        uint off = wave * 256u;
        NV_STORE_ACC16(s_nv_db_k, row_bad_tile, off);
        subgroup_smem_barrier();
        row_bad = (asfloat(s_nv_db_k[off + row * 16u]) != 0.0f);
    }

    Ptr<float> y_base = a.y + uint64_t(q_first) * a.o_stride + uint64_t(head) * kNvD;
    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
        out_acc[c].Store<linalg::CoopMatMatrixLayout.RowMajor>(y_base + c * 16u, 0u, a.o_stride);
    }
    if (!WaveActiveAllTrue(!row_bad)) {
        if (row_bad) {
            uint qr = q_first + row;
            DenseRangeIter range = make_dense_range_iter(pos, qr, a.rows, a.max_ctx, a.sliding_window, a.causal);
            Ptr<float4, Access.Read> q4 = Ptr<float4, Access.Read>(a.q + uint64_t(qr) * a.q_stride + uint64_t(head) * kNvD);
            Ptr<float> y_row = a.y + uint64_t(qr) * a.o_stride + uint64_t(head) * kNvD;
            repair_row_to_out<kNvD>(a, q4, y_row, k_cache, v_cache, range, side);
        }
    }
}

void nv_decode_wg_layout(
    AttentionArgs a, uint3 group, uint wave,
    out uint pos, out uint q_first, out uint head, out uint kv_head,
    out uint wg_start, out uint wg_end, out uint w_start, out uint w_end,
    out uint w_first_end, out uint w_last_start)
{
    uint qh_per_wg = max(a.value_slices, 1u); // in {1, 2, 4, 8}, divides gqa
    uint q_tiles_per_wg = 8u / qh_per_wg;
    uint wg_q_rows = q_tiles_per_wg * 16u;
    uint num_qb = a.rows / wg_q_rows;
    uint bx = ((a.causal & 1u) != 0u) ? (num_qb - 1u - group.x) : group.x;
    uint wg_q_first = bx * wg_q_rows;
    uint q_sub = wave / qh_per_wg;
    uint h_sub = wave - q_sub * qh_per_wg;
    q_first = wg_q_first + q_sub * 16u;
    head = group.y * qh_per_wg + h_sub;
    kv_head = head / (a.n_heads / a.n_kv_heads);
    pos = attention_kv_pos(a);

    DenseRangeIter wg_r0 = make_dense_range_iter(pos, wg_q_first, a.rows, a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter wg_r1 = make_dense_range_iter(pos, wg_q_first + wg_q_rows - 1u, a.rows, a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter w_r0  = make_dense_range_iter(pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal);
    DenseRangeIter w_r1  = make_dense_range_iter(pos, q_first + 15u, a.rows, a.max_ctx, a.sliding_window, a.causal);
    wg_start = wg_r0.start;
    wg_end = wg_r1.start + wg_r1.len;
    w_start = w_r0.start;
    w_end = w_r1.start + w_r1.len;
    w_first_end = w_r0.start + w_r0.len;
    w_last_start = w_r1.start;
}

// Double-buffered KV core: handles F16KV-Fast, F16KV-Compensated, and F32KV-Fast for D=64/128/256!
void nv_fa2_db<let COMP : bool>(AttentionArgs a, uint3 gtid, uint3 group)
{
    uint tid = gtid.x, wave = tid >> 5u, lane = tid & 31u;
    uint pos, q_first, head, kv_head, wg_start, wg_end, w_start, w_end, w_first_end, w_last_start;
    nv_decode_wg_layout(a, group, wave, pos, q_first, head, kv_head,
                        wg_start, wg_end, w_start, w_end, w_first_end, w_last_start);

    Ptr<float> q_base = Ptr<float>(a.q) + uint64_t(q_first) * a.q_stride + uint64_t(head) * kNvD;
    Ptr<CacheScalar, Access.Read> k_cache = Ptr<CacheScalar, Access.Read>(a.k_cache) + uint64_t(kv_head) * a.k_head_stride;
    Ptr<CacheScalar, Access.Read> v_cache = Ptr<CacheScalar, Access.Read>(a.v_cache) + uint64_t(kv_head) * a.v_head_stride;

    LeftTile q_hi[kNvND], q_lo[kNvND];
    AccTile score_mul;
    nv_load_q<COMP>(q_base, a.q_stride, a.scale, q_hi, q_lo, score_mul);

    AccTile high = AccTile(kLowest), mass = AccTile(0.0f);
    AccTile out_acc[kNvND];
    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = AccTile(0.0f);

    static const uint kColsPerRow = 256u / kNvBK; // 8 (BK=32) or 16 (BK=16)
    uint r_st = tid / kColsPerRow;
    uint c_st = tid % kColsPerRow;
    uint dst0 = r_st * kNvStrideU + c_st * (4u * kNvVecsPerThread);
    uint total_keys = (wg_end > wg_start) ? (wg_end - wg_start) : 0u;
    uint n_tiles = (total_keys + kNvBK - 1u) / kNvBK;

    if (n_tiles > 0u) {
        uint t0 = wg_start + r_st;
        if (t0 < wg_end) {
            [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                uint vc = c_st * kNvVecsPerThread + v;
                uint d_off = dst0 + v * 4u;
#ifdef VELRI_F16_KV
                nv_store_db_u4(d_off,
                    load_a16(Ptr<uint4, Access.Read>(k_cache + uint64_t(t0) * a.k_row_stride) + vc),
                    load_a16(Ptr<uint4, Access.Read>(v_cache + uint64_t(t0) * a.v_row_stride) + vc));
#else
                Ptr<float4, Access.Read> pk = Ptr<float4, Access.Read>(k_cache + uint64_t(t0) * a.k_row_stride) + vc * 2u;
                Ptr<float4, Access.Read> pv = Ptr<float4, Access.Read>(v_cache + uint64_t(t0) * a.v_row_stride) + vc * 2u;
                nv_store_db_f32(d_off, load_a16(pk), load_a16(pk + 1u), load_a16(pv), load_a16(pv + 1u));
#endif
            }
        } else {
            [ForceUnroll] for (uint u = 0u; u < 4u * kNvVecsPerThread; ++u) { s_nv_db_k[dst0+u]=0u; s_nv_db_v[dst0+u]=0u; }
        }
        GroupMemoryBarrierWithGroupSync();

        uint st = 0u;
        for (uint ti = 0u; ti < n_tiles; ++ti) {
            uint base = wg_start + ti * kNvBK;
            uint st_off = st * kNvStageU, nxt_off = (st ^ 1u) * kNvStageU;
            bool has_next = (ti + 1u < n_tiles);
#ifdef VELRI_F16_KV
            uint4 pK[kNvVecsPerThread], pV[kNvVecsPerThread];
            [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) { pK[v] = uint4(0u); pV[v] = uint4(0u); }
            if (has_next && base + kNvBK + r_st < wg_end) {
                [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                    uint vc = c_st * kNvVecsPerThread + v;
                    pK[v] = load_a16(Ptr<uint4, Access.Read>(k_cache + uint64_t(base + kNvBK + r_st) * a.k_row_stride) + vc);
                    pV[v] = load_a16(Ptr<uint4, Access.Read>(v_cache + uint64_t(base + kNvBK + r_st) * a.v_row_stride) + vc);
                }
            }
#else
            float4 nk0[kNvVecsPerThread], nk1[kNvVecsPerThread], nv0[kNvVecsPerThread], nv1[kNvVecsPerThread];
            [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                nk0[v] = 0.0f; nk1[v] = 0.0f; nv0[v] = 0.0f; nv1[v] = 0.0f;
            }
            if (has_next && base + kNvBK + r_st < wg_end) {
                [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                    uint vc = c_st * kNvVecsPerThread + v;
                    Ptr<float4, Access.Read> pk = Ptr<float4, Access.Read>(k_cache + uint64_t(base + kNvBK + r_st) * a.k_row_stride) + vc * 2u;
                    Ptr<float4, Access.Read> pv = Ptr<float4, Access.Read>(v_cache + uint64_t(base + kNvBK + r_st) * a.v_row_stride) + vc * 2u;
                    nk0[v] = load_a16(pk); nk1[v] = load_a16(pk + 1u); nv0[v] = load_a16(pv); nv1[v] = load_a16(pv + 1u);
                }
            }
#endif
            bool warp_active = (base + kNvBK > w_start) && (base < w_end);
            LeftTile ph[kNvKTiles], pl[kNvKTiles];
            [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                ph[kt] = LeftTile(0.0h);
                pl[kt] = LeftTile(0.0h);
            }
            if (warp_active) {
                AccTile sc[kNvKTiles];
                HalfAcc sl[kNvKTiles];
                [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                    sc[kt] = AccTile(0.0f);
                    sl[kt] = HalfAcc(0.0h);
                }
                [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                    [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                        RightTile kmat = NV_LOAD_RT(s_nv_db_k, 1u, st_off + kt * 16u * kNvStrideU + i * 8u);
                        if (COMP) {
                            sc[kt] = linalg::coopMatMulAdd<float, false>(q_hi[i], kmat, sc[kt]);
                            sl[kt] = linalg::coopMatMulAdd<half,  false>(q_lo[i], kmat, sl[kt]);
                        } else {
                            sl[kt] = linalg::coopMatMulAdd<half,  false>(q_hi[i], kmat, sl[kt]);
                        }
                    }
                }
                [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                    sc[kt] = COMP ? ((sc[kt] + AccTile(sl[kt]) * (1.0f / 2048.0f)) * score_mul)
                                  : (AccTile(sl[kt]) * score_mul);
                }
                nv_online_softmax<COMP>(a, pos, q_first, base, w_last_start, w_first_end,
                                        sc, high, mass, out_acc, ph, pl);
            }

            if (has_next) {
                [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                    uint d_off = nxt_off + dst0 + v * 4u;
#ifdef VELRI_F16_KV
                    nv_store_db_u4(d_off, pK[v], pV[v]);
#else
                    nv_store_db_f32(d_off, nk0[v], nk1[v], nv0[v], nv1[v]);
#endif
                }
            }

            if (warp_active) {
                [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                    HalfAcc aux = HalfAcc(0.0h);
                    [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                        RightTile vt = NV_LOAD_RT(s_nv_db_v, 0u, st_off + kt * 16u * kNvStrideU + c * 8u);
                        if (COMP) {
                            out_acc[c] = linalg::coopMatMulAdd<float, false>(ph[kt], vt, out_acc[c]);
                            aux = linalg::coopMatMulAdd<half, false>(pl[kt], vt, aux);
                        } else {
                            aux = linalg::coopMatMulAdd<half, false>(ph[kt], vt, aux);
                        }
                    }
                    out_acc[c] = out_acc[c] + (COMP ? (AccTile(aux) * (1.0f / 2048.0f)) : AccTile(aux));
                }
            }
            if (has_next) GroupMemoryBarrierWithGroupSync();
            st ^= 1u;
        }
    }

    nv_finalize_and_repair<false>(a, wave, lane, pos, q_first, head, k_cache, v_cache, mass, out_acc);
}

#ifndef VELRI_F16_KV
// Compensated F32KV core (strict <= 5e-5 tolerance, HalfAcc for 2^-11 lo residual terms).
[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_nv_f32_comp(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 group : SV_GroupID)
{
    uint tid = gtid.x, wave = tid >> 5u, lane = tid & 31u;
    uint pos, q_first, head, kv_head, wg_start, wg_end, w_start, w_end, w_first_end, w_last_start;
    nv_decode_wg_layout(a, group, wave, pos, q_first, head, kv_head,
                        wg_start, wg_end, w_start, w_end, w_first_end, w_last_start);

    Ptr<float> q_base = Ptr<float>(a.q) + uint64_t(q_first) * a.q_stride + uint64_t(head) * kNvD;
    Ptr<float, Access.Read> k_cache = Ptr<float, Access.Read>(a.k_cache) + uint64_t(kv_head) * a.k_head_stride;
    Ptr<float, Access.Read> v_cache = Ptr<float, Access.Read>(a.v_cache) + uint64_t(kv_head) * a.v_head_stride;

    LeftTile q_hi[kNvND], q_lo[kNvND];
    AccTile score_mul;
    nv_load_q<true>(q_base, a.q_stride, a.scale, q_hi, q_lo, score_mul);

    AccTile high = AccTile(kLowest), mass = AccTile(0.0f);
    AccTile out_acc[kNvND];
    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = AccTile(0.0f);

    static const uint kColsPerRow = 256u / kNvBK;
    uint r_st = tid / kColsPerRow;
    uint c_st = tid % kColsPerRow;
    uint dst0 = r_st * kNvStrideU + c_st * (4u * kNvVecsPerThread);

    for (uint base = wg_start; base < wg_end; base += kNvBK) {
        if (base + r_st < wg_end) {
            [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                uint vc = c_st * kNvVecsPerThread + v;
                uint d_off = dst0 + v * 4u;
                Ptr<float4, Access.Read> pk = Ptr<float4, Access.Read>(k_cache + uint64_t(base + r_st) * a.k_row_stride) + vc * 2u;
                Ptr<float4, Access.Read> pv = Ptr<float4, Access.Read>(v_cache + uint64_t(base + r_st) * a.v_row_stride) + vc * 2u;
                [ForceUnroll] for (uint u = 0u; u < 2u; ++u) {
                    float4 kv = load_a16(pk + u);
                    uint kh0 = pack_half2_hi(kv.x, kv.y), kh1 = pack_half2_hi(kv.z, kv.w);
                    s_nv_khi[d_off + u * 2u] = kh0; s_nv_khi[d_off + u * 2u + 1u] = kh1;
                    s_nv_klo[d_off + u * 2u] = pack_half2_lo(kv.x, kv.y, kh0);
                    s_nv_klo[d_off + u * 2u + 1u] = pack_half2_lo(kv.z, kv.w, kh1);
                    float4 vv = load_a16(pv + u);
                    uint vh0 = pack_half2_hi(vv.x, vv.y), vh1 = pack_half2_hi(vv.z, vv.w);
                    s_nv_vhi[d_off + u * 2u] = vh0; s_nv_vhi[d_off + u * 2u + 1u] = vh1;
                    s_nv_vlo[d_off + u * 2u] = pack_half2_lo(vv.x, vv.y, vh0);
                    s_nv_vlo[d_off + u * 2u + 1u] = pack_half2_lo(vv.z, vv.w, vh1);
                }
            }
        } else {
            [ForceUnroll] for (uint u = 0u; u < 4u * kNvVecsPerThread; ++u) {
                s_nv_khi[dst0+u]=0u; s_nv_klo[dst0+u]=0u; s_nv_vhi[dst0+u]=0u; s_nv_vlo[dst0+u]=0u;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        bool warp_active = (base + kNvBK > w_start) && (base < w_end);
        if (warp_active) {
            AccTile sc[kNvKTiles];
            HalfAcc sl[kNvKTiles];
            [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                sc[kt] = AccTile(0.0f);
                sl[kt] = HalfAcc(0.0h);
            }
            [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                    uint koff = kt * 16u * kNvStrideU + i * 8u;
                    RightTile kh = NV_LOAD_RT(s_nv_khi, 1u, koff);
                    RightTile kl = NV_LOAD_RT(s_nv_klo, 1u, koff);
                    sc[kt] = linalg::coopMatMulAdd<float, false>(q_hi[i], kh, sc[kt]);
                    sl[kt] = linalg::coopMatMulAdd<half,  false>(q_hi[i], kl, sl[kt]);
                    sl[kt] = linalg::coopMatMulAdd<half,  false>(q_lo[i], kh, sl[kt]);
                }
            }
            [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                sc[kt] = (sc[kt] + AccTile(sl[kt]) * (1.0f / 2048.0f)) * score_mul;
            }
            LeftTile ph[kNvKTiles], pl[kNvKTiles];
            nv_online_softmax<true>(a, pos, q_first, base, w_last_start, w_first_end,
                                    sc, high, mass, out_acc, ph, pl);
            [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                HalfAcc corr = HalfAcc(0.0h);
                [ForceUnroll] for (uint kt = 0u; kt < kNvKTiles; ++kt) {
                    uint voff = kt * 16u * kNvStrideU + c * 8u;
                    RightTile vh = NV_LOAD_RT(s_nv_vhi, 0u, voff);
                    RightTile vl = NV_LOAD_RT(s_nv_vlo, 0u, voff);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph[kt], vh, out_acc[c]);
                    corr = linalg::coopMatMulAdd<half, false>(ph[kt], vl, corr);
                    corr = linalg::coopMatMulAdd<half, false>(pl[kt], vh, corr);
                }
                out_acc[c] = out_acc[c] + AccTile(corr) * (1.0f / 2048.0f);
            }
        }
        if (base + kNvBK < wg_end) GroupMemoryBarrierWithGroupSync();
    }

    nv_finalize_and_repair<true>(a, wave, lane, pos, q_first, head, k_cache, v_cache, mass, out_acc);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_nv_f32_fast(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 group : SV_GroupID) {
    nv_fa2_db<false>(a, gtid, group);
}
#else
[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_nv_f16kv_comp(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 group : SV_GroupID) {
    nv_fa2_db<true>(a, gtid, group);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_prefill_nv_f16kv_fast(uniform AttentionArgs a, uint3 gtid : SV_GroupThreadID, uint3 group : SV_GroupID) {
    nv_fa2_db<false>(a, gtid, group);
}
#endif
