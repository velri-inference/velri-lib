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

uint nv_pack_h2_hi(float x, float y) {
    return f32tof16(x) | (f32tof16(y) << 16u);
}

uint nv_pack_h2_lo(float x, float y, uint hi) {
    float hx = widen_half(hi);
    float hy = widen_half(hi >> 16u);
    float rx = isfinite(hx) ? (x - hx) * 2048.0f : 0.0f;
    float ry = isfinite(hy) ? (y - hy) * 2048.0f : 0.0f;
    return f32tof16(rx) | (f32tof16(ry) << 16u);
}

bool nv_is_neg_inf(float x) {
    return asuint(x) == 0xFF800000u;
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

void nv_repair_row(
    AttentionArgs a, Ptr<float4, Access.Read> q4, Ptr<float> y_row,
    Ptr<CacheScalar, Access.Read> k_cache, Ptr<CacheScalar, Access.Read> v_cache,
    DenseRangeIter range, uint side)
{
    static const uint kVec4 = kNvD / 4u;
    static const uint kChunks = kNvD / 32u;
    float high = kNegInf, mass = 0.0f;
    for (uint t = 0u; t < range.len; ++t) {
        uint pos = range.start + t;
        Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
        float d = 0.0f;
        for (uint i = 0u; i < kVec4; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
        float s = d * (a.scale * kLog2E);
        float nh = max(high, s);
        bool neg_inf_max = nv_is_neg_inf(nh);
        float carry = (mass == 0.0f) ? 0.0f : (neg_inf_max ? 1.0f : exp2(high - nh));
        float w = !neg_inf_max ? exp2(s - nh) : ((s != s) ? s : 0.0f);
        mass = mass * carry + w;
        high = nh;
    }
    float inv_mass = (mass == 0.0f) ? 0.0f : (1.0f / mass);
    for (uint h = 0u; h < kChunks; ++h) {
        float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
        uint c4 = h * 8u + side * 4u;
        for (uint t = 0u; t < range.len; ++t) {
            uint pos = range.start + t;
            Ptr<CacheVector, Access.Read> kr = Ptr<CacheVector, Access.Read>(k_cache + uint64_t(pos) * a.k_row_stride);
            float d = 0.0f;
            for (uint i = 0u; i < kVec4; ++i) d += dot(load_a16(q4 + i), load_cache4(kr + i));
            float s = d * (a.scale * kLog2E);
            float w = !nv_is_neg_inf(high) ? exp2(s - high) : ((s != s) ? s : 0.0f);
            Ptr<CacheVector, Access.Read> vr = Ptr<CacheVector, Access.Read>(v_cache + uint64_t(pos) * a.v_row_stride);
            [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
                acc[u] = fma(float4(w), load_cache4(vr + c4 + u), acc[u]);
            }
        }
        uint base_col = h * 32u + side * 16u;
        [ForceUnroll] for (uint u = 0u; u < 4u; ++u) {
            store_f32x4_maybe_a16(y_row + base_col + u * 4u, acc[u] * inv_mass);
        }
    }
}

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
            nv_repair_row(a, q4, y_row, k_cache, v_cache, range, side);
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

    LeftTile q_hi[kNvND];
    LeftTile q_lo[kNvND];
    AccTile q_mag = AccTile(0.0f);
    AccTile q_f32[kNvND];
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        q_f32[j] = AccTile.Load<linalg::CoopMatMatrixLayout.RowMajor>(q_base + j * 16u, 0u, a.q_stride);
        q_mag = Tuple<AccTile, AccTile>(q_mag, q_f32[j]).MapElement(nv_max_abs_el);
    }
    AccTile q_scale = q_mag.ReduceRow<16>(nv_max_val).MapElement(nv_nz_scale);
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        AccTile qn = q_f32[j] / q_scale;
        q_hi[j] = LeftTile(qn);
        if (COMP) q_lo[j] = LeftTile(qn.MapElement(nv_residual_f16_lo));
        else q_lo[j] = q_hi[j];
    }
    AccTile score_mul = q_scale * (a.scale * kLog2E);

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
                uint4 kv = load_a16(Ptr<uint4, Access.Read>(k_cache + uint64_t(t0) * a.k_row_stride) + vc);
                uint4 vv = load_a16(Ptr<uint4, Access.Read>(v_cache + uint64_t(t0) * a.v_row_stride) + vc);
                s_nv_db_k[d_off+0u]=kv.x; s_nv_db_k[d_off+1u]=kv.y; s_nv_db_k[d_off+2u]=kv.z; s_nv_db_k[d_off+3u]=kv.w;
                s_nv_db_v[d_off+0u]=vv.x; s_nv_db_v[d_off+1u]=vv.y; s_nv_db_v[d_off+2u]=vv.z; s_nv_db_v[d_off+3u]=vv.w;
#else
                Ptr<float4, Access.Read> pk = Ptr<float4, Access.Read>(k_cache + uint64_t(t0) * a.k_row_stride) + vc * 2u;
                Ptr<float4, Access.Read> pv = Ptr<float4, Access.Read>(v_cache + uint64_t(t0) * a.v_row_stride) + vc * 2u;
                float4 k0 = load_a16(pk), k1 = load_a16(pk + 1u), v0 = load_a16(pv), v1 = load_a16(pv + 1u);
                s_nv_db_k[d_off+0u]=nv_pack_h2_hi(k0.x,k0.y); s_nv_db_k[d_off+1u]=nv_pack_h2_hi(k0.z,k0.w);
                s_nv_db_k[d_off+2u]=nv_pack_h2_hi(k1.x,k1.y); s_nv_db_k[d_off+3u]=nv_pack_h2_hi(k1.z,k1.w);
                s_nv_db_v[d_off+0u]=nv_pack_h2_hi(v0.x,v0.y); s_nv_db_v[d_off+1u]=nv_pack_h2_hi(v0.z,v0.w);
                s_nv_db_v[d_off+2u]=nv_pack_h2_hi(v1.x,v1.y); s_nv_db_v[d_off+3u]=nv_pack_h2_hi(v1.z,v1.w);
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
            LeftTile ph0 = LeftTile(0.0h), ph1 = LeftTile(0.0h);
            LeftTile pl0 = LeftTile(0.0h), pl1 = LeftTile(0.0h);
            if (warp_active) {
                if (kNvBK == 32u) {
                    AccTile sc0, sc1;
                    if (COMP) {
                        sc0 = AccTile(0.0f); sc1 = AccTile(0.0f);
                        HalfAcc sl0 = HalfAcc(0.0h), sl1 = HalfAcc(0.0h);
                        [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                            RightTile k0 = NV_LOAD_RT(s_nv_db_k, 1u, st_off + i * 8u);
                            RightTile k1 = NV_LOAD_RT(s_nv_db_k, 1u, st_off + 16u * kNvStrideU + i * 8u);
                            sc0 = linalg::coopMatMulAdd<float, false>(q_hi[i], k0, sc0);
                            sl0 = linalg::coopMatMulAdd<half,  false>(q_lo[i], k0, sl0);
                            sc1 = linalg::coopMatMulAdd<float, false>(q_hi[i], k1, sc1);
                            sl1 = linalg::coopMatMulAdd<half,  false>(q_lo[i], k1, sl1);
                        }
                        sc0 = (sc0 + AccTile(sl0) * (1.0f / 2048.0f)) * score_mul;
                        sc1 = (sc1 + AccTile(sl1) * (1.0f / 2048.0f)) * score_mul;
                    } else {
                        HalfAcc h0 = HalfAcc(0.0h), h1 = HalfAcc(0.0h);
                        [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                            h0 = linalg::coopMatMulAdd<half, false>(q_hi[i], NV_LOAD_RT(s_nv_db_k, 1u, st_off + i * 8u), h0);
                            h1 = linalg::coopMatMulAdd<half, false>(q_hi[i], NV_LOAD_RT(s_nv_db_k, 1u, st_off + 16u * kNvStrideU + i * 8u), h1);
                        }
                        sc0 = AccTile(h0) * score_mul;
                        sc1 = AccTile(h1) * score_mul;
                    }

                    if (base < w_last_start || base + 32u > w_first_end) {
                        if (base < w_last_start || base + 16u > w_first_end) {
                            RangeMaskNV rm0 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base };
                            sc0 = sc0.MapElement(rm0);
                        }
                        if (base + 16u < w_last_start || base + 32u > w_first_end) {
                            RangeMaskNV rm1 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base + 16u };
                            sc1 = sc1.MapElement(rm1);
                        }
                    }

                    AccTile nh = Tuple<AccTile, AccTile>(high, Tuple<AccTile, AccTile>(sc0, sc1).MapElement(nv_max_el)).MapElement(nv_max_el).ReduceRow<16>(nv_max_val);
                    AccTile carry = (high - nh).MapElement(nv_exp2_el);
                    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = out_acc[c] * carry;
                    sc0 = (sc0 - nh).MapElement(nv_exp2_el);
                    sc1 = (sc1 - nh).MapElement(nv_exp2_el);
                    mass = mass * carry + (sc0 + sc1);
                    high = nh;
                    ph0 = LeftTile(sc0); ph1 = LeftTile(sc1);
                    if (COMP) {
                        pl0 = LeftTile(sc0.MapElement(nv_residual_f16_lo));
                        pl1 = LeftTile(sc1.MapElement(nv_residual_f16_lo));
                    }
                } else {
                    AccTile sc0;
                    if (COMP) {
                        sc0 = AccTile(0.0f);
                        HalfAcc sl0 = HalfAcc(0.0h);
                        [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                            RightTile k0 = NV_LOAD_RT(s_nv_db_k, 1u, st_off + i * 8u);
                            sc0 = linalg::coopMatMulAdd<float, false>(q_hi[i], k0, sc0);
                            sl0 = linalg::coopMatMulAdd<half,  false>(q_lo[i], k0, sl0);
                        }
                        sc0 = (sc0 + AccTile(sl0) * (1.0f / 2048.0f)) * score_mul;
                    } else {
                        HalfAcc h0 = HalfAcc(0.0h);
                        [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                            h0 = linalg::coopMatMulAdd<half, false>(q_hi[i], NV_LOAD_RT(s_nv_db_k, 1u, st_off + i * 8u), h0);
                        }
                        sc0 = AccTile(h0) * score_mul;
                    }
                    if (base < w_last_start || base + 16u > w_first_end) {
                        RangeMaskNV rm0 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base };
                        sc0 = sc0.MapElement(rm0);
                    }
                    AccTile nh = Tuple<AccTile, AccTile>(high, sc0).MapElement(nv_max_el).ReduceRow<16>(nv_max_val);
                    AccTile carry = (high - nh).MapElement(nv_exp2_el);
                    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = out_acc[c] * carry;
                    sc0 = (sc0 - nh).MapElement(nv_exp2_el);
                    mass = mass * carry + sc0;
                    high = nh;
                    ph0 = LeftTile(sc0);
                    if (COMP) pl0 = LeftTile(sc0.MapElement(nv_residual_f16_lo));
                }
            }

            if (has_next) {
                [ForceUnroll] for (uint v = 0u; v < kNvVecsPerThread; ++v) {
                    uint d_off = nxt_off + dst0 + v * 4u;
#ifdef VELRI_F16_KV
                    s_nv_db_k[d_off+0u]=pK[v].x; s_nv_db_k[d_off+1u]=pK[v].y; s_nv_db_k[d_off+2u]=pK[v].z; s_nv_db_k[d_off+3u]=pK[v].w;
                    s_nv_db_v[d_off+0u]=pV[v].x; s_nv_db_v[d_off+1u]=pV[v].y; s_nv_db_v[d_off+2u]=pV[v].z; s_nv_db_v[d_off+3u]=pV[v].w;
#else
                    s_nv_db_k[d_off+0u]=nv_pack_h2_hi(nk0[v].x,nk0[v].y); s_nv_db_k[d_off+1u]=nv_pack_h2_hi(nk0[v].z,nk0[v].w);
                    s_nv_db_k[d_off+2u]=nv_pack_h2_hi(nk1[v].x,nk1[v].y); s_nv_db_k[d_off+3u]=nv_pack_h2_hi(nk1[v].z,nk1[v].w);
                    s_nv_db_v[d_off+0u]=nv_pack_h2_hi(nv0[v].x,nv0[v].y); s_nv_db_v[d_off+1u]=nv_pack_h2_hi(nv0[v].z,nv0[v].w);
                    s_nv_db_v[d_off+2u]=nv_pack_h2_hi(nv1[v].x,nv1[v].y); s_nv_db_v[d_off+3u]=nv_pack_h2_hi(nv1[v].z,nv1[v].w);
#endif
                }
            }

            if (warp_active) {
                if (COMP) {
                    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                        RightTile v0 = NV_LOAD_RT(s_nv_db_v, 0u, st_off + c * 8u);
                        out_acc[c] = linalg::coopMatMulAdd<float, false>(ph0, v0, out_acc[c]);
                        HalfAcc corr = linalg::coopMatMulAdd<half, false>(pl0, v0, HalfAcc(0.0h));
                        if (kNvBK == 32u) {
                            RightTile v1 = NV_LOAD_RT(s_nv_db_v, 0u, st_off + 16u * kNvStrideU + c * 8u);
                            out_acc[c] = linalg::coopMatMulAdd<float, false>(ph1, v1, out_acc[c]);
                            corr = linalg::coopMatMulAdd<half, false>(pl1, v1, corr);
                        }
                        out_acc[c] = out_acc[c] + AccTile(corr) * (1.0f / 2048.0f);
                    }
                } else {
                    [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                        HalfAcc pv = linalg::coopMatMulAdd<half, false>(ph0, NV_LOAD_RT(s_nv_db_v, 0u, st_off + c * 8u), HalfAcc(0.0h));
                        if (kNvBK == 32u) {
                            pv = linalg::coopMatMulAdd<half, false>(ph1, NV_LOAD_RT(s_nv_db_v, 0u, st_off + 16u * kNvStrideU + c * 8u), pv);
                        }
                        out_acc[c] = out_acc[c] + AccTile(pv);
                    }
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
    AccTile q_mag = AccTile(0.0f), q_f32[kNvND];
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        q_f32[j] = AccTile.Load<linalg::CoopMatMatrixLayout.RowMajor>(q_base + j * 16u, 0u, a.q_stride);
        q_mag = Tuple<AccTile, AccTile>(q_mag, q_f32[j]).MapElement(nv_max_abs_el);
    }
    AccTile q_scale = q_mag.ReduceRow<16>(nv_max_val).MapElement(nv_nz_scale);
    [ForceUnroll] for (uint j = 0u; j < kNvND; ++j) {
        AccTile qn = q_f32[j] / q_scale;
        q_hi[j] = LeftTile(qn);
        q_lo[j] = LeftTile(qn.MapElement(nv_residual_f16_lo));
    }
    AccTile score_mul = q_scale * (a.scale * kLog2E);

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
                    uint kh0 = nv_pack_h2_hi(kv.x, kv.y), kh1 = nv_pack_h2_hi(kv.z, kv.w);
                    s_nv_khi[d_off + u * 2u] = kh0; s_nv_khi[d_off + u * 2u + 1u] = kh1;
                    s_nv_klo[d_off + u * 2u] = nv_pack_h2_lo(kv.x, kv.y, kh0);
                    s_nv_klo[d_off + u * 2u + 1u] = nv_pack_h2_lo(kv.z, kv.w, kh1);
                    float4 vv = load_a16(pv + u);
                    uint vh0 = nv_pack_h2_hi(vv.x, vv.y), vh1 = nv_pack_h2_hi(vv.z, vv.w);
                    s_nv_vhi[d_off + u * 2u] = vh0; s_nv_vhi[d_off + u * 2u + 1u] = vh1;
                    s_nv_vlo[d_off + u * 2u] = nv_pack_h2_lo(vv.x, vv.y, vh0);
                    s_nv_vlo[d_off + u * 2u + 1u] = nv_pack_h2_lo(vv.z, vv.w, vh1);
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
            if (kNvBK == 32u) {
                AccTile sc0 = AccTile(0.0f), sc1 = AccTile(0.0f);
                HalfAcc sl0 = HalfAcc(0.0h), sl1 = HalfAcc(0.0h);
                [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                    RightTile kh0 = NV_LOAD_RT(s_nv_khi, 1u, i * 8u);
                    RightTile kl0 = NV_LOAD_RT(s_nv_klo, 1u, i * 8u);
                    RightTile kh1 = NV_LOAD_RT(s_nv_khi, 1u, 16u * kNvStrideU + i * 8u);
                    RightTile kl1 = NV_LOAD_RT(s_nv_klo, 1u, 16u * kNvStrideU + i * 8u);
                    sc0 = linalg::coopMatMulAdd<float, false>(q_hi[i], kh0, sc0);
                    sl0 = linalg::coopMatMulAdd<half,  false>(q_hi[i], kl0, sl0);
                    sl0 = linalg::coopMatMulAdd<half,  false>(q_lo[i], kh0, sl0);
                    sc1 = linalg::coopMatMulAdd<float, false>(q_hi[i], kh1, sc1);
                    sl1 = linalg::coopMatMulAdd<half,  false>(q_hi[i], kl1, sl1);
                    sl1 = linalg::coopMatMulAdd<half,  false>(q_lo[i], kh1, sl1);
                }
                sc0 = (sc0 + AccTile(sl0) * (1.0f / 2048.0f)) * score_mul;
                sc1 = (sc1 + AccTile(sl1) * (1.0f / 2048.0f)) * score_mul;
                if (base < w_last_start || base + 32u > w_first_end) {
                    if (base < w_last_start || base + 16u > w_first_end) {
                        RangeMaskNV rm0 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base };
                        sc0 = sc0.MapElement(rm0);
                    }
                    if (base + 16u < w_last_start || base + 32u > w_first_end) {
                        RangeMaskNV rm1 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base + 16u };
                        sc1 = sc1.MapElement(rm1);
                    }
                }
                AccTile nh = Tuple<AccTile, AccTile>(high, Tuple<AccTile, AccTile>(sc0, sc1).MapElement(nv_max_el)).MapElement(nv_max_el).ReduceRow<16>(nv_max_val);
                AccTile carry = (high - nh).MapElement(nv_exp2_el);
                [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = out_acc[c] * carry;
                sc0 = (sc0 - nh).MapElement(nv_exp2_el);
                sc1 = (sc1 - nh).MapElement(nv_exp2_el);
                mass = mass * carry + (sc0 + sc1);
                high = nh;
                LeftTile ph0 = LeftTile(sc0), pl0 = LeftTile(sc0.MapElement(nv_residual_f16_lo));
                LeftTile ph1 = LeftTile(sc1), pl1 = LeftTile(sc1.MapElement(nv_residual_f16_lo));
                [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                    RightTile vh0 = NV_LOAD_RT(s_nv_vhi, 0u, c * 8u);
                    RightTile vl0 = NV_LOAD_RT(s_nv_vlo, 0u, c * 8u);
                    RightTile vh1 = NV_LOAD_RT(s_nv_vhi, 0u, 16u * kNvStrideU + c * 8u);
                    RightTile vl1 = NV_LOAD_RT(s_nv_vlo, 0u, 16u * kNvStrideU + c * 8u);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph0, vh0, out_acc[c]);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph1, vh1, out_acc[c]);
                    HalfAcc corr = HalfAcc(0.0h);
                    corr = linalg::coopMatMulAdd<half, false>(ph0, vl0, corr);
                    corr = linalg::coopMatMulAdd<half, false>(pl0, vh0, corr);
                    corr = linalg::coopMatMulAdd<half, false>(ph1, vl1, corr);
                    corr = linalg::coopMatMulAdd<half, false>(pl1, vh1, corr);
                    out_acc[c] = out_acc[c] + AccTile(corr) * (1.0f / 2048.0f);
                }
            } else {
                AccTile sc0 = AccTile(0.0f);
                HalfAcc sl0 = HalfAcc(0.0h);
                [ForceUnroll] for (uint i = 0u; i < kNvND; ++i) {
                    RightTile kh0 = NV_LOAD_RT(s_nv_khi, 1u, i * 8u);
                    RightTile kl0 = NV_LOAD_RT(s_nv_klo, 1u, i * 8u);
                    sc0 = linalg::coopMatMulAdd<float, false>(q_hi[i], kh0, sc0);
                    sl0 = linalg::coopMatMulAdd<half,  false>(q_hi[i], kl0, sl0);
                    sl0 = linalg::coopMatMulAdd<half,  false>(q_lo[i], kh0, sl0);
                }
                sc0 = (sc0 + AccTile(sl0) * (1.0f / 2048.0f)) * score_mul;
                if (base < w_last_start || base + 16u > w_first_end) {
                    RangeMaskNV rm0 = { pos, q_first, a.rows, a.max_ctx, a.sliding_window, a.causal, base };
                    sc0 = sc0.MapElement(rm0);
                }
                AccTile nh = Tuple<AccTile, AccTile>(high, sc0).MapElement(nv_max_el).ReduceRow<16>(nv_max_val);
                AccTile carry = (high - nh).MapElement(nv_exp2_el);
                [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) out_acc[c] = out_acc[c] * carry;
                sc0 = (sc0 - nh).MapElement(nv_exp2_el);
                mass = mass * carry + sc0;
                high = nh;
                LeftTile ph0 = LeftTile(sc0), pl0 = LeftTile(sc0.MapElement(nv_residual_f16_lo));
                [ForceUnroll] for (uint c = 0u; c < kNvND; ++c) {
                    RightTile vh0 = NV_LOAD_RT(s_nv_vhi, 0u, c * 8u);
                    RightTile vl0 = NV_LOAD_RT(s_nv_vlo, 0u, c * 8u);
                    out_acc[c] = linalg::coopMatMulAdd<float, false>(ph0, vh0, out_acc[c]);
                    HalfAcc corr = HalfAcc(0.0h);
                    corr = linalg::coopMatMulAdd<half, false>(ph0, vl0, corr);
                    corr = linalg::coopMatMulAdd<half, false>(pl0, vh0, corr);
                    out_acc[c] = out_acc[c] + AccTile(corr) * (1.0f / 2048.0f);
                }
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
