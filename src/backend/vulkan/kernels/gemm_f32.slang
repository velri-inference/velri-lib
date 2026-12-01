// Vulkan Double-Buffered BK=16 Warp-Uniform Tiled F32 GEMM (64x128 WG, 256T, 8x4)
// + Split-K Reduction.
import numeric;
import epilogue;
import vk_common;

static const uint kSmemStrideA = 17u;
static const uint kSmemStrideB = 33u;
static const uint kSmemStageA = 16u * kSmemStrideA;
static const uint kSmemStageB = 16u * kSmemStrideB;

// 2 * 16 * (17 + 33) * 16 B = 25600 B (gated on VK_CAP_SHARED_32K).
groupshared float4 s_f32_a[2u * kSmemStageA];
groupshared float4 s_f32_b[2u * kSmemStageB];

float4 load_f32x4_safe(Ptr<float, Access.Read> base, uint row, uint row_lim,
                       uint k, uint k_lim, uint stride, bool aligned4)
{
    if (row >= row_lim || k >= k_lim) return float4(0.0f);
    uint64_t off = uint64_t(row) * uint64_t(stride) + uint64_t(k);
    if (aligned4 && k + 4u <= k_lim) {
        return load_a16(Ptr<float4, Access.Read>(base + off));
    }
    return float4(
        (k + 0u < k_lim) ? base[off + 0u] : 0.0f,
        (k + 1u < k_lim) ? base[off + 1u] : 0.0f,
        (k + 2u < k_lim) ? base[off + 2u] : 0.0f,
        (k + 3u < k_lim) ? base[off + 3u] : 0.0f);
}

void store_f32_a_transposed(uint sb, uint comp, float4 v) {
    s_f32_a[sb + 0u * kSmemStrideA][comp] = v.x;
    s_f32_a[sb + 1u * kSmemStrideA][comp] = v.y;
    s_f32_a[sb + 2u * kSmemStrideA][comp] = v.z;
    s_f32_a[sb + 3u * kSmemStrideA][comp] = v.w;
}

void store_f32_b_transposed(uint sb, uint comp, float4 v) {
    s_f32_b[sb + 0u * kSmemStrideB][comp] = v.x;
    s_f32_b[sb + 1u * kSmemStrideB][comp] = v.y;
    s_f32_b[sb + 2u * kSmemStrideB][comp] = v.z;
    s_f32_b[sb + 3u * kSmemStrideB][comp] = v.w;
}

void f32_gemm_mma16_step(inout float4 acc[8], uint b_a, uint b_b, uint kk, uint a_base, uint lane) {
    float4 b0 = s_f32_b[b_b + kk * kSmemStrideB + lane];
    float4 a0 = s_f32_a[b_a + kk * kSmemStrideA + a_base + 0u];
    float4 a1 = s_f32_a[b_a + kk * kSmemStrideA + a_base + 1u];
    acc[0] = fma(float4(a0.x), b0, acc[0]);
    acc[1] = fma(float4(a0.y), b0, acc[1]);
    acc[2] = fma(float4(a0.z), b0, acc[2]);
    acc[3] = fma(float4(a0.w), b0, acc[3]);
    acc[4] = fma(float4(a1.x), b0, acc[4]);
    acc[5] = fma(float4(a1.y), b0, acc[5]);
    acc[6] = fma(float4(a1.z), b0, acc[6]);
    acc[7] = fma(float4(a1.w), b0, acc[7]);
}

void f32_gemm_store_epilogue(
    uniform LinearArgs<float, float, float> a,
    Ptr<float> y_out, uint flags_eff,
    float4 acc[8], uint row0, uint col0, uint warp_id, uint lane)
{
    uint c0 = col0 + lane * 4u;
    if (c0 >= a.m) return;

    EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, flags_eff);
    bool y_vec = is_ptr_aligned16(y_out) && ((a.y_stride & 3u) == 0u);
    bool c0_vec = y_vec && (c0 + 4u <= a.m);
    float4 bias0 = float4(0.0f);
    if (ep.has_bias != 0u && c0_vec) {
        bias0 = load_f32x4_maybe_a16(a.bias + c0);
    }

    uint r_base = row0 + warp_id * 8u;
    [ForceUnroll] for (uint i = 0u; i < 8u; ++i) {
        uint r = r_base + i;
        if (r >= a.rows) break;
        Ptr<float> yr = y_out + uint64_t(r) * uint64_t(a.y_stride);
        if (c0_vec) {
            store_a16(Ptr<float4>(yr + c0), acc[i] + bias0);
        } else {
            store_epilogue_f32x4<EpBias>(yr, r, c0, a.m, false, acc[i], ep);
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_f32(uniform LinearArgs<float, float, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint grid_x = (a.m + 127u) >> 7u;
    uint grid_y = (a.rows + 63u) >> 6u;
    uint2 tile = swizzle_tile_2d(gid, grid_x, grid_y);
    uint row0 = tile.y * 64u;
    uint col0 = tile.x * 128u;

    uint warp_id = tid >> 5u;
    uint lane = tid & 31u;
    uint a_base = warp_id * 2u;

    uint l_lk = (tid & 3u) << 2u;
    uint lr0 = tid >> 2u;
    uint lr1 = lr0 + 64u;
    uint s_comp = lr0 & 3u;
    uint sa0 = l_lk * kSmemStrideA + (lr0 >> 2u);
    uint sb0 = l_lk * kSmemStrideB + (lr0 >> 2u);
    uint sb1 = l_lk * kSmemStrideB + (lr1 >> 2u);

    uint k_start = 0u;
    uint k_len = a.k;
    Ptr<float> y_out = a.y;
    uint flags_eff = a.flags;
    if (a.split_k > 1u) {
        uint total_kt = (a.k + 15u) >> 4u;
        uint kt_per = (total_kt + a.split_k - 1u) / a.split_k;
        uint k_chunk = kt_per << 4u;
        k_start = min(a.k, gid.z * k_chunk);
        uint k_end = min(a.k, k_start + k_chunk);
        k_len = k_end - k_start;
        y_out = a.y + uint64_t(gid.z) * (uint64_t(a.rows) * uint64_t(a.y_stride));
        flags_eff = 0u;
    }

    Ptr<float, Access.Read> x_base = a.x + k_start;
    Ptr<float, Access.Read> w_base = a.w + k_start;
    bool aligned4 = is_ptr_aligned16(x_base) && is_ptr_aligned16(w_base) &&
                    ((a.x_stride & 3u) == 0u) && ((a.w_stride & 3u) == 0u);
    bool fast_interior = aligned4 && ((k_len & 15u) == 0u) &&
                         (row0 + 64u <= a.rows) && (col0 + 128u <= a.m);
    uint num_k_tiles = (k_len + 15u) >> 4u;

    float4 acc[8];
    [ForceUnroll] for (uint i = 0u; i < 8u; ++i) {
        acc[i] = float4(0.0f);
    }

    if (fast_interior && num_k_tiles > 0u) {
        Ptr<float4, Access.Read> xp0 = Ptr<float4, Access.Read>(
            x_base + uint64_t(row0 + lr0) * uint64_t(a.x_stride) + uint64_t(l_lk));
        Ptr<float4, Access.Read> wp0 = Ptr<float4, Access.Read>(
            w_base + uint64_t(col0 + lr0) * uint64_t(a.w_stride) + uint64_t(l_lk));
        Ptr<float4, Access.Read> wp1 = Ptr<float4, Access.Read>(
            w_base + uint64_t(col0 + lr1) * uint64_t(a.w_stride) + uint64_t(l_lk));

        store_f32_a_transposed(sa0, s_comp, load_a16(xp0));
        store_f32_b_transposed(sb0, s_comp, load_a16(wp0));
        store_f32_b_transposed(sb1, s_comp, load_a16(wp1));
        GroupMemoryBarrierWithGroupSync();

        uint stage = 0u;
        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            bool has_next = (kt + 1u < num_k_tiles);
            float4 pa0 = float4(0.0f), pb0 = float4(0.0f), pb1 = float4(0.0f);
            if (has_next) {
                uint k_u4 = (kt + 1u) << 2u;
                pa0 = load_a16(xp0 + k_u4);
                pb0 = load_a16(wp0 + k_u4);
                pb1 = load_a16(wp1 + k_u4);
            }
            uint b_a = stage * kSmemStageA;
            uint b_b = stage * kSmemStageB;
            [ForceUnroll] for (uint kk = 0u; kk < 16u; ++kk) {
                f32_gemm_mma16_step(acc, b_a, b_b, kk, a_base, lane);
            }
            if (has_next) {
                uint next_stage = stage ^ 1u;
                uint nba = next_stage * kSmemStageA;
                uint nbb = next_stage * kSmemStageB;
                store_f32_a_transposed(nba + sa0, s_comp, pa0);
                store_f32_b_transposed(nbb + sb0, s_comp, pb0);
                store_f32_b_transposed(nbb + sb1, s_comp, pb1);
                GroupMemoryBarrierWithGroupSync();
                stage = next_stage;
            }
        }
        bool y_vec = is_ptr_aligned16(y_out) && ((a.y_stride & 3u) == 0u);
        if (flags_eff == 0u && y_vec) {
            uint r_base = row0 + warp_id * 8u;
            uint c0 = col0 + lane * 4u;
            [ForceUnroll] for (uint i = 0u; i < 8u; ++i) {
                store_a16(Ptr<float4>(y_out + uint64_t(r_base + i) * uint64_t(a.y_stride) + uint64_t(c0)), acc[i]);
            }
            return;
        }
        f32_gemm_store_epilogue(a, y_out, flags_eff, acc, row0, col0, warp_id, lane);
        return;
    }

    for (uint kt = 0u; kt < num_k_tiles; ++kt) {
        uint k0 = kt << 4u;
        float4 va0 = load_f32x4_safe(x_base, row0 + lr0, a.rows, k0 + l_lk, k_len, a.x_stride, aligned4);
        float4 vb0 = load_f32x4_safe(w_base, col0 + lr0, a.m,    k0 + l_lk, k_len, a.w_stride, aligned4);
        float4 vb1 = load_f32x4_safe(w_base, col0 + lr1, a.m,    k0 + l_lk, k_len, a.w_stride, aligned4);
        store_f32_a_transposed(sa0, s_comp, va0);
        store_f32_b_transposed(sb0, s_comp, vb0);
        store_f32_b_transposed(sb1, s_comp, vb1);
        GroupMemoryBarrierWithGroupSync();
        for (uint kk = 0u; kk < 16u; ++kk) {
            f32_gemm_mma16_step(acc, 0u, 0u, kk, a_base, lane);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    f32_gemm_store_epilogue(a, y_out, flags_eff, acc, row0, col0, warp_id, lane);
}

// ----------------------------------------------------------------------------
// Large-shape F32 GEMM: 128x256 WG, 256T (8 warps, 16x8/thread), warp-uniform A,
// scalar snake register-reuse ordering, BK=16 bank-conflict-free SMEM (25,088 B).
// ----------------------------------------------------------------------------
static const uint kLrgStrA = 33u;
static const uint kLrgStrB = 65u;
groupshared float4 s_f32l_a[16u * kLrgStrA];
groupshared float4 s_f32l_b[16u * kLrgStrB];

void fma_16x4_snake(inout float cx[16], inout float cy[16], inout float cz[16], inout float cw[16],
                    float4 a0, float4 a1, float4 a2, float4 a3, float4 b0) {
    cx[ 0]=fma(a0.x,b0.x,cx[ 0]); cx[ 1]=fma(a0.y,b0.x,cx[ 1]); cx[ 2]=fma(a0.z,b0.x,cx[ 2]); cx[ 3]=fma(a0.w,b0.x,cx[ 3]);
    cx[ 4]=fma(a1.x,b0.x,cx[ 4]); cx[ 5]=fma(a1.y,b0.x,cx[ 5]); cx[ 6]=fma(a1.z,b0.x,cx[ 6]); cx[ 7]=fma(a1.w,b0.x,cx[ 7]);
    cx[ 8]=fma(a2.x,b0.x,cx[ 8]); cx[ 9]=fma(a2.y,b0.x,cx[ 9]); cx[10]=fma(a2.z,b0.x,cx[10]); cx[11]=fma(a2.w,b0.x,cx[11]);
    cx[12]=fma(a3.x,b0.x,cx[12]); cx[13]=fma(a3.y,b0.x,cx[13]); cx[14]=fma(a3.z,b0.x,cx[14]); cx[15]=fma(a3.w,b0.x,cx[15]);
    cy[15]=fma(a3.w,b0.y,cy[15]); cy[14]=fma(a3.z,b0.y,cy[14]); cy[13]=fma(a3.y,b0.y,cy[13]); cy[12]=fma(a3.x,b0.y,cy[12]);
    cy[11]=fma(a2.w,b0.y,cy[11]); cy[10]=fma(a2.z,b0.y,cy[10]); cy[ 9]=fma(a2.y,b0.y,cy[ 9]); cy[ 8]=fma(a2.x,b0.y,cy[ 8]);
    cy[ 7]=fma(a1.w,b0.y,cy[ 7]); cy[ 6]=fma(a1.z,b0.y,cy[ 6]); cy[ 5]=fma(a1.y,b0.y,cy[ 5]); cy[ 4]=fma(a1.x,b0.y,cy[ 4]);
    cy[ 3]=fma(a0.w,b0.y,cy[ 3]); cy[ 2]=fma(a0.z,b0.y,cy[ 2]); cy[ 1]=fma(a0.y,b0.y,cy[ 1]); cy[ 0]=fma(a0.x,b0.y,cy[ 0]);
    cz[ 0]=fma(a0.x,b0.z,cz[ 0]); cz[ 1]=fma(a0.y,b0.z,cz[ 1]); cz[ 2]=fma(a0.z,b0.z,cz[ 2]); cz[ 3]=fma(a0.w,b0.z,cz[ 3]);
    cz[ 4]=fma(a1.x,b0.z,cz[ 4]); cz[ 5]=fma(a1.y,b0.z,cz[ 5]); cz[ 6]=fma(a1.z,b0.z,cz[ 6]); cz[ 7]=fma(a1.w,b0.z,cz[ 7]);
    cz[ 8]=fma(a2.x,b0.z,cz[ 8]); cz[ 9]=fma(a2.y,b0.z,cz[ 9]); cz[10]=fma(a2.z,b0.z,cz[10]); cz[11]=fma(a2.w,b0.z,cz[11]);
    cz[12]=fma(a3.x,b0.z,cz[12]); cz[13]=fma(a3.y,b0.z,cz[13]); cz[14]=fma(a3.z,b0.z,cz[14]); cz[15]=fma(a3.w,b0.z,cz[15]);
    cw[15]=fma(a3.w,b0.w,cw[15]); cw[14]=fma(a3.z,b0.w,cw[14]); cw[13]=fma(a3.y,b0.w,cw[13]); cw[12]=fma(a3.x,b0.w,cw[12]);
    cw[11]=fma(a2.w,b0.w,cw[11]); cw[10]=fma(a2.z,b0.w,cw[10]); cw[ 9]=fma(a2.y,b0.w,cw[ 9]); cw[ 8]=fma(a2.x,b0.w,cw[ 8]);
    cw[ 7]=fma(a1.w,b0.w,cw[ 7]); cw[ 6]=fma(a1.z,b0.w,cw[ 6]); cw[ 5]=fma(a1.y,b0.w,cw[ 5]); cw[ 4]=fma(a1.x,b0.w,cw[ 4]);
    cw[ 3]=fma(a0.w,b0.w,cw[ 3]); cw[ 2]=fma(a0.z,b0.w,cw[ 2]); cw[ 1]=fma(a0.y,b0.w,cw[ 1]); cw[ 0]=fma(a0.x,b0.w,cw[ 0]);
}

void store_f32l_a(uint sb, uint comp, float4 v) {
    s_f32l_a[sb + 0u * kLrgStrA][comp] = v.x;
    s_f32l_a[sb + 1u * kLrgStrA][comp] = v.y;
    s_f32l_a[sb + 2u * kLrgStrA][comp] = v.z;
    s_f32l_a[sb + 3u * kLrgStrA][comp] = v.w;
}

void store_f32l_b(uint sb, uint comp, float4 v) {
    s_f32l_b[sb + 0u * kLrgStrB][comp] = v.x;
    s_f32l_b[sb + 1u * kLrgStrB][comp] = v.y;
    s_f32l_b[sb + 2u * kLrgStrB][comp] = v.z;
    s_f32l_b[sb + 3u * kLrgStrB][comp] = v.w;
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_gemm_f32_128x256(uniform LinearArgs<float, float, float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint grid_x = (a.m + 255u) >> 8u;
    uint grid_y = (a.rows + 127u) >> 7u;
    uint2 tile = swizzle_tile_2d(gid, grid_x, grid_y);
    uint row0 = tile.y * 128u;
    uint col0 = tile.x * 256u;

    uint warp = tid >> 5u;
    uint lane = tid & 31u;
    uint a_base = warp * 4u;

    uint lr = tid >> 2u;
    uint lk = (tid & 3u) << 2u;
    uint comp = lr & 3u;
    uint sa0 = lk * kLrgStrA + (lr >> 2u);
    uint sa1 = lk * kLrgStrA + ((lr + 64u) >> 2u);
    uint sb0 = lk * kLrgStrB + (lr >> 2u);
    uint sb1 = lk * kLrgStrB + ((lr + 64u) >> 2u);
    uint sb2 = lk * kLrgStrB + ((lr + 128u) >> 2u);
    uint sb3 = lk * kLrgStrB + ((lr + 192u) >> 2u);

    uint num_kt = a.k >> 4u;
    float c0x[16], c0y[16], c0z[16], c0w[16], c1x[16], c1y[16], c1z[16], c1w[16];
    [ForceUnroll] for (uint i = 0u; i < 16u; ++i) {
        c0x[i] = 0.0f; c0y[i] = 0.0f; c0z[i] = 0.0f; c0w[i] = 0.0f;
        c1x[i] = 0.0f; c1y[i] = 0.0f; c1z[i] = 0.0f; c1w[i] = 0.0f;
    }

    if (num_kt > 0u) {
        uint64_t xs = uint64_t(a.x_stride), ws = uint64_t(a.w_stride);
        Ptr<float4, Access.Read> xp0 = Ptr<float4, Access.Read>(a.x + uint64_t(row0 + lr) * xs + uint64_t(lk));
        Ptr<float4, Access.Read> wp0 = Ptr<float4, Access.Read>(a.w + uint64_t(col0 + lr) * ws + uint64_t(lk));
        uint64_t x64 = (64ULL * xs) >> 2u;
        uint64_t w64 = (64ULL * ws) >> 2u;

        store_f32l_a(sa0, comp, load_a16(xp0));
        store_f32l_a(sa1, comp, load_a16(xp0 + x64));
        store_f32l_b(sb0, comp, load_a16(wp0));
        store_f32l_b(sb1, comp, load_a16(wp0 + w64));
        store_f32l_b(sb2, comp, load_a16(wp0 + 2u * w64));
        store_f32l_b(sb3, comp, load_a16(wp0 + 3u * w64));
        GroupMemoryBarrierWithGroupSync();

        for (uint kt = 0u; kt < num_kt; ++kt) {
            bool has_next = (kt + 1u < num_kt);
            uint k_u4 = (kt + 1u) << 2u;
            float4 pa0 = 0.0f, pa1 = 0.0f, pb0 = 0.0f, pb1 = 0.0f, pb2 = 0.0f, pb3 = 0.0f;
            float4 b0 = s_f32l_b[lane], b1 = s_f32l_b[lane + 32u];
            float4 a0 = s_f32l_a[a_base + 0u], a1 = s_f32l_a[a_base + 1u];
            float4 a2 = s_f32l_a[a_base + 2u], a3 = s_f32l_a[a_base + 3u];
            [ForceUnroll] for (uint kk = 0u; kk < 15u; ++kk) {
                if (has_next) {
                    if (kk == 0u) { pa0 = load_a16(xp0 + k_u4); pb0 = load_a16(wp0 + k_u4); }
                    if (kk == 2u) { pa1 = load_a16(xp0 + x64 + k_u4); pb1 = load_a16(wp0 + w64 + k_u4); }
                    if (kk == 4u) { pb2 = load_a16(wp0 + 2u * w64 + k_u4); pb3 = load_a16(wp0 + 3u * w64 + k_u4); }
                }
                uint ka = a_base + (kk + 1u) * kLrgStrA, kb = lane + (kk + 1u) * kLrgStrB;
                float4 nb0 = s_f32l_b[kb], nb1 = s_f32l_b[kb + 32u];
                float4 na0 = s_f32l_a[ka + 0u], na1 = s_f32l_a[ka + 1u];
                float4 na2 = s_f32l_a[ka + 2u], na3 = s_f32l_a[ka + 3u];
                fma_16x4_snake(c0x, c0y, c0z, c0w, a0, a1, a2, a3, b0);
                fma_16x4_snake(c1x, c1y, c1z, c1w, a0, a1, a2, a3, b1);
                b0 = nb0; b1 = nb1; a0 = na0; a1 = na1; a2 = na2; a3 = na3;
            }
            if (has_next) {
                GroupMemoryBarrierWithGroupSync();
                store_f32l_a(sa0, comp, pa0); store_f32l_a(sa1, comp, pa1);
                store_f32l_b(sb0, comp, pb0); store_f32l_b(sb1, comp, pb1);
                store_f32l_b(sb2, comp, pb2); store_f32l_b(sb3, comp, pb3);
            }
            fma_16x4_snake(c0x, c0y, c0z, c0w, a0, a1, a2, a3, b0);
            fma_16x4_snake(c1x, c1y, c1z, c1w, a0, a1, a2, a3, b1);
            if (has_next) GroupMemoryBarrierWithGroupSync();
        }
    }

    uint r_base = row0 + warp * 16u;
    uint c0 = col0 + lane * 4u;
    uint c1 = c0 + 128u;
    float4 bias0 = ((a.flags & kEpFlagBias) != 0u) ? load_f32x4_maybe_a16(a.bias + c0) : float4(0.0f);
    float4 bias1 = ((a.flags & kEpFlagBias) != 0u) ? load_f32x4_maybe_a16(a.bias + c1) : float4(0.0f);
    [ForceUnroll] for (uint i = 0u; i < 16u; ++i) {
        Ptr<float> yr = a.y + uint64_t(r_base + i) * uint64_t(a.y_stride);
        store_a16(Ptr<float4>(yr + c0), float4(c0x[i], c0y[i], c0z[i], c0w[i]) + bias0);
        store_a16(Ptr<float4>(yr + c1), float4(c1x[i], c1y[i], c1z[i], c1w[i]) + bias1);
    }
}

struct SplitKReduceArgs {
    Ptr<uint4, Access.Read> partials;
    Ptr<float, Access.Read> bias;
    Ptr<float, Access.Read> x_scale;
    Ptr<float, Access.Read> w_scale;
    Ptr<float> y;
    uint rows;
    uint m;
    uint part_stride_u4;
    uint y_stride;
    uint split_k;
    uint flags;
    uint grid_x;
    uint pad;
};

void splitk_reduce_impl<let IS_QUANT : int, Ep : IEpilogue>(
    SplitKReduceArgs a, uint3 gtid, uint3 gid)
{
    uint64_t slice_u4 = uint64_t(a.rows) * uint64_t(a.part_stride_u4);
    uint64_t stride = uint64_t(a.grid_x > 0u ? a.grid_x : 1u) * uint64_t(kRowWgSize);
    EpilogueParams ep = make_epilogue_params(a.bias, a.x_scale, a.w_scale, a.flags);
    bool y_vec = is_ptr_aligned16(a.y) && ((a.y_stride & 3u) == 0u);

    for (uint64_t idx = uint64_t(gid.x) * uint64_t(kRowWgSize) + uint64_t(gtid.x);
         idx < slice_u4; idx += stride) {
        uint gr = uint(idx / uint64_t(a.part_stride_u4));
        uint c_u4 = uint(idx - uint64_t(gr) * uint64_t(a.part_stride_u4));
        uint gc = c_u4 << 2u;

        float4 fv;
        if (IS_QUANT != 0) {
            int4 iv = int4(0);
            for (uint s = 0u; s < a.split_k; ++s) {
                iv += int4(load_a16(a.partials + uint64_t(s) * slice_u4 + idx));
            }
            fv = float4(iv);
        } else {
            fv = float4(0.0f);
            for (uint s = 0u; s < a.split_k; ++s) {
                fv += asfloat(load_a16(a.partials + uint64_t(s) * slice_u4 + idx));
            }
        }

        Ptr<float> yr = a.y + uint64_t(gr) * uint64_t(a.y_stride);
        store_epilogue_f32x4<Ep>(yr, gr, gc, a.m, y_vec, fv, ep);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_splitk_reduce(uniform SplitKReduceArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    splitk_reduce_impl<0, EpBias>(a, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_splitk_reduce_w8a8(uniform SplitKReduceArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    splitk_reduce_impl<1, EpQuantScale>(a, gtid, gid);
}
