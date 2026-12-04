// Unified C-ABI CPU entrypoints for Velri-lib Slang kernels.
// Compiled ONCE per target ISA via -DVELRI_ISA=base|avx2|avx512 and -llvm-features
// with ZERO duplicated source code between ISA variants.
import numeric;
import activations;
import epilogue;
import cpu_flags;
import norm;
import rope;
import elementwise;
import linear;
import gather_copy;
import batched_linear;
import batch_fusion;
import flash_sdpa;

#define VELRI_CAT2(a, b) a##b
#define VELRI_CAT(a, b) VELRI_CAT2(a, b)
#ifndef VELRI_ISA
#define VELRI_ISA base
#endif
#ifndef VELRI_MR
#define VELRI_MR 4
#endif
#ifndef VELRI_NR_F32
#define VELRI_NR_F32 8
#endif
#ifndef VELRI_NR_F64
#define VELRI_NR_F64 4
#endif
#define VSYM(name) VELRI_CAT(VELRI_CAT(velri_slang_, VELRI_ISA), VELRI_CAT(_, name))
#define VELRI_EXPORT(name) [DllExport] export __extern_cpp void VSYM(name)

static const uint kAttnBKSmall = (VELRI_NR_F32 >= 64) ? 64u : ((VELRI_NR_F32 >= 32) ? 32u : 16u);

// Export compiled BLIS tile geometry so the C work partitioner derives alignment from this object.
VELRI_EXPORT(tile_geometry)(Ptr<uint> out_mr, Ptr<uint> out_nr_f32, Ptr<uint> out_nr_f64)
{
    out_mr[0] = VELRI_MR;
    out_nr_f32[0] = VELRI_NR_F32;
    out_nr_f64[0] = VELRI_NR_F64;
}

// ---- Linear (GEMV + L1-Packed BLIS Outer-Product GEMM) ----

#define EXPORT_LINEAR(NAME, TX, TW, EX, EW)                                                        \
    VELRI_EXPORT(NAME)(Ptr<TX, Access.Read> x, uint xs, Ptr<TW, Access.Read> w, uint ws,           \
                       Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,            \
                       uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch) {         \
        linear_slice_cpu<VELRI_MR, VELRI_NR_F32, EX, EW>(                                          \
            x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags), \
            scratch, (flags & kLinearFlagStreamWeights) != 0u,                                     \
            (flags & kLinearFlagAlignedWeights) != 0u);                                            \
    }

EXPORT_LINEAR(linear_f32, float, float, LinF32, LinF32)
EXPORT_LINEAR(linear_f16_f32, ElemF16.Storage, ElemF16.Storage, LinF16, LinF16)
EXPORT_LINEAR(linear_bf16_f32, uint16_t, uint16_t, LinBF16, LinBF16)
EXPORT_LINEAR(linear_f32x_f16w, float, ElemF16.Storage, LinF32, LinF16)
EXPORT_LINEAR(linear_f32x_bf16w, float, uint16_t, LinF32, LinBF16)

VELRI_EXPORT(linear_f64)(
    Ptr<double, Access.Read> x, uint xs, Ptr<double, Access.Read> w, uint ws,
    Ptr<double, Access.Read> bias, uint flags, Ptr<double> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_f64_slice_cpu<VELRI_MR, VELRI_NR_F64>(
        x, xs, w, ws, bias, flags, y, ys, r0, r1, c0, c1, k, scratch,
        (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

// ---- Normalization ----

#define EXPORT_RMSNORM(NAME, T, E)                                                                 \
    VELRI_EXPORT(NAME)(Ptr<T, Access.Read> x, uint xs, Ptr<T, Access.Read> w, uint has_w,          \
                       Ptr<T> y, uint ys, uint r0, uint r1, uint dim, float eps, uint uo) {        \
        rmsnorm_rows_cpu<E, E>(x, xs, w, has_w, y, ys, r0, r1, dim, eps, uo);                      \
    }

EXPORT_RMSNORM(rmsnorm_f32, float, ElemF32)
EXPORT_RMSNORM(rmsnorm_bf16, uint16_t, ElemBF16)
EXPORT_RMSNORM(rmsnorm_f16, ElemF16.Storage, ElemF16)

VELRI_EXPORT(fused_add_rmsnorm_f32)(
    Ptr<float> res, uint rs, Ptr<float, Access.Read> x, uint xs,
    Ptr<float, Access.Read> w, uint has_w, Ptr<float> y, uint ys,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    fused_add_rmsnorm_rows_cpu(res, rs, x, xs, w, has_w, y, ys, r0, r1, dim, eps, unit_offset);
}

VELRI_EXPORT(rms_quant_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float> y, uint ys, Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rms_quant_rows_cpu(x, xs, w, has_w, y, ys, xi8, xi8s, scale_out, r0, r1, dim, eps, unit_offset);
}

VELRI_EXPORT(add_rms_quant_f32)(
    Ptr<float> res, uint rs, Ptr<float, Access.Read> delta, uint ds,
    Ptr<float, Access.Read> w, uint has_w, Ptr<float> y, uint ys,
    Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    add_rms_quant_rows_cpu(res, rs, delta, ds, w, has_w, y, ys, xi8, xi8s, scale_out,
                           r0, r1, dim, eps, unit_offset);
}

VELRI_EXPORT(layernorm_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float, Access.Read> b, uint has_b, Ptr<float> y, uint ys,
    uint r0, uint r1, uint dim, float eps)
{
    layernorm_rows_cpu(x, xs, w, has_w, b, has_b, y, ys, r0, r1, dim, eps);
}

VELRI_EXPORT(layernorm_quant_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float, Access.Read> b, uint has_b, Ptr<float> y, uint ys,
    Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps)
{
    layernorm_quant_rows_cpu(x, xs, w, has_w, b, has_b, y, ys, xi8, xi8s, scale_out,
                             r0, r1, dim, eps);
}

// ---- RoPE ----

#define EXPORT_ROPE(NAME, T, E)                                                                    \
    VELRI_EXPORT(NAME)(Ptr<T, Access.Read> x, uint tsx, uint hsx, Ptr<float, Access.Read> ct,      \
                       Ptr<float, Access.Read> st, Ptr<T> y, uint tsy, uint hsy, uint t0, uint t1, \
                       uint nh, uint hd, uint rd, uint pos_offset, uint mode) {                    \
        rope_tokens_cpu<E>(x, tsx, hsx, ct, st, y, tsy, hsy, t0, t1, nh, hd, rd, pos_offset, mode);\
    }

EXPORT_ROPE(rope_f32, float, ElemF32)
EXPORT_ROPE(rope_bf16, uint16_t, ElemBF16)

// ---- Activations, GatedMLP, Softmax, Vector Math, FWHT, Row Quantization ----

#define EXPORT_ACT(NAME, ACT)                                                                      \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float lim) {     \
        activation_cpu<ACT>(x, y, i0, i1, lim);                                                    \
    }

EXPORT_ACT(activation_silu_f32, ActSiLU)
EXPORT_ACT(activation_gelu_f32, ActGeluTanh)
EXPORT_ACT(activation_gelu_exact_f32, ActGeluExact)
EXPORT_ACT(activation_relu_f32, ActReLU)
EXPORT_ACT(activation_relu2_f32, ActReLU2)
EXPORT_ACT(activation_identity_f32, ActIdentity)

VELRI_EXPORT(mask_scores_f32)(
    Ptr<float, Access.Read> x, uint tsx, uint hsx, Ptr<float> y, uint tsy, uint hsy,
    uint t0, uint t1, uint n_heads, uint kv_pos, uint kv_end, uint total_kv,
    uint sliding_window, uint causal)
{
    mask_scores_cpu(x, tsx, hsx, y, tsy, hsy, t0, t1, n_heads, kv_pos, kv_end, total_kv,
                    sliding_window, causal);
}

#define EXPORT_GATED(NAME, ACT)                                                                    \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,     \
                       uint i0, uint i1, float clamp_limit) {                                      \
        gated_mlp_cpu<ACT>(gate, up, y, i0, i1, clamp_limit);                                      \
    }
#define EXPORT_GATED_QUANT(NAME, ACT)                                                              \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,     \
                       Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,                           \
                       uint r0, uint r1, uint cols, float clamp_limit) {                           \
        gated_act_quant_rows_cpu<ACT>(gate, up, y, xi8, xi8s, scale_out,                           \
                                      r0, r1, cols, clamp_limit);                                  \
    }

EXPORT_GATED(gated_silu_f32, ActSiLU)
EXPORT_GATED(gated_gelu_f32, ActGeluTanh)
EXPORT_GATED_QUANT(gated_silu_quant_f32, ActSiLU)
EXPORT_GATED_QUANT(gated_gelu_quant_f32, ActGeluTanh)

VELRI_EXPORT(softmax_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float> y, uint ys, uint r0, uint r1, uint cols)
{
    softmax_rows_cpu(x, xs, y, ys, r0, r1, cols);
}

VELRI_EXPORT(softmax_chunk_stats_f32)(
    Ptr<float, Access.Read> xr, uint c0, uint c1, Ptr<float> out_max, Ptr<float> out_sum)
{
    softmax_chunk_stats_cpu(xr, c0, c1, out_max, out_sum);
}

VELRI_EXPORT(softmax_chunk_norm_f32)(
    Ptr<float, Access.Read> xr, Ptr<float> yr, uint c0, uint c1, float global_max, float inv_sum)
{
    softmax_chunk_norm_cpu(xr, yr, c0, c1, global_max, inv_sum);
}

VELRI_EXPORT(vec_axpby_f32)(
    float alpha, Ptr<float, Access.Read> a, float beta, Ptr<float, Access.Read> b,
    Ptr<float> y, uint i0, uint i1)
{
    axpby_cpu(alpha, a, beta, b, y, i0, i1);
}

VELRI_EXPORT(vec_mul_f32)(
    Ptr<float, Access.Read> a, Ptr<float, Access.Read> b, Ptr<float> y, uint i0, uint i1)
{
    mul_cpu(a, b, y, i0, i1);
}

VELRI_EXPORT(fwht_f32)(
    Ptr<float, Access.Read> x, uint xs, uint x_cols,
    Ptr<uint8_t, Access.Read> suh, uint suh_mode,
    Ptr<float> y, uint ys, uint y_cols,
    uint r0, uint r1, uint block_size, uint inverse, Ptr<float, Access.Read> dct_tbl)
{
    if (suh_mode == kFwhtSuhF32) {
        if (inverse != 0u) {
            fwht_rows_cpu<ElemF32, true, true>(
                x, xs, x_cols, Ptr<float, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        } else {
            fwht_rows_cpu<ElemF32, true, false>(
                x, xs, x_cols, Ptr<float, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        }
    } else if (suh_mode == kFwhtSuhF16) {
        if (inverse != 0u) {
            fwht_rows_cpu<ElemF16, true, true>(
                x, xs, x_cols, Ptr<ElemF16.Storage, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        } else {
            fwht_rows_cpu<ElemF16, true, false>(
                x, xs, x_cols, Ptr<ElemF16.Storage, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        }
    } else {
        if (inverse != 0u) {
            fwht_rows_cpu<ElemF32, false, true>(
                x, xs, x_cols, Ptr<float, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        } else {
            fwht_rows_cpu<ElemF32, false, false>(
                x, xs, x_cols, Ptr<float, Access.Read>(suh), y, ys, y_cols, r0, r1, block_size, dct_tbl);
        }
    }
}

VELRI_EXPORT(quantize_row_f32_i8)(
    Ptr<float, Access.Read> x, uint xs, Ptr<int8_t> xi8, uint xi8s,
    Ptr<float> scale_out, uint r0, uint r1, uint cols)
{
    quantize_rows_f32_i8_cpu(x, xs, xi8, xi8s, scale_out, r0, r1, cols);
}

// ---- Embedding, CopyLastRow, KV Append, Attention, and Batched Linear ----

#define EXPORT_EMBED(NAME, T, E)                                                                   \
    VELRI_EXPORT(NAME)(Ptr<T, Access.Read> table, uint ts, Ptr<int32_t, Access.Read> ids,          \
                       uint has_ids, uint vocab, uint pos_offset, Ptr<float> out, uint os,         \
                       uint r0, uint r1, uint dim) {                                               \
        embedding_rows_cpu<E>(table, ts, ids, has_ids, vocab, pos_offset, out, os, r0, r1, dim);   \
    }

EXPORT_EMBED(embedding_f32, float, ElemF32)
EXPORT_EMBED(embedding_f16_f32, ElemF16.Storage, ElemF16)
EXPORT_EMBED(embedding_bf16_f32, uint16_t, ElemBF16)

VELRI_EXPORT(copy_last_row_f32)(
    Ptr<float, Access.Read> x, uint x_stride, Ptr<float> y, uint src_row, uint dim)
{
    copy_last_row_cpu(x, x_stride, y, src_row, dim);
}

#define EXPORT_KV_APPEND(NAME, T, E)                                                               \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> k_in, uint ks, Ptr<float, Access.Read> v_in,        \
                       uint vs, Ptr<T> kc, uint khs, uint krs, Ptr<T> vc, uint vhs, uint vrs,      \
                       uint same_kv, uint kvh0, uint kvh1, uint active_t, uint kv_pos,             \
                       uint d_k, uint d_v, uint ring_cap) {                                        \
        kv_append_cpu<E>(k_in, ks, v_in, vs, kc, khs, krs, vc, vhs, vrs,                           \
                         same_kv, kvh0, kvh1, active_t, kv_pos, d_k, d_v, ring_cap);               \
    }

EXPORT_KV_APPEND(kv_append_f32, float, ElemF32)
EXPORT_KV_APPEND(kv_append_f16kv, ElemF16.Storage, ElemF16)

#define EXPORT_ATTN(NAME, T, E, MAXD, BK)                                                          \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> q, uint qs, Ptr<T, Access.Read> kc, uint khs,       \
                       uint krs, Ptr<T, Access.Read> vc, uint vhs, uint vrs, Ptr<float> out,       \
                       uint os, uint w0, uint w1, uint active_t, uint nh, uint nkvh, uint d_k,     \
                       uint d_v, uint kv_pos, float scale, uint sw, uint causal, uint cap) {       \
        attention_rows_cpu_impl<MAXD, MAXD, E, BK>(                                                \
            q, qs, kc, khs, krs, vc, vhs, vrs, out, os, w0, w1, active_t, nh, nkvh,                \
            d_k, d_v, kv_pos, scale, sw, causal, cap);                                             \
    }
#define EXPORT_ATTN_SPLITKV(NAME, T, E, MAXD)                                                      \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> q, uint qs, Ptr<T, Access.Read> kc, uint khs,       \
                       uint krs, Ptr<T, Access.Read> vc, uint vhs, uint vrs, Ptr<float> partials,  \
                       uint ps, uint task0, uint task1, uint n_splits, uint active_t, uint nh,     \
                       uint nkvh, uint d_k, uint d_v, uint kv_pos, float scale, uint sw,           \
                       uint causal, uint cap) {                                                    \
        attention_splitkv_cpu_impl<MAXD, MAXD, E>(                                                 \
            q, qs, kc, khs, krs, vc, vhs, vrs, partials, ps, task0, task1, n_splits,               \
            active_t, nh, nkvh, d_k, d_v, kv_pos, scale, sw, causal, cap);                         \
    }
#define EXPORT_ATTN_PAGED(NAME, T, E, MAXD)                                                        \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> qr, Ptr<T, Access.Read> kc, uint khs, uint krs,     \
                       Ptr<T, Access.Read> vc, uint vhs, uint vrs, Ptr<float> orow,                \
                       Ptr<uint, Access.Read> bt, uint bt_off, uint kv_len_before, uint local_t,   \
                       uint seq_len, uint bshift, uint bmask, uint h0, uint h1, uint nh,           \
                       uint nkvh, uint d_k, uint d_v, float scale, uint sw, uint causal) {         \
        attention_paged_cpu_impl<MAXD, MAXD, E>(                                                   \
            qr, kc, khs, krs, vc, vhs, vrs, orow, bt, bt_off, kv_len_before, local_t, seq_len,     \
            bshift, bmask, h0, h1, nh, nkvh, d_k, d_v, scale, sw, causal);                         \
    }

EXPORT_ATTN(attention_small_f32, float, LinF32, kAttnFastHeadDim, kAttnBKSmall)
EXPORT_ATTN(attention_small_f16kv, ElemF16.Storage, LinF16, kAttnFastHeadDim, kAttnBKSmall)
EXPORT_ATTN(attention_wide_f32, float, LinF32, kAttnMaxHeadDim, 32u)
EXPORT_ATTN(attention_wide_f16kv, ElemF16.Storage, LinF16, kAttnMaxHeadDim, 32u)
EXPORT_ATTN_SPLITKV(attention_splitkv_small_f32, float, LinF32, kAttnFastHeadDim)
EXPORT_ATTN_SPLITKV(attention_splitkv_small_f16kv, ElemF16.Storage, LinF16, kAttnFastHeadDim)
EXPORT_ATTN_SPLITKV(attention_splitkv_wide_f32, float, LinF32, kAttnMaxHeadDim)
EXPORT_ATTN_SPLITKV(attention_splitkv_wide_f16kv, ElemF16.Storage, LinF16, kAttnMaxHeadDim)

VELRI_EXPORT(attention_splitkv_reduce_f32)(
    Ptr<float, Access.Read> partials, uint partial_stride, Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint n_splits, uint active_t, uint d_v)
{
    attention_splitkv_reduce_cpu(partials, partial_stride, out, o_stride,
                                 w0, w1, n_splits, active_t, d_v);
}

EXPORT_ATTN_PAGED(attention_paged_small_f32, float, LinF32, kAttnFastHeadDim)
EXPORT_ATTN_PAGED(attention_paged_small_f16kv, ElemF16.Storage, LinF16, kAttnFastHeadDim)
EXPORT_ATTN_PAGED(attention_paged_wide_f32, float, LinF32, kAttnMaxHeadDim)
EXPORT_ATTN_PAGED(attention_paged_wide_f16kv, ElemF16.Storage, LinF16, kAttnMaxHeadDim)

VELRI_EXPORT(batched_linear_f32)(
    Ptr<float, Access.Read> x, uint x_stride, Ptr<float, Access.Read> w, uint w_stride,
    Ptr<float, Access.Read> bias, uint has_bias, Ptr<float> y, uint y_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint in_dim, uint out_dim, uint weight_transposed, float scale)
{
    batched_linear_rows_cpu(x, x_stride, w, w_stride, bias, has_bias, y, y_stride,
                            w0, w1, n_heads, n_groups, in_dim, out_dim, weight_transposed, scale);
}

#define EXPORT_BMM_NT(NAME, T, E)                                                                  \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> a, uint as, Ptr<T, Access.Read> b, uint bhs,        \
                       uint brs, Ptr<float> y, uint yts, uint yhs, uint w0, uint w1, uint nh,      \
                       uint ng, uint in_dim, uint active_cols, float scale) {                      \
        bmm_seq_nt_cpu<E>(a, as, b, bhs, brs, y, yts, yhs, w0, w1, nh, ng, in_dim, active_cols,    \
                          scale);                                                                  \
    }
#define EXPORT_BMM_NN(NAME, T, E)                                                                  \
    VELRI_EXPORT(NAME)(Ptr<float, Access.Read> a, uint ats, uint ahs, Ptr<T, Access.Read> b,       \
                       uint bhs, uint brs, Ptr<float> y, uint ys, uint w0, uint w1, uint nh,       \
                       uint ng, uint active_in, uint out_dim, float scale) {                       \
        bmm_seq_nn_cpu<E>(a, ats, ahs, b, bhs, brs, y, ys, w0, w1, nh, ng, active_in, out_dim,     \
                          scale);                                                                  \
    }

EXPORT_BMM_NT(bmm_seq_nt_f32, float, ElemF32)
EXPORT_BMM_NT(bmm_seq_nt_f16kv, ElemF16.Storage, ElemF16)
EXPORT_BMM_NN(bmm_seq_nn_f32, float, ElemF32)
EXPORT_BMM_NN(bmm_seq_nn_f16kv, ElemF16.Storage, ElemF16)
