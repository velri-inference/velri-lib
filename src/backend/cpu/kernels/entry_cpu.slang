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

// ---- Linear (GEMV + L1-Packed BLIS Outer-Product GEMM) ----

[DllExport] export __extern_cpp void VSYM(linear_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint ws,
    Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_slice_cpu<VELRI_MR, VELRI_NR_F32, ElemF32, ElemF32, ElemF32, EpBias>(
        x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags),
        scratch, (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

[DllExport] export __extern_cpp void VSYM(linear_f16_f32)(
    Ptr<ElemF16.Storage, Access.Read> x, uint xs, Ptr<ElemF16.Storage, Access.Read> w, uint ws,
    Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_slice_cpu<VELRI_MR, VELRI_NR_F32, ElemF16, ElemF16, ElemF32, EpBias>(
        x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags),
        scratch, (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

[DllExport] export __extern_cpp void VSYM(linear_bf16_f32)(
    Ptr<uint16_t, Access.Read> x, uint xs, Ptr<uint16_t, Access.Read> w, uint ws,
    Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_slice_cpu<VELRI_MR, VELRI_NR_F32, ElemBF16, ElemBF16, ElemF32, EpBias>(
        x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags),
        scratch, (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

[DllExport] export __extern_cpp void VSYM(linear_f32x_f16w)(
    Ptr<float, Access.Read> x, uint xs, Ptr<ElemF16.Storage, Access.Read> w, uint ws,
    Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_slice_cpu<VELRI_MR, VELRI_NR_F32, ElemF32, ElemF16, ElemF32, EpBias>(
        x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags),
        scratch, (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

[DllExport] export __extern_cpp void VSYM(linear_f32x_bf16w)(
    Ptr<float, Access.Read> x, uint xs, Ptr<uint16_t, Access.Read> w, uint ws,
    Ptr<float, Access.Read> bias, uint flags, Ptr<float> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_slice_cpu<VELRI_MR, VELRI_NR_F32, ElemF32, ElemBF16, ElemF32, EpBias>(
        x, xs, w, ws, y, ys, r0, r1, c0, c1, k, make_epilogue_params(bias, bias, bias, flags),
        scratch, (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

[DllExport] export __extern_cpp void VSYM(linear_f64)(
    Ptr<double, Access.Read> x, uint xs, Ptr<double, Access.Read> w, uint ws,
    Ptr<double, Access.Read> bias, uint flags, Ptr<double> y, uint ys,
    uint r0, uint r1, uint c0, uint c1, uint k, Ptr<uint8_t> scratch)
{
    linear_f64_slice_cpu<VELRI_MR, VELRI_NR_F64>(
        x, xs, w, ws, bias, flags, y, ys, r0, r1, c0, c1, k, scratch,
        (flags & kLinearFlagStreamWeights) != 0u, (flags & kLinearFlagAlignedWeights) != 0u);
}

// ---- Normalization ----

[DllExport] export __extern_cpp void VSYM(rmsnorm_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float> y, uint ys, uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rmsnorm_rows_cpu<ElemF32, ElemF32>(x, xs, w, has_w, y, ys, r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(rmsnorm_bf16)(
    Ptr<uint16_t, Access.Read> x, uint xs, Ptr<uint16_t, Access.Read> w, uint has_w,
    Ptr<uint16_t> y, uint ys, uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rmsnorm_rows_cpu<ElemBF16, ElemBF16>(x, xs, w, has_w, y, ys, r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(rmsnorm_f16)(
    Ptr<ElemF16.Storage, Access.Read> x, uint xs, Ptr<ElemF16.Storage, Access.Read> w, uint has_w,
    Ptr<ElemF16.Storage> y, uint ys, uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rmsnorm_rows_cpu<ElemF16, ElemF16>(x, xs, w, has_w, y, ys, r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(fused_add_rmsnorm_f32)(
    Ptr<float> res, uint rs, Ptr<float, Access.Read> x, uint xs,
    Ptr<float, Access.Read> w, uint has_w, Ptr<float> y, uint ys,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    fused_add_rmsnorm_rows_cpu(res, rs, x, xs, w, has_w, y, ys, r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(rms_quant_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float> y, uint ys, Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    rms_quant_rows_cpu(x, xs, w, has_w, y, ys, xi8, xi8s, scale_out, r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(add_rms_quant_f32)(
    Ptr<float> res, uint rs, Ptr<float, Access.Read> delta, uint ds,
    Ptr<float, Access.Read> w, uint has_w, Ptr<float> y, uint ys,
    Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps, uint unit_offset)
{
    add_rms_quant_rows_cpu(res, rs, delta, ds, w, has_w, y, ys, xi8, xi8s, scale_out,
                           r0, r1, dim, eps, unit_offset);
}

[DllExport] export __extern_cpp void VSYM(layernorm_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float, Access.Read> b, uint has_b, Ptr<float> y, uint ys,
    uint r0, uint r1, uint dim, float eps)
{
    layernorm_rows_cpu(x, xs, w, has_w, b, has_b, y, ys, r0, r1, dim, eps);
}

[DllExport] export __extern_cpp void VSYM(layernorm_quant_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float, Access.Read> w, uint has_w,
    Ptr<float, Access.Read> b, uint has_b, Ptr<float> y, uint ys,
    Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint dim, float eps)
{
    layernorm_quant_rows_cpu(x, xs, w, has_w, b, has_b, y, ys, xi8, xi8s, scale_out,
                             r0, r1, dim, eps);
}

// ---- RoPE ----

[DllExport] export __extern_cpp void VSYM(rope_f32)(
    Ptr<float, Access.Read> x, uint tsx, uint hsx,
    Ptr<float, Access.Read> cos_tbl, Ptr<float, Access.Read> sin_tbl,
    Ptr<float> y, uint tsy, uint hsy,
    uint t0, uint t1, uint n_heads, uint head_dim, uint rotary_dim,
    uint pos_offset, uint mode)
{
    rope_tokens_cpu<ElemF32>(x, tsx, hsx, cos_tbl, sin_tbl, y, tsy, hsy,
                             t0, t1, n_heads, head_dim, rotary_dim, pos_offset, mode);
}

[DllExport] export __extern_cpp void VSYM(rope_bf16)(
    Ptr<uint16_t, Access.Read> x, uint tsx, uint hsx,
    Ptr<float, Access.Read> cos_tbl, Ptr<float, Access.Read> sin_tbl,
    Ptr<uint16_t> y, uint tsy, uint hsy,
    uint t0, uint t1, uint n_heads, uint head_dim, uint rotary_dim,
    uint pos_offset, uint mode)
{
    rope_tokens_cpu<ElemBF16>(x, tsx, hsx, cos_tbl, sin_tbl, y, tsy, hsy,
                              t0, t1, n_heads, head_dim, rotary_dim, pos_offset, mode);
}

// ---- Activations, GatedMLP, Softmax, Vector Math, FWHT, Row Quantization ----

[DllExport] export __extern_cpp void VSYM(activation_silu_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActSiLU>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(activation_gelu_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActGeluTanh>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(activation_gelu_exact_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActGeluExact>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(activation_relu_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActReLU>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(activation_relu2_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActReLU2>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(activation_identity_f32)(
    Ptr<float, Access.Read> x, Ptr<float> y, uint i0, uint i1, float clamp_limit)
{
    activation_cpu<ActIdentity>(x, y, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(mask_scores_f32)(
    Ptr<float, Access.Read> x, uint tsx, uint hsx,
    Ptr<float> y, uint tsy, uint hsy,
    uint t0, uint t1, uint n_heads, uint kv_pos, uint kv_end, uint total_kv,
    uint sliding_window, uint causal)
{
    mask_scores_cpu(x, tsx, hsx, y, tsy, hsy, t0, t1, n_heads, kv_pos, kv_end, total_kv,
                    sliding_window, causal);
}

[DllExport] export __extern_cpp void VSYM(gated_silu_f32)(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,
    Ptr<float> up_out, uint i0, uint i1, float clamp_limit)
{
    gated_mlp_cpu<ActSiLU>(gate, up, y, up_out, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(gated_gelu_f32)(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,
    Ptr<float> up_out, uint i0, uint i1, float clamp_limit)
{
    gated_mlp_cpu<ActGeluTanh>(gate, up, y, up_out, i0, i1, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(softmax_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<float> y, uint ys,
    uint r0, uint r1, uint cols)
{
    softmax_rows_cpu(x, xs, y, ys, r0, r1, cols);
}

[DllExport] export __extern_cpp void VSYM(softmax_chunk_stats_f32)(
    Ptr<float, Access.Read> xr, uint c0, uint c1,
    Ptr<float> out_max, Ptr<float> out_sum)
{
    softmax_chunk_stats_cpu(xr, c0, c1, out_max, out_sum);
}

[DllExport] export __extern_cpp void VSYM(softmax_chunk_norm_f32)(
    Ptr<float, Access.Read> xr, Ptr<float> yr, uint c0, uint c1,
    float global_max, float inv_sum)
{
    softmax_chunk_norm_cpu(xr, yr, c0, c1, global_max, inv_sum);
}

[DllExport] export __extern_cpp void VSYM(vec_axpby_f32)(
    float alpha, Ptr<float, Access.Read> a, float beta, Ptr<float, Access.Read> b,
    Ptr<float> y, uint i0, uint i1)
{
    axpby_cpu(alpha, a, beta, b, y, i0, i1);
}

[DllExport] export __extern_cpp void VSYM(vec_mul_f32)(
    Ptr<float, Access.Read> a, Ptr<float, Access.Read> b, Ptr<float> y,
    uint i0, uint i1)
{
    mul_cpu(a, b, y, i0, i1);
}

[DllExport] export __extern_cpp void VSYM(fwht_f32)(
    Ptr<float, Access.Read> x, uint xs, Ptr<uint8_t, Access.Read> suh, uint suh_mode,
    Ptr<float> y, uint ys, uint r0, uint r1, uint cols, uint block_size)
{
    if (suh_mode == 1u) {
        fwht_rows_cpu<ElemF32, true>(x, xs, Ptr<float, Access.Read>(suh), y, ys, r0, r1, cols, block_size);
    } else if (suh_mode == 2u) {
        fwht_rows_cpu<ElemF16, true>(x, xs, Ptr<ElemF16.Storage, Access.Read>(suh), y, ys, r0, r1, cols, block_size);
    } else {
        fwht_rows_cpu<ElemF32, false>(x, xs, Ptr<float, Access.Read>(suh), y, ys, r0, r1, cols, block_size);
    }
}

[DllExport] export __extern_cpp void VSYM(quantize_row_f32_i8)(
    Ptr<float, Access.Read> x, uint xs, Ptr<int8_t> xi8, uint xi8s,
    Ptr<float> scale_out, uint r0, uint r1, uint cols)
{
    quantize_rows_f32_i8_cpu(x, xs, xi8, xi8s, scale_out, r0, r1, cols);
}

[DllExport] export __extern_cpp void VSYM(gated_silu_quant_f32)(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,
    Ptr<float> up_out, Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint cols, float clamp_limit)
{
    gated_act_quant_rows_cpu<ActSiLU>(gate, up, y, up_out, xi8, xi8s, scale_out,
                                      r0, r1, cols, clamp_limit);
}

[DllExport] export __extern_cpp void VSYM(gated_gelu_quant_f32)(
    Ptr<float, Access.Read> gate, Ptr<float, Access.Read> up, Ptr<float> y,
    Ptr<float> up_out, Ptr<int8_t> xi8, uint xi8s, Ptr<float> scale_out,
    uint r0, uint r1, uint cols, float clamp_limit)
{
    gated_act_quant_rows_cpu<ActGeluTanh>(gate, up, y, up_out, xi8, xi8s, scale_out,
                                          r0, r1, cols, clamp_limit);
}

// ---- Embedding, CopyLastRow, KV Append, Attention, and Batched Linear ----

[DllExport] export __extern_cpp void VSYM(embedding_f32)(
    Ptr<float, Access.Read> table, uint table_stride,
    Ptr<int32_t, Access.Read> ids, uint has_ids,
    uint vocab, uint pos_offset,
    Ptr<float> out, uint out_stride,
    uint r0, uint r1, uint dim)
{
    embedding_rows_cpu<ElemF32>(table, table_stride, ids, has_ids, vocab, pos_offset,
                                out, out_stride, r0, r1, dim);
}

[DllExport] export __extern_cpp void VSYM(embedding_f16_f32)(
    Ptr<ElemF16.Storage, Access.Read> table, uint table_stride,
    Ptr<int32_t, Access.Read> ids, uint has_ids,
    uint vocab, uint pos_offset,
    Ptr<float> out, uint out_stride,
    uint r0, uint r1, uint dim)
{
    embedding_rows_cpu<ElemF16>(table, table_stride, ids, has_ids, vocab, pos_offset,
                                out, out_stride, r0, r1, dim);
}

[DllExport] export __extern_cpp void VSYM(embedding_bf16_f32)(
    Ptr<uint16_t, Access.Read> table, uint table_stride,
    Ptr<int32_t, Access.Read> ids, uint has_ids,
    uint vocab, uint pos_offset,
    Ptr<float> out, uint out_stride,
    uint r0, uint r1, uint dim)
{
    embedding_rows_cpu<ElemBF16>(table, table_stride, ids, has_ids, vocab, pos_offset,
                                 out, out_stride, r0, r1, dim);
}

[DllExport] export __extern_cpp void VSYM(copy_last_row_f32)(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float> y, uint src_row, uint dim)
{
    copy_last_row_cpu(x, x_stride, y, src_row, dim);
}

[DllExport] export __extern_cpp void VSYM(kv_append_f32)(
    Ptr<float, Access.Read> k_in, uint k_stride,
    Ptr<float, Access.Read> v_in, uint v_stride,
    Ptr<float> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float> v_cache, uint v_head_stride, uint v_row_stride,
    uint same_kv_cache, uint kvh0, uint kvh1,
    uint active_t, uint kv_pos, uint d_k, uint d_v, uint ring_cap)
{
    kv_append_cpu<ElemF32>(k_in, k_stride, v_in, v_stride,
                           k_cache, k_head_stride, k_row_stride,
                           v_cache, v_head_stride, v_row_stride,
                           same_kv_cache, kvh0, kvh1, active_t, kv_pos, d_k, d_v, ring_cap);
}

[DllExport] export __extern_cpp void VSYM(kv_append_f16kv)(
    Ptr<float, Access.Read> k_in, uint k_stride,
    Ptr<float, Access.Read> v_in, uint v_stride,
    Ptr<ElemF16.Storage> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage> v_cache, uint v_head_stride, uint v_row_stride,
    uint same_kv_cache, uint kvh0, uint kvh1,
    uint active_t, uint kv_pos, uint d_k, uint d_v, uint ring_cap)
{
    kv_append_cpu<ElemF16>(k_in, k_stride, v_in, v_stride,
                           k_cache, k_head_stride, k_row_stride,
                           v_cache, v_head_stride, v_row_stride,
                           same_kv_cache, kvh0, kvh1, active_t, kv_pos, d_k, d_v, ring_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_small_f32)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    static const uint kAttnBK = (VELRI_NR_F32 >= 64) ? 64u : ((VELRI_NR_F32 >= 32) ? 32u : 16u);
    attention_rows_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF32, kAttnBK>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        out, o_stride, w0, w1, active_t, n_heads, n_kv_heads,
        d_k, d_v, kv_pos, scale, sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_small_f16kv)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    static const uint kAttnBK = (VELRI_NR_F32 >= 64) ? 64u : ((VELRI_NR_F32 >= 32) ? 32u : 16u);
    attention_rows_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF16, kAttnBK>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        out, o_stride, w0, w1, active_t, n_heads, n_kv_heads,
        d_k, d_v, kv_pos, scale, sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_wide_f32)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_rows_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF32>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        out, o_stride, w0, w1, active_t, n_heads, n_kv_heads,
        d_k, d_v, kv_pos, scale, sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_wide_f16kv)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_rows_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF16>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        out, o_stride, w0, w1, active_t, n_heads, n_kv_heads,
        d_k, d_v, kv_pos, scale, sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_splitkv_small_f32)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> partials, uint partial_stride,
    uint task0, uint task1, uint n_splits,
    uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_splitkv_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF32>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        partials, partial_stride, task0, task1, n_splits,
        active_t, n_heads, n_kv_heads, d_k, d_v, kv_pos, scale,
        sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_splitkv_small_f16kv)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> partials, uint partial_stride,
    uint task0, uint task1, uint n_splits,
    uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_splitkv_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF16>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        partials, partial_stride, task0, task1, n_splits,
        active_t, n_heads, n_kv_heads, d_k, d_v, kv_pos, scale,
        sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_splitkv_wide_f32)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> partials, uint partial_stride,
    uint task0, uint task1, uint n_splits,
    uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_splitkv_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF32>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        partials, partial_stride, task0, task1, n_splits,
        active_t, n_heads, n_kv_heads, d_k, d_v, kv_pos, scale,
        sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_splitkv_wide_f16kv)(
    Ptr<float, Access.Read> q, uint q_stride,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> partials, uint partial_stride,
    uint task0, uint task1, uint n_splits,
    uint active_t, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, uint kv_pos, float scale,
    uint sliding_window, uint causal, uint cache_cap)
{
    attention_splitkv_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF16>(
        q, q_stride, k_cache, k_head_stride, k_row_stride,
        v_cache, v_head_stride, v_row_stride,
        partials, partial_stride, task0, task1, n_splits,
        active_t, n_heads, n_kv_heads, d_k, d_v, kv_pos, scale,
        sliding_window, causal, cache_cap);
}

[DllExport] export __extern_cpp void VSYM(attention_splitkv_reduce_f32)(
    Ptr<float, Access.Read> partials, uint partial_stride,
    Ptr<float> out, uint o_stride,
    uint w0, uint w1, uint n_splits, uint active_t, uint d_v)
{
    attention_splitkv_reduce_cpu(partials, partial_stride, out, o_stride,
                                 w0, w1, n_splits, active_t, d_v);
}

[DllExport] export __extern_cpp void VSYM(attention_paged_small_f32)(
    Ptr<float, Access.Read> q_row,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out_row,
    Ptr<uint, Access.Read> block_table, uint bt_off,
    uint kv_len_before, uint local_t, uint seq_len,
    uint block_shift, uint block_mask,
    uint h0, uint h1, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, float scale, uint sliding_window, uint causal)
{
    attention_paged_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF32>(
        q_row, k_cache, k_head_stride, k_row_stride, v_cache, v_head_stride, v_row_stride,
        out_row, block_table, bt_off, kv_len_before, local_t, seq_len, block_shift, block_mask,
        h0, h1, n_heads, n_kv_heads, d_k, d_v, scale, sliding_window, causal);
}

[DllExport] export __extern_cpp void VSYM(attention_paged_small_f16kv)(
    Ptr<float, Access.Read> q_row,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out_row,
    Ptr<uint, Access.Read> block_table, uint bt_off,
    uint kv_len_before, uint local_t, uint seq_len,
    uint block_shift, uint block_mask,
    uint h0, uint h1, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, float scale, uint sliding_window, uint causal)
{
    attention_paged_cpu_impl<kAttnFastHeadDim, kAttnFastHeadDim, ElemF16>(
        q_row, k_cache, k_head_stride, k_row_stride, v_cache, v_head_stride, v_row_stride,
        out_row, block_table, bt_off, kv_len_before, local_t, seq_len, block_shift, block_mask,
        h0, h1, n_heads, n_kv_heads, d_k, d_v, scale, sliding_window, causal);
}

[DllExport] export __extern_cpp void VSYM(attention_paged_wide_f32)(
    Ptr<float, Access.Read> q_row,
    Ptr<float, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<float, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out_row,
    Ptr<uint, Access.Read> block_table, uint bt_off,
    uint kv_len_before, uint local_t, uint seq_len,
    uint block_shift, uint block_mask,
    uint h0, uint h1, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, float scale, uint sliding_window, uint causal)
{
    attention_paged_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF32>(
        q_row, k_cache, k_head_stride, k_row_stride, v_cache, v_head_stride, v_row_stride,
        out_row, block_table, bt_off, kv_len_before, local_t, seq_len, block_shift, block_mask,
        h0, h1, n_heads, n_kv_heads, d_k, d_v, scale, sliding_window, causal);
}

[DllExport] export __extern_cpp void VSYM(attention_paged_wide_f16kv)(
    Ptr<float, Access.Read> q_row,
    Ptr<ElemF16.Storage, Access.Read> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<ElemF16.Storage, Access.Read> v_cache, uint v_head_stride, uint v_row_stride,
    Ptr<float> out_row,
    Ptr<uint, Access.Read> block_table, uint bt_off,
    uint kv_len_before, uint local_t, uint seq_len,
    uint block_shift, uint block_mask,
    uint h0, uint h1, uint n_heads, uint n_kv_heads,
    uint d_k, uint d_v, float scale, uint sliding_window, uint causal)
{
    attention_paged_cpu_impl<kAttnMaxHeadDim, kAttnMaxHeadDim, ElemF16>(
        q_row, k_cache, k_head_stride, k_row_stride, v_cache, v_head_stride, v_row_stride,
        out_row, block_table, bt_off, kv_len_before, local_t, seq_len, block_shift, block_mask,
        h0, h1, n_heads, n_kv_heads, d_k, d_v, scale, sliding_window, causal);
}

[DllExport] export __extern_cpp void VSYM(batched_linear_f32)(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float, Access.Read> w, uint w_stride,
    Ptr<float, Access.Read> bias, uint has_bias,
    Ptr<float> y, uint y_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint in_dim, uint out_dim, uint weight_transposed, float scale)
{
    batched_linear_rows_cpu(x, x_stride, w, w_stride, bias, has_bias, y, y_stride,
                            w0, w1, n_heads, n_groups, in_dim, out_dim, weight_transposed, scale);
}

[DllExport] export __extern_cpp void VSYM(bmm_seq_nt_f32)(
    Ptr<float, Access.Read> a, uint a_stride,
    Ptr<float, Access.Read> b, uint b_head_stride, uint b_row_stride,
    Ptr<float> y, uint y_tok_stride, uint y_head_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint in_dim, uint active_cols, float scale)
{
    bmm_seq_nt_cpu<ElemF32>(a, a_stride, b, b_head_stride, b_row_stride, y, y_tok_stride,
                            y_head_stride, w0, w1, n_heads, n_groups, in_dim, active_cols, scale);
}

[DllExport] export __extern_cpp void VSYM(bmm_seq_nt_f16kv)(
    Ptr<float, Access.Read> a, uint a_stride,
    Ptr<ElemF16.Storage, Access.Read> b, uint b_head_stride, uint b_row_stride,
    Ptr<float> y, uint y_tok_stride, uint y_head_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint in_dim, uint active_cols, float scale)
{
    bmm_seq_nt_cpu<ElemF16>(a, a_stride, b, b_head_stride, b_row_stride, y, y_tok_stride,
                            y_head_stride, w0, w1, n_heads, n_groups, in_dim, active_cols, scale);
}

[DllExport] export __extern_cpp void VSYM(bmm_seq_nn_f32)(
    Ptr<float, Access.Read> a, uint a_tok_stride, uint a_head_stride,
    Ptr<float, Access.Read> b, uint b_head_stride, uint b_row_stride,
    Ptr<float> y, uint y_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint active_in, uint out_dim, float scale)
{
    bmm_seq_nn_cpu<ElemF32>(a, a_tok_stride, a_head_stride, b, b_head_stride, b_row_stride,
                            y, y_stride, w0, w1, n_heads, n_groups, active_in, out_dim, scale);
}

[DllExport] export __extern_cpp void VSYM(bmm_seq_nn_f16kv)(
    Ptr<float, Access.Read> a, uint a_tok_stride, uint a_head_stride,
    Ptr<ElemF16.Storage, Access.Read> b, uint b_head_stride, uint b_row_stride,
    Ptr<float> y, uint y_stride,
    uint w0, uint w1, uint n_heads, uint n_groups,
    uint active_in, uint out_dim, float scale)
{
    bmm_seq_nn_cpu<ElemF16>(a, a_tok_stride, a_head_stride, b, b_head_stride, b_row_stride,
                            y, y_stride, w0, w1, n_heads, n_groups, active_in, out_dim, scale);
}
