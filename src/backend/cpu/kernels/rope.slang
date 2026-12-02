// Shared Rotary Position Embedding (RoPE) kernel math for CPU.
// Supports HALF (NeoX/Llama/Qwen) and INTERLEAVED (GPT-J) modes and partial rotary_dim.
module rope;

import numeric;

void rope_rotate_head_impl<T : IElement, let HALF_MODE : bool, let INPLACE : bool>(
    Ptr<T.Storage, Access.Read> xh, Ptr<T.Storage> yh,
    Ptr<float, Access.Read> cos_row, Ptr<float, Access.Read> sin_row, uint half_rot)
{
    for (uint i = 0u; i < half_rot; ++i) {
        uint i0 = HALF_MODE ? i : (i << 1u);
        uint i1 = HALF_MODE ? (i + half_rot) : (i0 + 1u);
        float y0, y1;
        rope_rotate_pair(T::toF32(INPLACE ? yh[i0] : xh[i0]),
                         T::toF32(INPLACE ? yh[i1] : xh[i1]),
                         cos_row[i], sin_row[i], y0, y1);
        yh[i0] = T::fromF32(y0);
        yh[i1] = T::fromF32(y1);
    }
}

public void rope_apply_head<T : IElement>(
    Ptr<T.Storage, Access.Read> xh,
    Ptr<T.Storage> yh,
    Ptr<float, Access.Read> cos_row,
    Ptr<float, Access.Read> sin_row,
    uint head_dim,
    uint rotary_dim,
    uint mode)
{
    uint half_rot = rotary_dim >> 1u;
    bool inplace = (Ptr<T.Storage, Access.Read>(yh) == xh);
    if (mode == 0u) {
        if (inplace) rope_rotate_head_impl<T, true, true>(xh, yh, cos_row, sin_row, half_rot);
        else         rope_rotate_head_impl<T, true, false>(xh, yh, cos_row, sin_row, half_rot);
    } else {
        if (inplace) rope_rotate_head_impl<T, false, true>(xh, yh, cos_row, sin_row, half_rot);
        else         rope_rotate_head_impl<T, false, false>(xh, yh, cos_row, sin_row, half_rot);
    }
    if (!inplace) {
        for (uint i = rotary_dim; i < head_dim; ++i) yh[i] = xh[i];
    }
}

public void rope_tokens_cpu<T : IElement>(
    Ptr<T.Storage, Access.Read> x, uint tok_sx, uint head_sx,
    Ptr<float, Access.Read> cos_tbl, Ptr<float, Access.Read> sin_tbl,
    Ptr<T.Storage> y, uint tok_sy, uint head_sy,
    uint t0, uint t1, uint n_heads, uint head_dim, uint rotary_dim,
    uint pos_offset, uint mode)
{
    uint64_t half_rot = uint64_t(rotary_dim >> 1u);
    for (uint t = t0; t < t1; ++t) {
        uint64_t cs_off = (uint64_t(pos_offset) + uint64_t(t)) * half_rot;
        Ptr<float, Access.Read> cr = cos_tbl + cs_off;
        Ptr<float, Access.Read> sr = sin_tbl + cs_off;
        uint64_t x_tok = uint64_t(t) * uint64_t(tok_sx);
        uint64_t y_tok = uint64_t(t) * uint64_t(tok_sy);
        for (uint h = 0u; h < n_heads; ++h) {
            rope_apply_head<T>(
                x + x_tok + uint64_t(h) * uint64_t(head_sx),
                y + y_tok + uint64_t(h) * uint64_t(head_sy),
                cr, sr, head_dim, rotary_dim, mode);
        }
    }
}
