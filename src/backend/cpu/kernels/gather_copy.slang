// Pure MatOp CPU kernels for Gather (Embedding), SliceRead (CopyLastRow), and SliceWrite (KV Append).
module gather_copy;

import numeric;

public void embedding_rows_cpu<T : IElement>(
    Ptr<T.Storage, Access.Read> table, uint table_stride,
    Ptr<int32_t, Access.Read> ids, uint has_ids,
    uint vocab, uint pos_offset,
    Ptr<float> out, uint out_stride,
    uint r0, uint r1, uint dim)
{
    uint64_t ts64 = uint64_t(table_stride);
    uint64_t os64 = uint64_t(out_stride);
    uint64_t vocab64 = uint64_t(vocab);

    if (has_ids != 0u) {
        for (uint r = r0; r < r1; ++r) {
            Ptr<float> dst = out + uint64_t(r) * os64;
            int32_t raw_id = ids[r];
            if (raw_id >= 0 && uint64_t(uint(raw_id)) < vocab64) {
                Ptr<T.Storage, Access.Read> src = table + uint64_t(uint(raw_id)) * ts64;
                for (uint c = 0u; c < dim; ++c) {
                    dst[c] = T::toF32(src[c]);
                }
            } else {
                for (uint c = 0u; c < dim; ++c) {
                    dst[c] = 0.0f;
                }
            }
        }
    } else {
        for (uint r = r0; r < r1; ++r) {
            Ptr<float> dst = out + uint64_t(r) * os64;
            uint64_t idx64 = uint64_t(pos_offset) + uint64_t(r);
            if (idx64 < vocab64) {
                Ptr<T.Storage, Access.Read> src = table + idx64 * ts64;
                for (uint c = 0u; c < dim; ++c) {
                    dst[c] = T::toF32(src[c]);
                }
            } else {
                for (uint c = 0u; c < dim; ++c) {
                    dst[c] = 0.0f;
                }
            }
        }
    }
}

public void copy_last_row_cpu(
    Ptr<float, Access.Read> x, uint x_stride,
    Ptr<float> y, uint src_row, uint dim)
{
    Ptr<float, Access.Read> src = x + uint64_t(src_row) * uint64_t(x_stride);
    for (uint c = 0u; c < dim; ++c) {
        y[c] = src[c];
    }
}

public void kv_append_cpu<TKV : IElement>(
    Ptr<float, Access.Read> k_in, uint k_stride,
    Ptr<float, Access.Read> v_in, uint v_stride,
    Ptr<TKV.Storage> k_cache, uint k_head_stride, uint k_row_stride,
    Ptr<TKV.Storage> v_cache, uint v_head_stride, uint v_row_stride,
    uint same_kv_cache, uint kvh0, uint kvh1,
    uint active_t, uint kv_pos, uint d_k, uint d_v, uint ring_cap)
{
    uint64_t ks64 = uint64_t(k_stride);
    uint64_t vs64 = uint64_t(v_stride);
    uint64_t khs64 = uint64_t(k_head_stride);
    uint64_t krs64 = uint64_t(k_row_stride);
    uint64_t vhs64 = uint64_t(v_head_stride);
    uint64_t vrs64 = uint64_t(v_row_stride);
    uint64_t dk64 = uint64_t(d_k);
    uint64_t dv64 = uint64_t(d_v);
    uint64_t kvp64 = uint64_t(kv_pos);
    uint64_t cap64 = uint64_t(ring_cap);

    for (uint kvh = kvh0; kvh < kvh1; ++kvh) {
        uint64_t k_head_base = uint64_t(kvh) * khs64;
        uint64_t k_in_head = uint64_t(kvh) * dk64;
        for (uint t = 0u; t < active_t; ++t) {
            uint64_t pos64 = kvp64 + uint64_t(t);
            uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
            Ptr<float, Access.Read> k_src = k_in + uint64_t(t) * ks64 + k_in_head;
            Ptr<TKV.Storage> k_dst = k_cache + k_head_base + slot64 * krs64;
            for (uint d = 0u; d < d_k; ++d) {
                k_dst[d] = TKV::fromF32(k_src[d]);
            }
        }
        if (same_kv_cache == 0u) {
            uint64_t v_head_base = uint64_t(kvh) * vhs64;
            uint64_t v_in_head = uint64_t(kvh) * dv64;
            for (uint t = 0u; t < active_t; ++t) {
                uint64_t pos64 = kvp64 + uint64_t(t);
                uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
                Ptr<float, Access.Read> v_src = v_in + uint64_t(t) * vs64 + v_in_head;
                Ptr<TKV.Storage> v_dst = v_cache + v_head_base + slot64 * vrs64;
                for (uint d = 0u; d < d_v; ++d) {
                    v_dst[d] = TKV::fromF32(v_src[d]);
                }
            }
        }
    }
}
