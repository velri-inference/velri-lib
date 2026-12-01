// Pure MatOp Vulkan kernels for Gather (Embedding), SliceRead (CopyLastRow), and SliceWrite (KV Append).
import numeric;
import vk_common;

// ============================================================================
// 1. Embedding Lookup (Token ID table lookup or positional offset lookup)
// ============================================================================
struct EmbeddingArgs<TStorage> {
    Ptr<TStorage, Access.Read> table;
    Ptr<int32_t, Access.Read> ids;
    Ptr<float> y;
    Ptr<uint, Access.Read> step_params; // optional [seq_len, pos_offset, kv_pos] for captured graphs
    uint rows;
    uint dim;
    uint vocab;
    uint table_stride;
    uint out_stride;
    uint pos_offset;
    uint has_ids;
    uint grid_x;
};

void embedding_gpu_impl<T : IElement>(uniform EmbeddingArgs<T.Storage> a, uint3 gtid, uint3 gid) {
    uint row = gid.y;
    if (row >= a.rows) return;

    bool valid = false;
    uint idx = 0u;
    if (a.has_ids == 1u) {
        int32_t raw_id = a.ids[row];
        valid = (raw_id >= 0) && (uint(raw_id) < a.vocab);
        idx = uint(raw_id);
    } else if (a.has_ids == 2u) {
        uint p_id = a.step_params[row];
        valid = p_id < a.vocab;
        idx = p_id;
    } else {
        uint eff_pos = T.kIsNativeF32
            ? step_word_or(a.step_params, 1u, a.pos_offset, Ptr<float, Access.Read>(a.table))
            : step_word_or_u16(a.step_params, 1u, a.pos_offset, Ptr<uint16_t, Access.Read>(a.table));
        uint64_t pos64 = uint64_t(eff_pos) + uint64_t(row);
        valid = pos64 < uint64_t(a.vocab);
        idx = uint(pos64);
    }

    Ptr<float> dst = a.y + uint64_t(row) * uint64_t(a.out_stride);
    uint n4 = (a.dim + 3u) >> 2u;
    uint stride = (a.grid_x > 0u ? a.grid_x : 1u) * kRowWgSize;
    if (!valid) {
        for (uint t = gid.x * kRowWgSize + gtid.x; t < n4; t += stride) {
            zero_f32_chunk4(dst, t, a.dim);
        }
        return;
    }

    Ptr<T.Storage, Access.Read> src = a.table + uint64_t(idx) * uint64_t(a.table_stride);
    for (uint t = gid.x * kRowWgSize + gtid.x; t < n4; t += stride) {
        if (T.kIsNativeF32) {
            copy_f32_chunk4(Ptr<float, Access.Read>(src), dst, t, a.dim);
        } else {
            uint base = t << 2u;
            if (base + 4u <= a.dim) {
                Ptr<T.Storage, Access.Read> s4 = src + uint64_t(base);
                float4 v = is_ptr_aligned8(s4) ? T::load4F32Aligned(s4) : T::load4F32(s4);
                store_f32x4_maybe_a16(dst + uint64_t(base), v);
            } else {
                uint end = min(base + 4u, a.dim);
                for (uint c = base; c < end; ++c) {
                    dst[c] = T::toF32(src[c]);
                }
            }
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_embedding_f32(uniform EmbeddingArgs<float> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    embedding_gpu_impl<ElemF32>(a, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_embedding_f16_f32(uniform EmbeddingArgs<ElemF16.Storage> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    embedding_gpu_impl<ElemF16>(a, gtid, gid);
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_embedding_bf16_f32(uniform EmbeddingArgs<ElemBF16.Storage> a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    embedding_gpu_impl<ElemBF16>(a, gtid, gid);
}

// ============================================================================
// 2. Copy Last Active Row ([rows, dim] -> [1, dim])
// ============================================================================
struct CopyLastRowArgs {
    Ptr<float, Access.Read> x;
    Ptr<float> y;
    uint src_row;
    uint dim;
    uint x_stride;
    uint grid_x;
};

[shader("compute")] [numthreads(256, 1, 1)]
void vk_copy_last_row_f32(uniform CopyLastRowArgs a, uint3 tid : SV_DispatchThreadID) {
    uint n4 = (a.dim + 3u) >> 2u;
    uint stride = (a.grid_x > 0u ? a.grid_x : 1u) * kRowWgSize;
    Ptr<float, Access.Read> src = a.x + uint64_t(a.src_row) * uint64_t(a.x_stride);
    for (uint t = tid.x; t < n4; t += stride) {
        copy_f32_chunk4(src, a.y, t, a.dim);
    }
}

// ============================================================================
// 3. KV Cache SliceWrite / Append (supports d_k != d_v, strided caches, shared K==V)
// ============================================================================
struct KvAppendArgs {
    Ptr<float, Access.Read> k_in;
    Ptr<float, Access.Read> v_in;
    Ptr<CacheScalar> k_cache;
    Ptr<CacheScalar> v_cache;
    Ptr<uint, Access.Read> step_params; // optional [seq_len, pos_offset, kv_pos] for captured graphs
    uint rows;
    uint n_kv_heads;
    uint d_k;
    uint d_v;
    uint max_ctx;
    uint kv_pos;
    uint k_stride;
    uint v_stride;
    uint k_head_stride;
    uint k_row_stride;
    uint v_head_stride;
    uint v_row_stride;
    uint same_kv_cache;
    uint grid_x;
};

void kv_append_plane(Ptr<float, Access.Read> src, Ptr<CacheScalar> dst,
                     uint n_kv_heads, uint head_dim, uint in_stride,
                     uint head_stride, uint row_stride, uint t, uint64_t pos64, uint idx) {
    uint total_dim = n_kv_heads * head_dim;
    if ((head_dim & 3u) == 0u && ((in_stride | head_stride | row_stride) & 3u) == 0u &&
        is_ptr_aligned16(src) &&
#ifdef VELRI_F16_KV
        is_ptr_aligned8(dst)
#else
        is_ptr_aligned4(dst)
#endif
    ) {
        uint total_dim4 = total_dim >> 2u;
        if (idx < total_dim4) {
            uint d4_cnt = head_dim >> 2u;
            uint kvh = idx / d4_cnt;
            uint d4 = idx - kvh * d4_cnt;
            Ptr<float4, Access.Read> src4 = Ptr<float4, Access.Read>(src + uint64_t(t) * uint64_t(in_stride));
            float4 val = load_a16(src4 + idx);
            uint64_t dst_off = uint64_t(kvh) * uint64_t(head_stride) +
                               pos64 * uint64_t(row_stride) + uint64_t(d4 << 2u);
#ifdef VELRI_F16_KV
            uint lo = f32tof16(val.x) | (f32tof16(val.y) << 16u);
            uint hi = f32tof16(val.z) | (f32tof16(val.w) << 16u);
            Ptr<uint2>(dst + dst_off)[0] = uint2(lo, hi);
#else
            store_f32x4_maybe_a16(dst + dst_off, val);
#endif
        }
    } else if (idx < total_dim) {
        uint kvh = idx / head_dim;
        uint d = idx - kvh * head_dim;
        uint64_t dst_off = uint64_t(kvh) * uint64_t(head_stride) +
                           pos64 * uint64_t(row_stride) + uint64_t(d);
        dst[dst_off] = CacheScalar(src[uint64_t(t) * uint64_t(in_stride) + uint64_t(idx)]);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void vk_kv_append_f32(uniform KvAppendArgs a, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint t = gid.y;
    if (t >= a.rows) return;

    uint64_t pos64 = 0ull;
    if ((a.same_kv_cache & 4u) != 0u) {
        pos64 = uint64_t(a.step_params[t]);
        if (pos64 >= uint64_t(a.max_ctx)) {
            return;
        }
    } else {
        uint eff_kv_pos = step_word_or(a.step_params, 2u, a.kv_pos, a.k_in);
        pos64 = uint64_t(eff_kv_pos) + uint64_t(t);
        if ((a.same_kv_cache & 2u) != 0u) {
            if (a.max_ctx == 0u) return;
            pos64 = pos64 % uint64_t(a.max_ctx);
        } else if (pos64 >= uint64_t(a.max_ctx)) {
            return;
        }
    }

    uint max_cols = max(a.n_kv_heads * a.d_k, ((a.same_kv_cache & 1u) == 0u) ? (a.n_kv_heads * a.d_v) : 0u);
    uint stride = (a.grid_x > 0u ? a.grid_x : 1u) * kRowWgSize;
    for (uint idx = gid.x * kRowWgSize + gtid.x; idx < max_cols; idx += stride) {
        kv_append_plane(a.k_in, a.k_cache, a.n_kv_heads, a.d_k, a.k_stride,
                        a.k_head_stride, a.k_row_stride, t, pos64, idx);
        if ((a.same_kv_cache & 1u) == 0u) {
            kv_append_plane(a.v_in, a.v_cache, a.n_kv_heads, a.d_v, a.v_stride,
                            a.v_head_stride, a.v_row_stride, t, pos64, idx);
        }
    }
}
