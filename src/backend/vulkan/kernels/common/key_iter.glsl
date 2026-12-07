#ifndef VELRI_VK_KEY_ITER_GLSL
#define VELRI_VK_KEY_ITER_GLSL

/*
 * Shared attention key-index iterators (dense, ring-buffer sliding-window, and paged KV)
 * for Vulkan GLSL 460. Depends on `vk_common.glsl` (`PtrU32RO`).
 */

struct LogicalKeyRange {
    uint start;
    uint len;
};

struct DenseRangeIter {
    uint start;
    uint len;
    uint wrap_mod; /* 0 => contiguous [start, start + len); >0 => ring-buffer capacity */
};

uint dense_iter_key_index(DenseRangeIter it, uint i) {
    uint idx = it.start + i;
    return (it.wrap_mod != 0u && idx >= it.wrap_mod) ? (idx - it.wrap_mod) : idx;
}

DenseRangeIter dense_iter_sub_range(DenseRangeIter it, uint offset, uint sub_len) {
    DenseRangeIter s;
    uint ns = it.start + offset;
    s.start = (it.wrap_mod != 0u && ns >= it.wrap_mod) ? (ns - it.wrap_mod) : ns;
    s.len = sub_len;
    s.wrap_mod = it.wrap_mod;
    return s;
}

LogicalKeyRange make_logical_key_range(
    uint kv_pos, uint q_row, uint active_rows,
    uint cache_cap, uint sliding_window, uint causal_flags)
{
    uint causal = causal_flags & 1u;
    uint ring_kv = causal_flags & 2u;
    uint64_t kv_end64 = (causal != 0u)
                            ? (uint64_t(kv_pos) + uint64_t(q_row) + 1ul)
                            : (uint64_t(kv_pos) + uint64_t(active_rows));
    uint kv_end = (ring_kv != 0u) ? uint(kv_end64) : uint(min(kv_end64, uint64_t(cache_cap)));
    uint kv_start = (sliding_window > 0u && kv_end > sliding_window)
                        ? (kv_end - sliding_window)
                        : 0u;
    uint len = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    if (ring_kv != 0u && cache_cap > 0u && len > cache_cap) {
        len = cache_cap;
    }
    LogicalKeyRange r;
    r.start = kv_start;
    r.len = len;
    return r;
}

DenseRangeIter make_dense_range_iter(
    uint kv_pos, uint q_row, uint active_rows,
    uint cache_cap, uint sliding_window, uint causal_flags)
{
    uint ring_kv = causal_flags & 2u;
    LogicalKeyRange r = make_logical_key_range(
        kv_pos, q_row, active_rows, cache_cap, sliding_window, causal_flags);
    DenseRangeIter it;
    if (ring_kv != 0u && cache_cap > 0u) {
        it.start = r.start % cache_cap;
        it.len = r.len;
        it.wrap_mod = (it.start + r.len > cache_cap) ? cache_cap : 0u;
    } else {
        it.start = r.start;
        it.len = r.len;
        it.wrap_mod = 0u;
    }
    return it;
}

struct PagedKeyIter {
    uint64_t block_table;
    uint start;
    uint len;
    uint block_shift;
    uint block_mask;
};

uint paged_iter_key_index(PagedKeyIter it, uint i) {
    uint pos = it.start + i;
    uint blk = PtrU32RO(it.block_table).v[pos >> it.block_shift];
    return (blk << it.block_shift) | (pos & it.block_mask);
}

PagedKeyIter paged_iter_sub_range(PagedKeyIter it, uint offset, uint sub_len) {
    PagedKeyIter s;
    s.block_table = it.block_table;
    s.start = it.start + offset;
    s.len = sub_len;
    s.block_shift = it.block_shift;
    s.block_mask = it.block_mask;
    return s;
}

PagedKeyIter make_paged_key_iter(
    uint64_t block_table, uint kv_len_before, uint local_t, uint seq_len,
    uint sliding_window, uint causal, uint block_shift, uint block_mask)
{
    uint kv_end = (causal != 0u) ? (kv_len_before + local_t + 1u) : (kv_len_before + seq_len);
    uint kv_start = (sliding_window > 0u && kv_end > sliding_window) ? (kv_end - sliding_window) : 0u;
    PagedKeyIter it;
    it.block_table = block_table;
    it.start = kv_start;
    it.len = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    it.block_shift = block_shift;
    it.block_mask = block_mask;
    return it;
}

#endif /* VELRI_VK_KEY_ITER_GLSL */
