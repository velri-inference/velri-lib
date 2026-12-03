// Shared attention key-index iterators for CPU and Vulkan Slang kernels.
// Compile-time IKeyIter enables zero-overhead dense, ring-buffered sliding-window,
// and future paged / block-sparse KV traversal via one shared attention core.
module key_iter;

public interface IKeyIter {
    uint count();
    uint key_index(uint i);
}

public struct DenseRangeIter : IKeyIter {
    public uint start;
    public uint len;
    // 0 => contiguous [start, start + len); >0 => ring-buffer capacity (start < wrap_mod, len <= wrap_mod).
    // Zero inner-loop `%`: single branchless subtract handles wrap seamlessly.
    public uint wrap_mod;

    public uint count() { return len; }
    public uint key_index(uint i) {
        uint idx = start + i;
        return (wrap_mod != 0u && idx >= wrap_mod) ? (idx - wrap_mod) : idx;
    }

    public DenseRangeIter sub_range(uint offset, uint sub_len) {
        DenseRangeIter s;
        uint ns = start + offset;
        s.start = (wrap_mod != 0u && ns >= wrap_mod) ? (ns - wrap_mod) : ns;
        s.len = sub_len;
        s.wrap_mod = wrap_mod;
        return s;
    }
}

// Logical visible key range [start, start + len) before ring-buffer modulo mapping.
public struct LogicalKeyRange {
    public uint start;
    public uint len;
}

// `causal_flags`: bit 0 = causal masking, bit 1 = ring-buffered KV cache indexed mod `cache_cap`.
public LogicalKeyRange make_logical_key_range(
    uint kv_pos, uint q_row, uint active_rows,
    uint cache_cap, uint sliding_window, uint causal_flags)
{
    uint causal = causal_flags & 1u;
    uint ring_kv = causal_flags & 2u;
    uint64_t kv_end64 = (causal != 0u)
                            ? (uint64_t(kv_pos) + uint64_t(q_row) + 1ull)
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

// `causal_flags`: bit 0 = causal masking, bit 1 = ring-buffered KV cache indexed mod `cache_cap`.
public DenseRangeIter make_dense_range_iter(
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

// Block-paged KV iterator over a flat `block_table` (physical block indices).
// `block_size` must be a power of two (`block_mask = (1u << block_shift) - 1u`).
public struct PagedKeyIter : IKeyIter {
    public Ptr<uint, Access.Read> block_table;
    public uint start;
    public uint len;
    public uint block_shift;
    public uint block_mask;

    public uint count() { return len; }
    public uint key_index(uint i) {
        uint pos = start + i;
        uint blk = block_table[pos >> block_shift];
        return (blk << block_shift) | (pos & block_mask);
    }

    public PagedKeyIter sub_range(uint offset, uint sub_len) {
        PagedKeyIter s;
        s.block_table = block_table;
        s.start = start + offset;
        s.len = sub_len;
        s.block_shift = block_shift;
        s.block_mask = block_mask;
        return s;
    }
}

public PagedKeyIter make_paged_key_iter(
    Ptr<uint, Access.Read> block_table, uint kv_len_before, uint local_t, uint seq_len,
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
