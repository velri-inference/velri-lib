#include "builder_internal.h"

#include <stdlib.h>

/* ---- Shared Builder Helpers ---- */

static velri_tensor_view view_from_tensor(const velri_tensor *t) {
    velri_tensor_view v;
    memset(&v, 0, sizeof(v));
    v.storage_id = t->storage_id;
    v.dtype = t->dtype;
    v.rank = t->rank;
    for (uint32_t d = 0U; d < t->rank; ++d) {
        v.dims[d] = t->dims[d];
        v.strides[d] = t->strides[d];
    }
    v.byte_offset = t->byte_offset;
    return v;
}

static velri_tensor tensor_from_view(const velri_tensor_view *v, velri_view_id vid,
                                     velri_device_id device_id, bool is_seq_dynamic) {
    velri_tensor t = VELRI_TENSOR_NONE;
    t.storage_id = v->storage_id;
    t.view_id = vid;
    t.dtype = v->dtype;
    t.rank = v->rank;
    for (uint32_t d = 0U; d < v->rank; ++d) {
        t.dims[d] = v->dims[d];
        t.strides[d] = v->strides[d];
    }
    t.byte_offset = v->byte_offset;
    t.device_id = device_id;
    t.is_seq_dynamic = is_seq_dynamic;
    t.valid = true;
    return t;
}

static velri_tensor alloc_tensor_ex(velri_builder *b, velri_storage_kind kind,
                                    velri_device_id device_id, velri_dtype dtype, uint32_t rank,
                                    const size_t *dims, uint32_t flags, uint64_t logical_id) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    size_t byte_size = 0U;
    velri_status st = velri_shape_byte_size(dtype, rank, dims, &byte_size);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    velri_storage_desc sdesc = {
        .kind = kind,
        .dtype = dtype,
        .byte_size = byte_size,
        .align = 64U,
        .device_id = device_id,
        .flags = flags,
        .logical_id = logical_id,
    };
    velri_storage_id sid = VELRI_INVALID_ID;
    st = velri_graph_add_storage(b->graph, &sdesc, &sid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    velri_tensor_view tv;
    st = velri_tensor_view_contiguous(sid, dtype, rank, dims, 0U, &tv);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    velri_view_id vid = VELRI_INVALID_ID;
    st = velri_graph_add_view(b->graph, &tv, &vid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    return tensor_from_view(&tv, vid, device_id, false);
}

velri_tensor velri_b_int_alloc_tensor(velri_builder *b, velri_storage_kind kind,
                                       velri_device_id device_id, velri_dtype dtype, uint32_t rank,
                                       const size_t *dims) {
    return alloc_tensor_ex(b, kind, device_id, dtype, rank, dims, 0U, 0ULL);
}

/* Central activation/output dtype promotion contract for Linear projections. */
static velri_dtype linear_out_dtype(velri_dtype x_dtype, velri_dtype w_dtype) {
    return (x_dtype == VELRI_DTYPE_F64 && w_dtype == VELRI_DTYPE_F64) ? VELRI_DTYPE_F64
                                                                      : VELRI_DTYPE_F32;
}

static velri_tensor alloc_compute_tensor(velri_builder *b, velri_storage_kind kind,
                                         velri_dtype dtype, uint32_t rank, const size_t *dims) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return velri_b_int_alloc_tensor(b, kind, b->compute_dev, dtype, rank, dims);
}

static velri_tensor make_subview(velri_builder *b, velri_tensor base, uint32_t rank,
                                 const size_t *sub_dims, const size_t *sub_strides,
                                 size_t elem_offset, bool is_seq_dynamic) {
    size_t elem_bytes = velri_dtype_bytes(base.dtype);
    if (elem_bytes == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t extra_byte_offset = 0U;
    if (velri_mul_overflow_size(elem_offset, elem_bytes, &extra_byte_offset)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    velri_tensor_view base_view = view_from_tensor(&base);
    velri_tensor_view sub_view;
    velri_status st = velri_tensor_view_subview(&base_view, rank, sub_dims, sub_strides,
                                                extra_byte_offset, &sub_view);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    velri_view_id vid = VELRI_INVALID_ID;
    st = velri_graph_add_view(b->graph, &sub_view, &vid);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return VELRI_TENSOR_NONE;
    }

    return tensor_from_view(&sub_view, vid, base.device_id, is_seq_dynamic);
}

bool velri_b_int_emit_op_on(velri_builder *b, const velri_op_desc *op, velri_device_id dev) {
    velri_status st = velri_graph_add_op(b->graph, op, dev, nullptr);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    return true;
}

static bool emit_op(velri_builder *b, const velri_op_desc *op) {
    return velri_b_int_emit_op_on(b, op, b->compute_dev);
}

static bool alloc_or_reuse_out(velri_builder *b, velri_tensor src, bool inplace,
                               velri_device_id *out_dev, velri_tensor *out_tensor) {
    velri_device_id compute_dev = b->compute_dev;
    velri_tensor out = src;
    if (!inplace || src.device_id != compute_dev) {
        out = velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, src.dtype, src.rank,
                                        src.dims);
        if (!out.valid) {
            return false;
        }
    }
    *out_dev = compute_dev;
    *out_tensor = out;
    return true;
}

static bool same_shape(const velri_tensor *a, const velri_tensor *b) {
    if (a->rank != b->rank || a->rank == 0U || a->rank > VELRI_MAX_RANK) {
        return false;
    }
    for (uint32_t d = 0U; d < a->rank; ++d) {
        if (a->dims[d] != b->dims[d]) {
            return false;
        }
    }
    return true;
}

/* ---- Lifecycle, Sticky Error Handling & Explicit Device Selection ---- */

velri_status velri_b_create(velri_graph *graph, velri_device_id store_dev,
                            velri_device_id compute_dev, velri_builder **out_builder) {
    if (!out_builder) {
        return VELRI_ERR_INVALID;
    }
    *out_builder = nullptr;
    if (!graph) {
        return VELRI_ERR_INVALID;
    }
    velri_builder *b = (velri_builder *)calloc(1U, sizeof(*b));
    if (!b) {
        return VELRI_ERR_NOMEM;
    }
    b->graph = graph;
    b->err = VELRI_OK;
    b->store_dev = store_dev;
    b->compute_dev = compute_dev;
    *out_builder = b;
    return VELRI_OK;
}

void velri_b_destroy(velri_builder *b) {
    free(b);
}

velri_status velri_b_status(const velri_builder *b) {
    return b ? b->err : VELRI_ERR_INVALID;
}

void velri_b_set_error(velri_builder *b, velri_status err) {
    if (b && b->err == VELRI_OK && err != VELRI_OK) {
        b->err = err;
    }
}

void velri_b_set_devices(velri_builder *b, velri_device_id store_dev, velri_device_id compute_dev) {
    if (!b) {
        return;
    }
    b->store_dev = store_dev;
    b->compute_dev = compute_dev;
}

void velri_b_devices(const velri_builder *b, velri_device_id *out_store,
                     velri_device_id *out_compute) {
    if (out_store) {
        *out_store = b ? b->store_dev : 0U;
    }
    if (out_compute) {
        *out_compute = b ? b->compute_dev : 0U;
    }
}

/* ---- Tensor Constructors & Subviews ---- */

velri_tensor velri_b_weight(velri_builder *b, uint64_t logical_id, velri_dtype dtype, uint32_t rank,
                            const size_t *dims) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return alloc_tensor_ex(b, VELRI_STORAGE_WEIGHT, b->store_dev, dtype, rank, dims, 0U,
                           logical_id);
}

velri_tensor velri_b_input(velri_builder *b, velri_dtype dtype, uint32_t rank, const size_t *dims) {
    return alloc_compute_tensor(b, VELRI_STORAGE_INPUT, dtype, rank, dims);
}

velri_tensor velri_b_output(velri_builder *b, velri_dtype dtype, uint32_t rank,
                            const size_t *dims) {
    return alloc_compute_tensor(b, VELRI_STORAGE_OUTPUT, dtype, rank, dims);
}

velri_tensor velri_b_state_ex(velri_builder *b, uint64_t logical_id, velri_dtype dtype,
                              uint32_t rank, const size_t *dims, uint32_t storage_flags) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return alloc_tensor_ex(b, VELRI_STORAGE_STATE, b->store_dev, dtype, rank, dims, storage_flags,
                           logical_id);
}

velri_tensor velri_b_scratch(velri_builder *b, velri_dtype dtype, uint32_t rank,
                             const size_t *dims) {
    return alloc_compute_tensor(b, VELRI_STORAGE_SCRATCH, dtype, rank, dims);
}

velri_tensor velri_b_subview_2d_cols(velri_builder *b, velri_tensor base, size_t col_offset,
                                     size_t num_cols) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 2U || base.strides[1] != 1U || num_cols == 0U ||
        col_offset > base.dims[1] || num_cols > base.dims[1] - col_offset) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[2] = {base.dims[0], num_cols};
    const size_t sub_strides[2] = {base.strides[0], 1U};
    return make_subview(b, base, 2U, sub_dims, sub_strides, col_offset, base.is_seq_dynamic);
}

velri_tensor velri_b_subview_3d_cols(velri_builder *b, velri_tensor base, size_t col_offset,
                                     size_t num_cols) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 3U || base.strides[2] != 1U || num_cols == 0U ||
        col_offset > base.dims[2] || num_cols > base.dims[2] - col_offset) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[3] = {base.dims[0], base.dims[1], num_cols};
    const size_t sub_strides[3] = {base.strides[0], base.strides[1], 1U};
    return make_subview(b, base, 3U, sub_dims, sub_strides, col_offset, base.is_seq_dynamic);
}

velri_tensor velri_b_subview_2d_rows(velri_builder *b, velri_tensor base, size_t row_offset,
                                     size_t num_rows) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 2U || num_rows == 0U ||
        row_offset > base.dims[0] || num_rows > base.dims[0] - row_offset) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t elem_offset = 0U;
    if (velri_mul_overflow_size(row_offset, base.strides[0], &elem_offset)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[2] = {num_rows, base.dims[1]};
    const size_t sub_strides[2] = {base.strides[0], base.strides[1]};
    bool dyn = (row_offset == 0U && num_rows == base.dims[0]) && base.is_seq_dynamic;
    return make_subview(b, base, 2U, sub_dims, sub_strides, elem_offset, dyn);
}

velri_tensor velri_b_subview_1d(velri_builder *b, velri_tensor base, size_t offset, size_t len) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 1U || base.strides[0] != 1U || len == 0U ||
        offset > base.dims[0] || len > base.dims[0] - offset) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[1] = {len};
    const size_t sub_strides[1] = {1U};
    bool dyn = (offset == 0U && len == base.dims[0]) && base.is_seq_dynamic;
    return make_subview(b, base, 1U, sub_dims, sub_strides, offset, dyn);
}

velri_tensor velri_b_reshape_2d_to_3d(velri_builder *b, velri_tensor base, size_t d1, size_t d2) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 2U || base.strides[1] != 1U || d1 == 0U ||
        d2 == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t prod = 0U;
    if (velri_mul_overflow_size(d1, d2, &prod) || prod != base.dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[3] = {base.dims[0], d1, d2};
    const size_t sub_strides[3] = {base.strides[0], d2, 1U};
    return make_subview(b, base, 3U, sub_dims, sub_strides, 0U, base.is_seq_dynamic);
}

velri_tensor velri_b_reshape_3d_to_2d(velri_builder *b, velri_tensor base) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!b->graph || !base.valid || base.rank != 3U || base.strides[2] != 1U ||
        base.strides[1] != base.dims[2]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t cols = 0U;
    if (velri_mul_overflow_size(base.dims[1], base.dims[2], &cols)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }
    const size_t sub_dims[2] = {base.dims[0], cols};
    const size_t sub_strides[2] = {base.strides[0], 1U};
    return make_subview(b, base, 2U, sub_dims, sub_strides, 0U, base.is_seq_dynamic);
}

/* ---- Primitive Operation Builders ---- */

velri_tensor velri_b_gather(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
                            size_t pos_offset, size_t max_seq_len) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!table.valid || table.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    size_t seq_len = max_seq_len;
    if (ids_or_none.valid) {
        if (ids_or_none.rank != 1U) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        if (seq_len == 0U) {
            seq_len = ids_or_none.dims[0];
        } else if (seq_len != ids_or_none.dims[0]) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
    } else if (seq_len == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    const size_t out_dims[2] = {seq_len, table.dims[1]};
    velri_dtype out_dtype =
        (table.dtype == VELRI_DTYPE_F16 || table.dtype == VELRI_DTYPE_BF16)
            ? VELRI_DTYPE_F32
            : table.dtype;
    velri_tensor out = velri_b_scratch(b, out_dtype, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = true;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_GATHER, ids_or_none.valid ? 2U : 1U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = table.view_id;
    if (ids_or_none.valid) {
        op.inputs[1] = ids_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.gather.pos_offset = pos_offset;

    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_gather_into(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
                                 size_t pos_offset, velri_tensor out) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!table.valid || table.rank != 2U || !out.valid || out.rank != 2U ||
        out.dims[1] != table.dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (ids_or_none.valid && (ids_or_none.rank != 1U || ids_or_none.dims[0] != out.dims[0])) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = true;
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_GATHER, ids_or_none.valid ? 2U : 1U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = table.view_id;
    if (ids_or_none.valid) {
        op.inputs[1] = ids_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.gather.pos_offset = pos_offset;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_slice_write_strided(velri_builder *b, velri_tensor src, velri_tensor dst,
                                         uint32_t stride_div, uint32_t max_ctx) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!src.valid || src.rank != 2U || !dst.valid || dst.rank != 3U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_SLICE_WRITE, 1U, 1U);
    op.dynamic_seq = src.is_seq_dynamic;
    op.inputs[0] = src.view_id;
    op.outputs[0] = dst.view_id;
    op.attr.slice_write.stride_div = stride_div;
    op.attr.slice_write.max_ctx = max_ctx;
    return emit_op(b, &op) ? dst : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_bmm_seq_nt_kv(velri_builder *b, velri_tensor a, velri_tensor b_in,
                                   uint32_t n_heads, uint32_t n_groups, float scale,
                                   uint32_t kv_div, uint32_t max_ctx) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!a.valid || a.rank != 2U || !b_in.valid || b_in.rank != 3U || n_heads == 0U ||
        n_groups == 0U || b_in.dims[1] != (size_t)n_groups || b_in.dims[0] == 0U ||
        b_in.dims[2] == 0U || b_in.dims[0] > (size_t)UINT32_MAX ||
        b_in.dims[2] > (size_t)UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t y_dims[3] = {a.dims[0], (size_t)n_heads, b_in.dims[0]};
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 3U, y_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = a.is_seq_dynamic;
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_BATCHED_MATMUL, 2U, 1U);
    op.dynamic_seq = a.is_seq_dynamic;
    op.inputs[0] = a.view_id;
    op.inputs[1] = b_in.view_id;
    op.outputs[0] = out.view_id;
    op.attr.batched_matmul.layout = VELRI_BMM_SEQ_NT;
    op.attr.batched_matmul.n_heads = n_heads;
    op.attr.batched_matmul.n_groups = n_groups;
    op.attr.batched_matmul.in_dim = (uint32_t)b_in.dims[2];
    op.attr.batched_matmul.out_dim = (uint32_t)b_in.dims[0];
    op.attr.batched_matmul.scale = scale;
    op.attr.batched_matmul.dynamic_kv = true;
    op.attr.batched_matmul.kv_div = kv_div;
    op.attr.batched_matmul.max_ctx = max_ctx;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

bool velri_b_quantize_row(velri_builder *b, velri_tensor x, velri_tensor *out_q,
                          velri_tensor *out_scale) {
    if (out_q) {
        *out_q = VELRI_TENSOR_NONE;
    }
    if (out_scale) {
        *out_scale = VELRI_TENSOR_NONE;
    }
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!out_q || !out_scale || !x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    velri_tensor q = velri_b_scratch(b, VELRI_DTYPE_I8, 2U, x.dims);
    velri_tensor scale = velri_b_scratch(b, VELRI_DTYPE_F32, 1U, x.dims);
    if (!q.valid || !scale.valid) {
        return false;
    }
    q.is_seq_dynamic = x.is_seq_dynamic;
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_QUANTIZE_ROW, 1U, 2U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.outputs[0] = q.view_id;
    op.outputs[1] = scale.view_id;
    if (!emit_op(b, &op)) {
        return false;
    }
    *out_q = q;
    *out_scale = scale;
    return true;
}

velri_tensor velri_b_linear_scaled_into(velri_builder *b, velri_tensor x,
                                        velri_tensor x_scale_or_none, velri_tensor w,
                                        velri_tensor w_scale_or_none, velri_tensor bias_or_none,
                                        velri_tensor out) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || !out.valid || x.rank != 2U || w.rank != 2U || out.rank != 2U ||
        x.dims[1] != w.dims[1] || out.dims[0] != x.dims[0] || out.dims[1] != w.dims[0]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    uint32_t num_inputs = w_scale_or_none.valid
                              ? 5U
                              : (x_scale_or_none.valid ? 4U : (bias_or_none.valid ? 3U : 2U));
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_LINEAR, num_inputs, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.inputs[1] = w.view_id;
    if (bias_or_none.valid) {
        op.inputs[2] = bias_or_none.view_id;
    }
    if (x_scale_or_none.valid) {
        op.inputs[3] = x_scale_or_none.view_id;
    }
    if (w_scale_or_none.valid) {
        op.inputs[4] = w_scale_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.linear.desc = (velri_linear_desc){
        .x_dtype = x.dtype,
        .w_dtype = w.dtype,
        .y_dtype = out.dtype,
        .has_x_scale = x_scale_or_none.valid,
        .has_w_scale = w_scale_or_none.valid,
    };

    out.is_seq_dynamic = x.is_seq_dynamic;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_linear_into(velri_builder *b, velri_tensor x, velri_tensor w,
                                 velri_tensor bias_or_none, velri_tensor out) {
    return velri_b_linear_scaled_into(b, x, VELRI_TENSOR_NONE, w, VELRI_TENSOR_NONE, bias_or_none,
                                      out);
}

velri_tensor velri_b_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                            velri_tensor bias_or_none) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || x.rank != 2U || w.rank != 2U || x.dims[1] != w.dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_dtype y_dtype = linear_out_dtype(x.dtype, w.dtype);
    const size_t out_dims[2] = {x.dims[0], w.dims[0]};
    velri_tensor out = velri_b_scratch(b, y_dtype, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    return velri_b_linear_into(b, x, w, bias_or_none, out);
}

velri_tensor velri_b_fwht(velri_builder *b, velri_tensor x, velri_tensor suh_or_none,
                          size_t block_size, size_t padded_cols, bool inverse) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t out_cols = (padded_cols > 0U) ? padded_cols : x.dims[1];
    if (block_size != 1U && out_cols < x.dims[1]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const size_t out_dims[2] = {x.dims[0], out_cols};
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_FWHT, suh_or_none.valid ? 2U : 1U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    if (suh_or_none.valid) {
        op.inputs[1] = suh_or_none.view_id;
        op.attr.fwht.suh_dtype = suh_or_none.dtype;
    }
    op.outputs[0] = out.view_id;
    op.attr.fwht.block_size = block_size;
    op.attr.fwht.inverse = inverse;

    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_custom_op(velri_builder *b, velri_ext_op_id ext_op_id,
                               const velri_tensor *inputs, uint32_t num_inputs,
                               velri_tensor out, const void *params, uint32_t params_size,
                               bool dynamic_seq) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!inputs || num_inputs == 0U || num_inputs > VELRI_OP_MAX_INPUTS || !out.valid ||
        params_size > VELRI_EXT_OP_PARAMS_MAX || (params_size > 0U && !params)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_CUSTOM, num_inputs, 1U);
    op.dynamic_seq = dynamic_seq;
    for (uint32_t i = 0U; i < num_inputs; ++i) {
        if (inputs[i].valid) {
            op.inputs[i] = inputs[i].view_id;
        }
    }
    op.outputs[0] = out.view_id;
    op.attr.custom.ext_op_id = ext_op_id;
    op.attr.custom.params_size = params_size;
    if (params_size > 0U) {
        memcpy(op.attr.custom.params, params, params_size);
    }

    out.is_seq_dynamic = dynamic_seq;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

static velri_tensor emit_same_shape_op(velri_builder *b, velri_tensor primary, bool inplace,
                                       bool dyn, velri_op_desc *op) {
    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, primary, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = dyn;
    op->dynamic_seq = dyn;
    op->inputs[0] = primary.view_id;
    op->outputs[0] = out.view_id;
    return velri_b_int_emit_op_on(b, op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_layernorm(velri_builder *b, velri_tensor x, velri_tensor w,
                               velri_tensor b_opt, float eps) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    uint32_t num_inputs = b_opt.valid ? 3U : (w.valid ? 2U : 1U);
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_LAYERNORM, num_inputs, 1U);
    if (w.valid) {
        op.inputs[1] = w.view_id;
    }
    if (b_opt.valid) {
        op.inputs[2] = b_opt.view_id;
    }
    op.attr.layernorm.eps = eps;
    return emit_same_shape_op(b, x, false, x.is_seq_dynamic, &op);
}

static velri_tensor emit_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w,
                                 uint32_t num_groups, float eps, bool unit_offset, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || (num_groups > 1U ? (x.rank != 2U) : (x.rank != 2U && x.rank != 3U))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_RMSNORM, w.valid ? 2U : 1U, 1U);
    if (w.valid) {
        op.inputs[1] = w.view_id;
    }
    op.attr.rmsnorm.eps = eps;
    op.attr.rmsnorm.unit_offset = unit_offset;
    op.attr.rmsnorm.num_groups = num_groups;
    return emit_same_shape_op(b, x, inplace, x.is_seq_dynamic, &op);
}

velri_tensor velri_b_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                             bool unit_offset) {
    return emit_rmsnorm(b, x, w, 0U, eps, unit_offset, false);
}

velri_tensor velri_b_rmsnorm_inplace(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                                     bool unit_offset) {
    return emit_rmsnorm(b, x, w, 0U, eps, unit_offset, true);
}

velri_tensor velri_b_rmsnorm_grouped(velri_builder *b, velri_tensor x, velri_tensor w,
                                     uint32_t num_groups, float eps, bool unit_offset) {
    return emit_rmsnorm(b, x, w, num_groups, eps, unit_offset, false);
}

velri_tensor velri_b_rmsnorm_grouped_inplace(velri_builder *b, velri_tensor x, velri_tensor w,
                                             uint32_t num_groups, float eps, bool unit_offset) {
    return emit_rmsnorm(b, x, w, num_groups, eps, unit_offset, true);
}

velri_tensor velri_b_conv1d(velri_builder *b, velri_tensor x, velri_tensor w,
                            velri_tensor state_inout, uint32_t kernel_size, uint32_t dilation) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || x.rank != 2U || w.rank != 2U || kernel_size == 0U ||
        kernel_size > 16U || dilation == 0U || (kernel_size > 1U && !state_inout.valid)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, x.dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    const bool has_state = (kernel_size > 1U);
    velri_op_desc op =
        velri_b_int_init_op_desc(VELRI_OP_CONV1D, has_state ? 3U : 2U, has_state ? 2U : 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.inputs[1] = w.view_id;
    op.outputs[0] = out.view_id;
    if (has_state) {
        op.inputs[2] = state_inout.view_id;
        op.outputs[1] = state_inout.view_id;
    }
    op.attr.conv1d.kernel_size = kernel_size;
    op.attr.conv1d.dilation = dilation;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_delta_rule(velri_builder *b, velri_tensor q, velri_tensor k, velri_tensor v,
                                velri_tensor g, velri_tensor beta, velri_tensor state_inout,
                                uint32_t n_k_heads, uint32_t n_v_heads, uint32_t head_dim_k,
                                uint32_t head_dim_v, float eps, float q_scale, bool l2_norm_qk) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!q.valid || !k.valid || !v.valid || !g.valid || !beta.valid || !state_inout.valid ||
        v.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const bool dyn =
        q.is_seq_dynamic || k.is_seq_dynamic || v.is_seq_dynamic || g.is_seq_dynamic ||
        beta.is_seq_dynamic;
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, v.dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = dyn;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_DELTA_RULE, 6U, 2U);
    op.dynamic_seq = dyn;
    op.inputs[0] = q.view_id;
    op.inputs[1] = k.view_id;
    op.inputs[2] = v.view_id;
    op.inputs[3] = g.view_id;
    op.inputs[4] = beta.view_id;
    op.inputs[5] = state_inout.view_id;
    op.outputs[0] = out.view_id;
    op.outputs[1] = state_inout.view_id;
    op.attr.delta_rule.n_k_heads = n_k_heads;
    op.attr.delta_rule.n_v_heads = n_v_heads;
    op.attr.delta_rule.head_dim_k = head_dim_k;
    op.attr.delta_rule.head_dim_v = head_dim_v;
    op.attr.delta_rule.eps = eps;
    op.attr.delta_rule.q_scale = q_scale;
    op.attr.delta_rule.l2_norm_qk = l2_norm_qk;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

bool velri_b_topk(velri_builder *b, velri_tensor scores, uint32_t k, velri_topk_act pre_act,
                  bool renormalize, bool dynamic_kv, uint32_t kv_block_div, bool kv_causal,
                  velri_tensor *out_indices, velri_tensor *out_values) {
    if (out_indices) *out_indices = VELRI_TENSOR_NONE;
    if (out_values) *out_values = VELRI_TENSOR_NONE;
    if (!b || b->err != VELRI_OK) {
        return false;
    }
    if (!scores.valid || scores.rank != 2U || k == 0U || !out_indices || !out_values) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    const size_t out_dims[2] = {scores.dims[0], (size_t)k};
    velri_tensor idx = velri_b_scratch(b, VELRI_DTYPE_I32, 2U, out_dims);
    velri_tensor val = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, out_dims);
    if (!idx.valid || !val.valid) {
        return false;
    }
    idx.is_seq_dynamic = scores.is_seq_dynamic;
    val.is_seq_dynamic = scores.is_seq_dynamic;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_TOPK, 1U, 2U);
    op.dynamic_seq = scores.is_seq_dynamic;
    op.inputs[0] = scores.view_id;
    op.outputs[0] = idx.view_id;
    op.outputs[1] = val.view_id;
    op.attr.topk.k = k;
    op.attr.topk.pre_act = pre_act;
    op.attr.topk.renormalize = renormalize;
    op.attr.topk.dynamic_kv = dynamic_kv;
    op.attr.topk.kv_block_div = kv_block_div;
    op.attr.topk.kv_causal = kv_causal;
    if (!emit_op(b, &op)) {
        return false;
    }
    *out_indices = idx;
    *out_values = val;
    return true;
}

velri_tensor velri_b_indexed_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                                    velri_tensor indices, velri_tensor weights_or_none,
                                    bool reduce_sum) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || !indices.valid || w.rank != 3U || indices.rank != 2U ||
        (reduce_sum && !weights_or_none.valid)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    const bool dyn = x.is_seq_dynamic || indices.is_seq_dynamic ||
                     (weights_or_none.valid && weights_or_none.is_seq_dynamic);
    velri_tensor out = VELRI_TENSOR_NONE;
    if (reduce_sum) {
        const size_t y_dims[2] = {indices.dims[0], w.dims[1]};
        out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, y_dims);
    } else {
        const size_t y_dims[3] = {indices.dims[0], indices.dims[1], w.dims[1]};
        out = velri_b_scratch(b, VELRI_DTYPE_F32, 3U, y_dims);
    }
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = dyn;

    velri_op_desc op =
        velri_b_int_init_op_desc(VELRI_OP_INDEXED_LINEAR, weights_or_none.valid ? 4U : 3U, 1U);
    op.dynamic_seq = dyn;
    op.inputs[0] = x.view_id;
    op.inputs[1] = w.view_id;
    op.inputs[2] = indices.view_id;
    if (weights_or_none.valid) {
        op.inputs[3] = weights_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.indexed_linear.reduce_sum = reduce_sum;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_axis_op(velri_builder *b, velri_tensor a, velri_tensor b_or_none,
                             velri_axis_op_kind op_kind, uint32_t repeat_g, float scale) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!a.valid || a.rank != 3U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t y_dims[3] = {a.dims[0], a.dims[1], a.dims[2]};
    bool need_b = false;
    switch (op_kind) {
    case VELRI_AXIS_SUM_D:
        y_dims[2] = 1U;
        break;
    case VELRI_AXIS_MEAN_G:
        y_dims[1] = 1U;
        break;
    case VELRI_AXIS_REPEAT_G:
        y_dims[1] = (repeat_g > 0U) ? (size_t)repeat_g : a.dims[1];
        break;
    case VELRI_AXIS_BCAST_MUL:
    case VELRI_AXIS_BCAST_ADD:
        if (!b_or_none.valid || b_or_none.rank != 3U) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
        need_b = true;
        y_dims[1] = (a.dims[1] > b_or_none.dims[1]) ? a.dims[1] : b_or_none.dims[1];
        y_dims[2] = (a.dims[2] > b_or_none.dims[2]) ? a.dims[2] : b_or_none.dims[2];
        break;
    default:
        velri_b_set_error(b, VELRI_ERR_UNSUPPORTED);
        return VELRI_TENSOR_NONE;
    }
    const bool dyn = a.is_seq_dynamic || (need_b && b_or_none.is_seq_dynamic);
    velri_tensor out = velri_b_scratch(b, VELRI_DTYPE_F32, 3U, y_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = dyn;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_AXIS_OP, need_b ? 2U : 1U, 1U);
    op.dynamic_seq = dyn;
    op.inputs[0] = a.view_id;
    if (need_b) {
        op.inputs[1] = b_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.axis_op.op = op_kind;
    op.attr.axis_op.scale = scale;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

static velri_tensor emit_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                              velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                              velri_rope_mode mode, bool inplace, bool freq_mode) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !cos_tbl.valid || !sin_tbl.valid || x.rank != 3U || cos_tbl.rank != 2U ||
        sin_tbl.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_ROPE, 3U, 1U);
    op.inputs[1] = cos_tbl.view_id;
    op.inputs[2] = sin_tbl.view_id;
    op.attr.rope.rotary_dim = (rotary_dim > 0U) ? rotary_dim : x.dims[2];
    op.attr.rope.pos_offset = pos_offset;
    op.attr.rope.mode = mode;
    op.attr.rope.freq_mode = freq_mode;
    return emit_same_shape_op(b, x, inplace, x.is_seq_dynamic, &op);
}

velri_tensor velri_b_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                          velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                          velri_rope_mode mode) {
    return emit_rope(b, x, cos_tbl, sin_tbl, rotary_dim, pos_offset, mode, false, false);
}

velri_tensor velri_b_rope_inplace(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                                  velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                                  velri_rope_mode mode) {
    return emit_rope(b, x, cos_tbl, sin_tbl, rotary_dim, pos_offset, mode, true, false);
}

velri_tensor velri_b_rope_freq_inplace(velri_builder *b, velri_tensor x, velri_tensor freq_tbl,
                                       velri_tensor meta_tbl, size_t rotary_dim, size_t pos_offset,
                                       velri_rope_mode mode) {
    return emit_rope(b, x, freq_tbl, meta_tbl, rotary_dim, pos_offset, mode, true, true);
}

static velri_tensor emit_activation(velri_builder *b, velri_tensor x, velri_act_kind act_kind,
                                    bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank == 0U || x.rank > VELRI_MAX_RANK) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    op.attr.activation.kind = act_kind;
    return emit_same_shape_op(b, x, inplace, x.is_seq_dynamic, &op);
}

velri_tensor velri_b_activation(velri_builder *b, velri_tensor x, velri_act_kind act_kind) {
    return emit_activation(b, x, act_kind, false);
}

velri_tensor velri_b_activation_inplace(velri_builder *b, velri_tensor x, velri_act_kind act_kind) {
    return emit_activation(b, x, act_kind, true);
}

static velri_tensor emit_add(velri_builder *b, velri_tensor a, velri_tensor b_in, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!a.valid || !b_in.valid || !same_shape(&a, &b_in)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 2U, 1U);
    op.inputs[1] = b_in.view_id;
    op.attr.axpby.alpha = 1.0f;
    op.attr.axpby.beta = 1.0f;
    return emit_same_shape_op(b, a, inplace, a.is_seq_dynamic || b_in.is_seq_dynamic, &op);
}

velri_tensor velri_b_add(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_add(b, a, b_in, false);
}

velri_tensor velri_b_add_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_add(b, a, b_in, true);
}

static velri_tensor emit_mul(velri_builder *b, velri_tensor a, velri_tensor b_in, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!a.valid || !b_in.valid || !same_shape(&a, &b_in)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
    op.inputs[1] = b_in.view_id;
    return emit_same_shape_op(b, a, inplace, a.is_seq_dynamic || b_in.is_seq_dynamic, &op);
}

velri_tensor velri_b_mul(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_mul(b, a, b_in, false);
}

velri_tensor velri_b_mul_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_mul(b, a, b_in, true);
}

velri_tensor velri_b_scale_inplace(velri_builder *b, velri_tensor x, float scale) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_VEC_AXPBY, 1U, 1U);
    op.attr.axpby.alpha = scale;
    op.attr.axpby.beta = 0.0f;
    return emit_same_shape_op(b, x, true, x.is_seq_dynamic, &op);
}

velri_tensor velri_b_batched_linear(velri_builder *b, velri_tensor x, velri_tensor w,
                                    velri_tensor bias_or_none, uint32_t n_heads, uint32_t n_groups,
                                    uint32_t in_dim, uint32_t out_dim, bool weight_transposed) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !w.valid || x.rank != 2U || w.rank != 2U ||
        (bias_or_none.valid && bias_or_none.rank != 1U) || n_heads == 0U || n_groups == 0U ||
        in_dim == 0U || out_dim == 0U || (n_heads % n_groups) != 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    size_t out_cols = 0U;
    if (velri_mul_overflow_size((size_t)n_heads, (size_t)out_dim, &out_cols)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }
    const size_t out_dims[2] = {x.dims[0], out_cols};
    velri_tensor out = velri_b_scratch(b, x.dtype, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op =
        velri_b_int_init_op_desc(VELRI_OP_BATCHED_MATMUL, bias_or_none.valid ? 3U : 2U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.inputs[1] = w.view_id;
    if (bias_or_none.valid) {
        op.inputs[2] = bias_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.batched_matmul.layout = VELRI_BMM_PACKED_2D;
    op.attr.batched_matmul.n_heads = n_heads;
    op.attr.batched_matmul.n_groups = n_groups;
    op.attr.batched_matmul.in_dim = in_dim;
    op.attr.batched_matmul.out_dim = out_dim;
    op.attr.batched_matmul.b_transposed = weight_transposed;
    op.attr.batched_matmul.scale = 1.0f;

    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_copy_last_row(velri_builder *b, velri_tensor x) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || x.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    /* Slice on `x.device_id` so cross-device lm-head only transfers 1 row instead of max_seq. */
    const size_t out_dims[2] = {1U, x.dims[1]};
    velri_tensor out =
        velri_b_int_alloc_tensor(b, VELRI_STORAGE_SCRATCH, x.device_id, x.dtype, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = false;

    velri_op_desc op = velri_b_int_init_op_desc(VELRI_OP_SLICE_READ, 1U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = x.view_id;
    op.outputs[0] = out.view_id;
    op.attr.slice_read.row_offset = 0U;
    op.attr.slice_read.from_end = true;

    return velri_b_int_emit_op_on(b, &op, x.device_id) ? out : VELRI_TENSOR_NONE;
}
