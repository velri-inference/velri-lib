#include "blocks_internal.h"

#include <stdlib.h>

/* ---- Shared Builder Helpers ---- */

static size_t current_scope_path_len(const velri_builder *b) {
    size_t len = 0U;
    for (uint32_t i = 0U; i < b->scope_depth; ++i) {
        if (i > 0U) {
            len += 1U;
        }
        len += strlen(b->scopes[i]);
    }
    return len;
}

static void format_scope_path(const velri_builder *b, char out_path[VELRI_BUILDER_MAX_SCOPE_PATH]) {
    size_t pos = 0U;
    out_path[0] = '\0';
    for (uint32_t i = 0U; i < b->scope_depth; ++i) {
        if (i > 0U && pos + 1U < VELRI_BUILDER_MAX_SCOPE_PATH) {
            out_path[pos++] = '/';
        }
        const char *seg = b->scopes[i];
        size_t slen = strlen(seg);
        size_t avail = (VELRI_BUILDER_MAX_SCOPE_PATH - 1U) - pos;
        if (slen > avail) {
            slen = avail;
        }
        if (slen > 0U) {
            memcpy(out_path + pos, seg, slen);
            pos += slen;
        }
    }
    out_path[pos] = '\0';
}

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

velri_tensor velri_blocks_tensor_from_view(const velri_tensor_view *v, velri_view_id vid,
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

velri_tensor velri_blocks_alloc_tensor_ex(velri_builder *b, velri_storage_kind kind,
                                          velri_device_id device_id, velri_dtype dtype,
                                          uint32_t rank, const size_t *dims, uint32_t flags,
                                          uint64_t logical_id) {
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

    return velri_blocks_tensor_from_view(&tv, vid, device_id, false);
}

velri_tensor velri_blocks_alloc_tensor(velri_builder *b, velri_storage_kind kind,
                                       velri_device_id device_id, velri_dtype dtype, uint32_t rank,
                                       const size_t *dims) {
    return velri_blocks_alloc_tensor_ex(b, kind, device_id, dtype, rank, dims, 0U, 0ULL);
}

static velri_tensor alloc_compute_tensor(velri_builder *b, velri_storage_kind kind,
                                         velri_dtype dtype, uint32_t rank, const size_t *dims) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_device_id compute_dev = 0U;
    if (velri_b_resolve_devices(b, nullptr, &compute_dev) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return velri_blocks_alloc_tensor(b, kind, compute_dev, dtype, rank, dims);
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

    return velri_blocks_tensor_from_view(&sub_view, vid, base.device_id, is_seq_dynamic);
}

bool velri_blocks_emit_op_on(velri_builder *b, const velri_op_desc *op, velri_device_id dev) {
    velri_status st = velri_graph_add_op(b->graph, op, dev, nullptr);
    if (st != VELRI_OK) {
        velri_b_set_error(b, st);
        return false;
    }
    return true;
}

static bool emit_op(velri_builder *b, const velri_op_desc *op) {
    velri_device_id compute_dev = 0U;
    return velri_b_resolve_devices(b, nullptr, &compute_dev) == VELRI_OK &&
           velri_blocks_emit_op_on(b, op, compute_dev);
}

static bool alloc_or_reuse_out(velri_builder *b, velri_tensor src, bool inplace,
                               velri_device_id *out_dev, velri_tensor *out_tensor) {
    velri_device_id compute_dev = 0U;
    if (velri_b_resolve_devices(b, nullptr, &compute_dev) != VELRI_OK) {
        return false;
    }
    velri_tensor out = src;
    if (!inplace || src.device_id != compute_dev) {
        out = velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, src.dtype, src.rank,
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

/* ---- Lifecycle & Sticky Error Handling ---- */

void velri_b_init(velri_builder *b, velri_graph *graph, velri_manifest *manifest,
                  velri_device_id default_store_dev, velri_device_id default_compute_dev,
                  velri_placement_resolve_fn resolve_fn, void *resolve_user) {
    if (!b) {
        return;
    }
    memset(b, 0, sizeof(*b));
    b->graph = graph;
    b->manifest = manifest;
    b->err = graph ? VELRI_OK : VELRI_ERR_INVALID;
    b->default_store_dev = default_store_dev;
    b->default_compute_dev = default_compute_dev;
    b->resolve_fn = resolve_fn;
    b->resolve_user = resolve_user;
    b->current_layer = -1;
}

void velri_b_init_checked(velri_builder *b, velri_graph *graph, velri_manifest *manifest,
                          velri_device_id default_store_dev, velri_device_id default_compute_dev,
                          velri_placement_resolve_checked_fn resolve_fn, void *resolve_user) {
    velri_b_init(b, graph, manifest, default_store_dev, default_compute_dev, nullptr, resolve_user);
    if (b) {
        b->resolve_checked_fn = resolve_fn;
    }
}

void velri_b_set_custom_linear(velri_builder *b, velri_custom_linear_fn fn, void *user) {
    if (!b) {
        return;
    }
    b->custom_linear_fn = fn;
    b->custom_linear_user = user;
}

void velri_b_set_custom_gather(velri_builder *b, velri_custom_gather_fn fn, void *user) {
    if (!b) {
        return;
    }
    b->custom_gather_fn = fn;
    b->custom_gather_user = user;
}

velri_status velri_b_status(const velri_builder *b) {
    return b ? b->err : VELRI_ERR_INVALID;
}

void velri_b_set_error(velri_builder *b, velri_status err) {
    if (b && b->err == VELRI_OK && err != VELRI_OK) {
        b->err = err;
    }
}

/* ---- Scope Stack & Placement Resolution ---- */

void velri_b_push_scope(velri_builder *b, const char *name) {
    if (!b) {
        return;
    }
    if (b->err != VELRI_OK) {
        b->skipped_scope_pushes++;
        return;
    }
    if (!name || name[0] == '\0') {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        b->skipped_scope_pushes++;
        return;
    }
    if (b->scope_depth >= VELRI_BUILDER_MAX_SCOPE_DEPTH) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        b->skipped_scope_pushes++;
        return;
    }
    size_t cur_len = current_scope_path_len(b);
    size_t add_len = strlen(name) + (b->scope_depth > 0U ? 1U : 0U);
    if (add_len >= VELRI_BUILDER_MAX_SCOPE_PATH ||
        cur_len >= VELRI_BUILDER_MAX_SCOPE_PATH - add_len) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        b->skipped_scope_pushes++;
        return;
    }
    b->scopes[b->scope_depth++] = name;
}

void velri_b_pop_scope(velri_builder *b) {
    if (!b) {
        return;
    }
    if (b->skipped_scope_pushes > 0U) {
        b->skipped_scope_pushes--;
        return;
    }
    if (b->scope_depth == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return;
    }
    b->scope_depth--;
    b->scopes[b->scope_depth] = nullptr;
}

void velri_b_push_layer(velri_builder *b, int32_t layer_idx) {
    if (!b) {
        return;
    }
    if (b->err != VELRI_OK) {
        b->skipped_layer_pushes++;
        return;
    }
    if (layer_idx < 0) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        b->skipped_layer_pushes++;
        return;
    }
    if (b->layer_depth >= VELRI_BUILDER_MAX_SCOPE_DEPTH) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        b->skipped_layer_pushes++;
        return;
    }
    b->layer_stack[b->layer_depth++] = b->current_layer;
    b->current_layer = layer_idx;
}

void velri_b_pop_layer(velri_builder *b) {
    if (!b) {
        return;
    }
    if (b->skipped_layer_pushes > 0U) {
        b->skipped_layer_pushes--;
        return;
    }
    if (b->layer_depth == 0U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return;
    }
    b->layer_depth--;
    b->current_layer = b->layer_stack[b->layer_depth];
    b->layer_stack[b->layer_depth] = 0;
}

static velri_status current_devices(const velri_builder *b, velri_device_id *out_store,
                                    velri_device_id *out_compute) {
    velri_device_id store = b ? b->default_store_dev : 0U;
    velri_device_id compute = b ? b->default_compute_dev : 0U;
    velri_status st = velri_b_status(b);

    if (st == VELRI_OK && (b->resolve_fn || b->resolve_checked_fn)) {
        char path[VELRI_BUILDER_MAX_SCOPE_PATH];
        format_scope_path(b, path);
        if (b->resolve_checked_fn) {
            st = b->resolve_checked_fn(path, b->current_layer, b->resolve_user,
                                       out_store ? &store : nullptr,
                                       out_compute ? &compute : nullptr);
            if (st != VELRI_OK) {
                store = b->default_store_dev;
                compute = b->default_compute_dev;
            }
        } else {
            b->resolve_fn(path, b->current_layer, b->resolve_user, &store, &compute);
            st = velri_b_status(b);
        }
    }
    if (out_store) {
        *out_store = store;
    }
    if (out_compute) {
        *out_compute = compute;
    }
    return st;
}

void velri_b_devices(const velri_builder *b, velri_device_id *out_store,
                     velri_device_id *out_compute) {
    (void)current_devices(b, out_store, out_compute);
}

velri_status velri_b_resolve_devices(velri_builder *b, velri_device_id *out_store,
                                     velri_device_id *out_compute) {
    velri_status st = current_devices(b, out_store, out_compute);
    velri_b_set_error(b, st);
    return st;
}

/* ---- Tensor Constructors & Subviews ---- */

velri_tensor velri_b_input(velri_builder *b, velri_dtype dtype, uint32_t rank, const size_t *dims) {
    return alloc_compute_tensor(b, VELRI_STORAGE_INPUT, dtype, rank, dims);
}

velri_tensor velri_b_output(velri_builder *b, velri_dtype dtype, uint32_t rank,
                            const size_t *dims) {
    return alloc_compute_tensor(b, VELRI_STORAGE_OUTPUT, dtype, rank, dims);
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

velri_tensor velri_b_embedding(velri_builder *b, velri_tensor table, velri_tensor ids_or_none,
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

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_GATHER, ids_or_none.valid ? 2U : 1U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = table.view_id;
    if (ids_or_none.valid) {
        op.inputs[1] = ids_or_none.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.gather.pos_offset = pos_offset;

    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_projection_input velri_blocks_projection_input(velri_builder *b, velri_tensor x,
                                                     velri_dtype w_dtype) {
    if (!b || b->err != VELRI_OK) {
        return (velri_projection_input){0};
    }
    if (w_dtype == VELRI_DTYPE_I8 && (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return (velri_projection_input){0};
    }
    return (velri_projection_input){
        .values = x,
        .scale = VELRI_TENSOR_NONE,
        .f32_values = x,
        .target_w_dtype = w_dtype,
        .quantized = false,
    };
}

bool velri_blocks_materialize_projection_input(velri_builder *b, velri_projection_input *input) {
    if (!b || b->err != VELRI_OK || !input) {
        return false;
    }
    if (input->target_w_dtype != VELRI_DTYPE_I8 || input->quantized) {
        return input->values.valid;
    }
    velri_tensor x = input->f32_values;
    if (!x.valid || x.rank != 2U || x.dtype != VELRI_DTYPE_F32) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return false;
    }
    velri_tensor q = velri_b_scratch(b, VELRI_DTYPE_I8, 2U, x.dims);
    velri_tensor scale = velri_b_scratch(b, VELRI_DTYPE_F32, 1U, x.dims);
    if (!q.valid || !scale.valid) {
        return false;
    }
    q.is_seq_dynamic = x.is_seq_dynamic;
    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_QUANTIZE_ROW, 1U, 2U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.outputs[0] = q.view_id;
    op.outputs[1] = scale.view_id;
    if (!emit_op(b, &op)) {
        return false;
    }
    input->values = q;
    input->scale = scale;
    input->quantized = true;
    return true;
}

velri_tensor velri_blocks_linear_into(velri_builder *b, velri_projection_input input, velri_tensor w,
                                      velri_tensor bias_or_none, velri_tensor weight_scale,
                                      velri_tensor out) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x = input.values;
    if (!x.valid || !w.valid || !out.valid || x.rank != 2U || w.rank != 2U || out.rank != 2U ||
        x.dims[1] != w.dims[1] || out.dims[0] != x.dims[0] || out.dims[1] != w.dims[0]) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    uint32_t num_inputs =
        weight_scale.valid ? 5U : (input.scale.valid ? 4U : (bias_or_none.valid ? 3U : 2U));
    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_LINEAR, num_inputs, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.inputs[1] = w.view_id;
    if (bias_or_none.valid) {
        op.inputs[2] = bias_or_none.view_id;
    }
    if (input.scale.valid) {
        op.inputs[3] = input.scale.view_id;
    }
    if (weight_scale.valid) {
        op.inputs[4] = weight_scale.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.linear.desc = (velri_linear_desc){
        .x_dtype = x.dtype,
        .w_dtype = w.dtype,
        .y_dtype = out.dtype,
        .has_x_scale = input.scale.valid,
        .has_w_scale = weight_scale.valid,
    };

    out.is_seq_dynamic = x.is_seq_dynamic;
    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_linear_into(velri_builder *b, velri_tensor x, velri_tensor w,
                                 velri_tensor bias_or_none, velri_tensor out) {
    velri_projection_input input = {.values = x};
    return velri_blocks_linear_into(b, input, w, bias_or_none, VELRI_TENSOR_NONE, out);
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

    velri_dtype y_dtype = velri_blocks_linear_out_dtype(x.dtype, w.dtype);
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

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_FWHT, suh_or_none.valid ? 2U : 1U, 1U);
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

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_CUSTOM, num_inputs, 1U);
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

velri_tensor velri_blocks_project(velri_builder *b, velri_projection_input *input,
                                  const char *prefix, const char *proj_name, velri_dtype w_dtype,
                                  size_t out_dim, bool has_bias) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x_in = input ? input->values : VELRI_TENSOR_NONE;
    if (!input || !x_in.valid || x_in.rank != 2U || out_dim == 0U ||
        velri_dtype_bytes(w_dtype) == 0U || !proj_name || proj_name[0] == '\0') {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    if (b->custom_linear_fn) {
        char w_name[VELRI_MANIFEST_NAME_MAX];
        if (!velri_blocks_format_name(b, w_name, prefix, proj_name, ".weight")) {
            return VELRI_TENSOR_NONE;
        }
        char b_name[VELRI_MANIFEST_NAME_MAX];
        const char *bias_arg = nullptr;
        if (has_bias) {
            if (!velri_blocks_format_name(b, b_name, prefix, proj_name, ".bias")) {
                return VELRI_TENSOR_NONE;
            }
            bias_arg = b_name;
        }
        velri_tensor qx = input->f32_values.valid ? input->f32_values : x_in;
        velri_tensor custom_out = VELRI_TENSOR_NONE;
        if (b->custom_linear_fn(b, w_name, bias_arg, qx, VELRI_TENSOR_NONE, out_dim, false,
                                b->custom_linear_user, &custom_out)) {
            return (b->err == VELRI_OK) ? custom_out : VELRI_TENSOR_NONE;
        }
        if (b->err != VELRI_OK) {
            return VELRI_TENSOR_NONE;
        }
    }

    if (!velri_blocks_materialize_projection_input(b, input)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor x = input->values;
    velri_dtype act_dtype = velri_blocks_linear_out_dtype(x.dtype, w_dtype);
    velri_tensor w = VELRI_TENSOR_NONE;
    velri_tensor bias = VELRI_TENSOR_NONE;
    if (!velri_blocks_make_proj_weights(b, prefix, proj_name, w_dtype, act_dtype, out_dim,
                                        x.dims[1], has_bias, &w, &bias)) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor scale = velri_blocks_weight_scale(b, prefix, proj_name, ".weight_scale", w);
    const size_t dims[2] = {x.dims[0], out_dim};
    velri_tensor out = velri_b_scratch(b, act_dtype, 2U, dims);
    return velri_blocks_linear_into(b, *input, w, bias, scale, out);
}

velri_tensor velri_block_linear(velri_builder *b, velri_tensor x, const char *prefix,
                                const char *proj_name, velri_dtype w_dtype, size_t out_dim,
                                bool has_bias) {
    velri_projection_input input = velri_blocks_projection_input(b, x, w_dtype);
    return velri_blocks_project(b, &input, prefix, proj_name, w_dtype, out_dim, has_bias);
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

    velri_tensor out = velri_b_scratch(b, x.dtype, 2U, x.dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    uint32_t num_inputs = b_opt.valid ? 3U : (w.valid ? 2U : 1U);
    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_LAYERNORM, num_inputs, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    if (w.valid) {
        op.inputs[1] = w.view_id;
    }
    if (b_opt.valid) {
        op.inputs[2] = b_opt.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.layernorm.eps = eps;

    return emit_op(b, &op) ? out : VELRI_TENSOR_NONE;
}

static velri_tensor emit_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                                 bool unit_offset, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || (x.rank != 2U && x.rank != 3U)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, x, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_RMSNORM, w.valid ? 2U : 1U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    if (w.valid) {
        op.inputs[1] = w.view_id;
    }
    op.outputs[0] = out.view_id;
    op.attr.rmsnorm.eps = eps;
    op.attr.rmsnorm.unit_offset = unit_offset;

    return velri_blocks_emit_op_on(b, &op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_rmsnorm(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                             bool unit_offset) {
    return emit_rmsnorm(b, x, w, eps, unit_offset, false);
}

velri_tensor velri_b_rmsnorm_inplace(velri_builder *b, velri_tensor x, velri_tensor w, float eps,
                                     bool unit_offset) {
    return emit_rmsnorm(b, x, w, eps, unit_offset, true);
}

static velri_tensor emit_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                              velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                              velri_rope_mode mode, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || !cos_tbl.valid || !sin_tbl.valid || x.rank != 3U || cos_tbl.rank != 2U ||
        sin_tbl.rank != 2U) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, x, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_ROPE, 3U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.inputs[1] = cos_tbl.view_id;
    op.inputs[2] = sin_tbl.view_id;
    op.outputs[0] = out.view_id;
    op.attr.rope.rotary_dim = (rotary_dim > 0U) ? rotary_dim : x.dims[2];
    op.attr.rope.pos_offset = pos_offset;
    op.attr.rope.mode = mode;

    return velri_blocks_emit_op_on(b, &op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_rope(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                          velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                          velri_rope_mode mode) {
    return emit_rope(b, x, cos_tbl, sin_tbl, rotary_dim, pos_offset, mode, false);
}

velri_tensor velri_b_rope_inplace(velri_builder *b, velri_tensor x, velri_tensor cos_tbl,
                                  velri_tensor sin_tbl, size_t rotary_dim, size_t pos_offset,
                                  velri_rope_mode mode) {
    return emit_rope(b, x, cos_tbl, sin_tbl, rotary_dim, pos_offset, mode, true);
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

    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, x, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.outputs[0] = out.view_id;
    op.attr.activation.kind = act_kind;

    return velri_blocks_emit_op_on(b, &op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_activation(velri_builder *b, velri_tensor x, velri_act_kind act_kind) {
    return emit_activation(b, x, act_kind, false);
}

velri_tensor velri_b_activation_inplace(velri_builder *b, velri_tensor x, velri_act_kind act_kind) {
    return emit_activation(b, x, act_kind, true);
}

static velri_tensor emit_gated_mlp_act(velri_builder *b, velri_tensor gate, velri_tensor up,
                                       velri_act_kind act_kind, float clamp_limit, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!gate.valid || !up.valid || !same_shape(&gate, &up) || !isfinite(clamp_limit) ||
        clamp_limit < 0.0f) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, gate, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    bool dyn = gate.is_seq_dynamic || up.is_seq_dynamic;
    out.is_seq_dynamic = dyn;

    velri_op_desc act_op = velri_blocks_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
    act_op.dynamic_seq = dyn;
    act_op.inputs[0] = gate.view_id;
    act_op.outputs[0] = out.view_id;
    act_op.attr.activation.kind = act_kind;
    act_op.attr.activation.clamp_limit = clamp_limit;
    if (!velri_blocks_emit_op_on(b, &act_op, compute_dev)) {
        return VELRI_TENSOR_NONE;
    }

    velri_tensor up_eff = up;
    if (clamp_limit > 0.0f) {
        up_eff = velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, compute_dev, up.dtype, up.rank,
                                           up.dims);
        if (!up_eff.valid) {
            return VELRI_TENSOR_NONE;
        }
        up_eff.is_seq_dynamic = dyn;
        velri_op_desc clamp_op = velri_blocks_init_op_desc(VELRI_OP_ACTIVATION, 1U, 1U);
        clamp_op.dynamic_seq = dyn;
        clamp_op.inputs[0] = up.view_id;
        clamp_op.outputs[0] = up_eff.view_id;
        clamp_op.attr.activation.kind = VELRI_ACT_IDENTITY;
        clamp_op.attr.activation.clamp_limit = clamp_limit;
        if (!velri_blocks_emit_op_on(b, &clamp_op, compute_dev)) {
            return VELRI_TENSOR_NONE;
        }
    }

    velri_op_desc mul_op = velri_blocks_init_op_desc(VELRI_OP_VEC_MUL, 2U, 1U);
    mul_op.dynamic_seq = dyn;
    mul_op.inputs[0] = out.view_id;
    mul_op.inputs[1] = up_eff.view_id;
    mul_op.outputs[0] = out.view_id;
    return velri_blocks_emit_op_on(b, &mul_op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_gated_mlp_act(velri_builder *b, velri_tensor gate, velri_tensor up,
                                   velri_act_kind act_kind, float clamp_limit) {
    return emit_gated_mlp_act(b, gate, up, act_kind, clamp_limit, false);
}

velri_tensor velri_b_gated_mlp_act_inplace(velri_builder *b, velri_tensor gate, velri_tensor up,
                                           velri_act_kind act_kind, float clamp_limit) {
    return emit_gated_mlp_act(b, gate, up, act_kind, clamp_limit, true);
}

static velri_tensor emit_add(velri_builder *b, velri_tensor a, velri_tensor b_in, bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!a.valid || !b_in.valid || !same_shape(&a, &b_in)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, a, inplace, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    bool dyn = a.is_seq_dynamic || b_in.is_seq_dynamic;
    out.is_seq_dynamic = dyn;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_VEC_AXPBY, 2U, 1U);
    op.dynamic_seq = dyn;
    op.inputs[0] = a.view_id;
    op.inputs[1] = b_in.view_id;
    op.outputs[0] = out.view_id;
    op.attr.axpby.alpha = 1.0f;
    op.attr.axpby.beta = 1.0f;

    return velri_blocks_emit_op_on(b, &op, compute_dev) ? out : VELRI_TENSOR_NONE;
}

velri_tensor velri_b_add(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_add(b, a, b_in, false);
}

velri_tensor velri_b_add_inplace(velri_builder *b, velri_tensor a, velri_tensor b_in) {
    return emit_add(b, a, b_in, true);
}

velri_tensor velri_b_scale_inplace(velri_builder *b, velri_tensor x, float scale) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_device_id compute_dev = 0U;
    velri_tensor out = VELRI_TENSOR_NONE;
    if (!alloc_or_reuse_out(b, x, true, &compute_dev, &out)) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = x.is_seq_dynamic;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_VEC_AXPBY, 1U, 1U);
    op.dynamic_seq = x.is_seq_dynamic;
    op.inputs[0] = x.view_id;
    op.outputs[0] = out.view_id;
    op.attr.axpby.alpha = scale;
    op.attr.axpby.beta = 0.0f;

    return velri_blocks_emit_op_on(b, &op, compute_dev) ? out : VELRI_TENSOR_NONE;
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
        velri_blocks_init_op_desc(VELRI_OP_BATCHED_MATMUL, bias_or_none.valid ? 3U : 2U, 1U);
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
        velri_blocks_alloc_tensor(b, VELRI_STORAGE_SCRATCH, x.device_id, x.dtype, 2U, out_dims);
    if (!out.valid) {
        return VELRI_TENSOR_NONE;
    }
    out.is_seq_dynamic = false;

    velri_op_desc op = velri_blocks_init_op_desc(VELRI_OP_SLICE_READ, 1U, 1U);
    op.dynamic_seq = true;
    op.inputs[0] = x.view_id;
    op.outputs[0] = out.view_id;
    op.attr.slice_read.row_offset = 0U;
    op.attr.slice_read.from_end = true;

    return velri_blocks_emit_op_on(b, &op, x.device_id) ? out : VELRI_TENSOR_NONE;
}
