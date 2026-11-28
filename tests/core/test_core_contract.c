#include "minimal_matops_backend.h"
#include "mock_async_backend.h"
#include "os.h"
#include "reference.h"
#include "velri_lib/velri_lib.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Core Runtime & Backend Contract Test Suite:
 *   1. TensorView/subview bounds, aliasing/mutation rejection, host alignment validation.
 *   2. SwiGLU MLP graph with plan-level shared WEIGHTs, scratch reuse, and 2 concurrent slots.
 *   3. No silent CPU fallback when a chosen device rejects an op.
 *   4. Cross-backend RAM transfer bus + read-only dedup + RMW & partial-view coherence (A1, B8).
 *   5. Shared WEIGHT uploads once across slots (B1) & resident STATE without per-step download (B3).
 *   6. Refcounted ctx/plan lifetimes outlived by slot (B6) & graph growth > 32 storages (A8).
 *   7. Pre-accept rejection (incl. bad RoPE pos_offset_override [A4]), post/partial-accept drain,
 *      and cancellation.
 *   8. Hybrid CPU <-> Vulkan graph with batched Vulkan command buffers.
 */

#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                     \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

#define CHECK_OK(expr, msg)                                                                       \
    do {                                                                                          \
        velri_status _st = (expr);                                                                \
        if (_st != VELRI_OK) {                                                                    \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg),          \
                    (int)_st);                                                                    \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

static velri_storage_id add_f32_storage(velri_graph *g, velri_storage_kind kind, size_t elems,
                                        velri_device_id dev) {
    velri_storage_desc d = {
        .kind = kind,
        .dtype = VELRI_DTYPE_F32,
        .byte_size = elems * sizeof(float),
        .align = 64U,
        .device_id = dev,
    };
    velri_storage_id id = 0U;
    CHECK_OK(velri_graph_add_storage(g, &d, &id), "add_storage");
    return id;
}

static velri_view_id add_2d_view(velri_graph *g, velri_storage_id sid, size_t r, size_t c) {
    size_t dims[2] = {r, c};
    velri_tensor_view v;
    CHECK_OK(velri_tensor_view_contiguous(sid, VELRI_DTYPE_F32, 2U, dims, 0U, &v), "view2d");
    velri_view_id vid = 0U;
    CHECK_OK(velri_graph_add_view(g, &v, &vid), "add_view2d");
    return vid;
}

static velri_view_id add_1d_view_off(velri_graph *g, velri_storage_id sid, size_t n,
                                     size_t byte_off) {
    size_t dims[1] = {n};
    velri_tensor_view v;
    CHECK_OK(velri_tensor_view_contiguous(sid, VELRI_DTYPE_F32, 1U, dims, byte_off, &v), "view1d");
    velri_view_id vid = 0U;
    CHECK_OK(velri_graph_add_view(g, &v, &vid), "add_view1d");
    return vid;
}

static velri_view_id add_1d_view(velri_graph *g, velri_storage_id sid, size_t n) {
    return add_1d_view_off(g, sid, n, 0U);
}

static velri_view_id add_i8_matrix(velri_graph *g, velri_storage_kind kind, velri_device_id dev,
                                   size_t rows, size_t cols, velri_storage_id *sid) {
    velri_storage_desc storage = {
        .kind = kind, .dtype = VELRI_DTYPE_I8, .byte_size = rows * cols, .align = 64U, .device_id = dev,
    };
    CHECK_OK(velri_graph_add_storage(g, &storage, sid), "i8 matrix storage");
    const size_t dims[2] = {rows, cols};
    velri_tensor_view view;
    velri_view_id id;
    CHECK_OK(velri_tensor_view_contiguous(*sid, VELRI_DTYPE_I8, 2, dims, 0, &view), "i8 matrix");
    CHECK_OK(velri_graph_add_view(g, &view, &id), "add i8 matrix");
    return id;
}

/* Minimal self-contained non-host row-major W8A8 backend for heterogeneous transfer tests. */
typedef struct { uint8_t *bytes; size_t size; } remote_w8a8_buf;
struct remote_w8a8_dev { uint32_t idx; };

static velri_status rw8_enum(uint32_t *n) { *n = 1U; return VELRI_OK; }
static velri_status rw8_open(uint32_t idx, const velri_backend_option *opts, uint32_t nopts,
                             velri_backend_device **out) {
    (void)opts; (void)nopts;
    if (idx != 0U || !out) return VELRI_ERR_NOT_FOUND;
    struct remote_w8a8_dev *d = calloc(1U, sizeof(*d));
    if (!d) return VELRI_ERR_NOMEM;
    *out = (velri_backend_device *)d;
    return VELRI_OK;
}
static velri_status rw8_caps(const velri_backend_device *dev, velri_device_caps *caps) {
    (void)dev;
    memset(caps, 0, sizeof(*caps));
    snprintf(caps->backend_name, sizeof(caps->backend_name), "%s", "remote_linear");
    snprintf(caps->device_name, sizeof(caps->device_name), "%s", "Remote W8A8 Linear");
    caps->is_host_memory = false;
    caps->is_uma = false;
    caps->min_align_bytes = 64U;
    return VELRI_OK;
}
static void rw8_close(velri_backend_device *dev) { free(dev); }
static velri_status rw8_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                              velri_arena_kind arena, void **out) {
    (void)dev; (void)arena;
    remote_w8a8_buf *b = calloc(1U, sizeof(*b));
    if (!b) return VELRI_ERR_NOMEM;
    size_t eff = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + eff - 1U) & ~(eff - 1U)) : eff;
    b->bytes = (uint8_t *)velri_os_aligned_alloc(eff, sz);
    if (!b->bytes) { free(b); return VELRI_ERR_NOMEM; }
    memset(b->bytes, 0, sz);
    b->size = sz;
    *out = b;
    return VELRI_OK;
}
static void rw8_free(velri_backend_device *dev, void *h) {
    (void)dev;
    remote_w8a8_buf *b = (remote_w8a8_buf *)h;
    if (!b) return;
    velri_os_aligned_free(b->bytes);
    free(b);
}
static velri_status rw8_to_ram(velri_backend_device *dev, void *dst,
                               const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    const remote_w8a8_buf *b = (const remote_w8a8_buf *)src->mem_handle;
    if (bytes) memcpy(dst, b->bytes + src->byte_offset, bytes);
    return VELRI_OK;
}
static velri_status rw8_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                 const void *src, size_t bytes) {
    (void)dev;
    remote_w8a8_buf *b = (remote_w8a8_buf *)dst->mem_handle;
    if (bytes) memcpy(b->bytes + dst->byte_offset, src, bytes);
    return VELRI_OK;
}
static velri_status rw8_zero(velri_backend_device *dev, void *h, size_t bytes) {
    (void)dev;
    remote_w8a8_buf *b = (remote_w8a8_buf *)h;
    if (bytes) memset(b->bytes, 0, bytes);
    return VELRI_OK;
}
static velri_status rw8_query(const velri_backend_device *dev, const velri_resolved_op *op) {
    (void)dev;
    return (op->kind == VELRI_OP_LINEAR && op->inputs[0].dtype == VELRI_DTYPE_I8 &&
            op->inputs[1].dtype == VELRI_DTYPE_I8)
               ? VELRI_OK
               : VELRI_ERR_UNSUPPORTED;
}
static velri_status rw8_submit(velri_backend_device *dev, const velri_submit_item *item,
                               velri_completion **out_comp) {
    (void)dev;
    if (out_comp) *out_comp = nullptr;
    const remote_w8a8_buf *bx = (const remote_w8a8_buf *)item->inputs[0].mem_handle;
    const remote_w8a8_buf *bw = (const remote_w8a8_buf *)item->inputs[1].mem_handle;
    const remote_w8a8_buf *bxs = (const remote_w8a8_buf *)item->inputs[3].mem_handle;
    const remote_w8a8_buf *bws = (const remote_w8a8_buf *)item->inputs[4].mem_handle;
    remote_w8a8_buf *by = (remote_w8a8_buf *)item->outputs[0].mem_handle;
    const int8_t *x = (const int8_t *)(bx->bytes + item->inputs[0].byte_offset);
    const int8_t *w = (const int8_t *)(bw->bytes + item->inputs[1].byte_offset);
    const float *xs = (const float *)(bxs->bytes + item->inputs[3].byte_offset);
    const float *ws = (const float *)(bws->bytes + item->inputs[4].byte_offset);
    float *y = (float *)(by->bytes + item->outputs[0].byte_offset);
    const size_t rows = item->op->inputs[0].dims[0], k = item->op->inputs[0].dims[1];
    const size_t m = item->op->inputs[1].dims[0];
    const size_t xstr = item->op->inputs[0].strides[0], wstr = item->op->inputs[1].strides[0];
    const size_t ystr = item->op->outputs[0].strides[0];
    for (size_t r = 0U; r < rows; ++r) {
        for (size_t c = 0U; c < m; ++c) {
            int32_t dot = 0;
            for (size_t i = 0U; i < k; ++i) dot += (int32_t)x[r * xstr + i] * (int32_t)w[c * wstr + i];
            y[r * ystr + c] = (float)dot * xs[r] * ws[c];
        }
    }
    return VELRI_OK;
}
static const velri_backend_vtable g_remote_w8a8_vt = {
    .name = "remote_linear",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = rw8_enum,
    .open_device = rw8_open,
    .query_caps = rw8_caps,
    .close_device = rw8_close,
    .alloc = rw8_alloc,
    .free = rw8_free,
    .copy_to_ram = rw8_to_ram,
    .copy_from_ram = rw8_from_ram,
    .zero_mem = rw8_zero,
    .query_operation = rw8_query,
    .submit = rw8_submit,
};

static void test_w8a8_shared_with_remote(velri_context *ctx, velri_device_id cpu,
                                         velri_device_id remote) {
    enum { m = 3, k = 5 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "heterogeneous W8A8 graph");
    velri_storage_id sx, sw;
    velri_view_id vx = add_i8_matrix(g, VELRI_STORAGE_INPUT, cpu, 1U, k, &sx);
    velri_view_id vw = add_i8_matrix(g, VELRI_STORAGE_WEIGHT, cpu, m, k, &sw);
    velri_storage_id sxs = add_f32_storage(g, VELRI_STORAGE_INPUT, 1U, cpu);
    velri_storage_id sws = add_f32_storage(g, VELRI_STORAGE_WEIGHT, m, cpu);
    velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, m, cpu);
    velri_storage_id sz = add_f32_storage(g, VELRI_STORAGE_OUTPUT, m, remote);
    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
        .inputs = {vx, vw, VELRI_INVALID_ID, add_1d_view(g, sxs, 1U), add_1d_view(g, sws, m)},
        .outputs = {add_2d_view(g, sy, 1U, m)}, .attr.linear.desc = velri_desc_w8a8_f32(),
    };
    CHECK_OK(velri_graph_add_op(g, &op, cpu, nullptr), "CPU W8A8 consumer");
    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan),
             "CPU-local W8A8 plan");
    CHECK(velri_plan_weight_is_packed(plan, sw), "CPU-local W8A8 weights can be packed");
    velri_plan_destroy(plan);
    op.outputs[0] = add_2d_view(g, sz, 1U, m);
    CHECK_OK(velri_graph_add_op(g, &op, remote, nullptr), "remote W8A8 consumer");
    CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan),
             "heterogeneous W8A8 plan");
    CHECK(!velri_plan_weight_is_packed(plan, sw), "remote consumer requires row-major weights");
    velri_memory_report report;
    CHECK_OK(velri_plan_memory_report(plan, &report), "heterogeneous W8A8 report");
    CHECK(report.num_ram_transfers == 4U, "remote operation receives both matrices and scales");

    int8_t x[k] = {2, -3, 5, 7, -11};
    int8_t w[m][k] = {{-128, -7, 6, 9, 11}, {4, 3, -2, 0, 127}, {3, -9, 0, 8, -1}};
    float xs = 0.5f, ws[m] = {1.0f, 0.25f, 2.0f}, y[m] = {0}, z[m] = {0};
    CHECK_OK(velri_plan_bind_weight_host(plan, sw, w, sizeof(w)), "shared row-major W");
    CHECK_OK(velri_plan_bind_weight_host(plan, sws, ws, sizeof(ws)), "shared scales");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "heterogeneous W8A8 slot");
    CHECK_OK(velri_slot_bind_host(slot, sx, x, sizeof(x)), "activation");
    CHECK_OK(velri_slot_bind_host(slot, sxs, &xs, sizeof(xs)), "activation scale");
    CHECK_OK(velri_slot_bind_host(slot, sy, y, sizeof(y)), "CPU result");
    CHECK_OK(velri_slot_bind_host(slot, sz, z, sizeof(z)), "remote result");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "heterogeneous W8A8 run");
    for (size_t c = 0; c < m; ++c) {
        int dot = 0;
        for (size_t i = 0; i < k; ++i) dot += (int)x[i] * w[c][i];
        CHECK(y[c] == (float)dot * xs * ws[c] && z[c] == y[c], "both devices read row-major W");
    }
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

/* ---- Test 1: TensorView/subview bounds, graph immutability, aliasing, alignment ---- */
static void test_validation_and_guards(velri_context *ctx, velri_device_id cpu_dev) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph_create");

    velri_storage_id s_in = add_f32_storage(g, VELRI_STORAGE_INPUT, 16U, cpu_dev);
    velri_storage_id s_wt = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 16U, cpu_dev);
    velri_storage_id s_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 16U, cpu_dev);
    velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, 16U, cpu_dev);

    /* Subview escaping base span must be rejected (B8). */
    size_t bdims[1] = {8U}, sdims[1] = {6U}, sstr[1] = {1U};
    velri_tensor_view base_v, sub_v;
    CHECK_OK(velri_tensor_view_contiguous(s_st, VELRI_DTYPE_F32, 1U, bdims, 0U, &base_v), "base");
    CHECK(velri_tensor_view_subview(&base_v, 1U, sdims, sstr, 16U, &sub_v) == VELRI_ERR_INVALID,
          "subview escaping base rejected");
    CHECK_OK(velri_tensor_view_subview(&base_v, 1U, sdims, sstr, 8U, &sub_v), "valid subview");

    /* Out-of-bounds view must be rejected cleanly. */
    size_t oob_dims[1] = {32U};
    velri_tensor_view oob_v;
    CHECK_OK(velri_tensor_view_contiguous(s_st, VELRI_DTYPE_F32, 1U, oob_dims, 0U, &oob_v), "oob");
    velri_view_id dummy = 0U;
    CHECK(velri_graph_add_view(g, &oob_v, &dummy) == VELRI_ERR_INVALID, "oob view rejected");

    /* Writing immutable WEIGHT or INPUT must be rejected (B8). */
    velri_view_id vin = add_1d_view(g, s_in, 16U);
    velri_view_id vwt = add_1d_view(g, s_wt, 16U);
    velri_view_id vout = add_1d_view(g, s_out, 16U);
    velri_op_desc bad_write_wt = {
        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vin}, .outputs = {vwt}, .attr.activation = {.kind = VELRI_ACT_SILU},
    };
    CHECK(velri_graph_add_op(g, &bad_write_wt, cpu_dev, nullptr) == VELRI_ERR_INVALID,
          "writing WEIGHT rejected");
    velri_op_desc bad_write_in = {
        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vwt}, .outputs = {vin}, .attr.activation = {.kind = VELRI_ACT_SILU},
    };
    CHECK(velri_graph_add_op(g, &bad_write_in, cpu_dev, nullptr) == VELRI_ERR_INVALID,
          "writing INPUT rejected");

    /* Shifted partial overlap between input and output must be rejected (A10). */
    velri_view_id vst0 = add_1d_view_off(g, s_st, 8U, 0U);
    velri_view_id vst1 = add_1d_view_off(g, s_st, 8U, 4U);
    velri_op_desc bad_overlap = {
        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vst0}, .outputs = {vst1}, .attr.activation = {.kind = VELRI_ACT_SILU},
    };
    CHECK(velri_graph_add_op(g, &bad_overlap, cpu_dev, nullptr) == VELRI_ERR_INVALID,
          "shifted partial overlap rejected");

    /* Unaligned host pointer binding must be rejected (A15). */
    velri_op_desc ok_op = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vin, vwt}, .outputs = {vout}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &ok_op, cpu_dev, nullptr), "ok_op");
    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare");
    alignas(16) uint8_t raw[128] = {0};
    CHECK(velri_plan_bind_weight_host(plan, s_wt, raw + 1U, 64U) == VELRI_ERR_INVALID,
          "unaligned weight ptr rejected");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "slot");
    CHECK(velri_slot_bind_host(slot, s_in, raw + 2U, 64U) == VELRI_ERR_INVALID,
          "unaligned slot host ptr rejected");
    CHECK(velri_slot_bind_host(slot, s_wt, raw, 64U) == VELRI_ERR_INVALID,
          "binding WEIGHT via slot_bind_host rejected");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    printf("  [PASS] TensorView/subview bounds, immutability, overlap, and alignment guards.\n");
}

/* ---- Test 2: SwiGLU MLP graph + plan-level shared weights + 2 concurrent slots ---- */
typedef struct {
    velri_slot *slot;
    velri_status st;
} slot_thread_args;

static void slot_runner_thread(void *arg) {
    slot_thread_args *a = (slot_thread_args *)arg;
    a->st = velri_slot_run(a->slot, nullptr, nullptr);
}

static void ref_swiglu_mlp_block(size_t rows, size_t d, size_t ff, float eps, const float *x,
                                 const float *norm_w, const float *w_gate, const float *w_up,
                                 const float *w_down, float *y_out) {
    float *xn = (float *)calloc(rows * d, sizeof(float));
    float *g = (float *)calloc(rows * ff, sizeof(float));
    float *u = (float *)calloc(rows * ff, sizeof(float));
    float *h = (float *)calloc(rows * ff, sizeof(float));
    float *down = (float *)calloc(rows * d, sizeof(float));
    velri_linear_desc f32_lin = velri_desc_f32();
    ref_rmsnorm(VELRI_DTYPE_F32, VELRI_DTYPE_F32, rows, d, eps, false, x, d, norm_w, xn, d);
    ref_linear_run(&f32_lin, rows, ff, d, xn, d, nullptr, w_gate, d, nullptr, nullptr, g, ff);
    ref_linear_run(&f32_lin, rows, ff, d, xn, d, nullptr, w_up, d, nullptr, nullptr, u, ff);
    ref_gated_mlp_f32(VELRI_ACT_SILU, rows * ff, 0.0f, g, u, h);
    ref_linear_run(&f32_lin, rows, d, ff, h, ff, nullptr, w_down, ff, nullptr, nullptr, down, d);
    ref_vec_axpby_f32(rows * d, 1.0f, x, 1.0f, down, y_out);
    free(xn); free(g); free(u); free(h); free(down);
}

static void test_standalone_mlp_two_concurrent_slots(velri_context *ctx, velri_device_id dev,
                                                     bool expect_replay) {
    const size_t rows = expect_replay ? 1U : 8U, d = 64U, ff = 128U;
    const float eps = 1e-5f;

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "mlp graph");
    velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, rows * d, dev);
    velri_storage_id s_nw = add_f32_storage(g, VELRI_STORAGE_WEIGHT, d, dev);
    velri_storage_id s_wg = add_f32_storage(g, VELRI_STORAGE_WEIGHT, ff * d, dev);
    velri_storage_id s_wu = add_f32_storage(g, VELRI_STORAGE_WEIGHT, ff * d, dev);
    velri_storage_id s_wd = add_f32_storage(g, VELRI_STORAGE_WEIGHT, d * ff, dev);
    velri_storage_id s_xn = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * d, dev);
    velri_storage_id s_g = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * ff, dev);
    velri_storage_id s_u = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * ff, dev);
    velri_storage_id s_h = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * ff, dev);
    velri_storage_id s_dn = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * d, dev);
    velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * d, dev);

    velri_view_id vx = add_2d_view(g, s_x, rows, d);
    velri_view_id vnw = add_1d_view(g, s_nw, d);
    velri_view_id vwg = add_2d_view(g, s_wg, ff, d);
    velri_view_id vwu = add_2d_view(g, s_wu, ff, d);
    velri_view_id vwd = add_2d_view(g, s_wd, d, ff);
    velri_view_id vxn = add_2d_view(g, s_xn, rows, d);
    velri_view_id vg = add_2d_view(g, s_g, rows, ff);
    velri_view_id vu = add_2d_view(g, s_u, rows, ff);
    velri_view_id vh = add_2d_view(g, s_h, rows, ff);
    velri_view_id vdn = add_2d_view(g, s_dn, rows, d);
    velri_view_id vy = add_2d_view(g, s_y, rows, d);

    velri_op_desc ops[7] = {
        {.kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vx, vnw}, .outputs = {vxn}, .attr.rmsnorm = {.eps = eps}},
        {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vxn, vwg}, .outputs = {vg}, .attr.linear.desc = velri_desc_f32()},
        {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vxn, vwu}, .outputs = {vu}, .attr.linear.desc = velri_desc_f32()},
        {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
         .inputs = {vg}, .outputs = {vg}, .attr.activation = {.kind = VELRI_ACT_SILU}},
        {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vg, vu}, .outputs = {vh}},
        {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vh, vwd}, .outputs = {vdn}, .attr.linear.desc = velri_desc_f32()},
        {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
         .inputs = {vx, vdn}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f}},
    };
    for (int i = 0; i < 7; ++i) CHECK_OK(velri_graph_add_op(g, &ops[i], dev, nullptr), "add");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare mlp");
    velri_memory_report rep;
    CHECK_OK(velri_plan_memory_report(plan, &rep), "report");
    CHECK(rep.devices[dev].scratch_packed_bytes < rep.devices[dev].scratch_unpacked_bytes,
          "scratch packer reuses memory");
    CHECK(rep.num_ram_transfers == 0U, "single-device 0 RAM transfers");

    uint64_t rng = 0x123456789ABCDEFULL;
    float *nw = (float *)calloc(d, sizeof(float));
    float *wg = (float *)calloc(ff * d, sizeof(float));
    float *wu = (float *)calloc(ff * d, sizeof(float));
    float *wd = (float *)calloc(d * ff, sizeof(float));
    float *x0 = (float *)calloc(rows * d, sizeof(float));
    float *x1 = (float *)calloc(rows * d, sizeof(float));
    float *y0 = (float *)calloc(rows * d, sizeof(float));
    float *y1 = (float *)calloc(rows * d, sizeof(float));
    float *ref0 = (float *)calloc(rows * d, sizeof(float));
    float *ref1 = (float *)calloc(rows * d, sizeof(float));

    for (size_t i = 0; i < d; ++i) nw[i] = velri_test_rand_f32(&rng, 0.5f, 1.5f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, wg, ff * d, &rng, 0.25f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, wu, ff * d, &rng, 0.25f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, wd, d * ff, &rng, 0.25f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, x0, rows * d, &rng, 1.0f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, x1, rows * d, &rng, 2.0f);
    ref_swiglu_mlp_block(rows, d, ff, eps, x0, nw, wg, wu, wd, ref0);
    ref_swiglu_mlp_block(rows, d, ff, eps, x1, nw, wg, wu, wd, ref1);

    /* Bind immutable weights ONCE on the plan (shared read-only across slots). */
    CHECK_OK(velri_plan_bind_weight_host(plan, s_nw, nw, d * sizeof(float)), "bind nw");
    CHECK_OK(velri_plan_bind_weight_host(plan, s_wg, wg, ff * d * sizeof(float)), "bind wg");
    CHECK_OK(velri_plan_bind_weight_host(plan, s_wu, wu, ff * d * sizeof(float)), "bind wu");
    CHECK_OK(velri_plan_bind_weight_host(plan, s_wd, wd, d * ff * sizeof(float)), "bind wd");

    velri_slot *slot0 = nullptr, *slot1 = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot0), "slot0");
    CHECK_OK(velri_slot_create(plan, &slot1), "slot1");
    CHECK_OK(velri_slot_bind_host(slot0, s_x, x0, rows * d * sizeof(float)), "x0");
    CHECK_OK(velri_slot_bind_host(slot1, s_x, x1, rows * d * sizeof(float)), "x1");

    for (int iter = 0; iter < 4; ++iter) {
        float *dst0 = (iter & 1) ? y1 : y0;
        float *dst1 = (iter & 1) ? y0 : y1;
        memset(dst0, 0, rows * d * sizeof(float));
        memset(dst1, 0, rows * d * sizeof(float));
        CHECK_OK(velri_slot_bind_host(slot0, s_y, dst0, rows * d * sizeof(float)), "rebind y0");
        CHECK_OK(velri_slot_bind_host(slot1, s_y, dst1, rows * d * sizeof(float)), "rebind y1");
        slot_thread_args a0 = {.slot = slot0, .st = VELRI_ERR_EXEC};
        slot_thread_args a1 = {.slot = slot1, .st = VELRI_ERR_EXEC};
        velri_os_thread *t0 = nullptr, *t1 = nullptr;
        CHECK(velri_os_thread_spawn(&t0, slot_runner_thread, &a0), "spawn t0");
        CHECK(velri_os_thread_spawn(&t1, slot_runner_thread, &a1), "spawn t1");
        velri_os_thread_join(t0);
        velri_os_thread_join(t1);
        CHECK_OK(a0.st, "slot0 run");
        CHECK_OK(a1.st, "slot1 run");
        CHECK(velri_slot_last_run_allocs(slot0) == 0U && velri_slot_last_run_allocs(slot1) == 0U,
              "0 B hot-path allocs");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ref0, dst0, rows, d, d) < 1e-4,
              "first slot writes its current host binding");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ref1, dst1, rows, d, d) < 1e-4,
              "second slot writes its current host binding");
        if (expect_replay) {
            CHECK(velri_slot_last_run_graph_replays(slot0) == 1U &&
                  velri_slot_last_run_graph_replays(slot1) == 1U, "both slots replayed");
        }
    }

    velri_slot_destroy(slot0);
    velri_slot_destroy(slot1);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(nw); free(wg); free(wu); free(wd);
    free(x0); free(x1); free(y0); free(y1); free(ref0); free(ref1);
    printf("  [PASS] SwiGLU MLP + plan-shared weights + scratch reuse + 2 concurrent slots.\n");
}

/* ---- Test 3: No silent CPU fallback ---- */
static void test_no_silent_cpu_fallback(velri_context *ctx, velri_device_id mock_dev) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "fallback g");
    velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, 64U, mock_dev);
    velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 64U, mock_dev);
    velri_op_desc op = {
        .kind = VELRI_OP_RMSNORM, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {add_2d_view(g, sx, 4U, 16U)}, .outputs = {add_2d_view(g, sy, 4U, 16U)},
        .attr.rmsnorm = {.eps = 1e-5f},
    };
    CHECK_OK(velri_graph_add_op(g, &op, mock_dev, nullptr), "add unsupported");
    velri_plan *plan = nullptr;
    velri_plan_options strict = {.allow_cpu_fallback = false};
    CHECK(velri_plan_prepare(ctx, g, &strict, &plan) == VELRI_ERR_UNSUPPORTED && !plan,
          "strict rejects without silent CPU fallback");
    velri_plan_options fb = {.allow_cpu_fallback = true};
    CHECK_OK(velri_plan_prepare(ctx, g, &fb, &plan), "explicit fallback succeeds");
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    printf("  [PASS] No silent CPU fallback (strict reject + explicit opt-in).\n");
}

/* ---- Test 4: Cross-device coherence (A1 RMW + partial-view write) & read-only dedup (B8) ---- */
static void test_cross_device_coherence_and_dedup(velri_context *ctx, velri_device_id cpu_dev,
                                                  velri_device_id mock_dev) {
    /* 4a. Read-only dedup: reading a cpu INPUT twice across 2 ops on mock_async emits 1 transfer. */
    {
        velri_mock_async_reset_ctrl();
        const size_t n = 32U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "dedup g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, cpu_dev);
        velri_storage_id s_t = add_f32_storage(g, VELRI_STORAGE_SCRATCH, n, mock_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, cpu_dev);
        velri_view_id vx = add_1d_view(g, s_x, n);
        velri_view_id vt = add_1d_view(g, s_t, n);
        velri_view_id vy = add_1d_view(g, s_y, n);

        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vt}, .attr.axpby = {.alpha = 2.0f, .beta = 0.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vt, vx}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f, .beta = 3.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, mock_dev, nullptr), "op0");
        CHECK_OK(velri_graph_add_op(g, &op1, mock_dev, nullptr), "op1");
        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep dedup");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "rep dedup");
        /* 1 transfer for s_x (cpu->mock, reused by op0 and op1!) + 1 writeback for s_y (mock->cpu). */
        CHECK(rep.num_ram_transfers == 2U, "read-only cross-device storage transferred once (B8)");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        float hx[32], hy[32];
        for (size_t i = 0; i < n; ++i) { hx[i] = (float)(i + 1U); hy[i] = 0.0f; }
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "x");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run dedup");
        for (size_t i = 0; i < n; ++i) {
            CHECK(fabsf(hy[i] - 5.0f * hx[i]) < 1e-5f, "dedup result = 2x + 3x");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 4b. A1 Partial-view write & in-place RMW across devices:
     *   - s_state lives on cpu_dev (size 32 floats).
     *   - Step 0 (cpu): fills full s_state[0..31] = x[0..31].
     *   - Step 1 (mock_async): updates ONLY upper half s_state[16..31] = 10 * s_state[16..31].
     *   - Step 2 (cpu): reads FULL s_state[0..31] into y[0..31].
     *   Lower half [0..15] MUST remain x[0..15] (untouched bytes preserved across RAM transfer!). */
    {
        const size_t n = 32U, half = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "a1 g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, cpu_dev);
        velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, cpu_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, cpu_dev);

        velri_view_id vx = add_1d_view(g, s_x, n);
        velri_view_id vst_all = add_1d_view(g, s_st, n);
        velri_view_id vst_hi = add_1d_view_off(g, s_st, half, half * sizeof(float));
        velri_view_id vy = add_1d_view(g, s_y, n);

        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vst_all}, .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vst_hi}, .outputs = {vst_hi}, .attr.axpby = {.alpha = 10.0f, .beta = 0.0f},
        };
        velri_op_desc op2 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vst_all}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, cpu_dev, nullptr), "cpu init");
        CHECK_OK(velri_graph_add_op(g, &op1, mock_dev, nullptr), "mock partial RMW");
        CHECK_OK(velri_graph_add_op(g, &op2, cpu_dev, nullptr), "cpu readback");

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep a1");
        CHECK_OK(velri_slot_create(plan, &slot), "slot a1");
        float hx[32], hst[32] = {0}, hy[32] = {0};
        for (size_t i = 0; i < n; ++i) hx[i] = (float)(i + 1U);
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "x");
        CHECK_OK(velri_slot_bind_host(slot, s_st, hst, sizeof(hst)), "st");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run a1");
        for (size_t i = 0; i < half; ++i) {
            CHECK(fabsf(hy[i] - hx[i]) < 1e-5f, "A1 lower half preserved");
            CHECK(fabsf(hy[half + i] - 10.0f * hx[half + i]) < 1e-5f, "A1 upper half updated");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }
    printf("  [PASS] Cross-device RMW + partial-view coherence (A1) & read-only dedup (B8).\n");
}

/* ---- Test 5: Shared WEIGHT uploads once (B1) & resident STATE across runs (B3) ---- */
static void test_shared_weights_and_resident_state(velri_context *ctx, velri_device_id mock_dev) {
    velri_mock_async_reset_ctrl();
    velri_mock_async_ctrl *ctrl = velri_mock_async_control();
    const size_t n = 16U;

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "b1b3 g");
    velri_storage_id s_w = add_f32_storage(g, VELRI_STORAGE_WEIGHT, n, mock_dev);
    velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, mock_dev);
    velri_view_id vw = add_1d_view(g, s_w, n);
    velri_view_id vst = add_1d_view(g, s_st, n);

    /* Each step: state = state + w (purely resident on mock_async, NO output download!) */
    velri_op_desc op = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vst, vw}, .outputs = {vst}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &op, mock_dev, nullptr), "add accum");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep b1b3");

    float hw[16], hs0[16] = {0}, hs1[16];
    for (size_t i = 0; i < n; ++i) {
        hw[i] = 2.0f;
        hs1[i] = 100.0f;
    }
    CHECK_OK(velri_plan_bind_weight_host(plan, s_w, hw, sizeof(hw)), "bind shared w");
    CHECK(atomic_load(&ctrl->total_uploads) == 1U, "B1 weight uploaded exactly once on plan");

    velri_slot *slot0 = nullptr, *slot1 = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot0), "slot0");
    CHECK_OK(velri_slot_create(plan, &slot1), "slot1");
    CHECK_OK(velri_slot_bind_host(slot0, s_st, hs0, sizeof(hs0)), "bind st0");
    CHECK_OK(velri_slot_bind_host(slot1, s_st, hs1, sizeof(hs1)), "bind st1");

    /* Run 3 steps on slot0 and 2 steps on slot1. */
    for (int i = 0; i < 3; ++i) CHECK_OK(velri_slot_run(slot0, nullptr, nullptr), "run s0");
    for (int i = 0; i < 2; ++i) CHECK_OK(velri_slot_run(slot1, nullptr, nullptr), "run s1");

    /* Uploads = 1 (plan weight) + 1 (slot0 initial state) + 1 (slot1 initial state) = 3.
     * Downloads = 0 (STATE stays resident on device across steps!). */
    CHECK(atomic_load(&ctrl->total_uploads) == 3U, "B1/B3 no redundant weight or state uploads");
    CHECK(atomic_load(&ctrl->total_downloads) == 0U, "B3 zero per-step STATE downloads");

    /* Explicit host sync retrieves exact accumulated state for each isolated slot. */
    CHECK_OK(velri_slot_sync_state_to_host(slot0, s_st), "sync s0");
    CHECK_OK(velri_slot_sync_state_to_host(slot1, s_st), "sync s1");
    CHECK(atomic_load(&ctrl->total_downloads) == 2U, "explicit sync performed 2 downloads");
    for (size_t i = 0; i < n; ++i) {
        CHECK(fabsf(hs0[i] - 6.0f) < 1e-5f, "slot0 state = 0 + 3*2");
        CHECK(fabsf(hs1[i] - 104.0f) < 1e-5f, "slot1 state = 100 + 2*2");
    }

    velri_slot_destroy(slot0);
    velri_slot_destroy(slot1);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    printf("  [PASS] Shared plan WEIGHT (B1) & resident STATE with explicit sync (B3).\n");
}

/* ---- Test 6: Refcounted ctx/plan lifetimes (B6) & graph growth > 32 storages (A8) ---- */
static void test_refcounted_lifetimes_and_graph_growth(void) {
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(nullptr, &ctx), "temp ctx");
    velri_device_id dev = 0U;
    if (velri_context_find_device(ctx, "cpu", 0U, &dev) != VELRI_OK) {
        CHECK_OK(velri_context_register_backend(ctx, velri_mock_async_backend_vtable()), "reg mock");
        CHECK_OK(velri_context_find_device(ctx, "mock_async", 0U, &dev), "find mock");
    }

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "growth g");

    /* Add 40 storages (crosses 16 and 32 realloc thresholds) and chain 38 ops (A8). */
    const size_t n = 16U;
    velri_storage_id s_in = add_f32_storage(g, VELRI_STORAGE_INPUT, n, dev);
    velri_view_id prev = add_1d_view(g, s_in, n);
    for (int i = 0; i < 38; ++i) {
        velri_storage_id s_tmp = add_f32_storage(g, VELRI_STORAGE_SCRATCH, n, dev);
        velri_view_id v_tmp = add_1d_view(g, s_tmp, n);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {prev}, .outputs = {v_tmp}, .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "chain op");
        prev = v_tmp;
    }
    velri_storage_id s_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, dev);
    velri_view_id v_out = add_1d_view(g, s_out, n);
    velri_op_desc final_op = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {prev}, .outputs = {v_out}, .attr.axpby = {.alpha = 2.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &final_op, dev, nullptr), "final op");

    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep growth");
    CHECK_OK(velri_slot_create(plan, &slot), "slot growth");
    velri_graph_destroy(g);

    /* Destroy ctx and plan BEFORE using and destroying slot (B6 refcount safety!). */
    velri_plan_destroy(plan);
    velri_context_destroy(ctx);

    float hx[16], hy[16] = {0};
    for (size_t i = 0; i < n; ++i) hx[i] = (float)(i + 1U);
    CHECK_OK(velri_slot_bind_host(slot, s_in, hx, sizeof(hx)), "bind x");
    CHECK_OK(velri_slot_bind_host(slot, s_out, hy, sizeof(hy)), "bind y");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run outlived slot");
    for (size_t i = 0; i < n; ++i) CHECK(fabsf(hy[i] - 2.0f * hx[i]) < 1e-5f, "outlived result");
    velri_slot_destroy(slot);
    printf("  [PASS] Refcounted ctx/plan lifetimes (B6) & graph realloc growth (A8).\n");
}

/* ---- Test 7: Errors (incl. RoPE runtime pos_offset [A4]), draining, cancellation ---- */
typedef struct {
    velri_cancel_token *tok;
    uint32_t delay_ms;
} delayed_cancel_args;

static void delayed_cancel_thread(void *arg) {
    delayed_cancel_args *a = (delayed_cancel_args *)arg;
    velri_os_sleep_ms(a->delay_ms);
    velri_cancel_request(a->tok);
}

static void test_errors_and_cancellation(velri_context *ctx, velri_device_id cpu_dev,
                                         bool has_cpu, velri_device_id mock_dev) {
    /* A4: Out-of-bounds runtime RoPE pos_offset_override rejected pre-accept (slot stays clean). */
    if (has_cpu) {
        velri_graph *rg = nullptr;
        CHECK_OK(velri_graph_create(&rg), "rope g");
        velri_storage_id sx = add_f32_storage(rg, VELRI_STORAGE_INPUT, 2U * 2U * 8U, cpu_dev);
        velri_storage_id sc = add_f32_storage(rg, VELRI_STORAGE_WEIGHT, 4U * 4U, cpu_dev);
        velri_storage_id ss = add_f32_storage(rg, VELRI_STORAGE_WEIGHT, 4U * 4U, cpu_dev);
        velri_storage_id sy = add_f32_storage(rg, VELRI_STORAGE_OUTPUT, 2U * 2U * 8U, cpu_dev);
        size_t d3[3] = {2U, 2U, 8U};
        velri_tensor_view vx_t, vy_t;
        CHECK_OK(velri_tensor_view_contiguous(sx, VELRI_DTYPE_F32, 3U, d3, 0U, &vx_t), "vx");
        CHECK_OK(velri_tensor_view_contiguous(sy, VELRI_DTYPE_F32, 3U, d3, 0U, &vy_t), "vy");
        velri_view_id vx = 0U, vy = 0U;
        CHECK_OK(velri_graph_add_view(rg, &vx_t, &vx), "add vx");
        CHECK_OK(velri_graph_add_view(rg, &vy_t, &vy), "add vy");
        velri_op_desc rop = {
            .kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {vx, add_1d_view(rg, sc, 16U), add_1d_view(rg, ss, 16U)},
            .outputs = {vy},
            .attr.rope = {.rotary_dim = 8U, .pos_offset = 0U, .mode = VELRI_ROPE_HALF},
        };
        CHECK_OK(velri_graph_add_op(rg, &rop, cpu_dev, nullptr), "add rop");
        velri_plan *rplan = nullptr;
        velri_slot *rslot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, rg, nullptr, &rplan), "prep rop");
        float buf[32] = {0};
        CHECK_OK(velri_plan_bind_weight_host(rplan, sc, buf, 16U * sizeof(float)), "sc");
        CHECK_OK(velri_plan_bind_weight_host(rplan, ss, buf, 16U * sizeof(float)), "ss");
        CHECK_OK(velri_slot_create(rplan, &rslot), "rslot");
        CHECK_OK(velri_slot_bind_host(rslot, sx, buf, 32U * sizeof(float)), "sx");
        CHECK_OK(velri_slot_bind_host(rslot, sy, buf, 32U * sizeof(float)), "sy");
        /* Table only holds 4 positions; pos_offset=3 + n_tokens=2 => needs 5 -> INVALID! */
        velri_step_params bad_p = {.pos_offset_override = 3U, .has_pos_offset = true};
        CHECK(velri_slot_run(rslot, &bad_p, nullptr) == VELRI_ERR_INVALID,
              "A4 OOB pos_offset_override rejected");
        CHECK(!velri_slot_needs_reset(rslot), "A4 pre-accept rejection leaves slot clean");
        velri_slot_destroy(rslot);
        velri_plan_destroy(rplan);
        velri_graph_destroy(rg);
    }

    const size_t n = 64U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "err g");
    velri_storage_id s_a = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mock_dev);
    velri_storage_id s_mid = add_f32_storage(g, VELRI_STORAGE_SCRATCH, n, mock_dev);
    velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mock_dev);
    velri_view_id va = add_1d_view(g, s_a, n);
    velri_view_id vm = add_1d_view(g, s_mid, n);
    velri_view_id vy = add_1d_view(g, s_y, n);

    velri_op_desc op0 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {va}, .outputs = {vm}, .attr.axpby = {.alpha = 2.0f, .beta = 0.0f},
    };
    velri_op_desc op1 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vm}, .outputs = {vy}, .attr.axpby = {.alpha = 3.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &op0, mock_dev, nullptr), "op0");
    CHECK_OK(velri_graph_add_op(g, &op1, mock_dev, nullptr), "op1");

    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep err");
    CHECK_OK(velri_slot_create(plan, &slot), "slot err");

    float ha[64], hy[64];
    for (size_t i = 0; i < n; ++i) { ha[i] = (float)(i + 1U); hy[i] = 0.0f; }
    CHECK_OK(velri_slot_bind_host(slot, s_a, ha, sizeof(ha)), "a");
    CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "y");

    velri_mock_async_ctrl *ctrl = velri_mock_async_control();

    /* Pre-accept rejection */
    velri_mock_async_reset_ctrl();
    atomic_store(&ctrl->fail_pre_accept, true);
    CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_EXEC, "pre-accept EXEC");
    CHECK(atomic_load(&ctrl->total_submitted) == 0U && !velri_slot_needs_reset(slot), "clean");

    /* Post-accept failure */
    velri_mock_async_reset_ctrl();
    atomic_store(&ctrl->delay_ms, 15U);
    atomic_store(&ctrl->fail_post_accept, true);
    CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_EXEC, "post-accept EXEC");
    CHECK(atomic_load(&ctrl->in_flight) == 0 && atomic_load(&ctrl->total_completed) == 1U, "drained");
    CHECK(velri_slot_needs_reset(slot) && velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_BUSY,
          "dirty refuses run");
    CHECK_OK(velri_slot_reset(slot), "reset");

    /* Partial-accept submit error */
    velri_mock_async_reset_ctrl();
    atomic_store(&ctrl->delay_ms, 15U);
    atomic_store(&ctrl->fail_partial_submit, true);
    CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_EXEC, "partial EXEC");
    CHECK(atomic_load(&ctrl->in_flight) == 0 && atomic_load(&ctrl->total_completed) == 1U, "drained");
    CHECK_OK(velri_slot_reset(slot), "reset 2");

    /* Pre-cancel */
    velri_mock_async_reset_ctrl();
    velri_cancel_token tok;
    velri_cancel_init(&tok);
    velri_cancel_request(&tok);
    CHECK(velri_slot_run(slot, nullptr, &tok) == VELRI_ERR_CANCELLED, "pre-cancel");
    CHECK(atomic_load(&ctrl->total_submitted) == 0U && !velri_slot_needs_reset(slot), "clean");

    /* Mid-flight cancel */
    velri_mock_async_reset_ctrl();
    atomic_store(&ctrl->delay_ms, 30U);
    velri_cancel_init(&tok);
    delayed_cancel_args ca = {.tok = &tok, .delay_ms = 10U};
    velri_os_thread *ct = nullptr;
    CHECK(velri_os_thread_spawn(&ct, delayed_cancel_thread, &ca), "spawn cancel");
    CHECK(velri_slot_run(slot, nullptr, &tok) == VELRI_ERR_CANCELLED, "mid-flight cancel");
    velri_os_thread_join(ct);
    CHECK(atomic_load(&ctrl->total_submitted) == 1U && atomic_load(&ctrl->in_flight) == 0 &&
              atomic_load(&ctrl->total_completed) == 1U && velri_slot_needs_reset(slot),
          "drained op0, skipped op1");
    CHECK_OK(velri_slot_reset(slot), "reset 3");

    /* Clean run after reset */
    velri_mock_async_reset_ctrl();
    velri_cancel_init(&tok);
    CHECK_OK(velri_slot_run(slot, nullptr, &tok), "clean run");
    for (size_t i = 0; i < n; ++i) CHECK(fabsf(hy[i] - 6.0f * ha[i]) < 1e-5f, "result");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    printf("  [PASS] RoPE override bounds (A4), pre/post/partial errors, and cancellation.\n");
}

/* ---- Test 8: Hybrid CPU <-> Vulkan graph + multi-op Vulkan command batching ---- */
static void test_hybrid_cpu_vulkan(velri_context *ctx, velri_device_id cpu_dev) {
    velri_device_id vk_dev = 0U;
    if (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) != VELRI_OK) {
        printf("  [SKIP] Hybrid CPU <-> Vulkan test (no Vulkan 1.3 GPU available).\n");
        return;
    }

    const size_t rows = 4U, k = 64U, m = 32U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "vk hybrid g");
    velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, rows * k, cpu_dev);
    velri_storage_id s_w = add_f32_storage(g, VELRI_STORAGE_WEIGHT, m * k, vk_dev);
    velri_storage_id s_n = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * k, cpu_dev);
    velri_storage_id s_l = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * m, vk_dev);
    velri_storage_id s_a = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * m, vk_dev);
    velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * m, cpu_dev);

    velri_view_id vx = add_2d_view(g, s_x, rows, k);
    velri_view_id vw = add_2d_view(g, s_w, m, k);
    velri_view_id vn = add_2d_view(g, s_n, rows, k);
    velri_view_id vl = add_2d_view(g, s_l, rows, m);
    velri_view_id va = add_2d_view(g, s_a, rows, m);
    velri_view_id vy = add_2d_view(g, s_y, rows, m);

    /* CPU RMSNorm -> [Vulkan Linear + Vulkan SiLU batched in 1 cmdbuf!] -> CPU Softmax */
    velri_op_desc op0 = {
        .kind = VELRI_OP_RMSNORM, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vx}, .outputs = {vn}, .attr.rmsnorm = {.eps = 1e-5f},
    };
    velri_op_desc op1 = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vn, vw}, .outputs = {vl}, .attr.linear.desc = velri_desc_f32(),
    };
    velri_op_desc op2 = {
        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vl}, .outputs = {va}, .attr.activation = {.kind = VELRI_ACT_SILU},
    };
    velri_op_desc op3 = {
        .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {va}, .outputs = {vy},
    };
    CHECK_OK(velri_graph_add_op(g, &op0, cpu_dev, nullptr), "cpu rmsnorm");
    CHECK_OK(velri_graph_add_op(g, &op1, vk_dev, nullptr), "vk linear");
    CHECK_OK(velri_graph_add_op(g, &op2, vk_dev, nullptr), "vk silu");
    CHECK_OK(velri_graph_add_op(g, &op3, cpu_dev, nullptr), "cpu softmax");

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare cpu+vk");
    velri_memory_report rep;
    CHECK_OK(velri_plan_memory_report(plan, &rep), "report cpu+vk");
    CHECK(rep.num_ram_transfers == 2U, "expected 2 RAM transfers (cpu->vk and vk->cpu)");

    float *hx = (float *)calloc(rows * k, sizeof(float));
    float *hw = (float *)calloc(m * k, sizeof(float));
    float *hy = (float *)calloc(rows * m, sizeof(float));
    float *t0 = (float *)calloc(rows * k, sizeof(float));
    float *t1 = (float *)calloc(rows * m, sizeof(float));
    float *t2 = (float *)calloc(rows * m, sizeof(float));
    float *href = (float *)calloc(rows * m, sizeof(float));

    uint64_t rng = 0xDEADBEEF1234ULL;
    velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * k, &rng, 1.5f);
    velri_test_fill_dtype(VELRI_DTYPE_F32, hw, m * k, &rng, 0.3f);
    velri_linear_desc ld = velri_desc_f32();
    ref_rmsnorm(VELRI_DTYPE_F32, VELRI_DTYPE_F32, rows, k, 1e-5f, false, hx, k, nullptr, t0, k);
    ref_linear_run(&ld, rows, m, k, t0, k, nullptr, hw, k, nullptr, nullptr, t1, m);
    ref_activation_f32(VELRI_ACT_SILU, rows * m, t1, t2);
    ref_softmax_f32(rows, m, t2, m, href, m);

    CHECK_OK(velri_plan_bind_weight_host(plan, s_w, hw, m * k * sizeof(float)), "bind hw");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "slot");
    CHECK_OK(velri_slot_bind_host(slot, s_x, hx, rows * k * sizeof(float)), "hx");
    CHECK_OK(velri_slot_bind_host(slot, s_y, hy, rows * m * sizeof(float)), "hy");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run cpu+vk");
    CHECK(velri_slot_last_run_allocs(slot) == 0U, "0 hot-path allocs on Vulkan");

    double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, rows, m, m);
    CHECK(err < 1e-4, "hybrid CPU <-> batched Vulkan matches reference");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(hx); free(hw); free(hy); free(t0); free(t1); free(t2); free(href);
    printf("  [PASS] Hybrid CPU <-> batched Vulkan graph (max_err=%.2e).\n", err);
}

/* ---- Test 9: Dual-Plan Shared WEIGHT Slabs & Shared STATE Arenas (0 Duplication) ---- */
static void test_shared_weights_and_shared_state_dual_plan(velri_context *ctx,
                                                           velri_device_id cpu_dev,
                                                           velri_device_id mock_dev) {
    const size_t n = 32U;
    velri_graph *g_dec = nullptr, *g_pre = nullptr, *g_bad = nullptr;
    CHECK_OK(velri_graph_create(&g_dec), "dual g_dec");
    CHECK_OK(velri_graph_create(&g_pre), "dual g_pre");
    CHECK_OK(velri_graph_create(&g_bad), "dual g_bad");

    /* Both plans store WEIGHT and STATE on non-host `mock_dev`, but execute ops on different
     * compute devices (`decode` on `cpu_dev`, `prefill` on `mock_dev`), exercising BOTH
     * shared non-host weight slabs and shared resident state arenas across heterogeneous plans! */
    velri_storage_id d_x = add_f32_storage(g_dec, VELRI_STORAGE_INPUT, n, cpu_dev);
    velri_storage_id d_w = add_f32_storage(g_dec, VELRI_STORAGE_WEIGHT, n, mock_dev);
    velri_storage_id d_s = add_f32_storage(g_dec, VELRI_STORAGE_STATE, n, mock_dev);
    velri_storage_id d_tmp = add_f32_storage(g_dec, VELRI_STORAGE_SCRATCH, n, cpu_dev);
    velri_storage_id d_y = add_f32_storage(g_dec, VELRI_STORAGE_OUTPUT, n, cpu_dev);
    velri_view_id vd_x = add_1d_view(g_dec, d_x, n);
    velri_view_id vd_w = add_1d_view(g_dec, d_w, n);
    velri_view_id vd_s = add_1d_view(g_dec, d_s, n);
    velri_view_id vd_tmp = add_1d_view(g_dec, d_tmp, n);
    velri_view_id vd_y = add_1d_view(g_dec, d_y, n);
    /* Decode: tmp = x * w; s = s + tmp; y = s */
    velri_op_desc d_op0 = {
        .kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vd_x, vd_w}, .outputs = {vd_tmp},
    };
    velri_op_desc d_op1 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vd_s, vd_tmp}, .outputs = {vd_s}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
    };
    velri_op_desc d_op2 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vd_s}, .outputs = {vd_y}, .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g_dec, &d_op0, cpu_dev, nullptr), "d_op0");
    CHECK_OK(velri_graph_add_op(g_dec, &d_op1, cpu_dev, nullptr), "d_op1");
    CHECK_OK(velri_graph_add_op(g_dec, &d_op2, cpu_dev, nullptr), "d_op2");

    /* Prefill has extra scratch storages (shifting raw storage IDs!) and runs on `mock_dev`. */
    velri_storage_id p_pad = add_f32_storage(g_pre, VELRI_STORAGE_SCRATCH, n * 2U, mock_dev);
    (void)p_pad;
    velri_storage_id p_x = add_f32_storage(g_pre, VELRI_STORAGE_INPUT, n, mock_dev);
    velri_storage_id p_w = add_f32_storage(g_pre, VELRI_STORAGE_WEIGHT, n, mock_dev);
    velri_storage_id p_s = add_f32_storage(g_pre, VELRI_STORAGE_STATE, n, mock_dev);
    velri_storage_id p_tmp = add_f32_storage(g_pre, VELRI_STORAGE_SCRATCH, n, mock_dev);
    velri_storage_id p_y = add_f32_storage(g_pre, VELRI_STORAGE_OUTPUT, n, mock_dev);
    velri_view_id vp_x = add_1d_view(g_pre, p_x, n);
    velri_view_id vp_w = add_1d_view(g_pre, p_w, n);
    velri_view_id vp_s = add_1d_view(g_pre, p_s, n);
    velri_view_id vp_tmp = add_1d_view(g_pre, p_tmp, n);
    velri_view_id vp_y = add_1d_view(g_pre, p_y, n);
    /* Prefill: tmp = 2*x + w; s = s + tmp; y = s */
    velri_op_desc p_op0 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vp_x, vp_w}, .outputs = {vp_tmp}, .attr.axpby = {.alpha = 2.0f, .beta = 1.0f},
    };
    velri_op_desc p_op1 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vp_s, vp_tmp}, .outputs = {vp_s}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
    };
    velri_op_desc p_op2 = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vp_s}, .outputs = {vp_y}, .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g_pre, &p_op0, mock_dev, nullptr), "p_op0");
    CHECK_OK(velri_graph_add_op(g_pre, &p_op1, mock_dev, nullptr), "p_op1");
    CHECK_OK(velri_graph_add_op(g_pre, &p_op2, mock_dev, nullptr), "p_op2");

    /* Mismatched graph (different weight size) must fail `share_weights_from`. */
    velri_storage_id b_w = add_f32_storage(g_bad, VELRI_STORAGE_WEIGHT, n * 2U, mock_dev);
    velri_storage_id b_y = add_f32_storage(g_bad, VELRI_STORAGE_OUTPUT, n * 2U, mock_dev);
    velri_op_desc b_op = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {add_1d_view(g_bad, b_w, n * 2U)}, .outputs = {add_1d_view(g_bad, b_y, n * 2U)},
        .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g_bad, &b_op, mock_dev, nullptr), "b_op");

    velri_mock_async_reset_ctrl();
    velri_plan *dec_plan = nullptr, *pre_plan = nullptr, *bad_plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g_dec, nullptr, &dec_plan), "prep dec");
    uint64_t allocs_after_dec_plan = atomic_load(&velri_mock_async_control()->total_allocs);

    velri_plan_options share_opts = {.allow_cpu_fallback = false, .share_weights_from = dec_plan};
    CHECK_OK(velri_plan_prepare(ctx, g_pre, &share_opts, &pre_plan), "prep pre shared weights");
    uint64_t allocs_after_pre_plan = atomic_load(&velri_mock_async_control()->total_allocs);
    CHECK(allocs_after_pre_plan == allocs_after_dec_plan,
          "shared-weight prefill plan performs 0 duplicate weight slab allocs");

    CHECK(velri_plan_prepare(ctx, g_bad, &share_opts, &bad_plan) == VELRI_ERR_INVALID,
          "mismatched weight layout rejected");

    velri_memory_report dec_rep, pre_rep;
    CHECK_OK(velri_plan_memory_report(dec_plan, &dec_rep), "dec rep");
    CHECK_OK(velri_plan_memory_report(pre_plan, &pre_rep), "pre rep");
    CHECK(dec_rep.devices[mock_dev].weight_bytes == n * sizeof(float), "dec owns weights");
    CHECK(pre_rep.devices[mock_dev].weight_bytes == 0U, "pre reports 0 duplicate weight bytes");

    /* Bind weights ONCE on `dec_plan` -> visible in `pre_plan` immediately! */
    float hw[32], hx[32], hy_pre[32] = {0}, hy_dec[32] = {0};
    for (size_t i = 0; i < n; ++i) {
        hw[i] = 2.0f + (float)i * 0.25f;
        hx[i] = 1.0f + (float)i * 0.5f;
    }
    CHECK_OK(velri_plan_bind_weight_host(dec_plan, d_w, hw, sizeof(hw)), "bind weight once");

    velri_slot *dec_slot = nullptr, *pre_slot = nullptr;
    CHECK_OK(velri_slot_create(dec_plan, &dec_slot), "dec_slot");
    uint64_t allocs_after_dec_slot = atomic_load(&velri_mock_async_control()->total_allocs);
    CHECK_OK(velri_slot_create_shared_state(pre_plan, dec_slot, &pre_slot), "pre_slot shared state");
    uint64_t allocs_after_pre_slot = atomic_load(&velri_mock_async_control()->total_allocs);
    /* pre_slot allocates ONLY scratch + IO on mock_dev (2 arenas), NOT STATE (would be 3)! */
    CHECK(allocs_after_pre_slot - allocs_after_dec_slot == 2U,
          "shared-state prefill slot skips STATE allocation");

    /* Mismatched state layout (bad_plan without STATE) must fail shared-state slot creation. */
    CHECK_OK(velri_plan_prepare(ctx, g_bad, nullptr, &bad_plan), "prep bad standalone");
    velri_slot *bad_slot = nullptr;
    CHECK(velri_slot_create_shared_state(bad_plan, dec_slot, &bad_slot) == VELRI_ERR_INVALID,
          "mismatched STATE layout rejected");
    velri_plan_destroy(bad_plan);

    CHECK_OK(velri_slot_bind_host(pre_slot, p_x, hx, sizeof(hx)), "bind pre x");
    CHECK_OK(velri_slot_bind_host(pre_slot, p_y, hy_pre, sizeof(hy_pre)), "bind pre y");
    CHECK_OK(velri_slot_bind_host(dec_slot, d_x, hx, sizeof(hx)), "bind dec x");
    CHECK_OK(velri_slot_bind_host(dec_slot, d_y, hy_dec, sizeof(hy_dec)), "bind dec y");

    /* Run prefill -> mutates shared STATE: s = 2*x + w */
    CHECK_OK(velri_slot_run(pre_slot, nullptr, nullptr), "run pre_slot");
    CHECK(velri_slot_last_run_allocs(pre_slot) == 0U, "pre_slot 0 hot-path allocs");
    for (size_t i = 0; i < n; ++i) {
        float exp_pre = 2.0f * hx[i] + hw[i];
        CHECK(fabsf(hy_pre[i] - exp_pre) < 1e-5f, "pre_slot output exact");
    }

    /* Run decode -> reads shared STATE populated by prefill and adds x*w: s = (2*x + w) + x*w */
    CHECK_OK(velri_slot_run(dec_slot, nullptr, nullptr), "run dec_slot");
    CHECK(velri_slot_last_run_allocs(dec_slot) == 0U, "dec_slot 0 hot-path allocs");
    for (size_t i = 0; i < n; ++i) {
        float exp_dec = (2.0f * hx[i] + hw[i]) + hx[i] * hw[i];
        CHECK(fabsf(hy_dec[i] - exp_dec) < 1e-5f, "dec_slot saw shared STATE from pre_slot");
    }

    /* Arbitrary destruction order (owner destroyed BEFORE borrower!): refcounts keep memory live! */
    velri_slot_destroy(dec_slot);
    velri_plan_destroy(dec_plan);
    CHECK_OK(velri_slot_run(pre_slot, nullptr, nullptr), "pre_slot runs after owner destroyed");
    for (size_t i = 0; i < n; ++i) {
        float exp_after = 2.0f * (2.0f * hx[i] + hw[i]) + hx[i] * hw[i];
        CHECK(fabsf(hy_pre[i] - exp_after) < 1e-5f, "shared STATE & WEIGHT intact after owner drop");
    }

    /* Chained sharing (A -> B -> C), borrower bind_weight_host, shared-state needs_reset
     * propagation, dual host-bound STATE no-clobber, and alignment mismatch rejection. */
    {
        velri_plan *pA = nullptr, *pB = nullptr, *pC = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_dec, nullptr, &pA), "chain pA");
        velri_plan_options optB = {.share_weights_from = pA};
        CHECK_OK(velri_plan_prepare(ctx, g_pre, &optB, &pB), "chain pB");
        velri_plan_options optC = {.share_weights_from = pB};
        CHECK_OK(velri_plan_prepare(ctx, g_pre, &optC, &pC), "chain pC");

        /* Bind weight directly via borrower `pC` -> forwards cleanly to root owner `pA`! */
        CHECK_OK(velri_plan_bind_weight_host(pC, p_w, hw, sizeof(hw)), "bind via borrower pC");

        velri_slot *sA = nullptr, *sB = nullptr, *sC = nullptr;
        CHECK_OK(velri_slot_create(pA, &sA), "chain sA");
        CHECK_OK(velri_slot_create_shared_state(pB, sA, &sB), "chain sB");
        CHECK_OK(velri_slot_create_shared_state(pC, sB, &sC), "chain sC");

        float stale_state[32];
        for (size_t i = 0; i < n; ++i) stale_state[i] = 999.0f;
        CHECK_OK(velri_slot_bind_host(sB, p_x, hx, sizeof(hx)), "sB x");
        CHECK_OK(velri_slot_bind_host(sB, p_y, hy_pre, sizeof(hy_pre)), "sB y");
        CHECK_OK(velri_slot_bind_host(sC, p_x, hx, sizeof(hx)), "sC x");
        CHECK_OK(velri_slot_bind_host(sC, p_y, hy_dec, sizeof(hy_dec)), "sC y");
        CHECK_OK(velri_slot_bind_host(sA, d_x, hx, sizeof(hx)), "sA x");
        CHECK_OK(velri_slot_bind_host(sA, d_y, hy_dec, sizeof(hy_dec)), "sA y");

        /* Run sB (populates shared STATE), then bind stale host buffer on sC & run sC:
         * sC MUST NOT clobber live shared STATE with `stale_state`! */
        CHECK_OK(velri_slot_run(sB, nullptr, nullptr), "sB run");
        CHECK_OK(velri_slot_bind_host(sC, p_s, stale_state, sizeof(stale_state)), "sC bind stale");
        CHECK_OK(velri_slot_run(sC, nullptr, nullptr), "sC run no-clobber");
        for (size_t i = 0; i < n; ++i) {
            float exp2 = 2.0f * (2.0f * hx[i] + hw[i]);
            CHECK(fabsf(hy_dec[i] - exp2) < 1e-5f, "shared STATE not clobbered by peer bind");
        }

        /* Post-accept failure on sB propagates `needs_reset` to sA and sC via state_group! */
        velri_mock_async_reset_ctrl();
        atomic_store(&velri_mock_async_control()->fail_post_accept, true);
        CHECK(velri_slot_run(sB, nullptr, nullptr) == VELRI_ERR_EXEC, "sB post-accept fail");
        CHECK(velri_slot_needs_reset(sB) && velri_slot_needs_reset(sA) && velri_slot_needs_reset(sC),
              "shared state_group propagates needs_reset to all peers");
        CHECK(velri_slot_run(sA, nullptr, nullptr) == VELRI_ERR_BUSY, "peer sA refuses run");

        /* Reset sA (zeroes STATE once) + reset sB & sC (skip redundant STATE zeroing). */
        velri_mock_async_reset_ctrl();
        CHECK_OK(velri_slot_reset(sA), "reset sA");
        CHECK_OK(velri_slot_reset(sB), "reset sB");
        CHECK_OK(velri_slot_reset(sC), "reset sC");
        CHECK(!velri_slot_needs_reset(sA) && !velri_slot_needs_reset(sB) && !velri_slot_needs_reset(sC),
              "all peers clean after reset");

        velri_slot_destroy(sA);
        velri_slot_destroy(sB);
        velri_slot_destroy(sC);
        velri_plan_destroy(pA);
        velri_plan_destroy(pB);
        velri_plan_destroy(pC);
    }

    /* Alignment mismatch rejection (owner align=64, borrower align=256) + host-memory weight sharing. */
    {
        velri_graph *g_hi = nullptr, *g_cpu1 = nullptr, *g_cpu2 = nullptr;
        CHECK_OK(velri_graph_create(&g_hi), "g_hi");
        velri_storage_desc sw_hi = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                                    .byte_size = n * sizeof(float), .align = 256U, .device_id = mock_dev};
        velri_storage_desc ss_hi = {.kind = VELRI_STORAGE_STATE, .dtype = VELRI_DTYPE_F32,
                                    .byte_size = n * sizeof(float), .align = 256U, .device_id = mock_dev};
        velri_storage_id hi_w = 0U, hi_s = 0U;
        CHECK_OK(velri_graph_add_storage(g_hi, &sw_hi, &hi_w), "hi_w");
        CHECK_OK(velri_graph_add_storage(g_hi, &ss_hi, &hi_s), "hi_s");
        velri_storage_id hi_y = add_f32_storage(g_hi, VELRI_STORAGE_OUTPUT, n, mock_dev);
        velri_op_desc hi_op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_hi, hi_w, n), add_1d_view(g_hi, hi_s, n)},
            .outputs = {add_1d_view(g_hi, hi_y, n)},
            .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g_hi, &hi_op, mock_dev, nullptr), "hi_op");

        velri_plan *p_lo = nullptr, *p_hi = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_dec, nullptr, &p_lo), "p_lo");
        velri_plan_options hi_w_opts = {.share_weights_from = p_lo};
        CHECK(velri_plan_prepare(ctx, g_hi, &hi_w_opts, &p_hi) == VELRI_ERR_INVALID,
              "under-aligned owner weight slab rejected");
        CHECK_OK(velri_plan_prepare(ctx, g_hi, nullptr, &p_hi), "p_hi standalone");
        velri_slot *s_lo = nullptr, *s_hi = nullptr;
        CHECK_OK(velri_slot_create(p_lo, &s_lo), "s_lo");
        CHECK(velri_slot_create_shared_state(p_hi, s_lo, &s_hi) == VELRI_ERR_INVALID,
              "under-aligned owner STATE arena rejected");
        velri_slot_destroy(s_lo);
        velri_plan_destroy(p_hi);
        velri_plan_destroy(p_lo);
        velri_graph_destroy(g_hi);

        /* Host-memory (`cpu:0`) shared weights across 2 plans. */
        CHECK_OK(velri_graph_create(&g_cpu1), "g_cpu1");
        CHECK_OK(velri_graph_create(&g_cpu2), "g_cpu2");
        velri_storage_id c1_w = add_f32_storage(g_cpu1, VELRI_STORAGE_WEIGHT, n, cpu_dev);
        velri_storage_id c1_y = add_f32_storage(g_cpu1, VELRI_STORAGE_OUTPUT, n, cpu_dev);
        velri_op_desc c1_op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_cpu1, c1_w, n)}, .outputs = {add_1d_view(g_cpu1, c1_y, n)},
            .attr.axpby = {.alpha = 3.0f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_cpu1, &c1_op, cpu_dev, nullptr), "c1_op");

        velri_storage_id c2_pad = add_f32_storage(g_cpu2, VELRI_STORAGE_SCRATCH, n, cpu_dev);
        (void)c2_pad;
        velri_storage_id c2_w = add_f32_storage(g_cpu2, VELRI_STORAGE_WEIGHT, n, cpu_dev);
        velri_storage_id c2_y = add_f32_storage(g_cpu2, VELRI_STORAGE_OUTPUT, n, cpu_dev);
        velri_op_desc c2_op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_cpu2, c2_w, n)}, .outputs = {add_1d_view(g_cpu2, c2_y, n)},
            .attr.axpby = {.alpha = 4.0f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_cpu2, &c2_op, cpu_dev, nullptr), "c2_op");

        velri_plan *pc1 = nullptr, *pc2 = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_cpu1, nullptr, &pc1), "pc1");
        velri_plan_options copt = {.share_weights_from = pc1};
        CHECK_OK(velri_plan_prepare(ctx, g_cpu2, &copt, &pc2), "pc2 shared host weight");
        CHECK_OK(velri_plan_bind_weight_host(pc1, c1_w, hw, sizeof(hw)), "bind host weight once");

        velri_slot *sc2 = nullptr;
        CHECK_OK(velri_slot_create(pc2, &sc2), "sc2");
        float hc_out[32] = {0};
        CHECK_OK(velri_slot_bind_host(sc2, c2_y, hc_out, sizeof(hc_out)), "sc2 y");
        CHECK_OK(velri_slot_run(sc2, nullptr, nullptr), "sc2 run");
        for (size_t i = 0; i < n; ++i) {
            CHECK(fabsf(hc_out[i] - 4.0f * hw[i]) < 1e-5f, "shared host weight exact");
        }
        velri_slot_destroy(sc2);
        velri_plan_destroy(pc2);
        velri_plan_destroy(pc1);
        velri_graph_destroy(g_cpu2);
        velri_graph_destroy(g_cpu1);
    }

    velri_slot_destroy(pre_slot);
    velri_plan_destroy(pre_plan);
    velri_graph_destroy(g_dec);
    velri_graph_destroy(g_pre);
    velri_graph_destroy(g_bad);
    printf("  [PASS] Dual-plan shared WEIGHT slabs & shared STATE arenas (0 duplication, refcounted, state_group).\n");
}

/* ---- Test 10: Concurrent CPU Pools Core-Pinning Coordination & Oversubscription ---- */
static void test_concurrent_cpu_pools(void) {
    /* Create three concurrent CPU contexts (potentially oversubscribing physical cores)
     * and run parallel ops on all of them to verify coordinated core reservation and
     * clean release without deadlock, starvation, or leaks. */
    const size_t n_ctxs = 3U;
    velri_context *ctxs[3] = {nullptr, nullptr, nullptr};
    velri_device_id devs[3] = {0U, 0U, 0U};
    uint32_t phys = velri_os_available_physical_cores();
    size_t nw = phys >= 4U ? (size_t)(phys / 2U) : 2U;
    if (nw > 8U) nw = 8U;

    char threads_buf[32];
    snprintf(threads_buf, sizeof(threads_buf), "%zu", nw);
    const char *backends[1] = {"cpu"};
    velri_backend_option opts[1] = {{.backend_name = "cpu", .key = "threads", .value = threads_buf}};
    for (size_t i = 0U; i < n_ctxs; ++i) {
        velri_context_config c = {
            .enabled_backends = backends,
            .num_enabled_backends = 1U,
            .options = opts,
            .num_options = 1U,
        };
        CHECK_OK(velri_context_create(&c, &ctxs[i]), "concurrent pool ctx");
        CHECK_OK(velri_context_find_device(ctxs[i], "cpu", 0U, &devs[i]), "concurrent pool cpu");
    }

    const size_t n = 8192U;
    float *hx = (float *)calloc(n, sizeof(float));
    float *hy = (float *)calloc(n, sizeof(float));
    CHECK(hx && hy, "concurrent pool alloc");
    for (size_t j = 0U; j < n; ++j) hx[j] = (float)(j % 17U) * 0.25f;

    for (size_t i = 0U; i < n_ctxs; ++i) {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "pool g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, n, devs[i]);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, devs[i]);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g, sx, n)}, .outputs = {add_1d_view(g, sy, n)},
            .attr.axpby = {.alpha = (float)(i + 2U), .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, devs[i], nullptr), "pool op");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctxs[i], g, nullptr, &plan), "pool plan");
        CHECK_OK(velri_slot_create(plan, &slot), "pool slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, n * sizeof(float)), "pool bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, n * sizeof(float)), "pool by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "pool run");
        for (size_t j = 0U; j < n; ++j) {
            CHECK(fabsf(hy[j] - (float)(i + 2U) * hx[j]) < 1e-5f, "pool output exact");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    free(hx);
    free(hy);
    for (size_t i = 0U; i < n_ctxs; ++i) velri_context_destroy(ctxs[i]);
    printf("  [PASS] Concurrent CPU pools core reservation & oversubscription safety.\n");
}

/* ---- Test 11: Minimal Pure-MatOps Backend Proof Across ALL Atomic Blocks & Layers ---- */
typedef struct {
    bool use_latent;
    bool f16_kv;
    bool use_rope;
    bool gated_mlp;
    float clamp_limit;
    uint32_t sliding_window;
} block_model_cfg;

static void build_tiny_transformer(velri_graph *g, velri_manifest *m, velri_device_id dev,
                                   const block_model_cfg *cfg, uint32_t max_t, uint32_t max_ctx,
                                   uint32_t vocab, uint32_t dim, uint32_t nh, uint32_t nkvh,
                                   uint32_t hd, uint32_t ff) {
    velri_builder b;
    velri_b_init(&b, g, m, dev, dev, nullptr, nullptr);

    velri_embedding_spec emb = {
        .scope = "embed",
        .token_weight = "tok.weight",
        .pos_weight = cfg->use_rope ? nullptr : "pos.weight",
        .vocab_size = vocab,
        .max_pos = max_ctx,
        .dim = dim,
        .max_seq_len = max_t,
        .dtype = VELRI_DTYPE_F32,
    };
    velri_tensor h = velri_block_embedding(&b, &emb);

    velri_layer_spec layer = {
        .scope = "layer",
        .attn_scope = "attn",
        .mlp_scope = "mlp",
        .norm1_name = "norm1",
        .norm2_name = "norm2",
        .norm = {
            .kind = cfg->gated_mlp ? VELRI_NORM_RMS : VELRI_NORM_LAYER,
            .eps = 1e-5f,
            .has_bias = !cfg->gated_mlp,
            .rms_unit_offset = false,
        },
        .attn = {
            .scope = "self_attn",
            .kv_cache_scope = "kv_cache",
            .state_prefix = "kv",
            .qkv_name = "qkv",
            .q_name = "q_proj",
            .k_name = "k_proj",
            .v_name = "v_proj",
            .o_name = "o_proj",
            .n_heads = nh,
            .n_kv_heads = nkvh,
            .head_dim = hd,
            .max_ctx = max_ctx,
            .sliding_window = cfg->sliding_window,
            .scale = 0.0f,
            .causal = true,
            .fused_qkv = !cfg->use_rope && !cfg->use_latent,
            .qkv_bias = !cfg->gated_mlp,
            .o_bias = !cfg->gated_mlp,
            .latent_kv = cfg->use_latent,
            .rope = {
                .enabled = cfg->use_rope,
                .rotary_dim = hd,
                .mode = VELRI_ROPE_HALF,
                .cos_name = "rope.cos",
                .sin_name = "rope.sin",
            },
            .dtype = VELRI_DTYPE_F32,
            .f16_kv = cfg->f16_kv,
        },
        .mlp = {
            .scope = "ffn",
            .gate_name = "gate_proj",
            .up_name = "up_proj",
            .down_name = "down_proj",
            .intermediate_size = ff,
            .act = cfg->gated_mlp ? VELRI_ACT_SILU : VELRI_ACT_GELU_TANH,
            .clamp_limit = cfg->clamp_limit,
            .is_gated = cfg->gated_mlp,
            .has_bias = !cfg->gated_mlp,
            .dtype = VELRI_DTYPE_F32,
        },
        .last_row_only = false,
    };
    h = velri_layer_pre_norm(&b, h, "layers.0", 0U, &layer);

    velri_lm_head_spec lm = {
        .scope = "lm_head",
        .norm_name = "final_norm",
        .norm = layer.norm,
        .weight_name = "lm_head.weight",
        .tie_to = "tok.weight",
        .vocab_size = vocab,
        .dim = dim,
        .dtype = VELRI_DTYPE_F32,
        .full_seq_logits = false,
        .has_bias = false,
    };
    (void)velri_block_lm_head(&b, h, &lm);
    CHECK_OK(velri_b_status(&b), "build_tiny_transformer");
    CHECK(velri_graph_region_count(g) == 1U, "attention emits 1 semantic region over pure MatOps");
}

static size_t run_tiny_transformer_on(velri_context *ctx, velri_device_id dev,
                                      const block_model_cfg *cfg, const int32_t *prefill_ids,
                                      size_t prefill_n, int32_t dec_id, uint64_t seed,
                                      float *out_pre_logits, float *out_dec_logits,
                                      uint32_t vocab) {
    const uint32_t max_t = 6U, max_ctx = 16U, dim = 32U, nh = 4U, nkvh = 2U, hd = 8U, ff = 48U;
    velri_graph *g = nullptr;
    velri_manifest m;
    velri_manifest_init(&m);
    CHECK_OK(velri_graph_create(&g), "mm graph");
    build_tiny_transformer(g, &m, dev, cfg, max_t, max_ctx, vocab, dim, nh, nkvh, hd, ff);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "mm prepare");
    velri_memory_report rep;
    CHECK_OK(velri_plan_memory_report(plan, &rep), "mm report");
    size_t scratch_unpacked = rep.devices[dev].scratch_unpacked_bytes;

    /* Deterministically populate every weight in manifest by logical name. */
    float **wbufs = (float **)calloc(m.num_weights ? m.num_weights : 1U, sizeof(*wbufs));
    CHECK(wbufs != nullptr, "wbufs");
    for (uint32_t i = 0U; i < m.num_weights; ++i) {
        const velri_manifest_entry *e = &m.weights[i];
        size_t elems = 1U;
        for (uint32_t d = 0U; d < e->rank; ++d) elems *= e->dims[d];
        wbufs[i] = (float *)calloc(elems, sizeof(float));
        CHECK(wbufs[i] != nullptr, "wbuf");
        uint64_t rng = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
        for (const char *p = e->name; *p; ++p) rng = rng * 131ULL + (uint8_t)*p;
        if (strstr(e->name, "cos")) {
            for (size_t k = 0U; k < elems; ++k) wbufs[i][k] = cosf((float)k * 0.13f);
        } else if (strstr(e->name, "sin")) {
            for (size_t k = 0U; k < elems; ++k) wbufs[i][k] = sinf((float)k * 0.13f);
        } else if (strstr(e->name, "norm") && strstr(e->name, "weight")) {
            for (size_t k = 0U; k < elems; ++k) wbufs[i][k] = 0.8f + velri_test_rand_f32(&rng, 0.0f, 0.4f);
        } else {
            velri_test_fill_dtype(VELRI_DTYPE_F32, wbufs[i], elems, &rng, 0.25f);
        }
        CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, wbufs[i], elems * sizeof(float)),
                 "bind weight");
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "mm slot");
    int32_t ids[6] = {0};
    for (size_t i = 0U; i < prefill_n; ++i) ids[i] = prefill_ids[i];
    CHECK_OK(velri_slot_bind_host(slot, m.token_ids_in, ids, sizeof(ids)), "bind ids");
    CHECK_OK(velri_slot_bind_host(slot, m.logits_out, out_pre_logits, vocab * sizeof(float)), "bind out");
    velri_step_params sp_pre = {
        .has_seq_len = true, .seq_len_override = prefill_n,
        .has_pos_offset = true, .pos_offset_override = 0U,
        .has_kv_len = true, .kv_len_override = 0U,
    };
    CHECK_OK(velri_slot_run(slot, &sp_pre, nullptr), "run prefill");

    ids[0] = dec_id;
    CHECK_OK(velri_slot_bind_host(slot, m.logits_out, out_dec_logits, vocab * sizeof(float)), "bind dec out");
    velri_step_params sp_dec = {
        .has_seq_len = true, .seq_len_override = 1U,
        .has_pos_offset = true, .pos_offset_override = prefill_n,
        .has_kv_len = true, .kv_len_override = prefill_n,
    };
    CHECK_OK(velri_slot_run(slot, &sp_dec, nullptr), "run decode");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    for (uint32_t i = 0U; i < m.num_weights; ++i) free(wbufs[i]);
    free(wbufs);
    velri_manifest_destroy(&m);
    return scratch_unpacked;
}

static void test_minimal_matops_all_blocks(velri_context *ctx, velri_device_id cpu_dev,
                                           bool has_cpu, velri_device_id vk_dev, bool has_vk) {
    CHECK_OK(velri_context_register_backend(ctx, velri_minimal_matops_backend_vtable()),
             "register minimal_matops");
    velri_device_id mm_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &mm_dev), "find minimal_matops:0");

    const block_model_cfg configs[4] = {
        /* 0: Dense RoPE + GQA + SwiGLU + sliding window (Llama/Mistral style) */
        {.use_latent = false, .f16_kv = false, .use_rope = true, .gated_mlp = true,
         .clamp_limit = 0.0f, .sliding_window = 3U},
        /* 1: Dense F16KV + RoPE + GQA + clamped SwiGLU */
        {.use_latent = false, .f16_kv = true, .use_rope = true, .gated_mlp = true,
         .clamp_limit = 2.0f, .sliding_window = 0U},
        /* 2: Dense learned-pos + fused QKV + LayerNorm + ungated GELU (GPT-2 style) */
        {.use_latent = false, .f16_kv = false, .use_rope = false, .gated_mlp = false,
         .clamp_limit = 0.0f, .sliding_window = 0U},
        /* 3: Weight-absorbed Latent KV attention + SwiGLU */
        {.use_latent = true, .f16_kv = false, .use_rope = false, .gated_mlp = true,
         .clamp_limit = 0.0f, .sliding_window = 0U},
    };
    const int32_t prefill_ids[4] = {3, 11, 7, 19};
    const int32_t dec_id = 5;
    const uint32_t vocab = 32U;

    for (size_t ci = 0U; ci < 4U; ++ci) {
        float mm_pre[32] = {0}, mm_dec[32] = {0};
        size_t mm_scratch = run_tiny_transformer_on(ctx, mm_dev, &configs[ci], prefill_ids, 4U,
                                                    dec_id, 0xAA0001ULL + ci, mm_pre, mm_dec, vocab);
        for (uint32_t k = 0U; k < vocab; ++k) {
            CHECK(isfinite(mm_pre[k]) && isfinite(mm_dec[k]), "minimal_matops outputs finite");
        }
        /* Score tensor is [max_t=6, nh=4, max_ctx=16] * 4 B = 1536 B (must be eliminated on CPU/VK!). */
        const size_t score_bytes = 6U * 4U * 16U * sizeof(float);

        if (has_cpu && !configs[ci].f16_kv) {
            float cpu_pre[32] = {0}, cpu_dec[32] = {0};
            size_t cpu_scratch = run_tiny_transformer_on(ctx, cpu_dev, &configs[ci], prefill_ids, 4U,
                                                         dec_id, 0xAA0001ULL + ci, cpu_pre, cpu_dec, vocab);
            CHECK(cpu_scratch + score_bytes <= mm_scratch,
                  "CPU prepare_region eliminates 100% of attention score scratch");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mm_pre, cpu_pre, 1U, vocab, vocab) < 1e-4,
                  "CPU prefill matches pure-15-MatOps backend");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mm_dec, cpu_dec, 1U, vocab, vocab) < 1e-4,
                  "CPU decode matches pure-15-MatOps backend");
        }
        if (has_vk) {
            float vk_pre[32] = {0}, vk_dec[32] = {0};
            size_t vk_scratch = run_tiny_transformer_on(ctx, vk_dev, &configs[ci], prefill_ids, 4U,
                                                        dec_id, 0xAA0001ULL + ci, vk_pre, vk_dec, vocab);
            CHECK(vk_scratch + score_bytes <= mm_scratch,
                  "Vulkan prepare_region eliminates 100% of attention score scratch");
            double tol = configs[ci].f16_kv ? 2e-3 : 1e-4;
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mm_pre, vk_pre, 1U, vocab, vocab) < tol,
                  "Vulkan prefill matches pure-15-MatOps backend");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mm_dec, vk_dec, 1U, vocab, vocab) < tol,
                  "Vulkan decode matches pure-15-MatOps backend");
        }
    }
    printf("  [PASS] Pure-15-MatOps backend runs ALL atomic blocks & layers (0 B score scratch on CPU/VK).\n");
}

/* ---- Test 12: Core Audit Regressions (#1, #2, #3, #4, #5, #6, #7, #9 + non-causal MASK) ---- */
typedef struct {
    atomic_bool fail_zero;
    atomic_uint upload_count;
    atomic_uint fail_upload_on;
    atomic_uint cancel_upload_on;
    velri_cancel_token *cancel_tok;
} audit_fail_ctrl;

static audit_fail_ctrl g_af_ctrl;

static void audit_fail_reset_ctrl(void) {
    atomic_store(&g_af_ctrl.fail_zero, false);
    atomic_store(&g_af_ctrl.upload_count, 0U);
    atomic_store(&g_af_ctrl.fail_upload_on, 0U);
    atomic_store(&g_af_ctrl.cancel_upload_on, 0U);
    g_af_ctrl.cancel_tok = nullptr;
}

typedef struct {
    uint8_t *bytes;
    size_t size;
} audit_buf;

struct audit_dev {
    uint32_t idx;
};

static velri_status af_enum(uint32_t *n) {
    if (!n) return VELRI_ERR_INVALID;
    *n = 1U;
    return VELRI_OK;
}
static velri_status af_open(uint32_t idx, const velri_backend_option *opts, uint32_t nopts,
                            velri_backend_device **out) {
    (void)opts;
    (void)nopts;
    if (idx != 0U || !out) return VELRI_ERR_NOT_FOUND;
    struct audit_dev *d = (struct audit_dev *)calloc(1U, sizeof(*d));
    if (!d) return VELRI_ERR_NOMEM;
    *out = (velri_backend_device *)d;
    return VELRI_OK;
}
static velri_status af_caps(const velri_backend_device *dev, velri_device_caps *caps) {
    (void)dev;
    memset(caps, 0, sizeof(*caps));
    snprintf(caps->backend_name, sizeof(caps->backend_name), "%s", "audit_fail");
    snprintf(caps->device_name, sizeof(caps->device_name), "%s", "Audit Failure-Injection Device");
    caps->is_host_memory = false;
    caps->is_uma = false;
    caps->min_align_bytes = 64U;
    return VELRI_OK;
}
static void af_close(velri_backend_device *dev) { free(dev); }
static velri_status af_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena, void **out) {
    (void)dev;
    (void)arena;
    audit_buf *b = (audit_buf *)calloc(1U, sizeof(*b));
    if (!b) return VELRI_ERR_NOMEM;
    size_t eff = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + eff - 1U) & ~(eff - 1U)) : eff;
    b->bytes = (uint8_t *)velri_os_aligned_alloc(eff, sz);
    if (!b->bytes) {
        free(b);
        return VELRI_ERR_NOMEM;
    }
    memset(b->bytes, 0, sz);
    b->size = sz;
    *out = b;
    return VELRI_OK;
}
static void af_free(velri_backend_device *dev, void *h) {
    (void)dev;
    audit_buf *b = (audit_buf *)h;
    if (!b) return;
    velri_os_aligned_free(b->bytes);
    free(b);
}
static velri_status af_to_ram(velri_backend_device *dev, void *dst,
                              const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    const audit_buf *b = (const audit_buf *)src->mem_handle;
    if (bytes) memcpy(dst, b->bytes + src->byte_offset, bytes);
    return VELRI_OK;
}
static velri_status af_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                const void *src, size_t bytes) {
    (void)dev;
    uint32_t seq = atomic_fetch_add(&g_af_ctrl.upload_count, 1U) + 1U;
    uint32_t fail_on = atomic_load(&g_af_ctrl.fail_upload_on);
    if (fail_on != 0U && seq == fail_on) {
        return VELRI_ERR_EXEC;
    }
    audit_buf *b = (audit_buf *)dst->mem_handle;
    if (bytes) memcpy(b->bytes + dst->byte_offset, src, bytes);
    uint32_t cancel_on = atomic_load(&g_af_ctrl.cancel_upload_on);
    if (cancel_on != 0U && seq == cancel_on && g_af_ctrl.cancel_tok) {
        velri_cancel_request(g_af_ctrl.cancel_tok);
    }
    return VELRI_OK;
}
static velri_status af_zero(velri_backend_device *dev, void *h, size_t bytes) {
    (void)dev;
    if (atomic_load(&g_af_ctrl.fail_zero)) {
        return VELRI_ERR_EXEC;
    }
    audit_buf *b = (audit_buf *)h;
    if (bytes) memset(b->bytes, 0, bytes);
    return VELRI_OK;
}
static velri_status af_query(const velri_backend_device *dev, const velri_resolved_op *op) {
    (void)dev;
    return (op && op->kind == VELRI_OP_VEC_AXPBY) ? VELRI_OK : VELRI_ERR_UNSUPPORTED;
}
static velri_status af_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_comp) {
    (void)dev;
    if (out_comp) *out_comp = nullptr;
    const audit_buf *ba = (const audit_buf *)item->inputs[0].mem_handle;
    const audit_buf *bb = (item->num_inputs > 1U && item->op->input_present[1])
                              ? (const audit_buf *)item->inputs[1].mem_handle
                              : nullptr;
    audit_buf *by = (audit_buf *)item->outputs[0].mem_handle;
    size_t n = 0U;
    (void)velri_tensor_view_num_elements(&item->op->inputs[0], &n);
    const float *a = (const float *)(ba->bytes + item->inputs[0].byte_offset);
    const float *b = bb ? (const float *)(bb->bytes + item->inputs[1].byte_offset) : nullptr;
    float *y = (float *)(by->bytes + item->outputs[0].byte_offset);
    for (size_t i = 0U; i < n; ++i) {
        y[i] = item->op->raw.attr.axpby.alpha * a[i] +
               (b ? item->op->raw.attr.axpby.beta * b[i] : 0.0f);
    }
    return VELRI_OK;
}
static const velri_backend_vtable g_audit_fail_vt = {
    .name = "audit_fail",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = af_enum,
    .open_device = af_open,
    .query_caps = af_caps,
    .close_device = af_close,
    .alloc = af_alloc,
    .free = af_free,
    .copy_to_ram = af_to_ram,
    .copy_from_ram = af_from_ram,
    .zero_mem = af_zero,
    .query_operation = af_query,
    .submit = af_submit,
};

/* Host-memory mock with strict min_align_bytes=256, weight packing, and capture_graph (#7, #9). */
typedef struct {
    atomic_uint capture_calls;
    atomic_bool saw_zero_size_binding;
} audit_pack_ctrl;

static audit_pack_ctrl g_ap_ctrl;

static velri_status ap_caps(const velri_backend_device *dev, velri_device_caps *caps) {
    (void)dev;
    memset(caps, 0, sizeof(*caps));
    snprintf(caps->backend_name, sizeof(caps->backend_name), "%s", "audit_pack");
    snprintf(caps->device_name, sizeof(caps->device_name), "%s", "Audit Pack256 Host Device");
    caps->is_host_memory = true;
    caps->is_uma = true;
    caps->min_align_bytes = 256U;
    return VELRI_OK;
}
static velri_status ap_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena, void **out) {
    (void)dev;
    (void)arena;
    if (!out || align < 256U || (align & (align - 1U)) != 0U) {
        return VELRI_ERR_INVALID;
    }
    size_t sz = bytes ? ((bytes + align - 1U) & ~(align - 1U)) : align;
    void *p = velri_os_aligned_alloc(align, sz);
    if (!p) return VELRI_ERR_NOMEM;
    memset(p, 0, sz);
    *out = p;
    return VELRI_OK;
}
static void ap_free(velri_backend_device *dev, void *h) {
    (void)dev;
    velri_os_aligned_free(h);
}
static velri_status ap_to_ram(velri_backend_device *dev, void *dst,
                              const velri_buffer_binding *src, size_t bytes) {
    (void)dev;
    if (bytes) memcpy(dst, (const uint8_t *)src->mem_handle + src->byte_offset, bytes);
    return VELRI_OK;
}
static velri_status ap_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                const void *src, size_t bytes) {
    (void)dev;
    if (bytes) memcpy((uint8_t *)dst->mem_handle + dst->byte_offset, src, bytes);
    return VELRI_OK;
}
static bool ap_describe_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                             uint32_t input_idx, velri_weight_packing *out) {
    (void)dev;
    if (!op || op->kind != VELRI_OP_LINEAR || input_idx != 1U ||
        op->inputs[1].dtype != VELRI_DTYPE_F32 || op->inputs[1].byte_offset != 0U) {
        return false;
    }
    out->channels = (uint32_t)op->inputs[1].dims[0];
    out->depth = (uint32_t)op->inputs[1].dims[1];
    out->stride = (uint32_t)op->inputs[1].strides[0];
    out->bytes = op->inputs[1].dims[0] * op->inputs[1].dims[1] * sizeof(float);
    return true;
}
static void ap_pack_weight(const velri_backend_device *dev, const velri_weight_packing *p,
                           const void *source, void *dst) {
    (void)dev;
    const float *src = (const float *)source;
    float *out = (float *)dst;
    for (uint32_t r = 0U; r < p->channels; ++r) {
        memcpy(out + (size_t)r * p->depth, src + (size_t)r * p->stride, p->depth * sizeof(float));
    }
}
static velri_status ap_query(const velri_backend_device *dev, const velri_resolved_op *op) {
    (void)dev;
    return (op && op->kind == VELRI_OP_LINEAR && op->inputs[0].dtype == VELRI_DTYPE_F32)
               ? VELRI_OK
               : VELRI_ERR_UNSUPPORTED;
}
static velri_status ap_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_comp) {
    (void)dev;
    if (out_comp) *out_comp = nullptr;
    const velri_resolved_op *op = item->op;
    const float *x = (const float *)((const uint8_t *)item->inputs[0].mem_handle +
                                     item->inputs[0].byte_offset);
    const float *w = (const float *)((const uint8_t *)item->inputs[1].mem_handle +
                                     item->inputs[1].byte_offset);
    float *y = (float *)((uint8_t *)item->outputs[0].mem_handle + item->outputs[0].byte_offset);
    size_t rows = op->inputs[0].dims[0], k = op->inputs[0].dims[1], m = op->inputs[1].dims[0];
    for (size_t r = 0U; r < rows; ++r) {
        for (size_t c = 0U; c < m; ++c) {
            float acc = 0.0f;
            for (size_t i = 0U; i < k; ++i) acc += x[r * k + i] * w[c * k + i];
            y[r * m + c] = acc;
        }
    }
    return VELRI_OK;
}
static velri_status ap_capture(velri_backend_device *dev, const velri_submit_item *items,
                               uint32_t count, const velri_capture_readback *readback,
                               const void **out_readback, velri_captured_graph **out_graph) {
    (void)dev;
    (void)readback;
    if (out_readback) *out_readback = nullptr;
    atomic_fetch_add(&g_ap_ctrl.capture_calls, 1U);
    for (uint32_t k = 0U; k < count; ++k) {
        for (uint32_t i = 0U; i < items[k].num_inputs; ++i) {
            if (items[k].inputs[i].mem_handle && items[k].inputs[i].byte_size == 0U) {
                atomic_store(&g_ap_ctrl.saw_zero_size_binding, true);
            }
        }
    }
    int *dummy = (int *)calloc(1U, sizeof(*dummy));
    if (!dummy) return VELRI_ERR_NOMEM;
    *out_graph = (velri_captured_graph *)dummy;
    return VELRI_OK;
}
static void ap_destroy_capture(velri_backend_device *dev, velri_captured_graph *g) {
    (void)dev;
    free(g);
}
static velri_status ap_replay(velri_backend_device *dev, velri_captured_graph *g,
                              const velri_step_params *params, velri_completion **out_comp) {
    (void)dev;
    (void)g;
    (void)params;
    if (out_comp) *out_comp = nullptr;
    return VELRI_ERR_UNSUPPORTED;
}
static const velri_backend_vtable g_audit_pack_vt = {
    .name = "audit_pack",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = af_enum,
    .open_device = af_open,
    .query_caps = ap_caps,
    .close_device = af_close,
    .alloc = ap_alloc,
    .free = ap_free,
    .copy_to_ram = ap_to_ram,
    .copy_from_ram = ap_from_ram,
    .describe_weight_pack = ap_describe_pack,
    .pack_weight = ap_pack_weight,
    .query_operation = ap_query,
    .submit = ap_submit,
    .capture_graph = ap_capture,
    .destroy_captured_graph = ap_destroy_capture,
    .replay_graph = ap_replay,
};

static void test_core_audit_regressions(void) {
    const char *none_backends[1] = {"__none__"};
    velri_context_config empty_cfg = {
        .enabled_backends = none_backends,
        .num_enabled_backends = 1U,
    };
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&empty_cfg, &ctx), "audit ctx");
    CHECK_OK(velri_context_register_backend(ctx, velri_minimal_matops_backend_vtable()), "reg mm");
    CHECK_OK(velri_context_register_backend(ctx, velri_mock_async_backend_vtable()), "reg mock");
    CHECK_OK(velri_context_register_backend(ctx, &g_audit_fail_vt), "reg audit_fail");
    CHECK_OK(velri_context_register_backend(ctx, &g_audit_pack_vt), "reg audit_pack");

    velri_device_id mm_dev = 0U, mock_dev = 0U, fail_dev = 0U, pack_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &mm_dev), "find mm");
    CHECK_OK(velri_context_find_device(ctx, "mock_async", 0U, &mock_dev), "find mock");
    CHECK_OK(velri_context_find_device(ctx, "audit_fail", 0U, &fail_dev), "find fail");
    CHECK_OK(velri_context_find_device(ctx, "audit_pack", 0U, &pack_dev), "find pack");

    /* 1. (#1 HIGH) Dynamic-seq offloaded write preserves untouched tail rows of STATE. */
    {
        velri_mock_async_reset_ctrl();
        const size_t rows = 4U, cols = 4U, n = rows * cols;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg1 g");
        velri_storage_id s_pin = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mm_dev);
        velri_storage_id s_poison = add_f32_storage(g, VELRI_STORAGE_SCRATCH, n, mm_dev);
        velri_storage_id s_dummy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mm_dev);
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mm_dev);
        velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, mock_dev);

        velri_view_id v_pin = add_2d_view(g, s_pin, rows, cols);
        velri_view_id v_poison = add_2d_view(g, s_poison, rows, cols);
        velri_view_id v_dummy = add_2d_view(g, s_dummy, rows, cols);
        velri_view_id v_x = add_2d_view(g, s_x, rows, cols);
        velri_view_id v_st = add_2d_view(g, s_st, rows, cols);

        /* Step 0 & 1 poison scratch slot 0 on mm_dev with 999.0f and release it before step 2. */
        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_pin}, .outputs = {v_poison}, .attr.axpby = {.alpha = 999.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_poison}, .outputs = {v_dummy}, .attr.axpby = {.alpha = 1.0f},
        };
        /* Step 2 writes dynamically to STATE stored on mock_dev while running on mm_dev. */
        velri_op_desc op2 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_x}, .outputs = {v_st}, .dynamic_seq = true,
            .attr.axpby = {.alpha = 2.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, mm_dev, nullptr), "reg1 op0");
        CHECK_OK(velri_graph_add_op(g, &op1, mm_dev, nullptr), "reg1 op1");
        CHECK_OK(velri_graph_add_op(g, &op2, mm_dev, nullptr), "reg1 op2");

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "reg1 plan");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "reg1 rep");
        CHECK(rep.devices[mm_dev].scratch_packed_bytes == n * sizeof(float),
              "reg1 offloaded shadow reuses poisoned scratch slot");
        CHECK_OK(velri_slot_create(plan, &slot), "reg1 slot");

        float hpin[16], hdummy[16] = {0}, hx[16], hst[16];
        for (size_t i = 0U; i < n; ++i) {
            hpin[i] = 1.0f;
            hx[i] = (float)(i + 1U);
            hst[i] = 10.0f * (float)(i / cols + 1U) + (float)(i % cols);
        }
        CHECK_OK(velri_slot_bind_host(slot, s_pin, hpin, sizeof(hpin)), "reg1 pin");
        CHECK_OK(velri_slot_bind_host(slot, s_dummy, hdummy, sizeof(hdummy)), "reg1 dummy");
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "reg1 x");
        CHECK_OK(velri_slot_bind_host(slot, s_st, hst, sizeof(hst)), "reg1 st");

        velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U};
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "reg1 run");
        CHECK_OK(velri_slot_sync_state_to_host(slot, s_st), "reg1 sync");
        for (size_t c = 0U; c < cols; ++c) {
            CHECK(fabsf(hst[c] - 2.0f * hx[c]) < 1e-5f, "reg1 row 0 updated");
        }
        for (size_t r = 1U; r < rows; ++r) {
            for (size_t c = 0U; c < cols; ++c) {
                float expected = 10.0f * (float)(r + 1U) + (float)c;
                CHECK(fabsf(hst[r * cols + c] - expected) < 1e-5f,
                      "reg1 untouched tail rows preserved across offload");
            }
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 2. (#5 MEDIUM) Home device reading offloaded STATE reuses home storage (no shadow/double xfer). */
    {
        velri_mock_async_reset_ctrl();
        const size_t n = 32U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg5 g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mm_dev);
        velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, mm_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mm_dev);
        velri_view_id vx = add_1d_view(g, s_x, n);
        velri_view_id vst = add_1d_view(g, s_st, n);
        velri_view_id vy = add_1d_view(g, s_y, n);

        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vst}, .attr.axpby = {.alpha = 1.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vst}, .outputs = {vst}, .attr.axpby = {.alpha = 3.0f},
        };
        velri_op_desc op2 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vst}, .outputs = {vy}, .attr.axpby = {.alpha = 2.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, mm_dev, nullptr), "reg5 op0");
        CHECK_OK(velri_graph_add_op(g, &op1, mock_dev, nullptr), "reg5 op1");
        CHECK_OK(velri_graph_add_op(g, &op2, mm_dev, nullptr), "reg5 op2");

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "reg5 plan");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "reg5 rep");
        CHECK(rep.num_ram_transfers == 2U, "reg5 single round-trip transfer (no duplicate flush)");
        CHECK(rep.devices[mm_dev].scratch_unpacked_bytes == 0U,
              "reg5 zero redundant scratch shadow on home device");

        CHECK_OK(velri_slot_create(plan, &slot), "reg5 slot");
        float hx[32], hst[32] = {0}, hy[32] = {0};
        for (size_t i = 0U; i < n; ++i) hx[i] = (float)(i + 1U);
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "reg5 x");
        CHECK_OK(velri_slot_bind_host(slot, s_st, hst, sizeof(hst)), "reg5 st");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "reg5 y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "reg5 run");
        CHECK_OK(velri_slot_sync_state_to_host(slot, s_st), "reg5 sync");
        for (size_t i = 0U; i < n; ++i) {
            CHECK(fabsf(hy[i] - 6.0f * hx[i]) < 1e-5f, "reg5 output exact");
            CHECK(fabsf(hst[i] - 3.0f * hx[i]) < 1e-5f, "reg5 home state updated");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 3. (#2 HIGH) Failed velri_slot_reset marks slot & shared state_group needs_reset. */
    {
        audit_fail_reset_ctrl();
        const size_t n = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg2 g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, fail_dev);
        velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, fail_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, fail_dev);
        velri_view_id vx = add_1d_view(g, s_x, n);
        velri_view_id vst = add_1d_view(g, s_st, n);
        velri_view_id vy = add_1d_view(g, s_y, n);
        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vst, vx}, .outputs = {vst}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vst}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, fail_dev, nullptr), "reg2 op0");
        CHECK_OK(velri_graph_add_op(g, &op1, fail_dev, nullptr), "reg2 op1");

        velri_plan *plan = nullptr;
        velri_slot *slot0 = nullptr, *slot1 = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "reg2 plan");
        CHECK_OK(velri_slot_create(plan, &slot0), "reg2 slot0");
        CHECK_OK(velri_slot_create_shared_state(plan, slot0, &slot1), "reg2 slot1");
        float hx[16], hy[16] = {0};
        for (size_t i = 0U; i < n; ++i) hx[i] = 2.0f;
        CHECK_OK(velri_slot_bind_host(slot0, s_x, hx, sizeof(hx)), "reg2 x0");
        CHECK_OK(velri_slot_bind_host(slot0, s_y, hy, sizeof(hy)), "reg2 y0");
        CHECK_OK(velri_slot_bind_host(slot1, s_x, hx, sizeof(hx)), "reg2 x1");
        CHECK_OK(velri_slot_bind_host(slot1, s_y, hy, sizeof(hy)), "reg2 y1");
        CHECK_OK(velri_slot_run(slot0, nullptr, nullptr), "reg2 initial run");
        CHECK(!velri_slot_needs_reset(slot0) && !velri_slot_needs_reset(slot1), "reg2 clean");

        atomic_store(&g_af_ctrl.fail_zero, true);
        CHECK(velri_slot_reset(slot0) == VELRI_ERR_EXEC, "reg2 reset fails");
        CHECK(velri_slot_needs_reset(slot0) && velri_slot_needs_reset(slot1),
              "reg2 failed reset poisons slot & shared state_group");
        CHECK(velri_slot_run(slot0, nullptr, nullptr) == VELRI_ERR_BUSY, "reg2 slot0 busy");
        CHECK(velri_slot_run(slot1, nullptr, nullptr) == VELRI_ERR_BUSY, "reg2 slot1 busy");

        atomic_store(&g_af_ctrl.fail_zero, false);
        CHECK_OK(velri_slot_reset(slot0), "reg2 retry reset0");
        CHECK_OK(velri_slot_reset(slot1), "reg2 retry reset1");
        CHECK(!velri_slot_needs_reset(slot0) && !velri_slot_needs_reset(slot1), "reg2 recovered");
        CHECK_OK(velri_slot_run(slot0, nullptr, nullptr), "reg2 run after recovery");
        for (size_t i = 0U; i < n; ++i) CHECK(fabsf(hy[i] - 2.0f) < 1e-5f, "reg2 clean state");

        velri_slot_destroy(slot1);
        velri_slot_destroy(slot0);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 4. (#3 MEDIUM) Mid-upload cancel/error in slot_upload_inputs marks needs_reset. */
    {
        audit_fail_reset_ctrl();
        const size_t n = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg3 g");
        velri_storage_id s_st0 = add_f32_storage(g, VELRI_STORAGE_STATE, n, fail_dev);
        velri_storage_id s_st1 = add_f32_storage(g, VELRI_STORAGE_STATE, n, fail_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, fail_dev);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_1d_view(g, s_st0, n), add_1d_view(g, s_st1, n)},
            .outputs = {add_1d_view(g, s_y, n)},
            .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, fail_dev, nullptr), "reg3 op");

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "reg3 plan");
        CHECK_OK(velri_slot_create(plan, &slot), "reg3 slot");
        float hs0[16], hs1[16], hy[16] = {0};
        for (size_t i = 0U; i < n; ++i) {
            hs0[i] = 100.0f;
            hs1[i] = 200.0f;
        }
        CHECK_OK(velri_slot_bind_host(slot, s_st0, hs0, sizeof(hs0)), "reg3 st0");
        CHECK_OK(velri_slot_bind_host(slot, s_st1, hs1, sizeof(hs1)), "reg3 st1");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "reg3 y");

        /* Cancel right after state 0 uploads, before state 1 uploads. */
        velri_cancel_token tok;
        velri_cancel_init(&tok);
        g_af_ctrl.cancel_tok = &tok;
        atomic_store(&g_af_ctrl.cancel_upload_on, 1U);
        CHECK(velri_slot_run(slot, nullptr, &tok) == VELRI_ERR_CANCELLED, "reg3 mid-upload cancel");
        CHECK(velri_slot_needs_reset(slot), "reg3 mid-upload cancel sets needs_reset");
        CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_BUSY, "reg3 busy after cancel");
        audit_fail_reset_ctrl();
        CHECK_OK(velri_slot_reset(slot), "reg3 reset after cancel");

        /* Error during upload #2 (state 1) after state 0 uploaded. */
        atomic_store(&g_af_ctrl.fail_upload_on, 2U);
        CHECK(velri_slot_run(slot, nullptr, nullptr) == VELRI_ERR_EXEC, "reg3 mid-upload exec err");
        CHECK(velri_slot_needs_reset(slot), "reg3 mid-upload error sets needs_reset");
        audit_fail_reset_ctrl();
        CHECK_OK(velri_slot_reset(slot), "reg3 reset after err");

        for (size_t i = 0U; i < n; ++i) {
            hs0[i] = 5.0f;
            hs1[i] = 7.0f;
        }
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "reg3 clean run");
        for (size_t i = 0U; i < n; ++i) CHECK(fabsf(hy[i] - 12.0f) < 1e-5f, "reg3 fresh state");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 5. (#4 MEDIUM) Per-thread velri_slot_last_run_allocs isolation under concurrent slot_create. */
    {
        velri_mock_async_reset_ctrl();
        const size_t n = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg4 g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mock_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mock_dev);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g, s_x, n)}, .outputs = {add_1d_view(g, s_y, n)},
            .attr.axpby = {.alpha = 2.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, mock_dev, nullptr), "reg4 op");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "reg4 plan");
        CHECK_OK(velri_slot_create(plan, &slot), "reg4 slot");
        float hx[16], hy[16] = {0};
        for (size_t i = 0U; i < n; ++i) hx[i] = (float)(i + 1U);
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "reg4 x");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "reg4 y");

        atomic_store(&velri_mock_async_control()->delay_ms, 30U);
        slot_thread_args a = {.slot = slot, .st = VELRI_ERR_EXEC};
        velri_os_thread *th = nullptr;
        CHECK(velri_os_thread_spawn(&th, slot_runner_thread, &a), "reg4 spawn");
        velri_os_sleep_ms(5U);
        for (int k = 0; k < 4; ++k) {
            velri_slot *tmp = nullptr;
            CHECK_OK(velri_slot_create(plan, &tmp), "reg4 concurrent slot_create");
            velri_slot_destroy(tmp);
        }
        velri_os_thread_join(th);
        velri_mock_async_reset_ctrl();
        CHECK_OK(a.st, "reg4 run");
        CHECK(velri_slot_last_run_allocs(slot) == 0U,
              "reg4 concurrent ctx allocs do not contaminate slot last_run_allocs");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 6. (#6 MEDIUM) Anonymous cross-device tied weights (weight_name == nullptr, tie_to != nullptr). */
    {
        velri_graph *g = nullptr;
        velri_manifest m;
        velri_manifest_init(&m);
        CHECK_OK(velri_graph_create(&g), "reg6 g");
        velri_builder b;
        velri_b_init(&b, g, &m, mm_dev, mm_dev, nullptr, nullptr);
        velri_embedding_spec emb = {
            .token_weight = "tok.weight",
            .vocab_size = 8U,
            .dim = 4U,
            .max_seq_len = 2U,
            .dtype = VELRI_DTYPE_F32,
        };
        velri_tensor h = velri_block_embedding(&b, &emb);
        CHECK_OK(velri_b_status(&b), "reg6 emb");

        /* Tie anonymously on a different store device: must synthesize tok.weight@devN and reuse. */
        b.default_store_dev = mock_dev;
        const size_t wdims[2] = {8U, 4U};
        velri_tensor r1 = velri_b_weight_tied(&b, nullptr, "tok.weight", VELRI_DTYPE_F32, 2U, wdims);
        velri_tensor r2 = velri_b_weight_tied(&b, nullptr, "tok.weight", VELRI_DTYPE_F32, 2U, wdims);
        CHECK_OK(velri_b_status(&b), "reg6 anon cross-device tie");
        CHECK(r1.valid && r2.valid && r1.storage_id == r2.storage_id &&
                  r1.device_id == mock_dev && m.num_weights == 2U,
              "reg6 anon cross-device replica created once and reused");
        CHECK(strcmp(velri_manifest_weight_source(&m.weights[1]), "tok.weight") == 0,
              "reg6 replica preserves canonical source_name");

        velri_lm_head_spec lm = {
            .weight_name = nullptr,
            .tie_to = "tok.weight",
            .vocab_size = 8U,
            .dim = 4U,
            .dtype = VELRI_DTYPE_F32,
        };
        velri_tensor logits = velri_block_lm_head(&b, h, &lm);
        CHECK_OK(velri_b_status(&b), "reg6 lm_head anon cross-device tie");
        CHECK(logits.valid && m.num_weights == 2U, "reg6 lm_head reuses anon replica");

        velri_manifest_destroy(&m);
        velri_graph_destroy(g);
    }

    /* 7. (#7 LOW & #9 LOW) packed_mem effective min_align_bytes, host align match, unbound capture. */
    {
        atomic_store(&g_ap_ctrl.capture_calls, 0U);
        atomic_store(&g_ap_ctrl.saw_zero_size_binding, false);
        velri_graph *g_lo = nullptr, *g_hi = nullptr;
        CHECK_OK(velri_graph_create(&g_lo), "reg7 g_lo");
        CHECK_OK(velri_graph_create(&g_hi), "reg7 g_hi");

        /* Use STATE for x/y so both have live arenas during velri_slot_create and sw (unbound
         * packed_mem) is the sole unbound operand exercising #9 in capture_decode_graphs. */
        velri_storage_id sx = add_f32_storage(g_lo, VELRI_STORAGE_STATE, 4U, pack_dev);
        velri_storage_id sw = add_f32_storage(g_lo, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id sy = add_f32_storage(g_lo, VELRI_STORAGE_STATE, 4U, pack_dev);
        velri_op_desc op = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_lo, sx, 1U, 4U), add_2d_view(g_lo, sw, 4U, 4U)},
            .outputs = {add_2d_view(g_lo, sy, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_lo, &op, pack_dev, nullptr), "reg7 op lo");

        /* Borrower requiring higher host weight alignment (512 > 256 effective) on VELRI_ARENA_NONE. */
        velri_storage_id hx_id = add_f32_storage(g_hi, VELRI_STORAGE_STATE, 4U, pack_dev);
        velri_storage_desc hw_desc = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                                      .byte_size = 16U * sizeof(float), .align = 512U,
                                      .device_id = pack_dev};
        velri_storage_id hw_id = 0U;
        CHECK_OK(velri_graph_add_storage(g_hi, &hw_desc, &hw_id), "reg7 hw_id");
        velri_storage_id hy_id = add_f32_storage(g_hi, VELRI_STORAGE_STATE, 4U, pack_dev);
        velri_op_desc op_hi = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_hi, hx_id, 1U, 4U), add_2d_view(g_hi, hw_id, 4U, 4U)},
            .outputs = {add_2d_view(g_hi, hy_id, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_hi, &op_hi, pack_dev, nullptr), "reg7 op hi");

        velri_plan *p_lo = nullptr, *p_hi = nullptr;
        CHECK_OK(velri_plan_prepare_ex(ctx, g_lo, nullptr, VELRI_PLAN_PACK_WEIGHTS, &p_lo),
                 "reg7 packed_mem respects min_align_bytes=256");
        CHECK(velri_plan_weight_is_packed(p_lo, sw), "reg7 weight packed");
        velri_plan_options share_opt = {.share_weights_from = p_lo};
        CHECK(velri_plan_prepare(ctx, g_hi, &share_opt, &p_hi) == VELRI_ERR_INVALID,
              "reg7 under-aligned VELRI_ARENA_NONE shared host weight rejected");

        /* Creating slot before bind_weight_host must skip capture instead of passing byte_size=0. */
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(p_lo, &slot), "reg9 slot before weight bind");
        CHECK(atomic_load(&g_ap_ctrl.capture_calls) == 0U &&
                  !atomic_load(&g_ap_ctrl.saw_zero_size_binding),
              "reg9 unbound packed_mem skipped by capture_graph");

        float hx[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float hw[16] = {1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4};
        float hy[4] = {0};
        CHECK_OK(velri_plan_bind_weight_host(p_lo, sw, hw, sizeof(hw)), "reg9 bind w");
        velri_slot *slot2 = nullptr;
        CHECK_OK(velri_slot_create(p_lo, &slot2), "reg9 slot after weight bind");
        CHECK(atomic_load(&g_ap_ctrl.capture_calls) == 1U &&
                  !atomic_load(&g_ap_ctrl.saw_zero_size_binding),
              "reg9 bound packed_mem captures with non-zero byte_size");
        velri_slot_destroy(slot2);

        CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "reg9 bind x");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, sizeof(hy)), "reg9 bind y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "reg9 run");
        CHECK_OK(velri_slot_sync_state_to_host(slot, sy), "reg9 sync y");
        for (size_t i = 0U; i < 4U; ++i) {
            float exp_v = (float)((i + 1U) * (i + 1U));
            CHECK(fabsf(hy[i] - exp_v) < 1e-5f, "reg9 packed linear output exact");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(p_lo);
        velri_graph_destroy(g_hi);
        velri_graph_destroy(g_lo);
    }

    /* 8. Cross-slice alignment: non-causal sliding_window > 0 VELRI_OP_MASK in minimal_matops. */
    {
        const size_t rows = 4U, nh = 1U, max_ctx = 6U, n = rows * nh * max_ctx;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "reg_mask g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mm_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mm_dev);
        size_t d3[3] = {rows, nh, max_ctx};
        velri_tensor_view vx_t, vy_t;
        CHECK_OK(velri_tensor_view_contiguous(sx, VELRI_DTYPE_F32, 3U, d3, 0U, &vx_t), "mask vx");
        CHECK_OK(velri_tensor_view_contiguous(sy, VELRI_DTYPE_F32, 3U, d3, 0U, &vy_t), "mask vy");
        velri_view_id vx = 0U, vy = 0U;
        CHECK_OK(velri_graph_add_view(g, &vx_t, &vx), "add mask vx");
        CHECK_OK(velri_graph_add_view(g, &vy_t, &vy), "add mask vy");
        velri_op_desc mop = {
            .kind = VELRI_OP_MASK, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vy},
            .attr.mask = {.sliding_window = 2U, .causal = false},
        };
        CHECK_OK(velri_graph_add_op(g, &mop, mm_dev, nullptr), "add mask op");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "mask plan");
        CHECK_OK(velri_slot_create(plan, &slot), "mask slot");
        float hx[24], hy[24] = {0};
        for (size_t i = 0U; i < n; ++i) hx[i] = (float)(i + 1U);
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "mask bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, sizeof(hy)), "mask by");
        /* kv_pos=1, rows=4 => kv_end=5, max_j=5 (non-causal), min_j=5-2=3. */
        velri_step_params sp = {
            .has_seq_len = true, .seq_len_override = 4U,
            .has_kv_len = true, .kv_len_override = 1U,
        };
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "mask run");
        for (size_t t = 0U; t < rows; ++t) {
            for (size_t k = 0U; k < 5U; ++k) {
                float got = hy[t * max_ctx + k];
                if (k < 3U) {
                    CHECK(got <= -1.0e29f, "non-causal sw masks k < kv_end - sw");
                } else {
                    CHECK(fabsf(got - hx[t * max_ctx + k]) < 1e-5f,
                          "non-causal sw preserves k in [kv_end - sw, kv_end)");
                }
            }
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    velri_context_destroy(ctx);
    printf("  [PASS] Core audit regressions (#1, #2, #3, #4, #5, #6, #7, #9 + non-causal MASK).\n");
}

int main(void) {
    printf("=== Velri-lib Core & Backend Contract Suite ===\n");
    velri_backend_option opts[1] = {{.backend_name = "cpu", .key = "threads", .value = "4"}};
    velri_context_config cfg = {
        .options = opts,
        .num_options = 1U,
    };
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &ctx), "context_create");
    CHECK_OK(velri_context_register_backend(ctx, velri_mock_async_backend_vtable()),
             "register mock_async");

    velri_device_id cpu_dev = 0U, mock_dev = 0U, vk_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "mock_async", 0U, &mock_dev), "find mock_async:0");
    bool has_cpu = (velri_context_find_device(ctx, "cpu", 0U, &cpu_dev) == VELRI_OK);
    bool has_vk = (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) == VELRI_OK);

    test_validation_and_guards(ctx, has_cpu ? cpu_dev : mock_dev);
    test_shared_weights_and_resident_state(ctx, mock_dev);
    test_refcounted_lifetimes_and_graph_growth();
    test_errors_and_cancellation(ctx, cpu_dev, has_cpu, mock_dev);

    if (has_cpu) {
        test_standalone_mlp_two_concurrent_slots(ctx, cpu_dev, false);
        test_no_silent_cpu_fallback(ctx, mock_dev);
        test_cross_device_coherence_and_dedup(ctx, cpu_dev, mock_dev);
        test_shared_weights_and_shared_state_dual_plan(ctx, cpu_dev, mock_dev);
        test_concurrent_cpu_pools();
        CHECK_OK(velri_context_register_backend(ctx, &g_remote_w8a8_vt), "register remote linear");
        velri_device_id remote_dev = 0U;
        CHECK_OK(velri_context_find_device(ctx, g_remote_w8a8_vt.name, 0U, &remote_dev),
                 "find remote linear");
        test_w8a8_shared_with_remote(ctx, cpu_dev, remote_dev);
    }
    if (has_vk) {
        test_standalone_mlp_two_concurrent_slots(ctx, vk_dev, true);
    }
    if (has_cpu && has_vk) {
        test_hybrid_cpu_vulkan(ctx, cpu_dev);
    }
    test_minimal_matops_all_blocks(ctx, cpu_dev, has_cpu, vk_dev, has_vk);
    test_core_audit_regressions();

    velri_context_destroy(ctx);
    printf("=== All Core Contract Tests PASSED ===\n");
    return 0;
}
