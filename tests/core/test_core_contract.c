#include "minimal_matops_backend.h"
#include "mock_async_backend.h"
#include "os.h"
#include "reference.h"
#include "test_graph_helpers.h"
#include "velri_lib/backend_util.h"
#include "velri_lib/velri_lib.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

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
    velri_plan_options strict = {.allow_host_fallback = false};
    CHECK(velri_plan_prepare(ctx, g, &strict, &plan) == VELRI_ERR_UNSUPPORTED && !plan,
          "strict rejects without silent CPU fallback");
    velri_plan_options fb = {.allow_host_fallback = true};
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

    velri_plan_options share_opts = {.allow_host_fallback = false, .share_weights_from = dec_plan};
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
    /* pre_slot allocates ONLY scratch + input + output on mock_dev (3 arenas), NOT STATE (would be 4)! */
    CHECK(allocs_after_pre_slot - allocs_after_dec_slot == 3U,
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

static void build_tiny_transformer(velri_graph *g, vtest_tensor_list *weights,
                                   velri_storage_id *out_tok_in, velri_storage_id *out_logits,
                                   velri_device_id dev, const block_model_cfg *cfg, uint32_t max_t,
                                   uint32_t max_ctx, uint32_t vocab, uint32_t dim, uint32_t nh,
                                   uint32_t nkvh, uint32_t hd, uint32_t ff) {
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, dev, dev, &b), "tiny builder");

    uint64_t next_id = 1ULL;
    const size_t d_ids[1] = {max_t};
    const size_t d_tok[2] = {vocab, dim};
    const size_t d_pos[2] = {max_ctx, dim};
    const size_t d_norm[1] = {dim};
    const size_t q_dim = (size_t)nh * hd;
    const size_t kv_dim = (size_t)nkvh * hd;
    const bool has_bias = !cfg->gated_mlp;

    velri_tensor tok_ids = velri_b_input(b, VELRI_DTYPE_I32, 1U, d_ids);
    velri_tensor tok_w = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_tok,
                                          VTEST_ROLE_GENERIC);
    velri_tensor h = velri_b_gather(b, tok_w, tok_ids, 0U, max_t);
    if (!cfg->use_rope) {
        velri_tensor pos_w = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_pos,
                                              VTEST_ROLE_GENERIC);
        velri_tensor pos = velri_b_gather(b, pos_w, VELRI_TENSOR_NONE, 0U, max_t);
        h = velri_b_add_inplace(b, h, pos);
    }

    /* Norm 1 */
    velri_tensor nw1 = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                        VTEST_ROLE_NORM_WEIGHT);
    velri_tensor n1 = VELRI_TENSOR_NONE;
    if (cfg->gated_mlp) {
        n1 = velri_b_rmsnorm(b, h, nw1, 1e-5f, false);
    } else {
        velri_tensor nb1 = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                            VTEST_ROLE_GENERIC);
        n1 = velri_b_layernorm(b, h, nw1, nb1, 1e-5f);
    }

    /* Attention (dense or weight-absorbed latent KV) built purely on MatOps + velri_region_sdpa */
    velri_tensor a_out = VELRI_TENSOR_NONE;
    if (cfg->use_latent) {
        const size_t dq_w[2] = {q_dim, dim};
        const size_t dkv_w[2] = {kv_dim, dim};
        const size_t do_w[2] = {dim, q_dim};
        const size_t dh_c[3] = {max_ctx, 1U, dim};
        velri_tensor wq = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, dq_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor wk = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, dkv_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor wv = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, dkv_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor q = velri_b_linear(b, n1, wq, VELRI_TENSOR_NONE);
        velri_tensor q_abs =
            velri_b_batched_linear(b, q, wk, VELRI_TENSOR_NONE, nh, nkvh, hd, dim, true);
        velri_tensor hc = velri_b_state_ex(b, next_id++, VELRI_DTYPE_F32, 3U, dh_c,
                                           VELRI_STORAGE_FLAG_NO_ZERO_INIT);
        const velri_sdpa_params sp = {
            .n_heads = nh,
            .n_kv_heads = 1U,
            .head_dim_k = dim,
            .head_dim_v = dim,
            .sliding_window = cfg->sliding_window,
            .scale = 1.0f / sqrtf((float)hd),
            .causal = true,
            .inplace_q = true,
        };
        velri_tensor h_bar = velri_region_sdpa(b, q_abs, n1, n1, hc, hc, &sp);
        velri_tensor attn =
            velri_b_batched_linear(b, h_bar, wv, VELRI_TENSOR_NONE, nh, nkvh, dim, hd, false);
        velri_tensor wo = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, do_w,
                                           VTEST_ROLE_GENERIC);
        a_out = velri_b_linear(b, attn, wo, VELRI_TENSOR_NONE);
    } else {
        const bool fused_qkv = !cfg->use_rope;
        velri_tensor q = VELRI_TENSOR_NONE, k = VELRI_TENSOR_NONE, v = VELRI_TENSOR_NONE;
        if (fused_qkv) {
            const size_t qkv_dim = q_dim + 2U * kv_dim;
            const size_t dw[2] = {qkv_dim, dim};
            const size_t db[1] = {qkv_dim};
            velri_tensor w = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, dw,
                                              VTEST_ROLE_GENERIC);
            velri_tensor bi =
                has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, db,
                                            VTEST_ROLE_GENERIC)
                         : VELRI_TENSOR_NONE;
            velri_tensor qkv = velri_b_linear(b, n1, w, bi);
            q = velri_b_subview_2d_cols(b, qkv, 0U, q_dim);
            k = velri_b_subview_2d_cols(b, qkv, q_dim, kv_dim);
            v = velri_b_subview_2d_cols(b, qkv, q_dim + kv_dim, kv_dim);
        } else {
            const size_t dqw[2] = {q_dim, dim}, dqb[1] = {q_dim};
            const size_t dkvw[2] = {kv_dim, dim}, dkvb[1] = {kv_dim};
            velri_tensor wq = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, dqw,
                                               VTEST_ROLE_GENERIC);
            velri_tensor bq =
                has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, dqb,
                                            VTEST_ROLE_GENERIC)
                         : VELRI_TENSOR_NONE;
            velri_tensor wk = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U,
                                               dkvw, VTEST_ROLE_GENERIC);
            velri_tensor bk =
                has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, dkvb,
                                            VTEST_ROLE_GENERIC)
                         : VELRI_TENSOR_NONE;
            velri_tensor wv = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U,
                                               dkvw, VTEST_ROLE_GENERIC);
            velri_tensor bv =
                has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, dkvb,
                                            VTEST_ROLE_GENERIC)
                         : VELRI_TENSOR_NONE;
            q = velri_b_linear(b, n1, wq, bq);
            k = velri_b_linear(b, n1, wk, bk);
            v = velri_b_linear(b, n1, wv, bv);
        }
        if (cfg->use_rope) {
            const size_t drope[2] = {max_ctx, hd / 2U};
            velri_tensor cos_t = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U,
                                                  drope, VTEST_ROLE_ROPE_COS);
            velri_tensor sin_t = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U,
                                                  drope, VTEST_ROLE_ROPE_SIN);
            velri_tensor q3 = velri_b_reshape_2d_to_3d(b, q, nh, hd);
            velri_tensor k3 = velri_b_reshape_2d_to_3d(b, k, nkvh, hd);
            (void)velri_b_rope_inplace(b, q3, cos_t, sin_t, hd, 0U, VELRI_ROPE_HALF);
            (void)velri_b_rope_inplace(b, k3, cos_t, sin_t, hd, 0U, VELRI_ROPE_HALF);
        }
        bool ring_kv = false;
        size_t kv_slots = vtest_ring_kv_slots(max_ctx, cfg->sliding_window, 0U, max_t, &ring_kv);
        const size_t dkv_c[3] = {kv_slots, nkvh, hd};
        velri_dtype kv_dt = cfg->f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
        velri_tensor kc =
            velri_b_state_ex(b, next_id++, kv_dt, 3U, dkv_c, VELRI_STORAGE_FLAG_NO_ZERO_INIT);
        velri_tensor vc =
            velri_b_state_ex(b, next_id++, kv_dt, 3U, dkv_c, VELRI_STORAGE_FLAG_NO_ZERO_INIT);
        const velri_sdpa_params sp = {
            .n_heads = nh,
            .n_kv_heads = nkvh,
            .head_dim_k = hd,
            .head_dim_v = hd,
            .sliding_window = cfg->sliding_window,
            .max_ctx = ring_kv ? max_ctx : 0U,
            .causal = true,
            .ring_kv = ring_kv,
        };
        velri_tensor attn = velri_region_sdpa(b, q, k, v, kc, vc, &sp);
        const size_t do_w[2] = {dim, q_dim}, do_b[1] = {dim};
        velri_tensor wo = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, do_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor bo =
            has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, do_b,
                                        VTEST_ROLE_GENERIC)
                     : VELRI_TENSOR_NONE;
        a_out = velri_b_linear(b, attn, wo, bo);
    }
    h = velri_b_add_inplace(b, h, a_out);

    /* Norm 2 + FFN */
    velri_tensor nw2 = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                        VTEST_ROLE_NORM_WEIGHT);
    velri_tensor n2 = VELRI_TENSOR_NONE;
    if (cfg->gated_mlp) {
        n2 = velri_b_rmsnorm(b, h, nw2, 1e-5f, false);
    } else {
        velri_tensor nb2 = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                            VTEST_ROLE_GENERIC);
        n2 = velri_b_layernorm(b, h, nw2, nb2, 1e-5f);
    }
    const size_t d_up_w[2] = {ff, dim}, d_up_b[1] = {ff};
    const size_t d_dn_w[2] = {dim, ff}, d_dn_b[1] = {dim};
    velri_tensor f_h = VELRI_TENSOR_NONE;
    if (cfg->gated_mlp) {
        velri_tensor wg = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_up_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor wu = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_up_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor g_t = velri_b_linear(b, n2, wg, VELRI_TENSOR_NONE);
        velri_tensor u_t = velri_b_linear(b, n2, wu, VELRI_TENSOR_NONE);
        const velri_gated_act_params gp = {
            .act_kind = VELRI_ACT_SILU,
            .clamp_limit = cfg->clamp_limit,
            .inplace_gate = true,
            .quantize_out = false,
        };
        f_h = velri_region_gated_act(b, g_t, u_t, &gp, nullptr, nullptr);
    } else {
        velri_tensor wu = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_up_w,
                                           VTEST_ROLE_GENERIC);
        velri_tensor bu = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_up_b,
                                           VTEST_ROLE_GENERIC);
        f_h = velri_b_linear(b, n2, wu, bu);
        f_h = velri_b_activation_inplace(b, f_h, VELRI_ACT_GELU_TANH);
    }
    velri_tensor wd = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 2U, d_dn_w,
                                       VTEST_ROLE_GENERIC);
    velri_tensor bd_w =
        has_bias ? vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_dn_b,
                                    VTEST_ROLE_GENERIC)
                 : VELRI_TENSOR_NONE;
    velri_tensor f_out = velri_b_linear(b, f_h, wd, bd_w);
    h = velri_b_add_inplace(b, h, f_out);

    /* Final norm + tied linear output */
    h = velri_b_copy_last_row(b, h);
    velri_tensor nwf = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                        VTEST_ROLE_NORM_WEIGHT);
    velri_tensor nf = VELRI_TENSOR_NONE;
    if (cfg->gated_mlp) {
        nf = velri_b_rmsnorm(b, h, nwf, 1e-5f, false);
    } else {
        velri_tensor nbf = vtest_add_weight(b, dev, weights, next_id++, VELRI_DTYPE_F32, 1U, d_norm,
                                            VTEST_ROLE_GENERIC);
        nf = velri_b_layernorm(b, h, nwf, nbf, 1e-5f);
    }
    const size_t d_log[2] = {nf.dims[0], vocab};
    velri_tensor logits = velri_b_output(b, VELRI_DTYPE_F32, 2U, d_log);
    logits.is_seq_dynamic = nf.is_seq_dynamic;
    (void)velri_b_linear_into(b, nf, tok_w, VELRI_TENSOR_NONE, logits);

    CHECK_OK(velri_b_status(b), "build_tiny_transformer");
    velri_b_destroy(b);
    *out_tok_in = tok_ids.storage_id;
    *out_logits = logits.storage_id;
    CHECK(velri_graph_region_count(g) == (cfg->gated_mlp ? 2U : 1U),
          "sdpa + optional gated_act emit semantic regions over pure MatOps");
}

static size_t run_tiny_transformer_on(velri_context *ctx, velri_device_id dev,
                                      const block_model_cfg *cfg, const int32_t *prefill_ids,
                                      size_t prefill_n, int32_t dec_id, uint64_t seed,
                                      float *out_pre_logits, float *out_dec_logits,
                                      uint32_t vocab) {
    const uint32_t max_t = 6U, max_ctx = 16U, dim = 32U, nh = 4U, nkvh = 2U, hd = 8U, ff = 48U;
    velri_graph *g = nullptr;
    vtest_tensor_list weights;
    vtest_list_init(&weights);
    velri_storage_id tok_in = VELRI_INVALID_ID, logits_out = VELRI_INVALID_ID;
    CHECK_OK(velri_graph_create(&g), "mm graph");
    build_tiny_transformer(g, &weights, &tok_in, &logits_out, dev, cfg, max_t, max_ctx, vocab, dim,
                           nh, nkvh, hd, ff);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "mm prepare");
    velri_memory_report rep;
    CHECK_OK(velri_plan_memory_report(plan, &rep), "mm report");
    size_t scratch_unpacked = rep.devices[dev].scratch_unpacked_bytes;

    /* Deterministically populate every weight by its stable tag. */
    float **wbufs = (float **)calloc(weights.count ? weights.count : 1U, sizeof(*wbufs));
    CHECK(wbufs != nullptr, "wbufs");
    for (uint32_t i = 0U; i < weights.count; ++i) {
        const vtest_tensor_rec *e = &weights.items[i];
        size_t elems = vtest_rec_elems(e);
        wbufs[i] = (float *)calloc(elems, sizeof(float));
        CHECK(wbufs[i] != nullptr, "wbuf");
        uint64_t rng = seed ^ ((uint64_t)e->tag * 0x9E3779B97F4A7C15ULL);
        if (e->role == VTEST_ROLE_ROPE_COS) {
            for (size_t k = 0U; k < elems; ++k) wbufs[i][k] = cosf((float)k * 0.13f);
        } else if (e->role == VTEST_ROLE_ROPE_SIN) {
            for (size_t k = 0U; k < elems; ++k) wbufs[i][k] = sinf((float)k * 0.13f);
        } else if (e->role == VTEST_ROLE_NORM_WEIGHT) {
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
    CHECK_OK(velri_slot_bind_host(slot, tok_in, ids, sizeof(ids)), "bind ids");
    CHECK_OK(velri_slot_bind_host(slot, logits_out, out_pre_logits, vocab * sizeof(float)), "bind out");
    velri_step_params sp_pre = {
        .has_seq_len = true, .seq_len_override = prefill_n,
        .has_pos_offset = true, .pos_offset_override = 0U,
        .has_kv_len = true, .kv_len_override = 0U,
    };
    CHECK_OK(velri_slot_run(slot, &sp_pre, nullptr), "run prefill");

    ids[0] = dec_id;
    CHECK_OK(velri_slot_bind_host(slot, logits_out, out_dec_logits, vocab * sizeof(float)), "bind dec out");
    velri_step_params sp_dec = {
        .has_seq_len = true, .seq_len_override = 1U,
        .has_pos_offset = true, .pos_offset_override = prefill_n,
        .has_kv_len = true, .kv_len_override = prefill_n,
    };
    CHECK_OK(velri_slot_run(slot, &sp_dec, nullptr), "run decode");

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    for (uint32_t i = 0U; i < weights.count; ++i) free(wbufs[i]);
    free(wbufs);
    vtest_list_destroy(&weights);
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

typedef struct {
    const void *reject_ptr;
    size_t reject_bytes;
    atomic_bool reject_all;
    atomic_bool fail_shared_alloc;
    atomic_uint import_calls;
    atomic_uint shared_alloc_calls;
    atomic_uint free_calls;
    atomic_bool saw_promoted_import;
} audit_uva_ctrl;

static audit_uva_ctrl g_auva_ctrl;

static void auva_reset_ctrl(void) {
    g_auva_ctrl.reject_ptr = nullptr;
    g_auva_ctrl.reject_bytes = 0U;
    atomic_store(&g_auva_ctrl.reject_all, false);
    atomic_store(&g_auva_ctrl.fail_shared_alloc, false);
    atomic_store(&g_auva_ctrl.import_calls, 0U);
    atomic_store(&g_auva_ctrl.shared_alloc_calls, 0U);
    atomic_store(&g_auva_ctrl.free_calls, 0U);
    atomic_store(&g_auva_ctrl.saw_promoted_import, false);
}

static velri_status auva_caps(const velri_backend_device *dev, velri_device_caps *out) {
    (void)dev;
    memset(out, 0, sizeof(*out));
    snprintf(out->backend_name, sizeof(out->backend_name), "audit_uva_acc");
    snprintf(out->device_name, sizeof(out->device_name), "audit_uva_acc:0");
    out->is_host_memory = false;
    out->is_uma = false;
    out->min_align_bytes = 64U;
    out->supports_direct_host_access = true;
    out->supports_host_ptr_import = true;
    out->host_ptr_import_align = 4096U;
    out->supports_async_transfer = true;
    return VELRI_OK;
}
static velri_status auva_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                               velri_arena_kind arena, void **out) {
    (void)dev;
    (void)arena;
    size_t a = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + a - 1U) & ~(a - 1U)) : a;
    void *p = velri_os_aligned_alloc(a, sz);
    if (!p) return VELRI_ERR_NOMEM;
    memset(p, 0, sz);
    *out = p;
    return VELRI_OK;
}
static void auva_free(velri_backend_device *dev, void *h) {
    (void)dev;
    if (h) {
        atomic_fetch_add(&g_auva_ctrl.free_calls, 1U);
        velri_os_aligned_free(h);
    }
}
static velri_status auva_query(const velri_backend_device *dev, const velri_resolved_op *op) {
    (void)dev;
    if (!op) return VELRI_ERR_UNSUPPORTED;
    if (op->kind == VELRI_OP_LINEAR && op->inputs[0].dtype == VELRI_DTYPE_F32) return VELRI_OK;
    if (op->kind == VELRI_OP_VEC_AXPBY && op->inputs[0].dtype == VELRI_DTYPE_F32) return VELRI_OK;
    return VELRI_ERR_UNSUPPORTED;
}
static velri_status auva_import_host_ptr(velri_backend_device *dev, const void *host_ptr,
                                         size_t bytes, bool read_only, void **out_handle,
                                         size_t *out_base_offset) {
    (void)dev;
    (void)read_only;
    atomic_fetch_add(&g_auva_ctrl.import_calls, 1U);
    if (atomic_load(&g_auva_ctrl.reject_all) || host_ptr == g_auva_ctrl.reject_ptr ||
        (g_auva_ctrl.reject_bytes != 0U && bytes == g_auva_ctrl.reject_bytes)) {
        *out_handle = nullptr;
        *out_base_offset = 0U;
        return VELRI_ERR_UNSUPPORTED;
    }
    if (g_auva_ctrl.reject_ptr != nullptr) {
        atomic_store(&g_auva_ctrl.saw_promoted_import, true);
    }
    void *h = velri_os_aligned_alloc(64U, 64U);
    if (!h) return VELRI_ERR_NOMEM;
    *out_handle = h;
    *out_base_offset = 0U;
    return VELRI_OK;
}
static velri_status auva_alloc_shared_host(velri_backend_device *dev, size_t bytes, size_t align,
                                           void **out_handle, void **out_host_ptr) {
    (void)dev;
    atomic_fetch_add(&g_auva_ctrl.shared_alloc_calls, 1U);
    if (atomic_load(&g_auva_ctrl.fail_shared_alloc)) {
        *out_handle = nullptr;
        *out_host_ptr = nullptr;
        return VELRI_ERR_NOMEM;
    }
    size_t a = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + a - 1U) & ~(a - 1U)) : a;
    void *h = velri_os_aligned_alloc(a, sz);
    if (!h) return VELRI_ERR_NOMEM;
    memset(h, 0, sz);
    *out_handle = h;
    *out_host_ptr = h;
    return VELRI_OK;
}
static velri_status auva_copy_uva_async(velri_backend_device *dev, const velri_buffer_binding *dst,
                                        const velri_buffer_binding *src_uva, size_t bytes) {
    (void)dev;
    (void)dst;
    (void)src_uva;
    (void)bytes;
    return VELRI_OK;
}
static velri_status auva_apply_program_options(const velri_backend_device *dev,
                                               const velri_backend_option *opts, uint32_t num_opts,
                                               velri_device_caps *io_caps) {
    (void)dev;
    for (uint32_t i = 0U; i < num_opts; ++i) {
        if (!opts[i].backend_name || strcmp(opts[i].backend_name, "audit_uva_acc") != 0) {
            return VELRI_ERR_INVALID;
        }
        if (opts[i].key && strcmp(opts[i].key, "prefill-chunk-size") == 0 && opts[i].value) {
            io_caps->preferred_prefill_chunk = (uint32_t)strtoul(opts[i].value, nullptr, 10);
        }
    }
    return VELRI_OK;
}
static const velri_backend_vtable g_audit_uva_acc_vt = {
    .name = "audit_uva_acc",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = af_enum,
    .open_device = af_open,
    .query_caps = auva_caps,
    .close_device = af_close,
    .alloc = auva_alloc,
    .free = auva_free,
    .copy_to_ram = ap_to_ram,
    .copy_from_ram = ap_from_ram,
    .query_operation = auva_query,
    .submit = ap_submit,
    .alloc_shared_host = auva_alloc_shared_host,
    .import_host_ptr = auva_import_host_ptr,
    .copy_uva_to_device_async = auva_copy_uva_async,
    .apply_program_options = auva_apply_program_options,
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

    /* 9. Wave 1: VELRI_PLAN_DRY_RUN (0 device allocs, exact memory report) & skip_outputs. */
    {
        velri_mock_async_reset_ctrl();
        const size_t n = 32U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w1 g");
        velri_storage_id s_x = add_f32_storage(g, VELRI_STORAGE_INPUT, n, mock_dev);
        velri_storage_id s_w = add_f32_storage(g, VELRI_STORAGE_WEIGHT, n, mock_dev);
        velri_storage_id s_st = add_f32_storage(g, VELRI_STORAGE_STATE, n, mock_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, n, mock_dev);
        velri_view_id vx = add_1d_view(g, s_x, n);
        velri_view_id vw = add_1d_view(g, s_w, n);
        velri_view_id vst = add_1d_view(g, s_st, n);
        velri_view_id vy = add_1d_view(g, s_y, n);

        /* op0 updates STATE: st = st + x; op1 writes OUTPUT tail: y = st + w. */
        velri_op_desc op0 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vst, vx}, .outputs = {vst}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        velri_op_desc op1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vst, vw}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op0, mock_dev, nullptr), "w1 op0");
        CHECK_OK(velri_graph_add_op(g, &op1, mock_dev, nullptr), "w1 op1");

        velri_plan *dry_plan = nullptr;
        velri_plan *real_plan = nullptr;
        CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_DRY_RUN, &dry_plan), "w1 dry");
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &real_plan), "w1 real");

        velri_memory_report drep, rrep;
        CHECK_OK(velri_plan_memory_report(dry_plan, &drep), "w1 dry rep");
        CHECK_OK(velri_plan_memory_report(real_plan, &rrep), "w1 real rep");
        CHECK(drep.total_physical_bytes == rrep.total_physical_bytes &&
                  drep.devices[mock_dev].weight_bytes == rrep.devices[mock_dev].weight_bytes &&
                  drep.devices[mock_dev].state_bytes == rrep.devices[mock_dev].state_bytes,
              "w1 dry-run memory report matches real plan exactly");

        float hx[32], hw[32], hy[32];
        for (size_t i = 0U; i < n; ++i) {
            hx[i] = 1.0f;
            hw[i] = 10.0f;
            hy[i] = -99.0f;
        }
        CHECK(velri_plan_bind_weight_host(dry_plan, s_w, hw, sizeof(hw)) == VELRI_ERR_INVALID,
              "w1 dry-run rejects bind_weight_host");
        velri_slot *bad_slot = nullptr;
        CHECK(velri_slot_create(dry_plan, &bad_slot) == VELRI_ERR_INVALID && !bad_slot,
              "w1 dry-run rejects slot_create");

        CHECK_OK(velri_plan_bind_weight_host(real_plan, s_w, hw, sizeof(hw)), "w1 bind w");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(real_plan, &slot), "w1 slot");
        CHECK_OK(velri_slot_bind_host(slot, s_x, hx, sizeof(hx)), "w1 bx");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "w1 by");

        /* Run with skip_outputs=true: op0 updates state (0->1), op1 skipped, hy untouched (-99). */
        velri_mock_async_ctrl *mc = velri_mock_async_control();
        velri_mock_async_reset_ctrl();
        velri_step_params sp_skip = {.skip_outputs = true};
        CHECK_OK(velri_slot_run(slot, &sp_skip, nullptr), "w1 skip_outputs run");
        CHECK(atomic_load(&mc->total_submitted) == 1U, "w1 skip_outputs skipped tail op1");
        CHECK(hy[0] == -99.0f, "w1 skip_outputs did not download output buffer");

        /* Next run with skip_outputs=false: state 1->2, op1 computes 2+10 = 12! */
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w1 full run");
        CHECK(atomic_load(&mc->total_submitted) == 3U, "w1 full run executed op0 + op1");
        for (size_t i = 0U; i < n; ++i) {
            CHECK(fabsf(hy[i] - 12.0f) < 1e-5f, "w1 full run sees state accumulated during skipped step");
        }

        velri_slot_destroy(slot);
        velri_plan_destroy(real_plan);
        velri_plan_destroy(dry_plan);
        velri_graph_destroy(g);
    }

    /* 12. (R2-C1) Backend Contract v6 ABI: apply_program_options at end & stale vtables rejected. */
    {
        static_assert(VELRI_BACKEND_CONTRACT_VERSION == 6U,
                      "Backend contract version must be bumped to 6");
        static_assert(offsetof(velri_backend_vtable, apply_program_options) >
                          offsetof(velri_backend_vtable, argmax_f32),
                      "apply_program_options must reside at the end of velri_backend_vtable");
        velri_backend_vtable legacy_v5 = *velri_minimal_matops_backend_vtable();
        legacy_v5.name = "legacy_v5_backend";
        legacy_v5.contract_version = 5U;
        CHECK(velri_context_register_backend(ctx, &legacy_v5) == VELRI_ERR_INVALID,
              "vtable declaring contract_version=5 must be rejected");
        velri_device_id missing_dev = 0U;
        CHECK(velri_context_find_device(ctx, "legacy_v5_backend", 0U, &missing_dev) ==
                  VELRI_ERR_NOT_FOUND,
              "rejected v5 backend must not register any devices");
    }

    /* 13. (R2-C4 & R3-C1) UVA host-weight promotion, packed-weight UVA exclusivity, and
     *     shared-weight UVA mask/import atomicity on failed peer prepare. */
    {
        CHECK_OK(velri_context_register_backend(ctx, &g_audit_uva_acc_vt), "reg audit_uva_acc");
        velri_device_id uva_acc = 0U;
        CHECK_OK(velri_context_find_device(ctx, "audit_uva_acc", 0U, &uva_acc), "find uva_acc");

        float orig_w[16] = {1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4};
        float orig_b[4] = {0.25f, 0.5f, 0.75f, 1.0f};

        /* R2-C4 reachable invariant: even when VELRI_PLAN_PACK_WEIGHTS is requested, an
         * accelerator consumer disables weight packing so the weight remains raw-layout and
         * promotes once to a page-aligned RW host buffer on direct import failure (never
         * duplicating packed + unpacked RAM). */
        velri_graph *g_unpacked = nullptr;
        CHECK_OK(velri_graph_create(&g_unpacked), "r2c4 g_unpacked");
        velri_storage_id ux = add_f32_storage(g_unpacked, VELRI_STORAGE_INPUT, 4U, pack_dev);
        velri_storage_id uw = add_f32_storage(g_unpacked, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id uy_cpu = add_f32_storage(g_unpacked, VELRI_STORAGE_OUTPUT, 4U, pack_dev);
        velri_storage_id uy_acc = add_f32_storage(g_unpacked, VELRI_STORAGE_OUTPUT, 4U, uva_acc);
        velri_op_desc uop_cpu = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_unpacked, ux, 1U, 4U), add_2d_view(g_unpacked, uw, 4U, 4U)},
            .outputs = {add_2d_view(g_unpacked, uy_cpu, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        velri_op_desc uop_acc = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_unpacked, ux, 1U, 4U), add_2d_view(g_unpacked, uw, 4U, 4U)},
            .outputs = {add_2d_view(g_unpacked, uy_acc, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_unpacked, &uop_cpu, pack_dev, nullptr), "r2c4 cpu op");
        CHECK_OK(velri_graph_add_op(g_unpacked, &uop_acc, uva_acc, nullptr), "r2c4 acc op");
        velri_plan *p_unpacked = nullptr;
        CHECK_OK(velri_plan_prepare_ex(ctx, g_unpacked, nullptr, VELRI_PLAN_PACK_WEIGHTS,
                                       &p_unpacked),
                 "r2c4 p_unpacked");
        CHECK(!velri_plan_weight_is_packed(p_unpacked, uw),
              "r2c4 accelerator consumer disables weight packing");

        auva_reset_ctrl();
        g_auva_ctrl.reject_ptr = orig_w;
        CHECK_OK(velri_plan_bind_weight_host(p_unpacked, uw, orig_w, sizeof(orig_w)),
                 "r2c4 bind unpacked");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 2U,
              "r2c4 unpacked weight retries import with promoted RW copy");
        CHECK(atomic_load(&g_auva_ctrl.saw_promoted_import),
              "r2c4 unpacked weight promoted copy imported");
        CHECK(velri_plan_weight_is_uva_imported(p_unpacked, uw),
              "r2c4 unpacked weight marked UVA imported");
        CHECK(!velri_plan_weight_is_borrowed(p_unpacked, uw),
              "r2c4 promoted unpacked weight is not borrowed");
        velri_plan_destroy(p_unpacked);
        velri_graph_destroy(g_unpacked);

        /* R3-C1 regression: bound packed CPU owner + failing direct-host accelerator peer MUST
         * return VELRI_ERR_INVALID without leaking UVA/DMA masks or imports onto the owner,
         * and the owner must remain bindable even if the accelerator cannot import/alloc. */
        velri_graph *g_pack = nullptr, *g_peer_uva = nullptr, *g_peer_dma = nullptr,
                    *g_peer_ok = nullptr;
        CHECK_OK(velri_graph_create(&g_pack), "r3c1 g_pack");
        velri_storage_id px = add_f32_storage(g_pack, VELRI_STORAGE_INPUT, 4U, pack_dev);
        velri_storage_id pw = add_f32_storage(g_pack, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id pb = add_f32_storage(g_pack, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id py = add_f32_storage(g_pack, VELRI_STORAGE_OUTPUT, 4U, pack_dev);
        velri_op_desc pop = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_pack, px, 1U, 4U), add_2d_view(g_pack, pw, 4U, 4U),
                       add_1d_view(g_pack, pb, 4U)},
            .outputs = {add_2d_view(g_pack, py, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_pack, &pop, pack_dev, nullptr), "r3c1 pack op");
        velri_plan *p_pack = nullptr;
        CHECK_OK(velri_plan_prepare_ex(ctx, g_pack, nullptr, VELRI_PLAN_PACK_WEIGHTS, &p_pack),
                 "r3c1 p_pack");
        CHECK(velri_plan_weight_is_packed(p_pack, pw), "r3c1 owner matrix weight is packed");
        CHECK(!velri_plan_weight_is_packed(p_pack, pb), "r3c1 owner bias weight is unpacked");

        auva_reset_ctrl();
        CHECK_OK(velri_plan_bind_weight_host(p_pack, pw, orig_w, sizeof(orig_w)),
                 "r3c1 bind owner packed w");
        CHECK_OK(velri_plan_bind_weight_host(p_pack, pb, orig_b, sizeof(orig_b)),
                 "r3c1 bind owner unpacked b");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 0U &&
                  atomic_load(&g_auva_ctrl.shared_alloc_calls) == 0U,
              "r3c1 owner bind triggers zero accelerator UVA imports");
        CHECK(!velri_plan_weight_is_uva_imported(p_pack, pw) &&
                  !velri_plan_weight_is_uva_imported(p_pack, pb),
              "r3c1 owner weights start non-UVA");
        CHECK(velri_plan_weight_is_borrowed(p_pack, pb), "r3c1 owner bias starts borrowed");

        /* Direct-host UVA peer (rows=1 -> uva_peer_mask on both aw and ab) fails INVALID. */
        CHECK_OK(velri_graph_create(&g_peer_uva), "r3c1 g_peer_uva");
        velri_storage_id ax = add_f32_storage(g_peer_uva, VELRI_STORAGE_INPUT, 4U, uva_acc);
        velri_storage_id aw = add_f32_storage(g_peer_uva, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id ab = add_f32_storage(g_peer_uva, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id ay = add_f32_storage(g_peer_uva, VELRI_STORAGE_OUTPUT, 4U, uva_acc);
        velri_op_desc aop = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_peer_uva, ax, 1U, 4U), add_2d_view(g_peer_uva, aw, 4U, 4U),
                       add_1d_view(g_peer_uva, ab, 4U)},
            .outputs = {add_2d_view(g_peer_uva, ay, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_peer_uva, &aop, uva_acc, nullptr), "r3c1 peer uva op");
        velri_plan_options share_opt = {.share_weights_from = p_pack};
        velri_plan *p_peer = nullptr;
        auva_reset_ctrl();
        CHECK(velri_plan_prepare(ctx, g_peer_uva, &share_opt, &p_peer) == VELRI_ERR_INVALID,
              "r3c1 direct-host accelerator peer sharing packed weight must fail INVALID");
        CHECK(p_peer == nullptr, "r3c1 failed peer plan output is null");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 0U &&
                  atomic_load(&g_auva_ctrl.shared_alloc_calls) == 0U,
              "r3c1 failed direct-host peer must not import/alloc UVA on owner");
        CHECK(!velri_plan_weight_is_uva_imported(p_pack, pw) &&
                  !velri_plan_weight_is_uva_imported(p_pack, pb),
              "r3c1 owner UVA import flags unchanged after failed direct-host peer");
        CHECK(velri_plan_weight_is_borrowed(p_pack, pb),
              "r3c1 owner bias remains borrowed after failed direct-host peer");

        /* Streamed DMA-UVA peer (rows=2 -> dma_uva_peer_mask on aw) also fails INVALID cleanly. */
        CHECK_OK(velri_graph_create(&g_peer_dma), "r3c1 g_peer_dma");
        velri_storage_id dx = add_f32_storage(g_peer_dma, VELRI_STORAGE_INPUT, 8U, uva_acc);
        velri_storage_id dw = add_f32_storage(g_peer_dma, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id db = add_f32_storage(g_peer_dma, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id dy = add_f32_storage(g_peer_dma, VELRI_STORAGE_OUTPUT, 8U, uva_acc);
        velri_op_desc dop = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_peer_dma, dx, 2U, 4U), add_2d_view(g_peer_dma, dw, 4U, 4U),
                       add_1d_view(g_peer_dma, db, 4U)},
            .outputs = {add_2d_view(g_peer_dma, dy, 2U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_peer_dma, &dop, uva_acc, nullptr), "r3c1 peer dma op");
        auva_reset_ctrl();
        CHECK(velri_plan_prepare(ctx, g_peer_dma, &share_opt, &p_peer) == VELRI_ERR_INVALID,
              "r3c1 DMA-UVA peer sharing packed weight must fail INVALID");
        CHECK(p_peer == nullptr, "r3c1 failed DMA peer plan output is null");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 0U &&
                  atomic_load(&g_auva_ctrl.shared_alloc_calls) == 0U,
              "r3c1 failed DMA peer must not import/alloc UVA on owner");

        /* Rebind owner while accelerator rejects all UVA attaches: proves no mask leaked. */
        auva_reset_ctrl();
        atomic_store(&g_auva_ctrl.reject_all, true);
        atomic_store(&g_auva_ctrl.fail_shared_alloc, true);
        CHECK_OK(velri_plan_bind_weight_host(p_pack, pw, orig_w, sizeof(orig_w)),
                 "r3c1 owner packed weight still binds after failed peers");
        CHECK_OK(velri_plan_bind_weight_host(p_pack, pb, orig_b, sizeof(orig_b)),
                 "r3c1 owner bias weight still binds after failed peers");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 0U &&
                  atomic_load(&g_auva_ctrl.shared_alloc_calls) == 0U,
              "r3c1 owner rebind touches zero accelerator UVA hooks (masks unchanged)");

        /* Valid peer sharing p_pack: packed pw stays on pack_dev; unpacked pb attaches UVA. */
        CHECK_OK(velri_graph_create(&g_peer_ok), "r3c1 g_peer_ok");
        velri_storage_id ox = add_f32_storage(g_peer_ok, VELRI_STORAGE_INPUT, 4U, pack_dev);
        velri_storage_id ow = add_f32_storage(g_peer_ok, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id ob = add_f32_storage(g_peer_ok, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id ot = add_f32_storage(g_peer_ok, VELRI_STORAGE_SCRATCH, 4U, pack_dev);
        velri_storage_id oy = add_f32_storage(g_peer_ok, VELRI_STORAGE_OUTPUT, 4U, uva_acc);
        velri_op_desc olin = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_peer_ok, ox, 1U, 4U), add_2d_view(g_peer_ok, ow, 4U, 4U)},
            .outputs = {add_2d_view(g_peer_ok, ot, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        velri_op_desc oadd = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_peer_ok, ot, 4U), add_1d_view(g_peer_ok, ob, 4U)},
            .outputs = {add_1d_view(g_peer_ok, oy, 4U)},
            .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g_peer_ok, &olin, pack_dev, nullptr), "r3c1 ok lin");
        CHECK_OK(velri_graph_add_op(g_peer_ok, &oadd, uva_acc, nullptr), "r3c1 ok add");
        auva_reset_ctrl();
        CHECK_OK(velri_plan_prepare(ctx, g_peer_ok, &share_opt, &p_peer), "r3c1 valid mixed peer");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 1U,
              "r3c1 valid mixed peer imports only the unpacked accelerator-consumed weight");
        CHECK(!velri_plan_weight_is_uva_imported(p_pack, pw),
              "r3c1 packed weight remains non-UVA under valid mixed peer");
        CHECK(velri_plan_weight_is_uva_imported(p_pack, pb),
              "r3c1 unpacked weight gains UVA import under valid mixed peer");
        velri_plan_destroy(p_peer);
        velri_plan_destroy(p_pack);
        velri_graph_destroy(g_peer_ok);
        velri_graph_destroy(g_peer_dma);
        velri_graph_destroy(g_peer_uva);
        velri_graph_destroy(g_pack);

        /* R3-C1 rollback: partial UVA attach failure across shared weights rolls back handles,
         * promoted host copy, host_ptr, and leaves owner masks unchanged. */
        velri_graph *g_rb_own = nullptr, *g_rb_peer = nullptr;
        CHECK_OK(velri_graph_create(&g_rb_own), "r3c1 g_rb_own");
        velri_storage_id rx = add_f32_storage(g_rb_own, VELRI_STORAGE_INPUT, 4U, pack_dev);
        velri_storage_id rw = add_f32_storage(g_rb_own, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id rb = add_f32_storage(g_rb_own, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id ry = add_f32_storage(g_rb_own, VELRI_STORAGE_OUTPUT, 4U, pack_dev);
        velri_op_desc rop = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_rb_own, rx, 1U, 4U), add_2d_view(g_rb_own, rw, 4U, 4U),
                       add_1d_view(g_rb_own, rb, 4U)},
            .outputs = {add_2d_view(g_rb_own, ry, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_rb_own, &rop, pack_dev, nullptr), "r3c1 rb own op");
        velri_plan *p_rb_own = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_rb_own, nullptr, &p_rb_own), "r3c1 p_rb_own");
        CHECK_OK(velri_plan_bind_weight_host(p_rb_own, rw, orig_w, sizeof(orig_w)), "r3c1 bind rw");
        CHECK_OK(velri_plan_bind_weight_host(p_rb_own, rb, orig_b, sizeof(orig_b)), "r3c1 bind rb");

        CHECK_OK(velri_graph_create(&g_rb_peer), "r3c1 g_rb_peer");
        velri_storage_id rpx = add_f32_storage(g_rb_peer, VELRI_STORAGE_INPUT, 4U, uva_acc);
        velri_storage_id rpw = add_f32_storage(g_rb_peer, VELRI_STORAGE_WEIGHT, 16U, pack_dev);
        velri_storage_id rpb = add_f32_storage(g_rb_peer, VELRI_STORAGE_WEIGHT, 4U, pack_dev);
        velri_storage_id rpy = add_f32_storage(g_rb_peer, VELRI_STORAGE_OUTPUT, 4U, uva_acc);
        velri_op_desc rpop = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_2d_view(g_rb_peer, rpx, 1U, 4U), add_2d_view(g_rb_peer, rpw, 4U, 4U),
                       add_1d_view(g_rb_peer, rpb, 4U)},
            .outputs = {add_2d_view(g_rb_peer, rpy, 1U, 4U)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g_rb_peer, &rpop, uva_acc, nullptr), "r3c1 rb peer op");

        /* rw promotes & imports OK; rb fails both import and alloc_shared_host -> NOMEM. */
        auva_reset_ctrl();
        g_auva_ctrl.reject_ptr = orig_w;
        g_auva_ctrl.reject_bytes = sizeof(orig_b);
        atomic_store(&g_auva_ctrl.fail_shared_alloc, true);
        velri_plan_options rb_share = {.share_weights_from = p_rb_own};
        velri_plan *p_rb_peer = nullptr;
        CHECK(velri_plan_prepare(ctx, g_rb_peer, &rb_share, &p_rb_peer) == VELRI_ERR_NOMEM,
              "r3c1 partial UVA attach failure returns NOMEM");
        CHECK(p_rb_peer == nullptr, "r3c1 failed rollback peer plan is null");
        CHECK(atomic_load(&g_auva_ctrl.free_calls) == 1U,
              "r3c1 rollback frees the UVA handle attached to rw before rb failed");
        CHECK(!velri_plan_weight_is_uva_imported(p_rb_own, rw) &&
                  !velri_plan_weight_is_uva_imported(p_rb_own, rb),
              "r3c1 rollback leaves owner weights non-UVA");
        CHECK(velri_plan_weight_is_borrowed(p_rb_own, rw),
              "r3c1 rollback frees promoted host copy and restores borrowed host_ptr on rw");

        auva_reset_ctrl();
        atomic_store(&g_auva_ctrl.reject_all, true);
        atomic_store(&g_auva_ctrl.fail_shared_alloc, true);
        CHECK_OK(velri_plan_bind_weight_host(p_rb_own, rw, orig_w, sizeof(orig_w)),
                 "r3c1 rw rebinds after partial UVA rollback");
        CHECK_OK(velri_plan_bind_weight_host(p_rb_own, rb, orig_b, sizeof(orig_b)),
                 "r3c1 rb rebinds after partial UVA rollback");
        CHECK(atomic_load(&g_auva_ctrl.import_calls) == 0U &&
                  atomic_load(&g_auva_ctrl.shared_alloc_calls) == 0U,
              "r3c1 rollback left zero UVA mask bits on owner");
        velri_plan_destroy(p_rb_own);
        velri_graph_destroy(g_rb_peer);
        velri_graph_destroy(g_rb_own);

        /* (R2-C5) velri_context_device_caps_with_options filters options by backend name. */
        velri_backend_option mix_opts[3] = {
            {.backend_name = "other_backend", .key = "prefill-chunk-size", .value = "999"},
            {.backend_name = "audit_uva_acc", .key = "prefill-chunk-size", .value = "384"},
            {.backend_name = "audit_pack", .key = "prefill-chunk-size", .value = "128"},
        };
        velri_device_caps caps_out;
        memset(&caps_out, 0, sizeof(caps_out));
        CHECK_OK(velri_context_device_caps_with_options(ctx, uva_acc, mix_opts, 3U, &caps_out),
                 "r2c5 device_caps_with_options mixed");
        CHECK(caps_out.preferred_prefill_chunk == 384U,
              "r2c5 only matching backend options reach apply_program_options");
        CHECK_OK(velri_context_device_caps_with_options(ctx, uva_acc, mix_opts, 1U, &caps_out),
                 "r2c5 device_caps_with_options no match");
        CHECK(caps_out.preferred_prefill_chunk == 0U,
              "r2c5 unmatched backend options preserve base caps");
    }

    velri_context_destroy(ctx);
    printf("  [PASS] Core audit regressions (#1..#9, non-causal MASK, dry-run, skip_outputs, v5 ABI).\n");
}

/* ---- Wave 3 Core, Slab, Logical-ID, Disjointness, Telemetry & Ring-KV Regressions ---- */

typedef struct {
    atomic_uint zero_calls;
    atomic_uint alloc_calls;
    atomic_uint capture_calls;
    atomic_bool inject_submit_alloc;
    atomic_bool saw_no_barrier_on_second_rope;
    uint32_t rope_seen;
} w3_mock_ctrl;

static w3_mock_ctrl g_w3_ctrl;

static velri_status w3_enum(uint32_t *c) { *c = 1U; return VELRI_OK; }
static velri_status w3_open(uint32_t i, const velri_backend_option *o, uint32_t n,
                            velri_backend_device **d) {
    (void)o; (void)n;
    if (i != 0U) return VELRI_ERR_NOT_FOUND;
    *d = (velri_backend_device *)calloc(1U, 16U);
    return *d ? VELRI_OK : VELRI_ERR_NOMEM;
}
static void w3_close(velri_backend_device *d) { free(d); }
static velri_status w3_caps(const velri_backend_device *d, velri_device_caps *c) {
    (void)d;
    memset(c, 0, sizeof(*c));
    snprintf(c->backend_name, sizeof(c->backend_name), "%s", "w3_slab_mock");
    snprintf(c->device_name, sizeof(c->device_name), "%s", "Wave3 Slab Mock");
    c->is_host_memory = false;
    c->min_align_bytes = 64U;
    c->max_alloc_bytes = 256U;
    c->max_buffer_bytes = 256U;
    return VELRI_OK;
}
static velri_status w3_alloc(velri_backend_device *d, size_t bytes, size_t align,
                             velri_arena_kind kind, void **out) {
    (void)d; (void)align; (void)kind;
    if (bytes > 256U) return VELRI_ERR_NOMEM;
    void *p = calloc(1U, bytes ? bytes : 1U);
    if (!p) return VELRI_ERR_NOMEM;
    /* Poison newly allocated slabs with 0xA5 so NO_ZERO_INIT vs zero-init is observable. */
    if (bytes) memset(p, 0xA5, bytes);
    atomic_fetch_add(&g_w3_ctrl.alloc_calls, 1U);
    *out = p;
    return VELRI_OK;
}
static void w3_free(velri_backend_device *d, void *h) { (void)d; free(h); }
static velri_status w3_to_ram(velri_backend_device *d, void *dst, const velri_buffer_binding *src,
                              size_t bytes) {
    (void)d;
    if (bytes) memcpy(dst, (const uint8_t *)src->mem_handle + src->byte_offset, bytes);
    return VELRI_OK;
}
static velri_status w3_from_ram(velri_backend_device *d, const velri_buffer_binding *dst,
                                const void *src, size_t bytes) {
    (void)d;
    if (bytes) memcpy((uint8_t *)dst->mem_handle + dst->byte_offset, src, bytes);
    return VELRI_OK;
}
static velri_status w3_zero(velri_backend_device *d, void *h, size_t bytes) {
    (void)d;
    atomic_fetch_add(&g_w3_ctrl.zero_calls, 1U);
    if (bytes) memset(h, 0, bytes);
    return VELRI_OK;
}
static uint64_t w3_query_alloc_count(const velri_backend_device *d) {
    (void)d;
    return (uint64_t)atomic_load(&g_w3_ctrl.alloc_calls);
}
static velri_status w3_query_op(const velri_backend_device *d, const velri_resolved_op *op) {
    (void)d; (void)op;
    return VELRI_OK;
}
static velri_status w3_submit(velri_backend_device *d, const velri_submit_item *item,
                              velri_completion **out_comp) {
    if (out_comp) *out_comp = nullptr;
    if (atomic_load(&g_w3_ctrl.inject_submit_alloc)) {
        void *tmp = nullptr;
        if (w3_alloc(d, 64U, 64U, VELRI_ARENA_SCRATCH, &tmp) == VELRI_OK) {
            w3_free(d, tmp);
        }
    }
    const velri_resolved_op *op = item->op;
    if (!op) return VELRI_OK;
    if (op->kind == VELRI_OP_ROPE) {
        g_w3_ctrl.rope_seen++;
        if (g_w3_ctrl.rope_seen == 2U && item->no_barrier_before) {
            atomic_store(&g_w3_ctrl.saw_no_barrier_on_second_rope, true);
        }
        return VELRI_OK;
    }
    if (op->kind == VELRI_OP_VEC_AXPBY) {
        size_t n = 0U;
        if (velri_tensor_view_num_elements(&op->outputs[0], &n) != VELRI_OK) return VELRI_ERR_INVALID;
        const float *a = (const float *)((const uint8_t *)item->inputs[0].mem_handle + item->inputs[0].byte_offset);
        const float *b = (op->num_inputs > 1U && op->input_present[1])
                             ? (const float *)((const uint8_t *)item->inputs[1].mem_handle + item->inputs[1].byte_offset)
                             : nullptr;
        float *y = (float *)((uint8_t *)item->outputs[0].mem_handle + item->outputs[0].byte_offset);
        for (size_t i = 0U; i < n; ++i) {
            y[i] = op->raw.attr.axpby.alpha * a[i] + (b ? op->raw.attr.axpby.beta * b[i] : 0.0f);
        }
    }
    return VELRI_OK;
}
static velri_status w3_capture(velri_backend_device *d, const velri_submit_item *items,
                               uint32_t count, const velri_capture_readback *rb,
                               const void **out_rb, velri_captured_graph **out_g) {
    (void)d; (void)items; (void)count; (void)rb; (void)out_rb;
    atomic_fetch_add(&g_w3_ctrl.capture_calls, 1U);
    *out_g = (velri_captured_graph *)calloc(1U, 16U);
    return *out_g ? VELRI_OK : VELRI_ERR_NOMEM;
}
static void w3_destroy_capture(velri_backend_device *d, velri_captured_graph *g) {
    (void)d; free(g);
}
static velri_status w3_replay(velri_backend_device *d, velri_captured_graph *g,
                              const velri_step_params *p, velri_completion **out_comp) {
    (void)d; (void)g; (void)p;
    if (out_comp) *out_comp = nullptr;
    return VELRI_ERR_UNSUPPORTED;
}

static const velri_backend_vtable g_w3_slab_mock_vt = {
    .name = "w3_slab_mock",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = w3_enum,
    .open_device = w3_open,
    .query_caps = w3_caps,
    .close_device = w3_close,
    .alloc = w3_alloc,
    .free = w3_free,
    .copy_to_ram = w3_to_ram,
    .copy_from_ram = w3_from_ram,
    .zero_mem = w3_zero,
    .query_alloc_count = w3_query_alloc_count,
    .query_operation = w3_query_op,
    .submit = w3_submit,
    .capture_graph = w3_capture,
    .destroy_captured_graph = w3_destroy_capture,
    .replay_graph = w3_replay,
};

static velri_status w3_dummy_ext_validate(const velri_resolved_op *op, void *user) {
    (void)op; (void)user;
    return VELRI_OK;
}
typedef struct {
    uint32_t tag;
} w3_dummy_ext_provider;

static void test_wave3_core_and_slabs(void) {
    const char *none_backends[1] = {"__none__"};
    velri_context_config empty_cfg = {
        .enabled_backends = none_backends,
        .num_enabled_backends = 1U,
    };
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&empty_cfg, &ctx), "w3 ctx");
    CHECK_OK(velri_context_register_backend(ctx, &g_w3_slab_mock_vt), "w3 reg mock");
    CHECK_OK(velri_context_register_backend(ctx, velri_minimal_matops_backend_vtable()), "w3 reg mm");
    velri_device_id w3_dev = 0U, mm_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "w3_slab_mock", 0U, &w3_dev), "w3 find mock");
    CHECK_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &mm_dev), "w3 find mm");

    /* 1. Dynamic >64 weight slabs (70 slabs of 192 B under 256 B max_alloc_bytes) +
     *    multi-slab STATE segregating NO_ZERO_INIT vs zero-init + 0-alloc failure on > max_buffer. */
    {
        memset(&g_w3_ctrl, 0, sizeof(g_w3_ctrl));
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w3 slab g");
        enum { N_SLABS = 70, ELEMS = 48 }; /* 48 * 4 = 192 B > 256/2 => 1 tensor per slab => 70 slabs! */
        velri_storage_id s_w[N_SLABS];
        velri_view_id v_w[N_SLABS];
        for (uint32_t i = 0U; i < N_SLABS; ++i) {
            velri_storage_desc wd = {
                .kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                .byte_size = ELEMS * sizeof(float), .align = 64U, .device_id = w3_dev,
                .logical_id = 1000ULL + i,
            };
            CHECK_OK(velri_graph_add_storage(g, &wd, &s_w[i]), "w3 w stor");
            v_w[i] = add_1d_view(g, s_w[i], ELEMS);
        }
        /* 2 zero-init STATE slabs + 3 NO_ZERO_INIT STATE slabs (each 192 B => 5 distinct slabs). */
        velri_storage_id s_z[2], s_nz[3];
        velri_view_id v_z[2], v_nz[3];
        for (uint32_t i = 0U; i < 2U; ++i) {
            velri_storage_desc sd = {
                .kind = VELRI_STORAGE_STATE, .dtype = VELRI_DTYPE_F32,
                .byte_size = ELEMS * sizeof(float), .align = 64U, .device_id = w3_dev,
                .flags = 0U, .logical_id = 2000ULL + i,
            };
            CHECK_OK(velri_graph_add_storage(g, &sd, &s_z[i]), "w3 z state");
            v_z[i] = add_1d_view(g, s_z[i], ELEMS);
        }
        for (uint32_t i = 0U; i < 3U; ++i) {
            velri_storage_desc sd = {
                .kind = VELRI_STORAGE_STATE, .dtype = VELRI_DTYPE_F32,
                .byte_size = ELEMS * sizeof(float), .align = 64U, .device_id = w3_dev,
                .flags = VELRI_STORAGE_FLAG_NO_ZERO_INIT, .logical_id = 3000ULL + i,
            };
            CHECK_OK(velri_graph_add_storage(g, &sd, &s_nz[i]), "w3 nz state");
            v_nz[i] = add_1d_view(g, s_nz[i], ELEMS);
        }
        velri_storage_id s_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, ELEMS, w3_dev);
        velri_view_id v_out = add_1d_view(g, s_out, ELEMS);
        velri_storage_id s_sc = add_f32_storage(g, VELRI_STORAGE_SCRATCH, ELEMS, w3_dev);
        velri_view_id v_sc = add_1d_view(g, s_sc, ELEMS);

        /* Accumulate all 70 weights into s_z[0] and touch s_z[1], s_nz[0..2], s_sc. */
        velri_op_desc init_sc = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {v_w[0], v_z[0]}, .outputs = {v_sc}, .attr.axpby = {1.0f, 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &init_sc, w3_dev, nullptr), "w3 op0");
        for (uint32_t i = 1U; i < N_SLABS; ++i) {
            velri_op_desc acc = {
                .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {v_sc, v_w[i]}, .outputs = {v_sc}, .attr.axpby = {1.0f, 1.0f},
            };
            CHECK_OK(velri_graph_add_op(g, &acc, w3_dev, nullptr), "w3 acc");
        }
        velri_op_desc wr_z1 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {v_z[1], v_sc}, .outputs = {v_nz[0]}, .attr.axpby = {1.0f, 1.0f},
        };
        velri_op_desc wr_out = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {v_nz[0], v_nz[1]}, .outputs = {v_out}, .attr.axpby = {1.0f, 0.0f},
        };
        velri_op_desc wr_nz2 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_sc}, .outputs = {v_nz[2]}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &wr_z1, w3_dev, nullptr), "w3 wr_z1");
        CHECK_OK(velri_graph_add_op(g, &wr_out, w3_dev, nullptr), "w3 wr_out");
        CHECK_OK(velri_graph_add_op(g, &wr_nz2, w3_dev, nullptr), "w3 wr_nz2");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w3 >64 weight slabs plan");
        float hw[ELEMS], hout[ELEMS];
        for (uint32_t i = 0U; i < N_SLABS; ++i) {
            for (uint32_t j = 0U; j < ELEMS; ++j) hw[j] = 1.0f;
            CHECK_OK(velri_plan_bind_weight_host(plan, s_w[i], hw, sizeof(hw)), "w3 bind w");
        }

        atomic_store(&g_w3_ctrl.zero_calls, 0U);
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "w3 slot");
        /* Only the 2 zero-init STATE slabs should be zeroed (0 calls for 3 NO_ZERO_INIT + 0 for SCRATCH)! */
        CHECK(atomic_load(&g_w3_ctrl.zero_calls) == 2U,
              "w3 slot_create zeros only zero-init STATE slabs (not NO_ZERO_INIT or SCRATCH)");

        CHECK_OK(velri_slot_bind_host(slot, s_out, hout, sizeof(hout)), "w3 bind out");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w3 run");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w3 0 allocs on normal run");
        for (uint32_t j = 0U; j < ELEMS; ++j) {
            CHECK(fabsf(hout[j] - (float)N_SLABS) < 1e-4f, "w3 sum across 70 weight slabs exact");
        }

        /* Partial state range sync to/from host + bounds rejection. */
        float h_nz2[ELEMS];
        for (uint32_t j = 0U; j < ELEMS; ++j) h_nz2[j] = 100.0f + (float)j;
        for (uint32_t j = 0U; j < 8U; ++j) h_nz2[4U + j] = 42.0f + (float)j;
        CHECK_OK(velri_slot_bind_host(slot, s_nz[2], h_nz2, sizeof(h_nz2)),
                 "w3 bind host for s_nz[2]");
        CHECK_OK(velri_slot_sync_state_range_from_host(slot, s_nz[2], 16U, 32U),
                 "w3 sync_state_range_from_host");
        for (uint32_t j = 0U; j < ELEMS; ++j) h_nz2[j] = -1.0f;
        CHECK_OK(velri_slot_sync_state_range_to_host(slot, s_nz[2], 16U, 32U),
                 "w3 sync_state_range_to_host");
        CHECK(h_nz2[3] == -1.0f && h_nz2[12] == -1.0f,
              "w3 partial state range sync preserves untouched host bytes");
        for (uint32_t j = 0U; j < 8U; ++j) {
            CHECK(h_nz2[4U + j] == 42.0f + (float)j, "w3 partial state range sync round-trip exact");
        }
        CHECK(velri_slot_sync_state_range_to_host(slot, s_nz[2], ELEMS * sizeof(float), 4U) ==
                  VELRI_ERR_INVALID,
              "w3 partial state range sync rejects OOB");

        /* Reset zeros ONLY the 2 zero-init STATE slabs again. */
        atomic_store(&g_w3_ctrl.zero_calls, 0U);
        CHECK_OK(velri_slot_reset(slot), "w3 slot_reset");
        CHECK(atomic_load(&g_w3_ctrl.zero_calls) == 2U,
              "w3 slot_reset zeros only zero-init STATE slabs");

        /* Real backend allocation telemetry: inject an allocation inside submit -> detected! */
        atomic_store(&g_w3_ctrl.inject_submit_alloc, true);
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w3 run with injected alloc");
        atomic_store(&g_w3_ctrl.inject_submit_alloc, false);
        CHECK(velri_slot_last_run_allocs(slot) >= 1U,
              "w3 query_alloc_count telemetry catches hidden backend submit alloc");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 2. Single tensor exceeding max_buffer_bytes fails pre-alloc with VELRI_ERR_NOMEM (0 allocs). */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w3 big g");
        velri_storage_id s_big = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 128U, w3_dev); /* 512 B > 256 B */
        velri_storage_id s_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 16U, w3_dev);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g, s_big, 16U)}, .outputs = {add_1d_view(g, s_out, 16U)},
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, w3_dev, nullptr), "w3 big op");
        uint32_t before = atomic_load(&g_w3_ctrl.alloc_calls);
        velri_plan *bad_plan = nullptr;
        CHECK(velri_plan_prepare(ctx, g, nullptr, &bad_plan) == VELRI_ERR_NOMEM && !bad_plan,
              "w3 tensor > max_buffer_bytes rejected with NOMEM");
        CHECK(atomic_load(&g_w3_ctrl.alloc_calls) == before,
              "w3 rejected oversized tensor performs 0 device allocations");
        velri_graph_destroy(g);
    }

    /* 3. Order-independent logical_id sharing across dual plans + VELRI_SLOT_NO_CAPTURE. */
    {
        velri_graph *g_own = nullptr, *g_peer = nullptr;
        CHECK_OK(velri_graph_create(&g_own), "w3 own g");
        CHECK_OK(velri_graph_create(&g_peer), "w3 peer g");
        velri_storage_desc w1 = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                                 .byte_size = 64U, .align = 64U, .device_id = w3_dev, .logical_id = 101ULL};
        velri_storage_desc w2 = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                                 .byte_size = 128U, .align = 64U, .device_id = w3_dev, .logical_id = 202ULL};
        velri_storage_desc st1 = {.kind = VELRI_STORAGE_STATE, .dtype = VELRI_DTYPE_F32,
                                  .byte_size = 64U, .align = 64U, .device_id = w3_dev, .logical_id = 301ULL};
        velri_storage_desc st2 = {.kind = VELRI_STORAGE_STATE, .dtype = VELRI_DTYPE_F32,
                                  .byte_size = 128U, .align = 64U, .device_id = w3_dev, .logical_id = 402ULL};

        velri_storage_id ow1, ow2, ost1, ost2, oout;
        CHECK_OK(velri_graph_add_storage(g_own, &w1, &ow1), "own w1");
        CHECK_OK(velri_graph_add_storage(g_own, &w2, &ow2), "own w2");
        CHECK_OK(velri_graph_add_storage(g_own, &st1, &ost1), "own st1");
        CHECK_OK(velri_graph_add_storage(g_own, &st2, &ost2), "own st2");
        oout = add_f32_storage(g_own, VELRI_STORAGE_OUTPUT, 16U, w3_dev);
        velri_op_desc oop = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_own, ow1, 16U), add_1d_view(g_own, ost1, 16U)},
            .outputs = {add_1d_view(g_own, oout, 16U)}, .attr.axpby = {1.0f, 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g_own, &oop, w3_dev, nullptr), "own op");

        /* Peer declares weights and states in REVERSED order! */
        velri_storage_id pw1, pw2, pst1, pst2, pout;
        CHECK_OK(velri_graph_add_storage(g_peer, &w2, &pw2), "peer w2");
        CHECK_OK(velri_graph_add_storage(g_peer, &w1, &pw1), "peer w1");
        CHECK_OK(velri_graph_add_storage(g_peer, &st2, &pst2), "peer st2");
        CHECK_OK(velri_graph_add_storage(g_peer, &st1, &pst1), "peer st1");
        pout = add_f32_storage(g_peer, VELRI_STORAGE_OUTPUT, 16U, w3_dev);
        velri_op_desc pop = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_peer, pw1, 16U), add_1d_view(g_peer, pst1, 16U)},
            .outputs = {add_1d_view(g_peer, pst1, 16U)}, .attr.axpby = {1.0f, 1.0f},
        };
        velri_op_desc pop2 = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_1d_view(g_peer, pst1, 16U)},
            .outputs = {add_1d_view(g_peer, pout, 16U)}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_peer, &pop, w3_dev, nullptr), "peer op");
        CHECK_OK(velri_graph_add_op(g_peer, &pop2, w3_dev, nullptr), "peer op2");

        velri_plan *p_own = nullptr, *p_peer = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_own, nullptr, &p_own), "w3 own plan");
        velri_plan_options share_opt = {.share_weights_from = p_own};
        CHECK_OK(velri_plan_prepare(ctx, g_peer, &share_opt, &p_peer), "w3 reversed-order peer plan");

        float hw1[16], hw2[32], h_oout[16] = {0}, h_pout[16] = {0};
        for (uint32_t i = 0U; i < 16U; ++i) hw1[i] = 3.0f;
        for (uint32_t i = 0U; i < 32U; ++i) hw2[i] = 9.0f;
        CHECK_OK(velri_plan_bind_weight_host(p_own, ow1, hw1, sizeof(hw1)), "bind ow1");
        CHECK_OK(velri_plan_bind_weight_host(p_own, ow2, hw2, sizeof(hw2)), "bind ow2");

        atomic_store(&g_w3_ctrl.capture_calls, 0U);
        velri_slot *s_own = nullptr, *s_peer = nullptr;
        CHECK_OK(velri_slot_create(p_own, &s_own), "w3 own slot");
        uint32_t cap_after_own = atomic_load(&g_w3_ctrl.capture_calls);
        CHECK_OK(velri_slot_create_ex(p_peer, s_own, VELRI_SLOT_NO_CAPTURE, &s_peer),
                 "w3 peer slot NO_CAPTURE");
        CHECK(atomic_load(&g_w3_ctrl.capture_calls) == cap_after_own,
              "w3 VELRI_SLOT_NO_CAPTURE skips capture_graph");

        CHECK_OK(velri_slot_bind_host(s_own, oout, h_oout, sizeof(h_oout)), "bind oout");
        CHECK_OK(velri_slot_bind_host(s_peer, pout, h_pout, sizeof(h_pout)), "bind pout");
        /* Peer adds hw1 (3.0) into shared pst1 (0 -> 3.0); owner reads ow1 (3.0) + ost1 (3.0) = 6.0! */
        CHECK_OK(velri_slot_run(s_peer, nullptr, nullptr), "w3 run peer");
        CHECK_OK(velri_slot_run(s_own, nullptr, nullptr), "w3 run own");
        for (uint32_t i = 0U; i < 16U; ++i) {
            CHECK(fabsf(h_pout[i] - 3.0f) < 1e-5f && fabsf(h_oout[i] - 6.0f) < 1e-5f,
                  "w3 order-independent logical_id weight & state sharing exact");
        }
        velri_slot_destroy(s_peer);
        velri_slot_destroy(s_own);
        velri_plan_destroy(p_peer);
        velri_plan_destroy(p_own);
        velri_graph_destroy(g_peer);
        velri_graph_destroy(g_own);
    }

    /* 4. Stride-aware 2D/3D disjointness elides barrier between RoPE(Q) and RoPE(K) in fused QKV. */
    {
        g_w3_ctrl.rope_seen = 0U;
        atomic_store(&g_w3_ctrl.saw_no_barrier_on_second_rope, false);
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w3 rope g");
        velri_builder *b = nullptr;
        CHECK_OK(velri_b_create(g, w3_dev, w3_dev, &b), "w3 rope b");
        /* Exercise explicit velri_b_set_devices / velri_b_devices placement switching. */
        velri_b_set_devices(b, w3_dev + 1U, w3_dev + 2U);
        velri_device_id cur_s = 0U, cur_c = 0U;
        velri_b_devices(b, &cur_s, &cur_c);
        CHECK(cur_s == w3_dev + 1U && cur_c == w3_dev + 2U, "velri_b_set_devices updates devices");
        velri_b_set_devices(b, w3_dev, w3_dev);
        const size_t qkv_dims[2] = {2U, 8U};
        const size_t tbl_dims[2] = {4U, 1U};
        velri_tensor qkv_in = velri_b_input(b, VELRI_DTYPE_F32, 2U, qkv_dims);
        velri_tensor qkv_out = velri_b_output(b, VELRI_DTYPE_F32, 2U, qkv_dims);
        velri_tensor cos_t = velri_b_weight(b, 1ULL, VELRI_DTYPE_F32, 2U, tbl_dims);
        velri_tensor sin_t = velri_b_weight(b, 2ULL, VELRI_DTYPE_F32, 2U, tbl_dims);
        velri_tensor qkv = velri_b_add(b, qkv_in, qkv_in);
        velri_tensor q2 = velri_b_subview_2d_cols(b, qkv, 0U, 4U);
        velri_tensor k2 = velri_b_subview_2d_cols(b, qkv, 4U, 4U);
        velri_tensor q3 = velri_b_reshape_2d_to_3d(b, q2, 2U, 2U);
        velri_tensor k3 = velri_b_reshape_2d_to_3d(b, k2, 2U, 2U);
        (void)velri_b_rope_inplace(b, q3, cos_t, sin_t, 2U, 0U, VELRI_ROPE_HALF);
        (void)velri_b_rope_inplace(b, k3, cos_t, sin_t, 2U, 0U, VELRI_ROPE_HALF);
        velri_op_desc cp_out = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {qkv.view_id}, .outputs = {qkv_out.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &cp_out, w3_dev, nullptr), "w3 rope cp_out");
        CHECK_OK(velri_b_status(b), "w3 rope build");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w3 rope plan");
        float hqkv_in[16] = {0}, hqkv_out[16] = {0}, htbl[4] = {1.0f};
        CHECK_OK(velri_plan_bind_weight_host(plan, cos_t.storage_id, htbl, sizeof(htbl)), "bind cos");
        CHECK_OK(velri_plan_bind_weight_host(plan, sin_t.storage_id, htbl, sizeof(htbl)), "bind sin");
        CHECK_OK(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slot), "w3 rope slot");
        CHECK_OK(velri_slot_bind_host(slot, qkv_in.storage_id, hqkv_in, sizeof(hqkv_in)), "bind qkv_in");
        CHECK_OK(velri_slot_bind_host(slot, qkv_out.storage_id, hqkv_out, sizeof(hqkv_out)), "bind qkv");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w3 rope run");
        CHECK(atomic_load(&g_w3_ctrl.saw_no_barrier_on_second_rope),
              "w3 stride-aware 3D disjointness elides barrier between RoPE(Q) and RoPE(K)");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 5. Region encapsulation validation and ext_op providers. */
    {
        /* 5a. Region omitting a non-scratch output must be rejected by velri_graph_add_region. */
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w3 reg neg g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, 4U, mm_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 4U, mm_dev);
        velri_view_id vx = add_1d_view(g, sx, 4U), vy = add_1d_view(g, sy, 4U);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vy}, .attr.axpby = {1.0f, 0.0f},
        };
        velri_node_id nid = VELRI_INVALID_ID;
        CHECK_OK(velri_graph_add_op(g, &op, mm_dev, &nid), "w3 reg neg op");
        velri_graph_region bad_reg = {
            .kind = VELRI_REGION_SDPA, .first_node = nid, .last_node = nid,
            .num_inputs = 1U, .num_outputs = 0U, .inputs = {vx},
        };
        CHECK(velri_graph_add_region(g, &bad_reg) == VELRI_ERR_INVALID,
              "w3 region missing non-scratch output rejected");
        velri_graph_destroy(g);

        /* 5b. ABI-tagged ext_op provider registration, idempotence, and conflict detection. */
        velri_ext_op_desc ed = {.name = "w3.test.op", .validate_op = w3_dummy_ext_validate};
        velri_ext_op_id eid = VELRI_EXT_OP_INVALID_ID;
        CHECK_OK(velri_context_register_ext_op(ctx, &ed, &eid), "w3 ext reg");
        w3_dummy_ext_provider pa = {.tag = 1U};
        w3_dummy_ext_provider pb = {.tag = 2U};
        CHECK_OK(velri_context_register_ext_op_provider(ctx, eid, "velri.test.dummy.v1", &pa, sizeof(pa)),
                 "w3 ext prov register");
        CHECK_OK(velri_context_register_ext_op_provider(ctx, eid, "velri.test.dummy.v1", &pa, sizeof(pa)),
                 "w3 ext prov idempotent");
        CHECK(velri_context_register_ext_op_provider(ctx, eid, "velri.test.dummy.v1", &pb, sizeof(pb)) ==
                  VELRI_ERR_BUSY,
              "w3 ext prov conflict rejected");
    }

    /* 6. Ring-buffered sliding-window KV on pure-MatOps minimal_matops backend (wrapping 2.5x). */
    {
        const uint32_t max_ctx = 64U, sw = 8U, chunk = 4U;
        const uint32_t nh = 4U, nkvh = 2U, hd = 8U, dim = nh * hd;
        velri_graph *g_ring = nullptr, *g_full = nullptr;
        vtest_tensor_list w_ring, w_full;
        vtest_list_init(&w_ring);
        vtest_list_init(&w_full);
        CHECK_OK(velri_graph_create(&g_ring), "w3 ring g");
        CHECK_OK(velri_graph_create(&g_full), "w3 full g");

        velri_builder *br = nullptr, *bf = nullptr;
        CHECK_OK(velri_b_create(g_ring, mm_dev, mm_dev, &br), "w3 br");
        CHECK_OK(velri_b_create(g_full, mm_dev, mm_dev, &bf), "w3 bf");
        const size_t xdims[2] = {chunk, dim};
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, xdims);
        xr.is_seq_dynamic = true;
        velri_tensor xf = velri_b_input(bf, VELRI_DTYPE_F32, 2U, xdims);
        xf.is_seq_dynamic = true;
        vtest_dense_sdpa_cfg as = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = sw, .ring_step_tokens = chunk,
            .causal = true, .store_dev = mm_dev, .kv_store_dev = mm_dev, .id_base = 100ULL,
        };
        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as, &w_ring, nullptr, nullptr, nullptr);
        velri_tensor or_out = velri_b_output(br, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_r = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {or_out.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_ring, &cp_r, mm_dev, nullptr), "w3 ring out");

        as.ring_step_tokens = max_ctx; /* Forces non-ring full max_ctx allocation for exact ref */
        velri_tensor yf = vtest_emit_dense_sdpa(bf, xf, &as, &w_full, nullptr, nullptr, nullptr);
        velri_tensor of_out = velri_b_output(bf, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_f = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yf.view_id}, .outputs = {of_out.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_full, &cp_f, mm_dev, nullptr), "w3 full out");
        CHECK_OK(velri_b_status(br), "w3 ring build");
        CHECK_OK(velri_b_status(bf), "w3 full build");
        velri_b_destroy(br);
        velri_b_destroy(bf);

        velri_plan *pr = nullptr, *pf = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_ring, nullptr, &pr), "w3 ring plan");
        CHECK_OK(velri_plan_prepare(ctx, g_full, nullptr, &pf), "w3 full plan");
        velri_memory_report rr, rf;
        CHECK_OK(velri_plan_memory_report(pr, &rr), "w3 ring rep");
        CHECK_OK(velri_plan_memory_report(pf, &rf), "w3 full rep");
        /* kv_slots = align16(8 + 4 - 1) = 16 vs max_ctx = 64 => 4x smaller KV state! */
        CHECK(rr.devices[mm_dev].state_bytes * 4U == rf.devices[mm_dev].state_bytes,
              "w3 ring-KV shrinks sliding-window state_bytes by 4x");

        /* Bind identical deterministic weights to both plans. */
        float wbuf[1024];
        for (size_t i = 0U; i < 1024U; ++i) {
            wbuf[i] = 0.05f * sinf((float)(i + 1U) * 0.37f);
        }
        for (uint32_t i = 0U; i < w_ring.count; ++i) {
            size_t bsz = vtest_rec_bytes(&w_ring.items[i]);
            CHECK_OK(velri_plan_bind_weight_host(pr, w_ring.items[i].storage_id, wbuf, bsz), "w3 br");
            CHECK_OK(velri_plan_bind_weight_host(pf, w_full.items[i].storage_id, wbuf, bsz), "w3 bf");
        }

        velri_slot *sr = nullptr, *sf = nullptr;
        CHECK_OK(velri_slot_create(pr, &sr), "w3 ring slot");
        CHECK_OK(velri_slot_create(pf, &sf), "w3 full slot");
        float hx[4 * 32], hyr[4 * 32], hyf[4 * 32];
        CHECK_OK(velri_slot_bind_host(sr, xr.storage_id, hx, sizeof(hx)), "w3 sr x");
        CHECK_OK(velri_slot_bind_host(sr, or_out.storage_id, hyr, sizeof(hyr)), "w3 sr y");
        CHECK_OK(velri_slot_bind_host(sf, xf.storage_id, hx, sizeof(hx)), "w3 sf x");
        CHECK_OK(velri_slot_bind_host(sf, of_out.storage_id, hyf, sizeof(hyf)), "w3 sf y");

        /* Run 8 prefill chunks of 4 tokens (0..32, wrapping 2x) + 12 decode tokens (32..44)! */
        for (uint32_t pos = 0U; pos < 44U;) {
            uint32_t step = (pos < 32U) ? 4U : 1U;
            for (uint32_t i = 0U; i < step * dim; ++i) {
                hx[i] = cosf((float)(pos * dim + i + 1U) * 0.19f);
            }
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = step,
                .has_kv_len = true, .kv_len_override = pos,
            };
            CHECK_OK(velri_slot_run(sr, &sp, nullptr), "w3 ring step");
            CHECK_OK(velri_slot_run(sf, &sp, nullptr), "w3 full step");
            for (uint32_t i = 0U; i < step * dim; ++i) {
                CHECK(fabsf(hyr[i] - hyf[i]) < 1e-5f,
                      "w3 pure-MatOps ring-KV matches full sliding-window across wraps");
            }
            pos += step;
        }
        velri_slot_destroy(sr);
        velri_slot_destroy(sf);
        velri_plan_destroy(pr);
        velri_plan_destroy(pf);
        vtest_list_destroy(&w_ring);
        vtest_list_destroy(&w_full);
        velri_graph_destroy(g_ring);
        velri_graph_destroy(g_full);
    }

    velri_context_destroy(ctx);
    printf("  [PASS] Wave 3 (>64 slabs, NO_ZERO_INIT, logical_id, 3D disjointness, ext_op ABI, ring-KV).\n");
}

/* ---- Wave 4 Tests: Slice-Aware Transfers, Async DMA Prefetch & Vulkan UVA ---- */

typedef struct {
    atomic_uint async_calls;
    atomic_uint async_overlapped_calls;
    atomic_size_t async_bytes;
    atomic_int in_flight;
    atomic_uint submit_calls;
} w4_mock_ctrl;

static w4_mock_ctrl g_w4_ctrl;

typedef struct {
    uint8_t *bytes;
    size_t size;
} w4_buf;

struct velri_backend_device {
    velri_backend_device *mm_dev;
};

struct velri_completion {
    bool waited;
};

static velri_status w4_enum(uint32_t *out) { *out = 1U; return VELRI_OK; }
static velri_status w4_open(uint32_t idx, const velri_backend_option *opts, uint32_t nopts,
                            velri_backend_device **out) {
    if (idx != 0U) return VELRI_ERR_NOT_FOUND;
    velri_backend_device *d = (velri_backend_device *)calloc(1U, sizeof(*d));
    if (!d) return VELRI_ERR_NOMEM;
    velri_status st = velri_minimal_matops_backend_vtable()->open_device(0U, opts, nopts, &d->mm_dev);
    if (st != VELRI_OK) {
        free(d);
        return st;
    }
    *out = d;
    return VELRI_OK;
}
static velri_status w4_caps(const velri_backend_device *d, velri_device_caps *out) {
    (void)d;
    memset(out, 0, sizeof(*out));
    snprintf(out->backend_name, sizeof(out->backend_name), "%s", "w4_remote_matops");
    snprintf(out->device_name, sizeof(out->device_name), "%s", "Wave4 Non-UVA Async Mock");
    out->is_host_memory = false;
    out->is_uma = false;
    out->mem_total_known = true;
    out->mem_total_bytes = 256ULL * 1024ULL * 1024ULL;
    out->min_align_bytes = 64U;
    out->supports_direct_host_access = false;
    out->supports_async_transfer = true;
    return VELRI_OK;
}
static void w4_close(velri_backend_device *d) {
    if (!d) return;
    if (d->mm_dev) velri_minimal_matops_backend_vtable()->close_device(d->mm_dev);
    free(d);
}
static velri_status w4_alloc(velri_backend_device *d, size_t bytes, size_t align,
                             velri_arena_kind kind, void **out) {
    (void)d; (void)kind;
    w4_buf *b = (w4_buf *)calloc(1U, sizeof(*b));
    if (!b) return VELRI_ERR_NOMEM;
    size_t a = align < 64U ? 64U : align;
    size_t sz = bytes ? ((bytes + a - 1U) & ~(a - 1U)) : a;
    b->bytes = (uint8_t *)velri_os_aligned_alloc(a, sz);
    if (!b->bytes) { free(b); return VELRI_ERR_NOMEM; }
    memset(b->bytes, 0, sz);
    b->size = sz;
    *out = b;
    return VELRI_OK;
}
static void w4_free(velri_backend_device *d, void *h) {
    (void)d;
    w4_buf *b = (w4_buf *)h;
    if (!b) return;
    velri_os_aligned_free(b->bytes);
    free(b);
}
static velri_status w4_to_ram(velri_backend_device *d, void *dst, const velri_buffer_binding *src,
                              size_t bytes) {
    (void)d;
    const w4_buf *b = (const w4_buf *)src->mem_handle;
    if (!b || src->byte_offset > b->size || bytes > b->size - src->byte_offset) return VELRI_ERR_INVALID;
    if (bytes > 0U) memcpy(dst, b->bytes + src->byte_offset, bytes);
    return VELRI_OK;
}
static velri_status w4_from_ram(velri_backend_device *d, const velri_buffer_binding *dst,
                                const void *src, size_t bytes) {
    (void)d;
    w4_buf *b = (w4_buf *)dst->mem_handle;
    if (!b || dst->byte_offset > b->size || bytes > b->size - dst->byte_offset) return VELRI_ERR_INVALID;
    if (bytes > 0U) memcpy(b->bytes + dst->byte_offset, src, bytes);
    return VELRI_OK;
}
static velri_status w4_from_ram_async(velri_backend_device *d, const velri_buffer_binding *dst,
                                      const void *src, size_t bytes) {
    atomic_fetch_add(&g_w4_ctrl.async_calls, 1U);
    atomic_fetch_add(&g_w4_ctrl.async_bytes, bytes);
    if (atomic_load(&g_w4_ctrl.in_flight) > 0) {
        atomic_fetch_add(&g_w4_ctrl.async_overlapped_calls, 1U);
    }
    return w4_from_ram(d, dst, src, bytes);
}
static velri_status w4_zero(velri_backend_device *d, void *h, size_t bytes) {
    (void)d;
    w4_buf *b = (w4_buf *)h;
    if (!b || bytes > b->size) return VELRI_ERR_INVALID;
    if (bytes > 0U) memset(b->bytes, 0, bytes);
    return VELRI_OK;
}
static velri_status w4_query_op(const velri_backend_device *d, const velri_resolved_op *op) {
    return velri_minimal_matops_backend_vtable()->query_operation(d->mm_dev, op);
}
static velri_status w4_submit(velri_backend_device *d, const velri_submit_item *item,
                              velri_completion **out_comp) {
    velri_buffer_binding in_b[VELRI_OP_MAX_INPUTS];
    velri_buffer_binding out_b[VELRI_OP_MAX_OUTPUTS];
    for (uint32_t i = 0U; i < item->num_inputs; ++i) {
        in_b[i] = item->inputs[i];
        if (in_b[i].mem_handle) {
            w4_buf *wb = (w4_buf *)in_b[i].mem_handle;
            in_b[i].mem_handle = wb->bytes;
            in_b[i].byte_size = wb->size;
            in_b[i].is_host_ptr = true;
        }
    }
    for (uint32_t o = 0U; o < item->num_outputs; ++o) {
        out_b[o] = item->outputs[o];
        if (out_b[o].mem_handle) {
            w4_buf *wb = (w4_buf *)out_b[o].mem_handle;
            out_b[o].mem_handle = wb->bytes;
            out_b[o].byte_size = wb->size;
            out_b[o].is_host_ptr = true;
        }
    }
    velri_submit_item fwd = *item;
    fwd.inputs = in_b;
    fwd.outputs = out_b;
    velri_status st = velri_minimal_matops_backend_vtable()->submit(d->mm_dev, &fwd, nullptr);
    if (st != VELRI_OK) {
        if (out_comp) *out_comp = nullptr;
        return st;
    }
    struct velri_completion *c = (struct velri_completion *)calloc(1U, sizeof(*c));
    if (!c) return VELRI_ERR_NOMEM;
    atomic_fetch_add(&g_w4_ctrl.in_flight, 1);
    atomic_fetch_add(&g_w4_ctrl.submit_calls, 1U);
    *out_comp = c;
    return VELRI_OK;
}
static velri_status w4_submit_batch(velri_backend_device *d, const velri_submit_item *items,
                                    uint32_t count, velri_completion **out_comp) {
    for (uint32_t i = 0U; i < count; ++i) {
        velri_completion *tmp = nullptr;
        velri_status st = w4_submit(d, &items[i], &tmp);
        if (st != VELRI_OK) return st;
        atomic_fetch_sub(&g_w4_ctrl.in_flight, 1);
        free(tmp);
    }
    struct velri_completion *c = (struct velri_completion *)calloc(1U, sizeof(*c));
    if (!c) return VELRI_ERR_NOMEM;
    atomic_fetch_add(&g_w4_ctrl.in_flight, 1);
    atomic_fetch_add(&g_w4_ctrl.submit_calls, 1U);
    *out_comp = c;
    return VELRI_OK;
}
static velri_status w4_wait(velri_backend_device *d, velri_completion *c) {
    (void)d;
    if (c && !c->waited) {
        c->waited = true;
        atomic_fetch_sub(&g_w4_ctrl.in_flight, 1);
    }
    return VELRI_OK;
}
static void w4_destroy_comp(velri_backend_device *d, velri_completion *c) {
    (void)d;
    if (c && !c->waited) {
        atomic_fetch_sub(&g_w4_ctrl.in_flight, 1);
    }
    free(c);
}

static const velri_backend_vtable g_w4_remote_matops_vt = {
    .name = "w4_remote_matops",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = w4_enum,
    .open_device = w4_open,
    .query_caps = w4_caps,
    .close_device = w4_close,
    .alloc = w4_alloc,
    .free = w4_free,
    .copy_to_ram = w4_to_ram,
    .copy_from_ram = w4_from_ram,
    .copy_from_ram_async = w4_from_ram_async,
    .zero_mem = w4_zero,
    .query_operation = w4_query_op,
    .submit = w4_submit,
    .submit_batch = w4_submit_batch,
    .wait = w4_wait,
    .destroy_completion = w4_destroy_comp,
};

static void test_wave4_slice_transfers(void) {
    const char *none_backends[1] = {"__none__"};
    velri_context_config empty_cfg = {
        .enabled_backends = none_backends,
        .num_enabled_backends = 1U,
    };
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&empty_cfg, &ctx), "w4 ctx");
    CHECK_OK(velri_context_register_backend(ctx, velri_minimal_matops_backend_vtable()), "w4 reg mm");
    CHECK_OK(velri_context_register_backend(ctx, &g_w4_remote_matops_vt), "w4 reg remote");
    velri_device_id host_dev = 0U, acc_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &host_dev), "w4 find host");
    CHECK_OK(velri_context_find_device(ctx, "w4_remote_matops", 0U, &acc_dev), "w4 find acc");

    /* 0. velri_b_set_devices(b, host_dev, acc_dev): weight & state live on host_dev, emitted ops run on acc_dev. */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "b_set_devices g");
        velri_builder *b = nullptr;
        CHECK_OK(velri_b_create(g, acc_dev, acc_dev, &b), "b_set_devices b");
        velri_b_set_devices(b, host_dev, acc_dev);

        const size_t xdims[2] = {1U, 4U};
        const size_t wdims[2] = {4U, 4U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, xdims);
        velri_tensor w = velri_b_weight(b, 1ULL, VELRI_DTYPE_F32, 2U, wdims);
        velri_tensor s = velri_b_state_ex(b, 2ULL, VELRI_DTYPE_F32, 2U, xdims, 0U);
        velri_tensor y = velri_b_add(b, x, s);
        velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, xdims);
        velri_tensor lin = velri_b_linear_into(b, y, w, VELRI_TENSOR_NONE, out);
        CHECK_OK(velri_b_status(b), "b_set_devices build");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "b_set_devices plan");
        float hw[16] = {
            1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
        };
        CHECK_OK(velri_plan_bind_weight_host(plan, w.storage_id, hw, sizeof(hw)),
                 "b_set_devices bind w");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "b_set_devices slot");
        float hx[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float hs[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        float hy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        CHECK_OK(velri_slot_bind_host(slot, x.storage_id, hx, sizeof(hx)), "b_set_devices x");
        CHECK_OK(velri_slot_bind_host(slot, s.storage_id, hs, sizeof(hs)), "b_set_devices s");
        CHECK_OK(velri_slot_bind_host(slot, out.storage_id, hy, sizeof(hy)), "b_set_devices y");
        CHECK_OK(velri_slot_sync_state_from_host(slot, s.storage_id), "b_set_devices sync s");
        atomic_store(&g_w4_ctrl.submit_calls, 0U);
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "b_set_devices run");
        const uint32_t acc_submits = atomic_load(&g_w4_ctrl.submit_calls);
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "b_set_devices rep");
        CHECK(w.device_id == host_dev && s.device_id == host_dev && y.device_id == acc_dev &&
                  lin.device_id == acc_dev && acc_submits == 2U &&
                  rep.devices[host_dev].weight_bytes == sizeof(hw) &&
                  rep.devices[host_dev].state_bytes == sizeof(hs) &&
                  rep.devices[acc_dev].weight_bytes == 0U &&
                  rep.devices[acc_dev].state_bytes == 0U &&
                  fabsf(hy[0] - 11.0f) < 1e-5f && fabsf(hy[3] - 44.0f) < 1e-5f,
              "velri_b_set_devices(b, host, acc) puts weight/state on host and runs emitted ops on acc");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_b_destroy(b);
        velri_graph_destroy(g);
    }

    /* 1. Token-major KV slice-aware transfer on non-UVA accelerator (KV on host, compute on acc). */
    {
        const uint32_t max_ctx = 64U, nh = 2U, nkvh = 2U, hd = 8U, dim = nh * hd;
        const size_t tok_bytes = (size_t)nkvh * (size_t)hd * sizeof(float);
        velri_graph *g_off = nullptr, *g_ref = nullptr;
        vtest_tensor_list w_off, w_ref;
        vtest_list_init(&w_off);
        vtest_list_init(&w_ref);
        CHECK_OK(velri_graph_create(&g_off), "w4 kv off g");
        CHECK_OK(velri_graph_create(&g_ref), "w4 kv ref g");

        velri_builder *bo = nullptr, *br = nullptr;
        CHECK_OK(velri_b_create(g_off, acc_dev, acc_dev, &bo), "w4 bo");
        CHECK_OK(velri_b_create(g_ref, host_dev, host_dev, &br), "w4 br");
        const size_t xdims[2] = {4U, dim};
        velri_tensor xo = velri_b_input(bo, VELRI_DTYPE_F32, 2U, xdims);
        xo.is_seq_dynamic = true;
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, xdims);
        xr.is_seq_dynamic = true;
        vtest_dense_sdpa_cfg as_off = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = 0U, .causal = true,
            .store_dev = acc_dev, .kv_store_dev = host_dev, .id_base = 100ULL,
        };
        velri_tensor yo = vtest_emit_dense_sdpa(bo, xo, &as_off, &w_off, nullptr, nullptr, nullptr);
        velri_tensor out_o = velri_b_output(bo, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_o = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yo.view_id}, .outputs = {out_o.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_off, &cp_o, acc_dev, nullptr), "w4 off out");

        vtest_dense_sdpa_cfg as_ref = as_off;
        as_ref.store_dev = host_dev;
        as_ref.kv_store_dev = host_dev;
        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as_ref, &w_ref, nullptr, nullptr, nullptr);
        velri_tensor out_r = velri_b_output(br, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_r = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {out_r.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_ref, &cp_r, host_dev, nullptr), "w4 ref out");
        CHECK_OK(velri_b_status(bo), "w4 off build");
        CHECK_OK(velri_b_status(br), "w4 ref build");
        velri_b_destroy(bo);
        velri_b_destroy(br);

        velri_plan *po = nullptr, *pr = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_off, nullptr, &po), "w4 off plan");
        CHECK_OK(velri_plan_prepare(ctx, g_ref, nullptr, &pr), "w4 ref plan");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(po, &rep), "w4 off rep");
        CHECK(rep.devices[acc_dev].state_bytes == 0U, "w4 non-UVA KV state stays on host");
        CHECK(rep.devices[host_dev].state_bytes == 2U * max_ctx * tok_bytes, "w4 host KV size");

        float wbuf[256];
        for (size_t i = 0U; i < 256U; ++i) wbuf[i] = 0.05f * cosf((float)(i + 1U) * 0.41f);
        for (uint32_t i = 0U; i < w_off.count; ++i) {
            size_t bsz = (size_t)dim * (size_t)dim * sizeof(float);
            CHECK_OK(velri_plan_bind_weight_host(po, w_off.items[i].storage_id, wbuf, bsz), "w4 bo");
            CHECK_OK(velri_plan_bind_weight_host(pr, w_ref.items[i].storage_id, wbuf, bsz), "w4 br");
        }

        velri_slot *so = nullptr, *sr = nullptr;
        CHECK_OK(velri_slot_create(po, &so), "w4 so");
        CHECK_OK(velri_slot_create(pr, &sr), "w4 sr");
        float hx[4 * 16], hyo[4 * 16], hyr[4 * 16];
        CHECK_OK(velri_slot_bind_host(so, xo.storage_id, hx, sizeof(hx)), "w4 so x");
        CHECK_OK(velri_slot_bind_host(so, out_o.storage_id, hyo, sizeof(hyo)), "w4 so y");
        CHECK_OK(velri_slot_bind_host(sr, xr.storage_id, hx, sizeof(hx)), "w4 sr x");
        CHECK_OK(velri_slot_bind_host(sr, out_r.storage_id, hyr, sizeof(hyr)), "w4 sr y");

        /* Run kv_pos = 0..7 (T=1 each): transfer bytes MUST equal strictly 2*(kv_pos + 1)*tok_bytes
         * (0 read on step 0, NEVER 2*max_ctx*tok_bytes!). */
        for (uint32_t pos = 0U; pos < 8U; ++pos) {
            for (uint32_t j = 0U; j < dim; ++j) hx[j] = sinf((float)(pos * dim + j + 1U) * 0.23f);
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = 1U,
                .has_kv_len = true, .kv_len_override = pos,
            };
            CHECK_OK(velri_slot_run(so, &sp, nullptr), "w4 off step");
            CHECK_OK(velri_slot_run(sr, &sp, nullptr), "w4 ref step");
            size_t want_xfer = 2U * ((size_t)pos + 1U) * tok_bytes;
            size_t got_xfer = velri_slot_last_run_transfer_bytes(so);
            CHECK(got_xfer == want_xfer,
                  "w4 KV slice transfer copies strictly active history + appended token (not max_ctx)");
            for (uint32_t j = 0U; j < dim; ++j) {
                CHECK(fabsf(hyo[j] - hyr[j]) < 1e-5f, "w4 KV slice output exact");
            }
        }
        velri_slot_destroy(so);
        velri_slot_destroy(sr);
        velri_plan_destroy(po);
        velri_plan_destroy(pr);
        vtest_list_destroy(&w_off);
        vtest_list_destroy(&w_ref);
        velri_graph_destroy(g_off);
        velri_graph_destroy(g_ref);
    }

    /* 2. Sparse GATHER weight offload (INDEXED_GATHER with dedup + POS_SLICE_GATHER) + dynamic-row SCRATCH. */
    {
        const size_t vocab = 512U, dim = 16U, max_t = 8U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w4 gather g");
        velri_storage_id s_tbl = add_f32_storage(g, VELRI_STORAGE_WEIGHT, vocab * dim, host_dev);
        velri_storage_desc id_d = {
            .kind = VELRI_STORAGE_INPUT, .dtype = VELRI_DTYPE_I32,
            .byte_size = max_t * sizeof(int32_t), .align = 64U, .device_id = acc_dev,
        };
        velri_storage_id s_ids = VELRI_INVALID_ID;
        CHECK_OK(velri_graph_add_storage(g, &id_d, &s_ids), "w4 ids");
        velri_storage_id s_pos_tbl = add_f32_storage(g, VELRI_STORAGE_WEIGHT, vocab * dim, host_dev);
        velri_storage_id s_e1 = add_f32_storage(g, VELRI_STORAGE_SCRATCH, max_t * dim, acc_dev);
        velri_storage_id s_e2 = add_f32_storage(g, VELRI_STORAGE_SCRATCH, max_t * dim, acc_dev);
        velri_storage_id s_sum = add_f32_storage(g, VELRI_STORAGE_SCRATCH, max_t * dim, host_dev);
        velri_storage_id s_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, max_t * dim, host_dev);

        velri_view_id v_tbl = add_2d_view(g, s_tbl, vocab, dim);
        velri_view_id v_pos = add_2d_view(g, s_pos_tbl, vocab, dim);
        velri_view_id v_ids = VELRI_INVALID_ID;
        velri_tensor_view vid_d = {
            .storage_id = s_ids, .dtype = VELRI_DTYPE_I32, .rank = 1U,
            .dims = {max_t}, .strides = {1U},
        };
        CHECK_OK(velri_graph_add_view(g, &vid_d, &v_ids), "w4 v_ids");
        velri_view_id v_e1 = add_2d_view(g, s_e1, max_t, dim);
        velri_view_id v_e2 = add_2d_view(g, s_e2, max_t, dim);
        velri_view_id v_sum = add_2d_view(g, s_sum, max_t, dim);
        velri_view_id v_out = add_2d_view(g, s_out, max_t, dim);

        velri_op_desc g1 = {
            .kind = VELRI_OP_GATHER, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {v_tbl, v_ids}, .outputs = {v_e1}, .dynamic_seq = true,
        };
        velri_op_desc g2 = {
            .kind = VELRI_OP_GATHER, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_pos}, .outputs = {v_e2}, .dynamic_seq = true,
            .attr.gather.pos_offset = 0U,
        };
        velri_op_desc add_op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {v_e1, v_e2}, .outputs = {v_sum}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 1.0f},
        };
        velri_op_desc host_cp = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_sum}, .outputs = {v_out}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &g1, acc_dev, nullptr), "w4 g1");
        CHECK_OK(velri_graph_add_op(g, &g2, acc_dev, nullptr), "w4 g2");
        CHECK_OK(velri_graph_add_op(g, &add_op, acc_dev, nullptr), "w4 add");
        CHECK_OK(velri_graph_add_op(g, &host_cp, host_dev, nullptr), "w4 host cp");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w4 gather plan");
        float *htbl = (float *)calloc(vocab * dim, sizeof(float));
        float *hpos = (float *)calloc(vocab * dim, sizeof(float));
        for (size_t r = 0U; r < vocab; ++r) {
            for (size_t c = 0U; c < dim; ++c) {
                htbl[r * dim + c] = (float)r * 10.0f + (float)c;
                hpos[r * dim + c] = (float)r * 100.0f + (float)c * 0.5f;
            }
        }
        CHECK_OK(velri_plan_bind_weight_host(plan, s_tbl, htbl, vocab * dim * sizeof(float)), "w4 bt");
        CHECK_OK(velri_plan_bind_weight_host(plan, s_pos_tbl, hpos, vocab * dim * sizeof(float)), "w4 bp");

        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "w4 g slot");
        int32_t hids[8] = {7, 42, 7, 0, 0, 0, 0, 0};
        float hout[8 * 16] = {0};
        CHECK_OK(velri_slot_bind_host(slot, s_ids, hids, sizeof(hids)), "w4 g ids");
        CHECK_OK(velri_slot_bind_host(slot, s_out, hout, sizeof(hout)), "w4 g out");

        velri_step_params sp = {
            .has_seq_len = true, .seq_len_override = 3U,
            .has_pos_offset = true, .pos_offset_override = 10U,
        };
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "w4 gather run");
        /* Expected transfers:
         * - g1 INDEXED_GATHER ({7, 42, 7} -> 2 unique rows!): 2 * dim * 4 = 128 B
         * - g2 POS_SLICE_GATHER (pos=10..12 -> 3 rows):       3 * dim * 4 = 192 B
         * - s_sum acc -> host dynamic rows (3 rows, not 8!):  3 * dim * 4 = 192 B
         * Total = 512 B (vs 2*32768 + 512 = 66048 B without slice transfers!). */
        CHECK(velri_slot_last_run_transfer_bytes(slot) == (2U + 3U + 3U) * dim * sizeof(float),
              "w4 sparse gather dedup + pos slice + dynamic scratch transfer exact bytes");
        for (size_t t = 0U; t < 3U; ++t) {
            size_t tok = (size_t)hids[t];
            size_t pos = 10U + t;
            for (size_t c = 0U; c < dim; ++c) {
                float want = htbl[tok * dim + c] + hpos[pos * dim + c];
                CHECK(fabsf(hout[t * dim + c] - want) < 1e-5f, "w4 sparse gather output exact");
            }
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(htbl);
        free(hpos);
    }

    /* 3. Overlapped async DMA weight prefetch for high-reuse (max_t > 1) host weights. */
    {
        memset(&g_w4_ctrl, 0, sizeof(g_w4_ctrl));
        const size_t rows = 4U, k = 16U, m = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w4 async g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, rows * k, acc_dev);
        velri_storage_id sw0 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, m * k, host_dev);
        velri_storage_id sw1 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, m * k, host_dev);
        velri_storage_id sh = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * m, acc_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * m, acc_dev);

        velri_op_desc l0 = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, sx, rows, k), add_2d_view(g, sw0, m, k)},
            .outputs = {add_2d_view(g, sh, rows, m)}, .attr.linear.desc = velri_desc_f32(),
        };
        velri_op_desc l1 = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, sh, rows, m), add_2d_view(g, sw1, m, k)},
            .outputs = {add_2d_view(g, sy, rows, m)}, .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g, &l0, acc_dev, nullptr), "w4 async l0");
        CHECK_OK(velri_graph_add_op(g, &l1, acc_dev, nullptr), "w4 async l1");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w4 async plan");
        float hx[64], hw0[256], hw1[256], hy[64], hmid[64], href[64];
        for (size_t i = 0U; i < 64U; ++i) hx[i] = 0.25f * sinf((float)(i + 1U));
        for (size_t i = 0U; i < 256U; ++i) {
            hw0[i] = 0.1f * cosf((float)(i + 3U));
            hw1[i] = 0.1f * sinf((float)(i + 7U));
        }
        velri_linear_desc ld = velri_desc_f32();
        ref_linear_run(&ld, rows, m, k, hx, k, nullptr, hw0, k, nullptr, nullptr, hmid, m);
        ref_linear_run(&ld, rows, m, k, hmid, k, nullptr, hw1, k, nullptr, nullptr, href, m);

        CHECK_OK(velri_plan_bind_weight_host(plan, sw0, hw0, sizeof(hw0)), "w4 bw0");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw1, hw1, sizeof(hw1)), "w4 bw1");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "w4 async slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "w4 bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, sizeof(hy)), "w4 by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w4 async run");

        CHECK(atomic_load(&g_w4_ctrl.async_calls) >= 2U, "w4 async prefetch invoked");
        CHECK(atomic_load(&g_w4_ctrl.async_overlapped_calls) >= 1U,
              "w4 async prefetch for layer 1 overlapped in-flight layer 0 compute");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, rows, m, m) < 1e-4,
              "w4 async prefetch ping-pong scratch output exact");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    velri_context_destroy(ctx);
    printf("  [PASS] Wave 4A/4B (token-major KV slices, sparse gather dedup, async overlapped prefetch).\n");
}

static void test_wave4_vulkan_uva_and_transfers(velri_context *main_ctx, velri_device_id vk_dev,
                                                bool has_cpu, velri_device_id cpu_dev) {
    velri_device_caps vcaps;
    CHECK_OK(velri_context_device_caps(main_ctx, vk_dev, &vcaps), "w4 vk caps");

    /* Ensure we always have a host-memory device (works in both cpu;vulkan and vulkan-only builds). */
    velri_device_id host_dev = cpu_dev;
    if (!has_cpu) {
        if (velri_context_find_device(main_ctx, "minimal_matops", 0U, &host_dev) != VELRI_OK) {
            CHECK_OK(velri_context_register_backend(main_ctx, velri_minimal_matops_backend_vtable()),
                     "w4 vk reg mm");
            CHECK_OK(velri_context_find_device(main_ctx, "minimal_matops", 0U, &host_dev),
                     "w4 vk find mm");
        }
    }

    /* 1. Vulkan with backends.vulkan.uva=false: verify non-UVA slice-aware KV + sliding-window + gather. */
    {
        velri_backend_option no_uva_opts[1] = {
            {.backend_name = "vulkan", .key = "uva", .value = "false"},
        };
        velri_context_config ncfg = {.options = no_uva_opts, .num_options = 1U};
        velri_context *nctx = nullptr;
        CHECK_OK(velri_context_create(&ncfg, &nctx), "w4 no-uva ctx");
        velri_device_id nvk = 0U, nhost = 0U;
        CHECK_OK(velri_context_find_device(nctx, "vulkan", 0U, &nvk), "w4 no-uva vk");
        velri_device_caps ncaps;
        CHECK_OK(velri_context_device_caps(nctx, nvk, &ncaps), "w4 no-uva caps");
        CHECK(!ncaps.supports_direct_host_access && !ncaps.supports_host_ptr_import,
              "w4 backends.vulkan.uva=false disables UVA caps");
        if (velri_context_find_device(nctx, "cpu", 0U, &nhost) != VELRI_OK) {
            CHECK_OK(velri_context_register_backend(nctx, velri_minimal_matops_backend_vtable()),
                     "w4 no-uva mm");
            CHECK_OK(velri_context_find_device(nctx, "minimal_matops", 0U, &nhost),
                     "w4 no-uva find mm");
        }

        const uint32_t max_ctx = 64U, sw = 8U, nh = 4U, nkvh = 2U, hd = 64U, dim = nh * hd;
        const size_t tok_bytes = (size_t)nkvh * (size_t)hd * sizeof(float);
        velri_graph *go = nullptr, *gr = nullptr;
        vtest_tensor_list wo, wr;
        vtest_list_init(&wo);
        vtest_list_init(&wr);
        CHECK_OK(velri_graph_create(&go), "w4 no-uva kv g");
        CHECK_OK(velri_graph_create(&gr), "w4 no-uva ref g");

        velri_builder *bo = nullptr, *br = nullptr;
        CHECK_OK(velri_b_create(go, nvk, nvk, &bo), "w4 no-uva bo");
        CHECK_OK(velri_b_create(gr, nvk, nvk, &br), "w4 no-uva br");
        const size_t xdims[2] = {1U, dim};
        velri_tensor xo = velri_b_input(bo, VELRI_DTYPE_F32, 2U, xdims);
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, xdims);
        vtest_dense_sdpa_cfg as_o = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = sw, .ring_step_tokens = 1U,
            .causal = true, .store_dev = nvk, .kv_store_dev = nhost, .id_base = 100ULL,
        };
        velri_tensor yo = vtest_emit_dense_sdpa(bo, xo, &as_o, &wo, nullptr, nullptr, nullptr);
        velri_tensor oo = velri_b_output(bo, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_o = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yo.view_id}, .outputs = {oo.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(go, &cp_o, nvk, nullptr), "w4 no-uva o");

        vtest_dense_sdpa_cfg as_r = as_o;
        as_r.kv_store_dev = nvk;
        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as_r, &wr, nullptr, nullptr, nullptr);
        velri_tensor or_t = velri_b_output(br, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_r = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {or_t.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(gr, &cp_r, nvk, nullptr), "w4 no-uva r");
        velri_b_destroy(bo);
        velri_b_destroy(br);

        velri_plan *po = nullptr, *pr = nullptr;
        CHECK_OK(velri_plan_prepare(nctx, go, nullptr, &po), "w4 no-uva po");
        CHECK_OK(velri_plan_prepare(nctx, gr, nullptr, &pr), "w4 no-uva pr");
        float *wbuf = (float *)calloc((size_t)dim * (size_t)dim, sizeof(float));
        for (size_t i = 0U; i < (size_t)dim * (size_t)dim; ++i) {
            wbuf[i] = 0.02f * sinf((float)(i + 1U) * 0.13f);
        }
        for (uint32_t i = 0U; i < wo.count; ++i) {
            size_t bsz = vtest_rec_bytes(&wo.items[i]);
            CHECK_OK(velri_plan_bind_weight_host(po, wo.items[i].storage_id, wbuf, bsz), "w4 bo");
            CHECK_OK(velri_plan_bind_weight_host(pr, wr.items[i].storage_id, wbuf, bsz), "w4 br");
        }
        velri_slot *so = nullptr, *sr = nullptr;
        CHECK_OK(velri_slot_create(po, &so), "w4 no-uva so");
        CHECK_OK(velri_slot_create(pr, &sr), "w4 no-uva sr");
        float hx[256], hyo[256], hyr[256];
        CHECK_OK(velri_slot_bind_host(so, xo.storage_id, hx, sizeof(hx)), "w4 no-uva sx");
        CHECK_OK(velri_slot_bind_host(so, oo.storage_id, hyo, sizeof(hyo)), "w4 no-uva sy");
        CHECK_OK(velri_slot_bind_host(sr, xr.storage_id, hx, sizeof(hx)), "w4 no-uva rx");
        CHECK_OK(velri_slot_bind_host(sr, or_t.storage_id, hyr, sizeof(hyr)), "w4 no-uva ry");

        for (uint32_t pos = 0U; pos < 20U; ++pos) {
            for (uint32_t j = 0U; j < dim; ++j) hx[j] = cosf((float)(pos * dim + j + 1U) * 0.17f);
            velri_step_params sp = {.has_kv_len = true, .kv_len_override = pos};
            CHECK_OK(velri_slot_run(so, &sp, nullptr), "w4 no-uva step");
            CHECK_OK(velri_slot_run(sr, &sp, nullptr), "w4 no-uva ref step");
            size_t hist = (pos < sw - 1U) ? pos : (sw - 1U);
            size_t want = 2U * (hist + 1U) * tok_bytes;
            CHECK(velri_slot_last_run_transfer_bytes(so) == want,
                  "w4 Vulkan non-UVA sliding-window SDPA transfers strictly active window + 1 token");
            CHECK(velri_slot_last_run_allocs(so) == 0U, "w4 Vulkan non-UVA 0 allocs");
            for (uint32_t j = 0U; j < dim; ++j) {
                CHECK(fabsf(hyo[j] - hyr[j]) < 1e-4f, "w4 Vulkan non-UVA sliding-window parity");
            }
        }
        velri_slot_destroy(so);
        velri_slot_destroy(sr);
        velri_plan_destroy(po);
        velri_plan_destroy(pr);
        vtest_list_destroy(&wo);
        vtest_list_destroy(&wr);
        velri_graph_destroy(go);
        velri_graph_destroy(gr);
        free(wbuf);
        velri_context_destroy(nctx);
    }

    if (!vcaps.supports_direct_host_access) {
        printf("  [SKIP] Vulkan UVA subtests (device lacks direct host access).\n");
        return;
    }

    /* 2. TRUE Vulkan UVA — Host KV Cache on host_dev + Attention on vulkan:0 (0 VRAM state, 0 transfers, captured graph!). */
    {
        const uint32_t max_ctx = 64U, nh = 4U, nkvh = 2U, hd = 64U, dim = nh * hd;
        velri_graph *go = nullptr, *gr = nullptr;
        vtest_tensor_list wo, wr;
        vtest_list_init(&wo);
        vtest_list_init(&wr);
        CHECK_OK(velri_graph_create(&go), "w4 uva kv g");
        CHECK_OK(velri_graph_create(&gr), "w4 uva ref g");

        velri_builder *bo = nullptr, *br = nullptr;
        CHECK_OK(velri_b_create(go, vk_dev, vk_dev, &bo), "w4 uva bo");
        CHECK_OK(velri_b_create(gr, vk_dev, vk_dev, &br), "w4 uva br");
        const size_t xdims[2] = {1U, dim};
        velri_tensor xo = velri_b_input(bo, VELRI_DTYPE_F32, 2U, xdims);
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, xdims);
        vtest_dense_sdpa_cfg as_o = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = 0U, .causal = true,
            .store_dev = vk_dev, .kv_store_dev = host_dev, .id_base = 100ULL,
        };
        velri_storage_id ko_sid = VELRI_INVALID_ID, kr_sid = VELRI_INVALID_ID;
        velri_tensor yo = vtest_emit_dense_sdpa(bo, xo, &as_o, &wo, nullptr, &ko_sid, nullptr);
        velri_tensor oo = velri_b_output(bo, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_o = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yo.view_id}, .outputs = {oo.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(go, &cp_o, vk_dev, nullptr), "w4 uva o");

        vtest_dense_sdpa_cfg as_r = as_o;
        as_r.kv_store_dev = vk_dev;
        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as_r, &wr, nullptr, &kr_sid, nullptr);
        velri_tensor or_t = velri_b_output(br, VELRI_DTYPE_F32, 2U, xdims);
        velri_op_desc cp_r = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {or_t.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(gr, &cp_r, vk_dev, nullptr), "w4 uva r");
        velri_b_destroy(bo);
        velri_b_destroy(br);

        velri_plan *po = nullptr, *pr = nullptr;
        CHECK_OK(velri_plan_prepare(main_ctx, go, nullptr, &po), "w4 uva po");
        CHECK_OK(velri_plan_prepare(main_ctx, gr, nullptr, &pr), "w4 uva pr");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(po, &rep), "w4 uva rep");
        CHECK(rep.devices[vk_dev].state_bytes == 0U, "w4 UVA KV uses 0 VRAM state_bytes");
        CHECK(rep.num_ram_transfers == 0U, "w4 UVA KV emits 0 RAM transfers");

        float *wbuf = (float *)calloc((size_t)dim * (size_t)dim, sizeof(float));
        for (size_t i = 0U; i < (size_t)dim * (size_t)dim; ++i) {
            wbuf[i] = 0.02f * cosf((float)(i + 5U) * 0.11f);
        }
        for (uint32_t i = 0U; i < wo.count; ++i) {
            size_t bsz = vtest_rec_bytes(&wo.items[i]);
            CHECK_OK(velri_plan_bind_weight_host(po, wo.items[i].storage_id, wbuf, bsz), "w4 ubo");
            CHECK_OK(velri_plan_bind_weight_host(pr, wr.items[i].storage_id, wbuf, bsz), "w4 ubr");
        }
        velri_slot *so = nullptr, *sr = nullptr;
        CHECK_OK(velri_slot_create(po, &so), "w4 uva so");
        CHECK_OK(velri_slot_create(pr, &sr), "w4 uva sr");
        float hx[256], hyo[256], hyr[256];
        CHECK_OK(velri_slot_bind_host(so, xo.storage_id, hx, sizeof(hx)), "w4 uva sx");
        CHECK_OK(velri_slot_bind_host(so, oo.storage_id, hyo, sizeof(hyo)), "w4 uva sy");
        CHECK_OK(velri_slot_bind_host(sr, xr.storage_id, hx, sizeof(hx)), "w4 uva rx");
        CHECK_OK(velri_slot_bind_host(sr, or_t.storage_id, hyr, sizeof(hyr)), "w4 uva ry");

        for (uint32_t pos = 0U; pos < 10U; ++pos) {
            for (uint32_t j = 0U; j < dim; ++j) hx[j] = sinf((float)(pos * dim + j + 1U) * 0.19f);
            velri_step_params sp = {.has_kv_len = true, .kv_len_override = pos};
            CHECK_OK(velri_slot_run(so, &sp, nullptr), "w4 uva step");
            CHECK_OK(velri_slot_run(sr, &sp, nullptr), "w4 uva ref step");
            CHECK(velri_slot_last_run_transfer_bytes(so) == 0U, "w4 UVA KV 0 transfer bytes");
            CHECK(velri_slot_last_run_allocs(so) == 0U, "w4 UVA KV 0 hot-path allocs");
            if (pos >= 1U) {
                CHECK(velri_slot_last_run_graph_replays(so) == 1U,
                      "w4 UVA KV preserves persistent captured graph replay");
            }
            for (uint32_t j = 0U; j < dim; ++j) {
                CHECK(fabsf(hyo[j] - hyr[j]) < 1e-4f, "w4 UVA KV output matches VRAM ref");
            }
        }

        /* Verify CPU coherence directly reading back GPU-written UVA K-cache vs VRAM ref K-cache! */
        CHECK(ko_sid != VELRI_INVALID_ID && kr_sid != VELRI_INVALID_ID, "w4 find k_cache states");
        const size_t kbytes = (size_t)max_ctx * (size_t)nkvh * (size_t)hd * sizeof(float);
        float *hko = (float *)calloc(kbytes / sizeof(float), sizeof(float));
        float *hkr = (float *)calloc(kbytes / sizeof(float), sizeof(float));
        CHECK_OK(velri_slot_bind_host(so, ko_sid, hko, kbytes), "w4 bind ko");
        CHECK_OK(velri_slot_bind_host(sr, kr_sid, hkr, kbytes), "w4 bind kr");
        CHECK_OK(velri_slot_sync_state_to_host(so, ko_sid), "w4 sync ko");
        CHECK_OK(velri_slot_sync_state_to_host(sr, kr_sid), "w4 sync kr");
        for (size_t i = 0U; i < 10U * (size_t)nkvh * (size_t)hd; ++i) {
            CHECK(fabsf(hko[i] - hkr[i]) < 1e-4f, "w4 UVA K-cache host coherence exact");
        }
        free(hko);
        free(hkr);
        velri_slot_destroy(so);
        velri_slot_destroy(sr);
        velri_plan_destroy(po);
        velri_plan_destroy(pr);
        vtest_list_destroy(&wo);
        vtest_list_destroy(&wr);
        velri_graph_destroy(go);
        velri_graph_destroy(gr);
        free(wbuf);
    }

    /* 3. Split dual-plan: Prefill on host_dev + Decode on vulkan:0 sharing host KV via peer_state_uva! */
    {
        const uint32_t max_ctx = 64U, nh = 4U, nkvh = 2U, hd = 64U, dim = nh * hd;
        velri_graph *gp = nullptr, *gd = nullptr, *gr = nullptr;
        vtest_tensor_list wp, wd, wr;
        vtest_list_init(&wp);
        vtest_list_init(&wd);
        vtest_list_init(&wr);
        CHECK_OK(velri_graph_create(&gp), "w4 split prefill g");
        CHECK_OK(velri_graph_create(&gd), "w4 split decode g");
        CHECK_OK(velri_graph_create(&gr), "w4 split ref g");

        velri_builder *bp = nullptr, *bd = nullptr, *br = nullptr;
        CHECK_OK(velri_b_create(gp, host_dev, host_dev, &bp), "w4 bp");
        CHECK_OK(velri_b_create(gd, vk_dev, vk_dev, &bd), "w4 bd");
        CHECK_OK(velri_b_create(gr, host_dev, host_dev, &br), "w4 br");

        const size_t pdims[2] = {4U, dim}, ddims[2] = {1U, dim};
        velri_tensor xp = velri_b_input(bp, VELRI_DTYPE_F32, 2U, pdims);
        xp.is_seq_dynamic = true;
        velri_tensor xd = velri_b_input(bd, VELRI_DTYPE_F32, 2U, ddims);
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, pdims);
        xr.is_seq_dynamic = true;
        vtest_dense_sdpa_cfg as_p = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = 0U, .causal = true,
            .store_dev = host_dev, .kv_store_dev = host_dev, .id_base = 100ULL,
        };
        velri_tensor yp = vtest_emit_dense_sdpa(bp, xp, &as_p, &wp, nullptr, nullptr, nullptr);
        velri_tensor op = velri_b_output(bp, VELRI_DTYPE_F32, 2U, pdims);
        velri_op_desc cpp = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yp.view_id}, .outputs = {op.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(gp, &cpp, host_dev, nullptr), "w4 split op");

        vtest_dense_sdpa_cfg as_d = as_p;
        as_d.store_dev = vk_dev;
        velri_tensor yd = vtest_emit_dense_sdpa(bd, xd, &as_d, &wd, nullptr, nullptr, nullptr);
        velri_tensor od = velri_b_output(bd, VELRI_DTYPE_F32, 2U, ddims);
        velri_op_desc cpd = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yd.view_id}, .outputs = {od.view_id}, .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(gd, &cpd, vk_dev, nullptr), "w4 split od");

        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as_p, &wr, nullptr, nullptr, nullptr);
        velri_tensor or_t = velri_b_output(br, VELRI_DTYPE_F32, 2U, pdims);
        velri_op_desc cpr = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {or_t.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(gr, &cpr, host_dev, nullptr), "w4 split or");
        velri_b_destroy(bp);
        velri_b_destroy(bd);
        velri_b_destroy(br);

        velri_plan *pp = nullptr, *pd = nullptr, *pr = nullptr;
        CHECK_OK(velri_plan_prepare(main_ctx, gp, nullptr, &pp), "w4 split pp");
        CHECK_OK(velri_plan_prepare(main_ctx, gd, nullptr, &pd), "w4 split pd");
        CHECK_OK(velri_plan_prepare(main_ctx, gr, nullptr, &pr), "w4 split pr");
        float *wbuf = (float *)calloc((size_t)dim * (size_t)dim, sizeof(float));
        for (size_t i = 0U; i < (size_t)dim * (size_t)dim; ++i) {
            wbuf[i] = 0.02f * sinf((float)(i + 3U) * 0.09f);
        }
        for (uint32_t i = 0U; i < wp.count; ++i) {
            size_t bsz = vtest_rec_bytes(&wp.items[i]);
            CHECK_OK(velri_plan_bind_weight_host(pp, wp.items[i].storage_id, wbuf, bsz), "w4 sbp");
            CHECK_OK(velri_plan_bind_weight_host(pd, wd.items[i].storage_id, wbuf, bsz), "w4 sbd");
            CHECK_OK(velri_plan_bind_weight_host(pr, wr.items[i].storage_id, wbuf, bsz), "w4 sbr");
        }
        velri_slot *sp_slot = nullptr, *sd_slot = nullptr, *sr_slot = nullptr;
        CHECK_OK(velri_slot_create(pp, &sp_slot), "w4 split sp_slot");
        CHECK_OK(velri_slot_create_shared_state(pd, sp_slot, &sd_slot), "w4 split sd_slot shared");
        CHECK_OK(velri_slot_create(pr, &sr_slot), "w4 split sr_slot");

        float hxp[4 * 256], hyp[4 * 256], hxd[256], hyd[256], hyr[4 * 256];
        for (size_t i = 0U; i < 4U * dim; ++i) hxp[i] = cosf((float)(i + 1U) * 0.21f);
        CHECK_OK(velri_slot_bind_host(sp_slot, xp.storage_id, hxp, sizeof(hxp)), "w4 sp x");
        CHECK_OK(velri_slot_bind_host(sp_slot, op.storage_id, hyp, sizeof(hyp)), "w4 sp y");
        CHECK_OK(velri_slot_bind_host(sd_slot, xd.storage_id, hxd, sizeof(hxd)), "w4 sd x");
        CHECK_OK(velri_slot_bind_host(sd_slot, od.storage_id, hyd, sizeof(hyd)), "w4 sd y");
        CHECK_OK(velri_slot_bind_host(sr_slot, xr.storage_id, hxp, sizeof(hxp)), "w4 sr x");
        CHECK_OK(velri_slot_bind_host(sr_slot, or_t.storage_id, hyr, sizeof(hyr)), "w4 sr y");

        velri_step_params pstep = {.has_seq_len = true, .seq_len_override = 4U, .has_kv_len = true, .kv_len_override = 0U};
        CHECK_OK(velri_slot_run(sp_slot, &pstep, nullptr), "w4 split prefill run");
        CHECK_OK(velri_slot_run(sr_slot, &pstep, nullptr), "w4 split ref prefill");

        for (uint32_t pos = 4U; pos < 8U; ++pos) {
            for (uint32_t j = 0U; j < dim; ++j) hxd[j] = sinf((float)(pos * dim + j + 1U) * 0.31f);
            memcpy(hxp, hxd, sizeof(hxd));
            velri_step_params dstep = {.has_seq_len = true, .seq_len_override = 1U, .has_kv_len = true, .kv_len_override = pos};
            CHECK_OK(velri_slot_run(sd_slot, &dstep, nullptr), "w4 split vk decode");
            CHECK_OK(velri_slot_run(sr_slot, &dstep, nullptr), "w4 split ref decode");
            CHECK(velri_slot_last_run_transfer_bytes(sd_slot) == 0U, "w4 split UVA decode 0 transfers");
            CHECK(velri_slot_last_run_allocs(sd_slot) == 0U, "w4 split UVA decode 0 allocs");
            for (uint32_t j = 0U; j < dim; ++j) {
                CHECK(fabsf(hyd[j] - hyr[j]) < 1e-4f, "w4 split prefill(host)+decode(vk UVA) parity");
            }
        }
        velri_slot_destroy(sd_slot);
        velri_slot_destroy(sp_slot);
        velri_slot_destroy(sr_slot);
        velri_plan_destroy(pd);
        velri_plan_destroy(pp);
        velri_plan_destroy(pr);
        vtest_list_destroy(&wd);
        vtest_list_destroy(&wp);
        vtest_list_destroy(&wr);
        velri_graph_destroy(gd);
        velri_graph_destroy(gp);
        velri_graph_destroy(gr);
        free(wbuf);
    }

    /* 4. Host WEIGHT UVA (aligned heap + real read-only file mmap) for GATHER + T=1 LINEAR on vulkan:0! */
    {
        const size_t vocab = 256U, dim = 64U;
        const size_t emb_bytes = vocab * dim * sizeof(float);
        const size_t w_bytes = dim * dim * sizeof(float);
        float *hemb = (float *)velri_os_aligned_alloc(4096U, emb_bytes);
        float *hw = (float *)velri_os_aligned_alloc(4096U, w_bytes);
        CHECK(hemb && hw, "w4 alloc uva weights");
        for (size_t i = 0U; i < vocab * dim; ++i) hemb[i] = 0.05f * sinf((float)(i + 1U) * 0.07f);
        for (size_t i = 0U; i < dim * dim; ++i) hw[i] = 0.03f * cosf((float)(i + 1U) * 0.11f);

        /* Prepare read-only mmap weight buffer on Linux to test VK_EXT_external_memory_host + fallback. */
        const void *mmap_emb_ptr = hemb;
#ifdef __linux__
        char tmp_path[128];
        snprintf(tmp_path, sizeof(tmp_path), "/tmp/velri_w4_uva_%ld.bin", (long)getpid());
        int fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        void *mapped_file = MAP_FAILED;
        if (fd >= 0) {
            ssize_t nw = write(fd, hemb, emb_bytes);
            if (nw == (ssize_t)emb_bytes) {
                mapped_file = mmap(nullptr, emb_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped_file != MAP_FAILED) {
                    mmap_emb_ptr = mapped_file;
                }
            }
            close(fd);
            unlink(tmp_path);
        }
#endif
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w4 uva w g");
        velri_storage_id s_emb = add_f32_storage(g, VELRI_STORAGE_WEIGHT, vocab * dim, host_dev);
        velri_storage_id s_w = add_f32_storage(g, VELRI_STORAGE_WEIGHT, dim * dim, host_dev);
        velri_storage_desc id_d = {
            .kind = VELRI_STORAGE_INPUT, .dtype = VELRI_DTYPE_I32,
            .byte_size = sizeof(int32_t), .align = 64U, .device_id = vk_dev,
        };
        velri_storage_id s_ids = VELRI_INVALID_ID;
        CHECK_OK(velri_graph_add_storage(g, &id_d, &s_ids), "w4 uw ids");
        velri_storage_id s_h = add_f32_storage(g, VELRI_STORAGE_SCRATCH, dim, vk_dev);
        velri_storage_id s_y = add_f32_storage(g, VELRI_STORAGE_OUTPUT, dim, vk_dev);

        velri_view_id v_ids = VELRI_INVALID_ID;
        velri_tensor_view vid_d = {.storage_id = s_ids, .dtype = VELRI_DTYPE_I32, .rank = 1U, .dims = {1U}, .strides = {1U}};
        CHECK_OK(velri_graph_add_view(g, &vid_d, &v_ids), "w4 uw vids");
        velri_op_desc op_g = {
            .kind = VELRI_OP_GATHER, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, s_emb, vocab, dim), v_ids},
            .outputs = {add_2d_view(g, s_h, 1U, dim)},
        };
        velri_op_desc op_l = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, s_h, 1U, dim), add_2d_view(g, s_w, dim, dim)},
            .outputs = {add_2d_view(g, s_y, 1U, dim)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g, &op_g, vk_dev, nullptr), "w4 uw op_g");
        CHECK_OK(velri_graph_add_op(g, &op_l, vk_dev, nullptr), "w4 uw op_l");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(main_ctx, g, nullptr, &plan), "w4 uw plan");
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "w4 uw rep");
        CHECK(rep.num_ram_transfers == 0U, "w4 UVA host weights emit 0 RAM transfers");
        CHECK_OK(velri_plan_bind_weight_host(plan, s_emb, mmap_emb_ptr, emb_bytes), "w4 bind mmap emb");
        CHECK_OK(velri_plan_bind_weight_host(plan, s_w, hw, w_bytes), "w4 bind heap w");
        bool heap_imported = velri_plan_weight_is_uva_imported(plan, s_w);
        bool mmap_imported = velri_plan_weight_is_uva_imported(plan, s_emb);
        if (vcaps.supports_host_ptr_import) {
            CHECK(heap_imported, "w4 page-aligned heap weight zero-copy imported via VK_EXT_external_memory_host");
        }

        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "w4 uw slot");
        int32_t tok = 73;
        float hy[64] = {0}, href[64] = {0};
        velri_linear_desc ld = velri_desc_f32();
        ref_linear_run(&ld, 1U, dim, dim, &hemb[(size_t)tok * dim], dim, nullptr, hw, dim, nullptr, nullptr, href, dim);
        CHECK_OK(velri_slot_bind_host(slot, s_ids, &tok, sizeof(tok)), "w4 uw tok");
        CHECK_OK(velri_slot_bind_host(slot, s_y, hy, sizeof(hy)), "w4 uw y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w4 uw run");
        CHECK(velri_slot_last_run_transfer_bytes(slot) == 0U, "w4 UVA host weight 0 transfer bytes");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w4 UVA host weight 0 allocs");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 1U, dim, dim) < 1e-4,
              "w4 UVA host weight (heap + mmap_ro) output exact");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
#ifdef __linux__
        if (mapped_file != MAP_FAILED) {
            munmap(mapped_file, emb_bytes);
        }
#endif
        velri_os_aligned_free(hemb);
        velri_os_aligned_free(hw);
        printf("  [INFO] Vulkan UVA import (%s): heap=%s, mmap_ro=%s.\n", vcaps.device_name,
               heap_imported ? "zero-copy-imported" : "shared-host-fallback",
               mmap_imported ? "zero-copy-imported" : "shared-host-fallback");
    }

    /* 5. High-reuse prefill (max_t=32) offloaded weights on vulkan:0 -> dedicated xfer_queue + async prefetch! */
    {
        const size_t rows = 32U, dim = 64U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w4 vk prefill async g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, rows * dim, vk_dev);
        velri_storage_id sw0 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, dim * dim, host_dev);
        velri_storage_id sw1 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, dim * dim, host_dev);
        velri_storage_id sh = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * dim, vk_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * dim, vk_dev);
        velri_op_desc l0 = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, sx, rows, dim), add_2d_view(g, sw0, dim, dim)},
            .outputs = {add_2d_view(g, sh, rows, dim)}, .attr.linear.desc = velri_desc_f32(),
        };
        velri_op_desc l1 = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, sh, rows, dim), add_2d_view(g, sw1, dim, dim)},
            .outputs = {add_2d_view(g, sy, rows, dim)}, .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g, &l0, vk_dev, nullptr), "w4 vk l0");
        CHECK_OK(velri_graph_add_op(g, &l1, vk_dev, nullptr), "w4 vk l1");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(main_ctx, g, nullptr, &plan), "w4 vk async plan");
        float *hx = (float *)calloc(rows * dim, sizeof(float));
        float *hw0 = (float *)calloc(dim * dim, sizeof(float));
        float *hw1 = (float *)calloc(dim * dim, sizeof(float));
        float *hmid = (float *)calloc(rows * dim, sizeof(float));
        float *href = (float *)calloc(rows * dim, sizeof(float));
        float *hy = (float *)calloc(rows * dim, sizeof(float));
        for (size_t i = 0U; i < rows * dim; ++i) hx[i] = 0.2f * sinf((float)(i + 1U) * 0.13f);
        for (size_t i = 0U; i < dim * dim; ++i) {
            hw0[i] = 0.03f * cosf((float)(i + 3U) * 0.09f);
            hw1[i] = 0.03f * sinf((float)(i + 7U) * 0.11f);
        }
        velri_linear_desc ld = velri_desc_f32();
        ref_linear_run(&ld, rows, dim, dim, hx, dim, nullptr, hw0, dim, nullptr, nullptr, hmid, dim);
        ref_linear_run(&ld, rows, dim, dim, hmid, dim, nullptr, hw1, dim, nullptr, nullptr, href, dim);

        CHECK_OK(velri_plan_bind_weight_host(plan, sw0, hw0, dim * dim * sizeof(float)), "w4 vk bw0");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw1, hw1, dim * dim * sizeof(float)), "w4 vk bw1");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "w4 vk async slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * dim * sizeof(float)), "w4 vk bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * dim * sizeof(float)), "w4 vk by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w4 vk async run");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w4 vk async prefill 0 allocs");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, rows, dim, dim) < 1e-4,
              "w4 vk dedicated transfer queue + timeline semaphore async prefetch exact");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hw0); free(hw1); free(hmid); free(href); free(hy);
    }

    /* 6. UMA zero-copy path on any secondary UMA Vulkan device (e.g. llvmpipe vulkan:1). */
    velri_device_id uma_vk = 0U;
    if (velri_context_find_device(main_ctx, "vulkan", 1U, &uma_vk) == VELRI_OK) {
        velri_device_caps ucaps;
        CHECK_OK(velri_context_device_caps(main_ctx, uma_vk, &ucaps), "w4 uma caps");
        if (ucaps.is_uma) {
            const size_t dim = 64U;
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "w4 uma g");
            velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, dim, uma_vk);
            velri_storage_id sw = add_f32_storage(g, VELRI_STORAGE_WEIGHT, dim * dim, uma_vk);
            velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, dim, uma_vk);
            velri_op_desc op = {
                .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_2d_view(g, sx, 1U, dim), add_2d_view(g, sw, dim, dim)},
                .outputs = {add_2d_view(g, sy, 1U, dim)}, .attr.linear.desc = velri_desc_f32(),
            };
            CHECK_OK(velri_graph_add_op(g, &op, uma_vk, nullptr), "w4 uma op");
            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(main_ctx, g, nullptr, &plan), "w4 uma plan");
            float hx[64], hw[64 * 64], hy[64], href[64];
            for (size_t i = 0U; i < dim; ++i) hx[i] = 0.5f * sinf((float)(i + 1U));
            for (size_t i = 0U; i < dim * dim; ++i) hw[i] = 0.04f * cosf((float)(i + 1U));
            velri_linear_desc ld = velri_desc_f32();
            ref_linear_run(&ld, 1U, dim, dim, hx, dim, nullptr, hw, dim, nullptr, nullptr, href, dim);
            CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, sizeof(hw)), "w4 uma bw");
            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "w4 uma slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "w4 uma bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, sizeof(hy)), "w4 uma by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w4 uma run");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "w4 uma 0 allocs");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 1U, dim, dim) < 1e-4,
                  "w4 UMA Vulkan zero-copy direct host map output exact");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
    }

    printf("  [PASS] Wave 4C/4D (Vulkan UVA KV+weights+split-plan, non-UVA slices, xfer_queue+timeline, UMA).\n");
}

/* ---- Wave 5 Regression Tests: Multi-Tenant Pool, Affinity, F16 KV, Split-KV, Par-Softmax ---- */

/* Reference online softmax attention over token-major KV [cache_cap, n_kv_heads, head_dim]. */
static void w5_ref_sdpa_f32(const float *q, const float *k_cache, const float *v_cache,
                            float *out, uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t head_dim, uint32_t kv_pos, uint32_t cache_cap,
                            uint32_t sliding_window, bool ring_kv) {
    uint32_t kv_end = kv_pos + 1U;
    if (!ring_kv && kv_end > cache_cap) kv_end = cache_cap;
    uint32_t kv_start = (sliding_window > 0U && kv_end > sliding_window) ? (kv_end - sliding_window) : 0U;
    uint32_t len = (kv_end > kv_start) ? (kv_end - kv_start) : 0U;
    if (ring_kv && len > cache_cap) len = cache_cap;
    double scale = 1.0 / sqrt((double)head_dim);
    uint32_t hpg = n_heads / n_kv_heads;
    double *scores = (double *)calloc(len ? len : 1U, sizeof(double));
    for (uint32_t h = 0U; h < n_heads; ++h) {
        uint32_t kvh = h / hpg;
        const float *qh = q + (size_t)h * head_dim;
        float *oh = out + (size_t)h * head_dim;
        double mx = -1e300;
        for (uint32_t i = 0U; i < len; ++i) {
            uint32_t slot = ring_kv ? ((kv_start + i) % cache_cap) : (kv_start + i);
            const float *kr = k_cache + ((size_t)slot * n_kv_heads + kvh) * head_dim;
            double dot = 0.0;
            for (uint32_t d = 0U; d < head_dim; ++d) dot += (double)qh[d] * (double)kr[d];
            scores[i] = dot * scale;
            if (scores[i] > mx) mx = scores[i];
        }
        double sum = 0.0;
        for (uint32_t i = 0U; i < len; ++i) {
            scores[i] = exp(scores[i] - mx);
            sum += scores[i];
        }
        for (uint32_t d = 0U; d < head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t i = 0U; i < len; ++i) {
                uint32_t slot = ring_kv ? ((kv_start + i) % cache_cap) : (kv_start + i);
                const float *vr = v_cache + ((size_t)slot * n_kv_heads + kvh) * head_dim;
                acc += scores[i] * (double)vr[d];
            }
            oh[d] = (float)(sum > 0.0 ? acc / sum : 0.0);
        }
    }
    free(scores);
}

static void w5_verify_cpu_sdpa_splitkv(velri_context *ctx, velri_device_id cpu_dev,
                                       uint32_t head_dim, velri_dtype kv_dtype, bool ring_kv) {
    const uint32_t n_heads = 2U;
    const uint32_t n_kv_heads = 1U;
    const uint32_t max_seq = 16U;
    const uint32_t cache_cap = ring_kv ? 320U : 448U;
    const uint32_t sliding_window = ring_kv ? 300U : 0U;
    const uint32_t prefill_tokens = ring_kv ? 420U : 384U;

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "w5 sdpa g");
    velri_storage_id sq = add_f32_storage(g, VELRI_STORAGE_INPUT, (size_t)max_seq * n_heads * head_dim, cpu_dev);
    velri_storage_id sk = add_f32_storage(g, VELRI_STORAGE_INPUT, (size_t)max_seq * n_kv_heads * head_dim, cpu_dev);
    velri_storage_id sv = add_f32_storage(g, VELRI_STORAGE_INPUT, (size_t)max_seq * n_kv_heads * head_dim, cpu_dev);
    velri_storage_id so = add_f32_storage(g, VELRI_STORAGE_OUTPUT, (size_t)max_seq * n_heads * head_dim, cpu_dev);
    size_t kv_bytes = (size_t)cache_cap * n_kv_heads * head_dim * velri_dtype_bytes(kv_dtype);
    velri_storage_id skc = 0U, svc = 0U;
    velri_storage_desc kvd = {
        .kind = VELRI_STORAGE_STATE,
        .dtype = kv_dtype,
        .byte_size = kv_bytes,
        .align = 64U,
        .device_id = cpu_dev,
        .flags = VELRI_STORAGE_FLAG_NO_ZERO_INIT,
    };
    CHECK_OK(velri_graph_add_storage(g, &kvd, &skc), "w5 skc");
    CHECK_OK(velri_graph_add_storage(g, &kvd, &svc), "w5 svc");
    velri_storage_id s_scores =
        add_f32_storage(g, VELRI_STORAGE_SCRATCH, (size_t)max_seq * n_heads * cache_cap, cpu_dev);

    velri_view_id vq = add_2d_view(g, sq, max_seq, (size_t)n_heads * head_dim);
    velri_view_id vk = add_2d_view(g, sk, max_seq, (size_t)n_kv_heads * head_dim);
    velri_view_id vv = add_2d_view(g, sv, max_seq, (size_t)n_kv_heads * head_dim);
    velri_view_id vo = add_2d_view(g, so, max_seq, (size_t)n_heads * head_dim);
    velri_tensor_view kvd_v = {
        .storage_id = skc,
        .dtype = kv_dtype,
        .rank = 3U,
        .dims = {cache_cap, n_kv_heads, head_dim},
        .strides = {(size_t)n_kv_heads * head_dim, head_dim, 1U},
    };
    velri_view_id vkc = 0U, vvc = 0U, vsc = 0U;
    CHECK_OK(velri_graph_add_view(g, &kvd_v, &vkc), "w5 vkc");
    kvd_v.storage_id = svc;
    CHECK_OK(velri_graph_add_view(g, &kvd_v, &vvc), "w5 vvc");
    velri_tensor_view sc_v = {
        .storage_id = s_scores,
        .dtype = VELRI_DTYPE_F32,
        .rank = 3U,
        .dims = {max_seq, n_heads, cache_cap},
        .strides = {(size_t)n_heads * cache_cap, cache_cap, 1U},
    };
    CHECK_OK(velri_graph_add_view(g, &sc_v, &vsc), "w5 vsc");

    uint32_t eff_max_ctx = ring_kv ? 1024U : cache_cap;
    float eff_scale = 1.0f / sqrtf((float)head_dim);
    velri_node_id first_node = 0U, last_node = 0U;
    velri_op_desc k_wr = {
        .kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vk}, .outputs = {vkc}, .dynamic_seq = true,
        .attr.slice_write = {.max_ctx = eff_max_ctx, .ring_wrap = ring_kv},
    };
    velri_op_desc v_wr = {
        .kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vv}, .outputs = {vvc}, .dynamic_seq = true,
        .attr.slice_write = {.max_ctx = eff_max_ctx, .ring_wrap = ring_kv},
    };
    velri_op_desc qk_op = {
        .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vq, vkc}, .outputs = {vsc}, .dynamic_seq = true,
        .attr.batched_matmul = {
            .layout = VELRI_BMM_SEQ_NT, .n_heads = n_heads, .n_groups = n_kv_heads,
            .in_dim = head_dim, .out_dim = cache_cap, .scale = eff_scale,
            .dynamic_kv = true, .max_ctx = eff_max_ctx, .ring_kv = ring_kv,
        },
    };
    velri_op_desc mask_op = {
        .kind = VELRI_OP_MASK, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vsc}, .outputs = {vsc}, .dynamic_seq = true,
        .attr.mask = {.causal = true, .sliding_window = sliding_window,
                      .max_ctx = eff_max_ctx, .ring_kv = ring_kv},
    };
    velri_op_desc sm_op = {
        .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {vsc}, .outputs = {vsc}, .dynamic_seq = true,
        .attr.softmax = {.dynamic_kv = true, .max_ctx = eff_max_ctx, .ring_kv = ring_kv},
    };
    velri_op_desc pv_op = {
        .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {vsc, vvc}, .outputs = {vo}, .dynamic_seq = true,
        .attr.batched_matmul = {
            .layout = VELRI_BMM_SEQ_NN, .n_heads = n_heads, .n_groups = n_kv_heads,
            .in_dim = cache_cap, .out_dim = head_dim, .scale = 1.0f,
            .dynamic_kv = true, .max_ctx = eff_max_ctx, .ring_kv = ring_kv,
        },
    };
    CHECK_OK(velri_graph_add_op(g, &k_wr, cpu_dev, &first_node), "w5 k_wr");
    CHECK_OK(velri_graph_add_op(g, &v_wr, cpu_dev, nullptr), "w5 v_wr");
    CHECK_OK(velri_graph_add_op(g, &qk_op, cpu_dev, nullptr), "w5 qk_op");
    CHECK_OK(velri_graph_add_op(g, &mask_op, cpu_dev, nullptr), "w5 mask_op");
    CHECK_OK(velri_graph_add_op(g, &sm_op, cpu_dev, nullptr), "w5 sm_op");
    CHECK_OK(velri_graph_add_op(g, &pv_op, cpu_dev, &last_node), "w5 pv_op");

    velri_graph_region rd = {
        .kind = VELRI_REGION_SDPA,
        .first_node = first_node,
        .last_node = last_node,
        .num_inputs = 3U,
        .num_outputs = 3U,
        .inputs = {vq, vk, vv, VELRI_INVALID_ID, VELRI_INVALID_ID},
        .outputs = {vo, vkc, vvc},
        .attr.sdpa = {
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim_k = head_dim,
            .head_dim_v = head_dim,
            .scale = eff_scale,
            .max_ctx = eff_max_ctx,
            .sliding_window = sliding_window,
            .causal = true,
            .ring_kv = ring_kv,
        },
    };
    CHECK_OK(velri_graph_add_region(g, &rd), "w5 add sdpa region");

    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w5 sdpa plan");
    CHECK_OK(velri_slot_create(plan, &slot), "w5 sdpa slot");

    float *hq = (float *)calloc((size_t)max_seq * n_heads * head_dim, sizeof(float));
    float *hk = (float *)calloc((size_t)max_seq * n_kv_heads * head_dim, sizeof(float));
    float *hv = (float *)calloc((size_t)max_seq * n_kv_heads * head_dim, sizeof(float));
    float *ho = (float *)calloc((size_t)max_seq * n_heads * head_dim, sizeof(float));
    float *ref_k = (float *)calloc((size_t)cache_cap * n_kv_heads * head_dim, sizeof(float));
    float *ref_v = (float *)calloc((size_t)cache_cap * n_kv_heads * head_dim, sizeof(float));
    float *ref_o = (float *)calloc((size_t)n_heads * head_dim, sizeof(float));

    CHECK_OK(velri_slot_bind_host(slot, sq, hq, (size_t)max_seq * n_heads * head_dim * sizeof(float)), "w5 bq");
    CHECK_OK(velri_slot_bind_host(slot, sk, hk, (size_t)max_seq * n_kv_heads * head_dim * sizeof(float)), "w5 bk");
    CHECK_OK(velri_slot_bind_host(slot, sv, hv, (size_t)max_seq * n_kv_heads * head_dim * sizeof(float)), "w5 bv");
    CHECK_OK(velri_slot_bind_host(slot, so, ho, (size_t)max_seq * n_heads * head_dim * sizeof(float)), "w5 bo");

    /* Fill KV history in chunks of max_seq = 16. */
    for (uint32_t pos = 0U; pos < prefill_tokens; pos += max_seq) {
        uint32_t t = (prefill_tokens - pos < max_seq) ? (prefill_tokens - pos) : max_seq;
        for (uint32_t r = 0U; r < t; ++r) {
            uint32_t tok = pos + r;
            uint32_t cslot = ring_kv ? (tok % cache_cap) : tok;
            for (uint32_t h = 0U; h < n_heads; ++h) {
                for (uint32_t d = 0U; d < head_dim; ++d) {
                    hq[((size_t)r * n_heads + h) * head_dim + d] =
                        0.4f * sinf(0.11f * (float)(tok + 1U) + 0.07f * (float)(h + 1U) + 0.03f * (float)d);
                }
            }
            for (uint32_t d = 0U; d < head_dim; ++d) {
                float kv = 0.5f * cosf(0.09f * (float)(tok + 1U) + 0.05f * (float)d);
                float vv_val = 0.6f * sinf(0.13f * (float)(tok + 1U) - 0.04f * (float)d);
                hk[(size_t)r * head_dim + d] = kv;
                hv[(size_t)r * head_dim + d] = vv_val;
                ref_k[(size_t)cslot * head_dim + d] = kv;
                ref_v[(size_t)cslot * head_dim + d] = vv_val;
            }
        }
        velri_step_params sp = {
            .has_seq_len = true, .seq_len_override = t, .has_kv_len = true, .kv_len_override = pos,
        };
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "w5 sdpa prefill chunk");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w5 sdpa prefill 0 allocs");
    }

    /* Single-token decode step at pos = prefill_tokens: active_t * n_heads = 2 < 4 workers -> Split-KV! */
    {
        uint32_t tok = prefill_tokens;
        uint32_t cslot = ring_kv ? (tok % cache_cap) : tok;
        for (uint32_t h = 0U; h < n_heads; ++h) {
            for (uint32_t d = 0U; d < head_dim; ++d) {
                hq[(size_t)h * head_dim + d] =
                    0.5f * sinf(0.17f * (float)(h + 1U) + 0.02f * (float)d);
            }
        }
        for (uint32_t d = 0U; d < head_dim; ++d) {
            float kv = 0.5f * cosf(0.09f * (float)(tok + 1U) + 0.05f * (float)d);
            float vv_val = 0.6f * sinf(0.13f * (float)(tok + 1U) - 0.04f * (float)d);
            hk[d] = kv;
            hv[d] = vv_val;
            ref_k[(size_t)cslot * head_dim + d] = kv;
            ref_v[(size_t)cslot * head_dim + d] = vv_val;
        }
        velri_step_params sp = {
            .has_seq_len = true, .seq_len_override = 1U, .has_kv_len = true, .kv_len_override = tok,
        };
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "w5 sdpa split-kv decode");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w5 sdpa split-kv 0 allocs");

        w5_ref_sdpa_f32(hq, ref_k, ref_v, ref_o, n_heads, n_kv_heads, head_dim, tok, cache_cap,
                        sliding_window, ring_kv);
        double tol = (kv_dtype == VELRI_DTYPE_F16) ? 5e-3 : 1e-4;
        double diff = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ref_o, ho, n_heads, head_dim, head_dim);
        if (diff >= tol) {
            fprintf(stderr, "FAIL w5 sdpa split-kv d=%u f16=%d ring=%d diff=%g >= %g\n",
                    head_dim, (int)(kv_dtype == VELRI_DTYPE_F16), (int)ring_kv, diff, tol);
            exit(1);
        }
    }

    free(hq); free(hk); free(hv); free(ho); free(ref_k); free(ref_v); free(ref_o);
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

typedef struct {
    velri_slot *slot;
    const float *ref_y;
    const float *ref_sm;
    float *y;
    float *sm;
    size_t y_n;
    size_t sm_n;
    bool ok;
} w5_mt_slot_arg;

static void w5_mt_slot_thread(void *varg) {
    w5_mt_slot_arg *a = (w5_mt_slot_arg *)varg;
    a->ok = true;
    for (uint32_t it = 0U; it < 8U; ++it) {
        if (velri_slot_run(a->slot, nullptr, nullptr) != VELRI_OK ||
            velri_slot_last_run_allocs(a->slot) != 0U) {
            a->ok = false;
            return;
        }
        for (size_t i = 0U; i < a->y_n; ++i) {
            if (fabsf(a->y[i] - a->ref_y[i]) > 1e-3f) {
                a->ok = false;
                return;
            }
        }
        for (size_t i = 0U; i < a->sm_n; ++i) {
            if (fabsf(a->sm[i] - a->ref_sm[i]) > 1e-5f) {
                a->ok = false;
                return;
            }
        }
    }
}

static void test_wave5_pool_and_cpu(velri_context *ctx, velri_device_id cpu_dev, bool has_cpu) {
    /* Multi-tenant velri_pool contract lives in the CPU brick test (`tests/backend/test_cpu_pool.c`). */
    if (!has_cpu) {
        return;
    }

    /* 2. CPU F16 KV + FlashDecoding Split-KV (small d=64, wide d=320, wrapped ring-buffer). */
    w5_verify_cpu_sdpa_splitkv(ctx, cpu_dev, 64U, VELRI_DTYPE_F32, false);
    w5_verify_cpu_sdpa_splitkv(ctx, cpu_dev, 64U, VELRI_DTYPE_F16, false);
    w5_verify_cpu_sdpa_splitkv(ctx, cpu_dev, 320U, VELRI_DTYPE_F32, false);
    w5_verify_cpu_sdpa_splitkv(ctx, cpu_dev, 320U, VELRI_DTYPE_F16, false);
    w5_verify_cpu_sdpa_splitkv(ctx, cpu_dev, 64U, VELRI_DTYPE_F16, true);

    /* 3. CPU 2-pass parallel single-row large-vocab Softmax (32768 cols, out-of-place + in-place). */
    for (int inplace = 0; inplace < 2; ++inplace) {
        const size_t cols = 32768U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w5 sm g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, cols, cpu_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, cols, cpu_dev);
        velri_view_id vx = add_2d_view(g, sx, 1U, cols);
        velri_view_id vy = add_2d_view(g, sy, 1U, cols);
        if (inplace) {
            velri_op_desc cp = {
                .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vx}, .outputs = {vy}, .attr.axpby = {.alpha = 1.0f},
            };
            CHECK_OK(velri_graph_add_op(g, &cp, cpu_dev, nullptr), "w5 sm copy");
        }
        velri_op_desc op = {
            .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {inplace ? vy : vx}, .outputs = {vy},
        };
        CHECK_OK(velri_graph_add_op(g, &op, cpu_dev, nullptr), "w5 sm op");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w5 sm plan");
        CHECK_OK(velri_slot_create(plan, &slot), "w5 sm slot");
        float *hx = (float *)calloc(cols, sizeof(float));
        float *hy = (float *)calloc(cols, sizeof(float));
        float *href = (float *)calloc(cols, sizeof(float));
        double mx = -1e300;
        for (size_t i = 0U; i < cols; ++i) {
            hx[i] = 5.0f * sinf(0.0017f * (float)i) + 2.0f * cosf(0.0003f * (float)i);
            if ((double)hx[i] > mx) mx = (double)hx[i];
        }
        double sum = 0.0;
        for (size_t i = 0U; i < cols; ++i) sum += exp((double)hx[i] - mx);
        for (size_t i = 0U; i < cols; ++i) href[i] = (float)(exp((double)hx[i] - mx) / sum);
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, cols * sizeof(float)), "w5 sm bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, cols * sizeof(float)), "w5 sm by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w5 sm run");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w5 sm 0 allocs");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 1U, cols, cols) < 1e-5,
              "w5 parallel large-vocab softmax exact");
        free(hx);
        free(hy);
        free(href);
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 4. CPU Ortho Inner-DCT multi-row hoisted cos() table round-trip (block_size=0, cols=96=32*3). */
    {
        const size_t rows = 8U, cols = 96U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w5 ortho g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, rows * cols, cpu_dev);
        velri_storage_id sm = add_f32_storage(g, VELRI_STORAGE_SCRATCH, rows * cols, cpu_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * cols, cpu_dev);
        velri_view_id vx = add_2d_view(g, sx, rows, cols);
        velri_view_id vm = add_2d_view(g, sm, rows, cols);
        velri_view_id vy = add_2d_view(g, sy, rows, cols);
        velri_op_desc fwd = {
            .kind = VELRI_OP_FWHT, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vx}, .outputs = {vm}, .attr.fwht = {.block_size = 0U, .inverse = false},
        };
        velri_op_desc inv = {
            .kind = VELRI_OP_FWHT, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vm}, .outputs = {vy}, .attr.fwht = {.block_size = 0U, .inverse = true},
        };
        CHECK_OK(velri_graph_add_op(g, &fwd, cpu_dev, nullptr), "w5 ortho fwd");
        CHECK_OK(velri_graph_add_op(g, &inv, cpu_dev, nullptr), "w5 ortho inv");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w5 ortho plan");
        CHECK_OK(velri_slot_create(plan, &slot), "w5 ortho slot");
        float hx[8 * 96], hy[8 * 96] = {0};
        for (size_t i = 0U; i < rows * cols; ++i) hx[i] = sinf(0.19f * (float)(i + 1U));
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "w5 ortho bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, sizeof(hy)), "w5 ortho by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w5 ortho run");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w5 ortho 0 allocs");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hx, hy, rows, cols, cols) < 1e-4,
              "w5 ortho hoisted inner-DCT round-trip exact");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 5. Multi-tenant 4-thread concurrent CPU slots running W8A8 GEMM + large Softmax simultaneously. */
    {
        const size_t rows = 16U, m = 131U, k = 129U, sm_cols = 20480U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w5 mt g");
        velri_storage_desc d_xi8 = {.kind = VELRI_STORAGE_INPUT, .dtype = VELRI_DTYPE_I8, .byte_size = rows * k, .align = 64U, .device_id = cpu_dev};
        velri_storage_desc d_wi8 = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_I8, .byte_size = m * k, .align = 64U, .device_id = cpu_dev};
        velri_storage_id sx = 0U, sw = 0U;
        CHECK_OK(velri_graph_add_storage(g, &d_xi8, &sx), "w5 mt sx");
        CHECK_OK(velri_graph_add_storage(g, &d_wi8, &sw), "w5 mt sw");
        velri_storage_id sxs = add_f32_storage(g, VELRI_STORAGE_INPUT, rows, cpu_dev);
        velri_storage_id sws = add_f32_storage(g, VELRI_STORAGE_WEIGHT, m, cpu_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, rows * m, cpu_dev);
        velri_storage_id ssm_in = add_f32_storage(g, VELRI_STORAGE_INPUT, sm_cols, cpu_dev);
        velri_storage_id ssm_out = add_f32_storage(g, VELRI_STORAGE_OUTPUT, sm_cols, cpu_dev);

        velri_tensor_view vdx = {.storage_id = sx, .dtype = VELRI_DTYPE_I8, .rank = 2U, .dims = {rows, k}, .strides = {k, 1U}};
        velri_tensor_view vdw = {.storage_id = sw, .dtype = VELRI_DTYPE_I8, .rank = 2U, .dims = {m, k}, .strides = {k, 1U}};
        velri_view_id vx = 0U, vw = 0U;
        CHECK_OK(velri_graph_add_view(g, &vdx, &vx), "w5 mt vx");
        CHECK_OK(velri_graph_add_view(g, &vdw, &vw), "w5 mt vw");
        velri_op_desc lin = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
            .inputs = {vx, vw, VELRI_INVALID_ID, add_1d_view(g, sxs, rows), add_1d_view(g, sws, m)},
            .outputs = {add_2d_view(g, sy, rows, m)},
            .attr.linear = {.desc = velri_desc_w8a8_f32()},
        };
        velri_op_desc sm = {
            .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, ssm_in, 1U, sm_cols)},
            .outputs = {add_2d_view(g, ssm_out, 1U, sm_cols)},
        };
        CHECK_OK(velri_graph_add_op(g, &lin, cpu_dev, nullptr), "w5 mt lin");
        CHECK_OK(velri_graph_add_op(g, &sm, cpu_dev, nullptr), "w5 mt sm");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan), "w5 mt plan");
        CHECK(velri_plan_weight_is_packed(plan, sw), "w5 mt odd-shape W8A8 packed");

        int8_t *hw = (int8_t *)calloc(m * k, 1U);
        float *hws = (float *)calloc(m, sizeof(float));
        uint64_t rng = 0x55AA1234U;
        velri_test_fill_dtype(VELRI_DTYPE_I8, hw, m * k, &rng, 1.0f);
        for (size_t i = 0U; i < m; ++i) hws[i] = 0.01f * (float)((i % 7U) + 1U);
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, m * k), "w5 mt bind w");
        CHECK_OK(velri_plan_bind_weight_host(plan, sws, hws, m * sizeof(float)), "w5 mt bind ws");

        velri_slot *slots[4] = {0};
        int8_t *hxs_buf[4] = {0};
        float *hxsc[4] = {0}, *hys[4] = {0}, *href_y[4] = {0}, *hsmi[4] = {0}, *hsmo[4] = {0}, *href_sm[4] = {0};
        w5_mt_slot_arg sargs[4];
        velri_os_thread *sths[4] = {0};
        velri_linear_desc w8d = velri_desc_w8a8_f32();
        for (uint32_t t = 0U; t < 4U; ++t) {
            CHECK_OK(velri_slot_create(plan, &slots[t]), "w5 mt slot");
            hxs_buf[t] = (int8_t *)calloc(rows * k, 1U);
            hxsc[t] = (float *)calloc(rows, sizeof(float));
            hys[t] = (float *)calloc(rows * m, sizeof(float));
            href_y[t] = (float *)calloc(rows * m, sizeof(float));
            hsmi[t] = (float *)calloc(sm_cols, sizeof(float));
            hsmo[t] = (float *)calloc(sm_cols, sizeof(float));
            href_sm[t] = (float *)calloc(sm_cols, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_I8, hxs_buf[t], rows * k, &rng, 1.0f);
            for (size_t r = 0U; r < rows; ++r) hxsc[t][r] = 0.02f * (float)((r + t) % 5U + 1U);
            ref_linear_run(&w8d, rows, m, k, hxs_buf[t], k, hxsc[t], hw, k, hws, nullptr, href_y[t], m);
            double mx = -1e300, sum = 0.0;
            for (size_t i = 0U; i < sm_cols; ++i) {
                hsmi[t][i] = 3.0f * sinf(0.002f * (float)(i + t * 31U));
                if ((double)hsmi[t][i] > mx) mx = (double)hsmi[t][i];
            }
            for (size_t i = 0U; i < sm_cols; ++i) sum += exp((double)hsmi[t][i] - mx);
            for (size_t i = 0U; i < sm_cols; ++i) href_sm[t][i] = (float)(exp((double)hsmi[t][i] - mx) / sum);
            CHECK_OK(velri_slot_bind_host(slots[t], sx, hxs_buf[t], rows * k), "w5 mt bx");
            CHECK_OK(velri_slot_bind_host(slots[t], sxs, hxsc[t], rows * sizeof(float)), "w5 mt bxs");
            CHECK_OK(velri_slot_bind_host(slots[t], sy, hys[t], rows * m * sizeof(float)), "w5 mt by");
            CHECK_OK(velri_slot_bind_host(slots[t], ssm_in, hsmi[t], sm_cols * sizeof(float)), "w5 mt bsmi");
            CHECK_OK(velri_slot_bind_host(slots[t], ssm_out, hsmo[t], sm_cols * sizeof(float)), "w5 mt bsmo");
            sargs[t] = (w5_mt_slot_arg){
                .slot = slots[t], .ref_y = href_y[t], .ref_sm = href_sm[t],
                .y = hys[t], .sm = hsmo[t], .y_n = rows * m, .sm_n = sm_cols, .ok = false,
            };
        }
        for (uint32_t t = 0U; t < 4U; ++t) {
            CHECK(velri_os_thread_spawn(&sths[t], w5_mt_slot_thread, &sargs[t]), "w5 mt spawn");
        }
        for (uint32_t t = 0U; t < 4U; ++t) {
            velri_os_thread_join(sths[t]);
            CHECK(sargs[t].ok, "w5 4-thread concurrent CPU slots exact with 0 allocs");
            velri_slot_destroy(slots[t]);
            free(hxs_buf[t]); free(hxsc[t]); free(hys[t]); free(href_y[t]);
            free(hsmi[t]); free(hsmo[t]); free(href_sm[t]);
        }
        free(hw); free(hws);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    printf("  [PASS] Wave 5A/5B/5C (multi-tenant pool+affinity, canonical W8A8, F16 KV, Split-KV, par-softmax, ortho hoist).\n");
}

typedef struct {
    velri_slot *slot;
    const float *x_in;
    float *y_out;
    const float *ref_y;
    size_t y_n;
    size_t kv_len;
    bool ok;
} w6_vk_mt_arg;

static void w6_vk_mt_thread(void *arg) {
    w6_vk_mt_arg *a = (w6_vk_mt_arg *)arg;
    a->ok = true;
    for (uint32_t it = 0U; it < 16U; ++it) {
        velri_step_params sp = {
            .has_seq_len = true, .seq_len_override = 1U,
            .has_kv_len = true, .kv_len_override = a->kv_len,
        };
        if (velri_slot_run(a->slot, &sp, nullptr) != VELRI_OK) {
            a->ok = false;
            return;
        }
        if (velri_slot_last_run_allocs(a->slot) != 0U) {
            a->ok = false;
            return;
        }
        for (size_t i = 0U; i < a->y_n; ++i) {
            if (fabsf(a->y_out[i] - a->ref_y[i]) > 2e-2f || !isfinite(a->y_out[i])) {
                a->ok = false;
                return;
            }
        }
    }
}

static void test_wave6_vulkan_scaleout(velri_context *ctx, velri_device_id vk_dev, bool has_cpu,
                                       velri_device_id cpu_dev) {
    /* 1. Hybrid sliding-window (sw=64) + global (sw=0) 2-layer captured indirect decode graph
     *    across kv_pos=0..520 (crossing Split-KV thresholds 128, 256, 512 with 100% replay!). */
    {
        const uint32_t nh = 4U, nkvh = 2U, hd = 128U, dim = nh * hd;
        const uint32_t max_ctx = 560U, sw = 64U;
        velri_graph *vg = nullptr, *cg = nullptr;
        vtest_tensor_list vw, cw;
        vtest_list_init(&vw);
        vtest_list_init(&cw);
        CHECK_OK(velri_graph_create(&vg), "w6 hyb vg");
        if (has_cpu) CHECK_OK(velri_graph_create(&cg), "w6 hyb cg");

        velri_storage_id vsx = add_f32_storage(vg, VELRI_STORAGE_INPUT, dim, vk_dev);
        velri_storage_id vsy = add_f32_storage(vg, VELRI_STORAGE_OUTPUT, dim, vk_dev);
        velri_builder *vb = nullptr;
        CHECK_OK(velri_b_create(vg, vk_dev, vk_dev, &vb), "w6 hyb vb");
        velri_tensor vx = {
            .storage_id = vsx,
            .view_id = add_2d_view(vg, vsx, 1U, dim),
            .dtype = VELRI_DTYPE_F32,
            .rank = 2U, .dims = {1U, dim}, .device_id = vk_dev, .valid = true,
        };
        vtest_dense_sdpa_cfg l0_vk = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = sw, .ring_step_tokens = 1U,
            .causal = true, .f16_kv = true,
            .store_dev = vk_dev, .kv_store_dev = vk_dev, .id_base = 100ULL,
        };
        vtest_dense_sdpa_cfg l1_vk = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = 0U,
            .causal = true, .f16_kv = true,
            .store_dev = vk_dev, .kv_store_dev = vk_dev, .id_base = 200ULL,
        };
        velri_tensor vh1 = vtest_emit_dense_sdpa(vb, vx, &l0_vk, &vw, nullptr, nullptr, nullptr);
        velri_tensor vh2 = vtest_emit_dense_sdpa(vb, vh1, &l1_vk, &vw, nullptr, nullptr, nullptr);
        CHECK_OK(velri_b_status(vb), "w6 hyb vk build");
        velri_b_destroy(vb);
        velri_op_desc vcp = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {vh2.view_id}, .outputs = {add_2d_view(vg, vsy, 1U, dim)},
            .attr.axpby = {.alpha = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(vg, &vcp, vk_dev, nullptr), "w6 hyb vk out");

        velri_plan *vplan = nullptr, *cplan = nullptr;
        velri_slot *vslot = nullptr, *cslot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, vg, nullptr, &vplan), "w6 hyb vk prep");

        velri_storage_id csx = 0U, csy = 0U;
        if (has_cpu) {
            csx = add_f32_storage(cg, VELRI_STORAGE_INPUT, dim, cpu_dev);
            csy = add_f32_storage(cg, VELRI_STORAGE_OUTPUT, dim, cpu_dev);
            velri_builder *cb = nullptr;
            CHECK_OK(velri_b_create(cg, cpu_dev, cpu_dev, &cb), "w6 hyb cb");
            velri_tensor cx = {
                .storage_id = csx,
                .view_id = add_2d_view(cg, csx, 1U, dim),
                .dtype = VELRI_DTYPE_F32,
                .rank = 2U, .dims = {1U, dim}, .device_id = cpu_dev, .valid = true,
            };
            vtest_dense_sdpa_cfg l0_cpu = l0_vk;
            l0_cpu.store_dev = cpu_dev;
            l0_cpu.kv_store_dev = cpu_dev;
            vtest_dense_sdpa_cfg l1_cpu = l1_vk;
            l1_cpu.store_dev = cpu_dev;
            l1_cpu.kv_store_dev = cpu_dev;
            velri_tensor ch1 = vtest_emit_dense_sdpa(cb, cx, &l0_cpu, &cw, nullptr, nullptr, nullptr);
            velri_tensor ch2 = vtest_emit_dense_sdpa(cb, ch1, &l1_cpu, &cw, nullptr, nullptr, nullptr);
            CHECK_OK(velri_b_status(cb), "w6 hyb cpu build");
            velri_b_destroy(cb);
            velri_op_desc ccp = {
                .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {ch2.view_id}, .outputs = {add_2d_view(cg, csy, 1U, dim)},
                .attr.axpby = {.alpha = 1.0f},
            };
            CHECK_OK(velri_graph_add_op(cg, &ccp, cpu_dev, nullptr), "w6 hyb cpu out");
            CHECK_OK(velri_plan_prepare(ctx, cg, nullptr, &cplan), "w6 hyb cpu prep");
        }

        /* Allocate and bind identical small deterministic weights */
        float **wbufs = (float **)calloc(vw.count, sizeof(float *));
        CHECK(wbufs != nullptr, "w6 hyb wbufs");
        uint32_t seed = 0x60061234U;
        for (uint32_t i = 0U; i < vw.count; ++i) {
            size_t elems = vtest_rec_elems(&vw.items[i]);
            wbufs[i] = (float *)malloc(elems * sizeof(float));
            CHECK(wbufs[i] != nullptr, "w6 hyb w");
            for (size_t j = 0U; j < elems; ++j) {
                seed = seed * 1664525U + 1013904223U;
                wbufs[i][j] = ((float)((int32_t)(seed >> 8) % 201) - 100.0f) * 0.0005f;
            }
            CHECK_OK(velri_plan_bind_weight_host(vplan, vw.items[i].storage_id, wbufs[i],
                                                 elems * sizeof(float)),
                     "w6 hyb vk bind w");
            if (has_cpu) {
                CHECK(i < cw.count && cw.items[i].tag == vw.items[i].tag, "w6 hyb match cpu w");
                CHECK_OK(velri_plan_bind_weight_host(cplan, cw.items[i].storage_id, wbufs[i],
                                                     elems * sizeof(float)),
                         "w6 hyb cpu bind w");
            }
        }

        CHECK_OK(velri_slot_create(vplan, &vslot), "w6 hyb vk slot");
        if (has_cpu) CHECK_OK(velri_slot_create(cplan, &cslot), "w6 hyb cpu slot");
        float hx[512], hvy[512], hcy[512];
        CHECK_OK(velri_slot_bind_host(vslot, vsx, hx, sizeof(hx)), "w6 hyb vk bx");
        CHECK_OK(velri_slot_bind_host(vslot, vsy, hvy, sizeof(hvy)), "w6 hyb vk by");
        if (has_cpu) {
            CHECK_OK(velri_slot_bind_host(cslot, csx, hx, sizeof(hx)), "w6 hyb cpu bx");
            CHECK_OK(velri_slot_bind_host(cslot, csy, hcy, sizeof(hcy)), "w6 hyb cpu by");
        }

        for (uint32_t kv = 0U; kv <= 520U; ++kv) {
            for (uint32_t d = 0U; d < dim; ++d) {
                seed = seed * 1664525U + 1013904223U;
                hx[d] = ((float)((int32_t)(seed >> 8) % 201) - 100.0f) * 0.01f;
            }
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = 1U,
                .has_kv_len = true, .kv_len_override = kv,
            };
            CHECK_OK(velri_slot_run(vslot, &sp, nullptr), "w6 hyb vk run");
            CHECK(velri_slot_last_run_allocs(vslot) == 0U, "w6 hyb vk 0 allocs");
            CHECK(velri_slot_last_run_graph_replays(vslot) == 1U,
                  "w6 hyb single indirect graph replays at every kv_pos=0..520");
            if (has_cpu) {
                CHECK_OK(velri_slot_run(cslot, &sp, nullptr), "w6 hyb cpu run");
                if (kv == 0U || kv == 63U || kv == 64U || kv == 127U || kv == 128U ||
                    kv == 255U || kv == 256U || kv == 519U || kv == 520U) {
                    float max_err = 0.0f;
                    for (uint32_t d = 0U; d < dim; ++d) {
                        float e = fabsf(hvy[d] - hcy[d]);
                        if (e > max_err) max_err = e;
                        CHECK(isfinite(hvy[d]), "w6 hyb finite");
                    }
                    CHECK(max_err <= 2e-3f, "w6 hyb vk vs cpu exact parity");
                }
            }
        }

        for (uint32_t i = 0U; i < vw.count; ++i) free(wbufs[i]);
        free(wbufs);
        velri_slot_destroy(vslot);
        velri_plan_destroy(vplan);
        vtest_list_destroy(&vw);
        velri_graph_destroy(vg);
        if (has_cpu) {
            velri_slot_destroy(cslot);
            velri_plan_destroy(cplan);
            vtest_list_destroy(&cw);
            velri_graph_destroy(cg);
        }
    }

    /* 2. 4-thread concurrent Vulkan Split-K GEMV + Split-KV decode (pooled splitk_pool, off-mutex
     *    encoding, zero splitk_busy stall, 0 hot-path allocs). */
    {
        const uint32_t K = 4096U, N = 128U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w6 mt g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, K, vk_dev);
        velri_storage_id sw = add_f32_storage(g, VELRI_STORAGE_WEIGHT, (size_t)N * K, vk_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, N, vk_dev);
        velri_op_desc lin = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_2d_view(g, sx, 1U, K), add_2d_view(g, sw, N, K)},
            .outputs = {add_2d_view(g, sy, 1U, N)},
            .attr.linear.desc = velri_desc_f32(),
        };
        CHECK_OK(velri_graph_add_op(g, &lin, vk_dev, nullptr), "w6 mt lin");
        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 mt prep");

        float *hw = (float *)malloc((size_t)N * K * sizeof(float));
        CHECK(hw != nullptr, "w6 mt hw");
        for (size_t i = 0U; i < (size_t)N * K; ++i) hw[i] = (float)((int)(i % 19U) - 9) * 0.002f;
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, (size_t)N * K * sizeof(float)), "w6 mt bw");

        velri_slot *slots[4];
        float *hxs[4], *hys[4], *hrefs[4];
        w6_vk_mt_arg args[4];
        velri_os_thread *ths[4];
        for (uint32_t t = 0U; t < 4U; ++t) {
            CHECK_OK(velri_slot_create(plan, &slots[t]), "w6 mt slot");
            hxs[t] = (float *)malloc(K * sizeof(float));
            hys[t] = (float *)calloc(N, sizeof(float));
            hrefs[t] = (float *)calloc(N, sizeof(float));
            CHECK(hxs[t] && hys[t] && hrefs[t], "w6 mt bufs");
            for (uint32_t k = 0U; k < K; ++k) hxs[t][k] = (float)((int)((k + t * 7U) % 13U) - 6) * 0.01f;
            for (uint32_t n = 0U; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0U; k < K; ++k) acc += (double)hxs[t][k] * (double)hw[(size_t)n * K + k];
                hrefs[t][n] = (float)acc;
            }
            CHECK_OK(velri_slot_bind_host(slots[t], sx, hxs[t], K * sizeof(float)), "w6 mt bx");
            CHECK_OK(velri_slot_bind_host(slots[t], sy, hys[t], N * sizeof(float)), "w6 mt by");
            args[t] = (w6_vk_mt_arg){
                .slot = slots[t], .x_in = hxs[t], .y_out = hys[t],
                .ref_y = hrefs[t], .y_n = N, .kv_len = 0U, .ok = false,
            };
        }
        for (uint32_t t = 0U; t < 4U; ++t) {
            CHECK(velri_os_thread_spawn(&ths[t], w6_vk_mt_thread, &args[t]), "w6 mt spawn");
        }
        for (uint32_t t = 0U; t < 4U; ++t) {
            velri_os_thread_join(ths[t]);
            CHECK(args[t].ok, "w6 4-thread concurrent Vulkan Split-K exact with 0 allocs");
            velri_slot_destroy(slots[t]);
            free(hxs[t]); free(hys[t]); free(hrefs[t]);
        }
        free(hw);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 3. Coalescing vk_mem_block sub-allocator stress: 256+ distinct allocations across 2 plans/slots */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w6 sub g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, 16U, vk_dev);
        velri_storage_id sy = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 16U, vk_dev);
        velri_view_id cur = add_1d_view(g, sx, 16U);
        velri_storage_id weights[128];
        for (uint32_t i = 0U; i < 128U; ++i) {
            weights[i] = add_f32_storage(g, VELRI_STORAGE_STATE, 16U, vk_dev);
            velri_storage_id nxt = (i == 127U) ? sy : add_f32_storage(g, VELRI_STORAGE_SCRATCH, 16U, vk_dev);
            velri_view_id vnxt = add_1d_view(g, nxt, 16U);
            velri_op_desc add = {
                .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {cur, add_1d_view(g, weights[i], 16U)}, .outputs = {vnxt},
                .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
            };
            CHECK_OK(velri_graph_add_op(g, &add, vk_dev, nullptr), "w6 sub add");
            cur = vnxt;
        }
        velri_plan *plan = nullptr;
        velri_slot *s0 = nullptr, *s1 = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 sub prep");
        CHECK_OK(velri_slot_create(plan, &s0), "w6 sub s0");
        CHECK_OK(velri_slot_create(plan, &s1), "w6 sub s1");
        float hx[16], hy0[16], hy1[16], hs[16];
        for (uint32_t i = 0U; i < 16U; ++i) { hx[i] = (float)i; hs[i] = 1.0f; }
        CHECK_OK(velri_slot_bind_host(s0, sx, hx, sizeof(hx)), "w6 sub bx0");
        CHECK_OK(velri_slot_bind_host(s0, sy, hy0, sizeof(hy0)), "w6 sub by0");
        CHECK_OK(velri_slot_bind_host(s1, sx, hx, sizeof(hx)), "w6 sub bx1");
        CHECK_OK(velri_slot_bind_host(s1, sy, hy1, sizeof(hy1)), "w6 sub by1");
        for (uint32_t i = 0U; i < 128U; ++i) {
            CHECK_OK(velri_slot_bind_host(s0, weights[i], hs, sizeof(hs)), "w6 sub bs0");
            CHECK_OK(velri_slot_sync_state_from_host(s0, weights[i]), "w6 sub sync0");
            CHECK_OK(velri_slot_bind_host(s1, weights[i], hs, sizeof(hs)), "w6 sub bs1");
            CHECK_OK(velri_slot_sync_state_from_host(s1, weights[i]), "w6 sub sync1");
        }
        CHECK_OK(velri_slot_run(s0, nullptr, nullptr), "w6 sub run0");
        CHECK_OK(velri_slot_run(s1, nullptr, nullptr), "w6 sub run1");
        for (uint32_t i = 0U; i < 16U; ++i) {
            CHECK(fabsf(hy0[i] - ((float)i + 128.0f)) < 1e-4f &&
                      fabsf(hy1[i] - ((float)i + 128.0f)) < 1e-4f,
                  "w6 sub-allocator 256+ buffers exact");
        }
        velri_slot_destroy(s0);
        velri_slot_destroy(s1);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    printf("  [PASS] Wave 6A/6B (hybrid sw+global indirect graph kv=0..520, 4-thread Vulkan Split-K, sub-allocator stress).\n");
}

static velri_tensor_view make_test_view_2d(velri_storage_id sid, velri_dtype dt, size_t r,
                                           size_t c) {
    return (velri_tensor_view){
        .storage_id = sid,
        .dtype = dt,
        .rank = 2U,
        .dims = {r, c, 0U, 0U},
        .strides = {c, 1U, 0U, 0U},
        .byte_offset = 0U,
    };
}

static velri_tensor_view make_test_view_1d(velri_storage_id sid, velri_dtype dt, size_t n) {
    return (velri_tensor_view){
        .storage_id = sid,
        .dtype = dt,
        .rank = 1U,
        .dims = {n, 0U, 0U, 0U},
        .strides = {1U, 0U, 0U, 0U},
        .byte_offset = 0U,
    };
}

static velri_tensor_view make_test_view_3d(velri_storage_id sid, velri_dtype dt, size_t d0,
                                           size_t d1, size_t d2) {
    return (velri_tensor_view){
        .storage_id = sid,
        .dtype = dt,
        .rank = 3U,
        .dims = {d0, d1, d2, 0U},
        .strides = {d1 * d2, d2, 1U, 0U},
        .byte_offset = 0U,
    };
}

static void test_p1_region_validators_and_emitters(velri_context *ctx) {
    velri_device_id mm_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &mm_dev),
             "p1 find minimal_matops");

    /* 1. Direct validator checks (valid + invalid cases for all 3 new region kinds) */
    {
        velri_resolved_region reg = {0};
        reg.kind = VELRI_REGION_ADD_RMSNORM;
        reg.num_inputs = 3U;
        reg.num_outputs = 4U;
        reg.input_present[0] = reg.input_present[1] = reg.input_present[2] = true;
        reg.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 3U, 13U);
        reg.inputs[1] = make_test_view_2d(2U, VELRI_DTYPE_F32, 3U, 13U);
        reg.inputs[2] = make_test_view_1d(3U, VELRI_DTYPE_F32, 13U);
        reg.outputs[0] = reg.inputs[0];
        reg.outputs[1] = make_test_view_2d(4U, VELRI_DTYPE_F32, 3U, 13U);
        reg.outputs[2] = make_test_view_2d(5U, VELRI_DTYPE_I8, 3U, 13U);
        reg.outputs[3] = make_test_view_1d(6U, VELRI_DTYPE_F32, 3U);
        reg.raw.attr.add_rmsnorm.eps = 1e-5f;
        reg.raw.attr.add_rmsnorm.quantize_out = true;
        CHECK_OK(velri_region_validate(&reg), "valid ADD_RMSNORM+quant");

        velri_resolved_region bad = reg;
        bad.raw.attr.add_rmsnorm.eps = 0.0f;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID, "ADD_RMSNORM eps<=0 rejected");
        bad = reg;
        bad.num_outputs = 2U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ADD_RMSNORM quant output count mismatch rejected");
        bad = reg;
        bad.outputs[0] = make_test_view_2d(99U, VELRI_DTYPE_F32, 3U, 13U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ADD_RMSNORM non-inplace res output rejected");
        bad = reg;
        bad.outputs[1] = reg.inputs[0];
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ADD_RMSNORM norm_out overlapping res rejected");
    }
    {
        velri_resolved_region reg = {0};
        reg.kind = VELRI_REGION_NORM_QUANT;
        reg.num_inputs = 3U;
        reg.num_outputs = 3U;
        reg.input_present[0] = reg.input_present[1] = reg.input_present[2] = true;
        reg.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 4U, 13U);
        reg.inputs[1] = make_test_view_1d(2U, VELRI_DTYPE_F32, 13U);
        reg.inputs[2] = make_test_view_1d(3U, VELRI_DTYPE_F32, 13U);
        reg.outputs[0] = reg.inputs[0]; /* inplace norm_out allowed */
        reg.outputs[1] = make_test_view_2d(4U, VELRI_DTYPE_I8, 4U, 13U);
        reg.outputs[2] = make_test_view_1d(5U, VELRI_DTYPE_F32, 4U);
        reg.raw.attr.norm_quant.is_layernorm = true;
        reg.raw.attr.norm_quant.eps = 1e-5f;
        CHECK_OK(velri_region_validate(&reg), "valid NORM_QUANT layernorm");

        velri_resolved_region bad = reg;
        bad.raw.attr.norm_quant.unit_offset = true;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "NORM_QUANT layernorm+unit_offset rejected");
        bad = reg;
        bad.outputs[1] = make_test_view_2d(4U, VELRI_DTYPE_F32, 4U, 13U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "NORM_QUANT non-I8 q_out rejected");
        bad = reg;
        bad.outputs[2] = make_test_view_1d(4U, VELRI_DTYPE_F32, 4U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "NORM_QUANT overlapping q/s rejected");
    }
    {
        velri_resolved_region reg = {0};
        reg.kind = VELRI_REGION_GATED_ACT;
        reg.num_inputs = 2U;
        reg.num_outputs = 3U;
        reg.input_present[0] = reg.input_present[1] = true;
        reg.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 3U, 13U);
        reg.inputs[1] = make_test_view_2d(2U, VELRI_DTYPE_F32, 3U, 13U);
        reg.outputs[0] = reg.inputs[0]; /* inplace gate allowed */
        reg.outputs[1] = make_test_view_2d(3U, VELRI_DTYPE_I8, 3U, 13U);
        reg.outputs[2] = make_test_view_1d(4U, VELRI_DTYPE_F32, 3U);
        reg.raw.attr.gated_act.act_kind = VELRI_ACT_SILU;
        reg.raw.attr.gated_act.clamp_limit = 2.0f;
        reg.raw.attr.gated_act.quantize_out = true;
        CHECK_OK(velri_region_validate(&reg), "valid GATED_ACT+clamp+quant");

        velri_resolved_region bad = reg;
        bad.raw.attr.gated_act.clamp_limit = -1.0f;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_ACT negative clamp rejected");
        bad = reg;
        bad.outputs[0] = reg.inputs[1];
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_ACT out overlapping up rejected");
        bad = reg;
        bad.inputs[0] = make_test_view_1d(1U, VELRI_DTYPE_F32, 13U);
        bad.inputs[1] = make_test_view_1d(2U, VELRI_DTYPE_F32, 13U);
        bad.outputs[0] = bad.inputs[0];
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_ACT quant on 1D rejected");
    }

    /* 2. Emitters execute cleanly on T0 (minimal_matops) with non-multiple-of-4 dim D=13 */
    const size_t max_t = 3U, dim = 13U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "p1 emitters graph");
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, mm_dev, mm_dev, &b), "p1 emitters builder");

    const size_t d2[2] = {max_t, dim};
    const size_t d1[1] = {dim};
    velri_tensor res_in = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
    velri_tensor delta_in = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
    velri_tensor w_rms = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1);
    velri_tensor b_ln = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, d1);
    velri_tensor up_in = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
    res_in.is_seq_dynamic = true;
    delta_in.is_seq_dynamic = true;
    up_in.is_seq_dynamic = true;

    /* Copy res_in into scratch so ADD_RMSNORM mutates scratch in-place; clear res.is_seq_dynamic
     * before calling velri_region_add_rmsnorm to verify out_residual merges delta_in.is_seq_dynamic. */
    velri_tensor res = velri_b_add(b, res_in, delta_in); /* res = res_in + delta_in */
    res.is_seq_dynamic = false;
    velri_tensor res_updated = VELRI_TENSOR_NONE;
    velri_tensor q1 = VELRI_TENSOR_NONE, s1 = VELRI_TENSOR_NONE;
    const velri_add_rmsnorm_params p_ar = {.eps = 1e-5f, .unit_offset = true, .quantize_out = true};
    velri_tensor n1 = velri_region_add_rmsnorm(b, res, delta_in, w_rms, &p_ar, &res_updated, &q1,
                                               &s1);
    CHECK(res_updated.valid && res_updated.storage_id == res.storage_id &&
              res_updated.is_seq_dynamic,
          "velri_region_add_rmsnorm out_residual must merge is_seq_dynamic");
    res = res_updated;

    velri_tensor q2 = VELRI_TENSOR_NONE, s2 = VELRI_TENSOR_NONE;
    const velri_norm_quant_params p_nq = {
        .is_layernorm = true, .eps = 1e-5f, .unit_offset = false, .inplace = false};
    velri_tensor n2 = velri_region_norm_quant(b, n1, w_rms, b_ln, &p_nq, &q2, &s2);

    velri_tensor q3 = VELRI_TENSOR_NONE, s3 = VELRI_TENSOR_NONE;
    const velri_gated_act_params p_ga = {.act_kind = VELRI_ACT_SILU,
                                         .clamp_limit = 1.5f,
                                         .inplace_gate = false,
                                         .quantize_out = true};
    velri_tensor g_out = velri_region_gated_act(b, n2, up_in, &p_ga, &q3, &s3);

    velri_tensor out_res = velri_b_output(b, VELRI_DTYPE_F32, 2U, d2);
    velri_tensor out_g = velri_b_output(b, VELRI_DTYPE_F32, 2U, d2);
    out_res.is_seq_dynamic = true;
    out_g.is_seq_dynamic = true;
    /* Copy outputs via VEC_AXPBY (alpha=1, beta=0) */
    velri_op_desc cp1 = {.kind = VELRI_OP_VEC_AXPBY,
                         .num_inputs = 1U,
                         .num_outputs = 1U,
                         .inputs = {res.view_id},
                         .outputs = {out_res.view_id},
                         .dynamic_seq = true,
                         .attr.axpby = {.alpha = 1.0f, .beta = 0.0f}};
    velri_op_desc cp2 = {.kind = VELRI_OP_VEC_AXPBY,
                         .num_inputs = 1U,
                         .num_outputs = 1U,
                         .inputs = {g_out.view_id},
                         .outputs = {out_g.view_id},
                         .dynamic_seq = true,
                         .attr.axpby = {.alpha = 1.0f, .beta = 0.0f}};
    CHECK_OK(velri_graph_add_op(g, &cp1, mm_dev, nullptr), "p1 cp1");
    CHECK_OK(velri_graph_add_op(g, &cp2, mm_dev, nullptr), "p1 cp2");
    CHECK_OK(velri_b_status(b), "p1 builder status");
    CHECK(velri_graph_region_count(g) == 3U, "p1 3 regions recorded");
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "p1 prepare");
    float hw[13], hb[13];
    for (size_t i = 0U; i < dim; ++i) {
        hw[i] = 0.1f * (float)(i + 1U);
        hb[i] = -0.05f * (float)i;
    }
    CHECK_OK(velri_plan_bind_weight_host(plan, w_rms.storage_id, hw, sizeof(hw)), "p1 bind w");
    CHECK_OK(velri_plan_bind_weight_host(plan, b_ln.storage_id, hb, sizeof(hb)), "p1 bind b");

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "p1 slot");
    float h_res_in[3 * 13], h_delta[3 * 13], h_up[3 * 13], h_out_res[3 * 13], h_out_g[3 * 13];
    for (size_t i = 0U; i < max_t * dim; ++i) {
        h_res_in[i] = 0.25f * (float)((int)(i % 9U) - 4);
        h_delta[i] = 0.15f * (float)((int)(i % 7U) - 3);
        h_up[i] = 0.4f * (float)((int)(i % 11U) - 5);
    }
    CHECK_OK(velri_slot_bind_host(slot, res_in.storage_id, h_res_in, sizeof(h_res_in)), "p1 b0");
    CHECK_OK(velri_slot_bind_host(slot, delta_in.storage_id, h_delta, sizeof(h_delta)), "p1 b1");
    CHECK_OK(velri_slot_bind_host(slot, up_in.storage_id, h_up, sizeof(h_up)), "p1 b2");
    CHECK_OK(velri_slot_bind_host(slot, out_res.storage_id, h_out_res, sizeof(h_out_res)), "p1 b3");
    CHECK_OK(velri_slot_bind_host(slot, out_g.storage_id, h_out_g, sizeof(h_out_g)), "p1 b4");

    /* Dynamic seq_len = 2 (< max_t = 3) */
    velri_step_params sp = {.has_seq_len = true, .seq_len_override = 2U};
    CHECK_OK(velri_slot_run(slot, &sp, nullptr), "p1 run dyn");

    for (size_t r = 0U; r < 2U; ++r) {
        double ss = 0.0;
        float row_res[13];
        for (size_t c = 0U; c < dim; ++c) {
            size_t idx = r * dim + c;
            row_res[c] = (h_res_in[idx] + h_delta[idx]) + h_delta[idx];
            CHECK(fabsf(h_out_res[idx] - row_res[c]) < 1e-5f, "p1 ADD_RMSNORM res exact");
            ss += (double)row_res[c] * (double)row_res[c];
        }
        double inv_rms = 1.0 / sqrt(ss / (double)dim + 1e-5);
        float row_n1[13];
        double mean = 0.0;
        for (size_t c = 0U; c < dim; ++c) {
            row_n1[c] = (float)((double)row_res[c] * inv_rms * (1.0 + (double)hw[c]));
            mean += (double)row_n1[c];
        }
        mean /= (double)dim;
        double var = 0.0;
        for (size_t c = 0U; c < dim; ++c) {
            double d = (double)row_n1[c] - mean;
            var += d * d;
        }
        double inv_std = 1.0 / sqrt(var / (double)dim + 1e-5);
        for (size_t c = 0U; c < dim; ++c) {
            size_t idx = r * dim + c;
            double ln = ((double)row_n1[c] - mean) * inv_std * (double)hw[c] + (double)hb[c];
            double g_clamped = ln < -1.5 ? -1.5 : (ln > 1.5 ? 1.5 : ln);
            double u_clamped = h_up[idx] < -1.5f ? -1.5 : (h_up[idx] > 1.5f ? 1.5 : (double)h_up[idx]);
            double ref_g = (g_clamped / (1.0 + exp(-g_clamped))) * u_clamped;
            CHECK(fabs((double)h_out_g[idx] - ref_g) < 1e-4, "p1 GATED_ACT+LN+ADD_RMSNORM exact");
        }
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);

    /* 3. Backend tier capability reporting (T0 minimal_matops, T2 cpu, T1/T2 vulkan) */
    {
        velri_device_caps caps;
        CHECK_OK(velri_context_device_caps(ctx, mm_dev, &caps), "mm caps");
        CHECK(caps.tier == VELRI_BACKEND_TIER_0 && caps.supported_regions_mask == 0U,
              "minimal_matops reports T0 with 0 regions");

        velri_device_id d = 0U;
        if (velri_context_find_device(ctx, "cpu", 0U, &d) == VELRI_OK) {
            CHECK_OK(velri_context_device_caps(ctx, d, &caps), "cpu caps");
            const uint32_t cpu_req_mask =
                VELRI_REGION_TIER2_MASK | velri_region_bit(VELRI_REGION_MULTI_LINEAR);
            CHECK(caps.tier == VELRI_BACKEND_TIER_2 &&
                      (caps.supported_regions_mask & cpu_req_mask) == cpu_req_mask,
                  "cpu reports T2 with Phase-1 regions + MULTI_LINEAR");
        }
        if (velri_context_find_device(ctx, "vulkan", 0U, &d) == VELRI_OK) {
            CHECK_OK(velri_context_device_caps(ctx, d, &caps), "vk caps");
            CHECK(caps.tier >= VELRI_BACKEND_TIER_1 &&
                      (caps.supported_regions_mask & VELRI_REGION_TIER1_MASK) ==
                          VELRI_REGION_TIER1_MASK,
                  "vulkan reports >= T1");
            if (caps.tier >= VELRI_BACKEND_TIER_2) {
                CHECK((caps.supported_regions_mask & VELRI_REGION_TIER2_MASK) ==
                          VELRI_REGION_TIER2_MASK,
                      "vulkan T2 includes all Phase-1 regions");
            }
        }
    }

    printf("  [PASS] Phase-1 region validators, T0 emitters, and backend tier caps.\n");
}

/* ---- Phase-2 Hierarchical Regions & Region Weight Packing Contract Tests ---- */

typedef struct {
    uint32_t accept_region_mask;
    bool enable_region_pack;
    uint32_t pack_input_filter_mask; /* 0 => pack all weight inputs; non-zero => pack masked bits */
    uint32_t num_region_submits;
    velri_region_kind saw_region_kinds[16];
    uint32_t last_packed_mask;
    bool last_uses_packed;
} p2_mock_ctrl;

static p2_mock_ctrl g_p2_ctrl;

typedef struct {
    velri_backend_device *mm_dev;
} p2_mock_dev;

static velri_status p2_enum(uint32_t *out_count) {
    *out_count = 1U;
    return VELRI_OK;
}
static velri_status p2_open(uint32_t idx, const velri_backend_option *opts, uint32_t num_opts,
                            velri_backend_device **out_dev) {
    if (idx != 0U || !out_dev) return VELRI_ERR_NOT_FOUND;
    p2_mock_dev *d = (p2_mock_dev *)calloc(1U, sizeof(*d));
    if (!d) return VELRI_ERR_NOMEM;
    velri_status st = velri_minimal_matops_backend_vtable()->open_device(0U, opts, num_opts, &d->mm_dev);
    if (st != VELRI_OK) {
        free(d);
        return st;
    }
    *out_dev = (velri_backend_device *)d;
    return VELRI_OK;
}
static velri_status p2_query_caps(const velri_backend_device *dev, velri_device_caps *out_caps) {
    const p2_mock_dev *d = (const p2_mock_dev *)dev;
    velri_status st = velri_minimal_matops_backend_vtable()->query_caps(d->mm_dev, out_caps);
    if (st == VELRI_OK) {
        snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "%s", "p2_region_mock");
        snprintf(out_caps->device_name, sizeof(out_caps->device_name), "%s", "P2 Region Mock");
        out_caps->supported_regions_mask = g_p2_ctrl.accept_region_mask;
    }
    return st;
}
static void p2_close(velri_backend_device *dev) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    if (!d) return;
    velri_minimal_matops_backend_vtable()->close_device(d->mm_dev);
    free(d);
}
static velri_status p2_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                             velri_arena_kind arena, void **out) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    return velri_minimal_matops_backend_vtable()->alloc(d->mm_dev, bytes, align, arena, out);
}
static void p2_free(velri_backend_device *dev, void *h) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    velri_minimal_matops_backend_vtable()->free(d->mm_dev, h);
}
static velri_status p2_to_ram(velri_backend_device *dev, void *dst,
                              const velri_buffer_binding *src, size_t bytes) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    return velri_minimal_matops_backend_vtable()->copy_to_ram(d->mm_dev, dst, src, bytes);
}
static velri_status p2_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                const void *src, size_t bytes) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    return velri_minimal_matops_backend_vtable()->copy_from_ram(d->mm_dev, dst, src, bytes);
}
static velri_status p2_zero(velri_backend_device *dev, void *h, size_t bytes) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    return velri_minimal_matops_backend_vtable()->zero_mem(d->mm_dev, h, bytes);
}
static bool p2_describe_weight_pack(const velri_backend_device *dev, const velri_resolved_op *op,
                                    uint32_t input_idx, velri_weight_packing *out) {
    (void)dev; (void)op; (void)input_idx; (void)out;
    return false;
}
static bool p2_describe_region_weight_pack(const velri_backend_device *dev,
                                           const velri_resolved_region *reg, uint32_t input_idx,
                                           velri_weight_packing *out) {
    (void)dev;
    if (!g_p2_ctrl.enable_region_pack || !reg || !out || reg->kind != VELRI_REGION_MULTI_LINEAR ||
        !velri_region_is_weight_input(reg, input_idx) ||
        velri_linear_classify(&reg->raw.attr.multi_linear.desc) != VELRI_LIN_F32) {
        return false;
    }
    if (g_p2_ctrl.pack_input_filter_mask != 0U &&
        (g_p2_ctrl.pack_input_filter_mask & (1U << input_idx)) == 0U) {
        return false;
    }
    const velri_tensor_view *w = &reg->inputs[input_idx];
    if (w->rank != 2U || w->dtype != VELRI_DTYPE_F32) {
        return false;
    }
    *out = (velri_weight_packing){
        .bytes = w->dims[0] * w->dims[1] * sizeof(float),
        .channels = (uint32_t)w->dims[0],
        .depth = (uint32_t)w->dims[1],
        .stride = (uint32_t)w->strides[0],
    };
    return true;
}
static void p2_pack_weight(const velri_backend_device *dev, const velri_weight_packing *p,
                           const void *src, void *dst) {
    (void)dev;
    /* Transpose W[channels, depth] -> W_T[depth, channels] to prove packed layout is consumed. */
    const float *s = (const float *)src;
    float *d = (float *)dst;
    for (uint32_t c = 0U; c < p->channels; ++c) {
        for (uint32_t k = 0U; k < p->depth; ++k) {
            d[(size_t)k * p->channels + c] = s[(size_t)c * p->stride + k];
        }
    }
}
static velri_status p2_query_op(const velri_backend_device *dev, const velri_resolved_op *op) {
    const p2_mock_dev *d = (const p2_mock_dev *)dev;
    return velri_minimal_matops_backend_vtable()->query_operation(d->mm_dev, op);
}
static velri_status p2_query_region(const velri_backend_device *dev,
                                    const velri_resolved_region *reg) {
    (void)dev;
    velri_status st = velri_region_validate(reg);
    if (st != VELRI_OK) return st;
    return ((g_p2_ctrl.accept_region_mask & velri_region_bit(reg->kind)) != 0U)
               ? VELRI_OK
               : VELRI_ERR_UNSUPPORTED;
}
static velri_status p2_prepare_region(velri_backend_device *dev, const velri_resolved_region *reg,
                                      velri_prepared_op **out_prepared) {
    if (out_prepared) *out_prepared = nullptr;
    return p2_query_region(dev, reg);
}
static void p2_destroy_prepared(velri_backend_device *dev, velri_prepared_op *p) {
    (void)dev; (void)p;
}
static void p2_f32_matmul(const float *x, const float *w, const float *b, float *y,
                          size_t rows, size_t m, size_t k, bool packed_t) {
    for (size_t r = 0U; r < rows; ++r) {
        for (size_t c = 0U; c < m; ++c) {
            double acc = b ? (double)b[c] : 0.0;
            for (size_t j = 0U; j < k; ++j) {
                float wv = packed_t ? w[j * m + c] : w[c * k + j];
                acc += (double)x[r * k + j] * (double)wv;
            }
            y[r * m + c] = (float)acc;
        }
    }
}
static void p2_rope_half_f32(const float *x, float *y, const float *cos_tbl, const float *sin_tbl,
                             size_t rows, size_t n_heads, size_t head_dim, size_t rotary_dim,
                             size_t pos_offset) {
    const size_t half = rotary_dim / 2U;
    for (size_t t = 0U; t < rows; ++t) {
        const float *c = cos_tbl + (pos_offset + t) * half;
        const float *s = sin_tbl + (pos_offset + t) * half;
        for (size_t h = 0U; h < n_heads; ++h) {
            const float *xh = x + (t * n_heads + h) * head_dim;
            float *yh = y + (t * n_heads + h) * head_dim;
            for (size_t i = 0U; i < half; ++i) {
                float a = xh[i];
                float b = xh[i + half];
                yh[i] = a * c[i] - b * s[i];
                yh[i + half] = b * c[i] + a * s[i];
            }
            for (size_t i = rotary_dim; i < head_dim; ++i) {
                yh[i] = xh[i];
            }
        }
    }
}
static velri_status p2_submit(velri_backend_device *dev, const velri_submit_item *item,
                              velri_completion **out_comp) {
    p2_mock_dev *d = (p2_mock_dev *)dev;
    if (out_comp) *out_comp = nullptr;
    if (!item->region) {
        return velri_minimal_matops_backend_vtable()->submit(d->mm_dev, item, out_comp);
    }
    const velri_resolved_region *reg = item->region;
    if (g_p2_ctrl.num_region_submits < 16U) {
        g_p2_ctrl.saw_region_kinds[g_p2_ctrl.num_region_submits] = reg->kind;
    }
    g_p2_ctrl.num_region_submits++;
    g_p2_ctrl.last_packed_mask = item->packed_inputs_mask;
    g_p2_ctrl.last_uses_packed = item->uses_packed_weight;

    if (reg->kind == VELRI_REGION_MULTI_LINEAR) {
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        const size_t rows = reg->inputs[0].dims[0], k = reg->inputs[0].dims[1];
        const uint32_t np = reg->raw.attr.multi_linear.num_projs;
        for (uint32_t p = 0U; p < np; ++p) {
            const uint32_t wi = velri_region_proj_w_idx(p);
            const uint32_t bi = velri_region_proj_b_idx(p);
            const float *w = (const float *)velri_binding_cptr(&item->inputs[wi]);
            const float *b = reg->input_present[bi]
                                 ? (const float *)velri_binding_cptr(&item->inputs[bi])
                                 : nullptr;
            float *y = (float *)velri_binding_ptr(&item->outputs[p]);
            const bool packed_t = (item->packed_inputs_mask & (1U << wi)) != 0U;
            p2_f32_matmul(x, w, b, y, rows, reg->inputs[wi].dims[0], k, packed_t);
        }
        return VELRI_OK;
    }
    if (reg->kind == VELRI_REGION_GATED_ACT) {
        const float *g = (const float *)velri_binding_cptr(&item->inputs[0]);
        const float *u = (const float *)velri_binding_cptr(&item->inputs[1]);
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        const size_t n = reg->inputs[0].dims[0] * reg->inputs[0].dims[1];
        ref_gated_mlp_f32(reg->raw.attr.gated_act.act_kind, n, reg->raw.attr.gated_act.clamp_limit,
                          g, u, y);
        return VELRI_OK;
    }
    if (reg->kind == VELRI_REGION_ROPE_QK) {
        uint32_t rows = 0U, pos = 0U;
        velri_status st = velri_region_active_rows(reg, item->params, &rows);
        if (st != VELRI_OK) return st;
        st = velri_op_resolve_pos_offset(reg->raw.attr.rope_qk.pos_offset, item->params, &pos);
        if (st != VELRI_OK) return st;
        const float *q = (const float *)velri_binding_cptr(&item->inputs[0]);
        const float *k = (const float *)velri_binding_cptr(&item->inputs[1]);
        const float *ct = (const float *)velri_binding_cptr(&item->inputs[2]);
        const float *stbl = (const float *)velri_binding_cptr(&item->inputs[3]);
        float *qo = (float *)velri_binding_ptr(&item->outputs[0]);
        float *ko = (float *)velri_binding_ptr(&item->outputs[1]);
        p2_rope_half_f32(q, qo, ct, stbl, rows, reg->inputs[0].dims[1], reg->inputs[0].dims[2],
                         reg->raw.attr.rope_qk.rotary_dim, pos);
        p2_rope_half_f32(k, ko, ct, stbl, rows, reg->inputs[1].dims[1], reg->inputs[1].dims[2],
                         reg->raw.attr.rope_qk.rotary_dim, pos);
        return VELRI_OK;
    }
    if (reg->kind == VELRI_REGION_QKV_PROJ) {
        uint32_t rows = 0U, pos = 0U;
        velri_status st = velri_region_active_rows(reg, item->params, &rows);
        if (st != VELRI_OK) return st;
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        const size_t k = reg->inputs[0].dims[1];
        for (uint32_t p = 0U; p < 3U; ++p) {
            const uint32_t wi = velri_region_proj_w_idx(p);
            const uint32_t bi = velri_region_proj_b_idx(p);
            const float *w = (const float *)velri_binding_cptr(&item->inputs[wi]);
            const float *b = reg->input_present[bi]
                                 ? (const float *)velri_binding_cptr(&item->inputs[bi])
                                 : nullptr;
            float *y = (float *)velri_binding_ptr(&item->outputs[p]);
            p2_f32_matmul(x, w, b, y, rows, reg->inputs[wi].dims[0], k, false);
        }
        if (reg->raw.attr.qkv_proj.has_rope) {
            st = velri_op_resolve_pos_offset(reg->raw.attr.qkv_proj.pos_offset, item->params, &pos);
            if (st != VELRI_OK) return st;
            const float *ct = (const float *)velri_binding_cptr(&item->inputs[11]);
            const float *stbl = (const float *)velri_binding_cptr(&item->inputs[12]);
            float *qo = (float *)velri_binding_ptr(&item->outputs[0]);
            float *ko = (float *)velri_binding_ptr(&item->outputs[1]);
            p2_rope_half_f32(qo, qo, ct, stbl, rows, reg->raw.attr.qkv_proj.n_heads,
                             reg->raw.attr.qkv_proj.head_dim, reg->raw.attr.qkv_proj.rotary_dim,
                             pos);
            p2_rope_half_f32(ko, ko, ct, stbl, rows, reg->raw.attr.qkv_proj.n_kv_heads,
                             reg->raw.attr.qkv_proj.head_dim, reg->raw.attr.qkv_proj.rotary_dim,
                             pos);
        }
        return VELRI_OK;
    }
    if (reg->kind == VELRI_REGION_GATED_MLP) {
        const float *x = (const float *)velri_binding_cptr(&item->inputs[0]);
        const float *wg = (const float *)velri_binding_cptr(&item->inputs[2]);
        const float *bg = reg->input_present[3] ? (const float *)velri_binding_cptr(&item->inputs[3])
                                                : nullptr;
        const float *wu = (const float *)velri_binding_cptr(&item->inputs[5]);
        const float *bu = reg->input_present[6] ? (const float *)velri_binding_cptr(&item->inputs[6])
                                                : nullptr;
        float *y = (float *)velri_binding_ptr(&item->outputs[0]);
        const size_t rows = reg->inputs[0].dims[0], k = reg->inputs[0].dims[1];
        const size_t ff = reg->inputs[2].dims[0];
        float *tg = (float *)calloc(rows * ff, sizeof(float));
        float *tu = (float *)calloc(rows * ff, sizeof(float));
        CHECK(tg && tu, "p2_mock gated_mlp tmp");
        p2_f32_matmul(x, wg, bg, tg, rows, ff, k, false);
        p2_f32_matmul(x, wu, bu, tu, rows, ff, k, false);
        ref_gated_mlp_f32(reg->raw.attr.gated_mlp.act_kind, rows * ff,
                          reg->raw.attr.gated_mlp.clamp_limit, tg, tu, y);
        free(tg);
        free(tu);
        return VELRI_OK;
    }
    return VELRI_ERR_UNSUPPORTED;
}

static const velri_backend_vtable g_p2_mock_vt = {
    .name = "p2_region_mock",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .enumerate_devices = p2_enum,
    .open_device = p2_open,
    .query_caps = p2_query_caps,
    .close_device = p2_close,
    .alloc = p2_alloc,
    .free = p2_free,
    .copy_to_ram = p2_to_ram,
    .copy_from_ram = p2_from_ram,
    .zero_mem = p2_zero,
    .describe_weight_pack = p2_describe_weight_pack,
    .describe_region_weight_pack = p2_describe_region_weight_pack,
    .pack_weight = p2_pack_weight,
    .query_operation = p2_query_op,
    .query_region = p2_query_region,
    .prepare_region = p2_prepare_region,
    .destroy_prepared_op = p2_destroy_prepared,
    .submit = p2_submit,
};

static void test_p2_hierarchical_regions_and_packing(velri_context *main_ctx,
                                                     velri_device_id cpu_dev, bool has_cpu) {
    const char *none_b[1] = {"__none__"};
    velri_context_config cfg = {.enabled_backends = none_b, .num_enabled_backends = 1U};
    velri_context *p2_ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &p2_ctx), "p2_ctx create");

    /* 1. Reject invalid vtable hook combinations:
     *    - describe_region_weight_pack != nullptr && pack_weight == nullptr
     *    - prepare_region != nullptr && query_region == nullptr (and vice versa). */
    {
        velri_backend_vtable bad_vt = *velri_minimal_matops_backend_vtable();
        bad_vt.name = "bad_region_pack_no_fn";
        bad_vt.describe_region_weight_pack = p2_describe_region_weight_pack;
        bad_vt.pack_weight = nullptr;
        CHECK(velri_context_register_backend(p2_ctx, &bad_vt) == VELRI_ERR_INVALID,
              "describe_region_weight_pack without pack_weight must be rejected");

        bad_vt = *velri_minimal_matops_backend_vtable();
        bad_vt.name = "bad_prepare_region_no_query";
        bad_vt.query_region = nullptr;
        bad_vt.prepare_region = p2_prepare_region;
        bad_vt.destroy_prepared_op = p2_destroy_prepared;
        CHECK(velri_context_register_backend(p2_ctx, &bad_vt) == VELRI_ERR_INVALID,
              "prepare_region without query_region must be rejected");

        bad_vt = *velri_minimal_matops_backend_vtable();
        bad_vt.name = "bad_query_region_no_prepare";
        bad_vt.query_region = p2_query_region;
        bad_vt.prepare_region = nullptr;
        CHECK(velri_context_register_backend(p2_ctx, &bad_vt) == VELRI_ERR_INVALID,
              "query_region without prepare_region must be rejected");
    }

    /* 1b. Negative region validator checks for all 5 Phase-2 region kinds. */
    {
        /* MULTI_LINEAR */
        velri_resolved_region r = {0};
        r.kind = VELRI_REGION_MULTI_LINEAR;
        r.num_inputs = 8U;
        r.num_outputs = 2U;
        r.input_present[0] = r.input_present[2] = r.input_present[5] = true;
        r.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 2U, 8U);
        r.inputs[2] = make_test_view_2d(2U, VELRI_DTYPE_F32, 6U, 8U);
        r.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 4U, 8U);
        r.outputs[0] = make_test_view_2d(4U, VELRI_DTYPE_F32, 2U, 6U);
        r.outputs[1] = make_test_view_2d(5U, VELRI_DTYPE_F32, 2U, 4U);
        r.raw.attr.multi_linear = (typeof(r.raw.attr.multi_linear)){
            .desc = velri_desc_f32(), .num_projs = 2U};
        CHECK_OK(velri_region_validate(&r), "valid MULTI_LINEAR");

        velri_resolved_region bad = r;
        bad.raw.attr.multi_linear.num_projs = 1U;
        bad.num_inputs = 5U;
        bad.num_outputs = 1U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "MULTI_LINEAR num_projs=1 rejected");
        bad = r;
        bad.outputs[1] = r.outputs[0];
        bad.inputs[5] = r.inputs[2];
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "MULTI_LINEAR overlapping outputs rejected");
        bad = r;
        bad.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 4U, 6U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "MULTI_LINEAR mismatched K rejected");

        /* ROPE_QK */
        memset(&r, 0, sizeof(r));
        r.kind = VELRI_REGION_ROPE_QK;
        r.num_inputs = 4U;
        r.num_outputs = 2U;
        r.input_present[0] = r.input_present[1] = r.input_present[2] = r.input_present[3] = true;
        r.inputs[0] = make_test_view_3d(1U, VELRI_DTYPE_F32, 2U, 4U, 8U);
        r.inputs[1] = make_test_view_3d(2U, VELRI_DTYPE_F32, 2U, 2U, 8U);
        r.inputs[2] = make_test_view_2d(3U, VELRI_DTYPE_F32, 8U, 4U);
        r.inputs[3] = make_test_view_2d(4U, VELRI_DTYPE_F32, 8U, 4U);
        r.outputs[0] = r.inputs[0];
        r.outputs[1] = r.inputs[1];
        r.raw.attr.rope_qk = (typeof(r.raw.attr.rope_qk)){
            .rotary_dim = 8U, .pos_offset = 0U, .mode = VELRI_ROPE_HALF};
        CHECK_OK(velri_region_validate(&r), "valid ROPE_QK");

        bad = r;
        bad.raw.attr.rope_qk.rotary_dim = 7U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ROPE_QK odd rotary_dim rejected");
        bad = r;
        bad.raw.attr.rope_qk.rotary_dim = 10U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ROPE_QK rotary_dim > head_dim rejected");
        bad = r;
        bad.inputs[1] = make_test_view_3d(2U, VELRI_DTYPE_F32, 2U, 2U, 6U);
        bad.outputs[1] = bad.inputs[1];
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "ROPE_QK Q/K head_dim mismatch rejected");

        /* QKV_PROJ */
        memset(&r, 0, sizeof(r));
        r.kind = VELRI_REGION_QKV_PROJ;
        r.num_inputs = 13U;
        r.num_outputs = 3U;
        r.input_present[0] = r.input_present[2] = r.input_present[5] = r.input_present[8] = true;
        r.input_present[11] = r.input_present[12] = true;
        r.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 2U, 16U);
        r.inputs[2] = make_test_view_2d(2U, VELRI_DTYPE_F32, 32U, 16U);
        r.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 16U, 16U);
        r.inputs[8] = make_test_view_2d(4U, VELRI_DTYPE_F32, 16U, 16U);
        r.inputs[11] = make_test_view_2d(5U, VELRI_DTYPE_F32, 8U, 4U);
        r.inputs[12] = make_test_view_2d(6U, VELRI_DTYPE_F32, 8U, 4U);
        r.outputs[0] = make_test_view_2d(7U, VELRI_DTYPE_F32, 2U, 32U);
        r.outputs[1] = make_test_view_2d(8U, VELRI_DTYPE_F32, 2U, 16U);
        r.outputs[2] = make_test_view_2d(9U, VELRI_DTYPE_F32, 2U, 16U);
        r.raw.attr.qkv_proj = (typeof(r.raw.attr.qkv_proj)){
            .desc = velri_desc_f32(), .n_heads = 4U, .n_kv_heads = 2U, .head_dim = 8U,
            .rotary_dim = 8U, .pos_offset = 0U, .rope_mode = VELRI_ROPE_HALF, .has_rope = true};
        CHECK_OK(velri_region_validate(&r), "valid QKV_PROJ");

        bad = r;
        bad.inputs[2] = make_test_view_2d(2U, VELRI_DTYPE_F32, 24U, 16U);
        bad.outputs[0] = make_test_view_2d(7U, VELRI_DTYPE_F32, 2U, 24U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "QKV_PROJ q_dim mismatch rejected");
        bad = r;
        bad.raw.attr.qkv_proj.n_heads = 5U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "QKV_PROJ non-divisible GQA head count rejected");
        bad = r;
        bad.input_present[11] = false;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "QKV_PROJ missing cos_tbl with has_rope rejected");

        /* GATED_MLP */
        memset(&r, 0, sizeof(r));
        r.kind = VELRI_REGION_GATED_MLP;
        r.num_inputs = 8U;
        r.num_outputs = 1U;
        r.input_present[0] = r.input_present[2] = r.input_present[5] = true;
        r.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 2U, 8U);
        r.inputs[2] = make_test_view_2d(2U, VELRI_DTYPE_F32, 6U, 8U);
        r.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 6U, 8U);
        r.outputs[0] = make_test_view_2d(4U, VELRI_DTYPE_F32, 2U, 6U);
        r.raw.attr.gated_mlp = (typeof(r.raw.attr.gated_mlp)){
            .desc = velri_desc_f32(), .act_kind = VELRI_ACT_SILU};
        CHECK_OK(velri_region_validate(&r), "valid GATED_MLP");

        bad = r;
        bad.outputs[0].strides[0] = 8U; /* strided non-contiguous output */
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_MLP strided non-contiguous output rejected");
        bad = r;
        bad.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 8U, 8U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_MLP gate/up width mismatch rejected");
        bad = r;
        bad.raw.attr.gated_mlp.clamp_limit = -0.5f;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "GATED_MLP negative clamp_limit rejected");

        /* LINEAR_RESIDUAL */
        memset(&r, 0, sizeof(r));
        r.kind = VELRI_REGION_LINEAR_RESIDUAL;
        r.num_inputs = 6U;
        r.num_outputs = 1U;
        r.input_present[0] = r.input_present[1] = r.input_present[5] = true;
        r.inputs[0] = make_test_view_2d(1U, VELRI_DTYPE_F32, 2U, 8U);
        r.inputs[1] = make_test_view_2d(2U, VELRI_DTYPE_F32, 4U, 8U);
        r.inputs[5] = make_test_view_2d(3U, VELRI_DTYPE_F32, 2U, 4U);
        r.outputs[0] = r.inputs[5];
        r.raw.attr.linear_residual.desc = velri_desc_f32();
        CHECK_OK(velri_region_validate(&r), "valid LINEAR_RESIDUAL");

        bad = r;
        bad.inputs[5].strides[0] = 6U; /* strided non-contiguous residual */
        bad.outputs[0].strides[0] = 6U;
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "LINEAR_RESIDUAL strided non-contiguous residual rejected");
        bad = r;
        bad.outputs[0] = make_test_view_2d(4U, VELRI_DTYPE_F32, 2U, 4U);
        CHECK(velri_region_validate(&bad) == VELRI_ERR_INVALID,
              "LINEAR_RESIDUAL out-of-place output rejected");
    }

    memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
    CHECK_OK(velri_context_register_backend(p2_ctx, &g_p2_mock_vt), "reg p2_region_mock");
    velri_device_id p2_dev = 0U;
    CHECK_OK(velri_context_find_device(p2_ctx, "p2_region_mock", 0U, &p2_dev), "find p2_mock");

    /* 2. Graph strict nesting validation: reject identical-span and partial-overlap regions. */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "p2 nest g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, 8U, p2_dev);
        velri_storage_id sw0 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 4U * 8U, p2_dev);
        velri_storage_id sw1 = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 4U * 8U, p2_dev);
        velri_storage_id sy0 = add_f32_storage(g, VELRI_STORAGE_SCRATCH, 4U, p2_dev);
        velri_storage_id sy1 = add_f32_storage(g, VELRI_STORAGE_SCRATCH, 4U, p2_dev);
        velri_storage_id so = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 4U, p2_dev);
        velri_view_id vx = add_2d_view(g, sx, 1U, 8U);
        velri_view_id vw0 = add_2d_view(g, sw0, 4U, 8U);
        velri_view_id vw1 = add_2d_view(g, sw1, 4U, 8U);
        velri_view_id vy0 = add_2d_view(g, sy0, 1U, 4U);
        velri_view_id vy1 = add_2d_view(g, sy1, 1U, 4U);
        velri_view_id vo = add_2d_view(g, so, 1U, 4U);

        velri_op_desc o0 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vw0}, .outputs = {vy0},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o1 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vw1}, .outputs = {vy1},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o2 = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {vy0}, .outputs = {vy0},
                            .attr.activation = {.kind = VELRI_ACT_SILU}};
        velri_op_desc o3 = {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vy0, vy1}, .outputs = {vo}};
        velri_node_id n0 = 0U, n1 = 0U, n2 = 0U, n3 = 0U;
        CHECK_OK(velri_graph_add_op(g, &o0, p2_dev, &n0), "nest n0");
        CHECK_OK(velri_graph_add_op(g, &o1, p2_dev, &n1), "nest n1");
        CHECK_OK(velri_graph_add_op(g, &o2, p2_dev, &n2), "nest n2");
        CHECK_OK(velri_graph_add_op(g, &o3, p2_dev, &n3), "nest n3");

        velri_graph_region r_ml = {
            .kind = VELRI_REGION_MULTI_LINEAR, .first_node = n0, .last_node = n1,
            .num_inputs = 8U, .num_outputs = 2U,
            .inputs = {vx, VELRI_INVALID_ID, vw0, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vw1, VELRI_INVALID_ID, VELRI_INVALID_ID},
            .outputs = {vy0, vy1},
            .attr.multi_linear = {.desc = velri_desc_f32(), .num_projs = 2U},
        };
        CHECK_OK(velri_graph_add_region(g, &r_ml), "add inner MULTI_LINEAR [0..1]");
        CHECK(velri_graph_add_region(g, &r_ml) == VELRI_ERR_INVALID,
              "identical-span region [0..1] must be rejected");

        velri_graph_region r_partial = r_ml;
        r_partial.first_node = n1;
        r_partial.last_node = n2;
        CHECK(velri_graph_add_region(g, &r_partial) == VELRI_ERR_INVALID,
              "partially overlapping region [1..2] must be rejected");

        velri_graph_region r_ga = {
            .kind = VELRI_REGION_GATED_ACT, .first_node = n2, .last_node = n3,
            .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vy0, vy1}, .outputs = {vo},
            .attr.gated_act = {.act_kind = VELRI_ACT_SILU},
        };
        CHECK_OK(velri_graph_add_region(g, &r_ga), "add disjoint inner GATED_ACT [2..3]");

        velri_graph_region r_outer = {
            .kind = VELRI_REGION_GATED_MLP, .first_node = n0, .last_node = n3,
            .num_inputs = 8U, .num_outputs = 1U,
            .inputs = {vx, VELRI_INVALID_ID, vw0, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vw1, VELRI_INVALID_ID, VELRI_INVALID_ID},
            .outputs = {vo},
            .attr.gated_mlp = {.desc = velri_desc_f32(), .act_kind = VELRI_ACT_SILU},
        };
        CHECK_OK(velri_graph_add_region(g, &r_outer), "add strictly enclosing outer [0..3]");
        CHECK(velri_graph_region_count(g) == 3U, "3 nested regions stored in preorder");
        velri_graph_destroy(g);
    }

    /* 3. Hierarchical lowering: outer collapse -> inner descent -> T0 pure-MatOps parity. */
    {
        const size_t T = 2U, K = 8U, FF = 12U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "p2 hier g");
        velri_builder *b = nullptr;
        CHECK_OK(velri_b_create(g, p2_dev, p2_dev, &b), "p2 hier b");
        const size_t dx[2] = {T, K}, dw[2] = {FF, K}, dy[2] = {T, FF};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor wg = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor wu = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dw);
        const velri_linear_proj_arg gp = {.w = wg, .bias_or_none = VELRI_TENSOR_NONE,
                                          .w_scale_or_none = VELRI_TENSOR_NONE};
        const velri_linear_proj_arg up = {.w = wu, .bias_or_none = VELRI_TENSOR_NONE,
                                          .w_scale_or_none = VELRI_TENSOR_NONE};
        const velri_gated_mlp_params mp = {.act_kind = VELRI_ACT_SILU, .clamp_limit = 0.0f,
                                           .quantize_out = false};
        velri_tensor yt = velri_region_gated_mlp(b, x, VELRI_TENSOR_NONE, &gp, &up, &mp,
                                                 nullptr, nullptr);
        velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, dy);
        velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {yt.view_id}, .outputs = {out.view_id},
                            .attr.axpby = {.alpha = 1.0f, .beta = 0.0f}};
        CHECK_OK(velri_graph_add_op(g, &cp, p2_dev, nullptr), "hier cp");
        CHECK_OK(velri_b_status(b), "hier b status");
        CHECK(velri_graph_region_count(g) == 3U, "gated_mlp emits outer + 2 inner regions");
        velri_b_destroy(b);

        float hx[2 * 8], hwg[12 * 8], hwu[12 * 8];
        uint64_t rng = 0x51A2B3C4D5E6ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, T * K, &rng, 1.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hwg, FF * K, &rng, 0.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hwu, FF * K, &rng, 0.5f);

        const uint32_t masks[3] = {
            velri_region_bit(VELRI_REGION_GATED_MLP) | velri_region_bit(VELRI_REGION_MULTI_LINEAR) |
                velri_region_bit(VELRI_REGION_GATED_ACT),
            velri_region_bit(VELRI_REGION_MULTI_LINEAR) | velri_region_bit(VELRI_REGION_GATED_ACT),
            0U,
        };
        const uint32_t exp_reg_steps[3] = {1U, 2U, 0U};
        float outs[3][2 * 12];
        size_t scratch_unpacked[3] = {0U, 0U, 0U};

        for (int m = 0; m < 3; ++m) {
            memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
            g_p2_ctrl.accept_region_mask = masks[m];

            velri_plan *dry_plan = nullptr, *plan = nullptr;
            CHECK_OK(velri_plan_prepare_ex(p2_ctx, g, nullptr, VELRI_PLAN_DRY_RUN, &dry_plan),
                     "hier dry");
            CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &plan), "hier real");
            CHECK(velri_plan_region_step_count(dry_plan) == exp_reg_steps[m],
                  "hier dry-run region step count matches");
            CHECK(velri_plan_region_step_count(plan) == exp_reg_steps[m],
                  "hier real region step count matches");
            velri_memory_report rep;
            CHECK_OK(velri_plan_memory_report(plan, &rep), "hier mem report");
            scratch_unpacked[m] = rep.devices[p2_dev].scratch_unpacked_bytes;
            velri_plan_destroy(dry_plan);

            CHECK_OK(velri_plan_bind_weight_host(plan, wg.storage_id, hwg, sizeof(hwg)), "bind wg");
            CHECK_OK(velri_plan_bind_weight_host(plan, wu.storage_id, hwu, sizeof(hwu)), "bind wu");
            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "hier slot");
            memset(outs[m], 0, sizeof(outs[m]));
            CHECK_OK(velri_slot_bind_host(slot, x.storage_id, hx, sizeof(hx)), "bind x");
            CHECK_OK(velri_slot_bind_host(slot, out.storage_id, outs[m], sizeof(outs[m])), "bind o");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "hier run");

            CHECK(g_p2_ctrl.num_region_submits == exp_reg_steps[m],
                  "actual submitted region count matches lowering");
            if (m == 0) {
                CHECK(g_p2_ctrl.saw_region_kinds[0] == VELRI_REGION_GATED_MLP,
                      "outer GATED_MLP collapsed to 1 step");
            } else if (m == 1) {
                CHECK(g_p2_ctrl.saw_region_kinds[0] == VELRI_REGION_MULTI_LINEAR &&
                          g_p2_ctrl.saw_region_kinds[1] == VELRI_REGION_GATED_ACT,
                      "declining outer descended to inner MULTI_LINEAR + GATED_ACT");
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
        }
        CHECK(scratch_unpacked[0] + T * FF * sizeof(float) <= scratch_unpacked[2],
              "outer GATED_MLP collapse eliminates internal up scratch");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, outs[0], outs[2], T, FF, FF) < 1e-5,
              "outer GATED_MLP matches T0 pure MatOps");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, outs[1], outs[2], T, FF, FF) < 1e-5,
              "inner MULTI_LINEAR+GATED_ACT descent matches T0 pure MatOps");
        velri_graph_destroy(g);
    }

    /* 3b. Collapsed region undeclared-scratch leak rejection. */
    {
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "p2 leak g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, 8U, p2_dev);
        velri_storage_id swg = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 4U * 8U, p2_dev);
        velri_storage_id swu = add_f32_storage(g, VELRI_STORAGE_WEIGHT, 4U * 8U, p2_dev);
        velri_storage_id sg = add_f32_storage(g, VELRI_STORAGE_SCRATCH, 4U, p2_dev);
        velri_storage_id su = add_f32_storage(g, VELRI_STORAGE_SCRATCH, 4U, p2_dev);
        velri_storage_id so = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 4U, p2_dev);
        velri_storage_id sleak = add_f32_storage(g, VELRI_STORAGE_OUTPUT, 4U, p2_dev);
        velri_view_id vx = add_2d_view(g, sx, 1U, 8U);
        velri_view_id vwg = add_2d_view(g, swg, 4U, 8U);
        velri_view_id vwu = add_2d_view(g, swu, 4U, 8U);
        velri_view_id vg = add_2d_view(g, sg, 1U, 4U);
        velri_view_id vu = add_2d_view(g, su, 1U, 4U);
        velri_view_id vo = add_2d_view(g, so, 1U, 4U);
        velri_view_id vleak = add_2d_view(g, sleak, 1U, 4U);

        velri_op_desc o0 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwg}, .outputs = {vg},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o1 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwu}, .outputs = {vu},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o2 = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {vg}, .outputs = {vg},
                            .attr.activation = {.kind = VELRI_ACT_SILU}};
        velri_op_desc o3 = {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vg, vu}, .outputs = {vo}};
        /* External node illegally reading undeclared internal SCRATCH `su` of collapsed region. */
        velri_op_desc o4 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {vu}, .outputs = {vleak}, .attr.axpby = {.alpha = 1.0f}};
        velri_node_id n0 = 0U, n3 = 0U;
        CHECK_OK(velri_graph_add_op(g, &o0, p2_dev, &n0), "leak n0");
        CHECK_OK(velri_graph_add_op(g, &o1, p2_dev, nullptr), "leak n1");
        CHECK_OK(velri_graph_add_op(g, &o2, p2_dev, nullptr), "leak n2");
        CHECK_OK(velri_graph_add_op(g, &o3, p2_dev, &n3), "leak n3");
        CHECK_OK(velri_graph_add_op(g, &o4, p2_dev, nullptr), "leak n4");

        velri_graph_region r_gm = {
            .kind = VELRI_REGION_GATED_MLP, .first_node = n0, .last_node = n3,
            .num_inputs = 8U, .num_outputs = 1U,
            .inputs = {vx, VELRI_INVALID_ID, vwg, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vwu, VELRI_INVALID_ID, VELRI_INVALID_ID},
            .outputs = {vo},
            .attr.gated_mlp = {.desc = velri_desc_f32(), .act_kind = VELRI_ACT_SILU},
        };
        CHECK_OK(velri_graph_add_region(g, &r_gm), "leak add GATED_MLP");

        memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
        g_p2_ctrl.accept_region_mask = velri_region_bit(VELRI_REGION_GATED_MLP);
        velri_plan *bad_plan = nullptr;
        CHECK(velri_plan_prepare(p2_ctx, g, nullptr, &bad_plan) == VELRI_ERR_INVALID && !bad_plan,
              "collapsed region undeclared-scratch leak must be rejected");
        CHECK(velri_plan_prepare_ex(p2_ctx, g, nullptr, VELRI_PLAN_DRY_RUN, &bad_plan) ==
                      VELRI_ERR_INVALID &&
                  !bad_plan,
              "collapsed region undeclared-scratch leak rejected in DRY_RUN");

        /* Without collapse, internal node n1 survives and writes `su`, so prepare succeeds. */
        g_p2_ctrl.accept_region_mask = 0U;
        velri_plan *ok_plan = nullptr;
        CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &ok_plan),
                 "uncollapsed graph reading su prepares cleanly");
        velri_plan_destroy(ok_plan);
        velri_graph_destroy(g);
    }

    /* 3c. Partial-subrange inner child fallback: outer [0..4] declines, inner [2..3] accepts,
     *     nodes 0, 1, 4 remain individual MatOps. */
    {
        const size_t T = 2U, K = 8U, NH = 2U, NKVH = 1U, HD = 4U, MAX_POS = 8U;
        const size_t QD = NH * HD, KVD = NKVH * HD;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "p2 partial g");
        velri_storage_id sx = add_f32_storage(g, VELRI_STORAGE_INPUT, T * K, p2_dev);
        velri_storage_id swq = add_f32_storage(g, VELRI_STORAGE_WEIGHT, QD * K, p2_dev);
        velri_storage_id swk = add_f32_storage(g, VELRI_STORAGE_WEIGHT, KVD * K, p2_dev);
        velri_storage_id swv = add_f32_storage(g, VELRI_STORAGE_WEIGHT, KVD * K, p2_dev);
        velri_storage_id scos = add_f32_storage(g, VELRI_STORAGE_WEIGHT, MAX_POS * (HD / 2U), p2_dev);
        velri_storage_id ssin = add_f32_storage(g, VELRI_STORAGE_WEIGHT, MAX_POS * (HD / 2U), p2_dev);
        velri_storage_id soq = add_f32_storage(g, VELRI_STORAGE_OUTPUT, T * QD, p2_dev);
        velri_storage_id sok = add_f32_storage(g, VELRI_STORAGE_OUTPUT, T * KVD, p2_dev);
        velri_storage_id sov = add_f32_storage(g, VELRI_STORAGE_OUTPUT, T * KVD, p2_dev);

        velri_view_id vx = add_2d_view(g, sx, T, K);
        velri_view_id vwq = add_2d_view(g, swq, QD, K);
        velri_view_id vwk = add_2d_view(g, swk, KVD, K);
        velri_view_id vwv = add_2d_view(g, swv, KVD, K);
        velri_view_id vcos = add_2d_view(g, scos, MAX_POS, HD / 2U);
        velri_view_id vsin = add_2d_view(g, ssin, MAX_POS, HD / 2U);
        velri_view_id voq2 = add_2d_view(g, soq, T, QD);
        velri_view_id vok2 = add_2d_view(g, sok, T, KVD);
        velri_view_id vov2 = add_2d_view(g, sov, T, KVD);
        velri_tensor_view tv_q3 = make_test_view_3d(soq, VELRI_DTYPE_F32, T, NH, HD);
        velri_tensor_view tv_k3 = make_test_view_3d(sok, VELRI_DTYPE_F32, T, NKVH, HD);
        velri_view_id voq3 = 0U, vok3 = 0U;
        CHECK_OK(velri_graph_add_view(g, &tv_q3, &voq3), "partial voq3");
        CHECK_OK(velri_graph_add_view(g, &tv_k3, &vok3), "partial vok3");

        velri_op_desc o0 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwq}, .outputs = {voq2},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o1 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwk}, .outputs = {vok2},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc o2 = {.kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
                            .inputs = {voq3, vcos, vsin}, .outputs = {voq3},
                            .attr.rope = {.rotary_dim = HD, .pos_offset = 1U,
                                          .mode = VELRI_ROPE_HALF}};
        velri_op_desc o3 = {.kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
                            .inputs = {vok3, vcos, vsin}, .outputs = {vok3},
                            .attr.rope = {.rotary_dim = HD, .pos_offset = 1U,
                                          .mode = VELRI_ROPE_HALF}};
        velri_op_desc o4 = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwv}, .outputs = {vov2},
                            .attr.linear.desc = velri_desc_f32()};
        velri_node_id n0 = 0U, n2 = 0U, n3 = 0U, n4 = 0U;
        CHECK_OK(velri_graph_add_op(g, &o0, p2_dev, &n0), "partial n0");
        CHECK_OK(velri_graph_add_op(g, &o1, p2_dev, nullptr), "partial n1");
        CHECK_OK(velri_graph_add_op(g, &o2, p2_dev, &n2), "partial n2");
        CHECK_OK(velri_graph_add_op(g, &o3, p2_dev, &n3), "partial n3");
        CHECK_OK(velri_graph_add_op(g, &o4, p2_dev, &n4), "partial n4");

        velri_graph_region r_inner = {
            .kind = VELRI_REGION_ROPE_QK, .first_node = n2, .last_node = n3,
            .num_inputs = 4U, .num_outputs = 2U,
            .inputs = {voq3, vok3, vcos, vsin}, .outputs = {voq3, vok3},
            .attr.rope_qk = {.rotary_dim = HD, .pos_offset = 1U, .mode = VELRI_ROPE_HALF},
        };
        velri_graph_region r_outer = {
            .kind = VELRI_REGION_QKV_PROJ, .first_node = n0, .last_node = n4,
            .num_inputs = 13U, .num_outputs = 3U,
            .inputs = {vx, VELRI_INVALID_ID, vwq, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vwk, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vwv, VELRI_INVALID_ID, VELRI_INVALID_ID, vcos, vsin},
            .outputs = {voq2, vok2, vov2},
            .attr.qkv_proj = {.desc = velri_desc_f32(), .n_heads = (uint32_t)NH,
                              .n_kv_heads = (uint32_t)NKVH, .head_dim = (uint32_t)HD,
                              .rotary_dim = HD, .pos_offset = 1U, .rope_mode = VELRI_ROPE_HALF,
                              .has_rope = true},
        };
        CHECK_OK(velri_graph_add_region(g, &r_inner), "partial add inner [2..3]");
        CHECK_OK(velri_graph_add_region(g, &r_outer), "partial add outer [0..4]");

        float hx[2 * 8], hwq[8 * 8], hwk[4 * 8], hwv[4 * 8], hcos[8 * 2], hsin[8 * 2];
        uint64_t rng = 0x776655443322ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, T * K, &rng, 1.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hwq, QD * K, &rng, 0.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hwk, KVD * K, &rng, 0.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hwv, KVD * K, &rng, 0.5f);
        for (size_t pos = 0U; pos < MAX_POS; ++pos) {
            for (size_t d = 0U; d < HD / 2U; ++d) {
                double ang = (double)pos * (0.25 * (double)(d + 1U));
                hcos[pos * (HD / 2U) + d] = (float)cos(ang);
                hsin[pos * (HD / 2U) + d] = (float)sin(ang);
            }
        }

        float q_got[2][2 * 8], k_got[2][2 * 4], v_got[2][2 * 4];
        const uint32_t pmasks[2] = {velri_region_bit(VELRI_REGION_ROPE_QK), 0U};
        for (int pass = 0; pass < 2; ++pass) {
            memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
            g_p2_ctrl.accept_region_mask = pmasks[pass];
            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &plan), "partial prep");
            if (pass == 0) {
                CHECK(velri_plan_region_step_count(plan) == 1U,
                      "partial fallback collapses only inner ROPE_QK [2..3]");
                CHECK(velri_plan_launch_step_count(plan) == 4U,
                      "partial fallback keeps nodes 0, 1, 4 as MatOps + 1 inner region = 4 steps");
            } else {
                CHECK(velri_plan_region_step_count(plan) == 0U &&
                          velri_plan_launch_step_count(plan) == 5U,
                      "partial T0 baseline runs all 5 MatOps");
            }
            CHECK_OK(velri_plan_bind_weight_host(plan, swq, hwq, sizeof(hwq)), "p wq");
            CHECK_OK(velri_plan_bind_weight_host(plan, swk, hwk, sizeof(hwk)), "p wk");
            CHECK_OK(velri_plan_bind_weight_host(plan, swv, hwv, sizeof(hwv)), "p wv");
            CHECK_OK(velri_plan_bind_weight_host(plan, scos, hcos, sizeof(hcos)), "p cos");
            CHECK_OK(velri_plan_bind_weight_host(plan, ssin, hsin, sizeof(hsin)), "p sin");
            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "partial slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, sizeof(hx)), "p x");
            CHECK_OK(velri_slot_bind_host(slot, soq, q_got[pass], sizeof(q_got[pass])), "p oq");
            CHECK_OK(velri_slot_bind_host(slot, sok, k_got[pass], sizeof(k_got[pass])), "p ok");
            CHECK_OK(velri_slot_bind_host(slot, sov, v_got[pass], sizeof(v_got[pass])), "p ov");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "partial run");
            if (pass == 0) {
                CHECK(g_p2_ctrl.num_region_submits == 1U &&
                          g_p2_ctrl.saw_region_kinds[0] == VELRI_REGION_ROPE_QK,
                      "partial fallback submitted only inner ROPE_QK region");
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
        }
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, q_got[0], q_got[1], T, QD, QD) < 1e-5,
              "partial fallback Q exact");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, k_got[0], k_got[1], T, KVD, KVD) < 1e-5,
              "partial fallback K exact");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, v_got[0], v_got[1], T, KVD, KVD) < 1e-5,
              "partial fallback V exact");
        velri_graph_destroy(g);
    }

    /* 4. Region weight packing (`describe_region_weight_pack` + `packed_inputs_mask`). */
    {
        const size_t T = 2U, K = 8U, M0 = 6U, M1 = 10U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "p2 pack g");
        velri_builder *b = nullptr;
        CHECK_OK(velri_b_create(g, p2_dev, p2_dev, &b), "p2 pack b");
        const size_t dx[2] = {T, K}, dw0[2] = {M0, K}, dw1[2] = {M1, K};
        const size_t dy0[2] = {T, M0}, dy1[2] = {T, M1};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor w0 = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw0);
        velri_tensor w1 = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dw1);
        const velri_linear_proj_arg projs[2] = {
            {.w = w0, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
            {.w = w1, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
        };
        velri_tensor ys[2];
        CHECK(velri_region_multi_linear(b, x, VELRI_TENSOR_NONE, projs, 2U, ys), "emit ml pack");
        velri_tensor o0 = velri_b_output(b, VELRI_DTYPE_F32, 2U, dy0);
        velri_tensor o1 = velri_b_output(b, VELRI_DTYPE_F32, 2U, dy1);
        velri_op_desc cp0 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                             .inputs = {ys[0].view_id}, .outputs = {o0.view_id},
                             .attr.axpby = {.alpha = 1.0f}};
        velri_op_desc cp1 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                             .inputs = {ys[1].view_id}, .outputs = {o1.view_id},
                             .attr.axpby = {.alpha = 1.0f}};
        CHECK_OK(velri_graph_add_op(g, &cp0, p2_dev, nullptr), "ml cp0");
        CHECK_OK(velri_graph_add_op(g, &cp1, p2_dev, nullptr), "ml cp1");
        CHECK_OK(velri_b_status(b), "ml b status");
        velri_b_destroy(b);

        float hx[2 * 8], hw0[6 * 8], hw1[10 * 8];
        float y0_pack[2 * 6] = {0}, y1_pack[2 * 10] = {0};
        float y0_ref[2 * 6] = {0}, y1_ref[2 * 10] = {0};
        uint64_t rng = 0x998877665544ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, T * K, &rng, 1.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hw0, M0 * K, &rng, 0.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hw1, M1 * K, &rng, 0.5f);

        memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
        g_p2_ctrl.accept_region_mask = velri_region_bit(VELRI_REGION_MULTI_LINEAR);
        g_p2_ctrl.enable_region_pack = true;
        velri_plan *plan_p = nullptr;
        CHECK_OK(velri_plan_prepare_ex(p2_ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan_p),
                 "prep packed ml");
        CHECK(velri_plan_region_step_count(plan_p) == 1U, "packed ml collapsed");
        CHECK(velri_plan_weight_is_packed(plan_p, w0.storage_id) &&
                  velri_plan_weight_is_packed(plan_p, w1.storage_id),
              "both MULTI_LINEAR weights marked packed");
        CHECK_OK(velri_plan_bind_weight_host(plan_p, w0.storage_id, hw0, sizeof(hw0)), "bind w0");
        CHECK_OK(velri_plan_bind_weight_host(plan_p, w1.storage_id, hw1, sizeof(hw1)), "bind w1");
        velri_slot *sp = nullptr;
        CHECK_OK(velri_slot_create(plan_p, &sp), "sp");
        CHECK_OK(velri_slot_bind_host(sp, x.storage_id, hx, sizeof(hx)), "sp x");
        CHECK_OK(velri_slot_bind_host(sp, o0.storage_id, y0_pack, sizeof(y0_pack)), "sp o0");
        CHECK_OK(velri_slot_bind_host(sp, o1.storage_id, y1_pack, sizeof(y1_pack)), "sp o1");
        CHECK_OK(velri_slot_run(sp, nullptr, nullptr), "run packed ml");
        const uint32_t exp_mask = (1U << velri_region_proj_w_idx(0U)) |
                                  (1U << velri_region_proj_w_idx(1U));
        CHECK(g_p2_ctrl.last_uses_packed && g_p2_ctrl.last_packed_mask == exp_mask,
              "submit item carries packed_inputs_mask for MULTI_LINEAR weights");
        velri_slot_destroy(sp);
        velri_plan_destroy(plan_p);

        /* Compare against pure MatOps reference */
        memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
        velri_plan *plan_r = nullptr;
        CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &plan_r), "prep ref ml");
        CHECK_OK(velri_plan_bind_weight_host(plan_r, w0.storage_id, hw0, sizeof(hw0)), "ref w0");
        CHECK_OK(velri_plan_bind_weight_host(plan_r, w1.storage_id, hw1, sizeof(hw1)), "ref w1");
        velri_slot *sr = nullptr;
        CHECK_OK(velri_slot_create(plan_r, &sr), "sr");
        CHECK_OK(velri_slot_bind_host(sr, x.storage_id, hx, sizeof(hx)), "sr x");
        CHECK_OK(velri_slot_bind_host(sr, o0.storage_id, y0_ref, sizeof(y0_ref)), "sr o0");
        CHECK_OK(velri_slot_bind_host(sr, o1.storage_id, y1_ref, sizeof(y1_ref)), "sr o1");
        CHECK_OK(velri_slot_run(sr, nullptr, nullptr), "run ref ml");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y0_pack, y0_ref, T, M0, M0) < 1e-5,
              "packed MULTI_LINEAR proj0 exact");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y1_pack, y1_ref, T, M1, M1) < 1e-5,
              "packed MULTI_LINEAR proj1 exact");
        velri_slot_destroy(sr);
        velri_plan_destroy(plan_r);

        /* 4b. Mixed packed + raw weights in MULTI_LINEAR + share_weights_from with
         *     VELRI_PLAN_PACK_WEIGHTS (pack only proj0 w0, leave proj1 w1 raw). */
        {
            const size_t T_peer = 1U;
            velri_graph *g_peer = nullptr;
            CHECK_OK(velri_graph_create(&g_peer), "p2 mix peer g");
            velri_builder *bp = nullptr;
            CHECK_OK(velri_b_create(g_peer, p2_dev, p2_dev, &bp), "p2 mix peer b");
            const size_t dxp[2] = {T_peer, K}, dy0p[2] = {T_peer, M0}, dy1p[2] = {T_peer, M1};
            velri_tensor xp = velri_b_input(bp, VELRI_DTYPE_F32, 2U, dxp);
            velri_tensor w0p = velri_b_weight(bp, 1U, VELRI_DTYPE_F32, 2U, dw0);
            velri_tensor w1p = velri_b_weight(bp, 2U, VELRI_DTYPE_F32, 2U, dw1);
            const velri_linear_proj_arg pp[2] = {
                {.w = w0p, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
                {.w = w1p, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
            };
            velri_tensor ysp[2];
            CHECK(velri_region_multi_linear(bp, xp, VELRI_TENSOR_NONE, pp, 2U, ysp), "peer ml");
            velri_tensor o0p = velri_b_output(bp, VELRI_DTYPE_F32, 2U, dy0p);
            velri_tensor o1p = velri_b_output(bp, VELRI_DTYPE_F32, 2U, dy1p);
            velri_op_desc cp0p = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {ysp[0].view_id}, .outputs = {o0p.view_id},
                                  .attr.axpby = {.alpha = 1.0f}};
            velri_op_desc cp1p = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {ysp[1].view_id}, .outputs = {o1p.view_id},
                                  .attr.axpby = {.alpha = 1.0f}};
            CHECK_OK(velri_graph_add_op(g_peer, &cp0p, p2_dev, nullptr), "peer cp0");
            CHECK_OK(velri_graph_add_op(g_peer, &cp1p, p2_dev, nullptr), "peer cp1");
            CHECK_OK(velri_b_status(bp), "peer b status");
            velri_b_destroy(bp);

            const uint32_t only_w0_mask = (1U << velri_region_proj_w_idx(0U));
            memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
            g_p2_ctrl.accept_region_mask = velri_region_bit(VELRI_REGION_MULTI_LINEAR);
            g_p2_ctrl.enable_region_pack = true;
            g_p2_ctrl.pack_input_filter_mask = only_w0_mask;

            velri_plan *plan_owner = nullptr, *plan_peer = nullptr;
            CHECK_OK(velri_plan_prepare_ex(p2_ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan_owner),
                     "prep mixed owner");
            CHECK(velri_plan_weight_is_packed(plan_owner, w0.storage_id) &&
                      !velri_plan_weight_is_packed(plan_owner, w1.storage_id),
                  "owner MULTI_LINEAR packs w0 and keeps w1 raw");

            velri_plan_options share_opts = {.share_weights_from = plan_owner};
            CHECK_OK(velri_plan_prepare_ex(p2_ctx, g_peer, &share_opts, VELRI_PLAN_PACK_WEIGHTS,
                                           &plan_peer),
                     "prep mixed shared peer");
            CHECK(velri_plan_weight_is_packed(plan_peer, w0p.storage_id) &&
                      !velri_plan_weight_is_packed(plan_peer, w1p.storage_id),
                  "shared peer inherits mixed packed w0 + raw w1");

            CHECK_OK(velri_plan_bind_weight_host(plan_owner, w0.storage_id, hw0, sizeof(hw0)),
                     "mix bind w0");
            CHECK_OK(velri_plan_bind_weight_host(plan_owner, w1.storage_id, hw1, sizeof(hw1)),
                     "mix bind w1");

            float y0_mix[2 * 6] = {0}, y1_mix[2 * 10] = {0};
            velri_slot *so = nullptr;
            CHECK_OK(velri_slot_create(plan_owner, &so), "mix so");
            CHECK_OK(velri_slot_bind_host(so, x.storage_id, hx, sizeof(hx)), "mix so x");
            CHECK_OK(velri_slot_bind_host(so, o0.storage_id, y0_mix, sizeof(y0_mix)), "mix so o0");
            CHECK_OK(velri_slot_bind_host(so, o1.storage_id, y1_mix, sizeof(y1_mix)), "mix so o1");
            CHECK_OK(velri_slot_run(so, nullptr, nullptr), "mix run owner");
            CHECK(g_p2_ctrl.last_uses_packed && g_p2_ctrl.last_packed_mask == only_w0_mask,
                  "owner submit carries mixed packed_inputs_mask (w0 only)");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y0_mix, y0_ref, T, M0, M0) < 1e-5 &&
                      velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y1_mix, y1_ref, T, M1, M1) < 1e-5,
                  "owner mixed packed+raw MULTI_LINEAR exact");

            float y0_peer[1 * 6] = {0}, y1_peer[1 * 10] = {0};
            velri_slot *speer = nullptr;
            CHECK_OK(velri_slot_create(plan_peer, &speer), "mix speer");
            CHECK_OK(velri_slot_bind_host(speer, xp.storage_id, hx, T_peer * K * sizeof(float)),
                     "mix peer x");
            CHECK_OK(velri_slot_bind_host(speer, o0p.storage_id, y0_peer, sizeof(y0_peer)),
                     "mix peer o0");
            CHECK_OK(velri_slot_bind_host(speer, o1p.storage_id, y1_peer, sizeof(y1_peer)),
                     "mix peer o1");
            g_p2_ctrl.last_packed_mask = 0U;
            g_p2_ctrl.last_uses_packed = false;
            CHECK_OK(velri_slot_run(speer, nullptr, nullptr), "mix run peer");
            CHECK(g_p2_ctrl.last_uses_packed && g_p2_ctrl.last_packed_mask == only_w0_mask,
                  "shared peer submit carries mixed packed_inputs_mask (w0 only)");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y0_peer, y0_ref, T_peer, M0, M0) <
                          1e-5 &&
                      velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y1_peer, y1_ref, T_peer, M1, M1) <
                          1e-5,
                  "shared peer mixed packed+raw MULTI_LINEAR exact");

            velri_slot_destroy(speer);
            velri_slot_destroy(so);
            velri_plan_destroy(plan_peer);
            velri_plan_destroy(plan_owner);
            velri_graph_destroy(g_peer);
        }
        velri_graph_destroy(g);
    }

    /* 5. Real CPU backend W8A8 MULTI_LINEAR region weight packing (when CPU is built). */
    if (has_cpu) {
        const size_t T = 1U, K = 64U, M = 64U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "cpu ml pack g");
        velri_builder *b = nullptr;
        CHECK_OK(velri_b_create(g, cpu_dev, cpu_dev, &b), "cpu ml pack b");
        const size_t dx[2] = {T, K}, dxs[1] = {T}, dw[2] = {M, K}, dws[1] = {M}, dy[2] = {T, M};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_I8, 2U, dx);
        velri_tensor xs = velri_b_input(b, VELRI_DTYPE_F32, 1U, dxs);
        velri_tensor w0 = velri_b_weight(b, 1U, VELRI_DTYPE_I8, 2U, dw);
        velri_tensor ws0 = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, dws);
        velri_tensor w1 = velri_b_weight(b, 3U, VELRI_DTYPE_I8, 2U, dw);
        velri_tensor ws1 = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 1U, dws);
        const velri_linear_proj_arg projs[2] = {
            {.w = w0, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = ws0},
            {.w = w1, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = ws1},
        };
        velri_tensor ys[2];
        CHECK(velri_region_multi_linear(b, x, xs, projs, 2U, ys), "cpu emit w8a8 ml");
        velri_tensor o0 = velri_b_output(b, VELRI_DTYPE_F32, 2U, dy);
        velri_tensor o1 = velri_b_output(b, VELRI_DTYPE_F32, 2U, dy);
        velri_op_desc cp0 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                             .inputs = {ys[0].view_id}, .outputs = {o0.view_id},
                             .attr.axpby = {.alpha = 1.0f}};
        velri_op_desc cp1 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                             .inputs = {ys[1].view_id}, .outputs = {o1.view_id},
                             .attr.axpby = {.alpha = 1.0f}};
        CHECK_OK(velri_graph_add_op(g, &cp0, cpu_dev, nullptr), "cpu ml cp0");
        CHECK_OK(velri_graph_add_op(g, &cp1, cpu_dev, nullptr), "cpu ml cp1");
        CHECK_OK(velri_b_status(b), "cpu ml b status");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare_ex(main_ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan),
                 "cpu prep packed w8a8 ml");
        CHECK(velri_plan_region_step_count(plan) == 1U, "cpu W8A8 MULTI_LINEAR collapses");
        CHECK(velri_plan_weight_is_packed(plan, w0.storage_id) &&
                  velri_plan_weight_is_packed(plan, w1.storage_id),
              "cpu W8A8 MULTI_LINEAR weights packed via describe_region_weight_pack");

        int8_t hx[64], hw0[64 * 64], hw1[64 * 64];
        float hxs = 0.02f, hws0[64], hws1[64], ho0[64] = {0}, ho1[64] = {0};
        uint64_t rng = 0x13572468ULL;
        for (size_t i = 0U; i < K; ++i) hx[i] = (int8_t)((int)(rng = rng * 6364136223846793005ULL + 1ULL, (rng >> 33) % 127U) - 63);
        for (size_t i = 0U; i < M * K; ++i) {
            hw0[i] = (int8_t)((int)((rng = rng * 6364136223846793005ULL + 1ULL, rng >> 33) % 127U) - 63);
            hw1[i] = (int8_t)((int)((rng = rng * 6364136223846793005ULL + 1ULL, rng >> 33) % 127U) - 63);
        }
        for (size_t i = 0U; i < M; ++i) { hws0[i] = 0.01f * (float)(1U + (i % 7U)); hws1[i] = 0.01f * (float)(1U + (i % 5U)); }

        CHECK_OK(velri_plan_bind_weight_host(plan, w0.storage_id, hw0, sizeof(hw0)), "cpu bind w0");
        CHECK_OK(velri_plan_bind_weight_host(plan, ws0.storage_id, hws0, sizeof(hws0)), "cpu bind ws0");
        CHECK_OK(velri_plan_bind_weight_host(plan, w1.storage_id, hw1, sizeof(hw1)), "cpu bind w1");
        CHECK_OK(velri_plan_bind_weight_host(plan, ws1.storage_id, hws1, sizeof(hws1)), "cpu bind ws1");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "cpu ml slot");
        CHECK_OK(velri_slot_bind_host(slot, x.storage_id, hx, sizeof(hx)), "cpu bx");
        CHECK_OK(velri_slot_bind_host(slot, xs.storage_id, &hxs, sizeof(hxs)), "cpu bxs");
        CHECK_OK(velri_slot_bind_host(slot, o0.storage_id, ho0, sizeof(ho0)), "cpu bo0");
        CHECK_OK(velri_slot_bind_host(slot, o1.storage_id, ho1, sizeof(ho1)), "cpu bo1");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "cpu run packed w8a8 ml");
        for (size_t c = 0U; c < M; ++c) {
            int32_t d0 = 0, d1 = 0;
            for (size_t j = 0U; j < K; ++j) {
                d0 += (int32_t)hx[j] * (int32_t)hw0[c * K + j];
                d1 += (int32_t)hx[j] * (int32_t)hw1[c * K + j];
            }
            float r0 = (float)d0 * hxs * hws0[c];
            float r1 = (float)d1 * hxs * hws1[c];
            CHECK(fabsf(ho0[c] - r0) < 1e-4f && fabsf(ho1[c] - r1) < 1e-4f,
                  "cpu packed W8A8 MULTI_LINEAR exact");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* 6. Runtime pos_offset_override out-of-bounds rejection via dyn_bounds.pos_tbl
     *    for collapsed ROPE_QK and QKV_PROJ regions (caught before backend submit). */
    {
        const size_t T = 2U, NH = 2U, NKVH = 1U, HD = 4U, K = 8U, MAX_POS = 8U;
        const size_t QD = NH * HD, KVD = NKVH * HD;
        float hcos[8 * 2] = {0}, hsin[8 * 2] = {0};
        for (size_t i = 0U; i < MAX_POS * (HD / 2U); ++i) {
            hcos[i] = 1.0f;
            hsin[i] = 0.0f;
        }

        /* 6a. Collapsed ROPE_QK */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "oob rqk g");
            velri_builder *b = nullptr;
            CHECK_OK(velri_b_create(g, p2_dev, p2_dev, &b), "oob rqk b");
            const size_t dq[3] = {T, NH, HD}, dk[3] = {T, NKVH, HD}, dt[2] = {MAX_POS, HD / 2U};
            velri_tensor q = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 3U, dq, 0U);
            velri_tensor k = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 3U, dk, 0U);
            q.is_seq_dynamic = k.is_seq_dynamic = true;
            velri_tensor ct = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 2U, dt);
            velri_tensor st = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 2U, dt);
            velri_rope_qk_params rp = {
                .rotary_dim = HD, .pos_offset = 0U, .mode = VELRI_ROPE_HALF, .inplace = true};
            velri_tensor qo = VELRI_TENSOR_NONE, ko = VELRI_TENSOR_NONE;
            CHECK(velri_region_rope_qk(b, q, k, ct, st, &rp, &qo, &ko), "oob emit rqk");
            CHECK_OK(velri_b_status(b), "oob rqk b status");
            velri_b_destroy(b);

            memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
            g_p2_ctrl.accept_region_mask = velri_region_bit(VELRI_REGION_ROPE_QK);
            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &plan), "oob rqk prep");
            CHECK(velri_plan_region_step_count(plan) == 1U, "oob rqk collapsed");
            CHECK_OK(velri_plan_bind_weight_host(plan, ct.storage_id, hcos, sizeof(hcos)), "rqk c");
            CHECK_OK(velri_plan_bind_weight_host(plan, st.storage_id, hsin, sizeof(hsin)), "rqk s");
            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "oob rqk slot");
            float hq[2 * 2 * 4] = {0}, hk[2 * 1 * 4] = {0};
            CHECK_OK(velri_slot_bind_host(slot, q.storage_id, hq, sizeof(hq)), "rqk q");
            CHECK_OK(velri_slot_bind_host(slot, k.storage_id, hk, sizeof(hk)), "rqk k");

            velri_step_params sp_ok = {
                .has_pos_offset = true, .pos_offset_override = 6U,
                .has_seq_len = true, .seq_len_override = 2U};
            CHECK_OK(velri_slot_run(slot, &sp_ok, nullptr), "rqk pos=6,seq=2 in bounds");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "rqk in-bounds submitted");

            velri_step_params sp_oob1 = {
                .has_pos_offset = true, .pos_offset_override = 7U,
                .has_seq_len = true, .seq_len_override = 2U};
            CHECK(velri_slot_run(slot, &sp_oob1, nullptr) == VELRI_ERR_INVALID,
                  "collapsed ROPE_QK pos=7,seq=2 > max_pos=8 rejected");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "OOB ROPE_QK rejected before submit");

            velri_step_params sp_oob2 = {
                .has_pos_offset = true, .pos_offset_override = 8U,
                .has_seq_len = true, .seq_len_override = 1U};
            CHECK(velri_slot_run(slot, &sp_oob2, nullptr) == VELRI_ERR_INVALID,
                  "collapsed ROPE_QK pos=8,seq=1 > max_pos=8 rejected");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "OOB ROPE_QK pos=8 rejected before submit");

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        /* 6b. Collapsed QKV_PROJ */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "oob qkv g");
            velri_builder *b = nullptr;
            CHECK_OK(velri_b_create(g, p2_dev, p2_dev, &b), "oob qkv b");
            const size_t dx[2] = {T, K}, dwq[2] = {QD, K}, dwkv[2] = {KVD, K};
            const size_t dt[2] = {MAX_POS, HD / 2U};
            velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            x.is_seq_dynamic = true;
            velri_linear_proj_arg projs[3] = {
                {.w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dwq),
                 .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
                {.w = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dwkv),
                 .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
                {.w = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 2U, dwkv),
                 .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE},
            };
            velri_tensor ct = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 2U, dt);
            velri_tensor st = velri_b_weight(b, 5U, VELRI_DTYPE_F32, 2U, dt);
            velri_qkv_proj_params qp = {
                .n_heads = (uint32_t)NH, .n_kv_heads = (uint32_t)NKVH, .head_dim = (uint32_t)HD,
                .has_rope = true, .rotary_dim = HD, .pos_offset = 0U,
                .rope_mode = VELRI_ROPE_HALF};
            velri_tensor q = VELRI_TENSOR_NONE, k = VELRI_TENSOR_NONE, v = VELRI_TENSOR_NONE;
            CHECK(velri_region_qkv_proj(b, x, VELRI_TENSOR_NONE, projs, ct, st, &qp, &q, &k, &v),
                  "oob emit qkv");
            const size_t doq[2] = {T, QD};
            velri_tensor oq = velri_b_output(b, VELRI_DTYPE_F32, 2U, doq);
            velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                .inputs = {q.view_id}, .outputs = {oq.view_id},
                                .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
            CHECK_OK(velri_graph_add_op(g, &cp, p2_dev, nullptr), "oob qkv cp");
            CHECK_OK(velri_b_status(b), "oob qkv b status");
            velri_b_destroy(b);

            memset(&g_p2_ctrl, 0, sizeof(g_p2_ctrl));
            g_p2_ctrl.accept_region_mask = velri_region_bit(VELRI_REGION_QKV_PROJ);
            velri_plan *plan = nullptr;
            CHECK_OK(velri_plan_prepare(p2_ctx, g, nullptr, &plan), "oob qkv prep");
            CHECK(velri_plan_region_step_count(plan) == 1U, "oob qkv collapsed");
            float hwq[8 * 8] = {0}, hwk[4 * 8] = {0}, hwv[4 * 8] = {0};
            CHECK_OK(velri_plan_bind_weight_host(plan, projs[0].w.storage_id, hwq, sizeof(hwq)),
                     "qkv wq");
            CHECK_OK(velri_plan_bind_weight_host(plan, projs[1].w.storage_id, hwk, sizeof(hwk)),
                     "qkv wk");
            CHECK_OK(velri_plan_bind_weight_host(plan, projs[2].w.storage_id, hwv, sizeof(hwv)),
                     "qkv wv");
            CHECK_OK(velri_plan_bind_weight_host(plan, ct.storage_id, hcos, sizeof(hcos)), "qkv c");
            CHECK_OK(velri_plan_bind_weight_host(plan, st.storage_id, hsin, sizeof(hsin)), "qkv s");
            velri_slot *slot = nullptr;
            CHECK_OK(velri_slot_create(plan, &slot), "oob qkv slot");
            float hx[2 * 8] = {0}, hoq[2 * 8] = {0};
            CHECK_OK(velri_slot_bind_host(slot, x.storage_id, hx, sizeof(hx)), "qkv x");
            CHECK_OK(velri_slot_bind_host(slot, oq.storage_id, hoq, sizeof(hoq)), "qkv oq");

            velri_step_params sp_ok = {
                .has_pos_offset = true, .pos_offset_override = 6U,
                .has_seq_len = true, .seq_len_override = 2U};
            CHECK_OK(velri_slot_run(slot, &sp_ok, nullptr), "qkv pos=6,seq=2 in bounds");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "qkv in-bounds submitted");

            velri_step_params sp_oob1 = {
                .has_pos_offset = true, .pos_offset_override = 7U,
                .has_seq_len = true, .seq_len_override = 2U};
            CHECK(velri_slot_run(slot, &sp_oob1, nullptr) == VELRI_ERR_INVALID,
                  "collapsed QKV_PROJ pos=7,seq=2 > max_pos=8 rejected");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "OOB QKV_PROJ rejected before submit");

            velri_step_params sp_oob2 = {
                .has_pos_offset = true, .pos_offset_override = 8U,
                .has_seq_len = true, .seq_len_override = 1U};
            CHECK(velri_slot_run(slot, &sp_oob2, nullptr) == VELRI_ERR_INVALID,
                  "collapsed QKV_PROJ pos=8,seq=1 > max_pos=8 rejected");
            CHECK(g_p2_ctrl.num_region_submits == 1U, "OOB QKV_PROJ pos=8 rejected before submit");

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
    }

    velri_context_destroy(p2_ctx);
    printf("  [PASS] Phase-2 hierarchical region nesting, lowering descent, and region weight packing.\n");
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
    test_p1_region_validators_and_emitters(ctx);
    test_p2_hierarchical_regions_and_packing(ctx, cpu_dev, has_cpu);
    test_core_audit_regressions();
    test_wave3_core_and_slabs();
    test_wave4_slice_transfers();
    if (has_vk) {
        test_wave4_vulkan_uva_and_transfers(ctx, vk_dev, has_cpu, cpu_dev);
    }
    test_wave5_pool_and_cpu(ctx, cpu_dev, has_cpu);
    if (has_vk) {
        test_wave6_vulkan_scaleout(ctx, vk_dev, has_cpu, cpu_dev);
    }

    velri_context_destroy(ctx);
    printf("=== All Core Contract Tests PASSED ===\n");
    return 0;
}
