#include "attention_splitkv_cases.h"
#include "reference.h"
#include "guard_buffer.h"
#include "test_graph_helpers.h"
#include "velri_lib/velri_lib.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Unified Kernel Correctness Suite.
 *
 * Verifies ALL 12 operations and supported dtypes (including FP64 linear), aligned and odd
 * shapes, non-16B-aligned subviews, Split-K & CoopMat tiles, and numeric edge cases
 * (-inf softmax rows, -inf/-1e38 SiLU/GeLU, subnormal-adjacent quantize_row) through the
 * public Graph -> Plan -> Slot API across every available CPU ISA variant and Vulkan GPU.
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

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1U, sz ? sz : 1U);
    CHECK(p != nullptr, "calloc");
    return p;
}

static velri_storage_id add_store(velri_graph *g, velri_storage_kind kind, velri_dtype dt,
                                  size_t elems, velri_device_id dev) {
    velri_storage_desc d = {
        .kind = kind,
        .dtype = dt,
        .byte_size = elems * velri_dtype_bytes(dt),
        .align = 64U,
        .device_id = dev,
    };
    velri_storage_id id = 0U;
    CHECK_OK(velri_graph_add_storage(g, &d, &id), "add_storage");
    return id;
}

static velri_view_id add_view_1d(velri_graph *g, velri_storage_id sid, velri_dtype dt, size_t n,
                                 size_t byte_off) {
    velri_tensor_view v;
    size_t dims[1] = {n};
    CHECK_OK(velri_tensor_view_contiguous(sid, dt, 1U, dims, byte_off, &v), "view1d");
    velri_view_id id = 0U;
    CHECK_OK(velri_graph_add_view(g, &v, &id), "add_view1d");
    return id;
}

static velri_view_id add_view_2d_strided(velri_graph *g, velri_storage_id sid, velri_dtype dt,
                                         size_t rows, size_t cols, size_t stride) {
    velri_tensor_view v = {
        .storage_id = sid,
        .dtype = dt,
        .rank = 2U,
        .dims = {rows, cols},
        .strides = {stride, 1U},
        .byte_offset = 0U,
    };
    velri_view_id id = 0U;
    CHECK_OK(velri_graph_add_view(g, &v, &id), "add_view2d");
    return id;
}

static velri_view_id add_view_3d_strided(velri_graph *g, velri_storage_id sid, velri_dtype dt,
                                         size_t d0, size_t d1, size_t d2, size_t s0, size_t s1) {
    velri_tensor_view v = {
        .storage_id = sid,
        .dtype = dt,
        .rank = 3U,
        .dims = {d0, d1, d2},
        .strides = {s0, s1, 1U},
        .byte_offset = 0U,
    };
    velri_view_id id = 0U;
    CHECK_OK(velri_graph_add_view(g, &v, &id), "add_view3d");
    return id;
}

typedef enum {
    LINEAR_RANDOM,
    LINEAR_F16_MATMUL,
    LINEAR_DYNAMIC_W8A8,
    LINEAR_W8A8_EXTREMES,
    LINEAR_PACKED_W8A8_EXTREMES,
} linear_fixture;

/* Keep the other rows and columns random. The first two dot products have opposite signs
 * and both cross the signed 32-bit boundary at K >= 132105. */
static void prepare_w8a8_extremes(size_t rows, size_t m, size_t k, int8_t *x, size_t xs,
                                  int8_t *w, size_t ws, float *x_scale, float *w_scale,
                                  float *bias, float *expected, float *out, size_t ys) {
    memset(x, INT8_MIN, k);
    memset(w, INT8_MIN, k);
    memset(w + ws, INT8_MAX, k);
    for (size_t c = 0U; c < m; ++c) {
        w_scale[c] = 1.0f / (float)(1U << (c % 4U));
        if (bias) bias[c] = (float)((int)c - 3) * 0.25f;
    }
    for (size_t r = 0U; r < rows; ++r) {
        x_scale[r] = 1.0f / (float)(1U << (r % 3U));
        for (size_t c = 0U; c < m; ++c) {
            int64_t dot = 0;
            for (size_t i = 0U; i < k; ++i)
                dot += (int)x[r * xs + i] * (int)w[c * ws + i];
            const uint32_t low = (uint32_t)dot;
            const int64_t wrapped = (low <= INT32_MAX) ? (int64_t)low
                                                       : (int64_t)low - (INT64_C(1) << 32);
            expected[r * ys + c] = (float)wrapped * (x_scale[r] * w_scale[c]) +
                                   (bias ? bias[c] : 0.0f);
            out[r * ys + c] = NAN;
        }
        for (size_t c = m; c < ys; ++c)
            out[r * ys + c] = expected[r * ys + c] = 1234.5f;
    }
}

static void verify_linear_one(velri_context *ctx, velri_device_id dev, const char *dev_tag,
                              const char *label, velri_linear_desc desc, size_t rows, size_t m,
                              size_t k, size_t x_pad, size_t w_pad, size_t y_pad, bool with_bias,
                              double tol, linear_fixture fixture) {
    const bool allow_f16_matmul = fixture == LINEAR_F16_MATMUL;
    velri_context *f16_ctx = nullptr;
    if (allow_f16_matmul && strncmp(dev_tag, "vulkan:", 7U) == 0) {
        const char *vk_only[1] = {"vulkan"};
        velri_backend_option opts[1] = {
            {.backend_name = "vulkan", .key = "prefill-matmul-bits", .value = "16"},
        };
        velri_context_config vcfg = {
            .enabled_backends = vk_only, .num_enabled_backends = 1U,
            .options = opts, .num_options = 1U,
        };
        CHECK_OK(velri_context_create(&vcfg, &f16_ctx), "f16 matmul vk ctx");
        CHECK_OK(velri_context_find_device(f16_ctx, "vulkan", 0U, &dev), "find f16 vk dev");
        ctx = f16_ctx;
    }
    const bool dynamic = fixture == LINEAR_DYNAMIC_W8A8;
    const bool pack = fixture == LINEAR_PACKED_W8A8_EXTREMES;
    const bool w8a8_extremes = pack || fixture == LINEAR_W8A8_EXTREMES;
    size_t xs = k + x_pad, ws = k + w_pad, ys = m + y_pad;
    size_t xb = velri_dtype_bytes(desc.x_dtype);
    size_t wb = velri_dtype_bytes(desc.w_dtype);
    size_t yb = velri_dtype_bytes(desc.y_dtype);

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph");
    velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, desc.x_dtype, rows * xs, dev);
    velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, desc.w_dtype, m * ws, dev);
    velri_storage_id sy = add_store(g, dynamic ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT,
                                    desc.y_dtype, rows * ys, dev);
    velri_storage_id sb = with_bias ? add_store(g, VELRI_STORAGE_WEIGHT, desc.y_dtype, m, dev) : 0U;
    velri_storage_id sxs = desc.has_x_scale ? add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, dev) : 0U;
    velri_storage_id sws = desc.has_w_scale ? add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev) : 0U;

    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR,
        .num_inputs = 5U,
        .num_outputs = 1U,
        .inputs = {
            add_view_2d_strided(g, sx, desc.x_dtype, rows, k, xs),
            add_view_2d_strided(g, sw, desc.w_dtype, m, k, ws),
            with_bias ? add_view_1d(g, sb, desc.y_dtype, m, 0U) : VELRI_INVALID_ID,
            desc.has_x_scale ? add_view_1d(g, sxs, VELRI_DTYPE_F32, rows, 0U) : VELRI_INVALID_ID,
            desc.has_w_scale ? add_view_1d(g, sws, VELRI_DTYPE_F32, m, 0U) : VELRI_INVALID_ID,
        },
        .outputs = {add_view_2d_strided(g, sy, desc.y_dtype, rows, m, ys)},
        .dynamic_seq = dynamic,
        .attr.linear = {.desc = desc},
    };
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add linear");

    velri_plan *plan = nullptr;
    velri_status pst = pack ? velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan)
                            : velri_plan_prepare(ctx, g, nullptr, &plan);
    if (pst == VELRI_ERR_UNSUPPORTED && !w8a8_extremes) {
        velri_graph_destroy(g);
        velri_context_destroy(f16_ctx);
        return; /* Dtype combo intentionally unsupported on this device (e.g. FP64 on Vulkan) */
    }
    CHECK_OK(pst, label);

    guard_buffer x_buffer = guard_buffer_alloc(rows * xs * xb, pack && !x_pad ? GUARD_AFTER : GUARD_NONE);
    void *hx = x_buffer.data;
    void *hw = xcalloc(m * ws, wb);
    void *hy_ref = xcalloc(rows * ys, yb);
    void *hy = xcalloc(rows * ys, yb);
    void *hbias = with_bias ? xcalloc(m, yb) : nullptr;
    float *hxs = desc.has_x_scale ? (float *)xcalloc(rows, sizeof(float)) : nullptr;
    float *hws = desc.has_w_scale ? (float *)xcalloc(m, sizeof(float)) : nullptr;

    uint64_t rng = 0x55AA0001ULL ^ ((uint64_t)rows << 16) ^ ((uint64_t)m << 4) ^ (uint64_t)with_bias;
    velri_test_fill_dtype(desc.x_dtype, hx, rows * xs, &rng, 0.5f);
    velri_test_fill_dtype(desc.w_dtype, hw, m * ws, &rng, 0.5f);
    if (hbias) velri_test_fill_dtype(desc.y_dtype, hbias, m, &rng, 0.5f);
    if (hxs) velri_test_fill_dtype(VELRI_DTYPE_F32, hxs, rows, &rng, 0.05f);
    if (hws) velri_test_fill_dtype(VELRI_DTYPE_F32, hws, m, &rng, 0.05f);

    if (w8a8_extremes)
        prepare_w8a8_extremes(rows, m, k, hx, xs, hw, ws, hxs, hws, hbias, hy_ref, hy, ys);
    else
        ref_linear_run(&desc, rows, m, k, hx, xs, hxs, hw, ws, hws, hbias, hy_ref, ys);

    CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, m * ws * wb), "bind w");
    if (w8a8_extremes)
        CHECK(velri_plan_weight_is_packed(plan, sw) == pack, "W8A8 plan weight layout");
    if (with_bias) CHECK_OK(velri_plan_bind_weight_host(plan, sb, hbias, m * yb), "bind bias");
    if (desc.has_w_scale) {
        CHECK_OK(velri_plan_bind_weight_host(plan, sws, hws, m * sizeof(float)), "bind ws");
    }

    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "slot");
    CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * xs * xb), "bind x");
    CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * ys * yb), "bind y");
    if (desc.has_x_scale) {
        CHECK_OK(velri_slot_bind_host(slot, sxs, hxs, rows * sizeof(float)), "bind xs");
    }
    if (dynamic) {
        const uint32_t lengths[] = {1U, 63U, 64U, 65U};
        for (size_t i = 0U; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
            const float guard = 1234.5f;
            const velri_step_params step = {.has_seq_len = true, .seq_len_override = lengths[i]};
            float *out = hy;
            for (size_t j = 0U; j < rows * ys; ++j) out[j] = guard;
            CHECK_OK(velri_slot_sync_state_from_host(slot, sy), "initialize dynamic output guards");
            CHECK_OK(velri_slot_run(slot, &step, nullptr), "dynamic W8A8 projection");
            CHECK_OK(velri_slot_sync_state_to_host(slot, sy), "read guarded dynamic projection");
            CHECK(velri_test_max_abs_diff_2d(desc.y_dtype, hy_ref, hy, lengths[i], m, ys) <= tol,
                  "active W8A8 rows match the reference");
            for (size_t r = 0U; r < rows; ++r) {
                for (size_t c = r < lengths[i] ? m : 0U; c < ys; ++c) {
                    CHECK(out[r * ys + c] == guard, "inactive W8A8 rows and padding retain guards");
                }
            }
        }
    } else {
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), label);
    }
    CHECK(velri_slot_last_run_allocs(slot) == 0U, "0 hot-path allocs on linear");

    size_t checked_cols = w8a8_extremes ? ys : m;
    double err = velri_test_max_abs_diff_2d(desc.y_dtype, hy_ref, hy, rows, checked_cols, ys);
    if (allow_f16_matmul) {
        if (desc.w_dtype == VELRI_DTYPE_BF16) {
            velri_bf16 *x16 = xcalloc(rows * xs, sizeof(*x16));
            for (size_t i = 0U; i < rows * xs; ++i) x16[i] = velri_f32_to_bf16_scalar(((float *)hx)[i]);
            float *mixed_ref = xcalloc(rows * ys, sizeof(*mixed_ref));
            velri_linear_desc bf = velri_desc_bf16(VELRI_DTYPE_F32);
            ref_linear_run(&bf, rows, m, k, x16, xs, nullptr, hw, ws, nullptr, hbias, mixed_ref, ys);
            double mixed_err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mixed_ref, hy, rows, m, ys);
            if (mixed_err <= tol) {
                printf("  [PASS] %s %s: BF16 CoopMat operands, F32 accumulation (max abs %.3g)\n",
                       dev_tag, label, mixed_err);
                err = mixed_err;
            } else if (err <= tol) {
                printf("  [SKIP] %s %s: optional BF16 CoopMat unavailable; F32xBF16W fallback verified\n",
                       dev_tag, label);
            }
            free(mixed_ref);
            free(x16);
        } else {
            velri_fp16 *x16 = xcalloc(rows * xs, sizeof(*x16));
            velri_fp16 *w16 = (desc.w_dtype == VELRI_DTYPE_F32) ? xcalloc(m * ws, sizeof(*w16)) : nullptr;
            for (size_t i = 0U; i < rows * xs; ++i) x16[i] = velri_f32_to_f16_scalar(((float *)hx)[i]);
            if (w16) {
                for (size_t i = 0U; i < m * ws; ++i) w16[i] = velri_f32_to_f16_scalar(((float *)hw)[i]);
            }
            float *mixed_ref = xcalloc(rows * ys, sizeof(*mixed_ref));
            velri_linear_desc half = velri_desc_f16(VELRI_DTYPE_F32);
            ref_linear_run(&half, rows, m, k, x16, xs, nullptr, w16 ? (const void *)w16 : hw, ws,
                           nullptr, hbias, mixed_ref, ys);
            if (w16) {
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mixed_ref, hy_ref, rows, m, ys) > 2.0 * tol,
                      "mixed GEMM fixture must distinguish full and half operands");
            }
            double mixed_err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, mixed_ref, hy, rows, m, ys);
            if (mixed_err <= tol) {
                printf("  [PASS] %s %s: F16 operands, F32 accumulation (max abs %.3g)\n",
                       dev_tag, label, mixed_err);
                err = mixed_err;
            } else if (err <= tol) {
                printf("  [SKIP] %s %s: optional F16 GEMM unavailable; F32 fallback verified\n",
                       dev_tag, label);
            }
            free(mixed_ref);
            free(w16);
            free(x16);
        }
    }
    if (!(err <= tol)) {
        fprintf(stderr, "FAIL [%s] %s (rows=%zu m=%zu k=%zu bias=%d): err=%.3e > %.3e\n",
                dev_tag, label, rows, m, k, (int)with_bias, err, tol);
        exit(1);
    }

    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    velri_context_destroy(f16_ctx);
    guard_buffer_free(x_buffer); free(hw); free(hy_ref); free(hy); free(hbias); free(hxs); free(hws);
}

static void verify_scalar_w8a8_scale_binding(velri_context *ctx, velri_device_id dev) {
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "scalar W8A8 graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I8, 1, dev);
    velri_storage_id w = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I8, 1, dev);
    velri_storage_id xs = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1, dev);
    velri_storage_id ws = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 1, dev);
    velri_storage_id y = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 1, dev);
    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5, .num_outputs = 1,
        .inputs = {add_view_2d_strided(g, x, VELRI_DTYPE_I8, 1, 1, 1),
                   add_view_2d_strided(g, w, VELRI_DTYPE_I8, 1, 1, 1), VELRI_INVALID_ID,
                   add_view_1d(g, xs, VELRI_DTYPE_F32, 1, 0),
                   add_view_1d(g, ws, VELRI_DTYPE_F32, 1, 0)},
        .outputs = {add_view_2d_strided(g, y, VELRI_DTYPE_F32, 1, 1, 1)},
        .attr.linear.desc = velri_desc_w8a8_f32(),
    };
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "scalar W8A8 op");
    int8_t input = 2, weight = 3;
    for (unsigned packed = 0; packed < 2; ++packed) {
        velri_plan *plan = nullptr;
        uint32_t flags = packed ? VELRI_PLAN_PACK_WEIGHTS : 0;
        CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, flags, &plan), "scalar W8A8 plan");
        CHECK_OK(velri_plan_bind_weight_host(plan, w, &weight, sizeof(weight)), "scalar weight");
        CHECK(velri_plan_weight_is_packed(plan, w) == (packed != 0), "scalar weight layout");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "scalar W8A8 slot");
        CHECK_OK(velri_slot_bind_host(slot, x, &input, sizeof(input)), "scalar input");
        /* Both scales are ordinary slot inputs. Each is read once when producing one output. */
        float row_scale, col_scale, output;
        float *destinations[] = {&output, &row_scale, &col_scale};
        CHECK_OK(velri_slot_bind_host(slot, xs, &row_scale, sizeof(row_scale)), "scalar row scale");
        CHECK_OK(velri_slot_bind_host(slot, ws, &col_scale, sizeof(col_scale)), "scalar column scale");
        for (size_t i = 0; i < sizeof(destinations) / sizeof(*destinations); ++i) {
            row_scale = 4.0f;
            col_scale = 5.0f;
            output = -1.0f;
            CHECK_OK(velri_slot_bind_host(slot, y, destinations[i], sizeof(output)), "scalar output");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "scalar W8A8 run");
            CHECK(*destinations[i] == 120.0f, "single W8A8 output must use both input scales");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
    }
    velri_graph_destroy(g);
}

/* Shift output one row ahead of input in a single host buffer (`y[r]` aliases `x[r-1]`).
 * Row-by-row direct traversal consumes `x[r-1]` before writing `y[r]`, whereas column-blocked
 * or panel GEMM corrupts `x[0..rows-2]` during the first column block. */
static void verify_w8a8_overlap_direct_order(const char *variant_name) {
    const char *backends[1] = {"cpu"};
    const char *thread_counts[2] = {"1", "4"};
    const struct {
        size_t rows, m, k, ys;
    } cases[] = {
        {3U, 64U, 256U, 64U},
        {5U, 64U, 256U, 64U},
        {3U, 192U, 1024U, 256U},
        {5U, 192U, 1024U, 256U},
        {48U, 64U, 256U, 64U}, /* Triggers row-split across threads if parallelized */
    };
    for (size_t ti = 0U; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
        velri_backend_option opts[2] = {
            {.backend_name = "cpu", .key = "threads", .value = thread_counts[ti]},
            {.backend_name = "cpu", .key = "variant", .value = variant_name},
        };
        velri_context_config cfg = {
            .enabled_backends = backends,
            .num_enabled_backends = 1U,
            .options = opts,
            .num_options = 2U,
        };
        velri_context *ctx = nullptr;
        CHECK_OK(velri_context_create(&cfg, &ctx), "overlap ctx");
        velri_device_id dev = 0U;
        CHECK_OK(velri_context_find_device(ctx, "cpu", 0U, &dev), "overlap cpu");

        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t rows = cases[ci].rows;
            const size_t m = cases[ci].m;
            const size_t k = cases[ci].k;
            const size_t ys = cases[ci].ys;
            const size_t row_bytes = ys * sizeof(float);
            CHECK(row_bytes == k, "overlap fixture requires y row stride == x row bytes");

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "overlap g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I8, rows * k, dev);
            velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I8, m * k, dev);
            velri_storage_id sb = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);
            velri_storage_id sxs = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, dev);
            velri_storage_id sws = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * ys, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_I8, rows, k, k),
                           add_view_2d_strided(g, sw, VELRI_DTYPE_I8, m, k, k),
                           add_view_1d(g, sb, VELRI_DTYPE_F32, m, 0U),
                           add_view_1d(g, sxs, VELRI_DTYPE_F32, rows, 0U),
                           add_view_1d(g, sws, VELRI_DTYPE_F32, m, 0U)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, ys)},
                .attr.linear.desc = velri_desc_w8a8_f32(),
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "overlap op");

            int8_t *x_orig = (int8_t *)xcalloc(rows * k, sizeof(int8_t));
            int8_t *w = (int8_t *)xcalloc(m * k, sizeof(int8_t));
            float *bias = (float *)xcalloc(m, sizeof(float));
            float *x_scale = (float *)xcalloc(rows, sizeof(float));
            float *w_scale = (float *)xcalloc(m, sizeof(float));
            float *y_ref = (float *)xcalloc(rows * ys, sizeof(float));
            uint8_t *shared = (uint8_t *)xcalloc((rows + 1U) * row_bytes, 1U);

            uint64_t rng = 0x0AE80001ULL ^ (uint64_t)ci ^ ((uint64_t)ti << 16U);
            velri_test_fill_dtype(VELRI_DTYPE_I8, x_orig, rows * k, &rng, 1.0f);
            velri_test_fill_dtype(VELRI_DTYPE_I8, w, m * k, &rng, 1.0f);
            for (size_t c = 0U; c < m; ++c) {
                w_scale[c] = 1.0f / (float)(1U << (c % 4U));
                bias[c] = (float)((int)c - 3) * 0.25f;
            }
            for (size_t r = 0U; r < rows; ++r) {
                x_scale[r] = 1.0f / (float)(1U << (r % 3U));
            }
            velri_linear_desc desc = velri_desc_w8a8_f32();
            ref_linear_run(&desc, rows, m, k, x_orig, k, x_scale, w, k, w_scale, bias, y_ref, ys);

            for (unsigned packed = 0U; packed < 2U; ++packed) {
                velri_plan *plan = nullptr;
                uint32_t flags = packed ? VELRI_PLAN_PACK_WEIGHTS : 0U;
                CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, flags, &plan), "overlap plan");
                CHECK_OK(velri_plan_bind_weight_host(plan, sw, w, m * k), "overlap w");
                CHECK_OK(velri_plan_bind_weight_host(plan, sb, bias, m * sizeof(float)), "overlap b");
                CHECK_OK(velri_plan_bind_weight_host(plan, sws, w_scale, m * sizeof(float)), "overlap ws");

                velri_slot *slot = nullptr;
                CHECK_OK(velri_slot_create(plan, &slot), "overlap slot");
                memset(shared, 0, (rows + 1U) * row_bytes);
                memcpy(shared + row_bytes, x_orig, rows * k);
                CHECK_OK(velri_slot_bind_host(slot, sx, shared + row_bytes, rows * k), "overlap bx");
                CHECK_OK(velri_slot_bind_host(slot, sy, shared, rows * row_bytes), "overlap by");
                CHECK_OK(velri_slot_bind_host(slot, sxs, x_scale, rows * sizeof(float)), "overlap bxs");
                CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "overlap run");

                double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, y_ref, shared, rows, m, ys);
                CHECK(err == 0.0, "W8A8 overlapping x/y must preserve row-by-row direct order");

                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
            }
            free(shared); free(y_ref); free(w_scale); free(x_scale); free(bias); free(w); free(x_orig);
            velri_graph_destroy(g);
        }
        velri_context_destroy(ctx);
    }
}

typedef const velri_backend_vtable *(*test_backend_getter)(void);
extern const test_backend_getter k_velri_builtin_backends[];

static void verify_cpu_batch_preaccept_and_options(void) {
    /* Option parser must reject leading whitespace, sign prefixes, and negative strings. */
    CHECK(velri_backend_validate_option("cpu", "threads", " -0", nullptr, 0U) == VELRI_ERR_INVALID,
          "cpu threads rejects leading whitespace + negative zero");
    CHECK(velri_backend_validate_option("cpu", "threads", " 4", nullptr, 0U) == VELRI_ERR_INVALID,
          "cpu threads rejects leading whitespace");
    CHECK(velri_backend_validate_option("cpu", "threads", "+4", nullptr, 0U) == VELRI_ERR_INVALID,
          "cpu threads rejects leading plus");
    CHECK(velri_backend_validate_option("cpu", "reserve-cores", " -1", nullptr, 0U) ==
              VELRI_ERR_INVALID,
          "cpu reserve-cores rejects leading whitespace + negative value");
    CHECK(velri_backend_validate_option("cpu", "prefill-chunk-size", " -1", nullptr, 0U) ==
              VELRI_ERR_INVALID,
          "cpu prefill-chunk-size rejects leading whitespace + negative value");

    const velri_backend_vtable *cpu_vt = nullptr;
    for (size_t i = 0U; k_velri_builtin_backends[i] != nullptr; ++i) {
        const velri_backend_vtable *vt = k_velri_builtin_backends[i]();
        if (vt && vt->name && strcmp(vt->name, "cpu") == 0) {
            cpu_vt = vt;
            break;
        }
    }
    CHECK(cpu_vt != nullptr && cpu_vt->submit_batch != nullptr, "cpu builtin vtable available");

    velri_backend_device *bad_dev = nullptr;
    CHECK(cpu_vt->open_device(0U, nullptr, 1U, &bad_dev) == VELRI_ERR_INVALID,
          "cpu open_device rejects null opts with num_opts > 0");
    CHECK(cpu_vt->open_device(0U, nullptr, 0U, nullptr) == VELRI_ERR_INVALID,
          "cpu open_device rejects null out_dev with VELRI_ERR_INVALID");
    CHECK(cpu_vt->open_device(1U, nullptr, 0U, &bad_dev) == VELRI_ERR_NOT_FOUND,
          "cpu open_device rejects invalid local_index with VELRI_ERR_NOT_FOUND");

    velri_backend_device *dev = nullptr;
    CHECK_OK(cpu_vt->open_device(0U, nullptr, 0U, &dev), "cpu open_device");

    /* CPU#9: use-physical-cores=false must use all logical threads minus reserve-cores
     * (never halving >16-thread hosts or ignoring reserve-cores). */
    {
        velri_backend_option opt_log0[2] = {
            {.backend_name = "cpu", .key = "use-physical-cores", .value = "false"},
            {.backend_name = "cpu", .key = "reserve-cores", .value = "0"},
        };
        velri_backend_option opt_log2[2] = {
            {.backend_name = "cpu", .key = "use-physical-cores", .value = "false"},
            {.backend_name = "cpu", .key = "reserve-cores", .value = "2"},
        };
        velri_backend_device *d0 = nullptr, *d2 = nullptr;
        velri_device_caps c0, c2;
        CHECK_OK(cpu_vt->open_device(0U, opt_log0, 2U, &d0), "open logical reserve=0");
        CHECK_OK(cpu_vt->open_device(0U, opt_log2, 2U, &d2), "open logical reserve=2");
        CHECK_OK(cpu_vt->query_caps(d0, &c0), "caps logical reserve=0");
        CHECK_OK(cpu_vt->query_caps(d2, &c2), "caps logical reserve=2");
        if (c0.worker_count > 2U) {
            CHECK(c2.worker_count == c0.worker_count - 2U,
                  "use-physical-cores=false honors reserve-cores");
        }
        velri_device_caps c_phys;
        CHECK_OK(cpu_vt->query_caps(dev, &c_phys), "caps default physical");
        CHECK(c0.worker_count >= c_phys.worker_count,
              "use-physical-cores=false reserve=0 yields >= physical worker count");
        cpu_vt->close_device(d2);
        cpu_vt->close_device(d0);
    }

    /* Partial-batch pre-accept contract: invalid or unsupported item 1 must fail BEFORE item 0
     * mutates outputs or persistent state. */
    float in0[4] = {21.0f, 21.0f, 21.0f, 21.0f};
    float out0[4] = {7.0f, 7.0f, 7.0f, 7.0f};
    float sr_in[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    float sr_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint16_t sw_f16_dst[16] = {0};

    velri_resolved_op op0 = {
        .kind = VELRI_OP_VEC_AXPBY,
        .num_inputs = 1U,
        .num_outputs = 1U,
        .input_present = {true},
        .inputs = {{.storage_id = 0U, .dtype = VELRI_DTYPE_F32, .rank = 1U,
                    .dims = {4U}, .strides = {1U}, .byte_offset = 0U}},
        .outputs = {{.storage_id = 1U, .dtype = VELRI_DTYPE_F32, .rank = 1U,
                     .dims = {4U}, .strides = {1U}, .byte_offset = 0U}},
        .raw = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                .attr.axpby = {.alpha = 2.0f, .beta = 0.0f}},
    };
    velri_resolved_op op1_slice = {
        .kind = VELRI_OP_SLICE_READ,
        .num_inputs = 1U,
        .num_outputs = 1U,
        .input_present = {true},
        .inputs = {{.storage_id = 2U, .dtype = VELRI_DTYPE_F32, .rank = 2U,
                    .dims = {2U, 4U}, .strides = {4U, 1U}, .byte_offset = 0U}},
        .outputs = {{.storage_id = 3U, .dtype = VELRI_DTYPE_F32, .rank = 2U,
                     .dims = {1U, 4U}, .strides = {4U, 1U}, .byte_offset = 0U}},
        .raw = {.kind = VELRI_OP_SLICE_READ, .num_inputs = 1U, .num_outputs = 1U,
                .dynamic_seq = true,
                .attr.slice_read = {.row_offset = 1U, .from_end = false}},
    };
    velri_resolved_op op1_f16_write = {
        .kind = VELRI_OP_SLICE_WRITE,
        .num_inputs = 1U,
        .num_outputs = 1U,
        .input_present = {true},
        .inputs = {{.storage_id = 2U, .dtype = VELRI_DTYPE_F32, .rank = 2U,
                    .dims = {1U, 4U}, .strides = {4U, 1U}, .byte_offset = 0U}},
        .outputs = {{.storage_id = 4U, .dtype = VELRI_DTYPE_BF16, .rank = 3U,
                     .dims = {4U, 1U, 4U}, .strides = {4U, 4U, 1U}, .byte_offset = 0U}},
        .raw = {.kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
                .dynamic_seq = true},
    };

    velri_buffer_binding b_in0 = {in0, 0U, sizeof(in0), true};
    velri_buffer_binding b_out0 = {out0, 0U, sizeof(out0), true};
    velri_buffer_binding b_srin = {sr_in, 0U, sizeof(sr_in), true};
    velri_buffer_binding b_srout = {sr_out, 0U, sizeof(sr_out), true};
    velri_buffer_binding b_f16 = {sw_f16_dst, 0U, sizeof(sw_f16_dst), true};

    velri_step_params bad_sp = {.has_seq_len = true, .seq_len_override = 1U};
    velri_submit_item batch[2] = {
        {.op = &op0, .inputs = &b_in0, .num_inputs = 1U, .outputs = &b_out0, .num_outputs = 1U},
        {.op = &op1_slice, .inputs = &b_srin, .num_inputs = 1U, .outputs = &b_srout,
         .num_outputs = 1U, .params = &bad_sp},
    };
    velri_completion *comp = nullptr;
    CHECK(cpu_vt->submit_batch(dev, batch, 2U, &comp) == VELRI_ERR_INVALID && comp == nullptr,
          "submit_batch rejects invalid item 1 pre-accept");
    for (size_t i = 0U; i < 4U; ++i) {
        CHECK(out0[i] == 7.0f, "item 0 must not execute when item 1 fails pre-accept validation");
    }

    batch[1] = (velri_submit_item){
        .op = &op1_f16_write, .inputs = &b_in0, .num_inputs = 1U,
        .outputs = &b_f16, .num_outputs = 1U,
    };
    CHECK(cpu_vt->submit_batch(dev, batch, 2U, &comp) == VELRI_ERR_UNSUPPORTED && comp == nullptr,
          "submit_batch rejects unsupported item 1 pre-accept");
    for (size_t i = 0U; i < 4U; ++i) {
        CHECK(out0[i] == 7.0f, "item 0 must not execute when item 1 is unsupported");
    }

    velri_step_params good_sp = {.has_seq_len = true, .seq_len_override = 2U};
    batch[1] = (velri_submit_item){
        .op = &op1_slice, .inputs = &b_srin, .num_inputs = 1U,
        .outputs = &b_srout, .num_outputs = 1U, .params = &good_sp,
    };
    CHECK_OK(cpu_vt->submit_batch(dev, batch, 2U, &comp), "valid 2-item batch succeeds");
    CHECK(comp == nullptr, "sync cpu submit_batch leaves completion null");
    for (size_t i = 0U; i < 4U; ++i) {
        CHECK(out0[i] == 42.0f, "valid batch executes item 0");
        CHECK(sr_out[i] == sr_in[4U + i], "valid batch executes item 1");
    }

    cpu_vt->close_device(dev);
}

static void verify_w8a8_weight_packing(velri_context *ctx, velri_device_id dev,
                                       const char *variant_info) {
    enum { rows = 29, m = 127, k = 2049, xs = k, ws = k + 4, ys = m + 6 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "packed W8A8 graph");
    velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I8, rows * xs, dev);
    enum { w_align = 4096 };
    velri_storage_desc weight_desc = {.kind = VELRI_STORAGE_WEIGHT,
                                      .dtype = VELRI_DTYPE_I8,
                                      .byte_size = m * ws,
                                      .align = w_align,
                                      .device_id = dev};
    velri_storage_id sw;
    CHECK_OK(velri_graph_add_storage(g, &weight_desc, &sw), "aligned W8A8 weights");
    velri_storage_id sb = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);
    velri_storage_id sxs = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, dev);
    velri_storage_id sws = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);
    velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * ys, dev);
    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5U, .num_outputs = 1U,
        .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_I8, rows, k, xs),
                   add_view_2d_strided(g, sw, VELRI_DTYPE_I8, m, k, ws),
                   add_view_1d(g, sb, VELRI_DTYPE_F32, m, 0U),
                   add_view_1d(g, sxs, VELRI_DTYPE_F32, rows, 0U),
                   add_view_1d(g, sws, VELRI_DTYPE_F32, m, 0U)},
        .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, ys)},
        .dynamic_seq = true, .attr.linear.desc = velri_desc_w8a8_f32(),
    };
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "packed W8A8 op");
    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &plan),
             "packed W8A8 plan");
    const velri_plan_options share_opts = {.share_weights_from = plan};
    velri_plan *peer = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, &share_opts, &peer), "shared W8A8 plan");
    velri_memory_report peer_memory;
    CHECK_OK(velri_plan_memory_report(peer, &peer_memory), "shared W8A8 memory report");
    CHECK(peer_memory.devices[dev].weight_bytes == 0 &&
          velri_plan_weight_is_packed(peer, sw), "shared W8A8 layout");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(peer, &slot), "packed W8A8 slot");

    guard_buffer x_buffer = guard_buffer_alloc(rows * xs, GUARD_AFTER);
    int8_t *x = x_buffer.data;
    float *expected = xcalloc(rows * ys, sizeof(*expected)), *y = xcalloc(rows * ys, sizeof(*y));
    float x_scale[rows], w_scale[m], bias[m];
    uint64_t rng = 0xF8A80001U;
    velri_test_fill_dtype(VELRI_DTYPE_I8, x, rows * xs, &rng, 1.0f);
    CHECK_OK(velri_slot_bind_host(slot, sx, x, rows * xs), "packed W8A8 x");
    CHECK_OK(velri_slot_bind_host(slot, sxs, x_scale, sizeof(x_scale)), "packed W8A8 x scale");
    CHECK_OK(velri_slot_bind_host(slot, sy, y, rows * ys * sizeof(*y)), "packed W8A8 output");
    int8_t *weights[2] = {xcalloc(m * ws, sizeof(int8_t)), xcalloc(m * ws, sizeof(int8_t))};
    for (unsigned bind = 0; bind < 2U; ++bind) {
        int8_t *w = weights[bind];
        velri_test_fill_dtype(VELRI_DTYPE_I8, w, m * ws, &rng, 1.0f);
        prepare_w8a8_extremes(rows, m, k, x, xs, w, ws, x_scale, w_scale, bias, expected, y, ys);
        velri_memory_report rep;
        CHECK_OK(velri_plan_memory_report(plan, &rep), "W8A8 memory report");
        size_t pack_nr = (strcmp(variant_info, "avx512-vnni") == 0) ? 64U : 32U;
        size_t pack_ka = (strcmp(variant_info, "avx512-vnni") == 0) ? 4U : 2U;
        size_t packed_m = (m + pack_nr - 1U) / pack_nr * pack_nr;
        size_t packed_k = (k + pack_ka - 1U) / pack_ka * pack_ka;
        size_t matrix_bytes = packed_m * packed_k;
        size_t padding = (w_align - matrix_bytes % w_align) % w_align;
        CHECK(rep.devices[dev].weight_bytes == matrix_bytes + sizeof(w_scale) + sizeof(bias) &&
              rep.devices[dev].allocator_overhead_bytes == padding,
              "CPU memory report counts one native matrix and its allocation padding");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, w, m * ws), "bind or replace W8A8 weights");
        CHECK_OK(velri_plan_bind_weight_host(plan, sws, w_scale, sizeof(w_scale)), "W8A8 w scale");
        CHECK_OK(velri_plan_bind_weight_host(plan, sb, bias, sizeof(bias)), "W8A8 bias");
        CHECK(velri_plan_weight_is_packed(plan, sw), "packed W8A8 binding");
        CHECK(!velri_plan_weight_is_packed(plan, sws), "W8A8 scales keep their original layout");
        memset(w, 0, m * ws);
        CHECK(velri_plan_bind_weight_host(plan, sw, w, m * ws - 1U) == VELRI_ERR_INVALID,
              "undersized W8A8 rebind rejected");

        const size_t active[] = {1U, 2U, 3U, 4U, 8U, rows};
        for (size_t i = 0U; i < sizeof(active) / sizeof(active[0]); ++i) {
            const float untouched = -1234.5f;
            for (size_t j = 0; j < rows * ys; ++j) y[j] = untouched;
            velri_step_params step = {.has_seq_len = true, .seq_len_override = active[i]};
            CHECK_OK(velri_slot_run(slot, &step, nullptr), "W8A8 decode or prefill");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "W8A8 hot path allocation count");
            for (size_t r = 0; r < rows; ++r)
                for (size_t c = 0; c < ys; ++c) {
                    float want = r < active[i] && c < m ? expected[r * ys + c] : untouched;
                    if (y[r * ys + c] != want) {
                        fprintf(stderr, "FAIL W8A8 variant=%s bind=%u rows=%zu at [%zu,%zu]: "
                                        "got %g expected %g\n", variant_info, bind, active[i],
                                r, c, y[r * ys + c], want);
                        exit(1);
                    }
                }
        }
    }
    /* A second, overlapping view of the same bytes requires the original row-major layout. */
    const velri_tensor_view offset_w = {.storage_id = sw, .dtype = VELRI_DTYPE_I8, .rank = 2,
                                       .dims = {m, k}, .strides = {ws, 1}, .byte_offset = 1};
    CHECK_OK(velri_graph_add_view(g, &offset_w, &op.inputs[1]), "overlapping W8A8 view");
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "second W8A8 projection");
    velri_plan *mixed = nullptr;
    CHECK_OK(velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_PACK_WEIGHTS, &mixed),
             "W8A8 shared across incompatible views");
    CHECK(!velri_plan_weight_is_packed(mixed, sw), "mixed views borrow original weights");
    velri_plan_destroy(mixed);
    CHECK(velri_plan_prepare(ctx, g, &share_opts, &mixed) == VELRI_ERR_INVALID && !mixed,
          "borrower cannot reinterpret packed bytes with an incompatible view");

    velri_plan_destroy(peer);
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(weights[0]); free(weights[1]); guard_buffer_free(x_buffer); free(y); free(expected);
}

// The mixed kernel receives original F32 projections. Round only the reference K/V
// after submitting the step so both paths independently produce their cache values.
static void round_attention_kv(float *qkv, size_t rows, size_t stride, size_t q_dim) {
    for (size_t row = 0U; row < rows; ++row) {
        for (size_t col = q_dim; col < stride; ++col) {
            float *value = qkv + row * stride + col;
            *value = velri_f16_to_f32_scalar(velri_f32_to_f16_scalar(*value));
        }
    }
}

static velri_status add_attention_matops_and_region(
    velri_graph *g, velri_device_id dev, velri_view_id id_q, velri_view_id id_k, velri_view_id id_v,
    velri_view_id id_o, velri_view_id id_kc, velri_view_id id_vc, size_t max_t, size_t max_ctx,
    uint32_t nh, uint32_t nkvh, uint32_t dk, uint32_t dv, float scale, uint32_t sliding_window,
    bool causal, bool shared_kv_prefix) {
    float eff_scale = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)dk));
    velri_node_id first_node = 0U, last_node = 0U;

    velri_op_desc kw = {
        .kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {id_k}, .outputs = {id_kc}, .dynamic_seq = true,
    };
    velri_status st = velri_graph_add_op(g, &kw, dev, &first_node);
    if (st != VELRI_OK) return st;

    if (!shared_kv_prefix) {
        velri_op_desc vw = {
            .kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {id_v}, .outputs = {id_vc}, .dynamic_seq = true,
        };
        st = velri_graph_add_op(g, &vw, dev, nullptr);
        if (st != VELRI_OK) return st;
    }

    velri_storage_id s_sc = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32,
                                      max_t * (size_t)nh * max_ctx, dev);
    velri_view_id v_sc = add_view_3d_strided(g, s_sc, VELRI_DTYPE_F32, max_t, nh, max_ctx,
                                             (size_t)nh * max_ctx, max_ctx);
    velri_op_desc qk = {
        .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {id_q, id_kc}, .outputs = {v_sc}, .dynamic_seq = true,
        .attr.batched_matmul = {
            .layout = VELRI_BMM_SEQ_NT, .n_heads = nh, .n_groups = nkvh,
            .in_dim = dk, .out_dim = (uint32_t)max_ctx, .scale = eff_scale, .dynamic_kv = true,
        },
    };
    st = velri_graph_add_op(g, &qk, dev, nullptr);
    if (st != VELRI_OK) return st;

    if (causal || sliding_window > 0U) {
        velri_op_desc mk = {
            .kind = VELRI_OP_MASK, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {v_sc}, .outputs = {v_sc}, .dynamic_seq = true,
            .attr.mask = {.sliding_window = sliding_window, .causal = causal},
        };
        st = velri_graph_add_op(g, &mk, dev, nullptr);
        if (st != VELRI_OK) return st;
    }

    velri_op_desc sm = {
        .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {v_sc}, .outputs = {v_sc}, .dynamic_seq = true,
        .attr.softmax = {.dynamic_kv = true},
    };
    st = velri_graph_add_op(g, &sm, dev, nullptr);
    if (st != VELRI_OK) return st;

    velri_op_desc pv = {
        .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {v_sc, id_vc}, .outputs = {id_o}, .dynamic_seq = true,
        .attr.batched_matmul = {
            .layout = VELRI_BMM_SEQ_NN, .n_heads = nh, .n_groups = nkvh,
            .in_dim = (uint32_t)max_ctx, .out_dim = dv, .scale = 1.0f, .dynamic_kv = true,
        },
    };
    st = velri_graph_add_op(g, &pv, dev, &last_node);
    if (st != VELRI_OK) return st;

    velri_graph_region reg = {
        .kind = VELRI_REGION_SDPA,
        .first_node = first_node,
        .last_node = last_node,
        .num_inputs = 3U,
        .num_outputs = 3U,
        .inputs = {id_q, id_k, id_v},
        .outputs = {id_o, id_kc, id_vc},
        .attr.sdpa = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = dk, .head_dim_v = dv,
            .scale = scale, .sliding_window = sliding_window, .causal = causal,
        },
    };
    return velri_graph_add_region(g, &reg);
}

static void verify_attention_case(velri_context *ctx, velri_device_id dev, const char *dev_tag,
                                  const char *label, uint32_t nh, uint32_t nkvh, uint32_t hd,
                                  size_t max_t, size_t max_ctx, size_t prefill_t,
                                  size_t num_decode_steps, uint32_t sliding_window, bool causal,
                                  bool same_kv_cache, size_t cache_pad, bool inplace_q, uint64_t seed,
                                  velri_dtype cache_type, bool allow_f16_matmul) {
    velri_context *f16_ctx = nullptr;
    if (allow_f16_matmul && strncmp(dev_tag, "vulkan:", 7U) == 0) {
        const char *vk_only[1] = {"vulkan"};
        velri_backend_option opts[1] = {
            {.backend_name = "vulkan", .key = "prefill-attention-bits", .value = "16"},
        };
        velri_context_config vcfg = {
            .enabled_backends = vk_only, .num_enabled_backends = 1U,
            .options = opts, .num_options = 1U,
        };
        CHECK_OK(velri_context_create(&vcfg, &f16_ctx), "f16 attn vk ctx");
        CHECK_OK(velri_context_find_device(f16_ctx, "vulkan", 0U, &dev), "find f16 vk dev");
        ctx = f16_ctx;
    }
    const size_t q_dim = (size_t)nh * hd;
    const size_t kv_dim = (size_t)nkvh * hd;
    const size_t qkv_stride = same_kv_cache ? (q_dim + kv_dim) : (q_dim + 2U * kv_dim);

    const size_t cache_stride = hd + cache_pad;
    const size_t output_stride = inplace_q ? qkv_stride : q_dim + (cache_pad ? 1U : 0U);
    uint64_t rng = seed;

    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "attn g");
    velri_storage_id sqkv =
        add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t * qkv_stride, dev);
    velri_storage_id so = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, max_t * output_stride, dev);
    velri_storage_id skc =
        add_store(g, VELRI_STORAGE_STATE, cache_type, (size_t)nkvh * max_ctx * cache_stride, dev);
    velri_storage_id svc =
        same_kv_cache
            ? skc
            : add_store(g, VELRI_STORAGE_STATE, cache_type, (size_t)nkvh * max_ctx * cache_stride, dev);

    velri_tensor_view base_qkv, qv, kv;
    size_t base_dims[2] = {max_t, qkv_stride};
    size_t q_dims[2] = {max_t, q_dim}, q_str[2] = {qkv_stride, 1U};
    size_t kv_dims[2] = {max_t, kv_dim}, kv_str[2] = {qkv_stride, 1U};

    CHECK_OK(velri_tensor_view_contiguous(sqkv, VELRI_DTYPE_F32, 2U, base_dims, 0U, &base_qkv),
             "attn base");
    CHECK_OK(velri_tensor_view_subview(&base_qkv, 2U, q_dims, q_str, 0U, &qv), "attn qv");
    CHECK_OK(velri_tensor_view_subview(&base_qkv, 2U, kv_dims, kv_str, q_dim * sizeof(float), &kv),
             "attn kv");

    velri_view_id id_q = 0U, id_k = 0U, id_v = 0U, id_kc = 0U, id_vc = 0U;
    CHECK_OK(velri_graph_add_view(g, &qv, &id_q), "add qv");
    CHECK_OK(velri_graph_add_view(g, &kv, &id_k), "add kv");
    id_kc = add_view_3d_strided(g, skc, cache_type, max_ctx, nkvh, hd,
                                nkvh * cache_stride, cache_stride);
    if (same_kv_cache) {
        id_v = id_k;
        id_vc = id_kc;
    } else {
        velri_tensor_view vv;
        CHECK_OK(velri_tensor_view_subview(&base_qkv, 2U, kv_dims, kv_str,
                                           (q_dim + kv_dim) * sizeof(float), &vv),
                 "attn vv");
        CHECK_OK(velri_graph_add_view(g, &vv, &id_v), "add vv");
        id_vc = add_view_3d_strided(g, svc, cache_type, max_ctx, nkvh, hd,
                                    nkvh * cache_stride, cache_stride);
    }

    velri_view_id output = add_view_2d_strided(g, so, VELRI_DTYPE_F32, max_t, q_dim, output_stride);
    if (inplace_q) {
        velri_op_desc seed_query = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_view_1d(g, sqkv, VELRI_DTYPE_F32, max_t * qkv_stride, 0U)},
            .outputs = {add_view_1d(g, so, VELRI_DTYPE_F32, max_t * output_stride, 0U)},
            .attr.axpby = {.alpha = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &seed_query, dev, nullptr), "seed in-place Q");
        id_q = output;
    }
    CHECK_OK(add_attention_matops_and_region(g, dev, id_q, id_k, id_v, output, id_kc, id_vc,
                                             max_t, max_ctx, nh, nkvh, hd, hd, 0.0f,
                                             sliding_window, causal, same_kv_cache),
             label);

    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
    if (cache_type == VELRI_DTYPE_F16 && pst == VELRI_ERR_UNSUPPORTED) {
        velri_graph_destroy(g);
        velri_context_destroy(f16_ctx);
        return;
    }
    CHECK_OK(pst, label);
    velri_memory_report arep;
    CHECK_OK(velri_plan_memory_report(plan, &arep), "attn mem report");
    CHECK(arep.devices[dev].scratch_packed_bytes == 0U &&
              arep.devices[dev].scratch_unpacked_bytes == 0U,
          "lowered VELRI_REGION_SDPA must allocate 0 B score scratch");
    float *hqkv = (float *)xcalloc(max_t * qkv_stride, sizeof(float));
    float *ho = (float *)xcalloc(max_t * output_stride, sizeof(float));
    float *ho_ref = (float *)xcalloc(max_t * output_stride, sizeof(float));
    float *hkc_ref = (float *)xcalloc((size_t)nkvh * max_ctx * cache_stride, sizeof(float));
    float *hvc_ref =
        same_kv_cache ? hkc_ref : (float *)xcalloc((size_t)nkvh * max_ctx * cache_stride, sizeof(float));
    CHECK_OK(velri_slot_create(plan, &slot), "attn slot");
    CHECK_OK(velri_slot_bind_host(slot, sqkv, hqkv, max_t * qkv_stride * sizeof(float)), "qkv");
    CHECK_OK(velri_slot_bind_host(slot, so, ho, max_t * output_stride * sizeof(float)), "o");

    const float *k_in_ptr = hqkv + q_dim;
    const float *v_in_ptr = same_kv_cache ? k_in_ptr : (hqkv + q_dim + kv_dim);

    // Decode-only fixtures upload a known KV history so long split boundaries can
    // be checked against the scalar reference without a quadratic reference prefill.
    void *initial_cache[2] = {nullptr, nullptr};
    const bool seed_history = max_t == 1U && prefill_t > 0U;
    if (seed_history) {
        size_t elements = (size_t)nkvh * max_ctx * cache_stride;
        size_t elem_bytes = velri_dtype_bytes(cache_type);
        for (unsigned i = 0U; i < (same_kv_cache ? 1U : 2U); ++i) {
            float *reference = i ? hvc_ref : hkc_ref;
            velri_storage_id store = i ? svc : skc;
            initial_cache[i] = xcalloc(elements, elem_bytes);
            velri_test_fill_dtype(cache_type, initial_cache[i], elements, &rng, 1.0f);
            for (size_t j = 0U; j < elements; ++j)
                reference[j] = (float)velri_test_load_f64(cache_type, initial_cache[i], j);
            CHECK_OK(velri_slot_bind_host(slot, store, initial_cache[i], elements * elem_bytes), label);
            CHECK_OK(velri_slot_sync_state_from_host(slot, store), label);
        }
    }
    for (size_t pos = seed_history ? prefill_t : 0U; pos < prefill_t;) {
        size_t rows = prefill_t - pos < max_t ? prefill_t - pos : max_t;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hqkv, rows * qkv_stride, &rng, 1.0f);
        velri_step_params step = {
            .has_seq_len = true, .seq_len_override = rows,
            .has_kv_len = true, .kv_len_override = pos,
        };
        CHECK_OK(velri_slot_run(slot, &step, nullptr), label);
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "attn prefill 0 allocs");
        if (cache_type == VELRI_DTYPE_F16) round_attention_kv(hqkv, rows, qkv_stride, q_dim);
        velri_ref_attention_ex_f32(rows, nh, nkvh, hd, hd, pos, max_ctx, 0.0f, sliding_window,
                                  causal, hqkv, qkv_stride, k_in_ptr, qkv_stride, v_in_ptr,
                                  qkv_stride, hkc_ref, cache_stride, (size_t)nkvh * cache_stride,
                                  hvc_ref, cache_stride, (size_t)nkvh * cache_stride, ho_ref, output_stride);
        double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, rows, q_dim, output_stride);
        const double tolerance = allow_f16_matmul ? 1.5e-3 : 5e-5;
        if (!(err <= tolerance)) {
            fprintf(stderr, "FAIL [%s] %s prefill(pos=%zu, rows=%zu): err=%.3e > %.3e\n",
                    dev_tag, label, pos, rows, err, tolerance);
            exit(1);
        }
        if (strcmp(dev_tag, "vulkan:0") == 0 && causal && !same_kv_cache &&
            (rows >= 128U || (rows >= 32U && pos >= 256U))) {
            // A tile may read a future K/V for another query. The mask must exclude NaNs
            // from earlier rows and retain them once the poisoned key becomes visible.
            const size_t row = rows - rows % 4U - 1U;
            float *key = hqkv + row * qkv_stride + q_dim;
            for (size_t kind = 0U; kind < 2U; ++kind) {
                float *poison = kind == 0U ? key : key + kv_dim;
                float saved = *poison;
                *poison = NAN;
                CHECK_OK(velri_slot_run(slot, &step, nullptr), "masked NaN prefill");
                for (size_t i = 0U; i < row; ++i)
                    for (size_t j = 0U; j < q_dim; ++j)
                        CHECK(fabsf(ho[i * output_stride + j] - ho_ref[i * output_stride + j]) <= tolerance,
                              "masked K/V affected an earlier row");
                if (!isnan(ho[row * output_stride])) {
                    fprintf(stderr, "FAIL [%s] %s kind=%zu pos=%zu rows=%zu row=%zu got=%g\n",
                            dev_tag, label, kind, pos, rows, row, ho[row * output_stride]);
                }
                CHECK(isnan(ho[row * output_stride]), "visible NaN was dropped");
                *poison = saved;
            }
            if (cache_type == VELRI_DTYPE_F32 && hd == 64U && rows >= 512U &&
                pos == 0U && sliding_window == 0U) {
                // Row 32 has one finite score after an entire tile of negative infinities.
                float *query = hqkv + 32U * qkv_stride;
                float saved_query = query[0], saved_keys[32];
                query[0] = 1.0f;
                for (size_t t = 0U; t < 32U; ++t) {
                    float *k = hqkv + t * qkv_stride + q_dim;
                    saved_keys[t] = k[0];
                    k[0] = -INFINITY;
                }
                CHECK_OK(velri_slot_run(slot, &step, nullptr), "leading negative-infinity scores");
                for (size_t c = 0U; c < hd; ++c) {
                    float got = ho[32U * output_stride + c];
                    float want = v_in_ptr[32U * qkv_stride + c];
                    if (!(fabsf(got - want) <= tolerance)) {
                        fprintf(stderr, "FAIL [%s] %s row32 c=%zu got=%g want=%g (tol=%.3e)\n",
                                dev_tag, label, c, got, want, tolerance);
                        CHECK(fabsf(got - want) <= tolerance,
                              "first finite score must select its value");
                    }
                }
                for (size_t t = 0U; t < 32U; ++t) hqkv[t * qkv_stride + q_dim] = saved_keys[t];
                query[0] = saved_query;
            }
            CHECK_OK(velri_slot_run(slot, &step, nullptr), "restore finite cache before decode");
        }
        pos += rows;
    }

    /* Subsequent 1-token decode steps reading resident device KV state (0 B shadow RAM) */
    for (size_t ds = 0U; ds < num_decode_steps; ++ds) {
        size_t kv_pos = prefill_t + ds;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hqkv, qkv_stride, &rng, 1.0f);
        velri_step_params sp_dec = {
            .has_seq_len = true,
            .seq_len_override = 1U,
            .has_kv_len = true,
            .kv_len_override = kv_pos,
        };
        CHECK_OK(velri_slot_run(slot, &sp_dec, nullptr), label);
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "attn decode 0 allocs");
        if (strcmp(dev_tag, "vulkan:0") == 0) {
            /* Verifies persistent graph replay works BOTH below AND above Split-KV threshold (H5)! */
            CHECK(velri_slot_last_run_graph_replays(slot) == 1U,
                  "Vulkan decode (incl. Split-KV buckets) must replay persistent captured graph");
        }
        if (cache_type == VELRI_DTYPE_F16) round_attention_kv(hqkv, 1U, qkv_stride, q_dim);
        velri_ref_attention_ex_f32(1U, nh, nkvh, hd, hd, kv_pos, max_ctx, 0.0f, sliding_window, causal,
                                hqkv, qkv_stride, k_in_ptr, qkv_stride, v_in_ptr, qkv_stride,
                                hkc_ref, cache_stride, (size_t)nkvh * cache_stride, hvc_ref,
                                cache_stride, (size_t)nkvh * cache_stride, ho_ref, output_stride);
        double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, 1U, q_dim, output_stride);
        if (!(err <= 5e-5)) {
            fprintf(stderr, "FAIL [%s] %s decode(kv_pos=%zu): err=%.3e > 5e-5\n", dev_tag, label,
                    kv_pos, err);
            exit(1);
        }
    }

    velri_slot_destroy(slot);
    free(initial_cache[0]);
    free(initial_cache[1]);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    velri_context_destroy(f16_ctx);
    free(hqkv);
    free(ho);
    free(ho_ref);
    free(hkc_ref);
    if (!same_kv_cache) {
        free(hvc_ref);
    }
}

/* A residual subview can overlap the input of a preceding projection, even though each
 * individual op has legal input/output aliases. Also read the public projection output. */
static void verify_gemv_residual_outputs(velri_context *ctx, velri_device_id dev, bool overlap_x) {
    enum { dim = 2048, shift = 4 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "residual graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, dim + shift, dev);
    velri_storage_id w = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim * dim, dev);
    velri_storage_id y = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, dim, dev);
    velri_storage_id r = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, dim + shift, dev);
    velri_view_id r_slice = add_view_1d(g, r, VELRI_DTYPE_F32, dim, shift * sizeof(float));
    velri_op_desc copy = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {add_view_1d(g, x, VELRI_DTYPE_F32, dim + shift, 0)},
        .outputs = {add_view_1d(g, r, VELRI_DTYPE_F32, dim + shift, 0)},
        .attr.axpby = {.alpha = 1.0f},
    };
    velri_op_desc projection = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {add_view_2d_strided(g, overlap_x ? r : x, VELRI_DTYPE_F32, 1, dim, dim),
                   add_view_2d_strided(g, w, VELRI_DTYPE_F32, dim, dim, dim)},
        .outputs = {add_view_2d_strided(g, y, VELRI_DTYPE_F32, 1, dim, dim)},
        .attr.linear.desc = velri_desc_f32(),
    };
    velri_op_desc add = {
        .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {r_slice, add_view_1d(g, y, VELRI_DTYPE_F32, dim, 0)},
        .outputs = {r_slice}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &copy, dev, nullptr), "residual seed");
    CHECK_OK(velri_graph_add_op(g, &projection, dev, nullptr), "residual projection");
    CHECK_OK(velri_graph_add_op(g, &add, dev, nullptr), "residual add");
    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    float *weights = xcalloc(dim * dim, sizeof(float));
    float input[dim + shift], projected[dim], residual[dim + shift];
    for (size_t i = 0; i < dim * dim; ++i) weights[i] = 1.0f;
    for (size_t i = 0; i < dim + shift; ++i) input[i] = 1.0f;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "residual plan");
    CHECK_OK(velri_plan_bind_weight_host(plan, w, weights, dim * dim * sizeof(float)), "residual weight");
    CHECK_OK(velri_slot_create(plan, &slot), "residual slot");
    CHECK_OK(velri_slot_bind_host(slot, x, input, sizeof(input)), "residual input");
    CHECK_OK(velri_slot_bind_host(slot, y, projected, sizeof(projected)), "projection output");
    CHECK_OK(velri_slot_bind_host(slot, r, residual, sizeof(residual)), "residual output");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run projection and residual");
    for (size_t i = 0; i < dim; ++i) {
        CHECK(projected[i] == (float)dim, "projection reads original activation");
        CHECK(residual[shift + i] == (float)(dim + 1), "residual uses original projection");
    }
    for (size_t i = 0; i < shift; ++i) CHECK(residual[i] == 1.0f, "residual subview boundary");
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(weights);
}

/* Normalization, the up projection and the final gated result are all public outputs.
 * An in-place normalization has to finish reading x before any workgroup replaces x. */
static void verify_rms_gated_outputs(velri_context *ctx, velri_device_id dev, bool inplace,
                                     float clamp) {
    enum { k = 260, m = 8195 };
    const float eps = 1e-5f;
    const velri_dtype dt = VELRI_DTYPE_F32;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "RMS and gated graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_INPUT, dt, k, dev);
    velri_storage_id gamma = add_store(g, VELRI_STORAGE_WEIGHT, dt, k, dev);
    velri_storage_id norm = add_store(g, VELRI_STORAGE_OUTPUT, dt, k, dev);
    velri_view_id vx = add_view_2d_strided(g, x, dt, 1, k, k);
    velri_view_id vn = add_view_2d_strided(g, norm, dt, 1, k, k);
    if (inplace) {
        velri_op_desc seed = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                              .inputs = {vx}, .outputs = {vn}, .attr.axpby = {.alpha = 1.0f}};
        CHECK_OK(velri_graph_add_op(g, &seed, dev, nullptr), "seed in-place norm");
    }
    velri_op_desc rms = {
        .kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {inplace ? vn : vx, add_view_1d(g, gamma, dt, k, 0)}, .outputs = {vn},
        .attr.rmsnorm = {.eps = eps},
    };
    CHECK_OK(velri_graph_add_op(g, &rms, dev, nullptr), "add RMS");
    velri_storage_id weights[2], outputs[2];
    velri_view_id projections[2];
    velri_linear_desc desc = velri_desc_f32();
    for (int i = 0; i < 2; ++i) {
        weights[i] = add_store(g, VELRI_STORAGE_WEIGHT, dt, m * k, dev);
        outputs[i] = add_store(g, VELRI_STORAGE_OUTPUT, dt, m, dev);
        projections[i] = add_view_2d_strided(g, outputs[i], dt, 1, m, m);
        velri_op_desc projection = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vn, add_view_2d_strided(g, weights[i], dt, m, k, k)},
            .outputs = {projections[i]}, .attr.linear.desc = desc,
        };
        CHECK_OK(velri_graph_add_op(g, &projection, dev, nullptr), "add gated projection");
    }
    velri_node_id first_ga = VELRI_INVALID_ID, last_ga = VELRI_INVALID_ID;
    velri_op_desc act_g = {
        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
        .inputs = {projections[0]}, .outputs = {projections[0]},
        .attr.activation = {.kind = VELRI_ACT_SILU, .clamp_limit = clamp},
    };
    CHECK_OK(velri_graph_add_op(g, &act_g, dev, &first_ga), "add gate SiLU");
    velri_view_id up_mul = projections[1];
    if (clamp > 0.0f) {
        velri_storage_id s_up_c = add_store(g, VELRI_STORAGE_SCRATCH, dt, m, dev);
        up_mul = add_view_2d_strided(g, s_up_c, dt, 1, m, m);
        velri_op_desc act_u = {
            .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {projections[1]}, .outputs = {up_mul},
            .attr.activation = {.kind = VELRI_ACT_IDENTITY, .clamp_limit = clamp},
        };
        CHECK_OK(velri_graph_add_op(g, &act_u, dev, nullptr), "add up clamp");
    }
    velri_op_desc mul_gu = {
        .kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
        .inputs = {projections[0], up_mul}, .outputs = {projections[0]},
    };
    CHECK_OK(velri_graph_add_op(g, &mul_gu, dev, &last_ga), "add gated mul");
    velri_graph_region ga_reg = {
        .kind = VELRI_REGION_GATED_ACT,
        .first_node = first_ga,
        .last_node = last_ga,
        .num_inputs = 2U,
        .num_outputs = 1U,
        .inputs = {projections[0], projections[1]},
        .outputs = {projections[0]},
        .attr.gated_act = {.act_kind = VELRI_ACT_SILU, .clamp_limit = clamp, .quantize_out = false},
    };
    CHECK_OK(velri_graph_add_region(g, &ga_reg), "add gated act region");
    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    uint64_t rng = 0xE99311U;
    float hx[k], hgamma[k], hnorm[k], expected_norm[k], hgated[m];
    float projected[2][m], expected[2][m];
    velri_test_fill_dtype(dt, hx, k, &rng, 0.25f);
    velri_test_fill_dtype(dt, hgamma, k, &rng, 2.0f);
    ref_rmsnorm(dt, dt, 1, k, eps, false, hx, k, hgamma, expected_norm, k);
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare RMS gated");
    CHECK_OK(velri_plan_bind_weight_host(plan, gamma, hgamma, sizeof(hgamma)), "RMS gamma");
    float *hw[2] = {xcalloc(m * k, sizeof(float)), xcalloc(m * k, sizeof(float))};
    for (int i = 0; i < 2; ++i) {
        velri_test_fill_dtype(dt, hw[i], m * k, &rng, 0.25f);
        ref_linear_run(&desc, 1, m, k, expected_norm, k, nullptr, hw[i], k, nullptr, nullptr,
                       expected[i], m);
        CHECK_OK(velri_plan_bind_weight_host(plan, weights[i], hw[i], m * k * sizeof(float)),
                 "bind gated weight");
    }
    ref_gated_mlp_f32(VELRI_ACT_SILU, m, clamp, expected[0], expected[1], hgated);
    CHECK_OK(velri_slot_create(plan, &slot), "RMS gated slot");
    CHECK_OK(velri_slot_bind_host(slot, x, hx, sizeof(hx)), "RMS input");
    CHECK_OK(velri_slot_bind_host(slot, norm, hnorm, sizeof(hnorm)), "normalized output");
    for (int i = 0; i < 2; ++i) {
        CHECK_OK(velri_slot_bind_host(slot, outputs[i], projected[i], sizeof(projected[i])),
                 "gated output");
    }
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run RMS gated");
    CHECK(velri_test_max_abs_diff_2d(dt, expected_norm, hnorm, 1, k, k) < 3e-5,
          "normalized activation remains observable");
    CHECK(velri_test_max_abs_diff_2d(dt, expected[1], projected[1], 1, m, m) < 2e-4,
          "unclamped up projection remains observable");
    CHECK(velri_test_max_abs_diff_2d(dt, hgated, projected[0], 1, m, m) < 2e-4,
          "gated projection applies clamp and SiLU");
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(hw[0]);
    free(hw[1]);
}

/* Reuse one prepared prompt graph across all tail sizes. The padded output rows
 * exercise scalar epilogues, and 67 columns force a partial weight tile. */
static void verify_dynamic_prompt_linear(velri_context *ctx, velri_device_id dev) {
    enum { rows = 64, m = 67, k = 96, xs = 100, ws = 100, ys = 70 };
    const velri_dtype dt = VELRI_DTYPE_F32;
    const velri_linear_desc desc = velri_desc_f32();
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "dynamic prompt graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_INPUT, dt, rows * xs, dev);
    velri_storage_id w = add_store(g, VELRI_STORAGE_WEIGHT, dt, m * ws, dev);
    velri_storage_id bias = add_store(g, VELRI_STORAGE_WEIGHT, dt, m, dev);
    velri_storage_id y = add_store(g, VELRI_STORAGE_OUTPUT, dt, rows * ys, dev);
    velri_op_desc op = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 3U, .num_outputs = 1U,
        .inputs = {add_view_2d_strided(g, x, dt, rows, k, xs), add_view_2d_strided(g, w, dt, m, k, ws),
                   add_view_1d(g, bias, dt, m, 0U)},
        .outputs = {add_view_2d_strided(g, y, dt, rows, m, ys)},
        .dynamic_seq = true, .attr.linear.desc = desc,
    };
    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add dynamic prompt linear");
    float hx[rows * xs], hw[m * ws], hb[m], hy[rows * ys], expected[rows * ys];
    float zero[rows * xs] = {0.0f};
    uint64_t rng = 0xFE321U;
    velri_test_fill_dtype(dt, hx, rows * xs, &rng, 0.5f);
    velri_test_fill_dtype(dt, hw, m * ws, &rng, 0.5f);
    velri_test_fill_dtype(dt, hb, m, &rng, 0.5f);
    ref_linear_run(&desc, rows, m, k, hx, xs, nullptr, hw, ws, nullptr, hb, expected, ys);
    velri_plan *plan = nullptr;
    velri_slot *slot = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "dynamic prompt plan");
    CHECK_OK(velri_plan_bind_weight_host(plan, w, hw, sizeof(hw)), "dynamic prompt weights");
    CHECK_OK(velri_plan_bind_weight_host(plan, bias, hb, sizeof(hb)), "dynamic prompt bias");
    CHECK_OK(velri_slot_create(plan, &slot), "dynamic prompt slot");
    CHECK_OK(velri_slot_bind_host(slot, x, zero, sizeof(zero)), "zero prompt input");
    CHECK_OK(velri_slot_bind_host(slot, y, hy, sizeof(hy)), "dynamic prompt output");
    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "initialize all prompt rows to the bias");
    CHECK_OK(velri_slot_bind_host(slot, x, hx, sizeof(hx)), "dynamic prompt input");
    for (size_t n = 1U; n <= rows; ++n) {
        const velri_step_params step = {.has_seq_len = true, .seq_len_override = (uint32_t)n};
        CHECK_OK(velri_slot_run(slot, &step, nullptr), "dynamic prompt step");
        CHECK(velri_test_max_abs_diff_2d(dt, expected, hy, n, m, ys) <= 2e-4,
              "dynamic prompt projection and bias match the reference");
        for (size_t r = n; r < rows; ++r) {
            CHECK(memcmp(&hy[r * ys], hb, sizeof(hb)) == 0, "inactive prompt rows stay untouched");
        }
    }
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void verify_rms_quantize_outputs(velri_context *ctx, velri_device_id dev, bool inplace) {
    enum { k = 1040, pad = 16, stride = k + pad };
    const velri_dtype dt = VELRI_DTYPE_F32;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "RMS quantize graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_STATE, dt, stride, dev);
    velri_storage_id norm = inplace ? x : add_store(g, VELRI_STORAGE_STATE, dt, stride, dev);
    velri_storage_id w = add_store(g, VELRI_STORAGE_WEIGHT, dt, k, dev);
    velri_storage_id q = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_I8, stride, dev);
    velri_storage_id scale = add_store(g, VELRI_STORAGE_STATE, dt, 1, dev);
    velri_view_id nx = add_view_2d_strided(g, norm, dt, 1, k, stride);
    velri_op_desc rms = {
        .kind = VELRI_OP_RMSNORM, .num_inputs = 2, .num_outputs = 1,
        .inputs = {add_view_2d_strided(g, x, dt, 1, k, stride), add_view_1d(g, w, dt, k, 0)},
        .outputs = {nx}, .attr.rmsnorm = {.eps = 3.0f},
    };
    velri_op_desc quant = {
        .kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1, .num_outputs = 2, .inputs = {nx},
        .outputs = {add_view_2d_strided(g, q, VELRI_DTYPE_I8, 1, k, stride), add_view_1d(g, scale, dt, 1, 0)},
    };
    CHECK_OK(velri_graph_add_op(g, &rms, dev, nullptr), "add RMS before quantization");
    CHECK_OK(velri_graph_add_op(g, &quant, dev, nullptr), "quantize normalized row");
    velri_plan *plan = nullptr;
    velri_status status = velri_plan_prepare(ctx, g, nullptr, &plan);
    if (status == VELRI_ERR_UNSUPPORTED) {
        velri_graph_destroy(g);
        return;
    }
    CHECK_OK(status, "prepare RMS quantize");
    float gamma[k], input[stride], normalized[stride], expected[stride], actual_scale, expected_scale;
    int8_t bytes[stride], expected_bytes[stride];
    float *actual = inplace ? input : normalized;
    for (size_t j = 0; j < k; ++j) gamma[j] = (float)((int)(j % 255U) - 127);
    gamma[17] = -0.0f;
    CHECK_OK(velri_plan_bind_weight_host(plan, w, gamma, sizeof(gamma)), "bind RMS gamma");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "RMS quantize slot");
    CHECK_OK(velri_slot_bind_host(slot, x, input, sizeof(input)), "bind RMS input");
    if (!inplace) CHECK_OK(velri_slot_bind_host(slot, norm, actual, sizeof(normalized)), "bind RMS output");
    CHECK_OK(velri_slot_bind_host(slot, q, bytes, sizeof(bytes)), "bind quantized RMS output");
    CHECK_OK(velri_slot_bind_host(slot, scale, &actual_scale, sizeof(actual_scale)), "bind RMS row scale");
    for (int run = 0; run < 2; ++run) {
        for (size_t j = 0; j < stride; ++j) input[j] = normalized[j] = expected[j] = 1234.5f;
        for (size_t j = 0; j < k; ++j) input[j] = run == 0 ? ((j & 1U) ? -1.0f : 1.0f) : 0.0f;
        memset(bytes, 0x5a, sizeof(bytes));
        memcpy(expected_bytes, bytes, sizeof(bytes));
        actual_scale = -1.0f;
        ref_rmsnorm(dt, dt, 1, k, rms.attr.rmsnorm.eps, false, input, stride, gamma, expected, stride);
        // The aligned Vulkan RMS adds a zero offset to gamma before multiplying the input.
        expected[17] = copysignf(0.0f, input[17]);
        ref_quantize_row_f32_i8(1, k, expected, stride, expected_bytes, stride, &expected_scale);
        CHECK_OK(velri_slot_sync_state_from_host(slot, x), "upload RMS input and guards");
        if (!inplace) CHECK_OK(velri_slot_sync_state_from_host(slot, norm), "upload normalized row guards");
        CHECK_OK(velri_slot_sync_state_from_host(slot, q), "upload quantized row guards");
        CHECK_OK(velri_slot_sync_state_from_host(slot, scale), "initialize row scale");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "normalize and quantize");
        CHECK_OK(velri_slot_sync_state_to_host(slot, norm), "read normalized row");
        CHECK_OK(velri_slot_sync_state_to_host(slot, q), "read quantized row");
        CHECK_OK(velri_slot_sync_state_to_host(slot, scale), "read scale");
        CHECK(memcmp(actual, expected, sizeof(expected)) == 0, "normalized row and guards match reference");
        CHECK(memcmp(bytes, expected_bytes, sizeof(bytes)) == 0 && actual_scale == expected_scale,
              "quantized row, guard bytes and scale match reference");
    }
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

typedef enum { NO_RESIDUAL, ADD_RESIDUAL, ADD_WITH_BIAS, ADD_INTO_INPUT } residual_case;

static void verify_quantized_gemv_outputs(velri_context *ctx, velri_device_id dev, size_t k,
                                          residual_case mode) {
    enum { m = 259, guard = 16, y_offset = 2 * guard };
    enum { residual_offset = y_offset + m + guard, result_count = residual_offset + m + guard };
    const size_t w_stride = k + 16, q_bytes = k + 2 * guard;
    const velri_linear_desc desc = velri_desc_w8a8_f32();
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "quantized GEMV graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, k, dev);
    velri_storage_id q = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_I8, q_bytes, dev);
    velri_storage_id result = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, result_count, dev);
    velri_storage_id w = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_I8, m * w_stride, dev);
    velri_storage_id ws = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);

    velri_tensor_view q_view, y_view;
    CHECK_OK(velri_tensor_view_contiguous(q, VELRI_DTYPE_I8, 2, (size_t[]){1, k}, guard, &q_view),
             "guarded quantized row");
    CHECK_OK(velri_tensor_view_contiguous(result, VELRI_DTYPE_F32, 2, (size_t[]){1, m},
                                          y_offset * sizeof(float), &y_view), "guarded projection");
    velri_view_id q_row, y_row;
    CHECK_OK(velri_graph_add_view(g, &q_view, &q_row), "add quantized row");
    CHECK_OK(velri_graph_add_view(g, &y_view, &y_row), "add projection");
    velri_view_id scale = add_view_1d(g, result, VELRI_DTYPE_F32, 1, guard * sizeof(float));
    velri_op_desc quant = {
        .kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1, .num_outputs = 2,
        .inputs = {add_view_2d_strided(g, x, VELRI_DTYPE_F32, 1, k, k)},
        .outputs = {q_row, scale},
    };
    velri_op_desc linear = {
        .kind = VELRI_OP_LINEAR, .num_inputs = 5, .num_outputs = 1,
        .inputs = {q_row, add_view_2d_strided(g, w, VELRI_DTYPE_I8, m, k, w_stride),
                   VELRI_INVALID_ID, scale, add_view_1d(g, ws, VELRI_DTYPE_F32, m, 0)},
        .outputs = {y_row}, .attr.linear.desc = desc,
    };
    velri_storage_id bias_id = 0;
    float bias[m];
    if (mode == ADD_WITH_BIAS) {
        bias_id = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);
        linear.inputs[2] = add_view_1d(g, bias_id, VELRI_DTYPE_F32, m, 0);
        for (size_t j = 0; j < m; ++j) bias[j] = (float)((int)(j % 31U) - 11) * 0.125f;
    }
    CHECK_OK(velri_graph_add_op(g, &quant, dev, nullptr), "add resident quantization");
    CHECK_OK(velri_graph_add_op(g, &linear, dev, nullptr), "add adjacent W8A8 projection");
    if (mode != NO_RESIDUAL) {
        velri_view_id accumulator = mode == ADD_INTO_INPUT
            ? add_view_1d(g, x, VELRI_DTYPE_F32, m, guard * sizeof(float))
            : add_view_1d(g, result, VELRI_DTYPE_F32, m, residual_offset * sizeof(float));
        velri_op_desc add = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2, .num_outputs = 1,
            .inputs = {accumulator, add_view_1d(g, result, VELRI_DTYPE_F32, m, y_offset * sizeof(float))},
            .outputs = {accumulator}, .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &add, dev, nullptr), "add W8 projection to residual");
    }
    velri_plan *plan = nullptr;
    velri_status status = velri_plan_prepare(ctx, g, nullptr, &plan);
    if (status == VELRI_ERR_UNSUPPORTED) {
        velri_graph_destroy(g);
        return;
    }
    CHECK_OK(status, "prepare adjacent quantization and GEMV");
    int8_t *weights = xcalloc(m * w_stride, sizeof(*weights));
    uint64_t rng = 0x735411U;
    velri_test_fill_dtype(VELRI_DTYPE_I8, weights, m * w_stride, &rng, 1.0f);
    float scales[m];
    for (size_t c = 0; c < m; ++c) scales[c] = (float)(1U << (c % 4U));
    CHECK_OK(velri_plan_bind_weight_host(plan, w, weights, m * w_stride), "quantized GEMV weights");
    CHECK_OK(velri_plan_bind_weight_host(plan, ws, scales, sizeof(scales)), "quantized GEMV weight scales");
    if (mode == ADD_WITH_BIAS)
        CHECK_OK(velri_plan_bind_weight_host(plan, bias_id, bias, sizeof(bias)), "projection bias");
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "quantized GEMV slot");
    float *input = xcalloc(k, sizeof(*input));
    int8_t *quantized = xcalloc(q_bytes, 1), *expected_q = xcalloc(q_bytes, 1);
    float output[result_count], expected[result_count];
    float *expected_input = xcalloc(k, sizeof(*input));
    CHECK_OK(velri_slot_bind_host(slot, x, input, k * sizeof(*input)), "bind resident row");
    CHECK_OK(velri_slot_bind_host(slot, q, quantized, q_bytes), "bind guarded I8 output");
    CHECK_OK(velri_slot_bind_host(slot, result, output, sizeof(output)), "bind guarded F32 outputs");

    const float amplitudes[] = {0.125f, FLT_MIN, 0.0f};
    for (size_t i = 0; i < sizeof(amplitudes) / sizeof(amplitudes[0]); ++i) {
        for (size_t j = 0; j < k; ++j) input[j] = (float)((int)(j * 37U % 255U) - 127) * amplitudes[i];
        memset(quantized, 0x5a, q_bytes);
        memcpy(expected_q, quantized, q_bytes);
        memcpy(expected_input, input, k * sizeof(*input));
        for (size_t j = 0; j < result_count; ++j) output[j] = -12345.0f;
        memcpy(expected, output, sizeof(expected));
        ref_quantize_row_f32_i8(1, k, input, k, expected_q + guard, k, expected + guard);
        ref_linear_run(&desc, 1, m, k, expected_q + guard, k, expected + guard,
                       weights, w_stride, scales, mode == ADD_WITH_BIAS ? bias : nullptr,
                       expected + y_offset, m);
        if (mode != NO_RESIDUAL) {
            float *acc = mode == ADD_INTO_INPUT ? expected_input + guard : expected + residual_offset;
            for (size_t j = 0; j < m; ++j) acc[j] += expected[y_offset + j];
        }

        CHECK_OK(velri_slot_sync_state_from_host(slot, x), "upload quantization input");
        CHECK_OK(velri_slot_sync_state_from_host(slot, q), "upload I8 guards");
        CHECK_OK(velri_slot_sync_state_from_host(slot, result), "upload F32 guards");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "quantize and project on device");
        CHECK_OK(velri_slot_sync_state_to_host(slot, q), "read quantized bytes");
        CHECK_OK(velri_slot_sync_state_to_host(slot, result), "read row scale and projection");
        CHECK(memcmp(quantized, expected_q, q_bytes) == 0, "quantized bytes and guards");
        CHECK(memcmp(output, expected, sizeof(output)) == 0, "row scale, projection, residual and guards");
        CHECK_OK(velri_slot_sync_state_to_host(slot, x), "read overlapping residual or unmodified input");
        CHECK(memcmp(input, expected_input, k * sizeof(*input)) == 0, "input and partial residual alias");
    }
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    free(expected_input);
    free(expected_q);
    free(quantized);
    free(input);
    free(weights);
}

/* Check every externally readable projection, including the unclamped up branch,
 * the V branch without rotation, and a nonzero RoPE position at replay. */
static void verify_w8_projection_outputs(velri_context *ctx, velri_device_id dev, bool gated,
                                         float clamp) {
    enum { depth = 80, head = 6, table = head, max_rows = 19 };
    const velri_dtype f32 = VELRI_DTYPE_F32, i8 = VELRI_DTYPE_I8;
    const velri_linear_desc desc = velri_desc_w8a8_f32();
    const size_t rows[3] = {gated ? max_rows : 3 * head, gated ? max_rows : head, head};
    const size_t count = gated ? 2U : 3U;
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "W8 projection graph");
    velri_storage_id x = add_store(g, VELRI_STORAGE_INPUT, i8, depth, dev);
    velri_storage_id xs = add_store(g, VELRI_STORAGE_WEIGHT, f32, 1, dev);
    velri_view_id xv = add_view_2d_strided(g, x, i8, 1, depth, depth);
    velri_view_id xsv = add_view_1d(g, xs, f32, 1, 0);
    velri_storage_id w[3], ws[3], y[3], cos_id = 0, sin_id = 0;
    velri_view_id yv[3];
    for (size_t j = 0; j < count; ++j) {
        w[j] = add_store(g, VELRI_STORAGE_WEIGHT, i8, rows[j] * depth, dev);
        ws[j] = add_store(g, VELRI_STORAGE_WEIGHT, f32, rows[j], dev);
        y[j] = add_store(g, VELRI_STORAGE_OUTPUT, f32, rows[j], dev);
        yv[j] = add_view_2d_strided(g, y[j], f32, 1, rows[j], rows[j]);
        velri_op_desc op = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 5, .num_outputs = 1,
            .inputs = {xv, add_view_2d_strided(g, w[j], i8, rows[j], depth, depth),
                       VELRI_INVALID_ID, xsv, add_view_1d(g, ws[j], f32, rows[j], 0)},
            .outputs = {yv[j]}, .attr.linear.desc = desc,
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add W8 projection");
    }
    if (gated) {
        velri_op_desc act = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1, .num_outputs = 1,
                             .inputs = {yv[0]}, .outputs = {yv[0]},
                             .attr.activation = {.kind = VELRI_ACT_SILU, .clamp_limit = clamp}};
        CHECK_OK(velri_graph_add_op(g, &act, dev, nullptr), "in-place gated silu");
        velri_view_id up_v = yv[1];
        if (clamp > 0.0f) {
            velri_storage_id uc = add_store(g, VELRI_STORAGE_SCRATCH, f32, rows[1], dev);
            up_v = add_view_2d_strided(g, uc, f32, 1, rows[1], rows[1]);
            velri_op_desc uact = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1, .num_outputs = 1,
                                  .inputs = {yv[1]}, .outputs = {up_v},
                                  .attr.activation = {.kind = VELRI_ACT_IDENTITY, .clamp_limit = clamp}};
            CHECK_OK(velri_graph_add_op(g, &uact, dev, nullptr), "clamped up scratch");
        }
        velri_op_desc mul = {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2, .num_outputs = 1,
                             .inputs = {yv[0], up_v}, .outputs = {yv[0]}};
        CHECK_OK(velri_graph_add_op(g, &mul, dev, nullptr), "in-place gated mul");
    } else {
        cos_id = add_store(g, VELRI_STORAGE_WEIGHT, f32, table, dev);
        sin_id = add_store(g, VELRI_STORAGE_WEIGHT, f32, table, dev);
        velri_view_id c = add_view_1d(g, cos_id, f32, table, 0), s = add_view_1d(g, sin_id, f32, table, 0);
        for (size_t j = 0; j < 2; ++j) {
            velri_view_id v = add_view_3d_strided(g, y[j], f32, 1, rows[j] / head, head, rows[j], head);
            velri_op_desc op = {.kind = VELRI_OP_ROPE, .num_inputs = 3, .num_outputs = 1,
                                .inputs = {v, c, s}, .outputs = {v},
                                .attr.rope = {.rotary_dim = head, .mode = VELRI_ROPE_HALF}};
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "rotate Q or K in place");
        }
    }
    velri_plan *plan = nullptr;
    velri_status st = velri_plan_prepare(ctx, g, nullptr, &plan);
    if (st == VELRI_ERR_UNSUPPORTED) {
        velri_graph_destroy(g);
        return;
    }
    CHECK_OK(st, "prepare W8 projection graph");
    int8_t q[depth], weights[3][max_rows * depth];
    float xscale = 0.125f, scales[3][max_rows], actual[3][max_rows], raw[3][max_rows];
    float projected[3][max_rows], c[table] = {1, 1, 1, 0, 1, 0}, s[table] = {0, 0, 0, -1, 0, 1};
    for (size_t i = 0; i < depth; ++i) q[i] = (int8_t)((int)(i % 17U) - 8);
    CHECK_OK(velri_plan_bind_weight_host(plan, xs, &xscale, sizeof(xscale)), "bind W8 input scale");
    if (!gated) {
        CHECK_OK(velri_plan_bind_weight_host(plan, cos_id, c, sizeof(c)), "bind cosine");
        CHECK_OK(velri_plan_bind_weight_host(plan, sin_id, s, sizeof(s)), "bind sine");
    }
    for (size_t j = 0; j < count; ++j) {
        for (size_t i = 0; i < rows[j] * depth; ++i)
            weights[j][i] = (int8_t)((int)((i + 7U * j) % 23U) - 11);
        for (size_t i = 0; i < rows[j]; ++i) scales[j][i] = (float)(i + j + 1U) * 0.0625f;
        CHECK_OK(velri_plan_bind_weight_host(plan, w[j], weights[j], rows[j] * depth), "bind W8 matrix");
        CHECK_OK(velri_plan_bind_weight_host(plan, ws[j], scales[j], rows[j] * sizeof(float)), "bind row scales");
        ref_linear_run(&desc, 1, rows[j], depth, q, depth, &xscale, weights[j], depth, scales[j],
                       nullptr, raw[j], rows[j]);
        memcpy(projected[j], raw[j], rows[j] * sizeof(float));
    }
    if (gated) ref_gated_mlp_f32(VELRI_ACT_SILU, rows[0], clamp, raw[0], raw[1], projected[0]);
    else for (size_t j = 0; j < 2; ++j)
        ref_rope(f32, 1, rows[j] / head, head, head, 1, raw[j], rows[j], head, c, s,
                 projected[j], rows[j], head, VELRI_ROPE_HALF);
    velri_slot *slot = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot), "create W8 projection slot");
    CHECK_OK(velri_slot_bind_host(slot, x, q, sizeof(q)), "bind W8 activation");
    for (size_t j = 0; j < count; ++j)
        CHECK_OK(velri_slot_bind_host(slot, y[j], actual[j], rows[j] * sizeof(float)), "bind W8 output");
    const velri_step_params step = {.has_seq_len = true, .seq_len_override = 1,
                                    .has_pos_offset = true, .pos_offset_override = 1};
    CHECK_OK(velri_slot_run(slot, &step, nullptr), "run W8 projection group");
    const double tol = (gated && clamp == 0.0f) ? 2e-3 : 1e-5;
    for (size_t j = 0; j < count; ++j)
        CHECK(velri_test_max_abs_diff_2d(f32, projected[j], actual[j], 1, rows[j], rows[j]) < tol,
              "public W8 projection output");
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
}

static void verify_all_ops_on_device(velri_context *ctx, velri_device_id dev, const char *tag,
                                     bool is_gpu) {
    if (is_gpu) {
        verify_dynamic_prompt_linear(ctx, dev);
        verify_rms_quantize_outputs(ctx, dev, false);
        verify_rms_quantize_outputs(ctx, dev, true);
        verify_quantized_gemv_outputs(ctx, dev, 768U, NO_RESIDUAL);
        verify_quantized_gemv_outputs(ctx, dev, 1040U, NO_RESIDUAL);
        verify_quantized_gemv_outputs(ctx, dev, 768U, ADD_RESIDUAL);
        verify_quantized_gemv_outputs(ctx, dev, 2080U, ADD_RESIDUAL);
        verify_quantized_gemv_outputs(ctx, dev, 768U, ADD_WITH_BIAS);
        verify_quantized_gemv_outputs(ctx, dev, 768U, ADD_INTO_INPUT);
        verify_linear_one(ctx, dev, tag, "dynamic W8A8 short tile", velri_desc_w8a8_f32(),
                          65U, 96U, 384U, 16U, 32U, 3U, true, 2e-4, LINEAR_DYNAMIC_W8A8);
        verify_linear_one(ctx, dev, tag, "dynamic W8A8 odd strides", velri_desc_w8a8_f32(),
                          65U, 95U, 383U, 2U, 4U, 3U, true, 2e-4, LINEAR_DYNAMIC_W8A8);
        verify_linear_one(ctx, dev, tag, "mixed GEMM 64 rows", velri_desc_f32(),
                          64U, 81U, 37U, 3U, 4U, 2U, false, 3e-5, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "mixed GEMM 65 rows + bias", velri_desc_f32(),
                          65U, 97U, 49U, 2U, 5U, 3U, true, 3e-5, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "F32xF16W CoopMat 64x64 odd + bias", velri_desc_f32x_f16w(),
                          65U, 97U, 49U, 2U, 5U, 3U, true, 5e-3, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "F32xF16W CoopMat 64x128 aligned", velri_desc_f32x_f16w(),
                          128U, 512U, 128U, 0U, 0U, 0U, false, 5e-3, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "F32xBF16W CoopMat 64x64 odd + bias", velri_desc_f32x_bf16w(),
                          65U, 97U, 49U, 2U, 5U, 3U, true, 2e-2, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "F32xBF16W CoopMat 64x128 aligned", velri_desc_f32x_bf16w(),
                          128U, 512U, 128U, 0U, 0U, 0U, false, 2e-2, LINEAR_F16_MATMUL);
        verify_linear_one(ctx, dev, tag, "odd short prompt", velri_desc_f32(),
                          7, 71, 99, 1, 1, 3, true, 2e-4, LINEAR_RANDOM);
        verify_linear_one(ctx, dev, tag, "odd prompt projection", velri_desc_f32(),
                          35, 71, 99, 1, 1, 3, true, 2e-4, LINEAR_RANDOM);
        verify_w8_projection_outputs(ctx, dev, false, 0.0f);
        verify_w8_projection_outputs(ctx, dev, true, 0.0f);
        verify_w8_projection_outputs(ctx, dev, true, 1.5f);
        verify_rms_gated_outputs(ctx, dev, false, 0.0f);
        verify_rms_gated_outputs(ctx, dev, true, 0.0f);
        verify_rms_gated_outputs(ctx, dev, false, 1.5f);
        verify_rms_gated_outputs(ctx, dev, true, 1.5f);
        verify_gemv_residual_outputs(ctx, dev, false);
        verify_gemv_residual_outputs(ctx, dev, true);
    } else {
        verify_linear_one(ctx, dev, tag, "W8A8 GEMV signed overflow", velri_desc_w8a8_f32(),
                          1U, 9U, 132105U, 2U, 4U, 5U, false, 0.0, LINEAR_W8A8_EXTREMES);
        verify_linear_one(ctx, dev, tag, "W8A8 GEMM signed overflow", velri_desc_w8a8_f32(),
                          7U, 5U, 132106U, 1U, 5U, 7U, true, 0.0, LINEAR_W8A8_EXTREMES);
        verify_linear_one(ctx, dev, tag, "W8A8 multi-panel GEMM", velri_desc_w8a8_f32(),
                          29U, 259U, 2051U, 2U, 6U, 3U, true, 0.0, LINEAR_W8A8_EXTREMES);
        verify_linear_one(ctx, dev, tag, "W8A8 strided GEMM tails", velri_desc_w8a8_f32(),
                          127U, 131U, 516U, 3U, 5U, 7U, true, 0.0, LINEAR_W8A8_EXTREMES);
        verify_linear_one(ctx, dev, tag, "W8A8 multi-block GEMM", velri_desc_w8a8_f32(),
                          281U, 1051U, 68U, 3U, 5U, 7U, false, 0.0, LINEAR_W8A8_EXTREMES);
    }
    /* 1. Linear: all dtypes (incl. FP64 on CPU) + GEMV + GEMM + Split-K + CoopMat 64/128 */
    struct {
        size_t rows, m, k, xp, wp, yp;
    } cpu_shapes[] = {
        {1U, 67U, 131U, 5U, 7U, 3U},
        {2U, 67U, 131U, 0U, 0U, 0U},
        {7U, 67U, 131U, 5U, 7U, 3U},
        {13U, 67U, 131U, 5U, 7U, 3U},
    };
    struct {
        size_t rows, m, k, xp, wp, yp;
    } gpu_shapes[] = {
        {1U, 64U, 128U, 0U, 0U, 0U},
        {1U, 67U, 131U, 5U, 7U, 3U},
        {2U, 67U, 131U, 0U, 0U, 0U},
        {128U, 128U, 64U, 0U, 0U, 0U},
        {140U, 145U, 131U, 5U, 7U, 3U},
        {64U, 512U, 1024U, 0U, 0U, 0U},
        {67U, 259U, 1031U, 3U, 5U, 2U},
        {1280U, 1920U, 96U, 0U, 0U, 0U},
    };
    size_t nshapes = is_gpu ? (sizeof(gpu_shapes) / sizeof(gpu_shapes[0]))
                            : (sizeof(cpu_shapes) / sizeof(cpu_shapes[0]));

    for (size_t si = 0U; si < nshapes; ++si) {
        size_t rows = is_gpu ? gpu_shapes[si].rows : cpu_shapes[si].rows;
        size_t m = is_gpu ? gpu_shapes[si].m : cpu_shapes[si].m;
        size_t k = is_gpu ? gpu_shapes[si].k : cpu_shapes[si].k;
        size_t xp = is_gpu ? gpu_shapes[si].xp : cpu_shapes[si].xp;
        size_t wp = is_gpu ? gpu_shapes[si].wp : cpu_shapes[si].wp;
        size_t yp = is_gpu ? gpu_shapes[si].yp : cpu_shapes[si].yp;
        for (int b = 0; b <= 1; ++b) {
            verify_linear_one(ctx, dev, tag, "linear_f32", velri_desc_f32(), rows, m, k, xp, wp, yp,
                              b != 0, 2e-4, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_f64", velri_desc_f64(), rows, m, k, xp, wp, yp,
                              b != 0, 1e-11, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_f16", velri_desc_f16(VELRI_DTYPE_F32), rows, m,
                              k, xp, wp, yp, b != 0, 2e-3, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_bf16", velri_desc_bf16(VELRI_DTYPE_F32), rows,
                              m, k, xp, wp, yp, b != 0, 2e-3, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_f32x_f16w", velri_desc_f32x_f16w(), rows, m,
                              k, xp, wp, yp, b != 0, 2e-4, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_f32x_bf16w", velri_desc_f32x_bf16w(), rows, m,
                              k, xp, wp, yp, b != 0, 2e-4, LINEAR_RANDOM);
            verify_linear_one(ctx, dev, tag, "linear_w8a8", velri_desc_w8a8_f32(), rows, m, k, xp,
                              wp, yp, b != 0, 2e-4, LINEAR_RANDOM);
        }
    }

    /* 2. RMSNorm (F32, BF16, F16; aligned 4096 & odd 131; unit_offset 0/1; weight on/off) */
    const velri_dtype ndts[3] = {VELRI_DTYPE_F32, VELRI_DTYPE_BF16, VELRI_DTYPE_F16};
    const double ntols[3] = {3e-5, 2e-2, 4e-3};
    const size_t ndims[2] = {131U, 4096U};
    const size_t nstrs[2] = {137U, 4096U};
    for (int di = 0; di < 3; ++di) {
        velri_dtype dt = ndts[di];
        size_t eb = velri_dtype_bytes(dt);
        for (int ci = 0; ci < 2; ++ci) {
            size_t rows = 5U, dim = ndims[ci], st = nstrs[ci];
            void *hx = xcalloc(rows * st, eb), *hw = xcalloc(dim, eb);
            void *hy_ref = xcalloc(rows * st, eb), *hy = xcalloc(rows * st, eb);
            uint64_t rng = 0x11110001ULL + (uint64_t)di * 17U + (uint64_t)ci;
            velri_test_fill_dtype(dt, hx, rows * st, &rng, 2.0f);
            velri_test_fill_dtype(dt, hw, dim, &rng, 1.5f);
            for (int uo = 0; uo <= 1; ++uo) {
                for (int has_w = 0; has_w <= 1; ++has_w) {
                    velri_graph *g = nullptr;
                    CHECK_OK(velri_graph_create(&g), "rmsnorm g");
                    velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, dt, rows * st, dev);
                    velri_storage_id sw = has_w ? add_store(g, VELRI_STORAGE_WEIGHT, dt, dim, dev) : 0U;
                    velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, dt, rows * st, dev);
                    velri_op_desc op = {
                        .kind = VELRI_OP_RMSNORM,
                        .num_inputs = has_w ? 2U : 1U,
                        .num_outputs = 1U,
                        .inputs = {add_view_2d_strided(g, sx, dt, rows, dim, st),
                                   has_w ? add_view_1d(g, sw, dt, dim, 0U) : VELRI_INVALID_ID},
                        .outputs = {add_view_2d_strided(g, sy, dt, rows, dim, st)},
                        .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = (uo != 0)},
                    };
                    CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add rmsnorm");
                    velri_plan *plan = nullptr;
                    velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
                    if (pst == VELRI_ERR_UNSUPPORTED) {
                        velri_graph_destroy(g);
                        continue;
                    }
                    CHECK_OK(pst, "prep rmsnorm");
                    if (has_w) CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, dim * eb), "w");
                    velri_slot *slot = nullptr;
                    CHECK_OK(velri_slot_create(plan, &slot), "slot");
                    CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * st * eb), "x");
                    CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * st * eb), "y");
                    CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run rmsnorm");
                    ref_rmsnorm(dt, dt, rows, dim, 1e-5f, uo != 0, hx, st, has_w ? hw : nullptr,
                                hy_ref, st);
                    double err = velri_test_max_abs_diff_2d(dt, hy_ref, hy, rows, dim, st);
                    CHECK(err <= ntols[di], "rmsnorm accuracy");
                    velri_slot_destroy(slot);
                    velri_plan_destroy(plan);
                    velri_graph_destroy(g);
                }
            }
            free(hx); free(hw); free(hy_ref); free(hy);
        }
    }

    /* 3. Add + RMSNorm (verifies both updated STATE residual + output y, incl. backend fusion) */
    for (int ci = 0; ci < 2; ++ci) {
        size_t rows = 5U, dim = ndims[ci], st = nstrs[ci];
        float *hr = (float *)xcalloc(rows * st, sizeof(float));
        float *hr_ref = (float *)xcalloc(rows * st, sizeof(float));
        float *hx = (float *)xcalloc(rows * st, sizeof(float));
        float *hw = (float *)xcalloc(dim, sizeof(float));
        float *hy_ref = (float *)xcalloc(rows * st, sizeof(float));
        float *hy = (float *)xcalloc(rows * st, sizeof(float));
        uint64_t rng = 0xFA001122ULL + (uint64_t)ci;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hr, rows * st, &rng, 2.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * st, &rng, 2.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hw, dim, &rng, 1.5f);
        memcpy(hr_ref, hr, rows * st * sizeof(float));
        ref_fused_add_rmsnorm_f32(rows, dim, 1e-5f, ci == 1, hr_ref, st, hx, st, hw, hy_ref, st);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "far g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim, dev);
        velri_storage_id sr = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, rows * st, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_view_id vr_1d = add_view_1d(g, sr, VELRI_DTYPE_F32, rows * st, 0U);
        velri_view_id vx_1d = add_view_1d(g, sx, VELRI_DTYPE_F32, rows * st, 0U);
        velri_op_desc add_op = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {vr_1d, vx_1d}, .outputs = {vr_1d},
            .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
        };
        velri_op_desc rms_op = {
            .kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sr, VELRI_DTYPE_F32, rows, dim, st),
                       add_view_1d(g, sw, VELRI_DTYPE_F32, dim, 0U)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, dim, st)},
            .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = (ci == 1)},
        };
        CHECK_OK(velri_graph_add_op(g, &add_op, dev, nullptr), "add res");
        CHECK_OK(velri_graph_add_op(g, &rms_op, dev, nullptr), "add rms");
        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep far");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, dim * sizeof(float)), "bind w");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * st * sizeof(float)), "x");
        CHECK_OK(velri_slot_bind_host(slot, sr, hr, rows * st * sizeof(float)), "r");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * st * sizeof(float)), "y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run far");
        CHECK_OK(velri_slot_sync_state_to_host(slot, sr), "sync state r");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hr_ref, hr, rows, dim, st) <= 1e-5, "far res");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, dim, st) <= 1e-4, "far y");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hr); free(hr_ref); free(hx); free(hw); free(hy_ref); free(hy);
    }

    /* 4. LayerNorm (aligned 4096 & odd 131; weight + bias) */
    for (int ci = 0; ci < 2; ++ci) {
        size_t rows = 5U, dim = ndims[ci], st = nstrs[ci];
        float *hx = (float *)xcalloc(rows * st, sizeof(float));
        float *hw = (float *)xcalloc(dim, sizeof(float));
        float *hb = (float *)xcalloc(dim, sizeof(float));
        float *hy_ref = (float *)xcalloc(rows * st, sizeof(float));
        float *hy = (float *)xcalloc(rows * st, sizeof(float));
        uint64_t rng = 0x1A7E0001ULL + (uint64_t)ci;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * st, &rng, 3.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hw, dim, &rng, 1.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hb, dim, &rng, 0.5f);
        ref_layernorm_f32(rows, dim, 1e-5f, hx, st, hw, hb, hy_ref, st);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "ln g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim, dev);
        velri_storage_id sb = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_LAYERNORM,
            .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, dim, st),
                       add_view_1d(g, sw, VELRI_DTYPE_F32, dim, 0U),
                       add_view_1d(g, sb, VELRI_DTYPE_F32, dim, 0U)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, dim, st)},
            .attr.layernorm = {.eps = 1e-5f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add ln");
        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep ln");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, dim * sizeof(float)), "w");
        CHECK_OK(velri_plan_bind_weight_host(plan, sb, hb, dim * sizeof(float)), "b");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * st * sizeof(float)), "x");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * st * sizeof(float)), "y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run ln");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, dim, st) <= 1e-4, "ln");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hw); free(hb); free(hy_ref); free(hy);
    }

    /* 5. RoPE (F32 & BF16, HALF & INTERLEAVED, partial & aligned fast-path + pos_offset_override) */
    const velri_dtype rdts[2] = {VELRI_DTYPE_F32, VELRI_DTYPE_BF16};
    const double rtols[2] = {2e-5, 2e-2};
    for (int di = 0; di < 2; ++di) {
        velri_dtype dt = rdts[di];
        size_t eb = velri_dtype_bytes(dt);
        for (int fast = 0; fast <= 1; ++fast) {
            size_t nt = fast ? 9U : 7U, nh = fast ? 8U : 5U;
            size_t hd = fast ? 128U : 72U, rd = fast ? 128U : 48U;
            size_t po_plan = 2U, po_run = 5U;
            size_t hsx = fast ? hd : (hd + 4U), tsx = fast ? (nh * hd) : (nh * hsx + 3U);
            size_t hsy = fast ? hd : (hd + 2U), tsy = fast ? (nh * hd) : (nh * hsy + 5U);
            size_t tbl_len = (po_run + nt) * (rd / 2U);

            void *hx = xcalloc(nt * tsx, eb), *hy_ref = xcalloc(nt * tsy, eb), *hy = xcalloc(nt * tsy, eb);
            float *hcos = (float *)xcalloc(tbl_len, sizeof(float));
            float *hsin = (float *)xcalloc(tbl_len, sizeof(float));
            uint64_t rng = 0x22220001ULL + (uint64_t)di * 31U + (uint64_t)fast;
            velri_test_fill_dtype(dt, hx, nt * tsx, &rng, 2.0f);
            for (size_t i = 0; i < tbl_len; ++i) {
                float ang = velri_test_rand_f32(&rng, -3.14f, 3.14f);
                hcos[i] = cosf(ang);
                hsin[i] = sinf(ang);
            }

            for (int m = 0; m <= (fast ? 0 : 1); ++m) {
                velri_rope_mode mode = m ? VELRI_ROPE_INTERLEAVED : VELRI_ROPE_HALF;
                velri_graph *g = nullptr;
                CHECK_OK(velri_graph_create(&g), "rope g");
                velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, dt, nt * tsx, dev);
                velri_storage_id sc = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, tbl_len, dev);
                velri_storage_id ss = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, tbl_len, dev);
                velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, dt, nt * tsy, dev);
                velri_op_desc op = {
                    .kind = VELRI_OP_ROPE,
                    .num_inputs = 3U, .num_outputs = 1U,
                    .inputs = {add_view_3d_strided(g, sx, dt, nt, nh, hd, tsx, hsx),
                               add_view_1d(g, sc, VELRI_DTYPE_F32, tbl_len, 0U),
                               add_view_1d(g, ss, VELRI_DTYPE_F32, tbl_len, 0U)},
                    .outputs = {add_view_3d_strided(g, sy, dt, nt, nh, hd, tsy, hsy)},
                    .attr.rope = {.rotary_dim = rd, .pos_offset = po_plan, .mode = mode},
                };
                CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add rope");
                velri_plan *plan = nullptr;
                velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
                if (pst == VELRI_ERR_UNSUPPORTED) {
                    velri_graph_destroy(g);
                    continue;
                }
                CHECK_OK(pst, "prep rope");
                CHECK_OK(velri_plan_bind_weight_host(plan, sc, hcos, tbl_len * sizeof(float)), "cos");
                CHECK_OK(velri_plan_bind_weight_host(plan, ss, hsin, tbl_len * sizeof(float)), "sin");
                velri_slot *slot = nullptr;
                CHECK_OK(velri_slot_create(plan, &slot), "slot");
                CHECK_OK(velri_slot_bind_host(slot, sx, hx, nt * tsx * eb), "x");
                CHECK_OK(velri_slot_bind_host(slot, sy, hy, nt * tsy * eb), "y");
                velri_step_params sp = {.pos_offset_override = po_run, .has_pos_offset = true};
                CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run rope");
                ref_rope(dt, nt, nh, hd, rd, po_run, hx, tsx, hsx, hcos, hsin, hy_ref, tsy, hsy, mode);
                for (size_t t = 0; t < nt; ++t)
                    for (size_t h = 0; h < nh; ++h)
                        for (size_t d = 0; d < hd; ++d) {
                            size_t off = t * tsy + h * hsy + d;
                            double diff = fabs(velri_test_load_f64(dt, hy_ref, off) -
                                               velri_test_load_f64(dt, hy, off));
                            CHECK(diff <= rtols[di], "rope accuracy");
                        }
                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
            }
            free(hx); free(hy_ref); free(hy); free(hcos); free(hsin);
        }
    }

    /* 6-9. Elementwise ops (Activations + -inf edge [A17], GatedMLP, VecAxpby, VecMul)
     *      with BOTH 16B-aligned offset 0 AND 4B-aligned non-16B subview offset 4 [A5]! */
    for (int sub = 0; sub <= 1; ++sub) {
        size_t n = 1031U;
        size_t elem_off = sub ? 1U : 0U; /* byte_offset = 4 when sub == 1 (tests A5!) */
        size_t alloc_n = n + elem_off;
        float *ha = (float *)xcalloc(alloc_n, sizeof(float));
        float *hb = (float *)xcalloc(alloc_n, sizeof(float));
        float *hy_ref = (float *)xcalloc(n, sizeof(float));
        float *hy = (float *)xcalloc(alloc_n, sizeof(float));
        uint64_t rng = 0x67670001ULL + (uint64_t)sub;
        velri_test_fill_dtype(VELRI_DTYPE_F32, ha + elem_off, n, &rng, 4.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hb + elem_off, n, &rng, 2.0f);
        /* A17 extreme inputs: -inf, -1e38f, -100.0f, 0.0f */
        ha[elem_off + 0U] = -INFINITY;
        ha[elem_off + 1U] = -1e38f;
        ha[elem_off + 2U] = -100.0f;
        ha[elem_off + 3U] = 0.0f;

        const velri_act_kind ak[3] = {VELRI_ACT_SILU, VELRI_ACT_GELU_TANH, VELRI_ACT_RELU2};
        for (int ki = 0; ki < 3; ++ki) {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "act g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view_1d(g, sx, VELRI_DTYPE_F32, n, elem_off * sizeof(float))},
                .outputs = {add_view_1d(g, sy, VELRI_DTYPE_F32, n, elem_off * sizeof(float))},
                .attr.activation = {.kind = ak[ki]},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add act");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep act");
            CHECK_OK(velri_slot_create(plan, &slot), "slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, ha, alloc_n * sizeof(float)), "x");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, alloc_n * sizeof(float)), "y");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run act");
            ref_activation_f32(ak[ki], n, ha + elem_off, hy_ref);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy + elem_off, 1U, n, n) <= 5e-4,
                  "activation + A5/A17");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        /* Restore finite inputs for Gated Act (pure MatOps + backend fusion), VecAxpby, VecMul */
        velri_test_fill_dtype(VELRI_DTYPE_F32, ha + elem_off, 4U, &rng, 4.0f);
        for (int gi = 0; gi < 4; ++gi) {
            velri_act_kind gact = (gi < 2) ? VELRI_ACT_SILU : VELRI_ACT_GELU_TANH;
            float clamp = (gi & 1) ? 1.5f : 0.0f;
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "gated g");
            velri_storage_id s0 = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_storage_id s1 = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_view_id v0 = add_view_1d(g, s0, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
            velri_view_id v1 = add_view_1d(g, s1, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
            velri_view_id vy = add_view_1d(g, sy, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
            velri_op_desc op_g = {
                .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {v0}, .outputs = {vy},
                .attr.activation = {.kind = gact, .clamp_limit = clamp},
            };
            CHECK_OK(velri_graph_add_op(g, &op_g, dev, nullptr), "add act gate");
            velri_view_id v_up = v1;
            if (clamp > 0.0f) {
                velri_storage_id su = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, alloc_n, dev);
                v_up = add_view_1d(g, su, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                velri_op_desc op_u = {
                    .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                    .inputs = {v1}, .outputs = {v_up},
                    .attr.activation = {.kind = VELRI_ACT_IDENTITY, .clamp_limit = clamp},
                };
                CHECK_OK(velri_graph_add_op(g, &op_u, dev, nullptr), "add act up clamp");
            }
            velri_op_desc op_m = {
                .kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {vy, v_up}, .outputs = {vy},
            };
            CHECK_OK(velri_graph_add_op(g, &op_m, dev, nullptr), "add gated mul");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep gated");
            CHECK_OK(velri_slot_create(plan, &slot), "slot");
            CHECK_OK(velri_slot_bind_host(slot, s0, ha, alloc_n * sizeof(float)), "g");
            CHECK_OK(velri_slot_bind_host(slot, s1, hb, alloc_n * sizeof(float)), "u");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, alloc_n * sizeof(float)), "y");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run gated");
            ref_gated_mlp_f32(gact, n, clamp, ha + elem_off, hb + elem_off, hy_ref);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy + elem_off, 1U, n, n) <= 5e-4,
                  "gated_mlp");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        /* VecAxpby (beta != 0 and beta == 0) + VecMul */
        for (int mode = 0; mode < 3; ++mode) {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "vec g");
            velri_storage_id s0 = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_storage_id s1 = (mode != 1) ? add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, alloc_n, dev) : 0U;
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, alloc_n, dev);
            velri_op_desc op = {0};
            if (mode == 0) {
                op.kind = VELRI_OP_VEC_AXPBY;
                op.num_inputs = 2U; op.num_outputs = 1U;
                op.inputs[0] = add_view_1d(g, s0, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.inputs[1] = add_view_1d(g, s1, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.outputs[0] = add_view_1d(g, sy, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.attr.axpby.alpha = 1.35f; op.attr.axpby.beta = -0.75f;
                ref_vec_axpby_f32(n, 1.35f, ha + elem_off, -0.75f, hb + elem_off, hy_ref);
            } else if (mode == 1) {
                op.kind = VELRI_OP_VEC_AXPBY;
                op.num_inputs = 1U; op.num_outputs = 1U;
                op.inputs[0] = add_view_1d(g, s0, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.outputs[0] = add_view_1d(g, sy, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.attr.axpby.alpha = 2.25f; op.attr.axpby.beta = 0.0f;
                ref_vec_axpby_f32(n, 2.25f, ha + elem_off, 0.0f, nullptr, hy_ref);
            } else {
                op.kind = VELRI_OP_VEC_MUL;
                op.num_inputs = 2U; op.num_outputs = 1U;
                op.inputs[0] = add_view_1d(g, s0, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.inputs[1] = add_view_1d(g, s1, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                op.outputs[0] = add_view_1d(g, sy, VELRI_DTYPE_F32, n, elem_off * sizeof(float));
                ref_vec_mul_f32(n, ha + elem_off, hb + elem_off, hy_ref);
            }
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add vec");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep vec");
            CHECK_OK(velri_slot_create(plan, &slot), "slot");
            CHECK_OK(velri_slot_bind_host(slot, s0, ha, alloc_n * sizeof(float)), "a");
            if (mode != 1) CHECK_OK(velri_slot_bind_host(slot, s1, hb, alloc_n * sizeof(float)), "b");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, alloc_n * sizeof(float)), "y");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run vec");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy + elem_off, 1U, n, n) <= 1e-5,
                  "vec_axpby/mul");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
        free(ha); free(hb); free(hy_ref); free(hy);
    }

    /* 10. Softmax (wide range, odd & aligned 4096, plus all-(-inf) row [A17]) */
    for (int ci = 0; ci < 2; ++ci) {
        size_t rows = 5U, cols = ndims[ci], st = nstrs[ci];
        float *hx = (float *)xcalloc(rows * st, sizeof(float));
        float *hy_ref = (float *)xcalloc(rows * st, sizeof(float));
        float *hy = (float *)xcalloc(rows * st, sizeof(float));
        uint64_t rng = 0x44440001ULL + (uint64_t)ci;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * st, &rng, 20.0f);
        /* Row 2: all -INFINITY -> exact 0.0f; Row 3: causal mask half -INFINITY [A17] */
        for (size_t c = 0; c < cols; ++c) hx[2U * st + c] = -INFINITY;
        for (size_t c = cols / 2U; c < cols; ++c) hx[3U * st + c] = -INFINITY;
        ref_softmax_f32(rows, cols, hx, st, hy_ref, st);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "sm g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, cols, st)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, cols, st)},
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add sm");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep sm");
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * st * sizeof(float)), "x");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * st * sizeof(float)), "y");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run sm");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, cols, st) <= 1e-4,
              "softmax + A17 -inf row");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hy_ref); free(hy);
    }

    /* 11. FWHT (B in {16,32,64,128,256} x suh in {none, F32, F16}) */
    {
        const size_t bs[5] = {16U, 32U, 64U, 128U, 256U};
        size_t rows = 5U, cols = 512U, xs = 521U, ys = 523U;
        float *hx = (float *)xcalloc(rows * xs, sizeof(float));
        float *hsf = (float *)xcalloc(cols, sizeof(float));
        velri_fp16 *hsh = (velri_fp16 *)xcalloc(cols, sizeof(velri_fp16));
        float *hy_ref = (float *)xcalloc(rows * ys, sizeof(float));
        float *hy = (float *)xcalloc(rows * ys, sizeof(float));
        uint64_t rng = 0xF1170001ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * xs, &rng, 2.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hsf, cols, &rng, 1.5f);
        velri_test_fill_dtype(VELRI_DTYPE_F16, hsh, cols, &rng, 1.5f);
        for (int bi = 0; bi < 5; ++bi) {
            for (int sm = 0; sm < 3; ++sm) {
                velri_dtype sdt = (sm == 2) ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
                velri_graph *g = nullptr;
                CHECK_OK(velri_graph_create(&g), "fwht g");
                velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * xs, dev);
                velri_storage_id ss = (sm > 0) ? add_store(g, VELRI_STORAGE_WEIGHT, sdt, cols, dev) : 0U;
                velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * ys, dev);
                velri_op_desc op = {
                    .kind = VELRI_OP_FWHT, .num_inputs = (sm > 0) ? 2U : 1U, .num_outputs = 1U,
                    .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, cols, xs),
                               (sm > 0) ? add_view_1d(g, ss, sdt, cols, 0U) : VELRI_INVALID_ID},
                    .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, cols, ys)},
                    .attr.fwht = {.block_size = bs[bi], .suh_dtype = sdt},
                };
                CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add fwht");
                velri_plan *plan = nullptr;
                velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
                if (pst == VELRI_ERR_UNSUPPORTED) {
                    velri_graph_destroy(g);
                    continue;
                }
                CHECK_OK(pst, "prep fwht");
                if (sm == 1) CHECK_OK(velri_plan_bind_weight_host(plan, ss, hsf, cols * sizeof(float)), "suh32");
                if (sm == 2) CHECK_OK(velri_plan_bind_weight_host(plan, ss, hsh, cols * sizeof(velri_fp16)), "suh16");
                velri_slot *slot = nullptr;
                CHECK_OK(velri_slot_create(plan, &slot), "slot");
                CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * xs * sizeof(float)), "x");
                CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * ys * sizeof(float)), "y");
                CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run fwht");
                ref_fwht_f32(rows, cols, bs[bi], hx, xs, sdt,
                             (sm == 0) ? nullptr : ((sm == 1) ? (const void *)hsf : (const void *)hsh),
                             hy_ref, ys);
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, cols, ys) <= 5e-4,
                      "fwht accuracy");
                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
            }
        }
        free(hx); free(hsf); free(hsh); free(hy_ref); free(hy);
    }

    /* 12. QuantizeRow F32 -> I8 (odd & 4096, all-zero row + A12 tiny 1e-37f row!) */
    for (int ci = 0; ci < 2; ++ci) {
        size_t rows = 6U, k = ndims[ci], st = nstrs[ci];
        float *hx = (float *)xcalloc(rows * st, sizeof(float));
        int8_t *hq_ref = (int8_t *)xcalloc(rows * st, 1U);
        int8_t *hq = (int8_t *)xcalloc(rows * st, 1U);
        float *hs_ref = (float *)xcalloc(rows, sizeof(float));
        float *hs = (float *)xcalloc(rows, sizeof(float));
        uint64_t rng = 0x89890001ULL + (uint64_t)ci;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * st, &rng, 5.0f);
        memset(hx + 2U * st, 0, k * sizeof(float)); /* all-zero row */
        for (size_t c = 0; c < k; ++c) hx[3U * st + c] = 1e-37f; /* A12 tiny subnormal-adj row */
        ref_quantize_row_f32_i8(rows, k, hx, st, hq_ref, st, hs_ref);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "qrow g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * st, dev);
        velri_storage_id sq = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I8, rows * st, dev);
        velri_storage_id ss = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, st)},
            .outputs = {add_view_2d_strided(g, sq, VELRI_DTYPE_I8, rows, k, st),
                        add_view_1d(g, ss, VELRI_DTYPE_F32, rows, 0U)},
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add qrow");
        velri_plan *plan = nullptr;
        velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
        if (pst == VELRI_ERR_UNSUPPORTED) {
            velri_graph_destroy(g);
            free(hx); free(hq_ref); free(hq); free(hs_ref); free(hs);
            continue;
        }
        CHECK_OK(pst, "prep qrow");
        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * st * sizeof(float)), "x");
        CHECK_OK(velri_slot_bind_host(slot, sq, hq, rows * st), "q");
        CHECK_OK(velri_slot_bind_host(slot, ss, hs, rows * sizeof(float)), "s");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "run qrow");

        for (size_t r = 0; r < rows; ++r) {
            CHECK(isfinite(hs[r]) && hs[r] > 0.0f, "qrow finite positive scale");
            if (r != 3U) {
                CHECK(fabsf(hs_ref[r] - hs[r]) <= 1e-6f, "qrow scale");
                for (size_t c = 0; c < k; ++c) {
                    int diff = abs((int)hq_ref[r * st + c] - (int)hq[r * st + c]);
                    CHECK(diff <= 1, "qrow int8 match");
                }
            }
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hq_ref); free(hq); free(hs_ref); free(hs);
    }

    /* 13. Embedding (F32, F16, BF16 tables -> F32 output; token lookup w/ OOB & negative IDs + positional lookup) */
    {
        const velri_dtype gdts[3] = {VELRI_DTYPE_F32, VELRI_DTYPE_F16, VELRI_DTYPE_BF16};
        size_t vocab = 37U, dim = 69U, max_t = 8U, t_stride = 73U, o_stride = 71U;
        for (int gdi = 0; gdi < 3; ++gdi) {
            velri_dtype tdt = gdts[gdi];
            size_t teb = velri_dtype_bytes(tdt);
            void *htbl = xcalloc(vocab * t_stride, teb);
            float *htbl_f32 = (float *)xcalloc(vocab * t_stride, sizeof(float));
            int32_t *hids = (int32_t *)xcalloc(max_t, sizeof(int32_t));
            float *hy = (float *)xcalloc(max_t * o_stride, sizeof(float));
            float *hy_ref = (float *)xcalloc(max_t * o_stride, sizeof(float));
            uint64_t rng = 0xE11B0001ULL + (uint64_t)gdi * 131U;
            velri_test_fill_dtype(tdt, htbl, vocab * t_stride, &rng, 2.0f);
            for (size_t i = 0U; i < vocab * t_stride; ++i) {
                htbl_f32[i] = (float)velri_test_load_f64(tdt, htbl, i);
            }
            hids[0] = 0; hids[1] = 36; hids[2] = -5; hids[3] = 999; hids[4] = 17;
            hids[5] = 3; hids[6] = 12; hids[7] = 1;

            /* 13a. Token embedding with dynamic seq_len_override = 5 */
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "emb g");
            velri_storage_id st = add_store(g, VELRI_STORAGE_WEIGHT, tdt, vocab * t_stride, dev);
            velri_storage_id si = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, max_t, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, max_t * o_stride, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_GATHER, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, st, tdt, vocab, dim, t_stride),
                           add_view_1d(g, si, VELRI_DTYPE_I32, max_t, 0U)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, max_t, dim, o_stride)},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add emb");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            velri_status pst = velri_plan_prepare(ctx, g, nullptr, &plan);
            if (pst == VELRI_ERR_UNSUPPORTED && tdt != VELRI_DTYPE_F32) {
                velri_graph_destroy(g);
                free(htbl); free(htbl_f32); free(hids); free(hy); free(hy_ref);
                continue;
            }
            CHECK_OK(pst, "prep emb");
            CHECK_OK(velri_plan_bind_weight_host(plan, st, htbl, vocab * t_stride * teb), "wt");
            CHECK_OK(velri_slot_create(plan, &slot), "slot");
            CHECK_OK(velri_slot_bind_host(slot, si, hids, max_t * sizeof(int32_t)), "ids");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, max_t * o_stride * sizeof(float)), "y");
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 5U};
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run emb");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "emb 0 allocs");
            velri_ref_embedding_f32(vocab, dim, 5U, 0U, htbl_f32, t_stride, hids, hy_ref, o_stride);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, 5U, dim, o_stride) <= 1e-6,
                  "token embedding accuracy");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);

            /* 13b. Positional gather with dynamic pos_offset_override = 11, seq_len_override = 4 */
            CHECK_OK(velri_graph_create(&g), "pos emb g");
            st = add_store(g, VELRI_STORAGE_WEIGHT, tdt, vocab * t_stride, dev);
            sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, max_t * o_stride, dev);
            velri_op_desc pop = {
                .kind = VELRI_OP_GATHER, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, st, tdt, vocab, dim, t_stride)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, max_t, dim, o_stride)},
                .attr.gather = {.pos_offset = 0U},
            };
            CHECK_OK(velri_graph_add_op(g, &pop, dev, nullptr), "add pos emb");
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep pos emb");
            CHECK_OK(velri_plan_bind_weight_host(plan, st, htbl, vocab * t_stride * teb), "wt");
            CHECK_OK(velri_slot_create(plan, &slot), "slot");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, max_t * o_stride * sizeof(float)), "y");
            velri_step_params psp = {
                .has_pos_offset = true, .pos_offset_override = 11U,
                .has_seq_len = true, .seq_len_override = 4U,
            };
            CHECK_OK(velri_slot_run(slot, &psp, nullptr), "run pos emb");
            velri_ref_embedding_f32(vocab, dim, 4U, 11U, htbl_f32, t_stride, nullptr, hy_ref, o_stride);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, 4U, dim, o_stride) <= 1e-6,
                  "positional embedding accuracy");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(htbl); free(htbl_f32); free(hids); free(hy); free(hy_ref);
        }
    }

    /* 14. SliceRead (last row) with dynamic seq_len_override */
    {
        size_t max_t = 9U, dim = 131U, xs = 137U;
        float *hx = (float *)xcalloc(max_t * xs, sizeof(float));
        float *hy = (float *)xcalloc(dim, sizeof(float));
        float *hy_ref = (float *)xcalloc(dim, sizeof(float));
        uint64_t rng = 0xC0910001ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, max_t * xs, &rng, 3.0f);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "clr g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t * xs, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, dim, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_SLICE_READ, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, max_t, dim, xs)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 1U, dim, dim)},
            .attr.slice_read = {.row_offset = 0U, .from_end = true},
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add clr");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep clr");
        CHECK_OK(velri_slot_create(plan, &slot), "slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, max_t * xs * sizeof(float)), "x");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, dim * sizeof(float)), "y");
        velri_step_params sp = {.has_seq_len = true, .seq_len_override = 6U};
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run clr");
        velri_ref_copy_last_row_f32(6U, dim, hx, xs, hy_ref);
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, 1U, dim, dim) <= 1e-6,
              "copy_last_row accuracy");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hy); free(hy_ref);
    }

    /* 15. Attention (GQA + long decode kv=25..26 + sliding window + bidir + same_kv_cache + hd=64/80/128) */
    {
        /* 15a. GQA + strided fused-QKV + long decode (kv_len=25,26 > 8 -> 4 Vulkan P=8 iters & 2 CPU B_k=16 tiles) */
        verify_attention_case(ctx, dev, tag, "attn_gqa_long_decode_hd64", 6U, 2U, 64U, 24U, 40U,
                              24U, 2U, 0U, true, false, 0U, false, 0xA77E0001ULL, VELRI_DTYPE_F32, false);

        /* 15b. Sliding window = 5 (kv_len up to 11 > 5 masks earlier keys) + head_dim = 128 */
        verify_attention_case(ctx, dev, tag, "attn_sliding_win5_hd128", 4U, 2U, 128U, 12U, 24U,
                              9U, 2U, 5U, true, false, 0U, false, 0xA77E0002ULL, VELRI_DTYPE_F32, false);

        /* 15c. Bidirectional attention (causal = false) + odd head_dim = 80 */
        verify_attention_case(ctx, dev, tag, "attn_bidir_hd80", 6U, 2U, 80U, 20U, 32U, 18U, 2U,
                              0U, false, false, 0U, false, 0xA77E0003ULL, VELRI_DTYPE_F32, false);

        /* 15d. Shared K/V cache (same_kv_cache = true, K_in == V_in, K_cache == V_cache) + head_dim = 128 */
        verify_attention_case(ctx, dev, tag, "attn_same_kv_hd128", 4U, 2U, 128U, 18U, 32U, 17U, 2U,
                              0U, true, true, 0U, false, 0xA77E0004ULL, VELRI_DTYPE_F32, false);

        /* 15e-f & R4-1 Split-KV reference cases (shared with `test_vulkan_splitkv.c`, which
         * asserts every decode step chooses `n_splits > 1` across policy, encoder & GPU indirect). */
        for (size_t ci = 0U;
             ci < sizeof(k_velri_test_attn_splitkv_cases) / sizeof(k_velri_test_attn_splitkv_cases[0]);
             ++ci) {
            const velri_test_attn_splitkv_case *c = &k_velri_test_attn_splitkv_cases[ci];
            verify_attention_case(ctx, dev, tag, c->label, c->nh, c->nkvh, c->hd, c->max_t,
                                  c->max_ctx, c->prefill_t, c->num_decode_steps, c->sliding_window,
                                  c->causal, c->same_kv_cache, c->cache_pad, c->inplace_q, c->seed,
                                  c->cache_type, c->allow_f16_matmul);
        }

        /* Cross the short decode / Split-KV boundary while replaying the same slot. */
        verify_attention_case(ctx, dev, tag, "attn_splitkv_cross128_hd64", 4U, 2U, 64U, 125U,
                              160U, 125U, 5U, 0U, true, false, 0U, false, 0xA77E0007ULL, VELRI_DTYPE_F32, false);

        // Tiled prefill selection, partial query/key tiles, shared KV and padded
        // cache strides. Decode immediately afterwards observes the same cache.
        verify_attention_case(ctx, dev, tag, "attn_flash_boundary_below", 6U, 2U, 64U,
                              127U, 132U, 127U, 1U, 0U, true, false, 4U, false, 0xA77E0010ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_flash_bidir", 6U, 2U, 32U,
                              128U, 136U, 128U, 1U, 0U, false, true, 4U, false, 0xA77E0011ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_flash_ragged_window", 6U, 2U, 64U,
                              259U, 264U, 259U, 1U, 129U, true, false, 4U, false, 0xA77E0012ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_flash_unaligned_cache", 4U, 2U, 64U,
                              129U, 136U, 129U, 1U, 3U, true, false, 1U, false, 0xA77E0014ULL, VELRI_DTYPE_F32, false);

        // Several short prompt chunks accumulate a long KV prefix. Exercise an odd-sized query tile,
        // a 257-key sliding window whose start masks whole leading key tiles, an unaligned output
        // stride, and Q == O. (The split-KV variant lives in `attention_splitkv_cases.h`.)
        verify_attention_case(ctx, dev, tag, "attn_prefill_window257", 6U, 2U, 64U,
                              33U, 521U, 519U, 2U, 257U, true, false, 4U, false, 0xA77E0026ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_prefill_split_inplace", 3U, 1U, 64U,
                              63U, 533U, 532U, 0U, 0U, false, true, 0U, true, 0xA77E0016ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_prefill_split_unaligned", 4U, 2U, 64U,
                              32U, 289U, 288U, 1U, 0U, true, false, 1U, false, 0xA77E0017ULL, VELRI_DTYPE_F32, false);

        // Flash prefill, eager/in-place fallback, short and split decode, ragged strides and wide heads.
        // Full-size tiles hit both direct prefill implementations, including the masked NaN checks.
        verify_attention_case(ctx, dev, tag, "attn_dense_tile_f32", 3U, 1U, 64U,
                              513U, 520U, 513U, 1U, 0U, true, false, 0U, true, 0xA77E0020ULL, VELRI_DTYPE_F32, false);
        verify_attention_case(ctx, dev, tag, "attn_cooperative_half_cache", 3U, 1U, 64U,
                              513U, 520U, 513U, 1U, 0U, true, false, 0U, true, 0xA77E0021ULL, VELRI_DTYPE_F16, false);
        verify_attention_case(ctx, dev, tag, "attn_cooperative_half_operands", 3U, 1U, 64U,
                              513U, 520U, 513U, 1U, 0U, true, false, 0U, true, 0xA77E0021ULL, VELRI_DTYPE_F16, true);
        // Three 512-row chunks accumulate a 1536-token F16 prefix (long-prefix chunked prefill).
        verify_attention_case(ctx, dev, tag, "attn_cooperative_long_append", 2U, 1U, 64U,
                              512U, 1568U, 1536U, 1U, 0U, true, false, 0U, true, 0xA77E0029ULL, VELRI_DTYPE_F16, true);
        verify_attention_case(ctx, dev, tag, "attn_cooperative_compensated_short_append", 3U, 1U, 64U,
                              128U, 523U, 517U, 2U, 0U, true, false, 0U, false, 0xA77E0025ULL, VELRI_DTYPE_F16, false);
        verify_attention_case(ctx, dev, tag, "attn_cooperative_short_append", 3U, 1U, 64U,
                              64U, 523U, 517U, 2U, 0U, true, false, 0U, true, 0xA77E0025ULL, VELRI_DTYPE_F16, true);
        verify_attention_case(ctx, dev, tag, "attn_half_cache_split_window", 3U, 1U, 64U,
                              33U, 521U, 519U, 2U, 257U, true, false, 4U, true, 0xA77E0021ULL, VELRI_DTYPE_F16, false);
        verify_attention_case(ctx, dev, tag, "attn_half_cache_short_shared", 4U, 2U, 32U,
                              8U, 32U, 7U, 2U, 5U, false, true, 0U, false, 0xA77E0022ULL, VELRI_DTYPE_F16, false);
        verify_attention_case(ctx, dev, tag, "attn_half_cache_wide", 2U, 1U, 257U,
                              5U, 16U, 5U, 2U, 0U, true, false, 1U, false, 0xA77E0023ULL, VELRI_DTYPE_F16, false);

        verify_attention_case(ctx, dev, tag, "attn_half_cache_32_split_transition", 4U, 2U, 64U,
                              64U, 1040U, 1022U, 5U, 0U, true, false, 0U, false, 0xA77E0024ULL, VELRI_DTYPE_F16, false);

        for (uint32_t group = 2U; group <= 4U; ++group) {
            verify_attention_case(ctx, dev, tag, "attn_half_grouped_split_cross4096", 2U * group, 2U,
                                  64U, 1U, 4128U, 4093U, 9U, group == 3U ? 4097U : 0U,
                                  true, group == 2U, 8U, group == 4U, 0xA77E0025ULL + group,
                                  VELRI_DTYPE_F16, false);
        }

        /* 15g. C1 regression: T=1 decode with has_pos_offset=true, has_kv_len=false (fallback kv_pos=pos_offset) */
        {
            const uint32_t nh = 4U, nkvh = 2U, hd = 32U, max_t = 4U, max_ctx = 4098U;
            const size_t q_dim = (size_t)nh * hd, kv_dim = (size_t)nkvh * hd;
            float *hq = (float *)xcalloc((size_t)max_t * q_dim, sizeof(float));
            float *hk = (float *)xcalloc((size_t)max_t * kv_dim, sizeof(float));
            float *hv = (float *)xcalloc((size_t)max_t * kv_dim, sizeof(float));
            float *ho = (float *)xcalloc((size_t)max_t * q_dim, sizeof(float));
            float *ho_ref = (float *)xcalloc(q_dim, sizeof(float));
            float *hkc = (float *)xcalloc((size_t)nkvh * max_ctx * hd, sizeof(float));
            float *hvc = (float *)xcalloc((size_t)nkvh * max_ctx * hd, sizeof(float));
            uint64_t rng = 0xC1FA11B0ULL;

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "c1 attn g");
            velri_storage_id sq = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * q_dim, dev);
            velri_storage_id sk = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * kv_dim, dev);
            velri_storage_id sv = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * kv_dim, dev);
            velri_storage_id so = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)max_t * q_dim, dev);
            velri_storage_id skc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * hd, dev);
            velri_storage_id svc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * hd, dev);

            velri_tensor_view vkc, vvc;
            const size_t cdims[3] = {max_ctx, nkvh, hd};
            CHECK_OK(velri_tensor_view_contiguous(skc, VELRI_DTYPE_F32, 3U, cdims, 0U, &vkc), "c1 vkc");
            CHECK_OK(velri_tensor_view_contiguous(svc, VELRI_DTYPE_F32, 3U, cdims, 0U, &vvc), "c1 vvc");
            velri_view_id id_kc = VELRI_INVALID_ID, id_vc = VELRI_INVALID_ID;
            CHECK_OK(velri_graph_add_view(g, &vkc, &id_kc), "c1 add kc");
            CHECK_OK(velri_graph_add_view(g, &vvc, &id_vc), "c1 add vc");

            CHECK_OK(add_attention_matops_and_region(
                         g, dev,
                         add_view_2d_strided(g, sq, VELRI_DTYPE_F32, max_t, q_dim, q_dim),
                         add_view_2d_strided(g, sk, VELRI_DTYPE_F32, max_t, kv_dim, kv_dim),
                         add_view_2d_strided(g, sv, VELRI_DTYPE_F32, max_t, kv_dim, kv_dim),
                         add_view_2d_strided(g, so, VELRI_DTYPE_F32, max_t, q_dim, q_dim),
                         id_kc, id_vc, max_t, max_ctx, nh, nkvh, hd, hd, 0.0f, 0U, true, false),
                     "c1 add attn");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "c1 prep");
            CHECK_OK(velri_slot_create(plan, &slot), "c1 slot");
            CHECK_OK(velri_slot_bind_host(slot, sq, hq, (size_t)max_t * q_dim * sizeof(float)), "c1 q");
            CHECK_OK(velri_slot_bind_host(slot, sk, hk, (size_t)max_t * kv_dim * sizeof(float)), "c1 k");
            CHECK_OK(velri_slot_bind_host(slot, sv, hv, (size_t)max_t * kv_dim * sizeof(float)), "c1 v");
            CHECK_OK(velri_slot_bind_host(slot, so, ho, (size_t)max_t * q_dim * sizeof(float)), "c1 o");

            /* Seed the resident cache so a single decode reads successive 128-key tiles in
             * each Split-KV partition without a quadratic prefill. */
            const size_t cache_elems = (size_t)nkvh * max_ctx * hd;
            const size_t cache_bytes = cache_elems * sizeof(float);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hkc, cache_elems, &rng, 4.0f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hvc, cache_elems, &rng, 1.0f);
            CHECK_OK(velri_slot_bind_host(slot, skc, hkc, cache_bytes), "c1 bind K cache");
            CHECK_OK(velri_slot_bind_host(slot, svc, hvc, cache_bytes), "c1 bind V cache");
            CHECK_OK(velri_slot_sync_state_from_host(slot, skc), "c1 upload K cache");
            CHECK_OK(velri_slot_sync_state_from_host(slot, svc), "c1 upload V cache");
            const size_t positions[] = {0U, 1U, 2U, 3U, 4U, 4095U, 4096U};
            for (size_t i = 0U; i < sizeof(positions) / sizeof(positions[0]); ++i) {
                const size_t step = positions[i];
                velri_test_fill_dtype(VELRI_DTYPE_F32, hq, q_dim, &rng, 0.5f);
                velri_test_fill_dtype(VELRI_DTYPE_F32, hk, kv_dim, &rng, 0.5f);
                velri_test_fill_dtype(VELRI_DTYPE_F32, hv, kv_dim, &rng, 0.5f);
                /* Intentionally omit has_kv_len: kv_pos MUST fall back to pos_offset_override! */
                velri_step_params sp = {
                    .has_seq_len = true,
                    .seq_len_override = 1U,
                    .has_pos_offset = true,
                    .pos_offset_override = step,
                    .has_kv_len = false,
                };
                CHECK_OK(velri_slot_run(slot, &sp, nullptr), "c1 run");
                if (is_gpu) {
                    CHECK(velri_slot_last_run_graph_replays(slot) == 1U, "c1 vk graph replay");
                }
                velri_ref_attention_f32(1U, nh, nkvh, hd, step, max_ctx, 0.0f, 0U, true,
                                        hq, q_dim, hk, kv_dim, hv, kv_dim, hkc, hvc, ho_ref, q_dim);
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, 1U, q_dim, q_dim) <= 5e-5,
                      "c1 pos_offset fallback kv_pos must match FP64 ref");
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hq); free(hk); free(hv); free(ho); free(ho_ref); free(hkc); free(hvc);
        }
    }

    /* 16. Negative contract & dynamic_seq gating tests (Findings #3 & #10) */
    {
        const size_t rows = 4U, m = 8U, k = 16U;

        /* 16a. VELRI_OP_LINEAR rejects unexpected inputs[3]/inputs[4] when has_*_scale == false */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "lin neg g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * k, dev);
            velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m * k, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * m, dev);
            velri_storage_id sxs = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows, dev);
            velri_storage_id sws = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, dev);

            velri_view_id vx = add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, k);
            velri_view_id vw = add_view_2d_strided(g, sw, VELRI_DTYPE_F32, m, k, k);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, m);
            velri_view_id vxs = add_view_1d(g, sxs, VELRI_DTYPE_F32, rows, 0U);
            velri_view_id vws = add_view_1d(g, sws, VELRI_DTYPE_F32, m, 0U);

            velri_op_desc bad_xsc = {
                .kind = VELRI_OP_LINEAR,
                .num_inputs = 4U,
                .num_outputs = 1U,
                .inputs = {vx, vw, VELRI_INVALID_ID, vxs},
                .outputs = {vy},
                .attr.linear.desc = velri_desc_f32(),
            };
            CHECK(velri_graph_add_op(g, &bad_xsc, dev, nullptr) == VELRI_ERR_INVALID,
                  "linear must reject unexpected inputs[3] when has_x_scale == false");

            velri_op_desc bad_wsc = {
                .kind = VELRI_OP_LINEAR,
                .num_inputs = 5U,
                .num_outputs = 1U,
                .inputs = {vx, vw, VELRI_INVALID_ID, VELRI_INVALID_ID, vws},
                .outputs = {vy},
                .attr.linear.desc = velri_desc_f32(),
            };
            CHECK(velri_graph_add_op(g, &bad_wsc, dev, nullptr) == VELRI_ERR_INVALID,
                  "linear must reject unexpected inputs[4] when has_w_scale == false");
            velri_graph_destroy(g);
        }

        /* 16b. dynamic_seq=true rejects seq_len_override > static_rows; dynamic_seq=false is not truncated */
        {
            float *hx = (float *)xcalloc(rows * k, sizeof(float));
            float *hw = (float *)xcalloc(m * k, sizeof(float));
            float *hy = (float *)xcalloc(rows * m, sizeof(float));
            float *hy_ref = (float *)xcalloc(rows * m, sizeof(float));
            for (size_t r = 0U; r < rows; ++r) {
                for (size_t c = 0U; c < k; ++c) {
                    hx[r * k + c] = (float)(r + 1U) * 0.5f + (float)c * 0.01f;
                }
            }
            for (size_t r = 0U; r < m; ++r) {
                for (size_t c = 0U; c < k; ++c) {
                    hw[r * k + c] = 0.25f + (float)r * 0.05f;
                }
            }
            velri_linear_desc ldesc = velri_desc_f32();
            ref_linear_run(&ldesc, rows, m, k, hx, k, nullptr, hw, k, nullptr, nullptr, hy_ref, m);

            /* Part 1: dynamic_seq = true LINEAR strictly rejects seq_len_override > static_rows */
            {
                velri_graph *g = nullptr;
                CHECK_OK(velri_graph_create(&g), "dyn lin g");
                velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * k, dev);
                velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m * k, dev);
                velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * m, dev);
                velri_op_desc op = {
                    .kind = VELRI_OP_LINEAR,
                    .num_inputs = 2U,
                    .num_outputs = 1U,
                    .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, k),
                               add_view_2d_strided(g, sw, VELRI_DTYPE_F32, m, k, k)},
                    .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, m)},
                    .dynamic_seq = true,
                    .attr.linear.desc = ldesc,
                };
                CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add dyn lin");
                velri_plan *plan = nullptr;
                velri_slot *slot = nullptr;
                CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep dyn lin");
                CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, m * k * sizeof(float)), "bind w");
                CHECK_OK(velri_slot_create(plan, &slot), "slot");
                CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * k * sizeof(float)), "bind x");
                CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * m * sizeof(float)), "bind y");

                velri_step_params sp_oob = {.has_seq_len = true, .seq_len_override = rows + 1U};
                CHECK(velri_slot_run(slot, &sp_oob, nullptr) == VELRI_ERR_INVALID,
                      "dynamic_seq=true must reject seq_len_override > static_rows");
                CHECK(!velri_slot_needs_reset(slot), "pre-accept rejection must not dirty slot");

                velri_step_params sp_ok = {.has_seq_len = true, .seq_len_override = 2U};
                CHECK_OK(velri_slot_run(slot, &sp_ok, nullptr), "dyn lin valid override");
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, 2U, m, m) <= 2e-4,
                      "dyn lin active rows accuracy");

                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
            }

            /* Part 2: dynamic_seq = false LINEAR is NOT truncated when has_seq_len = true */
            {
                memset(hy, 0, rows * m * sizeof(float));
                velri_graph *g = nullptr;
                CHECK_OK(velri_graph_create(&g), "static lin g");
                velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * k, dev);
                velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m * k, dev);
                velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * m, dev);
                velri_op_desc op = {
                    .kind = VELRI_OP_LINEAR,
                    .num_inputs = 2U,
                    .num_outputs = 1U,
                    .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, k),
                               add_view_2d_strided(g, sw, VELRI_DTYPE_F32, m, k, k)},
                    .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, m)},
                    .dynamic_seq = false,
                    .attr.linear.desc = ldesc,
                };
                CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add static lin");
                velri_plan *plan = nullptr;
                velri_slot *slot = nullptr;
                CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep static lin");
                CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, m * k * sizeof(float)), "bind w");
                CHECK_OK(velri_slot_create(plan, &slot), "slot");
                CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * k * sizeof(float)), "bind x");
                CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * m * sizeof(float)), "bind y");

                velri_step_params sp_small = {.has_seq_len = true, .seq_len_override = 1U};
                CHECK_OK(velri_slot_run(slot, &sp_small, nullptr), "static lin run");
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, m, m) <= 2e-4,
                      "dynamic_seq=false linear must compute all static rows");

                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
            }

            /* Part 3: dynamic_seq = false 2D elementwise op is NOT truncated when has_seq_len = true */
            {
                float *hy_ew = (float *)xcalloc(rows * k, sizeof(float));
                float *hy_ew_ref = (float *)xcalloc(rows * k, sizeof(float));
                ref_vec_axpby_f32(rows * k, 2.0f, hx, 0.0f, hx, hy_ew_ref);

                velri_graph *g = nullptr;
                CHECK_OK(velri_graph_create(&g), "static ew g");
                velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * k, dev);
                velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * k, dev);
                velri_op_desc op = {
                    .kind = VELRI_OP_VEC_AXPBY,
                    .num_inputs = 1U,
                    .num_outputs = 1U,
                    .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, k)},
                    .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, k, k)},
                    .dynamic_seq = false,
                    .attr.axpby = {.alpha = 2.0f, .beta = 0.0f},
                };
                CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add static ew");
                velri_plan *plan = nullptr;
                velri_slot *slot = nullptr;
                CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep static ew");
                CHECK_OK(velri_slot_create(plan, &slot), "slot");
                CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * k * sizeof(float)), "bind x");
                CHECK_OK(velri_slot_bind_host(slot, sy, hy_ew, rows * k * sizeof(float)), "bind y");

                velri_step_params sp_small = {.has_seq_len = true, .seq_len_override = 1U};
                CHECK_OK(velri_slot_run(slot, &sp_small, nullptr), "static ew run");
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ew_ref, hy_ew, rows, k, k) <= 1e-6,
                      "dynamic_seq=false elemwise must compute all static rows");

                velri_slot_destroy(slot);
                velri_plan_destroy(plan);
                velri_graph_destroy(g);
                free(hy_ew);
                free(hy_ew_ref);
            }

            free(hx);
            free(hw);
            free(hy);
            free(hy_ref);
        }

        /* 16c. 1D dynamic_seq=true elementwise op (ACTIVATION): active prefix matches, tail untouched */
        {
            const size_t total_n = 37U;
            const size_t active_n = 13U;
            const float sentinel = 42.25f;
            float *hx1d = (float *)xcalloc(total_n, sizeof(float));
            float *hy1d = (float *)xcalloc(total_n, sizeof(float));
            float *hy1d_ref = (float *)xcalloc(active_n, sizeof(float));
            uint64_t rng = 0x1D5E0001ULL;
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx1d, total_n, &rng, 3.0f);
            for (size_t i = 0U; i < total_n; ++i) {
                hy1d[i] = sentinel;
            }
            ref_activation_f32(VELRI_ACT_SILU, active_n, hx1d, hy1d_ref);

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "dyn1d g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, total_n, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, total_n, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_ACTIVATION,
                .num_inputs = 1U,
                .num_outputs = 1U,
                .inputs = {add_view_1d(g, sx, VELRI_DTYPE_F32, total_n, 0U)},
                .outputs = {add_view_1d(g, sy, VELRI_DTYPE_F32, total_n, 0U)},
                .dynamic_seq = true,
                .attr.activation = {.kind = VELRI_ACT_SILU},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add dyn1d act");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep dyn1d act");
            CHECK_OK(velri_slot_create(plan, &slot), "slot dyn1d");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx1d, total_n * sizeof(float)), "bind x1d");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy1d, total_n * sizeof(float)), "bind y1d");

            velri_step_params sp_oob = {.has_seq_len = true, .seq_len_override = total_n + 1U};
            CHECK(velri_slot_run(slot, &sp_oob, nullptr) == VELRI_ERR_INVALID,
                  "1D dynamic_seq=true must reject seq_len_override > dims[0]");
            CHECK(!velri_slot_needs_reset(slot), "1D dyn_seq pre-accept rejection keeps slot clean");

            velri_step_params sp_act = {.has_seq_len = true, .seq_len_override = active_n};
            CHECK_OK(velri_slot_run(slot, &sp_act, nullptr), "run dyn1d act");
            CHECK_OK(velri_slot_sync_state_to_host(slot, sy), "sync dyn1d state");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy1d_ref, hy1d, 1U, active_n,
                                             active_n) <= 5e-4,
                  "1D dynamic_seq=true active prefix matches reference");
            for (size_t i = active_n; i < total_n; ++i) {
                CHECK(hy1d[i] == sentinel, "1D dynamic_seq=true tail elements must not be overwritten");
            }

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hx1d);
            free(hy1d);
            free(hy1d_ref);
        }

        /* 16d. Zero-extent dimension dims={4, 0} rejected by is_contiguous and add_view */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "zero dim g");
            velri_storage_id s = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 16U, dev);
            const velri_tensor_view bad_views[2] = {
                {
                    .storage_id = s,
                    .dtype = VELRI_DTYPE_F32,
                    .rank = 2U,
                    .dims = {4U, 0U},
                    .strides = {0U, 1U},
                    .byte_offset = 0U,
                },
                {
                    .storage_id = s,
                    .dtype = VELRI_DTYPE_F32,
                    .rank = 2U,
                    .dims = {4U, 0U},
                    .strides = {1U, 1U},
                    .byte_offset = 0U,
                },
            };
            for (size_t i = 0U; i < 2U; ++i) {
                CHECK(!velri_tensor_view_is_contiguous(&bad_views[i]),
                      "dims={4,0} must return false from velri_tensor_view_is_contiguous");
                velri_view_id dummy_vid = VELRI_INVALID_ID;
                CHECK(velri_graph_add_view(g, &bad_views[i], &dummy_vid) == VELRI_ERR_INVALID,
                      "dims={4,0} must be rejected by velri_graph_add_view");
            }
            velri_graph_destroy(g);
        }

        /* 16e. dynamic_seq=true elemwise rejects mismatched dims[0] across reshaped views */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "reshaped dyn elem g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 32U, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 32U, dev);
            velri_view_id vx = add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 4U, 8U, 8U);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 8U, 4U, 4U);
            velri_op_desc op = {
                .kind = VELRI_OP_ACTIVATION,
                .num_inputs = 1U,
                .inputs = {vx},
                .num_outputs = 1U,
                .outputs = {vy},
                .dynamic_seq = true,
                .attr.activation.kind = VELRI_ACT_SILU,
            };
            CHECK(velri_graph_add_op(g, &op, dev, nullptr) == VELRI_ERR_INVALID,
                  "dynamic_seq=true elemwise must reject mismatched dims[0]");
            velri_graph_destroy(g);
        }
    }

    /* 17. Wide & Asymmetric Attention Core (d_k=768 shared, MLA prefix d_k=576/d_v=512, odd bidir) */
    {
        struct {
            const char *name;
            uint32_t nh, nkvh, dk, dv, max_t, max_ctx, prefill_t, dec_steps, win;
            bool causal, shared_prefix;
            float scale;
            uint64_t seed;
        } cases[3] = {
            {"attn_wide_shared768", 8U, 1U, 768U, 768U, 20U, 36U, 18U, 2U, 0U, true, true, 0.125f, 0x1A7E0001ULL},
            {"attn_mla_576_512", 8U, 1U, 576U, 512U, 12U, 24U, 9U, 2U, 5U, true, true, 0.088388f, 0x1A7E0002ULL},
            {"attn_wide_bidir_odd", 4U, 2U, 513U, 321U, 14U, 28U, 12U, 2U, 0U, false, false, 0.0f, 0x1A7E0003ULL},
        };
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t nh = cases[ci].nh, nkvh = cases[ci].nkvh;
            uint32_t dk = cases[ci].dk, dv = cases[ci].dv;
            uint32_t max_t = cases[ci].max_t, max_ctx = cases[ci].max_ctx;
            size_t q_dim = (size_t)nh * dk, o_dim = (size_t)nh * dv;
            size_t k_dim = (size_t)nkvh * dk, v_dim = (size_t)nkvh * dv;
            size_t q_str = q_dim + 3U, k_str = k_dim + 5U, v_str = cases[ci].shared_prefix ? k_str : (v_dim + 3U);
            size_t o_str = o_dim + 1U;

            float *hq = (float *)xcalloc((size_t)max_t * q_str, sizeof(float));
            float *hk = (float *)xcalloc((size_t)max_t * k_str, sizeof(float));
            float *hv = cases[ci].shared_prefix ? hk : (float *)xcalloc((size_t)max_t * v_str, sizeof(float));
            float *ho = (float *)xcalloc((size_t)max_t * o_str, sizeof(float));
            float *ho_ref = (float *)xcalloc((size_t)max_t * o_str, sizeof(float));
            float *hkc_ref = (float *)xcalloc((size_t)nkvh * max_ctx * dk, sizeof(float));
            float *hvc_ref = cases[ci].shared_prefix ? hkc_ref : (float *)xcalloc((size_t)nkvh * max_ctx * dv, sizeof(float));
            size_t khs = dk, krs = (size_t)nkvh * dk;
            size_t vhs = cases[ci].shared_prefix ? khs : dv;
            size_t vrs = cases[ci].shared_prefix ? krs : ((size_t)nkvh * dv);

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "wide attn g");
            velri_storage_id sq = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * q_str, dev);
            velri_storage_id sk = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * k_str, dev);
            velri_storage_id sv = cases[ci].shared_prefix ? sk : add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * v_str, dev);
            velri_storage_id so = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)max_t * o_str, dev);
            velri_storage_id skc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * dk, dev);
            velri_storage_id svc = cases[ci].shared_prefix ? skc : add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * dv, dev);

            velri_tensor_view vkc, vvc;
            const size_t kc_dims[3] = {max_ctx, nkvh, dk};
            CHECK_OK(velri_tensor_view_contiguous(skc, VELRI_DTYPE_F32, 3U, kc_dims, 0U, &vkc), "vkc");
            velri_view_id id_kc = VELRI_INVALID_ID, id_vc = VELRI_INVALID_ID;
            CHECK_OK(velri_graph_add_view(g, &vkc, &id_kc), "add vkc");
            if (cases[ci].shared_prefix && dv < dk) {
                const size_t vc_dims[3] = {max_ctx, nkvh, dv};
                const size_t vc_strides[3] = {krs, khs, 1U};
                CHECK_OK(velri_tensor_view_subview(&vkc, 3U, vc_dims, vc_strides, 0U, &vvc), "vvc sub");
                CHECK_OK(velri_graph_add_view(g, &vvc, &id_vc), "add vvc");
            } else if (cases[ci].shared_prefix) {
                id_vc = id_kc;
            } else {
                const size_t vc_dims[3] = {max_ctx, nkvh, dv};
                CHECK_OK(velri_tensor_view_contiguous(svc, VELRI_DTYPE_F32, 3U, vc_dims, 0U, &vvc), "vvc");
                CHECK_OK(velri_graph_add_view(g, &vvc, &id_vc), "add vvc");
            }

            velri_view_id id_ki = add_view_2d_strided(g, sk, VELRI_DTYPE_F32, max_t, k_dim, k_str);
            velri_view_id id_vi = (cases[ci].shared_prefix && dv == dk)
                                      ? id_ki
                                      : add_view_2d_strided(g, sv, VELRI_DTYPE_F32, max_t, v_dim, v_str);

            CHECK_OK(add_attention_matops_and_region(
                         g, dev,
                         add_view_2d_strided(g, sq, VELRI_DTYPE_F32, max_t, q_dim, q_str),
                         id_ki, id_vi,
                         add_view_2d_strided(g, so, VELRI_DTYPE_F32, max_t, o_dim, o_str),
                         id_kc, id_vc, max_t, max_ctx, nh, nkvh, dk, dv,
                         cases[ci].scale, cases[ci].win, cases[ci].causal,
                         cases[ci].shared_prefix),
                     "add wide attn");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep wide attn");
            CHECK_OK(velri_slot_create(plan, &slot), "slot wide attn");
            CHECK_OK(velri_slot_bind_host(slot, sq, hq, (size_t)max_t * q_str * sizeof(float)), "q");
            CHECK_OK(velri_slot_bind_host(slot, sk, hk, (size_t)max_t * k_str * sizeof(float)), "k");
            if (!cases[ci].shared_prefix) {
                CHECK_OK(velri_slot_bind_host(slot, sv, hv, (size_t)max_t * v_str * sizeof(float)), "v");
            }
            CHECK_OK(velri_slot_bind_host(slot, so, ho, (size_t)max_t * o_str * sizeof(float)), "o");

            uint64_t rng = cases[ci].seed;
            velri_test_fill_dtype(VELRI_DTYPE_F32, hq, (size_t)cases[ci].prefill_t * q_str, &rng, 0.25f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hk, (size_t)cases[ci].prefill_t * k_str, &rng, 0.25f);
            if (!cases[ci].shared_prefix) {
                velri_test_fill_dtype(VELRI_DTYPE_F32, hv, (size_t)cases[ci].prefill_t * v_str, &rng, 0.25f);
            }
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = cases[ci].prefill_t,
                                    .has_kv_len = true, .kv_len_override = 0U};
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), cases[ci].name);
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "wide prefill 0 allocs");
            velri_ref_attention_ex_f32(cases[ci].prefill_t, nh, nkvh, dk, dv, 0U, max_ctx,
                                       cases[ci].scale, cases[ci].win, cases[ci].causal,
                                       hq, q_str, hk, k_str, hv, v_str,
                                       hkc_ref, khs, krs, hvc_ref, vhs, vrs, ho_ref, o_str);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, cases[ci].prefill_t, o_dim, o_str) <= 2e-4,
                  cases[ci].name);

            for (uint32_t ds = 0U; ds < cases[ci].dec_steps; ++ds) {
                uint32_t kv_pos = cases[ci].prefill_t + ds;
                velri_test_fill_dtype(VELRI_DTYPE_F32, hq, q_str, &rng, 0.25f);
                velri_test_fill_dtype(VELRI_DTYPE_F32, hk, k_str, &rng, 0.25f);
                if (!cases[ci].shared_prefix) {
                    velri_test_fill_dtype(VELRI_DTYPE_F32, hv, v_str, &rng, 0.25f);
                }
                velri_step_params dsp = {.has_seq_len = true, .seq_len_override = 1U,
                                         .has_kv_len = true, .kv_len_override = kv_pos};
                CHECK_OK(velri_slot_run(slot, &dsp, nullptr), cases[ci].name);
                CHECK(velri_slot_last_run_allocs(slot) == 0U, "wide decode 0 allocs");
                velri_ref_attention_ex_f32(1U, nh, nkvh, dk, dv, kv_pos, max_ctx,
                                           cases[ci].scale, cases[ci].win, cases[ci].causal,
                                           hq, q_str, hk, k_str, hv, v_str,
                                           hkc_ref, khs, krs, hvc_ref, vhs, vrs, ho_ref, o_str);
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, 1U, o_dim, o_str) <= 2e-4,
                      cases[ci].name);
            }

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hq); free(hk);
            if (!cases[ci].shared_prefix) free(hv);
            free(ho); free(ho_ref); free(hkc_ref);
            if (!cases[ci].shared_prefix) free(hvc_ref);
        }

        /* 17b. Negative test: prefix-aliased shared KV cache with nkvh > 1 and d_v < d_k must fail */
        {
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "bad prefix g");
            const uint32_t nh = 4U, nkvh = 2U, dk = 576U, dv = 512U, max_t = 4U, max_ctx = 8U;
            velri_storage_id sq = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * nh * dk, dev);
            velri_storage_id sk = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * nkvh * dk, dev);
            velri_storage_id so = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)max_t * nh * dv, dev);
            velri_storage_id skc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * dk, dev);

            velri_tensor_view vkc, vvc;
            const size_t kc_dims[3] = {max_ctx, nkvh, dk};
            const size_t vc_dims[3] = {max_ctx, nkvh, dv};
            const size_t vc_strides[3] = {(size_t)nkvh * dk, dk, 1U};
            CHECK_OK(velri_tensor_view_contiguous(skc, VELRI_DTYPE_F32, 3U, kc_dims, 0U, &vkc), "vkc");
            CHECK_OK(velri_tensor_view_subview(&vkc, 3U, vc_dims, vc_strides, 0U, &vvc), "vvc");
            velri_view_id id_kc = VELRI_INVALID_ID, id_vc = VELRI_INVALID_ID;
            CHECK_OK(velri_graph_add_view(g, &vkc, &id_kc), "id_kc");
            CHECK_OK(velri_graph_add_view(g, &vvc, &id_vc), "id_vc");

            CHECK(add_attention_matops_and_region(
                      g, dev,
                      add_view_2d_strided(g, sq, VELRI_DTYPE_F32, max_t, (size_t)nh * dk, (size_t)nh * dk),
                      add_view_2d_strided(g, sk, VELRI_DTYPE_F32, max_t, (size_t)nkvh * dk, (size_t)nkvh * dk),
                      add_view_2d_strided(g, sk, VELRI_DTYPE_F32, max_t, (size_t)nkvh * dv, (size_t)nkvh * dk),
                      add_view_2d_strided(g, so, VELRI_DTYPE_F32, max_t, (size_t)nh * dv, (size_t)nh * dv),
                      id_kc, id_vc, max_t, max_ctx, nh, nkvh, dk, dv, 0.0f, 0U, true, true) == VELRI_ERR_INVALID,
                  "shared prefix KV cache with nkvh > 1 and dv < dk must be rejected");
            velri_graph_destroy(g);
        }
    }

    /* 18. Grouped Batched Matmul (PACKED_2D + direct un-lowered SEQ_NT / MASK / 3D SOFTMAX / SEQ_NN / SLICE_WRITE) */
    {
        struct {
            const char *name;
            uint32_t max_t, active_t, nh, ng, in_d, out_d;
            bool transposed, has_bias;
            float scale;
            uint64_t seed;
        } cases[6] = {
            {"blin_nn_gqa_nobias", 8U, 5U, 6U, 2U, 64U, 300U, true, false, 1.0f, 0xB1000001ULL},
            {"blin_nt_gqa_bias", 8U, 5U, 6U, 2U, 300U, 64U, false, true, 1.0f, 0xB1000002ULL},
            {"blin_nn_mha_bias", 4U, 1U, 4U, 4U, 33U, 129U, true, true, 1.0f, 0xB1000003ULL},
            {"blin_nt_shared_nobias", 6U, 4U, 4U, 1U, 131U, 49U, false, false, 1.0f, 0xB1000004ULL},
            {"blin_nt_scaled_bias", 4U, 3U, 4U, 2U, 35U, 27U, false, true, 0.25f, 0xB1000005ULL},
            {"blin_nn_scaled_bias", 4U, 3U, 4U, 2U, 27U, 35U, true, true, 0.25f, 0xB1000006ULL},
        };
        for (int ci = 0; ci < 6; ++ci) {
            uint32_t max_t = cases[ci].max_t, act_t = cases[ci].active_t;
            uint32_t nh = cases[ci].nh, ng = cases[ci].ng;
            uint32_t in_d = cases[ci].in_d, out_d = cases[ci].out_d;
            size_t x_cols = (size_t)nh * in_d, y_cols = (size_t)nh * out_d;
            size_t w_rows = cases[ci].transposed ? ((size_t)ng * in_d) : ((size_t)ng * out_d);
            size_t w_cols = cases[ci].transposed ? (size_t)out_d : (size_t)in_d;
            size_t xs = x_cols + 3U, ws = w_cols + 5U, ys = y_cols + 1U;
            size_t b_len = (size_t)ng * out_d;

            float *hx = (float *)xcalloc((size_t)max_t * xs, sizeof(float));
            float *hw = (float *)xcalloc(w_rows * ws, sizeof(float));
            float *hb = cases[ci].has_bias ? (float *)xcalloc(b_len, sizeof(float)) : nullptr;
            float *hy = (float *)xcalloc((size_t)max_t * ys, sizeof(float));
            float *hy_ref = (float *)xcalloc((size_t)max_t * ys, sizeof(float));
            uint64_t rng = cases[ci].seed;
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, (size_t)max_t * xs, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hw, w_rows * ws, &rng, 0.2f);
            if (hb) velri_test_fill_dtype(VELRI_DTYPE_F32, hb, b_len, &rng, 0.3f);

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "blin g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)max_t * xs, dev);
            velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, w_rows * ws, dev);
            velri_storage_id sb = cases[ci].has_bias ? add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, b_len, dev) : 0U;
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)max_t * ys, dev);

            velri_op_desc op = {
                .kind = VELRI_OP_BATCHED_MATMUL,
                .num_inputs = cases[ci].has_bias ? 3U : 2U,
                .num_outputs = 1U,
                .inputs = {
                    add_view_2d_strided(g, sx, VELRI_DTYPE_F32, max_t, x_cols, xs),
                    add_view_2d_strided(g, sw, VELRI_DTYPE_F32, w_rows, w_cols, ws),
                    cases[ci].has_bias ? add_view_1d(g, sb, VELRI_DTYPE_F32, b_len, 0U) : VELRI_INVALID_ID,
                },
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, max_t, y_cols, ys)},
                .dynamic_seq = true,
                .attr.batched_matmul = {
                    .layout = VELRI_BMM_PACKED_2D,
                    .n_heads = nh, .n_groups = ng, .in_dim = in_d, .out_dim = out_d,
                    .scale = cases[ci].scale, .b_transposed = cases[ci].transposed,
                },
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), cases[ci].name);
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep blin");
            CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, w_rows * ws * sizeof(float)), "bw");
            if (hb) CHECK_OK(velri_plan_bind_weight_host(plan, sb, hb, b_len * sizeof(float)), "bb");
            CHECK_OK(velri_slot_create(plan, &slot), "slot blin");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, (size_t)max_t * xs * sizeof(float)), "bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, (size_t)max_t * ys * sizeof(float)), "by");

            velri_step_params sp = {.has_seq_len = true, .seq_len_override = act_t};
            CHECK_OK(velri_slot_run(slot, &sp, nullptr), cases[ci].name);
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "blin 0 allocs");
            velri_ref_batched_linear_f32(act_t, nh, ng, in_d, out_d, cases[ci].transposed,
                                         hx, xs, hw, ws, nullptr, hy_ref, ys);
            uint32_t hpg = nh / ng;
            for (uint32_t t = 0U; t < act_t; ++t) {
                for (uint32_t h = 0U; h < nh; ++h) {
                    uint32_t g_idx = h / hpg;
                    for (uint32_t m = 0U; m < out_d; ++m) {
                        size_t off = (size_t)t * ys + (size_t)h * out_d + m;
                        float v = hy_ref[off] * cases[ci].scale;
                        if (hb) v += hb[(size_t)g_idx * out_d + m];
                        hy_ref[off] = v;
                    }
                }
            }
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, act_t, y_cols, ys) <= 1e-4,
                  cases[ci].name);

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hx); free(hw); free(hb); free(hy); free(hy_ref);
        }

        /* 18b. Direct un-lowered pure MatOps sequence: SLICE_WRITE + BMM_SEQ_NT + MASK + 3D SOFTMAX + BMM_SEQ_NN
         * Verified for both causal and non-causal sliding_window > 0 against FP64 attention reference. */
        for (int is_causal = 1; is_causal >= 0; --is_causal) {
            const bool causal = (is_causal != 0);
            const uint32_t nh = 4U, nkvh = 2U, dk = 16U, dv = 12U, max_t = 8U, max_ctx = 12U, sw = 4U;
            const size_t q_dim = (size_t)nh * dk, k_dim = (size_t)nkvh * dk, v_dim = (size_t)nkvh * dv;
            const size_t o_dim = (size_t)nh * dv;
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "unlowered matops attn g");
            velri_storage_id sq = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t * q_dim, dev);
            velri_storage_id sk = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t * k_dim, dev);
            velri_storage_id sv = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t * v_dim, dev);
            velri_storage_id skc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * dk, dev);
            velri_storage_id svc = add_store(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)nkvh * max_ctx * dv, dev);
            velri_storage_id ssc = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, (size_t)max_t * nh * max_ctx, dev);
            velri_storage_id so = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, max_t * o_dim, dev);

            velri_view_id vq = add_view_2d_strided(g, sq, VELRI_DTYPE_F32, max_t, q_dim, q_dim);
            velri_view_id vk = add_view_2d_strided(g, sk, VELRI_DTYPE_F32, max_t, k_dim, k_dim);
            velri_view_id vv = add_view_2d_strided(g, sv, VELRI_DTYPE_F32, max_t, v_dim, v_dim);
            velri_view_id vkc = add_view_3d_strided(g, skc, VELRI_DTYPE_F32, max_ctx, nkvh, dk, (size_t)nkvh * dk, dk);
            velri_view_id vvc = add_view_3d_strided(g, svc, VELRI_DTYPE_F32, max_ctx, nkvh, dv, (size_t)nkvh * dv, dv);
            velri_view_id vsc = add_view_3d_strided(g, ssc, VELRI_DTYPE_F32, max_t, nh, max_ctx, (size_t)nh * max_ctx, max_ctx);
            velri_view_id vo = add_view_2d_strided(g, so, VELRI_DTYPE_F32, max_t, o_dim, o_dim);

            velri_op_desc seq[6] = {
                {.kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
                 .inputs = {vk}, .outputs = {vkc}, .dynamic_seq = true},
                {.kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
                 .inputs = {vv}, .outputs = {vvc}, .dynamic_seq = true},
                {.kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vq, vkc}, .outputs = {vsc}, .dynamic_seq = true,
                 .attr.batched_matmul = {.layout = VELRI_BMM_SEQ_NT, .n_heads = nh, .n_groups = nkvh,
                                         .in_dim = dk, .out_dim = max_ctx,
                                         .scale = 1.0f / sqrtf((float)dk), .dynamic_kv = true}},
                {.kind = VELRI_OP_MASK, .num_inputs = 1U, .num_outputs = 1U,
                 .inputs = {vsc}, .outputs = {vsc}, .dynamic_seq = true,
                 .attr.mask = {.sliding_window = sw, .causal = causal}},
                {.kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
                 .inputs = {vsc}, .outputs = {vsc}, .dynamic_seq = true,
                 .attr.softmax = {.dynamic_kv = true}},
                {.kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vsc, vvc}, .outputs = {vo}, .dynamic_seq = true,
                 .attr.batched_matmul = {.layout = VELRI_BMM_SEQ_NN, .n_heads = nh, .n_groups = nkvh,
                                         .in_dim = max_ctx, .out_dim = dv, .scale = 1.0f,
                                         .dynamic_kv = true}},
            };
            for (int si = 0; si < 6; ++si) CHECK_OK(velri_graph_add_op(g, &seq[si], dev, nullptr), "raw matop");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep raw matops");
            CHECK_OK(velri_slot_create(plan, &slot), "slot raw matops");

            float *hq = (float *)xcalloc(max_t * q_dim, sizeof(float));
            float *hk = (float *)xcalloc(max_t * k_dim, sizeof(float));
            float *hv = (float *)xcalloc(max_t * v_dim, sizeof(float));
            float *ho = (float *)xcalloc(max_t * o_dim, sizeof(float));
            float *ho_ref = (float *)xcalloc(max_t * o_dim, sizeof(float));
            float *hkc_ref = (float *)xcalloc((size_t)nkvh * max_ctx * dk, sizeof(float));
            float *hvc_ref = (float *)xcalloc((size_t)nkvh * max_ctx * dv, sizeof(float));
            CHECK_OK(velri_slot_bind_host(slot, sq, hq, max_t * q_dim * sizeof(float)), "q");
            CHECK_OK(velri_slot_bind_host(slot, sk, hk, max_t * k_dim * sizeof(float)), "k");
            CHECK_OK(velri_slot_bind_host(slot, sv, hv, max_t * v_dim * sizeof(float)), "v");
            CHECK_OK(velri_slot_bind_host(slot, so, ho, max_t * o_dim * sizeof(float)), "o");

            uint64_t rng = 0x5E001234ULL ^ (uint64_t)is_causal;
            velri_test_fill_dtype(VELRI_DTYPE_F32, hq, 6U * q_dim, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hk, 6U * k_dim, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hv, 6U * v_dim, &rng, 0.5f);
            velri_step_params sp1 = {.has_seq_len = true, .seq_len_override = 6U, .has_kv_len = true, .kv_len_override = 0U};
            CHECK_OK(velri_slot_run(slot, &sp1, nullptr), "raw matops prefill");
            velri_ref_attention_ex_f32(6U, nh, nkvh, dk, dv, 0U, max_ctx, 0.0f, sw, causal,
                                       hq, q_dim, hk, k_dim, hv, v_dim,
                                       hkc_ref, dk, (size_t)nkvh * dk,
                                       hvc_ref, dv, (size_t)nkvh * dv, ho_ref, o_dim);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, 6U, o_dim, o_dim) <= 5e-5,
                  "direct un-lowered pure MatOps prefill matches FP64 attention ref");

            velri_test_fill_dtype(VELRI_DTYPE_F32, hq, 2U * q_dim, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hk, 2U * k_dim, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hv, 2U * v_dim, &rng, 0.5f);
            velri_step_params sp2 = {.has_seq_len = true, .seq_len_override = 2U, .has_kv_len = true, .kv_len_override = 6U};
            CHECK_OK(velri_slot_run(slot, &sp2, nullptr), "raw matops decode");
            velri_ref_attention_ex_f32(2U, nh, nkvh, dk, dv, 6U, max_ctx, 0.0f, sw, causal,
                                       hq, q_dim, hk, k_dim, hv, v_dim,
                                       hkc_ref, dk, (size_t)nkvh * dk,
                                       hvc_ref, dv, (size_t)nkvh * dv, ho_ref, o_dim);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, 2U, o_dim, o_dim) <= 5e-5,
                  "direct un-lowered pure MatOps decode matches FP64 attention ref");

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hq); free(hk); free(hv); free(ho); free(ho_ref); free(hkc_ref); free(hvc_ref);
        }
    }

    /* 19. Unlimited >32-op Single-Batch + DAG Barrier Elision + Persistent Graph Replay */
    {
        const size_t n_branches = 20U;
        const size_t n_elems = 64U;
        float *hx = (float *)xcalloc(n_elems, sizeof(float));
        float *hy = (float *)xcalloc(n_elems, sizeof(float));
        for (size_t i = 0U; i < n_elems; ++i) {
            hx[i] = 0.25f + (float)i * 0.01f;
        }

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "batch40 g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, n_elems, dev);
        velri_view_id vx = add_view_1d(g, sx, VELRI_DTYPE_F32, n_elems, 0U);
        velri_storage_id sout = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, n_elems, dev);
        velri_view_id vout = add_view_1d(g, sout, VELRI_DTYPE_F32, n_elems, 0U);
        velri_storage_id branch_out = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, n_elems, dev);
        float *branch_host = (float *)xcalloc(n_elems, sizeof(float));

        /* The last parallel branch is also observable as a second graph output. */
        velri_view_id br_views[20];
        for (size_t b = 0U; b < n_branches; ++b) {
            velri_storage_id sb = b + 1U == n_branches ? branch_out :
                add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, n_elems, dev);
            br_views[b] = add_view_1d(g, sb, VELRI_DTYPE_F32, n_elems, 0U);
            velri_op_desc op = {
                .kind = VELRI_OP_VEC_AXPBY,
                .num_inputs = 1U,
                .num_outputs = 1U,
                .inputs = {vx},
                .outputs = {br_views[b]},
                .attr.axpby = {.alpha = 1.0f + 0.05f * (float)b, .beta = 0.0f},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add parallel branch");
        }
        /* Reduce all 20 branches via 19 sequential adds + 1 final scale = 40 ops (> 32 old cap!). */
        velri_view_id cur = br_views[0];
        for (size_t b = 1U; b < n_branches; ++b) {
            velri_storage_id sc = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, n_elems, dev);
            velri_view_id dst = add_view_1d(g, sc, VELRI_DTYPE_F32, n_elems, 0U);
            velri_op_desc op = {
                .kind = VELRI_OP_VEC_AXPBY,
                .num_inputs = 2U,
                .num_outputs = 1U,
                .inputs = {cur, br_views[b]},
                .outputs = {dst},
                .attr.axpby = {.alpha = 1.0f, .beta = 1.0f},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "add chain add");
            cur = dst;
        }
        velri_op_desc fin = {
            .kind = VELRI_OP_VEC_AXPBY,
            .num_inputs = 1U,
            .num_outputs = 1U,
            .inputs = {cur},
            .outputs = {vout},
            .attr.axpby = {.alpha = 0.5f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &fin, dev, nullptr), "add final scale");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prep batch40");
        uint32_t total_ops = 0U, elided = 0U;
        CHECK_OK(velri_plan_barrier_stats(plan, &total_ops, &elided), "barrier stats");
        CHECK(total_ops == 40U, "40 ops in plan");
        CHECK(elided >= 19U, "DAG analyzer must elide >=19 barriers across 20 parallel branches");

        velri_slot *slot = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot), "slot batch40");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, n_elems * sizeof(float)), "bind x40");
        CHECK_OK(velri_slot_bind_host(slot, sout, hy, n_elems * sizeof(float)), "bind y40");
        CHECK_OK(velri_slot_bind_host(slot, branch_out, branch_host, n_elems * sizeof(float)), "bind branch");

        velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U};
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "run batch40");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "batch40 0 allocs");
        if (is_gpu) {
            CHECK(velri_slot_last_run_graph_replays(slot) == 1U,
                  "Vulkan must replay persistent captured graph for 40-op batch");
        }
        /* Expected scale: 0.5 * sum_{b=0..19} (1 + 0.05 * b) = 0.5 * (20 + 0.05 * 190) = 14.75 */
        for (size_t i = 0U; i < n_elems; ++i) {
            double ref = 14.75 * (double)hx[i];
            CHECK(fabs((double)hy[i] - ref) <= 1e-4, "batch40 accuracy");
        }

        CHECK_OK(velri_slot_bind_host(slot, sout, branch_host, n_elems * sizeof(float)), "rebind sum");
        CHECK_OK(velri_slot_bind_host(slot, branch_out, hy, n_elems * sizeof(float)), "rebind branch");
        for (size_t i = 0U; i < n_elems; ++i) hx[i] += 1.0f;
        CHECK_OK(velri_slot_run(slot, &sp, nullptr), "replay with rebound outputs");
        for (size_t i = 0U; i < n_elems; ++i) {
            CHECK(fabs((double)branch_host[i] - 14.75 * hx[i]) <= 1e-4, "rebound sum");
            CHECK(fabs((double)hy[i] - 1.95 * hx[i]) <= 1e-5, "rebound branch");
        }
        free(branch_host);
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx);
        free(hy);
    }

    /* 20. C2 regression: static Split-K GEMM must NOT be silently captured without Split-K */
    if (is_gpu) {
        const size_t rows = 64U, m = 512U, k = 1024U;
        float *hx = (float *)xcalloc(rows * k, sizeof(float));
        float *hw = (float *)xcalloc(m * k, sizeof(float));
        float *hy = (float *)xcalloc(rows * m, sizeof(float));
        float *hy_ref = (float *)xcalloc(rows * m, sizeof(float));
        uint64_t rng = 0xC25B1701ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * k, &rng, 0.25f);
        velri_test_fill_dtype(VELRI_DTYPE_F32, hw, m * k, &rng, 0.25f);
        velri_linear_desc ld = velri_desc_f32();
        ref_linear_run(&ld, rows, m, k, hx, k, nullptr, hw, k, nullptr, nullptr, hy_ref, m);

        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "c2 splitk g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * k, dev);
        velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m * k, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * m, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_LINEAR,
            .num_inputs = 2U,
            .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, k, k),
                       add_view_2d_strided(g, sw, VELRI_DTYPE_F32, m, k, k)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, m, m)},
            .dynamic_seq = false,
            .attr.linear.desc = ld,
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "c2 add splitk");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "c2 prep");
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, m * k * sizeof(float)), "c2 bw");
        CHECK_OK(velri_slot_create(plan, &slot), "c2 slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * k * sizeof(float)), "c2 bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * m * sizeof(float)), "c2 by");
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "c2 run");
        CHECK(velri_slot_last_run_graph_replays(slot) == 0U,
              "Split-K GEMM must not be bypassed by non-Split-K graph capture");
        CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, m, m) <= 5e-3,
              "c2 splitk gemm accuracy");
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(hx); free(hw); free(hy); free(hy_ref);
    }

    /* 21. Wave 3: Ring-buffered sliding-window SDPA across multiple wraps (prefill + captured decode). */
    for (int f16_pass = 0; f16_pass < (is_gpu ? 2 : 1); ++f16_pass) {
        const bool f16_kv = (f16_pass == 1);
        const uint32_t max_ctx = 128U, sw = 16U, chunk = 8U;
        const uint32_t nh = 4U, nkvh = 2U, hd = 64U, dim = nh * hd;
        const double tol = f16_kv ? 1e-2 : 2e-4;

        velri_graph *g_pre = nullptr, *g_dec = nullptr, *g_ref = nullptr;
        vtest_tensor_list w_pre, w_dec, w_ref;
        vtest_list_init(&w_pre);
        vtest_list_init(&w_dec);
        vtest_list_init(&w_ref);
        CHECK_OK(velri_graph_create(&g_pre), "w3 k pre g");
        CHECK_OK(velri_graph_create(&g_dec), "w3 k dec g");
        CHECK_OK(velri_graph_create(&g_ref), "w3 k ref g");

        velri_builder *bp = nullptr, *bd = nullptr, *br = nullptr;
        CHECK_OK(velri_b_create(g_pre, dev, dev, &bp), "w3 k bp create");
        CHECK_OK(velri_b_create(g_dec, dev, dev, &bd), "w3 k bd create");
        CHECK_OK(velri_b_create(g_ref, dev, dev, &br), "w3 k br create");

        const size_t xdims_p[2] = {chunk, dim};
        const size_t xdims_d[2] = {1U, dim};
        velri_tensor xp = velri_b_input(bp, VELRI_DTYPE_F32, 2U, xdims_p);
        xp.is_seq_dynamic = true;
        velri_tensor xd = velri_b_input(bd, VELRI_DTYPE_F32, 2U, xdims_d);
        xd.is_seq_dynamic = true;
        velri_tensor xr = velri_b_input(br, VELRI_DTYPE_F32, 2U, xdims_p);
        xr.is_seq_dynamic = true;

        vtest_dense_sdpa_cfg as = {
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
            .max_ctx = max_ctx, .sliding_window = sw, .ring_step_tokens = chunk,
            .causal = true, .f16_kv = f16_kv,
            .store_dev = dev, .kv_store_dev = dev, .id_base = 100ULL,
        };
        velri_tensor yp = vtest_emit_dense_sdpa(bp, xp, &as, &w_pre, nullptr, nullptr, nullptr);
        velri_tensor op_out = velri_b_output(bp, VELRI_DTYPE_F32, 2U, xdims_p);
        velri_op_desc cp_p = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yp.view_id}, .outputs = {op_out.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_pre, &cp_p, dev, nullptr), "w3 k pre out");

        velri_tensor yd = vtest_emit_dense_sdpa(bd, xd, &as, &w_dec, nullptr, nullptr, nullptr);
        velri_tensor od_out = velri_b_output(bd, VELRI_DTYPE_F32, 2U, xdims_d);
        velri_op_desc cp_d = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yd.view_id}, .outputs = {od_out.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_dec, &cp_d, dev, nullptr), "w3 k dec out");

        /* Unringed full max_ctx reference on the same device. */
        as.ring_step_tokens = max_ctx;
        velri_tensor yr = vtest_emit_dense_sdpa(br, xr, &as, &w_ref, nullptr, nullptr, nullptr);
        velri_tensor or_out = velri_b_output(br, VELRI_DTYPE_F32, 2U, xdims_p);
        velri_op_desc cp_r = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {yr.view_id}, .outputs = {or_out.view_id}, .dynamic_seq = true,
            .attr.axpby = {1.0f, 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g_ref, &cp_r, dev, nullptr), "w3 k ref out");
        CHECK_OK(velri_b_status(bp), "w3 k bp");
        CHECK_OK(velri_b_status(bd), "w3 k bd");
        CHECK_OK(velri_b_status(br), "w3 k br");
        velri_b_destroy(bp);
        velri_b_destroy(bd);
        velri_b_destroy(br);

        velri_plan *p_dec = nullptr, *p_pre = nullptr, *p_ref = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g_dec, nullptr, &p_dec), "w3 k dec plan");
        velri_plan_options sh_opt = {.share_weights_from = p_dec};
        CHECK_OK(velri_plan_prepare(ctx, g_pre, &sh_opt, &p_pre), "w3 k pre plan shared");
        CHECK_OK(velri_plan_prepare(ctx, g_ref, nullptr, &p_ref), "w3 k ref plan");

        velri_memory_report rd, rr;
        CHECK_OK(velri_plan_memory_report(p_dec, &rd), "w3 k dec rep");
        CHECK_OK(velri_plan_memory_report(p_ref, &rr), "w3 k ref rep");
        /* kv_slots = align16(16 + 8 - 1) = 32 vs max_ctx = 128 => 4x smaller KV state! */
        CHECK(rd.devices[dev].state_bytes * 4U == rr.devices[dev].state_bytes,
              "w3 k ring-KV shrinks GPU/CPU state_bytes by 4x");

        uint64_t rng = 0x3A17B901ULL + (uint64_t)f16_pass;
        float *wbuf = (float *)xcalloc(dim * dim, sizeof(float));
        velri_test_fill_dtype(VELRI_DTYPE_F32, wbuf, dim * dim, &rng, 0.08f);
        for (uint32_t i = 0U; i < w_dec.count; ++i) {
            size_t bsz = vtest_rec_bytes(&w_dec.items[i]);
            CHECK_OK(velri_plan_bind_weight_host(p_dec, w_dec.items[i].storage_id, wbuf, bsz),
                     "w3 k bind dec");
            CHECK_OK(velri_plan_bind_weight_host(p_ref, w_ref.items[i].storage_id, wbuf, bsz),
                     "w3 k bind ref");
        }

        velri_slot *s_dec = nullptr, *s_pre = nullptr, *s_ref = nullptr;
        CHECK_OK(velri_slot_create(p_dec, &s_dec), "w3 k s_dec");
        CHECK_OK(velri_slot_create_ex(p_pre, s_dec, VELRI_SLOT_NO_CAPTURE, &s_pre), "w3 k s_pre");
        CHECK_OK(velri_slot_create(p_ref, &s_ref), "w3 k s_ref");

        float *hx = (float *)xcalloc(chunk * dim, sizeof(float));
        float *hy = (float *)xcalloc(chunk * dim, sizeof(float));
        float *hy_ref = (float *)xcalloc(chunk * dim, sizeof(float));
        CHECK_OK(velri_slot_bind_host(s_pre, xp.storage_id, hx, chunk * dim * sizeof(float)), "b px");
        CHECK_OK(velri_slot_bind_host(s_pre, op_out.storage_id, hy, chunk * dim * sizeof(float)), "b py");
        CHECK_OK(velri_slot_bind_host(s_dec, xd.storage_id, hx, dim * sizeof(float)), "b dx");
        CHECK_OK(velri_slot_bind_host(s_dec, od_out.storage_id, hy, dim * sizeof(float)), "b dy");
        CHECK_OK(velri_slot_bind_host(s_ref, xr.storage_id, hx, chunk * dim * sizeof(float)), "b rx");
        CHECK_OK(velri_slot_bind_host(s_ref, or_out.storage_id, hy_ref, chunk * dim * sizeof(float)), "b ry");

        /* Prefill 8 chunks of 8 tokens (0..64, wrapping 2x) + 32 T=1 decode steps (64..96, wrapping 3x)! */
        for (uint32_t pos = 0U; pos < 96U;) {
            uint32_t step = (pos < 64U) ? chunk : 1U;
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, step * dim, &rng, 0.5f);
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = step,
                .has_kv_len = true, .kv_len_override = pos,
            };
            velri_slot *ring_slot = (step == 1U) ? s_dec : s_pre;
            CHECK_OK(velri_slot_run(ring_slot, &sp, nullptr), "w3 k ring run");
            CHECK(velri_slot_last_run_allocs(ring_slot) == 0U, "w3 k ring 0 hot allocs");
            if (is_gpu && step == 1U) {
                CHECK(velri_slot_last_run_graph_replays(s_dec) == 1U,
                      "w3 k Vulkan replays captured decode graph past ring wrap");
            }
            CHECK_OK(velri_slot_run(s_ref, &sp, nullptr), "w3 k ref run");
            double max_err = 0.0;
            for (uint32_t i = 0U; i < step * dim; ++i) {
                double e = fabs((double)hy[i] - (double)hy_ref[i]);
                if (e > max_err) max_err = e;
            }
            CHECK(max_err <= tol, "w3 k ring-KV matches full sliding-window across wraps");
            pos += step;
        }
        printf("  [PASS] [%s] Ring-buffered sliding-window SDPA (%s, 4x smaller KV, 3x wrap).\n",
               tag, f16_kv ? "F16KV" : "F32KV");

        free(hx);
        free(hy);
        free(hy_ref);
        free(wbuf);
        velri_slot_destroy(s_pre);
        velri_slot_destroy(s_dec);
        velri_slot_destroy(s_ref);
        velri_plan_destroy(p_pre);
        velri_plan_destroy(p_dec);
        velri_plan_destroy(p_ref);
        vtest_list_destroy(&w_pre);
        vtest_list_destroy(&w_dec);
        vtest_list_destroy(&w_ref);
        velri_graph_destroy(g_pre);
        velri_graph_destroy(g_dec);
        velri_graph_destroy(g_ref);
    }

    /* 22. Wave 3 Step 6: D=256 Flash SDPA (GEMM+q2 on CPU / KHR FA2 on GPU),
     * LayerNorm+QuantizeRow, GeLU-Tanh+QuantizeRow, and clamped (3-op+quant) Gated MLP. */
    verify_attention_case(ctx, dev, tag, "w3_s6_hd256_f32", 4U, 2U, 256U,
                          24U, 36U, 18U, 3U, 0U, true, false, 0U, false,
                          0x35600001ULL, VELRI_DTYPE_F32, false);
    verify_attention_case(ctx, dev, tag, "w3_s6_hd256_f16", 4U, 2U, 256U,
                          24U, 36U, 18U, 3U, 0U, true, false, 0U, false,
                          0x35600002ULL, VELRI_DTYPE_F16, false);
    {
        /* LayerNorm + QuantizeRow (both out-of-place and in-place). */
        const size_t rows = 4U, dim = 128U;
        uint64_t rng = 0x35600010ULL;
        for (int inplace = 0; inplace < 2; ++inplace) {
            float *hx = (float *)xcalloc(rows * dim, sizeof(float));
            float *hw = (float *)xcalloc(dim, sizeof(float));
            float *hb = (float *)xcalloc(dim, sizeof(float));
            float *hy = (float *)xcalloc(rows * dim, sizeof(float));
            int8_t *hq = (int8_t *)xcalloc(rows * dim, sizeof(int8_t));
            float *hs = (float *)xcalloc(rows, sizeof(float));
            float *hy_ref = (float *)xcalloc(rows * dim, sizeof(float));
            int8_t *hq_ref = (int8_t *)xcalloc(rows * dim, sizeof(int8_t));
            float *hs_ref = (float *)xcalloc(rows, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * dim, &rng, 2.0f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hw, dim, &rng, 1.0f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hb, dim, &rng, 0.5f);
            ref_layernorm_f32(rows, dim, 1e-5f, hx, dim, hw, hb, hy_ref, dim);
            ref_quantize_row_f32_i8(rows, dim, hy_ref, dim, hq_ref, dim, hs_ref);

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "s6 lnq g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * dim, dev);
            velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim, dev);
            velri_storage_id sb = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, dim, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * dim, dev);
            velri_storage_id sq = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I8, rows * dim, dev);
            velri_storage_id ss = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, dev);
            velri_view_id vx = add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, dim, dim);
            velri_view_id vw = add_view_1d(g, sw, VELRI_DTYPE_F32, dim, 0U);
            velri_view_id vb = add_view_1d(g, sb, VELRI_DTYPE_F32, dim, 0U);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, dim, dim);
            velri_view_id vq = add_view_2d_strided(g, sq, VELRI_DTYPE_I8, rows, dim, dim);
            velri_view_id vs = add_view_1d(g, ss, VELRI_DTYPE_F32, rows, 0U);

            velri_view_id ln_in = vx;
            if (inplace) {
                velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                    .inputs = {vx}, .outputs = {vy},
                                    .attr.axpby = {.alpha = 1.0f, .beta = 0.0f}};
                CHECK_OK(velri_graph_add_op(g, &cp, dev, nullptr), "s6 ln cp");
                ln_in = vy;
            }
            velri_op_desc ln = {.kind = VELRI_OP_LAYERNORM, .num_inputs = 3U, .num_outputs = 1U,
                                .inputs = {ln_in, vw, vb}, .outputs = {vy},
                                .attr.layernorm = {.eps = 1e-5f}};
            velri_op_desc qr = {.kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                                .inputs = {vy}, .outputs = {vq, vs}};
            CHECK_OK(velri_graph_add_op(g, &ln, dev, nullptr), "s6 ln");
            CHECK_OK(velri_graph_add_op(g, &qr, dev, nullptr), "s6 lnq");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "s6 lnq prep");
            CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, dim * sizeof(float)), "s6 lnq bw");
            CHECK_OK(velri_plan_bind_weight_host(plan, sb, hb, dim * sizeof(float)), "s6 lnq bb");
            CHECK_OK(velri_slot_create(plan, &slot), "s6 lnq slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * dim * sizeof(float)), "s6 lnq bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * dim * sizeof(float)), "s6 lnq by");
            CHECK_OK(velri_slot_bind_host(slot, sq, hq, rows * dim), "s6 lnq bq");
            CHECK_OK(velri_slot_bind_host(slot, ss, hs, rows * sizeof(float)), "s6 lnq bs");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "s6 lnq run");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "s6 lnq 0 allocs");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, dim, dim) <= 1e-4,
                  "s6 layernorm_quant y accuracy");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hs_ref, hs, 1U, rows, rows) <= 1e-5,
                  "s6 layernorm_quant scale accuracy");
            for (size_t i = 0U; i < rows * dim; ++i) {
                int diff = abs((int)hq[i] - (int)hq_ref[i]);
                CHECK(diff <= 1, "s6 layernorm_quant i8 accuracy");
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hx); free(hw); free(hb); free(hy); free(hq); free(hs);
            free(hy_ref); free(hq_ref); free(hs_ref);
        }

        /* Gated GeLU-Tanh + QuantizeRow AND clamped (3-op + quant) Gated SiLU + QuantizeRow. */
        const struct {
            velri_act_kind kind;
            float clamp;
        } gcases[2] = {
            {VELRI_ACT_GELU_TANH, 0.0f},
            {VELRI_ACT_SILU, 2.5f},
        };
        for (int ci = 0; ci < 2; ++ci) {
            const float clamp = gcases[ci].clamp;
            float *hg = (float *)xcalloc(rows * dim, sizeof(float));
            float *hu = (float *)xcalloc(rows * dim, sizeof(float));
            float *hy = (float *)xcalloc(rows * dim, sizeof(float));
            float *hu_out = (float *)xcalloc(rows * dim, sizeof(float));
            int8_t *hq = (int8_t *)xcalloc(rows * dim, sizeof(int8_t));
            float *hs = (float *)xcalloc(rows, sizeof(float));
            float *hy_ref = (float *)xcalloc(rows * dim, sizeof(float));
            float *hu_ref = (float *)xcalloc(rows * dim, sizeof(float));
            int8_t *hq_ref = (int8_t *)xcalloc(rows * dim, sizeof(int8_t));
            float *hs_ref = (float *)xcalloc(rows, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hg, rows * dim, &rng, 4.0f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hu, rows * dim, &rng, 4.0f);
            for (size_t i = 0U; i < rows * dim; ++i) {
                float gv = hg[i], uv = hu[i];
                if (clamp > 0.0f) {
                    if (gv > clamp) gv = clamp;
                    else if (gv < -clamp) gv = -clamp;
                    if (uv > clamp) uv = clamp;
                    else if (uv < -clamp) uv = -clamp;
                }
                hu_ref[i] = uv;
                hy_ref[i] = gv;
            }
            ref_activation_f32(gcases[ci].kind, rows * dim, hy_ref, hy_ref);
            for (size_t i = 0U; i < rows * dim; ++i) hy_ref[i] *= hu_ref[i];
            ref_quantize_row_f32_i8(rows, dim, hy_ref, dim, hq_ref, dim, hs_ref);

            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "s6 gq g");
            velri_storage_id sg = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * dim, dev);
            velri_storage_id su = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * dim, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * dim, dev);
            velri_storage_id suo = (clamp > 0.0f)
                                       ? add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * dim, dev)
                                       : 0U;
            velri_storage_id sq = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I8, rows * dim, dev);
            velri_storage_id ss = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows, dev);
            velri_view_id vg = add_view_2d_strided(g, sg, VELRI_DTYPE_F32, rows, dim, dim);
            velri_view_id vu = add_view_2d_strided(g, su, VELRI_DTYPE_F32, rows, dim, dim);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, dim, dim);
            velri_view_id vuo = (clamp > 0.0f)
                                    ? add_view_2d_strided(g, suo, VELRI_DTYPE_F32, rows, dim, dim)
                                    : vu;
            velri_view_id vq = add_view_2d_strided(g, sq, VELRI_DTYPE_I8, rows, dim, dim);
            velri_view_id vs = add_view_1d(g, ss, VELRI_DTYPE_F32, rows, 0U);

            velri_op_desc act0 = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {vg}, .outputs = {vy},
                                  .attr.activation = {.kind = gcases[ci].kind, .clamp_limit = clamp}};
            CHECK_OK(velri_graph_add_op(g, &act0, dev, nullptr), "s6 gq act0");
            if (clamp > 0.0f) {
                velri_op_desc act1 = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {vu}, .outputs = {vuo},
                                      .attr.activation = {.kind = VELRI_ACT_IDENTITY, .clamp_limit = clamp}};
                CHECK_OK(velri_graph_add_op(g, &act1, dev, nullptr), "s6 gq clamp_u");
            }
            velri_op_desc mul = {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                                 .inputs = {vy, vuo}, .outputs = {vy}};
            velri_op_desc qr = {.kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                                .inputs = {vy}, .outputs = {vq, vs}};
            CHECK_OK(velri_graph_add_op(g, &mul, dev, nullptr), "s6 gq mul");
            CHECK_OK(velri_graph_add_op(g, &qr, dev, nullptr), "s6 gq qr");

            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "s6 gq prep");
            CHECK_OK(velri_slot_create(plan, &slot), "s6 gq slot");
            CHECK_OK(velri_slot_bind_host(slot, sg, hg, rows * dim * sizeof(float)), "s6 gq bg");
            CHECK_OK(velri_slot_bind_host(slot, su, hu, rows * dim * sizeof(float)), "s6 gq bu");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * dim * sizeof(float)), "s6 gq by");
            if (clamp > 0.0f) {
                CHECK_OK(velri_slot_bind_host(slot, suo, hu_out, rows * dim * sizeof(float)), "s6 gq buo");
            }
            CHECK_OK(velri_slot_bind_host(slot, sq, hq, rows * dim), "s6 gq bq");
            CHECK_OK(velri_slot_bind_host(slot, ss, hs, rows * sizeof(float)), "s6 gq bs");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "s6 gq run");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "s6 gq 0 allocs");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hy_ref, hy, rows, dim, dim) <= 1e-4,
                  "s6 gated_act_quant y accuracy");
            if (clamp > 0.0f) {
                CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hu_ref, hu_out, rows, dim, dim) <= 1e-6,
                      "s6 gated_act_quant clamped up observable output");
            }
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hs_ref, hs, 1U, rows, rows) <= 1e-5,
                  "s6 gated_act_quant scale accuracy");
            for (size_t i = 0U; i < rows * dim; ++i) {
                int diff = abs((int)hq[i] - (int)hq_ref[i]);
                CHECK(diff <= 1, "s6 gated_act_quant i8 accuracy");
            }
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
            free(hg); free(hu); free(hy); free(hu_out); free(hq); free(hs);
            free(hy_ref); free(hu_ref); free(hq_ref); free(hs_ref);
        }
    }

    printf("  [PASS] %-14s — all 16 ops + Split-KV + 40-op DAG batch verified vs FP64 reference.\n", tag);
}

static void verify_vulkan_wave6_kernels(velri_context *ctx, velri_device_id dev, const char *tag) {
    /* W6.1: >256 KiB readback (1 MiB, vocab=262144) + GPU greedy argmax_f32 edge cases +
     * wide 2-pass Softmax (151936 & 262144) + 262144-vocab LINEAR + argmax. */
    {
        const size_t V = 262144U; /* 1 MiB F32 logits (> old 256 KiB IO/readback cap) */
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w6 argmax g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, V, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, V, dev);
        velri_op_desc cp = {
            .kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
            .inputs = {add_view_1d(g, sx, VELRI_DTYPE_F32, V, 0U)},
            .outputs = {add_view_1d(g, sy, VELRI_DTYPE_F32, V, 0U)},
            .attr.axpby = {.alpha = 1.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &cp, dev, nullptr), "w6 argmax copy");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 argmax prep");
        CHECK_OK(velri_slot_create(plan, &slot), "w6 argmax slot");

        float *hx = (float *)xcalloc(V, sizeof(float));
        float *hy = (float *)xcalloc(V, sizeof(float));
        uint64_t rng = 0x57617636ULL;
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, V, &rng, 5.0f);
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, V * sizeof(float)), "w6 argmax bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, V * sizeof(float)), "w6 argmax by");

        /* Full 1 MiB readback (>256 KiB cap) */
        CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 1MiB readback");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 1MiB readback 0 allocs");
        CHECK(hy[0] == hx[0] && hy[65536] == hx[65536] && hy[151936] == hx[151936] &&
                  hy[V - 1U] == hx[V - 1U],
              "w6 1MiB readback exact");

        /* GPU greedy argmax edge cases (captured tail_argmax_cmd: 0 allocs, replay == 1) */
        int32_t best = -1;
        velri_step_params sp_am = {.output_argmax_out = &best};

        /* Case A: unique max at 210003 */
        hx[210003] = 99.25f;
        best = -1;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax A");
        CHECK(best == 210003, "w6 argmax unique max");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 argmax A 0 allocs");
        CHECK(velri_slot_last_run_graph_replays(slot) == 1U, "w6 argmax A captured replay");

        /* Case B: exact tie between 77 and 250000 -> first index 77 */
        hx[77] = 150.0f;
        hx[250000] = 150.0f;
        best = -1;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax B");
        CHECK(best == 77, "w6 argmax tie returns first index");

        /* Case C: NaN logits -> rejects (best == -1, matching sampler.c first_maximum) */
        hx[0] = NAN;
        hx[50000] = NAN;
        hx[77] = 1.0f;
        hx[250000] = 1.0f;
        hx[199999] = 200.5f;
        best = 42;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax C");
        CHECK(best == -1 && isnan(hy[0]), "w6 argmax rejects NaN and falls back cleanly");

        /* Case D: +INF logits -> rejects (best == -1, matching sampler.c first_maximum) */
        hx[0] = 0.0f;
        hx[50000] = 0.0f;
        hx[12345] = INFINITY;
        hx[200000] = INFINITY;
        best = 42;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax D");
        CHECK(best == -1 && isinf(hy[12345]), "w6 argmax rejects +INF cleanly");

        /* Case E: all -INF -> rejects (best == -1, matching sampler.c first_maximum) */
        for (size_t i = 0U; i < V; ++i) hx[i] = -INFINITY;
        best = 42;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax E");
        CHECK(best == -1, "w6 argmax rejects all -INF cleanly");

        /* Case F: finite logits after bad logits -> slot healthy, returns exact index */
        hx[123456] = -10.0f;
        best = -1;
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 argmax F");
        CHECK(best == 123456, "w6 argmax recovers after bad logits");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 argmax F 0 allocs");

        free(hx);
        free(hy);
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* W6.1b: Wide Softmax (151936 & 262144) + 262144-vocab LINEAR + GPU argmax parity */
    {
        const size_t vocabs[2] = {151936U, 262144U};
        uint64_t rng = 0x57617637ULL;
        for (size_t vi = 0U; vi < 2U; ++vi) {
            const size_t V = vocabs[vi];
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "w6 sm g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, V, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, V, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 1U, V, V)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 1U, V, V)},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "w6 sm op");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 sm prep");
            CHECK_OK(velri_slot_create(plan, &slot), "w6 sm slot");
            float *hx = (float *)xcalloc(V, sizeof(float));
            float *hy = (float *)xcalloc(V, sizeof(float));
            float *href = (float *)xcalloc(V, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, V, &rng, 4.0f);
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, V * sizeof(float)), "w6 sm bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, V * sizeof(float)), "w6 sm by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 sm run");
            ref_softmax_f32(1U, V, hx, V, href, V);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 1U, V, V) <= 1e-5,
                  "w6 wide softmax accuracy");
            free(hx); free(hy); free(href);
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        /* 262144-vocab LM-head F32xF16W + GPU argmax matching CPU reference */
        const size_t V = 262144U, K = 16U;
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "w6 lm g");
        velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, K, dev);
        velri_storage_id sw = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F16, V * K, dev);
        velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, V, dev);
        velri_op_desc op = {
            .kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
            .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 1U, K, K),
                       add_view_2d_strided(g, sw, VELRI_DTYPE_F16, V, K, K)},
            .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 1U, V, V)},
            .attr.linear.desc = velri_desc_f32x_f16w(),
        };
        CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "w6 lm op");
        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 lm prep");
        float *hx = (float *)xcalloc(K, sizeof(float));
        velri_fp16 *hw = (velri_fp16 *)xcalloc(V * K, sizeof(velri_fp16));
        float *hy = (float *)xcalloc(V, sizeof(float));
        velri_test_fill_dtype(VELRI_DTYPE_F32, hx, K, &rng, 1.0f);
        velri_test_fill_dtype(VELRI_DTYPE_F16, hw, V * K, &rng, 0.5f);
        /* Plant clear winning row at 245001 */
        for (size_t k = 0U; k < K; ++k) {
            hw[245001U * K + k] = velri_f32_to_f16_scalar(hx[k] >= 0.0f ? 2.0f : -2.0f);
        }
        CHECK_OK(velri_plan_bind_weight_host(plan, sw, hw, V * K * sizeof(velri_fp16)), "w6 lm bw");
        CHECK_OK(velri_slot_create(plan, &slot), "w6 lm slot");
        CHECK_OK(velri_slot_bind_host(slot, sx, hx, K * sizeof(float)), "w6 lm bx");
        CHECK_OK(velri_slot_bind_host(slot, sy, hy, V * sizeof(float)), "w6 lm by");
        int32_t gpu_best = -1;
        velri_step_params sp_am = {.output_argmax_out = &gpu_best};
        CHECK_OK(velri_slot_run(slot, &sp_am, nullptr), "w6 lm argmax");
        CHECK(gpu_best == 245001, "w6 262k LM-head GPU argmax exact");
        CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 262k LM-head 0 allocs");
        free(hx); free(hw); free(hy);
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }

    /* W6.2: dim=4096 & dim=8192 RMSNorm/LayerNorm + chunked decode fusions (dim=4096, K=12288) */
    {
        uint64_t rng = 0x57617638ULL;
        const size_t dims[2] = {4096U, 8192U};
        for (size_t di = 0U; di < 2U; ++di) {
            const size_t D = dims[di];
            float *hx = (float *)xcalloc(2U * D, sizeof(float));
            float *hg = (float *)xcalloc(D, sizeof(float));
            float *hb = (float *)xcalloc(D, sizeof(float));
            float *hy = (float *)xcalloc(2U * D, sizeof(float));
            float *href = (float *)xcalloc(2U * D, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, 2U * D, &rng, 1.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hg, D, &rng, 1.0f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hb, D, &rng, 0.5f);

            /* RMSNorm (unit_offset=true) */
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "w6 rms g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 2U * D, dev);
            velri_storage_id sg = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U * D, dev);
            velri_op_desc op = {
                .kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 2U, D, D),
                           add_view_1d(g, sg, VELRI_DTYPE_F32, D, 0U)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 2U, D, D)},
                .attr.rmsnorm = {.eps = 1e-6f, .unit_offset = true},
            };
            CHECK_OK(velri_graph_add_op(g, &op, dev, nullptr), "w6 rms op");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 rms prep");
            CHECK_OK(velri_plan_bind_weight_host(plan, sg, hg, D * sizeof(float)), "w6 rms bg");
            CHECK_OK(velri_slot_create(plan, &slot), "w6 rms slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, 2U * D * sizeof(float)), "w6 rms bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, 2U * D * sizeof(float)), "w6 rms by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 rms run");
            ref_rmsnorm(VELRI_DTYPE_F32, VELRI_DTYPE_F32, 2U, D, 1e-6f, true, hx, D, hg, href, D);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 2U, D, D) <= 2e-5,
                  "w6 large-dim rmsnorm");
            velri_slot_destroy(slot); velri_plan_destroy(plan); velri_graph_destroy(g);

            /* LayerNorm */
            CHECK_OK(velri_graph_create(&g), "w6 ln g");
            sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 2U * D, dev);
            sg = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, dev);
            velri_storage_id sb = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, dev);
            sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 2U * D, dev);
            velri_op_desc ln = {
                .kind = VELRI_OP_LAYERNORM, .num_inputs = 3U, .num_outputs = 1U,
                .inputs = {add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 2U, D, D),
                           add_view_1d(g, sg, VELRI_DTYPE_F32, D, 0U),
                           add_view_1d(g, sb, VELRI_DTYPE_F32, D, 0U)},
                .outputs = {add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 2U, D, D)},
                .attr.layernorm = {.eps = 1e-5f},
            };
            CHECK_OK(velri_graph_add_op(g, &ln, dev, nullptr), "w6 ln op");
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 ln prep");
            CHECK_OK(velri_plan_bind_weight_host(plan, sg, hg, D * sizeof(float)), "w6 ln bg");
            CHECK_OK(velri_plan_bind_weight_host(plan, sb, hb, D * sizeof(float)), "w6 ln bb");
            CHECK_OK(velri_slot_create(plan, &slot), "w6 ln slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, 2U * D * sizeof(float)), "w6 ln bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, 2U * D * sizeof(float)), "w6 ln by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 ln run");
            ref_layernorm_f32(2U, D, 1e-5f, hx, D, hg, hb, href, D);
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 2U, D, D) <= 2e-5,
                  "w6 large-dim layernorm");
            velri_slot_destroy(slot); velri_plan_destroy(plan); velri_graph_destroy(g);
            free(hx); free(hg); free(hb); free(hy); free(href);
        }

        /* Fused Gemma-style RMSNorm(unit_offset=true) + Gate/Up BF16 + GeLU + Mul at dim=4096 */
        {
            const size_t D = 4096U, M = 256U;
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "w6 gemma mlp g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, D, dev);
            velri_storage_id sg = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, dev);
            velri_storage_id swg = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_BF16, M * D, dev);
            velri_storage_id swu = add_store(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_BF16, M * D, dev);
            velri_storage_id sn = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, D, dev);
            velri_storage_id sgate = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, M, dev);
            velri_storage_id sup = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, M, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, M, dev);
            velri_view_id vx = add_view_2d_strided(g, sx, VELRI_DTYPE_F32, 1U, D, D);
            velri_view_id vn = add_view_2d_strided(g, sn, VELRI_DTYPE_F32, 1U, D, D);
            velri_view_id vgate = add_view_2d_strided(g, sgate, VELRI_DTYPE_F32, 1U, M, M);
            velri_view_id vup = add_view_2d_strided(g, sup, VELRI_DTYPE_F32, 1U, M, M);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, 1U, M, M);
            velri_op_desc ops[5] = {
                {.kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vx, add_view_1d(g, sg, VELRI_DTYPE_F32, D, 0U)}, .outputs = {vn},
                 .attr.rmsnorm = {.eps = 1e-6f, .unit_offset = true}},
                {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vn, add_view_2d_strided(g, swg, VELRI_DTYPE_BF16, M, D, D)},
                 .outputs = {vgate}, .attr.linear.desc = velri_desc_f32x_bf16w()},
                {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vn, add_view_2d_strided(g, swu, VELRI_DTYPE_BF16, M, D, D)},
                 .outputs = {vup}, .attr.linear.desc = velri_desc_f32x_bf16w()},
                {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                 .inputs = {vgate}, .outputs = {vgate}, .attr.activation = {.kind = VELRI_ACT_GELU_TANH}},
                {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                 .inputs = {vgate, vup}, .outputs = {vy}},
            };
            for (size_t i = 0U; i < 5U; ++i) CHECK_OK(velri_graph_add_op(g, &ops[i], dev, nullptr), "w6 gemma op");

            float *hx = (float *)xcalloc(D, sizeof(float));
            float *hg = (float *)xcalloc(D, sizeof(float));
            velri_bf16 *hwg = (velri_bf16 *)xcalloc(M * D, sizeof(velri_bf16));
            velri_bf16 *hwu = (velri_bf16 *)xcalloc(M * D, sizeof(velri_bf16));
            float *hy = (float *)xcalloc(M, sizeof(float));
            float *hn = (float *)xcalloc(D, sizeof(float));
            float *hgate = (float *)xcalloc(M, sizeof(float));
            float *hup = (float *)xcalloc(M, sizeof(float));
            float *href = (float *)xcalloc(M, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, D, &rng, 0.5f);
            velri_test_fill_dtype(VELRI_DTYPE_F32, hg, D, &rng, 0.25f);
            velri_test_fill_dtype(VELRI_DTYPE_BF16, hwg, M * D, &rng, 0.05f);
            velri_test_fill_dtype(VELRI_DTYPE_BF16, hwu, M * D, &rng, 0.05f);

            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 gemma prep");
            CHECK_OK(velri_plan_bind_weight_host(plan, sg, hg, D * sizeof(float)), "w6 gemma bg");
            CHECK_OK(velri_plan_bind_weight_host(plan, swg, hwg, M * D * sizeof(velri_bf16)), "w6 gemma bwg");
            CHECK_OK(velri_plan_bind_weight_host(plan, swu, hwu, M * D * sizeof(velri_bf16)), "w6 gemma bwu");
            CHECK_OK(velri_slot_create(plan, &slot), "w6 gemma slot");
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, D * sizeof(float)), "w6 gemma bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, M * sizeof(float)), "w6 gemma by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 gemma run");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 gemma 0 allocs");
            CHECK(velri_slot_last_run_graph_replays(slot) == 1U, "w6 gemma captured replay");

            ref_rmsnorm(VELRI_DTYPE_F32, VELRI_DTYPE_F32, 1U, D, 1e-6f, true, hx, D, hg, hn, D);
            velri_linear_desc bfdesc = velri_desc_f32x_bf16w();
            ref_linear_run(&bfdesc, 1U, M, D, hn, D, nullptr, hwg, D, nullptr, nullptr, hgate, M);
            ref_linear_run(&bfdesc, 1U, M, D, hn, D, nullptr, hwu, D, nullptr, nullptr, hup, M);
            ref_activation_f32(VELRI_ACT_GELU_TANH, M, hgate, hgate);
            for (size_t j = 0U; j < M; ++j) href[j] = hgate[j] * hup[j];
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, href, hy, 1U, M, M) <= 2e-3,
                  "w6 gemma dim=4096 BF16 fused MLP accuracy");
            free(hx); free(hg); free(hwg); free(hwu);
            free(hy); free(hn); free(hgate); free(hup); free(href);
            velri_slot_destroy(slot); velri_plan_destroy(plan); velri_graph_destroy(g);
        }

        /* Chunked QuantizeRow + W8A8 GEMV with K=12288 (> old 8192 cap) */
        verify_quantized_gemv_outputs(ctx, dev, 12288U, ADD_RESIDUAL);
    }

    /* W6.3: Parameterized head_dim=128 (Llama-3/Qwen/Mistral) & head_dim=256 (Gemma)
     * FA2 prefill + grouped GQA Split-KV decode (F32 & F16 KV) */
    verify_attention_case(ctx, dev, tag, "vk_w6_hd128_f32", 8U, 2U, 128U,
                          128U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6001ULL, VELRI_DTYPE_F32, false);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd128_f32_fast", 8U, 2U, 128U,
                          128U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6011ULL, VELRI_DTYPE_F32, true);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd128_f16", 8U, 2U, 128U,
                          128U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6002ULL, VELRI_DTYPE_F16, false);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd128_f16_fast", 8U, 2U, 128U,
                          128U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6003ULL, VELRI_DTYPE_F16, true);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd256_f32", 4U, 2U, 256U,
                          64U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6004ULL, VELRI_DTYPE_F32, false);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd256_f32_fast", 4U, 2U, 256U,
                          64U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6014ULL, VELRI_DTYPE_F32, true);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd256_f16", 4U, 2U, 256U,
                          64U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6005ULL, VELRI_DTYPE_F16, false);
    verify_attention_case(ctx, dev, tag, "vk_w6_hd256_f16_fast", 4U, 2U, 256U,
                          64U, 600U, 512U, 5U, 0U, true, false, 0U, false,
                          0xA77E6015ULL, VELRI_DTYPE_F16, true);

    /* W6.4: ortho DCT table round-trip at q=27 (864, 1728) & q=97 (3104 > 64) with 0 hot allocs */
    {
        const size_t ortho_cols[3] = {864U, 1728U, 3104U};
        uint64_t rng = 0x57617639ULL;
        for (size_t bi = 0U; bi < 3U; ++bi) {
            const size_t rows = 3U, cols = ortho_cols[bi];
            velri_graph *g = nullptr;
            CHECK_OK(velri_graph_create(&g), "w6 ortho g");
            velri_storage_id sx = add_store(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, rows * cols, dev);
            velri_storage_id smid = add_store(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, rows * cols, dev);
            velri_storage_id sy = add_store(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, rows * cols, dev);
            velri_view_id vx = add_view_2d_strided(g, sx, VELRI_DTYPE_F32, rows, cols, cols);
            velri_view_id vm = add_view_2d_strided(g, smid, VELRI_DTYPE_F32, rows, cols, cols);
            velri_view_id vy = add_view_2d_strided(g, sy, VELRI_DTYPE_F32, rows, cols, cols);
            velri_op_desc fwd = {
                .kind = VELRI_OP_FWHT, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vx}, .outputs = {vm},
                .attr.fwht = {.block_size = 0U, .inverse = false},
            };
            velri_op_desc inv = {
                .kind = VELRI_OP_FWHT, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vm}, .outputs = {vy},
                .attr.fwht = {.block_size = 0U, .inverse = true},
            };
            CHECK_OK(velri_graph_add_op(g, &fwd, dev, nullptr), "w6 ortho fwd");
            CHECK_OK(velri_graph_add_op(g, &inv, dev, nullptr), "w6 ortho inv");
            velri_plan *plan = nullptr;
            velri_slot *slot = nullptr;
            CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "w6 ortho prep");
            CHECK_OK(velri_slot_create(plan, &slot), "w6 ortho slot");
            float *hx = (float *)xcalloc(rows * cols, sizeof(float));
            float *hy = (float *)xcalloc(rows * cols, sizeof(float));
            velri_test_fill_dtype(VELRI_DTYPE_F32, hx, rows * cols, &rng, 2.0f);
            CHECK_OK(velri_slot_bind_host(slot, sx, hx, rows * cols * sizeof(float)), "w6 ortho bx");
            CHECK_OK(velri_slot_bind_host(slot, sy, hy, rows * cols * sizeof(float)), "w6 ortho by");
            CHECK_OK(velri_slot_run(slot, nullptr, nullptr), "w6 ortho run");
            CHECK(velri_slot_last_run_allocs(slot) == 0U, "w6 ortho 0 hot allocs");
            CHECK(velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, hx, hy, rows, cols, cols) <= 2e-4,
                  "w6 ortho DCT round-trip");
            free(hx); free(hy);
            velri_slot_destroy(slot); velri_plan_destroy(plan); velri_graph_destroy(g);
        }
    }

    printf("  [PASS] %s Wave 6 scale-out (262k vocab+argmax, dim=4096/8192, K=12288, hd=128/256 FA2+Split-KV, ortho q=27).\n",
           tag);
}

int main(void) {
    printf("=== Velri-lib Unified Kernel Correctness Suite ===\n");
    uint32_t devices_tested = 0U;

    if (velri_builtin_backend_exists("cpu")) {
        verify_cpu_batch_preaccept_and_options();
        const char *vars[3] = {"base", "avx2", "avx512"};
        const char *vnames[3] = {"cpu:base", "cpu:avx2", "cpu:avx512"};
        size_t nvars = 1U;
#if defined(VELRI_X86_VARIANTS) && VELRI_X86_VARIANTS
        nvars = 3U;
#endif
        const char *cpu_only[1] = {"cpu"};
        for (size_t vi = 0U; vi < nvars; ++vi) {
            if (velri_backend_validate_option("cpu", "variant", vars[vi], nullptr, 0U) != VELRI_OK) {
                continue;
            }
            velri_backend_option opts[2] = {
                {.backend_name = "cpu", .key = "threads", .value = "4"},
                {.backend_name = "cpu", .key = "variant", .value = vars[vi]},
            };
            velri_context_config cfg = {
                .enabled_backends = cpu_only,
                .num_enabled_backends = 1U,
                .options = opts,
                .num_options = 2U,
            };
            velri_context *ctx = nullptr;
            CHECK_OK(velri_context_create(&cfg, &ctx), "cpu ctx");
            velri_device_id cpu_dev = 0U;
            CHECK_OK(velri_context_find_device(ctx, "cpu", 0U, &cpu_dev), "find cpu");
            devices_tested++;
            velri_device_caps caps;
            CHECK_OK(velri_context_device_caps(ctx, cpu_dev, &caps), "cpu caps");
            verify_all_ops_on_device(ctx, cpu_dev, vnames[vi], false);
            verify_scalar_w8a8_scale_binding(ctx, cpu_dev);
            verify_w8a8_overlap_direct_order(vars[vi]);
            verify_w8a8_weight_packing(ctx, cpu_dev, caps.variant_info);
            /* Regression for MR==6 4-row tail at mc == VELRI_MC - 1 (263) with multi-K accumulation. */
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F32 MC-1 tail (rows=263, k=200)",
                              velri_desc_f32(), 263U, 128U, 200U, 0U, 0U, 0U, false, 1e-3, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F32 MC-1 tail + bias (rows=263, k=200)",
                              velri_desc_f32(), 263U, 128U, 200U, 0U, 0U, 0U, true, 1e-3, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F64 MC-1 tail (rows=263, k=200)",
                              velri_desc_f64(), 263U, 64U, 200U, 0U, 0U, 0U, false, 1e-11, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "BF16->F32 MC-1 tail (rows=263, k=200)",
                              velri_desc_bf16(VELRI_DTYPE_F32), 263U, 128U, 200U, 0U, 0U, 0U, true,
                              2e-2, LINEAR_RANDOM);
            /* Regression for large-batch 5-loop BLIS path (rows > VELRI_MC) with odd tails & strides. */
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F32 large-batch BLIS odd tails",
                              velri_desc_f32(), 527U, 131U, 200U, 3U, 5U, 7U, true, 2e-3, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F64 large-batch BLIS odd tails",
                              velri_desc_f64(), 773U, 131U, 200U, 3U, 5U, 7U, true, 1e-11, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F16->F32 large-batch BLIS odd tails",
                              velri_desc_f16(VELRI_DTYPE_F32), 527U, 131U, 200U, 3U, 5U, 7U, true,
                              2e-2, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "BF16->F32 large-batch BLIS odd tails",
                              velri_desc_bf16(VELRI_DTYPE_F32), 527U, 131U, 200U, 3U, 5U, 7U, true,
                              2e-2, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F32xF16 large-batch BLIS odd tails",
                              velri_desc_f32x_f16w(), 527U, 131U, 200U, 3U, 5U, 7U, true,
                              2e-2, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "F32xBF16 large-batch BLIS odd tails",
                              velri_desc_f32x_bf16w(), 527U, 131U, 200U, 3U, 5U, 7U, false,
                              2e-2, LINEAR_RANDOM);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "W8A8 raw GEMV wrapping sum",
                              velri_desc_w8a8_f32(), 1U, 64U, 132160U, 3U, 5U, 7U, true,
                              0.0, LINEAR_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "W8A8 raw C23 panels",
                              velri_desc_w8a8_f32(), 7U, 256U, 320U, 3U, 5U, 7U, true,
                              0.0, LINEAR_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 C23 panels",
                              velri_desc_w8a8_f32(), 7U, 256U, 320U, 0U, 5U, 7U, false,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 decode from aligned panels",
                              velri_desc_w8a8_f32(), 1U, 256U, 320U, 0U, 5U, 7U, true,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 row and depth block tails",
                              velri_desc_w8a8_f32(), 131U, 256U, 576U, 3U, 5U, 7U, true,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 partial worker panel and wrapping sum",
                              velri_desc_w8a8_f32(), 4U, 64U, 132160U, 0U, 3U, 1U, true,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 guarded final tile",
                              velri_desc_w8a8_f32(), 8U, 101U, 125U, 0U, 3U, 5U, false,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 joined panels and tails",
                              velri_desc_w8a8_f32(), 17U, 1031U, 259U, 3U, 5U, 7U, true,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 GEMV signed overflow",
                              velri_desc_w8a8_f32(), 3U, 9U, 132105U, 2U, 4U, 5U, false,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            verify_linear_one(ctx, cpu_dev, vnames[vi], "packed W8A8 GEMM signed overflow",
                              velri_desc_w8a8_f32(), 14U, 5U, 132106U, 1U, 5U, 7U, true,
                              0.0, LINEAR_PACKED_W8A8_EXTREMES);
            velri_context_destroy(ctx);
        }
    }

    if (velri_builtin_backend_exists("vulkan")) {
        const char *vk_only[1] = {"vulkan"};
        /* Strict 32-bit prefill matmul checks exact FP32/FP22 kernels; LINEAR_F16_MATMUL
         * explicitly exercises the default 16-bit CoopMat prefill path. */
        velri_backend_option strict_opts[1] = {
            {.backend_name = "vulkan", .key = "prefill-matmul-bits", .value = "32"},
        };
        velri_context_config vcfg = {
            .enabled_backends = vk_only,
            .num_enabled_backends = 1U,
            .options = strict_opts,
            .num_options = 1U,
        };
        velri_context *vctx = nullptr;
        CHECK_OK(velri_context_create(&vcfg, &vctx), "vk ctx");
        velri_device_id vk_dev = 0U;
        if (velri_context_find_device(vctx, "vulkan", 0U, &vk_dev) == VELRI_OK) {
            devices_tested++;
            velri_device_caps caps;
            CHECK_OK(velri_context_device_caps(vctx, vk_dev, &caps), "vk caps");
            printf("  Vulkan GPU: %s (UMA=%d, VRAM=%.1f GiB, align=%zu)\n", caps.device_name,
                   (int)caps.is_uma, (double)caps.mem_total_bytes / (1024.0 * 1024.0 * 1024.0),
                   caps.min_align_bytes);
            verify_all_ops_on_device(vctx, vk_dev, "vulkan:0", true);
            verify_vulkan_wave6_kernels(vctx, vk_dev, "vulkan:0");
        } else {
            printf("  [SKIP] vulkan:0 (no Vulkan 1.3 GPU available at runtime).\n");
        }
        if (velri_context_find_device(vctx, "vulkan", 1U, &vk_dev) == VELRI_OK) {
            devices_tested++;
            verify_linear_one(vctx, vk_dev, "vulkan:1", "first use of secondary device",
                              velri_desc_f32(), 1U, 4U, 8U, 0U, 0U, 0U, false, 1e-4, LINEAR_RANDOM);
        }
        velri_context_destroy(vctx);
    }

    if (devices_tested == 0U) {
        printf("=== Unified Kernel Tests SKIPPED (no configured backend device available) ===\n");
        return 77;
    }

    printf("=== All Unified Kernel Tests PASSED ===\n");
    return 0;
}
