#include "core/minimal_matops_backend.h"
#include "reference.h"
#include "velri_lib/backend_util.h"
#include "velri_lib/velri_lib.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Parameterized Backend Conformance Suite (T0 / T1 / T2).
 *
 * Parameterized solely by device handle / backend vtable discovered through `velri_context`:
 * compares every registered backend (CPU, Vulkan if present, minimal_matops) against the
 * pure-20-MatOps T0 reference (`minimal_matops_backend.c`) across:
 *   - All 20 pure MatOps (`LINEAR`, `BATCHED_MATMUL`, `RMSNORM`, `LAYERNORM`, `ROPE`,
 *     `ACTIVATION`, `SOFTMAX`, `MASK`, `VEC_AXPBY`, `VEC_MUL`, `FWHT`, `QUANTIZE_ROW`,
 *     `GATHER`, `SLICE_READ`, `SLICE_WRITE`, `CONV1D`, `DELTA_RULE`, `TOPK`,
 *     `INDEXED_LINEAR`, `AXIS_OP`)
 *   - All 9 semantic regions (`SDPA`, `ADD_RMSNORM`, `NORM_QUANT`, `GATED_ACT`,
 *     `MULTI_LINEAR`, `ROPE_QK`, `QKV_PROJ`, `GATED_MLP`, `LINEAR_RESIDUAL`)
 *   - Dtypes (F32 mandatory, F16 where supported, I8 quant epilogue / W8A8 where supported)
 *   - Shapes including non-multiples of 4 and 32 (e.g. T={1,3,5}, D={13,37,64})
 *   - Backend tier capability reporting and T1/T2 scratch-elimination invariants
 */

#define CONF_CHECK(cond, msg)                                                                     \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                     \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

#define CONF_OK(expr, msg)                                                                        \
    do {                                                                                          \
        velri_status _st = (expr);                                                                \
        if (_st != VELRI_OK) {                                                                    \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg),          \
                    (int)_st);                                                                    \
            exit(1);                                                                              \
        }                                                                                         \
    } while (0)

static uint64_t conf_rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13U;
    x ^= x >> 7U;
    x ^= x << 17U;
    *s = x;
    return x;
}

static void fill_f32(float *dst, size_t n, uint64_t *rng, float scale) {
    for (size_t i = 0U; i < n; ++i) {
        double u = (double)(conf_rng_next(rng) & 0xFFFFFFULL) / (double)0xFFFFFFULL;
        dst[i] = (float)((u * 2.0 - 1.0) * (double)scale);
    }
}

static void fill_dtype(velri_dtype dt, void *dst, size_t n, uint64_t *rng, float scale) {
    if (dt == VELRI_DTYPE_F32) {
        fill_f32((float *)dst, n, rng, scale);
    } else if (dt == VELRI_DTYPE_F16) {
        velri_fp16 *p = (velri_fp16 *)dst;
        for (size_t i = 0U; i < n; ++i) {
            double u = (double)(conf_rng_next(rng) & 0xFFFFFFULL) / (double)0xFFFFFFULL;
            p[i] = velri_f32_to_f16_scalar((float)((u * 2.0 - 1.0) * (double)scale));
        }
    } else if (dt == VELRI_DTYPE_BF16) {
        velri_bf16 *p = (velri_bf16 *)dst;
        for (size_t i = 0U; i < n; ++i) {
            double u = (double)(conf_rng_next(rng) & 0xFFFFFFULL) / (double)0xFFFFFFULL;
            p[i] = velri_f32_to_bf16_scalar((float)((u * 2.0 - 1.0) * (double)scale));
        }
    } else if (dt == VELRI_DTYPE_I8) {
        int8_t *p = (int8_t *)dst;
        for (size_t i = 0U; i < n; ++i) {
            p[i] = (int8_t)((int)(conf_rng_next(rng) % 127ULL) - 63);
        }
    } else {
        CONF_CHECK(false, "unsupported fill_dtype");
    }
}

static void fill_rope_tables(float *cos_t, float *sin_t, size_t max_pos, size_t half_dim) {
    for (size_t p = 0U; p < max_pos; ++p) {
        for (size_t j = 0U; j < half_dim; ++j) {
            double freq = 1.0 / pow(10000.0, (double)(2U * j) / (double)(2U * half_dim));
            double ang = (double)p * freq;
            cos_t[p * half_dim + j] = (float)cos(ang);
            sin_t[p * half_dim + j] = (float)sin(ang);
        }
    }
}

static void check_f32_close(const float *got, const float *ref, size_t n, float atol, float rtol,
                            const char *label) {
    for (size_t i = 0U; i < n; ++i) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            fprintf(stderr, "FAIL [%s]: non-finite at idx=%zu (got=%g ref=%g)\n", label, i,
                    (double)got[i], (double)ref[i]);
            exit(1);
        }
        float diff = fabsf(got[i] - ref[i]);
        float tol = atol + rtol * fabsf(ref[i]);
        if (diff > tol) {
            fprintf(stderr, "FAIL [%s]: idx=%zu got=%.6g ref=%.6g diff=%.6g tol=%.6g\n", label, i,
                    (double)got[i], (double)ref[i], (double)diff, (double)tol);
            exit(1);
        }
    }
}

static void check_f16_close(const velri_fp16 *got, const velri_fp16 *ref, size_t n, float atol,
                            float rtol, const char *label) {
    for (size_t i = 0U; i < n; ++i) {
        float g = velri_f16_to_f32_scalar(got[i]);
        float r = velri_f16_to_f32_scalar(ref[i]);
        if (!isfinite(g) || !isfinite(r)) {
            fprintf(stderr, "FAIL [%s]: non-finite f16 at idx=%zu\n", label, i);
            exit(1);
        }
        float diff = fabsf(g - r);
        float tol = atol + rtol * fabsf(r);
        if (diff > tol) {
            fprintf(stderr, "FAIL [%s]: f16 idx=%zu got=%.6g ref=%.6g diff=%.6g tol=%.6g\n", label,
                    i, (double)g, (double)r, (double)diff, (double)tol);
            exit(1);
        }
    }
}

static void check_quant_close(const int8_t *q_got, const float *s_got, const int8_t *q_ref,
                              const float *s_ref, size_t rows, size_t cols, const char *label) {
    check_f32_close(s_got, s_ref, rows, 1e-5f, 1e-3f, label);
    size_t non_exact_elems = 0U;
    size_t non_exact_diff1 = 0U;
    for (size_t r = 0U; r < rows; ++r) {
        const bool scale_bit_eq = (memcmp(&s_got[r], &s_ref[r], sizeof(float)) == 0);
        for (size_t c = 0U; c < cols; ++c) {
            const size_t idx = r * cols + c;
            const int diff = abs((int)q_got[idx] - (int)q_ref[idx]);
            if (scale_bit_eq) {
                if (diff != 0) {
                    fprintf(stderr,
                            "FAIL [%s]: bit-equal scale row %zu col %zu i8 mismatch got=%d "
                            "ref=%d (scale=%g)\n",
                            label, r, c, (int)q_got[idx], (int)q_ref[idx], (double)s_got[r]);
                    exit(1);
                }
            } else {
                non_exact_elems++;
                if (diff > 1) {
                    fprintf(stderr, "FAIL [%s]: i8 (%zu,%zu) got=%d ref=%d s_got=%g s_ref=%g\n",
                            label, r, c, (int)q_got[idx], (int)q_ref[idx], (double)s_got[r],
                            (double)s_ref[r]);
                    exit(1);
                }
                if (diff == 1) {
                    non_exact_diff1++;
                }
            }
        }
    }
    if (non_exact_elems > 0U && non_exact_diff1 * 100U > non_exact_elems) {
        fprintf(stderr, "FAIL [%s]: %zu/%zu (>1%%) i8 elements differed by 1\n", label,
                non_exact_diff1, non_exact_elems);
        exit(1);
    }
}

static const float k_conf_f32_sentinel = 12345.25f;
static const float k_conf_scale_sentinel = 777.5f;
static const int8_t k_conf_i8_sentinel = (int8_t)0x5A;

static void fill_f32_const(float *dst, size_t n, float val) {
    for (size_t i = 0U; i < n; ++i) {
        dst[i] = val;
    }
}

static void check_f32_exact_const(const float *buf, size_t start, size_t end, float val,
                                  const char *label) {
    for (size_t i = start; i < end; ++i) {
        if (memcmp(&buf[i], &val, sizeof(float)) != 0) {
            fprintf(stderr, "FAIL [%s]: tail idx=%zu overwritten (got=%g expected=%g)\n", label, i,
                    (double)buf[i], (double)val);
            exit(1);
        }
    }
}

static void check_f32_exact_buf(const float *got, const float *expected, size_t start, size_t end,
                                const char *label) {
    for (size_t i = start; i < end; ++i) {
        if (memcmp(&got[i], &expected[i], sizeof(float)) != 0) {
            fprintf(stderr, "FAIL [%s]: tail idx=%zu modified (got=%g expected=%g)\n", label, i,
                    (double)got[i], (double)expected[i]);
            exit(1);
        }
    }
}

static void check_i8_exact_const(const int8_t *buf, size_t start, size_t end, int8_t val,
                                 const char *label) {
    for (size_t i = start; i < end; ++i) {
        if (buf[i] != val) {
            fprintf(stderr, "FAIL [%s]: tail i8 idx=%zu overwritten (got=%d expected=%d)\n", label,
                    i, (int)buf[i], (int)val);
            exit(1);
        }
    }
}

/* ---- Generic Graph Runner Helper ---- */

typedef struct {
    velri_storage_id sid;
    const void *host_ro;
    void *host_rw;
    size_t bytes;
    bool is_weight;
    bool is_state;
} conf_binding;

enum { CONF_MAX_BINDINGS = 24 };

typedef struct {
    conf_binding items[CONF_MAX_BINDINGS];
    uint32_t count;
} conf_bind_list;

static void bind_add_weight(conf_bind_list *bl, velri_storage_id sid, const void *ptr,
                            size_t bytes) {
    CONF_CHECK(bl->count < CONF_MAX_BINDINGS, "bind_list cap");
    bl->items[bl->count++] =
        (conf_binding){.sid = sid, .host_ro = ptr, .bytes = bytes, .is_weight = true};
}

static void bind_add_io(conf_bind_list *bl, velri_storage_id sid, void *ptr, size_t bytes) {
    CONF_CHECK(bl->count < CONF_MAX_BINDINGS, "bind_list cap");
    bl->items[bl->count++] = (conf_binding){.sid = sid, .host_rw = ptr, .bytes = bytes};
}

static void bind_add_state(conf_bind_list *bl, velri_storage_id sid, void *ptr, size_t bytes) {
    CONF_CHECK(bl->count < CONF_MAX_BINDINGS, "bind_list cap");
    bl->items[bl->count++] =
        (conf_binding){.sid = sid, .host_rw = ptr, .bytes = bytes, .is_state = true};
}

static velri_status run_graph_once_flags(velri_context *ctx, velri_graph *g,
                                         const conf_bind_list *bl, const velri_step_params *sp,
                                         uint32_t plan_flags, size_t *out_scratch_unpacked,
                                         velri_device_id scratch_dev, uint32_t *out_region_steps) {
    if (out_region_steps) {
        *out_region_steps = 0U;
    }
    uint32_t dry_regions = 0U;
    bool have_dry = false;
    if (out_region_steps) {
        velri_plan *dry_plan = nullptr;
        velri_status dst =
            velri_plan_prepare_ex(ctx, g, nullptr, plan_flags | VELRI_PLAN_DRY_RUN, &dry_plan);
        if (dst != VELRI_OK) {
            return dst;
        }
        dry_regions = velri_plan_region_step_count(dry_plan);
        have_dry = true;
        velri_plan_destroy(dry_plan);
    }

    velri_plan *plan = nullptr;
    velri_status st = velri_plan_prepare_ex(ctx, g, nullptr, plan_flags, &plan);
    if (st != VELRI_OK) {
        return st;
    }
    if (out_region_steps) {
        uint32_t real_regions = velri_plan_region_step_count(plan);
        if (have_dry) {
            CONF_CHECK(dry_regions == real_regions,
                       "query_region (dry-run) and prepare_region collapsed counts must agree");
        }
        *out_region_steps = real_regions;
    }
    if (out_scratch_unpacked) {
        velri_memory_report rep;
        CONF_OK(velri_plan_memory_report(plan, &rep), "memory_report");
        *out_scratch_unpacked = rep.devices[scratch_dev].scratch_unpacked_bytes;
    }
    for (uint32_t i = 0U; i < bl->count; ++i) {
        if (bl->items[i].is_weight) {
            CONF_OK(velri_plan_bind_weight_host(plan, bl->items[i].sid, bl->items[i].host_ro,
                                                bl->items[i].bytes),
                    "bind weight");
        }
    }
    velri_slot *slot = nullptr;
    CONF_OK(velri_slot_create(plan, &slot), "slot_create");
    for (uint32_t i = 0U; i < bl->count; ++i) {
        if (!bl->items[i].is_weight) {
            CONF_OK(velri_slot_bind_host(slot, bl->items[i].sid, bl->items[i].host_rw,
                                         bl->items[i].bytes),
                    "bind io/state");
            if (bl->items[i].is_state) {
                CONF_OK(velri_slot_sync_state_from_host(slot, bl->items[i].sid), "sync state");
            }
        }
    }
    st = velri_slot_run(slot, sp, nullptr);
    if (st == VELRI_OK) {
        for (uint32_t i = 0U; i < bl->count; ++i) {
            if (bl->items[i].is_state) {
                CONF_OK(velri_slot_sync_state_to_host(slot, bl->items[i].sid), "read state");
            }
        }
    }
    velri_slot_destroy(slot);
    velri_plan_destroy(plan);
    return st;
}

static velri_status run_graph_once_ex(velri_context *ctx, velri_graph *g, const conf_bind_list *bl,
                                      const velri_step_params *sp, size_t *out_scratch_unpacked,
                                      velri_device_id scratch_dev, uint32_t *out_region_steps) {
    return run_graph_once_flags(ctx, g, bl, sp, 0U, out_scratch_unpacked, scratch_dev,
                                out_region_steps);
}

static velri_status run_graph_once(velri_context *ctx, velri_graph *g, const conf_bind_list *bl,
                                   const velri_step_params *sp, size_t *out_scratch_unpacked,
                                   velri_device_id scratch_dev) {
    return run_graph_once_ex(ctx, g, bl, sp, out_scratch_unpacked, scratch_dev, nullptr);
}

static velri_storage_id add_storage(velri_graph *g, velri_storage_kind kind, velri_dtype dt,
                                    size_t elems, velri_device_id dev) {
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dt,
        .byte_size = elems * velri_dtype_bytes(dt),
        .device_id = dev,
    };
    velri_storage_id sid = VELRI_INVALID_ID;
    CONF_OK(velri_graph_add_storage(g, &sd, &sid), "add_storage");
    return sid;
}

static velri_view_id add_view(velri_graph *g, velri_storage_id sid, velri_dtype dt, uint32_t rank,
                              const size_t *dims) {
    velri_tensor_view tv;
    CONF_OK(velri_tensor_view_contiguous(sid, dt, rank, dims, 0U, &tv), "view_contiguous");
    velri_view_id vid = VELRI_INVALID_ID;
    CONF_OK(velri_graph_add_view(g, &tv, &vid), "add_view");
    return vid;
}

/* ---- 1. Tier Capability Consistency (Backed by query_region + prepare_region) ---- */

static velri_graph *build_canonical_region_graph(velri_device_id dev, velri_region_kind kind) {
    velri_graph *g = nullptr;
    CONF_OK(velri_graph_create(&g), "canon region g");
    velri_builder *b = nullptr;
    CONF_OK(velri_b_create(g, dev, dev, &b), "canon region b");
    const size_t d2[2] = {4U, 64U};
    const size_t d1[1] = {64U};
    switch (kind) {
    case VELRI_REGION_SDPA: {
        const size_t dq[2] = {4U, 4U * 32U}, dkv[2] = {4U, 2U * 32U}, dc[3] = {16U, 2U, 32U};
        velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
        velri_tensor k = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
        velri_tensor v = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
        velri_tensor kc = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 3U, dc, 0U);
        velri_tensor vc = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 3U, dc, 0U);
        const velri_sdpa_params sp = {
            .n_heads = 4U, .n_kv_heads = 2U, .head_dim_k = 32U, .head_dim_v = 32U, .causal = true};
        (void)velri_region_sdpa(b, q, k, v, kc, vc, &sp);
        break;
    }
    case VELRI_REGION_ADD_RMSNORM: {
        velri_tensor r = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, d2, 0U);
        velri_tensor d = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
        velri_tensor w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1);
        const velri_add_rmsnorm_params p = {.eps = 1e-5f, .unit_offset = false, .quantize_out = false};
        (void)velri_region_add_rmsnorm(b, r, d, w, &p, nullptr, nullptr, nullptr);
        break;
    }
    case VELRI_REGION_NORM_QUANT: {
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
        velri_tensor w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1);
        const velri_norm_quant_params p = {.is_layernorm = false, .eps = 1e-5f};
        velri_tensor q = VELRI_TENSOR_NONE, s = VELRI_TENSOR_NONE;
        (void)velri_region_norm_quant(b, x, w, VELRI_TENSOR_NONE, &p, &q, &s);
        break;
    }
    case VELRI_REGION_GATED_ACT: {
        velri_tensor gate = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
        velri_tensor up = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
        const velri_gated_act_params p = {.act_kind = VELRI_ACT_SILU};
        (void)velri_region_gated_act(b, gate, up, &p, nullptr, nullptr);
        break;
    }
    case VELRI_REGION_MULTI_LINEAR: {
        /* 2-way W8A8 [1, 64] x [64, 64]: 16B aligned, eligible on both CPU and Vulkan. */
        const size_t dx[2] = {1U, 64U}, dxs[1] = {1U}, dw[2] = {64U, 64U}, dws[1] = {64U};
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
        CONF_CHECK(velri_region_multi_linear(b, x, xs, projs, 2U, ys), "canon MULTI_LINEAR");
        break;
    }
    case VELRI_REGION_ROPE_QK: {
        const size_t dq[3] = {4U, 4U, 32U}, dk[3] = {4U, 2U, 32U}, dt[2] = {16U, 16U};
        velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 3U, dq);
        velri_tensor k = velri_b_input(b, VELRI_DTYPE_F32, 3U, dk);
        velri_tensor ct = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dt);
        velri_tensor st = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dt);
        const velri_rope_qk_params rp = {
            .rotary_dim = 32U, .pos_offset = 0U, .mode = VELRI_ROPE_HALF, .inplace = false};
        velri_tensor qo = VELRI_TENSOR_NONE, ko = VELRI_TENSOR_NONE;
        CONF_CHECK(velri_region_rope_qk(b, q, k, ct, st, &rp, &qo, &ko), "canon ROPE_QK");
        break;
    }
    case VELRI_REGION_QKV_PROJ: {
        /* Single outer QKV_PROJ tag (without inner child tags) so non-QKV backends report 0
         * collapsed steps even if they claim inner ROPE_QK / MULTI_LINEAR. */
        const size_t dx[2] = {1U, 64U}, dwq[2] = {64U, 64U}, dwkv[2] = {32U, 64U};
        const size_t dq3[3] = {1U, 4U, 16U}, dk3[3] = {1U, 2U, 16U}, dt[2] = {16U, 8U};
        velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 64U, dev);
        velri_storage_id swq = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 64U * 64U, dev);
        velri_storage_id swk = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 32U * 64U, dev);
        velri_storage_id swv = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 32U * 64U, dev);
        velri_storage_id sct = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 16U * 8U, dev);
        velri_storage_id sst = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 16U * 8U, dev);
        velri_storage_id sq = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, 64U, dev);
        velri_storage_id sk = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, 32U, dev);
        velri_storage_id sv = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, 32U, dev);
        velri_view_id vx = add_view(g, sx, VELRI_DTYPE_F32, 2U, dx);
        velri_view_id vwq = add_view(g, swq, VELRI_DTYPE_F32, 2U, dwq);
        velri_view_id vwk = add_view(g, swk, VELRI_DTYPE_F32, 2U, dwkv);
        velri_view_id vwv = add_view(g, swv, VELRI_DTYPE_F32, 2U, dwkv);
        velri_view_id vct = add_view(g, sct, VELRI_DTYPE_F32, 2U, dt);
        velri_view_id vst = add_view(g, sst, VELRI_DTYPE_F32, 2U, dt);
        const size_t dq2[2] = {1U, 64U}, dkv2[2] = {1U, 32U};
        velri_view_id vq = add_view(g, sq, VELRI_DTYPE_F32, 2U, dq2);
        velri_view_id vk = add_view(g, sk, VELRI_DTYPE_F32, 2U, dkv2);
        velri_view_id vv = add_view(g, sv, VELRI_DTYPE_F32, 2U, dkv2);
        velri_view_id vq3 = add_view(g, sq, VELRI_DTYPE_F32, 3U, dq3);
        velri_view_id vk3 = add_view(g, sk, VELRI_DTYPE_F32, 3U, dk3);
        velri_node_id n0 = VELRI_INVALID_ID, n4 = VELRI_INVALID_ID;
        velri_op_desc lq = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwq}, .outputs = {vq},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc lk = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwk}, .outputs = {vk},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc lv = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwv}, .outputs = {vv},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc rq = {.kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
                            .inputs = {vq3, vct, vst}, .outputs = {vq3},
                            .attr.rope = {.rotary_dim = 16U, .mode = VELRI_ROPE_HALF}};
        velri_op_desc rk = {.kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
                            .inputs = {vk3, vct, vst}, .outputs = {vk3},
                            .attr.rope = {.rotary_dim = 16U, .mode = VELRI_ROPE_HALF}};
        CONF_OK(velri_graph_add_op(g, &lq, dev, &n0), "canon qkv lq");
        CONF_OK(velri_graph_add_op(g, &lk, dev, nullptr), "canon qkv lk");
        CONF_OK(velri_graph_add_op(g, &lv, dev, nullptr), "canon qkv lv");
        CONF_OK(velri_graph_add_op(g, &rq, dev, nullptr), "canon qkv rq");
        CONF_OK(velri_graph_add_op(g, &rk, dev, &n4), "canon qkv rk");
        velri_graph_region reg = {
            .kind = VELRI_REGION_QKV_PROJ, .first_node = n0, .last_node = n4,
            .num_inputs = 13U, .num_outputs = 3U,
            .inputs = {vx, VELRI_INVALID_ID, vwq, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vwk, VELRI_INVALID_ID, VELRI_INVALID_ID, vwv, VELRI_INVALID_ID,
                       VELRI_INVALID_ID, vct, vst},
            .outputs = {vq, vk, vv},
            .attr.qkv_proj = {.desc = velri_desc_f32(), .n_heads = 4U, .n_kv_heads = 2U,
                              .head_dim = 16U, .rotary_dim = 16U, .pos_offset = 0U,
                              .rope_mode = VELRI_ROPE_HALF, .has_rope = true},
        };
        CONF_OK(velri_graph_add_region(g, &reg), "canon QKV_PROJ reg");
        break;
    }
    case VELRI_REGION_GATED_MLP: {
        /* Single outer GATED_MLP tag (without inner child tags) so non-GATED_MLP backends report 0
         * collapsed steps even if they claim inner GATED_ACT / MULTI_LINEAR. */
        const size_t dx[2] = {1U, 64U}, dw[2] = {64U, 64U};
        velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 64U, dev);
        velri_storage_id swg = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 64U * 64U, dev);
        velri_storage_id swu = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 64U * 64U, dev);
        velri_storage_id sg = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, 64U, dev);
        velri_storage_id su = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, 64U, dev);
        velri_view_id vx = add_view(g, sx, VELRI_DTYPE_F32, 2U, dx);
        velri_view_id vwg = add_view(g, swg, VELRI_DTYPE_F32, 2U, dw);
        velri_view_id vwu = add_view(g, swu, VELRI_DTYPE_F32, 2U, dw);
        velri_view_id vg = add_view(g, sg, VELRI_DTYPE_F32, 2U, dx);
        velri_view_id vu = add_view(g, su, VELRI_DTYPE_F32, 2U, dx);
        velri_node_id n0 = VELRI_INVALID_ID, n3 = VELRI_INVALID_ID;
        velri_op_desc lg = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwg}, .outputs = {vg},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc lu = {.kind = VELRI_OP_LINEAR, .num_inputs = 2U, .num_outputs = 1U,
                            .inputs = {vx, vwu}, .outputs = {vu},
                            .attr.linear.desc = velri_desc_f32()};
        velri_op_desc act = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                             .inputs = {vg}, .outputs = {vg},
                             .attr.activation = {.kind = VELRI_ACT_SILU}};
        velri_op_desc mul = {.kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                             .inputs = {vg, vu}, .outputs = {vg}};
        CONF_OK(velri_graph_add_op(g, &lg, dev, &n0), "canon gm lg");
        CONF_OK(velri_graph_add_op(g, &lu, dev, nullptr), "canon gm lu");
        CONF_OK(velri_graph_add_op(g, &act, dev, nullptr), "canon gm act");
        CONF_OK(velri_graph_add_op(g, &mul, dev, &n3), "canon gm mul");
        velri_graph_region reg = {
            .kind = VELRI_REGION_GATED_MLP, .first_node = n0, .last_node = n3,
            .num_inputs = 8U, .num_outputs = 1U,
            .inputs = {vx, VELRI_INVALID_ID, vwg, VELRI_INVALID_ID, VELRI_INVALID_ID,
                       vwu, VELRI_INVALID_ID, VELRI_INVALID_ID},
            .outputs = {vg},
            .attr.gated_mlp = {.desc = velri_desc_f32(), .act_kind = VELRI_ACT_SILU,
                               .clamp_limit = 0.0f, .quantize_out = false},
        };
        CONF_OK(velri_graph_add_region(g, &reg), "canon GATED_MLP reg");
        break;
    }
    case VELRI_REGION_LINEAR_RESIDUAL: {
        const size_t dx[2] = {1U, 64U}, dw[2] = {64U, 64U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor res = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, dx, 0U);
        const velri_linear_proj_arg proj = {
            .w = w, .bias_or_none = VELRI_TENSOR_NONE, .w_scale_or_none = VELRI_TENSOR_NONE};
        (void)velri_region_linear_residual(b, x, VELRI_TENSOR_NONE, &proj, res);
        break;
    }
    case VELRI_REGION_STREAM_MIX: {
        const size_t dx[2] = {1U, 64U}, dnw[1] = {64U}, dwd[2] = {16U, 64U}, dwu[2] = {64U, 16U},
                     dwi[2] = {4U, 64U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor nw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dnw);
        velri_tensor wd = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dwd);
        velri_tensor wu = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 2U, dwu);
        velri_tensor wi = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 2U, dwi);
        velri_tensor inj = VELRI_TENSOR_NONE;
        const velri_stream_mix_params sp = {
            .num_streams = 4U, .eps = 1e-6f, .unit_offset = true,
            .down_scale = 0.25f, .inject_in_scale = 0.25f, .inject_out_scale = 2.0f,
            .has_inject = true,
        };
        (void)velri_region_stream_mix(b, x, nw, wd, wu, wi, &sp, &inj);
        break;
    }
    case VELRI_REGION_STREAM_COMBINE: {
        const size_t dr[2] = {1U, 64U}, dbo[2] = {1U, 16U}, dinj[2] = {1U, 4U};
        velri_tensor res = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, dr, 0U);
        velri_tensor bo = velri_b_input(b, VELRI_DTYPE_F32, 2U, dbo);
        velri_tensor inj = velri_b_input(b, VELRI_DTYPE_F32, 2U, dinj);
        (void)velri_region_stream_combine(b, res, bo, inj, 4U);
        break;
    }
    case VELRI_REGION_RECURRENT_GATE: {
        const size_t dx[2] = {1U, 64U}, dw[2] = {8U, 64U}, dh[1] = {8U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor wb = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor wa = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor dtb = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 1U, dh);
        velri_tensor al = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 1U, dh);
        velri_tensor beta = VELRI_TENSOR_NONE, g_out = VELRI_TENSOR_NONE;
        (void)velri_region_recurrent_gate(b, x, wb, wa, dtb, al, &beta, &g_out);
        break;
    }
    case VELRI_REGION_CONV1D_ACT: {
        const size_t dx[2] = {1U, 32U}, dw[2] = {32U, 4U}, ds[2] = {32U, 3U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor st = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, ds, 0U);
        (void)velri_region_conv1d_act(b, x, w, st, 4U, 1U, VELRI_ACT_SILU);
        break;
    }
    case VELRI_REGION_GATED_RMSNORM: {
        const size_t dx[2] = {1U, 64U}, dw[1] = {16U};
        velri_tensor x = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor z = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        velri_tensor w = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dw);
        const velri_gated_rmsnorm_params gp = {
            .num_groups = 4U, .eps = 1e-6f, .unit_offset = false,
            .act_kind = VELRI_ACT_SILU, .inplace_x = false,
        };
        (void)velri_region_gated_rmsnorm(b, x, z, w, &gp);
        break;
    }
    default:
        CONF_CHECK(false, "unknown canonical region kind");
        break;
    }
    CONF_OK(velri_b_status(b), "canon region builder status");
    velri_b_destroy(b);
    return g;
}

static bool check_tier_caps(velri_context *ctx, velri_device_id dev, const velri_device_caps *caps,
                            bool verbose) {
    if (caps->tier > VELRI_BACKEND_TIER_2) {
        if (verbose) fprintf(stderr, "FAIL: tier %u out of range\n", (unsigned)caps->tier);
        return false;
    }
    if (caps->tier == VELRI_BACKEND_TIER_0 && caps->supported_regions_mask != 0U) {
        if (verbose) fprintf(stderr, "FAIL: T0 reported non-zero mask 0x%x\n", caps->supported_regions_mask);
        return false;
    }
    if (caps->tier >= VELRI_BACKEND_TIER_1 &&
        (caps->supported_regions_mask & VELRI_REGION_TIER1_MASK) != VELRI_REGION_TIER1_MASK) {
        if (verbose) fprintf(stderr, "FAIL: T1+ missing VELRI_REGION_SDPA in mask 0x%x\n", caps->supported_regions_mask);
        return false;
    }
    if (caps->tier >= VELRI_BACKEND_TIER_2 &&
        (caps->supported_regions_mask & VELRI_REGION_TIER2_MASK) != VELRI_REGION_TIER2_MASK) {
        if (verbose) fprintf(stderr, "FAIL: T2 missing Phase-1 regions in mask 0x%x\n", caps->supported_regions_mask);
        return false;
    }

    /* Probe query_region (VELRI_PLAN_DRY_RUN) AND prepare_region for a canonical eligible instance
     * of EVERY region kind (0..VELRI_REGION_KIND_COUNT-1) and verify exact agreement with
     * `supported_regions_mask`. */
    static_assert(VELRI_REGION_KIND_COUNT == 14, "Update canonical region list for new region kinds");
    const velri_region_kind kinds[VELRI_REGION_KIND_COUNT] = {
        VELRI_REGION_SDPA,
        VELRI_REGION_ADD_RMSNORM,
        VELRI_REGION_NORM_QUANT,
        VELRI_REGION_GATED_ACT,
        VELRI_REGION_MULTI_LINEAR,
        VELRI_REGION_ROPE_QK,
        VELRI_REGION_QKV_PROJ,
        VELRI_REGION_GATED_MLP,
        VELRI_REGION_LINEAR_RESIDUAL,
        VELRI_REGION_STREAM_MIX,
        VELRI_REGION_STREAM_COMBINE,
        VELRI_REGION_RECURRENT_GATE,
        VELRI_REGION_CONV1D_ACT,
        VELRI_REGION_GATED_RMSNORM,
    };
    for (size_t i = 0U; i < VELRI_REGION_KIND_COUNT; ++i) {
        velri_graph *g = build_canonical_region_graph(dev, kinds[i]);
        velri_plan *dry_plan = nullptr;
        velri_plan *real_plan = nullptr;
        velri_status dst = velri_plan_prepare_ex(ctx, g, nullptr, VELRI_PLAN_DRY_RUN, &dry_plan);
        velri_status rst = velri_plan_prepare(ctx, g, nullptr, &real_plan);
        velri_graph_destroy(g);
        if (dst != VELRI_OK || rst != VELRI_OK) {
            if (dry_plan) velri_plan_destroy(dry_plan);
            if (real_plan) velri_plan_destroy(real_plan);
            if (verbose) {
                fprintf(stderr, "FAIL: canonical region kind=%u failed prepare (dry=%d real=%d)\n",
                        (unsigned)kinds[i], (int)dst, (int)rst);
            }
            return false;
        }
        const uint32_t dry_n = velri_plan_region_step_count(dry_plan);
        const uint32_t real_n = velri_plan_region_step_count(real_plan);
        velri_plan_destroy(dry_plan);
        velri_plan_destroy(real_plan);
        const bool claimed = (caps->supported_regions_mask & velri_region_bit(kinds[i])) != 0U;
        const uint32_t exp_n = claimed ? 1U : 0U;
        if (dry_n != exp_n || real_n != exp_n) {
            if (verbose) {
                fprintf(stderr,
                        "FAIL: region kind=%u mask_claimed=%d but dry_regions=%u real_regions=%u\n",
                        (unsigned)kinds[i], (int)claimed, dry_n, real_n);
            }
            return false;
        }
    }
    return true;
}

static velri_status lying_t0_query_caps(const velri_backend_device *dev,
                                        velri_device_caps *out_caps) {
    velri_status st = velri_minimal_matops_backend_vtable()->query_caps(dev, out_caps);
    if (st == VELRI_OK) {
        snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "%s", "lying_t0");
        out_caps->tier = VELRI_BACKEND_TIER_2;
        out_caps->supported_regions_mask = VELRI_REGION_TIER2_MASK;
    }
    return st;
}

static velri_status lying_query_region_unsup(const velri_backend_device *dev,
                                             const velri_resolved_region *reg) {
    (void)dev;
    (void)reg;
    return VELRI_ERR_UNSUPPORTED;
}

static velri_status lying_prepare_region_unsup(velri_backend_device *dev,
                                               const velri_resolved_region *reg,
                                               velri_prepared_op **out) {
    (void)dev;
    (void)reg;
    if (out) *out = nullptr;
    return VELRI_ERR_UNSUPPORTED;
}

static void lying_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *p) {
    (void)dev;
    (void)p;
}

static void test_lying_t0_claims_t2_fails(void) {
    const velri_backend_vtable *base = velri_minimal_matops_backend_vtable();
    velri_backend_vtable vts[2] = {*base, *base};
    vts[0].name = "lying_t0";
    vts[0].query_caps = lying_t0_query_caps;
    vts[0].query_region = nullptr;
    vts[0].prepare_region = nullptr;

    vts[1].name = "lying_t0";
    vts[1].query_caps = lying_t0_query_caps;
    vts[1].query_region = lying_query_region_unsup;
    vts[1].prepare_region = lying_prepare_region_unsup;
    vts[1].destroy_prepared_op = lying_destroy_prepared_op;

    const char *none_b[1] = {"__none__"};
    velri_context_config cfg = {.enabled_backends = none_b, .num_enabled_backends = 1U};
    for (size_t i = 0U; i < 2U; ++i) {
        velri_context *lctx = nullptr;
        CONF_OK(velri_context_create(&cfg, &lctx), "lying ctx create");
        CONF_OK(velri_context_register_backend(lctx, &vts[i]), "reg lying backend");
        velri_device_id ldev = 0U;
        CONF_CHECK(velri_context_device_count(lctx) == 1U, "lying device count");
        velri_device_caps lcaps;
        CONF_OK(velri_context_device_caps(lctx, ldev, &lcaps), "lying device caps");
        CONF_CHECK(!check_tier_caps(lctx, ldev, &lcaps, false),
                   "T0 backend falsely claiming T2 must fail check_tier_caps");
        velri_context_destroy(lctx);
    }
}

/* ---- 2. Pure 20 MatOps Conformance ---- */

static void test_matop_linear(velri_context *ctx, velri_device_id dev, velri_device_id ref_dev) {
    const struct {
        velri_linear_desc desc;
        size_t max_t, active_t, m, k;
        bool bias;
        bool mandatory;
        float atol, rtol;
        const char *name;
    } cases[] = {
        {velri_desc_f32(), 1U, 1U, 13U, 37U, false, true, 1e-4f, 1e-4f, "linear_f32_1x13x37"},
        {velri_desc_f32(), 5U, 3U, 37U, 64U, true, true, 2e-4f, 1e-4f, "linear_f32_dyn_3x37x64"},
        {velri_desc_f32x_f16w(), 3U, 3U, 32U, 64U, true, false, 3e-3f, 2e-3f, "linear_f32xf16w"},
        {velri_desc_f16(VELRI_DTYPE_F32), 3U, 3U, 32U, 64U, false, false, 5e-3f, 3e-3f,
         "linear_f16_f32"},
        {velri_desc_w8a8_f32(), 3U, 3U, 37U, 64U, true, false, 5e-3f, 2e-3f, "linear_w8a8_3x37x64"},
    };
    uint64_t rng = 0x1001ULL;
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const velri_linear_desc d = cases[ci].desc;
        const size_t max_t = cases[ci].max_t, at = cases[ci].active_t;
        const size_t m = cases[ci].m, k = cases[ci].k;
        void *hx = calloc(max_t * k, velri_dtype_bytes(d.x_dtype));
        void *hw = calloc(m * k, velri_dtype_bytes(d.w_dtype));
        float *hb = (float *)calloc(m, sizeof(float));
        float *hxs = (float *)calloc(max_t, sizeof(float));
        float *hws = (float *)calloc(m, sizeof(float));
        float *y_dev = (float *)calloc(max_t * m, sizeof(float));
        float *y_ref = (float *)calloc(max_t * m, sizeof(float));
        fill_dtype(d.x_dtype, hx, max_t * k, &rng, 0.5f);
        fill_dtype(d.w_dtype, hw, m * k, &rng, 0.25f);
        fill_f32(hb, m, &rng, 0.2f);
        for (size_t i = 0U; i < max_t; ++i) hxs[i] = 0.01f * (float)(i + 1U);
        for (size_t i = 0U; i < m; ++i) hws[i] = 0.005f * (float)((i % 7U) + 1U);

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        const bool check_tail = (at < max_t);
        if (check_tail) {
            fill_f32_const(y_dev, max_t * m, k_conf_f32_sentinel);
            fill_f32_const(y_ref, max_t * m, k_conf_f32_sentinel);
        }
        bool unsupported = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "lin g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, d.x_dtype, max_t * k, devs[pass]);
            velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, d.w_dtype, m * k, devs[pass]);
            velri_storage_id sy = add_storage(
                g, check_tail ? VELRI_STORAGE_STATE : VELRI_STORAGE_OUTPUT, d.y_dtype, max_t * m,
                devs[pass]);
            const size_t dx[2] = {max_t, k}, dw[2] = {m, k}, dy[2] = {max_t, m};
            velri_op_desc op = {
                .kind = VELRI_OP_LINEAR,
                .num_inputs = d.has_w_scale ? 5U : (cases[ci].bias ? 3U : 2U),
                .num_outputs = 1U,
                .inputs = {add_view(g, sx, d.x_dtype, 2U, dx), add_view(g, sw, d.w_dtype, 2U, dw),
                           VELRI_INVALID_ID, VELRI_INVALID_ID, VELRI_INVALID_ID},
                .outputs = {add_view(g, sy, d.y_dtype, 2U, dy)},
                .dynamic_seq = (at != max_t),
                .attr.linear.desc = d,
            };
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, max_t * k * velri_dtype_bytes(d.x_dtype));
            bind_add_weight(&bl, sw, hw, m * k * velri_dtype_bytes(d.w_dtype));
            if (check_tail) {
                bind_add_state(&bl, sy, outs[pass], max_t * m * sizeof(float));
            } else {
                bind_add_io(&bl, sy, outs[pass], max_t * m * sizeof(float));
            }
            if (cases[ci].bias) {
                velri_storage_id sb = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, devs[pass]);
                const size_t db[1] = {m};
                op.inputs[2] = add_view(g, sb, VELRI_DTYPE_F32, 1U, db);
                bind_add_weight(&bl, sb, hb, m * sizeof(float));
            }
            if (d.has_x_scale) {
                velri_storage_id sxs = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, max_t, devs[pass]);
                const size_t dxs[1] = {max_t};
                op.inputs[3] = add_view(g, sxs, VELRI_DTYPE_F32, 1U, dxs);
                bind_add_io(&bl, sxs, hxs, max_t * sizeof(float));
            }
            if (d.has_w_scale) {
                velri_storage_id sws = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, m, devs[pass]);
                const size_t dws[1] = {m};
                op.inputs[4] = add_view(g, sws, VELRI_DTYPE_F32, 1U, dws);
                bind_add_weight(&bl, sws, hws, m * sizeof(float));
            }
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add lin");
            velri_step_params sp = {.has_seq_len = (at != max_t), .seq_len_override = at};
            velri_status st = run_graph_once(ctx, g, &bl, (at != max_t) ? &sp : nullptr, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && !cases[ci].mandatory) {
                unsupported = true;
                break;
            }
            CONF_OK(st, cases[ci].name);
        }
        if (!unsupported) {
            check_f32_close(y_dev, y_ref, at * m, cases[ci].atol, cases[ci].rtol, cases[ci].name);
            if (check_tail) {
                check_f32_exact_const(y_dev, at * m, max_t * m, k_conf_f32_sentinel,
                                      "linear_dyn_tail_untouched");
            }
        }
        free(hx); free(hw); free(hb); free(hxs); free(hws); free(y_dev); free(y_ref);
    }
}

static void test_matop_bmm(velri_context *ctx, velri_device_id dev, velri_device_id ref_dev) {
    uint64_t rng = 0x2001ULL;
    /* 1. PACKED_2D (GQA nh=4, ng=2, T=3, in_d=13, out_d=17) */
    {
        enum { T = 3, NH = 4, NG = 2, IN_D = 13, OUT_D = 17 };
        float hx[T * NH * IN_D], hw[NG * OUT_D * IN_D], hb[NG * OUT_D];
        float y_dev[T * NH * OUT_D] = {0}, y_ref[T * NH * OUT_D] = {0};
        fill_f32(hx, T * NH * IN_D, &rng, 0.5f);
        fill_f32(hw, NG * OUT_D * IN_D, &rng, 0.3f);
        fill_f32(hb, NG * OUT_D, &rng, 0.2f);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "bmm2d g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NH * IN_D, devs[pass]);
            velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, NG * OUT_D * IN_D, devs[pass]);
            velri_storage_id sb = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, NG * OUT_D, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * OUT_D, devs[pass]);
            const size_t dx[2] = {T, NH * IN_D}, dw[2] = {NG * OUT_D, IN_D}, db[1] = {NG * OUT_D},
                         dy[2] = {T, NH * OUT_D};
            velri_op_desc op = {
                .kind = VELRI_OP_BATCHED_MATMUL,
                .num_inputs = 3U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, dx),
                           add_view(g, sw, VELRI_DTYPE_F32, 2U, dw),
                           add_view(g, sb, VELRI_DTYPE_F32, 1U, db)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, dy)},
                .attr.batched_matmul = {.layout = VELRI_BMM_PACKED_2D, .n_heads = NH, .n_groups = NG,
                                        .in_dim = IN_D, .out_dim = OUT_D, .scale = 1.0f},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add bmm2d");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, sw, hw, sizeof(hw));
            bind_add_weight(&bl, sb, hb, sizeof(hb));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run bmm2d");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, T * NH * OUT_D, 1e-4f, 1e-4f, "bmm_packed_2d");
    }
    /* 2. SEQ_NT + SEQ_NN (F32 KV, non-multiple-of-4 dims) */
    {
        enum { T = 3, NH = 4, NG = 2, DK = 13, CAP = 11 };
        float hq[T * NH * DK], hk[CAP * NG * DK], hv[CAP * NG * DK];
        float s_dev[T * NH * CAP] = {0}, s_ref[T * NH * CAP] = {0};
        float o_dev[T * NH * DK] = {0}, o_ref[T * NH * DK] = {0};
        fill_f32(hq, T * NH * DK, &rng, 0.4f);
        fill_f32(hk, CAP * NG * DK, &rng, 0.4f);
        fill_f32(hv, CAP * NG * DK, &rng, 0.4f);
        velri_device_id devs[2] = {dev, ref_dev};
        float *s_outs[2] = {s_dev, s_ref};
        float *o_outs[2] = {o_dev, o_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "bmm_seq g");
            velri_storage_id sq = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NH * DK, devs[pass]);
            velri_storage_id sk = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, CAP * NG * DK, devs[pass]);
            velri_storage_id sv = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, CAP * NG * DK, devs[pass]);
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            velri_storage_id so = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * DK, devs[pass]);
            const size_t dq[2] = {T, NH * DK}, dkv[3] = {CAP, NG, DK}, ds[3] = {T, NH, CAP};
            velri_view_id vs = add_view(g, ss, VELRI_DTYPE_F32, 3U, ds);
            velri_op_desc nt = {
                .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, sq, VELRI_DTYPE_F32, 2U, dq),
                           add_view(g, sk, VELRI_DTYPE_F32, 3U, dkv)},
                .outputs = {vs},
                .attr.batched_matmul = {.layout = VELRI_BMM_SEQ_NT, .n_heads = NH, .n_groups = NG,
                                        .in_dim = DK, .out_dim = CAP, .scale = 0.25f},
            };
            velri_op_desc nn = {
                .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {vs, add_view(g, sv, VELRI_DTYPE_F32, 3U, dkv)},
                .outputs = {add_view(g, so, VELRI_DTYPE_F32, 2U, dq)},
                .attr.batched_matmul = {.layout = VELRI_BMM_SEQ_NN, .n_heads = NH, .n_groups = NG,
                                        .in_dim = CAP, .out_dim = DK, .scale = 1.0f},
            };
            CONF_OK(velri_graph_add_op(g, &nt, devs[pass], nullptr), "add nt");
            CONF_OK(velri_graph_add_op(g, &nn, devs[pass], nullptr), "add nn");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sq, hq, sizeof(hq));
            bind_add_state(&bl, sk, hk, sizeof(hk));
            bind_add_state(&bl, sv, hv, sizeof(hv));
            bind_add_io(&bl, ss, s_outs[pass], sizeof(s_dev));
            bind_add_io(&bl, so, o_outs[pass], sizeof(o_dev));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run bmm_seq");
            velri_graph_destroy(g);
        }
        check_f32_close(s_dev, s_ref, T * NH * CAP, 1e-4f, 1e-4f, "bmm_seq_nt");
        check_f32_close(o_dev, o_ref, T * NH * DK, 1e-4f, 1e-4f, "bmm_seq_nn");
    }
}

static void test_matop_norms_rope(velri_context *ctx, velri_device_id dev, velri_device_id ref_dev) {
    uint64_t rng = 0x3001ULL;
    /* RMSNORM (F32 2D odd dim + 3D per-head + F16 optional) and LAYERNORM (F32 2D odd dim) */
    const size_t shapes[2][2] = {{3U, 13U}, {5U, 37U}};
    for (size_t si = 0U; si < 2U; ++si) {
        size_t r = shapes[si][0], d = shapes[si][1];
        float *hx = (float *)calloc(r * d, sizeof(float));
        float *hw = (float *)calloc(d, sizeof(float));
        float *hb = (float *)calloc(d, sizeof(float));
        float *y_dev = (float *)calloc(r * d, sizeof(float));
        float *y_ref = (float *)calloc(r * d, sizeof(float));
        fill_f32(hx, r * d, &rng, 1.5f);
        fill_f32(hw, d, &rng, 0.8f);
        fill_f32(hb, d, &rng, 0.3f);

        for (int mode = 0; mode < 3; ++mode) { /* 0=RMS, 1=RMS unit_off, 2=LN */
            velri_device_id devs[2] = {dev, ref_dev};
            float *outs[2] = {y_dev, y_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "norm g");
                velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, r * d, devs[pass]);
                velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, d, devs[pass]);
                velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, r * d, devs[pass]);
                const size_t d2[2] = {r, d}, d1[1] = {d};
                velri_op_desc op = {
                    .kind = (mode == 2) ? VELRI_OP_LAYERNORM : VELRI_OP_RMSNORM,
                    .num_inputs = (mode == 2) ? 3U : 2U,
                    .num_outputs = 1U,
                    .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, d2),
                               add_view(g, sw, VELRI_DTYPE_F32, 1U, d1), VELRI_INVALID_ID},
                    .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, d2)},
                };
                conf_bind_list bl = {0};
                bind_add_io(&bl, sx, hx, r * d * sizeof(float));
                bind_add_weight(&bl, sw, hw, d * sizeof(float));
                bind_add_io(&bl, sy, outs[pass], r * d * sizeof(float));
                if (mode == 2) {
                    velri_storage_id sb = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, d, devs[pass]);
                    op.inputs[2] = add_view(g, sb, VELRI_DTYPE_F32, 1U, d1);
                    op.attr.layernorm.eps = 1e-5f;
                    bind_add_weight(&bl, sb, hb, d * sizeof(float));
                } else {
                    op.attr.rmsnorm.eps = 1e-5f;
                    op.attr.rmsnorm.unit_offset = (mode == 1);
                }
                CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add norm");
                CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run norm");
                velri_graph_destroy(g);
            }
            check_f32_close(y_dev, y_ref, r * d, 1e-4f, 1e-4f,
                            mode == 2 ? "layernorm_f32" : "rmsnorm_f32");
        }
        free(hx); free(hw); free(hb); free(y_dev); free(y_ref);
    }

    /* RMSNORM 3D per-head (dynamic seq_len + odd head_dim=13 + tail sentinel check) */
    for (int uoff = 0; uoff < 2; ++uoff) {
        enum { MAX_T = 5, ACT_T = 3, NH = 4, D = 13 };
        float hx[MAX_T * NH * D], hw[D];
        float y_dev[MAX_T * NH * D], y_ref[MAX_T * NH * D];
        fill_f32(hx, MAX_T * NH * D, &rng, 1.5f);
        fill_f32(hw, D, &rng, 0.8f);
        fill_f32_const(y_dev, MAX_T * NH * D, k_conf_f32_sentinel);
        fill_f32_const(y_ref, MAX_T * NH * D, k_conf_f32_sentinel);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "rms3d g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, MAX_T * NH * D, devs[pass]);
            velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, MAX_T * NH * D, devs[pass]);
            const size_t d3[3] = {MAX_T, NH, D}, d1[1] = {D};
            velri_op_desc op = {
                .kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 3U, d3),
                           add_view(g, sw, VELRI_DTYPE_F32, 1U, d1)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 3U, d3)},
                .dynamic_seq = true,
                .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = (uoff != 0)},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add rms3d");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, sw, hw, sizeof(hw));
            bind_add_state(&bl, sy, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run rms3d");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, ACT_T * NH * D, 1e-4f, 1e-4f, "rmsnorm_3d_per_head");
        check_f32_exact_const(y_dev, ACT_T * NH * D, MAX_T * NH * D, k_conf_f32_sentinel,
                              "rmsnorm_3d_tail_untouched");
    }

    /* Grouped RMSNORM 2D (`num_groups > 1`, per-group weight [G*D] and broadcast weight [D]) */
    for (int wmode = 0; wmode < 2; ++wmode) {
        for (int uoff = 0; uoff < 2; ++uoff) {
            enum { MAX_T = 5, ACT_T = 3, G = 4, D = 13, C = G * D };
            size_t wlen = (wmode == 0) ? C : D;
            float hx[MAX_T * C], hw[C];
            float y_dev[MAX_T * C], y_ref[MAX_T * C];
            fill_f32(hx, MAX_T * C, &rng, 1.5f);
            fill_f32(hw, wlen, &rng, 0.8f);
            fill_f32_const(y_dev, MAX_T * C, k_conf_f32_sentinel);
            fill_f32_const(y_ref, MAX_T * C, k_conf_f32_sentinel);
            velri_device_id devs[2] = {dev, ref_dev};
            float *outs[2] = {y_dev, y_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "grms g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "grms b");
                const size_t d2[2] = {MAX_T, C}, d1[1] = {wlen};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
                tx.is_seq_dynamic = true;
                velri_tensor tw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1);
                velri_tensor tn = velri_b_rmsnorm_grouped(b, tx, tw, G, 1e-5f, uoff != 0);
                velri_tensor ty = velri_b_state_ex(b, 10U, VELRI_DTYPE_F32, 2U, d2, 0U);
                velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                    .inputs = {tn.view_id}, .outputs = {ty.view_id},
                                    .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp, devs[pass], nullptr), "grms cp");
                CONF_OK(velri_b_status(b), "grms b status");
                velri_b_destroy(b);
                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, sizeof(hx));
                bind_add_weight(&bl, tw.storage_id, hw, wlen * sizeof(float));
                bind_add_state(&bl, ty.storage_id, outs[pass], sizeof(y_dev));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
                CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run grms");
                velri_graph_destroy(g);
            }
            check_f32_close(y_dev, y_ref, ACT_T * C, 1e-4f, 1e-4f, "rmsnorm_grouped_2d");
            check_f32_exact_const(y_dev, ACT_T * C, MAX_T * C, k_conf_f32_sentinel,
                                  "rmsnorm_grouped_2d_tail");
        }
    }

    /* Optional F16 RMSNORM */
    {
        enum { R = 3, D = 32 };
        velri_fp16 hx[R * D], hw[D], y_dev[R * D] = {0}, y_ref[R * D] = {0};
        fill_dtype(VELRI_DTYPE_F16, hx, R * D, &rng, 1.0f);
        fill_dtype(VELRI_DTYPE_F16, hw, D, &rng, 0.8f);
        velri_device_id devs[2] = {dev, ref_dev};
        velri_fp16 *outs[2] = {y_dev, y_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "rms16 g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F16, R * D, devs[pass]);
            velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F16, D, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F16, R * D, devs[pass]);
            const size_t d2[2] = {R, D}, d1[1] = {D};
            velri_op_desc op = {
                .kind = VELRI_OP_RMSNORM, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F16, 2U, d2),
                           add_view(g, sw, VELRI_DTYPE_F16, 1U, d1)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F16, 2U, d2)},
                .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = false},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add rms16");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, sw, hw, sizeof(hw));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            velri_status st = run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED) {
                unsup = true;
                break;
            }
            CONF_OK(st, "run rms16");
        }
        if (!unsup) {
            check_f16_close(y_dev, y_ref, R * D, 5e-3f, 5e-3f, "rmsnorm_f16");
        }
    }

    /* ROPE (HALF + INTERLEAVED, non-multiple-of-32 head_dim=12, partial rotary_dim=8) */
    for (int m = 0; m < 2; ++m) {
        enum { T = 3, NH = 4, HD = 12, RD = 8, MAX_POS = 16 };
        float hx[T * NH * HD], hcos[MAX_POS * (RD / 2)], hsin[MAX_POS * (RD / 2)];
        float y_dev[T * NH * HD] = {0}, y_ref[T * NH * HD] = {0};
        fill_f32(hx, T * NH * HD, &rng, 1.0f);
        fill_rope_tables(hcos, hsin, MAX_POS, RD / 2);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "rope g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NH * HD, devs[pass]);
            velri_storage_id sc = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, MAX_POS * (RD / 2), devs[pass]);
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, MAX_POS * (RD / 2), devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * HD, devs[pass]);
            const size_t dx[3] = {T, NH, HD}, dtbl[2] = {MAX_POS, RD / 2};
            velri_op_desc op = {
                .kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 3U, dx),
                           add_view(g, sc, VELRI_DTYPE_F32, 2U, dtbl),
                           add_view(g, ss, VELRI_DTYPE_F32, 2U, dtbl)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 3U, dx)},
                .attr.rope = {.rotary_dim = RD, .pos_offset = 0U,
                              .mode = (m == 0) ? VELRI_ROPE_HALF : VELRI_ROPE_INTERLEAVED},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add rope");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, sc, hcos, sizeof(hcos));
            bind_add_weight(&bl, ss, hsin, sizeof(hsin));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_pos_offset = true, .pos_offset_override = 5U};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run rope");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, T * NH * HD, 1e-4f, 1e-4f,
                        m == 0 ? "rope_half" : "rope_interleaved");
    }
}

static void test_matop_elem_softmax_mask_fwht_quant(velri_context *ctx, velri_device_id dev,
                                                    velri_device_id ref_dev) {
    uint64_t rng = 0x4001ULL;
    /* ACTIVATION (all 10 kinds, non-multiple-of-4 count=39, including 0.0 / +/-tiny / +/-25) */
    const velri_act_kind acts[10] = {
        VELRI_ACT_SILU,      VELRI_ACT_GELU_TANH, VELRI_ACT_GELU_EXACT, VELRI_ACT_RELU,
        VELRI_ACT_RELU2,     VELRI_ACT_IDENTITY,  VELRI_ACT_SIGMOID,    VELRI_ACT_SOFTPLUS,
        VELRI_ACT_SIGNED_SQRT, VELRI_ACT_EXP,
    };
    for (size_t ai = 0U; ai < 10U; ++ai) {
        enum { R = 3, C = 13 };
        float hx[R * C], y_dev[R * C] = {0}, y_ref[R * C] = {0};
        fill_f32(hx, R * C, &rng, 2.5f);
        hx[0] = 0.0f;
        hx[1] = -0.0f;
        hx[2] = 1.0e-8f;
        hx[3] = -1.0e-8f;
        if (acts[ai] == VELRI_ACT_SIGMOID || acts[ai] == VELRI_ACT_SOFTPLUS) {
            hx[4] = 25.0f;
            hx[5] = -25.0f;
        }
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "act g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, R * C, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, R * C, devs[pass]);
            const size_t d2[2] = {R, C};
            velri_op_desc op = {
                .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, d2)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, d2)},
                .attr.activation = {.kind = acts[ai], .clamp_limit = (ai == 5U) ? 1.25f : 0.0f},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add act");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run act");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, R * C, 1e-4f, 1e-4f, "activation_f32");
    }

    /* Regression: VELRI_ACT_SIGNED_SQRT must propagate NaN identically on all backends. */
    {
        float hx[4] = {NAN, -0.0f, 0.0f, -4.0f};
        float y_dev[4] = {0}, y_ref[4] = {0};
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "ssqrt_nan g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, 4U, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, 4U, devs[pass]);
            const size_t d1[1] = {4U};
            velri_op_desc op = {
                .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 1U, d1)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 1U, d1)},
                .attr.activation = {.kind = VELRI_ACT_SIGNED_SQRT},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add ssqrt_nan");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run ssqrt_nan");
            velri_graph_destroy(g);
        }
        CONF_CHECK(isnan(y_dev[0]) && isnan(y_ref[0]), "signed_sqrt(NaN) propagates NaN");
        check_f32_close(y_dev + 1, y_ref + 1, 3U, 1e-5f, 1e-5f, "signed_sqrt_nan_rest");
    }

    /* VEC_AXPBY & VEC_MUL (count=39) */
    {
        enum { N = 39 };
        float ha[N], hb[N], y_dev[N] = {0}, y_ref[N] = {0};
        fill_f32(ha, N, &rng, 2.0f);
        fill_f32(hb, N, &rng, 2.0f);
        for (int is_mul = 0; is_mul < 2; ++is_mul) {
            velri_device_id devs[2] = {dev, ref_dev};
            float *outs[2] = {y_dev, y_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "vec g");
                velri_storage_id sa = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, N, devs[pass]);
                velri_storage_id sb = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, N, devs[pass]);
                velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, N, devs[pass]);
                const size_t d1[1] = {N};
                velri_op_desc op = {
                    .kind = is_mul ? VELRI_OP_VEC_MUL : VELRI_OP_VEC_AXPBY,
                    .num_inputs = 2U, .num_outputs = 1U,
                    .inputs = {add_view(g, sa, VELRI_DTYPE_F32, 1U, d1),
                               add_view(g, sb, VELRI_DTYPE_F32, 1U, d1)},
                    .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 1U, d1)},
                };
                if (!is_mul) {
                    op.attr.axpby.alpha = 1.5f;
                    op.attr.axpby.beta = -0.75f;
                }
                CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add vec");
                conf_bind_list bl = {0};
                bind_add_io(&bl, sa, ha, sizeof(ha));
                bind_add_io(&bl, sb, hb, sizeof(hb));
                bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
                CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run vec");
                velri_graph_destroy(g);
            }
            check_f32_close(y_dev, y_ref, N, 1e-5f, 1e-5f, is_mul ? "vec_mul" : "vec_axpby");
        }
    }

    /* MASK + SOFTMAX (3D dynamic_kv + 2D odd dim=37) */
    {
        enum { T = 3, NH = 4, CAP = 11 };
        float hx[T * NH * CAP], y_dev[T * NH * CAP] = {0}, y_ref[T * NH * CAP] = {0};
        fill_f32(hx, T * NH * CAP, &rng, 2.0f);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "ms g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            velri_storage_id sm = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            const size_t d3[3] = {T, NH, CAP};
            velri_view_id vm = add_view(g, sm, VELRI_DTYPE_F32, 3U, d3);
            velri_op_desc mop = {
                .kind = VELRI_OP_MASK, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 3U, d3)}, .outputs = {vm},
                .dynamic_seq = true,
                .attr.mask = {.causal = true, .sliding_window = 3U},
            };
            velri_op_desc sop = {
                .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vm}, .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 3U, d3)},
                .dynamic_seq = true,
                .attr.softmax = {.dynamic_kv = true},
            };
            CONF_OK(velri_graph_add_op(g, &mop, devs[pass], nullptr), "add mask");
            CONF_OK(velri_graph_add_op(g, &sop, devs[pass], nullptr), "add sm3d");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 2U,
                                    .has_kv_len = true, .kv_len_override = 4U};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run mask+softmax");
            velri_graph_destroy(g);
        }
        for (size_t t = 0U; t < 2U; ++t) {
            for (size_t h = 0U; h < NH; ++h) {
                size_t off = (t * NH + h) * CAP;
                check_f32_close(y_dev + off, y_ref + off, 6U, 1e-4f, 1e-4f, "mask_softmax_3d");
            }
        }
    }

    /* SOFTMAX 2D (odd dim=37, dynamic_seq + tail sentinel check) */
    {
        enum { MAX_T = 5, ACT_T = 3, COLS = 37 };
        float hx[MAX_T * COLS], y_dev[MAX_T * COLS], y_ref[MAX_T * COLS];
        fill_f32(hx, MAX_T * COLS, &rng, 2.5f);
        fill_f32_const(y_dev, MAX_T * COLS, k_conf_f32_sentinel);
        fill_f32_const(y_ref, MAX_T * COLS, k_conf_f32_sentinel);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "sm2d g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, MAX_T * COLS, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, MAX_T * COLS, devs[pass]);
            const size_t d2[2] = {MAX_T, COLS};
            velri_op_desc sop = {
                .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, d2)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, d2)},
                .dynamic_seq = true,
                .attr.softmax = {.dynamic_kv = false},
            };
            CONF_OK(velri_graph_add_op(g, &sop, devs[pass], nullptr), "add sm2d");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_state(&bl, sy, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run sm2d");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, ACT_T * COLS, 1e-4f, 1e-4f, "softmax_2d_d37");
        check_f32_exact_const(y_dev, ACT_T * COLS, MAX_T * COLS, k_conf_f32_sentinel,
                              "softmax_2d_tail_untouched");
    }

    /* FWHT (block_size=16, D=48 non-multiple-of-32, with F32 suh) */
    {
        enum { R = 3, D = 48, BS = 16 };
        float hx[R * D], hsuh[D], y_dev[R * D] = {0}, y_ref[R * D] = {0};
        fill_f32(hx, R * D, &rng, 1.0f);
        for (size_t i = 0U; i < D; ++i) hsuh[i] = (i & 1U) ? -1.0f : 1.0f;
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "fwht g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, R * D, devs[pass]);
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, D, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, R * D, devs[pass]);
            const size_t d2[2] = {R, D}, d1[1] = {D};
            velri_op_desc op = {
                .kind = VELRI_OP_FWHT, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, d2),
                           add_view(g, ss, VELRI_DTYPE_F32, 1U, d1)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, d2)},
                .attr.fwht = {.block_size = BS, .suh_dtype = VELRI_DTYPE_F32},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add fwht");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, ss, hsuh, sizeof(hsuh));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run fwht");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, R * D, 1e-4f, 1e-4f, "fwht_bs16_d48");
    }

    /* QUANTIZE_ROW (non-multiple-of-4 D=13 and D=37 and multiple D=64) */
    const size_t qdims[3] = {13U, 37U, 64U};
    for (size_t qi = 0U; qi < 3U; ++qi) {
        size_t r = 3U, d = qdims[qi];
        float *hx = (float *)calloc(r * d, sizeof(float));
        int8_t *q_dev = (int8_t *)calloc(r * d, 1U), *q_ref = (int8_t *)calloc(r * d, 1U);
        float *s_dev = (float *)calloc(r, sizeof(float)), *s_ref = (float *)calloc(r, sizeof(float));
        fill_f32(hx, r * d, &rng, 3.0f);
        velri_device_id devs[2] = {dev, ref_dev};
        int8_t *qs[2] = {q_dev, q_ref};
        float *ss[2] = {s_dev, s_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "qrow g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, r * d, devs[pass]);
            velri_storage_id sq = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I8, r * d, devs[pass]);
            velri_storage_id sso = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, r, devs[pass]);
            const size_t d2[2] = {r, d}, d1[1] = {r};
            velri_op_desc op = {
                .kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, d2)},
                .outputs = {add_view(g, sq, VELRI_DTYPE_I8, 2U, d2),
                            add_view(g, sso, VELRI_DTYPE_F32, 1U, d1)},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add qrow");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, r * d * sizeof(float));
            bind_add_io(&bl, sq, qs[pass], r * d);
            bind_add_io(&bl, sso, ss[pass], r * sizeof(float));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run qrow");
            velri_graph_destroy(g);
        }
        check_quant_close(q_dev, s_dev, q_ref, s_ref, r, d, "quantize_row");
        free(hx); free(q_dev); free(q_ref); free(s_dev); free(s_ref);
    }
}

static void test_matop_gather_slice(velri_context *ctx, velri_device_id dev, velri_device_id ref_dev) {
    uint64_t rng = 0x5001ULL;
    /* GATHER (F32 & F16 optional, indexed + positional) & SLICE_READ */
    const velri_dtype gdts[2] = {VELRI_DTYPE_F32, VELRI_DTYPE_F16};
    for (size_t di = 0U; di < 2U; ++di) {
        enum { VOCAB = 17, D = 13, MAX_T = 5, ACT_T = 3 };
        velri_dtype dt = gdts[di];
        void *htbl = calloc(VOCAB * D, velri_dtype_bytes(dt));
        fill_dtype(dt, htbl, VOCAB * D, &rng, 1.0f);
        int32_t ids[MAX_T] = {2, 11, 5, 0, 16};
        float y_dev[MAX_T * D], y_ref[MAX_T * D];
        float last_dev[D] = {0}, last_ref[D] = {0};
        fill_f32_const(y_dev, MAX_T * D, k_conf_f32_sentinel);
        fill_f32_const(y_ref, MAX_T * D, k_conf_f32_sentinel);
        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        float *lasts[2] = {last_dev, last_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "gather g");
            velri_storage_id stbl = add_storage(g, VELRI_STORAGE_WEIGHT, dt, VOCAB * D, devs[pass]);
            velri_storage_id sids = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, MAX_T, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, MAX_T * D, devs[pass]);
            velri_storage_id sl = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, D, devs[pass]);
            const size_t dt2[2] = {VOCAB, D}, di1[1] = {MAX_T}, dy2[2] = {MAX_T, D}, dl2[2] = {1U, D};
            velri_view_id vy = add_view(g, sy, VELRI_DTYPE_F32, 2U, dy2);
            velri_op_desc gop = {
                .kind = VELRI_OP_GATHER, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, stbl, dt, 2U, dt2), add_view(g, sids, VELRI_DTYPE_I32, 1U, di1)},
                .outputs = {vy},
                .dynamic_seq = true,
            };
            velri_op_desc sop = {
                .kind = VELRI_OP_SLICE_READ, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vy}, .outputs = {add_view(g, sl, VELRI_DTYPE_F32, 2U, dl2)},
                .dynamic_seq = true,
                .attr.slice_read = {.from_end = true, .row_offset = 0U},
            };
            CONF_OK(velri_graph_add_op(g, &gop, devs[pass], nullptr), "add gather");
            CONF_OK(velri_graph_add_op(g, &sop, devs[pass], nullptr), "add slice_read");
            conf_bind_list bl = {0};
            bind_add_weight(&bl, stbl, htbl, VOCAB * D * velri_dtype_bytes(dt));
            bind_add_io(&bl, sids, ids, sizeof(ids));
            bind_add_state(&bl, sy, ys[pass], sizeof(y_dev));
            bind_add_io(&bl, sl, lasts[pass], sizeof(last_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
            velri_status st = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && dt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(st, "run gather+slice_read");
        }
        if (!unsup) {
            check_f32_close(y_dev, y_ref, ACT_T * D, 1e-4f, 1e-4f, "gather_indexed");
            check_f32_exact_const(y_dev, ACT_T * D, MAX_T * D, k_conf_f32_sentinel,
                                  "gather_indexed_tail_untouched");
            check_f32_close(last_dev, last_ref, D, 1e-4f, 1e-4f, "slice_read");
        }

        /* Positional GATHER (1-input, pos_offset_override=5, dynamic_seq + tail sentinel) */
        fill_f32_const(y_dev, MAX_T * D, k_conf_f32_sentinel);
        fill_f32_const(y_ref, MAX_T * D, k_conf_f32_sentinel);
        unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "pos gather g");
            velri_storage_id stbl = add_storage(g, VELRI_STORAGE_WEIGHT, dt, VOCAB * D, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, MAX_T * D, devs[pass]);
            const size_t dt2[2] = {VOCAB, D}, dy2[2] = {MAX_T, D};
            velri_op_desc gop = {
                .kind = VELRI_OP_GATHER, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, stbl, dt, 2U, dt2)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, dy2)},
                .dynamic_seq = true,
                .attr.gather = {.pos_offset = 0U},
            };
            CONF_OK(velri_graph_add_op(g, &gop, devs[pass], nullptr), "add pos gather");
            conf_bind_list bl = {0};
            bind_add_weight(&bl, stbl, htbl, VOCAB * D * velri_dtype_bytes(dt));
            bind_add_state(&bl, sy, ys[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T,
                                    .has_pos_offset = true, .pos_offset_override = 5U};
            velri_status st = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && dt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(st, "run pos gather");
        }
        if (!unsup) {
            check_f32_close(y_dev, y_ref, ACT_T * D, 1e-4f, 1e-4f, "gather_positional");
            check_f32_exact_const(y_dev, ACT_T * D, MAX_T * D, k_conf_f32_sentinel,
                                  "gather_positional_tail_untouched");
        }
        free(htbl);
    }

    /* SLICE_WRITE (F32 & F16 optional, ring wrap-around, non-multiple-of-4 D=13) */
    const velri_dtype sdts[2] = {VELRI_DTYPE_F32, VELRI_DTYPE_F16};
    for (size_t di = 0U; di < 2U; ++di) {
        enum { CAP = 6, NKVH = 2, D = 13, T = 3 };
        velri_dtype dt = sdts[di];
        float hsrc[T * NKVH * D];
        fill_f32(hsrc, T * NKVH * D, &rng, 1.0f);
        size_t cbytes = CAP * NKVH * D * velri_dtype_bytes(dt);
        void *c_dev = calloc(1U, cbytes), *c_ref = calloc(1U, cbytes);
        velri_device_id devs[2] = {dev, ref_dev};
        void *cs[2] = {c_dev, c_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "sw g");
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NKVH * D, devs[pass]);
            velri_storage_id sc = add_storage(g, VELRI_STORAGE_STATE, dt, CAP * NKVH * D, devs[pass]);
            const size_t ds[2] = {T, NKVH * D}, dc[3] = {CAP, NKVH, D};
            velri_op_desc op = {
                .kind = VELRI_OP_SLICE_WRITE, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {add_view(g, ss, VELRI_DTYPE_F32, 2U, ds)},
                .outputs = {add_view(g, sc, dt, 3U, dc)},
                .dynamic_seq = true,
                .attr.slice_write = {.ring_wrap = true, .max_ctx = 32U},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add sw");
            conf_bind_list bl = {0};
            bind_add_io(&bl, ss, hsrc, sizeof(hsrc));
            bind_add_state(&bl, sc, cs[pass], cbytes);
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = T,
                                    .has_kv_len = true, .kv_len_override = 5U}; /* wraps across cap=6 */
            velri_status st = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && dt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(st, "run slice_write");
        }
        if (!unsup) {
            if (dt == VELRI_DTYPE_F32) {
                check_f32_close((const float *)c_dev, (const float *)c_ref, CAP * NKVH * D,
                                1e-5f, 1e-5f, "slice_write_f32");
            } else {
                check_f16_close((const velri_fp16 *)c_dev, (const velri_fp16 *)c_ref,
                                CAP * NKVH * D, 2e-3f, 2e-3f, "slice_write_f16");
            }
        }
        free(c_dev); free(c_ref);
    }
}

/* ---- 3. Semantic Regions Conformance (SDPA, ADD_RMSNORM, NORM_QUANT, GATED_ACT) ---- */

static void test_region_sdpa_conformance(velri_context *ctx, velri_device_id dev,
                                         velri_device_id ref_dev, const velri_device_caps *caps) {
    uint64_t rng = 0x6001ULL;
    const struct {
        uint32_t max_t, act_t, kv_len, max_ctx, nh, nkvh, dk, dv, sw;
        bool f16_kv, ring_kv, causal;
        const char *name;
    } cases[] = {
        /* Odd head dims (non-multiple of 4 & 32) + asymmetric dk/dv */
        {4U, 3U, 2U, 12U, 4U, 2U, 13U, 17U, 0U, false, false, true, "sdpa_f32_odd_dk13_dv17"},
        /* Decode T=1 with sliding window & ring KV */
        {4U, 1U, 7U, 12U, 4U, 2U, 32U, 32U, 4U, false, true, true, "sdpa_f32_ring_sw4"},
        /* F16 KV prefill T=3 */
        {4U, 3U, 2U, 12U, 4U, 2U, 32U, 32U, 0U, true, false, true, "sdpa_f16kv_prefill"},
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t mt = cases[ci].max_t, at = cases[ci].act_t;
        const uint32_t nh = cases[ci].nh, nkvh = cases[ci].nkvh;
        const uint32_t dk = cases[ci].dk, dv = cases[ci].dv, mctx = cases[ci].max_ctx;
        const velri_dtype kv_dt = cases[ci].f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;

        float *hq = (float *)calloc((size_t)mt * nh * dk, sizeof(float));
        float *hk = (float *)calloc((size_t)mt * nkvh * dk, sizeof(float));
        float *hv = (float *)calloc((size_t)mt * nkvh * dv, sizeof(float));
        size_t kc_bytes = (size_t)mctx * nkvh * dk * velri_dtype_bytes(kv_dt);
        size_t vc_bytes = (size_t)mctx * nkvh * dv * velri_dtype_bytes(kv_dt);
        void *kc_init = calloc(1U, kc_bytes), *vc_init = calloc(1U, vc_bytes);
        void *kc_dev = calloc(1U, kc_bytes), *vc_dev = calloc(1U, vc_bytes);
        void *kc_ref = calloc(1U, kc_bytes), *vc_ref = calloc(1U, vc_bytes);
        float *o_dev = (float *)calloc((size_t)mt * nh * dv, sizeof(float));
        float *o_ref = (float *)calloc((size_t)mt * nh * dv, sizeof(float));

        fill_f32(hq, (size_t)mt * nh * dk, &rng, 0.5f);
        fill_f32(hk, (size_t)mt * nkvh * dk, &rng, 0.5f);
        fill_f32(hv, (size_t)mt * nkvh * dv, &rng, 0.5f);
        fill_dtype(kv_dt, kc_init, (size_t)mctx * nkvh * dk, &rng, 0.4f);
        fill_dtype(kv_dt, vc_init, (size_t)mctx * nkvh * dv, &rng, 0.4f);
        memcpy(kc_dev, kc_init, kc_bytes); memcpy(vc_dev, vc_init, vc_bytes);
        memcpy(kc_ref, kc_init, kc_bytes); memcpy(vc_ref, vc_init, vc_bytes);

        velri_device_id devs[2] = {dev, ref_dev};
        void *kcs[2] = {kc_dev, kc_ref}, *vcs[2] = {vc_dev, vc_ref};
        float *outs[2] = {o_dev, o_ref};
        size_t scratch_unpacked[2] = {0U, 0U};
        uint32_t region_steps[2] = {0U, 0U};
        bool unsup = false;

        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "sdpa g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "sdpa b");
            const size_t dq[2] = {mt, (size_t)nh * dk}, dki[2] = {mt, (size_t)nkvh * dk},
                         dvi[2] = {mt, (size_t)nkvh * dv},
                         dkc[3] = {mctx, nkvh, dk}, dvc[3] = {mctx, nkvh, dv},
                         do2[2] = {mt, (size_t)nh * dv};
            velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor k = velri_b_input(b, VELRI_DTYPE_F32, 2U, dki);
            velri_tensor v = velri_b_input(b, VELRI_DTYPE_F32, 2U, dvi);
            velri_tensor kc = velri_b_state_ex(b, 1U, kv_dt, 3U, dkc, 0U);
            velri_tensor vc = velri_b_state_ex(b, 2U, kv_dt, 3U, dvc, 0U);
            q.is_seq_dynamic = k.is_seq_dynamic = v.is_seq_dynamic = true;
            const velri_sdpa_params sp = {
                .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = dk, .head_dim_v = dv,
                .sliding_window = cases[ci].sw,
                .max_ctx = cases[ci].ring_kv ? 32U : 0U,
                .causal = cases[ci].causal,
                .ring_kv = cases[ci].ring_kv,
            };
            velri_tensor a = velri_region_sdpa(b, q, k, v, kc, vc, &sp);
            velri_tensor out = velri_b_state_ex(b, 3U, VELRI_DTYPE_F32, 2U, do2, 0U);
            velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                .inputs = {a.view_id}, .outputs = {out.view_id}, .dynamic_seq = true,
                                .attr.axpby = {.alpha = 1.0f, .beta = 0.0f}};
            CONF_OK(velri_graph_add_op(g, &cp, devs[pass], nullptr), "sdpa cp");
            CONF_OK(velri_b_status(b), "sdpa b status");
            velri_b_destroy(b);

            fill_f32_const(outs[pass], (size_t)mt * nh * dv, k_conf_f32_sentinel);
            conf_bind_list bl = {0};
            bind_add_io(&bl, q.storage_id, hq, (size_t)mt * nh * dk * sizeof(float));
            bind_add_io(&bl, k.storage_id, hk, (size_t)mt * nkvh * dk * sizeof(float));
            bind_add_io(&bl, v.storage_id, hv, (size_t)mt * nkvh * dv * sizeof(float));
            bind_add_state(&bl, kc.storage_id, kcs[pass], kc_bytes);
            bind_add_state(&bl, vc.storage_id, vcs[pass], vc_bytes);
            bind_add_state(&bl, out.storage_id, outs[pass], (size_t)mt * nh * dv * sizeof(float));
            velri_step_params stp = {.has_seq_len = true, .seq_len_override = at,
                                     .has_kv_len = true, .kv_len_override = cases[ci].kv_len};
            velri_status st = run_graph_once_ex(ctx, g, &bl, &stp, &scratch_unpacked[pass],
                                                devs[pass], &region_steps[pass]);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && cases[ci].f16_kv) {
                unsup = true;
                break;
            }
            CONF_OK(st, cases[ci].name);
        }
        if (!unsup) {
            const bool expect_fused =
                (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_SDPA)) != 0U;
            CONF_CHECK(region_steps[0] == (expect_fused ? 1U : 0U),
                       "SDPA region collapsed count must match expect_fused");
            CONF_CHECK(region_steps[1] == 0U, "T0 reference SDPA must run as pure MatOps");
            float tol = cases[ci].f16_kv ? 3e-3f : 2e-4f;
            check_f32_close(o_dev, o_ref, (size_t)at * nh * dv, tol, tol, cases[ci].name);
            if (at < mt) {
                check_f32_exact_const(o_dev, (size_t)at * nh * dv, (size_t)mt * nh * dv,
                                      k_conf_f32_sentinel, "sdpa_tail_untouched");
            }
            if (expect_fused) {
                size_t score_bytes = (size_t)mt * nh * mctx * sizeof(float);
                CONF_CHECK(scratch_unpacked[0] + score_bytes <= scratch_unpacked[1],
                           "T1+ SDPA eliminates 100% of attention score scratch");
            }
        }
        free(hq); free(hk); free(hv); free(kc_init); free(vc_init);
        free(kc_dev); free(vc_dev); free(kc_ref); free(vc_ref); free(o_dev); free(o_ref);
    }
}

static void test_region_add_rmsnorm_conformance(velri_context *ctx, velri_device_id dev,
                                                velri_device_id ref_dev,
                                                const velri_device_caps *caps) {
    uint64_t rng = 0x7001ULL;
    const struct {
        size_t max_t, act_t, dim;
        bool has_w, unit_off, quant;
    } cases[] = {
        {1U, 1U, 13U, true,  false, false},
        {5U, 3U, 37U, false, false, false},
        {5U, 3U, 64U, true,  true,  false},
        {1U, 1U, 13U, true,  false, true},  /* Odd dim + quant (CPU fused, VK 2-stage) */
        {5U, 3U, 37U, true,  true,  true},  /* Odd dim + unit_offset + quant */
        {5U, 3U, 64U, false, false, true},  /* Weightless + quant (CPU fused, VK 2-stage) */
        {5U, 3U, 64U, true,  true,  true},  /* Aligned dim + quant */
    };
    const bool expect_fused =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_ADD_RMSNORM)) != 0U;
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        size_t mt = cases[ci].max_t, at = cases[ci].act_t, d = cases[ci].dim;
        float *hres = (float *)calloc(mt * d, sizeof(float));
        float *hdel = (float *)calloc(mt * d, sizeof(float));
        float *hw = (float *)calloc(d, sizeof(float));
        float *ro_dev = (float *)calloc(mt * d, sizeof(float));
        float *ro_ref = (float *)calloc(mt * d, sizeof(float));
        float *no_dev = (float *)calloc(mt * d, sizeof(float));
        float *no_ref = (float *)calloc(mt * d, sizeof(float));
        int8_t *qo_dev = (int8_t *)calloc(mt * d, 1U), *qo_ref = (int8_t *)calloc(mt * d, 1U);
        float *so_dev = (float *)calloc(mt, sizeof(float)), *so_ref = (float *)calloc(mt, sizeof(float));
        fill_f32(hres, mt * d, &rng, 1.0f);
        fill_f32(hdel, mt * d, &rng, 0.7f);
        fill_f32(hw, d, &rng, 0.8f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *ros[2] = {ro_dev, ro_ref}, *nos[2] = {no_dev, no_ref}, *sos[2] = {so_dev, so_ref};
        int8_t *qos[2] = {qo_dev, qo_ref};
        /* Pass A: run the real `velri_region_add_rmsnorm` emitter with STATE residual/outputs. */
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(ros[pass], hres, mt * d * sizeof(float));
            fill_f32_const(nos[pass], mt * d, k_conf_f32_sentinel);
            fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "ar g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "ar b");
            const size_t d2[2] = {mt, d}, d1[1] = {d}, ds1[1] = {mt};
            velri_tensor res = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, d2, 0U);
            velri_tensor din = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
            res.is_seq_dynamic = din.is_seq_dynamic = true;
            velri_tensor w = cases[ci].has_w ? velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1)
                                             : VELRI_TENSOR_NONE;

            const velri_add_rmsnorm_params p = {
                .eps = 1e-5f, .unit_offset = cases[ci].unit_off, .quantize_out = cases[ci].quant};
            velri_tensor qt = VELRI_TENSOR_NONE, st_t = VELRI_TENSOR_NONE;
            velri_tensor nt = velri_region_add_rmsnorm(b, res, din, w, &p, &res,
                                                       cases[ci].quant ? &qt : nullptr,
                                                       cases[ci].quant ? &st_t : nullptr);
            velri_tensor out_n = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 2U, d2, 0U);
            velri_op_desc cp_n = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {nt.view_id}, .outputs = {out_n.view_id},
                                  .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
            CONF_OK(velri_graph_add_op(g, &cp_n, devs[pass], nullptr), "ar cp_n");

            velri_tensor out_s = VELRI_TENSOR_NONE;
            if (cases[ci].quant) {
                out_s = velri_b_state_ex(b, 3U, VELRI_DTYPE_F32, 1U, ds1, 0U);
                velri_op_desc cp_s = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {st_t.view_id}, .outputs = {out_s.view_id},
                                      .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp_s, devs[pass], nullptr), "ar cp_s");
                (void)qt;
            }
            CONF_OK(velri_b_status(b), "ar b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_state(&bl, res.storage_id, ros[pass], mt * d * sizeof(float));
            bind_add_io(&bl, din.storage_id, hdel, mt * d * sizeof(float));
            if (cases[ci].has_w) bind_add_weight(&bl, w.storage_id, hw, d * sizeof(float));
            bind_add_state(&bl, out_n.storage_id, nos[pass], mt * d * sizeof(float));
            if (cases[ci].quant) {
                bind_add_state(&bl, out_s.storage_id, sos[pass], mt * sizeof(float));
            }
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
            uint32_t reg_steps = 0U;
            CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps),
                    "run ADD_RMSNORM");
            if (pass == 0) {
                CONF_CHECK(reg_steps == (expect_fused ? 1U : 0U),
                           "ADD_RMSNORM emitter collapsed count must match expect_fused");
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference ADD_RMSNORM must run as pure MatOps");
            }
            velri_graph_destroy(g);
        }
        check_f32_close(ro_dev, ro_ref, at * d, 1e-4f, 1e-4f, "region_add_rmsnorm_res");
        check_f32_close(no_dev, no_ref, at * d, 2e-4f, 1e-4f, "region_add_rmsnorm_norm");
        if (at < mt) {
            check_f32_exact_buf(ro_dev, hres, at * d, mt * d, "add_rmsnorm_res_tail_untouched");
            check_f32_exact_const(no_dev, at * d, mt * d, k_conf_f32_sentinel,
                                  "add_rmsnorm_norm_tail_untouched");
        }
        if (cases[ci].quant) {
            check_f32_close(so_dev, so_ref, at, 1e-5f, 1e-3f, "region_add_rmsnorm_scale");
            if (at < mt) {
                check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                      "add_rmsnorm_scale_tail_untouched");
            }
        }
        /* Pass B: direct STATE-backed I8/scale/norm/residual parity + tail check for quant=true. */
        if (cases[ci].quant) {
            for (int pass = 0; pass < 2; ++pass) {
                memcpy(ros[pass], hres, mt * d * sizeof(float));
                fill_f32_const(nos[pass], mt * d, k_conf_f32_sentinel);
                memset(qos[pass], (int)(uint8_t)k_conf_i8_sentinel, mt * d);
                fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "arq g");
                velri_storage_id sres = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, mt * d, devs[pass]);
                velri_storage_id sdel = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, mt * d, devs[pass]);
                velri_storage_id sw = VELRI_INVALID_ID;
                velri_storage_id sn = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, mt * d, devs[pass]);
                velri_storage_id sq = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_I8, mt * d, devs[pass]);
                velri_storage_id ss = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, mt, devs[pass]);
                const size_t d2[2] = {mt, d}, d1[1] = {d}, ds1[1] = {mt};
                velri_view_id vres = add_view(g, sres, VELRI_DTYPE_F32, 2U, d2);
                velri_view_id vdel = add_view(g, sdel, VELRI_DTYPE_F32, 2U, d2);
                velri_view_id vw = VELRI_INVALID_ID;
                if (cases[ci].has_w) {
                    sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, d, devs[pass]);
                    vw = add_view(g, sw, VELRI_DTYPE_F32, 1U, d1);
                }
                velri_view_id vn = add_view(g, sn, VELRI_DTYPE_F32, 2U, d2);
                velri_view_id vq = add_view(g, sq, VELRI_DTYPE_I8, 2U, d2);
                velri_view_id vs = add_view(g, ss, VELRI_DTYPE_F32, 1U, ds1);

                velri_node_id n0 = VELRI_INVALID_ID, n2 = VELRI_INVALID_ID;
                velri_op_desc o0 = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 2U, .num_outputs = 1U,
                                    .inputs = {vres, vdel}, .outputs = {vres}, .dynamic_seq = true,
                                    .attr.axpby = {.alpha = 1.0f, .beta = 1.0f}};
                velri_op_desc o1 = {.kind = VELRI_OP_RMSNORM,
                                    .num_inputs = cases[ci].has_w ? 2U : 1U, .num_outputs = 1U,
                                    .inputs = {vres, vw}, .outputs = {vn}, .dynamic_seq = true,
                                    .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = cases[ci].unit_off}};
                velri_op_desc o2 = {.kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                                    .inputs = {vn}, .outputs = {vq, vs}, .dynamic_seq = true};
                CONF_OK(velri_graph_add_op(g, &o0, devs[pass], &n0), "arq o0");
                CONF_OK(velri_graph_add_op(g, &o1, devs[pass], nullptr), "arq o1");
                CONF_OK(velri_graph_add_op(g, &o2, devs[pass], &n2), "arq o2");
                velri_graph_region reg = {
                    .kind = VELRI_REGION_ADD_RMSNORM, .first_node = n0, .last_node = n2,
                    .num_inputs = cases[ci].has_w ? 3U : 2U, .num_outputs = 4U,
                    .inputs = {vres, vdel, vw}, .outputs = {vres, vn, vq, vs},
                    .dynamic_seq = true,
                    .attr.add_rmsnorm = {.eps = 1e-5f, .unit_offset = cases[ci].unit_off,
                                         .quantize_out = true},
                };
                CONF_OK(velri_graph_add_region(g, &reg), "arq reg");
                conf_bind_list bl = {0};
                bind_add_state(&bl, sres, ros[pass], mt * d * sizeof(float));
                bind_add_io(&bl, sdel, hdel, mt * d * sizeof(float));
                if (cases[ci].has_w) bind_add_weight(&bl, sw, hw, d * sizeof(float));
                bind_add_state(&bl, sn, nos[pass], mt * d * sizeof(float));
                bind_add_state(&bl, sq, qos[pass], mt * d);
                bind_add_state(&bl, ss, sos[pass], mt * sizeof(float));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
                uint32_t reg_steps = 0U;
                CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps), "run arq");
                if (pass == 0) {
                    CONF_CHECK(reg_steps == (expect_fused ? 1U : 0U),
                               "ADD_RMSNORM(quant) collapsed count must match expect_fused");
                }
                velri_graph_destroy(g);
            }
            check_f32_close(ro_dev, ro_ref, at * d, 1e-4f, 1e-4f, "region_add_rmsnorm_q_res");
            check_f32_close(no_dev, no_ref, at * d, 2e-4f, 1e-4f, "region_add_rmsnorm_q_norm");
            check_quant_close(qo_dev, so_dev, qo_ref, so_ref, at, d, "region_add_rmsnorm_q_i8");
            if (at < mt) {
                check_f32_exact_buf(ro_dev, hres, at * d, mt * d, "add_rmsnorm_q_res_tail");
                check_f32_exact_const(no_dev, at * d, mt * d, k_conf_f32_sentinel,
                                      "add_rmsnorm_q_norm_tail");
                check_i8_exact_const(qo_dev, at * d, mt * d, k_conf_i8_sentinel,
                                     "add_rmsnorm_q_i8_tail");
                check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                      "add_rmsnorm_q_scale_tail");
            }
        }
        free(hres); free(hdel); free(hw); free(ro_dev); free(ro_ref);
        free(no_dev); free(no_ref); free(qo_dev); free(qo_ref); free(so_dev); free(so_ref);
    }
}

static void test_region_norm_quant_conformance(velri_context *ctx, velri_device_id dev,
                                               velri_device_id ref_dev,
                                               const velri_device_caps *caps) {
    uint64_t rng = 0x8001ULL;
    const struct {
        size_t max_t, act_t, dim;
        bool is_ln, unit_off, has_w, has_bias, inplace;
    } cases[] = {
        {1U, 1U, 13U, false, false, true,  false, false}, /* RMS odd dim (VK fallback, CPU fused) */
        {5U, 3U, 37U, false, true,  true,  false, false}, /* RMS odd dim + unit_offset */
        {5U, 3U, 37U, false, false, false, false, false}, /* RMS without weight (odd) */
        {5U, 3U, 64U, false, false, false, false, false}, /* RMS without weight (aligned) */
        {5U, 3U, 64U, false, false, true,  false, false}, /* RMS aligned (CPU & VK fused) */
        {5U, 3U, 64U, false, true,  true,  false, false}, /* RMS aligned + unit_offset */
        {5U, 3U, 64U, false, false, true,  false, true},  /* RMS aligned IN-PLACE (CPU & VK fused) */
        {1U, 1U, 13U, true,  false, true,  true,  false}, /* LayerNorm odd dim (CPU fused, VK fallback) */
        {5U, 3U, 64U, true,  false, true,  true,  false}, /* LayerNorm aligned + bias */
        {5U, 3U, 37U, true,  false, true,  false, false}, /* LayerNorm without bias */
        {5U, 3U, 37U, true,  false, false, false, false}, /* LayerNorm without weight/bias */
        {5U, 3U, 64U, true,  false, true,  true,  true},  /* LayerNorm IN-PLACE + bias */
    };
    const bool has_nq_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_NORM_QUANT)) != 0U;
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        size_t mt = cases[ci].max_t, at = cases[ci].act_t, d = cases[ci].dim;
        /* Only the canonical instance (RMSNorm with weight, 16-byte aligned rows) is mandatory for a
         * device claiming the bit; other instances are the backend's per-instance choice, checked by
         * the dry-run/prepare agreement in run_graph_once_ex. */
        const bool canonical_eligible = !cases[ci].is_ln && cases[ci].has_w && ((d & 3U) == 0U);
        const bool expect_fused = has_nq_bit && canonical_eligible;

        float *hx = (float *)calloc(mt * d, sizeof(float));
        float *hw = (float *)calloc(d, sizeof(float));
        float *hb = (float *)calloc(d, sizeof(float));
        float *no_dev = (float *)calloc(mt * d, sizeof(float));
        float *no_ref = (float *)calloc(mt * d, sizeof(float));
        int8_t *qo_dev = (int8_t *)calloc(mt * d, 1U), *qo_ref = (int8_t *)calloc(mt * d, 1U);
        float *so_dev = (float *)calloc(mt, sizeof(float)), *so_ref = (float *)calloc(mt, sizeof(float));
        fill_f32(hx, mt * d, &rng, 1.5f);
        fill_f32(hw, d, &rng, 0.8f);
        fill_f32(hb, d, &rng, 0.3f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *nos[2] = {no_dev, no_ref}, *sos[2] = {so_dev, so_ref};
        int8_t *qos[2] = {qo_dev, qo_ref};

        /* Pass A: run the real `velri_region_norm_quant` library emitter on real backends. */
        for (int pass = 0; pass < 2; ++pass) {
            if (cases[ci].inplace) {
                memcpy(nos[pass], hx, mt * d * sizeof(float));
            } else {
                fill_f32_const(nos[pass], mt * d, k_conf_f32_sentinel);
            }
            fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "nq emit g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "nq emit b");
            const size_t d2[2] = {mt, d}, d1[1] = {d}, ds1[1] = {mt};
            velri_tensor x = cases[ci].inplace
                                 ? velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, d2, 0U)
                                 : velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
            x.is_seq_dynamic = true;
            velri_tensor w = cases[ci].has_w ? velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, d1)
                                             : VELRI_TENSOR_NONE;
            velri_tensor bias = (cases[ci].is_ln && cases[ci].has_bias)
                                    ? velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, d1)
                                    : VELRI_TENSOR_NONE;
            const velri_norm_quant_params p = {
                .is_layernorm = cases[ci].is_ln,
                .eps = 1e-5f,
                .unit_offset = cases[ci].unit_off,
                .inplace = cases[ci].inplace,
            };
            velri_tensor qt = VELRI_TENSOR_NONE, st_t = VELRI_TENSOR_NONE;
            velri_tensor nt = velri_region_norm_quant(b, x, w, bias, &p, &qt, &st_t);
            if (cases[ci].inplace) {
                CONF_CHECK(nt.storage_id == x.storage_id,
                           "velri_region_norm_quant inplace must reuse x storage");
            }
            velri_tensor out_n = x;
            if (!cases[ci].inplace) {
                out_n = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 2U, d2, 0U);
                velri_op_desc cp_n = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {nt.view_id}, .outputs = {out_n.view_id},
                                      .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp_n, devs[pass], nullptr), "nq emit cp_n");
            }
            velri_tensor out_s = velri_b_state_ex(b, 3U, VELRI_DTYPE_F32, 1U, ds1, 0U);
            velri_op_desc cp_s = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {st_t.view_id}, .outputs = {out_s.view_id},
                                  .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
            CONF_OK(velri_graph_add_op(g, &cp_s, devs[pass], nullptr), "nq emit cp_s");
            (void)qt;
            CONF_OK(velri_b_status(b), "nq emit b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            if (cases[ci].inplace) {
                bind_add_state(&bl, x.storage_id, nos[pass], mt * d * sizeof(float));
            } else {
                bind_add_io(&bl, x.storage_id, hx, mt * d * sizeof(float));
                bind_add_state(&bl, out_n.storage_id, nos[pass], mt * d * sizeof(float));
            }
            if (cases[ci].has_w) bind_add_weight(&bl, w.storage_id, hw, d * sizeof(float));
            if (cases[ci].is_ln && cases[ci].has_bias) {
                bind_add_weight(&bl, bias.storage_id, hb, d * sizeof(float));
            }
            bind_add_state(&bl, out_s.storage_id, sos[pass], mt * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
            uint32_t reg_steps = 0U;
            CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps),
                    "run NORM_QUANT emitter");
            if (pass == 0) {
                if (expect_fused) {
                    CONF_CHECK(reg_steps == 1U,
                               "NORM_QUANT emitter eligible case must prepare natively");
                } else if (!has_nq_bit) {
                    CONF_CHECK(reg_steps == 0U, "device without NORM_QUANT bit must fall back");
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference NORM_QUANT emitter must run as MatOps");
            }
            velri_graph_destroy(g);
        }
        check_f32_close(no_dev, no_ref, at * d, 2e-4f, 1e-4f, "region_norm_quant_emit_norm");
        check_f32_close(so_dev, so_ref, at, 1e-5f, 1e-3f, "region_norm_quant_emit_scale");
        if (at < mt) {
            if (cases[ci].inplace) {
                check_f32_exact_buf(no_dev, hx, at * d, mt * d, "norm_quant_emit_inplace_tail");
            } else {
                check_f32_exact_const(no_dev, at * d, mt * d, k_conf_f32_sentinel,
                                      "norm_quant_emit_norm_tail");
            }
            check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                  "norm_quant_emit_scale_tail");
        }

        /* Pass B: direct STATE-backed I8/scale/norm parity + tail check. */
        for (int pass = 0; pass < 2; ++pass) {
            if (cases[ci].inplace) {
                memcpy(nos[pass], hx, mt * d * sizeof(float));
            } else {
                fill_f32_const(nos[pass], mt * d, k_conf_f32_sentinel);
            }
            memset(qos[pass], (int)(uint8_t)k_conf_i8_sentinel, mt * d);
            fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "nq g");
            velri_storage_id sx = add_storage(
                g, cases[ci].inplace ? VELRI_STORAGE_STATE : VELRI_STORAGE_INPUT, VELRI_DTYPE_F32,
                mt * d, devs[pass]);
            velri_storage_id sw = VELRI_INVALID_ID;
            velri_storage_id sn = cases[ci].inplace
                                      ? sx
                                      : add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32,
                                                    mt * d, devs[pass]);
            velri_storage_id sq = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_I8, mt * d, devs[pass]);
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, mt, devs[pass]);
            const size_t d2[2] = {mt, d}, d1[1] = {d}, ds1[1] = {mt};
            velri_view_id vx = add_view(g, sx, VELRI_DTYPE_F32, 2U, d2);
            velri_view_id vw = VELRI_INVALID_ID;
            if (cases[ci].has_w) {
                sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, d, devs[pass]);
                vw = add_view(g, sw, VELRI_DTYPE_F32, 1U, d1);
            }
            velri_view_id vn = cases[ci].inplace ? vx : add_view(g, sn, VELRI_DTYPE_F32, 2U, d2);
            velri_view_id vq = add_view(g, sq, VELRI_DTYPE_I8, 2U, d2);
            velri_view_id vs = add_view(g, ss, VELRI_DTYPE_F32, 1U, ds1);
            velri_view_id vb = VELRI_INVALID_ID;
            velri_storage_id sb = VELRI_INVALID_ID;
            if (cases[ci].is_ln && cases[ci].has_bias) {
                sb = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, d, devs[pass]);
                vb = add_view(g, sb, VELRI_DTYPE_F32, 1U, d1);
            }
            velri_node_id n0 = VELRI_INVALID_ID, n1 = VELRI_INVALID_ID;
            uint32_t nin = (cases[ci].is_ln && cases[ci].has_bias)
                               ? 3U
                               : (cases[ci].has_w ? 2U : 1U);
            velri_op_desc o0 = {
                .kind = cases[ci].is_ln ? VELRI_OP_LAYERNORM : VELRI_OP_RMSNORM,
                .num_inputs = nin, .num_outputs = 1U,
                .inputs = {vx, vw, vb}, .outputs = {vn}, .dynamic_seq = true,
            };
            if (cases[ci].is_ln) {
                o0.attr.layernorm.eps = 1e-5f;
            } else {
                o0.attr.rmsnorm.eps = 1e-5f;
                o0.attr.rmsnorm.unit_offset = cases[ci].unit_off;
            }
            velri_op_desc o1 = {.kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                                .inputs = {vn}, .outputs = {vq, vs}, .dynamic_seq = true};
            CONF_OK(velri_graph_add_op(g, &o0, devs[pass], &n0), "nq o0");
            CONF_OK(velri_graph_add_op(g, &o1, devs[pass], &n1), "nq o1");
            velri_graph_region reg = {
                .kind = VELRI_REGION_NORM_QUANT, .first_node = n0, .last_node = n1,
                .num_inputs = nin, .num_outputs = 3U,
                .inputs = {vx, vw, vb}, .outputs = {vn, vq, vs},
                .dynamic_seq = true,
                .attr.norm_quant = {.is_layernorm = cases[ci].is_ln, .eps = 1e-5f,
                                    .unit_offset = cases[ci].unit_off},
            };
            CONF_OK(velri_graph_add_region(g, &reg), "nq reg");
            conf_bind_list bl = {0};
            if (cases[ci].inplace) {
                bind_add_state(&bl, sx, nos[pass], mt * d * sizeof(float));
            } else {
                bind_add_io(&bl, sx, hx, mt * d * sizeof(float));
                bind_add_state(&bl, sn, nos[pass], mt * d * sizeof(float));
            }
            if (sw != VELRI_INVALID_ID) bind_add_weight(&bl, sw, hw, d * sizeof(float));
            if (sb != VELRI_INVALID_ID) bind_add_weight(&bl, sb, hb, d * sizeof(float));
            bind_add_state(&bl, sq, qos[pass], mt * d);
            bind_add_state(&bl, ss, sos[pass], mt * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
            uint32_t reg_steps = 0U;
            CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps),
                    "run NORM_QUANT");
            if (pass == 0) {
                if (expect_fused) {
                    CONF_CHECK(reg_steps == 1U, "NORM_QUANT eligible case must prepare natively");
                } else if (!has_nq_bit) {
                    CONF_CHECK(reg_steps == 0U, "device without NORM_QUANT bit must fall back");
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference NORM_QUANT must run as pure MatOps");
            }
            velri_graph_destroy(g);
        }
        check_f32_close(no_dev, no_ref, at * d, 2e-4f, 1e-4f, "region_norm_quant_norm");
        check_quant_close(qo_dev, so_dev, qo_ref, so_ref, at, d, "region_norm_quant_i8");
        if (at < mt) {
            if (cases[ci].inplace) {
                check_f32_exact_buf(no_dev, hx, at * d, mt * d, "norm_quant_inplace_tail");
            } else {
                check_f32_exact_const(no_dev, at * d, mt * d, k_conf_f32_sentinel,
                                      "norm_quant_norm_tail");
            }
            check_i8_exact_const(qo_dev, at * d, mt * d, k_conf_i8_sentinel, "norm_quant_i8_tail");
            check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel, "norm_quant_scale_tail");
        }
        free(hx); free(hw); free(hb); free(no_dev); free(no_ref);
        free(qo_dev); free(qo_ref); free(so_dev); free(so_ref);
    }
}

static void test_region_gated_act_conformance(velri_context *ctx, velri_device_id dev,
                                              velri_device_id ref_dev,
                                              const velri_device_caps *caps) {
    uint64_t rng = 0x9001ULL;
    const struct {
        size_t max_t, act_t, dim;
        velri_act_kind act;
        float clamp;
        bool quant;
        bool inplace_gate;
    } cases[] = {
        {1U, 1U, 13U, VELRI_ACT_SILU,      0.0f, false, false},
        {5U, 3U, 37U, VELRI_ACT_SILU,      1.5f, false, false},
        {5U, 3U, 64U, VELRI_ACT_GELU_TANH, 1.5f, false, true},  /* In-place gate F32 */
        {3U, 3U, 13U, VELRI_ACT_RELU2,     0.0f, false, false}, /* Unsupported fused act -> MatOp fallback */
        {1U, 1U, 13U, VELRI_ACT_SILU,      1.5f, true,  false}, /* Odd dim quant (CPU fused, VK 2-stage) */
        {5U, 3U, 37U, VELRI_ACT_SILU,      1.5f, true,  true},  /* Engine I8 MLP form (in-place gate + quant, odd) */
        {5U, 3U, 64U, VELRI_ACT_SILU,      1.5f, true,  true},  /* Engine I8 MLP form (in-place gate + quant, aligned SiLU) */
        {5U, 3U, 64U, VELRI_ACT_GELU_TANH, 1.5f, true,  true},  /* Engine I8 MLP form (in-place gate + quant, aligned GeLU) */
        {5U, 3U, 64U, VELRI_ACT_SILU,      0.0f, true,  false}, /* Out-of-place aligned SiLU + quant */
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        size_t mt = cases[ci].max_t, at = cases[ci].act_t, d = cases[ci].dim;
        const bool eligible =
            (cases[ci].act == VELRI_ACT_SILU || cases[ci].act == VELRI_ACT_GELU_TANH);
        const bool expect_fused =
            ((caps->supported_regions_mask & velri_region_bit(VELRI_REGION_GATED_ACT)) != 0U) &&
            eligible;

        float *hg = (float *)calloc(mt * d, sizeof(float));
        float *hu = (float *)calloc(mt * d, sizeof(float));
        float *yo_dev = (float *)calloc(mt * d, sizeof(float));
        float *yo_ref = (float *)calloc(mt * d, sizeof(float));
        int8_t *qo_dev = (int8_t *)calloc(mt * d, 1U), *qo_ref = (int8_t *)calloc(mt * d, 1U);
        float *so_dev = (float *)calloc(mt, sizeof(float)), *so_ref = (float *)calloc(mt, sizeof(float));
        fill_f32(hg, mt * d, &rng, 2.5f);
        fill_f32(hu, mt * d, &rng, 2.5f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *yos[2] = {yo_dev, yo_ref}, *sos[2] = {so_dev, so_ref};
        int8_t *qos[2] = {qo_dev, qo_ref};
        size_t scratch_unpacked[2] = {0U, 0U};

        /* Pass A: run the real `velri_region_gated_act` library emitter on real backends. */
        for (int pass = 0; pass < 2; ++pass) {
            if (cases[ci].inplace_gate) {
                memcpy(yos[pass], hg, mt * d * sizeof(float));
            } else {
                fill_f32_const(yos[pass], mt * d, k_conf_f32_sentinel);
            }
            fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "ga emit g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "ga emit b");
            const size_t d2[2] = {mt, d}, ds1[1] = {mt};
            velri_tensor gate = cases[ci].inplace_gate
                                    ? velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 2U, d2, 0U)
                                    : velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
            velri_tensor up = velri_b_input(b, VELRI_DTYPE_F32, 2U, d2);
            gate.is_seq_dynamic = up.is_seq_dynamic = true;
            const velri_gated_act_params p = {
                .act_kind = cases[ci].act,
                .clamp_limit = cases[ci].clamp,
                .inplace_gate = cases[ci].inplace_gate,
                .quantize_out = cases[ci].quant,
            };
            velri_tensor qt = VELRI_TENSOR_NONE, st_t = VELRI_TENSOR_NONE;
            velri_tensor yt = velri_region_gated_act(b, gate, up, &p,
                                                     cases[ci].quant ? &qt : nullptr,
                                                     cases[ci].quant ? &st_t : nullptr);
            if (cases[ci].inplace_gate) {
                CONF_CHECK(yt.storage_id == gate.storage_id,
                           "velri_region_gated_act inplace_gate must reuse gate storage");
            }
            velri_tensor out_y = gate;
            if (!cases[ci].inplace_gate) {
                out_y = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 2U, d2, 0U);
                velri_op_desc cp_y = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {yt.view_id}, .outputs = {out_y.view_id},
                                      .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp_y, devs[pass], nullptr), "ga emit cp_y");
            }
            velri_tensor out_s = VELRI_TENSOR_NONE;
            if (cases[ci].quant) {
                out_s = velri_b_state_ex(b, 3U, VELRI_DTYPE_F32, 1U, ds1, 0U);
                velri_op_desc cp_s = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {st_t.view_id}, .outputs = {out_s.view_id},
                                      .dynamic_seq = true, .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp_s, devs[pass], nullptr), "ga emit cp_s");
                (void)qt;
            }
            CONF_OK(velri_b_status(b), "ga emit b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            if (cases[ci].inplace_gate) {
                bind_add_state(&bl, gate.storage_id, yos[pass], mt * d * sizeof(float));
            } else {
                bind_add_io(&bl, gate.storage_id, hg, mt * d * sizeof(float));
                bind_add_state(&bl, out_y.storage_id, yos[pass], mt * d * sizeof(float));
            }
            bind_add_io(&bl, up.storage_id, hu, mt * d * sizeof(float));
            if (cases[ci].quant) {
                bind_add_state(&bl, out_s.storage_id, sos[pass], mt * sizeof(float));
            }
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
            uint32_t reg_steps = 0U;
            CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, &scratch_unpacked[pass], devs[pass],
                                      &reg_steps),
                    "run GATED_ACT emitter");
            if (pass == 0) {
                CONF_CHECK(reg_steps == (expect_fused ? 1U : 0U),
                           "GATED_ACT emitter collapsed count must match expect_fused");
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference GATED_ACT emitter must run as MatOps");
            }
            velri_graph_destroy(g);
        }
        check_f32_close(yo_dev, yo_ref, at * d, 2e-4f, 1e-4f, "region_gated_act_emit_y");
        if (at < mt) {
            if (cases[ci].inplace_gate) {
                check_f32_exact_buf(yo_dev, hg, at * d, mt * d, "gated_act_emit_inplace_tail");
            } else {
                check_f32_exact_const(yo_dev, at * d, mt * d, k_conf_f32_sentinel,
                                      "gated_act_emit_y_tail");
            }
        }
        if (cases[ci].quant) {
            check_f32_close(so_dev, so_ref, at, 1e-5f, 1e-3f, "region_gated_act_emit_scale");
            if (at < mt) {
                check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                      "gated_act_emit_scale_tail");
            }
        }
        /* Verify T2/T1-with-GATED_ACT eliminates internal up_eff clamp scratch. */
        if (expect_fused && cases[ci].clamp > 0.0f) {
            CONF_CHECK(scratch_unpacked[0] + mt * d * sizeof(float) <= scratch_unpacked[1],
                       "fused GATED_ACT eliminates 100% of clamped-up scratch");
        }

        /* Pass B: direct STATE-backed I8/scale/y parity + tail check for quant=true. */
        if (cases[ci].quant) {
            for (int pass = 0; pass < 2; ++pass) {
                if (cases[ci].inplace_gate) {
                    memcpy(yos[pass], hg, mt * d * sizeof(float));
                } else {
                    fill_f32_const(yos[pass], mt * d, k_conf_f32_sentinel);
                }
                memset(qos[pass], (int)(uint8_t)k_conf_i8_sentinel, mt * d);
                fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);

                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "ga g");
                velri_storage_id sg = add_storage(
                    g, cases[ci].inplace_gate ? VELRI_STORAGE_STATE : VELRI_STORAGE_INPUT,
                    VELRI_DTYPE_F32, mt * d, devs[pass]);
                velri_storage_id su = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, mt * d, devs[pass]);
                velri_storage_id sy = cases[ci].inplace_gate
                                          ? sg
                                          : add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32,
                                                        mt * d, devs[pass]);
                const size_t d2[2] = {mt, d}, ds1[1] = {mt};
                velri_view_id vg = add_view(g, sg, VELRI_DTYPE_F32, 2U, d2);
                velri_view_id vu = add_view(g, su, VELRI_DTYPE_F32, 2U, d2);
                velri_view_id vy = cases[ci].inplace_gate
                                       ? vg
                                       : add_view(g, sy, VELRI_DTYPE_F32, 2U, d2);

                velri_node_id n0 = VELRI_INVALID_ID, nlast = VELRI_INVALID_ID;
                velri_op_desc o_act = {
                    .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                    .inputs = {vg}, .outputs = {vy}, .dynamic_seq = true,
                    .attr.activation = {.kind = cases[ci].act, .clamp_limit = cases[ci].clamp},
                };
                CONF_OK(velri_graph_add_op(g, &o_act, devs[pass], &n0), "ga o_act");
                velri_view_id vu_eff = vu;
                if (cases[ci].clamp > 0.0f) {
                    velri_storage_id suc = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, mt * d, devs[pass]);
                    vu_eff = add_view(g, suc, VELRI_DTYPE_F32, 2U, d2);
                    velri_op_desc o_cl = {
                        .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                        .inputs = {vu}, .outputs = {vu_eff}, .dynamic_seq = true,
                        .attr.activation = {.kind = VELRI_ACT_IDENTITY, .clamp_limit = cases[ci].clamp},
                    };
                    CONF_OK(velri_graph_add_op(g, &o_cl, devs[pass], nullptr), "ga o_cl");
                }
                velri_op_desc o_mul = {
                    .kind = VELRI_OP_VEC_MUL, .num_inputs = 2U, .num_outputs = 1U,
                    .inputs = {vy, vu_eff}, .outputs = {vy}, .dynamic_seq = true,
                };
                CONF_OK(velri_graph_add_op(g, &o_mul, devs[pass], &nlast), "ga o_mul");

                velri_storage_id sq = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_I8, mt * d, devs[pass]);
                velri_storage_id ss = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, mt, devs[pass]);
                velri_view_id vq = add_view(g, sq, VELRI_DTYPE_I8, 2U, d2);
                velri_view_id vs = add_view(g, ss, VELRI_DTYPE_F32, 1U, ds1);
                velri_op_desc o_q = {.kind = VELRI_OP_QUANTIZE_ROW, .num_inputs = 1U, .num_outputs = 2U,
                                     .inputs = {vy}, .outputs = {vq, vs}, .dynamic_seq = true};
                CONF_OK(velri_graph_add_op(g, &o_q, devs[pass], &nlast), "ga o_q");

                velri_graph_region reg = {
                    .kind = VELRI_REGION_GATED_ACT, .first_node = n0, .last_node = nlast,
                    .num_inputs = 2U, .num_outputs = 3U,
                    .inputs = {vg, vu}, .outputs = {vy, vq, vs},
                    .dynamic_seq = true,
                    .attr.gated_act = {.act_kind = cases[ci].act, .clamp_limit = cases[ci].clamp,
                                       .quantize_out = true},
                };
                CONF_OK(velri_graph_add_region(g, &reg), "ga reg");

                conf_bind_list bl = {0};
                if (cases[ci].inplace_gate) {
                    bind_add_state(&bl, sg, yos[pass], mt * d * sizeof(float));
                } else {
                    bind_add_io(&bl, sg, hg, mt * d * sizeof(float));
                    bind_add_state(&bl, sy, yos[pass], mt * d * sizeof(float));
                }
                bind_add_io(&bl, su, hu, mt * d * sizeof(float));
                bind_add_state(&bl, sq, qos[pass], mt * d);
                bind_add_state(&bl, ss, sos[pass], mt * sizeof(float));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = at};
                uint32_t reg_steps = 0U;
                CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps),
                        "run GATED_ACT quant");
                if (pass == 0) {
                    CONF_CHECK(reg_steps == (expect_fused ? 1U : 0U),
                               "GATED_ACT quant collapsed count must match expect_fused");
                } else {
                    CONF_CHECK(reg_steps == 0U, "T0 reference GATED_ACT must run as pure MatOps");
                }
                velri_graph_destroy(g);
            }
            check_f32_close(yo_dev, yo_ref, at * d, 2e-4f, 1e-4f, "region_gated_act_y");
            check_quant_close(qo_dev, so_dev, qo_ref, so_ref, at, d, "region_gated_act_i8");
            if (at < mt) {
                if (cases[ci].inplace_gate) {
                    check_f32_exact_buf(yo_dev, hg, at * d, mt * d, "gated_act_q_inplace_tail");
                } else {
                    check_f32_exact_const(yo_dev, at * d, mt * d, k_conf_f32_sentinel,
                                          "gated_act_q_y_tail");
                }
                check_i8_exact_const(qo_dev, at * d, mt * d, k_conf_i8_sentinel,
                                     "gated_act_q_i8_tail");
                check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                      "gated_act_q_scale_tail");
            }
        }
        free(hg); free(hu); free(yo_dev); free(yo_ref);
        free(qo_dev); free(qo_ref); free(so_dev); free(so_ref);
    }
}

static void test_region_multi_linear_conformance(velri_context *ctx, velri_device_id dev,
                                                 velri_device_id ref_dev,
                                                 const velri_device_caps *caps) {
    uint64_t rng = 0xA001ULL;
    const struct {
        size_t max_t, act_t, k;
        uint32_t num_projs;
        size_t ms[3];
        velri_dtype x_dt, w_dt;
        bool is_w8a8;
        bool has_bias;
        uint32_t plan_flags;
    } cases[] = {
        {1U,  1U,  64U,  2U, {64U,  64U,  0U}, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  false, VELRI_PLAN_PACK_WEIGHTS},
        {1U,  1U,  64U,  3U, {64U,  32U, 32U}, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  true,  VELRI_PLAN_PACK_WEIGHTS},
        {64U, 48U, 128U, 2U, {128U, 128U, 0U}, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  true,  VELRI_PLAN_PACK_WEIGHTS},
        {64U, 64U, 128U, 3U, {128U, 64U, 64U}, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  false, 0U},
        {4U,  3U,  32U,  2U, {24U,  16U,  0U}, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, true,  0U},
        {1U,  1U,  64U,  3U, {64U,  32U, 32U}, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, true,  0U},
        {4U,  3U,  32U,  2U, {24U,  16U,  0U}, VELRI_DTYPE_F16, VELRI_DTYPE_F16, false, true,  0U},
    };
    const bool has_ml_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_MULTI_LINEAR)) != 0U;

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t mt = cases[ci].max_t, at = cases[ci].act_t, k = cases[ci].k;
        const uint32_t np = cases[ci].num_projs;
        const bool w8 = cases[ci].is_w8a8;
        const velri_dtype x_dt = cases[ci].x_dt;
        const velri_dtype w_dt = cases[ci].w_dt;

        void *hx = calloc(mt * k, velri_dtype_bytes(x_dt));
        float *hxs = (float *)calloc(mt, sizeof(float));
        void *hw[3] = {nullptr, nullptr, nullptr};
        float *hb[3] = {nullptr, nullptr, nullptr};
        float *hws[3] = {nullptr, nullptr, nullptr};
        float *yo_dev[3] = {nullptr, nullptr, nullptr};
        float *yo_ref[3] = {nullptr, nullptr, nullptr};
        fill_dtype(x_dt, hx, mt * k, &rng, 1.0f);
        for (size_t r = 0U; r < mt; ++r) hxs[r] = 0.02f * (1.0f + 0.1f * (float)(r % 5U));
        for (uint32_t p = 0U; p < np; ++p) {
            size_t m = cases[ci].ms[p];
            hw[p] = calloc(m * k, velri_dtype_bytes(w_dt));
            hb[p] = (float *)calloc(m, sizeof(float));
            hws[p] = (float *)calloc(m, sizeof(float));
            yo_dev[p] = (float *)calloc(mt * m, sizeof(float));
            yo_ref[p] = (float *)calloc(mt * m, sizeof(float));
            fill_dtype(w_dt, hw[p], m * k, &rng, 0.35f);
            fill_f32(hb[p], m, &rng, 0.25f);
            for (size_t c = 0U; c < m; ++c) hws[p][c] = 0.01f * (1.0f + 0.15f * (float)(c % 7U));
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float **yos[2] = {yo_dev, yo_ref};
        bool supported = true;

        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t p = 0U; p < np; ++p) {
                fill_f32_const(yos[pass][p], mt * cases[ci].ms[p], k_conf_f32_sentinel);
            }
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "ml g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "ml b");
            const size_t dx[2] = {mt, k}, dxs[1] = {mt};
            velri_tensor x = velri_b_input(b, x_dt, 2U, dx);
            x.is_seq_dynamic = (mt > 1U);
            velri_tensor xs = VELRI_TENSOR_NONE;
            if (w8) {
                xs = velri_b_input(b, VELRI_DTYPE_F32, 1U, dxs);
                xs.is_seq_dynamic = (mt > 1U);
            }
            velri_linear_proj_arg projs[3];
            uint64_t lid = 1U;
            for (uint32_t p = 0U; p < np; ++p) {
                const size_t dw[2] = {cases[ci].ms[p], k}, d1[1] = {cases[ci].ms[p]};
                projs[p].w = velri_b_weight(b, lid++, w_dt, 2U, dw);
                projs[p].bias_or_none = cases[ci].has_bias
                                            ? velri_b_weight(b, lid++, VELRI_DTYPE_F32, 1U, d1)
                                            : VELRI_TENSOR_NONE;
                projs[p].w_scale_or_none =
                    w8 ? velri_b_weight(b, lid++, VELRI_DTYPE_F32, 1U, d1) : VELRI_TENSOR_NONE;
            }
            velri_tensor ys[3];
            CONF_CHECK(velri_region_multi_linear(b, x, xs, projs, np, ys), "emit MULTI_LINEAR");
            velri_tensor outs[3];
            for (uint32_t p = 0U; p < np; ++p) {
                const size_t dy[2] = {mt, cases[ci].ms[p]};
                outs[p] = velri_b_state_ex(b, 100U + p, VELRI_DTYPE_F32, 2U, dy, 0U);
                velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                    .inputs = {ys[p].view_id}, .outputs = {outs[p].view_id},
                                    .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp, devs[pass], nullptr), "ml cp");
            }
            CONF_OK(velri_b_status(b), "ml b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, x.storage_id, hx, mt * k * velri_dtype_bytes(x_dt));
            if (w8) bind_add_io(&bl, xs.storage_id, hxs, mt * sizeof(float));
            for (uint32_t p = 0U; p < np; ++p) {
                size_t m = cases[ci].ms[p];
                bind_add_weight(&bl, projs[p].w.storage_id, hw[p], m * k * velri_dtype_bytes(w_dt));
                if (cases[ci].has_bias) {
                    bind_add_weight(&bl, projs[p].bias_or_none.storage_id, hb[p], m * sizeof(float));
                }
                if (w8) {
                    bind_add_weight(&bl, projs[p].w_scale_or_none.storage_id, hws[p],
                                    m * sizeof(float));
                }
                bind_add_state(&bl, outs[p].storage_id, yos[pass][p], mt * m * sizeof(float));
            }
            velri_step_params sp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
            uint32_t reg_steps = 0U;
            velri_status st = run_graph_once_flags(ctx, g, &bl, &sp,
                                                   pass == 0 ? cases[ci].plan_flags : 0U,
                                                   nullptr, 0U, &reg_steps);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && w8 && !has_ml_bit) {
                supported = false;
                break;
            }
            CONF_OK(st, "run MULTI_LINEAR");
            if (pass == 0) {
                if (w8 && mt == 1U) {
                    CONF_CHECK(reg_steps == (has_ml_bit ? 1U : 0U),
                               "MULTI_LINEAR W8A8 decode must match supported_regions_mask");
                } else if (!has_ml_bit) {
                    CONF_CHECK(reg_steps == 0U, "backend without MULTI_LINEAR bit must fall back");
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference MULTI_LINEAR must run as pure MatOps");
            }
        }
        if (supported) {
            const bool is_f16 = (x_dt == VELRI_DTYPE_F16 || w_dt == VELRI_DTYPE_F16);
            const float atol = w8 ? 5e-3f : (is_f16 ? 3e-3f : 2e-4f);
            const float rtol = w8 ? 2e-3f : (is_f16 ? 2e-3f : 2e-4f);
            for (uint32_t p = 0U; p < np; ++p) {
                size_t m = cases[ci].ms[p];
                check_f32_close(yo_dev[p], yo_ref[p], at * m, atol, rtol, "region_multi_linear");
                if (at < mt) {
                    check_f32_exact_const(yo_dev[p], at * m, mt * m, k_conf_f32_sentinel,
                                          "region_multi_linear_tail");
                }
            }
        }
        free(hx); free(hxs);
        for (uint32_t p = 0U; p < np; ++p) {
            free(hw[p]); free(hb[p]); free(hws[p]); free(yo_dev[p]); free(yo_ref[p]);
        }
    }
}

static void test_region_rope_qk_conformance(velri_context *ctx, velri_device_id dev,
                                            velri_device_id ref_dev,
                                            const velri_device_caps *caps) {
    uint64_t rng = 0xB001ULL;
    const struct {
        size_t max_t, act_t, nh, nkvh, hd, rot_dim, pos_off, max_pos;
        velri_rope_mode mode;
        bool inplace;
        bool input_tables;
    } cases[] = {
        {1U, 1U, 4U, 2U, 32U, 32U, 5U, 32U, VELRI_ROPE_HALF,        true,  false},
        {6U, 4U, 4U, 2U, 32U, 16U, 7U, 32U, VELRI_ROPE_HALF,        false, false},
        {6U, 4U, 4U, 2U, 32U, 32U, 3U, 32U, VELRI_ROPE_HALF,        true,  false},
        {1U, 1U, 4U, 2U, 32U, 32U, 2U, 32U, VELRI_ROPE_INTERLEAVED, false, false},
        {6U, 4U, 4U, 2U, 32U, 32U, 4U, 32U, VELRI_ROPE_INTERLEAVED, true,  false},
        /* Regression: VELRI_STORAGE_INPUT RoPE tables with max_pos == max_seq_len == 4 must not
         * be truncated to seq_len_override == 1 when pos_offset_override == 2. */
        {4U, 1U, 4U, 2U, 32U, 32U, 2U,  4U, VELRI_ROPE_HALF,        true,  true},
    };
    const bool has_rk_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_ROPE_QK)) != 0U;

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t mt = cases[ci].max_t, at = cases[ci].act_t;
        const size_t nh = cases[ci].nh, nkvh = cases[ci].nkvh, hd = cases[ci].hd;
        const size_t rdim = cases[ci].rot_dim, max_pos = cases[ci].max_pos;
        const size_t q_elems = mt * nh * hd, k_elems = mt * nkvh * hd;
        const size_t tbl_elems = max_pos * (rdim / 2U);

        float *hq = (float *)calloc(q_elems, sizeof(float));
        float *hk = (float *)calloc(k_elems, sizeof(float));
        float *hcos = (float *)calloc(tbl_elems, sizeof(float));
        float *hsin = (float *)calloc(tbl_elems, sizeof(float));
        float *qo_dev = (float *)calloc(q_elems, sizeof(float));
        float *qo_ref = (float *)calloc(q_elems, sizeof(float));
        float *ko_dev = (float *)calloc(k_elems, sizeof(float));
        float *ko_ref = (float *)calloc(k_elems, sizeof(float));
        fill_f32(hq, q_elems, &rng, 1.5f);
        fill_f32(hk, k_elems, &rng, 1.5f);
        fill_rope_tables(hcos, hsin, max_pos, rdim / 2U);

        velri_device_id devs[2] = {dev, ref_dev};
        float *qos[2] = {qo_dev, qo_ref}, *kos[2] = {ko_dev, ko_ref};
        for (int pass = 0; pass < 2; ++pass) {
            if (cases[ci].inplace) {
                memcpy(qos[pass], hq, q_elems * sizeof(float));
                memcpy(kos[pass], hk, k_elems * sizeof(float));
            } else {
                fill_f32_const(qos[pass], q_elems, k_conf_f32_sentinel);
                fill_f32_const(kos[pass], k_elems, k_conf_f32_sentinel);
            }
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "rqk g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "rqk b");
            const size_t dq[3] = {mt, nh, hd}, dk[3] = {mt, nkvh, hd}, dt[2] = {max_pos, rdim / 2U};
            velri_tensor q = cases[ci].inplace
                                 ? velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 3U, dq, 0U)
                                 : velri_b_input(b, VELRI_DTYPE_F32, 3U, dq);
            velri_tensor k = cases[ci].inplace
                                 ? velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 3U, dk, 0U)
                                 : velri_b_input(b, VELRI_DTYPE_F32, 3U, dk);
            q.is_seq_dynamic = k.is_seq_dynamic = (mt > 1U);
            velri_tensor ct = cases[ci].input_tables
                                  ? velri_b_input(b, VELRI_DTYPE_F32, 2U, dt)
                                  : velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dt);
            velri_tensor st = cases[ci].input_tables
                                  ? velri_b_input(b, VELRI_DTYPE_F32, 2U, dt)
                                  : velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dt);
            const velri_rope_qk_params rp = {
                .rotary_dim = rdim, .pos_offset = 0U, .mode = cases[ci].mode,
                .inplace = cases[ci].inplace};
            velri_tensor qo_t = VELRI_TENSOR_NONE, ko_t = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_region_rope_qk(b, q, k, ct, st, &rp, &qo_t, &ko_t), "emit ROPE_QK");
            velri_tensor out_q = q, out_k = k;
            if (!cases[ci].inplace) {
                out_q = velri_b_state_ex(b, 3U, VELRI_DTYPE_F32, 3U, dq, 0U);
                out_k = velri_b_state_ex(b, 4U, VELRI_DTYPE_F32, 3U, dk, 0U);
                velri_op_desc cpq = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                     .inputs = {qo_t.view_id}, .outputs = {out_q.view_id},
                                     .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
                velri_op_desc cpk = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                     .inputs = {ko_t.view_id}, .outputs = {out_k.view_id},
                                     .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cpq, devs[pass], nullptr), "rqk cpq");
                CONF_OK(velri_graph_add_op(g, &cpk, devs[pass], nullptr), "rqk cpk");
            }
            CONF_OK(velri_b_status(b), "rqk b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            if (cases[ci].inplace) {
                bind_add_state(&bl, q.storage_id, qos[pass], q_elems * sizeof(float));
                bind_add_state(&bl, k.storage_id, kos[pass], k_elems * sizeof(float));
            } else {
                bind_add_io(&bl, q.storage_id, hq, q_elems * sizeof(float));
                bind_add_io(&bl, k.storage_id, hk, k_elems * sizeof(float));
                bind_add_state(&bl, out_q.storage_id, qos[pass], q_elems * sizeof(float));
                bind_add_state(&bl, out_k.storage_id, kos[pass], k_elems * sizeof(float));
            }
            if (cases[ci].input_tables) {
                bind_add_io(&bl, ct.storage_id, hcos, tbl_elems * sizeof(float));
                bind_add_io(&bl, st.storage_id, hsin, tbl_elems * sizeof(float));
            } else {
                bind_add_weight(&bl, ct.storage_id, hcos, tbl_elems * sizeof(float));
                bind_add_weight(&bl, st.storage_id, hsin, tbl_elems * sizeof(float));
            }
            velri_step_params sp = {.has_pos_offset = true, .pos_offset_override = cases[ci].pos_off,
                                    .has_seq_len = (mt > 1U), .seq_len_override = at};
            uint32_t reg_steps = 0U;
            CONF_OK(run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps), "run ROPE_QK");
            velri_graph_destroy(g);
            if (pass == 0) {
                if (cases[ci].mode == VELRI_ROPE_HALF) {
                    CONF_CHECK(reg_steps == (has_rk_bit ? 1U : 0U),
                               "ROPE_QK half mode must match supported_regions_mask");
                } else if (!has_rk_bit) {
                    CONF_CHECK(reg_steps == 0U, "device without ROPE_QK bit must fall back");
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference ROPE_QK must run as pure MatOps");
            }
        }
        check_f32_close(qo_dev, qo_ref, at * nh * hd, 1e-4f, 1e-4f, "region_rope_qk_q");
        check_f32_close(ko_dev, ko_ref, at * nkvh * hd, 1e-4f, 1e-4f, "region_rope_qk_k");
        if (at < mt) {
            if (cases[ci].inplace) {
                check_f32_exact_buf(qo_dev, hq, at * nh * hd, q_elems, "rope_qk_q_inplace_tail");
                check_f32_exact_buf(ko_dev, hk, at * nkvh * hd, k_elems, "rope_qk_k_inplace_tail");
            } else {
                check_f32_exact_const(qo_dev, at * nh * hd, q_elems, k_conf_f32_sentinel,
                                      "rope_qk_q_tail");
                check_f32_exact_const(ko_dev, at * nkvh * hd, k_elems, k_conf_f32_sentinel,
                                      "rope_qk_k_tail");
            }
        }
        free(hq); free(hk); free(hcos); free(hsin);
        free(qo_dev); free(qo_ref); free(ko_dev); free(ko_ref);
    }
}

static void test_region_qkv_proj_conformance(velri_context *ctx, velri_device_id dev,
                                             velri_device_id ref_dev,
                                             const velri_device_caps *caps) {
    uint64_t rng = 0xC001ULL;
    const struct {
        size_t max_t, act_t, k;
        uint32_t nh, nkvh, hd;
        velri_dtype x_dt, w_dt;
        bool is_w8a8;
        bool has_bias;
        size_t pos_off;
    } cases[] = {
        {1U,  1U,  64U, 4U, 2U, 16U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, true,  5U},
        {1U,  1U,  64U, 4U, 2U, 16U, VELRI_DTYPE_F32, VELRI_DTYPE_F16, false, true,  3U},
        {64U, 48U, 128U, 4U, 2U, 32U, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  true,  2U},
    };
    const bool has_qkv_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_QKV_PROJ)) != 0U;
    const bool has_rk_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_ROPE_QK)) != 0U;
    const bool has_ml_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_MULTI_LINEAR)) != 0U;

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t mt = cases[ci].max_t, at = cases[ci].act_t, k = cases[ci].k;
        const uint32_t nh = cases[ci].nh, nkvh = cases[ci].nkvh, hd = cases[ci].hd;
        const size_t ms[3] = {(size_t)nh * hd, (size_t)nkvh * hd, (size_t)nkvh * hd};
        const size_t max_pos = mt + cases[ci].pos_off + 8U;
        const size_t tbl_elems = max_pos * (hd / 2U);
        const bool w8 = cases[ci].is_w8a8;

        void *hx = calloc(mt * k, velri_dtype_bytes(cases[ci].x_dt));
        float *hxs = (float *)calloc(mt, sizeof(float));
        void *hw[3];
        float *hb[3], *hws[3], *yo_dev[3], *yo_ref[3];
        float *hcos = (float *)calloc(tbl_elems, sizeof(float));
        float *hsin = (float *)calloc(tbl_elems, sizeof(float));
        fill_dtype(cases[ci].x_dt, hx, mt * k, &rng, 1.0f);
        for (size_t r = 0U; r < mt; ++r) hxs[r] = 0.02f * (1.0f + 0.1f * (float)(r % 5U));
        fill_rope_tables(hcos, hsin, max_pos, hd / 2U);
        for (uint32_t p = 0U; p < 3U; ++p) {
            hw[p] = calloc(ms[p] * k, velri_dtype_bytes(cases[ci].w_dt));
            hb[p] = (float *)calloc(ms[p], sizeof(float));
            hws[p] = (float *)calloc(ms[p], sizeof(float));
            yo_dev[p] = (float *)calloc(mt * ms[p], sizeof(float));
            yo_ref[p] = (float *)calloc(mt * ms[p], sizeof(float));
            fill_dtype(cases[ci].w_dt, hw[p], ms[p] * k, &rng, 0.35f);
            fill_f32(hb[p], ms[p], &rng, 0.25f);
            for (size_t c = 0U; c < ms[p]; ++c) hws[p][c] = 0.01f * (1.0f + 0.15f * (float)(c % 7U));
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float **yos[2] = {yo_dev, yo_ref};
        bool supported = true;

        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t p = 0U; p < 3U; ++p) {
                fill_f32_const(yos[pass][p], mt * ms[p], k_conf_f32_sentinel);
            }
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "qkv g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "qkv b");
            const size_t dx[2] = {mt, k}, dxs[1] = {mt}, dt[2] = {max_pos, hd / 2U};
            velri_tensor x = velri_b_input(b, cases[ci].x_dt, 2U, dx);
            x.is_seq_dynamic = (mt > 1U);
            velri_tensor xs = VELRI_TENSOR_NONE;
            if (w8) {
                xs = velri_b_input(b, VELRI_DTYPE_F32, 1U, dxs);
                xs.is_seq_dynamic = (mt > 1U);
            }
            velri_linear_proj_arg projs[3];
            uint64_t lid = 1U;
            for (uint32_t p = 0U; p < 3U; ++p) {
                const size_t dw[2] = {ms[p], k}, d1[1] = {ms[p]};
                projs[p].w = velri_b_weight(b, lid++, cases[ci].w_dt, 2U, dw);
                projs[p].bias_or_none = cases[ci].has_bias
                                            ? velri_b_weight(b, lid++, VELRI_DTYPE_F32, 1U, d1)
                                            : VELRI_TENSOR_NONE;
                projs[p].w_scale_or_none =
                    w8 ? velri_b_weight(b, lid++, VELRI_DTYPE_F32, 1U, d1) : VELRI_TENSOR_NONE;
            }
            velri_tensor ct = velri_b_weight(b, lid++, VELRI_DTYPE_F32, 2U, dt);
            velri_tensor st = velri_b_weight(b, lid++, VELRI_DTYPE_F32, 2U, dt);
            const velri_qkv_proj_params qp = {
                .n_heads = nh, .n_kv_heads = nkvh, .head_dim = hd,
                .has_rope = true, .rotary_dim = hd, .pos_offset = 0U, .rope_mode = VELRI_ROPE_HALF};
            velri_tensor q = VELRI_TENSOR_NONE, kt = VELRI_TENSOR_NONE, v = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_region_qkv_proj(b, x, xs, projs, ct, st, &qp, &q, &kt, &v),
                       "emit QKV_PROJ");
            velri_tensor qs[3] = {q, kt, v};
            velri_tensor outs[3];
            for (uint32_t p = 0U; p < 3U; ++p) {
                const size_t dy[2] = {mt, ms[p]};
                outs[p] = velri_b_state_ex(b, 100U + p, VELRI_DTYPE_F32, 2U, dy, 0U);
                velri_op_desc cp = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                    .inputs = {qs[p].view_id}, .outputs = {outs[p].view_id},
                                    .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp, devs[pass], nullptr), "qkv cp");
            }
            CONF_OK(velri_b_status(b), "qkv b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, x.storage_id, hx, mt * k * velri_dtype_bytes(cases[ci].x_dt));
            if (w8) bind_add_io(&bl, xs.storage_id, hxs, mt * sizeof(float));
            for (uint32_t p = 0U; p < 3U; ++p) {
                bind_add_weight(&bl, projs[p].w.storage_id, hw[p],
                                ms[p] * k * velri_dtype_bytes(cases[ci].w_dt));
                if (cases[ci].has_bias) {
                    bind_add_weight(&bl, projs[p].bias_or_none.storage_id, hb[p],
                                    ms[p] * sizeof(float));
                }
                if (w8) {
                    bind_add_weight(&bl, projs[p].w_scale_or_none.storage_id, hws[p],
                                    ms[p] * sizeof(float));
                }
                bind_add_state(&bl, outs[p].storage_id, yos[pass][p], mt * ms[p] * sizeof(float));
            }
            bind_add_weight(&bl, ct.storage_id, hcos, tbl_elems * sizeof(float));
            bind_add_weight(&bl, st.storage_id, hsin, tbl_elems * sizeof(float));
            velri_step_params sp = {.has_pos_offset = true, .pos_offset_override = cases[ci].pos_off,
                                    .has_seq_len = (mt > 1U), .seq_len_override = at};
            uint32_t reg_steps = 0U;
            velri_status rst = run_graph_once_ex(ctx, g, &bl, &sp, nullptr, 0U, &reg_steps);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && cases[ci].w_dt != VELRI_DTYPE_F32) {
                supported = false;
                break;
            }
            CONF_OK(rst, "run QKV_PROJ");
            if (pass == 0) {
                if (!w8 && mt == 1U) {
                    if (has_qkv_bit) {
                        CONF_CHECK(reg_steps == 1U, "dense decode QKV_PROJ must collapse natively");
                    }
                } else if (w8 && mt >= 64U) {
                    /* Hierarchical fallback: outer QKV_PROJ declines -> inner MULTI_LINEAR/ROPE_QK. */
                    if (has_rk_bit) {
                        CONF_CHECK(reg_steps >= 1U,
                                   "W8A8 prefill QKV_PROJ must descend to inner ROPE_QK (+ MULTI_LINEAR)");
                    } else if (has_ml_bit) {
                        CONF_CHECK(reg_steps == 1U,
                                   "W8A8 prefill QKV_PROJ must descend to inner MULTI_LINEAR");
                    } else {
                        CONF_CHECK(reg_steps == 0U, "T0 W8A8 prefill QKV_PROJ runs as MatOps");
                    }
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference QKV_PROJ must run as pure MatOps");
            }
        }
        if (supported) {
            const float atol = w8 ? 5e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 3e-3f : 2e-4f);
            const float rtol = w8 ? 2e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 2e-3f : 2e-4f);
            for (uint32_t p = 0U; p < 3U; ++p) {
                check_f32_close(yo_dev[p], yo_ref[p], at * ms[p], atol, rtol, "region_qkv_proj");
                if (at < mt) {
                    check_f32_exact_const(yo_dev[p], at * ms[p], mt * ms[p], k_conf_f32_sentinel,
                                          "region_qkv_proj_tail");
                }
            }
        }
        free(hx); free(hxs); free(hcos); free(hsin);
        for (uint32_t p = 0U; p < 3U; ++p) {
            free(hw[p]); free(hb[p]); free(hws[p]); free(yo_dev[p]); free(yo_ref[p]);
        }
    }
}

static void test_region_gated_mlp_conformance(velri_context *ctx, velri_device_id dev,
                                              velri_device_id ref_dev,
                                              const velri_device_caps *caps) {
    uint64_t rng = 0xD001ULL;
    const struct {
        size_t max_t, act_t, k, ff;
        velri_dtype x_dt, w_dt;
        velri_act_kind act;
        float clamp;
        bool is_w8a8, has_bias, quant_out;
    } cases[] = {
        {1U,  1U,  64U,  96U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, VELRI_ACT_SILU,      0.0f, false, false, false},
        {1U,  1U,  64U,  96U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, VELRI_ACT_GELU_TANH, 2.0f, false, true,  false},
        {1U,  1U,  64U,  96U, VELRI_DTYPE_F32, VELRI_DTYPE_F16, VELRI_ACT_SILU,      1.5f, false, true,  false},
        {1U,  1U,  64U,  64U, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  VELRI_ACT_SILU,      0.0f, true,  true,  true},
        {64U, 48U, 128U, 128U, VELRI_DTYPE_I8, VELRI_DTYPE_I8,  VELRI_ACT_GELU_TANH, 1.5f, true,  false, true},
    };
    const bool has_gm_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_GATED_MLP)) != 0U;
    const bool has_ml_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_MULTI_LINEAR)) != 0U;
    const bool has_ga_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_GATED_ACT)) != 0U;

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t mt = cases[ci].max_t, at = cases[ci].act_t;
        const size_t k = cases[ci].k, ff = cases[ci].ff;
        const bool w8 = cases[ci].is_w8a8;
        const bool qout = cases[ci].quant_out;

        void *hx = calloc(mt * k, velri_dtype_bytes(cases[ci].x_dt));
        float *hxs = (float *)calloc(mt, sizeof(float));
        void *hwg = calloc(ff * k, velri_dtype_bytes(cases[ci].w_dt));
        void *hwu = calloc(ff * k, velri_dtype_bytes(cases[ci].w_dt));
        float *hbg = (float *)calloc(ff, sizeof(float));
        float *hbu = (float *)calloc(ff, sizeof(float));
        float *hwsg = (float *)calloc(ff, sizeof(float));
        float *hwsu = (float *)calloc(ff, sizeof(float));
        float *yo_dev = (float *)calloc(mt * ff, sizeof(float));
        float *yo_ref = (float *)calloc(mt * ff, sizeof(float));
        float *so_dev = (float *)calloc(mt, sizeof(float));
        float *so_ref = (float *)calloc(mt, sizeof(float));
        /* Optional trailing W8A8 check projection to verify quantized I8 output end-to-end. */
        const size_t chk_m = 32U;
        int8_t *hwchk = (int8_t *)calloc(chk_m * ff, 1U);
        float *hwschk = (float *)calloc(chk_m, sizeof(float));
        float *co_dev = (float *)calloc(mt * chk_m, sizeof(float));
        float *co_ref = (float *)calloc(mt * chk_m, sizeof(float));

        fill_dtype(cases[ci].x_dt, hx, mt * k, &rng, 1.0f);
        for (size_t r = 0U; r < mt; ++r) hxs[r] = 0.02f * (1.0f + 0.1f * (float)(r % 5U));
        fill_dtype(cases[ci].w_dt, hwg, ff * k, &rng, 0.35f);
        fill_dtype(cases[ci].w_dt, hwu, ff * k, &rng, 0.35f);
        fill_f32(hbg, ff, &rng, 0.25f);
        fill_f32(hbu, ff, &rng, 0.25f);
        for (size_t c = 0U; c < ff; ++c) {
            hwsg[c] = 0.01f * (1.0f + 0.15f * (float)(c % 7U));
            hwsu[c] = 0.01f * (1.0f + 0.12f * (float)(c % 5U));
        }
        fill_dtype(VELRI_DTYPE_I8, hwchk, chk_m * ff, &rng, 1.0f);
        for (size_t c = 0U; c < chk_m; ++c) hwschk[c] = 0.01f * (1.0f + 0.1f * (float)(c % 3U));

        velri_device_id devs[2] = {dev, ref_dev};
        float *yos[2] = {yo_dev, yo_ref}, *sos[2] = {so_dev, so_ref}, *cos[2] = {co_dev, co_ref};
        size_t scratch_unpacked[2] = {0U, 0U};
        bool supported = true;

        for (int pass = 0; pass < 2; ++pass) {
            fill_f32_const(yos[pass], mt * ff, k_conf_f32_sentinel);
            fill_f32_const(sos[pass], mt, k_conf_scale_sentinel);
            fill_f32_const(cos[pass], mt * chk_m, k_conf_f32_sentinel);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "gm g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "gm b");
            const size_t dx[2] = {mt, k}, dxs[1] = {mt}, dw[2] = {ff, k}, d1[1] = {ff};
            const size_t dy[2] = {mt, ff}, dwc[2] = {chk_m, ff}, dws_c[1] = {chk_m}, dc[2] = {mt, chk_m};
            velri_tensor x = velri_b_input(b, cases[ci].x_dt, 2U, dx);
            x.is_seq_dynamic = (mt > 1U);
            velri_tensor xs = VELRI_TENSOR_NONE;
            if (w8) {
                xs = velri_b_input(b, VELRI_DTYPE_F32, 1U, dxs);
                xs.is_seq_dynamic = (mt > 1U);
            }
            velri_linear_proj_arg gp = {
                .w = velri_b_weight(b, 1U, cases[ci].w_dt, 2U, dw),
                .bias_or_none = cases[ci].has_bias ? velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, d1)
                                                   : VELRI_TENSOR_NONE,
                .w_scale_or_none = w8 ? velri_b_weight(b, 3U, VELRI_DTYPE_F32, 1U, d1)
                                      : VELRI_TENSOR_NONE,
            };
            velri_linear_proj_arg up = {
                .w = velri_b_weight(b, 4U, cases[ci].w_dt, 2U, dw),
                .bias_or_none = cases[ci].has_bias ? velri_b_weight(b, 5U, VELRI_DTYPE_F32, 1U, d1)
                                                   : VELRI_TENSOR_NONE,
                .w_scale_or_none = w8 ? velri_b_weight(b, 6U, VELRI_DTYPE_F32, 1U, d1)
                                      : VELRI_TENSOR_NONE,
            };
            const velri_gated_mlp_params mp = {
                .act_kind = cases[ci].act, .clamp_limit = cases[ci].clamp, .quantize_out = qout};
            velri_tensor qt = VELRI_TENSOR_NONE, st_t = VELRI_TENSOR_NONE;
            velri_tensor yt = velri_region_gated_mlp(b, x, xs, &gp, &up, &mp,
                                                     qout ? &qt : nullptr,
                                                     qout ? &st_t : nullptr);
            velri_tensor out_y = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, dy, 0U);
            velri_op_desc cp_y = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                  .inputs = {yt.view_id}, .outputs = {out_y.view_id},
                                  .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
            CONF_OK(velri_graph_add_op(g, &cp_y, devs[pass], nullptr), "gm cp_y");
            velri_tensor out_s = VELRI_TENSOR_NONE, wchk_t = VELRI_TENSOR_NONE,
                         wschk_t = VELRI_TENSOR_NONE, out_c = VELRI_TENSOR_NONE;
            if (qout) {
                out_s = velri_b_state_ex(b, 101U, VELRI_DTYPE_F32, 1U, dxs, 0U);
                velri_op_desc cp_s = {.kind = VELRI_OP_VEC_AXPBY, .num_inputs = 1U, .num_outputs = 1U,
                                      .inputs = {st_t.view_id}, .outputs = {out_s.view_id},
                                      .dynamic_seq = (mt > 1U), .attr.axpby = {.alpha = 1.0f}};
                CONF_OK(velri_graph_add_op(g, &cp_s, devs[pass], nullptr), "gm cp_s");
                wchk_t = velri_b_weight(b, 7U, VELRI_DTYPE_I8, 2U, dwc);
                wschk_t = velri_b_weight(b, 8U, VELRI_DTYPE_F32, 1U, dws_c);
                out_c = velri_b_state_ex(b, 102U, VELRI_DTYPE_F32, 2U, dc, 0U);
                (void)velri_b_linear_scaled_into(b, qt, st_t, wchk_t, wschk_t, VELRI_TENSOR_NONE,
                                                 out_c);
            }
            CONF_OK(velri_b_status(b), "gm b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, x.storage_id, hx, mt * k * velri_dtype_bytes(cases[ci].x_dt));
            if (w8) bind_add_io(&bl, xs.storage_id, hxs, mt * sizeof(float));
            bind_add_weight(&bl, gp.w.storage_id, hwg, ff * k * velri_dtype_bytes(cases[ci].w_dt));
            bind_add_weight(&bl, up.w.storage_id, hwu, ff * k * velri_dtype_bytes(cases[ci].w_dt));
            if (cases[ci].has_bias) {
                bind_add_weight(&bl, gp.bias_or_none.storage_id, hbg, ff * sizeof(float));
                bind_add_weight(&bl, up.bias_or_none.storage_id, hbu, ff * sizeof(float));
            }
            if (w8) {
                bind_add_weight(&bl, gp.w_scale_or_none.storage_id, hwsg, ff * sizeof(float));
                bind_add_weight(&bl, up.w_scale_or_none.storage_id, hwsu, ff * sizeof(float));
            }
            bind_add_state(&bl, out_y.storage_id, yos[pass], mt * ff * sizeof(float));
            if (qout) {
                bind_add_state(&bl, out_s.storage_id, sos[pass], mt * sizeof(float));
                bind_add_weight(&bl, wchk_t.storage_id, hwchk, chk_m * ff);
                bind_add_weight(&bl, wschk_t.storage_id, hwschk, chk_m * sizeof(float));
                bind_add_state(&bl, out_c.storage_id, cos[pass], mt * chk_m * sizeof(float));
            }
            velri_step_params sp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
            uint32_t reg_steps = 0U;
            velri_status rst = run_graph_once_ex(ctx, g, &bl, &sp, &scratch_unpacked[pass],
                                                 devs[pass], &reg_steps);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && cases[ci].w_dt != VELRI_DTYPE_F32) {
                supported = false;
                break;
            }
            CONF_OK(rst, "run GATED_MLP");
            if (pass == 0) {
                if (!w8 && !qout && mt == 1U) {
                    if (has_gm_bit) {
                        CONF_CHECK(reg_steps == 1U, "dense decode GATED_MLP must collapse natively");
                    }
                } else if (w8 && qout) {
                    /* Hierarchical fallback: outer GATED_MLP declines -> inner MULTI_LINEAR + GATED_ACT. */
                    if (mt == 1U && has_ml_bit && has_ga_bit) {
                        CONF_CHECK(reg_steps == 2U,
                                   "W8A8 decode GATED_MLP must descend to MULTI_LINEAR + GATED_ACT");
                    } else if (mt >= 64U && has_ga_bit) {
                        CONF_CHECK(reg_steps >= 1U,
                                   "W8A8 prefill GATED_MLP must descend to inner regions");
                    }
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference GATED_MLP must run as pure MatOps");
            }
        }
        if (supported) {
            if (!w8 && !qout && mt == 1U && has_gm_bit) {
                /* Native GATED_MLP eliminates the entire `up` scratch buffer (0 B `up` scratch). */
                CONF_CHECK(scratch_unpacked[0] == mt * ff * sizeof(float),
                           "native GATED_MLP allocates 0 B `up` scratch (only output gate buffer)");
                CONF_CHECK(scratch_unpacked[0] + mt * ff * sizeof(float) <= scratch_unpacked[1],
                           "native GATED_MLP strictly saves >= `up` scratch vs T0");
            }
            const float atol = w8 ? 5e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 3e-3f : 2e-4f);
            const float rtol = w8 ? 2e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 2e-3f : 2e-4f);
            check_f32_close(yo_dev, yo_ref, at * ff, atol, rtol, "region_gated_mlp_y");
            if (at < mt) {
                check_f32_exact_const(yo_dev, at * ff, mt * ff, k_conf_f32_sentinel,
                                      "region_gated_mlp_y_tail");
            }
            if (qout) {
                check_f32_close(so_dev, so_ref, at, 1e-4f, 2e-3f, "region_gated_mlp_scale");
                check_f32_close(co_dev, co_ref, at * chk_m, 1e-2f, 5e-3f, "region_gated_mlp_q_down");
                if (at < mt) {
                    check_f32_exact_const(so_dev, at, mt, k_conf_scale_sentinel,
                                          "region_gated_mlp_scale_tail");
                    check_f32_exact_const(co_dev, at * chk_m, mt * chk_m, k_conf_f32_sentinel,
                                          "region_gated_mlp_q_down_tail");
                }
            }
        }
        free(hx); free(hxs); free(hwg); free(hwu); free(hbg); free(hbu); free(hwsg); free(hwsu);
        free(yo_dev); free(yo_ref); free(so_dev); free(so_ref);
        free(hwchk); free(hwschk); free(co_dev); free(co_ref);
    }
}

static void test_region_linear_residual_conformance(velri_context *ctx, velri_device_id dev,
                                                    velri_device_id ref_dev,
                                                    const velri_device_caps *caps) {
    uint64_t rng = 0xE001ULL;
    const struct {
        size_t max_t, act_t, k, m;
        velri_dtype x_dt, w_dt;
        bool is_w8a8, has_bias;
    } cases[] = {
        {1U, 1U, 64U, 48U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, false},
        {1U, 1U, 64U, 48U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, true},
        {1U, 1U, 64U, 48U, VELRI_DTYPE_F32, VELRI_DTYPE_F16, false, true},
        {1U, 1U, 64U, 48U, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  true},
        {1U, 1U, 64U, 48U, VELRI_DTYPE_I8,  VELRI_DTYPE_I8,  true,  false},
        {6U, 4U, 64U, 48U, VELRI_DTYPE_F32, VELRI_DTYPE_F32, false, true},
    };
    const bool has_lr_bit =
        (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_LINEAR_RESIDUAL)) != 0U;

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t mt = cases[ci].max_t, at = cases[ci].act_t;
        const size_t k = cases[ci].k, m = cases[ci].m;
        const bool w8 = cases[ci].is_w8a8;

        void *hx = calloc(mt * k, velri_dtype_bytes(cases[ci].x_dt));
        float *hxs = (float *)calloc(mt, sizeof(float));
        void *hw = calloc(m * k, velri_dtype_bytes(cases[ci].w_dt));
        float *hb = (float *)calloc(m, sizeof(float));
        float *hws = (float *)calloc(m, sizeof(float));
        float *hres_init = (float *)calloc(mt * m, sizeof(float));
        float *ro_dev = (float *)calloc(mt * m, sizeof(float));
        float *ro_ref = (float *)calloc(mt * m, sizeof(float));

        fill_dtype(cases[ci].x_dt, hx, mt * k, &rng, 1.0f);
        for (size_t r = 0U; r < mt; ++r) hxs[r] = 0.02f * (1.0f + 0.1f * (float)(r % 5U));
        fill_dtype(cases[ci].w_dt, hw, m * k, &rng, 0.35f);
        fill_f32(hb, m, &rng, 0.25f);
        for (size_t c = 0U; c < m; ++c) hws[c] = 0.01f * (1.0f + 0.15f * (float)(c % 7U));
        fill_f32(hres_init, mt * m, &rng, 1.0f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *ros[2] = {ro_dev, ro_ref};
        size_t scratch_unpacked[2] = {0U, 0U};
        bool supported = true;

        for (int pass = 0; pass < 2; ++pass) {
            memcpy(ros[pass], hres_init, mt * m * sizeof(float));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "lr g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "lr b");
            const size_t dx[2] = {mt, k}, dxs[1] = {mt}, dw[2] = {m, k}, d1[1] = {m}, dr[2] = {mt, m};
            velri_tensor x = velri_b_input(b, cases[ci].x_dt, 2U, dx);
            x.is_seq_dynamic = (mt > 1U);
            velri_tensor xs = VELRI_TENSOR_NONE;
            if (w8) {
                xs = velri_b_input(b, VELRI_DTYPE_F32, 1U, dxs);
                xs.is_seq_dynamic = (mt > 1U);
            }
            velri_linear_proj_arg proj = {
                .w = velri_b_weight(b, 1U, cases[ci].w_dt, 2U, dw),
                .bias_or_none = cases[ci].has_bias ? velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, d1)
                                                   : VELRI_TENSOR_NONE,
                .w_scale_or_none = w8 ? velri_b_weight(b, 3U, VELRI_DTYPE_F32, 1U, d1)
                                      : VELRI_TENSOR_NONE,
            };
            velri_tensor res = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, dr, 0U);
            res.is_seq_dynamic = (mt > 1U);
            velri_tensor out_r = velri_region_linear_residual(b, x, xs, &proj, res);
            CONF_CHECK(out_r.valid && out_r.storage_id == res.storage_id,
                       "LINEAR_RESIDUAL returns updated residual tensor");
            CONF_OK(velri_b_status(b), "lr b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, x.storage_id, hx, mt * k * velri_dtype_bytes(cases[ci].x_dt));
            if (w8) bind_add_io(&bl, xs.storage_id, hxs, mt * sizeof(float));
            bind_add_weight(&bl, proj.w.storage_id, hw, m * k * velri_dtype_bytes(cases[ci].w_dt));
            if (cases[ci].has_bias) {
                bind_add_weight(&bl, proj.bias_or_none.storage_id, hb, m * sizeof(float));
            }
            if (w8) {
                bind_add_weight(&bl, proj.w_scale_or_none.storage_id, hws, m * sizeof(float));
            }
            bind_add_state(&bl, res.storage_id, ros[pass], mt * m * sizeof(float));
            velri_step_params sp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
            uint32_t reg_steps = 0U;
            velri_status rst = run_graph_once_ex(ctx, g, &bl, &sp, &scratch_unpacked[pass],
                                                 devs[pass], &reg_steps);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && cases[ci].w_dt != VELRI_DTYPE_F32) {
                supported = false;
                break;
            }
            CONF_OK(rst, "run LINEAR_RESIDUAL");
            if (pass == 0) {
                if (mt == 1U) {
                    CONF_CHECK(reg_steps == (has_lr_bit ? 1U : 0U),
                               "decode LINEAR_RESIDUAL must match supported_regions_mask");
                } else {
                    CONF_CHECK(reg_steps == 0U || has_lr_bit,
                               "backend without LINEAR_RESIDUAL bit must fall back");
                }
            } else {
                CONF_CHECK(reg_steps == 0U, "T0 reference LINEAR_RESIDUAL must run as pure MatOps");
            }
        }
        if (supported) {
            if (mt == 1U && has_lr_bit) {
                CONF_CHECK(scratch_unpacked[0] == 0U,
                           "native decode LINEAR_RESIDUAL allocates 0 B temp y scratch");
                CONF_CHECK(scratch_unpacked[1] == mt * m * sizeof(float),
                           "T0 fallback LINEAR_RESIDUAL allocates temp y scratch");
            }
            const float atol = w8 ? 5e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 3e-3f : 2e-4f);
            const float rtol = w8 ? 2e-3f : (cases[ci].w_dt == VELRI_DTYPE_F16 ? 2e-3f : 2e-4f);
            check_f32_close(ro_dev, ro_ref, at * m, atol, rtol, "region_linear_residual");
            if (at < mt) {
                check_f32_exact_buf(ro_dev, hres_init, at * m, mt * m,
                                    "region_linear_residual_tail");
            }
        }
        free(hx); free(hxs); free(hw); free(hb); free(hws);
        free(hres_init); free(ro_dev); free(ro_ref);
    }
}

static velri_tensor conf_export_f32(velri_builder *b, velri_graph *g, velri_device_id dev,
                                    velri_tensor src) {
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, src.rank, src.dims);
    velri_op_desc cp = {
        .kind = VELRI_OP_VEC_AXPBY,
        .num_inputs = 1U,
        .num_outputs = 1U,
        .inputs = {src.view_id},
        .outputs = {out.view_id},
        .dynamic_seq = src.is_seq_dynamic,
        .attr.axpby = {.alpha = 1.0f},
    };
    CONF_OK(velri_graph_add_op(g, &cp, dev, nullptr), "conf_export_f32");
    return out;
}

static void test_matop_conv1d_conformance(velri_context *ctx, velri_device_id dev,
                                          velri_device_id ref_dev) {
    uint64_t rng = 0x1101ULL;
    const struct {
        uint32_t ksz, dil;
        velri_dtype wdt;
    } cases[] = {
        {1U, 1U, VELRI_DTYPE_F32},
        {4U, 1U, VELRI_DTYPE_F32},
        {4U, 3U, VELRI_DTYPE_F32},
        {4U, 1U, VELRI_DTYPE_F16},
        {4U, 1U, VELRI_DTYPE_BF16},
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        enum { MAX_T = 7, C = 37 };
        const uint32_t ksz = cases[ci].ksz, dil = cases[ci].dil;
        const uint32_t hist = (ksz - 1U) * dil;
        const velri_dtype wdt = cases[ci].wdt;
        float hx[MAX_T * C];
        uint8_t hw[C * 16 * 4];
        float st_init[C * 16] = {0};
        float y_dev[MAX_T * C] = {0}, y_ref[MAX_T * C] = {0};
        float st_dev[C * 16] = {0}, st_ref[C * 16] = {0};
        fill_f32(hx, MAX_T * C, &rng, 1.0f);
        fill_dtype(wdt, hw, (size_t)C * ksz, &rng, 0.5f);
        if (hist > 0U) fill_f32(st_init, (size_t)C * hist, &rng, 0.7f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        float *sts[2] = {st_dev, st_ref};
        bool unsupported = false;
        for (int pass = 0; pass < 2; ++pass) {
            if (hist > 0U) memcpy(sts[pass], st_init, (size_t)C * hist * sizeof(float));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "conv1d g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "conv1d b");
            const size_t dx[2] = {MAX_T, C}, dw[2] = {C, ksz}, ds[2] = {C, hist};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            tx.is_seq_dynamic = true;
            velri_tensor tw = velri_b_weight(b, 1U, wdt, 2U, dw);
            velri_tensor ts = (hist > 0U) ? velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 2U, ds, 0U)
                                          : VELRI_TENSOR_NONE;
            velri_tensor ty = conf_export_f32(b, g, devs[pass], velri_b_conv1d(b, tx, tw, ts, ksz, dil));
            CONF_OK(velri_b_status(b), "conv1d b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tx.storage_id, hx, sizeof(hx));
            bind_add_weight(&bl, tw.storage_id, hw, (size_t)C * ksz * velri_dtype_bytes(wdt));
            if (hist > 0U) bind_add_state(&bl, ts.storage_id, sts[pass], (size_t)C * hist * sizeof(float));
            bind_add_io(&bl, ty.storage_id, ys[pass], sizeof(y_dev));
            velri_status rst = run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wdt != VELRI_DTYPE_F32) {
                unsupported = true;
                break;
            }
            CONF_OK(rst, "run conv1d");
        }
        if (!unsupported) {
            float tol = (wdt == VELRI_DTYPE_F32) ? 1e-4f : 3e-3f;
            check_f32_close(y_dev, y_ref, MAX_T * C, tol, tol, "conv1d_y");
            if (hist > 0U) {
                check_f32_close(st_dev, st_ref, (size_t)C * hist, 1e-5f, 1e-5f, "conv1d_state");
            }
        }
    }

    /* Single-shot [7] == Chunked [3]+[4] == Token-by-token 7x[1] + 0 B hot-path allocs + skip_outputs */
    {
        enum { TOTAL_T = 7, C = 32, KSZ = 4, DIL = 2, HIST = (KSZ - 1) * DIL };
        float hx[TOTAL_T * C], hw[C * KSZ], st0[C * HIST];
        float y_full[TOTAL_T * C] = {0}, y_chunk[TOTAL_T * C] = {0}, y_tok[TOTAL_T * C] = {0};
        float st_full[C * HIST], st_chunk[C * HIST], st_tok[C * HIST], st_skip[C * HIST];
        fill_f32(hx, TOTAL_T * C, &rng, 1.0f);
        fill_f32(hw, C * KSZ, &rng, 0.5f);
        fill_f32(st0, C * HIST, &rng, 0.7f);

        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "conv1d stream g");
        velri_builder *b = nullptr;
        CONF_OK(velri_b_create(g, dev, dev, &b), "conv1d stream b");
        const size_t dx[2] = {TOTAL_T, C}, dw[2] = {C, KSZ}, ds[2] = {C, HIST};
        velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
        tx.is_seq_dynamic = true;
        velri_tensor tw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 2U, dw);
        velri_tensor ts = velri_b_state_ex(b, 2U, VELRI_DTYPE_F32, 2U, ds, 0U);
        velri_tensor ty = conf_export_f32(b, g, dev, velri_b_conv1d(b, tx, tw, ts, KSZ, DIL));
        CONF_OK(velri_b_status(b), "conv1d stream status");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        CONF_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "conv1d plan");
        CONF_OK(velri_plan_bind_weight_host(plan, tw.storage_id, hw, sizeof(hw)), "conv1d bind w");
        velri_slot *slot = nullptr;
        CONF_OK(velri_slot_create(plan, &slot), "conv1d slot");

        float xin_buf[TOTAL_T * C] = {0}, yout_buf[TOTAL_T * C] = {0}, st_buf[C * HIST] = {0};
        CONF_OK(velri_slot_bind_host(slot, tx.storage_id, xin_buf, sizeof(xin_buf)), "bind x");
        CONF_OK(velri_slot_bind_host(slot, ts.storage_id, st_buf, sizeof(st_buf)), "bind s");
        CONF_OK(velri_slot_bind_host(slot, ty.storage_id, yout_buf, sizeof(yout_buf)), "bind y");

        /* 1. Single-shot */
        memcpy(xin_buf, hx, sizeof(hx));
        memcpy(st_buf, st0, sizeof(st0));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "sync st full");
        CONF_OK(velri_slot_run(slot, nullptr, nullptr), "run full");
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "read st full");
        memcpy(y_full, yout_buf, sizeof(y_full));
        memcpy(st_full, st_buf, sizeof(st_full));

        /* 2. Chunked [3] + [4] */
        memcpy(st_buf, st0, sizeof(st0));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "sync st chunk");
        memcpy(xin_buf, hx, 3U * C * sizeof(float));
        velri_step_params sp1 = {.has_seq_len = true, .seq_len_override = 3U};
        CONF_OK(velri_slot_run(slot, &sp1, nullptr), "run chunk1");
        CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "conv1d 0 B hot-path allocs");
        memcpy(y_chunk, yout_buf, 3U * C * sizeof(float));
        memcpy(xin_buf, hx + 3U * C, 4U * C * sizeof(float));
        velri_step_params sp2 = {.has_seq_len = true, .seq_len_override = 4U};
        CONF_OK(velri_slot_run(slot, &sp2, nullptr), "run chunk2");
        CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "conv1d 0 B hot-path allocs 2");
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "read st chunk");
        memcpy(y_chunk + 3U * C, yout_buf, 4U * C * sizeof(float));
        memcpy(st_chunk, st_buf, sizeof(st_chunk));

        /* 3. Token-by-token 7 x [1] */
        memcpy(st_buf, st0, sizeof(st0));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "sync st tok");
        for (size_t t = 0U; t < TOTAL_T; ++t) {
            memcpy(xin_buf, hx + t * C, C * sizeof(float));
            velri_step_params spt = {.has_seq_len = true, .seq_len_override = 1U};
            CONF_OK(velri_slot_run(slot, &spt, nullptr), "run tok");
            memcpy(y_tok + t * C, yout_buf, C * sizeof(float));
        }
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "read st tok");
        memcpy(st_tok, st_buf, sizeof(st_tok));

        /* 4. skip_outputs=true still updates conv STATE identically */
        memcpy(xin_buf, hx, sizeof(hx));
        memcpy(st_buf, st0, sizeof(st0));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "sync st skip");
        velri_step_params sps = {.skip_outputs = true};
        CONF_OK(velri_slot_run(slot, &sps, nullptr), "run skip");
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "read st skip");
        memcpy(st_skip, st_buf, sizeof(st_skip));

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);

        check_f32_close(y_chunk, y_full, TOTAL_T * C, 1e-5f, 1e-5f, "conv1d_chunk_y");
        check_f32_close(st_chunk, st_full, C * HIST, 1e-5f, 1e-5f, "conv1d_chunk_st");
        check_f32_close(y_tok, y_full, TOTAL_T * C, 1e-5f, 1e-5f, "conv1d_tok_y");
        check_f32_close(st_tok, st_full, C * HIST, 1e-5f, 1e-5f, "conv1d_tok_st");
        check_f32_close(st_skip, st_full, C * HIST, 1e-5f, 1e-5f, "conv1d_skip_st");
    }

    /* Regression: out-of-place CONV1D with `state_out` in VELRI_STORAGE_OUTPUT whose `dims[0] == max_T`
     * must NOT be truncated when `seq_len_override < max_T` (`plan/lowering.c` RMW guard). */
    {
        enum { MAX_T = 6, ACT_T = 2, C = 6, KSZ = 4, DIL = 1, HIST = 3 };
        float hx[MAX_T * C], hw[C * KSZ], st_in[C * HIST];
        float y_dev[MAX_T * C] = {0}, y_ref[MAX_T * C] = {0};
        float so_dev[C * HIST], so_ref[C * HIST];
        fill_f32(hx, MAX_T * C, &rng, 1.0f);
        fill_f32(hw, C * KSZ, &rng, 0.5f);
        fill_f32(st_in, C * HIST, &rng, 0.7f);
        fill_f32_const(so_dev, C * HIST, k_conf_f32_sentinel);
        fill_f32_const(so_ref, C * HIST, k_conf_f32_sentinel);

        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        float *sos[2] = {so_dev, so_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "conv1d oop g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, MAX_T * C, devs[pass]);
            velri_storage_id sw = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, C * KSZ, devs[pass]);
            velri_storage_id ssi = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, C * HIST, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, MAX_T * C, devs[pass]);
            velri_storage_id sso = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, C * HIST, devs[pass]);
            const size_t dx[2] = {MAX_T, C}, dw[2] = {C, KSZ}, ds[2] = {C, HIST};
            velri_op_desc op = {
                .kind = VELRI_OP_CONV1D, .num_inputs = 3U, .num_outputs = 2U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 2U, dx),
                           add_view(g, sw, VELRI_DTYPE_F32, 2U, dw),
                           add_view(g, ssi, VELRI_DTYPE_F32, 2U, ds)},
                .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 2U, dx),
                            add_view(g, sso, VELRI_DTYPE_F32, 2U, ds)},
                .dynamic_seq = true,
                .attr.conv1d = {.kernel_size = KSZ, .dilation = DIL},
            };
            CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add conv1d oop");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_weight(&bl, sw, hw, sizeof(hw));
            bind_add_state(&bl, ssi, st_in, sizeof(st_in));
            bind_add_io(&bl, sy, ys[pass], sizeof(y_dev));
            bind_add_io(&bl, sso, sos[pass], sizeof(so_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run conv1d oop");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, ACT_T * C, 1e-4f, 1e-4f, "conv1d_oop_y");
        check_f32_close(so_dev, so_ref, C * HIST, 1e-5f, 1e-5f, "conv1d_oop_state_not_truncated");
    }
}

static void test_matop_delta_rule_conformance(velri_context *ctx, velri_device_id dev,
                                              velri_device_id ref_dev) {
    uint64_t rng = 0x1102ULL;
    const struct {
        uint32_t t, nkh, nvh, dk, dv;
        bool l2, strided, pos_g, out_of_place;
    } cases[] = {
        {1U, 2U, 4U, 128U, 128U, true, false, false, false},    /* decode fast-path dk=128 dv=128 */
        {1U, 2U, 4U, 96U, 64U, false, false, false, true},      /* decode non-128 dk, out-of-place */
        {5U, 2U, 4U, 64U, 64U, true, true, false, false},       /* small T strided */
        {7U, 2U, 4U, 96U, 64U, true, false, false, true},       /* small T non-chunked */
        {16U, 2U, 4U, 64U, 64U, true, false, false, false},     /* WY prefill exact chunk C=16 */
        {32U, 2U, 4U, 96U, 24U, false, false, false, true},     /* WY prefill non-16 dv tail */
        {33U, 2U, 4U, 128U, 128U, true, true, false, false},    /* WY prefill multi-chunk + tail */
        {64U, 2U, 4U, 128U, 128U, true, false, false, true},    /* WY prefill 4 chunks out-of-place */
        {20U, 1U, 2U, 64U, 64U, true, false, true, false},      /* WY adversarial large +g fallback */
        {3U, 1U, 2U, 144U, 144U, false, false, false, false},   /* Vulkan streaming path dk > 128 */
        {33U, 2U, 4U, 37U, 21U, true, false, false, false},     /* WY prefill odd dk & non-4 dv */
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t T = cases[ci].t, nkh = cases[ci].nkh, nvh = cases[ci].nvh;
        const uint32_t dk = cases[ci].dk, dv = cases[ci].dv;
        const size_t qk_dim = (size_t)nkh * dk, v_dim = (size_t)nvh * dv;
        const size_t qkv_pack = qk_dim * 2U + v_dim;
        const size_t st_elems = (size_t)nvh * dk * dv;

        float *hqkv = (float *)calloc((size_t)T * qkv_pack, sizeof(float));
        float *hq = (float *)calloc((size_t)T * qk_dim, sizeof(float));
        float *hk = (float *)calloc((size_t)T * qk_dim, sizeof(float));
        float *hv = (float *)calloc((size_t)T * v_dim, sizeof(float));
        float *hg = (float *)calloc((size_t)T * nvh, sizeof(float));
        float *hb = (float *)calloc((size_t)T * nvh, sizeof(float));
        float *hst0 = (float *)calloc(st_elems, sizeof(float));
        float *y_dev = (float *)calloc((size_t)T * v_dim, sizeof(float));
        float *y_ref = (float *)calloc((size_t)T * v_dim, sizeof(float));
        float *st_dev = (float *)calloc(st_elems, sizeof(float));
        float *st_ref = (float *)calloc(st_elems, sizeof(float));

        fill_f32(hq, (size_t)T * qk_dim, &rng, 0.8f);
        fill_f32(hk, (size_t)T * qk_dim, &rng, 0.8f);
        fill_f32(hv, (size_t)T * v_dim, &rng, 0.8f);
        for (size_t i = 0U; i < (size_t)T * nvh; ++i) {
            if (cases[ci].pos_g) {
                /* Adversarial positive g (>60 cumulative in chunk) triggers overflow guard safely. */
                hg[i] = (i % 4U == 0U) ? 4.2f : -0.3f;
                hb[i] = 0.05f;
            } else {
                hg[i] = -0.1f - 0.5f * ((float)(conf_rng_next(&rng) & 0xFFFFU) / 65535.0f);
                hb[i] = 0.05f + 0.9f * ((float)(conf_rng_next(&rng) & 0xFFFFU) / 65535.0f);
            }
        }
        fill_f32(hst0, st_elems, &rng, cases[ci].pos_g ? 1e-4f : 0.2f);
        for (size_t t = 0U; t < T; ++t) {
            memcpy(hqkv + t * qkv_pack, hq + t * qk_dim, qk_dim * sizeof(float));
            memcpy(hqkv + t * qkv_pack + qk_dim, hk + t * qk_dim, qk_dim * sizeof(float));
            memcpy(hqkv + t * qkv_pack + 2U * qk_dim, hv + t * v_dim, v_dim * sizeof(float));
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        float *sts[2] = {st_dev, st_ref};
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(sts[pass], hst0, st_elems * sizeof(float));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "dr g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "dr b");
            const size_t dg[2] = {T, nvh}, ds[3] = {nvh, dk, dv};
            velri_tensor tq, tk, tv;
            velri_storage_id s_qkv = VELRI_INVALID_ID;
            if (cases[ci].strided) {
                const size_t dp[2] = {T, qkv_pack};
                velri_tensor tpack = velri_b_input(b, VELRI_DTYPE_F32, 2U, dp);
                tpack.is_seq_dynamic = true;
                s_qkv = tpack.storage_id;
                tq = velri_b_subview_2d_cols(b, tpack, 0U, qk_dim);
                tk = velri_b_subview_2d_cols(b, tpack, qk_dim, qk_dim);
                tv = velri_b_subview_2d_cols(b, tpack, 2U * qk_dim, v_dim);
            } else {
                const size_t dqk[2] = {T, qk_dim}, dv2[2] = {T, v_dim};
                tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
                tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
                tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dv2);
                tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = true;
            }
            velri_tensor tg = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
            velri_tensor tb = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
            tg.is_seq_dynamic = tb.is_seq_dynamic = true;
            velri_tensor ts = velri_b_state_ex(b, 10U, VELRI_DTYPE_F32, 3U, ds, 0U);
            velri_tensor ts_out = ts;
            velri_tensor ty;
            if (cases[ci].out_of_place) {
                velri_storage_id s_so = VELRI_INVALID_ID, s_yo = VELRI_INVALID_ID;
                velri_view_id v_so = VELRI_INVALID_ID, v_yo = VELRI_INVALID_ID;
                const size_t dy2[2] = {T, v_dim};
                velri_storage_desc sd_s = {.kind = VELRI_STORAGE_OUTPUT, .dtype = VELRI_DTYPE_F32,
                                           .byte_size = st_elems * sizeof(float), .align = 256U,
                                           .device_id = devs[pass]};
                velri_storage_desc sd_y = {.kind = VELRI_STORAGE_OUTPUT, .dtype = VELRI_DTYPE_F32,
                                           .byte_size = (size_t)T * v_dim * sizeof(float), .align = 256U,
                                           .device_id = devs[pass]};
                CONF_OK(velri_graph_add_storage(g, &sd_s, &s_so), "dr so");
                CONF_OK(velri_graph_add_storage(g, &sd_y, &s_yo), "dr yo");
                velri_tensor_view tv_s, tv_y;
                CONF_OK(velri_tensor_view_contiguous(s_so, VELRI_DTYPE_F32, 3U, ds, 0U, &tv_s), "vso");
                CONF_OK(velri_tensor_view_contiguous(s_yo, VELRI_DTYPE_F32, 2U, dy2, 0U, &tv_y), "vyo");
                CONF_OK(velri_graph_add_view(g, &tv_s, &v_so), "add vso");
                CONF_OK(velri_graph_add_view(g, &tv_y, &v_yo), "add vyo");
                velri_op_desc dop = {
                    .kind = VELRI_OP_DELTA_RULE,
                    .dynamic_seq = true,
                    .num_inputs = 6U,
                    .num_outputs = 2U,
                    .inputs = {tq.view_id, tk.view_id, tv.view_id, tg.view_id, tb.view_id, ts.view_id},
                    .outputs = {v_yo, v_so},
                    .attr.delta_rule = {.n_k_heads = nkh, .n_v_heads = nvh, .head_dim_k = dk,
                                        .head_dim_v = dv, .eps = 1e-6f, .q_scale = 0.0f,
                                        .l2_norm_qk = cases[ci].l2},
                };
                CONF_OK(velri_graph_add_op(g, &dop, devs[pass], nullptr), "add oop dr");
                ts_out.storage_id = s_so;
                ty.storage_id = s_yo;
            } else {
                ty = conf_export_f32(
                    b, g, devs[pass],
                    velri_b_delta_rule(b, tq, tk, tv, tg, tb, ts, nkh, nvh, dk, dv, 1e-6f, 0.0f,
                                       cases[ci].l2));
            }
            CONF_OK(velri_b_status(b), "dr b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            if (cases[ci].strided) {
                bind_add_io(&bl, s_qkv, hqkv, (size_t)T * qkv_pack * sizeof(float));
            } else {
                bind_add_io(&bl, tq.storage_id, hq, (size_t)T * qk_dim * sizeof(float));
                bind_add_io(&bl, tk.storage_id, hk, (size_t)T * qk_dim * sizeof(float));
                bind_add_io(&bl, tv.storage_id, hv, (size_t)T * v_dim * sizeof(float));
            }
            bind_add_io(&bl, tg.storage_id, hg, (size_t)T * nvh * sizeof(float));
            bind_add_io(&bl, tb.storage_id, hb, (size_t)T * nvh * sizeof(float));
            if (cases[ci].out_of_place) {
                bind_add_state(&bl, ts.storage_id, hst0, st_elems * sizeof(float));
                bind_add_io(&bl, ts_out.storage_id, sts[pass], st_elems * sizeof(float));
            } else {
                bind_add_state(&bl, ts.storage_id, sts[pass], st_elems * sizeof(float));
            }
            bind_add_io(&bl, ty.storage_id, ys[pass], (size_t)T * v_dim * sizeof(float));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run dr");
            velri_graph_destroy(g);
        }
        const float tol = cases[ci].pos_g ? 2e-3f : 1e-4f;
        check_f32_close(y_dev, y_ref, (size_t)T * v_dim, tol, tol, "delta_rule_y");
        check_f32_close(st_dev, st_ref, st_elems, tol, tol, "delta_rule_state");

        free(hqkv); free(hq); free(hk); free(hv); free(hg); free(hb);
        free(hst0); free(y_dev); free(y_ref); free(st_dev); free(st_ref);
    }

    /* Single-shot [6] == Chunked [2]+[4] == Token-by-token 6x[1] + 0 B hot-path allocs */
    {
        enum { TOTAL_T = 6, NKH = 2, NVH = 4, DK = 64, DV = 64 };
        enum { QK_DIM = NKH * DK, V_DIM = NVH * DV, ST_ELEMS = NVH * DK * DV };
        float *hq = (float *)calloc(TOTAL_T * QK_DIM, sizeof(float));
        float *hk = (float *)calloc(TOTAL_T * QK_DIM, sizeof(float));
        float *hv = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        float *hg = (float *)calloc(TOTAL_T * NVH, sizeof(float));
        float *hb = (float *)calloc(TOTAL_T * NVH, sizeof(float));
        float *hst0 = (float *)calloc(ST_ELEMS, sizeof(float));
        float *y_full = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        float *y_chunk = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        float *y_tok = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        float *st_full = (float *)calloc(ST_ELEMS, sizeof(float));
        float *st_chunk = (float *)calloc(ST_ELEMS, sizeof(float));
        float *st_tok = (float *)calloc(ST_ELEMS, sizeof(float));
        fill_f32(hq, TOTAL_T * QK_DIM, &rng, 0.8f);
        fill_f32(hk, TOTAL_T * QK_DIM, &rng, 0.8f);
        fill_f32(hv, TOTAL_T * V_DIM, &rng, 0.8f);
        for (size_t i = 0U; i < TOTAL_T * NVH; ++i) {
            hg[i] = -0.2f;
            hb[i] = 0.4f;
        }
        fill_f32(hst0, ST_ELEMS, &rng, 0.15f);

        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "dr stream g");
        velri_builder *b = nullptr;
        CONF_OK(velri_b_create(g, dev, dev, &b), "dr stream b");
        const size_t dqk[2] = {TOTAL_T, QK_DIM}, dv2[2] = {TOTAL_T, V_DIM};
        const size_t dg[2] = {TOTAL_T, NVH}, ds[3] = {NVH, DK, DV};
        velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
        velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
        velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dv2);
        velri_tensor tg = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
        velri_tensor tb = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
        tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tg.is_seq_dynamic =
            tb.is_seq_dynamic = true;
        velri_tensor ts = velri_b_state_ex(b, 10U, VELRI_DTYPE_F32, 3U, ds, 0U);
        velri_tensor ty = conf_export_f32(
            b, g, dev,
            velri_b_delta_rule(b, tq, tk, tv, tg, tb, ts, NKH, NVH, DK, DV, 1e-6f, 0.0f, true));
        CONF_OK(velri_b_status(b), "dr stream status");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        CONF_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "dr stream plan");
        velri_slot *slot = nullptr;
        CONF_OK(velri_slot_create(plan, &slot), "dr stream slot");

        float *bq = (float *)calloc(TOTAL_T * QK_DIM, sizeof(float));
        float *bk = (float *)calloc(TOTAL_T * QK_DIM, sizeof(float));
        float *bv = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        float *bg = (float *)calloc(TOTAL_T * NVH, sizeof(float));
        float *bb = (float *)calloc(TOTAL_T * NVH, sizeof(float));
        float *bs = (float *)calloc(ST_ELEMS, sizeof(float));
        float *by = (float *)calloc(TOTAL_T * V_DIM, sizeof(float));
        CONF_OK(velri_slot_bind_host(slot, tq.storage_id, bq, TOTAL_T * QK_DIM * sizeof(float)), "bq");
        CONF_OK(velri_slot_bind_host(slot, tk.storage_id, bk, TOTAL_T * QK_DIM * sizeof(float)), "bk");
        CONF_OK(velri_slot_bind_host(slot, tv.storage_id, bv, TOTAL_T * V_DIM * sizeof(float)), "bv");
        CONF_OK(velri_slot_bind_host(slot, tg.storage_id, bg, TOTAL_T * NVH * sizeof(float)), "bg");
        CONF_OK(velri_slot_bind_host(slot, tb.storage_id, bb, TOTAL_T * NVH * sizeof(float)), "bb");
        CONF_OK(velri_slot_bind_host(slot, ts.storage_id, bs, ST_ELEMS * sizeof(float)), "bs");
        CONF_OK(velri_slot_bind_host(slot, ty.storage_id, by, TOTAL_T * V_DIM * sizeof(float)), "by");

        /* Single-shot */
        memcpy(bq, hq, TOTAL_T * QK_DIM * sizeof(float));
        memcpy(bk, hk, TOTAL_T * QK_DIM * sizeof(float));
        memcpy(bv, hv, TOTAL_T * V_DIM * sizeof(float));
        memcpy(bg, hg, TOTAL_T * NVH * sizeof(float));
        memcpy(bb, hb, TOTAL_T * NVH * sizeof(float));
        memcpy(bs, hst0, ST_ELEMS * sizeof(float));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "dr sync full");
        CONF_OK(velri_slot_run(slot, nullptr, nullptr), "dr run full");
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "dr read full");
        memcpy(y_full, by, TOTAL_T * V_DIM * sizeof(float));
        memcpy(st_full, bs, ST_ELEMS * sizeof(float));

        /* Chunked [2] + [4] */
        memcpy(bs, hst0, ST_ELEMS * sizeof(float));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "dr sync chunk");
        const size_t chunks[2][2] = {{0U, 2U}, {2U, 4U}};
        for (size_t ci = 0U; ci < 2U; ++ci) {
            size_t off = chunks[ci][0], len = chunks[ci][1];
            memcpy(bq, hq + off * QK_DIM, len * QK_DIM * sizeof(float));
            memcpy(bk, hk + off * QK_DIM, len * QK_DIM * sizeof(float));
            memcpy(bv, hv + off * V_DIM, len * V_DIM * sizeof(float));
            memcpy(bg, hg + off * NVH, len * NVH * sizeof(float));
            memcpy(bb, hb + off * NVH, len * NVH * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = len};
            CONF_OK(velri_slot_run(slot, &sp, nullptr), "dr run chunk");
            CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "delta_rule 0 B hot-path allocs");
            memcpy(y_chunk + off * V_DIM, by, len * V_DIM * sizeof(float));
        }
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "dr read chunk");
        memcpy(st_chunk, bs, ST_ELEMS * sizeof(float));

        /* Token-by-token 6 x [1] */
        memcpy(bs, hst0, ST_ELEMS * sizeof(float));
        CONF_OK(velri_slot_sync_state_from_host(slot, ts.storage_id), "dr sync tok");
        for (size_t t = 0U; t < TOTAL_T; ++t) {
            memcpy(bq, hq + t * QK_DIM, QK_DIM * sizeof(float));
            memcpy(bk, hk + t * QK_DIM, QK_DIM * sizeof(float));
            memcpy(bv, hv + t * V_DIM, V_DIM * sizeof(float));
            memcpy(bg, hg + t * NVH, NVH * sizeof(float));
            memcpy(bb, hb + t * NVH, NVH * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U};
            CONF_OK(velri_slot_run(slot, &sp, nullptr), "dr run tok");
            memcpy(y_tok + t * V_DIM, by, V_DIM * sizeof(float));
        }
        CONF_OK(velri_slot_sync_state_to_host(slot, ts.storage_id), "dr read tok");
        memcpy(st_tok, bs, ST_ELEMS * sizeof(float));

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);

        check_f32_close(y_chunk, y_full, TOTAL_T * V_DIM, 1e-4f, 1e-4f, "dr_chunk_y");
        check_f32_close(st_chunk, st_full, ST_ELEMS, 1e-4f, 1e-4f, "dr_chunk_st");
        check_f32_close(y_tok, y_full, TOTAL_T * V_DIM, 1e-4f, 1e-4f, "dr_tok_y");
        check_f32_close(st_tok, st_full, ST_ELEMS, 1e-4f, 1e-4f, "dr_tok_st");

        free(hq); free(hk); free(hv); free(hg); free(hb); free(hst0);
        free(y_full); free(y_chunk); free(y_tok); free(st_full); free(st_chunk); free(st_tok);
        free(bq); free(bk); free(bv); free(bg); free(bb); free(bs); free(by);
    }

    /* Small-M F32xBF16W Split-K GEMV parity + captured decode replay (HC/GDN shapes). */
    {
        const struct {
            uint32_t m, k;
            bool has_bias;
        } bf16_cases[] = {
            {4U, 8192U, false},
            {256U, 8192U, true},
            {32U, 2048U, false},
            {32U, 2051U, true},
            {3U, 2048U, true},
        };
        for (size_t ci = 0U; ci < sizeof(bf16_cases) / sizeof(bf16_cases[0]); ++ci) {
            const uint32_t M = bf16_cases[ci].m, K = bf16_cases[ci].k;
            const bool has_bias = bf16_cases[ci].has_bias;
            float *hx = (float *)calloc(K, sizeof(float));
            float *hw_f = (float *)calloc((size_t)M * K, sizeof(float));
            uint16_t *hw_bf = (uint16_t *)calloc((size_t)M * K, sizeof(uint16_t));
            float *hb = (float *)calloc(M, sizeof(float));
            float *y_dev = (float *)calloc(M, sizeof(float));
            float *y_ref = (float *)calloc(M, sizeof(float));
            fill_f32(hx, K, &rng, 0.5f);
            fill_f32(hw_f, (size_t)M * K, &rng, 0.25f);
            fill_f32(hb, M, &rng, 0.2f);
            for (size_t i = 0U; i < (size_t)M * K; ++i) {
                uint32_t u = 0U;
                memcpy(&u, &hw_f[i], sizeof(u));
                hw_bf[i] = (uint16_t)(u >> 16U);
            }

            velri_device_id devs[2] = {dev, ref_dev};
            float *ys[2] = {y_dev, y_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "bf16 sk g");
                velri_storage_id sx, sw, sb = VELRI_INVALID_ID, sy;
                velri_view_id vx, vw, vb = VELRI_INVALID_ID, vy;
                velri_storage_desc sdx = {.kind = VELRI_STORAGE_INPUT, .dtype = VELRI_DTYPE_F32,
                                          .byte_size = (size_t)K * sizeof(float), .align = 256U,
                                          .device_id = devs[pass]};
                velri_storage_desc sdw = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_BF16,
                                          .byte_size = (size_t)M * K * sizeof(uint16_t), .align = 256U,
                                          .device_id = devs[pass]};
                velri_storage_desc sdy = {.kind = VELRI_STORAGE_OUTPUT, .dtype = VELRI_DTYPE_F32,
                                          .byte_size = (size_t)M * sizeof(float), .align = 256U,
                                          .device_id = devs[pass]};
                CONF_OK(velri_graph_add_storage(g, &sdx, &sx), "bf16 sx");
                CONF_OK(velri_graph_add_storage(g, &sdw, &sw), "bf16 sw");
                CONF_OK(velri_graph_add_storage(g, &sdy, &sy), "bf16 sy");
                const size_t dx[2] = {1U, K}, dw[2] = {M, K}, dy[2] = {1U, M};
                velri_tensor_view tvx, tvw, tvy;
                CONF_OK(velri_tensor_view_contiguous(sx, VELRI_DTYPE_F32, 2U, dx, 0U, &tvx), "vx");
                CONF_OK(velri_tensor_view_contiguous(sw, VELRI_DTYPE_BF16, 2U, dw, 0U, &tvw), "vw");
                CONF_OK(velri_tensor_view_contiguous(sy, VELRI_DTYPE_F32, 2U, dy, 0U, &tvy), "vy");
                CONF_OK(velri_graph_add_view(g, &tvx, &vx), "add vx");
                CONF_OK(velri_graph_add_view(g, &tvw, &vw), "add vw");
                CONF_OK(velri_graph_add_view(g, &tvy, &vy), "add vy");
                if (has_bias) {
                    velri_storage_desc sdb = {.kind = VELRI_STORAGE_WEIGHT, .dtype = VELRI_DTYPE_F32,
                                              .byte_size = (size_t)M * sizeof(float), .align = 256U,
                                              .device_id = devs[pass]};
                    CONF_OK(velri_graph_add_storage(g, &sdb, &sb), "bf16 sb");
                    const size_t db[1] = {M};
                    velri_tensor_view tvb;
                    CONF_OK(velri_tensor_view_contiguous(sb, VELRI_DTYPE_F32, 1U, db, 0U, &tvb), "vb");
                    CONF_OK(velri_graph_add_view(g, &tvb, &vb), "add vb");
                }
                velri_op_desc lop = {
                    .kind = VELRI_OP_LINEAR,
                    .num_inputs = 5U,
                    .num_outputs = 1U,
                    .inputs = {vx, vw, vb, VELRI_INVALID_ID, VELRI_INVALID_ID},
                    .outputs = {vy},
                    .attr.linear.desc = {.x_dtype = VELRI_DTYPE_F32, .w_dtype = VELRI_DTYPE_BF16,
                                         .y_dtype = VELRI_DTYPE_F32},
                };
                CONF_OK(velri_graph_add_op(g, &lop, devs[pass], nullptr), "add bf16 sk lin");
                velri_plan *pl = nullptr;
                CONF_OK(velri_plan_prepare(ctx, g, nullptr, &pl), "prep bf16 sk");
                CONF_OK(velri_plan_bind_weight_host(pl, sw, hw_bf, (size_t)M * K * sizeof(uint16_t)),
                        "bind sw");
                if (has_bias) {
                    CONF_OK(velri_plan_bind_weight_host(pl, sb, hb, (size_t)M * sizeof(float)), "bind sb");
                }
                velri_slot *sl = nullptr;
                CONF_OK(velri_slot_create(pl, &sl), "slot bf16 sk");
                CONF_OK(velri_slot_bind_host(sl, sx, hx, (size_t)K * sizeof(float)), "bind sx");
                CONF_OK(velri_slot_bind_host(sl, sy, ys[pass], (size_t)M * sizeof(float)), "bind sy");
                CONF_OK(velri_slot_run(sl, nullptr, nullptr), "run bf16 sk");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "bf16 sk 0 B allocs");
                if (pass == 0) {
                    velri_device_caps dc;
                    if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                        dc.max_readback_bytes > 0U) {
                        CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                   "bf16 sk small-M replays captured graph on capture-capable device");
                    }
                }
                velri_slot_destroy(sl);
                velri_plan_destroy(pl);
                velri_graph_destroy(g);
            }
            check_f32_close(y_dev, y_ref, M, 2e-4f, 2e-4f, "bf16_splitk_gemv");
            free(hx); free(hw_f); free(hw_bf); free(hb); free(y_dev); free(y_ref);
        }
    }
}

static void test_matop_topk_conformance(velri_context *ctx, velri_device_id dev,
                                        velri_device_id ref_dev) {
    uint64_t rng = 0x1103ULL;
    const struct {
        uint32_t max_n, act_n, v, k;
        velri_topk_act act;
        bool renorm, dyn_kv, kv_causal;
        uint32_t kv_pos, kv_div;
    } cases[] = {
        {5U, 3U, 257U, 8U, VELRI_TOPK_ACT_SOFTMAX, true, false, false, 0U, 0U},
        {4U, 4U, 64U, 10U, VELRI_TOPK_ACT_SIGMOID, true, false, false, 0U, 0U},
        {4U, 3U, 64U, 8U, VELRI_TOPK_ACT_NONE, false, false, false, 0U, 0U},
        /* dynamic_kv regime 1: active_v <= K (padded with -1) */
        {4U, 3U, 64U, 8U, VELRI_TOPK_ACT_NONE, false, true, true, 8U, 4U},
        /* dynamic_kv regime 2: active_v > K (selects Top-K) */
        {4U, 3U, 64U, 8U, VELRI_TOPK_ACT_SOFTMAX, true, true, false, 128U, 4U},
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t mn = cases[ci].max_n, an = cases[ci].act_n, v = cases[ci].v, k = cases[ci].k;
        float *hs = (float *)calloc((size_t)mn * v, sizeof(float));
        int32_t *i_dev = (int32_t *)calloc((size_t)mn * k, sizeof(int32_t));
        int32_t *i_ref = (int32_t *)calloc((size_t)mn * k, sizeof(int32_t));
        float *v_dev = (float *)calloc((size_t)mn * k, sizeof(float));
        float *v_ref = (float *)calloc((size_t)mn * k, sizeof(float));
        fill_f32(hs, (size_t)mn * v, &rng, 3.0f);
        /* Deliberate ties on row 0 to verify deterministic lower-index tie-breaking. */
        hs[5] = hs[11] = hs[17] = 5.0f;

        velri_device_id devs[2] = {dev, ref_dev};
        int32_t *is[2] = {i_dev, i_ref};
        float *vs[2] = {v_dev, v_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "topk g");
            velri_storage_id ss = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)mn * v, devs[pass]);
            velri_storage_id si = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I32, (size_t)mn * k, devs[pass]);
            velri_storage_id sv = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)mn * k, devs[pass]);
            const size_t ds[2] = {mn, v}, dk2[2] = {mn, k};
            velri_op_desc top = {
                .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                .inputs = {add_view(g, ss, VELRI_DTYPE_F32, 2U, ds)},
                .outputs = {add_view(g, si, VELRI_DTYPE_I32, 2U, dk2),
                            add_view(g, sv, VELRI_DTYPE_F32, 2U, dk2)},
                .dynamic_seq = true,
                .attr.topk = {.k = k, .pre_act = cases[ci].act, .renormalize = cases[ci].renorm,
                              .dynamic_kv = cases[ci].dyn_kv, .kv_block_div = cases[ci].kv_div,
                              .kv_causal = cases[ci].kv_causal},
            };
            CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "add topk");

            conf_bind_list bl = {0};
            bind_add_io(&bl, ss, hs, (size_t)mn * v * sizeof(float));
            bind_add_io(&bl, si, is[pass], (size_t)mn * k * sizeof(int32_t));
            bind_add_io(&bl, sv, vs[pass], (size_t)mn * k * sizeof(float));
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = an,
                .has_kv_len = cases[ci].dyn_kv, .kv_len_override = cases[ci].kv_pos,
            };
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run topk");
            velri_graph_destroy(g);
        }
        for (size_t j = 0U; j < (size_t)an * k; ++j) {
            CONF_CHECK(i_dev[j] == i_ref[j], "topk index exact match");
        }
        check_f32_close(v_dev, v_ref, (size_t)an * k, 1e-4f, 1e-4f, "topk_values");
        free(hs); free(i_dev); free(i_ref); free(v_dev); free(v_ref);
    }

    /* Chained `velri_b_topk` -> `velri_b_indexed_linear` + `velri_b_mul` + `velri_b_rmsnorm_grouped_inplace`
     * verifying builder helpers end-to-end and 0 B hot-path allocations. */
    {
        enum { T = 4, K = 32, M = 32, E = 8, R = 2, G = 4 };
        float hx[T * K], hgate[T * E], hw[E * M * K], hnorm[M], hscale[T * M];
        float y_dev[T * M] = {0}, y_ref[T * M] = {0};
        fill_f32(hx, T * K, &rng, 0.7f);
        fill_f32(hgate, T * E, &rng, 2.0f);
        fill_f32(hw, E * M * K, &rng, 0.3f);
        fill_f32(hnorm, M, &rng, 0.5f);
        fill_f32(hscale, T * M, &rng, 0.8f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "moe_chain g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "moe_chain b");
            const size_t dx[2] = {T, K}, dg[2] = {T, E}, dw[3] = {E, M, K}, dn[1] = {M}, dm[2] = {T, M};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            velri_tensor tgate = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
            velri_tensor tscale = velri_b_input(b, VELRI_DTYPE_F32, 2U, dm);
            tx.is_seq_dynamic = tgate.is_seq_dynamic = tscale.is_seq_dynamic = true;
            velri_tensor tw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 3U, dw);
            velri_tensor tn = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 1U, dn);
            velri_tensor ti, tv;
            CONF_CHECK(velri_b_topk(b, tgate, R, VELRI_TOPK_ACT_SOFTMAX, true, false, 0U, false, &ti, &tv),
                       "velri_b_topk");
            velri_tensor tm = velri_b_indexed_linear(b, tx, tw, ti, tv, true);
            tm = velri_b_rmsnorm_grouped_inplace(b, tm, tn, G, 1e-5f, true);
            tm = velri_b_mul(b, tm, tscale);
            tm = velri_b_mul_inplace(b, tm, tscale);
            velri_tensor ty = conf_export_f32(b, g, devs[pass], tm);
            CONF_OK(velri_b_status(b), "moe_chain b status");
            velri_b_destroy(b);

            velri_plan *plan = nullptr;
            CONF_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "moe_chain plan");
            CONF_OK(velri_plan_bind_weight_host(plan, tw.storage_id, hw, sizeof(hw)), "bind w");
            CONF_OK(velri_plan_bind_weight_host(plan, tn.storage_id, hnorm, sizeof(hnorm)), "bind n");
            velri_slot *slot = nullptr;
            CONF_OK(velri_slot_create(plan, &slot), "moe_chain slot");
            CONF_OK(velri_slot_bind_host(slot, tx.storage_id, hx, sizeof(hx)), "bind x");
            CONF_OK(velri_slot_bind_host(slot, tgate.storage_id, hgate, sizeof(hgate)), "bind gate");
            CONF_OK(velri_slot_bind_host(slot, tscale.storage_id, hscale, sizeof(hscale)), "bind scale");
            CONF_OK(velri_slot_bind_host(slot, ty.storage_id, outs[pass], sizeof(y_dev)), "bind y");
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 3U};
            CONF_OK(velri_slot_run(slot, &sp, nullptr), "moe_chain run1");
            CONF_OK(velri_slot_run(slot, &sp, nullptr), "moe_chain run2");
            CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "moe_chain 0 B hot-path allocs");
            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, 3U * M, 1e-4f, 1e-4f, "moe_chain_builder");
    }

    /* Regression: TOPK with multiple NaNs (both small K=6 and radix K=24) must preserve strict
     * weak ordering (non-NaN > NaN, lower index wins among NaNs, zero spurious -1s). */
    {
        const uint32_t ks[2] = {6U, 24U};
        for (size_t ki = 0U; ki < 2U; ++ki) {
            const uint32_t K = ks[ki], V = 32U;
            float hs[32];
            for (uint32_t j = 0U; j < V; ++j) hs[j] = NAN;
            hs[3] = 1.5f;
            hs[10] = -0.0f;
            hs[15] = 0.0f;
            hs[20] = -1.5f;
            int32_t i_dev[24] = {0}, i_ref[24] = {0};
            float v_dev[24] = {0}, v_ref[24] = {0};
            velri_device_id devs[2] = {dev, ref_dev};
            int32_t *is[2] = {i_dev, i_ref};
            float *vs[2] = {v_dev, v_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "topk nan g");
                velri_storage_id ss = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, V, devs[pass]);
                velri_storage_id si = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I32, K, devs[pass]);
                velri_storage_id sv = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, K, devs[pass]);
                const size_t ds[2] = {1U, V}, dk2[2] = {1U, K};
                velri_op_desc top = {
                    .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                    .inputs = {add_view(g, ss, VELRI_DTYPE_F32, 2U, ds)},
                    .outputs = {add_view(g, si, VELRI_DTYPE_I32, 2U, dk2),
                                add_view(g, sv, VELRI_DTYPE_F32, 2U, dk2)},
                    .attr.topk = {.k = K, .pre_act = VELRI_TOPK_ACT_NONE},
                };
                CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "add topk nan");
                conf_bind_list bl = {0};
                bind_add_io(&bl, ss, hs, sizeof(hs));
                bind_add_io(&bl, si, is[pass], K * sizeof(int32_t));
                bind_add_io(&bl, sv, vs[pass], K * sizeof(float));
                CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run topk nan");
                velri_graph_destroy(g);
            }
            CONF_CHECK(i_dev[0] == 3 && i_dev[1] == 10 && i_dev[2] == 15 && i_dev[3] == 20,
                       "topk nan finite prefix + -0.0/+0.0 tie-break");
            for (uint32_t j = 0U; j < K; ++j) {
                CONF_CHECK(i_dev[j] >= 0 && i_dev[j] == i_ref[j], "topk nan exact index match");
                if (j >= 4U) {
                    CONF_CHECK(isnan(v_dev[j]) && isnan(v_ref[j]), "topk nan value preserved");
                }
            }
        }
    }

    /* Regression: QSA-scale TOPK (V=4096 and V=65536, K=512) exercising Vulkan 4-pass radix
     * select + tie-cutoff narrowing + SMEM bitonic sort + renorm vs CPU and minimal_matops. */
    {
        const uint32_t vs_sizes[2] = {4096U, 65536U};
        for (size_t vi = 0U; vi < 2U; ++vi) {
            const uint32_t N = 2U, V = vs_sizes[vi], K = 512U;
            float *hs = (float *)calloc((size_t)N * V, sizeof(float));
            int32_t *i_dev = (int32_t *)calloc((size_t)N * K, sizeof(int32_t));
            int32_t *i_ref = (int32_t *)calloc((size_t)N * K, sizeof(int32_t));
            float *v_dev = (float *)calloc((size_t)N * K, sizeof(float));
            float *v_ref = (float *)calloc((size_t)N * K, sizeof(float));
            /* Row 0: random values with deliberate ties (including -0.0f / +0.0f) at boundary. */
            fill_f32(hs, V, &rng, 5.0f);
            for (uint32_t j = 100U; j < 1100U; ++j) hs[j] = (j & 1U) ? 0.0f : -0.0f;
            /* Row 1: massive tie plateau exercising 256-way index tie-cutoff narrowing. */
            for (uint32_t j = 0U; j < V; ++j) hs[V + j] = 0.25f;
            hs[V + 17] = 2.0f;
            hs[V + V - 3] = 3.0f;

            velri_device_id devs[2] = {dev, ref_dev};
            int32_t *is[2] = {i_dev, i_ref};
            float *vs[2] = {v_dev, v_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "topk qsa g");
                velri_storage_id ss = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)N * V, devs[pass]);
                velri_storage_id si = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I32, (size_t)N * K, devs[pass]);
                velri_storage_id sv = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, (size_t)N * K, devs[pass]);
                const size_t ds[2] = {N, V}, dk2[2] = {N, K};
                velri_op_desc top = {
                    .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                    .inputs = {add_view(g, ss, VELRI_DTYPE_F32, 2U, ds)},
                    .outputs = {add_view(g, si, VELRI_DTYPE_I32, 2U, dk2),
                                add_view(g, sv, VELRI_DTYPE_F32, 2U, dk2)},
                    .attr.topk = {.k = K,
                                  .pre_act = (vi == 0U) ? VELRI_TOPK_ACT_SIGMOID : VELRI_TOPK_ACT_NONE,
                                  .renormalize = (vi == 0U)},
                };
                CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "add topk qsa");
                conf_bind_list bl = {0};
                bind_add_io(&bl, ss, hs, (size_t)N * V * sizeof(float));
                bind_add_io(&bl, si, is[pass], (size_t)N * K * sizeof(int32_t));
                bind_add_io(&bl, sv, vs[pass], (size_t)N * K * sizeof(float));
                CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, 0U), "run topk qsa");
                velri_graph_destroy(g);
            }
            for (size_t j = 0U; j < (size_t)N * K; ++j) {
                CONF_CHECK(i_dev[j] == i_ref[j], "topk qsa exact index match");
            }
            check_f32_close(v_dev, v_ref, (size_t)N * K, 1e-4f, 1e-4f, "topk_qsa_values");
            free(hs); free(i_dev); free(i_ref); free(v_dev); free(v_ref);
        }
    }
}

static void test_matop_indexed_linear_conformance(velri_context *ctx, velri_device_id dev,
                                                  velri_device_id ref_dev) {
    uint64_t rng = 0x1104ULL;
    const struct {
        velri_dtype wdt;
        bool x3d, has_wt, red;
    } cases[] = {
        {VELRI_DTYPE_F32, false, false, false},
        {VELRI_DTYPE_F32, false, true, false},
        {VELRI_DTYPE_F32, true, true, true},
        {VELRI_DTYPE_F16, false, true, true},
        {VELRI_DTYPE_BF16, true, true, true},
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        enum { MAX_T = 5, ACT_T = 3, R = 4, E = 8, M = 37, K = 64 };
        const velri_dtype wdt = cases[ci].wdt;
        const size_t x_elems = cases[ci].x3d ? (MAX_T * R * K) : (MAX_T * K);
        const size_t y_elems = cases[ci].red ? (MAX_T * M) : (MAX_T * R * M);
        const size_t act_y = cases[ci].red ? (ACT_T * M) : (ACT_T * R * M);
        float *hx = (float *)calloc(x_elems, sizeof(float));
        void *hw = calloc((size_t)E * M * K, velri_dtype_bytes(wdt));
        int32_t hidx[MAX_T * R];
        float hwt[MAX_T * R];
        float *y_dev = (float *)calloc(y_elems, sizeof(float));
        float *y_ref = (float *)calloc(y_elems, sizeof(float));
        fill_f32(hx, x_elems, &rng, 0.8f);
        fill_dtype(wdt, hw, (size_t)E * M * K, &rng, 0.4f);
        fill_f32(hwt, MAX_T * R, &rng, 0.5f);
        for (size_t i = 0U; i < MAX_T * R; ++i) {
            hidx[i] = (int32_t)(conf_rng_next(&rng) % E);
        }
        /* Include out-of-range indices (-1 and E) to verify zero contribution. */
        hidx[1] = -1;
        hidx[R + 2] = E;

        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "il g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "il b");
            const size_t dx2[2] = {MAX_T, K}, dx3[3] = {MAX_T, R, K};
            const size_t dw[3] = {E, M, K}, di[2] = {MAX_T, R};
            velri_tensor tx = cases[ci].x3d ? velri_b_input(b, VELRI_DTYPE_F32, 3U, dx3)
                                            : velri_b_input(b, VELRI_DTYPE_F32, 2U, dx2);
            tx.is_seq_dynamic = true;
            velri_tensor tw = velri_b_weight(b, 1U, wdt, 3U, dw);
            velri_tensor ti = velri_b_input(b, VELRI_DTYPE_I32, 2U, di);
            ti.is_seq_dynamic = true;
            velri_tensor twt = VELRI_TENSOR_NONE;
            if (cases[ci].has_wt) {
                twt = velri_b_input(b, VELRI_DTYPE_F32, 2U, di);
                twt.is_seq_dynamic = true;
            }
            velri_tensor ty =
                conf_export_f32(b, g, devs[pass], velri_b_indexed_linear(b, tx, tw, ti, twt, cases[ci].red));
            CONF_OK(velri_b_status(b), "il b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tx.storage_id, hx, x_elems * sizeof(float));
            bind_add_weight(&bl, tw.storage_id, hw, (size_t)E * M * K * velri_dtype_bytes(wdt));
            bind_add_io(&bl, ti.storage_id, hidx, sizeof(hidx));
            if (cases[ci].has_wt) bind_add_io(&bl, twt.storage_id, hwt, sizeof(hwt));
            bind_add_io(&bl, ty.storage_id, ys[pass], y_elems * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = ACT_T};
            velri_status rst = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wdt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(rst, "run il");
        }
        if (!unsup) {
            float tol = (wdt == VELRI_DTYPE_F32) ? 1e-4f : 5e-3f;
            check_f32_close(y_dev, y_ref, act_y, tol, tol, "indexed_linear");
        }
        free(hx); free(hw); free(y_dev); free(y_ref);
    }
}

static void test_matop_axis_op_conformance(velri_context *ctx, velri_device_id dev,
                                           velri_device_id ref_dev) {
    uint64_t rng = 0x1105ULL;
    const struct {
        velri_axis_op_kind op;
        size_t ta, ga, da, tb, gb, db, gy, dy;
        float scale;
    } cases[] = {
        {VELRI_AXIS_SUM_D, 5U, 4U, 37U, 0U, 0U, 0U, 4U, 1U, 0.25f},
        {VELRI_AXIS_MEAN_G, 5U, 6U, 19U, 0U, 0U, 0U, 1U, 19U, 0.0f},
        {VELRI_AXIS_BCAST_MUL, 5U, 4U, 19U, 5U, 1U, 19U, 4U, 19U, 1.5f},
        {VELRI_AXIS_BCAST_ADD, 5U, 4U, 19U, 1U, 4U, 19U, 4U, 19U, -0.5f},
        {VELRI_AXIS_BCAST_MUL, 5U, 4U, 19U, 5U, 4U, 1U, 4U, 19U, 1.0f},
        {VELRI_AXIS_REPEAT_G, 5U, 1U, 19U, 0U, 0U, 0U, 4U, 19U, 1.0f},
        {VELRI_AXIS_REPEAT_G, 5U, 1U, 19U, 0U, 0U, 0U, 4U, 19U, 0.5f},
    };
    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const size_t act_t = 3U;
        const size_t na = cases[ci].ta * cases[ci].ga * cases[ci].da;
        const size_t nb = cases[ci].tb * cases[ci].gb * cases[ci].db;
        const size_t ny = cases[ci].ta * cases[ci].gy * cases[ci].dy;
        const size_t act_ny = act_t * cases[ci].gy * cases[ci].dy;
        float *ha = (float *)calloc(na, sizeof(float));
        float *hb = nb ? (float *)calloc(nb, sizeof(float)) : nullptr;
        float *y_dev = (float *)calloc(ny, sizeof(float));
        float *y_ref = (float *)calloc(ny, sizeof(float));
        fill_f32(ha, na, &rng, 1.2f);
        if (hb) fill_f32(hb, nb, &rng, 0.9f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *ys[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "axis g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "axis b");
            const size_t da3[3] = {cases[ci].ta, cases[ci].ga, cases[ci].da};
            const size_t db3[3] = {cases[ci].tb, cases[ci].gb, cases[ci].db};
            velri_tensor ta = velri_b_input(b, VELRI_DTYPE_F32, 3U, da3);
            ta.is_seq_dynamic = true;
            velri_tensor tb = VELRI_TENSOR_NONE;
            if (nb > 0U) {
                tb = (cases[ci].tb == 1U) ? velri_b_weight(b, 1U, VELRI_DTYPE_F32, 3U, db3)
                                          : velri_b_input(b, VELRI_DTYPE_F32, 3U, db3);
                tb.is_seq_dynamic = (cases[ci].tb > 1U);
            }
            velri_tensor ty = conf_export_f32(
                b, g, devs[pass],
                velri_b_axis_op(b, ta, tb, cases[ci].op, cases[ci].gy, cases[ci].scale));
            CONF_OK(velri_b_status(b), "axis b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, ta.storage_id, ha, na * sizeof(float));
            if (nb > 0U) {
                if (cases[ci].tb == 1U) bind_add_weight(&bl, tb.storage_id, hb, nb * sizeof(float));
                else bind_add_io(&bl, tb.storage_id, hb, nb * sizeof(float));
            }
            bind_add_io(&bl, ty.storage_id, ys[pass], ny * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = act_t};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run axis");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, act_ny, 1e-4f, 1e-4f, "axis_op");
        free(ha); free(hb); free(y_dev); free(y_ref);
    }
}

static void test_sparse_mask_and_sdpa_conformance(velri_context *ctx, velri_device_id dev,
                                                  velri_device_id ref_dev) {
    uint64_t rng = 0x1106ULL;
    /* 1. Sparse MASK + SOFTMAX */
    for (int kt = 0; kt < 2; ++kt) {
        enum { T = 4, NH = 2, CAP = 32, K_BLK = 3, BLK = 4 };
        float hx[T * NH * CAP], y_dev[T * NH * CAP] = {0}, y_ref[T * NH * CAP] = {0};
        int32_t hsb[T * K_BLK] = {
            0, 2, 2,   /* duplicate block 2 */
            1, 4, -1,  /* -1 padding */
            0, 3, 5,
            2, 5, 6,
        };
        fill_f32(hx, T * NH * CAP, &rng, 2.0f);
        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "spmask g");
            velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            velri_storage_id ssb = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_I32, T * K_BLK, devs[pass]);
            velri_storage_id sm = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_F32, T * NH * CAP, devs[pass]);
            const size_t d3[3] = {T, NH, CAP}, dsb[2] = {T, K_BLK};
            velri_view_id vm = add_view(g, sm, VELRI_DTYPE_F32, 3U, d3);
            velri_op_desc mop = {
                .kind = VELRI_OP_MASK, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {add_view(g, sx, VELRI_DTYPE_F32, 3U, d3),
                           add_view(g, ssb, VELRI_DTYPE_I32, 2U, dsb)},
                .outputs = {vm},
                .dynamic_seq = true,
                .attr.mask = {.causal = true, .sparse_block_size = BLK,
                              .sparse_keep_tail = (kt != 0)},
            };
            velri_op_desc sop = {
                .kind = VELRI_OP_SOFTMAX, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vm}, .outputs = {add_view(g, sy, VELRI_DTYPE_F32, 3U, d3)},
                .dynamic_seq = true,
                .attr.softmax = {.dynamic_kv = true},
            };
            CONF_OK(velri_graph_add_op(g, &mop, devs[pass], nullptr), "add spmask");
            CONF_OK(velri_graph_add_op(g, &sop, devs[pass], nullptr), "add spsoftmax");
            conf_bind_list bl = {0};
            bind_add_io(&bl, sx, hx, sizeof(hx));
            bind_add_io(&bl, ssb, hsb, sizeof(hsb));
            bind_add_io(&bl, sy, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = T,
                                    .has_kv_len = true, .kv_len_override = 24U};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run spmask");
            velri_graph_destroy(g);
        }
        for (size_t t = 0U; t < T; ++t) {
            for (size_t h = 0U; h < NH; ++h) {
                size_t off = (t * NH + h) * CAP;
                check_f32_close(y_dev + off, y_ref + off, 28U, 1e-4f, 1e-4f, "sparse_mask_softmax");
            }
        }
    }

    /* 2. Sparse SDPA region (dense regime lim<=K*B, sparse prefill T=4, sparse decode T=1, F32 & F16 KV) */
    const struct {
        velri_dtype kv_dt;
        uint32_t kv_pos, act_t;
        bool keep_tail;
    } scases[] = {
        {VELRI_DTYPE_F32, 4U, 4U, true},   /* dense regime: lim <= 12 */
        {VELRI_DTYPE_F32, 24U, 4U, true},  /* sparse prefill with tail */
        {VELRI_DTYPE_F32, 24U, 4U, false}, /* sparse prefill without tail */
        {VELRI_DTYPE_F32, 25U, 1U, true},  /* sparse decode T=1 with tail */
        {VELRI_DTYPE_F16, 24U, 4U, true},  /* sparse F16 KV */
    };
    for (size_t ci = 0U; ci < sizeof(scases) / sizeof(scases[0]); ++ci) {
        enum { MAX_T = 4, NH = 4, NKVH = 2, DK = 32, DV = 32, CAP = 32, K_BLK = 3, BLK = 4 };
        const velri_dtype kv_dt = scases[ci].kv_dt;
        float hq[MAX_T * NH * DK], hk[MAX_T * NKVH * DK], hv[MAX_T * NKVH * DV];
        int32_t hsb[MAX_T * K_BLK] = {0, 2, 2, 1, 4, -1, 0, 3, 5, 2, 5, 6};
        size_t kv_elems = (size_t)CAP * NKVH * DK;
        void *kc0 = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *vc0 = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *kc_buf = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *vc_buf = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        float y_dev[MAX_T * NH * DV] = {0}, y_ref[MAX_T * NH * DV] = {0};
        fill_f32(hq, MAX_T * NH * DK, &rng, 0.8f);
        fill_f32(hk, MAX_T * NKVH * DK, &rng, 0.8f);
        fill_f32(hv, MAX_T * NKVH * DV, &rng, 0.8f);
        fill_dtype(kv_dt, kc0, kv_elems, &rng, 0.6f);
        fill_dtype(kv_dt, vc0, kv_elems, &rng, 0.6f);

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(kc_buf, kc0, kv_elems * velri_dtype_bytes(kv_dt));
            memcpy(vc_buf, vc0, kv_elems * velri_dtype_bytes(kv_dt));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "spsdpa g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "spsdpa b");
            const size_t dq[2] = {MAX_T, NH * DK}, dkv[2] = {MAX_T, NKVH * DK};
            const size_t dcache[3] = {CAP, NKVH, DK}, dsb[2] = {MAX_T, K_BLK};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
            tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tsb.is_seq_dynamic = true;
            velri_tensor tkc = velri_b_state_ex(b, 10U, kv_dt, 3U, dcache, 0U);
            velri_tensor tvc = velri_b_state_ex(b, 11U, kv_dt, 3U, dcache, 0U);
            velri_sdpa_params sp_cfg = {
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DK, .head_dim_v = DV,
                .scale = 0.0f, .sliding_window = 0U, .causal = true,
                .sparse_block_size = BLK, .sparse_keep_tail = scases[ci].keep_tail,
            };
            velri_tensor ty = conf_export_f32(
                b, g, devs[pass], velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &sp_cfg));
            CONF_OK(velri_b_status(b), "spsdpa b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, sizeof(hq));
            bind_add_io(&bl, tk.storage_id, hk, sizeof(hk));
            bind_add_io(&bl, tv.storage_id, hv, sizeof(hv));
            bind_add_io(&bl, tsb.storage_id, hsb, sizeof(hsb));
            bind_add_state(&bl, tkc.storage_id, kc_buf, kv_elems * velri_dtype_bytes(kv_dt));
            bind_add_state(&bl, tvc.storage_id, vc_buf, kv_elems * velri_dtype_bytes(kv_dt));
            bind_add_io(&bl, ty.storage_id, outs[pass], sizeof(y_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = scases[ci].act_t,
                                    .has_kv_len = true, .kv_len_override = scases[ci].kv_pos};
            velri_status rst = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && kv_dt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(rst, "run spsdpa");
        }
        if (!unsup) {
            float tol = (kv_dt == VELRI_DTYPE_F32) ? 1e-4f : 3e-3f;
            check_f32_close(y_dev, y_ref, (size_t)scases[ci].act_t * NH * DV, tol, tol,
                            "region_sdpa_sparse");
        }
        free(kc0); free(vc0); free(kc_buf); free(vc_buf);
    }

    /* Regression: SDPA_SPARSE with K_blocks = 512 (with duplicates, -1 padding, and tail)
     * verifying O(K log K) SMEM bitonic dedup (Vulkan) and per-token heapsort dedup (CPU). */
    {
        enum { MAX_T = 2, NH = 4, NKVH = 2, DK = 32, DV = 32, CAP = 2560, K_BLK = 512, BLK = 4 };
        float *hq = (float *)calloc((size_t)MAX_T * NH * DK, sizeof(float));
        float *hk = (float *)calloc((size_t)MAX_T * NKVH * DK, sizeof(float));
        float *hv = (float *)calloc((size_t)MAX_T * NKVH * DV, sizeof(float));
        int32_t *hsb = (int32_t *)calloc((size_t)MAX_T * K_BLK, sizeof(int32_t));
        size_t kv_elems = (size_t)CAP * NKVH * DK;
        float *kc0 = (float *)calloc(kv_elems, sizeof(float));
        float *vc0 = (float *)calloc(kv_elems, sizeof(float));
        float *kc_buf = (float *)calloc(kv_elems, sizeof(float));
        float *vc_buf = (float *)calloc(kv_elems, sizeof(float));
        float *y_dev = (float *)calloc((size_t)MAX_T * NH * DV, sizeof(float));
        float *y_ref = (float *)calloc((size_t)MAX_T * NH * DV, sizeof(float));
        fill_f32(hq, (size_t)MAX_T * NH * DK, &rng, 0.6f);
        fill_f32(hk, (size_t)MAX_T * NKVH * DK, &rng, 0.6f);
        fill_f32(hv, (size_t)MAX_T * NKVH * DV, &rng, 0.6f);
        fill_f32(kc0, kv_elems, &rng, 0.5f);
        fill_f32(vc0, kv_elems, &rng, 0.5f);
        for (size_t t = 0U; t < MAX_T; ++t) {
            for (size_t k = 0U; k < K_BLK; ++k) {
                if ((k % 17U) == 0U) {
                    hsb[t * K_BLK + k] = -1;
                } else if ((k % 11U) == 0U && k > 0U) {
                    hsb[t * K_BLK + k] = hsb[t * K_BLK + k - 1U]; /* deliberate duplicate */
                } else {
                    hsb[t * K_BLK + k] = (int32_t)((k * 7U + t * 13U) % 620U);
                }
            }
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(kc_buf, kc0, kv_elems * sizeof(float));
            memcpy(vc_buf, vc0, kv_elems * sizeof(float));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "spsdpa512 g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "spsdpa512 b");
            const size_t dq[2] = {MAX_T, NH * DK}, dkv[2] = {MAX_T, NKVH * DK};
            const size_t dcache[3] = {CAP, NKVH, DK}, dsb[2] = {MAX_T, K_BLK};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
            tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tsb.is_seq_dynamic = true;
            velri_tensor tkc = velri_b_state_ex(b, 10U, VELRI_DTYPE_F32, 3U, dcache, 0U);
            velri_tensor tvc = velri_b_state_ex(b, 11U, VELRI_DTYPE_F32, 3U, dcache, 0U);
            velri_sdpa_params sp_cfg = {
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DK, .head_dim_v = DV,
                .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = true,
            };
            velri_tensor ty = conf_export_f32(
                b, g, devs[pass], velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &sp_cfg));
            CONF_OK(velri_b_status(b), "spsdpa512 status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, (size_t)MAX_T * NH * DK * sizeof(float));
            bind_add_io(&bl, tk.storage_id, hk, (size_t)MAX_T * NKVH * DK * sizeof(float));
            bind_add_io(&bl, tv.storage_id, hv, (size_t)MAX_T * NKVH * DV * sizeof(float));
            bind_add_io(&bl, tsb.storage_id, hsb, (size_t)MAX_T * K_BLK * sizeof(int32_t));
            bind_add_state(&bl, tkc.storage_id, kc_buf, kv_elems * sizeof(float));
            bind_add_state(&bl, tvc.storage_id, vc_buf, kv_elems * sizeof(float));
            bind_add_io(&bl, ty.storage_id, outs[pass], (size_t)MAX_T * NH * DV * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = MAX_T,
                                    .has_kv_len = true, .kv_len_override = 2497U};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run spsdpa512");
            velri_graph_destroy(g);
        }
        check_f32_close(y_dev, y_ref, (size_t)MAX_T * NH * DV, 1e-4f, 1e-4f, "sdpa_sparse_k512");
        free(hq); free(hk); free(hv); free(hsb);
        free(kc0); free(vc0); free(kc_buf); free(vc_buf); free(y_dev); free(y_ref);
    }

    /* 3. Negative validation checks for new MatOps and extensions */
    {
        velri_resolved_op bad;
        memset(&bad, 0, sizeof(bad));
        bad.kind = VELRI_OP_CONV1D;
        bad.num_inputs = 2U;
        bad.num_outputs = 1U;
        bad.input_present[0] = bad.input_present[1] = true;
        bad.raw.attr.conv1d.kernel_size = 17U;
        bad.raw.attr.conv1d.dilation = 1U;
        CONF_CHECK(velri_op_validate(&bad) != VELRI_OK, "conv1d K=17 rejected");

        memset(&bad, 0, sizeof(bad));
        bad.kind = VELRI_OP_DELTA_RULE;
        bad.num_inputs = 6U;
        bad.num_outputs = 2U;
        for (uint32_t i = 0U; i < 6U; ++i) bad.input_present[i] = true;
        bad.raw.attr.delta_rule.n_k_heads = 3U;
        bad.raw.attr.delta_rule.n_v_heads = 4U;
        bad.raw.attr.delta_rule.head_dim_k = 64U;
        bad.raw.attr.delta_rule.head_dim_v = 64U;
        CONF_CHECK(velri_op_validate(&bad) != VELRI_OK, "delta_rule Hv%Hk!=0 rejected");

        memset(&bad, 0, sizeof(bad));
        bad.kind = VELRI_OP_TOPK;
        bad.num_inputs = 1U;
        bad.num_outputs = 2U;
        bad.input_present[0] = true;
        bad.raw.attr.topk.k = 0U;
        CONF_CHECK(velri_op_validate(&bad) != VELRI_OK, "topk k=0 rejected");

        memset(&bad, 0, sizeof(bad));
        bad.kind = VELRI_OP_INDEXED_LINEAR;
        bad.num_inputs = 3U;
        bad.num_outputs = 1U;
        for (uint32_t i = 0U; i < 3U; ++i) bad.input_present[i] = true;
        bad.raw.attr.indexed_linear.reduce_sum = true;
        CONF_CHECK(velri_op_validate(&bad) != VELRI_OK, "indexed_linear reduce_sum without weights rejected");

        memset(&bad, 0, sizeof(bad));
        bad.kind = VELRI_OP_RMSNORM;
        bad.num_inputs = 1U;
        bad.num_outputs = 1U;
        bad.input_present[0] = true;
        bad.inputs[0].dtype = bad.outputs[0].dtype = VELRI_DTYPE_F32;
        bad.inputs[0].rank = bad.outputs[0].rank = 2U;
        bad.inputs[0].dims[0] = bad.outputs[0].dims[0] = 2U;
        bad.inputs[0].dims[1] = bad.outputs[0].dims[1] = 15U;
        bad.inputs[0].strides[0] = bad.outputs[0].strides[0] = 15U;
        bad.inputs[0].strides[1] = bad.outputs[0].strides[1] = 1U;
        bad.raw.attr.rmsnorm.num_groups = 4U;
        CONF_CHECK(velri_op_validate(&bad) != VELRI_OK, "grouped rmsnorm C%G!=0 rejected");
    }
}

static void test_strided_kv_and_copy_conformance(velri_context *ctx, velri_device_id dev,
                                               velri_device_id ref_dev) {
    /* 1. Strided SLICE_WRITE (stride_div=4) + BMM_SEQ_NT (kv_div=4, including active_L=0 no-op). */
    const size_t max_t = 12U, max_b = 3U, nh = 2U, d = 16U;
    float *h_k = (float *)malloc(max_t * d * sizeof(float));
    float *h_q = (float *)malloc(max_t * nh * d * sizeof(float));
    float *pool_dev = (float *)calloc(max_b * d, sizeof(float));
    float *pool_ref = (float *)calloc(max_b * d, sizeof(float));
    float *out_dev = (float *)calloc(max_t * nh * max_b, sizeof(float));
    float *out_ref = (float *)calloc(max_t * nh * max_b, sizeof(float));
    CONF_CHECK(h_k && h_q && pool_dev && pool_ref && out_dev && out_ref, "alloc strided_kv");
    uint64_t rng = 0x4101ULL;
    fill_f32(h_k, max_t * d, &rng, 1.0f);
    fill_f32(h_q, max_t * nh * d, &rng, 1.0f);

    velri_device_id devs[2] = {dev, ref_dev};
    float *pools[2] = {pool_dev, pool_ref};
    float *outs[2] = {out_dev, out_ref};
    for (int pass = 0; pass < 2; ++pass) {
        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "skv g");
        velri_builder *gb = nullptr;
        CONF_OK(velri_b_create(g, devs[pass], devs[pass], &gb), "skv b");
        const size_t dk_in[2] = {max_t, d};
        const size_t dq_in[2] = {max_t, nh * d};
        const size_t dpool[3] = {max_b, 1U, d};
        velri_tensor tk = velri_b_input(gb, VELRI_DTYPE_F32, 2U, dk_in);
        tk.is_seq_dynamic = true;
        velri_tensor tq = velri_b_input(gb, VELRI_DTYPE_F32, 2U, dq_in);
        tq.is_seq_dynamic = true;
        velri_tensor tp = velri_b_state_ex(gb, 100U, VELRI_DTYPE_F32, 3U, dpool, 0U);
        (void)velri_b_slice_write_strided(gb, tk, tp, 4U, (uint32_t)max_t);
        velri_tensor sc =
            velri_b_bmm_seq_nt_kv(gb, tq, tp, (uint32_t)nh, 1U, 0.25f, 4U, (uint32_t)max_t);
        const size_t dout[3] = {max_t, nh, max_b};
        velri_tensor y_out = velri_b_output(gb, VELRI_DTYPE_F32, 3U, dout);
        y_out.is_seq_dynamic = true;
        velri_op_desc cp = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {sc.view_id}, .outputs = {y_out.view_id}, .dynamic_seq = true,
                            .attr.activation = {.kind = VELRI_ACT_IDENTITY}};
        CONF_OK(velri_graph_add_op(g, &cp, devs[pass], nullptr), "skv cp");
        CONF_OK(velri_b_status(gb), "skv build");
        velri_b_destroy(gb);

        velri_plan *plan = nullptr;
        velri_slot *slot = nullptr;
        CONF_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "skv prep");
        CONF_OK(velri_slot_create(plan, &slot), "skv slot");
        CONF_OK(velri_slot_bind_host(slot, tk.storage_id, h_k, max_t * d * sizeof(float)), "bk");
        CONF_OK(velri_slot_bind_host(slot, tq.storage_id, h_q, max_t * nh * d * sizeof(float)), "bq");
        CONF_OK(velri_slot_bind_host(slot, tp.storage_id, pools[pass], max_b * d * sizeof(float)), "bp");
        CONF_OK(velri_slot_bind_host(slot, y_out.storage_id, outs[pass],
                                     max_t * nh * max_b * sizeof(float)), "bo");

        /* Chunk 0: pos=0, T=3 => active_L=0 (no writes, BMM no-op). */
        velri_step_params sp0 = {.has_seq_len = true, .seq_len_override = 3U,
                                 .has_kv_len = true, .kv_len_override = 0U};
        CONF_OK(velri_slot_run(slot, &sp0, nullptr), "skv run0");
        /* Chunk 1: pos=3, T=5 => writes slot 0 (pos=3) and slot 1 (pos=7), active_L=2. */
        velri_step_params sp1 = {.has_seq_len = true, .seq_len_override = 5U,
                                 .has_kv_len = true, .kv_len_override = 3U};
        CONF_OK(velri_slot_run(slot, &sp1, nullptr), "skv run1");
        /* Chunk 2: pos=8, T=4 => writes slot 2 (pos=11), active_L=3. */
        velri_step_params sp2 = {.has_seq_len = true, .seq_len_override = 4U,
                                 .has_kv_len = true, .kv_len_override = 8U};
        CONF_OK(velri_slot_run(slot, &sp2, nullptr), "skv run2");
        CONF_OK(velri_slot_sync_state_to_host(slot, tp.storage_id), "skv sync");

        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
    }
    check_f32_close(pool_dev, pool_ref, max_b * d, 1e-5f, 1e-5f, "strided_slice_write_pool");
    check_f32_close(out_dev, out_ref, 4U * nh * max_b, 1e-4f, 1e-4f, "bmm_seq_nt_kv_div");
    free(h_k); free(h_q); free(pool_dev); free(pool_ref); free(out_dev); free(out_ref);

    /* 2. Strided 3D subview copy via AXIS_OP(REPEAT_G, repeat_g=0) with ga == gy. */
    const size_t t_n = 5U, g_n = 3U, d_n = 12U;
    float *hx = (float *)malloc(t_n * g_n * (2U * d_n) * sizeof(float));
    float *yd = (float *)calloc(t_n * g_n * d_n, sizeof(float));
    float *yr = (float *)calloc(t_n * g_n * d_n, sizeof(float));
    CONF_CHECK(hx && yd && yr, "alloc axis_copy");
    uint64_t rng2 = 0x4109ULL;
    fill_f32(hx, t_n * g_n * 2U * d_n, &rng2, 1.0f);
    float *ys[2] = {yd, yr};
    for (int pass = 0; pass < 2; ++pass) {
        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "ac g");
        velri_builder *gb = nullptr;
        CONF_OK(velri_b_create(g, devs[pass], devs[pass], &gb), "ac b");
        const size_t din[3] = {t_n, g_n, 2U * d_n};
        const size_t dout[3] = {t_n, g_n, d_n};
        velri_tensor tin = velri_b_input(gb, VELRI_DTYPE_F32, 3U, din);
        tin.is_seq_dynamic = true;
        velri_tensor sub = velri_b_subview_3d_cols(gb, tin, d_n, d_n);
        velri_tensor cpy = velri_b_axis_op(gb, sub, VELRI_TENSOR_NONE, VELRI_AXIS_REPEAT_G, 0U, 1.0f);
        velri_tensor tout = velri_b_output(gb, VELRI_DTYPE_F32, 3U, dout);
        tout.is_seq_dynamic = true;
        velri_op_desc id = {.kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                            .inputs = {cpy.view_id}, .outputs = {tout.view_id}, .dynamic_seq = true,
                            .attr.activation = {.kind = VELRI_ACT_IDENTITY}};
        CONF_OK(velri_graph_add_op(g, &id, devs[pass], nullptr), "ac id");
        CONF_OK(velri_b_status(gb), "ac build");
        velri_b_destroy(gb);

        conf_bind_list bl = {0};
        bind_add_io(&bl, tin.storage_id, hx, t_n * g_n * 2U * d_n * sizeof(float));
        bind_add_io(&bl, tout.storage_id, ys[pass], t_n * g_n * d_n * sizeof(float));
        velri_step_params sp = {.has_seq_len = true, .seq_len_override = 3U};
        CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, devs[pass]), "ac run");
        velri_graph_destroy(g);
    }
    check_f32_close(yd, yr, 3U * g_n * d_n, 1e-6f, 1e-6f, "axis_repeat_g_strided_copy");
    free(hx); free(yd); free(yr);
}

static void test_new_canonical_regions_conformance(velri_context *ctx, velri_device_id dev,
                                                   velri_device_id ref_dev,
                                                   const velri_device_caps *caps) {
    velri_device_id devs[2] = {dev, ref_dev};

    /* 1. VELRI_REGION_STREAM_MIX (T=1 decode fused F32/F16/BF16, R=32/256/320 + T=16 prefill fallback). */
    {
        uint64_t rng = 0x9101ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_STREAM_MIX)) != 0U;
        const struct {
            size_t max_t, act_t, g, d, r;
            velri_dtype w_dt;
            bool has_inj, unit_off;
        } cases[] = {
            {1U,  1U,  4U, 64U,  32U,  VELRI_DTYPE_F32,  true,  true},
            {1U,  1U,  4U, 64U,  256U, VELRI_DTYPE_BF16, true,  true},
            {1U,  1U,  4U, 64U,  256U, VELRI_DTYPE_F16,  false, false},
            {1U,  1U,  4U, 48U,  320U, VELRI_DTYPE_BF16, true,  true},
            {16U, 11U, 4U, 64U,  32U,  VELRI_DTYPE_BF16, true,  true},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].max_t, at = cases[ci].act_t;
            const size_t g = cases[ci].g, d = cases[ci].d, gd = g * d, r = cases[ci].r;
            const velri_dtype wdt = cases[ci].w_dt;
            const bool hi = cases[ci].has_inj;
            float *hx = (float *)calloc(mt * gd, sizeof(float));
            float *hnw = (float *)calloc(gd, sizeof(float));
            void *hwd = calloc(r * gd, velri_dtype_bytes(wdt));
            void *hwu = calloc(gd * r, velri_dtype_bytes(wdt));
            void *hwi = calloc(g * gd, velri_dtype_bytes(wdt));
            float *yo_dev = (float *)calloc(mt * d, sizeof(float));
            float *yo_ref = (float *)calloc(mt * d, sizeof(float));
            float *yi_dev = (float *)calloc(mt * g, sizeof(float));
            float *yi_ref = (float *)calloc(mt * g, sizeof(float));
            fill_f32(hx, mt * gd, &rng, 1.0f);
            fill_f32(hnw, gd, &rng, 0.4f);
            fill_dtype(wdt, hwd, r * gd, &rng, 0.2f);
            fill_dtype(wdt, hwu, gd * r, &rng, 0.2f);
            fill_dtype(wdt, hwi, g * gd, &rng, 0.2f);

            float *yos[2] = {yo_dev, yo_ref};
            float *yis[2] = {yi_dev, yi_ref};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "smx g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "smx b");
                const size_t dx[2] = {mt, gd}, dnw[1] = {gd}, dwd[2] = {r, gd}, dwu[2] = {gd, r},
                             dwi[2] = {g, gd};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                tx.is_seq_dynamic = (mt > 1U);
                velri_tensor tnw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dnw);
                velri_tensor twd = velri_b_weight(b, 2U, wdt, 2U, dwd);
                velri_tensor twu = velri_b_weight(b, 3U, wdt, 2U, dwu);
                velri_tensor twi =
                    hi ? velri_b_weight(b, 4U, wdt, 2U, dwi) : VELRI_TENSOR_NONE;
                velri_tensor tinj = VELRI_TENSOR_NONE;
                const velri_stream_mix_params sp = {
                    .num_streams = (uint32_t)g, .eps = 1e-6f, .unit_offset = cases[ci].unit_off,
                    .down_scale = 1.0f / (float)g, .inject_in_scale = 1.0f / (float)g,
                    .inject_out_scale = 2.0f, .has_inject = hi,
                };
                velri_tensor tout = velri_region_stream_mix(b, tx, tnw, twd, twu, twi, &sp,
                                                            hi ? &tinj : nullptr);
                velri_tensor eo = conf_export_f32(b, gr, devs[pass], tout);
                velri_tensor ei =
                    hi ? conf_export_f32(b, gr, devs[pass], tinj) : VELRI_TENSOR_NONE;
                CONF_OK(velri_b_status(b), "smx b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, mt * gd * sizeof(float));
                bind_add_weight(&bl, tnw.storage_id, hnw, gd * sizeof(float));
                bind_add_weight(&bl, twd.storage_id, hwd, r * gd * velri_dtype_bytes(wdt));
                bind_add_weight(&bl, twu.storage_id, hwu, gd * r * velri_dtype_bytes(wdt));
                if (hi) bind_add_weight(&bl, twi.storage_id, hwi, g * gd * velri_dtype_bytes(wdt));
                bind_add_io(&bl, eo.storage_id, yos[pass], mt * d * sizeof(float));
                if (hi) bind_add_io(&bl, ei.storage_id, yis[pass], mt * g * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                velri_status rst =
                    run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps);
                velri_graph_destroy(gr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wdt != VELRI_DTYPE_F32) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "run STREAM_MIX");
                if (pass == 0) {
                    if (mt <= 8U) {
                        CONF_CHECK(reg_steps == (has_bit ? 1U : 0U),
                                   "decode STREAM_MIX matches supported_regions_mask");
                    } else {
                        CONF_CHECK(reg_steps == 0U, "prefill STREAM_MIX falls back to pure MatOps");
                    }
                } else {
                    CONF_CHECK(reg_steps == 0U, "T0 STREAM_MIX runs pure MatOps");
                }
            }
            if (supported) {
                const float tol = (wdt == VELRI_DTYPE_F32) ? 2e-4f : 5e-3f;
                check_f32_close(yo_dev, yo_ref, at * d, tol, tol, "region_stream_mix_out");
                if (hi) {
                    check_f32_close(yi_dev, yi_ref, at * g, tol, tol, "region_stream_mix_inj");
                }
            }
            free(hx); free(hnw); free(hwd); free(hwu); free(hwi);
            free(yo_dev); free(yo_ref); free(yi_dev); free(yi_ref);
        }
    }

    /* 2. VELRI_REGION_STREAM_COMBINE (T=1 & T=16, aligned & unaligned D). */
    {
        uint64_t rng = 0x9201ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_STREAM_COMBINE)) != 0U;
        const struct { size_t mt, at, g, d; } cases[] = {
            {1U, 1U, 4U, 64U},
            {16U, 11U, 4U, 64U},
            {16U, 9U, 4U, 37U},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at, g = cases[ci].g, d = cases[ci].d;
            const size_t gd = g * d;
            float *hr_init = (float *)calloc(mt * gd, sizeof(float));
            float *hbo = (float *)calloc(mt * d, sizeof(float));
            float *hinj = (float *)calloc(mt * g, sizeof(float));
            float *ro_dev = (float *)calloc(mt * gd, sizeof(float));
            float *ro_ref = (float *)calloc(mt * gd, sizeof(float));
            fill_f32(hr_init, mt * gd, &rng, 1.0f);
            fill_f32(hbo, mt * d, &rng, 1.0f);
            fill_f32(hinj, mt * g, &rng, 1.5f);
            float *ros[2] = {ro_dev, ro_ref};
            for (int pass = 0; pass < 2; ++pass) {
                memcpy(ros[pass], hr_init, mt * gd * sizeof(float));
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "scmb g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "scmb b");
                const size_t dr[2] = {mt, gd}, dbo[2] = {mt, d}, di[2] = {mt, g};
                velri_tensor tres = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, dr, 0U);
                velri_tensor tbo = velri_b_input(b, VELRI_DTYPE_F32, 2U, dbo);
                velri_tensor tinj = velri_b_input(b, VELRI_DTYPE_F32, 2U, di);
                tres.is_seq_dynamic = (mt > 1U);
                tbo.is_seq_dynamic = (mt > 1U);
                tinj.is_seq_dynamic = (mt > 1U);
                velri_tensor tup =
                    velri_region_stream_combine(b, tres, tbo, tinj, (uint32_t)g);
                CONF_CHECK(tup.valid && tup.storage_id == tres.storage_id, "scmb rmw");
                CONF_OK(velri_b_status(b), "scmb b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_state(&bl, tres.storage_id, ros[pass], mt * gd * sizeof(float));
                bind_add_io(&bl, tbo.storage_id, hbo, mt * d * sizeof(float));
                bind_add_io(&bl, tinj.storage_id, hinj, mt * g * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                CONF_OK(run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps),
                        "run STREAM_COMBINE");
                velri_graph_destroy(gr);
                CONF_CHECK(reg_steps == ((pass == 0 && has_bit) ? 1U : 0U),
                           "STREAM_COMBINE lowering matches mask");
            }
            check_f32_close(ro_dev, ro_ref, at * gd, 1e-5f, 1e-5f, "region_stream_combine");
            if (at < mt) {
                check_f32_exact_buf(ro_dev, hr_init, at * gd, mt * gd,
                                    "region_stream_combine_tail");
            }
            free(hr_init); free(hbo); free(hinj); free(ro_dev); free(ro_ref);
        }
    }

    /* 3. VELRI_REGION_RECURRENT_GATE (T=1 F32/F16/BF16, 1D & 3D params + T=16 fallback). */
    {
        uint64_t rng = 0x9301ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_RECURRENT_GATE)) != 0U;
        const struct {
            size_t mt, at, d, h;
            velri_dtype wdt;
            bool params_3d;
        } cases[] = {
            {1U,  1U,  64U,  16U, VELRI_DTYPE_F32,  false},
            {1U,  1U,  128U, 32U, VELRI_DTYPE_BF16, true},
            {1U,  1U,  128U, 32U, VELRI_DTYPE_F16,  true},
            {16U, 11U, 64U,  16U, VELRI_DTYPE_BF16, true},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at, d = cases[ci].d, h = cases[ci].h;
            const velri_dtype wdt = cases[ci].wdt;
            float *hx = (float *)calloc(mt * d, sizeof(float));
            void *hwb = calloc(h * d, velri_dtype_bytes(wdt));
            void *hwa = calloc(h * d, velri_dtype_bytes(wdt));
            float *hdt = (float *)calloc(h, sizeof(float));
            float *hal = (float *)calloc(h, sizeof(float));
            float *b_dev = (float *)calloc(mt * h, sizeof(float));
            float *b_ref = (float *)calloc(mt * h, sizeof(float));
            float *g_dev = (float *)calloc(mt * h, sizeof(float));
            float *g_ref = (float *)calloc(mt * h, sizeof(float));
            fill_f32(hx, mt * d, &rng, 0.8f);
            fill_dtype(wdt, hwb, h * d, &rng, 0.25f);
            fill_dtype(wdt, hwa, h * d, &rng, 0.25f);
            fill_f32(hdt, h, &rng, 0.5f);
            fill_f32(hal, h, &rng, 0.5f);

            float *bs[2] = {b_dev, b_ref};
            float *gs[2] = {g_dev, g_ref};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "rg g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "rg b");
                const size_t dx[2] = {mt, d}, dw[2] = {h, d}, dh1[1] = {h}, dh3[3] = {1U, 1U, h};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                tx.is_seq_dynamic = (mt > 1U);
                velri_tensor twb = velri_b_weight(b, 1U, wdt, 2U, dw);
                velri_tensor twa = velri_b_weight(b, 2U, wdt, 2U, dw);
                velri_tensor tdt =
                    cases[ci].params_3d ? velri_b_weight(b, 3U, VELRI_DTYPE_F32, 3U, dh3)
                                        : velri_b_weight(b, 3U, VELRI_DTYPE_F32, 1U, dh1);
                velri_tensor tal =
                    cases[ci].params_3d ? velri_b_weight(b, 4U, VELRI_DTYPE_F32, 3U, dh3)
                                        : velri_b_weight(b, 4U, VELRI_DTYPE_F32, 1U, dh1);
                velri_tensor tb = VELRI_TENSOR_NONE, tg = VELRI_TENSOR_NONE;
                CONF_CHECK(velri_region_recurrent_gate(b, tx, twb, twa, tdt, tal, &tb, &tg),
                           "emit RECURRENT_GATE");
                velri_tensor eb = conf_export_f32(b, gr, devs[pass], tb);
                velri_tensor eg = conf_export_f32(b, gr, devs[pass], tg);
                CONF_OK(velri_b_status(b), "rg b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, mt * d * sizeof(float));
                bind_add_weight(&bl, twb.storage_id, hwb, h * d * velri_dtype_bytes(wdt));
                bind_add_weight(&bl, twa.storage_id, hwa, h * d * velri_dtype_bytes(wdt));
                bind_add_weight(&bl, tdt.storage_id, hdt, h * sizeof(float));
                bind_add_weight(&bl, tal.storage_id, hal, h * sizeof(float));
                bind_add_io(&bl, eb.storage_id, bs[pass], mt * h * sizeof(float));
                bind_add_io(&bl, eg.storage_id, gs[pass], mt * h * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                velri_status rst =
                    run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps);
                velri_graph_destroy(gr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wdt != VELRI_DTYPE_F32) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "run RECURRENT_GATE");
                if (pass == 0) {
                    if (mt <= 8U) {
                        CONF_CHECK(reg_steps == (has_bit ? 1U : 0U),
                                   "decode RECURRENT_GATE matches mask");
                    } else {
                        CONF_CHECK(reg_steps == 0U, "prefill RECURRENT_GATE falls back");
                    }
                }
            }
            if (supported) {
                const float tol = (wdt == VELRI_DTYPE_F32) ? 2e-4f : 5e-3f;
                check_f32_close(b_dev, b_ref, at * h, tol, tol, "region_recurrent_gate_beta");
                check_f32_close(g_dev, g_ref, at * h, tol, tol, "region_recurrent_gate_g");
            }
            free(hx); free(hwb); free(hwa); free(hdt); free(hal);
            free(b_dev); free(b_ref); free(g_dev); free(g_ref);
        }
    }

    /* 4. VELRI_REGION_CONV1D_ACT (T=1 & T=16, F32 & BF16 weights, SILU & GELU_TANH, RMW state). */
    {
        uint64_t rng = 0x9401ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_CONV1D_ACT)) != 0U;
        const struct {
            size_t mt, at, ch;
            uint32_t k;
            velri_dtype wdt;
            velri_act_kind ak;
        } cases[] = {
            {1U,  1U,  64U, 4U, VELRI_DTYPE_F32,  VELRI_ACT_SILU},
            {1U,  1U,  64U, 4U, VELRI_DTYPE_BF16, VELRI_ACT_GELU_TANH},
            {16U, 11U, 64U, 4U, VELRI_DTYPE_F32,  VELRI_ACT_SILU},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at, ch = cases[ci].ch;
            const uint32_t k = cases[ci].k;
            const size_t hist = (size_t)(k - 1U);
            const velri_dtype wdt = cases[ci].wdt;
            float *hx = (float *)calloc(mt * ch, sizeof(float));
            void *hw = calloc(ch * k, velri_dtype_bytes(wdt));
            float *hs_init = (float *)calloc(ch * hist, sizeof(float));
            float *so_dev = (float *)calloc(ch * hist, sizeof(float));
            float *so_ref = (float *)calloc(ch * hist, sizeof(float));
            float *yo_dev = (float *)calloc(mt * ch, sizeof(float));
            float *yo_ref = (float *)calloc(mt * ch, sizeof(float));
            fill_f32(hx, mt * ch, &rng, 1.0f);
            fill_dtype(wdt, hw, ch * k, &rng, 0.5f);
            fill_f32(hs_init, ch * hist, &rng, 1.0f);

            float *sos[2] = {so_dev, so_ref};
            float *yos[2] = {yo_dev, yo_ref};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                memcpy(sos[pass], hs_init, ch * hist * sizeof(float));
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "ca g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "ca b");
                const size_t dx[2] = {mt, ch}, dw[2] = {ch, k}, ds[2] = {ch, hist};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                tx.is_seq_dynamic = (mt > 1U);
                velri_tensor tw = velri_b_weight(b, 1U, wdt, 2U, dw);
                velri_tensor tst = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, ds, 0U);
                velri_tensor ty =
                    velri_region_conv1d_act(b, tx, tw, tst, k, 1U, cases[ci].ak);
                velri_tensor ey = conf_export_f32(b, gr, devs[pass], ty);
                CONF_OK(velri_b_status(b), "ca b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, mt * ch * sizeof(float));
                bind_add_weight(&bl, tw.storage_id, hw, ch * k * velri_dtype_bytes(wdt));
                bind_add_state(&bl, tst.storage_id, sos[pass], ch * hist * sizeof(float));
                bind_add_io(&bl, ey.storage_id, yos[pass], mt * ch * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                velri_status rst =
                    run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps);
                velri_graph_destroy(gr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wdt != VELRI_DTYPE_F32) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "run CONV1D_ACT");
                CONF_CHECK(reg_steps == ((pass == 0 && has_bit) ? 1U : 0U),
                           "CONV1D_ACT lowering matches mask");
            }
            if (supported) {
                const float tol = (wdt == VELRI_DTYPE_F32) ? 1e-4f : 5e-3f;
                check_f32_close(yo_dev, yo_ref, at * ch, tol, tol, "region_conv1d_act_y");
                check_f32_close(so_dev, so_ref, ch * hist, 1e-6f, 1e-6f, "region_conv1d_act_state");
            }
            free(hx); free(hw); free(hs_init); free(so_dev); free(so_ref); free(yo_dev); free(yo_ref);
        }
    }

    /* 5. VELRI_REGION_GATED_RMSNORM (T=1 & T=16, D=128/256/37/320, inplace & out-of-place). */
    {
        uint64_t rng = 0x9501ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_GATED_RMSNORM)) != 0U;
        const struct {
            size_t mt, at, g, d;
            bool inplace_x, unit_off;
            velri_act_kind ak;
        } cases[] = {
            {1U,  1U,  32U, 128U, true,  false, VELRI_ACT_SILU},
            {16U, 11U, 8U,  256U, false, true,  VELRI_ACT_SIGMOID},
            {16U, 9U,  6U,  37U,  true,  false, VELRI_ACT_SILU},
            {4U,  3U,  4U,  320U, true,  false, VELRI_ACT_SILU},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at, g = cases[ci].g, d = cases[ci].d;
            const size_t gd = g * d;
            float *hx = (float *)calloc(mt * gd, sizeof(float));
            float *hz = (float *)calloc(mt * gd, sizeof(float));
            float *hw = (float *)calloc(d, sizeof(float));
            float *yo_dev = (float *)calloc(mt * gd, sizeof(float));
            float *yo_ref = (float *)calloc(mt * gd, sizeof(float));
            fill_f32(hx, mt * gd, &rng, 1.0f);
            fill_f32(hz, mt * gd, &rng, 1.2f);
            fill_f32(hw, d, &rng, 0.5f);
            float *yos[2] = {yo_dev, yo_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "grn g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "grn b");
                const size_t dx[2] = {mt, gd}, dw[1] = {d};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor tz = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                tx.is_seq_dynamic = (mt > 1U);
                tz.is_seq_dynamic = (mt > 1U);
                velri_tensor tw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dw);
                /* Copy tx to scratch when testing inplace_x so input buffer isn't mutated. */
                velri_tensor x_in = tx;
                if (cases[ci].inplace_x) {
                    x_in = velri_b_activation(b, tx, VELRI_ACT_IDENTITY);
                }
                const velri_gated_rmsnorm_params gp = {
                    .num_groups = (uint32_t)g, .eps = 1e-6f, .unit_offset = cases[ci].unit_off,
                    .act_kind = cases[ci].ak, .inplace_x = cases[ci].inplace_x,
                };
                velri_tensor ty = velri_region_gated_rmsnorm(b, x_in, tz, tw, &gp);
                velri_tensor ey = conf_export_f32(b, gr, devs[pass], ty);
                CONF_OK(velri_b_status(b), "grn b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, mt * gd * sizeof(float));
                bind_add_io(&bl, tz.storage_id, hz, mt * gd * sizeof(float));
                bind_add_weight(&bl, tw.storage_id, hw, d * sizeof(float));
                bind_add_io(&bl, ey.storage_id, yos[pass], mt * gd * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                CONF_OK(run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps),
                        "run GATED_RMSNORM");
                velri_graph_destroy(gr);
                CONF_CHECK(reg_steps == ((pass == 0 && has_bit) ? 1U : 0U),
                           "GATED_RMSNORM lowering matches mask");
            }
            check_f32_close(yo_dev, yo_ref, at * gd, 2e-4f, 2e-4f, "region_gated_rmsnorm");
            free(hx); free(hz); free(hw); free(yo_dev); free(yo_ref);
        }
    }

    /* 6. Strided 3D VELRI_REGION_GATED_ACT (zero-copy subviews [T, R, 2*M] -> [T, R, M]). */
    {
        uint64_t rng = 0x9601ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_GATED_ACT)) != 0U;
        const struct {
            size_t mt, at, r, m;
            velri_act_kind ak;
            float clamp;
        } cases[] = {
            {1U,  1U,  8U, 64U, VELRI_ACT_SILU,      0.0f},
            {16U, 11U, 8U, 64U, VELRI_ACT_SILU,      0.0f},
            {16U, 9U,  4U, 37U, VELRI_ACT_GELU_TANH, 3.0f},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at, r = cases[ci].r, m = cases[ci].m;
            float *hgu = (float *)calloc(mt * r * 2U * m, sizeof(float));
            float *yo_dev = (float *)calloc(mt * r * m, sizeof(float));
            float *yo_ref = (float *)calloc(mt * r * m, sizeof(float));
            fill_f32(hgu, mt * r * 2U * m, &rng, 2.0f);
            float *yos[2] = {yo_dev, yo_ref};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "s3d g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "s3d b");
                const size_t dgu[3] = {mt, r, 2U * m};
                velri_tensor tgu = velri_b_input(b, VELRI_DTYPE_F32, 3U, dgu);
                tgu.is_seq_dynamic = (mt > 1U);
                velri_tensor gs = velri_b_subview_3d_cols(b, tgu, 0U, m);
                velri_tensor us = velri_b_subview_3d_cols(b, tgu, m, m);
                const velri_gated_act_params gp = {
                    .act_kind = cases[ci].ak, .clamp_limit = cases[ci].clamp,
                    .inplace_gate = false, .quantize_out = false,
                };
                velri_tensor ty = velri_region_gated_act(b, gs, us, &gp, nullptr, nullptr);
                velri_tensor ey = conf_export_f32(b, gr, devs[pass], ty);
                CONF_OK(velri_b_status(b), "s3d b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tgu.storage_id, hgu, mt * r * 2U * m * sizeof(float));
                bind_add_io(&bl, ey.storage_id, yos[pass], mt * r * m * sizeof(float));
                velri_step_params stp = {.has_seq_len = (mt > 1U), .seq_len_override = at};
                uint32_t reg_steps = 0U;
                CONF_OK(run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps),
                        "run strided 3D GATED_ACT");
                velri_graph_destroy(gr);
                CONF_CHECK(reg_steps == ((pass == 0 && has_bit) ? 1U : 0U),
                           "strided 3D GATED_ACT lowering matches mask");
            }
            check_f32_close(yo_dev, yo_ref, at * r * m, 2e-4f, 2e-4f, "region_gated_act_strided3d");
            free(hgu); free(yo_dev); free(yo_ref);
        }
    }

    /* 7. Combined T=1 Persistent Decode Capture test (ALL 6 regions + 0 B allocs + replay >= 1). */
    {
        uint64_t rng = 0x9701ULL;
        const size_t G = 4U, D = 64U, GD = G * D, R = 32U, H = 8U, K = 4U, HIST = 3U;
        float *h_res_init = (float *)calloc(GD, sizeof(float));
        float *h_nw = (float *)calloc(GD, sizeof(float));
        float *h_wd = (float *)calloc(R * GD, sizeof(float));
        float *h_wu = (float *)calloc(GD * R, sizeof(float));
        float *h_wi = (float *)calloc(G * GD, sizeof(float));
        float *h_wb = (float *)calloc(H * D, sizeof(float));
        float *h_wa = (float *)calloc(H * D, sizeof(float));
        float *h_dt = (float *)calloc(H, sizeof(float));
        float *h_al = (float *)calloc(H, sizeof(float));
        float *h_cw = (float *)calloc(D * K, sizeof(float));
        float *h_cs_init = (float *)calloc(D * HIST, sizeof(float));
        float *h_gnw = (float *)calloc(D / H, sizeof(float));
        float *h_gu = (float *)calloc(2U * 4U * D, sizeof(float));
        fill_f32(h_res_init, GD, &rng, 0.7f);
        fill_f32(h_nw, GD, &rng, 0.3f);
        fill_f32(h_wd, R * GD, &rng, 0.15f);
        fill_f32(h_wu, GD * R, &rng, 0.15f);
        fill_f32(h_wi, G * GD, &rng, 0.15f);
        fill_f32(h_wb, H * D, &rng, 0.2f);
        fill_f32(h_wa, H * D, &rng, 0.2f);
        fill_f32(h_dt, H, &rng, 0.3f);
        fill_f32(h_al, H, &rng, 0.3f);
        fill_f32(h_cw, D * K, &rng, 0.3f);
        fill_f32(h_cs_init, D * HIST, &rng, 0.5f);
        fill_f32(h_gnw, D / H, &rng, 0.4f);
        fill_f32(h_gu, 2U * 4U * D, &rng, 1.0f);

        float *out_res[2] = {(float *)calloc(GD, sizeof(float)), (float *)calloc(GD, sizeof(float))};
        float *out_b[2] = {(float *)calloc(H, sizeof(float)), (float *)calloc(H, sizeof(float))};
        float *out_g[2] = {(float *)calloc(H, sizeof(float)), (float *)calloc(H, sizeof(float))};
        float *out_mid[2] = {(float *)calloc(4U * D, sizeof(float)),
                             (float *)calloc(4U * D, sizeof(float))};
        float *out_cs[2] = {(float *)calloc(D * HIST, sizeof(float)),
                            (float *)calloc(D * HIST, sizeof(float))};

        for (int pass = 0; pass < 2; ++pass) {
            memcpy(out_res[pass], h_res_init, GD * sizeof(float));
            memcpy(out_cs[pass], h_cs_init, D * HIST * sizeof(float));
            velri_graph *gr = nullptr;
            CONF_OK(velri_graph_create(&gr), "cap6 g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "cap6 b");
            const size_t dr[2] = {1U, GD}, dnw[1] = {GD}, dwd[2] = {R, GD}, dwu[2] = {GD, R},
                         dwi[2] = {G, GD}, dwg[2] = {H, D}, dh[1] = {H}, dcw[2] = {D, K},
                         dcs[2] = {D, HIST}, dgnw[1] = {D / H}, dgu[3] = {1U, 4U, 2U * D};
            velri_tensor tres = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, dr, 0U);
            velri_tensor tcs = velri_b_state_ex(b, 101U, VELRI_DTYPE_F32, 2U, dcs, 0U);
            velri_tensor tgu = velri_b_input(b, VELRI_DTYPE_F32, 3U, dgu);
            velri_tensor tnw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dnw);
            velri_tensor twd = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dwd);
            velri_tensor twu = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 2U, dwu);
            velri_tensor twi = velri_b_weight(b, 4U, VELRI_DTYPE_F32, 2U, dwi);
            velri_tensor twb = velri_b_weight(b, 5U, VELRI_DTYPE_F32, 2U, dwg);
            velri_tensor twa = velri_b_weight(b, 6U, VELRI_DTYPE_F32, 2U, dwg);
            velri_tensor tdt = velri_b_weight(b, 7U, VELRI_DTYPE_F32, 1U, dh);
            velri_tensor tal = velri_b_weight(b, 8U, VELRI_DTYPE_F32, 1U, dh);
            velri_tensor tcw = velri_b_weight(b, 9U, VELRI_DTYPE_F32, 2U, dcw);
            velri_tensor tgnw = velri_b_weight(b, 10U, VELRI_DTYPE_F32, 1U, dgnw);

            velri_tensor tinj = VELRI_TENSOR_NONE;
            const velri_stream_mix_params smp = {
                .num_streams = (uint32_t)G, .eps = 1e-6f, .unit_offset = true,
                .down_scale = 0.25f, .inject_in_scale = 0.25f, .inject_out_scale = 2.0f,
                .has_inject = true,
            };
            velri_tensor mixed = velri_region_stream_mix(b, tres, tnw, twd, twu, twi, &smp, &tinj);
            velri_tensor tbeta = VELRI_TENSOR_NONE, tg = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_region_recurrent_gate(b, mixed, twb, twa, tdt, tal, &tbeta, &tg),
                       "cap6 rg");
            velri_tensor tconv =
                velri_region_conv1d_act(b, mixed, tcw, tcs, (uint32_t)K, 1U, VELRI_ACT_SILU);
            const velri_gated_rmsnorm_params grp = {
                .num_groups = (uint32_t)H, .eps = 1e-6f, .unit_offset = false,
                .act_kind = VELRI_ACT_SILU, .inplace_x = false,
            };
            velri_tensor tgn = velri_region_gated_rmsnorm(b, tconv, mixed, tgnw, &grp);
            (void)velri_region_stream_combine(b, tres, tgn, tinj, (uint32_t)G);
            velri_tensor gs = velri_b_subview_3d_cols(b, tgu, 0U, D);
            velri_tensor us = velri_b_subview_3d_cols(b, tgu, D, D);
            const velri_gated_act_params gap = {
                .act_kind = VELRI_ACT_SILU, .clamp_limit = 0.0f,
                .inplace_gate = false, .quantize_out = false,
            };
            velri_tensor tmid = velri_region_gated_act(b, gs, us, &gap, nullptr, nullptr);
            velri_tensor eb = conf_export_f32(b, gr, devs[pass], tbeta);
            velri_tensor eg = conf_export_f32(b, gr, devs[pass], tg);
            velri_tensor em = conf_export_f32(b, gr, devs[pass], tmid);
            CONF_OK(velri_b_status(b), "cap6 b st");
            velri_b_destroy(b);

            velri_plan *pl = nullptr;
            CONF_OK(velri_plan_prepare(ctx, gr, nullptr, &pl), "cap6 prep");
            if (pass == 0 &&
                (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_STREAM_MIX)) != 0U) {
                CONF_CHECK(velri_plan_region_step_count(pl) == 6U,
                           "cap6 plan lowers all 6 canonical regions");
            }
            CONF_OK(velri_plan_bind_weight_host(pl, tnw.storage_id, h_nw, GD * sizeof(float)), "bw1");
            CONF_OK(velri_plan_bind_weight_host(pl, twd.storage_id, h_wd, R * GD * sizeof(float)), "bw2");
            CONF_OK(velri_plan_bind_weight_host(pl, twu.storage_id, h_wu, GD * R * sizeof(float)), "bw3");
            CONF_OK(velri_plan_bind_weight_host(pl, twi.storage_id, h_wi, G * GD * sizeof(float)), "bw4");
            CONF_OK(velri_plan_bind_weight_host(pl, twb.storage_id, h_wb, H * D * sizeof(float)), "bw5");
            CONF_OK(velri_plan_bind_weight_host(pl, twa.storage_id, h_wa, H * D * sizeof(float)), "bw6");
            CONF_OK(velri_plan_bind_weight_host(pl, tdt.storage_id, h_dt, H * sizeof(float)), "bw7");
            CONF_OK(velri_plan_bind_weight_host(pl, tal.storage_id, h_al, H * sizeof(float)), "bw8");
            CONF_OK(velri_plan_bind_weight_host(pl, tcw.storage_id, h_cw, D * K * sizeof(float)), "bw9");
            CONF_OK(velri_plan_bind_weight_host(pl, tgnw.storage_id, h_gnw, (D / H) * sizeof(float)), "bw10");

            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "cap6 slot");
            CONF_OK(velri_slot_bind_host(sl, tres.storage_id, out_res[pass], GD * sizeof(float)), "bs1");
            CONF_OK(velri_slot_bind_host(sl, tcs.storage_id, out_cs[pass], D * HIST * sizeof(float)), "bs2");
            CONF_OK(velri_slot_bind_host(sl, tgu.storage_id, h_gu, 2U * 4U * D * sizeof(float)), "bi1");
            CONF_OK(velri_slot_bind_host(sl, eb.storage_id, out_b[pass], H * sizeof(float)), "bo1");
            CONF_OK(velri_slot_bind_host(sl, eg.storage_id, out_g[pass], H * sizeof(float)), "bo2");
            CONF_OK(velri_slot_bind_host(sl, em.storage_id, out_mid[pass], 4U * D * sizeof(float)), "bo3");
            for (int step = 0; step < 3; ++step) {
                CONF_OK(velri_slot_run(sl, nullptr, nullptr), "cap6 run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "cap6 0 B hot-path allocs");
                if (pass == 0 && caps->max_readback_bytes > 0U) {
                    CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                               "cap6 replays persistent captured graph");
                }
            }
            CONF_OK(velri_slot_sync_state_to_host(sl, tres.storage_id), "cap6 sync res");
            CONF_OK(velri_slot_sync_state_to_host(sl, tcs.storage_id), "cap6 sync cs");
            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(gr);
        }
        check_f32_close(out_res[0], out_res[1], GD, 5e-4f, 5e-4f, "cap6_res");
        check_f32_close(out_b[0], out_b[1], H, 2e-4f, 2e-4f, "cap6_beta");
        check_f32_close(out_g[0], out_g[1], H, 5e-4f, 5e-4f, "cap6_g");
        check_f32_close(out_mid[0], out_mid[1], 4U * D, 2e-4f, 2e-4f, "cap6_mid");
        check_f32_close(out_cs[0], out_cs[1], D * HIST, 2e-4f, 2e-4f, "cap6_conv_state");
        free(h_res_init); free(h_nw); free(h_wd); free(h_wu); free(h_wi);
        free(h_wb); free(h_wa); free(h_dt); free(h_al); free(h_cw); free(h_cs_init);
        free(h_gnw); free(h_gu);
        free(out_res[0]); free(out_res[1]); free(out_b[0]); free(out_b[1]);
        free(out_g[0]); free(out_g[1]); free(out_mid[0]); free(out_mid[1]);
        free(out_cs[0]); free(out_cs[1]);
    }

    /* 8. Full-row Ortho FWHT (p2 = 32..4096 forward & inverse) covering 2-pass register butterfly. */
    if (dev != ref_dev) {
        uint64_t rng = 0x9801ULL;
        const size_t sizes[] = {32U, 64U, 128U, 256U, 512U, 1024U, 2048U, 4096U};
        for (size_t si = 0U; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
            const size_t D = sizes[si];
            const size_t R = 2U;
            float *hx = (float *)calloc(R * D, sizeof(float));
            float *hsuh = (float *)calloc(D, sizeof(float));
            float *yd = (float *)calloc(R * D, sizeof(float));
            float *yr = (float *)calloc(R * D, sizeof(float));
            double *tmp = (double *)calloc(D, sizeof(double));
            fill_f32(hx, R * D, &rng, 1.0f);
            for (size_t i = 0U; i < D; ++i) hsuh[i] = ((conf_rng_next(&rng) & 1U) == 0U) ? 1.0f : -1.0f;
            const double inv_sqrt = 1.0 / sqrt((double)D);
            for (int inv = 0; inv < 2; ++inv) {
                /* Exact FP64 reference: fwd = H_D(suh * x) / sqrt(D), inv = suh * (H_D(x) / sqrt(D)). */
                for (size_t r = 0U; r < R; ++r) {
                    for (size_t i = 0U; i < D; ++i) {
                        double v = (double)hx[r * D + i];
                        if (!inv) v *= (double)hsuh[i];
                        tmp[i] = v;
                    }
                    for (size_t h = 1U; h < D; h <<= 1U) {
                        for (size_t i = 0U; i < D; i += (h << 1U)) {
                            for (size_t j = 0U; j < h; ++j) {
                                double a = tmp[i + j];
                                double b = tmp[i + j + h];
                                tmp[i + j] = a + b;
                                tmp[i + j + h] = a - b;
                            }
                        }
                    }
                    for (size_t i = 0U; i < D; ++i) {
                        double v = tmp[i] * inv_sqrt;
                        if (inv) v *= (double)hsuh[i];
                        yr[r * D + i] = (float)v;
                    }
                }
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "ortho g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, dev, dev, &b), "ortho b");
                const size_t dx[2] = {R, D}, ds[1] = {D};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor tsuh = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, ds);
                velri_tensor ty = velri_b_fwht(b, tx, tsuh, 0U, D, inv != 0);
                velri_tensor ey = conf_export_f32(b, gr, dev, ty);
                CONF_OK(velri_b_status(b), "ortho b st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, R * D * sizeof(float));
                bind_add_weight(&bl, tsuh.storage_id, hsuh, D * sizeof(float));
                bind_add_io(&bl, ey.storage_id, yd, R * D * sizeof(float));
                CONF_OK(run_graph_once(ctx, gr, &bl, nullptr, nullptr, dev), "ortho run");
                velri_graph_destroy(gr);
                check_f32_close(yd, yr, R * D, 5e-4f, 5e-4f, "ortho_fwht_2pass");
            }
            free(hx); free(hsuh); free(yd); free(yr); free(tmp);
        }
    }
}

static void run_conformance_for_device(velri_context *ctx, velri_device_id dev,
                                       velri_device_id ref_dev) {
    velri_device_caps caps;
    CONF_OK(velri_context_device_caps(ctx, dev, &caps), "device_caps");
    printf("  Testing backend '%s' (%s, tier=T%u, regions=0x%x)...\n", caps.backend_name,
           caps.device_name, (unsigned)caps.tier, caps.supported_regions_mask);

    CONF_CHECK(check_tier_caps(ctx, dev, &caps, true), "tier caps match query_region");
    test_matop_linear(ctx, dev, ref_dev);
    test_matop_bmm(ctx, dev, ref_dev);
    test_matop_norms_rope(ctx, dev, ref_dev);
    test_matop_elem_softmax_mask_fwht_quant(ctx, dev, ref_dev);
    test_matop_gather_slice(ctx, dev, ref_dev);
    test_matop_conv1d_conformance(ctx, dev, ref_dev);
    test_matop_delta_rule_conformance(ctx, dev, ref_dev);
    test_matop_topk_conformance(ctx, dev, ref_dev);
    test_matop_indexed_linear_conformance(ctx, dev, ref_dev);
    test_matop_axis_op_conformance(ctx, dev, ref_dev);
    test_sparse_mask_and_sdpa_conformance(ctx, dev, ref_dev);
    test_strided_kv_and_copy_conformance(ctx, dev, ref_dev);
    test_region_sdpa_conformance(ctx, dev, ref_dev, &caps);
    test_region_add_rmsnorm_conformance(ctx, dev, ref_dev, &caps);
    test_region_norm_quant_conformance(ctx, dev, ref_dev, &caps);
    test_region_gated_act_conformance(ctx, dev, ref_dev, &caps);
    test_region_multi_linear_conformance(ctx, dev, ref_dev, &caps);
    test_region_rope_qk_conformance(ctx, dev, ref_dev, &caps);
    test_region_qkv_proj_conformance(ctx, dev, ref_dev, &caps);
    test_region_gated_mlp_conformance(ctx, dev, ref_dev, &caps);
    test_region_linear_residual_conformance(ctx, dev, ref_dev, &caps);
    test_new_canonical_regions_conformance(ctx, dev, ref_dev, &caps);
    printf("  [PASS] Conformance passed for '%s' (tier=T%u).\n", caps.backend_name,
           (unsigned)caps.tier);
}

int main(void) {
    printf("=== Velri-lib Parameterized Backend Conformance Suite ===\n");
    velri_context *ctx = nullptr;
    CONF_OK(velri_context_create(nullptr, &ctx), "context_create");
    CONF_OK(velri_context_register_backend(ctx, velri_minimal_matops_backend_vtable()),
            "register minimal_matops");

    velri_device_id ref_dev = 0U;
    CONF_OK(velri_context_find_device(ctx, "minimal_matops", 0U, &ref_dev), "find minimal_matops");

    uint32_t ndevs = velri_context_device_count(ctx);
    CONF_CHECK(ndevs >= 1U, "at least minimal_matops device present");
    for (uint32_t d = 0U; d < ndevs; ++d) {
        run_conformance_for_device(ctx, (velri_device_id)d, ref_dev);
    }

    test_lying_t0_claims_t2_fails();
    printf("  [PASS] Negative check: T0 backend falsely claiming T2 rejected by check_tier_caps.\n");
    velri_context_destroy(ctx);
    printf("=== All Backend Conformance Tests PASSED (%u device(s)) ===\n", ndevs);
    return 0;
}
