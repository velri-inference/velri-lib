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
 * pure-15-MatOps T0 reference (`minimal_matops_backend.c`) across:
 *   - All 15 pure MatOps (`LINEAR`, `BATCHED_MATMUL`, `RMSNORM`, `LAYERNORM`, `ROPE`,
 *     `ACTIVATION`, `SOFTMAX`, `MASK`, `VEC_AXPBY`, `VEC_MUL`, `FWHT`, `QUANTIZE_ROW`,
 *     `GATHER`, `SLICE_READ`, `SLICE_WRITE`)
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
    static_assert(VELRI_REGION_KIND_COUNT == 9, "Update canonical region list for new region kinds");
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

/* ---- 2. Pure 15 MatOps Conformance ---- */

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
    /* ACTIVATION (all 6 kinds, non-multiple-of-4 count=39) */
    const velri_act_kind acts[6] = {
        VELRI_ACT_SILU, VELRI_ACT_GELU_TANH, VELRI_ACT_GELU_EXACT,
        VELRI_ACT_RELU, VELRI_ACT_RELU2,     VELRI_ACT_IDENTITY,
    };
    for (size_t ai = 0U; ai < 6U; ++ai) {
        enum { R = 3, C = 13 };
        float hx[R * C], y_dev[R * C] = {0}, y_ref[R * C] = {0};
        fill_f32(hx, R * C, &rng, 2.5f);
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
    test_region_sdpa_conformance(ctx, dev, ref_dev, &caps);
    test_region_add_rmsnorm_conformance(ctx, dev, ref_dev, &caps);
    test_region_norm_quant_conformance(ctx, dev, ref_dev, &caps);
    test_region_gated_act_conformance(ctx, dev, ref_dev, &caps);
    test_region_multi_linear_conformance(ctx, dev, ref_dev, &caps);
    test_region_rope_qk_conformance(ctx, dev, ref_dev, &caps);
    test_region_qkv_proj_conformance(ctx, dev, ref_dev, &caps);
    test_region_gated_mlp_conformance(ctx, dev, ref_dev, &caps);
    test_region_linear_residual_conformance(ctx, dev, ref_dev, &caps);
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
