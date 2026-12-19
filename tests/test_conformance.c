#include "core/minimal_matops_backend.h"
#include "reference.h"
#include "velri_lib/backend_util.h"
#include "velri_lib/velri_lib.h"

#include <math.h>
#include <stdatomic.h>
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

#if defined(VELRI_TEST_WRAP_ALLOC)
/* Independent of the backend's device allocation counter. Tests run serially,
 * but velri_slot_run may dispatch work to any number of pool threads. */
static atomic_bool watch_allocs;
static atomic_uint alloc_calls;

#define WATCH_ALLOC(ret, name, params, args)                                                      \
    ret __real_##name params;                                                                     \
    ret __wrap_##name params {                                                                    \
        if (atomic_load(&watch_allocs)) atomic_fetch_add(&alloc_calls, 1U);                        \
        return __real_##name args;                                                                \
    }
WATCH_ALLOC(void *, malloc, (size_t n), (n))
WATCH_ALLOC(void *, calloc, (size_t n, size_t size), (n, size))
WATCH_ALLOC(void *, realloc, (void *p, size_t n), (p, n))
WATCH_ALLOC(void *, aligned_alloc, (size_t align, size_t n), (align, n))
WATCH_ALLOC(int, posix_memalign, (void **p, size_t align, size_t n), (p, align, n))
#undef WATCH_ALLOC
#endif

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
    bool check_no_allocs;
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
#if defined(VELRI_TEST_WRAP_ALLOC)
    atomic_store(&alloc_calls, 0U);
    atomic_store(&watch_allocs, bl->check_no_allocs);
#endif
    st = velri_slot_run(slot, sp, nullptr);
#if defined(VELRI_TEST_WRAP_ALLOC)
    atomic_store(&watch_allocs, false);
    CONF_CHECK(atomic_load(&alloc_calls) == 0U, "unexpected heap allocation during slot_run");
#endif
    if (bl->check_no_allocs) {
        CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "unexpected device allocation");
    }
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
    case VELRI_REGION_SPARSE_INDEX_TOPK: {
        const size_t dq[2] = {1U, 64U}, dk[3] = {16U, 1U, 16U};
        velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
        velri_tensor kp = velri_b_state_ex(b, 1U, VELRI_DTYPE_F32, 3U, dk, 0U);
        const velri_sparse_index_topk_params sp = {
            .n_heads = 4U, .head_dim = 16U, .k = 4U, .kv_block_div = 4U,
            .max_ctx = 64U, .scale = 0.25f, .out_scale = 1.0f, .kv_causal = true,
        };
        velri_tensor out_i = VELRI_TENSOR_NONE, out_v = VELRI_TENSOR_NONE;
        CONF_CHECK(velri_region_sparse_index_topk(b, q, kp, &sp, &out_i, &out_v),
                   "canon SPARSE_INDEX_TOPK");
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
    static_assert(VELRI_REGION_KIND_COUNT == 15, "Update canonical region list for new region kinds");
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
        VELRI_REGION_SPARSE_INDEX_TOPK,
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

    /* RMSNORM 3D strided (padded head stride & padded token stride on both X and Y + sentinel) */
    {
        typedef struct {
            size_t max_t, act_t, nh, d;
            size_t x_hs, x_ts;
            size_t y_hs, y_ts;
        } rms3d_strided_case;
        const rms3d_strided_case cases[] = {
            {.max_t = 5U, .act_t = 3U, .nh = 4U, .d = 13U, .x_hs = 19U, .x_ts = 91U,
             .y_hs = 21U, .y_ts = 97U},
            {.max_t = 4U, .act_t = 2U, .nh = 3U, .d = 16U, .x_hs = 24U, .x_ts = 88U,
             .y_hs = 20U, .y_ts = 76U},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const rms3d_strided_case sc = cases[ci];
            const size_t x_elems = sc.max_t * sc.x_ts;
            const size_t y_elems = sc.max_t * sc.y_ts;
            float *hx = calloc(x_elems, sizeof(float));
            float *hw = calloc(sc.d, sizeof(float));
            float *y_dev = calloc(y_elems, sizeof(float));
            float *y_ref = calloc(y_elems, sizeof(float));
            CONF_CHECK(hx && hw && y_dev && y_ref, "rms3d_strided alloc");
            fill_f32_const(hx, x_elems, 1e5f);
            for (size_t t = 0U; t < sc.max_t; ++t) {
                for (size_t h = 0U; h < sc.nh; ++h) {
                    fill_f32(hx + t * sc.x_ts + h * sc.x_hs, sc.d, &rng, 1.5f);
                }
            }
            fill_f32(hw, sc.d, &rng, 0.8f);
            for (int uoff = 0; uoff < 2; ++uoff) {
                fill_f32_const(y_dev, y_elems, k_conf_f32_sentinel);
                fill_f32_const(y_ref, y_elems, k_conf_f32_sentinel);
                velri_device_id devs[2] = {dev, ref_dev};
                float *outs[2] = {y_dev, y_ref};
                for (int pass = 0; pass < 2; ++pass) {
                    velri_graph *g = nullptr;
                    CONF_OK(velri_graph_create(&g), "rms3d_strided g");
                    velri_storage_id sx =
                        add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, x_elems, devs[pass]);
                    velri_storage_id sw =
                        add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, sc.d, devs[pass]);
                    velri_storage_id sy =
                        add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, y_elems, devs[pass]);
                    const size_t d1[1] = {sc.d};
                    velri_tensor_view vx = {
                        .storage_id = sx,
                        .dtype = VELRI_DTYPE_F32,
                        .rank = 3U,
                        .dims = {sc.max_t, sc.nh, sc.d},
                        .strides = {sc.x_ts, sc.x_hs, 1U},
                        .byte_offset = 0U,
                    };
                    velri_tensor_view vy = {
                        .storage_id = sy,
                        .dtype = VELRI_DTYPE_F32,
                        .rank = 3U,
                        .dims = {sc.max_t, sc.nh, sc.d},
                        .strides = {sc.y_ts, sc.y_hs, 1U},
                        .byte_offset = 0U,
                    };
                    velri_view_id vix = VELRI_INVALID_ID, viy = VELRI_INVALID_ID;
                    CONF_OK(velri_graph_add_view(g, &vx, &vix), "add vx strided");
                    CONF_OK(velri_graph_add_view(g, &vy, &viy), "add vy strided");
                    velri_op_desc op = {
                        .kind = VELRI_OP_RMSNORM,
                        .num_inputs = 2U,
                        .num_outputs = 1U,
                        .inputs = {vix, add_view(g, sw, VELRI_DTYPE_F32, 1U, d1)},
                        .outputs = {viy},
                        .dynamic_seq = true,
                        .attr.rmsnorm = {.eps = 1e-5f, .unit_offset = (uoff != 0)},
                    };
                    CONF_OK(velri_graph_add_op(g, &op, devs[pass], nullptr), "add rms3d_strided");
                    conf_bind_list bl = {0};
                    bind_add_io(&bl, sx, hx, x_elems * sizeof(float));
                    bind_add_weight(&bl, sw, hw, sc.d * sizeof(float));
                    bind_add_state(&bl, sy, outs[pass], y_elems * sizeof(float));
                    velri_step_params sp = {.has_seq_len = true, .seq_len_override = sc.act_t};
                    CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run rms3d_strided");
                    velri_graph_destroy(g);
                }
                for (size_t t = 0U; t < sc.max_t; ++t) {
                    for (size_t off = 0U; off < sc.y_ts; ++off) {
                        const size_t idx = t * sc.y_ts + off;
                        const size_t h = off / sc.y_hs;
                        const size_t c = off % sc.y_hs;
                        if (t < sc.act_t && h < sc.nh && c < sc.d) {
                            check_f32_close(&y_dev[idx], &y_ref[idx], 1U, 1e-4f, 1e-4f,
                                            "rmsnorm_3d_strided_active");
                        } else {
                            check_f32_exact_const(y_dev, idx, idx + 1U, k_conf_f32_sentinel,
                                                  "rmsnorm_3d_strided_pad_untouched");
                        }
                    }
                }
            }
            free(hx);
            free(hw);
            free(y_dev);
            free(y_ref);
        }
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

/* On-the-fly frequencies at a 1M position, with a shift and attention factor. */
static void test_rope_freq(velri_context *ctx, velri_device_id dev, velri_dtype dt,
                           uint32_t rd, bool check_no_allocs) {
    enum { T = 3, NH = 4, MAX_HD = 772 };
    CONF_CHECK(rd <= MAX_HD - 4U, "rope test buffer size");
    const uint32_t RD = rd, HR = RD / 2U, HD = RD + 4U;
    const size_t n = T * NH * HD, bytes = n * velri_dtype_bytes(dt);
    const bool bf16 = dt == VELRI_DTYPE_BF16;
    uint64_t rng = 0x3002ULL;
    for (int m = 0; m < 2; ++m) {
        const size_t base_pos = 1048500U;
        const double pos_shift = 3.0;
        const double attn_factor = 1.07;
        const double two_pi = 6.283185307179586476925286766559;
        float hx[T * NH * MAX_HD], hfreqs[MAX_HD], hmeta[2] = {(float)attn_factor, (float)pos_shift};
        float y_dev[T * NH * MAX_HD] = {0}, y_ref[T * NH * MAX_HD];
        velri_bf16 bx[T * NH * MAX_HD], by[T * NH * MAX_HD] = {0};
        fill_f32(hx, n, &rng, 1.0f);
        if (bf16) {
            for (size_t i = 0; i < n; ++i) {
                bx[i] = velri_f32_to_bf16_scalar(hx[i]);
                hx[i] = velri_bf16_to_f32_scalar(bx[i]);
            }
        }
        for (size_t j = 0U; j < HR; ++j) {
            const double inv_freq = 1.0 / pow(1000000.0, (double)(2U * j) / (double)RD);
            const double turns = inv_freq / two_pi;
            const float tf = (float)turns;
            uint32_t bits = 0U;
            memcpy(&bits, &tf, sizeof(bits));
            bits &= 0xFFFFF000U;
            float hi = 0.0f;
            memcpy(&hi, &bits, sizeof(hi));
            const float lo = (float)(turns - (double)hi);
            hfreqs[j] = hi;
            hfreqs[HR + j] = lo;
        }
        /* Direct FP64 reference at pos = max(0, 1,048,500 + t - pos_shift) */
        for (size_t t = 0U; t < T; ++t) {
            const double p = (double)(base_pos + t) - pos_shift;
            for (size_t h = 0U; h < NH; ++h) {
                const float *xi = hx + (t * NH + h) * HD;
                float *yi = y_ref + (t * NH + h) * HD;
                for (size_t d = 0U; d < HD; ++d) yi[d] = xi[d];
                for (size_t j = 0U; j < HR; ++j) {
                    const double inv_freq = 1.0 / pow(1000000.0, (double)(2U * j) / (double)RD);
                    const double ang = p * inv_freq;
                    const double c = cos(ang) * attn_factor;
                    const double s = sin(ang) * attn_factor;
                    const size_t i0 = (m == 0) ? j : (2U * j);
                    const size_t i1 = (m == 0) ? (j + HR) : (2U * j + 1U);
                    yi[i0] = (float)((double)xi[i0] * c - (double)xi[i1] * s);
                    yi[i1] = (float)((double)xi[i0] * s + (double)xi[i1] * c);
                }
            }
        }
        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "rope freq g");
        velri_storage_id sx = add_storage(g, VELRI_STORAGE_INPUT, dt, n, dev);
        velri_storage_id sf = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 2U * HR, dev);
        velri_storage_id sm = add_storage(g, VELRI_STORAGE_WEIGHT, VELRI_DTYPE_F32, 2U, dev);
        velri_storage_id sy = add_storage(g, VELRI_STORAGE_OUTPUT, dt, n, dev);
        const size_t dx[3] = {T, NH, HD}, df[2] = {2U, HR}, dm[2] = {1U, 2U};
        velri_op_desc op = {
            .kind = VELRI_OP_ROPE, .num_inputs = 3U, .num_outputs = 1U,
            .inputs = {add_view(g, sx, dt, 3U, dx),
                       add_view(g, sf, VELRI_DTYPE_F32, 2U, df),
                       add_view(g, sm, VELRI_DTYPE_F32, 2U, dm)},
            .outputs = {add_view(g, sy, dt, 3U, dx)},
            .attr.rope = {.rotary_dim = RD, .pos_offset = 0U,
                          .mode = (m == 0) ? VELRI_ROPE_HALF : VELRI_ROPE_INTERLEAVED,
                          .freq_mode = true},
        };
        CONF_OK(velri_graph_add_op(g, &op, dev, nullptr), "add rope freq");
        conf_bind_list bl = {.check_no_allocs = check_no_allocs};
        bind_add_io(&bl, sx, bf16 ? (void *)bx : (void *)hx, bytes);
        bind_add_weight(&bl, sf, hfreqs, RD * sizeof(float));
        bind_add_weight(&bl, sm, hmeta, sizeof(hmeta));
        bind_add_io(&bl, sy, bf16 ? (void *)by : (void *)y_dev, bytes);
        velri_step_params sp = {.has_pos_offset = true, .pos_offset_override = base_pos};
        CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "run rope freq");
        velri_graph_destroy(g);
        if (bf16) {
            for (size_t i = 0; i < n; ++i) y_dev[i] = velri_bf16_to_f32_scalar(by[i]);
        }
        check_f32_close(y_dev, y_ref, n, 1e-4f, bf16 ? 4e-3f : 1e-4f,
                        m == 0 ? "rope_freq_1m_half" : "rope_freq_1m_interleaved");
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
        const float tol = cases[ci].pos_g ? 2e-3f : 1e-3f;
        char lbl_y[48], lbl_s[48];
        snprintf(lbl_y, sizeof(lbl_y), "delta_rule_y[c%zu]", ci);
        snprintf(lbl_s, sizeof(lbl_s), "delta_rule_state[c%zu]", ci);
        check_f32_close(y_dev, y_ref, (size_t)T * v_dim, tol, tol, lbl_y);
        check_f32_close(st_dev, st_ref, st_elems, tol, tol, lbl_s);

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

    /* Sparse SDPA D=64/D=256 T=20: dense-regime FA2 routing (kv_pos+T <= budget) vs sparse boundary. */
    const struct {
        velri_dtype kv_dt;
        uint32_t kv_pos, act_t, dk;
    } fa2_scases[] = {
        {VELRI_DTYPE_F32, 0U, 20U, 64U},
        {VELRI_DTYPE_F16, 0U, 20U, 64U},
        {VELRI_DTYPE_F32, 8U, 20U, 64U},
        {VELRI_DTYPE_F16, 8U, 20U, 64U},
        {VELRI_DTYPE_F32, 0U, 20U, 256U},
        {VELRI_DTYPE_F32, 8U, 20U, 256U},
    };
    for (size_t ci = 0U; ci < sizeof(fa2_scases) / sizeof(fa2_scases[0]); ++ci) {
        enum { MAX_T = 20, NH = 4, NKVH = 2, CAP = 32, K_BLK = 6, BLK = 4 };
        const uint32_t DK = fa2_scases[ci].dk;
        const velri_dtype kv_dt = fa2_scases[ci].kv_dt;
        float *hq = (float *)calloc(MAX_T * NH * DK, sizeof(float));
        float *hk = (float *)calloc(MAX_T * NKVH * DK, sizeof(float));
        float *hv = (float *)calloc(MAX_T * NKVH * DK, sizeof(float));
        int32_t *hsb = (int32_t *)calloc(MAX_T * K_BLK, sizeof(int32_t));
        size_t kv_elems = (size_t)CAP * NKVH * DK;
        void *kc0 = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *vc0 = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *kc_buf = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        void *vc_buf = calloc(kv_elems, velri_dtype_bytes(kv_dt));
        float *y_dev = (float *)calloc(MAX_T * NH * DK, sizeof(float));
        float *y_ref = (float *)calloc(MAX_T * NH * DK, sizeof(float));
        fill_f32(hq, MAX_T * NH * DK, &rng, 0.7f);
        fill_f32(hk, MAX_T * NKVH * DK, &rng, 0.7f);
        fill_f32(hv, MAX_T * NKVH * DK, &rng, 0.7f);
        fill_dtype(kv_dt, kc0, kv_elems, &rng, 0.5f);
        fill_dtype(kv_dt, vc0, kv_elems, &rng, 0.5f);
        for (size_t t = 0U; t < MAX_T; ++t) {
            for (size_t k = 0U; k < K_BLK; ++k) {
                hsb[t * K_BLK + k] = (k == 1U) ? -1 : (int32_t)((k + t) % (CAP / BLK));
            }
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        bool unsup = false;
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(kc_buf, kc0, kv_elems * velri_dtype_bytes(kv_dt));
            memcpy(vc_buf, vc0, kv_elems * velri_dtype_bytes(kv_dt));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "fa2 spsdpa g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "fa2 spsdpa b");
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
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DK, .head_dim_v = DK,
                .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = true,
            };
            velri_tensor ty = conf_export_f32(
                b, g, devs[pass], velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &sp_cfg));
            CONF_OK(velri_b_status(b), "fa2 spsdpa b status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, (size_t)MAX_T * NH * DK * sizeof(float));
            bind_add_io(&bl, tk.storage_id, hk, (size_t)MAX_T * NKVH * DK * sizeof(float));
            bind_add_io(&bl, tv.storage_id, hv, (size_t)MAX_T * NKVH * DK * sizeof(float));
            bind_add_io(&bl, tsb.storage_id, hsb, (size_t)MAX_T * K_BLK * sizeof(int32_t));
            bind_add_state(&bl, tkc.storage_id, kc_buf, kv_elems * velri_dtype_bytes(kv_dt));
            bind_add_state(&bl, tvc.storage_id, vc_buf, kv_elems * velri_dtype_bytes(kv_dt));
            bind_add_io(&bl, ty.storage_id, outs[pass], (size_t)MAX_T * NH * DK * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = fa2_scases[ci].act_t,
                                    .has_kv_len = true, .kv_len_override = fa2_scases[ci].kv_pos};
            velri_status rst = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && kv_dt != VELRI_DTYPE_F32) {
                unsup = true;
                break;
            }
            CONF_OK(rst, "run fa2 spsdpa");
        }
        if (!unsup) {
            float tol = (kv_dt == VELRI_DTYPE_F32) ? 1e-4f : 3e-3f;
            check_f32_close(y_dev, y_ref, (size_t)fa2_scases[ci].act_t * NH * DK, tol, tol,
                            "region_sdpa_sparse_fa2");
        }
        free(hq); free(hk); free(hv); free(hsb);
        free(kc0); free(vc0); free(kc_buf); free(vc_buf); free(y_dev); free(y_ref);
    }

    /* Exercise direct and split decode with padding, duplicates, a clipped
     * window, a partial tail, and both sides of the dense budget boundary. */
    const struct sparse_case {
        uint32_t rows, dim, blocks, pos, window;
        velri_dtype dtype;
        bool tail;
    } cases[] = {
        {2, 32, 512, 2497, 0, VELRI_DTYPE_F32, true},
        {1, 80, 127, 507, 0, VELRI_DTYPE_F32, true},
        {1, 80, 127, 508, 0, VELRI_DTYPE_F32, true},
        {1, 32, 512, 2497, 0, VELRI_DTYPE_F16, true},
        {1, 259, 259, 1582, 681, VELRI_DTYPE_F32, false},
        {1, 16, 1025, 4110, 0, VELRI_DTYPE_F32, true}, /* prefix scan */
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        enum { NH = 4, NKVH = 2, BLK = 4 };
        const struct sparse_case *tc = &cases[ci];
        const size_t rows = tc->rows, dim = tc->dim, blocks = tc->blocks;
        const size_t capacity = tc->pos + rows + 1U;
        const velri_dtype dt = tc->dtype;
        float *hq = (float *)calloc(rows * NH * dim, sizeof(float));
        float *hk = (float *)calloc(rows * NKVH * dim, sizeof(float));
        float *hv = (float *)calloc(rows * NKVH * dim, sizeof(float));
        int32_t *hsb = (int32_t *)calloc(rows * blocks, sizeof(int32_t));
        size_t kv_elems = capacity * NKVH * dim;
        const size_t kv_bytes = kv_elems * velri_dtype_bytes(dt);
        void *kc0 = calloc(1U, kv_bytes);
        void *vc0 = calloc(1U, kv_bytes);
        void *kc_buf = calloc(1U, kv_bytes);
        void *vc_buf = calloc(1U, kv_bytes);
        float *y_dev = (float *)calloc(rows * NH * dim, sizeof(float));
        float *y_ref = (float *)calloc(rows * NH * dim, sizeof(float));
        fill_f32(hq, rows * NH * dim, &rng, 0.6f);
        fill_f32(hk, rows * NKVH * dim, &rng, 0.6f);
        fill_f32(hv, rows * NKVH * dim, &rng, 0.6f);
        fill_dtype(dt, kc0, kv_elems, &rng, 0.5f);
        fill_dtype(dt, vc0, kv_elems, &rng, 0.5f);
        for (size_t t = 0U; t < rows; ++t) {
            for (size_t k = 0U; k < blocks; ++k) {
                if ((k % 17U) == 0U) {
                    hsb[t * blocks + k] = -1;
                } else if ((k % 11U) == 0U && k > 0U) {
                    hsb[t * blocks + k] = hsb[t * blocks + k - 1U]; /* deliberate duplicate */
                } else {
                    hsb[t * blocks + k] = (int32_t)((k * 7U + t * 13U) % (capacity / BLK));
                }
            }
        }

        velri_device_id devs[2] = {dev, ref_dev};
        float *outs[2] = {y_dev, y_ref};
        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(kc_buf, kc0, kv_bytes);
            memcpy(vc_buf, vc0, kv_bytes);
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "spsdpa g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "spsdpa b");
            const size_t dq[2] = {rows, NH * dim}, dkv[2] = {rows, NKVH * dim};
            const size_t dcache[3] = {capacity, NKVH, dim}, dsb[2] = {rows, blocks};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
            tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tsb.is_seq_dynamic = true;
            velri_tensor tkc = velri_b_state_ex(b, 10U, dt, 3U, dcache, 0U);
            velri_tensor tvc = velri_b_state_ex(b, 11U, dt, 3U, dcache, 0U);
            velri_sdpa_params sp_cfg = {
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = dim, .head_dim_v = dim,
                .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = tc->tail,
                .sliding_window = tc->window,
            };
            velri_tensor ty = conf_export_f32(
                b, g, devs[pass], velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &sp_cfg));
            CONF_OK(velri_b_status(b), "spsdpa status");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, rows * NH * dim * sizeof(float));
            bind_add_io(&bl, tk.storage_id, hk, rows * NKVH * dim * sizeof(float));
            bind_add_io(&bl, tv.storage_id, hv, rows * NKVH * dim * sizeof(float));
            bind_add_io(&bl, tsb.storage_id, hsb, rows * blocks * sizeof(int32_t));
            bind_add_state(&bl, tkc.storage_id, kc_buf, kv_bytes);
            bind_add_state(&bl, tvc.storage_id, vc_buf, kv_bytes);
            bind_add_io(&bl, ty.storage_id, outs[pass], rows * NH * dim * sizeof(float));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = rows,
                                    .has_kv_len = true, .kv_len_override = tc->pos};
            velri_status st = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && dt == VELRI_DTYPE_F16) {
                supported = false;
                break;
            }
            CONF_OK(st, "run sparse sdpa");
        }
        if (supported) {
            check_f32_close(y_dev, y_ref, rows * NH * dim, 1e-4f, 1e-4f, "sdpa_sparse_split");
        }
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

    /* 1. VELRI_REGION_STREAM_MIX (T=1 decode + T>8 prefill F32/F16/BF16 + combine+mix + >48 MiB fallback). */
    {
        uint64_t rng = 0x9101ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_STREAM_MIX)) != 0U;
        const struct {
            size_t max_t, act_t, g, d, r;
            velri_dtype w_dt;
            bool has_inj, unit_off;
        } cases[] = {
            {1U,   1U,   4U, 64U,  32U,  VELRI_DTYPE_F32,  true,  true},
            {1U,   1U,   4U, 65U,  32U,  VELRI_DTYPE_F32,  true,  true},
            {1U,   1U,   2U, 64U,  256U, VELRI_DTYPE_F16,  true,  true},
            {1U,   1U,   4U, 64U,  256U, VELRI_DTYPE_BF16, true,  true},
            {1U,   1U,   4U, 64U,  256U, VELRI_DTYPE_F16,  false, false},
            {1U,   1U,   4U, 48U,  320U, VELRI_DTYPE_BF16, true,  true},
            {16U,  11U,  4U, 64U,  32U,  VELRI_DTYPE_BF16, true,  true},
            {72U,  65U,  4U, 64U,  256U, VELRI_DTYPE_F32,  true,  true},
            {72U,  65U,  4U, 128U, 256U, VELRI_DTYPE_F16,  false, false},
            {128U, 100U, 4U, 128U, 256U, VELRI_DTYPE_BF16, true,  true},
            {72U,  65U,  5U, 64U,  32U,  VELRI_DTYPE_F16,  true,  true},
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
                    } else if (!has_bit) {
                        CONF_CHECK(reg_steps == 0U, "non-region backend falls back to pure MatOps");
                    } else {
                        CONF_CHECK(reg_steps <= 1U, "prefill STREAM_MIX lowers natively or falls back cleanly");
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

        /* Prefill STREAM_COMBINE + STREAM_MIX fusion (D=128 BF16 + D=2048 F16 exercising i1=kRowWgSize+tid). */
        const struct {
            size_t max_t, act_t, g, d, r;
            velri_dtype w_dt;
        } pre_cmix[] = {
            {72U, 65U, 4U, 128U,  256U, VELRI_DTYPE_BF16},
            {16U, 12U, 4U, 2048U, 64U,  VELRI_DTYPE_F16},
        };
        for (size_t pi = 0U; pi < sizeof(pre_cmix) / sizeof(pre_cmix[0]); ++pi) {
            const size_t mt = pre_cmix[pi].max_t, at = pre_cmix[pi].act_t;
            const size_t g = pre_cmix[pi].g, d = pre_cmix[pi].d, gd = g * d, r = pre_cmix[pi].r;
            const velri_dtype wdt = pre_cmix[pi].w_dt;
            float *hres_init = (float *)calloc(mt * gd, sizeof(float));
            float *hblk = (float *)calloc(mt * d, sizeof(float));
            float *hinj = (float *)calloc(mt * g, sizeof(float));
            float *hnw = (float *)calloc(gd, sizeof(float));
            void *hwd = calloc(r * gd, velri_dtype_bytes(wdt));
            void *hwu = calloc(gd * r, velri_dtype_bytes(wdt));
            void *hwi = calloc(g * gd, velri_dtype_bytes(wdt));
            float *res_dev = (float *)calloc(mt * gd, sizeof(float));
            float *res_ref = (float *)calloc(mt * gd, sizeof(float));
            float *yo_dev = (float *)calloc(mt * d, sizeof(float));
            float *yo_ref = (float *)calloc(mt * d, sizeof(float));
            float *yi_dev = (float *)calloc(mt * g, sizeof(float));
            float *yi_ref = (float *)calloc(mt * g, sizeof(float));
            fill_f32(hres_init, mt * gd, &rng, 0.8f);
            fill_f32(hblk, mt * d, &rng, 0.8f);
            fill_f32(hinj, mt * g, &rng, 1.2f);
            fill_f32(hnw, gd, &rng, 0.4f);
            fill_dtype(wdt, hwd, r * gd, &rng, 0.2f);
            fill_dtype(wdt, hwu, gd * r, &rng, 0.2f);
            fill_dtype(wdt, hwi, g * gd, &rng, 0.2f);
            float *ress[2] = {res_dev, res_ref}, *yos[2] = {yo_dev, yo_ref},
                  *yis[2] = {yi_dev, yi_ref};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                memcpy(ress[pass], hres_init, mt * gd * sizeof(float));
                velri_graph *gr = nullptr;
                CONF_OK(velri_graph_create(&gr), "cmix_pre g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(gr, devs[pass], devs[pass], &b), "cmix_pre b");
                const size_t dr[2] = {mt, gd}, db[2] = {mt, d}, di[2] = {mt, g};
                const size_t dnw[1] = {gd}, dwd[2] = {r, gd}, dwu[2] = {gd, r}, dwi[2] = {g, gd};
                velri_tensor tres = velri_b_state_ex(b, 100U, VELRI_DTYPE_F32, 2U, dr, 0U);
                velri_tensor tblk = velri_b_input(b, VELRI_DTYPE_F32, 2U, db);
                velri_tensor tin0 = velri_b_input(b, VELRI_DTYPE_F32, 2U, di);
                tres.is_seq_dynamic = true;
                tblk.is_seq_dynamic = true;
                tin0.is_seq_dynamic = true;
                velri_tensor tnw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dnw);
                velri_tensor twd = velri_b_weight(b, 2U, wdt, 2U, dwd);
                velri_tensor twu = velri_b_weight(b, 3U, wdt, 2U, dwu);
                velri_tensor twi = velri_b_weight(b, 4U, wdt, 2U, dwi);
                velri_tensor tup =
                    velri_region_stream_combine(b, tres, tblk, tin0, (uint32_t)g);
                velri_tensor out_inj = VELRI_TENSOR_NONE;
                const velri_stream_mix_params sp = {
                    .num_streams = (uint32_t)g, .eps = 1e-6f, .unit_offset = true,
                    .down_scale = 1.0f / (float)g, .inject_in_scale = 1.0f / (float)g,
                    .inject_out_scale = 2.0f, .has_inject = true,
                };
                velri_tensor tout =
                    velri_region_stream_mix(b, tup, tnw, twd, twu, twi, &sp, &out_inj);
                velri_tensor eo = conf_export_f32(b, gr, devs[pass], tout);
                velri_tensor ei = conf_export_f32(b, gr, devs[pass], out_inj);
                CONF_OK(velri_b_status(b), "cmix_pre st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_state(&bl, tres.storage_id, ress[pass], mt * gd * sizeof(float));
                bind_add_io(&bl, tblk.storage_id, hblk, mt * d * sizeof(float));
                bind_add_io(&bl, tin0.storage_id, hinj, mt * g * sizeof(float));
                bind_add_weight(&bl, tnw.storage_id, hnw, gd * sizeof(float));
                bind_add_weight(&bl, twd.storage_id, hwd, r * gd * velri_dtype_bytes(wdt));
                bind_add_weight(&bl, twu.storage_id, hwu, gd * r * velri_dtype_bytes(wdt));
                bind_add_weight(&bl, twi.storage_id, hwi, g * gd * velri_dtype_bytes(wdt));
                bind_add_io(&bl, eo.storage_id, yos[pass], mt * d * sizeof(float));
                bind_add_io(&bl, ei.storage_id, yis[pass], mt * g * sizeof(float));
                velri_step_params stp = {.has_seq_len = true, .seq_len_override = at};
                uint32_t reg_steps = 0U;
                velri_status rst =
                    run_graph_once_ex(ctx, gr, &bl, &stp, nullptr, devs[pass], &reg_steps);
                velri_graph_destroy(gr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "run combine+mix prefill");
                if (pass == 1) {
                    CONF_CHECK(reg_steps == 0U, "T0 combine+mix runs pure MatOps");
                }
            }
            if (supported) {
                check_f32_close(res_dev, res_ref, at * gd, 1e-4f, 1e-4f, "combine_mix_pre_res");
                check_f32_close(yo_dev, yo_ref, at * d, 5e-3f, 5e-3f, "combine_mix_pre_out");
                check_f32_close(yi_dev, yi_ref, at * g, 5e-3f, 5e-3f, "combine_mix_pre_inj");
            }
            free(hres_init); free(hblk); free(hinj); free(hnw); free(hwd); free(hwu); free(hwi);
            free(res_dev); free(res_ref); free(yo_dev); free(yo_ref); free(yi_dev); free(yi_ref);
        }

        /* Oversized prefill STREAM_MIX (> 48 MiB xn+lo scratch) falls back cleanly to MatOps. */
        if (has_bit) {
            velri_graph *gr = nullptr;
            CONF_OK(velri_graph_create(&gr), "smx big g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(gr, dev, dev, &b), "smx big b");
            const size_t mt = 3072U, g = 4U, d = 1024U, gd = g * d, r = 64U;
            const size_t dx[2] = {mt, gd}, dnw[1] = {gd}, dwd[2] = {r, gd}, dwu[2] = {gd, r};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            velri_tensor tnw = velri_b_weight(b, 1U, VELRI_DTYPE_F32, 1U, dnw);
            velri_tensor twd = velri_b_weight(b, 2U, VELRI_DTYPE_F32, 2U, dwd);
            velri_tensor twu = velri_b_weight(b, 3U, VELRI_DTYPE_F32, 2U, dwu);
            const velri_stream_mix_params sp = {
                .num_streams = (uint32_t)g, .eps = 1e-6f, .unit_offset = true,
                .down_scale = 0.25f, .inject_in_scale = 0.25f, .inject_out_scale = 2.0f,
                .has_inject = false,
            };
            velri_tensor tout =
                velri_region_stream_mix(b, tx, tnw, twd, twu, VELRI_TENSOR_NONE, &sp, nullptr);
            (void)conf_export_f32(b, gr, dev, tout);
            CONF_OK(velri_b_status(b), "smx big st");
            velri_b_destroy(b);
            velri_plan *pl = nullptr;
            CONF_OK(velri_plan_prepare(ctx, gr, nullptr, &pl), "smx big prep");
            CONF_CHECK(velri_plan_region_step_count(pl) == 0U,
                       "oversized >48MiB STREAM_MIX falls back to MatOps");
            velri_plan_destroy(pl);
            velri_graph_destroy(gr);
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
            {32U, 29U, 256U, 32U, VELRI_DTYPE_F16,  true},
            {32U, 32U, 256U, 40U, VELRI_DTYPE_F32,  false},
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
                const float tol = (wdt == VELRI_DTYPE_F32) ? 1e-4f : 5e-3f;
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

    /* 5b. VELRI_REGION_SPARSE_INDEX_TOPK (F32 & F16 k_pool, active_v <= k & > k, Split-K T=1 &
     * splits=1 prefill T=40, non-pow2 k=3 & Qwen4 k=512, optional values output). */
    {
        uint64_t rng = 0x9551ULL;
        const bool has_bit =
            (caps->supported_regions_mask & velri_region_bit(VELRI_REGION_SPARSE_INDEX_TOPK)) != 0U;
        const struct {
            size_t mt, at, nh, hd, max_blocks, k, kv_div, kv_pos;
            bool f16, causal, want_vals, exact_ties;
        } cases[] = {
            /* Decode T=1 Split-K, active_v=2048 > k=512 (Qwen4 shape), F32 & F16. */
            {1U,  1U,  4U, 128U, 2048U, 512U, 4U, 8191U, false, true,  true, false},
            {1U,  1U,  4U, 128U, 2048U, 512U, 4U, 8191U, true,  true,  false, false},
            /* Prefill T=40 splits=1, active_v=700 > k=64, causal, F16. */
            {40U, 40U, 4U, 128U, 1024U, 64U,  4U, 2760U, true,  true,  true, false},
            /* Fast path active_v=30 <= k=64 (skip_val=false & skip_val=true). */
            {4U,  4U,  4U, 64U,  128U,  64U,  4U, 116U,  false, true,  true, false},
            {4U,  4U,  4U, 64U,  128U,  64U,  4U, 116U,  true,  true,  false, false},
            /* Edge cases: k=1 and non-power-of-2 k=3, non-causal. */
            {2U,  2U,  4U, 128U, 300U,  1U,   4U, 1192U, false, false, true, false},
            {2U,  2U,  4U, 128U, 300U,  3U,   4U, 1192U, false, true,  true, false},
            /* Identity -> selection, then scatter -> streaming merge at 8*K.
             * Keep the capacity constant; only the active block count changes. */
            {1U, 1U, 4U, 128U, 4097U, 512U, 4U,  2047U, false, true, false, true},
            {1U, 1U, 4U, 128U, 4097U, 512U, 4U,  2051U, false, true, false, true},
            {1U, 1U, 4U, 128U, 4097U, 512U, 4U, 16383U, false, true, false, true},
            {1U, 1U, 4U, 128U, 4097U, 512U, 4U, 16387U, false, true, false, true},
            /* Scatter: padded sort, live values, incomplete KV block and
             * ties spanning several index digits. 513 blocks select 257. */
            {1U, 1U, 4U, 128U, 1024U, 257U, 4U, 2053U, true, true, true, true},
            {1U, 1U, 4U, 128U, 1024U,  64U, 4U, 2047U, true, true, true, true},
            {1U, 1U, 4U, 128U,   16U,   3U, 4U,   63U, false, true, true, true},
            {1U, 1U, 4U, 128U,    8U,   1U, 4U,   31U, false, true, true, true},
        };
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const size_t mt = cases[ci].mt, at = cases[ci].at;
            const size_t nh = cases[ci].nh, hd = cases[ci].hd;
            const size_t mb = cases[ci].max_blocks, k = cases[ci].k;
            const size_t q_cols = nh * hd;
            const size_t mask_cols = mb * cases[ci].kv_div;
            float *hq = (float *)calloc(mt * q_cols, sizeof(float));
            float *hk_f32 = (float *)calloc(mb * hd, sizeof(float));
            uint16_t *hk_f16 = (uint16_t *)calloc(mb * hd, sizeof(uint16_t));
            float *hm_in = (float *)calloc(mt * mask_cols, sizeof(float));
            float *hm_dev = (float *)calloc(mt * mask_cols, sizeof(float));
            float *hm_ref = (float *)calloc(mt * mask_cols, sizeof(float));
            float *val_dev = (float *)calloc(mt * k, sizeof(float));
            float *val_ref = (float *)calloc(mt * k, sizeof(float));
            if (cases[ci].exact_ties) {
                /* All scores tie at zero except the last active block. This
                 * probes both threshold ties and candidates in the final chunk. */
                size_t active = (cases[ci].kv_pos + 1U) / cases[ci].kv_div;
                hq[0] = 1.0f;
                hk_f32[(active - 1U) * hd] = 1.0f;
            } else {
                fill_f32(hq, mt * q_cols, &rng, 1.0f);
                fill_f32(hk_f32, mb * hd, &rng, 1.0f);
            }
            for (size_t j = 0U; j < mt * mask_cols; ++j) hm_in[j] = 1.0f;
            for (size_t j = 0U; j < mb * hd; ++j) {
                hk_f16[j] = velri_f32_to_f16_scalar(hk_f32[j]);
                if (cases[ci].f16) hk_f32[j] = velri_f16_to_f32_scalar(hk_f16[j]);
            }
            const velri_dtype kp_dt = cases[ci].f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
            const void *kp_ptr = cases[ci].f16 ? (const void *)hk_f16 : (const void *)hk_f32;
            const size_t kp_bytes = mb * hd * (cases[ci].f16 ? sizeof(uint16_t) : sizeof(float));

            /* Run device with VELRI_REGION_SPARSE_INDEX_TOPK, and ref CPU with bare 4 MatOps. */
            velri_graph *gr_dev = nullptr;
            CONF_OK(velri_graph_create(&gr_dev), "sit dev g");
            velri_builder *bd = nullptr;
            CONF_OK(velri_b_create(gr_dev, dev, dev, &bd), "sit dev b");
            const size_t dq[2] = {mt, q_cols}, dk[3] = {mb, 1U, hd}, dm[3] = {mt, 1U, mask_cols};
            velri_tensor tq = velri_b_input(bd, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tmi = velri_b_input(bd, VELRI_DTYPE_F32, 3U, dm);
            tq.is_seq_dynamic = true;
            tmi.is_seq_dynamic = true;
            velri_tensor tkp = velri_b_state_ex(bd, 1U, kp_dt, 3U, dk, 0U);
            const velri_sparse_index_topk_params sp = {
                .n_heads = (uint32_t)nh,
                .head_dim = (uint32_t)hd,
                .k = (uint32_t)k,
                .kv_block_div = (uint32_t)cases[ci].kv_div,
                .max_ctx = (uint32_t)mask_cols,
                .scale = 1.0f / sqrtf((float)hd),
                .out_scale = 1.0f,
                .kv_causal = cases[ci].causal,
            };
            velri_tensor ti = VELRI_TENSOR_NONE, tv = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_region_sparse_index_topk(bd, tq, tkp, &sp, &ti,
                                                      cases[ci].want_vals ? &tv : nullptr),
                       "emit SPARSE_INDEX_TOPK");
            velri_tensor tmo = velri_b_output(bd, VELRI_DTYPE_F32, 3U, dm);
            velri_op_desc mop = {
                .kind = VELRI_OP_MASK,
                .num_inputs = 2U,
                .num_outputs = 1U,
                .inputs = {tmi.view_id, ti.view_id},
                .outputs = {tmo.view_id},
                .dynamic_seq = true,
                .attr.mask = {.causal = true,
                              .sparse_block_size = (uint32_t)cases[ci].kv_div,
                              .sparse_keep_tail = false},
            };
            CONF_OK(velri_graph_add_op(gr_dev, &mop, dev, nullptr), "sit dev mask");
            velri_tensor ev =
                cases[ci].want_vals ? conf_export_f32(bd, gr_dev, dev, tv) : VELRI_TENSOR_NONE;
            CONF_OK(velri_b_status(bd), "sit dev b st");
            velri_b_destroy(bd);

            conf_bind_list bld = {0};
            bind_add_io(&bld, tq.storage_id, hq, mt * q_cols * sizeof(float));
            bind_add_io(&bld, tmi.storage_id, hm_in, mt * mask_cols * sizeof(float));
            bind_add_state(&bld, tkp.storage_id, (void *)(uintptr_t)kp_ptr, kp_bytes);
            bind_add_io(&bld, tmo.storage_id, hm_dev, mt * mask_cols * sizeof(float));
            if (cases[ci].want_vals) {
                bind_add_io(&bld, ev.storage_id, val_dev, mt * k * sizeof(float));
            }
            velri_step_params stp = {
                .has_seq_len = true,
                .seq_len_override = at,
                .has_kv_len = true,
                .kv_len_override = cases[ci].kv_pos,
            };
            uint32_t reg_steps = 0U;
            velri_status rst = run_graph_once_ex(ctx, gr_dev, &bld, &stp, nullptr, dev, &reg_steps);
            velri_graph_destroy(gr_dev);
            if (rst == VELRI_ERR_UNSUPPORTED && cases[ci].f16) {
                /* Device without F16 KV support skips F16 case cleanly. */
            } else {
                CONF_OK(rst, "run SPARSE_INDEX_TOPK dev");
                CONF_CHECK(reg_steps == (has_bit ? 1U : 0U),
                           "SPARSE_INDEX_TOPK lowering matches mask");

                /* Reference: bare 4 MatOps on ref CPU (no region). */
                velri_graph *gr_ref = nullptr;
                CONF_OK(velri_graph_create(&gr_ref), "sit ref g");
                velri_builder *br = nullptr;
                CONF_OK(velri_b_create(gr_ref, devs[1], devs[1], &br), "sit ref b");
                velri_tensor rq = velri_b_input(br, VELRI_DTYPE_F32, 2U, dq);
                velri_tensor rmi = velri_b_input(br, VELRI_DTYPE_F32, 3U, dm);
                rq.is_seq_dynamic = true;
                rmi.is_seq_dynamic = true;
                velri_tensor rkp = velri_b_state_ex(br, 1U, VELRI_DTYPE_F32, 3U, dk, 0U);
                velri_tensor rsc = velri_b_bmm_seq_nt_kv(br, rq, rkp, (uint32_t)nh, 1U,
                                                         sp.scale, sp.kv_block_div, sp.max_ctx);
                rsc = velri_b_activation_inplace(br, rsc, VELRI_ACT_RELU);
                velri_tensor rm3 = velri_b_axis_op(br, rsc, VELRI_TENSOR_NONE, VELRI_AXIS_MEAN_G,
                                                   0U, (float)nh);
                velri_tensor rm2 = velri_b_reshape_3d_to_2d(br, rm3);
                velri_tensor ri = VELRI_TENSOR_NONE, rv = VELRI_TENSOR_NONE;
                CONF_CHECK(velri_b_topk(br, rm2, (uint32_t)k, VELRI_TOPK_ACT_NONE, false, true,
                                        sp.kv_block_div, sp.kv_causal, &ri, &rv),
                           "ref bare topk");
                velri_tensor rmo = velri_b_output(br, VELRI_DTYPE_F32, 3U, dm);
                velri_op_desc rmop = {
                    .kind = VELRI_OP_MASK,
                    .num_inputs = 2U,
                    .num_outputs = 1U,
                    .inputs = {rmi.view_id, ri.view_id},
                    .outputs = {rmo.view_id},
                    .dynamic_seq = true,
                    .attr.mask = {.causal = true,
                                  .sparse_block_size = (uint32_t)cases[ci].kv_div,
                                  .sparse_keep_tail = false},
                };
                CONF_OK(velri_graph_add_op(gr_ref, &rmop, devs[1], nullptr), "sit ref mask");
                velri_tensor erv = conf_export_f32(br, gr_ref, devs[1], rv);
                CONF_OK(velri_b_status(br), "sit ref b st");
                velri_b_destroy(br);

                conf_bind_list blr = {0};
                bind_add_io(&blr, rq.storage_id, hq, mt * q_cols * sizeof(float));
                bind_add_io(&blr, rmi.storage_id, hm_in, mt * mask_cols * sizeof(float));
                bind_add_state(&blr, rkp.storage_id, hk_f32, mb * hd * sizeof(float));
                bind_add_io(&blr, rmo.storage_id, hm_ref, mt * mask_cols * sizeof(float));
                bind_add_io(&blr, erv.storage_id, val_ref, mt * k * sizeof(float));
                CONF_OK(run_graph_once_ex(ctx, gr_ref, &blr, &stp, nullptr, devs[1], nullptr),
                        "run SPARSE_INDEX_TOPK ref");
                velri_graph_destroy(gr_ref);

                /* Verify selected block set matches across active range [0, (kv_pos+at)/kv_div)
                 * (at most rare boundary tie swap within FMA tol). */
                const size_t check_blocks =
                    ((cases[ci].kv_pos + at) / cases[ci].kv_div < mb)
                        ? ((cases[ci].kv_pos + at) / cases[ci].kv_div)
                        : mb;
                for (size_t t = 0U; t < at; ++t) {
                    size_t n_diff = 0U;
                    for (size_t b = 0U; b < check_blocks; ++b) {
                        size_t j = b * cases[ci].kv_div;
                        bool gd = (hm_dev[t * mask_cols + j] > 0.0f);
                        bool gr_b = (hm_ref[t * mask_cols + j] > 0.0f);
                        if (cases[ci].exact_ties) {
                            CONF_CHECK(gd == (b < k - 1U || b == check_blocks - 1U),
                                       "SPARSE_INDEX_TOPK must prefer lower indices on ties");
                        }
                        if (gd != gr_b) n_diff++;
                    }
                    CONF_CHECK(n_diff <= 2U, "SPARSE_INDEX_TOPK selected block set mismatch");
                }
                if (cases[ci].want_vals) {
                    check_f32_close(val_dev, val_ref, at * k, 5e-4f, 5e-4f,
                                    "region_sparse_index_topk_vals");
                }
            }
            free(hq); free(hk_f32); free(hk_f16);
            free(hm_in); free(hm_dev); free(hm_ref);
            free(val_dev); free(val_ref);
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
        const size_t G = 3U, D = 64U, GD = G * D, R = 32U, H = 8U, K = 4U, HIST = 3U;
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
        float *out_next[2] = {calloc(D, sizeof(float)), calloc(D, sizeof(float))};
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
                .down_scale = 1.0f / G, .inject_in_scale = 1.0f / G, .inject_out_scale = 2.0f,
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
            velri_tensor updated = velri_region_stream_combine(b, tres, tgn, tinj, (uint32_t)G);
            // Exercise combine + next mix while keeping the updated residual observable.
            velri_stream_mix_params final_mix = smp;
            final_mix.has_inject = false;
            velri_tensor next = velri_region_stream_mix(b, updated, tnw, twd, twu,
                                                         VELRI_TENSOR_NONE, &final_mix, nullptr);
            velri_tensor en = conf_export_f32(b, gr, devs[pass], next);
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
                CONF_CHECK(velri_plan_region_step_count(pl) == 7U,
                           "cap6 plan lowers all regions including the second mix");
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
            CONF_OK(velri_slot_bind_host(sl, en.storage_id, out_next[pass], D * sizeof(float)), "bo4");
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
        check_f32_close(out_next[0], out_next[1], D, 5e-4f, 5e-4f, "cap6_next_mix");
        free(out_next[0]); free(out_next[1]);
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

static void test_fused_decode_patterns_conformance(velri_context *ctx, velri_device_id dev,
                                                   velri_device_id ref_dev) {
    uint64_t rng = 0x51a7f00duLL;
    const velri_device_id devs[2] = {dev, ref_dev};

    /* 1. FUSED_GATED_RESIDUAL: LINEAR(1xK) -> ACT_SIGMOID -> AXIS_OP(BCAST_MUL) [-> VEC_AXPBY] */
    for (int with_res = 0; with_res < 2; ++with_res) {
        for (int wi = 0; wi < 2; ++wi) {
            const velri_dtype wdt = (wi == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_F16;
            const size_t T = 1U, K = 64U, D = 64U;
            float hx[64], hs[64], hr[64], hb[1];
            uint16_t hw16[64];
            float hw32[64], yd[64], yr[64];
            fill_f32(hx, K, &rng, 0.5f);
            fill_f32(hs, D, &rng, 0.5f);
            fill_f32(hr, D, &rng, 0.5f);
            fill_f32(hb, 1U, &rng, 0.25f);
            fill_dtype(wdt, (wi == 0) ? (void *)hw32 : (void *)hw16, K, &rng, 0.5f);

            float *outs[2] = {yd, yr};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "fgr g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "fgr b");
                const size_t dx[2] = {T, K}, dw[2] = {1U, K}, db[1] = {1U}, dd[2] = {T, D};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor ts = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
                velri_tensor tr = with_res ? velri_b_input(b, VELRI_DTYPE_F32, 2U, dd)
                                           : VELRI_TENSOR_NONE;
                velri_tensor tw = velri_b_weight(b, 10U, wdt, 2U, dw);
                velri_tensor tb = (wi == 1) ? velri_b_weight(b, 11U, VELRI_DTYPE_F32, 1U, db)
                                            : VELRI_TENSOR_NONE;
                velri_tensor sg = velri_b_linear(b, tx, tw, tb);
                velri_tensor ga = velri_b_activation_inplace(b, sg, VELRI_ACT_SIGMOID);
                velri_tensor ga3 = velri_b_reshape_2d_to_3d(b, ga, 1U, 1U);
                velri_tensor ts3 = velri_b_reshape_2d_to_3d(b, ts, 1U, D);
                velri_tensor mul3 =
                    velri_b_axis_op(b, ts3, ga3, VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
                velri_tensor mul2 = velri_b_reshape_3d_to_2d(b, mul3);
                velri_tensor fin = with_res ? velri_b_add(b, tr, mul2) : mul2;
                velri_tensor ey = conf_export_f32(b, g, devs[pass], fin);
                CONF_OK(velri_b_status(b), "fgr st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, sizeof(hx));
                bind_add_io(&bl, ts.storage_id, hs, sizeof(hs));
                if (with_res) bind_add_io(&bl, tr.storage_id, hr, sizeof(hr));
                bind_add_weight(&bl, tw.storage_id, (wi == 0) ? (void *)hw32 : (void *)hw16,
                                K * velri_dtype_bytes(wdt));
                if (wi == 1) bind_add_weight(&bl, tb.storage_id, hb, sizeof(hb));
                bind_add_io(&bl, ey.storage_id, outs[pass], sizeof(yd));
                velri_status st = run_graph_once(ctx, g, &bl, nullptr, nullptr, devs[pass]);
                velri_graph_destroy(g);
                if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && wi == 1) {
                    supported = false;
                    break;
                }
                CONF_OK(st, "fgr run");
            }
            if (supported) {
                check_f32_close(yd, yr, D, 1e-4f, 1e-4f, "fused_gated_residual");
            }
        }
    }

    /* 2. BMM_SEQ_NT -> ACT_RELU -> AXIS_OP(MEAN_G) -> TOPK (QSA indexer chain, F32 & F16 KV) */
    for (int f16kv = 0; f16kv < 2; ++f16kv) {
        const velri_dtype kdt = f16kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
        const size_t max_t = 32U, max_b = 8U, nh = 4U, d = 64U, kb = 4U;
        float hq[32 * 4 * 64], hk[32 * 64];
        fill_f32(hq, max_t * nh * d, &rng, 0.5f);
        fill_f32(hk, max_t * d, &rng, 0.5f);
        void *pool0 = calloc(max_b * d, velri_dtype_bytes(kdt));
        void *pool_buf = calloc(max_b * d, velri_dtype_bytes(kdt));
        fill_dtype(kdt, pool0, max_b * d, &rng, 0.5f);
        float val_dev[32 * 4], val_ref[32 * 4];
        float *vouts[2] = {val_dev, val_ref};
        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(pool_buf, pool0, max_b * d * velri_dtype_bytes(kdt));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "bmm_tk g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "bmm_tk b");
            const size_t dq[2] = {max_t, nh * d}, dk[2] = {max_t, d}, dp[3] = {max_b, 1U, d};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dk);
            tq.is_seq_dynamic = tk.is_seq_dynamic = true;
            velri_tensor tp = velri_b_state_ex(b, 200U, kdt, 3U, dp, 0U);
            (void)velri_b_slice_write_strided(b, tk, tp, 4U, (uint32_t)max_t);
            velri_tensor sc =
                velri_b_bmm_seq_nt_kv(b, tq, tp, (uint32_t)nh, 1U, 0.125f, 4U, (uint32_t)max_t);
            sc = velri_b_activation_inplace(b, sc, VELRI_ACT_RELU);
            velri_tensor sum3 =
                velri_b_axis_op(b, sc, VELRI_TENSOR_NONE, VELRI_AXIS_MEAN_G, 0U, (float)nh);
            velri_tensor sum2 = velri_b_reshape_3d_to_2d(b, sum3);
            velri_tensor ti = VELRI_TENSOR_NONE, tv = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_b_topk(b, sum2, (uint32_t)kb, VELRI_TOPK_ACT_NONE, false, true, 4U,
                                    true, &ti, &tv), "bmm_tk topk");
            velri_tensor ov = conf_export_f32(b, g, devs[pass], tv);
            CONF_OK(velri_b_status(b), "bmm_tk st");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, sizeof(hq));
            bind_add_io(&bl, tk.storage_id, hk, sizeof(hk));
            bind_add_state(&bl, tp.storage_id, pool_buf, max_b * d * velri_dtype_bytes(kdt));
            bind_add_io(&bl, ov.storage_id, vouts[pass], sizeof(val_dev));
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U,
                                    .has_kv_len = true, .kv_len_override = 27U};
            velri_status st = run_graph_once(ctx, g, &bl, &sp, nullptr, devs[pass]);
            velri_graph_destroy(g);
            if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && f16kv) {
                supported = false;
                break;
            }
            CONF_OK(st, "bmm_tk run");
        }
        if (supported) {
            check_f32_close(val_dev, val_ref, kb, 1e-4f, 1e-4f, "bmm_seq_relu_mean_topk");
        }
        free(pool0);
        free(pool_buf);
    }

    /* 3. FUSED_LINEAR_TOPK: dense LINEAR(m<=512) -> TOPK(k<=32) across M=4/64/137/256/384,
     *    multi-row, F32/F16, pre_act, renorm, bias, and exact tie-breaking (both indices & values). */
    {
        const struct flt_case {
            size_t rows, m, k_dim, r;
            velri_dtype wdt;
            velri_topk_act act;
            bool renorm, bias, dup_ties;
        } cases[] = {
            {1U,  64U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U,  64U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, false, true,  false},
            {1U,  64U, 128U, 8U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_SIGMOID, true,  true,  false},
            {1U,  64U, 128U, 8U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_NONE,    false, false, false},
            {1U, 256U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U, 256U, 2048U, 8U, VELRI_DTYPE_F16, VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U, 256U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, false, true,  false},
            {1U, 137U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, false, true,  false},
            {1U, 384U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U, 384U, 128U, 8U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_SIGMOID, true,  true,  false},
            {1U, 512U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U, 512U, 128U, 8U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_SOFTMAX, false, true,  false},
            {1U, 256U, 128U, 8U, VELRI_DTYPE_BF16, VELRI_TOPK_ACT_SOFTMAX, true,  true,  false},
            {1U,  64U, 128U, 8U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_NONE,    false, false, true},
            {3U, 256U, 128U, 8U, VELRI_DTYPE_F16,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U,   4U, 128U, 4U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U,   3U, 128U, 3U, VELRI_DTYPE_F32,  VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
            {1U,  32U, 128U, 32U, VELRI_DTYPE_F32, VELRI_TOPK_ACT_SOFTMAX, true,  false, false},
        };
        /* Verify top_k > m is cleanly rejected by op validation. */
        {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "flt_gt g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, dev, dev, &b), "flt_gt b");
            const size_t dx[2] = {1U, 128U}, dw[2] = {4U, 128U}, do2[2] = {1U, 8U};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            velri_tensor tw = velri_b_weight(b, 20U, VELRI_DTYPE_F32, 2U, dw);
            velri_tensor logits = velri_b_linear(b, tx, tw, VELRI_TENSOR_NONE);
            velri_tensor oi = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
            velri_tensor ov = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
            CONF_OK(velri_b_status(b), "flt_gt st");
            velri_b_destroy(b);
            velri_op_desc top = {
                .kind = VELRI_OP_TOPK,
                .num_inputs = 1U,
                .num_outputs = 2U,
                .inputs = {logits.view_id},
                .outputs = {oi.view_id, ov.view_id},
                .attr.topk = {.k = 8U, .pre_act = VELRI_TOPK_ACT_SOFTMAX, .renormalize = true},
            };
            CONF_CHECK(velri_graph_add_op(g, &top, dev, nullptr) == VELRI_ERR_INVALID,
                       "flt top_k > m rejected");
            velri_graph_destroy(g);
        }
        for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const struct flt_case *tc = &cases[ci];
            const size_t T = tc->rows, M = tc->m, K = tc->k_dim, R = tc->r;
            float *hx = (float *)calloc(T * K, sizeof(float));
            float *hb = (float *)calloc(M, sizeof(float));
            void *hw = calloc(M * K, velri_dtype_bytes(tc->wdt));
            int32_t *id = (int32_t *)calloc(T * R, sizeof(int32_t));
            int32_t *ir = (int32_t *)calloc(T * R, sizeof(int32_t));
            float *vd = (float *)calloc(T * R, sizeof(float));
            float *vr = (float *)calloc(T * R, sizeof(float));
            CONF_CHECK(hx && hb && hw && id && ir && vd && vr, "flt alloc");
            if (tc->dup_ties) {
                /* Exact integer inputs + duplicated rows across vec4/warp boundaries to test tie order. */
                for (size_t j = 0U; j < T * K; ++j) hx[j] = (float)((int)(j % 3U) - 1);
                float *hw32 = (float *)hw;
                for (size_t row = 0U; row < M; ++row) {
                    const float val = (row == 3U || row == 5U || row == 7U || row == 32U ||
                                       row == 35U || row == 60U)
                                          ? 2.0f
                                          : ((row % 4U == 0U) ? 1.0f : -1.0f);
                    for (size_t k = 0U; k < K; ++k) {
                        hw32[row * K + k] = (k == 1U) ? val : 0.0f;
                    }
                }
            } else {
                fill_f32(hx, T * K, &rng, 0.5f);
                fill_f32(hb, M, &rng, 0.2f);
                fill_dtype(tc->wdt, hw, M * K, &rng, 0.35f);
            }
            int32_t *iouts[2] = {id, ir};
            float *vouts[2] = {vd, vr};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "flt g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "flt b");
                const size_t dx[2] = {T, K}, dw[2] = {M, K}, db[1] = {M}, do2[2] = {T, R};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor tw = velri_b_weight(b, 20U, tc->wdt, 2U, dw);
                velri_tensor tb = tc->bias ? velri_b_weight(b, 21U, VELRI_DTYPE_F32, 1U, db)
                                           : VELRI_TENSOR_NONE;
                velri_tensor logits = velri_b_linear(b, tx, tw, tb);
                velri_tensor oi = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
                velri_tensor ov = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
                CONF_OK(velri_b_status(b), "flt st");
                velri_b_destroy(b);
                velri_op_desc top = {
                    .kind = VELRI_OP_TOPK,
                    .num_inputs = 1U,
                    .num_outputs = 2U,
                    .inputs = {logits.view_id},
                    .outputs = {oi.view_id, ov.view_id},
                    .attr.topk = {.k = (uint32_t)R, .pre_act = tc->act, .renormalize = tc->renorm},
                };
                CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "flt add topk");

                conf_bind_list bl = {0};
                bind_add_io(&bl, tx.storage_id, hx, T * K * sizeof(float));
                bind_add_weight(&bl, tw.storage_id, hw, M * K * velri_dtype_bytes(tc->wdt));
                if (tc->bias) bind_add_weight(&bl, tb.storage_id, hb, M * sizeof(float));
                bind_add_io(&bl, oi.storage_id, iouts[pass], T * R * sizeof(int32_t));
                bind_add_io(&bl, ov.storage_id, vouts[pass], T * R * sizeof(float));
                velri_status st = run_graph_once(ctx, g, &bl, nullptr, nullptr, devs[pass]);
                velri_graph_destroy(g);
                if (pass == 0 && st == VELRI_ERR_UNSUPPORTED && tc->wdt != VELRI_DTYPE_F32) {
                    supported = false;
                    break;
                }
                CONF_OK(st, "flt run");
            }
            if (supported) {
                for (size_t j = 0U; j < T * R; ++j) {
                    CONF_CHECK(id[j] == ir[j], "fused_linear_topk index exact match");
                }
                check_f32_close(vd, vr, T * R, 2e-4f, 2e-4f, "fused_linear_topk");
            }
            free(hx); free(hb); free(hw); free(id); free(ir); free(vd); free(vr);
        }

        /* Multi-step persistent captured-graph replay for FUSED_LINEAR_TOPK (verifies atomic
         * counter reset across consecutive replays and 0 B hot-path allocs). */
        {
            enum { T = 1, M = 256, K = 128, R = 8 };
            float hx[3][K];
            float hw[M * K];
            for (int step = 0; step < 3; ++step) fill_f32(hx[step], K, &rng, 0.5f);
            fill_f32(hw, M * K, &rng, 0.35f);
            int32_t id[3][R], ir[3][R];
            float vd[3][R], vr[3][R];
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "flt_rep g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "flt_rep b");
                const size_t dx[2] = {T, K}, dw[2] = {M, K}, do2[2] = {T, R};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor tw = velri_b_weight(b, 20U, VELRI_DTYPE_F32, 2U, dw);
                velri_tensor logits = velri_b_linear(b, tx, tw, VELRI_TENSOR_NONE);
                velri_tensor oi = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
                velri_tensor ov = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
                CONF_OK(velri_b_status(b), "flt_rep st");
                velri_b_destroy(b);
                velri_op_desc top = {
                    .kind = VELRI_OP_TOPK,
                    .num_inputs = 1U,
                    .num_outputs = 2U,
                    .inputs = {logits.view_id},
                    .outputs = {oi.view_id, ov.view_id},
                    .attr.topk = {.k = R, .pre_act = VELRI_TOPK_ACT_SOFTMAX, .renormalize = true},
                };
                CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "flt_rep add topk");
                velri_plan *pl = nullptr;
                CONF_OK(velri_plan_prepare(ctx, g, nullptr, &pl), "flt_rep prep");
                CONF_OK(velri_plan_bind_weight_host(pl, tw.storage_id, hw, sizeof(hw)), "flt_rep bw");
                velri_slot *sl = nullptr;
                CONF_OK(velri_slot_create(pl, &sl), "flt_rep slot");
                float cur_x[K];
                int32_t cur_i[R];
                float cur_v[R];
                CONF_OK(velri_slot_bind_host(sl, tx.storage_id, cur_x, sizeof(cur_x)), "flt_rep bx");
                CONF_OK(velri_slot_bind_host(sl, oi.storage_id, cur_i, sizeof(cur_i)), "flt_rep bi");
                CONF_OK(velri_slot_bind_host(sl, ov.storage_id, cur_v, sizeof(cur_v)), "flt_rep bv");
                for (int step = 0; step < 3; ++step) {
                    memcpy(cur_x, hx[step], sizeof(cur_x));
                    CONF_OK(velri_slot_run(sl, nullptr, nullptr), "flt_rep run");
                    CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "flt_rep 0 B allocs");
                    if (pass == 0 && step >= 1) {
                        velri_device_caps dc;
                        if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                            dc.max_readback_bytes > 0U) {
                            CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                       "flt_rep replays captured graph");
                        }
                    }
                    memcpy(pass == 0 ? id[step] : ir[step], cur_i, sizeof(cur_i));
                    memcpy(pass == 0 ? vd[step] : vr[step], cur_v, sizeof(cur_v));
                }
                velri_slot_destroy(sl);
                velri_plan_destroy(pl);
                velri_graph_destroy(g);
            }
            for (int step = 0; step < 3; ++step) {
                for (size_t j = 0U; j < R; ++j) {
                    CONF_CHECK(id[step][j] == ir[step][j], "flt_rep index exact match");
                }
                check_f32_close(vd[step], vr[step], R, 2e-4f, 2e-4f, "flt_rep values");
            }
        }

        /* C1 regression test: [OP_A, LINEAR(r1), TOPK(r1), LINEAR(r2), TOPK(r2), OP_B] where:
         * - OP_A is an independent LINEAR in the same wave before FUSED_LINEAR_TOPK #1;
         * - FUSED_LINEAR_TOPK #1 and #2 both use atomic counters in the same wave (must use
         *   disjoint counter slices or barrier cleanly — never collide on ctr_base + 0);
         * - OP_B consumes r1's logits (written by LINEAR(r1) inside fused #1, so schedule.c sees
         *   OP_B as independent of TOPK(r2) and sets no_barrier_before=true — encoder MUST detect
         *   aliasing against earlier sub-items of the wave and emit a barrier before OP_B!). */
        {
            enum { T = 1, M_A = 64, M_R = 256, K = 64, R = 8 };
            float hx[3][K];
            for (int step = 0; step < 3; ++step) fill_f32(hx[step], K, &rng, 0.5f);
            float *hwa = (float *)calloc((size_t)M_A * K, sizeof(float));
            uint16_t *hwr1 = (uint16_t *)calloc((size_t)M_R * K, sizeof(uint16_t));
            uint16_t *hwr2 = (uint16_t *)calloc((size_t)M_R * K, sizeof(uint16_t));
            CONF_CHECK(hwa && hwr1 && hwr2, "c1 alloc");
            fill_f32(hwa, (size_t)M_A * K, &rng, 0.3f);
            fill_dtype(VELRI_DTYPE_F16, hwr1, (size_t)M_R * K, &rng, 0.35f);
            fill_dtype(VELRI_DTYPE_F16, hwr2, (size_t)M_R * K, &rng, 0.35f);

            int32_t i1d[3][R], i1r[3][R], i2d[3][R], i2r[3][R];
            float v1d[3][R], v1r[3][R], v2d[3][R], v2r[3][R];
            float yad[3][M_A], yar[3][M_A], ybd[3][M_R], ybr[3][M_R];
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "c1 g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "c1 b");
                const size_t dx[2] = {T, K}, dwa[2] = {M_A, K}, dwr[2] = {M_R, K}, do2[2] = {T, R};
                velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                velri_tensor twa = velri_b_weight(b, 30U, VELRI_DTYPE_F32, 2U, dwa);
                velri_tensor twr1 = velri_b_weight(b, 31U, VELRI_DTYPE_F16, 2U, dwr);
                velri_tensor twr2 = velri_b_weight(b, 32U, VELRI_DTYPE_F16, 2U, dwr);
                /* OP_A */
                velri_tensor ya = velri_b_linear(b, tx, twa, VELRI_TENSOR_NONE);
                velri_tensor eya = conf_export_f32(b, g, devs[pass], ya);
                /* Router 1 + TOPK 1 */
                velri_tensor log1 = velri_b_linear(b, tx, twr1, VELRI_TENSOR_NONE);
                velri_tensor oi1 = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
                velri_tensor ov1 = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
                /* Router 2 + TOPK 2 */
                velri_tensor log2 = velri_b_linear(b, tx, twr2, VELRI_TENSOR_NONE);
                velri_tensor oi2 = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
                velri_tensor ov2 = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
                CONF_OK(velri_b_status(b), "c1 b1");
                velri_b_destroy(b);

                velri_op_desc top1 = {
                    .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                    .inputs = {log1.view_id}, .outputs = {oi1.view_id, ov1.view_id},
                    .attr.topk = {.k = R, .pre_act = VELRI_TOPK_ACT_SOFTMAX, .renormalize = true},
                };
                velri_op_desc top2 = {
                    .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                    .inputs = {log2.view_id}, .outputs = {oi2.view_id, ov2.view_id},
                    .attr.topk = {.k = R, .pre_act = VELRI_TOPK_ACT_SIGMOID, .renormalize = true},
                };
                CONF_OK(velri_graph_add_op(g, &top1, devs[pass], nullptr), "c1 top1");
                CONF_OK(velri_graph_add_op(g, &top2, devs[pass], nullptr), "c1 top2");

                /* OP_B: dependent consumer reading log1 + log2 after TOPK 2 */
                velri_builder *b2 = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b2), "c1 b2");
                velri_tensor yb = velri_b_add(b2, log1, log2);
                velri_tensor eyb = conf_export_f32(b2, g, devs[pass], yb);
                CONF_OK(velri_b_status(b2), "c1 b2 st");
                velri_b_destroy(b2);

                velri_plan *pl = nullptr;
                velri_status st = velri_plan_prepare(ctx, g, nullptr, &pl);
                if (pass == 0 && st == VELRI_ERR_UNSUPPORTED) {
                    velri_graph_destroy(g);
                    supported = false;
                    break;
                }
                CONF_OK(st, "c1 prep");
                CONF_OK(velri_plan_bind_weight_host(pl, twa.storage_id, hwa, (size_t)M_A * K * 4U), "c1 bwa");
                CONF_OK(velri_plan_bind_weight_host(pl, twr1.storage_id, hwr1, (size_t)M_R * K * 2U), "c1 bwr1");
                CONF_OK(velri_plan_bind_weight_host(pl, twr2.storage_id, hwr2, (size_t)M_R * K * 2U), "c1 bwr2");
                velri_slot *sl = nullptr;
                CONF_OK(velri_slot_create(pl, &sl), "c1 slot");
                float cur_x[K], cur_ya[M_A], cur_yb[M_R], cur_v1[R], cur_v2[R];
                int32_t cur_i1[R], cur_i2[R];
                CONF_OK(velri_slot_bind_host(sl, tx.storage_id, cur_x, sizeof(cur_x)), "c1 bx");
                CONF_OK(velri_slot_bind_host(sl, eya.storage_id, cur_ya, sizeof(cur_ya)), "c1 bya");
                CONF_OK(velri_slot_bind_host(sl, oi1.storage_id, cur_i1, sizeof(cur_i1)), "c1 bi1");
                CONF_OK(velri_slot_bind_host(sl, ov1.storage_id, cur_v1, sizeof(cur_v1)), "c1 bv1");
                CONF_OK(velri_slot_bind_host(sl, oi2.storage_id, cur_i2, sizeof(cur_i2)), "c1 bi2");
                CONF_OK(velri_slot_bind_host(sl, ov2.storage_id, cur_v2, sizeof(cur_v2)), "c1 bv2");
                CONF_OK(velri_slot_bind_host(sl, eyb.storage_id, cur_yb, sizeof(cur_yb)), "c1 byb");
                for (int step = 0; step < 3; ++step) {
                    memcpy(cur_x, hx[step], sizeof(cur_x));
                    CONF_OK(velri_slot_run(sl, nullptr, nullptr), "c1 run");
                    CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "c1 0 B allocs");
                    memcpy(pass == 0 ? yad[step] : yar[step], cur_ya, sizeof(cur_ya));
                    memcpy(pass == 0 ? ybd[step] : ybr[step], cur_yb, sizeof(cur_yb));
                    memcpy(pass == 0 ? i1d[step] : i1r[step], cur_i1, sizeof(cur_i1));
                    memcpy(pass == 0 ? v1d[step] : v1r[step], cur_v1, sizeof(cur_v1));
                    memcpy(pass == 0 ? i2d[step] : i2r[step], cur_i2, sizeof(cur_i2));
                    memcpy(pass == 0 ? v2d[step] : v2r[step], cur_v2, sizeof(cur_v2));
                }
                velri_slot_destroy(sl);
                velri_plan_destroy(pl);
                velri_graph_destroy(g);
            }
            if (supported) {
                for (int step = 0; step < 3; ++step) {
                    check_f32_close(yad[step], yar[step], M_A, 2e-4f, 2e-4f, "c1 op_a");
                    check_f32_close(ybd[step], ybr[step], M_R, 5e-3f, 5e-3f, "c1 op_b_dep");
                    for (size_t j = 0U; j < R; ++j) {
                        CONF_CHECK(i1d[step][j] == i1r[step][j], "c1 topk1 idx");
                        CONF_CHECK(i2d[step][j] == i2r[step][j], "c1 topk2 idx");
                    }
                    check_f32_close(v1d[step], v1r[step], R, 2e-3f, 2e-3f, "c1 topk1 val");
                    check_f32_close(v2d[step], v2r[step], R, 2e-3f, 2e-3f, "c1 topk2 val");
                }
            }
            free(hwa); free(hwr1); free(hwr2);
        }

        /* NaN / -Inf edge cases for FUSED_LINEAR_TOPK (F32 & F16_256 paths, NONE / SOFTMAX / SIGMOID). */
        {
            enum { T = 1, M = 256, K = 64, R = 8 };
            const struct {
                velri_dtype wdt;
                velri_topk_act act;
                bool renorm;
                int pattern; /* 0 = mixed finite/-Inf/NaN, 1 = all -Inf, 2 = all NaN */
            } edge_cases[] = {
                {VELRI_DTYPE_F32, VELRI_TOPK_ACT_NONE, false, 0},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_NONE, false, 0},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_SOFTMAX, true, 0},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_SOFTMAX, false, 0},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_SIGMOID, false, 0},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_NONE, false, 1},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_SOFTMAX, true, 1},
                {VELRI_DTYPE_F32, VELRI_TOPK_ACT_NONE, false, 2},
                {VELRI_DTYPE_F16, VELRI_TOPK_ACT_SOFTMAX, true, 2},
            };
            float hx[K];
            for (size_t k = 0U; k < K; ++k) hx[k] = 0.0f;
            void *hw_f32 = calloc((size_t)M * K, sizeof(float));
            void *hw_f16 = calloc((size_t)M * K, sizeof(uint16_t));
            CONF_CHECK(hw_f32 && hw_f16, "flt edge alloc");
            for (size_t ci = 0U; ci < sizeof(edge_cases) / sizeof(edge_cases[0]); ++ci) {
                float hb[M];
                for (size_t m = 0U; m < M; ++m) {
                    if (edge_cases[ci].pattern == 0) {
                        if (m == 5U || m == 67U || m == 199U) hb[m] = NAN;
                        else if (m == 12U || m == 130U) hb[m] = -INFINITY;
                        else if (m == 3U) hb[m] = 3.0f;
                        else if (m == 70U) hb[m] = 2.5f;
                        else if (m == 200U) hb[m] = 2.5f;
                        else if (m == 150U) hb[m] = 1.0f;
                        else hb[m] = -INFINITY;
                    } else if (edge_cases[ci].pattern == 1) {
                        hb[m] = -INFINITY;
                    } else {
                        hb[m] = NAN;
                    }
                }
                int32_t id[R], ir[R];
                float vd[R], vr[R];
                int32_t *iouts[2] = {id, ir};
                float *vouts[2] = {vd, vr};
                bool supported = true;
                for (int pass = 0; pass < 2; ++pass) {
                    velri_graph *g = nullptr;
                    CONF_OK(velri_graph_create(&g), "flte g");
                    velri_builder *b = nullptr;
                    CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "flte b");
                    const size_t dx[2] = {T, K}, dw[2] = {M, K}, db[1] = {M}, do2[2] = {T, R};
                    velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
                    velri_tensor tw = velri_b_weight(b, 40U, edge_cases[ci].wdt, 2U, dw);
                    velri_tensor tb = velri_b_weight(b, 41U, VELRI_DTYPE_F32, 1U, db);
                    velri_tensor logits = velri_b_linear(b, tx, tw, tb);
                    velri_tensor oi = velri_b_output(b, VELRI_DTYPE_I32, 2U, do2);
                    velri_tensor ov = velri_b_output(b, VELRI_DTYPE_F32, 2U, do2);
                    CONF_OK(velri_b_status(b), "flte st");
                    velri_b_destroy(b);
                    velri_op_desc top = {
                        .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                        .inputs = {logits.view_id}, .outputs = {oi.view_id, ov.view_id},
                        .attr.topk = {.k = R, .pre_act = edge_cases[ci].act,
                                      .renormalize = edge_cases[ci].renorm},
                    };
                    CONF_OK(velri_graph_add_op(g, &top, devs[pass], nullptr), "flte topk");
                    conf_bind_list bl = {0};
                    bind_add_io(&bl, tx.storage_id, hx, sizeof(hx));
                    bind_add_weight(&bl, tw.storage_id,
                                    (edge_cases[ci].wdt == VELRI_DTYPE_F16) ? hw_f16 : hw_f32,
                                    (size_t)M * K * velri_dtype_bytes(edge_cases[ci].wdt));
                    bind_add_weight(&bl, tb.storage_id, hb, sizeof(hb));
                    bind_add_io(&bl, oi.storage_id, iouts[pass], sizeof(id));
                    bind_add_io(&bl, ov.storage_id, vouts[pass], sizeof(vd));
                    velri_status st = run_graph_once(ctx, g, &bl, nullptr, nullptr, devs[pass]);
                    velri_graph_destroy(g);
                    if (pass == 0 && st == VELRI_ERR_UNSUPPORTED &&
                        edge_cases[ci].wdt != VELRI_DTYPE_F32) {
                        supported = false;
                        break;
                    }
                    CONF_OK(st, "flte run");
                }
                if (supported) {
                    for (size_t j = 0U; j < R; ++j) {
                        CONF_CHECK(id[j] == ir[j], "flte idx exact match");
                        if (isnan(vr[j])) {
                            CONF_CHECK(isnan(vd[j]), "flte nan match");
                        } else if (isinf(vr[j])) {
                            CONF_CHECK(isinf(vd[j]) && ((vd[j] < 0.0f) == (vr[j] < 0.0f)),
                                       "flte inf match");
                        } else {
                            CONF_CHECK(fabsf(vd[j] - vr[j]) <= 2e-4f, "flte val match");
                        }
                    }
                }
            }
            free(hw_f32);
            free(hw_f16);
        }

        /* Direct HOST_CACHED output arena (>256 KiB) + zero-copy output_borrow_out across
         * consecutive captured-graph replays (verifies 0 B allocs and skip of host memcpy). */
        {
            enum { T = 1, M = 70000, K = 16 };
            float hx[3][K];
            for (int step = 0; step < 3; ++step) fill_f32(hx[step], K, &rng, 0.5f);
            float *hw = (float *)calloc((size_t)M * K, sizeof(float));
            float *yd = (float *)calloc((size_t)M, sizeof(float));
            float *yr = (float *)calloc((size_t)M, sizeof(float));
            CONF_CHECK(hw && yd && yr, "borrow alloc");
            fill_f32(hw, (size_t)M * K, &rng, 0.25f);

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "borrow g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, dev, dev, &b), "borrow b");
            const size_t dx[2] = {T, K}, dw[2] = {M, K};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            velri_tensor tw = velri_b_weight(b, 22U, VELRI_DTYPE_F32, 2U, dw);
            velri_tensor ty = conf_export_f32(b, g, dev, velri_b_linear(b, tx, tw, VELRI_TENSOR_NONE));
            CONF_OK(velri_b_status(b), "borrow st");
            velri_b_destroy(b);

            velri_plan *pl = nullptr;
            CONF_OK(velri_plan_prepare(ctx, g, nullptr, &pl), "borrow prep");
            CONF_OK(velri_plan_bind_weight_host(pl, tw.storage_id, hw, (size_t)M * K * sizeof(float)),
                    "borrow bw");
            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "borrow slot");
            float cur_x[K];
            CONF_OK(velri_slot_bind_host(sl, tx.storage_id, cur_x, sizeof(cur_x)), "borrow bx");
            CONF_OK(velri_slot_bind_host(sl, ty.storage_id, yd, (size_t)M * sizeof(float)),
                    "borrow by");

            for (int step = 0; step < 3; ++step) {
                memcpy(cur_x, hx[step], sizeof(cur_x));
                yd[0] = 12345.0f;
                const void *borrowed = nullptr;
                velri_step_params sp = {.output_borrow_out = &borrowed};
                CONF_OK(velri_slot_run(sl, &sp, nullptr), "borrow run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "borrow 0 B allocs");
                const float *got = borrowed ? (const float *)borrowed : yd;
                if (borrowed) {
                    CONF_CHECK(yd[0] == 12345.0f, "borrow skipped user-buffer memcpy");
                }
                for (size_t m = 0U; m < M; ++m) {
                    float acc = 0.0f;
                    for (size_t k = 0U; k < K; ++k) acc += hx[step][k] * hw[m * K + k];
                    yr[m] = acc;
                }
                check_f32_close(got, yr, M, 2e-4f, 2e-4f, "borrow logits match");
            }
            /* Verify normal copy path still populates user_bindings when output_borrow_out=null. */
            memcpy(cur_x, hx[0], sizeof(cur_x));
            yd[0] = 12345.0f;
            CONF_OK(velri_slot_run(sl, nullptr, nullptr), "borrow copy fallback");
            for (size_t m = 0U; m < M; ++m) {
                float acc = 0.0f;
                for (size_t k = 0U; k < K; ++k) acc += hx[0][k] * hw[m * K + k];
                yr[m] = acc;
            }
            check_f32_close(yd, yr, M, 2e-4f, 2e-4f, "borrow copy fallback match");

            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(g);
            free(hw); free(yd); free(yr);
        }
    }

    /* 4. GQA-4 d=256 sparse SDPA (tests 2-slab warp merge + 2-barrier bitset dedup) */
    {
        enum { NH = 8, NKVH = 2, DIM = 256, BLK = 4, BLOCKS = 8 };
        const uint32_t positions[2] = {12U, 45U}; /* dense fast-path (<32) & sparse bitset (>32) */
        for (int pi = 0; pi < 2; ++pi) {
            const uint32_t pos = positions[pi];
            const size_t cap = (size_t)pos + 2U;
            float *hq = (float *)calloc(NH * DIM, sizeof(float));
            float *hk = (float *)calloc(NKVH * DIM, sizeof(float));
            float *hv = (float *)calloc(NKVH * DIM, sizeof(float));
            int32_t hsb[BLOCKS] = {5, 2, -1, 5, 9, 0, 9, 3}; /* unsorted + dupes + invalid */
            float *kc0 = (float *)calloc(cap * NKVH * DIM, sizeof(float));
            float *vc0 = (float *)calloc(cap * NKVH * DIM, sizeof(float));
            float *kc = (float *)calloc(cap * NKVH * DIM, sizeof(float));
            float *vc = (float *)calloc(cap * NKVH * DIM, sizeof(float));
            float *yd = (float *)calloc(NH * DIM, sizeof(float));
            float *yr = (float *)calloc(NH * DIM, sizeof(float));
            fill_f32(hq, NH * DIM, &rng, 0.5f);
            fill_f32(hk, NKVH * DIM, &rng, 0.5f);
            fill_f32(hv, NKVH * DIM, &rng, 0.5f);
            fill_f32(kc0, cap * NKVH * DIM, &rng, 0.4f);
            fill_f32(vc0, cap * NKVH * DIM, &rng, 0.4f);
            float *outs[2] = {yd, yr};
            for (int pass = 0; pass < 2; ++pass) {
                memcpy(kc, kc0, cap * NKVH * DIM * sizeof(float));
                memcpy(vc, vc0, cap * NKVH * DIM * sizeof(float));
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "gqa4_sp g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "gqa4_sp b");
                const size_t dq[2] = {1U, NH * DIM}, dkv[2] = {1U, NKVH * DIM};
                const size_t dcache[3] = {cap, NKVH, DIM}, dsb[2] = {1U, BLOCKS};
                velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
                velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
                velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
                velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
                tq.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tsb.is_seq_dynamic = true;
                velri_tensor tkc = velri_b_state_ex(b, 30U, VELRI_DTYPE_F32, 3U, dcache, 0U);
                velri_tensor tvc = velri_b_state_ex(b, 31U, VELRI_DTYPE_F32, 3U, dcache, 0U);
                velri_sdpa_params cfg = {
                    .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DIM, .head_dim_v = DIM,
                    .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = true,
                };
                velri_tensor ty = conf_export_f32(
                    b, g, devs[pass], velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &cfg));
                CONF_OK(velri_b_status(b), "gqa4_sp st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tq.storage_id, hq, NH * DIM * sizeof(float));
                bind_add_io(&bl, tk.storage_id, hk, NKVH * DIM * sizeof(float));
                bind_add_io(&bl, tv.storage_id, hv, NKVH * DIM * sizeof(float));
                bind_add_io(&bl, tsb.storage_id, hsb, sizeof(hsb));
                bind_add_state(&bl, tkc.storage_id, kc, cap * NKVH * DIM * sizeof(float));
                bind_add_state(&bl, tvc.storage_id, vc, cap * NKVH * DIM * sizeof(float));
                bind_add_io(&bl, ty.storage_id, outs[pass], NH * DIM * sizeof(float));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U,
                                        .has_kv_len = true, .kv_len_override = pos};
                CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "gqa4_sp run");
                velri_graph_destroy(g);
            }
            check_f32_close(yd, yr, NH * DIM, 1e-4f, 1e-4f, "sdpa_sparse_gqa4_d256");
            free(hq); free(hk); free(hv); free(kc0); free(vc0); free(kc); free(vc); free(yd); free(yr);
        }
    }

    /* 5. FUSED_QK_NORM_ROPE (Pattern A: RMS+RMS+ROPE_QK; Pattern B: RMS+ROPE; Pattern C: RMS+ROPE+SLICE_WRITE F16KV) */
    {
        enum { MAX_T = 5, NQ = 4, NK = 2, HD = 64, RD = 32, CAP = 16 };
        float hq[MAX_T * NQ * HD], hk[MAX_T * NK * HD], hwq[HD], hwk[HD];
        float hcos[CAP * (RD / 2)], hsin[CAP * (RD / 2)];
        fill_f32(hq, MAX_T * NQ * HD, &rng, 0.7f);
        fill_f32(hk, MAX_T * NK * HD, &rng, 0.7f);
        fill_f32(hwq, HD, &rng, 0.5f);
        fill_f32(hwk, HD, &rng, 0.5f);
        for (size_t p = 0U; p < CAP; ++p) {
            for (size_t i = 0U; i < RD / 2U; ++i) {
                float ang = (float)(p + 1U) * (0.05f * (float)(i + 1U));
                hcos[p * (RD / 2U) + i] = cosf(ang);
                hsin[p * (RD / 2U) + i] = sinf(ang);
            }
        }
        /* Pattern A: decode (T=1) & prefill (T=5) partial RoPE + unit_offset */
        const uint32_t ts[2] = {1U, MAX_T};
        for (int ti = 0; ti < 2; ++ti) {
            const uint32_t at = ts[ti];
            float qd[MAX_T * NQ * HD] = {0}, qr[MAX_T * NQ * HD] = {0};
            float kd[MAX_T * NK * HD] = {0}, kr[MAX_T * NK * HD] = {0};
            float *qouts[2] = {qd, qr}, *kouts[2] = {kd, kr};
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "qknrA g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "qknrA b");
                const size_t dq[2] = {MAX_T, NQ * HD}, dk[2] = {MAX_T, NK * HD};
                const size_t dw[1] = {HD}, dcs[2] = {CAP, RD / 2U};
                velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
                velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dk);
                tq.is_seq_dynamic = tk.is_seq_dynamic = true;
                velri_tensor twq = velri_b_weight(b, 40U, VELRI_DTYPE_F32, 1U, dw);
                velri_tensor twk = velri_b_weight(b, 41U, VELRI_DTYPE_F32, 1U, dw);
                velri_tensor tc = velri_b_weight(b, 42U, VELRI_DTYPE_F32, 2U, dcs);
                velri_tensor ts_w = velri_b_weight(b, 43U, VELRI_DTYPE_F32, 2U, dcs);
                velri_tensor qn = velri_b_rmsnorm_grouped(b, tq, twq, NQ, 1e-6f, true);
                velri_tensor kn = velri_b_rmsnorm_grouped(b, tk, twk, NK, 1e-6f, true);
                velri_tensor q3 = velri_b_reshape_2d_to_3d(b, qn, NQ, HD);
                velri_tensor k3 = velri_b_reshape_2d_to_3d(b, kn, NK, HD);
                velri_rope_qk_params rp = {
                    .rotary_dim = RD, .pos_offset = 0U, .mode = VELRI_ROPE_HALF, .inplace = true};
                velri_tensor qo = VELRI_TENSOR_NONE, ko = VELRI_TENSOR_NONE;
                CONF_CHECK(velri_region_rope_qk(b, q3, k3, tc, ts_w, &rp, &qo, &ko), "qknrA rope");
                velri_tensor eq = conf_export_f32(b, g, devs[pass], velri_b_reshape_3d_to_2d(b, qo));
                velri_tensor ek = conf_export_f32(b, g, devs[pass], velri_b_reshape_3d_to_2d(b, ko));
                CONF_OK(velri_b_status(b), "qknrA st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tq.storage_id, hq, sizeof(hq));
                bind_add_io(&bl, tk.storage_id, hk, sizeof(hk));
                bind_add_weight(&bl, twq.storage_id, hwq, sizeof(hwq));
                bind_add_weight(&bl, twk.storage_id, hwk, sizeof(hwk));
                bind_add_weight(&bl, tc.storage_id, hcos, sizeof(hcos));
                bind_add_weight(&bl, ts_w.storage_id, hsin, sizeof(hsin));
                bind_add_io(&bl, eq.storage_id, qouts[pass], sizeof(qd));
                bind_add_io(&bl, ek.storage_id, kouts[pass], sizeof(kd));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = at,
                                        .has_pos_offset = true, .pos_offset_override = 3U};
                CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "qknrA run");
                velri_graph_destroy(g);
            }
            check_f32_close(qd, qr, (size_t)at * NQ * HD, 1e-4f, 1e-4f, "fused_qknr_A_q");
            check_f32_close(kd, kr, (size_t)at * NK * HD, 1e-4f, 1e-4f, "fused_qknr_A_k");
        }
        /* Pattern C: RMSNorm + RoPE + SLICE_WRITE (F32 & F16 KV cache, stride_div=4) */
        for (int f16kv = 0; f16kv < 2; ++f16kv) {
            const velri_dtype kdt = f16kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
            const size_t max_b = 4U;
            void *cd = calloc(max_b * HD, velri_dtype_bytes(kdt));
            void *cr = calloc(max_b * HD, velri_dtype_bytes(kdt));
            void *c_outs[2] = {cd, cr};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "qknrC g");
                velri_builder *b = nullptr;
                CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "qknrC b");
                const size_t dk[2] = {1U, HD}, dw[1] = {HD}, dcs[2] = {CAP, RD / 2U};
                const size_t dcache[3] = {max_b, 1U, HD};
                velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dk);
                tk.is_seq_dynamic = true;
                velri_tensor twk = velri_b_weight(b, 44U, VELRI_DTYPE_F32, 1U, dw);
                velri_tensor tc = velri_b_weight(b, 45U, VELRI_DTYPE_F32, 2U, dcs);
                velri_tensor ts_w = velri_b_weight(b, 46U, VELRI_DTYPE_F32, 2U, dcs);
                velri_tensor tcache = velri_b_state_ex(b, 47U, kdt, 3U, dcache, 0U);
                velri_tensor kn = velri_b_rmsnorm_grouped(b, tk, twk, 1U, 1e-6f, false);
                velri_tensor k3 = velri_b_reshape_2d_to_3d(b, kn, 1U, HD);
                velri_tensor krp = velri_b_rope_inplace(b, k3, tc, ts_w, RD, 0U, VELRI_ROPE_HALF);
                (void)velri_b_slice_write_strided(b, velri_b_reshape_3d_to_2d(b, krp), tcache, 4U,
                                                  16U);
                CONF_OK(velri_b_status(b), "qknrC st");
                velri_b_destroy(b);

                conf_bind_list bl = {0};
                bind_add_io(&bl, tk.storage_id, hk, HD * sizeof(float));
                bind_add_weight(&bl, twk.storage_id, hwk, sizeof(hwk));
                bind_add_weight(&bl, tc.storage_id, hcos, sizeof(hcos));
                bind_add_weight(&bl, ts_w.storage_id, hsin, sizeof(hsin));
                bind_add_state(&bl, tcache.storage_id, c_outs[pass],
                               max_b * HD * velri_dtype_bytes(kdt));
                velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U,
                                        .has_pos_offset = true, .pos_offset_override = 8U,
                                        .has_kv_len = true, .kv_len_override = 8U};
                velri_status rst = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
                velri_graph_destroy(g);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && f16kv) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "qknrC run");
            }
            if (supported) {
                if (f16kv) {
                    float fd[4 * HD], fr[4 * HD];
                    const uint16_t *ud = (const uint16_t *)cd, *ur = (const uint16_t *)cr;
                    for (size_t i = 0U; i < max_b * HD; ++i) {
                        fd[i] = velri_f16_to_f32_scalar(ud[i]);
                        fr[i] = velri_f16_to_f32_scalar(ur[i]);
                    }
                    check_f32_close(fd, fr, max_b * HD, 2e-3f, 2e-3f, "fused_qknr_C_f16");
                } else {
                    check_f32_close((const float *)cd, (const float *)cr, max_b * HD, 1e-4f, 1e-4f,
                                    "fused_qknr_C_f32");
                }
            }
            free(cd); free(cr);
        }
    }

    /* 6. DELTA_RULE_DECODE_GATED: DELTA_RULE(T=1) + GATED_RMSNORM (in-place & out-of-place, w/ & w/o weight) */
    for (int ci = 0; ci < 2; ++ci) {
        enum { NKH = 2, NVH = 4, DK = 32, DV = 64 };
        const bool inplace = (ci == 0);
        const bool has_w = (ci == 0);
        float hq[NKH * DK], hk[NKH * DK], hv[NVH * DV], hz[NVH * DV], hg[NVH], hb[NVH], hw[DV];
        float s0[NVH * DK * DV], sd[NVH * DK * DV], sr[NVH * DK * DV];
        float yd[NVH * DV] = {0}, yr[NVH * DV] = {0};
        fill_f32(hq, NKH * DK, &rng, 0.5f);
        fill_f32(hk, NKH * DK, &rng, 0.5f);
        fill_f32(hv, NVH * DV, &rng, 0.5f);
        fill_f32(hz, NVH * DV, &rng, 0.8f);
        fill_f32(hw, DV, &rng, 0.5f);
        fill_f32(s0, NVH * DK * DV, &rng, 0.3f);
        for (size_t i = 0U; i < NVH; ++i) {
            hg[i] = -0.05f - 0.1f * (float)i;
            hb[i] = 0.2f + 0.15f * (float)i;
        }
        float *youts[2] = {yd, yr}, *souts[2] = {sd, sr};
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(souts[pass], s0, sizeof(s0));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "drg g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "drg b");
            const size_t dqk[2] = {1U, NKH * DK}, dv_s[2] = {1U, NVH * DV}, dgb[2] = {1U, NVH};
            const size_t dst[3] = {NVH, DK, DV}, dw[1] = {DV};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dv_s);
            velri_tensor tz = velri_b_input(b, VELRI_DTYPE_F32, 2U, dv_s);
            velri_tensor tg = velri_b_input(b, VELRI_DTYPE_F32, 2U, dgb);
            velri_tensor tb = velri_b_input(b, VELRI_DTYPE_F32, 2U, dgb);
            velri_tensor tw = has_w ? velri_b_weight(b, 50U, VELRI_DTYPE_F32, 1U, dw)
                                    : VELRI_TENSOR_NONE;
            velri_tensor ts = velri_b_state_ex(b, 51U, VELRI_DTYPE_F32, 3U, dst, 0U);
            velri_tensor dry =
                velri_b_delta_rule(b, tq, tk, tv, tg, tb, ts, NKH, NVH, DK, DV, 1e-6f, 0.0f, true);
            velri_gated_rmsnorm_params gp = {
                .num_groups = NVH, .eps = 1e-6f, .unit_offset = has_w,
                .act_kind = VELRI_ACT_SILU, .inplace_x = inplace};
            velri_tensor gy = conf_export_f32(b, g, devs[pass],
                                              velri_region_gated_rmsnorm(b, dry, tz, tw, &gp));
            CONF_OK(velri_b_status(b), "drg st");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, sizeof(hq));
            bind_add_io(&bl, tk.storage_id, hk, sizeof(hk));
            bind_add_io(&bl, tv.storage_id, hv, sizeof(hv));
            bind_add_io(&bl, tz.storage_id, hz, sizeof(hz));
            bind_add_io(&bl, tg.storage_id, hg, sizeof(hg));
            bind_add_io(&bl, tb.storage_id, hb, sizeof(hb));
            if (has_w) bind_add_weight(&bl, tw.storage_id, hw, sizeof(hw));
            bind_add_state(&bl, ts.storage_id, souts[pass], sizeof(s0));
            bind_add_io(&bl, gy.storage_id, youts[pass], sizeof(yd));
            CONF_OK(run_graph_once(ctx, g, &bl, nullptr, nullptr, devs[pass]), "drg run");
            velri_graph_destroy(g);
        }
        check_f32_close(yd, yr, NVH * DV, 2e-4f, 2e-4f, "delta_rule_decode_gated_y");
        check_f32_close(sd, sr, NVH * DK * DV, 2e-4f, 2e-4f, "delta_rule_decode_gated_state");
    }

    /* 7. FUSED_GATED_ADD_RMSNORM: 6-item GATED_RESIDUAL + STREAM_COMBINE + STREAM_MIX */
    for (int wi = 0; wi < 2; ++wi) {
        enum { G = 4, D = 64, GD = G * D, R = 32 };
        const velri_dtype wdt = (wi == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_F16;
        float hx[D], hs[D], hm[D], hgb[1], hinj0[G], hnw[GD];
        float hres0[GD], hres_d[GD], hres_r[GD];
        float yd[D] = {0}, yr[D] = {0}, id[G] = {0}, ir[G] = {0};
        uint8_t hgw[D * 4], hwd[R * GD * 4], hwu[GD * R * 4], hwi[G * GD * 4];
        fill_f32(hx, D, &rng, 0.5f);
        fill_f32(hs, D, &rng, 0.5f);
        fill_f32(hm, D, &rng, 0.5f);
        fill_f32(hgb, 1U, &rng, 0.2f);
        fill_f32(hinj0, G, &rng, 0.6f);
        fill_f32(hnw, GD, &rng, 0.5f);
        fill_f32(hres0, GD, &rng, 0.5f);
        fill_dtype(wdt, hgw, D, &rng, 0.4f);
        fill_dtype(wdt, hwd, (size_t)R * GD, &rng, 0.2f);
        fill_dtype(wdt, hwu, (size_t)GD * R, &rng, 0.2f);
        fill_dtype(wdt, hwi, (size_t)G * GD, &rng, 0.2f);

        float *youts[2] = {yd, yr}, *iouts[2] = {id, ir}, *routs[2] = {hres_d, hres_r};
        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(routs[pass], hres0, sizeof(hres0));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "fgar g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "fgar b");
            const size_t dd[2] = {1U, D}, dgw[2] = {1U, D}, dgb[1] = {1U};
            const size_t dgd[2] = {1U, GD}, dinj[2] = {1U, G}, dnw[1] = {GD};
            const size_t dwd[2] = {R, GD}, dwu[2] = {GD, R}, dwi[2] = {G, GD};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
            velri_tensor tsh = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
            velri_tensor tmoe = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
            velri_tensor tinj = velri_b_input(b, VELRI_DTYPE_F32, 2U, dinj);
            velri_tensor tgw = velri_b_weight(b, 60U, wdt, 2U, dgw);
            velri_tensor tgb = (wi == 1) ? velri_b_weight(b, 61U, VELRI_DTYPE_F32, 1U, dgb)
                                         : VELRI_TENSOR_NONE;
            velri_tensor tnw = velri_b_weight(b, 62U, VELRI_DTYPE_F32, 1U, dnw);
            velri_tensor twd = velri_b_weight(b, 63U, wdt, 2U, dwd);
            velri_tensor twu = velri_b_weight(b, 64U, wdt, 2U, dwu);
            velri_tensor twi = velri_b_weight(b, 65U, wdt, 2U, dwi);
            velri_tensor tres = velri_b_state_ex(b, 66U, VELRI_DTYPE_F32, 2U, dgd, 0U);

            velri_tensor sg = velri_b_linear(b, tx, tgw, tgb);
            velri_tensor ga = velri_b_activation_inplace(b, sg, VELRI_ACT_SIGMOID);
            velri_tensor mul3 = velri_b_axis_op(
                b, velri_b_reshape_2d_to_3d(b, tsh, 1U, D),
                velri_b_reshape_2d_to_3d(b, ga, 1U, 1U), VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
            velri_tensor blk = velri_b_add(b, tmoe, velri_b_reshape_3d_to_2d(b, mul3));
            velri_tensor upd = velri_region_stream_combine(b, tres, blk, tinj, G);
            velri_stream_mix_params smp = {
                .num_streams = G, .eps = 1e-6f, .unit_offset = (wi == 1),
                .down_scale = 0.5f, .inject_in_scale = 0.5f, .inject_out_scale = 2.0f,
                .has_inject = true};
            velri_tensor out_inj = VELRI_TENSOR_NONE;
            velri_tensor mix_y = velri_region_stream_mix(b, upd, tnw, twd, twu, twi, &smp, &out_inj);
            velri_tensor ey = conf_export_f32(b, g, devs[pass], mix_y);
            velri_tensor ei = conf_export_f32(b, g, devs[pass], out_inj);
            CONF_OK(velri_b_status(b), "fgar st");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tx.storage_id, hx, sizeof(hx));
            bind_add_io(&bl, tsh.storage_id, hs, sizeof(hs));
            bind_add_io(&bl, tmoe.storage_id, hm, sizeof(hm));
            bind_add_io(&bl, tinj.storage_id, hinj0, sizeof(hinj0));
            bind_add_weight(&bl, tgw.storage_id, hgw, (size_t)D * velri_dtype_bytes(wdt));
            if (wi == 1) bind_add_weight(&bl, tgb.storage_id, hgb, sizeof(hgb));
            bind_add_weight(&bl, tnw.storage_id, hnw, sizeof(hnw));
            bind_add_weight(&bl, twd.storage_id, hwd, (size_t)R * GD * velri_dtype_bytes(wdt));
            bind_add_weight(&bl, twu.storage_id, hwu, (size_t)GD * R * velri_dtype_bytes(wdt));
            bind_add_weight(&bl, twi.storage_id, hwi, (size_t)G * GD * velri_dtype_bytes(wdt));
            bind_add_state(&bl, tres.storage_id, routs[pass], sizeof(hres0));
            bind_add_io(&bl, ey.storage_id, youts[pass], sizeof(yd));
            bind_add_io(&bl, ei.storage_id, iouts[pass], sizeof(id));
            velri_status rst = run_graph_once(ctx, g, &bl, nullptr, nullptr, devs[pass]);
            velri_graph_destroy(g);
            if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wi == 1) {
                supported = false;
                break;
            }
            CONF_OK(rst, "fgar run");
        }
        if (supported) {
            float tol = (wi == 0) ? 2e-4f : 2e-3f;
            check_f32_close(yd, yr, D, tol, tol, "fused_gated_add_rmsnorm_y");
            check_f32_close(id, ir, G, tol, tol, "fused_gated_add_rmsnorm_inj");
            check_f32_close(hres_d, hres_r, GD, tol, tol, "fused_gated_add_rmsnorm_streams");
        }
    }

    /* 8. D5 GDN_GATE_CONV1D: RECURRENT_GATE + CONV1D_ACT(SiLU) multi-step captured replay */
    for (int wi = 0; wi < 2; ++wi) {
        enum { D = 64, NH = 8, CH = 192, KSIZE = 4, STEPS = 3 };
        const velri_dtype gw_dt = (wi == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_F16;
        const velri_dtype cw_dt = (wi == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_BF16;
        float hx[STEPS][D], hcx[STEPS][CH], hdtb[NH], halog[NH];
        float hcs0[CH * (KSIZE - 1)], hcs_d[CH * (KSIZE - 1)], hcs_r[CH * (KSIZE - 1)];
        float bd[STEPS][NH], br[STEPS][NH], gd[STEPS][NH], gr[STEPS][NH];
        float cyd[STEPS][CH], cyr[STEPS][CH];
        uint8_t hwb[NH * D * 4], hwa[NH * D * 4], hcw[CH * KSIZE * 4];
        for (int s = 0; s < STEPS; ++s) {
            fill_f32(hx[s], D, &rng, 0.5f);
            fill_f32(hcx[s], CH, &rng, 0.5f);
        }
        fill_f32(hdtb, NH, &rng, 0.4f);
        fill_f32(halog, NH, &rng, 0.4f);
        fill_f32(hcs0, CH * (KSIZE - 1), &rng, 0.4f);
        fill_dtype(gw_dt, hwb, NH * D, &rng, 0.35f);
        fill_dtype(gw_dt, hwa, NH * D, &rng, 0.35f);
        fill_dtype(cw_dt, hcw, CH * KSIZE, &rng, 0.35f);

        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "gdn_gc g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "gdn_gc b");
            const size_t dx[2] = {1U, D}, dwg[2] = {NH, D}, dnh[3] = {1U, 1U, NH};
            const size_t dcx[2] = {1U, CH}, dcw[2] = {CH, KSIZE}, dcs[2] = {CH, KSIZE - 1U};
            velri_tensor tx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dx);
            velri_tensor tcx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dcx);
            velri_tensor twb = velri_b_weight(b, 70U, gw_dt, 2U, dwg);
            velri_tensor twa = velri_b_weight(b, 71U, gw_dt, 2U, dwg);
            velri_tensor tdtb = velri_b_weight(b, 72U, VELRI_DTYPE_F32, 3U, dnh);
            velri_tensor talog = velri_b_weight(b, 73U, VELRI_DTYPE_F32, 3U, dnh);
            velri_tensor tcw = velri_b_weight(b, 74U, cw_dt, 2U, dcw);
            velri_tensor tcs = velri_b_state_ex(b, 75U, VELRI_DTYPE_F32, 2U, dcs, 0U);
            velri_tensor tbeta = VELRI_TENSOR_NONE, tg = VELRI_TENSOR_NONE;
            CONF_CHECK(velri_region_recurrent_gate(b, tx, twb, twa, tdtb, talog, &tbeta, &tg),
                       "gdn_gc emit gate");
            velri_tensor tcy =
                velri_region_conv1d_act(b, tcx, tcw, tcs, KSIZE, 1U, VELRI_ACT_SILU);
            velri_tensor eb = conf_export_f32(b, g, devs[pass], tbeta);
            velri_tensor eg = conf_export_f32(b, g, devs[pass], tg);
            velri_tensor ecy = conf_export_f32(b, g, devs[pass], tcy);
            CONF_OK(velri_b_status(b), "gdn_gc st");
            velri_b_destroy(b);

            velri_plan *pl = nullptr;
            velri_status pst = velri_plan_prepare(ctx, g, nullptr, &pl);
            if (pass == 0 && pst == VELRI_ERR_UNSUPPORTED && wi == 1) {
                velri_graph_destroy(g);
                supported = false;
                break;
            }
            CONF_OK(pst, "gdn_gc prep");
            CONF_OK(velri_plan_bind_weight_host(pl, twb.storage_id, hwb,
                                                NH * D * velri_dtype_bytes(gw_dt)),
                    "gdn_gc bwb");
            CONF_OK(velri_plan_bind_weight_host(pl, twa.storage_id, hwa,
                                                NH * D * velri_dtype_bytes(gw_dt)),
                    "gdn_gc bwa");
            CONF_OK(velri_plan_bind_weight_host(pl, tdtb.storage_id, hdtb, sizeof(hdtb)),
                    "gdn_gc bdt");
            CONF_OK(velri_plan_bind_weight_host(pl, talog.storage_id, halog, sizeof(halog)),
                    "gdn_gc bal");
            CONF_OK(velri_plan_bind_weight_host(pl, tcw.storage_id, hcw,
                                                CH * KSIZE * velri_dtype_bytes(cw_dt)),
                    "gdn_gc bcw");
            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "gdn_gc slot");
            float cur_x[D], cur_cx[CH], cur_b[NH], cur_g[NH], cur_cy[CH];
            float *cur_cs = (pass == 0) ? hcs_d : hcs_r;
            memcpy(cur_cs, hcs0, sizeof(hcs0));
            CONF_OK(velri_slot_bind_host(sl, tx.storage_id, cur_x, sizeof(cur_x)), "gdn_gc bx");
            CONF_OK(velri_slot_bind_host(sl, tcx.storage_id, cur_cx, sizeof(cur_cx)), "gdn_gc bcx");
            CONF_OK(velri_slot_bind_host(sl, tcs.storage_id, cur_cs, sizeof(hcs0)), "gdn_gc bcs");
            CONF_OK(velri_slot_bind_host(sl, eb.storage_id, cur_b, sizeof(cur_b)), "gdn_gc bb");
            CONF_OK(velri_slot_bind_host(sl, eg.storage_id, cur_g, sizeof(cur_g)), "gdn_gc bg");
            CONF_OK(velri_slot_bind_host(sl, ecy.storage_id, cur_cy, sizeof(cur_cy)), "gdn_gc bcy");
            CONF_OK(velri_slot_sync_state_from_host(sl, tcs.storage_id), "gdn_gc sync_in");
            for (int s = 0; s < STEPS; ++s) {
                memcpy(cur_x, hx[s], sizeof(cur_x));
                memcpy(cur_cx, hcx[s], sizeof(cur_cx));
                velri_status rst = velri_slot_run(sl, nullptr, nullptr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && wi == 1) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "gdn_gc run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "gdn_gc 0 B allocs");
                if (pass == 0 && s >= 1) {
                    velri_device_caps dc;
                    if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                        dc.max_readback_bytes > 0U) {
                        CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                   "gdn_gc replays captured graph");
                    }
                }
                memcpy(pass == 0 ? bd[s] : br[s], cur_b, sizeof(cur_b));
                memcpy(pass == 0 ? gd[s] : gr[s], cur_g, sizeof(cur_g));
                memcpy(pass == 0 ? cyd[s] : cyr[s], cur_cy, sizeof(cur_cy));
            }
            if (supported) {
                CONF_OK(velri_slot_sync_state_to_host(sl, tcs.storage_id), "gdn_gc sync_out");
            }
            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(g);
            if (!supported) break;
        }
        if (supported) {
            const float tol = (wi == 0) ? 2e-4f : 5e-3f;
            for (int s = 0; s < STEPS; ++s) {
                check_f32_close(bd[s], br[s], NH, tol, tol, "gdn_gate_conv1d_beta");
                check_f32_close(gd[s], gr[s], NH, tol, tol, "gdn_gate_conv1d_g");
                check_f32_close(cyd[s], cyr[s], CH, tol, tol, "gdn_gate_conv1d_cy");
            }
            check_f32_close(hcs_d, hcs_r, CH * (KSIZE - 1), tol, tol, "gdn_gate_conv1d_state");
        }
    }

    /* 9. D4.1 QSA_IDX_QK_PREP: 6-op RMS+ROPE(Q) + CONV1D+RMS+ROPE+SLICE_WRITE(K) across comp=4 */
    for (int ci = 0; ci < 2; ++ci) {
        enum { NQ = 4, HD = 128, COMP = 4, POOL_CAP = 8, MAX_CTX = POOL_CAP * COMP, STEPS = 5 };
        const uint32_t rdim = (ci == 0) ? 64U : 128U;
        const velri_rope_mode mode = (ci == 0) ? VELRI_ROPE_INTERLEAVED : VELRI_ROPE_HALF;
        const bool uoff = (ci == 0);
        const velri_dtype pool_dt = (ci == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_F16;
        const size_t pool_elems = (size_t)POOL_CAP * HD;
        const size_t pool_bytes = pool_elems * velri_dtype_bytes(pool_dt);

        float hqk[STEPS][(NQ + 1) * HD], hwq[HD], hwk[HD], hmw[HD * COMP];
        float hcos[MAX_CTX * (HD / 2)], hsin[MAX_CTX * (HD / 2)];
        float hcs0[HD * (COMP - 1)], hcs_d[HD * (COMP - 1)], hcs_r[HD * (COMP - 1)];
        float qod[STEPS][NQ * HD], qor[STEPS][NQ * HD];
        void *pool0 = calloc(1U, pool_bytes);
        void *pool_d = calloc(1U, pool_bytes);
        void *pool_r = calloc(1U, pool_bytes);
        for (int s = 0; s < STEPS; ++s) fill_f32(hqk[s], (NQ + 1) * HD, &rng, 0.6f);
        fill_f32(hwq, HD, &rng, 0.5f);
        fill_f32(hwk, HD, &rng, 0.5f);
        fill_f32(hmw, HD * COMP, &rng, 0.35f);
        fill_f32(hcs0, HD * (COMP - 1), &rng, 0.4f);
        fill_rope_tables(hcos, hsin, MAX_CTX, rdim / 2U);
        fill_dtype(pool_dt, pool0, pool_elems, &rng, 0.25f);

        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "qsa_idx g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "qsa_idx b");
            const size_t dqk[2] = {1U, (size_t)(NQ + 1U) * HD}, dw[1] = {HD};
            const size_t dmw[2] = {HD, COMP}, dcs[2] = {HD, COMP - 1U};
            const size_t dtbl[2] = {MAX_CTX, rdim / 2U}, dpool[3] = {POOL_CAP, 1U, HD};
            velri_tensor tqk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqk);
            velri_tensor twq = velri_b_weight(b, 80U, VELRI_DTYPE_F32, 1U, dw);
            velri_tensor twk = velri_b_weight(b, 81U, VELRI_DTYPE_F32, 1U, dw);
            velri_tensor tmw = velri_b_weight(b, 82U, VELRI_DTYPE_F32, 2U, dmw);
            velri_tensor tcos = velri_b_weight(b, 83U, VELRI_DTYPE_F32, 2U, dtbl);
            velri_tensor tsin = velri_b_weight(b, 84U, VELRI_DTYPE_F32, 2U, dtbl);
            velri_tensor tcs = velri_b_state_ex(b, 85U, VELRI_DTYPE_F32, 2U, dcs, 0U);
            velri_tensor tpool = velri_b_state_ex(b, 86U, pool_dt, 3U, dpool, 0U);

            velri_tensor tq2 = velri_b_subview_2d_cols(b, tqk, 0U, (size_t)NQ * HD);
            velri_tensor tk_raw = velri_b_subview_2d_cols(b, tqk, (size_t)NQ * HD, HD);
            velri_tensor tq3 = velri_b_reshape_2d_to_3d(b, tq2, NQ, HD);
            tq3 = velri_b_rmsnorm(b, tq3, twq, 1e-6f, uoff);
            tq3 = velri_b_rope_inplace(b, tq3, tcos, tsin, rdim, 0U, mode);
            velri_tensor tq_rot = velri_b_reshape_3d_to_2d(b, tq3);

            velri_tensor tk_mean = velri_b_conv1d(b, tk_raw, tmw, tcs, COMP, 1U);
            velri_tensor tk_norm = velri_b_rmsnorm_inplace(b, tk_mean, twk, 1e-6f, uoff);
            velri_tensor tk_3d = velri_b_reshape_2d_to_3d(b, tk_norm, 1U, HD);
            tk_3d = velri_b_rope_inplace(b, tk_3d, tcos, tsin, rdim, 0U, mode);
            velri_tensor tk_2d = velri_b_reshape_3d_to_2d(b, tk_3d);
            (void)velri_b_slice_write_strided(b, tk_2d, tpool, COMP, MAX_CTX);

            velri_tensor eq = conf_export_f32(b, g, devs[pass], tq_rot);
            CONF_OK(velri_b_status(b), "qsa_idx st");
            velri_b_destroy(b);

            velri_plan *pl = nullptr;
            velri_status pst = velri_plan_prepare(ctx, g, nullptr, &pl);
            if (pass == 0 && pst == VELRI_ERR_UNSUPPORTED && ci == 1) {
                velri_graph_destroy(g);
                supported = false;
                break;
            }
            CONF_OK(pst, "qsa_idx prep");
            CONF_OK(velri_plan_bind_weight_host(pl, twq.storage_id, hwq, sizeof(hwq)), "qsa bwq");
            CONF_OK(velri_plan_bind_weight_host(pl, twk.storage_id, hwk, sizeof(hwk)), "qsa bwk");
            CONF_OK(velri_plan_bind_weight_host(pl, tmw.storage_id, hmw, sizeof(hmw)), "qsa bmw");
            CONF_OK(velri_plan_bind_weight_host(pl, tcos.storage_id, hcos,
                                                (size_t)MAX_CTX * (rdim / 2U) * sizeof(float)),
                    "qsa bcos");
            CONF_OK(velri_plan_bind_weight_host(pl, tsin.storage_id, hsin,
                                                (size_t)MAX_CTX * (rdim / 2U) * sizeof(float)),
                    "qsa bsin");
            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "qsa_idx slot");
            float cur_qk[(NQ + 1) * HD], cur_qo[NQ * HD];
            float *cur_cs = (pass == 0) ? hcs_d : hcs_r;
            void *cur_pool = (pass == 0) ? pool_d : pool_r;
            memcpy(cur_cs, hcs0, sizeof(hcs0));
            memcpy(cur_pool, pool0, pool_bytes);
            CONF_OK(velri_slot_bind_host(sl, tqk.storage_id, cur_qk, sizeof(cur_qk)), "qsa bqk");
            CONF_OK(velri_slot_bind_host(sl, tcs.storage_id, cur_cs, sizeof(hcs0)), "qsa bcs");
            CONF_OK(velri_slot_bind_host(sl, tpool.storage_id, cur_pool, pool_bytes), "qsa bpool");
            CONF_OK(velri_slot_bind_host(sl, eq.storage_id, cur_qo, sizeof(cur_qo)), "qsa bqo");
            CONF_OK(velri_slot_sync_state_from_host(sl, tcs.storage_id), "qsa sync_cs");
            CONF_OK(velri_slot_sync_state_from_host(sl, tpool.storage_id), "qsa sync_pool");
            for (int s = 0; s < STEPS; ++s) {
                memcpy(cur_qk, hqk[s], sizeof(cur_qk));
                velri_step_params sp = {
                    .has_pos_offset = true, .pos_offset_override = (uint32_t)s,
                    .has_kv_len = true, .kv_len_override = (uint32_t)s,
                };
                velri_status rst = velri_slot_run(sl, &sp, nullptr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && ci == 1) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "qsa_idx run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "qsa_idx 0 B allocs");
                if (pass == 0 && s >= 1) {
                    velri_device_caps dc;
                    if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                        dc.max_readback_bytes > 0U) {
                        CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                   "qsa_idx replays captured graph");
                    }
                }
                memcpy(pass == 0 ? qod[s] : qor[s], cur_qo, sizeof(cur_qo));
            }
            if (supported) {
                CONF_OK(velri_slot_sync_state_to_host(sl, tcs.storage_id), "qsa sync_cs_out");
                CONF_OK(velri_slot_sync_state_to_host(sl, tpool.storage_id), "qsa sync_pool_out");
            }
            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(g);
            if (!supported) break;
        }
        if (supported) {
            for (int s = 0; s < STEPS; ++s) {
                check_f32_close(qod[s], qor[s], NQ * HD, 2e-4f, 2e-4f, "qsa_idx_qk_prep_q");
            }
            check_f32_close(hcs_d, hcs_r, HD * (COMP - 1), 2e-4f, 2e-4f, "qsa_idx_qk_prep_cs");
            if (pool_dt == VELRI_DTYPE_F32) {
                check_f32_close((const float *)pool_d, (const float *)pool_r, pool_elems, 2e-4f,
                                2e-4f, "qsa_idx_qk_prep_pool_f32");
            } else {
                check_f16_close((const velri_fp16 *)pool_d, (const velri_fp16 *)pool_r, pool_elems,
                                3e-3f, 3e-3f, "qsa_idx_qk_prep_pool_f16");
            }
        }
        free(pool0); free(pool_d); free(pool_r);
    }

    /* 10A. D4.2-D4.4 Sparse SDPA: inline kv_append + dynamic n_splits (sp=1 & sp>=2) +
     * fused AXIS_OP(REPEAT_G)+SIGMOID+VEC_MUL gate across multi-step captured replay (F32 & F16) */
    for (int ki = 0; ki < 2; ++ki) {
        enum { NH = 8, NKVH = 2, DIM = 128, BLK = 4, BLOCKS = 128, CAP = 600, STEPS = 3 };
        const velri_dtype kv_dt = (ki == 0) ? VELRI_DTYPE_F32 : VELRI_DTYPE_F16;
        const uint32_t kv_positions[STEPS] = {10U, 11U, 520U};
        const size_t kv_elems = (size_t)CAP * NKVH * DIM;
        const size_t kv_bytes = kv_elems * velri_dtype_bytes(kv_dt);

        float *hqf = (float *)calloc((size_t)STEPS * 2U * NH * DIM, sizeof(float));
        float *hk = (float *)calloc((size_t)STEPS * NKVH * DIM, sizeof(float));
        float *hv = (float *)calloc((size_t)STEPS * NKVH * DIM, sizeof(float));
        float hwq[DIM];
        int32_t hsb[BLOCKS];
        void *kc0 = calloc(1U, kv_bytes), *vc0 = calloc(1U, kv_bytes);
        void *kc_d = calloc(1U, kv_bytes), *vc_d = calloc(1U, kv_bytes);
        void *kc_r = calloc(1U, kv_bytes), *vc_r = calloc(1U, kv_bytes);
        float *yd = (float *)calloc((size_t)STEPS * NH * DIM, sizeof(float));
        float *yr = (float *)calloc((size_t)STEPS * NH * DIM, sizeof(float));
        fill_f32(hqf, (size_t)STEPS * 2U * NH * DIM, &rng, 0.5f);
        fill_f32(hk, (size_t)STEPS * NKVH * DIM, &rng, 0.5f);
        fill_f32(hv, (size_t)STEPS * NKVH * DIM, &rng, 0.5f);
        fill_f32(hwq, DIM, &rng, 0.6f);
        fill_dtype(kv_dt, kc0, kv_elems, &rng, 0.35f);
        fill_dtype(kv_dt, vc0, kv_elems, &rng, 0.35f);
        for (size_t i = 0U; i < BLOCKS; ++i) {
            hsb[i] = (int32_t)((i * 7U + 3U) % 130U); /* unsorted + duplicates across [0..129] */
        }
        hsb[5] = -1;

        bool supported = true;
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "qsa_sp g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "qsa_sp b");
            const size_t dqf[2] = {1U, 2U * NH * DIM}, dkv[2] = {1U, NKVH * DIM};
            const size_t dw[1] = {DIM}, dcache[3] = {CAP, NKVH, DIM}, dsb[2] = {1U, BLOCKS};
            velri_tensor tqf = velri_b_input(b, VELRI_DTYPE_F32, 2U, dqf);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
            tqf.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic = tsb.is_seq_dynamic = true;
            velri_tensor twq = velri_b_weight(b, 90U, VELRI_DTYPE_F32, 1U, dw);
            velri_tensor tkc = velri_b_state_ex(b, 91U, kv_dt, 3U, dcache, 0U);
            velri_tensor tvc = velri_b_state_ex(b, 92U, kv_dt, 3U, dcache, 0U);

            velri_tensor qf3 = velri_b_reshape_2d_to_3d(b, tqf, NH, 2U * DIM);
            velri_tensor q3_s = velri_b_subview_3d_cols(b, qf3, 0U, DIM);
            velri_tensor g3_s = velri_b_subview_3d_cols(b, qf3, DIM, DIM);
            velri_tensor g3_c =
                velri_b_axis_op(b, g3_s, VELRI_TENSOR_NONE, VELRI_AXIS_REPEAT_G, 0U, 1.0f);
            velri_tensor g2 = velri_b_reshape_3d_to_2d(b, g3_c);
            velri_tensor q_gate = velri_b_activation_inplace(b, g2, VELRI_ACT_SIGMOID);
            velri_tensor q3_c = velri_b_rmsnorm(b, q3_s, twq, 1e-6f, false);
            velri_tensor q2 = velri_b_reshape_3d_to_2d(b, q3_c);

            velri_sdpa_params cfg = {
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DIM, .head_dim_v = DIM,
                .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = true,
            };
            velri_tensor attn = velri_region_sdpa_sparse(b, q2, tk, tv, tkc, tvc, tsb, &cfg);
            velri_tensor gated = velri_b_mul_inplace(b, attn, q_gate);
            velri_tensor ey = conf_export_f32(b, g, devs[pass], gated);
            CONF_OK(velri_b_status(b), "qsa_sp st");
            velri_b_destroy(b);

            velri_plan *pl = nullptr;
            velri_status pst = velri_plan_prepare(ctx, g, nullptr, &pl);
            if (pass == 0 && pst == VELRI_ERR_UNSUPPORTED && ki == 1) {
                velri_graph_destroy(g);
                supported = false;
                break;
            }
            CONF_OK(pst, "qsa_sp prep");
            CONF_OK(velri_plan_bind_weight_host(pl, twq.storage_id, hwq, sizeof(hwq)),
                    "qsa_sp bwq");
            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "qsa_sp slot");
            float cur_qf[2U * NH * DIM], cur_k[NKVH * DIM], cur_v[NKVH * DIM], cur_y[NH * DIM];
            void *cur_kc = (pass == 0) ? kc_d : kc_r;
            void *cur_vc = (pass == 0) ? vc_d : vc_r;
            memcpy(cur_kc, kc0, kv_bytes);
            memcpy(cur_vc, vc0, kv_bytes);
            CONF_OK(velri_slot_bind_host(sl, tqf.storage_id, cur_qf, sizeof(cur_qf)), "qsa_sp bqf");
            CONF_OK(velri_slot_bind_host(sl, tk.storage_id, cur_k, sizeof(cur_k)), "qsa_sp bk");
            CONF_OK(velri_slot_bind_host(sl, tv.storage_id, cur_v, sizeof(cur_v)), "qsa_sp bv");
            CONF_OK(velri_slot_bind_host(sl, tsb.storage_id, hsb, sizeof(hsb)), "qsa_sp bsb");
            CONF_OK(velri_slot_bind_host(sl, tkc.storage_id, cur_kc, kv_bytes), "qsa_sp bkc");
            CONF_OK(velri_slot_bind_host(sl, tvc.storage_id, cur_vc, kv_bytes), "qsa_sp bvc");
            CONF_OK(velri_slot_bind_host(sl, ey.storage_id, cur_y, sizeof(cur_y)), "qsa_sp by");
            CONF_OK(velri_slot_sync_state_from_host(sl, tkc.storage_id), "qsa_sp sync_kc");
            CONF_OK(velri_slot_sync_state_from_host(sl, tvc.storage_id), "qsa_sp sync_vc");
            for (int s = 0; s < STEPS; ++s) {
                memcpy(cur_qf, &hqf[(size_t)s * 2U * NH * DIM], sizeof(cur_qf));
                memcpy(cur_k, &hk[(size_t)s * NKVH * DIM], sizeof(cur_k));
                memcpy(cur_v, &hv[(size_t)s * NKVH * DIM], sizeof(cur_v));
                velri_step_params sp = {
                    .has_seq_len = true, .seq_len_override = 1U,
                    .has_kv_len = true, .kv_len_override = kv_positions[s],
                };
                velri_status rst = velri_slot_run(sl, &sp, nullptr);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && ki == 1) {
                    supported = false;
                    break;
                }
                CONF_OK(rst, "qsa_sp run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "qsa_sp 0 B allocs");
                if (pass == 0 && s >= 1) {
                    velri_device_caps dc;
                    if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                        dc.max_readback_bytes > 0U) {
                        CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                   "qsa_sp replays captured graph across sp=1..sp>=2");
                    }
                }
                memcpy(&(pass == 0 ? yd : yr)[(size_t)s * NH * DIM], cur_y, sizeof(cur_y));
            }
            if (supported) {
                CONF_OK(velri_slot_sync_state_to_host(sl, tkc.storage_id), "qsa_sp sync_kc_out");
                CONF_OK(velri_slot_sync_state_to_host(sl, tvc.storage_id), "qsa_sp sync_vc_out");
            }
            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(g);
            if (!supported) break;
        }
        if (supported) {
            const float tol = (ki == 0) ? 2e-4f : 3e-3f;
            for (int s = 0; s < STEPS; ++s) {
                check_f32_close(&yd[(size_t)s * NH * DIM], &yr[(size_t)s * NH * DIM], NH * DIM,
                                tol, tol, "qsa_sparse_sdpa_gated_y");
                const size_t row_off = (size_t)kv_positions[s] * NKVH * DIM;
                if (kv_dt == VELRI_DTYPE_F32) {
                    check_f32_close(&((const float *)kc_d)[row_off],
                                    &((const float *)kc_r)[row_off], NKVH * DIM, 1e-5f, 1e-5f,
                                    "qsa_sparse_inline_kc_f32");
                    check_f32_close(&((const float *)vc_d)[row_off],
                                    &((const float *)vc_r)[row_off], NKVH * DIM, 1e-5f, 1e-5f,
                                    "qsa_sparse_inline_vc_f32");
                } else {
                    check_f16_close(&((const velri_fp16 *)kc_d)[row_off],
                                    &((const velri_fp16 *)kc_r)[row_off], NKVH * DIM, 2e-3f,
                                    2e-3f, "qsa_sparse_inline_kc_f16");
                    check_f16_close(&((const velri_fp16 *)vc_d)[row_off],
                                    &((const velri_fp16 *)vc_r)[row_off], NKVH * DIM, 2e-3f,
                                    2e-3f, "qsa_sparse_inline_vc_f16");
                }
            }
        }
        free(hqf); free(hk); free(hv); free(kc0); free(vc0);
        free(kc_d); free(vc_d); free(kc_r); free(vc_r); free(yd); free(yr);
    }

    /* 10B. Sparse SDPA gate variants: Pass 2 standalone VEC_MUL (no sigmoid), Pass 1B standalone
     * SIGMOID+VEC_MUL, and negative live-gate check (exported q_gate must NOT be elided). */
    for (int mode = 0; mode < 3; ++mode) {
        enum { NH = 8, NKVH = 2, DIM = 128, BLK = 4, BLOCKS = 128, CAP = 560 };
        const uint32_t pos = (mode == 0) ? 520U : 12U;
        float *hq = (float *)calloc(NH * DIM, sizeof(float));
        float *hg = (float *)calloc(NH * DIM, sizeof(float));
        float *hk = (float *)calloc(NKVH * DIM, sizeof(float));
        float *hv = (float *)calloc(NKVH * DIM, sizeof(float));
        int32_t hsb[BLOCKS];
        float *kc0 = (float *)calloc((size_t)CAP * NKVH * DIM, sizeof(float));
        float *vc0 = (float *)calloc((size_t)CAP * NKVH * DIM, sizeof(float));
        float *kc = (float *)calloc((size_t)CAP * NKVH * DIM, sizeof(float));
        float *vc = (float *)calloc((size_t)CAP * NKVH * DIM, sizeof(float));
        float *yd = (float *)calloc(NH * DIM, sizeof(float));
        float *yr = (float *)calloc(NH * DIM, sizeof(float));
        float *gd = (float *)calloc(NH * DIM, sizeof(float));
        float *gr = (float *)calloc(NH * DIM, sizeof(float));
        fill_f32(hq, NH * DIM, &rng, 0.5f);
        fill_f32(hg, NH * DIM, &rng, 0.8f);
        fill_f32(hk, NKVH * DIM, &rng, 0.5f);
        fill_f32(hv, NKVH * DIM, &rng, 0.5f);
        fill_f32(kc0, (size_t)CAP * NKVH * DIM, &rng, 0.35f);
        fill_f32(vc0, (size_t)CAP * NKVH * DIM, &rng, 0.35f);
        for (size_t i = 0U; i < BLOCKS; ++i) hsb[i] = (int32_t)((i * 5U + 1U) % 130U);

        float *youts[2] = {yd, yr}, *gouts[2] = {gd, gr};
        for (int pass = 0; pass < 2; ++pass) {
            memcpy(kc, kc0, (size_t)CAP * NKVH * DIM * sizeof(float));
            memcpy(vc, vc0, (size_t)CAP * NKVH * DIM * sizeof(float));
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "sp_gv g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[pass], devs[pass], &b), "sp_gv b");
            const size_t dq[2] = {1U, NH * DIM}, dkv[2] = {1U, NKVH * DIM};
            const size_t dcache[3] = {CAP, NKVH, DIM}, dsb[2] = {1U, BLOCKS};
            velri_tensor tq = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tg_in = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
            velri_tensor tk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tv = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv);
            velri_tensor tsb = velri_b_input(b, VELRI_DTYPE_I32, 2U, dsb);
            tq.is_seq_dynamic = tg_in.is_seq_dynamic = tk.is_seq_dynamic = tv.is_seq_dynamic =
                tsb.is_seq_dynamic = true;
            velri_tensor tkc = velri_b_state_ex(b, 95U, VELRI_DTYPE_F32, 3U, dcache, 0U);
            velri_tensor tvc = velri_b_state_ex(b, 96U, VELRI_DTYPE_F32, 3U, dcache, 0U);

            velri_tensor q_gate = tg_in;
            if (mode == 1) {
                /* Exercise Pass 1B: standalone inplace SIGMOID + SDPA_SPARSE + VEC_MUL. */
                velri_tensor g_norm = velri_b_rmsnorm(b, tg_in, VELRI_TENSOR_NONE, 1e-6f, false);
                q_gate = velri_b_activation_inplace(b, g_norm, VELRI_ACT_SIGMOID);
            } else if (mode == 2) {
                /* Exercise negative live-gate check: exported q_gate must NOT be elided. */
                velri_tensor g3_in = velri_b_reshape_2d_to_3d(b, tg_in, NH, DIM);
                velri_tensor g3_c =
                    velri_b_axis_op(b, g3_in, VELRI_TENSOR_NONE, VELRI_AXIS_REPEAT_G, 0U, 1.0f);
                velri_tensor g2_c = velri_b_reshape_3d_to_2d(b, g3_c);
                q_gate = velri_b_activation_inplace(b, g2_c, VELRI_ACT_SIGMOID);
            }
            velri_sdpa_params cfg = {
                .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = DIM, .head_dim_v = DIM,
                .causal = true, .sparse_block_size = BLK, .sparse_keep_tail = true,
            };
            velri_tensor attn = velri_region_sdpa_sparse(b, tq, tk, tv, tkc, tvc, tsb, &cfg);
            velri_tensor gated = velri_b_mul_inplace(b, attn, q_gate);
            velri_tensor ey = conf_export_f32(b, g, devs[pass], gated);
            velri_tensor eg = (mode == 2) ? conf_export_f32(b, g, devs[pass], q_gate)
                                          : VELRI_TENSOR_NONE;
            CONF_OK(velri_b_status(b), "sp_gv st");
            velri_b_destroy(b);

            conf_bind_list bl = {0};
            bind_add_io(&bl, tq.storage_id, hq, NH * DIM * sizeof(float));
            bind_add_io(&bl, tg_in.storage_id, hg, NH * DIM * sizeof(float));
            bind_add_io(&bl, tk.storage_id, hk, NKVH * DIM * sizeof(float));
            bind_add_io(&bl, tv.storage_id, hv, NKVH * DIM * sizeof(float));
            bind_add_io(&bl, tsb.storage_id, hsb, sizeof(hsb));
            bind_add_state(&bl, tkc.storage_id, kc, (size_t)CAP * NKVH * DIM * sizeof(float));
            bind_add_state(&bl, tvc.storage_id, vc, (size_t)CAP * NKVH * DIM * sizeof(float));
            bind_add_io(&bl, ey.storage_id, youts[pass], NH * DIM * sizeof(float));
            if (mode == 2) {
                bind_add_io(&bl, eg.storage_id, gouts[pass], NH * DIM * sizeof(float));
            }
            velri_step_params sp = {.has_seq_len = true, .seq_len_override = 1U,
                                    .has_kv_len = true, .kv_len_override = pos};
            CONF_OK(run_graph_once(ctx, g, &bl, &sp, nullptr, 0U), "sp_gv run");
            velri_graph_destroy(g);
        }
        check_f32_close(yd, yr, NH * DIM, 2e-4f, 2e-4f, "sparse_sdpa_gate_variant_y");
        if (mode == 2) {
            check_f32_close(gd, gr, NH * DIM, 1e-5f, 1e-5f, "sparse_sdpa_live_gate_preserved");
        }
        free(hq); free(hg); free(hk); free(hv); free(kc0); free(vc0);
        free(kc); free(vc); free(yd); free(yr); free(gd); free(gr);
    }

    /* 10C. 1-Pass Atomic BMM_SEQ_NT(G==1) -> ReLU -> MEAN_G -> TOPK:
     *   (a) dynamic_kv active_v <= k with dead values (zero-BMM fast path, T=1 & T=20 causal prefill)
     *   (b) dynamic_kv active_v <= k with LIVE values (must NOT skip BMM; values + indices match)
     *   (c) multi-WG active_v > k (out_dim=600, k=512 and out_dim=1024, k=64; F32 & F16KV)
     *   (d) captured-graph dynamic transition across ctx <= 2048 (fast path) <-> ctx > 2048 (atomic). */
    {
        const struct {
            uint32_t t, nh, in_dim, out_dim, k, kv_div, kv_pos;
            bool dyn_kv, kv_causal, val_dead, f16_b;
            const char *name;
        } btk_cases[] = {
            {1U,  4U, 64U,  640U, 512U, 4U,  512U, true,  true,  true,  false, "btk_dyn_le_k_dead_t1"},
            {20U, 4U, 64U,  640U, 512U, 4U,    0U, true,  true,  true,  false, "btk_dyn_le_k_dead_pre"},
            {1U,  4U, 64U,  128U,  64U, 4U,  128U, true,  true,  false, false, "btk_dyn_le_k_live_val"},
            {1U,  4U, 64U,  600U, 512U, 4U, 2399U, true,  true,  true,  false, "btk_dyn_gt_k_600_f32"},
            {4U,  4U, 64U, 1024U,  64U, 1U,    0U, false, false, false, false, "btk_static_1024_k64_f32"},
            {1U,  4U, 64U,  600U, 512U, 4U, 2399U, true,  true,  true,  true,  "btk_dyn_gt_k_600_f16"},
            {2U,  4U, 64U,  600U,  64U, 4U, 2300U, true,  true,  false, true,  "btk_dyn_gt_k_live_f16"},
        };
        for (size_t ci = 0U; ci < sizeof(btk_cases) / sizeof(btk_cases[0]); ++ci) {
            const uint32_t T = btk_cases[ci].t, NH = btk_cases[ci].nh;
            const uint32_t ID = btk_cases[ci].in_dim, OD = btk_cases[ci].out_dim;
            const uint32_t K = btk_cases[ci].k, DIV = btk_cases[ci].kv_div;
            const bool f16_b = btk_cases[ci].f16_b;
            const velri_dtype b_dt = f16_b ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
            const size_t b_eb = velri_dtype_bytes(b_dt);
            const size_t n_a = (size_t)T * NH * ID, n_b = (size_t)OD * ID;
            float *ha = (float *)calloc(n_a, sizeof(float));
            float *hb_f32 = (float *)calloc(n_b, sizeof(float));
            void *hb = calloc(n_b, b_eb);
            int32_t *id = (int32_t *)calloc((size_t)T * K, sizeof(int32_t));
            int32_t *ir = (int32_t *)calloc((size_t)T * K, sizeof(int32_t));
            float *vd = (float *)calloc((size_t)T * K, sizeof(float));
            float *vr = (float *)calloc((size_t)T * K, sizeof(float));
            CONF_CHECK(ha && hb_f32 && hb && id && ir && vd && vr, "btk alloc");
            fill_f32(ha, n_a, &rng, 0.5f);
            for (uint32_t l = 0U; l < OD; ++l) {
                /* Distinct per-column amplitude avoids floating-point tie flips at Top-K cutoff. */
                const float col_bias = 0.02f * (float)((l * 37U) % OD) / (float)OD;
                for (uint32_t d = 0U; d < ID; ++d) {
                    float v = (float)((int)((l * 13U + d * 7U) % 31U) - 15) * 0.03125f + col_bias;
                    if (f16_b) {
                        velri_fp16 h = velri_f32_to_f16_scalar(v);
                        ((velri_fp16 *)hb)[(size_t)l * ID + d] = h;
                        hb_f32[(size_t)l * ID + d] = velri_f16_to_f32_scalar(h);
                    } else {
                        ((float *)hb)[(size_t)l * ID + d] = v;
                        hb_f32[(size_t)l * ID + d] = v;
                    }
                }
            }
            int32_t *iouts[2] = {id, ir};
            float *vouts[2] = {vd, vr};
            bool supported = true;
            for (int pass = 0; pass < 2; ++pass) {
                velri_graph *g = nullptr;
                CONF_OK(velri_graph_create(&g), "btk g");
                const size_t da[2] = {T, (size_t)NH * ID};
                const size_t db[3] = {OD, 1U, ID};
                const size_t dr[3] = {T, NH, OD};
                const size_t dm3[3] = {T, 1U, OD};
                const size_t dm2[2] = {T, OD};
                const size_t dk2[2] = {T, K};
                velri_storage_id sa = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, n_a, devs[pass]);
                velri_storage_id sb = add_storage(g, VELRI_STORAGE_INPUT, b_dt, n_b, devs[pass]);
                velri_storage_id sr = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, (size_t)T * NH * OD, devs[pass]);
                velri_storage_id sm = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, (size_t)T * OD, devs[pass]);
                velri_storage_id si = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I32, (size_t)T * K, devs[pass]);
                velri_storage_id sv = add_storage(
                    g, btk_cases[ci].val_dead ? VELRI_STORAGE_SCRATCH : VELRI_STORAGE_OUTPUT,
                    VELRI_DTYPE_F32, (size_t)T * K, devs[pass]);
                velri_view_id va = add_view(g, sa, VELRI_DTYPE_F32, 2U, da);
                velri_view_id vb = add_view(g, sb, b_dt, 3U, db);
                velri_view_id vr_v = add_view(g, sr, VELRI_DTYPE_F32, 3U, dr);
                velri_view_id vm3 = add_view(g, sm, VELRI_DTYPE_F32, 3U, dm3);
                velri_view_id vm2 = add_view(g, sm, VELRI_DTYPE_F32, 2U, dm2);
                velri_view_id vi = add_view(g, si, VELRI_DTYPE_I32, 2U, dk2);
                velri_view_id vv = add_view(g, sv, VELRI_DTYPE_F32, 2U, dk2);

                velri_op_desc op_bmm = {
                    .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                    .inputs = {va, vb}, .outputs = {vr_v}, .dynamic_seq = true,
                    .attr.batched_matmul = {
                        .layout = VELRI_BMM_SEQ_NT, .n_heads = NH, .n_groups = 1U,
                        .in_dim = ID, .out_dim = OD, .scale = 1.0f / sqrtf((float)ID),
                        .dynamic_kv = btk_cases[ci].dyn_kv, .kv_div = DIV,
                        .max_ctx = OD * DIV,
                    },
                };
                velri_op_desc op_act = {
                    .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                    .inputs = {vr_v}, .outputs = {vr_v}, .dynamic_seq = true,
                    .attr.activation = {.kind = VELRI_ACT_RELU},
                };
                velri_op_desc op_ax = {
                    .kind = VELRI_OP_AXIS_OP, .num_inputs = 1U, .num_outputs = 1U,
                    .inputs = {vr_v}, .outputs = {vm3}, .dynamic_seq = true,
                    .attr.axis_op = {.op = VELRI_AXIS_MEAN_G, .scale = (float)NH},
                };
                velri_op_desc op_tk = {
                    .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                    .inputs = {vm2}, .outputs = {vi, vv}, .dynamic_seq = true,
                    .attr.topk = {
                        .k = K, .pre_act = VELRI_TOPK_ACT_NONE, .renormalize = false,
                        .dynamic_kv = btk_cases[ci].dyn_kv, .kv_block_div = DIV,
                        .kv_causal = btk_cases[ci].kv_causal,
                    },
                };
                CONF_OK(velri_graph_add_op(g, &op_bmm, devs[pass], nullptr), "btk add bmm");
                CONF_OK(velri_graph_add_op(g, &op_act, devs[pass], nullptr), "btk add relu");
                CONF_OK(velri_graph_add_op(g, &op_ax, devs[pass], nullptr), "btk add mean");
                CONF_OK(velri_graph_add_op(g, &op_tk, devs[pass], nullptr), "btk add topk");

                conf_bind_list bl = {0};
                bind_add_io(&bl, sa, ha, n_a * sizeof(float));
                bind_add_io(&bl, sb, hb, n_b * b_eb);
                bind_add_io(&bl, si, iouts[pass], (size_t)T * K * sizeof(int32_t));
                if (!btk_cases[ci].val_dead) {
                    bind_add_io(&bl, sv, vouts[pass], (size_t)T * K * sizeof(float));
                }
                velri_step_params sp = {
                    .has_seq_len = true, .seq_len_override = T,
                    .has_kv_len = btk_cases[ci].dyn_kv, .kv_len_override = btk_cases[ci].kv_pos,
                };
                velri_status rst = run_graph_once(ctx, g, &bl, &sp, nullptr, 0U);
                if (pass == 0 && rst == VELRI_ERR_UNSUPPORTED && f16_b) {
                    supported = false;
                    velri_graph_destroy(g);
                    break;
                }
                CONF_OK(rst, btk_cases[ci].name);
                velri_graph_destroy(g);
            }
            if (supported) {
                for (size_t j = 0U; j < (size_t)T * K; ++j) {
                    CONF_CHECK(id[j] == ir[j], btk_cases[ci].name);
                }
                if (!btk_cases[ci].val_dead) {
                    check_f32_close(vd, vr, (size_t)T * K, 2e-4f, 2e-4f, btk_cases[ci].name);
                }
            }
            free(ha); free(hb_f32); free(hb); free(id); free(ir); free(vd); free(vr);
        }

        /* (d) Captured-graph dynamic transition: ctx <= 2048 (fast path) <-> ctx > 2048 (atomic). */
        enum { CAP_NH = 4, CAP_ID = 64, CAP_OD = 600, CAP_K = 512, CAP_DIV = 4, CAP_STEPS = 6 };
        const uint32_t cap_kv[CAP_STEPS] = {0U, 128U, 2047U, 2051U, 512U, 2399U};
        float *ha = (float *)calloc((size_t)CAP_NH * CAP_ID, sizeof(float));
        float *hb = (float *)calloc((size_t)CAP_OD * CAP_ID, sizeof(float));
        int32_t *id_all = (int32_t *)calloc((size_t)CAP_STEPS * CAP_K, sizeof(int32_t));
        int32_t *ir_all = (int32_t *)calloc((size_t)CAP_STEPS * CAP_K, sizeof(int32_t));
        CONF_CHECK(ha && hb && id_all && ir_all, "btk cap alloc");
        fill_f32(ha, (size_t)CAP_NH * CAP_ID, &rng, 0.5f);
        for (uint32_t l = 0U; l < CAP_OD; ++l) {
            const float col_bias = 0.02f * (float)((l * 41U) % CAP_OD) / (float)CAP_OD;
            for (uint32_t d = 0U; d < CAP_ID; ++d) {
                hb[(size_t)l * CAP_ID + d] =
                    (float)((int)((l * 17U + d * 5U) % 29U) - 14) * 0.03125f + col_bias;
            }
        }
        int32_t cur_idx[CAP_K];
        for (int pass = 0; pass < 2; ++pass) {
            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "btk cap g");
            const size_t da[2] = {1U, (size_t)CAP_NH * CAP_ID};
            const size_t db[3] = {CAP_OD, 1U, CAP_ID};
            const size_t dr[3] = {1U, CAP_NH, CAP_OD};
            const size_t dm3[3] = {1U, 1U, CAP_OD};
            const size_t dm2[2] = {1U, CAP_OD};
            const size_t dk2[2] = {1U, CAP_K};
            velri_storage_id sa = add_storage(g, VELRI_STORAGE_INPUT, VELRI_DTYPE_F32, (size_t)CAP_NH * CAP_ID, devs[pass]);
            velri_storage_id sb = add_storage(g, VELRI_STORAGE_STATE, VELRI_DTYPE_F32, (size_t)CAP_OD * CAP_ID, devs[pass]);
            velri_storage_id sr = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, (size_t)CAP_NH * CAP_OD, devs[pass]);
            velri_storage_id sm = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, (size_t)CAP_OD, devs[pass]);
            velri_storage_id si = add_storage(g, VELRI_STORAGE_OUTPUT, VELRI_DTYPE_I32, CAP_K, devs[pass]);
            velri_storage_id sv = add_storage(g, VELRI_STORAGE_SCRATCH, VELRI_DTYPE_F32, CAP_K, devs[pass]);
            velri_view_id va = add_view(g, sa, VELRI_DTYPE_F32, 2U, da);
            velri_view_id vb = add_view(g, sb, VELRI_DTYPE_F32, 3U, db);
            velri_view_id vr_v = add_view(g, sr, VELRI_DTYPE_F32, 3U, dr);
            velri_view_id vm3 = add_view(g, sm, VELRI_DTYPE_F32, 3U, dm3);
            velri_view_id vm2 = add_view(g, sm, VELRI_DTYPE_F32, 2U, dm2);
            velri_view_id vi = add_view(g, si, VELRI_DTYPE_I32, 2U, dk2);
            velri_view_id vv = add_view(g, sv, VELRI_DTYPE_F32, 2U, dk2);

            velri_op_desc op_bmm = {
                .kind = VELRI_OP_BATCHED_MATMUL, .num_inputs = 2U, .num_outputs = 1U,
                .inputs = {va, vb}, .outputs = {vr_v}, .dynamic_seq = true,
                .attr.batched_matmul = {
                    .layout = VELRI_BMM_SEQ_NT, .n_heads = CAP_NH, .n_groups = 1U,
                    .in_dim = CAP_ID, .out_dim = CAP_OD, .scale = 1.0f / sqrtf((float)CAP_ID),
                    .dynamic_kv = true, .kv_div = CAP_DIV, .max_ctx = CAP_OD * CAP_DIV,
                },
            };
            velri_op_desc op_act = {
                .kind = VELRI_OP_ACTIVATION, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vr_v}, .outputs = {vr_v}, .dynamic_seq = true,
                .attr.activation = {.kind = VELRI_ACT_RELU},
            };
            velri_op_desc op_ax = {
                .kind = VELRI_OP_AXIS_OP, .num_inputs = 1U, .num_outputs = 1U,
                .inputs = {vr_v}, .outputs = {vm3}, .dynamic_seq = true,
                .attr.axis_op = {.op = VELRI_AXIS_MEAN_G, .scale = (float)CAP_NH},
            };
            velri_op_desc op_tk = {
                .kind = VELRI_OP_TOPK, .num_inputs = 1U, .num_outputs = 2U,
                .inputs = {vm2}, .outputs = {vi, vv}, .dynamic_seq = true,
                .attr.topk = {
                    .k = CAP_K, .pre_act = VELRI_TOPK_ACT_NONE, .renormalize = false,
                    .dynamic_kv = true, .kv_block_div = CAP_DIV, .kv_causal = true,
                },
            };
            CONF_OK(velri_graph_add_op(g, &op_bmm, devs[pass], nullptr), "btk cap bmm");
            CONF_OK(velri_graph_add_op(g, &op_act, devs[pass], nullptr), "btk cap relu");
            CONF_OK(velri_graph_add_op(g, &op_ax, devs[pass], nullptr), "btk cap mean");
            CONF_OK(velri_graph_add_op(g, &op_tk, devs[pass], nullptr), "btk cap topk");

            velri_plan *pl = nullptr;
            CONF_OK(velri_plan_prepare(ctx, g, nullptr, &pl), "btk cap prepare");
            velri_slot *sl = nullptr;
            CONF_OK(velri_slot_create(pl, &sl), "btk cap slot");
            CONF_OK(velri_slot_bind_host(sl, sa, ha, (size_t)CAP_NH * CAP_ID * sizeof(float)), "btk cap a");
            CONF_OK(velri_slot_bind_host(sl, sb, hb, (size_t)CAP_OD * CAP_ID * sizeof(float)), "btk cap b");
            CONF_OK(velri_slot_bind_host(sl, si, cur_idx, sizeof(cur_idx)), "btk cap i");
            CONF_OK(velri_slot_sync_state_from_host(sl, sb), "btk cap sync_b");

            for (int s = 0; s < CAP_STEPS; ++s) {
                velri_step_params sp = {
                    .has_seq_len = true, .seq_len_override = 1U,
                    .has_kv_len = true, .kv_len_override = cap_kv[s],
                };
                CONF_OK(velri_slot_run(sl, &sp, nullptr), "btk cap run");
                CONF_CHECK(velri_slot_last_run_allocs(sl) == 0U, "btk cap 0 B allocs");
                if (pass == 0 && s >= 1) {
                    velri_device_caps dc;
                    if (velri_context_device_caps(ctx, dev, &dc) == VELRI_OK &&
                        dc.max_readback_bytes > 0U) {
                        CONF_CHECK(velri_slot_last_run_graph_replays(sl) >= 1U,
                                   "btk cap replays across ctx<=2048 <-> ctx>2048");
                    }
                }
                memcpy(&(pass == 0 ? id_all : ir_all)[(size_t)s * CAP_K], cur_idx, sizeof(cur_idx));
            }
            velri_slot_destroy(sl);
            velri_plan_destroy(pl);
            velri_graph_destroy(g);
        }
        for (int s = 0; s < CAP_STEPS; ++s) {
            for (size_t j = 0U; j < CAP_K; ++j) {
                CONF_CHECK(id_all[(size_t)s * CAP_K + j] == ir_all[(size_t)s * CAP_K + j],
                           "btk_captured_transition_exact_idx");
            }
        }
        free(ha); free(hb); free(id_all); free(ir_all);
    }
}

static void test_vulkan_stream_mix_and_rebar(velri_context *ref_ctx,
                                             velri_device_id ref_dev) {
    velri_device_id vk_dev = 0U;
    if (velri_context_find_device(ref_ctx, "vulkan", 0U, &vk_dev) != VELRI_OK) {
        return;
    }

    uint64_t rng = 0x51A09C3FULL;
    struct {
        const char *name;
        uint32_t g, d, r;
        velri_dtype wdt;
        int mode; /* 0 = standalone, 1 = combine+mix, 2 = 6-item gated+combine+mix, 3 = 5-item gated (res==null)+combine+mix */
        bool has_inj;
        bool unit_off;
        int steps;
        bool out_of_place;
    } cases[] = {
        {"prod_g4_d2048_r256_f16_combine_replay", 4U, 2048U, 256U, VELRI_DTYPE_F16, 1, true, true, 5, false},
        {"prod_g4_d2048_r256_f16_oop_combine_replay", 4U, 2048U, 256U, VELRI_DTYPE_F16, 1, true, true, 4, true},
        {"prod_g4_d2048_r256_f16_oop_gated4_replay", 4U, 2048U, 256U, VELRI_DTYPE_F16, 2, true, true, 4, true},
        {"prod_g4_d2048_r256_f16_oop_gated3_replay", 4U, 2048U, 256U, VELRI_DTYPE_F16, 3, true, false, 4, true},
        {"prod_g4_d2048_r256_bf16_oop_gated4_replay", 4U, 2048U, 256U, VELRI_DTYPE_BF16, 2, true, true, 3, true},
        {"prod_g4_d2048_r256_f16_standalone_replay", 4U, 2048U, 256U, VELRI_DTYPE_F16, 0, true, false, 4, false},
        {"g4_d128_r64_f32_gated_replay", 4U, 128U, 64U, VELRI_DTYPE_F32, 2, true, true, 5, false},
        {"g4_d128_r64_f16_gated_replay", 4U, 128U, 64U, VELRI_DTYPE_F16, 2, true, false, 5, false},
        {"g4_d128_r64_bf16_gated_replay", 4U, 128U, 64U, VELRI_DTYPE_BF16, 2, true, true, 5, false},
        {"g2_d96_r32_bf16_combine_noinj_replay", 2U, 96U, 32U, VELRI_DTYPE_BF16, 1, false, false, 4, false},
        {"g3_d64_r16_f16_odd_tail_replay", 3U, 64U, 16U, VELRI_DTYPE_F16, 1, true, true, 4, false},
        {"g4_d64_r8_f16_small_grid_replay", 4U, 64U, 8U, VELRI_DTYPE_F16, 1, false, false, 4, false},
        {"g4_d76_r32_f16_nonmult8_replay", 4U, 76U, 32U, VELRI_DTYPE_F16, 1, true, true, 4, false},
        {"g4_d65_r32_f32_fallback_replay", 4U, 65U, 32U, VELRI_DTYPE_F32, 1, true, false, 4, false},
    };

    velri_device_id devs[2] = {vk_dev, ref_dev};

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t G = cases[ci].g;
        const uint32_t D = cases[ci].d;
        const uint32_t GD = G * D;
        const uint32_t R = cases[ci].r;
        const velri_dtype wdt = cases[ci].wdt;
        const size_t w_eb = velri_dtype_bytes(wdt);
        const int mode = cases[ci].mode;
        const bool has_inj = cases[ci].has_inj;
        const int steps = cases[ci].steps;
        const bool oop = cases[ci].out_of_place;

        float *hres0 = (float *)calloc(GD, sizeof(float));
        float *hblk = (float *)calloc(D, sizeof(float));
        float *hsh = (float *)calloc(D, sizeof(float));
        float *hgx = (float *)calloc(D, sizeof(float));
        float *hinj0 = (float *)calloc(G, sizeof(float));
        float *hnw = (float *)calloc(GD, sizeof(float));
        float hgb[1] = {0.15f};
        uint8_t *hgw = (uint8_t *)calloc((size_t)D * w_eb, 1U);
        uint8_t *hwd = (uint8_t *)calloc((size_t)R * GD * w_eb, 1U);
        uint8_t *hwu = (uint8_t *)calloc((size_t)GD * R * w_eb, 1U);
        uint8_t *hwi = (uint8_t *)calloc((size_t)G * GD * w_eb, 1U);
        CONF_CHECK(hres0 && hblk && hsh && hgx && hinj0 && hnw && hgw && hwd && hwu && hwi,
                   "smix host alloc");

        fill_f32(hres0, GD, &rng, 0.4f);
        fill_f32(hblk, D, &rng, 0.4f);
        fill_f32(hsh, D, &rng, 0.4f);
        fill_f32(hgx, D, &rng, 0.4f);
        fill_f32(hinj0, G, &rng, 0.5f);
        fill_f32(hnw, GD, &rng, 0.3f);
        fill_dtype(wdt, hgw, D, &rng, 0.2f);
        fill_dtype(wdt, hwd, (size_t)R * GD, &rng, 0.08f);
        fill_dtype(wdt, hwu, (size_t)GD * R, &rng, 0.08f);
        fill_dtype(wdt, hwi, (size_t)G * GD, &rng, 0.08f);

        float *yout[2] = {nullptr, nullptr};
        float *iout[2] = {nullptr, nullptr};
        float *sout[2] = {nullptr, nullptr};
        for (int p = 0; p < 2; ++p) {
            yout[p] = (float *)calloc(D, sizeof(float));
            iout[p] = (float *)calloc(G, sizeof(float));
            sout[p] = (float *)calloc(GD, sizeof(float));
            if (!oop) {
                memcpy(sout[p], hres0, (size_t)GD * sizeof(float));
            }

            velri_graph *g = nullptr;
            CONF_OK(velri_graph_create(&g), "smix g");
            velri_builder *b = nullptr;
            CONF_OK(velri_b_create(g, devs[p], devs[p], &b), "smix b");
            const size_t dd[2] = {1U, D}, dgd[2] = {1U, GD}, dg[2] = {1U, G};
            const size_t dnw[1] = {GD}, dwd[2] = {R, GD}, dwu[2] = {GD, R}, dwi[2] = {G, GD};
            const size_t dgw[2] = {1U, D}, dgb[1] = {1U};

            velri_tensor tres =
                oop ? velri_b_input(b, VELRI_DTYPE_F32, 2U, dgd)
                    : velri_b_state_ex(b, 80U, VELRI_DTYPE_F32, 2U, dgd, 0U);
            velri_tensor tnw = velri_b_weight(b, 81U, VELRI_DTYPE_F32, 1U, dnw);
            velri_tensor twd = velri_b_weight(b, 82U, wdt, 2U, dwd);
            velri_tensor twu = velri_b_weight(b, 83U, wdt, 2U, dwu);
            velri_tensor twi =
                has_inj ? velri_b_weight(b, 84U, wdt, 2U, dwi) : VELRI_TENSOR_NONE;
            velri_tensor tblk = VELRI_TENSOR_NONE, tinj = VELRI_TENSOR_NONE;
            velri_tensor tgx = VELRI_TENSOR_NONE, tsh = VELRI_TENSOR_NONE;
            velri_tensor tgw = VELRI_TENSOR_NONE, tgb = VELRI_TENSOR_NONE;

            velri_tensor mix_in = tres;
            if (mode == 1) {
                tblk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
                tinj = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
                mix_in = velri_region_stream_combine(b, tres, tblk, tinj, G);
            } else if (mode == 2 || mode == 3) {
                tgx = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
                tsh = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
                if (mode == 2) {
                    tblk = velri_b_input(b, VELRI_DTYPE_F32, 2U, dd);
                }
                tinj = velri_b_input(b, VELRI_DTYPE_F32, 2U, dg);
                tgw = velri_b_weight(b, 85U, wdt, 2U, dgw);
                tgb = velri_b_weight(b, 86U, VELRI_DTYPE_F32, 1U, dgb);
                velri_tensor sg = velri_b_linear(b, tgx, tgw, tgb);
                velri_tensor ga = velri_b_activation_inplace(b, sg, VELRI_ACT_SIGMOID);
                velri_tensor mul3 = velri_b_axis_op(
                    b, velri_b_reshape_2d_to_3d(b, tsh, 1U, D),
                    velri_b_reshape_2d_to_3d(b, ga, 1U, 1U), VELRI_AXIS_BCAST_MUL, 0U, 1.0f);
                velri_tensor blk = (mode == 2)
                                       ? velri_b_add(b, tblk, velri_b_reshape_3d_to_2d(b, mul3))
                                       : velri_b_reshape_3d_to_2d(b, mul3);
                mix_in = velri_region_stream_combine(b, tres, blk, tinj, G);
            }
            if (oop && mode >= 1) {
                CONF_CHECK(mix_in.storage_id != tres.storage_id,
                           "T==1 non-STATE stream_combine must be out-of-place");
            }
            velri_stream_mix_params smp = {
                .num_streams = G,
                .eps = 1e-6f,
                .unit_offset = cases[ci].unit_off,
                .down_scale = 0.25f,
                .inject_in_scale = 0.25f,
                .inject_out_scale = 2.0f,
                .has_inject = has_inj,
            };
            velri_tensor out_inj = VELRI_TENSOR_NONE;
            velri_tensor mix_y =
                velri_region_stream_mix(b, mix_in, tnw, twd, twu, twi, &smp, &out_inj);
            velri_tensor ey = conf_export_f32(b, g, devs[p], mix_y);
            velri_tensor ei =
                has_inj ? conf_export_f32(b, g, devs[p], out_inj) : VELRI_TENSOR_NONE;
            velri_tensor es = oop ? conf_export_f32(b, g, devs[p], mix_in) : VELRI_TENSOR_NONE;
            CONF_OK(velri_b_status(b), "smix build");
            velri_b_destroy(b);

            velri_plan *plan = nullptr;
            CONF_OK(velri_plan_prepare(ref_ctx, g, nullptr, &plan), "smix prepare");
            CONF_OK(velri_plan_bind_weight_host(plan, tnw.storage_id, hnw, (size_t)GD * 4U), "nw");
            CONF_OK(velri_plan_bind_weight_host(plan, twd.storage_id, hwd, (size_t)R * GD * w_eb),
                    "wd");
            CONF_OK(velri_plan_bind_weight_host(plan, twu.storage_id, hwu, (size_t)GD * R * w_eb),
                    "wu");
            if (has_inj) {
                CONF_OK(velri_plan_bind_weight_host(plan, twi.storage_id, hwi,
                                                    (size_t)G * GD * w_eb),
                        "wi");
            }
            if (mode == 2 || mode == 3) {
                CONF_OK(velri_plan_bind_weight_host(plan, tgw.storage_id, hgw, (size_t)D * w_eb),
                        "gw");
                CONF_OK(velri_plan_bind_weight_host(plan, tgb.storage_id, hgb, sizeof(hgb)), "gb");
            }

            velri_slot *slot = nullptr;
            CONF_OK(velri_slot_create(plan, &slot), "smix slot");
            if (oop) {
                CONF_OK(velri_slot_bind_host(slot, tres.storage_id, hres0, (size_t)GD * 4U), "st");
                CONF_OK(velri_slot_bind_host(slot, es.storage_id, sout[p], (size_t)GD * 4U), "es");
            } else {
                CONF_OK(velri_slot_bind_host(slot, tres.storage_id, sout[p], (size_t)GD * 4U),
                        "st");
            }
            if (mode == 1 || mode == 2) {
                CONF_OK(velri_slot_bind_host(slot, tblk.storage_id, hblk, (size_t)D * 4U), "blk");
            }
            if (mode >= 1) {
                CONF_OK(velri_slot_bind_host(slot, tinj.storage_id, hinj0, (size_t)G * 4U), "inj");
            }
            if (mode == 2 || mode == 3) {
                CONF_OK(velri_slot_bind_host(slot, tgx.storage_id, hgx, (size_t)D * 4U), "gx");
                CONF_OK(velri_slot_bind_host(slot, tsh.storage_id, hsh, (size_t)D * 4U), "sh");
            }
            CONF_OK(velri_slot_bind_host(slot, ey.storage_id, yout[p], (size_t)D * 4U), "ey");
            if (has_inj) {
                CONF_OK(velri_slot_bind_host(slot, ei.storage_id, iout[p], (size_t)G * 4U), "ei");
            }
            if (!oop) {
                CONF_OK(velri_slot_sync_state_from_host(slot, tres.storage_id), "sync_in");
            }

            velri_step_params stp = {0};
            for (int s = 0; s < steps; ++s) {
                CONF_OK(velri_slot_run(slot, &stp, nullptr), "smix run");
                if (p == 0 && s >= 1) {
                    CONF_CHECK(velri_slot_last_run_allocs(slot) == 0U, "smix 0B hot allocs");
                    CONF_CHECK(velri_slot_last_run_graph_replays(slot) >= 1U, "smix replay");
                }
            }
            if (!oop) {
                CONF_OK(velri_slot_sync_state_to_host(slot, tres.storage_id), "sync_out");
            }

            velri_slot_destroy(slot);
            velri_plan_destroy(plan);
            velri_graph_destroy(g);
        }

        check_f32_close(yout[0], yout[1], D, 1e-5f, 1e-5f, cases[ci].name);
        check_f32_close(sout[0], sout[1], GD, 1e-5f, 1e-5f, cases[ci].name);
        if (has_inj) {
            check_f32_close(iout[0], iout[1], G, 1e-5f, 1e-5f, cases[ci].name);
        }
        for (int p = 0; p < 2; ++p) {
            free(yout[p]);
            free(iout[p]);
            free(sout[p]);
        }
        free(hres0);
        free(hblk);
        free(hsh);
        free(hgx);
        free(hinj0);
        free(hnw);
        free(hgw);
        free(hwd);
        free(hwu);
        free(hwi);
    }

    /* ReBAR IO Arena (> 256 KiB): 4 MiB IO transfer + compute parity check. */
    {
        const size_t N = 1024U * 1024U; /* 4 MiB float buffer */
        float *ha = (float *)calloc(N, sizeof(float));
        float *hb = (float *)calloc(N, sizeof(float));
        float *hy = (float *)calloc(N, sizeof(float));
        CONF_CHECK(ha && hb && hy, "rebar io alloc");
        for (size_t i = 0U; i < N; ++i) {
            ha[i] = (float)((int)(i % 97U) - 48) * 0.03125f;
            hb[i] = (float)((int)((i * 7U) % 89U) - 44) * 0.0625f;
        }
        velri_graph *g = nullptr;
        CONF_OK(velri_graph_create(&g), "rebar g");
        velri_builder *b = nullptr;
        CONF_OK(velri_b_create(g, vk_dev, vk_dev, &b), "rebar b");
        const size_t dims[2] = {1024U, 1024U};
        velri_tensor ta = velri_b_input(b, VELRI_DTYPE_F32, 2U, dims);
        velri_tensor tb = velri_b_input(b, VELRI_DTYPE_F32, 2U, dims);
        velri_tensor ty = velri_b_add(b, ta, tb);
        velri_tensor ey = conf_export_f32(b, g, vk_dev, ty);
        CONF_OK(velri_b_status(b), "rebar build");
        velri_b_destroy(b);

        velri_plan *plan = nullptr;
        CONF_OK(velri_plan_prepare(ref_ctx, g, nullptr, &plan), "rebar prepare");
        velri_slot *slot = nullptr;
        CONF_OK(velri_slot_create(plan, &slot), "rebar slot");
        CONF_OK(velri_slot_bind_host(slot, ta.storage_id, ha, N * sizeof(float)), "rebar a");
        CONF_OK(velri_slot_bind_host(slot, tb.storage_id, hb, N * sizeof(float)), "rebar b");
        CONF_OK(velri_slot_bind_host(slot, ey.storage_id, hy, N * sizeof(float)), "rebar y");
        velri_step_params stp = {0};
        CONF_OK(velri_slot_run(slot, &stp, nullptr), "rebar run");
        for (size_t i = 0U; i < N; ++i) {
            const float ref = ha[i] + hb[i];
            CONF_CHECK(fabsf(hy[i] - ref) <= 1e-6f, "rebar io 4MiB parity");
        }
        velri_slot_destroy(slot);
        velri_plan_destroy(plan);
        velri_graph_destroy(g);
        free(ha);
        free(hb);
        free(hy);
    }

    printf("  [PASS] Vulkan 2/3-stage STREAM_MIX (12 shapes/dtypes/replays) + 4 MiB ReBAR IO passed.\n");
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
    const bool host = dev != ref_dev && caps.is_host_memory;
    const uint32_t rotary_dims[] = {12U, 512U, 514U, 768U};
    for (size_t i = 0; i < sizeof(rotary_dims) / sizeof(rotary_dims[0]); ++i) {
        test_rope_freq(ctx, dev, VELRI_DTYPE_F32, rotary_dims[i], host);
        if (host) test_rope_freq(ctx, dev, VELRI_DTYPE_BF16, rotary_dims[i], true);
    }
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
    test_fused_decode_patterns_conformance(ctx, dev, ref_dev);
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

    test_vulkan_stream_mix_and_rebar(ctx, ref_dev);

    test_lying_t0_claims_t2_fails();
    printf("  [PASS] Negative check: T0 backend falsely claiming T2 rejected by check_tier_caps.\n");
    velri_context_destroy(ctx);
    printf("=== All Backend Conformance Tests PASSED (%u device(s)) ===\n", ndevs);
    return 0;
}
