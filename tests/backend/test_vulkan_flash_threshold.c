#include "backend.h"
#include "velri_vk_abi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Build-time threshold override regression test (compiled with -DVK_FLASH_PREFILL_MIN_ROWS=64U
 * alongside pipeline.c and dispatch.c):
 * Verifies that raising VK_FLASH_PREFILL_MIN_ROWS never leaves stage2_prefill_pipe_id unassigned
 * or causes VELRI_ERR_UNSUPPORTED for max_q >= 2, and that both plan-time (max_q < threshold)
 * and encode-time (max_q >= threshold, active_t < threshold) cleanly fall back to
 * PIPE_ATTENTION_PREFILL_*.
 */

static_assert(VK_FLASH_PREFILL_MIN_ROWS == 64U,
              "test_vulkan_flash_threshold must be built with -DVK_FLASH_PREFILL_MIN_ROWS=64U");

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _st = (st);                                                                   \
        if (_st != VELRI_OK) {                                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg),           \
                    (int)_st);                                                                     \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

typedef struct {
    void *h;
    size_t bytes;
} vk_test_buf;

static vk_test_buf alloc_dev_buf(velri_backend_device *dev, size_t bytes) {
    vk_test_buf tb = {.h = nullptr, .bytes = bytes};
    CHECK_OK(velri_vk_alloc(dev, bytes, 256U, VELRI_ARENA_SCRATCH, &tb.h), "alloc dev buf");
    CHECK_OK(velri_vk_zero_mem(dev, tb.h, bytes), "zero dev buf");
    return tb;
}

static velri_buffer_binding bind_tb(vk_test_buf tb) {
    return (velri_buffer_binding){.mem_handle = tb.h, .byte_offset = 0U, .byte_size = tb.bytes};
}

static void make_view_2d(velri_tensor_view *v, uint32_t sid, velri_dtype dt, size_t d0, size_t d1) {
    memset(v, 0, sizeof(*v));
    v->storage_id = sid;
    v->dtype = dt;
    v->rank = 2U;
    v->dims[0] = d0;
    v->dims[1] = d1;
    v->strides[0] = d1;
    v->strides[1] = 1U;
}

#if defined(VELRI_TEST_FAIL_RESERVE)
static bool fail_reserve;
velri_status __real_velri_vk_ensure_arg_buf_locked(velri_backend_device *, vk_buf **, size_t);
velri_status __wrap_velri_vk_ensure_arg_buf_locked(velri_backend_device *dev, vk_buf **buf, size_t n) {
    if (fail_reserve) return VELRI_ERR_NOMEM;
    return __real_velri_vk_ensure_arg_buf_locked(dev, buf, n);
}
#endif

static void make_view_3d(velri_tensor_view *v, uint32_t sid, velri_dtype dt, size_t d0, size_t d1,
                         size_t d2) {
    memset(v, 0, sizeof(*v));
    v->storage_id = sid;
    v->dtype = dt;
    v->rank = 3U;
    v->dims[0] = d0;
    v->dims[1] = d1;
    v->dims[2] = d2;
    v->strides[0] = d1 * d2;
    v->strides[1] = d2;
    v->strides[2] = 1U;
}

static void init_sdpa_region(velri_resolved_region *reg, uint32_t max_q, uint32_t max_ctx,
                             uint32_t nh, uint32_t nkvh, uint32_t d, velri_dtype kv_dt,
                             bool ring_kv, uint32_t sw) {
    memset(reg, 0, sizeof(*reg));
    reg->kind = VELRI_REGION_SDPA;
    reg->num_inputs = 3U;
    reg->num_outputs = 3U;
    reg->input_present[0] = true;
    reg->input_present[1] = true;
    reg->input_present[2] = true;
    reg->raw.kind = VELRI_REGION_SDPA;
    reg->raw.attr.sdpa = (typeof(reg->raw.attr.sdpa)){
        .n_heads = nh,
        .n_kv_heads = nkvh,
        .head_dim_k = d,
        .head_dim_v = d,
        .sliding_window = sw,
        .max_ctx = ring_kv ? 512U : 0U,
        .causal = true,
        .ring_kv = ring_kv,
    };
    make_view_2d(&reg->inputs[0], 0U, VELRI_DTYPE_F32, max_q, (size_t)nh * d);
    make_view_2d(&reg->inputs[1], 1U, VELRI_DTYPE_F32, max_q, (size_t)nkvh * d);
    make_view_2d(&reg->inputs[2], 2U, VELRI_DTYPE_F32, max_q, (size_t)nkvh * d);
    make_view_2d(&reg->outputs[0], 3U, VELRI_DTYPE_F32, max_q, (size_t)nh * d);
    make_view_3d(&reg->outputs[1], 4U, kv_dt, max_ctx, nkvh, d);
    make_view_3d(&reg->outputs[2], 5U, kv_dt, max_ctx, nkvh, d);
}

static void verify_encode_and_run(velri_backend_device *dev, vk_buf *arg_buf, uint32_t max_q,
                                  uint32_t active_t, uint32_t max_ctx, bool ring_kv, uint32_t sw,
                                  bool expect_plan_flash, int expect_pipe_id, const char *label) {
    const uint32_t nh = 4U, nkvh = 2U, d = 64U;
    vk_test_buf bq = alloc_dev_buf(dev, (size_t)max_q * nh * d * sizeof(float));
    vk_test_buf bki = alloc_dev_buf(dev, (size_t)max_q * nkvh * d * sizeof(float));
    vk_test_buf bvi = alloc_dev_buf(dev, (size_t)max_q * nkvh * d * sizeof(float));
    vk_test_buf bo = alloc_dev_buf(dev, (size_t)max_q * nh * d * sizeof(float));
    vk_test_buf bkc = alloc_dev_buf(dev, (size_t)max_ctx * nkvh * d * sizeof(float));
    vk_test_buf bvc = alloc_dev_buf(dev, (size_t)max_ctx * nkvh * d * sizeof(float));

    velri_resolved_region reg;
    init_sdpa_region(&reg, max_q, max_ctx, nh, nkvh, d, VELRI_DTYPE_F32, ring_kv, sw);

    velri_prepared_op *prep = nullptr;
    CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), label);
    CHECK(prep->flash_prefill == expect_plan_flash, label);
    CHECK(prep->stage2_prefill_pipe_id == PIPE_ATTENTION_PREFILL_F32, label);

    velri_buffer_binding ins[3] = {bind_tb(bq), bind_tb(bki), bind_tb(bvi)};
    velri_buffer_binding outs[3] = {bind_tb(bo), bind_tb(bkc), bind_tb(bvc)};
    velri_step_params sp = {
        .has_seq_len = true,
        .seq_len_override = active_t,
        .has_kv_len = true,
        .kv_len_override = 8U,
    };
    velri_submit_item item = {
        .region = &reg,
        .prepared = prep,
        .inputs = ins,
        .num_inputs = 3U,
        .outputs = outs,
        .num_outputs = 3U,
        .params = &sp,
    };

    vk_arg_writer aw0 = {.buf = arg_buf, .cap = arg_buf->size};
    vk_arg_writer aw1 = {.buf = arg_buf, .cap = arg_buf->size};
    vk_encoded_dispatch enc_u[2], enc_c[2];
    uint32_t nu = 0U, nc = 0U;
    CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, false, false, 0ULL, 0U, &aw0, nullptr,
                                   nullptr, enc_u, 2U, &nu, nullptr),
             label);
    CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, (uint64_t)arg_buf->bda, false, true, 0ULL, 0U,
                                   &aw1, nullptr, nullptr, enc_c, 2U, &nc, nullptr),
             label);
    VkPipeline p_want = velri_vk_get_pipe(dev, expect_pipe_id);
    CHECK(p_want != VK_NULL_HANDLE, label);
    CHECK(nu == 1U && nc == 1U && enc_u[0].stages[1].pipe == p_want &&
              enc_c[0].stages[1].pipe == p_want,
          label);

    velri_completion *comp = nullptr;
    CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &comp), label);
    /* A completion stays live until destroyed, even on a fast device. */
    velri_prepared_op *second = nullptr;
    const uint32_t live = dev->live_prepared_ops;
    const size_t slab = dev->prepared_arg_slab_bytes;
    const size_t paged = dev->prepared_paged_arg_bytes;
    CHECK(comp->in_use, "first slot is busy");
    const uint32_t saved_cap = comp->enc_scratch_cap;
    comp->enc_scratch_cap = 1U;
    CHECK(velri_vk_prepare_region(dev, &reg, &second) == VELRI_ERR_BUSY && !second,
          "cannot grow a busy slot");
    comp->enc_scratch_cap = saved_cap;
#if defined(VELRI_TEST_FAIL_RESERVE)
    fail_reserve = true;
    CHECK(velri_vk_prepare_region(dev, &reg, &second) == VELRI_ERR_NOMEM && !second,
          "propagate failed reserve");
    fail_reserve = false;
#endif
    CHECK(dev->live_prepared_ops == live && dev->prepared_arg_slab_bytes == slab &&
          dev->prepared_paged_arg_bytes == paged, "failed plan published no reservation");
    CHECK_OK(velri_vk_prepare_region(dev, &reg, &second), "retry while first slot is busy");
    item.prepared = second;
    velri_completion *other = nullptr;
    const uint64_t before = velri_vk_query_alloc_count(dev);
    CHECK_OK(velri_vk_wait(dev, comp), label);
    CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &other), "first run of second plan");
    CHECK_OK(velri_vk_wait(dev, other), label);
    CHECK(before == velri_vk_query_alloc_count(dev), "second plan grew buffers during submission");
    velri_vk_destroy_completion(dev, other);
    velri_vk_destroy_prepared_op(dev, second);
    velri_vk_destroy_completion(dev, comp);

    velri_vk_destroy_prepared_op(dev, prep);
    velri_vk_free(dev, bvc.h);
    velri_vk_free(dev, bkc.h);
    velri_vk_free(dev, bo.h);
    velri_vk_free(dev, bvi.h);
    velri_vk_free(dev, bki.h);
    velri_vk_free(dev, bq.h);
}

int main(void) {
    printf("=== Vulkan Raised Flash Prefill Threshold Test (VK_FLASH_PREFILL_MIN_ROWS=%u) ===\n",
           (unsigned)VK_FLASH_PREFILL_MIN_ROWS);
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t count = 0U;
    CHECK_OK(vt->enumerate_devices(&count), "vk enumerate");
    if (count == 0U) {
        printf("  [SKIP] vulkan_flash_threshold (no Vulkan 1.3 GPU available at runtime).\n");
        return 77;
    }

    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "open vk 0");
    velri_os_mutex_lock(dev->mtx);
    CHECK_OK(velri_vk_activate_locked(dev), "activate vk 0");
    vk_buf *arg_buf = nullptr;
    CHECK_OK(velri_vk_alloc_arg_buf_locked(dev, 4096U, &arg_buf), "alloc arg buf");
    velri_os_mutex_unlock(dev->mtx);

    const uint32_t max_qs[] = {1U, 2U, 8U, 31U, 64U};
    const uint32_t nh = 4U, nkvh = 2U, d = 64U, max_ctx = 128U;

    for (int f16 = 0; f16 < 2; ++f16) {
        if (f16 && !(dev->caps_mask & VK_CAP_F16_KV)) continue;
        const velri_dtype kv_dt = f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
        const int want_fb = f16 ? PIPE_ATTENTION_PREFILL_F16KV : PIPE_ATTENTION_PREFILL_F32;
        const bool has_flash = (velri_vk_flash_pipe_id(dev, f16 != 0) >= 0);

        for (size_t qi = 0U; qi < sizeof(max_qs) / sizeof(max_qs[0]); ++qi) {
            const uint32_t max_q = max_qs[qi];
            velri_resolved_region reg;
            init_sdpa_region(&reg, max_q, max_ctx, nh, nkvh, d, kv_dt, false, 0U);

            struct velri_prepared_op plan;
            CHECK_OK(velri_vk_resolve_region_pipes(dev, &reg, &plan),
                     "resolve with raised threshold");
            if (max_q == 1U) {
                CHECK(plan.stage2_prefill_pipe_id == -1 && !plan.flash_prefill,
                      "max_q=1 must not assign prefill pipe or flash");
            } else if (max_q < VK_FLASH_PREFILL_MIN_ROWS) {
                CHECK(!plan.flash_prefill, "max_q < raised threshold must disable flash_prefill");
                CHECK(plan.stage2_prefill_pipe_id == want_fb,
                      "max_q in [2, flash_min) must assign fallback prefill pipe");
            } else {
                CHECK(plan.flash_prefill == has_flash && plan.stage2_prefill_pipe_id == want_fb,
                      "max_q >= raised threshold must assign both fallback and flash");
            }
        }
    }

    const int flash_f32_pid = velri_vk_flash_pipe_id(dev, false);
    const bool has_flash_f32 = (flash_f32_pid >= 0);

    /* 1. Plan-time fallback: max_q=8 < 64, active_t=4 -> !flash_prefill, runs attention_prefill. */
    verify_encode_and_run(dev, arg_buf, 8U, 4U, 128U, false, 0U, false,
                          PIPE_ATTENTION_PREFILL_F32, "plan-time fallback max_q=8 active_t=4");

    /* 2. Encode-time fallback: max_q=64 >= 64 (flash_prefill=true), active_t=4 < 64 -> dispatch
     *    gate rejects flash via VK_FLASH_PREFILL_MIN_ROWS and runs attention_prefill. */
    verify_encode_and_run(dev, arg_buf, 64U, 4U, 128U, false, 0U, has_flash_f32,
                          PIPE_ATTENTION_PREFILL_F32, "encode-time fallback max_q=64 active_t=4");

    /* 3. Above threshold: ring_kv skips FA2 so active_t=64 >= 64 selects scalar flash. */
    verify_encode_and_run(dev, arg_buf, 64U, 64U, 128U, true, 48U, has_flash_f32,
                          has_flash_f32 ? flash_f32_pid : PIPE_ATTENTION_PREFILL_F32,
                          "above-threshold flash max_q=64 active_t=64");

    velri_os_mutex_lock(dev->mtx);
    velri_vk_free_buf_locked(dev, arg_buf);
    velri_os_mutex_unlock(dev->mtx);
    vt->close_device(dev);
    printf("  [PASS] vulkan_flash_threshold: prefill fallback gated on max_q >= 2U independent of "
           "VK_FLASH_PREFILL_MIN_ROWS=%u (plan + encode verified)\n",
           (unsigned)VK_FLASH_PREFILL_MIN_ROWS);
    return 0;
}
