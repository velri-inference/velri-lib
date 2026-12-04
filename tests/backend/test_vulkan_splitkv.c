#include "attention_splitkv_cases.h"
#include "reference.h"
#include "test_graph_helpers.h"
#include "velri_vk_abi.h"
#include "velri_lib/velri_lib.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_OK(st, msg)                                                                          \
    do {                                                                                           \
        velri_status _s = (st);                                                                    \
        if (_s != VELRI_OK) {                                                                      \
            fprintf(stderr, "FAIL [%s:%d]: %s (status=%d)\n", __FILE__, __LINE__, (msg), (int)_s); \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

extern const velri_backend_vtable *velri_backend_vulkan_vtable(void);

static uint64_t next_rng(uint64_t *state) {
    *state = (*state) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state;
}

static float rand_f32(uint64_t *state, float scale) {
    return ((float)(int32_t)(next_rng(state) >> 40U) / 8388608.0f) * scale;
}

static uint16_t f32_to_f16_simple(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16U) & 0x8000U;
    int32_t e = (int32_t)((u >> 23U) & 0xFFU) - 127 + 15;
    uint32_t m = u & 0x007FFFFFU;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00U);
    return (uint16_t)(s | ((uint32_t)e << 10U) | (m >> 13U));
}

static void init_rope_tables(float *cos_tbl, float *sin_tbl, uint32_t max_ctx, uint32_t head_dim) {
    uint32_t half = head_dim / 2U;
    for (uint32_t pos = 0U; pos < max_ctx; ++pos) {
        for (uint32_t i = 0U; i < half; ++i) {
            double freq = 1.0 / pow(10000.0, (2.0 * (double)i) / (double)head_dim);
            double ang = (double)pos * freq;
            cos_tbl[(size_t)pos * half + i] = (float)cos(ang);
            sin_tbl[(size_t)pos * half + i] = (float)sin(ang);
        }
    }
}

/* 1. White-box GPU vs CPU assertion: dispatch the real `vk_sdpa_indirect_setup` shader across
 *    a matrix of shapes (including the Vulkan#1 reproducer: n_heads=32, GQA=4, d=128,
 *    target_wgs=140, kv=2048) and assert `gpu_sp == velri_vk_choose_split_kv(&pol, eff_kv)`. */
static void test_gpu_indirect_setup_matches_cpu_policy(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "vk open_device 0");

    velri_os_mutex_lock(dev->mtx);
    velri_status ast = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    CHECK_OK(ast, "vk activate");

    VkPipeline setup_pipe = velri_vk_get_pipe(dev, PIPE_SDPA_INDIRECT_SETUP);
    CHECK(setup_pipe != VK_NULL_HANDLE, "compile vk_sdpa_indirect_setup");

    typedef struct {
        const char *label;
        vk_splitkv_policy pol;
        uint32_t max_ctx;
        uint32_t sliding_window;
        uint32_t kv_pos;
    } split_case;

    const split_case cases[] = {
        /* Exact Vulkan#1 reproducer: grouped F16KV, nh=32, GQA 4, d=128, target_wgs=140, kv=2048. */
        {"grouped-f16-gqa4-kv2048",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         4096U, 0U, 2047U},
        {"grouped-f16-gqa4-kv4096",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         8192U, 0U, 4095U},
        {"grouped-f16-gqa4-kv8192",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         8192U, 0U, 8191U},
        {"grouped-f16-gqa4-kv512",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         4096U, 0U, 511U},
        {"grouped-f16-gqa4-kv128-nosplit",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         4096U, 0U, 127U},
        {"ungrouped-f16-clamped32-kv2048",
         {.n_heads = 32U, .n_kv_heads = 32U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 32U, .group_heads = 1U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 32U},
         4096U, 0U, 2047U},
        {"f32-lim16-kv1024",
         {.n_heads = 16U, .n_kv_heads = 4U, .d_v = 64U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 16U, .group_heads = 1U, .target_wgs = 96U, .keys_per_split = 16U,
          .max_splits_cap = 16U},
         4096U, 0U, 1023U},
        {"sliding-window-cap512-at-kv3000",
         {.n_heads = 32U, .n_kv_heads = 8U, .d_v = 128U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 4U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 64U},
         4096U, 512U, 2999U},
        {"d256-gqa2-kv4096",
         {.n_heads = 16U, .n_kv_heads = 8U, .d_v = 256U, .min_len = VK_SPLITKV_SLICED_MIN_KV_LEN,
          .split_limit = 64U, .group_heads = 2U, .target_wgs = 140U, .keys_per_split = 16U,
          .max_splits_cap = 32U},
         8192U, 0U, 4095U},
    };
    const size_t ncases = sizeof(cases) / sizeof(cases[0]);

    velri_os_mutex_lock(dev->mtx);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    CHECK_OK(velri_vk_init_cmd_slot(dev, &pool, &cmd, &fence), "init cmd slot");

    vk_buf *step_buf = nullptr;
    vk_buf *desc_buf = nullptr;
    vk_buf *entries_buf = nullptr;
    CHECK_OK(velri_vk_alloc_readback_locked(dev, sizeof(vk_gpu_step_params), &step_buf), "step_buf");
    CHECK_OK(velri_vk_alloc_readback_locked(dev, sizeof(vk_sdpa_layer_desc), &desc_buf), "desc_buf");
    CHECK_OK(velri_vk_alloc_readback_locked(dev, VK_SDPA_INDIRECT_ENTRY_BYTES, &entries_buf),
             "entries_buf");

    for (size_t i = 0U; i < ncases; ++i) {
        const split_case *c = &cases[i];
        uint32_t eff_kv =
            velri_vk_effective_splitkv_len(c->kv_pos, c->max_ctx, c->sliding_window);
        uint32_t cpu_sp = velri_vk_choose_split_kv(&c->pol, eff_kv);

        vk_gpu_step_params *sp = (vk_gpu_step_params *)step_buf->host_map;
        memset(sp, 0, sizeof(*sp));
        sp->seq_len = 1U;
        sp->pos_offset = c->kv_pos;
        sp->kv_pos = c->kv_pos;

        vk_sdpa_layer_desc *ld = (vk_sdpa_layer_desc *)desc_buf->host_map;
        *ld = (vk_sdpa_layer_desc){
            .n_heads = c->pol.n_heads,
            .n_kv_heads = c->pol.n_kv_heads,
            .d_k = c->pol.d_v,
            .d_v = c->pol.d_v,
            .max_ctx = c->max_ctx,
            .sliding_window = c->sliding_window,
            .min_len = c->pol.min_len,
            .split_limit = c->pol.split_limit,
            .group_heads = c->pol.group_heads,
            .target_wgs = c->pol.target_wgs,
            .keys_per_split = c->pol.keys_per_split,
            .max_splits_cap = c->pol.max_splits_cap,
            .can_slice_decode = 1U,
            .allow_reduce_slice = 1U,
            .causal = 1U,
            .pad = 0U,
        };
        memset(entries_buf->host_map, 0, VK_SDPA_INDIRECT_ENTRY_BYTES);

        CHECK(dev->vkResetFences(dev->device, 1U, &fence) == VK_SUCCESS, "reset fence");
        CHECK(dev->vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS, "reset cmd");
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        CHECK(dev->vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS, "begin cmd");
        vk_sdpa_indirect_setup_args sa = {
            .step_params = (uint64_t)step_buf->bda,
            .descs = (uint64_t)desc_buf->bda,
            .entries = (uint64_t)entries_buf->bda,
            .num_layers = 1U,
            .pad = 0U,
        };
        dev->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, setup_pipe);
        dev->vkCmdPushConstants(cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                                (uint32_t)sizeof(sa), &sa);
        dev->vkCmdDispatch(cmd, 1U, 1U, 1U);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_PIPELINE_STAGE_HOST_BIT, 0U, 1U, &mb, 0U, nullptr, 0U, nullptr);
        CHECK(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS, "end cmd");

        VkCommandBufferSubmitInfo cbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmd,
        };
        VkSubmitInfo2 si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1U,
            .pCommandBufferInfos = &cbi,
        };
        CHECK(dev->vkQueueSubmit2(dev->queue, 1U, &si, fence) == VK_SUCCESS, "submit");
        CHECK(dev->vkWaitForFences(dev->device, 1U, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
              "wait");

        const uint32_t *ent = (const uint32_t *)entries_buf->host_map;
        uint32_t gpu_sp = (ent[0] > 0U) ? ent[9] : 1U;
        if (gpu_sp != cpu_sp) {
            fprintf(stderr,
                    "FAIL [%s]: GPU indirect setup chose %u splits, CPU choose_split_kv chose %u\n",
                    c->label, gpu_sp, cpu_sp);
            exit(1);
        }
    }

    velri_vk_free_buf_locked(dev, entries_buf);
    velri_vk_free_buf_locked(dev, desc_buf);
    velri_vk_free_buf_locked(dev, step_buf);
    dev->vkDestroyFence(dev->device, fence, nullptr);
    dev->vkDestroyCommandPool(dev->device, pool, nullptr);
    velri_os_mutex_unlock(dev->mtx);
    vt->close_device(dev);
    printf("  [PASS] vulkan_splitkv: GPU indirect setup matches CPU choose_split_kv across %zu cases\n",
           ncases);
}

/* 2. End-to-end bit-exact parity: captured vs uncaptured grouped F16KV SDPA decode
 *    (n_heads=32, n_kv_heads=8, d=128, kv_len=2048) must execute the same split count
 *    and produce bit-identical (0 ULP) outputs. */
static void test_captured_vs_uncaptured_grouped_f16_decode(void) {
    const char *vk_only[1] = {"vulkan"};
    velri_context_config cfg = {.enabled_backends = vk_only, .num_enabled_backends = 1U};
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &ctx), "vk ctx");
    velri_device_id vk_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "vulkan", 0U, &vk_dev), "find vulkan 0");

    enum { NH = 32, NKVH = 8, D = 128, MAX_CTX = 2048 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph");
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, vk_dev, vk_dev, &b), "builder");

    const size_t dq[2] = {1U, (size_t)NH * D};
    const size_t dkv_in[2] = {1U, (size_t)NKVH * D};
    const size_t dkv_c[3] = {MAX_CTX, NKVH, D};
    velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
    velri_tensor ki = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor vi = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor kc = velri_b_state_ex(b, 1ULL, VELRI_DTYPE_F16, 3U, dkv_c, 0U);
    velri_tensor vc = velri_b_state_ex(b, 2ULL, VELRI_DTYPE_F16, 3U, dkv_c, 0U);
    const velri_sdpa_params spec = {
        .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = D, .head_dim_v = D, .causal = true,
    };
    velri_tensor attn_out = velri_region_sdpa(b, q, ki, vi, kc, vc, &spec);
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, dq);
    velri_op_desc copy_op = {
        .kind = VELRI_OP_VEC_AXPBY,
        .inputs = {attn_out.view_id, attn_out.view_id},
        .num_inputs = 2U,
        .outputs = {out.view_id},
        .num_outputs = 1U,
        .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &copy_op, vk_dev, nullptr), "add output copy op");
    CHECK_OK(velri_b_status(b), "build sdpa graph");
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare plan");

    velri_slot *slot_cap = nullptr;
    velri_slot *slot_uncap = nullptr;
    CHECK_OK(velri_slot_create(plan, &slot_cap), "slot_cap");
    CHECK_OK(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slot_uncap), "slot_uncap");

    const size_t q_elems = (size_t)NH * D;
    const size_t kv_in_elems = (size_t)NKVH * D;
    const size_t kv_cache_elems = (size_t)MAX_CTX * NKVH * D;
    float *hq = (float *)malloc(q_elems * sizeof(float));
    float *hki = (float *)malloc(kv_in_elems * sizeof(float));
    float *hvi = (float *)malloc(kv_in_elems * sizeof(float));
    uint16_t *hkc = (uint16_t *)malloc(kv_cache_elems * sizeof(uint16_t));
    uint16_t *hvc = (uint16_t *)malloc(kv_cache_elems * sizeof(uint16_t));
    float *out_cap = (float *)calloc(q_elems, sizeof(float));
    float *out_uncap = (float *)calloc(q_elems, sizeof(float));
    CHECK(hq && hki && hvi && hkc && hvc && out_cap && out_uncap, "host allocs");

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0U; i < q_elems; ++i) hq[i] = rand_f32(&rng, 0.25f);
    for (size_t i = 0U; i < kv_in_elems; ++i) {
        hki[i] = rand_f32(&rng, 0.25f);
        hvi[i] = rand_f32(&rng, 0.25f);
    }
    for (size_t i = 0U; i < kv_cache_elems; ++i) {
        hkc[i] = f32_to_f16_simple(rand_f32(&rng, 0.25f));
        hvc[i] = f32_to_f16_simple(rand_f32(&rng, 0.25f));
    }

    CHECK_OK(velri_slot_bind_host(slot_cap, kc.storage_id, hkc, kv_cache_elems * sizeof(uint16_t)),
             "bind kc cap");
    CHECK_OK(velri_slot_bind_host(slot_cap, vc.storage_id, hvc, kv_cache_elems * sizeof(uint16_t)),
             "bind vc cap");
    CHECK_OK(velri_slot_sync_state_from_host(slot_cap, kc.storage_id), "sync kc cap");
    CHECK_OK(velri_slot_sync_state_from_host(slot_cap, vc.storage_id), "sync vc cap");
    CHECK_OK(velri_slot_bind_host(slot_uncap, kc.storage_id, hkc, kv_cache_elems * sizeof(uint16_t)),
             "bind kc uncap");
    CHECK_OK(velri_slot_bind_host(slot_uncap, vc.storage_id, hvc, kv_cache_elems * sizeof(uint16_t)),
             "bind vc uncap");
    CHECK_OK(velri_slot_sync_state_from_host(slot_uncap, kc.storage_id), "sync kc uncap");
    CHECK_OK(velri_slot_sync_state_from_host(slot_uncap, vc.storage_id), "sync vc uncap");

    CHECK_OK(velri_slot_bind_host(slot_cap, q.storage_id, hq, q_elems * sizeof(float)), "bind q cap");
    CHECK_OK(velri_slot_bind_host(slot_cap, ki.storage_id, hki, kv_in_elems * sizeof(float)), "bind k cap");
    CHECK_OK(velri_slot_bind_host(slot_cap, vi.storage_id, hvi, kv_in_elems * sizeof(float)), "bind v cap");
    CHECK_OK(velri_slot_bind_host(slot_cap, out.storage_id, out_cap, q_elems * sizeof(float)), "bind o cap");

    CHECK_OK(velri_slot_bind_host(slot_uncap, q.storage_id, hq, q_elems * sizeof(float)), "bind q uncap");
    CHECK_OK(velri_slot_bind_host(slot_uncap, ki.storage_id, hki, kv_in_elems * sizeof(float)), "bind k uncap");
    CHECK_OK(velri_slot_bind_host(slot_uncap, vi.storage_id, hvi, kv_in_elems * sizeof(float)), "bind v uncap");
    CHECK_OK(velri_slot_bind_host(slot_uncap, out.storage_id, out_uncap, q_elems * sizeof(float)), "bind o uncap");

    const uint32_t test_positions[] = {511U, 1023U, 2047U};
    for (size_t pi = 0U; pi < sizeof(test_positions) / sizeof(test_positions[0]); ++pi) {
        velri_step_params sp = {
            .pos_offset_override = test_positions[pi], .has_pos_offset = true,
            .seq_len_override = 1U, .has_seq_len = true,
            .kv_len_override = test_positions[pi], .has_kv_len = true,
        };
        CHECK_OK(velri_slot_run(slot_cap, &sp, nullptr), "run captured");
        CHECK_OK(velri_slot_run(slot_uncap, &sp, nullptr), "run uncaptured");
        CHECK(velri_slot_last_run_graph_replays(slot_cap) >= 1U, "captured slot replayed graph");
        CHECK(velri_slot_last_run_graph_replays(slot_uncap) == 0U, "uncaptured slot did not replay");
        CHECK(memcmp(out_cap, out_uncap, q_elems * sizeof(float)) == 0,
              "captured and uncaptured grouped F16KV decode must be bit-identical (same split count)");
    }

    free(out_uncap); free(out_cap); free(hvc); free(hkc); free(hvi); free(hki); free(hq);
    velri_slot_destroy(slot_uncap);
    velri_slot_destroy(slot_cap);
    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    velri_context_destroy(ctx);
    printf("  [PASS] vulkan_splitkv: bit-exact captured vs uncaptured grouped F16KV decode parity (kv=512,1024,2048)\n");
}

/* 3. White-box fast-W8 captured vs uncaptured split-count AND numeric parity across
 *    GQA-1/2/4, d=64 & d=128, F16KV & F32KV, kv in {200, 600, 2048, 8192}.
 *    Directly constructs the 20-item W8A8 Pre-Norm decode layer, verifies `cg->fast_meta_buf != nullptr`
 *    (proving the fast-W8 batch fusion ran through lowering.c -> single recorder), reads back
 *    `cg->indirect_buf` after replay to assert exact runtime GPU split-count & group parity against
 *    the real uncaptured `velri_vk_encode_batch` output on the same items, and compares output
 *    vectors against `velri_vk_submit_batch`. */

static void make_view_1d(velri_tensor_view *v, velri_storage_id sid, velri_dtype dt, size_t n) {
    CHECK_OK(velri_tensor_view_contiguous(sid, dt, 1U, &n, 0U, v), "view1d");
}

static void make_view_2d(velri_tensor_view *v, velri_storage_id sid, velri_dtype dt, size_t r,
                         size_t c) {
    size_t d[2] = {r, c};
    CHECK_OK(velri_tensor_view_contiguous(sid, dt, 2U, d, 0U, v), "view2d");
}

static void make_view_3d(velri_tensor_view *v, velri_storage_id sid, velri_dtype dt, size_t d0,
                         size_t d1, size_t d2) {
    size_t d[3] = {d0, d1, d2};
    CHECK_OK(velri_tensor_view_contiguous(sid, dt, 3U, d, 0U, v), "view3d");
}

typedef struct {
    void *h;
    size_t bytes;
} vk_test_buf;

static vk_test_buf alloc_dev_buf(velri_backend_device *dev, size_t bytes, const void *init) {
    vk_test_buf tb = {.h = nullptr, .bytes = bytes};
    CHECK_OK(velri_vk_alloc(dev, bytes, 256U, VELRI_ARENA_WEIGHT, &tb.h), "vk alloc");
    if (init) {
        velri_buffer_binding b = {.mem_handle = tb.h, .byte_offset = 0U, .byte_size = bytes};
        CHECK_OK(velri_vk_copy_from_ram(dev, &b, init, bytes), "vk upload");
    } else {
        CHECK_OK(velri_vk_zero_mem(dev, tb.h, bytes), "vk zero");
    }
    return tb;
}

static velri_buffer_binding bind_tb(vk_test_buf tb) {
    return (velri_buffer_binding){.mem_handle = tb.h, .byte_offset = 0U, .byte_size = tb.bytes};
}

static void verify_fast_w8_direct_case(velri_backend_device *dev, const char *label,
                                       uint32_t nh, uint32_t nkvh, uint32_t hd, bool f16_kv) {
    enum { MAX_CTX = 8192 };
    const uint32_t dim = nh * hd;
    const uint32_t q_dim = nh * hd;
    const uint32_t kv_dim = nkvh * hd;
    const uint32_t ff = dim * 2U;
    const uint32_t half_hd = hd / 2U;

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)nh << 24U) ^ ((uint64_t)nkvh << 16U) ^
                   ((uint64_t)hd << 8U) ^ (f16_kv ? 1ULL : 0ULL);

    float *h_x_init = (float *)malloc((size_t)dim * sizeof(float));
    float *h_nw0 = (float *)malloc((size_t)dim * sizeof(float));
    float *h_nw1 = (float *)malloc((size_t)dim * sizeof(float));
    float *h_cos = (float *)malloc((size_t)MAX_CTX * half_hd * sizeof(float));
    float *h_sin = (float *)malloc((size_t)MAX_CTX * half_hd * sizeof(float));
    int8_t *h_qw = (int8_t *)malloc((size_t)q_dim * dim);
    int8_t *h_kw = (int8_t *)malloc((size_t)kv_dim * dim);
    int8_t *h_vw = (int8_t *)malloc((size_t)kv_dim * dim);
    int8_t *h_ow = (int8_t *)malloc((size_t)dim * q_dim);
    int8_t *h_gw = (int8_t *)malloc((size_t)ff * dim);
    int8_t *h_uw = (int8_t *)malloc((size_t)ff * dim);
    int8_t *h_dw = (int8_t *)malloc((size_t)dim * ff);
    float *h_qs = (float *)malloc((size_t)q_dim * sizeof(float));
    float *h_ks = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *h_vs = (float *)malloc((size_t)kv_dim * sizeof(float));
    float *h_os = (float *)malloc((size_t)dim * sizeof(float));
    float *h_gs = (float *)malloc((size_t)ff * sizeof(float));
    float *h_us = (float *)malloc((size_t)ff * sizeof(float));
    float *h_ds = (float *)malloc((size_t)dim * sizeof(float));
    size_t kv_elems = (size_t)MAX_CTX * nkvh * hd;
    size_t kv_elem_sz = f16_kv ? sizeof(uint16_t) : sizeof(float);
    void *h_kc = malloc(kv_elems * kv_elem_sz);
    void *h_vc = malloc(kv_elems * kv_elem_sz);
    float *out_fast = (float *)calloc((size_t)dim, sizeof(float));
    float *out_uncap = (float *)calloc((size_t)dim, sizeof(float));
    CHECK(h_x_init && h_nw0 && h_nw1 && h_cos && h_sin && h_qw && h_kw && h_vw && h_ow && h_gw &&
              h_uw && h_dw && h_qs && h_ks && h_vs && h_os && h_gs && h_us && h_ds && h_kc &&
              h_vc && out_fast && out_uncap,
          "host allocs direct fast_w8");

    const float s_dim = 1.0f / (64.0f * sqrtf((float)dim));
    const float s_q = 1.0f / (64.0f * sqrtf((float)q_dim));
    const float s_ff = 1.0f / (64.0f * sqrtf((float)ff));
    for (uint32_t i = 0U; i < dim; ++i) {
        h_x_init[i] = rand_f32(&rng, 0.5f);
        h_nw0[i] = 1.0f + rand_f32(&rng, 0.05f);
        h_nw1[i] = 1.0f + rand_f32(&rng, 0.05f);
        h_os[i] = s_q;
        h_ds[i] = s_ff;
    }
    for (uint32_t i = 0U; i < q_dim; ++i) h_qs[i] = s_dim;
    for (uint32_t i = 0U; i < kv_dim; ++i) { h_ks[i] = s_dim; h_vs[i] = s_dim; }
    for (uint32_t i = 0U; i < ff; ++i) { h_gs[i] = s_dim; h_us[i] = s_dim; }
    for (size_t i = 0U; i < (size_t)q_dim * dim; ++i) h_qw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
    for (size_t i = 0U; i < (size_t)kv_dim * dim; ++i) {
        h_kw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
        h_vw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
    }
    for (size_t i = 0U; i < (size_t)dim * q_dim; ++i) h_ow[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
    for (size_t i = 0U; i < (size_t)ff * dim; ++i) {
        h_gw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
        h_uw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
    }
    for (size_t i = 0U; i < (size_t)dim * ff; ++i) h_dw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
    init_rope_tables(h_cos, h_sin, MAX_CTX, hd);
    for (size_t i = 0U; i < kv_elems; ++i) {
        float fk = rand_f32(&rng, 0.25f);
        float fv = rand_f32(&rng, 0.25f);
        if (f16_kv) {
            ((uint16_t *)h_kc)[i] = f32_to_f16_simple(fk);
            ((uint16_t *)h_vc)[i] = f32_to_f16_simple(fv);
        } else {
            ((float *)h_kc)[i] = fk;
            ((float *)h_vc)[i] = fv;
        }
    }

    /* Allocate device buffers (distinct storages, all 256-byte aligned). */
    enum {
        B_X = 0, B_NW0, B_R0, B_XI8_0, B_XS0, B_QW, B_QS, B_KW, B_KS, B_VW, B_VS,
        B_QB, B_KB, B_VB, B_COS, B_SIN, B_KC, B_VC, B_ATTN, B_OI8, B_OS, B_OW, B_OSC, B_OY,
        B_NW1, B_R1, B_XI8_1, B_XS1, B_GW, B_GS, B_UW, B_US, B_GY, B_UY, B_DI8, B_DS,
        B_DW, B_DSC, B_DY, B_COUNT
    };
    vk_test_buf bufs[B_COUNT];
    bufs[B_X]     = alloc_dev_buf(dev, (size_t)dim * sizeof(float), h_x_init);
    bufs[B_NW0]   = alloc_dev_buf(dev, (size_t)dim * sizeof(float), h_nw0);
    bufs[B_R0]    = alloc_dev_buf(dev, (size_t)dim * sizeof(float), nullptr);
    bufs[B_XI8_0] = alloc_dev_buf(dev, (size_t)dim, nullptr);
    bufs[B_XS0]   = alloc_dev_buf(dev, sizeof(float), nullptr);
    bufs[B_QW]    = alloc_dev_buf(dev, (size_t)q_dim * dim, h_qw);
    bufs[B_QS]    = alloc_dev_buf(dev, (size_t)q_dim * sizeof(float), h_qs);
    bufs[B_KW]    = alloc_dev_buf(dev, (size_t)kv_dim * dim, h_kw);
    bufs[B_KS]    = alloc_dev_buf(dev, (size_t)kv_dim * sizeof(float), h_ks);
    bufs[B_VW]    = alloc_dev_buf(dev, (size_t)kv_dim * dim, h_vw);
    bufs[B_VS]    = alloc_dev_buf(dev, (size_t)kv_dim * sizeof(float), h_vs);
    bufs[B_QB]    = alloc_dev_buf(dev, (size_t)q_dim * sizeof(float), nullptr);
    bufs[B_KB]    = alloc_dev_buf(dev, (size_t)kv_dim * sizeof(float), nullptr);
    bufs[B_VB]    = alloc_dev_buf(dev, (size_t)kv_dim * sizeof(float), nullptr);
    bufs[B_COS]   = alloc_dev_buf(dev, (size_t)MAX_CTX * half_hd * sizeof(float), h_cos);
    bufs[B_SIN]   = alloc_dev_buf(dev, (size_t)MAX_CTX * half_hd * sizeof(float), h_sin);
    bufs[B_KC]    = alloc_dev_buf(dev, kv_elems * kv_elem_sz, h_kc);
    bufs[B_VC]    = alloc_dev_buf(dev, kv_elems * kv_elem_sz, h_vc);
    bufs[B_ATTN]  = alloc_dev_buf(dev, (size_t)q_dim * sizeof(float), nullptr);
    bufs[B_OI8]   = alloc_dev_buf(dev, (size_t)q_dim, nullptr);
    bufs[B_OS]    = alloc_dev_buf(dev, sizeof(float), nullptr);
    bufs[B_OW]    = alloc_dev_buf(dev, (size_t)dim * q_dim, h_ow);
    bufs[B_OSC]   = alloc_dev_buf(dev, (size_t)dim * sizeof(float), h_os);
    bufs[B_OY]    = alloc_dev_buf(dev, (size_t)dim * sizeof(float), nullptr);
    bufs[B_NW1]   = alloc_dev_buf(dev, (size_t)dim * sizeof(float), h_nw1);
    bufs[B_R1]    = alloc_dev_buf(dev, (size_t)dim * sizeof(float), nullptr);
    bufs[B_XI8_1] = alloc_dev_buf(dev, (size_t)dim, nullptr);
    bufs[B_XS1]   = alloc_dev_buf(dev, sizeof(float), nullptr);
    bufs[B_GW]    = alloc_dev_buf(dev, (size_t)ff * dim, h_gw);
    bufs[B_GS]    = alloc_dev_buf(dev, (size_t)ff * sizeof(float), h_gs);
    bufs[B_UW]    = alloc_dev_buf(dev, (size_t)ff * dim, h_uw);
    bufs[B_US]    = alloc_dev_buf(dev, (size_t)ff * sizeof(float), h_us);
    bufs[B_GY]    = alloc_dev_buf(dev, (size_t)ff * sizeof(float), nullptr);
    bufs[B_UY]    = alloc_dev_buf(dev, (size_t)ff * sizeof(float), nullptr);
    bufs[B_DI8]   = alloc_dev_buf(dev, (size_t)ff, nullptr);
    bufs[B_DS]    = alloc_dev_buf(dev, sizeof(float), nullptr);
    bufs[B_DW]    = alloc_dev_buf(dev, (size_t)dim * ff, h_dw);
    bufs[B_DSC]   = alloc_dev_buf(dev, (size_t)dim * sizeof(float), h_ds);
    bufs[B_DY]    = alloc_dev_buf(dev, (size_t)dim * sizeof(float), nullptr);

    velri_resolved_op ops[20];
    memset(ops, 0, sizeof(ops));
    velri_resolved_region sdpa_reg;
    memset(&sdpa_reg, 0, sizeof(sdpa_reg));
    velri_buffer_binding in_b[20][VELRI_OP_MAX_INPUTS];
    velri_buffer_binding out_b[20][VELRI_OP_MAX_OUTPUTS];
    memset(in_b, 0, sizeof(in_b));
    memset(out_b, 0, sizeof(out_b));
    velri_submit_item items[20];
    memset(items, 0, sizeof(items));

    velri_dtype kv_dt = f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;

    /* 0: RMSNorm0 */
    ops[0].kind = VELRI_OP_RMSNORM;
    ops[0].num_inputs = 2U; ops[0].input_present[0] = true; ops[0].input_present[1] = true;
    ops[0].num_outputs = 1U; ops[0].raw.attr.rmsnorm.eps = 1e-6f;
    make_view_2d(&ops[0].inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    make_view_1d(&ops[0].inputs[1], B_NW0, VELRI_DTYPE_F32, dim);
    make_view_2d(&ops[0].outputs[0], B_R0, VELRI_DTYPE_F32, 1U, dim);
    in_b[0][0] = bind_tb(bufs[B_X]); in_b[0][1] = bind_tb(bufs[B_NW0]);
    out_b[0][0] = bind_tb(bufs[B_R0]);

    /* 1: Quantize0 */
    ops[1].kind = VELRI_OP_QUANTIZE_ROW;
    ops[1].num_inputs = 1U; ops[1].input_present[0] = true; ops[1].num_outputs = 2U;
    make_view_2d(&ops[1].inputs[0], B_R0, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[1].outputs[0], B_XI8_0, VELRI_DTYPE_I8, 1U, dim);
    make_view_1d(&ops[1].outputs[1], B_XS0, VELRI_DTYPE_F32, 1U);
    in_b[1][0] = bind_tb(bufs[B_R0]);
    out_b[1][0] = bind_tb(bufs[B_XI8_0]); out_b[1][1] = bind_tb(bufs[B_XS0]);

    /* 2, 3, 4: Q, K, V W8A8 Linear */
    const uint32_t qkv_m[3] = {q_dim, kv_dim, kv_dim};
    const uint32_t qkv_w[3] = {B_QW, B_KW, B_VW};
    const uint32_t qkv_s[3] = {B_QS, B_KS, B_VS};
    const uint32_t qkv_y[3] = {B_QB, B_KB, B_VB};
    for (uint32_t p = 0U; p < 3U; ++p) {
        uint32_t i = 2U + p;
        ops[i].kind = VELRI_OP_LINEAR;
        ops[i].num_inputs = 5U; ops[i].num_outputs = 1U;
        ops[i].input_present[0] = true; ops[i].input_present[1] = true;
        ops[i].input_present[3] = true; ops[i].input_present[4] = true;
        ops[i].raw.attr.linear.desc = velri_desc_w8a8_f32();
        make_view_2d(&ops[i].inputs[0], B_XI8_0, VELRI_DTYPE_I8, 1U, dim);
        make_view_2d(&ops[i].inputs[1], qkv_w[p], VELRI_DTYPE_I8, qkv_m[p], dim);
        make_view_1d(&ops[i].inputs[3], B_XS0, VELRI_DTYPE_F32, 1U);
        make_view_1d(&ops[i].inputs[4], qkv_s[p], VELRI_DTYPE_F32, qkv_m[p]);
        make_view_2d(&ops[i].outputs[0], qkv_y[p], VELRI_DTYPE_F32, 1U, qkv_m[p]);
        in_b[i][0] = bind_tb(bufs[B_XI8_0]); in_b[i][1] = bind_tb(bufs[qkv_w[p]]);
        in_b[i][3] = bind_tb(bufs[B_XS0]);   in_b[i][4] = bind_tb(bufs[qkv_s[p]]);
        out_b[i][0] = bind_tb(bufs[qkv_y[p]]);
    }

    /* 5, 6: RoPE Q, K */
    const uint32_t rope_h[2] = {nh, nkvh};
    const uint32_t rope_b[2] = {B_QB, B_KB};
    for (uint32_t p = 0U; p < 2U; ++p) {
        uint32_t i = 5U + p;
        ops[i].kind = VELRI_OP_ROPE;
        ops[i].num_inputs = 3U; ops[i].num_outputs = 1U;
        ops[i].input_present[0] = true; ops[i].input_present[1] = true; ops[i].input_present[2] = true;
        ops[i].raw.attr.rope.rotary_dim = hd;
        ops[i].raw.attr.rope.mode = VELRI_ROPE_HALF;
        make_view_3d(&ops[i].inputs[0], rope_b[p], VELRI_DTYPE_F32, 1U, rope_h[p], hd);
        make_view_2d(&ops[i].inputs[1], B_COS, VELRI_DTYPE_F32, MAX_CTX, half_hd);
        make_view_2d(&ops[i].inputs[2], B_SIN, VELRI_DTYPE_F32, MAX_CTX, half_hd);
        make_view_3d(&ops[i].outputs[0], rope_b[p], VELRI_DTYPE_F32, 1U, rope_h[p], hd);
        in_b[i][0] = bind_tb(bufs[rope_b[p]]); in_b[i][1] = bind_tb(bufs[B_COS]);
        in_b[i][2] = bind_tb(bufs[B_SIN]);
        out_b[i][0] = bind_tb(bufs[rope_b[p]]);
    }

    /* 7: REGION_SDPA */
    sdpa_reg.kind = VELRI_REGION_SDPA;
    sdpa_reg.num_inputs = 3U; sdpa_reg.num_outputs = 3U;
    sdpa_reg.input_present[0] = true; sdpa_reg.input_present[1] = true; sdpa_reg.input_present[2] = true;
    sdpa_reg.raw.kind = VELRI_REGION_SDPA;
    sdpa_reg.raw.attr.sdpa.n_heads = nh;
    sdpa_reg.raw.attr.sdpa.n_kv_heads = nkvh;
    sdpa_reg.raw.attr.sdpa.head_dim_k = hd;
    sdpa_reg.raw.attr.sdpa.head_dim_v = hd;
    sdpa_reg.raw.attr.sdpa.causal = true;
    sdpa_reg.raw.attr.sdpa.scale = 1.0f / sqrtf((float)hd);
    make_view_2d(&sdpa_reg.inputs[0], B_QB, VELRI_DTYPE_F32, 1U, q_dim);
    make_view_2d(&sdpa_reg.inputs[1], B_KB, VELRI_DTYPE_F32, 1U, kv_dim);
    make_view_2d(&sdpa_reg.inputs[2], B_VB, VELRI_DTYPE_F32, 1U, kv_dim);
    make_view_2d(&sdpa_reg.outputs[0], B_ATTN, VELRI_DTYPE_F32, 1U, q_dim);
    make_view_3d(&sdpa_reg.outputs[1], B_KC, kv_dt, MAX_CTX, nkvh, hd);
    make_view_3d(&sdpa_reg.outputs[2], B_VC, kv_dt, MAX_CTX, nkvh, hd);
    in_b[7][0] = bind_tb(bufs[B_QB]);   in_b[7][1] = bind_tb(bufs[B_KB]); in_b[7][2] = bind_tb(bufs[B_VB]);
    out_b[7][0] = bind_tb(bufs[B_ATTN]); out_b[7][1] = bind_tb(bufs[B_KC]); out_b[7][2] = bind_tb(bufs[B_VC]);

    /* 8: Quantize O */
    ops[8].kind = VELRI_OP_QUANTIZE_ROW;
    ops[8].num_inputs = 1U; ops[8].input_present[0] = true; ops[8].num_outputs = 2U;
    make_view_2d(&ops[8].inputs[0], B_ATTN, VELRI_DTYPE_F32, 1U, q_dim);
    make_view_2d(&ops[8].outputs[0], B_OI8, VELRI_DTYPE_I8, 1U, q_dim);
    make_view_1d(&ops[8].outputs[1], B_OS, VELRI_DTYPE_F32, 1U);
    in_b[8][0] = bind_tb(bufs[B_ATTN]);
    out_b[8][0] = bind_tb(bufs[B_OI8]); out_b[8][1] = bind_tb(bufs[B_OS]);

    /* 9: O-proj Linear */
    ops[9].kind = VELRI_OP_LINEAR;
    ops[9].num_inputs = 5U; ops[9].num_outputs = 1U;
    ops[9].input_present[0] = true; ops[9].input_present[1] = true;
    ops[9].input_present[3] = true; ops[9].input_present[4] = true;
    ops[9].raw.attr.linear.desc = velri_desc_w8a8_f32();
    make_view_2d(&ops[9].inputs[0], B_OI8, VELRI_DTYPE_I8, 1U, q_dim);
    make_view_2d(&ops[9].inputs[1], B_OW, VELRI_DTYPE_I8, dim, q_dim);
    make_view_1d(&ops[9].inputs[3], B_OS, VELRI_DTYPE_F32, 1U);
    make_view_1d(&ops[9].inputs[4], B_OSC, VELRI_DTYPE_F32, dim);
    make_view_2d(&ops[9].outputs[0], B_OY, VELRI_DTYPE_F32, 1U, dim);
    in_b[9][0] = bind_tb(bufs[B_OI8]); in_b[9][1] = bind_tb(bufs[B_OW]);
    in_b[9][3] = bind_tb(bufs[B_OS]);  in_b[9][4] = bind_tb(bufs[B_OSC]);
    out_b[9][0] = bind_tb(bufs[B_OY]);

    /* 10: Residual Add X += OY */
    ops[10].kind = VELRI_OP_VEC_AXPBY;
    ops[10].num_inputs = 2U; ops[10].input_present[0] = true; ops[10].input_present[1] = true;
    ops[10].num_outputs = 1U;
    ops[10].raw.attr.axpby.alpha = 1.0f; ops[10].raw.attr.axpby.beta = 1.0f;
    make_view_2d(&ops[10].inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[10].inputs[1], B_OY, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[10].outputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    in_b[10][0] = bind_tb(bufs[B_X]); in_b[10][1] = bind_tb(bufs[B_OY]);
    out_b[10][0] = bind_tb(bufs[B_X]);

    /* 11: RMSNorm1 */
    ops[11].kind = VELRI_OP_RMSNORM;
    ops[11].num_inputs = 2U; ops[11].input_present[0] = true; ops[11].input_present[1] = true;
    ops[11].num_outputs = 1U; ops[11].raw.attr.rmsnorm.eps = 1e-6f;
    make_view_2d(&ops[11].inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    make_view_1d(&ops[11].inputs[1], B_NW1, VELRI_DTYPE_F32, dim);
    make_view_2d(&ops[11].outputs[0], B_R1, VELRI_DTYPE_F32, 1U, dim);
    in_b[11][0] = bind_tb(bufs[B_X]); in_b[11][1] = bind_tb(bufs[B_NW1]);
    out_b[11][0] = bind_tb(bufs[B_R1]);

    /* 12: Quantize1 */
    ops[12].kind = VELRI_OP_QUANTIZE_ROW;
    ops[12].num_inputs = 1U; ops[12].input_present[0] = true; ops[12].num_outputs = 2U;
    make_view_2d(&ops[12].inputs[0], B_R1, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[12].outputs[0], B_XI8_1, VELRI_DTYPE_I8, 1U, dim);
    make_view_1d(&ops[12].outputs[1], B_XS1, VELRI_DTYPE_F32, 1U);
    in_b[12][0] = bind_tb(bufs[B_R1]);
    out_b[12][0] = bind_tb(bufs[B_XI8_1]); out_b[12][1] = bind_tb(bufs[B_XS1]);

    /* 13, 14: Gate, Up W8A8 Linear */
    const uint32_t mlp_w[2] = {B_GW, B_UW};
    const uint32_t mlp_s[2] = {B_GS, B_US};
    const uint32_t mlp_y[2] = {B_GY, B_UY};
    for (uint32_t p = 0U; p < 2U; ++p) {
        uint32_t i = 13U + p;
        ops[i].kind = VELRI_OP_LINEAR;
        ops[i].num_inputs = 5U; ops[i].num_outputs = 1U;
        ops[i].input_present[0] = true; ops[i].input_present[1] = true;
        ops[i].input_present[3] = true; ops[i].input_present[4] = true;
        ops[i].raw.attr.linear.desc = velri_desc_w8a8_f32();
        make_view_2d(&ops[i].inputs[0], B_XI8_1, VELRI_DTYPE_I8, 1U, dim);
        make_view_2d(&ops[i].inputs[1], mlp_w[p], VELRI_DTYPE_I8, ff, dim);
        make_view_1d(&ops[i].inputs[3], B_XS1, VELRI_DTYPE_F32, 1U);
        make_view_1d(&ops[i].inputs[4], mlp_s[p], VELRI_DTYPE_F32, ff);
        make_view_2d(&ops[i].outputs[0], mlp_y[p], VELRI_DTYPE_F32, 1U, ff);
        in_b[i][0] = bind_tb(bufs[B_XI8_1]); in_b[i][1] = bind_tb(bufs[mlp_w[p]]);
        in_b[i][3] = bind_tb(bufs[B_XS1]);   in_b[i][4] = bind_tb(bufs[mlp_s[p]]);
        out_b[i][0] = bind_tb(bufs[mlp_y[p]]);
    }

    /* 15: SiLU(GY) in-place */
    ops[15].kind = VELRI_OP_ACTIVATION;
    ops[15].num_inputs = 1U; ops[15].input_present[0] = true; ops[15].num_outputs = 1U;
    ops[15].raw.attr.activation.kind = VELRI_ACT_SILU;
    make_view_2d(&ops[15].inputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
    make_view_2d(&ops[15].outputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
    in_b[15][0] = bind_tb(bufs[B_GY]); out_b[15][0] = bind_tb(bufs[B_GY]);

    /* 16: Mul GY *= UY */
    ops[16].kind = VELRI_OP_VEC_MUL;
    ops[16].num_inputs = 2U; ops[16].input_present[0] = true; ops[16].input_present[1] = true;
    ops[16].num_outputs = 1U;
    make_view_2d(&ops[16].inputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
    make_view_2d(&ops[16].inputs[1], B_UY, VELRI_DTYPE_F32, 1U, ff);
    make_view_2d(&ops[16].outputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
    in_b[16][0] = bind_tb(bufs[B_GY]); in_b[16][1] = bind_tb(bufs[B_UY]);
    out_b[16][0] = bind_tb(bufs[B_GY]);

    /* 17: Quantize Down */
    ops[17].kind = VELRI_OP_QUANTIZE_ROW;
    ops[17].num_inputs = 1U; ops[17].input_present[0] = true; ops[17].num_outputs = 2U;
    make_view_2d(&ops[17].inputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
    make_view_2d(&ops[17].outputs[0], B_DI8, VELRI_DTYPE_I8, 1U, ff);
    make_view_1d(&ops[17].outputs[1], B_DS, VELRI_DTYPE_F32, 1U);
    in_b[17][0] = bind_tb(bufs[B_GY]);
    out_b[17][0] = bind_tb(bufs[B_DI8]); out_b[17][1] = bind_tb(bufs[B_DS]);

    /* 18: Down-proj Linear */
    ops[18].kind = VELRI_OP_LINEAR;
    ops[18].num_inputs = 5U; ops[18].num_outputs = 1U;
    ops[18].input_present[0] = true; ops[18].input_present[1] = true;
    ops[18].input_present[3] = true; ops[18].input_present[4] = true;
    ops[18].raw.attr.linear.desc = velri_desc_w8a8_f32();
    make_view_2d(&ops[18].inputs[0], B_DI8, VELRI_DTYPE_I8, 1U, ff);
    make_view_2d(&ops[18].inputs[1], B_DW, VELRI_DTYPE_I8, dim, ff);
    make_view_1d(&ops[18].inputs[3], B_DS, VELRI_DTYPE_F32, 1U);
    make_view_1d(&ops[18].inputs[4], B_DSC, VELRI_DTYPE_F32, dim);
    make_view_2d(&ops[18].outputs[0], B_DY, VELRI_DTYPE_F32, 1U, dim);
    in_b[18][0] = bind_tb(bufs[B_DI8]); in_b[18][1] = bind_tb(bufs[B_DW]);
    in_b[18][3] = bind_tb(bufs[B_DS]);  in_b[18][4] = bind_tb(bufs[B_DSC]);
    out_b[18][0] = bind_tb(bufs[B_DY]);

    /* 19: Residual Add X += DY */
    ops[19].kind = VELRI_OP_VEC_AXPBY;
    ops[19].num_inputs = 2U; ops[19].input_present[0] = true; ops[19].input_present[1] = true;
    ops[19].num_outputs = 1U;
    ops[19].raw.attr.axpby.alpha = 1.0f; ops[19].raw.attr.axpby.beta = 1.0f;
    make_view_2d(&ops[19].inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[19].inputs[1], B_DY, VELRI_DTYPE_F32, 1U, dim);
    make_view_2d(&ops[19].outputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
    in_b[19][0] = bind_tb(bufs[B_X]); in_b[19][1] = bind_tb(bufs[B_DY]);
    out_b[19][0] = bind_tb(bufs[B_X]);

    velri_prepared_op *preps[20] = {nullptr};
    for (uint32_t i = 0U; i < 20U; ++i) {
        if (i == 7U) {
            CHECK_OK(velri_vk_prepare_region(dev, &sdpa_reg, &preps[i]), "prep sdpa");
            items[i].region = &sdpa_reg;
            items[i].num_inputs = 3U;
            items[i].num_outputs = 3U;
        } else {
            CHECK_OK(velri_vk_prepare_op(dev, &ops[i], &preps[i]), "prep op");
            items[i].op = &ops[i];
            items[i].num_inputs = ops[i].num_inputs;
            items[i].num_outputs = ops[i].num_outputs;
        }
        items[i].prepared = preps[i];
        items[i].inputs = in_b[i];
        items[i].outputs = out_b[i];
    }

    velri_captured_graph *cg = nullptr;
    CHECK_OK(velri_vk_capture_graph(dev, items, 20U, nullptr, nullptr, &cg), "capture fast_w8");
    CHECK(cg->fast_meta_buf != nullptr, "fast-W8 batch fusion MUST match (fast_meta_buf non-null)");
    CHECK(cg->cmd_long != VK_NULL_HANDLE && cg->layer_desc_buf != nullptr &&
              cg->indirect_buf != nullptr,
          "fast-W8 long Split-KV path MUST be prepared for max_ctx=8192");

    const uint32_t kv_lens[] = {200U, 600U, 1024U, 2048U, 8192U};
    for (size_t ki = 0U; ki < sizeof(kv_lens) / sizeof(kv_lens[0]); ++ki) {
        const uint32_t kv_len = kv_lens[ki];
        const uint32_t kv_pos = kv_len - 1U;

        velri_step_params sp = {
            .pos_offset_override = kv_pos, .has_pos_offset = true,
            .seq_len_override = 1U, .has_seq_len = true,
            .kv_len_override = kv_pos, .has_kv_len = true,
        };

        /* Run captured fast-W8 decode from identical initial X. */
        velri_buffer_binding x_bind = bind_tb(bufs[B_X]);
        velri_buffer_binding attn_bind = bind_tb(bufs[B_ATTN]);
        float *attn_fast = (float *)calloc((size_t)q_dim, sizeof(float));
        float *attn_uncap = (float *)calloc((size_t)q_dim, sizeof(float));
        CHECK(attn_fast && attn_uncap, "attn readback allocs");
        CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                 "reset X fast");
        velri_completion *comp = nullptr;
        CHECK_OK(velri_vk_replay_graph(dev, cg, &sp, &comp), "replay fast_w8");
        CHECK_OK(velri_vk_wait(dev, comp), "wait fast_w8");
        velri_vk_destroy_completion(dev, comp);
        CHECK_OK(velri_vk_copy_to_ram(dev, out_fast, &x_bind, (size_t)dim * sizeof(float)),
                 "read X fast");
        CHECK_OK(velri_vk_copy_to_ram(dev, attn_fast, &attn_bind, (size_t)q_dim * sizeof(float)),
                 "read ATTN fast");

        /* Inspect actual runtime split count & group_heads chosen by fast-W8 GPU path. */
        uint32_t fast_sp = 1U;
        uint32_t fast_grp = 1U;
        if (kv_len >= cg->long_kv_min) {
            uint32_t ent[VK_SDPA_INDIRECT_ENTRY_UINTS] = {0};
            velri_buffer_binding ind_bind = {
                .mem_handle = cg->indirect_buf,
                .byte_offset = 0U,
                .byte_size = VK_SDPA_INDIRECT_ENTRY_BYTES,
            };
            CHECK_OK(velri_vk_copy_to_ram(dev, ent, &ind_bind, sizeof(ent)), "read indirect_buf");
            fast_sp = (ent[0] > 0U) ? ent[VELRI_VK_SDPA_IND_SPLITS_WORD] : 1U;
            fast_grp = ent[VELRI_VK_SDPA_IND_GROUP_WORD];
        }

        /* Run uncaptured W8A8 decode on the exact same 20 items and initial X. */
        CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                 "reset X uncap");
        for (uint32_t i = 0U; i < 20U; ++i) items[i].params = &sp;
        velri_completion *ucomp = nullptr;
        CHECK_OK(velri_vk_submit_batch(dev, items, 20U, &ucomp), "submit uncap");
        CHECK_OK(velri_vk_wait(dev, ucomp), "wait uncap");
        velri_vk_destroy_completion(dev, ucomp);

        /* Read the ACTUAL uncaptured split count & group_heads from `velri_vk_encode_batch`
         * using the real pooled split-K buffer on the exact same 20 items. */
        size_t need_sk = 0U;
        for (uint32_t i = 0U; i < 20U; ++i) {
            if (preps[i] && preps[i]->splitk_bytes > need_sk) need_sk = preps[i]->splitk_bytes;
        }
        int sk_idx = -1;
        vk_buf *sk_buf = nullptr;
        velri_os_mutex_lock(dev->mtx);
        if (need_sk > 0U) {
            CHECK_OK(velri_vk_splitk_acquire_locked(dev, need_sk, &sk_idx, &sk_buf),
                     "acquire splitk for uncap encode");
        }
        CHECK_OK(velri_vk_ensure_arg_buf_locked(dev, &dev->ring[0].arg_buf, VK_ARG_BUF_INIT_BYTES),
                 "ensure arg_buf for uncap encode");
        vk_buf *arg_buf = dev->ring[0].arg_buf;
        velri_os_mutex_unlock(dev->mtx);

        vk_arg_writer arg_w = {
            .buf = arg_buf,
            .used = 0U,
            .cap = arg_buf ? arg_buf->size : 0U,
            .failed = false,
        };
        vk_encoded_dispatch enc[20];
        uint32_t num_enc = 0U;
        CHECK_OK(velri_vk_encode_batch(dev, items, 20U, 0ULL, sk_buf != nullptr, false,
                                       sk_buf ? (uint64_t)sk_buf->bda : 0ULL,
                                       sk_buf ? sk_buf->size : 0U, &arg_w, nullptr, nullptr,
                                       enc, 20U, &num_enc, nullptr),
                 "encode uncap inspect");
        if (sk_idx >= 0) {
            velri_os_mutex_lock(dev->mtx);
            dev->splitk_pool[sk_idx].in_use = false;
            velri_os_mutex_unlock(dev->mtx);
        }
        for (uint32_t i = 0U; i < 20U; ++i) items[i].params = nullptr;

        uint32_t uncap_sp = 0U;
        uint32_t uncap_grp = 1U;
        bool found_sdpa = false;
        uint32_t cur_item = 0U;
        for (uint32_t e = 0U; e < num_enc; ++e) {
            uint32_t cons = enc[e].consumed ? enc[e].consumed : 1U;
            if (cur_item <= 7U && 7U < cur_item + cons) {
                found_sdpa = true;
                if (enc[e].splitk_kind == VK_SPLITK_ATTN) {
                    CHECK(enc[e].num_stages >= 2U, "uncap splitkv has split + reduce stages");
                    const vk_dispatch_stage *skv_st = &enc[e].stages[enc[e].num_stages - 2U];
                    CHECK(!skv_st->is_indirect && skv_st->pc_size == sizeof(vk_split_kv_args),
                          "uncap splitkv stage push constants");
                    vk_split_kv_args skv_pc;
                    memcpy(&skv_pc, skv_st->pc, sizeof(skv_pc));
                    CHECK(skv_st->gy == skv_pc.n_splits, "uncap stage gy == n_splits");
                    CHECK(skv_st->gx == nh / skv_pc.group_heads, "uncap stage gx == nh/group");
                    uncap_sp = skv_pc.n_splits;
                    uncap_grp = skv_pc.group_heads;
                } else {
                    uncap_sp = 1U;
                    uncap_grp = 1U;
                }
                break;
            }
            cur_item += cons;
        }
        CHECK(found_sdpa, "found SDPA item in uncaptured encoder output");
        if (fast_sp != uncap_sp) {
            fprintf(stderr, "FAIL [%s kv=%u]: fast-W8 GPU chose %u splits, uncaptured encoder chose %u\n",
                    label, kv_len, fast_sp, uncap_sp);
            exit(1);
        }
        if (uncap_sp >= 2U && fast_grp != uncap_grp) {
            fprintf(stderr, "FAIL [%s kv=%u]: fast-W8 GPU group_heads=%u, uncaptured encoder=%u\n",
                    label, kv_len, fast_grp, uncap_grp);
            exit(1);
        }

        CHECK_OK(velri_vk_copy_to_ram(dev, out_uncap, &x_bind, (size_t)dim * sizeof(float)),
                 "read X uncap");
        CHECK_OK(velri_vk_copy_to_ram(dev, attn_uncap, &attn_bind, (size_t)q_dim * sizeof(float)),
                 "read ATTN uncap");

        float attn_max_abs = 0.0f;
        for (uint32_t i = 0U; i < q_dim; ++i) {
            CHECK(isfinite(attn_fast[i]) && isfinite(attn_uncap[i]), "finite attn output");
            float diff = fabsf(attn_fast[i] - attn_uncap[i]);
            if (diff > attn_max_abs) attn_max_abs = diff;
        }
        if (attn_max_abs > 1e-4f) {
            fprintf(stderr,
                    "FAIL [%s kv=%u sp=%u]: SDPA attn_out max_abs=%.6g (fast vs uncap)\n",
                    label, kv_len, fast_sp, attn_max_abs);
            exit(1);
        }

        float max_abs = 0.0f;
        float max_ref = 0.0f;
        for (uint32_t i = 0U; i < dim; ++i) {
            CHECK(isfinite(out_fast[i]) && isfinite(out_uncap[i]), "finite fast/uncap output");
            float diff = fabsf(out_fast[i] - out_uncap[i]);
            if (diff > max_abs) max_abs = diff;
            float av = fabsf(out_uncap[i]);
            if (av > max_ref) max_ref = av;
        }
        free(attn_fast);
        free(attn_uncap);
        /* Fast-W8 quantizes on-the-fly with pre-meta amax vs separate RMSNorm/Quantize passes;
         * matches test_kernels W8A8 tolerance (2e-3) relative to output scale. */
        if (max_abs > 2e-3f * (1.0f + max_ref)) {
            fprintf(stderr,
                    "FAIL [%s kv=%u sp=%u]: fast-W8 vs uncaptured max_abs=%.6f (max_ref=%.6f)\n",
                    label, kv_len, fast_sp, max_abs, max_ref);
            exit(1);
        }
    }

    velri_vk_destroy_captured_graph(dev, cg);

    /* Also verify the 15-item region-emitted W8A8 decode layer (`NORM_QUANT`,
     * `ADD_RMSNORM(quant=true)`, `GATED_ACT(quant=true)`, `SDPA`) matches fast-W8
     * (`cg_reg->fast_meta_buf != nullptr`) and achieves captured vs uncaptured parity. */
    {
        velri_resolved_region reg_nq = {0};
        reg_nq.kind = VELRI_REGION_NORM_QUANT;
        reg_nq.num_inputs = 2U; reg_nq.input_present[0] = true; reg_nq.input_present[1] = true;
        reg_nq.num_outputs = 3U;
        reg_nq.raw.attr.norm_quant.is_layernorm = false;
        reg_nq.raw.attr.norm_quant.eps = 1e-6f;
        make_view_2d(&reg_nq.inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
        make_view_1d(&reg_nq.inputs[1], B_NW0, VELRI_DTYPE_F32, dim);
        make_view_2d(&reg_nq.outputs[0], B_R0, VELRI_DTYPE_F32, 1U, dim);
        make_view_2d(&reg_nq.outputs[1], B_XI8_0, VELRI_DTYPE_I8, 1U, dim);
        make_view_1d(&reg_nq.outputs[2], B_XS0, VELRI_DTYPE_F32, 1U);
        velri_buffer_binding nq_in[2] = {bind_tb(bufs[B_X]), bind_tb(bufs[B_NW0])};
        velri_buffer_binding nq_out[3] = {
            bind_tb(bufs[B_R0]), bind_tb(bufs[B_XI8_0]), bind_tb(bufs[B_XS0])};

        velri_resolved_region reg_ar = {0};
        reg_ar.kind = VELRI_REGION_ADD_RMSNORM;
        reg_ar.num_inputs = 3U;
        reg_ar.input_present[0] = true; reg_ar.input_present[1] = true; reg_ar.input_present[2] = true;
        reg_ar.num_outputs = 4U;
        reg_ar.raw.attr.add_rmsnorm.eps = 1e-6f;
        reg_ar.raw.attr.add_rmsnorm.quantize_out = true;
        make_view_2d(&reg_ar.inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
        make_view_2d(&reg_ar.inputs[1], B_OY, VELRI_DTYPE_F32, 1U, dim);
        make_view_1d(&reg_ar.inputs[2], B_NW1, VELRI_DTYPE_F32, dim);
        make_view_2d(&reg_ar.outputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
        make_view_2d(&reg_ar.outputs[1], B_R1, VELRI_DTYPE_F32, 1U, dim);
        make_view_2d(&reg_ar.outputs[2], B_XI8_1, VELRI_DTYPE_I8, 1U, dim);
        make_view_1d(&reg_ar.outputs[3], B_XS1, VELRI_DTYPE_F32, 1U);
        velri_buffer_binding ar_in[3] = {
            bind_tb(bufs[B_X]), bind_tb(bufs[B_OY]), bind_tb(bufs[B_NW1])};
        velri_buffer_binding ar_out[4] = {
            bind_tb(bufs[B_X]), bind_tb(bufs[B_R1]), bind_tb(bufs[B_XI8_1]), bind_tb(bufs[B_XS1])};

        velri_resolved_region reg_ga = {0};
        reg_ga.kind = VELRI_REGION_GATED_ACT;
        reg_ga.num_inputs = 2U; reg_ga.input_present[0] = true; reg_ga.input_present[1] = true;
        reg_ga.num_outputs = 3U;
        reg_ga.raw.attr.gated_act.act_kind = VELRI_ACT_SILU;
        reg_ga.raw.attr.gated_act.quantize_out = true;
        make_view_2d(&reg_ga.inputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
        make_view_2d(&reg_ga.inputs[1], B_UY, VELRI_DTYPE_F32, 1U, ff);
        make_view_2d(&reg_ga.outputs[0], B_GY, VELRI_DTYPE_F32, 1U, ff);
        make_view_2d(&reg_ga.outputs[1], B_DI8, VELRI_DTYPE_I8, 1U, ff);
        make_view_1d(&reg_ga.outputs[2], B_DS, VELRI_DTYPE_F32, 1U);
        velri_buffer_binding ga_in[2] = {bind_tb(bufs[B_GY]), bind_tb(bufs[B_UY])};
        velri_buffer_binding ga_out[3] = {
            bind_tb(bufs[B_GY]), bind_tb(bufs[B_DI8]), bind_tb(bufs[B_DS])};

        velri_prepared_op *p_nq = nullptr, *p_ar = nullptr, *p_ga = nullptr;
        CHECK_OK(velri_vk_prepare_region(dev, &reg_nq, &p_nq), "prep region nq");
        CHECK_OK(velri_vk_prepare_region(dev, &reg_ar, &p_ar), "prep region ar");
        CHECK_OK(velri_vk_prepare_region(dev, &reg_ga, &p_ga), "prep region ga");

        velri_submit_item ritems[15];
        memset(ritems, 0, sizeof(ritems));
        ritems[0] = (velri_submit_item){
            .region = &reg_nq, .prepared = p_nq, .inputs = nq_in, .num_inputs = 2U,
            .outputs = nq_out, .num_outputs = 3U};
        for (uint32_t k = 0U; k < 8U; ++k) {
            ritems[1U + k] = items[2U + k]; /* Q,K,V,RoPE,RoPE,SDPA,QuantO,O */
        }
        ritems[9] = (velri_submit_item){
            .region = &reg_ar, .prepared = p_ar, .inputs = ar_in, .num_inputs = 3U,
            .outputs = ar_out, .num_outputs = 4U};
        ritems[10] = items[13]; /* Gate */
        ritems[11] = items[14]; /* Up */
        ritems[12] = (velri_submit_item){
            .region = &reg_ga, .prepared = p_ga, .inputs = ga_in, .num_inputs = 2U,
            .outputs = ga_out, .num_outputs = 3U};
        ritems[13] = items[18]; /* Down */
        ritems[14] = items[19]; /* Add */

        velri_captured_graph *cg_reg = nullptr;
        CHECK_OK(velri_vk_capture_graph(dev, ritems, 15U, nullptr, nullptr, &cg_reg),
                 "capture region fast_w8");
        CHECK(cg_reg->fast_meta_buf != nullptr,
              "region fast-W8 batch fusion MUST match (fast_meta_buf non-null)");
        CHECK(cg_reg->cmd_long != VK_NULL_HANDLE, "region fast-W8 long Split-KV prepared");

        const uint32_t reg_kv = 2048U;
        const uint32_t reg_pos = reg_kv - 1U;
        velri_step_params rsp = {
            .pos_offset_override = reg_pos, .has_pos_offset = true,
            .seq_len_override = 1U, .has_seq_len = true,
            .kv_len_override = reg_pos, .has_kv_len = true,
        };
        velri_buffer_binding x_bind = bind_tb(bufs[B_X]);
        CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                 "reset X reg fast");
        velri_completion *c_rf = nullptr;
        CHECK_OK(velri_vk_replay_graph(dev, cg_reg, &rsp, &c_rf), "replay reg fast_w8");
        if (c_rf) {
            CHECK_OK(velri_vk_wait(dev, c_rf), "wait reg fast_w8");
            velri_vk_destroy_completion(dev, c_rf);
        }
        CHECK_OK(velri_vk_copy_to_ram(dev, out_fast, &x_bind, (size_t)dim * sizeof(float)),
                 "read X reg fast");

        CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                 "reset X reg uncap");
        for (uint32_t i = 0U; i < 15U; ++i) ritems[i].params = &rsp;
        velri_completion *c_ru = nullptr;
        CHECK_OK(velri_vk_submit_batch(dev, ritems, 15U, &c_ru), "submit reg uncap");
        if (c_ru) {
            CHECK_OK(velri_vk_wait(dev, c_ru), "wait reg uncap");
            velri_vk_destroy_completion(dev, c_ru);
        }
        CHECK_OK(velri_vk_copy_to_ram(dev, out_uncap, &x_bind, (size_t)dim * sizeof(float)),
                 "read X reg uncap");

        float max_abs = 0.0f, max_ref = 0.0f;
        for (uint32_t i = 0U; i < dim; ++i) {
            CHECK(isfinite(out_fast[i]) && isfinite(out_uncap[i]), "finite reg fast/uncap");
            float d = fabsf(out_fast[i] - out_uncap[i]);
            if (d > max_abs) max_abs = d;
            float av = fabsf(out_uncap[i]);
            if (av > max_ref) max_ref = av;
        }
        if (max_abs > 2e-3f * (1.0f + max_ref)) {
            fprintf(stderr, "FAIL [%s region-fast-w8]: max_abs=%.6f (max_ref=%.6f)\n", label,
                    max_abs, max_ref);
            exit(1);
        }

        velri_vk_destroy_captured_graph(dev, cg_reg);

        /* Verify the 2-layer carry-residual form emitted by engine PreNorm blocks:
         * Layer 0 omits trailing VEC_AXPBY (carrying B_DY into Layer 1's head
         * ADD_RMSNORM(quant=true)), Layer 1 also carries B_DY into the final
         * ADD_RMSNORM(quant=true) + W8A8 LM_HEAD suffix. */
        {
            const uint32_t vocab = 64U;
            int8_t *h_lmw = (int8_t *)malloc((size_t)vocab * dim);
            float *h_lms = (float *)malloc((size_t)vocab * sizeof(float));
            float *log_fast = (float *)calloc((size_t)vocab, sizeof(float));
            float *log_uncap = (float *)calloc((size_t)vocab, sizeof(float));
            CHECK(h_lmw && h_lms && log_fast && log_uncap, "carry host allocs");
            for (size_t i = 0U; i < (size_t)vocab * dim; ++i) {
                h_lmw[i] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
            }
            for (uint32_t i = 0U; i < vocab; ++i) h_lms[i] = s_dim;

            vk_test_buf b_kc1 = alloc_dev_buf(dev, kv_elems * kv_elem_sz, h_kc);
            vk_test_buf b_vc1 = alloc_dev_buf(dev, kv_elems * kv_elem_sz, h_vc);
            vk_test_buf b_lmw = alloc_dev_buf(dev, (size_t)vocab * dim, h_lmw);
            vk_test_buf b_lms = alloc_dev_buf(dev, (size_t)vocab * sizeof(float), h_lms);
            vk_test_buf b_logits = alloc_dev_buf(dev, (size_t)vocab * sizeof(float), nullptr);

            velri_resolved_region reg_ar_head = {0};
            reg_ar_head.kind = VELRI_REGION_ADD_RMSNORM;
            reg_ar_head.num_inputs = 3U;
            reg_ar_head.input_present[0] = true;
            reg_ar_head.input_present[1] = true;
            reg_ar_head.input_present[2] = true;
            reg_ar_head.num_outputs = 4U;
            reg_ar_head.raw.attr.add_rmsnorm.eps = 1e-6f;
            reg_ar_head.raw.attr.add_rmsnorm.quantize_out = true;
            make_view_2d(&reg_ar_head.inputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
            make_view_2d(&reg_ar_head.inputs[1], B_DY, VELRI_DTYPE_F32, 1U, dim);
            make_view_1d(&reg_ar_head.inputs[2], B_NW0, VELRI_DTYPE_F32, dim);
            make_view_2d(&reg_ar_head.outputs[0], B_X, VELRI_DTYPE_F32, 1U, dim);
            make_view_2d(&reg_ar_head.outputs[1], B_R0, VELRI_DTYPE_F32, 1U, dim);
            make_view_2d(&reg_ar_head.outputs[2], B_XI8_0, VELRI_DTYPE_I8, 1U, dim);
            make_view_1d(&reg_ar_head.outputs[3], B_XS0, VELRI_DTYPE_F32, 1U);
            velri_buffer_binding arh_in[3] = {
                bind_tb(bufs[B_X]), bind_tb(bufs[B_DY]), bind_tb(bufs[B_NW0])};
            velri_buffer_binding arh_out[4] = {
                bind_tb(bufs[B_X]), bind_tb(bufs[B_R0]), bind_tb(bufs[B_XI8_0]),
                bind_tb(bufs[B_XS0])};

            velri_resolved_region reg_ar_final = reg_ar_head;
            make_view_1d(&reg_ar_final.inputs[2], B_NW1, VELRI_DTYPE_F32, dim);
            velri_buffer_binding arf_in[3] = {
                bind_tb(bufs[B_X]), bind_tb(bufs[B_DY]), bind_tb(bufs[B_NW1])};

            velri_resolved_region sdpa_reg1 = sdpa_reg;
            make_view_3d(&sdpa_reg1.outputs[1], B_COUNT + 0U, kv_dt, MAX_CTX, nkvh, hd);
            make_view_3d(&sdpa_reg1.outputs[2], B_COUNT + 1U, kv_dt, MAX_CTX, nkvh, hd);
            velri_buffer_binding sdpa1_out[3] = {
                bind_tb(bufs[B_ATTN]), bind_tb(b_kc1), bind_tb(b_vc1)};

            velri_resolved_op lm_op = {0};
            lm_op.kind = VELRI_OP_LINEAR;
            lm_op.num_inputs = 5U;
            lm_op.num_outputs = 1U;
            lm_op.input_present[0] = true;
            lm_op.input_present[1] = true;
            lm_op.input_present[3] = true;
            lm_op.input_present[4] = true;
            lm_op.raw.attr.linear.desc = velri_desc_w8a8_f32();
            make_view_2d(&lm_op.inputs[0], B_XI8_0, VELRI_DTYPE_I8, 1U, dim);
            make_view_2d(&lm_op.inputs[1], B_COUNT + 2U, VELRI_DTYPE_I8, vocab, dim);
            make_view_1d(&lm_op.inputs[3], B_XS0, VELRI_DTYPE_F32, 1U);
            make_view_1d(&lm_op.inputs[4], B_COUNT + 3U, VELRI_DTYPE_F32, vocab);
            make_view_2d(&lm_op.outputs[0], B_COUNT + 4U, VELRI_DTYPE_F32, 1U, vocab);
            velri_buffer_binding lm_in[VELRI_OP_MAX_INPUTS] = {0};
            lm_in[0] = bind_tb(bufs[B_XI8_0]);
            lm_in[1] = bind_tb(b_lmw);
            lm_in[3] = bind_tb(bufs[B_XS0]);
            lm_in[4] = bind_tb(b_lms);
            velri_buffer_binding lm_out[1] = {bind_tb(b_logits)};

            velri_prepared_op *p_arh = nullptr, *p_arf = nullptr, *p_sdpa1 = nullptr,
                              *p_lm = nullptr;
            CHECK_OK(velri_vk_prepare_region(dev, &reg_ar_head, &p_arh), "prep carry head");
            CHECK_OK(velri_vk_prepare_region(dev, &reg_ar_final, &p_arf), "prep carry final");
            CHECK_OK(velri_vk_prepare_region(dev, &sdpa_reg1, &p_sdpa1), "prep carry sdpa1");
            CHECK_OK(velri_vk_prepare_op(dev, &lm_op, &p_lm), "prep carry lm_head");

            velri_submit_item citems[30];
            memset(citems, 0, sizeof(citems));
            /* Layer 0 (14 items, no trailing VEC_AXPBY -> carries B_DY into Layer 1). */
            for (uint32_t k = 0U; k < 14U; ++k) citems[k] = ritems[k];
            /* Layer 1 (14 items, head ADD_RMSNORM consumes B_DY, no trailing add). */
            citems[14] = (velri_submit_item){
                .region = &reg_ar_head, .prepared = p_arh, .inputs = arh_in, .num_inputs = 3U,
                .outputs = arh_out, .num_outputs = 4U};
            for (uint32_t k = 0U; k < 8U; ++k) citems[15U + k] = items[2U + k];
            citems[20] = (velri_submit_item){
                .region = &sdpa_reg1, .prepared = p_sdpa1, .inputs = in_b[7], .num_inputs = 3U,
                .outputs = sdpa1_out, .num_outputs = 3U};
            citems[23] = ritems[9];  /* post-attn ADD_RMSNORM(quant) */
            citems[24] = items[13];  /* Gate */
            citems[25] = items[14];  /* Up */
            citems[26] = ritems[12]; /* GATED_ACT(quant) */
            citems[27] = items[18];  /* Down -> B_DY */
            /* Final suffix: ADD_RMSNORM(quant) consuming B_DY + W8A8 LM_HEAD. */
            citems[28] = (velri_submit_item){
                .region = &reg_ar_final, .prepared = p_arf, .inputs = arf_in, .num_inputs = 3U,
                .outputs = arh_out, .num_outputs = 4U};
            citems[29] = (velri_submit_item){
                .op = &lm_op, .prepared = p_lm, .inputs = lm_in, .num_inputs = 5U,
                .outputs = lm_out, .num_outputs = 1U};
            for (uint32_t i = 0U; i < 30U; ++i) citems[i].params = nullptr;

            velri_captured_graph *cg_carry = nullptr;
            CHECK_OK(velri_vk_capture_graph(dev, citems, 30U, nullptr, nullptr, &cg_carry),
                     "capture carry fast_w8");
            CHECK(cg_carry->fast_meta_buf != nullptr,
                  "2-layer carry fast-W8 batch fusion MUST match (fast_meta_buf non-null)");
            CHECK(cg_carry->num_sdpa_layers == 2U, "2-layer carry fast-W8 matches 2 SDPA layers");
            CHECK(cg_carry->cmd_long != VK_NULL_HANDLE, "2-layer carry fast-W8 long Split-KV");

            const uint32_t carry_kvs[2] = {200U, 2048U};
            velri_buffer_binding log_bind = bind_tb(b_logits);
            for (size_t cki = 0U; cki < 2U; ++cki) {
                const uint32_t ckv = carry_kvs[cki];
                const uint32_t cpos = ckv - 1U;
                velri_step_params csp = {
                    .pos_offset_override = cpos, .has_pos_offset = true,
                    .seq_len_override = 1U, .has_seq_len = true,
                    .kv_len_override = cpos, .has_kv_len = true,
                };
                CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                         "reset X carry fast");
                velri_completion *c_cf = nullptr;
                CHECK_OK(velri_vk_replay_graph(dev, cg_carry, &csp, &c_cf), "replay carry fast_w8");
                if (c_cf) {
                    CHECK_OK(velri_vk_wait(dev, c_cf), "wait carry fast_w8");
                    velri_vk_destroy_completion(dev, c_cf);
                }
                CHECK_OK(velri_vk_copy_to_ram(dev, log_fast, &log_bind,
                                              (size_t)vocab * sizeof(float)),
                         "read logits carry fast");

                CHECK_OK(velri_vk_copy_from_ram(dev, &x_bind, h_x_init, (size_t)dim * sizeof(float)),
                         "reset X carry uncap");
                for (uint32_t i = 0U; i < 30U; ++i) citems[i].params = &csp;
                velri_completion *c_cu = nullptr;
                CHECK_OK(velri_vk_submit_batch(dev, citems, 30U, &c_cu), "submit carry uncap");
                if (c_cu) {
                    CHECK_OK(velri_vk_wait(dev, c_cu), "wait carry uncap");
                    velri_vk_destroy_completion(dev, c_cu);
                }
                CHECK_OK(velri_vk_copy_to_ram(dev, log_uncap, &log_bind,
                                              (size_t)vocab * sizeof(float)),
                         "read logits carry uncap");

                float c_max_abs = 0.0f, c_max_ref = 0.0f;
                for (uint32_t v = 0U; v < vocab; ++v) {
                    CHECK(isfinite(log_fast[v]) && isfinite(log_uncap[v]), "finite carry logits");
                    float d = fabsf(log_fast[v] - log_uncap[v]);
                    if (d > c_max_abs) c_max_abs = d;
                    float av = fabsf(log_uncap[v]);
                    if (av > c_max_ref) c_max_ref = av;
                }
                /* Across 2 full layers + LM_HEAD (7 sequential W8A8 projections), a 1-ULP
                 * accumulation-order tie flip in Layer 0's 4-slice F16KV SDPA can cascade
                 * through Layer 1 + LM_HEAD (~0.26% worst case; 22/24 cases are bit-exact 0). */
                if (c_max_abs > 5e-3f * (1.0f + c_max_ref)) {
                    fprintf(stderr,
                            "FAIL [%s carry-2layer kv=%u]: logits max_abs=%.6f (max_ref=%.6f)\n",
                            label, ckv, c_max_abs, c_max_ref);
                    exit(1);
                }
            }

            velri_vk_destroy_captured_graph(dev, cg_carry);
            velri_vk_destroy_prepared_op(dev, p_lm);
            velri_vk_destroy_prepared_op(dev, p_sdpa1);
            velri_vk_destroy_prepared_op(dev, p_arf);
            velri_vk_destroy_prepared_op(dev, p_arh);
            velri_vk_free(dev, b_logits.h);
            velri_vk_free(dev, b_lms.h);
            velri_vk_free(dev, b_lmw.h);
            velri_vk_free(dev, b_vc1.h);
            velri_vk_free(dev, b_kc1.h);
            free(log_uncap);
            free(log_fast);
            free(h_lms);
            free(h_lmw);
        }

        velri_vk_destroy_prepared_op(dev, p_ga);
        velri_vk_destroy_prepared_op(dev, p_ar);
        velri_vk_destroy_prepared_op(dev, p_nq);
    }

    for (uint32_t i = 0U; i < 20U; ++i) velri_vk_destroy_prepared_op(dev, preps[i]);
    for (uint32_t i = 0U; i < B_COUNT; ++i) velri_vk_free(dev, bufs[i].h);
    free(out_uncap); free(out_fast); free(h_vc); free(h_kc);
    free(h_ds); free(h_us); free(h_gs); free(h_os); free(h_vs); free(h_ks); free(h_qs);
    free(h_dw); free(h_uw); free(h_gw); free(h_ow); free(h_vw); free(h_kw); free(h_qw);
    free(h_sin); free(h_cos); free(h_nw1); free(h_nw0); free(h_x_init);
}

static void test_fast_w8_captured_vs_uncaptured_parity(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "vk open_device 0");
    velri_os_mutex_lock(dev->mtx);
    velri_status ast = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    CHECK_OK(ast, "vk activate");

    /* Matrix: GQA-1, GQA-2, GQA-4 across both d=64 & d=128 and both F16KV & F32KV,
     * each verified at kv in {200, 600, 2048, 8192}. */
    const struct {
        const char *label;
        uint32_t nh, nkvh, hd;
        bool f16_kv;
    } matrix[] = {
        {"fast-w8-gqa1-d64-f16kv",  16U, 16U,  64U, true},
        {"fast-w8-gqa2-d64-f16kv",  16U,  8U,  64U, true},
        {"fast-w8-gqa4-d64-f16kv",  16U,  4U,  64U, true},
        {"fast-w8-gqa1-d128-f16kv", 16U, 16U, 128U, true},
        {"fast-w8-gqa2-d128-f16kv", 16U,  8U, 128U, true},
        {"fast-w8-gqa4-d128-f16kv", 16U,  4U, 128U, true},
        {"fast-w8-gqa1-d64-f32kv",  16U, 16U,  64U, false},
        {"fast-w8-gqa2-d64-f32kv",  16U,  8U,  64U, false},
        {"fast-w8-gqa4-d64-f32kv",  16U,  4U,  64U, false},
        {"fast-w8-gqa1-d128-f32kv", 16U, 16U, 128U, false},
        {"fast-w8-gqa2-d128-f32kv", 16U,  8U, 128U, false},
        {"fast-w8-gqa4-d128-f32kv", 16U,  4U, 128U, false},
    };
    for (size_t i = 0U; i < sizeof(matrix) / sizeof(matrix[0]); ++i) {
        verify_fast_w8_direct_case(dev, matrix[i].label, matrix[i].nh, matrix[i].nkvh,
                                   matrix[i].hd, matrix[i].f16_kv);
    }

    vt->close_device(dev);
    printf("  [PASS] vulkan_splitkv: fast-W8 captured vs uncaptured W8A8 parity across %zu configs "
           "(GQA-1/2/4, d=64+128, F16KV+F32KV, kv=200,600,1024,2048,8192)\n",
           sizeof(matrix) / sizeof(matrix[0]));
}

static void test_fast_w8_public_slot_parity(void) {
    const char *vk_only[1] = {"vulkan"};
    velri_context_config cfg = {.enabled_backends = vk_only, .num_enabled_backends = 1U};
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &ctx), "vk ctx pub w8");
    velri_device_id vk_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "vulkan", 0U, &vk_dev), "find vulkan 0");

    const uint32_t gqa_nkvh[3] = {16U, 8U, 4U}; /* GQA-1, GQA-2, GQA-4 with nh=16, hd=64 */
    const uint32_t kv_lens[4] = {200U, 600U, 2048U, 8192U};
    enum { NH = 16, HD = 64, DIM = NH * HD, FF = DIM * 2, VOCAB = 128, MAX_CTX = 8192 };

    for (size_t gi = 0U; gi < 3U; ++gi) {
        const uint32_t nkvh = gqa_nkvh[gi];
        velri_graph *g = nullptr;
        CHECK_OK(velri_graph_create(&g), "pub w8 graph");
        vtest_w8_graph_cfg wcfg = {
            .vocab = VOCAB, .dim = DIM, .ff = FF,
            .n_heads = NH, .n_kv_heads = nkvh, .head_dim = HD,
            .max_ctx = MAX_CTX, .n_layers = 2U, .f16_kv = true,
        };
        vtest_w8_graph_io gio;
        CHECK_OK(vtest_build_w8_decode_graph(g, vk_dev, &wcfg, &gio), "build pub w8 model");

        velri_plan *plan = nullptr;
        CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare pub w8 plan");

        uint64_t rng = 0xCAFEBABE00000001ULL + (uint64_t)gi;
        void **wbufs = (void **)calloc(gio.weights.count, sizeof(void *));
        CHECK(wbufs != nullptr, "wbufs");
        for (uint32_t w = 0U; w < gio.weights.count; ++w) {
            const vtest_tensor_rec *e = &gio.weights.items[w];
            size_t elems = vtest_rec_elems(e);
            size_t bytes = vtest_rec_bytes(e);
            wbufs[w] = malloc(bytes);
            CHECK(wbufs[w] != nullptr, "wbuf");
            if (e->dtype == VELRI_DTYPE_I8) {
                int8_t *p = (int8_t *)wbufs[w];
                for (size_t k = 0U; k < elems; ++k) {
                    p[k] = (int8_t)((int32_t)(next_rng(&rng) % 127ULL) - 63);
                }
            } else if (e->role == VTEST_ROLE_ROPE_COS || e->role == VTEST_ROLE_ROPE_SIN) {
                float *ct = (float *)malloc(bytes);
                float *st = (float *)malloc(bytes);
                CHECK(ct && st, "rope tmp");
                init_rope_tables(ct, st, MAX_CTX, HD);
                memcpy(wbufs[w], e->role == VTEST_ROLE_ROPE_COS ? ct : st, bytes);
                free(ct); free(st);
            } else if (e->role == VTEST_ROLE_WEIGHT_SCALE) {
                float *p = (float *)wbufs[w];
                float sc = 1.0f / (64.0f * sqrtf((float)DIM));
                for (size_t k = 0U; k < elems; ++k) p[k] = sc;
            } else if (e->role == VTEST_ROLE_NORM_WEIGHT) {
                float *p = (float *)wbufs[w];
                for (size_t k = 0U; k < elems; ++k) p[k] = 1.0f + rand_f32(&rng, 0.05f);
            } else {
                float *p = (float *)wbufs[w];
                for (size_t k = 0U; k < elems; ++k) p[k] = rand_f32(&rng, 0.25f);
            }
            CHECK_OK(velri_plan_bind_weight_host(plan, e->storage_id, wbufs[w], bytes), "bind w");
        }

        velri_slot *slot_cap = nullptr;
        velri_slot *slot_uncap = nullptr;
        CHECK_OK(velri_slot_create(plan, &slot_cap), "slot_cap pub w8");
        CHECK_OK(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slot_uncap),
                 "slot_uncap pub w8");

        void **sbufs = (void **)calloc(gio.states.count, sizeof(void *));
        CHECK(sbufs != nullptr, "sbufs");
        for (uint32_t s = 0U; s < gio.states.count; ++s) {
            const vtest_tensor_rec *e = &gio.states.items[s];
            size_t elems = vtest_rec_elems(e);
            size_t bytes = vtest_rec_bytes(e);
            sbufs[s] = malloc(bytes);
            CHECK(sbufs[s] != nullptr, "sbuf");
            uint16_t *p = (uint16_t *)sbufs[s];
            for (size_t k = 0U; k < elems; ++k) p[k] = f32_to_f16_simple(rand_f32(&rng, 0.25f));
            CHECK_OK(velri_slot_bind_host(slot_cap, e->storage_id, sbufs[s], bytes), "bind s cap");
            CHECK_OK(velri_slot_sync_state_from_host(slot_cap, e->storage_id), "sync s cap");
            CHECK_OK(velri_slot_bind_host(slot_uncap, e->storage_id, sbufs[s], bytes), "bind s uncap");
            CHECK_OK(velri_slot_sync_state_from_host(slot_uncap, e->storage_id), "sync s uncap");
        }

        int32_t tok = 7;
        float out_cap[VOCAB] = {0};
        float out_uncap[VOCAB] = {0};
        CHECK_OK(velri_slot_bind_host(slot_cap, gio.token_ids_in, &tok, sizeof(tok)), "bind tok c");
        CHECK_OK(velri_slot_bind_host(slot_cap, gio.logits_out, out_cap, sizeof(out_cap)), "bind o c");
        CHECK_OK(velri_slot_bind_host(slot_uncap, gio.token_ids_in, &tok, sizeof(tok)), "bind tok u");
        CHECK_OK(velri_slot_bind_host(slot_uncap, gio.logits_out, out_uncap, sizeof(out_uncap)), "bind o u");

        for (size_t ki = 0U; ki < 4U; ++ki) {
            uint32_t pos = kv_lens[ki] - 1U;
            velri_step_params sp = {
                .pos_offset_override = pos, .has_pos_offset = true,
                .seq_len_override = 1U, .has_seq_len = true,
                .kv_len_override = pos, .has_kv_len = true,
            };
            CHECK_OK(velri_slot_run(slot_cap, &sp, nullptr), "run pub w8 cap");
            CHECK_OK(velri_slot_run(slot_uncap, &sp, nullptr), "run pub w8 uncap");
            CHECK(velri_slot_last_run_graph_replays(slot_cap) >= 1U, "pub w8 captured replayed");
            CHECK(velri_slot_last_run_graph_replays(slot_uncap) == 0U, "pub w8 uncap no replay");
            CHECK(velri_slot_last_run_allocs(slot_cap) == 0U, "pub w8 captured 0 hot-path allocs");
            float max_abs = 0.0f, max_ref = 0.0f;
            for (uint32_t v = 0U; v < VOCAB; ++v) {
                CHECK(isfinite(out_cap[v]) && isfinite(out_uncap[v]), "finite logits");
                float d = fabsf(out_cap[v] - out_uncap[v]);
                if (d > max_abs) max_abs = d;
                float av = fabsf(out_uncap[v]);
                if (av > max_ref) max_ref = av;
            }
            if (max_abs > 2e-3f * (1.0f + max_ref)) {
                fprintf(stderr,
                        "FAIL [pub-w8 GQA-%u kv=%u]: cap vs uncap logits max_abs=%.6f (ref=%.6f)\n",
                        NH / nkvh, kv_lens[ki], max_abs, max_ref);
                exit(1);
            }
        }

        for (uint32_t s = 0U; s < gio.states.count; ++s) free(sbufs[s]);
        free(sbufs);
        velri_slot_destroy(slot_uncap);
        velri_slot_destroy(slot_cap);
        velri_plan_destroy(plan);
        for (uint32_t w = 0U; w < gio.weights.count; ++w) free(wbufs[w]);
        free(wbufs);
        vtest_list_destroy(&gio.states);
        vtest_list_destroy(&gio.weights);
        velri_graph_destroy(g);
    }

    velri_context_destroy(ctx);
    printf("  [PASS] vulkan_splitkv: public W8A8 Pre-Norm model captured vs uncaptured logits parity "
           "(GQA-1/2/4, F16KV, kv=200,600,2048,8192)\n");
}

typedef struct {
    velri_slot *slot;
    int32_t best;
    uint64_t allocs;
    velri_status st;
} vk_zero_alloc_worker_arg;

static void vk_zero_alloc_worker(void *raw) {
    vk_zero_alloc_worker_arg *a = (vk_zero_alloc_worker_arg *)raw;
    a->best = -1;
    velri_step_params sp = {.output_argmax_out = &a->best};
    a->st = velri_slot_run(a->slot, &sp, nullptr);
    a->allocs = velri_slot_last_run_allocs(a->slot);
}

static void test_first_run_zero_allocs_uncaptured_argmax_and_large_batch(void) {
    const char *vk_only[1] = {"vulkan"};
    velri_context_config cfg = {.enabled_backends = vk_only, .num_enabled_backends = 1U};
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &ctx), "vk ctx fresh");
    velri_device_id vk_dev = 0U;
    CHECK_OK(velri_context_find_device(ctx, "vulkan", 0U, &vk_dev), "find vulkan 0");

    enum { N_OPS = 300, LEN = 256, N_SLOTS = 8 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "300-op graph");
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, vk_dev, vk_dev, &b), "builder");

    const size_t dims[2] = {1U, LEN};
    velri_tensor inp = velri_b_input(b, VELRI_DTYPE_F32, 2U, dims);
    velri_tensor cur = inp;
    for (uint32_t i = 0U; i < N_OPS - 1U; ++i) {
        velri_tensor nxt = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, dims);
        velri_op_desc op = {
            .kind = VELRI_OP_VEC_AXPBY,
            .inputs = {cur.view_id, cur.view_id},
            .num_inputs = 2U,
            .outputs = {nxt.view_id},
            .num_outputs = 1U,
            .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
        };
        CHECK_OK(velri_graph_add_op(g, &op, vk_dev, nullptr), "add chain op");
        cur = nxt;
    }
    velri_tensor out = velri_b_output(b, VELRI_DTYPE_F32, 2U, dims);
    velri_op_desc last = {
        .kind = VELRI_OP_VEC_AXPBY,
        .inputs = {cur.view_id, cur.view_id},
        .num_inputs = 2U,
        .outputs = {out.view_id},
        .num_outputs = 1U,
        .attr.axpby = {.alpha = 1.0f, .beta = 0.0f},
    };
    CHECK_OK(velri_graph_add_op(g, &last, vk_dev, nullptr), "add last op");
    CHECK_OK(velri_b_status(b), "300-op build status");
    velri_b_destroy(b);

    velri_plan *plan = nullptr;
    CHECK_OK(velri_plan_prepare(ctx, g, nullptr, &plan), "prepare 300-op plan");

    float in_buf[N_SLOTS][LEN];
    float out_buf[N_SLOTS][LEN];
    velri_slot *slots[N_SLOTS] = {nullptr};
    vk_zero_alloc_worker_arg args[N_SLOTS];
    velri_os_thread *threads[N_SLOTS] = {nullptr};

    for (uint32_t s = 0U; s < N_SLOTS; ++s) {
        for (uint32_t j = 0U; j < LEN; ++j) {
            in_buf[s][j] = (float)j * 0.01f;
            out_buf[s][j] = 0.0f;
        }
        in_buf[s][73U + s] = 100.0f;
        CHECK_OK(velri_slot_create_ex(plan, nullptr, VELRI_SLOT_NO_CAPTURE, &slots[s]),
                 "create uncaptured slot");
        CHECK_OK(velri_slot_bind_host(slots[s], inp.storage_id, in_buf[s],
                                      sizeof(in_buf[s])),
                 "bind in");
        CHECK_OK(velri_slot_bind_host(slots[s], out.storage_id, out_buf[s], sizeof(out_buf[s])),
                 "bind out");
        args[s] = (vk_zero_alloc_worker_arg){.slot = slots[s], .best = -1, .allocs = 999U};
    }

    /* Fire all 8 slots concurrently on their VERY FIRST run to exercise ring[0..7] + argmax. */
    for (uint32_t s = 0U; s < N_SLOTS; ++s) {
        CHECK(velri_os_thread_spawn(&threads[s], vk_zero_alloc_worker, &args[s]), "spawn thread");
    }
    for (uint32_t s = 0U; s < N_SLOTS; ++s) {
        velri_os_thread_join(threads[s]);
        CHECK_OK(args[s].st, "first-run uncaptured 300-op + argmax");
        CHECK(args[s].best == (int32_t)(73U + s), "uncaptured argmax exact index");
        CHECK(args[s].allocs == 0U, "first-run 0 hot-path allocs across all 8 ring slots + argmax");
        velri_slot_destroy(slots[s]);
    }

    velri_plan_destroy(plan);
    velri_graph_destroy(g);
    velri_context_destroy(ctx);
    printf("  [PASS] vulkan_splitkv: first-run 0 hot-path allocs across 8 concurrent uncaptured 300-op + argmax slots\n");
}

/* Verify every Split-KV reference case in `attention_splitkv_cases.h` (run against the CPU
 * reference in `test_kernels.c`) truly chooses `n_splits > 1` in policy (`velri_vk_choose_split_kv`),
 * uncaptured encoder (`velri_vk_encode_batch` stage + push constants), and captured GPU indirect
 * dispatch (`cg->indirect_buf`). */
static void test_reference_splitkv_cases_actually_split(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "vk open_device 0");
    velri_os_mutex_lock(dev->mtx);
    velri_status ast = velri_vk_activate_locked(dev);
    velri_os_mutex_unlock(dev->mtx);
    CHECK_OK(ast, "vk activate");

    const size_t ncases = sizeof(k_velri_test_attn_splitkv_cases) /
                          sizeof(k_velri_test_attn_splitkv_cases[0]);
    for (size_t ci = 0U; ci < ncases; ++ci) {
        const velri_test_attn_splitkv_case *c = &k_velri_test_attn_splitkv_cases[ci];
        CHECK(c->num_decode_steps > 0U, "splitkv reference case must have decode steps");

        const size_t q_dim = (size_t)c->nh * c->hd;
        const size_t kv_dim = (size_t)c->nkvh * c->hd;
        const size_t qkv_stride = c->same_kv_cache ? (q_dim + kv_dim) : (q_dim + 2U * kv_dim);
        const size_t cache_stride = c->hd + c->cache_pad;
        const size_t output_stride = c->inplace_q ? qkv_stride : q_dim + (c->cache_pad ? 1U : 0U);
        const size_t cache_elems = (size_t)c->nkvh * c->max_ctx * cache_stride;
        const size_t cache_bytes = cache_elems * velri_dtype_bytes(c->cache_type);

        vk_test_buf b_qkv = alloc_dev_buf(dev, c->max_t * qkv_stride * sizeof(float), nullptr);
        vk_test_buf b_out = alloc_dev_buf(dev, c->max_t * output_stride * sizeof(float), nullptr);
        vk_test_buf b_kc = alloc_dev_buf(dev, cache_bytes, nullptr);
        vk_test_buf b_vc = c->same_kv_cache ? b_kc : alloc_dev_buf(dev, cache_bytes, nullptr);

        const velri_storage_id sid_qkv = 0U;
        const velri_storage_id sid_out = 1U;
        const velri_storage_id sid_kc = 2U;
        const velri_storage_id sid_vc = c->same_kv_cache ? sid_kc : 3U;

        velri_resolved_region reg;
        memset(&reg, 0, sizeof(reg));
        reg.kind = VELRI_REGION_SDPA;
        reg.num_inputs = 3U;
        reg.num_outputs = 3U;
        reg.input_present[0] = true;
        reg.input_present[1] = true;
        reg.input_present[2] = true;
        reg.raw.kind = VELRI_REGION_SDPA;
        reg.raw.attr.sdpa.n_heads = c->nh;
        reg.raw.attr.sdpa.n_kv_heads = c->nkvh;
        reg.raw.attr.sdpa.head_dim_k = c->hd;
        reg.raw.attr.sdpa.head_dim_v = c->hd;
        reg.raw.attr.sdpa.sliding_window = c->sliding_window;
        reg.raw.attr.sdpa.causal = c->causal;

        reg.inputs[0] = (velri_tensor_view){
            .storage_id = c->inplace_q ? sid_out : sid_qkv,
            .dtype = VELRI_DTYPE_F32,
            .rank = 2U,
            .dims = {c->max_t, q_dim},
            .strides = {c->inplace_q ? output_stride : qkv_stride, 1U},
            .byte_offset = 0U,
        };
        const size_t k_off = q_dim * sizeof(float);
        const size_t v_off = c->same_kv_cache ? k_off : (q_dim + kv_dim) * sizeof(float);
        reg.inputs[1] = (velri_tensor_view){
            .storage_id = sid_qkv,
            .dtype = VELRI_DTYPE_F32,
            .rank = 2U,
            .dims = {c->max_t, kv_dim},
            .strides = {qkv_stride, 1U},
            .byte_offset = k_off,
        };
        reg.inputs[2] = (velri_tensor_view){
            .storage_id = sid_qkv,
            .dtype = VELRI_DTYPE_F32,
            .rank = 2U,
            .dims = {c->max_t, kv_dim},
            .strides = {qkv_stride, 1U},
            .byte_offset = v_off,
        };
        reg.outputs[0] = (velri_tensor_view){
            .storage_id = sid_out,
            .dtype = VELRI_DTYPE_F32,
            .rank = 2U,
            .dims = {c->max_t, q_dim},
            .strides = {output_stride, 1U},
            .byte_offset = 0U,
        };
        reg.outputs[1] = (velri_tensor_view){
            .storage_id = sid_kc,
            .dtype = c->cache_type,
            .rank = 3U,
            .dims = {c->max_ctx, c->nkvh, c->hd},
            .strides = {(size_t)c->nkvh * cache_stride, cache_stride, 1U},
            .byte_offset = 0U,
        };
        reg.outputs[2] = (velri_tensor_view){
            .storage_id = sid_vc,
            .dtype = c->cache_type,
            .rank = 3U,
            .dims = {c->max_ctx, c->nkvh, c->hd},
            .strides = {(size_t)c->nkvh * cache_stride, cache_stride, 1U},
            .byte_offset = 0U,
        };

        velri_prepared_op *prep = nullptr;
        velri_status pst = velri_vk_prepare_region(dev, &reg, &prep);
        if (c->cache_type == VELRI_DTYPE_F16 && pst == VELRI_ERR_UNSUPPORTED) {
            if (!c->same_kv_cache) velri_vk_free(dev, b_vc.h);
            velri_vk_free(dev, b_kc.h);
            velri_vk_free(dev, b_out.h);
            velri_vk_free(dev, b_qkv.h);
            continue;
        }
        CHECK_OK(pst, c->label);

        velri_buffer_binding in_b[3] = {
            c->inplace_q ? bind_tb(b_out) : bind_tb(b_qkv),
            {.mem_handle = b_qkv.h, .byte_offset = k_off, .byte_size = b_qkv.bytes - k_off},
            {.mem_handle = b_qkv.h, .byte_offset = v_off, .byte_size = b_qkv.bytes - v_off},
        };
        velri_buffer_binding out_b[3] = {
            bind_tb(b_out),
            bind_tb(b_kc),
            bind_tb(b_vc),
        };
        uint64_t ib0 = 0ULL, ob1 = 0ULL, ob2 = 0ULL;
        CHECK(velri_vk_binding_bda(&in_b[0], &ib0) && velri_vk_binding_bda(&out_b[1], &ob1) &&
                  velri_vk_binding_bda(&out_b[2], &ob2),
              "reference case BDA");

        CHECK(prep->splitk_bytes > 0U, "reference case must reserve split-KV scratch");
        int sk_idx = -1;
        vk_buf *sk_buf = nullptr;
        velri_os_mutex_lock(dev->mtx);
        CHECK_OK(velri_vk_splitk_acquire_locked(dev, prep->splitk_bytes, &sk_idx, &sk_buf),
                 "acquire splitk");
        CHECK_OK(velri_vk_ensure_arg_buf_locked(dev, &dev->ring[0].arg_buf, VK_ARG_BUF_INIT_BYTES),
                 "ensure arg_buf");
        vk_buf *arg_buf = dev->ring[0].arg_buf;
        velri_os_mutex_unlock(dev->mtx);

        vk_splitkv_policy pol;
        velri_vk_init_splitkv_policy(dev, &reg, ib0 | ob1 | ob2, sk_buf->size, true, &pol);
        const uint32_t eff_max_kv =
            (c->sliding_window > 0U && c->sliding_window < (uint32_t)c->max_ctx)
                ? c->sliding_window
                : (uint32_t)c->max_ctx;
        const uint32_t prep_sp = velri_vk_choose_split_kv(&pol, eff_max_kv);
        CHECK(prep_sp > 1U, "prepare-time split count must be > 1");

        velri_step_params cap_sp = {
            .has_seq_len = true,
            .seq_len_override = 1U,
            .has_kv_len = true,
            .kv_len_override = c->prefill_t,
        };
        velri_submit_item item = {
            .region = &reg,
            .prepared = prep,
            .inputs = in_b,
            .num_inputs = 3U,
            .outputs = out_b,
            .num_outputs = 3U,
            .params = &cap_sp,
        };
        velri_captured_graph *cg = nullptr;
        CHECK_OK(velri_vk_capture_graph(dev, &item, 1U, nullptr, nullptr, &cg), "capture ref sdpa");
        CHECK(cg->num_sdpa_layers == 1U && cg->indirect_buf != nullptr && cg->splitkv_buf != nullptr,
              "captured graph must prepare Split-KV indirect path");

        uint32_t min_sp = UINT32_MAX, max_sp = 0U;
        bool saw_le4096 = false, saw_gt4096 = false;
        for (size_t ds = 0U; ds < c->num_decode_steps; ++ds) {
            const uint32_t kv_pos = (uint32_t)(c->prefill_t + ds);
            const uint32_t kv_len = kv_pos + 1U;
            if (kv_len <= 4096U) saw_le4096 = true;
            if (kv_len > 4096U) saw_gt4096 = true;
            const uint32_t eff_kv =
                velri_vk_effective_splitkv_len(kv_pos, (uint32_t)c->max_ctx, c->sliding_window);
            const uint32_t pol_sp = velri_vk_choose_split_kv(&pol, eff_kv);
            if (pol_sp <= 1U) {
                fprintf(stderr, "FAIL [%s kv_pos=%u eff_kv=%u]: policy chose %u splits (need > 1)\n",
                        c->label, kv_pos, eff_kv, pol_sp);
                exit(1);
            }

            velri_step_params sp = {
                .has_seq_len = true,
                .seq_len_override = 1U,
                .has_kv_len = true,
                .kv_len_override = kv_pos,
            };
            item.params = &sp;
            vk_arg_writer arg_w = {
                .buf = arg_buf,
                .used = 0U,
                .cap = arg_buf ? arg_buf->size : 0U,
                .failed = false,
            };
            vk_encoded_dispatch enc[2];
            uint32_t num_enc = 0U;
            CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, true, false,
                                           (uint64_t)sk_buf->bda, sk_buf->size, &arg_w, nullptr,
                                           nullptr, enc, 2U, &num_enc, nullptr),
                     "encode ref sdpa");
            CHECK(num_enc == 1U && enc[0].splitk_kind == VK_SPLITK_ATTN && enc[0].num_stages >= 2U,
                  "uncaptured encoder must emit VK_SPLITK_ATTN stage");
            const vk_dispatch_stage *skv_st = &enc[0].stages[enc[0].num_stages - 2U];
            CHECK(!skv_st->is_indirect && skv_st->pc_size == sizeof(vk_split_kv_args),
                  "encoded splitkv stage push constants");
            vk_split_kv_args skv_pc;
            memcpy(&skv_pc, skv_st->pc, sizeof(skv_pc));
            CHECK(skv_st->gy == skv_pc.n_splits && skv_pc.n_splits == pol_sp &&
                      skv_pc.n_splits > 1U,
                  "encoded stage gy & n_splits must match policy and be > 1");
            CHECK(skv_pc.group_heads == pol.group_heads &&
                      skv_st->gx == c->nh / skv_pc.group_heads,
                  "encoded group_heads & gx must match policy");

            velri_completion *comp = nullptr;
            CHECK_OK(velri_vk_replay_graph(dev, cg, &sp, &comp), "replay ref sdpa");
            CHECK_OK(velri_vk_wait(dev, comp), "wait ref sdpa");
            velri_vk_destroy_completion(dev, comp);
            uint32_t ent[VK_SDPA_INDIRECT_ENTRY_UINTS] = {0};
            velri_buffer_binding ind_bind = {
                .mem_handle = cg->indirect_buf,
                .byte_offset = 0U,
                .byte_size = VK_SDPA_INDIRECT_ENTRY_BYTES,
            };
            CHECK_OK(velri_vk_copy_to_ram(dev, ent, &ind_bind, sizeof(ent)), "read indirect_buf");
            const uint32_t gpu_sp = (ent[0] > 0U) ? ent[VELRI_VK_SDPA_IND_SPLITS_WORD] : 1U;
            const uint32_t gpu_grp = ent[VELRI_VK_SDPA_IND_GROUP_WORD];
            CHECK(gpu_sp == pol_sp && gpu_sp > 1U, "captured GPU split count must match policy > 1");
            CHECK(gpu_grp == pol.group_heads, "captured GPU group_heads must match policy");

            if (pol_sp < min_sp) min_sp = pol_sp;
            if (pol_sp > max_sp) max_sp = pol_sp;
        }

        if (strcmp(c->label, "attn_half_grouped_split_d128_cross4096") == 0) {
            CHECK(pol.group_heads == 2U, "d=128 GQA-2 F16KV case must use group_heads=2");
            CHECK(saw_le4096 && saw_gt4096,
                  "d=128 GQA-2 F16KV case must cross 4096 (grouped_decode_d128<2> -> grouped_decode_partition<2,128>)");
        }

        printf("  [PASS] vulkan_splitkv ref-case %-38s: nh=%u nkvh=%u d=%u %s sw=%u kv=%zu..%zu -> splits=%u..%u (group=%u, prep=%u)\n",
               c->label, c->nh, c->nkvh, c->hd,
               c->cache_type == VELRI_DTYPE_F16 ? "F16" : "F32", c->sliding_window,
               c->prefill_t + 1U, c->prefill_t + c->num_decode_steps, min_sp, max_sp,
               pol.group_heads, prep_sp);

        velri_vk_destroy_captured_graph(dev, cg);
        if (sk_idx >= 0) {
            velri_os_mutex_lock(dev->mtx);
            dev->splitk_pool[sk_idx].in_use = false;
            velri_os_mutex_unlock(dev->mtx);
        }
        velri_vk_destroy_prepared_op(dev, prep);
        if (!c->same_kv_cache) velri_vk_free(dev, b_vc.h);
        velri_vk_free(dev, b_kc.h);
        velri_vk_free(dev, b_out.h);
        velri_vk_free(dev, b_qkv.h);
    }

    vt->close_device(dev);
}

static void ref_attention_ring_f32(uint32_t rows, uint32_t nh, uint32_t nkvh, uint32_t d,
                                   uint32_t kv_pos, uint32_t cache_cap, uint32_t sw, bool causal,
                                   const float *q, const float *k_in, const float *v_in,
                                   float *kc, float *vc, float *out);

static void run_flash_sg_case(velri_backend_device *dev, VkCommandPool pool, VkCommandBuffer cmd,
                              VkFence fence, VkPipeline pipe, const char *label, uint32_t nh,
                              uint32_t nkvh, uint32_t d, uint32_t rows, uint32_t kv_pos,
                              uint32_t max_ctx, uint32_t sw, bool causal, bool ring_kv, bool f16_kv,
                              uint64_t seed, double *out_max_err) {
    const size_t q_elems = (size_t)rows * nh * d;
    const size_t kv_elems = (size_t)max_ctx * nkvh * d;
    const size_t kv_elem_sz = f16_kv ? sizeof(uint16_t) : sizeof(float);

    float *hq = (float *)malloc(q_elems * sizeof(float));
    float *ho = (float *)calloc(q_elems, sizeof(float));
    float *ho_ref = (float *)calloc(q_elems, sizeof(float));
    float *hk_ref = (float *)malloc(kv_elems * sizeof(float));
    float *hv_ref = (float *)malloc(kv_elems * sizeof(float));
    void *hk_dev = malloc(kv_elems * kv_elem_sz);
    void *hv_dev = malloc(kv_elems * kv_elem_sz);
    CHECK(hq && ho && ho_ref && hk_ref && hv_ref && hk_dev && hv_dev, "flash sg host alloc");

    uint64_t rng = seed;
    for (size_t i = 0U; i < q_elems; ++i) hq[i] = rand_f32(&rng, 0.5f);
    for (size_t i = 0U; i < kv_elems; ++i) {
        float kf = rand_f32(&rng, 0.5f);
        float vf = rand_f32(&rng, 0.5f);
        if (f16_kv) {
            uint16_t kh = velri_f32_to_f16_scalar(kf);
            uint16_t vh = velri_f32_to_f16_scalar(vf);
            ((uint16_t *)hk_dev)[i] = kh;
            ((uint16_t *)hv_dev)[i] = vh;
            hk_ref[i] = velri_f16_to_f32_scalar(kh);
            hv_ref[i] = velri_f16_to_f32_scalar(vh);
        } else {
            ((float *)hk_dev)[i] = kf;
            ((float *)hv_dev)[i] = vf;
            hk_ref[i] = kf;
            hv_ref[i] = vf;
        }
    }

    if (ring_kv) {
        ref_attention_ring_f32(rows, nh, nkvh, d, kv_pos, max_ctx, sw, causal, hq, nullptr,
                               nullptr, hk_ref, hv_ref, ho_ref);
    } else {
        /* Reference expects K/V cache as [max_ctx, nkvh, d] and appends rows starting at kv_pos.
         * Pass k_in/v_in pointing directly at the already-populated slice at kv_pos so ref and GPU
         * read identical cached K/V values. */
        const float *k_in_ref = hk_ref + (size_t)kv_pos * nkvh * d;
        const float *v_in_ref = hv_ref + (size_t)kv_pos * nkvh * d;
        velri_ref_attention_ex_f32(rows, nh, nkvh, d, d, kv_pos, max_ctx, 0.0f, sw, causal,
                                   hq, (size_t)nh * d, k_in_ref, (size_t)nkvh * d, v_in_ref,
                                   (size_t)nkvh * d, hk_ref, d, (size_t)nkvh * d,
                                   hv_ref, d, (size_t)nkvh * d, ho_ref, (size_t)nh * d);
    }

    vk_test_buf bq = alloc_dev_buf(dev, q_elems * sizeof(float), hq);
    vk_test_buf bkc = alloc_dev_buf(dev, kv_elems * kv_elem_sz, hk_dev);
    vk_test_buf bvc = alloc_dev_buf(dev, kv_elems * kv_elem_sz, hv_dev);
    vk_test_buf bo = alloc_dev_buf(dev, q_elems * sizeof(float), nullptr);

    const uint32_t rows_per_wg = (d == 256U) ? 1U : ((d == 128U) ? 2U : 4U);
    const uint32_t gx = velri_div_ceil_u32(rows, rows_per_wg);
    vk_attention_args aa = {
        .q = (uint64_t)((const vk_buf *)bq.h)->bda,
        .k_cache = (uint64_t)((const vk_buf *)bkc.h)->bda,
        .v_cache = (uint64_t)((const vk_buf *)bvc.h)->bda,
        .y = (uint64_t)((const vk_buf *)bo.h)->bda,
        .step_params = 0ULL,
        .rows = rows,
        .n_heads = nh,
        .n_kv_heads = nkvh,
        .d_k = d,
        .d_v = d,
        .max_ctx = max_ctx,
        .kv_pos = kv_pos,
        .q_stride = nh * d,
        .o_stride = nh * d,
        .k_head_stride = d,
        .k_row_stride = nkvh * d,
        .v_head_stride = d,
        .v_row_stride = nkvh * d,
        .sliding_window = sw,
        .causal = (causal ? 1U : 0U) | (ring_kv ? 2U : 0U),
        .scale = 1.0f / sqrtf((float)d),
        .value_slices = 0U,
        .k_new = 0ULL,
        .v_new = 0ULL,
    };

    velri_os_mutex_lock(dev->mtx);
    CHECK(dev->vkResetFences(dev->device, 1U, &fence) == VK_SUCCESS, "flash reset fence");
    CHECK(dev->vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS, "flash reset cmd");
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    CHECK(dev->vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS, "flash begin cmd");
    dev->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    dev->vkCmdPushConstants(cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                            (uint32_t)sizeof(aa), &aa);
    dev->vkCmdDispatch(cmd, gx, nh, 1U);
    CHECK(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS, "flash end cmd");
    CHECK_OK(velri_vk_submit_compute_locked(dev, cmd, fence), "flash submit");
    CHECK(dev->vkWaitForFences(dev->device, 1U, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
          "flash wait");
    velri_os_mutex_unlock(dev->mtx);

    velri_buffer_binding obind = bind_tb(bo);
    CHECK_OK(velri_vk_copy_to_ram(dev, ho, &obind, q_elems * sizeof(float)), "flash readback");

    const double tol = 5e-5;
    double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, rows, (size_t)nh * d,
                                            (size_t)nh * d);
    if (!(err <= tol)) {
        fprintf(stderr, "FAIL [flash %s]: max_abs_diff=%.3e > %.3e\n", label, err, tol);
        exit(1);
    }
    if (err > *out_max_err) *out_max_err = err;

    /* Masked-NaN isolation check on causal F32 cases (including small-t and ring-KV):
     * poison future K/V at row = rows - 1 and verify rows 0..rows-2 are untouched while rows-1 is NaN. */
    if (causal && !f16_kv && rows >= 2U && (!ring_kv || (sw + rows - 1U <= max_ctx))) {
        const size_t logical_poison = (size_t)kv_pos + (size_t)(rows - 1U);
        const size_t poison_pos = ring_kv ? (logical_poison % max_ctx) : logical_poison;
        const size_t poison_idx = poison_pos * nkvh * d;
        float saved_k = ((float *)hk_dev)[poison_idx];
        ((float *)hk_dev)[poison_idx] = NAN;
        velri_buffer_binding kbind = bind_tb(bkc);
        CHECK_OK(velri_vk_copy_from_ram(dev, &kbind, hk_dev, kv_elems * kv_elem_sz),
                 "flash upload poisoned k");
        velri_os_mutex_lock(dev->mtx);
        CHECK(dev->vkResetFences(dev->device, 1U, &fence) == VK_SUCCESS, "flash nan fence");
        CHECK(dev->vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS, "flash nan cmd");
        CHECK(dev->vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS, "flash nan begin");
        dev->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        dev->vkCmdPushConstants(cmd, dev->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                                (uint32_t)sizeof(aa), &aa);
        dev->vkCmdDispatch(cmd, gx, nh, 1U);
        CHECK(dev->vkEndCommandBuffer(cmd) == VK_SUCCESS, "flash nan end");
        CHECK_OK(velri_vk_submit_compute_locked(dev, cmd, fence), "flash nan submit");
        CHECK(dev->vkWaitForFences(dev->device, 1U, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS,
              "flash nan wait");
        velri_os_mutex_unlock(dev->mtx);
        CHECK_OK(velri_vk_copy_to_ram(dev, ho, &obind, q_elems * sizeof(float)), "flash nan read");
        double prev_err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, rows - 1U,
                                                     (size_t)nh * d, (size_t)nh * d);
        CHECK(prev_err <= tol, "flash masked NaN leaked into earlier causal rows");
        CHECK(isnan(ho[(size_t)(rows - 1U) * nh * d]), "flash visible NaN was dropped");
        ((float *)hk_dev)[poison_idx] = saved_k;
    }

    (void)pool;
    velri_vk_free(dev, bo.h);
    velri_vk_free(dev, bvc.h);
    velri_vk_free(dev, bkc.h);
    velri_vk_free(dev, bq.h);
    free(hv_dev); free(hk_dev); free(hv_ref); free(hk_ref); free(ho_ref); free(ho); free(hq);
}

/* 6. Forced subgroup-size (16/32/64) scalar flash prefill acceptance test.
 *    Returns 0 on PASS, 77 (CTest SKIP) if the driver does not support `forced_sg`. */
static int test_flash_prefill_forced_sg(uint32_t dev_idx, uint32_t forced_sg) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t count = 0U;
    CHECK_OK(vt->enumerate_devices(&count), "vk enumerate");
    if (dev_idx >= count) {
        printf("  [SKIP] vulkan_flash_sg%u: device %u not available (count=%u)\n",
               forced_sg, dev_idx, count);
        return 77;
    }
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(dev_idx, nullptr, 0U, &dev), "open vk dev for flash sg");

    if (!velri_vk_flash_supports_sg(dev, forced_sg)) {
        velri_os_mutex_lock(dev->mtx);
        CHECK_OK(velri_vk_activate_locked(dev), "activate for unsupported sg check");
        velri_os_mutex_unlock(dev->mtx);
        int pid = velri_vk_flash_pipe_id_for_sg(forced_sg, false);
        CHECK(velri_vk_get_pipe(dev, pid) == VK_NULL_HANDLE,
              "unsupported subgroup-size flash pipeline must gracefully return VK_NULL_HANDLE");
        printf("  [SKIP] vulkan_flash_sg%u on %s (native=%u min=%u max=%u ctl=%d full=%d)\n",
               forced_sg, dev->caps.device_name, dev->native_subgroup_size,
               dev->min_subgroup_size, dev->max_subgroup_size,
               (int)dev->has_subgroup_size_control, (int)dev->compute_full_subgroups);
        vt->close_device(dev);
        return 77;
    }

    velri_os_mutex_lock(dev->mtx);
    CHECK_OK(velri_vk_activate_locked(dev), "activate vk dev for flash sg");
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    CHECK_OK(velri_vk_init_cmd_slot(dev, &pool, &cmd, &fence), "flash cmd slot");
    velri_os_mutex_unlock(dev->mtx);

    int pid_f32 = velri_vk_flash_pipe_id_for_sg(forced_sg, false);
    int pid_f16 = velri_vk_flash_pipe_id_for_sg(forced_sg, true);
    VkPipeline pipe_f32 = velri_vk_get_pipe(dev, pid_f32);
    CHECK(pipe_f32 != VK_NULL_HANDLE, "compile forced-SG F32 flash pipeline");
    VkPipeline pipe_f16 =
        (dev->caps_mask & VK_CAP_F16_KV) ? velri_vk_get_pipe(dev, pid_f16) : VK_NULL_HANDLE;

    static const struct {
        const char *label;
        uint32_t nh, nkvh, d, rows, kv_pos, max_ctx, sw;
        bool causal, ring_kv;
    } k_cases[] = {
        {"d32_causal",          4U, 2U,  32U, 131U,  19U, 256U,   0U, true,  false},
        {"d64_causal",          8U, 2U,  64U, 133U, 270U, 512U,   0U, true,  false},
        {"d64_win192",          4U, 2U,  64U, 130U, 270U, 512U, 192U, true,  false},
        {"d64_short_bidir",     4U, 2U,  64U,   9U,   0U,  64U,   0U, false, false},
        {"d128_causal",         4U, 2U, 128U, 129U,  73U, 256U,   0U, true,  false},
        {"d256_causal",         4U, 2U, 256U,  67U,  41U, 128U,   0U, true,  false},
        /* Small-t causal (t in {2, 3, 5}), kv_pos > 0, with & without sliding window and ring KV. */
        {"d64_t2_causal",       4U, 2U,  64U,   2U,  37U, 128U,   0U, true,  false},
        {"d64_t3_causal",       4U, 2U,  64U,   3U,  85U, 128U,   0U, true,  false},
        {"d128_t5_causal",      4U, 2U, 128U,   5U,  71U, 128U,   0U, true,  false},
        {"d64_t2_win48",        4U, 2U,  64U,   2U,  90U, 128U,  48U, true,  false},
        {"d64_t3_win48",        4U, 2U,  64U,   3U,  85U, 128U,  48U, true,  false},
        {"d128_t5_win64",       4U, 2U, 128U,   5U,  95U, 128U,  64U, true,  false},
        {"d64_t2_ring_win48",   4U, 2U,  64U,   2U, 110U,  64U,  48U, true,  true},
        {"d64_t3_ring_win48",   4U, 2U,  64U,   3U, 110U,  64U,  48U, true,  true},
        {"d128_t5_ring_win96",  4U, 2U, 128U,   5U, 200U, 128U,  96U, true,  true},
        {"d64_t33_ring_win192", 4U, 2U,  64U,  33U, 400U, 240U, 192U, true,  true},
    };
    double max_err = 0.0;
    size_t ran = 0U;
    for (size_t i = 0U; i < sizeof(k_cases) / sizeof(k_cases[0]); ++i) {
        const uint64_t base_seed = 0xF1A50000ULL ^ ((uint64_t)forced_sg << 16U) ^ (uint64_t)i;
        run_flash_sg_case(dev, pool, cmd, fence, pipe_f32, k_cases[i].label,
                          k_cases[i].nh, k_cases[i].nkvh, k_cases[i].d, k_cases[i].rows,
                          k_cases[i].kv_pos, k_cases[i].max_ctx, k_cases[i].sw, k_cases[i].causal,
                          k_cases[i].ring_kv, false, base_seed, &max_err);
        ran++;
        if (pipe_f16 != VK_NULL_HANDLE) {
            run_flash_sg_case(dev, pool, cmd, fence, pipe_f16, k_cases[i].label,
                              k_cases[i].nh, k_cases[i].nkvh, k_cases[i].d, k_cases[i].rows,
                              k_cases[i].kv_pos, k_cases[i].max_ctx, k_cases[i].sw,
                              k_cases[i].causal, k_cases[i].ring_kv, true,
                              base_seed ^ 0x55AAULL, &max_err);
            ran++;
        }
    }

    velri_os_mutex_lock(dev->mtx);
    dev->vkDestroyFence(dev->device, fence, nullptr);
    dev->vkDestroyCommandPool(dev->device, pool, nullptr);
    velri_os_mutex_unlock(dev->mtx);

    printf("  [PASS] vulkan_flash_sg%u on %s (native=%u min=%u max=%u): %zu cases verified (max_err=%.3e <= 5.0e-5)\n",
           forced_sg, dev->caps.device_name, dev->native_subgroup_size,
           dev->min_subgroup_size, dev->max_subgroup_size, ran, max_err);
    vt->close_device(dev);
    return 0;
}

/* 7. Verify flash subgroup-size gating accepts 16/32/64 and gracefully rejects unsupported sizes (8, 128). */
static void test_flash_sg_selection_policy(void) {
    velri_resolved_region reg;
    memset(&reg, 0, sizeof(reg));
    reg.kind = VELRI_REGION_SDPA;
    reg.num_inputs = 3U;
    reg.num_outputs = 3U;
    reg.input_present[0] = true;
    reg.input_present[1] = true;
    reg.input_present[2] = true;
    reg.raw.kind = VELRI_REGION_SDPA;
    reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
        .n_heads = 4U, .n_kv_heads = 2U, .head_dim_k = 64U, .head_dim_v = 64U, .causal = true,
    };
    make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, 128U, 4U * 64U);
    make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, 128U, 2U * 64U);
    make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, 128U, 2U * 64U);
    make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, 128U, 4U * 64U);
    make_view_3d(&reg.outputs[1], 4U, VELRI_DTYPE_F32, 256U, 2U, 64U);
    make_view_3d(&reg.outputs[2], 5U, VELRI_DTYPE_F32, 256U, 2U, 64U);

    static const struct {
        uint32_t sg, nat, mn, mx;
        bool ctl, full;
        uint32_t want_sg;
        bool want_flash;
    } k_pol[] = {
        {16U,  16U,  16U,  16U, true,  true,  16U, true},
        {32U,  32U,  32U,  32U, true,  true,  32U, true},
        {64U,  64U,  64U,  64U, true,  true,  64U, true},
        {64U,  64U,  64U,  64U, false, false, 64U, true},
        {128U, 128U, 64U, 128U, true,  true,  64U, true},
        {8U,    8U,   8U,   8U, true,  true,   0U, false},
        {128U, 128U, 128U, 128U, true, true,   0U, false},
        {32U,  32U,  32U,  32U, true,  false,  0U, false},
    };
    for (size_t i = 0U; i < sizeof(k_pol) / sizeof(k_pol[0]); ++i) {
        velri_backend_device fake;
        memset(&fake, 0, sizeof(fake));
        fake.subgroup_size = k_pol[i].sg;
        fake.native_subgroup_size = k_pol[i].nat;
        fake.min_subgroup_size = k_pol[i].mn;
        fake.max_subgroup_size = k_pol[i].mx;
        fake.max_wg_subgroups = 32U;
        fake.has_subgroup_size_control = k_pol[i].ctl;
        fake.compute_full_subgroups = k_pol[i].full;
        fake.max_shared_mem_bytes = 32768U;
        fake.target_wgs = 64U;
        CHECK(velri_vk_flash_subgroup_size(&fake) == k_pol[i].want_sg, "flash sg selection mismatch");
        struct velri_prepared_op plan;
        CHECK_OK(velri_vk_resolve_region_pipes(&fake, &reg, &plan), "resolve region pipes");
        CHECK(plan.flash_prefill == k_pol[i].want_flash, "flash_prefill gate mismatch");
    }
    printf("  [PASS] vulkan_splitkv: flash subgroup-size gating (16/32/64 supported, 8/128 gracefully unsupported)\n");
}

/* 8. Verify prefill (t >= 2) kernel selection (scalar flash for t >= 2 including ring KV,
 *    KHR FA2 for t >= 32 when available, attention_prefill for odd-D/dk!=dv/unaligned,
 *    attention_wide for wide heads) and exact captured vs uncaptured kernel-selection parity
 *    across t in {2, 4, 8, 16, 31, 32, 64, 127}. */
static void test_prefill_kernel_selection_and_capture_parity(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "open vk 0 for prefill parity");
    velri_os_mutex_lock(dev->mtx);
    CHECK_OK(velri_vk_activate_locked(dev), "activate vk 0 for prefill parity");
    vk_buf *arg_buf = nullptr;
    CHECK_OK(velri_vk_alloc_arg_buf_locked(dev, 4096U, &arg_buf), "arg buf");
    velri_os_mutex_unlock(dev->mtx);

    const uint32_t ts[] = {2U, 4U, 8U, 16U, 31U, 32U, 64U, 127U};
    const uint32_t ds[] = {64U, 128U};
    const uint32_t max_t = 128U, max_ctx = 256U, nh = 8U, nkvh = 2U;
    size_t cases_checked = 0U;

    for (size_t di = 0U; di < 2U; ++di) {
        uint32_t d = ds[di];
        for (int f16 = 0; f16 < 2; ++f16) {
            if (f16 && !(dev->caps_mask & VK_CAP_F16_KV)) continue;
            velri_dtype kv_dt = f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
            size_t kv_elem_sz = f16 ? sizeof(uint16_t) : sizeof(float);

            vk_test_buf bq = alloc_dev_buf(dev, (size_t)max_t * nh * d * sizeof(float), nullptr);
            vk_test_buf bki = alloc_dev_buf(dev, (size_t)max_t * nkvh * d * sizeof(float), nullptr);
            vk_test_buf bvi = alloc_dev_buf(dev, (size_t)max_t * nkvh * d * sizeof(float), nullptr);
            vk_test_buf bo = alloc_dev_buf(dev, (size_t)max_t * nh * d * sizeof(float), nullptr);
            vk_test_buf bkc = alloc_dev_buf(dev, (size_t)max_ctx * nkvh * d * kv_elem_sz, nullptr);
            vk_test_buf bvc = alloc_dev_buf(dev, (size_t)max_ctx * nkvh * d * kv_elem_sz, nullptr);

            velri_resolved_region reg;
            memset(&reg, 0, sizeof(reg));
            reg.kind = VELRI_REGION_SDPA;
            reg.num_inputs = 3U;
            reg.num_outputs = 3U;
            reg.input_present[0] = true;
            reg.input_present[1] = true;
            reg.input_present[2] = true;
            reg.raw.kind = VELRI_REGION_SDPA;
            reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
                .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = d, .head_dim_v = d, .causal = true,
            };
            make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, max_t, (size_t)nh * d);
            make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, max_t, (size_t)nkvh * d);
            make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, max_t, (size_t)nkvh * d);
            make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, max_t, (size_t)nh * d);
            make_view_3d(&reg.outputs[1], 4U, kv_dt, max_ctx, nkvh, d);
            make_view_3d(&reg.outputs[2], 5U, kv_dt, max_ctx, nkvh, d);

            velri_prepared_op *prep = nullptr;
            CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), "prepare prefill sdpa");
            CHECK(prep->flash_prefill == (velri_vk_flash_pipe_id(dev, f16 != 0) >= 0),
                  "flash_prefill must be enabled for aligned prefill on supported SG");

            velri_buffer_binding ins[3] = {bind_tb(bq), bind_tb(bki), bind_tb(bvi)};
            velri_buffer_binding outs[3] = {bind_tb(bo), bind_tb(bkc), bind_tb(bvc)};
            VkPipeline p_flash = velri_vk_get_pipe(dev, velri_vk_flash_pipe_id(dev, f16 != 0));
            VkPipeline p_fa2 = velri_vk_get_pipe(dev, velri_vk_fa2_pipe_id(dev, d, f16 != 0));

            for (size_t ti = 0U; ti < sizeof(ts) / sizeof(ts[0]); ++ti) {
                uint32_t t = ts[ti];
                velri_step_params sp = {
                    .has_seq_len = true, .seq_len_override = t,
                    .has_kv_len = true, .kv_len_override = 32U,
                };
                velri_submit_item item = {
                    .region = &reg, .prepared = prep, .inputs = ins, .num_inputs = 3U,
                    .outputs = outs, .num_outputs = 3U, .params = &sp,
                };
                vk_arg_writer aw0 = {.buf = arg_buf, .cap = arg_buf->size};
                vk_arg_writer aw1 = {.buf = arg_buf, .cap = arg_buf->size};
                vk_encoded_dispatch enc_u[2], enc_c[2];
                uint32_t nu = 0U, nc = 0U;
                CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, false, false, 0ULL, 0U, &aw0,
                                               nullptr, nullptr, enc_u, 2U, &nu, nullptr),
                         "encode uncaptured prefill");
                CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, (uint64_t)arg_buf->bda, false, true,
                                               0ULL, 0U, &aw1, nullptr, nullptr, enc_c, 2U, &nc,
                                               nullptr),
                         "encode captured prefill");
                CHECK(nu == 1U && nc == 1U && enc_u[0].num_stages == 2U && enc_c[0].num_stages == 2U,
                      "prefill stage count parity");
                const vk_dispatch_stage *su = &enc_u[0].stages[1];
                const vk_dispatch_stage *sc = &enc_c[0].stages[1];
                CHECK(su->pipe == sc->pipe && su->gx == sc->gx && su->gy == sc->gy &&
                          su->gz == sc->gz,
                      "captured and uncaptured prefill must select identical pipeline & grid");

                if (t < 32U) {
                    if (p_flash != VK_NULL_HANDLE) {
                        uint32_t rpw = (d == 128U) ? 2U : 4U;
                        CHECK(su->pipe == p_flash && su->gx == velri_div_ceil_u32(t, rpw) &&
                                  su->gy == nh,
                              "t in [2..31] must select scalar flash pipeline");
                    }
                } else if (velri_vk_fa2_fits(dev, &reg, t) && p_fa2 != VK_NULL_HANDLE) {
                    CHECK(su->pipe == p_fa2 && su->gx == velri_div_ceil_u32(t, 64U) && su->gy == nh,
                          "t >= 32 with CoopMat must select KHR FA2 pipeline");
                } else if (p_flash != VK_NULL_HANDLE) {
                    uint32_t rpw = (d == 128U) ? 2U : 4U;
                    CHECK(su->pipe == p_flash && su->gx == velri_div_ceil_u32(t, rpw),
                          "t >= 32 without CoopMat must select scalar flash pipeline");
                }
                cases_checked++;
            }

            velri_vk_destroy_prepared_op(dev, prep);
            velri_vk_free(dev, bvc.h); velri_vk_free(dev, bkc.h);
            velri_vk_free(dev, bo.h); velri_vk_free(dev, bvi.h);
            velri_vk_free(dev, bki.h); velri_vk_free(dev, bq.h);
        }
    }

    /* Verify ring_kv=true (d=64) now selects scalar flash (and skips FA2), while non-flash
     * non-wide shapes (d=80, dk=192/dv=128) pick PIPE_ATTENTION_PREFILL_F32 and wide shapes
     * (d=320) pick PIPE_ATTENTION_WIDE_F32 consistently in captured & uncaptured paths. */
    static const struct {
        const char *label;
        uint32_t dk, dv;
        bool ring;
        bool expect_flash;
        int expect_pipe;
    } k_fb[] = {
        {"ring_kv_d64",  64U,  64U, true,  true,  -1},
        {"odd_d80",      80U,  80U, false, false, PIPE_ATTENTION_PREFILL_F32},
        {"asym_192_128", 192U, 128U, false, false, PIPE_ATTENTION_PREFILL_F32},
        {"wide_d320",    320U, 320U, false, false, PIPE_ATTENTION_WIDE_F32},
    };
    for (size_t fi = 0U; fi < sizeof(k_fb) / sizeof(k_fb[0]); ++fi) {
        const uint32_t dk = k_fb[fi].dk, dv = k_fb[fi].dv;
        const bool ring = k_fb[fi].ring;
        vk_test_buf bq = alloc_dev_buf(dev, (size_t)16U * nh * dk * sizeof(float), nullptr);
        vk_test_buf bki = alloc_dev_buf(dev, (size_t)16U * nkvh * dk * sizeof(float), nullptr);
        vk_test_buf bvi = alloc_dev_buf(dev, (size_t)16U * nkvh * dv * sizeof(float), nullptr);
        vk_test_buf bo = alloc_dev_buf(dev, (size_t)16U * nh * dv * sizeof(float), nullptr);
        vk_test_buf bkc = alloc_dev_buf(dev, (size_t)64U * nkvh * dk * sizeof(float), nullptr);
        vk_test_buf bvc = alloc_dev_buf(dev, (size_t)64U * nkvh * dv * sizeof(float), nullptr);

        velri_resolved_region reg;
        memset(&reg, 0, sizeof(reg));
        reg.kind = VELRI_REGION_SDPA;
        reg.num_inputs = 3U;
        reg.num_outputs = 3U;
        reg.input_present[0] = true;
        reg.input_present[1] = true;
        reg.input_present[2] = true;
        reg.raw.kind = VELRI_REGION_SDPA;
        reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
            .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = dk, .head_dim_v = dv,
            .causal = true, .ring_kv = ring, .sliding_window = ring ? 48U : 0U,
            .max_ctx = ring ? 256U : 0U,
        };
        make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, 16U, (size_t)nh * dk);
        make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, 16U, (size_t)nkvh * dk);
        make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, 16U, (size_t)nkvh * dv);
        make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, 16U, (size_t)nh * dv);
        make_view_3d(&reg.outputs[1], 4U, VELRI_DTYPE_F32, 64U, nkvh, dk);
        make_view_3d(&reg.outputs[2], 5U, VELRI_DTYPE_F32, 64U, nkvh, dv);

        velri_prepared_op *prep = nullptr;
        CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), k_fb[fi].label);
        const bool has_flash = (velri_vk_flash_pipe_id(dev, false) >= 0);
        CHECK(prep->flash_prefill == (k_fb[fi].expect_flash && has_flash),
              "flash_prefill eligibility mismatch");
        velri_buffer_binding ins[3] = {bind_tb(bq), bind_tb(bki), bind_tb(bvi)};
        velri_buffer_binding outs[3] = {bind_tb(bo), bind_tb(bkc), bind_tb(bvc)};
        velri_step_params sp = {.has_seq_len = true, .seq_len_override = 8U,
                                .has_kv_len = true, .kv_len_override = 16U};
        velri_submit_item item = {
            .region = &reg, .prepared = prep, .inputs = ins, .num_inputs = 3U,
            .outputs = outs, .num_outputs = 3U, .params = &sp,
        };
        vk_arg_writer aw0 = {.buf = arg_buf, .cap = arg_buf->size};
        vk_arg_writer aw1 = {.buf = arg_buf, .cap = arg_buf->size};
        vk_encoded_dispatch enc_u[2], enc_c[2];
        uint32_t nu = 0U, nc = 0U;
        CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, false, false, 0ULL, 0U, &aw0,
                                       nullptr, nullptr, enc_u, 2U, &nu, nullptr),
                 "encode uncaptured fallback");
        CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, (uint64_t)arg_buf->bda, false, true,
                                       0ULL, 0U, &aw1, nullptr, nullptr, enc_c, 2U, &nc, nullptr),
                 "encode captured fallback");
        int want_pid = k_fb[fi].expect_flash
                           ? (has_flash ? velri_vk_flash_pipe_id(dev, false)
                                        : PIPE_ATTENTION_PREFILL_F32)
                           : k_fb[fi].expect_pipe;
        VkPipeline p_want = velri_vk_get_pipe(dev, want_pid);
        CHECK(nu == 1U && nc == 1U && enc_u[0].stages[1].pipe == p_want &&
                  enc_c[0].stages[1].pipe == p_want &&
                  enc_u[0].stages[1].gx == enc_c[0].stages[1].gx &&
                  enc_u[0].stages[1].gy == enc_c[0].stages[1].gy,
              "prefill fallback / ring-KV selection mismatch between captured & uncaptured");
        cases_checked++;
        velri_vk_destroy_prepared_op(dev, prep);
        velri_vk_free(dev, bvc.h); velri_vk_free(dev, bkc.h);
        velri_vk_free(dev, bo.h); velri_vk_free(dev, bvi.h);
        velri_vk_free(dev, bki.h); velri_vk_free(dev, bq.h);
    }

    velri_os_mutex_lock(dev->mtx);
    velri_vk_free_buf_locked(dev, arg_buf);
    velri_os_mutex_unlock(dev->mtx);
    vt->close_device(dev);
    printf("  [PASS] vulkan_splitkv: prefill selection & captured/uncaptured parity across %zu cases (t=2..127 + ring-KV + fallbacks)\n",
           cases_checked);
}

/* 9. Independent FP64 reference check for scalar flash prefill with ring-buffered sliding-window KV
 *    across t in {2, 5, 33, 300}, D in {64, 128}, F32 & F16 KV, covering pre-wrap, mid-WG wrap,
 *    exact tile-boundary wrap, multi-tile wrap, and non-causal ring KV. */
static void ref_attention_ring_f32(uint32_t rows, uint32_t nh, uint32_t nkvh, uint32_t d,
                                   uint32_t kv_pos, uint32_t cache_cap, uint32_t sw, bool causal,
                                   const float *q, const float *k_in, const float *v_in,
                                   float *kc, float *vc, float *out) {
    const uint32_t gqa = nh / nkvh;
    const double sc = 1.0 / sqrt((double)d);
    if (k_in && v_in) {
        for (uint32_t r = 0U; r < rows; ++r) {
            uint32_t slot = (kv_pos + r) % cache_cap;
            for (uint32_t kvh = 0U; kvh < nkvh; ++kvh) {
                memcpy(kc + ((size_t)slot * nkvh + kvh) * d,
                       k_in + ((size_t)r * nkvh + kvh) * d, (size_t)d * sizeof(float));
                memcpy(vc + ((size_t)slot * nkvh + kvh) * d,
                       v_in + ((size_t)r * nkvh + kvh) * d, (size_t)d * sizeof(float));
            }
        }
    }
    double *acc = (double *)malloc((size_t)d * sizeof(double));
    CHECK(acc != nullptr, "ring ref acc");
    for (uint32_t r = 0U; r < rows; ++r) {
        uint64_t kv_end64 = causal ? ((uint64_t)kv_pos + (uint64_t)r + 1ULL)
                                   : ((uint64_t)kv_pos + (uint64_t)rows);
        uint32_t kv_end = (uint32_t)kv_end64;
        uint32_t kv_start = (sw > 0U && kv_end > sw) ? (kv_end - sw) : 0U;
        uint32_t len = (kv_end > kv_start) ? (kv_end - kv_start) : 0U;
        if (len > cache_cap) len = cache_cap;
        for (uint32_t h = 0U; h < nh; ++h) {
            uint32_t kvh = h / gqa;
            const float *qr = q + ((size_t)r * nh + h) * d;
            float *orow = out + ((size_t)r * nh + h) * d;
            if (len == 0U) {
                memset(orow, 0, (size_t)d * sizeof(float));
                continue;
            }
            double m = -INFINITY;
            for (uint32_t i = 0U; i < len; ++i) {
                uint32_t slot = (kv_start + i) % cache_cap;
                const float *kr = kc + ((size_t)slot * nkvh + kvh) * d;
                double dot = 0.0;
                for (uint32_t c = 0U; c < d; ++c) dot += (double)qr[c] * (double)kr[c];
                double s = dot * sc;
                if (s > m) m = s;
            }
            for (uint32_t c = 0U; c < d; ++c) acc[c] = 0.0;
            double sum_w = 0.0;
            for (uint32_t i = 0U; i < len; ++i) {
                uint32_t slot = (kv_start + i) % cache_cap;
                const float *kr = kc + ((size_t)slot * nkvh + kvh) * d;
                const float *vr = vc + ((size_t)slot * nkvh + kvh) * d;
                double dot = 0.0;
                for (uint32_t c = 0U; c < d; ++c) dot += (double)qr[c] * (double)kr[c];
                double w = exp(dot * sc - m);
                sum_w += w;
                for (uint32_t c = 0U; c < d; ++c) acc[c] += w * (double)vr[c];
            }
            double inv = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
            for (uint32_t c = 0U; c < d; ++c) orow[c] = (float)(acc[c] * inv);
        }
    }
    free(acc);
}

static void test_flash_prefill_ring_kv_reference(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "open vk 0 for ring flash ref");
    velri_os_mutex_lock(dev->mtx);
    CHECK_OK(velri_vk_activate_locked(dev), "activate vk 0 for ring flash ref");
    vk_buf *arg_buf = nullptr;
    CHECK_OK(velri_vk_alloc_arg_buf_locked(dev, 4096U, &arg_buf), "ring arg buf");
    velri_os_mutex_unlock(dev->mtx);

    static const struct {
        const char *label;
        uint32_t nh, nkvh, rows, sw, cache_cap, logical_max_ctx, kv_pos;
        bool causal;
    } k_ring[] = {
        /* t=2: row 0 starts at slot 79 (wraps 79->0 on key 1), row 1 starts at slot 0. */
        {"t2_mid_wg_wrap",       8U, 2U,   2U,  64U,  80U,  512U, 142U, true},
        /* t=5: spans 2 WGs on D=64 & 3 WGs on D=128, wraps across slot 79->0 in WG 0. */
        {"t5_mid_wg_wrap",       8U, 2U,   5U,  64U,  80U,  512U, 141U, true},
        /* t=5: crosses sliding-window onset (rows 0..1 pre-window, rows 2..4 sliding). */
        {"t5_window_onset",      4U, 2U,   5U,  16U,  32U,  256U,  13U, true},
        /* t=5: non-causal ring KV wraparound. */
        {"t5_bidir_wrap",        4U, 2U,   5U,  64U,  80U,  512U, 141U, false},
        /* t=33: mid-window wraparound across multiple tiles (D=128) and single tile (D=64). */
        {"t33_multi_tile_wrap",  4U, 2U,  33U, 192U, 240U, 1024U, 400U, true},
        /* t=33: exact tile-boundary wrap (tile_iter.start=256, tile_keys=64 -> 256+64==320==ring_mod). */
        {"t33_exact_tile_wrap",  4U, 2U,  33U, 256U, 320U, 1024U, 511U, true},
        /* t=300: multi-tile interior + wraparound tiles on BOTH D=64 (tile_keys=256) and D=128 (tile_keys=64). */
        {"t300_long_wrap",       4U, 2U, 300U, 280U, 592U, 2048U, 700U, true},
    };
    const uint32_t ds[2] = {64U, 128U};
    double worst_err = 0.0;
    size_t ran = 0U;

    for (size_t di = 0U; di < 2U; ++di) {
        const uint32_t d = ds[di];
        for (int f16 = 0; f16 < 2; ++f16) {
            if (f16 && !(dev->caps_mask & VK_CAP_F16_KV)) continue;
            const velri_dtype kv_dt = f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
            const size_t kv_es = f16 ? sizeof(uint16_t) : sizeof(float);
            const int flash_pid = velri_vk_flash_pipe_id(dev, f16 != 0);
            VkPipeline p_flash = (flash_pid >= 0) ? velri_vk_get_pipe(dev, flash_pid) : VK_NULL_HANDLE;

            for (size_t ci = 0U; ci < sizeof(k_ring) / sizeof(k_ring[0]); ++ci) {
                const uint32_t nh = k_ring[ci].nh, nkvh = k_ring[ci].nkvh;
                const uint32_t rows = k_ring[ci].rows, sw = k_ring[ci].sw;
                const uint32_t cap = k_ring[ci].cache_cap;
                const uint32_t lmax = k_ring[ci].logical_max_ctx;
                const uint32_t kv_pos = k_ring[ci].kv_pos;
                const bool causal = k_ring[ci].causal;

                const size_t q_elems = (size_t)rows * nh * d;
                const size_t kvi_elems = (size_t)rows * nkvh * d;
                const size_t kvc_elems = (size_t)cap * nkvh * d;

                float *hq = (float *)malloc(q_elems * sizeof(float));
                float *hki = (float *)malloc(kvi_elems * sizeof(float));
                float *hvi = (float *)malloc(kvi_elems * sizeof(float));
                float *hki_ref = (float *)malloc(kvi_elems * sizeof(float));
                float *hvi_ref = (float *)malloc(kvi_elems * sizeof(float));
                float *hkc_ref = (float *)malloc(kvc_elems * sizeof(float));
                float *hvc_ref = (float *)malloc(kvc_elems * sizeof(float));
                void *hkc_dev = malloc(kvc_elems * kv_es);
                void *hvc_dev = malloc(kvc_elems * kv_es);
                float *ho = (float *)calloc(q_elems, sizeof(float));
                float *ho_ref = (float *)calloc(q_elems, sizeof(float));
                CHECK(hq && hki && hvi && hki_ref && hvi_ref && hkc_ref && hvc_ref &&
                          hkc_dev && hvc_dev && ho && ho_ref,
                      "ring flash host allocs");

                uint64_t rng = 0xB16B00B500000001ULL ^ ((uint64_t)d << 20U) ^
                               ((uint64_t)f16 << 16U) ^ (uint64_t)ci;
                for (size_t i = 0U; i < q_elems; ++i) hq[i] = rand_f32(&rng, 0.4f);
                for (size_t i = 0U; i < kvi_elems; ++i) {
                    float kf = rand_f32(&rng, 0.4f), vf = rand_f32(&rng, 0.4f);
                    hki[i] = kf;
                    hvi[i] = vf;
                    hki_ref[i] = f16 ? velri_f16_to_f32_scalar(velri_f32_to_f16_scalar(kf)) : kf;
                    hvi_ref[i] = f16 ? velri_f16_to_f32_scalar(velri_f32_to_f16_scalar(vf)) : vf;
                }
                for (size_t i = 0U; i < kvc_elems; ++i) {
                    float kf = rand_f32(&rng, 0.4f), vf = rand_f32(&rng, 0.4f);
                    if (f16) {
                        uint16_t kh = velri_f32_to_f16_scalar(kf);
                        uint16_t vh = velri_f32_to_f16_scalar(vf);
                        ((uint16_t *)hkc_dev)[i] = kh;
                        ((uint16_t *)hvc_dev)[i] = vh;
                        hkc_ref[i] = velri_f16_to_f32_scalar(kh);
                        hvc_ref[i] = velri_f16_to_f32_scalar(vh);
                    } else {
                        ((float *)hkc_dev)[i] = kf;
                        ((float *)hvc_dev)[i] = vf;
                        hkc_ref[i] = kf;
                        hvc_ref[i] = vf;
                    }
                }

                ref_attention_ring_f32(rows, nh, nkvh, d, kv_pos, cap, sw, causal, hq, hki_ref,
                                       hvi_ref, hkc_ref, hvc_ref, ho_ref);

                vk_test_buf bq = alloc_dev_buf(dev, q_elems * sizeof(float), hq);
                vk_test_buf bki = alloc_dev_buf(dev, kvi_elems * sizeof(float), hki);
                vk_test_buf bvi = alloc_dev_buf(dev, kvi_elems * sizeof(float), hvi);
                vk_test_buf bo = alloc_dev_buf(dev, q_elems * sizeof(float), nullptr);
                vk_test_buf bkc = alloc_dev_buf(dev, kvc_elems * kv_es, hkc_dev);
                vk_test_buf bvc = alloc_dev_buf(dev, kvc_elems * kv_es, hvc_dev);

                velri_resolved_region reg;
                memset(&reg, 0, sizeof(reg));
                reg.kind = VELRI_REGION_SDPA;
                reg.num_inputs = 3U;
                reg.num_outputs = 3U;
                reg.input_present[0] = true;
                reg.input_present[1] = true;
                reg.input_present[2] = true;
                reg.raw.kind = VELRI_REGION_SDPA;
                reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
                    .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = d, .head_dim_v = d,
                    .sliding_window = sw, .max_ctx = lmax, .causal = causal, .ring_kv = true,
                };
                make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, rows, (size_t)nh * d);
                make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, rows, (size_t)nkvh * d);
                make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, rows, (size_t)nkvh * d);
                make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, rows, (size_t)nh * d);
                make_view_3d(&reg.outputs[1], 4U, kv_dt, cap, nkvh, d);
                make_view_3d(&reg.outputs[2], 5U, kv_dt, cap, nkvh, d);

                velri_prepared_op *prep = nullptr;
                CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), k_ring[ci].label);
                CHECK(prep->flash_prefill == (p_flash != VK_NULL_HANDLE),
                      "ring_kv sliding-window prefill must enable flash_prefill");

                velri_buffer_binding ins[3] = {bind_tb(bq), bind_tb(bki), bind_tb(bvi)};
                velri_buffer_binding outs[3] = {bind_tb(bo), bind_tb(bkc), bind_tb(bvc)};
                velri_step_params sp = {
                    .has_seq_len = true, .seq_len_override = rows,
                    .has_kv_len = true, .kv_len_override = kv_pos,
                };
                velri_submit_item item = {
                    .region = &reg, .prepared = prep, .inputs = ins, .num_inputs = 3U,
                    .outputs = outs, .num_outputs = 3U, .params = &sp,
                };

                /* Confirm encoder picks scalar flash (both uncaptured and captured). */
                vk_arg_writer aw0 = {.buf = arg_buf, .cap = arg_buf->size};
                vk_arg_writer aw1 = {.buf = arg_buf, .cap = arg_buf->size};
                vk_encoded_dispatch enc_u[2], enc_c[2];
                uint32_t nu = 0U, nc = 0U;
                CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, false, false, 0ULL, 0U, &aw0,
                                               nullptr, nullptr, enc_u, 2U, &nu, nullptr),
                         "encode ring flash uncap");
                CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, (uint64_t)arg_buf->bda, false, true,
                                               0ULL, 0U, &aw1, nullptr, nullptr, enc_c, 2U, &nc,
                                               nullptr),
                         "encode ring flash cap");
                if (p_flash != VK_NULL_HANDLE) {
                    CHECK(nu == 1U && nc == 1U && enc_u[0].stages[1].pipe == p_flash &&
                              enc_c[0].stages[1].pipe == p_flash,
                          "ring_kv sliding-window prefill must dispatch scalar flash pipeline");
                }

                velri_completion *comp = nullptr;
                CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &comp), "submit ring flash");
                CHECK_OK(velri_vk_wait(dev, comp), "wait ring flash");
                velri_vk_destroy_completion(dev, comp);

                velri_buffer_binding ob = bind_tb(bo);
                CHECK_OK(velri_vk_copy_to_ram(dev, ho, &ob, q_elems * sizeof(float)), "read ring flash");

                const double tol = 5e-5;
                double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, rows,
                                                        (size_t)nh * d, (size_t)nh * d);
                if (!(err <= tol)) {
                    fprintf(stderr, "FAIL [ring_flash %s D=%u %s]: max_abs_diff=%.3e > %.3e\n",
                            k_ring[ci].label, d, f16 ? "F16" : "F32", err, tol);
                    exit(1);
                }
                if (err > worst_err) worst_err = err;
                ran++;

                velri_vk_destroy_prepared_op(dev, prep);
                velri_vk_free(dev, bvc.h); velri_vk_free(dev, bkc.h);
                velri_vk_free(dev, bo.h); velri_vk_free(dev, bvi.h);
                velri_vk_free(dev, bki.h); velri_vk_free(dev, bq.h);
                free(ho_ref); free(ho); free(hvc_dev); free(hkc_dev);
                free(hvc_ref); free(hkc_ref); free(hvi_ref); free(hki_ref);
                free(hvi); free(hki); free(hq);
            }
        }
    }

    velri_os_mutex_lock(dev->mtx);
    velri_vk_free_buf_locked(dev, arg_buf);
    velri_os_mutex_unlock(dev->mtx);
    vt->close_device(dev);
    printf("  [PASS] vulkan_splitkv: scalar flash ring-KV + sliding-window reference verified across %zu cases "
           "(t in {2,5,33,300}, D in {64,128}, F32/F16, max_err=%.3e <= 5.0e-5)\n",
           ran, worst_err);
}

/* 9b. Tight ring-KV bounds gate + fallback reference check:
 *     Scalar flash builds a single workgroup DenseRangeIter spanning up to
 *     `sw + min(rows_per_wg, rows) - 1` keys. In-bounds small-t rings keep flash;
 *     when `sw == 0` or `sw + min(rows_per_wg, rows) - 1 > cap`, both prepare and
 *     encode must reject flash and fall back to `attention_prefill`. */
static void test_flash_prefill_ring_kv_tight_fallback(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    velri_backend_device *dev = nullptr;
    CHECK_OK(vt->open_device(0U, nullptr, 0U, &dev), "open vk 0 for tight ring fallback");
    velri_os_mutex_lock(dev->mtx);
    CHECK_OK(velri_vk_activate_locked(dev), "activate vk 0 for tight ring fallback");
    vk_buf *arg_buf = nullptr;
    CHECK_OK(velri_vk_alloc_arg_buf_locked(dev, 4096U, &arg_buf), "tight ring arg buf");
    velri_os_mutex_unlock(dev->mtx);

    /* Exact boundary check across D in {32, 64, 128, 256} (rows_per_wg in {4, 4, 2, 1})
     * and rows in {2, 3, 4} so both `rows < rows_per_wg` and `rows >= rows_per_wg` are checked. */
    const uint32_t bound_ds[4] = {32U, 64U, 128U, 256U};
    const uint32_t bound_rows[3] = {2U, 3U, 4U};
    const bool has_flash_f32 = (velri_vk_flash_pipe_id(dev, false) >= 0);
    for (size_t di = 0U; di < 4U; ++di) {
        const uint32_t d = bound_ds[di];
        const uint32_t cap = 64U;
        const uint32_t rwg = velri_vk_flash_rows_per_wg(d);
        for (size_t ri = 0U; ri < 3U; ++ri) {
            const uint32_t r = bound_rows[ri];
            const uint32_t span_rows = (r < rwg) ? r : rwg;
            const uint32_t max_sw = cap - (span_rows - 1U);
            const uint32_t sws[3] = {0U, max_sw, max_sw + 1U};
            const bool want[3] = {false, has_flash_f32, false};
            for (size_t si = 0U; si < 3U; ++si) {
                velri_resolved_region reg;
                memset(&reg, 0, sizeof(reg));
                reg.kind = VELRI_REGION_SDPA;
                reg.num_inputs = 3U;
                reg.num_outputs = 3U;
                reg.input_present[0] = true;
                reg.input_present[1] = true;
                reg.input_present[2] = true;
                reg.raw.kind = VELRI_REGION_SDPA;
                reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
                    .n_heads = 4U, .n_kv_heads = 2U, .head_dim_k = d, .head_dim_v = d,
                    .sliding_window = sws[si], .max_ctx = 256U, .causal = true, .ring_kv = true,
                };
                make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, r, (size_t)4U * d);
                make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, r, (size_t)2U * d);
                make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, r, (size_t)2U * d);
                make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, r, (size_t)4U * d);
                make_view_3d(&reg.outputs[1], 4U, VELRI_DTYPE_F32, cap, 2U, d);
                make_view_3d(&reg.outputs[2], 5U, VELRI_DTYPE_F32, cap, 2U, d);

                struct velri_prepared_op plan;
                CHECK_OK(velri_vk_resolve_region_pipes(dev, &reg, &plan),
                         "resolve tight ring bound");
                CHECK(plan.flash_prefill == want[si],
                      "ring_kv exact min(rows_per_wg, rows) bound mismatch");
                CHECK(velri_vk_flash_fits(&reg, r) == (sws[si] > 0U && sws[si] <= max_sw),
                      "velri_vk_flash_fits exact ring_kv bound mismatch");
            }
        }
    }

    static const struct {
        const char *label;
        uint32_t nh, nkvh, d, rows, sw, cache_cap, logical_max_ctx, kv_pos;
        bool use_prepare;
        bool expect_flash;
    } k_tight[] = {
        /* Valid velri_region_validate tight rings (sw + min(rows_per_wg, rows) - 1 == cap):
         * in bounds for scalar flash; go through full velri_vk_prepare_region + encode + submit. */
        {"d64_t3_cap64_sw62",  4U, 2U,  64U, 3U, 62U, 64U, 256U, 125U, true,  true},
        {"d64_t2_cap64_sw63",  4U, 2U,  64U, 2U, 63U, 64U, 256U, 125U, true,  true},
        /* Out-of-bounds direct-API rings (sw + min(rows_per_wg, rows) - 1 > cap, bypassing
         * velri_region_validate via velri_vk_resolve_region_pipes): D=64 cap=64 sw=63 kv_pos=125
         * t=4 would read past slot 63 on flash, and D=128 cap=64 sw=64 t=3 exceeds sw+1<=cap.
         * Both must select attention_prefill and match the FP64 reference cleanly. */
        {"d64_t4_cap64_sw63",  4U, 2U,  64U, 4U, 63U, 64U, 256U, 125U, false, false},
        {"d128_t3_cap64_sw64", 4U, 2U, 128U, 3U, 64U, 64U, 256U, 125U, false, false},
    };
    double worst_err = 0.0;
    size_t ran = 0U;

    for (int f16 = 0; f16 < 2; ++f16) {
        if (f16 && !(dev->caps_mask & VK_CAP_F16_KV)) continue;
        const velri_dtype kv_dt = f16 ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
        const size_t kv_es = f16 ? sizeof(uint16_t) : sizeof(float);
        const int fb_pid = f16 ? PIPE_ATTENTION_PREFILL_F16KV : PIPE_ATTENTION_PREFILL_F32;
        VkPipeline p_fb = velri_vk_get_pipe(dev, fb_pid);
        CHECK(p_fb != VK_NULL_HANDLE, "compile attention_prefill fallback pipe");
        const int flash_pid = velri_vk_flash_pipe_id(dev, f16 != 0);
        VkPipeline p_flash = (flash_pid >= 0) ? velri_vk_get_pipe(dev, flash_pid) : VK_NULL_HANDLE;

        for (size_t ci = 0U; ci < sizeof(k_tight) / sizeof(k_tight[0]); ++ci) {
            const uint32_t nh = k_tight[ci].nh, nkvh = k_tight[ci].nkvh;
            const uint32_t d = k_tight[ci].d, rows = k_tight[ci].rows;
            const uint32_t sw = k_tight[ci].sw, cap = k_tight[ci].cache_cap;
            const uint32_t lmax = k_tight[ci].logical_max_ctx, kv_pos = k_tight[ci].kv_pos;

            const size_t q_elems = (size_t)rows * nh * d;
            const size_t kvi_elems = (size_t)rows * nkvh * d;
            const size_t kvc_elems = (size_t)cap * nkvh * d;

            float *hq = (float *)malloc(q_elems * sizeof(float));
            float *hki = (float *)malloc(kvi_elems * sizeof(float));
            float *hvi = (float *)malloc(kvi_elems * sizeof(float));
            float *hki_ref = (float *)malloc(kvi_elems * sizeof(float));
            float *hvi_ref = (float *)malloc(kvi_elems * sizeof(float));
            float *hkc_ref = (float *)malloc(kvc_elems * sizeof(float));
            float *hvc_ref = (float *)malloc(kvc_elems * sizeof(float));
            void *hkc_dev = malloc(kvc_elems * kv_es);
            void *hvc_dev = malloc(kvc_elems * kv_es);
            float *ho = (float *)calloc(q_elems, sizeof(float));
            float *ho_ref = (float *)calloc(q_elems, sizeof(float));
            CHECK(hq && hki && hvi && hki_ref && hvi_ref && hkc_ref && hvc_ref &&
                      hkc_dev && hvc_dev && ho && ho_ref,
                  "tight ring host allocs");

            uint64_t rng = 0x7168745200000001ULL ^ ((uint64_t)d << 20U) ^
                           ((uint64_t)f16 << 16U) ^ (uint64_t)ci;
            for (size_t i = 0U; i < q_elems; ++i) hq[i] = rand_f32(&rng, 0.4f);
            for (size_t i = 0U; i < kvi_elems; ++i) {
                float kf = rand_f32(&rng, 0.4f), vf = rand_f32(&rng, 0.4f);
                hki[i] = kf;
                hvi[i] = vf;
                hki_ref[i] = f16 ? velri_f16_to_f32_scalar(velri_f32_to_f16_scalar(kf)) : kf;
                hvi_ref[i] = f16 ? velri_f16_to_f32_scalar(velri_f32_to_f16_scalar(vf)) : vf;
            }
            for (size_t i = 0U; i < kvc_elems; ++i) {
                float kf = rand_f32(&rng, 0.4f), vf = rand_f32(&rng, 0.4f);
                if (f16) {
                    uint16_t kh = velri_f32_to_f16_scalar(kf);
                    uint16_t vh = velri_f32_to_f16_scalar(vf);
                    ((uint16_t *)hkc_dev)[i] = kh;
                    ((uint16_t *)hvc_dev)[i] = vh;
                    hkc_ref[i] = velri_f16_to_f32_scalar(kh);
                    hvc_ref[i] = velri_f16_to_f32_scalar(vh);
                } else {
                    ((float *)hkc_dev)[i] = kf;
                    ((float *)hvc_dev)[i] = vf;
                    hkc_ref[i] = kf;
                    hvc_ref[i] = vf;
                }
            }

            ref_attention_ring_f32(rows, nh, nkvh, d, kv_pos, cap, sw, true, hq, hki_ref, hvi_ref,
                                   hkc_ref, hvc_ref, ho_ref);

            vk_test_buf bq = alloc_dev_buf(dev, q_elems * sizeof(float), hq);
            vk_test_buf bki = alloc_dev_buf(dev, kvi_elems * sizeof(float), hki);
            vk_test_buf bvi = alloc_dev_buf(dev, kvi_elems * sizeof(float), hvi);
            vk_test_buf bo = alloc_dev_buf(dev, q_elems * sizeof(float), nullptr);
            vk_test_buf bkc = alloc_dev_buf(dev, kvc_elems * kv_es, hkc_dev);
            vk_test_buf bvc = alloc_dev_buf(dev, kvc_elems * kv_es, hvc_dev);

            velri_resolved_region reg;
            memset(&reg, 0, sizeof(reg));
            reg.kind = VELRI_REGION_SDPA;
            reg.num_inputs = 3U;
            reg.num_outputs = 3U;
            reg.input_present[0] = true;
            reg.input_present[1] = true;
            reg.input_present[2] = true;
            reg.raw.kind = VELRI_REGION_SDPA;
            reg.raw.attr.sdpa = (typeof(reg.raw.attr.sdpa)){
                .n_heads = nh, .n_kv_heads = nkvh, .head_dim_k = d, .head_dim_v = d,
                .sliding_window = sw, .max_ctx = lmax, .causal = true, .ring_kv = true,
            };
            make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, rows, (size_t)nh * d);
            make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, rows, (size_t)nkvh * d);
            make_view_2d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, rows, (size_t)nkvh * d);
            make_view_2d(&reg.outputs[0], 3U, VELRI_DTYPE_F32, rows, (size_t)nh * d);
            make_view_3d(&reg.outputs[1], 4U, kv_dt, cap, nkvh, d);
            make_view_3d(&reg.outputs[2], 5U, kv_dt, cap, nkvh, d);

            velri_prepared_op *prep_owned = nullptr;
            struct velri_prepared_op plan_stack;
            struct velri_prepared_op *plan_ptr = nullptr;
            if (k_tight[ci].use_prepare) {
                CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep_owned), k_tight[ci].label);
                plan_ptr = prep_owned;
            } else {
                CHECK_OK(velri_vk_resolve_region_pipes(dev, &reg, &plan_stack), k_tight[ci].label);
                plan_ptr = &plan_stack;
            }
            const bool want_flash = k_tight[ci].expect_flash && (p_flash != VK_NULL_HANDLE);
            VkPipeline want_pipe = want_flash ? p_flash : p_fb;
            CHECK(plan_ptr->flash_prefill == want_flash,
                  "tight ring_kv flash_prefill expectation mismatch");
            CHECK(plan_ptr->stage2_prefill_pipe_id == fb_pid,
                  "tight ring_kv must keep attention_prefill fallback pipe");

            velri_buffer_binding ins[3] = {bind_tb(bq), bind_tb(bki), bind_tb(bvi)};
            velri_buffer_binding outs[3] = {bind_tb(bo), bind_tb(bkc), bind_tb(bvc)};
            velri_step_params sp = {
                .has_seq_len = true, .seq_len_override = rows,
                .has_kv_len = true, .kv_len_override = kv_pos,
            };
            velri_submit_item item = {
                .region = &reg, .prepared = plan_ptr, .inputs = ins, .num_inputs = 3U,
                .outputs = outs, .num_outputs = 3U, .params = &sp,
            };

            vk_arg_writer aw0 = {.buf = arg_buf, .cap = arg_buf->size};
            vk_arg_writer aw1 = {.buf = arg_buf, .cap = arg_buf->size};
            vk_encoded_dispatch enc_u[2], enc_c[2];
            uint32_t nu = 0U, nc = 0U;
            CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, 0ULL, false, false, 0ULL, 0U, &aw0,
                                           nullptr, nullptr, enc_u, 2U, &nu, nullptr),
                     "encode tight ring uncap");
            CHECK_OK(velri_vk_encode_batch(dev, &item, 1U, (uint64_t)arg_buf->bda, false, true,
                                           0ULL, 0U, &aw1, nullptr, nullptr, enc_c, 2U, &nc,
                                           nullptr),
                     "encode tight ring cap");
            CHECK(nu == 1U && nc == 1U && enc_u[0].stages[1].pipe == want_pipe &&
                      enc_c[0].stages[1].pipe == want_pipe,
                  "tight ring_kv must select expected prefill pipeline in both modes");

            if (!k_tight[ci].expect_flash) {
                /* Confirm dispatch-time gate independently rejects flash even if plan.flash_prefill
                 * were forced true (prepare and encode share the same bounds check). */
                struct velri_prepared_op forced = *plan_ptr;
                forced.flash_prefill = true;
                velri_submit_item forced_item = item;
                forced_item.prepared = &forced;
                vk_arg_writer aw2 = {.buf = arg_buf, .cap = arg_buf->size};
                uint32_t nf = 0U;
                CHECK_OK(velri_vk_encode_batch(dev, &forced_item, 1U, 0ULL, false, false, 0ULL, 0U,
                                               &aw2, nullptr, nullptr, enc_u, 2U, &nf, nullptr),
                         "encode tight ring forced");
                CHECK(nf == 1U && enc_u[0].stages[1].pipe == p_fb,
                      "dispatch-time gate must independently reject out-of-bounds ring_kv flash");
            }

            velri_completion *comp = nullptr;
            CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &comp), "submit tight ring");
            CHECK_OK(velri_vk_wait(dev, comp), "wait tight ring");
            velri_vk_destroy_completion(dev, comp);

            velri_buffer_binding ob = bind_tb(bo);
            CHECK_OK(velri_vk_copy_to_ram(dev, ho, &ob, q_elems * sizeof(float)), "read tight ring");

            const double tol = 5e-5;
            double err = velri_test_max_abs_diff_2d(VELRI_DTYPE_F32, ho_ref, ho, rows,
                                                    (size_t)nh * d, (size_t)nh * d);
            if (!(err <= tol)) {
                fprintf(stderr, "FAIL [tight_ring %s D=%u %s]: max_abs_diff=%.3e > %.3e\n",
                        k_tight[ci].label, d, f16 ? "F16" : "F32", err, tol);
                exit(1);
            }
            if (err > worst_err) worst_err = err;
            ran++;

            if (prep_owned) velri_vk_destroy_prepared_op(dev, prep_owned);
            velri_vk_free(dev, bvc.h); velri_vk_free(dev, bkc.h);
            velri_vk_free(dev, bo.h); velri_vk_free(dev, bvi.h);
            velri_vk_free(dev, bki.h); velri_vk_free(dev, bq.h);
            free(ho_ref); free(ho); free(hvc_dev); free(hkc_dev);
            free(hvc_ref); free(hkc_ref); free(hvi_ref); free(hki_ref);
            free(hvi); free(hki); free(hq);
        }
    }

    velri_os_mutex_lock(dev->mtx);
    velri_vk_free_buf_locked(dev, arg_buf);
    velri_os_mutex_unlock(dev->mtx);
    vt->close_device(dev);
    printf("  [PASS] vulkan_splitkv: tight ring-KV exact bounds gate (in-bounds flash + OOB fallback) verified across %zu cases "
           "(max_err=%.3e <= 5.0e-5)\n",
           ran, worst_err);
}

static void test_two_stage_quant_region_lowering(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t ndevs = 0U;
    CHECK_OK(vt->enumerate_devices(&ndevs), "vk enum for 2-stage quant regions");

    uint32_t tested_devs = 0U;
    uint32_t non_wave32_devs = 0U;
    uint64_t rng = 0x51A92026ULL;

    for (uint32_t di = 0U; di < ndevs; ++di) {
        velri_backend_device *dev = nullptr;
        CHECK_OK(vt->open_device(di, nullptr, 0U, &dev), "open vk dev");
        if ((dev->caps_mask & VK_CAP_F16_I8) == 0U) {
            vt->close_device(dev);
            continue;
        }
        velri_os_mutex_lock(dev->mtx);
        velri_status ast = velri_vk_activate_locked(dev);
        velri_os_mutex_unlock(dev->mtx);
        CHECK_OK(ast, "activate vk dev");
        tested_devs++;
        const bool is_w32 = (dev->subgroup_size == 32U);
        if (!is_w32) {
            non_wave32_devs++;
        }

        /* 1. ADD_RMSNORM(quant=true): aligned weighted, odd dim weighted, aligned weightless. */
        const struct {
            uint32_t rows, dim;
            bool has_w, unit_off;
        } ar_cases[] = {
            {3U, 64U, true,  false},
            {3U, 37U, true,  true},
            {3U, 64U, false, false},
        };
        for (size_t ci = 0U; ci < sizeof(ar_cases) / sizeof(ar_cases[0]); ++ci) {
            const uint32_t rows = ar_cases[ci].rows, dim = ar_cases[ci].dim;
            const bool has_w = ar_cases[ci].has_w;
            const size_t n = (size_t)rows * (size_t)dim;
            float *hr = (float *)calloc(n, sizeof(float));
            float *hd = (float *)calloc(n, sizeof(float));
            float *hw = (float *)calloc(dim, sizeof(float));
            float *got_r = (float *)calloc(n, sizeof(float));
            float *got_n = (float *)calloc(n, sizeof(float));
            int8_t *got_q = (int8_t *)calloc(n, 1U);
            float *got_s = (float *)calloc(rows, sizeof(float));
            float *ref_r = (float *)calloc(n, sizeof(float));
            float *ref_n = (float *)calloc(n, sizeof(float));
            int8_t *ref_q = (int8_t *)calloc(n, 1U);
            float *ref_s = (float *)calloc(rows, sizeof(float));
            for (size_t i = 0U; i < n; ++i) {
                hr[i] = rand_f32(&rng, 1.5f);
                hd[i] = rand_f32(&rng, 0.7f);
                ref_r[i] = hr[i] + hd[i];
            }
            for (uint32_t i = 0U; i < dim; ++i) hw[i] = rand_f32(&rng, 0.8f);
            ref_rmsnorm(VELRI_DTYPE_F32, VELRI_DTYPE_F32, rows, dim, 1e-5f, ar_cases[ci].unit_off,
                        ref_r, dim, has_w ? hw : nullptr, ref_n, dim);
            ref_quantize_row_f32_i8(rows, dim, ref_n, dim, ref_q, dim, ref_s);

            vk_test_buf b_res = alloc_dev_buf(dev, n * sizeof(float), hr);
            vk_test_buf b_del = alloc_dev_buf(dev, n * sizeof(float), hd);
            vk_test_buf b_w = alloc_dev_buf(dev, (size_t)dim * sizeof(float), has_w ? hw : nullptr);
            vk_test_buf b_norm = alloc_dev_buf(dev, n * sizeof(float), nullptr);
            vk_test_buf b_q = alloc_dev_buf(dev, n, nullptr);
            vk_test_buf b_s = alloc_dev_buf(dev, (size_t)rows * sizeof(float), nullptr);

            velri_resolved_region reg = {0};
            reg.kind = VELRI_REGION_ADD_RMSNORM;
            reg.num_inputs = has_w ? 3U : 2U;
            reg.input_present[0] = true;
            reg.input_present[1] = true;
            reg.input_present[2] = has_w;
            reg.num_outputs = 4U;
            reg.raw.attr.add_rmsnorm.eps = 1e-5f;
            reg.raw.attr.add_rmsnorm.unit_offset = ar_cases[ci].unit_off;
            reg.raw.attr.add_rmsnorm.quantize_out = true;
            make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, rows, dim);
            make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, rows, dim);
            if (has_w) make_view_1d(&reg.inputs[2], 2U, VELRI_DTYPE_F32, dim);
            make_view_2d(&reg.outputs[0], 0U, VELRI_DTYPE_F32, rows, dim);
            make_view_2d(&reg.outputs[1], 3U, VELRI_DTYPE_F32, rows, dim);
            make_view_2d(&reg.outputs[2], 4U, VELRI_DTYPE_I8, rows, dim);
            make_view_1d(&reg.outputs[3], 5U, VELRI_DTYPE_F32, rows);

            CHECK_OK(velri_vk_query_region(dev, &reg), "query ADD_RMSNORM(quant)");
            velri_prepared_op *prep = nullptr;
            CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), "prepare ADD_RMSNORM(quant)");
            const bool expect_1stage = is_w32 && has_w && ((dim & 3U) == 0U);
            if (expect_1stage) {
                CHECK(prep->pipe_id == PIPE_ADD_RMS_QUANT && prep->stage2_quant_pipe_id == -1,
                      "Wave32 eligible ADD_RMSNORM(quant) uses 1-stage fused pipe");
            } else {
                CHECK(prep->pipe_id == PIPE_FUSED_ADD_RMSNORM_F32 &&
                          prep->stage2_quant_pipe_id == PIPE_QUANTIZE_ROW_F32_I8,
                      "non-Wave32/odd/weightless ADD_RMSNORM(quant) lowers to 2 stages");
            }

            velri_buffer_binding in_b[3] = {bind_tb(b_res), bind_tb(b_del), bind_tb(b_w)};
            velri_buffer_binding out_b[4] = {
                bind_tb(b_res), bind_tb(b_norm), bind_tb(b_q), bind_tb(b_s)};
            CHECK_OK(velri_vk_copy_from_ram(dev, &in_b[0], hr, n * sizeof(float)), "up hr");
            CHECK_OK(velri_vk_copy_from_ram(dev, &in_b[1], hd, n * sizeof(float)), "up hd");
            if (has_w) {
                CHECK_OK(velri_vk_copy_from_ram(dev, &in_b[2], hw, (size_t)dim * sizeof(float)),
                         "up hw");
            }
            velri_submit_item item = {
                .region = &reg, .prepared = prep,
                .inputs = in_b, .num_inputs = reg.num_inputs,
                .outputs = out_b, .num_outputs = 4U,
            };
            velri_completion *comp = nullptr;
            CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &comp), "run ADD_RMSNORM(quant)");
            if (comp) {
                CHECK_OK(velri_vk_wait(dev, comp), "wait ADD_RMSNORM(quant)");
                velri_vk_destroy_completion(dev, comp);
            }
            CHECK_OK(velri_vk_copy_to_ram(dev, got_r, &out_b[0], n * sizeof(float)), "dl r");
            CHECK_OK(velri_vk_copy_to_ram(dev, got_n, &out_b[1], n * sizeof(float)), "dl n");
            CHECK_OK(velri_vk_copy_to_ram(dev, got_q, &out_b[2], n), "dl q");
            CHECK_OK(velri_vk_copy_to_ram(dev, got_s, &out_b[3], (size_t)rows * sizeof(float)),
                     "dl s");
            for (size_t i = 0U; i < n; ++i) {
                CHECK(fabsf(got_r[i] - ref_r[i]) < 1e-4f, "2-stage ADD_RMSNORM residual parity");
                CHECK(fabsf(got_n[i] - ref_n[i]) < 2e-4f * (1.0f + fabsf(ref_n[i])),
                      "2-stage ADD_RMSNORM norm parity");
                CHECK(abs((int)got_q[i] - (int)ref_q[i]) <= 1, "2-stage ADD_RMSNORM i8 parity");
            }
            for (uint32_t r = 0U; r < rows; ++r) {
                CHECK(fabsf(got_s[r] - ref_s[r]) < 1e-4f * (1.0f + fabsf(ref_s[r])),
                      "2-stage ADD_RMSNORM scale parity");
            }

            velri_vk_destroy_prepared_op(dev, prep);
            velri_vk_free(dev, b_s.h); velri_vk_free(dev, b_q.h); velri_vk_free(dev, b_norm.h);
            velri_vk_free(dev, b_w.h); velri_vk_free(dev, b_del.h); velri_vk_free(dev, b_res.h);
            free(hr); free(hd); free(hw); free(got_r); free(got_n); free(got_q); free(got_s);
            free(ref_r); free(ref_n); free(ref_q); free(ref_s);
        }

        /* 2. GATED_ACT(quant=true): SiLU aligned, GeLU aligned, SiLU odd dim. */
        const struct {
            uint32_t rows, dim;
            velri_act_kind ak;
            float clamp;
        } ga_cases[] = {
            {3U, 64U, VELRI_ACT_SILU,      1.5f},
            {3U, 64U, VELRI_ACT_GELU_TANH, 0.0f},
            {3U, 37U, VELRI_ACT_SILU,      1.5f},
        };
        for (size_t ci = 0U; ci < sizeof(ga_cases) / sizeof(ga_cases[0]); ++ci) {
            const uint32_t rows = ga_cases[ci].rows, dim = ga_cases[ci].dim;
            const size_t n = (size_t)rows * (size_t)dim;
            float *hg = (float *)calloc(n, sizeof(float));
            float *hu = (float *)calloc(n, sizeof(float));
            float *got_y = (float *)calloc(n, sizeof(float));
            int8_t *got_q = (int8_t *)calloc(n, 1U);
            float *got_s = (float *)calloc(rows, sizeof(float));
            float *ref_y = (float *)calloc(n, sizeof(float));
            int8_t *ref_q = (int8_t *)calloc(n, 1U);
            float *ref_s = (float *)calloc(rows, sizeof(float));
            for (size_t i = 0U; i < n; ++i) {
                hg[i] = rand_f32(&rng, 2.5f);
                hu[i] = rand_f32(&rng, 2.5f);
                float g = hg[i], u = hu[i];
                if (ga_cases[ci].clamp > 0.0f) {
                    if (g > ga_cases[ci].clamp) g = ga_cases[ci].clamp;
                    if (g < -ga_cases[ci].clamp) g = -ga_cases[ci].clamp;
                    if (u > ga_cases[ci].clamp) u = ga_cases[ci].clamp;
                    if (u < -ga_cases[ci].clamp) u = -ga_cases[ci].clamp;
                }
                float a = 0.0f;
                if (ga_cases[ci].ak == VELRI_ACT_SILU) {
                    a = g / (1.0f + expf(-g));
                } else {
                    float c = 0.7978845608f * (g + 0.044715f * g * g * g);
                    a = 0.5f * g * (1.0f + tanhf(c));
                }
                ref_y[i] = a * u;
            }
            ref_quantize_row_f32_i8(rows, dim, ref_y, dim, ref_q, dim, ref_s);

            vk_test_buf b_g = alloc_dev_buf(dev, n * sizeof(float), hg);
            vk_test_buf b_u = alloc_dev_buf(dev, n * sizeof(float), hu);
            vk_test_buf b_q = alloc_dev_buf(dev, n, nullptr);
            vk_test_buf b_s = alloc_dev_buf(dev, (size_t)rows * sizeof(float), nullptr);

            velri_resolved_region reg = {0};
            reg.kind = VELRI_REGION_GATED_ACT;
            reg.num_inputs = 2U;
            reg.input_present[0] = true;
            reg.input_present[1] = true;
            reg.num_outputs = 3U;
            reg.raw.attr.gated_act.act_kind = ga_cases[ci].ak;
            reg.raw.attr.gated_act.clamp_limit = ga_cases[ci].clamp;
            reg.raw.attr.gated_act.quantize_out = true;
            make_view_2d(&reg.inputs[0], 0U, VELRI_DTYPE_F32, rows, dim);
            make_view_2d(&reg.inputs[1], 1U, VELRI_DTYPE_F32, rows, dim);
            make_view_2d(&reg.outputs[0], 0U, VELRI_DTYPE_F32, rows, dim); /* in-place on gate */
            make_view_2d(&reg.outputs[1], 2U, VELRI_DTYPE_I8, rows, dim);
            make_view_1d(&reg.outputs[2], 3U, VELRI_DTYPE_F32, rows);

            CHECK_OK(velri_vk_query_region(dev, &reg), "query GATED_ACT(quant)");
            velri_prepared_op *prep = nullptr;
            CHECK_OK(velri_vk_prepare_region(dev, &reg, &prep), "prepare GATED_ACT(quant)");
            const bool expect_1stage = is_w32 && ((dim & 3U) == 0U);
            const int exp_f32_pipe = (ga_cases[ci].ak == VELRI_ACT_GELU_TANH)
                                         ? PIPE_GATED_GELU_F32
                                         : PIPE_GATED_SILU_F32;
            if (expect_1stage) {
                CHECK(prep->pipe_id == PIPE_GATED_SILU_QUANT && prep->stage2_quant_pipe_id == -1,
                      "Wave32 eligible GATED_ACT(quant) uses 1-stage fused pipe");
            } else {
                CHECK(prep->pipe_id == exp_f32_pipe &&
                          prep->stage2_quant_pipe_id == PIPE_QUANTIZE_ROW_F32_I8,
                      "non-Wave32/odd GATED_ACT(quant) lowers to 2 stages");
            }

            velri_buffer_binding in_b[2] = {bind_tb(b_g), bind_tb(b_u)};
            velri_buffer_binding out_b[3] = {bind_tb(b_g), bind_tb(b_q), bind_tb(b_s)};
            CHECK_OK(velri_vk_copy_from_ram(dev, &in_b[0], hg, n * sizeof(float)), "up hg");
            CHECK_OK(velri_vk_copy_from_ram(dev, &in_b[1], hu, n * sizeof(float)), "up hu");
            velri_submit_item item = {
                .region = &reg, .prepared = prep,
                .inputs = in_b, .num_inputs = 2U,
                .outputs = out_b, .num_outputs = 3U,
            };
            velri_completion *comp = nullptr;
            CHECK_OK(velri_vk_submit_batch(dev, &item, 1U, &comp), "run GATED_ACT(quant)");
            if (comp) {
                CHECK_OK(velri_vk_wait(dev, comp), "wait GATED_ACT(quant)");
                velri_vk_destroy_completion(dev, comp);
            }
            CHECK_OK(velri_vk_copy_to_ram(dev, got_y, &out_b[0], n * sizeof(float)), "dl y");
            CHECK_OK(velri_vk_copy_to_ram(dev, got_q, &out_b[1], n), "dl q");
            CHECK_OK(velri_vk_copy_to_ram(dev, got_s, &out_b[2], (size_t)rows * sizeof(float)),
                     "dl s");
            for (size_t i = 0U; i < n; ++i) {
                CHECK(fabsf(got_y[i] - ref_y[i]) < 2e-4f * (1.0f + fabsf(ref_y[i])),
                      "2-stage GATED_ACT y parity");
                CHECK(abs((int)got_q[i] - (int)ref_q[i]) <= 1, "2-stage GATED_ACT i8 parity");
            }
            for (uint32_t r = 0U; r < rows; ++r) {
                CHECK(fabsf(got_s[r] - ref_s[r]) < 1e-4f * (1.0f + fabsf(ref_s[r])),
                      "2-stage GATED_ACT scale parity");
            }

            velri_vk_destroy_prepared_op(dev, prep);
            velri_vk_free(dev, b_s.h); velri_vk_free(dev, b_q.h);
            velri_vk_free(dev, b_u.h); velri_vk_free(dev, b_g.h);
            free(hg); free(hu); free(got_y); free(got_q); free(got_s);
            free(ref_y); free(ref_q); free(ref_s);
        }

        vt->close_device(dev);
    }
    CHECK(tested_devs >= 1U, "at least one Vulkan device tested for 2-stage quant regions");
    printf("  [PASS] vulkan_splitkv: ADD_RMSNORM(quant) & GATED_ACT(quant) 1-stage/2-stage lowering "
           "verified across %u Vulkan device(s) (%u non-Wave32)\n",
           tested_devs, non_wave32_devs);
}

int main(int argc, char **argv) {
    uint32_t dev_idx = 0U;
    uint32_t flash_sg = 0U;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--flash-sg") == 0 && i + 1 < argc) {
            flash_sg = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            dev_idx = (uint32_t)strtoul(argv[++i], nullptr, 10);
        } else {
            fprintf(stderr, "usage: %s [--device N] [--flash-sg 16|32|64]\n", argv[0]);
            return 2;
        }
    }
    if (flash_sg != 0U) {
        return test_flash_prefill_forced_sg(dev_idx, flash_sg);
    }

    printf("=== Vulkan Split-KV Capture vs Uncaptured Parity Suite ===\n");
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t count = 0U;
    CHECK_OK(vt->enumerate_devices(&count), "vk enumerate");
    if (count == 0U) {
        printf("  [SKIP] vulkan_splitkv (no Vulkan 1.3 GPU available at runtime).\n");
        return 77;
    }

    test_flash_sg_selection_policy();
    test_prefill_kernel_selection_and_capture_parity();
    test_flash_prefill_ring_kv_reference();
    test_flash_prefill_ring_kv_tight_fallback();
    test_gpu_indirect_setup_matches_cpu_policy();
    test_reference_splitkv_cases_actually_split();
    test_captured_vs_uncaptured_grouped_f16_decode();
    test_fast_w8_captured_vs_uncaptured_parity();
    test_fast_w8_public_slot_parity();
    test_two_stage_quant_region_lowering();
    test_first_run_zero_allocs_uncaptured_argmax_and_large_batch();
    return 0;
}
