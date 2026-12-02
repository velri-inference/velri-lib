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

/* 1. White-box GPU vs CPU assertion: dispatch the real `vk_sdpa_indirect_setup` shader across
 *    a matrix of shapes (including the Vulkan#1 reproducer: n_heads=32, GQA=4, d=128,
 *    target_wgs=140, kv=2048) and assert `gpu_sp == velri_vk_choose_split_kv(&pol, eff_kv)`. */
static void test_gpu_indirect_setup_matches_cpu_policy(void) {
    const velri_backend_vtable *vt = velri_backend_vulkan_vtable();
    uint32_t count = 0U;
    CHECK_OK(vt->enumerate_devices(&count), "vk enumerate");
    if (count == 0U) {
        printf("  [SKIP] vulkan_splitkv (no Vulkan 1.3 GPU available at runtime).\n");
        return;
    }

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
        {"fast-w8-gqa2-kv2048",
         {.n_heads = 32U, .n_kv_heads = 4U, .d_v = 64U, .min_len = 1025U,
          .split_limit = 16U, .group_heads = 2U, .target_wgs = 140U, .keys_per_split = 64U,
          .max_splits_cap = 16U},
         4096U, 0U, 2047U},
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

static void test_captured_vs_uncaptured_grouped_f16_decode(void) {
    const char *vk_only[1] = {"vulkan"};
    velri_context_config cfg = {.enabled_backends = vk_only, .num_enabled_backends = 1U};
    velri_context *ctx = nullptr;
    CHECK_OK(velri_context_create(&cfg, &ctx), "vk ctx");
    velri_device_id vk_dev = 0U;
    if (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) != VELRI_OK) {
        velri_context_destroy(ctx);
        return;
    }

    enum { NH = 32, NKVH = 8, D = 128, MAX_CTX = 2048 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "graph");
    velri_manifest man;
    velri_manifest_init(&man);
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, &man, vk_dev, vk_dev, nullptr, nullptr, &b), "builder");

    const size_t dq[2] = {1U, (size_t)NH * D};
    const size_t dkv_in[2] = {1U, (size_t)NKVH * D};
    const size_t dkv_c[3] = {MAX_CTX, NKVH, D};
    velri_tensor q = velri_b_input(b, VELRI_DTYPE_F32, 2U, dq);
    velri_tensor ki = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor vi = velri_b_input(b, VELRI_DTYPE_F32, 2U, dkv_in);
    velri_tensor kc = velri_b_state(b, "k_cache", VELRI_DTYPE_F16, 3U, dkv_c);
    velri_tensor vc = velri_b_state(b, "v_cache", VELRI_DTYPE_F16, 3U, dkv_c);
    const velri_attention_core_spec spec = {
        .n_heads = NH, .n_kv_heads = NKVH, .head_dim_k = D, .head_dim_v = D, .causal = true,
    };
    velri_tensor attn_out = velri_block_attention_core(b, q, ki, vi, kc, vc, &spec);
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
    for (size_t i = 0U; i < q_elems; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hq[i] = ((float)(int32_t)(rng >> 40U) / 8388608.0f) * 0.25f;
    }
    for (size_t i = 0U; i < kv_in_elems; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hki[i] = ((float)(int32_t)(rng >> 40U) / 8388608.0f) * 0.25f;
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hvi[i] = ((float)(int32_t)(rng >> 40U) / 8388608.0f) * 0.25f;
    }
    for (size_t i = 0U; i < kv_cache_elems; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hkc[i] = f32_to_f16_simple(((float)(int32_t)(rng >> 40U) / 8388608.0f) * 0.25f);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        hvc[i] = f32_to_f16_simple(((float)(int32_t)(rng >> 40U) / 8388608.0f) * 0.25f);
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
    velri_manifest_destroy(&man);
    velri_graph_destroy(g);
    velri_context_destroy(ctx);
    printf("  [PASS] vulkan_splitkv: bit-exact captured vs uncaptured grouped F16KV decode parity (kv=512,1024,2048)\n");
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
    if (velri_context_find_device(ctx, "vulkan", 0U, &vk_dev) != VELRI_OK) {
        velri_context_destroy(ctx);
        return;
    }

    enum { N_OPS = 300, LEN = 256, N_SLOTS = 8 };
    velri_graph *g = nullptr;
    CHECK_OK(velri_graph_create(&g), "300-op graph");
    velri_manifest man;
    velri_manifest_init(&man);
    velri_builder *b = nullptr;
    CHECK_OK(velri_b_create(g, &man, vk_dev, vk_dev, nullptr, nullptr, &b), "builder");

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
    velri_manifest_destroy(&man);
    velri_graph_destroy(g);
    velri_context_destroy(ctx);
    printf("  [PASS] vulkan_splitkv: first-run 0 hot-path allocs across 8 concurrent uncaptured 300-op + argmax slots\n");
}

int main(void) {
    printf("=== Vulkan Split-KV Capture vs Uncaptured Parity Suite ===\n");
    test_gpu_indirect_setup_matches_cpu_policy();
    test_captured_vs_uncaptured_grouped_f16_decode();
    test_first_run_zero_allocs_uncaptured_argmax_and_large_batch();
    return 0;
}
