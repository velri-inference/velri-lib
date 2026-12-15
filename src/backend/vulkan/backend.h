#ifndef VELRI_BACKEND_VULKAN_H
#define VELRI_BACKEND_VULKAN_H

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include "../../math/math_constants.h"
#include "os.h"
#include "velri_lib/backend_util.h"
#include "velri_lib/backend_vulkan_ext.h"
#include "velri_vk_pipelines.h"
#include "vk_constants.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

/*
 * Internal shared types, ABI push-constant & host-BDA slab layouts, named tuning/hardware
 * constants, and cross-TU interfaces for the built-in Vulkan 1.3 Compute Backend.
 */

enum {
    VK_CMD_RING_SIZE              = 8U,
    VK_SPLITK_POOL_SIZE           = 4U,
    VK_MAPPED_IO_MAX_BYTES        = 256U * 1024U,       /* Keep BAR allocation small on non-ReBAR GPUs. */
    VK_MAPPED_IO_REBAR_MAX_BYTES  = 16U * 1024U * 1024U,/* Cap ReBAR IO arena at 16 MiB (min with BAR/32). */
    VK_MAPPED_IO_REBAR_MIN_BAR_BYTES = 256U * 1024U * 1024U, /* BAR heap must exceed 256 MiB for ReBAR. */
    VK_READBACK_MAX_BYTES         = 4U * 1024U * 1024U, /* Covers 262k-vocab F32 logits (~1 MiB). */
    VK_STAGE_MAX_BYTES            = 4U * 1024U * 1024U,
    VK_UPLOAD_RING_SLOTS          = 8U,
    VK_UPLOAD_SLOT_MAX_BYTES      = 8U * 1024U * 1024U,
    VK_UPLOAD_UMA_SLOT_BYTES      = 4U * 1024U * 1024U,
    VK_UPLOAD_PREWARM_MIN_BYTES   = 4U * 1024U * 1024U,
    VK_UPLOAD_PACK_ALIGN          = 64U,
    VK_PIPE_CACHE_MAX_BYTES       = 64U * 1024U * 1024U,
    VK_MAX_PC_BYTES               = 128U,
    VK_MAX_DISPATCH_STAGES        = 6U,
    VK_MIN_BUF_ALIGN_BYTES        = 16U,
    VK_ATTN_FAST_HEAD_DIM         = VELRI_MATH_ATTN_FAST_HEAD_DIM,
    VK_DEFAULT_TARGET_WGS         = 140U,
    VK_SHORT_GEMM_TARGET_WGS      = 512U,
    VK_MIXED_GEMM_MIN_ROWS        = 64U,
    VK_GEMV_WG_SIZE               = 128U,
    VK_ROW_WG_SIZE                = 256U,
    VK_SPLITKV_MIN_KV_LEN         = 256U,
    VK_SPLITKV_TILE_MIN_KV_LEN    = 128U,
    VK_SPLITKV_SLICED_MIN_KV_LEN  = 257U,
    VK_SPLITKV_SLICED_GQA_MIN_KV_LEN = 512U,
    VK_SPLITKV_MAX_SPLITS         = 64U,
    VK_SDPA_INDIRECT_SPLIT_BYTES  = VELRI_VK_SDPA_IND_SPLIT_UINTS * 4U,
    VK_SDPA_INDIRECT_REDUCE_BYTES = VELRI_VK_SDPA_IND_REDUCE_UINTS * 4U,
    VK_SDPA_INDIRECT_SINGLE_BYTES = VELRI_VK_SDPA_IND_SINGLE_UINTS * 4U,
    VK_SDPA_INDIRECT_ENTRY_UINTS  = VELRI_VK_SDPA_IND_ENTRY_UINTS,
    VK_SDPA_INDIRECT_ENTRY_BYTES  = VELRI_VK_SDPA_IND_ENTRY_UINTS * 4U,
    VK_ARGMAX_MAX_STAGE0_WGS      = 256U,
    VK_ARG_BUF_INIT_BYTES         = 64U * 1024U,
    VK_STEP_SLAB_SLOTS            = 1024U, /* 64 KiB shared host-BDA slab = 1024 captured batches */
    VK_ENC_SCRATCH_INIT_CAP       = 1024U,
    VK_ENC_SCRATCH_MAX_PREPARE_CAP = 32768U,
    VK_SUBALLOC_DEV_BLOCK_BYTES   = 32U * 1024U * 1024U,
    VK_SUBALLOC_HOST_BLOCK_BYTES  = 8U * 1024U * 1024U,
    VK_SUBALLOC_BAR_BLOCK_BYTES   = 4U * 1024U * 1024U
};

static inline bool vk_attn_is_wide(uint32_t dk, uint32_t dv) {
    return dk > VK_ATTN_FAST_HEAD_DIM || dv > VK_ATTN_FAST_HEAD_DIM;
}
#ifndef VK_FLASH_PREFILL_MIN_ROWS
#define VK_FLASH_PREFILL_MIN_ROWS 2U
#endif
static_assert(VK_FLASH_PREFILL_MIN_ROWS >= 2U, "flash prefill threshold must be >= 2");

#define VK_SPLITK_MAX_BYTES (48ULL * 1024ULL * 1024ULL)

/* Dynamic step-parameter uniform buffer read by persistent captured T=1 decode graphs. */
typedef struct {
    uint32_t seq_len;
    uint32_t pos_offset;
    uint32_t kv_pos;
    uint32_t pad[13];
} vk_gpu_step_params;
static_assert(sizeof(vk_gpu_step_params) == 64, "vk_gpu_step_params size mismatch");

/* ---- Capability Bitmask & Generated Single-Source Pipeline Enum ---- */

enum {
    VK_CAP_NONE          = 0U,
    VK_CAP_INT16         = 1U << 0,
    VK_CAP_F16_I8        = 1U << 1,
    VK_CAP_INT_DOT       = 1U << 2,
    VK_CAP_CM_F16        = 1U << 3,
    VK_CAP_CM_BF16       = 1U << 4,
    VK_CAP_CM_I8         = 1U << 5,
    VK_CAP_F16_KV        = 1U << 6,
    VK_CAP_SHARED_32K    = 1U << 7,
    VK_CAP_SHARED_48K    = 1U << 8,
    VK_CAP_SUBGROUP_VOTE = 1U << 9
};

enum {
#define VK_PIPE_ENUM(NAME, SPV, CAPS, REQ_SG) PIPE_##NAME,
    VK_PIPELINES(VK_PIPE_ENUM)
#undef VK_PIPE_ENUM
    PIPE_COUNT
};

/* ---- X-Macro Vulkan Loader Tables ---- */

#define VK_INST_FUNCS(X)                             \
    X(vkDestroyInstance)                             \
    X(vkEnumeratePhysicalDevices)                    \
    X(vkGetPhysicalDeviceProperties2)                \
    X(vkGetPhysicalDeviceFeatures2)                  \
    X(vkGetPhysicalDeviceMemoryProperties)           \
    X(vkGetPhysicalDeviceQueueFamilyProperties)      \
    X(vkEnumerateDeviceExtensionProperties)          \
    X(vkCreateDevice)                                \
    X(vkGetDeviceProcAddr)

#define VK_DEV_FUNCS(X)                              \
    X(vkDestroyDevice)                               \
    X(vkGetDeviceQueue)                              \
    X(vkCreateCommandPool)                           \
    X(vkDestroyCommandPool)                          \
    X(vkAllocateCommandBuffers)                      \
    X(vkResetCommandBuffer)                          \
    X(vkBeginCommandBuffer)                          \
    X(vkEndCommandBuffer)                            \
    X(vkQueueWaitIdle)                               \
    X(vkCreateFence)                                 \
    X(vkDestroyFence)                                \
    X(vkWaitForFences)                               \
    X(vkGetFenceStatus)                              \
    X(vkResetFences)                                 \
    X(vkCreateSemaphore)                             \
    X(vkDestroySemaphore)                            \
    X(vkWaitSemaphores)                              \
    X(vkQueueSubmit2)                                \
    X(vkCreateBuffer)                                \
    X(vkDestroyBuffer)                               \
    X(vkGetBufferMemoryRequirements)                 \
    X(vkAllocateMemory)                              \
    X(vkFreeMemory)                                  \
    X(vkBindBufferMemory)                            \
    X(vkMapMemory)                                   \
    X(vkUnmapMemory)                                 \
    X(vkGetBufferDeviceAddress)                      \
    X(vkCreateShaderModule)                          \
    X(vkDestroyShaderModule)                         \
    X(vkCreatePipelineLayout)                        \
    X(vkDestroyPipelineLayout)                       \
    X(vkCreatePipelineCache)                         \
    X(vkDestroyPipelineCache)                        \
    X(vkGetPipelineCacheData)                        \
    X(vkCreateComputePipelines)                      \
    X(vkDestroyPipeline)                             \
    X(vkCmdBindPipeline)                             \
    X(vkCmdPushConstants)                            \
    X(vkCmdDispatch)                                 \
    X(vkCmdDispatchIndirect)                         \
    X(vkCmdPipelineBarrier)                          \
    X(vkCmdCopyBuffer)                               \
    X(vkCmdFillBuffer)

typedef struct {
    velri_os_lib *dl;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
    PFN_vkCreateInstance vkCreateInstance;
#define DECL_INST_FIELD(NAME) PFN_##NAME NAME;
    VK_INST_FUNCS(DECL_INST_FIELD)
#undef DECL_INST_FIELD
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    VkInstance instance;
} vk_inst_loader;

typedef struct {
    size_t offset;
    size_t size;
} vk_block_span;

typedef struct vk_mem_block {
    VkDeviceMemory memory;
    uint32_t mem_type;
    bool has_bda;
    bool is_host_visible;
    size_t size;
    void *host_map;
    vk_block_span *free_spans;
    uint32_t num_free;
    uint32_t cap_free;
    uint32_t live_allocs;
    bool low_priority;
    struct vk_mem_block *next;
} vk_mem_block;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceAddress bda;
    size_t size;
    void *host_map;        /* Persistent host mapping for writable IO, UMA, or UVA shared host. */
    vk_mem_block *sub_block;
    size_t sub_offset;
    size_t sub_size;
    uint64_t last_upload_timeline; /* Target xfer_timeline of last async upload referencing this buffer (0 = none). */
    bool is_shared_host;   /* True => HOST_VISIBLE | HOST_COHERENT (+ CACHED) BDA shared with CPU. */
    bool is_imported_host; /* True => imported via VK_EXT_external_memory_host (skip vkUnmapMemory). */
} vk_buf;

typedef struct {
    vk_buf *buf;
    size_t used;
    size_t cap;
    bool failed;
} vk_arg_writer;

typedef struct vk_step_slab {
    vk_buf *buf;
    uint64_t used_mask[VK_STEP_SLAB_SLOTS / 64U];
    struct vk_step_slab *next;
} vk_step_slab;

typedef enum {
    VK_SPLITK_NONE        = 0,
    VK_SPLITK_GEMM        = 1,
    VK_SPLITK_ATTN        = 2,
    VK_SPLITK_EXT_SCRATCH = 3
} vk_splitk_kind;

typedef struct {
    VkPipeline pipe;
    uint32_t gx, gy, gz;
    VkBuffer indirect_buf;
    VkDeviceSize indirect_offset;
    bool is_indirect;
    bool no_barrier_before;      /* Skip intra-item compute barrier before this stage (e.g. mutually exclusive indirect dispatches). */
    bool indirect_barrier_after; /* Emit COMPUTE -> DRAW_INDIRECT|COMPUTE barrier after this stage (e.g. vk_sdpa_indirect_setup). */
    uint32_t pc_size;
    alignas(8) uint8_t pc[VK_MAX_PC_BYTES];
} vk_dispatch_stage;

static inline void set_dispatch_stage(vk_dispatch_stage *st, VkPipeline pipe, const void *pc,
                                      size_t pc_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    st->pipe = pipe;
    st->gx = gx;
    st->gy = gy;
    st->gz = gz;
    st->indirect_buf = VK_NULL_HANDLE;
    st->indirect_offset = 0U;
    st->is_indirect = false;
    st->no_barrier_before = false;
    st->indirect_barrier_after = false;
    st->pc_size = (uint32_t)pc_size;
    memcpy(st->pc, pc, pc_size);
}

static inline void set_indirect_dispatch_stage(vk_dispatch_stage *st, VkPipeline pipe,
                                               const void *pc, size_t pc_size,
                                               VkBuffer indirect_buf,
                                               VkDeviceSize indirect_offset) {
    st->pipe = pipe;
    st->gx = 1U;
    st->gy = 1U;
    st->gz = 1U;
    st->indirect_buf = indirect_buf;
    st->indirect_offset = indirect_offset;
    st->is_indirect = true;
    st->no_barrier_before = false;
    st->indirect_barrier_after = false;
    st->pc_size = (uint32_t)pc_size;
    memcpy(st->pc, pc, pc_size);
}

typedef struct {
    vk_dispatch_stage stages[VK_MAX_DISPATCH_STAGES];
    uint32_t num_stages;
    vk_splitk_kind splitk_kind;
    size_t splitk_bytes;
    uint32_t consumed;       /* Number of consecutive submit items folded into this dispatch (>= 1). */
    bool fused;              /* True if produced by a multi-op fusion in lowering.c. */
    bool fused_sdpa_append;  /* True if this dispatch already appended K/V for the next SDPA item. */
    bool wave_disjoint_sk;   /* True if assigned a disjoint scratch slice in a no_barrier wave. */
    bool wave_safe_fused;    /* True if 1-stage fused op safe to overlap subsequent wave items. */
    bool uses_counters;      /* True if this dispatch consumes an atomic_counters_buf slice. */
    bool force_barrier_before; /* True if wave-hazard guard requires a barrier before this item. */
} vk_encoded_dispatch;

struct velri_completion {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    vk_encoded_dispatch *enc_scratch;
    uint32_t enc_scratch_cap;
    vk_buf *arg_buf;
    int splitk_pool_idx;     /* -1 if none; 0..VK_SPLITK_POOL_SIZE-1 if holding a pooled buffer. */
    int32_t *pending_argmax_out;
    const vk_buf *argmax_out_buf;
    uint64_t submit_ns;
    uint64_t est_wait_ns;
    bool in_use;
    bool is_captured_graph;
    bool waited;
};

struct velri_captured_graph {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkCommandBuffer cmd_long; /* Optional Split-KV fast W8A8 decode cmd for kv_pos+1 >= long_kv_min. */
    VkCommandBuffer tail_readback_cmd;
    VkCommandBuffer tail_argmax_cmd;
    VkFence fence;
    struct velri_completion comp;
    vk_step_slab *step_slab;
    uint32_t step_slot;
    VkDeviceAddress step_bda;
    vk_gpu_step_params *step_map;
    vk_buf *readback;       /* Private coherent staging for full-logits readback (<= 4 MiB). */
    vk_buf *argmax_part;    /* Private device partials for GPU greedy argmax. */
    vk_buf *argmax_out;     /* Private coherent 16 B host-mapped result for GPU greedy argmax. */
    vk_buf *arg_buf;        /* Private host-BDA slab buffer for fused decode projection args. */
    vk_buf *splitkv_buf;    /* Private Split-KV partials buffer (zero cross-slot contention). */
    vk_buf *layer_desc_buf; /* Private host-BDA array of vk_sdpa_layer_desc. */
    vk_buf *indirect_buf;   /* Private device STORAGE|INDIRECT|BDA buffer (48 B per SDPA layer). */
    vk_buf *fast_meta_buf;  /* Private device ping-pong pre-meta buffer for fast W8A8 decode. */
    uint32_t num_sdpa_layers;
    uint32_t long_kv_min;
    bool require_explicit_pos_offset;
    uint32_t default_pos_offset;
    bool has_pos_bound;
    uint32_t max_pos_offset;
    bool has_kv_bound;
    uint32_t max_kv_pos;
};

struct velri_prepared_op {
    int pipe_id;
    int alt_pipe_id;                   /* LINEAR: GEMV pipeline for dynamic active_rows <= 2 */
    int reduce_pipe_id;                /* LINEAR Split-K: PIPE_SPLITK_REDUCE */
    int stage2_decode_pipe_id;         /* SDPA: stage 2 decode/wide pipeline */
    int stage2_quant_pipe_id;          /* ADD_RMSNORM/GATED_ACT quant 2-stage: PIPE_QUANTIZE_ROW_F32_I8 */
    velri_linear_mode linear_mode;     /* LINEAR: classified mode for unified CoopMat tile selection */
    bool short_w8a8;
    bool flash_prefill;                /* Eligible layout; final addresses checked when encoding. */
    bool is_custom;
    uint32_t custom_builtin_mask;
    int stage2_prefill_pipe_id;        /* SDPA: PIPE_ATTENTION_PREFILL_* (non-wide) or PIPE_ATTENTION_WIDE_* (wide) */
    int stage2_splitkv_pipe_id;        /* SDPA: PIPE_ATTENTION_SPLITKV_F32 */
    int stage3_splitkv_reduce_pipe_id; /* SDPA: PIPE_ATTENTION_SPLITKV_REDUCE_F32 */
    uint32_t split_k;
    size_t splitk_bytes;
    size_t arg_slab_bytes;             /* Worst-case per-op contribution to batch arg slab. */
    size_t paged_arg_bytes;            /* Worst-case single-batch paged metadata bytes (SDPA). */
    const velri_ext_spirv_provider_v1 *ext_prov;
    VkPipeline ext_pipes[VELRI_EXT_OP_MAX_SHADERS];
};

typedef struct {
    const uint32_t *spirv_words;
    uint64_t code_hash;
    size_t bytes;
    bool pin_sg32;
    char entry[VELRI_EXT_OP_NAME_MAX];
    VkPipeline pipe;
} vk_ext_pipe_entry;

typedef struct {
    VkBool32 shader_int16;
    VkBool32 storage_16bit;
    VkBool32 storage_8bit;
    VkBool32 shader_float16;
    VkBool32 shader_int8;
    VkBool32 subgroup_size_control;
    VkBool32 compute_full_subgroups;
} vk_probed_feats;

typedef struct {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    size_t used;
    VkBuffer last_dst_buf;
    size_t dst_min_start;
    size_t dst_max_end;
    uint64_t wait_compute_val; /* Optional compute_timeline value to wait on before DMA starts. */
    bool recording; /* `cmd` is open and holds >= 1 batched `vkCmdCopyBuffer` */
    bool pending;   /* submitted to `dev->xfer_queue`; wait `fence` before reusing slot */
} vk_upload_slot;

typedef struct {
    vk_buf *buf;
    bool in_use;
} vk_splitk_pool_entry;

struct velri_backend_device {
    vk_inst_loader inst;
#define DECL_DEV_FIELD(NAME) PFN_##NAME NAME;
    VK_DEV_FUNCS(DECL_DEV_FIELD)
#undef DECL_DEV_FIELD

    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t queue_family;
    uint32_t xfer_queue_family;
    bool has_dedicated_xfer_queue;
    uint32_t local_index;
    uint32_t subgroup_size;
    uint32_t native_subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_wg_subgroups;
    bool has_subgroup_size_control;
    bool force_subgroup_32;
    bool compute_full_subgroups;
    bool has_memory_priority;
    bool has_pageable_memory;
    uint32_t target_wgs;
    uint32_t sm_count;
    size_t mapped_io_max_bytes; /* BAR mapped IO cap (256 KiB default; up to 16 MiB on ReBAR). */
    uint32_t max_wg_count[3];
    uint32_t max_wg_size_x;
    uint32_t max_wg_invocations;
    uint32_t max_shared_mem_bytes;
    uint32_t max_memory_alloc_count;
    uint32_t live_vk_allocs;
    uint32_t caps_mask;
    velri_device_caps caps;

    VkDevice device;
    VkQueue queue;
    VkQueue xfer_queue;
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT;
#endif
    VkSemaphore xfer_timeline;
    uint64_t xfer_timeline_val;
    uint64_t compute_waited_xfer_val;
    VkSemaphore compute_timeline;
    uint64_t compute_timeline_val;
    uint64_t prev_compute_timeline_val;
    VkPipelineLayout pipe_layout;
    VkPipelineCache pipe_cache;
    char pipe_cache_file[128];
    size_t pipe_cache_saved_bytes;
    uint64_t pipe_cache_saved_hash;
    bool pipe_cache_dirty;
    _Atomic(VkPipeline) pipes[PIPE_COUNT];
    vk_ext_pipe_entry *ext_pipes;
    uint32_t num_ext_pipes;
    uint32_t cap_ext_pipes;

    velri_os_mutex *mtx;          /* Serializes queues, ring/pool/block allocation, cmd submission. */
    velri_os_mutex *pipe_mtx;     /* Serializes shader/pipeline compilation off dev->mtx. */
    velri_os_mutex *readback_mtx; /* Serializes stage_buf/xfer_cmd without blocking compute. */
    velri_os_cond *slot_cv;

    /* Dedicated readback/zero transfer slot + cached readback staging (under `readback_mtx`). */
    VkCommandPool xfer_pool;
    VkCommandBuffer xfer_cmd;
    VkFence xfer_fence;
    VkBuffer stage_buf;
    VkDeviceMemory stage_mem;
    void *stage_map;
    size_t stage_cap;

    /* Pipelined write-combined async upload ring (single contiguous buffer sliced across slots). */
    VkBuffer upload_buf;
    VkDeviceMemory upload_mem;
    void *upload_map;
    size_t upload_slot_cap;
    vk_upload_slot upload_ring[VK_UPLOAD_RING_SLOTS];
    uint32_t upload_cur;

    /* Async compute submission ring (0-alloc hot path; per-slot scratch + arg slab). */
    struct velri_completion ring[VK_CMD_RING_SIZE];

    /* Pooled Split-K / Split-KV partial buffers (eliminates global splitk_busy stall). */
    vk_splitk_pool_entry splitk_pool[VK_SPLITK_POOL_SIZE];
    size_t splitk_high_water;

    /* Persistent scratch buffers for standalone `velri_vk_argmax_f32` (0-alloc hot path). */
    vk_buf *argmax_part_buf;
    vk_buf *argmax_out_buf;

    /* Zero-initialized self-resetting uint32 atomic counters for single-pass Split-K (256 KiB). */
    vk_buf *atomic_counters_buf;

    /* Coalescing block sub-allocator for small/medium Vulkan buffers. */
    vk_mem_block *mem_blocks;

    /* Shared host-BDA slab pool for captured-graph `vk_gpu_step_params`. */
    vk_step_slab *step_slabs;
    uint32_t live_prepared_ops;
    size_t prepared_arg_slab_bytes;
    size_t prepared_paged_arg_bytes;

    /* Backend-private options parsed from `backends.vulkan.*`. */
    bool allow_f16_matmul;
    bool allow_f16_attention_matmul;
    bool enable_uva;
    vk_probed_feats features;
};

static inline uint32_t velri_vk_clamp_gx(const velri_backend_device *dev, uint32_t gx) {
    if (gx == 0U) return 1U;
    return (gx > dev->max_wg_count[0]) ? dev->max_wg_count[0] : gx;
}

static inline uint32_t velri_vk_gemv_grid_x(const velri_backend_device *dev, uint32_t m) {
    const uint32_t warps_per_wg = VK_GEMV_WG_SIZE / dev->subgroup_size;
    return velri_vk_clamp_gx(dev, velri_div_ceil_u32(m, 2U * warps_per_wg));
}

static inline bool velri_vk_mixed_gemm_fits(const velri_backend_device *dev, uint32_t rows,
                                            uint32_t cols) {
    return rows >= VK_MIXED_GEMM_MIN_ROWS &&
           velri_div_ceil_u32(cols, 64U) <= dev->max_wg_count[0] &&
           velri_div_ceil_u32(rows, 64U) <= dev->max_wg_count[1];
}

static inline bool velri_vk_supports_sg_wg(const velri_backend_device *dev, uint32_t sg,
                                           uint32_t wg_size) {
    if (!dev || (sg != 16U && sg != 32U && sg != 64U)) {
        return false;
    }
    if (dev->has_subgroup_size_control) {
        return (dev->compute_full_subgroups || sg == dev->native_subgroup_size) &&
               sg >= dev->min_subgroup_size && sg <= dev->max_subgroup_size &&
               (dev->max_wg_subgroups == 0U ||
                (uint64_t)dev->max_wg_subgroups * (uint64_t)sg >= (uint64_t)wg_size);
    }
    return dev->native_subgroup_size == sg;
}

static inline bool velri_vk_flash_supports_sg(const velri_backend_device *dev, uint32_t sg) {
    return velri_vk_supports_sg_wg(dev, sg, 128U);
}

static inline uint32_t velri_vk_flash_subgroup_size(const velri_backend_device *dev) {
    if (!dev) return 0U;
    if (velri_vk_flash_supports_sg(dev, dev->subgroup_size)) {
        return dev->subgroup_size;
    }
    static const uint32_t k_order[3] = {32U, 64U, 16U};
    for (uint32_t i = 0U; i < 3U; ++i) {
        if (velri_vk_flash_supports_sg(dev, k_order[i])) {
            return k_order[i];
        }
    }
    return 0U;
}

static inline int velri_vk_flash_pipe_id_for_sg(uint32_t sg, bool f16) {
    switch (sg) {
    case 16U: return f16 ? PIPE_FLASH_ATTENTION_SG16_F16KV : PIPE_FLASH_ATTENTION_SG16_F32;
    case 32U: return f16 ? PIPE_FLASH_ATTENTION_SG32_F16KV : PIPE_FLASH_ATTENTION_SG32_F32;
    case 64U: return f16 ? PIPE_FLASH_ATTENTION_SG64_F16KV : PIPE_FLASH_ATTENTION_SG64_F32;
    default:  return -1;
    }
}

static inline int velri_vk_flash_pipe_id(const velri_backend_device *dev, bool f16) {
    return velri_vk_flash_pipe_id_for_sg(velri_vk_flash_subgroup_size(dev), f16);
}

static inline uint32_t velri_vk_flash_rows_per_wg(uint32_t dk) {
    return (dk == 256U) ? 1U : ((dk == 128U) ? 2U : 4U);
}

/* Scalar flash builds one workgroup DenseRangeIter over up to `min(rows_per_wg, rows)`
 * query rows (span up to `sw + min(rows_per_wg, rows) - 1` keys). DenseRangeIter's
 * single-subtract wrap requires `span <= cache_cap`, so ring KV is provably in bounds iff
 * `sw > 0` and `sw + min(rows_per_wg, rows) - 1 <= cache_cap`. Shared by prepare (pipeline.c)
 * and encode (dispatch.c); encode stays safe because `active_t <= max_q`. */
static inline bool velri_vk_flash_fits(const velri_resolved_region *reg, size_t rows) {
    const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
    const uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    const uint32_t dv = velri_region_sdpa_dv(reg);
    if (rows < VK_FLASH_PREFILL_MIN_ROWS || dk != dv ||
        (dk != 32U && dk != 64U && dk != 128U && dk != 256U)) {
        return false;
    }
    const size_t strides =
        q->strides[0] | k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1];
    if ((strides & 3U) != 0U) {
        return false;
    }
    if (reg->raw.attr.sdpa.ring_kv) {
        const uint32_t sw = reg->raw.attr.sdpa.sliding_window;
        const uint32_t rows_per_wg = velri_vk_flash_rows_per_wg(dk);
        const uint64_t span_rows = rows < rows_per_wg ? (uint64_t)rows : (uint64_t)rows_per_wg;
        if (sw == 0U || (uint64_t)sw + span_rows - 1U > (uint64_t)k->dims[0]) {
            return false;
        }
    }
    return true;
}

/* Layout eligibility for Q-tiled FlashAttention-2 (dedicated D in {64, 128, 256}) on KHR CoopMat. */
static inline bool velri_vk_fa2_layout_fits(const velri_backend_device *dev,
                                            const velri_resolved_region *reg) {
    const velri_tensor_view *q = &reg->inputs[0], *k = &reg->outputs[1], *v = &reg->outputs[2];
    uint32_t dk = reg->raw.attr.sdpa.head_dim_k;
    uint32_t dv = velri_region_sdpa_dv(reg);
    size_t kv_mask = (k->dtype == VELRI_DTYPE_F16) ? 7U : 3U;
    return !reg->raw.attr.sdpa.ring_kv && dev->subgroup_size == 32U &&
           (dev->caps_mask & VK_CAP_SUBGROUP_VOTE) != 0U && dk == dv &&
           (dk == 64U || dk == 128U || dk == 256U) && (q->strides[0] & 3U) == 0U &&
           ((k->strides[0] | k->strides[1] | v->strides[0] | v->strides[1]) & kv_mask) == 0U;
}

/* Q-tiled FlashAttention-2 (64 queries/WG, dedicated D in {64, 128, 256}) on KHR CoopMat. */
static inline bool velri_vk_fa2_fits(const velri_backend_device *dev,
                                     const velri_resolved_region *reg, uint32_t rows) {
    return rows >= 32U && velri_vk_fa2_layout_fits(dev, reg);
}

static inline int velri_vk_fa2_pipe_id(const velri_backend_device *dev, uint32_t dk, bool f16) {
    static const int k_tbl[3][3] = {
        {PIPE_PREFILL_FA2_D64_F32, PIPE_PREFILL_FA2_D64_COMP_F16KV, PIPE_PREFILL_FA2_D64_F16KV},
        {PIPE_PREFILL_FA2_D128_F32, PIPE_PREFILL_FA2_D128_COMP_F16KV, PIPE_PREFILL_FA2_D128_F16KV},
        {PIPE_PREFILL_FA2_D256_F32, PIPE_PREFILL_FA2_D256_COMP_F16KV, PIPE_PREFILL_FA2_D256_F16KV},
    };
    uint32_t di = (dk == 64U) ? 0U : ((dk == 128U) ? 1U : 2U);
    return k_tbl[di][f16 ? (dev->allow_f16_attention_matmul ? 2U : 1U) : 0U];
}

static inline uint64_t velri_vk_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t velri_vk_spirv_hash64(const uint32_t *words, size_t nbytes) {
    const size_t n64 = nbytes >> 3U;
    uint64_t h0 = 0x9e3779b97f4a7c15ULL ^ (uint64_t)nbytes;
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    uint64_t h2 = 0x94d049bb133111ebULL;
    uint64_t h3 = 0xd6e8feb86659fd93ULL;
    size_t i = 0U;
    for (; i + 3U < n64; i += 4U) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, words + 2U * (i + 0U), sizeof(w0));
        memcpy(&w1, words + 2U * (i + 1U), sizeof(w1));
        memcpy(&w2, words + 2U * (i + 2U), sizeof(w2));
        memcpy(&w3, words + 2U * (i + 3U), sizeof(w3));
        h0 = (h0 ^ w0) * 0x9e3779b97f4a7c15ULL;
        h1 = (h1 ^ w1) * 0xbf58476d1ce4e5b9ULL;
        h2 = (h2 ^ w2) * 0x94d049bb133111ebULL;
        h3 = (h3 ^ w3) * 0xd6e8feb86659fd93ULL;
    }
    for (; i < n64; ++i) {
        uint64_t w;
        memcpy(&w, words + 2U * i, sizeof(w));
        h0 = (h0 ^ w) * 0x9e3779b97f4a7c15ULL;
    }
    if ((nbytes & 4U) != 0U) {
        h1 = (h1 ^ (uint64_t)words[(nbytes >> 2U) - 1U]) * 0xbf58476d1ce4e5b9ULL;
    }
    uint64_t h = h0 ^ (h1 >> 17U) ^ (h2 << 13U) ^ (h3 >> 29U);
    h ^= h >> 30U;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27U;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31U);
}

static inline void velri_vk_factor_large_p2(uint32_t p2, uint32_t *out_b1, uint32_t *out_b2) {
    uint32_t bits = 0U;
    for (uint32_t v = p2; v > 1U; v >>= 1U) {
        bits++;
    }
    uint32_t b1 = 1U << (bits / 2U);
    uint32_t b2 = p2 / b1;
    *out_b1 = b1;
    *out_b2 = b2;
}

static inline uint32_t velri_vk_effective_splitkv_len(uint32_t kv_pos, uint32_t max_ctx,
                                                      uint32_t sw) {
    uint64_t kv_end64 = (uint64_t)kv_pos + 1ULL;
    uint32_t kv_end = (kv_end64 < (uint64_t)max_ctx) ? (uint32_t)kv_end64 : max_ctx;
    return (sw > 0U && kv_end > sw) ? sw : kv_end;
}

static inline void velri_vk_record_compute_barrier(velri_backend_device *dev,
                                                   VkCommandBuffer cmd) {
    VkMemoryBarrier mbar = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    dev->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U, &mbar, 0U, nullptr,
                              0U, nullptr);
}

static inline void velri_vk_release_completion_locked(velri_backend_device *dev,
                                                      struct velri_completion *comp) {
    bool wake = !comp->is_captured_graph;
    if (comp->splitk_pool_idx >= 0 && comp->splitk_pool_idx < (int)VK_SPLITK_POOL_SIZE) {
        dev->splitk_pool[comp->splitk_pool_idx].in_use = false;
        comp->splitk_pool_idx = -1;
        wake = true;
    }
    comp->pending_argmax_out = nullptr;
    comp->argmax_out_buf = nullptr;
    comp->in_use = false;
    comp->waited = false;
    if (wake) {
        velri_os_cond_broadcast(dev->slot_cv);
    }
}

/* Decode 16-byte argmax output [bits(val), idx, bad, 0] into *out_index (-1 on invalid/NaN/-INF). */
static inline void velri_vk_decode_argmax_result(const void *host_map, int32_t *out_index) {
    if (!out_index) return;
    if (!host_map) {
        *out_index = -1;
        return;
    }
    uint32_t res[4];
    memcpy(res, host_map, sizeof(res));
    if (res[2] != 0U || res[1] == UINT32_MAX || res[0] == 0xFF800000U ||
        res[1] > (uint32_t)INT32_MAX) {
        *out_index = -1;
    } else {
        *out_index = (int32_t)res[1];
    }
}

/* ---- Cross-TU Vulkan Backend Functions ---- */

/* device.c */
velri_status velri_vk_activate_locked(velri_backend_device *dev);
velri_status velri_vk_init_cmd_slot(velri_backend_device *dev, VkCommandPool *out_pool,
                                    VkCommandBuffer *out_cmd, VkFence *out_fence);
velri_status velri_vk_init_cmd_slot_on(velri_backend_device *dev, uint32_t queue_family,
                                       VkCommandPool *out_pool, VkCommandBuffer *out_cmd,
                                       VkFence *out_fence);
void velri_vk_save_pipe_cache(velri_backend_device *dev);
const velri_backend_vtable *velri_backend_vulkan_vtable(void);

/* memory.c */
velri_status velri_vk_alloc_buf_locked(velri_backend_device *dev, size_t bytes, size_t align,
                                       vk_buf **out_buf);
velri_status velri_vk_alloc_indirect_buf_locked(velri_backend_device *dev, size_t bytes,
                                                vk_buf **out_buf);
velri_status velri_vk_alloc_arg_buf_locked(velri_backend_device *dev, size_t bytes,
                                           vk_buf **out_buf);
velri_status velri_vk_ensure_arg_buf_locked(velri_backend_device *dev, vk_buf **buf_ptr,
                                            size_t min_bytes);
void *velri_vk_arg_writer_alloc(vk_arg_writer *w, size_t bytes, uint64_t *out_bda);
void velri_vk_free_buf_locked(velri_backend_device *dev, vk_buf *b);
void velri_vk_free_all_mem_blocks_locked(velri_backend_device *dev);
void velri_vk_record_readback(velri_backend_device *dev, VkCommandBuffer cmd, VkBuffer src,
                              velri_io_range range, VkBuffer dst);
velri_status velri_vk_alloc_readback_locked(velri_backend_device *dev, size_t bytes, vk_buf **out);
velri_status velri_vk_alloc_step_slot_locked(velri_backend_device *dev, vk_step_slab **out_slab,
                                             uint32_t *out_slot, VkDeviceAddress *out_bda,
                                             vk_gpu_step_params **out_map);
void velri_vk_free_step_slot_locked(vk_step_slab *slab, uint32_t slot);
void velri_vk_free_all_step_slabs_locked(velri_backend_device *dev);
velri_status velri_vk_splitk_reserve_locked(velri_backend_device *dev, size_t target_bytes,
                                            size_t fallback_bytes, bool required);
velri_status velri_vk_splitk_acquire_locked(velri_backend_device *dev, size_t min_bytes,
                                            int *out_idx, vk_buf **out_buf);
void velri_vk_free_splitk_pool_locked(velri_backend_device *dev);
velri_status velri_vk_init_staging_buffer(velri_backend_device *dev);
void velri_vk_destroy_upload_ring_locked(velri_backend_device *dev);
velri_status velri_vk_flush_uploads_locked(velri_backend_device *dev, bool wait_all);
velri_status velri_vk_submit_compute_multi_locked(velri_backend_device *dev,
                                                  const VkCommandBuffer *cmds, uint32_t num_cmds,
                                                  VkFence fence);
velri_status velri_vk_submit_compute_locked(velri_backend_device *dev, VkCommandBuffer cmd,
                                            VkFence fence);
velri_status velri_vk_alloc(velri_backend_device *dev, size_t bytes, size_t align,
                            velri_arena_kind arena_kind, void **out_mem_handle);
void velri_vk_free(velri_backend_device *dev, void *mem_handle);
velri_status velri_vk_copy_to_ram(velri_backend_device *dev, void *dst_ram,
                                  const velri_buffer_binding *src, size_t bytes);
velri_status velri_vk_copy_from_ram(velri_backend_device *dev, const velri_buffer_binding *dst,
                                    const void *src_ram, size_t bytes);
velri_status velri_vk_copy_from_ram_async(velri_backend_device *dev,
                                          const velri_buffer_binding *dst, const void *src_ram,
                                          size_t bytes);
velri_status velri_vk_copy_uva_to_device_async(velri_backend_device *dev,
                                               const velri_buffer_binding *dst,
                                               const velri_buffer_binding *src_uva, size_t bytes);
velri_status velri_vk_alloc_shared_host(velri_backend_device *dev, size_t bytes, size_t align,
                                        void **out_mem_handle, void **out_host_ptr);
velri_status velri_vk_import_host_ptr(velri_backend_device *dev, const void *host_ptr,
                                      size_t bytes, bool read_only, void **out_mem_handle,
                                      size_t *out_base_offset);
velri_status velri_vk_zero_mem(velri_backend_device *dev, void *mem_handle, size_t bytes);
uint64_t velri_vk_query_alloc_count(const velri_backend_device *dev);
void velri_vk_note_host_alloc(void);

/* lowering.c */
typedef enum {
    VK_SPLITKV_MODE_STD    = 0,
    VK_SPLITKV_MODE_TILE   = 1,
    VK_SPLITKV_MODE_SLICED = 2
} vk_splitkv_mode;

typedef struct {
    uint32_t min_len;
    vk_splitkv_mode mode;
} vk_splitkv_cfg;

/* Each group stays within the Q heads sharing one KV head. */
static inline uint32_t velri_vk_decode_group_size(uint32_t queries_per_kv, uint32_t d_k) {
    if (d_k == 256U) {
        return (queries_per_kv % 2U == 0U) ? 2U : 1U;
    }
    if (d_k == 64U || d_k == 128U) {
        if (queries_per_kv % 4U == 0U) return 4U;
        if (queries_per_kv % 3U == 0U) return 3U;
        if (queries_per_kv % 2U == 0U) return 2U;
    }
    return 1U;
}

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_v;
    uint32_t min_len;
    vk_splitkv_mode mode;
    uint32_t split_limit;
    uint32_t group_heads;
    uint32_t target_wgs;
    uint32_t keys_per_split;
    uint32_t max_splits_cap;
    uint32_t part_stride;
    size_t max_bytes;
} vk_splitkv_policy;

typedef enum {
    VK_PM_ACT_EMBED = 0,
    VK_PM_ACT_QKV,
    VK_PM_ACT_SDPA,
    VK_PM_ACT_GEMV_RES,
    VK_PM_ACT_GATED,
    VK_PM_ACT_LM_HEAD,
    VK_PM_ACT_GENERIC
} vk_premeta_action_kind;

typedef struct {
    vk_premeta_action_kind kind;
    uint32_t item_idx;      /* First item index in items[] (used by GENERIC & debug) */
    uint32_t consumed;      /* Number of items[] represented by this action */
    union {
        struct {
            uint64_t token_ids, embed_w, next_norm_w, x_out;
            uint32_t dim, vocab_size, embed_stride, embed_dtype, norm_flags;
            float embed_scale;
            uint8_t out_slot;
        } embed;
        struct {
            uint64_t x, norm_w, qw, kw, vw;
            uint64_t q_scale, k_scale, v_scale, q_bias, k_bias, v_bias;
            uint64_t q_buf, cos_tbl, sin_tbl, k_cache, v_cache;
            uint32_t dim, n_heads, n_kv_heads, head_dim;
            uint32_t k_head_stride, k_row_stride, v_head_stride, v_row_stride;
            uint32_t max_ctx, causal_flags, norm_flags;
            float eps;
            uint32_t gx, in_meta_cnt, ep_slab_idx;
            uint8_t in_slot;
            bool kv_is_f16;
        } qkv;
        struct {
            uint64_t q_buf, attn_out, k_cache, v_cache;
            uint32_t n_heads, n_kv_heads, head_dim;
            uint32_t k_head_stride, k_row_stride, v_head_stride, v_row_stride;
            uint32_t sliding_window, causal_flags, max_ctx;
            float attn_scale;
            vk_splitkv_policy splitkv_pol;
            uint32_t max_splits, sdpa_idx;
            uint8_t out_slot;
            bool kv_is_f16, use_gqa2_4slice;
        } sdpa;
        struct {
            uint64_t x_in, w, w_scale, bias, res, next_norm_w, term_norm_y;
            uint32_t m, k, gx, in_meta_cnt, next_norm_flags;
            float term_eps;
            uint8_t in_slot, out_slot;
            bool has_bias, write_meta, emit_term_rms;
        } gemv_res;
        struct {
            uint64_t x, norm_w, gate_w, up_w, gate_scale, up_scale, gate_bias, up_bias, mlp_buf;
            uint32_t dim, ff, gx, in_meta_cnt, norm_flags;
            float clamp_limit, eps;
            uint8_t in_slot, out_slot;
            bool is_gelu;
        } gated;
        struct {
            uint64_t x, norm_w, w, w_scale, bias, logits;
            uint32_t dim, vocab_size, w_stride, lm_gx, in_meta_cnt, norm_flags;
            float eps;
            uint8_t in_slot;
            bool has_bias;
        } lm_head;
    } u;
} vk_premeta_action;

typedef struct {
    vk_premeta_action *actions; /* Caller frees via free() when plan succeeds. */
    uint32_t num_actions;
    uint32_t num_qkv_slabs;
    uint32_t num_sdpa_layers;
    uint32_t num_lm_heads;
    size_t meta_slot_bytes;
    size_t xi8_bytes;
    size_t fast_buf_bytes;
    size_t arg_slab_bytes;
    size_t max_skv_bytes;
    uint32_t long_kv_min;
    bool any_split_sdpa;
} vk_premeta_plan;

typedef struct {
    const vk_premeta_plan *plan;
    const velri_submit_item *items;
    uint32_t item_count;
    uint64_t step_bda;
    uint64_t fast_meta_bda;
    uint64_t splitkv_bda;
    uint64_t layer_desc_bda;
    VkBuffer indirect_buf;
    uint64_t indirect_bda;
    uint64_t qkv_ep_base_bda;
    size_t qkv_ep_stride;
    vk_arg_writer *generic_args_w;
    bool is_long;
} vk_premeta_emit_ctx;

bool velri_vk_plan_premeta_capture(const velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, vk_premeta_plan *out);
bool velri_vk_write_premeta_slabs(const vk_premeta_plan *pm, uint64_t step_bda,
                                  vk_arg_writer *args_w, uint64_t *out_base_bda,
                                  size_t *out_stride);
void velri_vk_fill_premeta_sdpa_descs(const vk_premeta_plan *pm, void *out_descs);
velri_status velri_vk_emit_premeta_capture(velri_backend_device *dev,
                                           const vk_premeta_emit_ctx *emit,
                                           vk_encoded_dispatch *out_enc, uint32_t out_cap,
                                           uint32_t *out_num_enc);
typedef struct {
    uint64_t x;
    uint64_t w;
    uint64_t bias;
    uint64_t shexp;
    uint64_t res;
    uint32_t k_dim;
    uint32_t x_stride;
    uint32_t w_fmt;
    uint32_t act_kind;
    uint32_t total_consumed; /* 5 (no res add) or 6 (with res add) */
    float alpha;
    float beta_scale;
    bool has_bias;
    bool s0_streams_disjoint; /* streams_out disjoint from gate_x/gate_w/bias/shexp/res */
    bool out_inj_disjoint;    /* mix.out[1] disjoint from all Stage-0 reads */
} vk_stream_mix_gate_info;

typedef struct {
    uint64_t bda;
    uint32_t tok_stride;
    uint32_t head_stride;
    uint32_t flags;      /* bit 0: apply sigmoid */
    uint64_t out_bda;    /* final output BDA (equals SDPA out for in-place mul) */
    uint32_t out_stride; /* final output row stride */
} vk_sdpa_gate_spec;

typedef struct {
    uint32_t axis_idx;   /* UINT32_MAX if no AXIS_OP+SIGMOID elided */
    uint32_t act_idx;    /* UINT32_MAX if no AXIS_OP+SIGMOID elided */
    uint32_t sdpa_idx;   /* index of VELRI_REGION_SDPA (sparse) */
    vk_sdpa_gate_spec gate;
} vk_qsa_gate_plan;

enum { VK_MAX_QSA_GATE_PLANS = 32U };

uint32_t velri_vk_plan_qsa_gate_folds(const velri_submit_item *items, uint32_t count,
                                      vk_qsa_gate_plan *out_plans, uint32_t max_plans);
bool velri_vk_sdpa_can_inline_kv_append(const velri_submit_item *item,
                                        const velri_sdpa_step_args *aa,
                                        const vk_sdpa_gate_spec *gate, bool skip_kv_append);
bool velri_vk_can_combine_streams(const velri_submit_item *combine, const velri_submit_item *mix);
uint32_t velri_vk_try_fuse_items(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                 uint64_t splitk_bda, size_t splitk_cap, uint64_t ctr_bda,
                                 size_t ctr_cap, vk_arg_writer *args_w, vk_encoded_dispatch *out);
uint32_t velri_vk_try_fuse_items_ex(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, uint32_t max_consume, uint64_t step_params_bda,
                                    bool allow_splitk, uint64_t splitk_bda, size_t splitk_cap,
                                    uint64_t ctr_bda, size_t ctr_cap, vk_arg_writer *args_w,
                                    vk_encoded_dispatch *out);
bool velri_vk_items_disjoint(const velri_submit_item *a, const velri_submit_item *b);
velri_status velri_vk_encode_stream_mix_gated(velri_backend_device *dev,
                                              const velri_submit_item *mix_item,
                                              const velri_submit_item *combine_item,
                                              const vk_stream_mix_gate_info *gate_info,
                                              bool allow_splitk, uint64_t splitk_bda,
                                              size_t splitk_cap, vk_arg_writer *args_w,
                                              vk_encoded_dispatch *out);

/* pipeline.c */
static inline VkPipeline velri_vk_load_pipe(const velri_backend_device *dev, int id) {
    if (!dev || id < 0 || id >= PIPE_COUNT) {
        return VK_NULL_HANDLE;
    }
    return atomic_load_explicit(&dev->pipes[id], memory_order_acquire);
}
VkPipeline velri_vk_get_pipe(velri_backend_device *dev, int id);
void velri_vk_precompile_pipes(velri_backend_device *dev, const int *ids, size_t count);
VkPipeline velri_vk_get_ext_pipe(velri_backend_device *dev, const velri_ext_spirv_shader *sh);
void velri_vk_fill_ext_spirv_caps(const velri_backend_device *dev, velri_ext_spirv_caps *out);
bool velri_vk_splitk_layout(uint32_t sk, uint32_t rows, uint32_t m, uint32_t *out_part_stride,
                            size_t *out_bytes);
uint32_t velri_vk_splitk_target_wgs(const velri_backend_device *dev, int pipe_id);
uint32_t velri_vk_choose_split_k(uint32_t rows, uint32_t m, uint32_t k, uint32_t tile_m,
                                 uint32_t tile_n, uint32_t target_wgs, uint32_t bk_elems);
uint32_t velri_vk_choose_gemv_split_k(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                                      uint32_t k);
bool velri_vk_select_w8a8_k128(const velri_backend_device *dev, uint32_t rows, uint32_t m,
                               uint32_t k, bool allow_splitk, int *out_pipe, uint32_t *out_sk);
int velri_vk_select_coopmat_pipe(const velri_backend_device *dev, velri_linear_mode mode,
                                 uint32_t rows, uint32_t m, uint32_t k, int *out_gemv_id,
                                 int *out_cm64_id, int *out_cm_main_id, int *out_cm_128x64_id);
int velri_vk_select_stream_mix_down_pipe(const velri_backend_device *dev, velri_linear_mode mode,
                                         uint32_t rows, uint32_t r_dim, uint32_t gd,
                                         uint32_t *out_sk);
bool velri_vk_splitkv_layout(uint32_t n_splits, uint32_t n_heads, uint32_t d_v,
                             uint32_t *out_part_stride, size_t *out_bytes);
vk_splitkv_cfg velri_vk_splitkv_config(const velri_backend_device *dev,
                                       const velri_resolved_region *reg);
uint32_t velri_vk_splitkv_limit(const velri_backend_device *dev, const velri_resolved_region *reg);
void velri_vk_init_splitkv_policy(const velri_backend_device *dev, const velri_resolved_region *reg,
                                  uint64_t bda_or, size_t budget_bytes, bool check_grouped_pipe,
                                  vk_splitkv_policy *out);
static inline uint32_t velri_vk_sparse_gqa_group(const velri_backend_device *dev, uint32_t nh,
                                                 uint32_t nkvh, uint32_t dk, uint32_t dv) {
    if (!dev || dev->subgroup_size != 32U || nkvh == 0U || nh <= nkvh || (nh % nkvh) != 0U ||
        dk > 256U || dv > 256U || (dk & 3U) != 0U || (dv & 3U) != 0U) {
        return 1U;
    }
    const uint32_t gqa = nh / nkvh;
    for (uint32_t g = 4U; g >= 2U; --g) {
        if ((gqa % g) == 0U) return g;
    }
    return 1U;
}
uint32_t velri_vk_sparse_splits(const velri_backend_device *dev, const velri_resolved_region *reg,
                                 uint32_t visible, size_t budget, uint32_t *stride, size_t *bytes);
uint32_t velri_vk_choose_split_kv(const vk_splitkv_policy *pol, uint32_t eff_kv);
velri_status velri_vk_resolve_op_pipes(const velri_backend_device *dev, const velri_resolved_op *op,
                                       struct velri_prepared_op *out_plan);
velri_status velri_vk_resolve_region_pipes(const velri_backend_device *dev,
                                           const velri_resolved_region *reg,
                                           struct velri_prepared_op *out_plan);
uint32_t velri_vk_supported_regions_mask(const velri_backend_device *dev);
velri_status velri_vk_query_operation(const velri_backend_device *dev, const velri_resolved_op *op);
velri_status velri_vk_query_region(const velri_backend_device *dev,
                                   const velri_resolved_region *reg);
velri_status velri_vk_prepare_op(velri_backend_device *dev, const velri_resolved_op *op,
                                 velri_prepared_op **out_prepared);
velri_status velri_vk_prepare_region(velri_backend_device *dev, const velri_resolved_region *reg,
                                     velri_prepared_op **out_prepared);
void velri_vk_destroy_prepared_op(velri_backend_device *dev, velri_prepared_op *prepared);

/* dispatch.c */
bool velri_vk_binding_bda(const velri_buffer_binding *b, uint64_t *out_bda);
velri_status velri_vk_ensure_enc_scratch(vk_encoded_dispatch **buf, uint32_t *cap, uint32_t count);
void velri_vk_fill_sdpa_kv_append_stage(const velri_backend_device *dev, VkPipeline pipe,
                                        const velri_resolved_region *reg,
                                        const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                        const uint64_t ob[3], uint64_t step_params,
                                        uint32_t same_kv, vk_dispatch_stage *out);
void velri_vk_fill_sdpa_attn_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                   const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                   const uint64_t ob[3], uint64_t step_params,
                                   uint32_t value_slices, uint64_t k_new, uint64_t v_new,
                                   uint32_t gx, uint32_t gy, VkBuffer ind_buf,
                                   VkDeviceSize ind_off, vk_dispatch_stage *out);
void velri_vk_fill_splitkv_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                 const velri_sdpa_step_args *aa, const uint64_t ib[3],
                                 const uint64_t ob[3], uint64_t partials, uint64_t step_params,
                                 uint64_t ind_entry, uint32_t part_stride, uint32_t n_splits,
                                 uint32_t group_heads, VkBuffer ind_buf, VkDeviceSize ind_off,
                                 vk_dispatch_stage *out);
void velri_vk_fill_splitkv_reduce_stage_gated(VkPipeline pipe, uint64_t partials, uint64_t out_bda,
                                              uint64_t ind_entry, uint32_t n_heads, uint32_t d_v,
                                              uint32_t part_stride, uint32_t n_splits,
                                              uint32_t value_slices, const vk_sdpa_gate_spec *gate,
                                              VkBuffer ind_buf, VkDeviceSize ind_off,
                                              vk_dispatch_stage *out);
void velri_vk_fill_splitkv_reduce_stage(VkPipeline pipe, uint64_t partials, uint64_t out_bda,
                                        uint64_t ind_entry, uint32_t n_heads, uint32_t d_v,
                                        uint32_t part_stride, uint32_t n_splits,
                                        uint32_t value_slices, VkBuffer ind_buf,
                                        VkDeviceSize ind_off, vk_dispatch_stage *out);
bool velri_vk_fill_sparse_sdpa_stage(VkPipeline pipe, const velri_resolved_region *reg,
                                     const velri_sdpa_step_args *aa,
                                     const uint64_t ib[VELRI_REGION_MAX_INPUTS],
                                     const uint64_t ob[VELRI_REGION_MAX_OUTPUTS],
                                     uint64_t step_params, uint64_t partials, uint32_t part_stride,
                                     uint64_t k_new, uint64_t v_new, bool same_kv,
                                     const vk_sdpa_gate_spec *gate, uint64_t counters,
                                     uint32_t gx, uint32_t gy, uint32_t gz, VkBuffer ind_buf,
                                     VkDeviceSize ind_off, vk_arg_writer *args_w,
                                     vk_dispatch_stage *out);
void velri_vk_fill_sdpa_indirect_setup_stage(VkPipeline pipe_setup, uint64_t step_bda,
                                             uint64_t layer_desc_bda, uint64_t indirect_bda,
                                             uint32_t n_layers, bool indirect_barrier_after,
                                             vk_dispatch_stage *out);
void velri_vk_record_shared_host_barrier(velri_backend_device *dev, VkCommandBuffer cmd,
                                         const velri_submit_item *items, uint32_t count);
typedef velri_status (*vk_encode_item_override_fn)(void *ctx, uint32_t item_idx,
                                                   const velri_submit_item *item,
                                                   bool skip_kv_append, vk_arg_writer *args_w,
                                                   const vk_sdpa_gate_spec *gate,
                                                   uint32_t gate_consumed, bool *out_handled,
                                                   vk_encoded_dispatch *out_enc);
velri_status velri_vk_encode_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, uint64_t step_params_bda, bool allow_splitk,
                                   bool reject_wanted_splitk, uint64_t splitk_bda,
                                   size_t splitk_cap, vk_arg_writer *args_w,
                                   vk_encode_item_override_fn override_fn, void *override_ctx,
                                   vk_encoded_dispatch *out_enc, uint32_t out_cap,
                                   uint32_t *out_num_enc, size_t *out_max_splitk);
void velri_vk_record_stage(velri_backend_device *dev, VkCommandBuffer cmd,
                           const vk_dispatch_stage *ds);
void velri_vk_record_encoded_dispatches(velri_backend_device *dev, VkCommandBuffer cmd,
                                        const velri_submit_item *items, uint32_t num_items,
                                        const vk_encoded_dispatch *enc, uint32_t num_enc,
                                        uint64_t splitk_bda, size_t splitk_cap);
void velri_vk_record_argmax(velri_backend_device *dev, VkCommandBuffer cmd, uint64_t logits_bda,
                            uint32_t count, const vk_buf *part_buf, const vk_buf *out_buf);
velri_status velri_vk_argmax_f32(velri_backend_device *dev, const velri_buffer_binding *src,
                                 uint32_t count, int32_t *out_index);
velri_status velri_vk_submit(velri_backend_device *dev, const velri_submit_item *item,
                             velri_completion **out_completion);
velri_status velri_vk_submit_batch(velri_backend_device *dev, const velri_submit_item *items,
                                   uint32_t count, velri_completion **out_completion);
velri_status velri_vk_wait(velri_backend_device *dev, velri_completion *comp);
void velri_vk_destroy_completion(velri_backend_device *dev, velri_completion *comp);

/* capture.c */
velri_status velri_vk_capture_graph(velri_backend_device *dev, const velri_submit_item *items,
                                    uint32_t count, const velri_capture_readback *readback,
                                    const void **out_readback_ptr,
                                    velri_captured_graph **out_graph);
void velri_vk_destroy_captured_graph(velri_backend_device *dev, velri_captured_graph *graph);
velri_status velri_vk_replay_graph(velri_backend_device *dev, velri_captured_graph *graph,
                                   const velri_step_params *params,
                                   velri_completion **out_completion);

#endif /* VELRI_BACKEND_VULKAN_H */
