#ifndef VELRI_LIB_BACKEND_H
#define VELRI_LIB_BACKEND_H

#include "velri_lib/ext_op.h"
#include "velri_lib/types.h"
#include <stdatomic.h>

/*
 * Storage/TensorView descriptors, Operation descriptors, and Backend Contract v6.
 *
 * Every backend brick (`src/backend/<name>/`) implements ONE unified `velri_backend_vtable`:
 *   1. Registration   (name, contract version, option validation, device enumeration)
 *   2. Device         (open with generic key-value options, query_caps, close)
 *   3. Memory         (alloc with arena kind, free, RAM transfers, optional zero_mem & weight packing)
 *   4. Preparation    (query_operation, optional prepare_op/destroy, optional prepare_region)
 *   5. Execution      (submit, optional submit_batch)
 *   6. Completion     (optional wait / destroy_completion for asynchronous devices)
 *   7. Capture        (optional persistent launch-graph capture with optional output readback)
 */

#define VELRI_BACKEND_CONTRACT_VERSION 6U

#define VELRI_INVALID_ID 0xFFFFFFFFU

enum {
    VELRI_MAX_RANK = 4,
    VELRI_ATTN_MAX_HEAD_DIM = 2048
};

typedef uint32_t velri_storage_id;
typedef uint32_t velri_view_id;
typedef uint32_t velri_node_id;
typedef uint32_t velri_device_id;

typedef enum {
    VELRI_STORAGE_WEIGHT = 0,  /* Immutable weights; shared read-only across all slots on a plan. */
    VELRI_STORAGE_INPUT = 1,   /* Step input bound per slot before execution. */
    VELRI_STORAGE_OUTPUT = 2,  /* Step output bound per slot; kept alive through step end. */
    VELRI_STORAGE_STATE = 3,   /* Mutable session state (KV, GDN, conv) resident across steps. */
    VELRI_STORAGE_SCRATCH = 4  /* Temporary slot-local buffer packed/reused by lifetime planner. */
} velri_storage_kind;

typedef enum {
    VELRI_ARENA_NONE = 0,
    VELRI_ARENA_SCRATCH = 1,
    VELRI_ARENA_WEIGHT = 2,
    VELRI_ARENA_STATE = 3,
    VELRI_ARENA_IO = 4
} velri_arena_kind;

enum {
    VELRI_STORAGE_FLAG_STREAM_INPUT = 1U << 1, /* Allow a batch boundary at first use. */
    VELRI_STORAGE_FLAG_NO_ZERO_INIT = 1U << 0 /* Skip eager zeroing on slot create/reset (e.g. KV cache) */
};

typedef struct {
    velri_storage_kind kind;
    velri_dtype dtype;
    size_t byte_size;
    size_t align;              /* 0 => natural alignment >= 64 B */
    velri_device_id device_id; /* Target device owning this storage */
    uint32_t flags;            /* Bitmask of VELRI_STORAGE_FLAG_* */
    uint64_t logical_id;       /* Optional stable logical ID (0 => positional sharing match) */
} velri_storage_desc;

typedef struct {
    velri_storage_id storage_id;
    velri_dtype dtype;
    uint32_t rank;                  /* 1..VELRI_MAX_RANK */
    size_t dims[VELRI_MAX_RANK];
    size_t strides[VELRI_MAX_RANK]; /* Element strides (innermost typically 1) */
    size_t byte_offset;             /* Byte offset inside `storage_id` */
} velri_tensor_view;

/* Build a row-major contiguous tensor view at `byte_offset`. */
velri_status velri_tensor_view_contiguous(velri_storage_id storage_id, velri_dtype dtype,
                                          uint32_t rank, const size_t *dims, size_t byte_offset,
                                          velri_tensor_view *out_view);

/* Create a zero-copy subview slicing the same storage_id at `extra_byte_offset` bytes inside `base`. */
velri_status velri_tensor_view_subview(const velri_tensor_view *base, uint32_t rank,
                                       const size_t *dims, const size_t *strides,
                                       size_t extra_byte_offset, velri_tensor_view *out_view);

velri_status velri_tensor_view_num_elements(const velri_tensor_view *view, size_t *out_elems);
velri_status velri_tensor_view_byte_span(const velri_tensor_view *view, size_t *out_start,
                                         size_t *out_end);
velri_status velri_tensor_view_validate(const velri_tensor_view *view,
                                        const velri_storage_desc *storage);
bool velri_tensor_view_is_contiguous(const velri_tensor_view *view);

/* ---- Pure Mathematical Operations (MatOps) ---- */

typedef enum {
    VELRI_OP_LINEAR = 0,
    VELRI_OP_BATCHED_MATMUL = 1,
    VELRI_OP_RMSNORM = 2,
    VELRI_OP_LAYERNORM = 3,
    VELRI_OP_ROPE = 4,
    VELRI_OP_ACTIVATION = 5,
    VELRI_OP_SOFTMAX = 6,
    VELRI_OP_MASK = 7,
    VELRI_OP_VEC_AXPBY = 8,
    VELRI_OP_VEC_MUL = 9,
    VELRI_OP_FWHT = 10,
    VELRI_OP_QUANTIZE_ROW = 11,
    VELRI_OP_GATHER = 12,
    VELRI_OP_SLICE_READ = 13,
    VELRI_OP_SLICE_WRITE = 14,
    VELRI_OP_CONV1D = 15,
    VELRI_OP_DELTA_RULE = 16,
    VELRI_OP_TOPK = 17,
    VELRI_OP_INDEXED_LINEAR = 18,
    VELRI_OP_AXIS_OP = 19,
    VELRI_OP_CUSTOM = 20
} velri_op_kind;

typedef enum {
    /* 2D packed grouped matmul: X [T, B*K] x W [G*M, K] (or [G*K, M] if b_transposed) -> Y [T, B*M]. */
    VELRI_BMM_PACKED_2D = 0,
    /* 3D sequence NT matmul: A [T, B*K] x B [L, G, K]^T * scale -> Y [T, B, L] (token-major B). */
    VELRI_BMM_SEQ_NT = 1,
    /* 3D sequence NN matmul: A [T, B, L] x B [L, G, M] * scale -> Y [T, B*M] (token-major B). */
    VELRI_BMM_SEQ_NN = 2
} velri_bmm_layout;

typedef struct {
    velri_op_kind kind;
    uint32_t num_inputs;
    uint32_t num_outputs;
    velri_view_id inputs[VELRI_OP_MAX_INPUTS]; /* VELRI_INVALID_ID for optional absent inputs */
    velri_view_id outputs[VELRI_OP_MAX_OUTPUTS];
    bool dynamic_seq; /* True => axis-0 scales dynamically with seq_len_override */
    union {
        struct {
            velri_linear_desc desc;
        } linear;
        struct {
            velri_bmm_layout layout;
            uint32_t n_heads;  /* Batch count B >= 1 */
            uint32_t n_groups; /* Broadcast groups G >= 1, B % G == 0 */
            uint32_t in_dim;   /* Inner feature dim K (PACKED_2D / SEQ_NT) or L (SEQ_NN) */
            uint32_t out_dim;  /* Output feature dim M */
            float scale;       /* 0.0f => 1.0f */
            bool b_transposed; /* PACKED_2D: false => W [G*M, K] (X@W^T); true => W [G*K, M] (X@W) */
            bool dynamic_kv;   /* SEQ_NT / SEQ_NN: bound L to kv_pos + active_t */
            uint32_t max_ctx;  /* Logical max_ctx when ring_kv==true or kv_div>1 (0 => auto) */
            bool ring_kv;      /* True => physical KV buffer is a sliding-window ring buffer */
            uint32_t kv_div;   /* SEQ_NT + dynamic_kv: 0|1 => normal; >1 => active_L = (kv_pos + active_t) / kv_div */
        } batched_matmul;
        struct {
            float eps;
            bool unit_offset;
            uint32_t num_groups; /* 0 or 1 => ungrouped; >1 => G independent groups on 2D [T, G*D] */
        } rmsnorm;
        struct {
            float eps;
        } layernorm;
        struct {
            size_t rotary_dim;
            size_t pos_offset;
            velri_rope_mode mode;
            bool freq_mode; /* True => inputs[1]=[2, half] (turns hi/lo), inputs[2]=[1, 2] (attn_factor, pos_shift) */
        } rope;
        struct {
            velri_act_kind kind;
            float clamp_limit; /* 0.0f => unclamped; > 0 => symmetric [-limit, +limit] before act */
        } activation;
        struct {
            bool dynamic_kv; /* 3D [T, H, L]: active row width = kv_pos + active_t */
            uint32_t max_ctx;
            bool ring_kv;
        } softmax;
        struct {
            uint32_t sliding_window; /* 0 => unbounded history */
            bool causal;
            uint32_t max_ctx;
            bool ring_kv;
            uint32_t sparse_block_size; /* 0 => dense; >0 => inputs[1] is [T, K_blocks] I32 block indices.
                                         * When `lim <= K_blocks * sparse_block_size`, the sparse budget is
                                         * saturated and all positions `< lim` remain dense-visible. */
            bool sparse_keep_tail;      /* True => keep incomplete trailing positions [(lim/B)*B .. lim) */
        } mask;
        struct {
            float alpha;
            float beta;
        } axpby;
        struct {
            /* 0                => full Kronecker Inner-DCT orthogonal transform (y_cols >= x_cols, p2 >= 32, q <= 512)
             * 1                => elementwise sign-vector scaling + zero-pad/truncate (y_cols >= 1, y_cols may be < x_cols)
             * 16|32|64|128|256 => block-wise FWHT (y_cols >= x_cols, y_cols % block_size == 0) */
            size_t block_size;
            velri_dtype suh_dtype;
            bool inverse; /* false => forward R_K (activations); true => R_K^T (weights) */
        } fwht;
        struct {
            size_t pos_offset; /* Used when inputs[1] (`indices`) is absent (contiguous slice gather) */
        } gather;
        struct {
            size_t row_offset; /* 0 with from_end=true => last active row */
            bool from_end;
        } slice_read;
        struct {
            uint32_t max_ctx;    /* Logical max_ctx when ring_wrap==true or stride_div>1 (0 => auto) */
            bool ring_wrap;      /* True => write slot (kv_pos + t) % cache_len */
            uint32_t stride_div; /* 0|1 => normal; >1 => write iff (kv_pos+t)%stride_div == stride_div-1 to (kv_pos+t)/stride_div */
        } slice_write;
        struct {
            uint32_t kernel_size; /* 1..16 */
            uint32_t dilation;    /* >= 1 */
        } conv1d;
        struct {
            uint32_t n_k_heads;
            uint32_t n_v_heads;
            uint32_t head_dim_k;
            uint32_t head_dim_v;
            float eps;     /* 0.0f => 1e-6f */
            float q_scale; /* 0.0f => 1.0f / sqrtf((float)head_dim_k) */
            bool l2_norm_qk;
        } delta_rule;
        struct {
            uint32_t k;
            velri_topk_act pre_act;
            bool renormalize;
            bool dynamic_kv;       /* True => active width = floor(tok_lim / kv_block_div); when
                                    * `active_v <= k`, emits unsorted identity [0..active_v-1] + -1 pad. */
            uint32_t kv_block_div; /* >= 1 when dynamic_kv == true */
            bool kv_causal;
        } topk;
        struct {
            bool reduce_sum;
        } indexed_linear;
        struct {
            velri_axis_op_kind op;
            float scale; /* 0.0f => 1.0f */
        } axis_op;
        struct {
            velri_ext_op_id ext_op_id;
            uint32_t params_size; /* <= VELRI_EXT_OP_PARAMS_MAX */
            alignas(8) uint8_t params[VELRI_EXT_OP_PARAMS_MAX];
        } custom;
    } attr;
} velri_op_desc;

typedef struct velri_resolved_op {
    velri_op_kind kind;
    uint32_t num_inputs;
    uint32_t num_outputs;
    bool input_present[VELRI_OP_MAX_INPUTS];
    velri_tensor_view inputs[VELRI_OP_MAX_INPUTS];
    velri_tensor_view outputs[VELRI_OP_MAX_OUTPUTS];
    velri_op_desc raw;
    const velri_ext_op_desc *ext_op; /* Non-null for resolved VELRI_OP_CUSTOM */
} velri_resolved_op;

/* ---- Semantic Graph Regions (Optional Backend Lowering Hints over Pure MatOps) ---- */

typedef enum {
    VELRI_REGION_SDPA = 0,
    VELRI_REGION_ADD_RMSNORM = 1,
    VELRI_REGION_NORM_QUANT = 2,
    VELRI_REGION_GATED_ACT = 3,
    VELRI_REGION_MULTI_LINEAR = 4,
    VELRI_REGION_ROPE_QK = 5,
    VELRI_REGION_QKV_PROJ = 6,
    VELRI_REGION_GATED_MLP = 7,
    VELRI_REGION_LINEAR_RESIDUAL = 8,
    VELRI_REGION_STREAM_MIX = 9,
    VELRI_REGION_STREAM_COMBINE = 10,
    VELRI_REGION_RECURRENT_GATE = 11,
    VELRI_REGION_CONV1D_ACT = 12,
    VELRI_REGION_GATED_RMSNORM = 13,
    VELRI_REGION_SPARSE_INDEX_TOPK = 14,
    VELRI_REGION_KIND_COUNT = 15
} velri_region_kind;

typedef struct {
    velri_region_kind kind;
    velri_node_id first_node; /* First MatOp node covered by this semantic region (inclusive) */
    velri_node_id last_node;  /* Last MatOp node covered by this semantic region (inclusive) */
    uint32_t num_inputs;
    uint32_t num_outputs;
    velri_view_id inputs[VELRI_REGION_MAX_INPUTS];
    velri_view_id outputs[VELRI_REGION_MAX_OUTPUTS];
    bool dynamic_seq;         /* True => axis-0 scales dynamically with seq_len_override */
    union {
        struct {
            uint32_t n_heads;
            uint32_t n_kv_heads;
            uint32_t head_dim_k;     /* Key/query dim d_k (1..VELRI_ATTN_MAX_HEAD_DIM) */
            uint32_t head_dim_v;     /* Value/output dim d_v (0 => head_dim_k) */
            float scale;             /* 0.0f => 1.0f / sqrtf((float)head_dim_k) */
            uint32_t sliding_window; /* 0 => full causal history */
            bool causal;
            uint32_t max_ctx;           /* Logical max_ctx when ring_kv==true (0 => cache_len) */
            bool ring_kv;               /* True => KV cache is a ring buffer indexed mod cache_len */
            uint32_t sparse_block_size; /* 0 => dense; >0 => inputs[5] is [T, K_blocks] I32 block indices.
                                         * When `lim <= K_blocks * sparse_block_size`, the sparse budget is
                                         * saturated and the dense causal path is used. */
            bool sparse_keep_tail;      /* True => keep incomplete trailing positions [(lim/B)*B .. lim) */
        } sdpa;
        struct {
            float eps;
            bool unit_offset;
            bool quantize_out;       /* True => trailing F32->I8 row-quant epilogue */
        } add_rmsnorm;
        struct {
            bool is_layernorm;       /* False => RMSNORM, true => LAYERNORM */
            float eps;
            bool unit_offset;        /* RMSNORM only (must be false for LAYERNORM) */
        } norm_quant;
        struct {
            velri_act_kind act_kind;
            float clamp_limit;       /* 0.0f => unclamped; > 0 => symmetric [-limit, +limit] */
            bool quantize_out;       /* True => trailing F32->I8 row-quant epilogue */
        } gated_act;
        struct {
            velri_linear_desc desc;  /* Shared linear dtype & scale config across projections */
            uint32_t num_projs;      /* 2 or 3 parallel LINEAR projections sharing inputs[0..1] */
        } multi_linear;
        struct {
            size_t rotary_dim;       /* Shared rotary dim across Q and K */
            size_t pos_offset;       /* Shared static position offset */
            velri_rope_mode mode;    /* VELRI_ROPE_HALF or VELRI_ROPE_INTERLEAVED */
            bool freq_mode;          /* True => on-the-fly frequency mode */
        } rope_qk;
        struct {
            velri_linear_desc desc;  /* Shared linear dtype & scale config across Q, K, V */
            uint32_t n_heads;        /* Q heads */
            uint32_t n_kv_heads;     /* K/V heads */
            uint32_t head_dim;       /* Head dim D (q_dim = n_heads*D, kv_dim = n_kv_heads*D) */
            size_t rotary_dim;       /* RoPE rotary dim (used when has_rope == true) */
            size_t pos_offset;       /* Static RoPE position offset */
            velri_rope_mode rope_mode;
            bool has_rope;           /* True => includes in-place RoPE on Q and K */
            bool freq_mode;          /* True => on-the-fly frequency mode */
        } qkv_proj;
        struct {
            velri_linear_desc desc;  /* Shared linear dtype & scale config across Gate and Up */
            velri_act_kind act_kind;
            float clamp_limit;       /* 0.0f => unclamped; > 0 => symmetric [-limit, +limit] */
            bool quantize_out;       /* True => trailing F32->I8 row-quant epilogue */
        } gated_mlp;
        struct {
            velri_linear_desc desc;  /* Linear dtype & scale config for residual projection */
        } linear_residual;
        struct {
            uint32_t num_streams;    /* Number of parallel streams G >= 1 */
            float eps;               /* Grouped RMSNorm epsilon (> 0) */
            bool unit_offset;        /* Grouped RMSNorm unit_offset */
            float down_scale;        /* Pre-SiLU scale on down projection (e.g. 1/G) */
            float inject_in_scale;   /* Pre-sigmoid scale on injection gate (e.g. 1/G) */
            float inject_out_scale;  /* Post-sigmoid scale on injection gate (e.g. 2.0f) */
            bool has_inject;         /* True => inputs[4]=w_inject, outputs[1]=out_inject */
        } stream_mix;
        struct {
            uint32_t num_streams;    /* Number of parallel streams G >= 1 */
        } stream_combine;
        struct {
            velri_dtype w_dtype;     /* Shared weight dtype for w_b and w_a (F32/F16/BF16) */
        } recurrent_gate;
        struct {
            uint32_t kernel_size;    /* Causal depthwise conv kernel width (>= 1) */
            uint32_t dilation;       /* Causal dilation (>= 1) */
            velri_act_kind act_kind; /* Trailing elementwise activation */
        } conv1d_act;
        struct {
            uint32_t num_groups;     /* Number of normalized groups/heads G >= 1 */
            float eps;               /* Per-group RMSNorm epsilon (> 0) */
            bool unit_offset;        /* RMSNorm weight unit_offset */
            velri_act_kind act_kind; /* Gate activation applied to z */
        } gated_rmsnorm;
        struct {
            uint32_t n_heads;      /* Indexer query heads (>= 1) */
            uint32_t head_dim;     /* Indexer head dim (>= 1) */
            uint32_t k;            /* Number of top blocks to select (>= 1) */
            uint32_t kv_block_div; /* Compression ratio (>= 1) */
            uint32_t max_ctx;      /* Logical max_ctx (0 => k_pool.dims[0] * kv_block_div) */
            float scale;           /* Dot-product scale (> 0) */
            float out_scale;       /* Head-mean reduction scale (e.g. 1.0f / n_heads) */
            bool kv_causal;        /* Per-token causal active block limit */
        } sparse_index_topk;
    } attr;
} velri_graph_region;

typedef struct {
    velri_region_kind kind;
    uint32_t num_inputs;
    uint32_t num_outputs;
    bool input_present[VELRI_REGION_MAX_INPUTS];
    velri_tensor_view inputs[VELRI_REGION_MAX_INPUTS];
    velri_tensor_view outputs[VELRI_REGION_MAX_OUTPUTS];
    velri_graph_region raw;
} velri_resolved_region;

typedef struct {
    void *mem_handle;   /* Backend allocation handle (or host ptr on host-memory device) */
    size_t byte_offset; /* Arena offset + tensor view byte_offset */
    size_t byte_size;   /* Valid bound byte size from offset 0 of allocation */
    bool is_host_ptr;   /* True if `mem_handle` is a direct host pointer */
} velri_buffer_binding;

/* Descriptor for one logical sequence inside a ragged continuous batch (`num_seqs > 0`). */
typedef struct {
    uint32_t token_offset;    /* First row of this sequence in the packed [T, ...] batch */
    uint32_t seq_len;         /* Active tokens appended for this sequence (>= 1) */
    uint32_t kv_len;          /* Valid KV tokens committed BEFORE this step */
    uint32_t pos_offset;      /* Starting absolute/rotary position for this sequence */
    uint32_t block_table_off; /* First entry in `block_table[]` for this sequence */
    uint32_t num_blocks;      /* Allocated KV blocks (>= ceil((kv_len + seq_len) / kv_block_size)) */
} velri_batch_seq_desc;

typedef struct {
    size_t pos_offset_override;
    bool has_pos_offset;
    size_t seq_len_override; /* Dynamic active rows 1..max_seq_len (must be >= 1 when has_seq_len) */
    bool has_seq_len;
    size_t kv_len_override;  /* Valid KV cache length BEFORE appending this step's tokens */
    bool has_kv_len;
    bool skip_outputs;       /* True => stop after last VELRI_STORAGE_STATE write & skip OUTPUT copy */
    /* Optional greedy argmax sink: when non-null and the plan has a single F32 OUTPUT storage,
     * backends supporting device-side argmax may write the winning index (>= 0) directly and
     * skip transferring the full logits buffer to RAM (otherwise left at -1). */
    int32_t *output_argmax_out;
    /* Optional zero-copy output borrow sink: when non-null and the plan has a single OUTPUT
     * storage backed by a direct host-mapped captured readback buffer, the executor stores that
     * read-only pointer here and skips copying into the user-bound host buffer (valid until the
     * next mutating call or slot destroy). Left nullptr if no direct readback borrow applied. */
    const void **output_borrow_out;
    /* Optional ragged continuous batch with block-paged KV cache (all zero/null for single-seq):
     *   - `seqs[0..num_seqs-1]` tightly partitions `[0..seq_len_override)`.
     *   - `block_table[0..block_table_len-1]` maps `(seq, logical_block)` -> physical KV block ID
     *     inside the plan's shared STATE KV cache (`phys_row = block_id * kv_block_size + off`).
     *   - `kv_block_size` must be a power of two (e.g. 16). */
    const velri_batch_seq_desc *seqs;
    uint32_t num_seqs;
    const uint32_t *block_table;
    uint32_t block_table_len;
    uint32_t kv_block_size;
} velri_step_params;

typedef struct {
    atomic_bool cancelled;
} velri_cancel_token;

static inline void velri_cancel_init(velri_cancel_token *tok) {
    if (tok) atomic_init(&tok->cancelled, false);
}
static inline void velri_cancel_clear(velri_cancel_token *tok) {
    if (tok) atomic_store_explicit(&tok->cancelled, false, memory_order_release);
}
static inline void velri_cancel_request(velri_cancel_token *tok) {
    if (tok) atomic_store_explicit(&tok->cancelled, true, memory_order_release);
}
static inline bool velri_cancel_is_requested(const velri_cancel_token *tok) {
    return tok ? atomic_load_explicit(&tok->cancelled, memory_order_acquire) : false;
}

/* Generic key-value backend option parsed and validated exclusively by the owning backend brick. */
typedef struct {
    const char *backend_name; /* Target backend name (e.g. "cpu", "vulkan", "metal") */
    const char *key;          /* Backend-private option key */
    const char *value;        /* Option value as UTF-8 string */
} velri_backend_option;

typedef struct {
    size_t offset;
    size_t bytes;
} velri_io_range;

/* Optional readback descriptor passed to `capture_graph` for final-batch output staging. */
typedef struct {
    void *io_arena;
    velri_io_range range;
    uint32_t argmax_count; /* >0 => also capture device-side F32 argmax tail for greedy decode */
} velri_capture_readback;

/* Backend-native immutable weight packing layout descriptor. */
typedef struct {
    size_t bytes;
    uint32_t channels;
    uint32_t depth;
    uint32_t stride;
} velri_weight_packing;

typedef enum {
    VELRI_BACKEND_TIER_0 = 0, /* Pure 20 MatOps (+ optional VELRI_OP_CUSTOM provider) */
    VELRI_BACKEND_TIER_1 = 1, /* T0 + VELRI_REGION_SDPA */
    VELRI_BACKEND_TIER_2 = 2  /* T1 + ADD_RMSNORM, NORM_QUANT, GATED_ACT */
} velri_backend_tier;

typedef struct {
    char backend_name[32];
    char device_name[128];
    char variant_info[64]; /* Optional backend-reported ISA/variant tag (e.g. "avx512", "vulkan1.3") */
    uint32_t local_index;
    bool is_host_memory;             /* Device directly executes on host RAM pointers */
    bool is_uma;                     /* Shares physical RAM pool with host */
    bool mem_total_known;            /* False if driver does not report reliable memory size */
    size_t mem_total_bytes;          /* 0 if !mem_total_known */
    size_t min_align_bytes;          /* Required base allocation alignment */
    size_t max_alloc_bytes;          /* Max single device memory allocation (0 => unlimited) */
    size_t max_buffer_bytes;         /* Max single buffer object size (0 => unlimited) */
    uint32_t worker_count;           /* Host worker pool size including caller; 0 on accelerators */
    size_t max_readback_bytes;       /* Max mapped readback window for captured graphs (0 => disabled) */
    uint32_t preferred_prefill_chunk; /* Optional backend-configured prefill chunk size (0 => default) */
    bool supports_direct_host_access; /* Device kernels can directly access shared/imported host RAM */
    bool supports_host_ptr_import;    /* Device can zero-copy import aligned host pointers (UVA) */
    size_t host_ptr_import_align;     /* Required alignment for host pointer import (0 => unsupported) */
    size_t direct_host_budget_bytes;  /* Max host-visible direct-access heap budget (0 => unknown) */
    bool supports_async_transfer;     /* Device supports async RAM -> device DMA overlapping compute */
    velri_backend_tier tier;          /* Highest conformance tier implemented by this device (T0..T2) */
    uint32_t supported_regions_mask;  /* Bitmask of (1U << velri_region_kind) where at least one
                                       * instance of the kind lowers natively; query_region decides
                                       * per instance. */
} velri_device_caps;

typedef struct velri_backend_device velri_backend_device;
typedef struct velri_prepared_op velri_prepared_op;
typedef struct velri_completion velri_completion;
typedef struct velri_captured_graph velri_captured_graph;

typedef struct {
    const velri_resolved_op *op;          /* Non-null for standard MatOp execution */
    const velri_resolved_region *region;  /* Non-null for lowered semantic region execution */
    const velri_prepared_op *prepared;
    const velri_buffer_binding *inputs;
    uint32_t num_inputs;
    const velri_buffer_binding *outputs;
    uint32_t num_outputs;
    const velri_step_params *params;
    /* DAG barrier hint (default false => conservative barrier before item; true => planner proved
     * zero RAW/WAR/WAW hazard against preceding un-barriered items in this batch). */
    bool no_barrier_before;
    /* True when one or more immutable weight inputs were packed via `pack_weight`. */
    bool uses_packed_weight;
    /* Bitmask of input indices `i` whose bound weight storage was packed via `pack_weight`. */
    uint32_t packed_inputs_mask;
    /* Bitmask of output indices `o` backed by batch-local SCRATCH whose lifetime ends within the current batch (safe for backend capture elision when no later batch item reads it). */
    uint32_t dead_outputs_mask;
} velri_submit_item;

/*
 * Resource-safety contract for `submit` / `submit_batch`:
 *   - Async backends (`wait != nullptr` and `destroy_completion != nullptr`):
 *     - Pre-accept rejection: returns error AND sets `*out_completion = nullptr`.
 *     - Acceptance (incl. partial-accept error): sets `*out_completion != nullptr`;
 *       the runtime ALWAYS calls `wait` and `destroy_completion` before releasing buffers.
 *   - Sync backends (`wait == nullptr` and `destroy_completion == nullptr`):
 *     - Always leaves `*out_completion = nullptr`. Returning `VELRI_OK` or `VELRI_ERR_EXEC`
 *       means work ran; returning `VELRI_ERR_INVALID`/`UNSUPPORTED`/`OVERFLOW` is pre-accept.
 */
typedef struct velri_backend_vtable {
    /* 1. Registration */
    const char *name;
    uint32_t contract_version;
    velri_status (*validate_option)(const char *key, const char *value, char *err_msg,
                                    size_t err_cap); /* opt */
    bool (*option_compatible)(const char *key, const char *active_or_null,
                              const char *requested); /* opt */
    velri_status (*enumerate_devices)(uint32_t *out_count);

    /* 2. Device */
    velri_status (*open_device)(uint32_t local_index, const velri_backend_option *opts,
                                uint32_t num_opts, velri_backend_device **out_dev);
    velri_status (*query_caps)(const velri_backend_device *dev, velri_device_caps *out_caps);
    void (*close_device)(velri_backend_device *dev);

    /* 3. Memory & Optional Native Weight Packing */
    velri_status (*alloc)(velri_backend_device *dev, size_t bytes, size_t align,
                          velri_arena_kind arena_kind, void **out_mem_handle);
    void (*free)(velri_backend_device *dev, void *mem_handle);
    velri_status (*copy_to_ram)(velri_backend_device *dev, void *dst_ram,
                                const velri_buffer_binding *src, size_t bytes);
    velri_status (*copy_from_ram)(velri_backend_device *dev, const velri_buffer_binding *dst,
                                  const void *src_ram, size_t bytes);
    velri_status (*zero_mem)(velri_backend_device *dev, void *mem_handle, size_t bytes); /* opt */
    /* Optional per-backend thread-local allocation counter (queried once per backend, not per device). */
    uint64_t (*query_alloc_count)(const velri_backend_device *dev);                      /* opt */
    bool (*describe_weight_pack)(const velri_backend_device *dev, const velri_resolved_op *op,
                                 uint32_t input_idx, velri_weight_packing *out); /* opt pair */
    bool (*describe_region_weight_pack)(const velri_backend_device *dev,
                                        const velri_resolved_region *region, uint32_t input_idx,
                                        velri_weight_packing *out); /* opt (requires pack_weight) */
    void (*pack_weight)(const velri_backend_device *dev, const velri_weight_packing *packing,
                        const void *source, void *dst); /* opt pair */

    /* 4. Preparation */
    velri_status (*query_operation)(const velri_backend_device *dev, const velri_resolved_op *op);
    velri_status (*query_region)(const velri_backend_device *dev,
                                 const velri_resolved_region *region); /* opt */
    velri_status (*prepare_op)(velri_backend_device *dev, const velri_resolved_op *op,
                               velri_prepared_op **out_prepared);                       /* opt */
    velri_status (*prepare_region)(velri_backend_device *dev, const velri_resolved_region *region,
                                   velri_prepared_op **out_prepared);                   /* opt */
    void (*destroy_prepared_op)(velri_backend_device *dev, velri_prepared_op *prepared); /* opt */

    /* 5. Execution */
    velri_status (*submit)(velri_backend_device *dev, const velri_submit_item *item,
                           velri_completion **out_completion);
    velri_status (*submit_batch)(velri_backend_device *dev, const velri_submit_item *items,
                                 uint32_t count, velri_completion **out_completion); /* opt */

    /* 6. Completion (optional pair for asynchronous backends) */
    velri_status (*wait)(velri_backend_device *dev, velri_completion *comp);
    void (*destroy_completion)(velri_backend_device *dev, velri_completion *comp);

    /* 7. Optional Persistent Launch-Graph Capture (all 3 provided together or all nullptr) */
    velri_status (*capture_graph)(velri_backend_device *dev, const velri_submit_item *items,
                                  uint32_t count, const velri_capture_readback *readback,
                                  const void **out_readback_ptr,
                                  velri_captured_graph **out_graph); /* opt */
    void (*destroy_captured_graph)(velri_backend_device *dev,
                                   velri_captured_graph *graph); /* opt */
    velri_status (*replay_graph)(velri_backend_device *dev, velri_captured_graph *graph,
                                 const velri_step_params *params,
                                 velri_completion **out_completion); /* opt */

    /* 8. Optional Zero-Copy Direct Host Access (UVA), Async Transfer & Device Argmax Hooks */
    velri_status (*alloc_shared_host)(velri_backend_device *dev, size_t bytes, size_t align,
                                      void **out_mem_handle, void **out_host_ptr); /* opt */
    velri_status (*import_host_ptr)(velri_backend_device *dev, const void *host_ptr, size_t bytes,
                                    bool read_only, void **out_mem_handle,
                                    size_t *out_base_offset); /* opt */
    velri_status (*copy_from_ram_async)(velri_backend_device *dev, const velri_buffer_binding *dst,
                                        const void *src_ram, size_t bytes); /* opt */
    velri_status (*copy_uva_to_device_async)(velri_backend_device *dev,
                                             const velri_buffer_binding *dst,
                                             const velri_buffer_binding *src_uva,
                                             size_t bytes); /* opt */
    velri_status (*argmax_f32)(velri_backend_device *dev, const velri_buffer_binding *src,
                               uint32_t count, int32_t *out_index); /* opt */

    /* 9. Optional Program-Scoped Device Options (Contract v4) */
    velri_status (*apply_program_options)(const velri_backend_device *dev,
                                          const velri_backend_option *opts, uint32_t num_opts,
                                          velri_device_caps *io_caps); /* opt */
} velri_backend_vtable;

/* Runtime context owning statically or dynamically registered backends and open devices. */
typedef struct velri_context velri_context;

typedef struct {
    const velri_backend_option *options;
    uint32_t num_options;
    const char *const *enabled_backends; /* Optional allowlist; nullptr => open all built-in backends */
    uint32_t num_enabled_backends;
} velri_context_config;

velri_status velri_context_create(const velri_context_config *cfg, velri_context **out_ctx);
void velri_context_destroy(velri_context *ctx);

velri_status velri_context_register_backend(velri_context *ctx, const velri_backend_vtable *vtable);
velri_status velri_context_register_backend_with_options(velri_context *ctx,
                                                         const velri_backend_vtable *vtable,
                                                         const velri_backend_option *opts,
                                                         uint32_t num_opts);

/* Query & validate built-in backend bricks without hardcoding backend names in callers. */
bool velri_builtin_backend_exists(const char *backend_name);
velri_status velri_backend_validate_option(const char *backend_name, const char *key,
                                           const char *value, char *err_msg, size_t err_cap);
bool velri_backend_option_compatible(const char *backend_name, const char *key,
                                     const char *active_or_null, const char *requested);

uint32_t velri_context_device_count(const velri_context *ctx);
velri_status velri_context_device_caps(const velri_context *ctx, velri_device_id device_id,
                                       velri_device_caps *out_caps);
velri_status velri_context_device_caps_with_options(const velri_context *ctx,
                                                    velri_device_id device_id,
                                                    const velri_backend_option *opts,
                                                    uint32_t num_opts,
                                                    velri_device_caps *out_caps);
velri_status velri_context_find_device(const velri_context *ctx, const char *backend_name,
                                       uint32_t local_index, velri_device_id *out_device_id);

#endif /* VELRI_LIB_BACKEND_H */
