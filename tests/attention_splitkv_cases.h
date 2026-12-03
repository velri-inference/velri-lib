#ifndef VELRI_TEST_ATTENTION_SPLITKV_CASES_H
#define VELRI_TEST_ATTENTION_SPLITKV_CASES_H

#include "velri_lib/types.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *label;
    uint32_t nh;
    uint32_t nkvh;
    uint32_t hd;
    size_t max_t;
    size_t max_ctx;
    size_t prefill_t;
    size_t num_decode_steps;
    uint32_t sliding_window;
    bool causal;
    bool same_kv_cache;
    size_t cache_pad;
    bool inplace_q;
    uint64_t seed;
    velri_dtype cache_type;
    bool allow_f16_matmul;
} velri_test_attn_splitkv_case;

/*
 * Single source of truth for Split-KV reference cases verified against the CPU reference in
 * `test_kernels.c` and asserted to choose `n_splits > 1` (policy, uncaptured encoder, and
 * captured GPU indirect dispatch) in `test_vulkan_splitkv.c`.
 */
static const velri_test_attn_splitkv_case k_velri_test_attn_splitkv_cases[] = {
    /* 15e. FlashDecoding Split-KV long-context decode (kv_len=513..516 >= 512, GQA 4Q/2KV) */
    {"attn_splitkv_long516_hd64", 4U, 2U, 64U, 512U, 576U, 512U, 4U, 0U, true, false, 0U, false,
     0xA77E0005ULL, VELRI_DTYPE_F32, false},

    /* 15f. FlashDecoding Split-KV with sliding window = 520 (kv_len=541..543 > 520 >= 512) */
    {"attn_splitkv_win520_hd64", 4U, 2U, 64U, 540U, 600U, 540U, 3U, 520U, true, false, 0U, false,
     0xA77E0006ULL, VELRI_DTYPE_F32, false},

    /* d=128 F32 ragged flash prefill (513 rows) + Split-KV decode (kv_len=514..515 >= 512) */
    {"attn_flash_hd128", 4U, 2U, 128U, 513U, 528U, 513U, 2U, 0U, true, false, 0U, false,
     0xA77E0013ULL, VELRI_DTYPE_F32, false},

    /* Several short odd-sized prompt chunks accumulate a prefix > 513-key sliding window with
     * padded cache & unaligned output stride, then run F32 sliced Split-KV decode (eff_kv=513). */
    {"attn_prefill_split_window", 6U, 2U, 64U, 33U, 563U, 559U, 2U, 513U, true, false, 4U, false,
     0xA77E0015ULL, VELRI_DTYPE_F32, false},

    /* F16-KV ragged flash prefill (513 rows) + grouped Split-KV decode (GQA-3, kv_len=514..516) */
    {"attn_half_cache_flash", 6U, 2U, 64U, 513U, 568U, 513U, 3U, 0U, true, false, 0U, false,
     0xA77E0020ULL, VELRI_DTYPE_F16, false},

    /* F16-KV d=128 GQA-2 crossing 4096: exercises both `grouped_decode_d128<2>` (kv<=4096) and
     * `grouped_decode_partition<2,128>` (kv>4096) against the CPU reference. */
    {"attn_half_grouped_split_d128_cross4096", 4U, 2U, 128U, 1U, 4128U, 4093U, 9U, 0U, true, false,
     8U, false, 0xA77E002AULL, VELRI_DTYPE_F16, false},
};

#endif /* VELRI_TEST_ATTENTION_SPLITKV_CASES_H */
