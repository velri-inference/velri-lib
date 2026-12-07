#ifndef VELRI_VK_CONSTANTS_H
#define VELRI_VK_CONSTANTS_H

/*
 * Single source of truth for Vulkan C23 <-> GLSL ABI layout constants.
 * Included by both `backend.h` (C23) and Vulkan GLSL 460 compute shaders.
 *
 * Each indirect SDPA layer entry is 12 uint32s (48 bytes):
 *   [0..2]  : Split-KV partials VkDispatchIndirectCommand (byte offset 0)
 *   [3..5]  : Split-KV reduce   VkDispatchIndirectCommand (byte offset 12)
 *   [6..8]  : Single-decode     VkDispatchIndirectCommand (byte offset 24)
 *   [9]     : runtime n_splits
 *   [10]    : runtime value_slices
 *   [11]    : runtime group_heads
 */
#define VELRI_VK_SDPA_IND_SPLIT_UINTS   0U
#define VELRI_VK_SDPA_IND_REDUCE_UINTS  3U
#define VELRI_VK_SDPA_IND_SINGLE_UINTS  6U
#define VELRI_VK_SDPA_IND_SPLITS_WORD   9U
#define VELRI_VK_SDPA_IND_SLICES_WORD   10U
#define VELRI_VK_SDPA_IND_GROUP_WORD    11U
#define VELRI_VK_SDPA_IND_ENTRY_UINTS   12U

/* Vulkan-internal LinearArgs.flags bits (disjoint from VELRI_MATH_EP_FLAG_*). */
#define VELRI_VK_LIN_FLAG_ACT_GELU      (1U << 17U)

#endif /* VELRI_VK_CONSTANTS_H */
