#ifndef VELRI_VK_REDUCTIONS_GLSL
#define VELRI_VK_REDUCTIONS_GLSL

/*
 * Shared GPU subgroup + workgroup reduction primitives (subgroup-size agnostic: 4..128).
 * Allocates 256 bytes of workgroup shared memory (`g_reduce_buf[64]`).
 * Callers MUST define `VK_NEED_SUBGROUP_ARITH` before `#include "vk_common.glsl"`.
 */

#ifndef VK_NEED_SUBGROUP_ARITH
#error "reductions.glsl requires VK_NEED_SUBGROUP_ARITH defined before vk_common.glsl"
#endif

const uint kMaxSubgroups = 64u;
shared float g_reduce_buf[kMaxSubgroups];

float wg_reduce_sum_impl(float val, uint tid, uint wg_size, bool reuse_barrier) {
    float wave_val = subgroupAdd(val);
    uint lane_count = gl_SubgroupSize;
    uint lane_id = gl_SubgroupInvocationID;
    uint wave_id = tid / lane_count;
    uint num_waves = (wg_size + lane_count - 1u) / lane_count;

    if (num_waves <= 1u) {
        return wave_val;
    }
    if (lane_id == 0u) {
        g_reduce_buf[wave_id] = wave_val;
    }
    wg_barrier();

    float res;
    if (num_waves <= lane_count) {
        float acc = (lane_id < num_waves) ? g_reduce_buf[lane_id] : 0.0f;
        res = subgroupAdd(acc);
        if (reuse_barrier) wg_barrier();
        return res;
    }

    if (wave_id == 0u) {
        float acc = 0.0f;
        for (uint i = lane_id; i < num_waves; i += lane_count) {
            acc += g_reduce_buf[i];
        }
        float total = subgroupAdd(acc);
        if (lane_id == 0u) {
            g_reduce_buf[0] = total;
        }
    }
    wg_barrier();
    res = g_reduce_buf[0];
    if (reuse_barrier) wg_barrier();
    return res;
}

float wg_reduce_sum(float val, uint tid, uint wg_size) {
    return wg_reduce_sum_impl(val, tid, wg_size, true);
}

float wg_reduce_sum_once(float val, uint tid, uint wg_size) {
    return wg_reduce_sum_impl(val, tid, wg_size, false);
}

float wg_reduce_max_impl(float val, uint tid, uint wg_size, bool reuse_barrier) {
    float wave_val = subgroupMax(val);
    uint lane_count = gl_SubgroupSize;
    uint lane_id = gl_SubgroupInvocationID;
    uint wave_id = tid / lane_count;
    uint num_waves = (wg_size + lane_count - 1u) / lane_count;

    if (num_waves <= 1u) {
        return wave_val;
    }
    if (lane_id == 0u) {
        g_reduce_buf[wave_id] = wave_val;
    }
    wg_barrier();

    float neg_inf = uintBitsToFloat(0xFF800000u);
    float res;
    if (num_waves <= lane_count) {
        float acc = (lane_id < num_waves) ? g_reduce_buf[lane_id] : neg_inf;
        res = subgroupMax(acc);
        if (reuse_barrier) wg_barrier();
        return res;
    }

    if (wave_id == 0u) {
        float acc = neg_inf;
        for (uint i = lane_id; i < num_waves; i += lane_count) {
            acc = max(acc, g_reduce_buf[i]);
        }
        float total = subgroupMax(acc);
        if (lane_id == 0u) {
            g_reduce_buf[0] = total;
        }
    }
    wg_barrier();
    res = g_reduce_buf[0];
    if (reuse_barrier) wg_barrier();
    return res;
}

float wg_reduce_max(float val, uint tid, uint wg_size) {
    return wg_reduce_max_impl(val, tid, wg_size, true);
}

float wg_reduce_max_once(float val, uint tid, uint wg_size) {
    return wg_reduce_max_impl(val, tid, wg_size, false);
}

#endif /* VELRI_VK_REDUCTIONS_GLSL */
