#ifndef VELRI_VK_REDUCTIONS_WIDE_GLSL
#define VELRI_VK_REDUCTIONS_WIDE_GLSL

/*
 * Wide / 32-lane partition GPU workgroup reduction primitives (subgroup-size agnostic).
 * Allocates 1 KiB of workgroup shared memory (`g_part32_buf[256]`).
 * Callers MUST define `VK_NEED_SUBGROUP_ARITH` before `#include "vk_common.glsl"`.
 */

#ifndef VK_NEED_SUBGROUP_ARITH
#error "reductions_wide.glsl requires VK_NEED_SUBGROUP_ARITH defined before vk_common.glsl"
#endif

const uint kWideWgSize = 256u;
const uint kWideMaxWaves = 64u;
shared float g_part32_buf[kWideWgSize];

float part32_reduce_sum(float val, uint tid, uint part, uint lane) {
    if (gl_SubgroupSize == 32u) {
        return subgroupAdd(val);
    }
    g_part32_buf[tid] = val;
    wg_barrier();
    if (lane < 16u) g_part32_buf[tid] += g_part32_buf[tid + 16u];
    wg_barrier();
    if (lane < 8u)  g_part32_buf[tid] += g_part32_buf[tid + 8u];
    wg_barrier();
    if (lane < 4u)  g_part32_buf[tid] += g_part32_buf[tid + 4u];
    wg_barrier();
    if (lane < 2u)  g_part32_buf[tid] += g_part32_buf[tid + 2u];
    wg_barrier();
    if (lane == 0u) g_part32_buf[tid] += g_part32_buf[tid + 1u];
    wg_barrier();
    float res = g_part32_buf[part << 5u];
    wg_barrier();
    return res;
}

float part32_cross_sum(float val, uint tid, uint part, uint lane, uint num_parts) {
    g_part32_buf[tid] = val;
    wg_barrier();
    float sum = 0.0f;
    if (part == 0u) {
        for (uint p = 0u; p < num_parts; ++p) {
            sum += g_part32_buf[(p << 5u) + lane];
        }
    }
    wg_barrier();
    return sum;
}

void wg_reduce_sum4(float v0, float v1, float v2, float v3, uint tid,
                    out float r0, out float r1, out float r2, out float r3)
{
    float w0 = subgroupAdd(v0);
    float w1 = subgroupAdd(v1);
    float w2 = subgroupAdd(v2);
    float w3 = subgroupAdd(v3);

    uint lane_cnt = gl_SubgroupSize;
    if (lane_cnt >= kWideWgSize) {
        r0 = w0;
        r1 = w1;
        r2 = w2;
        r3 = w3;
        return;
    }

    uint nwaves = kWideWgSize / lane_cnt;
    uint wid = tid / lane_cnt;
    if (subgroupElect()) {
        g_part32_buf[0u * kWideMaxWaves + wid] = w0;
        g_part32_buf[1u * kWideMaxWaves + wid] = w1;
        g_part32_buf[2u * kWideMaxWaves + wid] = w2;
        g_part32_buf[3u * kWideMaxWaves + wid] = w3;
    }
    wg_barrier();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint w = 0u; w < nwaves; ++w) {
        a0 += g_part32_buf[0u * kWideMaxWaves + w];
        a1 += g_part32_buf[1u * kWideMaxWaves + w];
        a2 += g_part32_buf[2u * kWideMaxWaves + w];
        a3 += g_part32_buf[3u * kWideMaxWaves + w];
    }
    wg_barrier();
    r0 = a0;
    r1 = a1;
    r2 = a2;
    r3 = a3;
}

#endif /* VELRI_VK_REDUCTIONS_WIDE_GLSL */
