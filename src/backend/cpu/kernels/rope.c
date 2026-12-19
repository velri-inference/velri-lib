#include "common.h"

static inline void rope_apply_head_f32(const float *xh, float *yh, const float *cos_row,
                                       const float *sin_row, uint32_t head_dim, uint32_t rotary_dim,
                                       uint32_t mode, uint32_t pairs) {
    uint32_t half_rot = rotary_dim >> 1u;
    if (mode == 0u) {
        uint32_t i = 0u;
        for (; i + VELRI_VEC_F32 <= pairs; i += VELRI_VEC_F32) {
            vf32_t x0 = v_load_f32(xh + i);
            vf32_t x1 = v_load_f32(xh + half_rot + i);
            vf32_t vc = v_load_f32(cos_row + i);
            vf32_t vs = v_load_f32(sin_row + i);
            vf32_t y0, y1;
            v_rope_rotate_pair(x0, x1, vc, vs, &y0, &y1);
            v_store_f32(yh + i, y0);
            v_store_f32(yh + half_rot + i, y1);
        }
        for (; i < pairs; ++i) {
            float y0, y1;
            rope_rotate_pair(xh[i], xh[i + half_rot], cos_row[i], sin_row[i], &y0, &y1);
            yh[i] = y0;
            yh[i + half_rot] = y1;
        }
    } else {
        uint32_t i = 0u;
        for (; i + VELRI_VEC_F32 <= pairs; i += VELRI_VEC_F32) {
            float bx0[VELRI_VEC_F32], bx1[VELRI_VEC_F32];
            for (uint32_t k = 0u; k < VELRI_VEC_F32; ++k) {
                uint32_t idx = (i + k) << 1u;
                bx0[k] = xh[idx];
                bx1[k] = xh[idx + 1u];
            }
            vf32_t x0 = v_load_f32(bx0);
            vf32_t x1 = v_load_f32(bx1);
            vf32_t vc = v_load_f32(cos_row + i);
            vf32_t vs = v_load_f32(sin_row + i);
            vf32_t y0, y1;
            v_rope_rotate_pair(x0, x1, vc, vs, &y0, &y1);
            float by0[VELRI_VEC_F32], by1[VELRI_VEC_F32];
            v_store_f32(by0, y0);
            v_store_f32(by1, y1);
            for (uint32_t k = 0u; k < VELRI_VEC_F32; ++k) {
                uint32_t idx = (i + k) << 1u;
                yh[idx] = by0[k];
                yh[idx + 1u] = by1[k];
            }
        }
        for (; i < pairs; ++i) {
            uint32_t i0 = i << 1u;
            float y0, y1;
            rope_rotate_pair(xh[i0], xh[i0 + 1u], cos_row[i], sin_row[i], &y0, &y1);
            yh[i0] = y0;
            yh[i0 + 1u] = y1;
        }
    }
    if (yh != xh && rotary_dim < head_dim) {
        uint32_t i = rotary_dim;
        for (; i + VELRI_VEC_F32 <= head_dim; i += VELRI_VEC_F32) {
            v_store_f32(yh + i, v_load_f32(xh + i));
        }
        for (; i < head_dim; ++i) {
            yh[i] = xh[i];
        }
    }
}

static inline void rope_apply_head_bf16(const uint16_t *xh, uint16_t *yh, const float *cos_row,
                                        const float *sin_row, uint32_t head_dim,
                                        uint32_t rotary_dim, uint32_t mode, uint32_t pairs) {
    uint32_t half_rot = rotary_dim >> 1u;
    if (mode == 0u) {
        uint32_t i = 0u;
        for (; i + VELRI_VEC_F32 <= pairs; i += VELRI_VEC_F32) {
            vf32_t x0 = v_load_bf16_f32(xh + i);
            vf32_t x1 = v_load_bf16_f32(xh + half_rot + i);
            vf32_t vc = v_load_f32(cos_row + i);
            vf32_t vs = v_load_f32(sin_row + i);
            vf32_t y0, y1;
            v_rope_rotate_pair(x0, x1, vc, vs, &y0, &y1);
            v_store_f32_bf16(yh + i, y0);
            v_store_f32_bf16(yh + half_rot + i, y1);
        }
        for (; i < pairs; ++i) {
            float y0, y1;
            rope_rotate_pair(bf16_to_f32(xh[i]), bf16_to_f32(xh[i + half_rot]), cos_row[i],
                             sin_row[i], &y0, &y1);
            yh[i] = f32_to_bf16(y0);
            yh[i + half_rot] = f32_to_bf16(y1);
        }
    } else {
        uint32_t i = 0u;
        for (; i + VELRI_VEC_F32 <= pairs; i += VELRI_VEC_F32) {
            uint16_t hx0[VELRI_VEC_F32], hx1[VELRI_VEC_F32];
            for (uint32_t k = 0u; k < VELRI_VEC_F32; ++k) {
                uint32_t idx = (i + k) << 1u;
                hx0[k] = xh[idx];
                hx1[k] = xh[idx + 1u];
            }
            vf32_t x0 = v_load_bf16_f32(hx0);
            vf32_t x1 = v_load_bf16_f32(hx1);
            vf32_t vc = v_load_f32(cos_row + i);
            vf32_t vs = v_load_f32(sin_row + i);
            vf32_t y0, y1;
            v_rope_rotate_pair(x0, x1, vc, vs, &y0, &y1);
            uint16_t hy0[VELRI_VEC_F32], hy1[VELRI_VEC_F32];
            v_store_f32_bf16(hy0, y0);
            v_store_f32_bf16(hy1, y1);
            for (uint32_t k = 0u; k < VELRI_VEC_F32; ++k) {
                uint32_t idx = (i + k) << 1u;
                yh[idx] = hy0[k];
                yh[idx + 1u] = hy1[k];
            }
        }
        for (; i < pairs; ++i) {
            uint32_t i0 = i << 1u;
            float y0, y1;
            rope_rotate_pair(bf16_to_f32(xh[i0]), bf16_to_f32(xh[i0 + 1u]), cos_row[i], sin_row[i],
                             &y0, &y1);
            yh[i0] = f32_to_bf16(y0);
            yh[i0 + 1u] = f32_to_bf16(y1);
        }
    }
    if (yh != xh && rotary_dim < head_dim) {
        memcpy(yh + rotary_dim, xh + rotary_dim,
               (size_t)(head_dim - rotary_dim) * sizeof(uint16_t));
    }
}

void VELRI_CPU_FN(rope_f32)(const float *x, uint32_t tok_sx, uint32_t head_sx,
                            const float *cos_tbl, const float *sin_tbl, float *y, uint32_t tok_sy,
                            uint32_t head_sy, uint32_t t0, uint32_t t1, uint32_t n_heads,
                            uint32_t head_dim, uint32_t rotary_dim, uint32_t pos_offset,
                            uint32_t mode, uint32_t pairs) {
    uint64_t half_rot = (uint64_t)(rotary_dim >> 1u);
    for (uint32_t t = t0; t < t1; ++t) {
        uint64_t cs_off = ((uint64_t)pos_offset + (uint64_t)t) * half_rot;
        const float *cr = (half_rot > 0ull) ? (cos_tbl + cs_off) : nullptr;
        const float *sr = (half_rot > 0ull) ? (sin_tbl + cs_off) : nullptr;
        uint64_t x_tok = (uint64_t)t * (uint64_t)tok_sx;
        uint64_t y_tok = (uint64_t)t * (uint64_t)tok_sy;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            rope_apply_head_f32(x + x_tok + (uint64_t)h * (uint64_t)head_sx,
                                y + y_tok + (uint64_t)h * (uint64_t)head_sy, cr, sr, head_dim,
                                rotary_dim, mode, pairs);
        }
    }
}

void VELRI_CPU_FN(rope_bf16)(const uint16_t *x, uint32_t tok_sx, uint32_t head_sx,
                             const float *cos_tbl, const float *sin_tbl, uint16_t *y,
                             uint32_t tok_sy, uint32_t head_sy, uint32_t t0, uint32_t t1,
                             uint32_t n_heads, uint32_t head_dim, uint32_t rotary_dim,
                             uint32_t pos_offset, uint32_t mode, uint32_t pairs) {
    uint64_t half_rot = (uint64_t)(rotary_dim >> 1u);
    for (uint32_t t = t0; t < t1; ++t) {
        uint64_t cs_off = ((uint64_t)pos_offset + (uint64_t)t) * half_rot;
        const float *cr = (half_rot > 0ull) ? (cos_tbl + cs_off) : nullptr;
        const float *sr = (half_rot > 0ull) ? (sin_tbl + cs_off) : nullptr;
        uint64_t x_tok = (uint64_t)t * (uint64_t)tok_sx;
        uint64_t y_tok = (uint64_t)t * (uint64_t)tok_sy;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            rope_apply_head_bf16(x + x_tok + (uint64_t)h * (uint64_t)head_sx,
                                 y + y_tok + (uint64_t)h * (uint64_t)head_sy, cr, sr, head_dim,
                                 rotary_dim, mode, pairs);
        }
    }
}
