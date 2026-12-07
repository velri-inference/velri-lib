#include "common.h"

static inline void zero_row_f32(float *dst, uint32_t dim) {
    vf32_t vz = v_splat_f32(0.0f);
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= dim; c += VELRI_VEC_F32) {
        v_store_f32(dst + c, vz);
    }
    for (; c < dim; ++c) {
        dst[c] = 0.0f;
    }
}

static inline void copy_row_f32(const float *src, float *dst, uint32_t dim) {
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= dim; c += VELRI_VEC_F32) {
        v_store_f32(dst + c, v_load_f32(src + c));
    }
    for (; c < dim; ++c) {
        dst[c] = src[c];
    }
}

static inline void copy_row_f16_to_f32(const uint16_t *src, float *dst, uint32_t dim) {
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= dim; c += VELRI_VEC_F32) {
        v_store_f32(dst + c, v_load_f16_f32(src + c));
    }
    for (; c < dim; ++c) {
        dst[c] = f16_to_f32(src[c]);
    }
}

static inline void copy_row_bf16_to_f32(const uint16_t *src, float *dst, uint32_t dim) {
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= dim; c += VELRI_VEC_F32) {
        v_store_f32(dst + c, v_load_bf16_f32(src + c));
    }
    for (; c < dim; ++c) {
        dst[c] = bf16_to_f32(src[c]);
    }
}

static inline void copy_row_f32_to_f16(const float *src, uint16_t *dst, uint32_t dim) {
    uint32_t c = 0u;
    for (; c + VELRI_VEC_F32 <= dim; c += VELRI_VEC_F32) {
        v_store_f32_f16(dst + c, v_load_f32(src + c));
    }
    for (; c < dim; ++c) {
        dst[c] = f32_to_f16(src[c]);
    }
}

void VELRI_CPU_FN(embedding_f32)(const float *table, uint32_t table_stride, const int32_t *ids,
                                 uint32_t has_ids, uint32_t vocab, uint32_t pos_offset, float *out,
                                 uint32_t out_stride, uint32_t r0, uint32_t r1, uint32_t dim) {
    uint64_t ts64 = (uint64_t)table_stride;
    uint64_t os64 = (uint64_t)out_stride;
    uint64_t vocab64 = (uint64_t)vocab;

    if (has_ids != 0u) {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            int32_t raw_id = ids[r];
            if (raw_id >= 0 && (uint64_t)(uint32_t)raw_id < vocab64) {
                copy_row_f32(table + (uint64_t)(uint32_t)raw_id * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    } else {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            uint64_t idx64 = (uint64_t)pos_offset + (uint64_t)r;
            if (idx64 < vocab64) {
                copy_row_f32(table + idx64 * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    }
}

void VELRI_CPU_FN(embedding_f16_f32)(const uint16_t *table, uint32_t table_stride,
                                     const int32_t *ids, uint32_t has_ids, uint32_t vocab,
                                     uint32_t pos_offset, float *out, uint32_t out_stride,
                                     uint32_t r0, uint32_t r1, uint32_t dim) {
    uint64_t ts64 = (uint64_t)table_stride;
    uint64_t os64 = (uint64_t)out_stride;
    uint64_t vocab64 = (uint64_t)vocab;

    if (has_ids != 0u) {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            int32_t raw_id = ids[r];
            if (raw_id >= 0 && (uint64_t)(uint32_t)raw_id < vocab64) {
                copy_row_f16_to_f32(table + (uint64_t)(uint32_t)raw_id * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    } else {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            uint64_t idx64 = (uint64_t)pos_offset + (uint64_t)r;
            if (idx64 < vocab64) {
                copy_row_f16_to_f32(table + idx64 * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    }
}

void VELRI_CPU_FN(embedding_bf16_f32)(const uint16_t *table, uint32_t table_stride,
                                      const int32_t *ids, uint32_t has_ids, uint32_t vocab,
                                      uint32_t pos_offset, float *out, uint32_t out_stride,
                                      uint32_t r0, uint32_t r1, uint32_t dim) {
    uint64_t ts64 = (uint64_t)table_stride;
    uint64_t os64 = (uint64_t)out_stride;
    uint64_t vocab64 = (uint64_t)vocab;

    if (has_ids != 0u) {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            int32_t raw_id = ids[r];
            if (raw_id >= 0 && (uint64_t)(uint32_t)raw_id < vocab64) {
                copy_row_bf16_to_f32(table + (uint64_t)(uint32_t)raw_id * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    } else {
        for (uint32_t r = r0; r < r1; ++r) {
            float *dst = out + (uint64_t)r * os64;
            uint64_t idx64 = (uint64_t)pos_offset + (uint64_t)r;
            if (idx64 < vocab64) {
                copy_row_bf16_to_f32(table + idx64 * ts64, dst, dim);
            } else {
                zero_row_f32(dst, dim);
            }
        }
    }
}

void VELRI_CPU_FN(copy_last_row_f32)(const float *x, uint32_t x_stride, float *y, uint32_t src_row,
                                     uint32_t dim) {
    const float *src = x + (uint64_t)src_row * (uint64_t)x_stride;
    if (src == y) return;
    copy_row_f32(src, y, dim);
}

void VELRI_CPU_FN(kv_append_f32)(const float *k_in, uint32_t k_stride, const float *v_in,
                                 uint32_t v_stride, float *k_cache, uint32_t k_head_stride,
                                 uint32_t k_row_stride, float *v_cache, uint32_t v_head_stride,
                                 uint32_t v_row_stride, uint32_t same_kv_cache, uint32_t kvh0,
                                 uint32_t kvh1, uint32_t active_t, uint32_t kv_pos, uint32_t d_k,
                                 uint32_t d_v, uint32_t ring_cap) {
    uint64_t ks64 = (uint64_t)k_stride;
    uint64_t vs64 = (uint64_t)v_stride;
    uint64_t khs64 = (uint64_t)k_head_stride;
    uint64_t krs64 = (uint64_t)k_row_stride;
    uint64_t vhs64 = (uint64_t)v_head_stride;
    uint64_t vrs64 = (uint64_t)v_row_stride;
    uint64_t dk64 = (uint64_t)d_k;
    uint64_t dv64 = (uint64_t)d_v;
    uint64_t kvp64 = (uint64_t)kv_pos;
    uint64_t cap64 = (uint64_t)ring_cap;

    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        uint64_t k_head_base = (uint64_t)kvh * khs64;
        uint64_t k_in_head = (uint64_t)kvh * dk64;
        for (uint32_t t = 0u; t < active_t; ++t) {
            uint64_t pos64 = kvp64 + (uint64_t)t;
            uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
            const float *k_src = k_in + (uint64_t)t * ks64 + k_in_head;
            float *k_dst = k_cache + k_head_base + slot64 * krs64;
            copy_row_f32(k_src, k_dst, d_k);
        }
        if (same_kv_cache == 0u) {
            uint64_t v_head_base = (uint64_t)kvh * vhs64;
            uint64_t v_in_head = (uint64_t)kvh * dv64;
            for (uint32_t t = 0u; t < active_t; ++t) {
                uint64_t pos64 = kvp64 + (uint64_t)t;
                uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
                const float *v_src = v_in + (uint64_t)t * vs64 + v_in_head;
                float *v_dst = v_cache + v_head_base + slot64 * vrs64;
                copy_row_f32(v_src, v_dst, d_v);
            }
        }
    }
}

void VELRI_CPU_FN(kv_append_f16kv)(const float *k_in, uint32_t k_stride, const float *v_in,
                                   uint32_t v_stride, uint16_t *k_cache, uint32_t k_head_stride,
                                   uint32_t k_row_stride, uint16_t *v_cache, uint32_t v_head_stride,
                                   uint32_t v_row_stride, uint32_t same_kv_cache, uint32_t kvh0,
                                   uint32_t kvh1, uint32_t active_t, uint32_t kv_pos, uint32_t d_k,
                                   uint32_t d_v, uint32_t ring_cap) {
    uint64_t ks64 = (uint64_t)k_stride;
    uint64_t vs64 = (uint64_t)v_stride;
    uint64_t khs64 = (uint64_t)k_head_stride;
    uint64_t krs64 = (uint64_t)k_row_stride;
    uint64_t vhs64 = (uint64_t)v_head_stride;
    uint64_t vrs64 = (uint64_t)v_row_stride;
    uint64_t dk64 = (uint64_t)d_k;
    uint64_t dv64 = (uint64_t)d_v;
    uint64_t kvp64 = (uint64_t)kv_pos;
    uint64_t cap64 = (uint64_t)ring_cap;

    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        uint64_t k_head_base = (uint64_t)kvh * khs64;
        uint64_t k_in_head = (uint64_t)kvh * dk64;
        for (uint32_t t = 0u; t < active_t; ++t) {
            uint64_t pos64 = kvp64 + (uint64_t)t;
            uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
            const float *k_src = k_in + (uint64_t)t * ks64 + k_in_head;
            uint16_t *k_dst = k_cache + k_head_base + slot64 * krs64;
            copy_row_f32_to_f16(k_src, k_dst, d_k);
        }
        if (same_kv_cache == 0u) {
            uint64_t v_head_base = (uint64_t)kvh * vhs64;
            uint64_t v_in_head = (uint64_t)kvh * dv64;
            for (uint32_t t = 0u; t < active_t; ++t) {
                uint64_t pos64 = kvp64 + (uint64_t)t;
                uint64_t slot64 = (cap64 > 0ull) ? (pos64 % cap64) : pos64;
                const float *v_src = v_in + (uint64_t)t * vs64 + v_in_head;
                uint16_t *v_dst = v_cache + v_head_base + slot64 * vrs64;
                copy_row_f32_to_f16(v_src, v_dst, d_v);
            }
        }
    }
}
