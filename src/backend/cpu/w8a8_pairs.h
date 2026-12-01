/* Widen two signed weights per channel, then reuse the block across activation rows.
 * Packed panel layout: [channel_panel (32)][k_pair (align2(depth)/2)][32 cols x 2 bytes].
 * Supports arbitrary channels >= 1 and arbitrary depth >= 0 with zero OOB reads. */
#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__AVX2__)
enum { LANES = 8 };
typedef __m256i sums_vec;
static inline sums_vec add_pairs(sums_vec sum, const int16_t *w, const int16_t *a) {
    int32_t pair;
    memcpy(&pair, a, sizeof(pair));
    return _mm256_add_epi32(
        sum, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i_u *)w), _mm256_set1_epi32(pair)));
}
#else
enum { LANES = 4 };
typedef __m128i sums_vec;
static inline sums_vec add_pairs(sums_vec sum, const int16_t *w, const int16_t *a) {
    int32_t pair;
    memcpy(&pair, a, sizeof(pair));
    return _mm_add_epi32(
        sum, _mm_madd_epi16(_mm_loadu_si128((const __m128i_u *)w), _mm_set1_epi32(pair)));
}
#endif
#else
enum { LANES = 4 };
typedef struct {
    uint32_t col[LANES];
} sums_vec;
static inline sums_vec add_pairs(sums_vec sum, const int16_t *w, const int16_t *a) {
    for (size_t j = 0; j < LANES; ++j)
        sum.col[j] += (uint32_t)(a[0] * w[2 * j] + a[1] * w[2 * j + 1]);
    return sum;
}
#endif

enum { GROUPS = 4, COLS = LANES * GROUPS, ROWS = 2 };
static_assert(NR % COLS == 0);
static_assert(sizeof(sums_vec) == LANES * sizeof(uint32_t));

static void pack_panel(const int8_t *w, size_t ws, size_t valid_ch, uint8_t *dst_u8, size_t depth) {
    int8_t *dst = (int8_t *)dst_u8;
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    for (size_t k = 0; k < k_pad; k += 2) {
        const bool has_next = (k + 1U < depth);
        int8_t *row_dst = dst + k * NR;
        for (size_t j = 0; j < valid_ch; ++j) {
            row_dst[2 * j + 0] = w[j * ws + k];
            row_dst[2 * j + 1] = has_next ? w[j * ws + k + 1U] : 0;
        }
        for (size_t j = valid_ch; j < NR; ++j) {
            row_dst[2 * j + 0] = 0;
            row_dst[2 * j + 1] = 0;
        }
    }
}

static inline void pairs_tile(const int8_t *x, size_t xs, const int16_t *weights, size_t depth,
                              uint32_t *y, size_t ys, size_t rows, bool first) {
    int16_t activations[ROWS][KC + 2];
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < depth; ++k) activations[r][k] = x[r * xs + k];
        if (k_pad > depth) activations[r][depth] = 0;
    }
    sums_vec sums[ROWS][GROUPS] = {};
    if (!first) {
        for (size_t r = 0; r < rows; ++r) memcpy(sums[r], y + r * ys, sizeof(sums[r]));
    }
    for (size_t k = 0; k < k_pad; k += 2) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t j = 0; j < GROUPS; ++j)
                sums[r][j] = add_pairs(sums[r][j], weights + k * COLS + j * 2 * LANES,
                                       activations[r] + k);
        }
    }
    for (size_t r = 0; r < rows; ++r) memcpy(y + r * ys, sums[r], sizeof(sums[r]));
}

#if defined(__AVX2__)
static_assert(COLS % 8 == 0 && KC % 16 == 0);
static void widen_raw_pairs(const int8_t *w, size_t ws, size_t valid_ch, size_t depth,
                            int16_t *dst) {
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    const size_t k_vec = depth & ~(size_t)15U;
    const size_t c_vec = valid_ch & ~(size_t)7U;
    for (size_t c = 0; c < c_vec; c += 8) {
        for (size_t k = 0; k < k_vec; k += 16) {
            __m128i a[8], b[8];
            for (int j = 0; j < 4; ++j) {
                __m128i u = _mm_loadu_si128((const __m128i_u *)(w + (c + 2 * j) * ws + k));
                __m128i v = _mm_loadu_si128((const __m128i_u *)(w + (c + 2 * j + 1) * ws + k));
                a[2 * j] = _mm_unpacklo_epi16(u, v);
                a[2 * j + 1] = _mm_unpackhi_epi16(u, v);
            }
            for (int j = 0; j < 2; ++j) {
                b[4 * j] = _mm_unpacklo_epi32(a[4 * j], a[4 * j + 2]);
                b[4 * j + 1] = _mm_unpackhi_epi32(a[4 * j], a[4 * j + 2]);
                b[4 * j + 2] = _mm_unpacklo_epi32(a[4 * j + 1], a[4 * j + 3]);
                b[4 * j + 3] = _mm_unpackhi_epi32(a[4 * j + 1], a[4 * j + 3]);
            }
            for (int j = 0; j < 4; ++j) {
                int16_t *pair = dst + (k + 4 * j) * COLS + 2 * c;
                _mm256_storeu_si256((__m256i_u *)pair,
                                    _mm256_cvtepi8_epi16(_mm_unpacklo_epi64(b[j], b[4 + j])));
                _mm256_storeu_si256((__m256i_u *)(pair + 2 * COLS),
                                    _mm256_cvtepi8_epi16(_mm_unpackhi_epi64(b[j], b[4 + j])));
            }
        }
        for (size_t k = k_vec; k < k_pad; k += 2) {
            const bool has_next = (k + 1U < depth);
            for (size_t j = 0; j < 8; ++j) {
                dst[k * COLS + 2 * (c + j) + 0] = w[(c + j) * ws + k];
                dst[k * COLS + 2 * (c + j) + 1] = has_next ? w[(c + j) * ws + k + 1U] : 0;
            }
        }
    }
    for (size_t k = 0; k < k_pad; k += 2) {
        const bool has_next = (k + 1U < depth);
        for (size_t j = c_vec; j < valid_ch; ++j) {
            dst[k * COLS + 2 * j + 0] = w[j * ws + k];
            dst[k * COLS + 2 * j + 1] = has_next ? w[j * ws + k + 1U] : 0;
        }
        for (size_t j = valid_ch; j < COLS; ++j) {
            dst[k * COLS + 2 * j + 0] = 0;
            dst[k * COLS + 2 * j + 1] = 0;
        }
    }
}

static void widen_packed_pairs(const int8_t *panel, size_t col_off, size_t depth, int16_t *dst) {
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    for (size_t k = 0; k < k_pad; k += 2) {
        const int8_t *src = panel + k * NR + 2 * col_off;
        int16_t *d = dst + k * COLS;
        for (size_t j = 0; j < 2 * COLS; j += 16) {
            _mm256_storeu_si256((__m256i_u *)(d + j),
                                _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i_u *)(src + j))));
        }
    }
}
#else
static void widen_raw_pairs(const int8_t *w, size_t ws, size_t valid_ch, size_t depth,
                            int16_t *dst) {
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    for (size_t k = 0; k < k_pad; k += 2) {
        const bool has_next = (k + 1U < depth);
        for (size_t j = 0; j < valid_ch; ++j) {
            dst[k * COLS + 2 * j + 0] = w[j * ws + k];
            dst[k * COLS + 2 * j + 1] = has_next ? w[j * ws + k + 1U] : 0;
        }
        for (size_t j = valid_ch; j < COLS; ++j) {
            dst[k * COLS + 2 * j + 0] = 0;
            dst[k * COLS + 2 * j + 1] = 0;
        }
    }
}

static void widen_packed_pairs(const int8_t *panel, size_t col_off, size_t depth, int16_t *dst) {
    const size_t k_pad = (depth + 1U) & ~(size_t)1U;
    for (size_t k = 0; k < k_pad; k += 2) {
        const int8_t *src = panel + k * NR + 2 * col_off;
        int16_t *d = dst + k * COLS;
        for (size_t j = 0; j < 2 * COLS; ++j) d[j] = src[j];
    }
}
#endif

static void multiply_panel(const int8_t *x, size_t xs, const int8_t *panel, size_t raw_stride,
                           size_t valid_ch, size_t depth, uint32_t *y, size_t ys, size_t rows,
                           bool first, int16_t *weights_buf) {
    for (size_t c = 0; c < NR; c += COLS) {
        if (c >= valid_ch) break;
        size_t chunk_ch = (valid_ch - c < COLS) ? (valid_ch - c) : COLS;
        if (raw_stride) {
            widen_raw_pairs(panel + c * raw_stride, raw_stride, chunk_ch, depth, weights_buf);
        } else {
            widen_packed_pairs(panel, c, depth, weights_buf);
        }
        size_t r = 0;
        for (; rows - r >= ROWS; r += ROWS)
            pairs_tile(x + r * xs, xs, weights_buf, depth, y + r * ys + c, ys, ROWS, first);
        if (r < rows)
            pairs_tile(x + r * xs, xs, weights_buf, depth, y + r * ys + c, ys, 1, first);
    }
}
