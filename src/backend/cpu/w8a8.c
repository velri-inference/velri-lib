#include "w8a8.h"
#include <string.h>

enum { KC = VELRI_W8A8_KC };
static_assert(sizeof(float) == sizeof(uint32_t));

#if defined(__GNUC__) || defined(__clang__)
#define VELRI_W8A8_NOINLINE [[gnu::noinline]]
#else
#define VELRI_W8A8_NOINLINE
#endif

#if defined(VELRI_W8A8_USE_VNNI)
enum { NR = 64, K_ALIGN = 4, ROW_BLOCK = 256 };
#include "w8a8_vnni.h"

static void compute_row_corrections(const int8_t *x, size_t xs, size_t r0, size_t r1, size_t depth,
                                    uint32_t *out) {
    for (size_t r = r0; r < r1; ++r) out[r] = row_correction(x + r * xs, depth);
}
#else
enum { NR = 32, K_ALIGN = 2, ROW_BLOCK = 128 };
#include "w8a8_pairs.h"
#endif

static void pack_weights_range(const int8_t *w, size_t ws, size_t channels, size_t depth,
                               uint8_t *dst, size_t c0, size_t c1) {
    if (c0 >= channels || c0 >= c1) return;
    if (c1 > channels) c1 = channels;
    const size_t k_pad = (depth + (K_ALIGN - 1U)) & ~(size_t)(K_ALIGN - 1U);
    if (k_pad == 0U) return;
    for (size_t c = c0; c < c1; c += NR) {
        size_t valid = (channels - c < NR) ? (channels - c) : NR;
        pack_panel(w + c * ws, ws, valid, dst + c * k_pad, depth);
    }
}

static inline float scaled_output(uint32_t sum, uint32_t correction, const float *xscale,
                                  const float *wscale, const float *bias, size_t channel) {
    float scale = wscale[channel] * *xscale;
    float value = (float)(int32_t)(sum - correction) * scale;
    return bias ? value + bias[channel] : value;
}

/* Bindings may physically overlap. Commit each direct tile before reading the next one. */
static void direct_row(const int8_t *x, const int8_t *w, size_t ws, bool packed, float *y,
                       size_t c0, size_t c1, size_t depth, uint32_t correction,
                       const float *xscale, const float *wscale, const float *bias) {
    const size_t k_pad = (depth + (K_ALIGN - 1U)) & ~(size_t)(K_ALIGN - 1U);
    for (size_t c = c0; c < c1;) {
        size_t count = c1 - c >= 8 ? 8 : c1 - c >= 4 ? 4 : 1;
        uint32_t sums[8] = {};
        for (size_t j = 0; j < count; ++j) {
            size_t ch = c + j;
            if (packed) {
#if defined(VELRI_W8A8_USE_VNNI)
                const uint8_t *column =
                    (const uint8_t *)w + (ch / NR) * NR * k_pad + 4 * (ch % NR);
                size_t k = 0;
                for (; k + 4 <= depth; k += 4) {
                    const uint8_t *b = column + k * NR;
                    sums[j] += (uint32_t)((int32_t)x[k] * (int32_t)b[0] +
                                          (int32_t)x[k + 1] * (int32_t)b[1] +
                                          (int32_t)x[k + 2] * (int32_t)b[2] +
                                          (int32_t)x[k + 3] * (int32_t)b[3]);
                }
                for (; k < depth; ++k) {
                    const uint8_t *b = column + (k & ~(size_t)3U) * NR;
                    sums[j] += (uint32_t)((int32_t)x[k] * (int32_t)b[k & 3U]);
                }
#else
                const int8_t *column = w + (ch / NR) * NR * k_pad + 2 * (ch % NR);
                size_t k = 0;
                for (; k + 2 <= depth; k += 2) {
                    const int8_t *b = column + k * NR;
                    sums[j] += (uint32_t)((int32_t)x[k] * (int32_t)b[0] +
                                          (int32_t)x[k + 1] * (int32_t)b[1]);
                }
                if (k < depth) {
                    const int8_t *b = column + k * NR;
                    sums[j] += (uint32_t)((int32_t)x[k] * (int32_t)b[0]);
                }
#endif
            } else {
                const int8_t *column = w + ch * ws;
                for (size_t k = 0; k < depth; ++k)
                    sums[j] += (uint32_t)((int32_t)x[k] * (int32_t)column[k]);
            }
        }
        uint32_t corr = packed ? correction : 0U;
        for (size_t j = 0; j < count; ++j) {
            y[c + j] = scaled_output(sums[j], corr, xscale, wscale, bias, c + j);
        }
        c += count;
    }
}

VELRI_W8A8_NOINLINE static void run_tiled(const int8_t *x, size_t xs, const int8_t *w, size_t ws,
                                          bool packed, const float *bias, const float *xscale,
                                          const float *wscale, float *y, size_t ys, size_t r0,
                                          size_t r1, size_t c0, size_t c1, size_t depth,
                                          const uint32_t *pre_corr, void *worker_scratch) {
    if (depth == 0U) {
        for (size_t r = r0; r < r1; ++r) {
            float *yr = y + r * ys;
            for (size_t c = c0; c < c1; ++c) yr[c] = bias ? bias[c] : 0.0f;
        }
        return;
    }
    const size_t k_pad = (depth + (K_ALIGN - 1U)) & ~(size_t)(K_ALIGN - 1U);

    /* Carve aligned scratch buffers from per-worker heap scratch (zero large stack frames). */
    uint8_t *sptr = (uint8_t *)worker_scratch;
    uint32_t *sums = (uint32_t *)sptr;
    sptr += (size_t)ROW_BLOCK * NR * sizeof(uint32_t); /* 64 KiB (VNNI) / 16 KiB (pairs) */
#if defined(VELRI_W8A8_USE_VNNI)
    uint8_t *pack_buf = sptr;
    sptr += (size_t)(2U * KC * NR); /* 32 KiB */
    uint32_t *corrections = (uint32_t *)sptr;
#else
    (void)pre_corr;
    int16_t *weights_buf = (int16_t *)sptr; /* KC * COLS * 2 = 16 KiB */
#endif

    for (size_t rb = r0; rb < r1; rb += ROW_BLOCK) {
        size_t height = r1 - rb < ROW_BLOCK ? r1 - rb : ROW_BLOCK;
        size_t block_depth = KC;
#if defined(VELRI_W8A8_USE_VNNI)
        const uint32_t *row_corr = pre_corr ? pre_corr + rb : corrections;
        if (!pre_corr) {
            for (size_t r = 0; r < height; ++r)
                corrections[r] = row_correction(x + (rb + r) * xs, depth);
        }
        /* Keep each 64-column K-panel (32 KiB at 2*KC=512) resident in L1D across
           all rows; single-tile GEMV streams full depth without touching sums[]. */
        block_depth = (packed && height <= MR) ? depth : 2U * KC;
#endif
        for (size_t c = c0 - c0 % NR; c < c1; c += NR) {
            size_t begin = c0 > c ? c0 - c : 0;
            size_t end = c1 - c < NR ? c1 - c : NR;
#if defined(VELRI_W8A8_USE_VNNI)
            panel_output output = {
                .dst = y + rb * ys + c,
                .stride = ys,
                .row_scale = xscale + rb,
                .column_scale = wscale + c,
                .bias = bias ? bias + c : nullptr,
                .correction = row_corr,
                .lanes = (UINT64_MAX << begin) & (UINT64_MAX >> (NR - end)),
            };
#endif
            for (size_t k = 0; k < depth; k += block_depth) {
                size_t n = depth - k < block_depth ? depth - k : block_depth;
#if defined(VELRI_W8A8_USE_VNNI)
                const uint8_t *block;
                if (packed) {
                    block = (const uint8_t *)w + c * k_pad + k * NR;
                } else {
                    pack_panel(w + c * ws + k, ws, end, pack_buf, n);
                    block = pack_buf;
                }
                const panel_output *last = k + n == depth ? &output : nullptr;
                multiply_panel(x + rb * xs + k, xs, block, n, sums, NR, height, k == 0, last);
#else
                const int8_t *block = packed ? w + c * k_pad + k * NR : w + c * ws + k;
                multiply_panel(x + rb * xs + k, xs, block, packed ? 0 : ws, end, n, sums, NR,
                               height, k == 0, weights_buf);
#endif
            }
#if !defined(VELRI_W8A8_USE_VNNI)
            for (size_t r = 0; r < height; ++r) {
                float *out = y + (rb + r) * ys + c;
                for (size_t j = begin; j < end; ++j)
                    out[j] = scaled_output(sums[r * NR + j], 0U, xscale + rb + r, wscale, bias,
                                           c + j);
            }
#endif
        }
    }
}

static void run(const int8_t *x, size_t xs, const int8_t *w, size_t ws, bool packed,
                const float *bias, const float *xscale, const float *wscale, float *y, size_t ys,
                size_t r0, size_t r1, size_t c0, size_t c1, size_t depth, bool direct,
                const uint32_t *pre_corr, void *worker_scratch) {
    if (r0 >= r1 || c0 >= c1) return;
    if (direct || !worker_scratch) {
        for (size_t r = r0; r < r1; ++r) {
#if defined(VELRI_W8A8_USE_VNNI)
            uint32_t corr =
                packed ? (pre_corr ? pre_corr[r] : row_correction(x + r * xs, depth)) : 0U;
#else
            uint32_t corr = 0U;
#endif
            direct_row(x + r * xs, w, ws, packed, y + r * ys, c0, c1, depth, corr, xscale + r,
                       wscale, bias);
        }
        return;
    }
    run_tiled(x, xs, w, ws, packed, bias, xscale, wscale, y, ys, r0, r1, c0, c1, depth, pre_corr,
              worker_scratch);
}

const velri_w8a8_kernel VELRI_W8A8_VARIANT = {
    .nr = NR,
    .k_align = K_ALIGN,
    .pack_range = pack_weights_range,
#if defined(VELRI_W8A8_USE_VNNI)
    .row_corr = compute_row_corrections,
#endif
    .run = run,
};
