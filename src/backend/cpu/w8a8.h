#ifndef VELRI_CPU_W8A8_H
#define VELRI_CPU_W8A8_H

#include <stddef.h>
#include <stdint.h>

/*
 * Canonical CPU W8A8 panel engine (AVX-512 VNNI, AVX2, and portable C23).
 * Handles 100% of shapes (arbitrary channels >= 1, depth >= 0, rows >= 1) in both
 * packed and raw layouts using caller-provided 64-byte-aligned per-worker scratch.
 */
enum {
    VELRI_W8A8_KC = 256
};

typedef struct {
    uint32_t nr;      /* Panel column width: 64 (VNNI) or 32 (AVX2 / portable). */
    uint32_t k_align; /* Depth alignment inside packed panels: 4 (VNNI) or 2 (AVX2 / portable). */
    /* Pack panels covering output channels [c0, min(c1, channels)), where c0 % nr == 0. */
    void (*pack_range)(const int8_t *w, size_t ws, size_t channels, size_t depth, uint8_t *dst,
                       size_t c0, size_t c1);
    /* Optional row-sum zero-point correction (128 * sum_k x[r,k]) for unsigned-weight VNNI. */
    void (*row_corr)(const int8_t *x, size_t xs, size_t r0, size_t r1, size_t depth, uint32_t *out);
    /* Compute Y[r0..r1, c0..c1] using 64-byte-aligned worker_scratch (>= 128 KiB). */
    void (*run)(const int8_t *x, size_t xs, const int8_t *w, size_t ws, bool packed,
                const float *bias, const float *xscale, const float *wscale, float *y, size_t ys,
                size_t r0, size_t r1, size_t c0, size_t c1, size_t depth, bool direct,
                const uint32_t *pre_corr, void *worker_scratch);
} velri_w8a8_kernel;

extern const velri_w8a8_kernel velri_w8a8_portable;
#if VELRI_X86_VARIANTS
extern const velri_w8a8_kernel velri_w8a8_avx2;
extern const velri_w8a8_kernel velri_w8a8_vnni;
#endif

#endif /* VELRI_CPU_W8A8_H */
