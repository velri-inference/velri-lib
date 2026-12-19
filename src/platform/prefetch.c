#include "rows.h"

#include <stdatomic.h>

/* Count concurrent slots across contexts sharing this library. This is a
 * scheduling hint only; no request data is published through the counter. */
static atomic_size_t active_streams;

void velri_stream_enter(void) {
    atomic_fetch_add_explicit(&active_streams, 1, memory_order_relaxed);
}

void velri_stream_leave(void) {
    atomic_fetch_sub_explicit(&active_streams, 1, memory_order_relaxed);
}

bool velri_stream_active(void) {
    return atomic_load_explicit(&active_streams, memory_order_relaxed) != 0;
}

/* Feedback is from the consumer, not the return time of advisory OS calls.
 * Compare similar volumes, including the time spent waiting for mmap faults. */
void velri_sys_prefetch_update(velri_sys_prefetch *s, uint64_t now_ns) {
    if (s->fixed_mib) {
        s->window_mib = s->fixed_mib;
        return;
    }
    if (!s->window_mib) {
        s->window_mib = 32U;
        s->started_ns = now_ns;
        return;
    }
    if (s->sample_bytes < (256ULL << 20) || now_ns <= s->started_ns) return;

    uint64_t elapsed = now_ns - s->started_ns;
    double rate = (double)s->sample_bytes / (double)elapsed;
    s->sample_bytes = 0;
    s->started_ns = now_ns;

    /* Keep the projected wait per window near or below 150 ms. A larger
     * window has to earn its extra cache footprint with at least 5% gain. */
    double budget_mib = rate * 150000000.0 / (1U << 20);
    bool too_slow = s->window_mib > budget_mib;
    bool failed_probe = s->baseline > 0 && rate < s->baseline * 1.05;
    s->baseline = 0;
    if (s->window_mib > 8U && (too_slow || failed_probe)) {
        s->window_mib /= 2U;
        s->hold = 4;
    } else if (s->hold) {
        --s->hold;
    } else if (s->window_mib < 256U && 2U * s->window_mib <= budget_mib) {
        s->baseline = rate;
        s->window_mib *= 2U;
    }
}

static void hint_range(void *ctx, const velri_sys_mmap *map, size_t offset, size_t bytes) {
    size_t size = velri_sys_mmap_size(map);
    if (!bytes || offset >= size || bytes > size - offset) return;
    velri_sys_mmap_prefetch(map, offset, bytes);
    uint64_t *total = ctx;
    *total += bytes;
}

uint32_t velri_sys_prefetch_batch(velri_sys_prefetch *s, uint32_t first, uint32_t count,
                                  velri_sys_ranges_fn ranges, void *ctx) {
    /* Skip just the current item; the caller will consume it normally and
     * may resume lookahead on the next item. Do not train on skipped bytes. */
    if (first >= count) return first;
    if (velri_stream_active()) return first + 1U;
    velri_sys_prefetch_update(s, velri_os_monotonic_ns());
    /* Finish the last item even if its scattered inputs exceed the window. */
    uint64_t target = (uint64_t)s->window_mib << 20;
    uint64_t bytes = 0;
    do {
        ranges(ctx, first++, hint_range, &bytes);
        if (velri_stream_active()) return first;
    } while (first < count && bytes < target);
    s->sample_bytes += bytes;
    return first;
}
