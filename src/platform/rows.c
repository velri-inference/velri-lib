#include "rows.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

bool velri_sys_file_read_exact(const velri_sys_file *file, uint64_t off, void *dst, size_t bytes) {
    size_t got = 0;
    uint64_t size = velri_sys_file_size(file);
    return off <= size && bytes <= size - off &&
           velri_sys_file_pread(file, off, dst, bytes, &got) == VELRI_SYS_IO_OK && got == bytes;
}

struct velri_sys_row_table {
    velri_sys_row_source source;
    velri_sys_file *file;
    velri_sys_row_table *next;
    velri_sys_row_reader *owner;
    double row_ns; /* Last successful job, protected by owner->lock. */
};

typedef struct {
    const velri_sys_row_request *requests;
    size_t count;
} row_job;

enum { MAX_READERS = 16 };

struct velri_sys_row_reader {
    velri_sys_row_table *tables;
    velri_os_mutex *submit, *lock;
    unsigned char *pages;
    size_t page_size;
    velri_os_cond *start, *done;
    velri_os_thread *workers[MAX_READERS - 1];
    unsigned nworkers, pending, remaining;
    uint64_t started_ns, work_ns;
    double wake_ns, batch_row_ns;
    double *sample;
    bool stop;
    row_job job;
    size_t chunk;
    atomic_size_t next;
    atomic_bool failed;
};

/* A row can start inside a sector and span arbitrarily many pages. Keep
 * one page per active reader; only copy bytes actually returned before EOF. */
static bool read_row(const velri_sys_row_table *t, uint64_t off, unsigned char *dst,
                     unsigned char *page) {
    size_t left = t->source.row_bytes;
    uint64_t size = velri_sys_file_size(t->file);
    if (off > size || left > size - off) return false;
    size_t align = velri_sys_file_alignment(t->file);
    while (left) {
        size_t skip = (size_t)(off % align);
        size_t n = t->owner->page_size - skip;
        if (n > left) n = left;
        size_t request = ((skip + n + align - 1) / align) * align;
        size_t got = 0;
        if (velri_sys_file_pread(t->file, off - skip, page, request, &got) != VELRI_SYS_IO_OK ||
            got < skip + n) return false;
        memcpy(dst, page + skip, n);
        dst += n;
        off += n;
        left -= n;
    }
    return true;
}

static bool read_table(const velri_sys_row_request *j, size_t begin, size_t end, unsigned char *page) {
    const velri_sys_row_source *s = &j->table->source;
    for (size_t i = begin; i < end; ++i) {
        unsigned char *dst = (unsigned char *)j->dst + i * s->output_bytes;
        uint32_t id = (uint32_t)j->ids[i];
        uint64_t offset;
        if (j->ids[i] < 0 || id >= s->rows ||
            (s->locate && !s->locate(s->ctx, id, &offset))) {
            memset(dst, 0, s->output_bytes);
            continue;
        }
        if (!s->locate) offset = s->offset + (uint64_t)id * s->row_bytes;
        if (!read_row(j->table, offset, dst, page)) return false;
        if (s->decode) s->decode(s->ctx, id, dst, s->output_bytes);
    }
    return true;
}

/* A worker may claim a range crossing a table boundary. */
static bool read_range(const row_job *job, size_t begin, size_t end, unsigned char *page) {
    for (const velri_sys_row_request *q = job->requests; end; ++q) {
        size_t stop = end < q->count ? end : q->count;
        if (begin < stop && !read_table(q, begin, stop, page)) return false;
        begin = begin > stop ? begin - stop : 0;
        end -= stop;
    }
    return true;
}

/* The submitting thread and helpers drain the same immutable job. */
static void drain(velri_sys_row_reader *r, unsigned slot) {
    unsigned char *page = r->pages + slot * r->page_size;
    while (!atomic_load_explicit(&r->failed, memory_order_relaxed)) {
        size_t i = atomic_fetch_add_explicit(&r->next, r->chunk, memory_order_relaxed);
        if (i >= r->job.count) return;
        size_t left = r->job.count - i;
        if (!read_range(&r->job, i, i + (left < r->chunk ? left : r->chunk), page)) {
            atomic_store_explicit(&r->failed, true, memory_order_relaxed);
            return;
        }
    }
}

static void worker(void *arg) {
    velri_sys_row_reader *r = arg;
    velri_os_mutex_lock(r->lock);
    for (;;) {
        while (!r->stop && !r->pending) velri_os_cond_wait(r->start, r->lock);
        if (r->stop) break;
        uint64_t start = velri_os_monotonic_ns();
        if (r->started_ns) {
            double delay = (double)(start - r->started_ns);
            r->started_ns = 0;
            r->wake_ns = r->wake_ns > 0.0 ? (3 * r->wake_ns + delay) / 4 : delay;
        }
        unsigned slot = r->pending--;
        velri_os_mutex_unlock(r->lock);
        drain(r, slot);
        uint64_t elapsed = velri_os_monotonic_ns() - start;
        velri_os_mutex_lock(r->lock);
        r->work_ns += elapsed;
        if (--r->remaining == 0) velri_os_cond_signal(r->done);
    }
    velri_os_mutex_unlock(r->lock);
}

void velri_sys_rows_close(velri_sys_row_reader *r) {
    if (!r) return;
    if (r->nworkers) {
        velri_os_mutex_lock(r->lock);
        r->stop = true;
        velri_os_cond_broadcast(r->start);
        velri_os_mutex_unlock(r->lock);
        for (unsigned i = 0; i < r->nworkers; ++i) velri_os_thread_join(r->workers[i]);
    }
    if (r->submit) velri_os_mutex_destroy(r->submit);
    velri_os_aligned_free(r->pages);
    if (r->done) velri_os_cond_destroy(r->done);
    if (r->start) velri_os_cond_destroy(r->start);
    if (r->lock) velri_os_mutex_destroy(r->lock);
    while (r->tables) {
        velri_sys_row_table *t = r->tables;
        r->tables = t->next;
        velri_sys_file_close(t->file);
        free(t);
    }
    free(r);
}

static uint32_t reader_limit(uint32_t threads) {
    if (!threads) return 8;
    return threads > MAX_READERS ? MAX_READERS : threads;
}

size_t velri_sys_rows_staging_bytes(uint32_t threads) {
    return reader_limit(threads) * velri_sys_page_size();
}

bool velri_sys_rows_is_direct(const velri_sys_row_table *t) {
    return t && velri_sys_file_is_direct(t->file);
}

velri_sys_row_reader *velri_sys_rows_open(uint32_t threads) {
    velri_sys_row_reader *r = calloc(1, sizeof(*r));
    if (!r) return nullptr;
    atomic_init(&r->next, 0);
    atomic_init(&r->failed, false);
    threads = reader_limit(threads);
    r->page_size = velri_sys_page_size();
    r->pages = velri_os_aligned_alloc(r->page_size, velri_sys_rows_staging_bytes(threads));
    if (!r->pages || !velri_os_mutex_create(&r->submit)) {
        velri_sys_rows_close(r);
        return nullptr;
    }
    if (threads == 1) return r;
    if (!velri_os_mutex_create(&r->lock) || !velri_os_cond_create(&r->start) ||
        !velri_os_cond_create(&r->done)) {
        velri_sys_rows_close(r);
        return nullptr;
    }
    while (r->nworkers + 1 < threads) {
        if (!velri_os_thread_spawn(&r->workers[r->nworkers], worker, r)) break;
        ++r->nworkers;
    }
    return r;
}

velri_sys_io_status velri_sys_rows_add(velri_sys_row_reader *r, const velri_sys_row_source *s,
                                       velri_sys_row_table **out) {
    if (!r || !s || !out || !s->path || !s->rows || !s->row_bytes ||
        s->row_bytes > s->output_bytes || (!s->decode && s->row_bytes != s->output_bytes)) {
        return VELRI_SYS_IO_ERR_INVALID;
    }
    velri_sys_row_table *t = calloc(1, sizeof(*t));
    if (!t) return VELRI_SYS_IO_ERR_NOMEM;
    velri_sys_io_status st = velri_sys_file_open_ro(s->path, true, &t->file, nullptr, 0);
    if (st != VELRI_SYS_IO_OK) {
        free(t);
        return st;
    }
    uint64_t size = velri_sys_file_size(t->file);
    if (!velri_sys_rows_is_direct(t) ||
        (!s->locate && (s->offset > size || s->rows > (size - s->offset) / s->row_bytes))) {
        velri_sys_file_close(t->file);
        free(t);
        return VELRI_SYS_IO_ERR_IO;
    }
    t->source = *s;
    t->source.path = nullptr;
    t->owner = r;
    t->next = r->tables;
    r->tables = t;
    *out = t;
    return VELRI_SYS_IO_OK;
}

unsigned velri_sys_row_parallelism(size_t count, unsigned helpers, double row_ns, double wake_ns) {
    if (!count) return 0;
    /* Add a reader only if the expected saving W/n - W/(n+1) pays for
     * a wakeup. Probe with the available pool until we have both samples. */
    unsigned readers = 1;
    double work = row_ns * (double)count;
    while (readers <= helpers && readers < count &&
           (work == 0.0 || work > wake_ns * readers * (readers + 1))) {
        ++readers;
    }
    return readers;
}

velri_sys_io_status velri_sys_rows_read(velri_sys_row_table *t, const int32_t *ids,
                                        size_t count, void *dst, size_t stride) {
    const velri_sys_row_request q = {t, ids, count, dst, stride};
    return velri_sys_rows_readv(&q, 1);
}

velri_sys_io_status velri_sys_rows_readv(const velri_sys_row_request *requests, size_t n) {
    velri_sys_row_reader *pending;
    velri_sys_io_status st = velri_rows_begin(requests, n, SIZE_MAX, &pending);
    return pending ? velri_rows_join(pending) : st;
}

size_t velri_rows_stride(const velri_sys_row_table *table) {
    return table->source.output_bytes;
}

velri_sys_io_status velri_rows_join(velri_sys_row_reader *r) {
    velri_os_mutex_lock(r->lock);
    while (r->remaining) velri_os_cond_wait(r->done, r->lock);
    bool failed = atomic_load_explicit(&r->failed, memory_order_relaxed);
    if (!failed) *r->sample = (double)r->work_ns / (double)r->job.count;
    velri_os_mutex_unlock(r->lock);
    velri_os_mutex_unlock(r->submit);
    return failed ? VELRI_SYS_IO_ERR_IO : VELRI_SYS_IO_OK;
}

velri_sys_io_status velri_rows_begin(const velri_sys_row_request *requests, size_t n,
                                     size_t urgent, velri_sys_row_reader **pending) {
    *pending = nullptr;
    if (!requests || !n || !requests->table) return VELRI_SYS_IO_ERR_INVALID;
    velri_sys_row_reader *r = requests->table->owner;
    size_t count = 0;
    for (size_t i = 0; i < n; ++i) {
        const velri_sys_row_request *q = &requests[i];
        if (!q->table || q->table->owner != r || !q->ids || !q->dst ||
            q->stride != q->table->source.output_bytes || q->count > SIZE_MAX / q->stride ||
            q->count > SIZE_MAX / sizeof(*q->ids) - count) return VELRI_SYS_IO_ERR_INVALID;
        count += q->count;
    }
    row_job job = {requests, count};
    /* The caller owns slot zero until the job completes. Concurrent sessions
     * share the fixed pool, never a live staging page. */
    velri_os_mutex_lock(r->submit);
    if (!r->nworkers || !count || (count == 1 && urgent)) {
        bool ok = read_range(&job, 0, count, r->pages);
        velri_os_mutex_unlock(r->submit);
        return ok ? VELRI_SYS_IO_OK : VELRI_SYS_IO_ERR_IO;
    }
    velri_os_mutex_lock(r->lock);
    /* Do not attribute the cost of a mixed batch to any one table. */
    double *row_ns = n == 1 ? &requests->table->row_ns : &r->batch_row_ns;
    unsigned readers = velri_sys_row_parallelism(count, r->nworkers, *row_ns, r->wake_ns);
    r->sample = row_ns;
    /* The caller can supply a single urgent row while helpers fetch the
     * rest. For a bulk prefix use the whole pool rather than serializing it. */
    bool overlap = urgent < count && urgent <= 1 && readers > urgent;
    r->job = job;
    size_t chunk = count / (4U * readers);
    r->chunk = chunk < 1 ? 1 : (chunk > 64 ? 64 : chunk);
    atomic_store_explicit(&r->next, overlap ? urgent : 0, memory_order_relaxed);
    atomic_store_explicit(&r->failed, false, memory_order_relaxed);
    unsigned helpers = overlap && !urgent && readers <= r->nworkers ? readers : readers - 1;
    r->pending = r->remaining = helpers;
    r->work_ns = 0;
    r->started_ns = velri_os_monotonic_ns();
    for (unsigned i = 0; i < helpers; ++i) velri_os_cond_signal(r->start);
    velri_os_mutex_unlock(r->lock);

    uint64_t start = velri_os_monotonic_ns();
    if (overlap) {
        if (urgent && !read_range(&job, 0, urgent, r->pages)) {
            atomic_store_explicit(&r->failed, true, memory_order_relaxed);
            return velri_rows_join(r);
        }
        *pending = r;
    } else {
        drain(r, 0);
    }
    uint64_t elapsed = velri_os_monotonic_ns() - start;
    velri_os_mutex_lock(r->lock);
    r->work_ns += elapsed;
    velri_os_mutex_unlock(r->lock);
    return overlap ? VELRI_SYS_IO_OK : velri_rows_join(r);
}
