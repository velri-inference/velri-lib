#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#elif !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "rows.h"
#include "io_error.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- System Page Size ---- */

size_t velri_sys_page_size(void) {
    static _Atomic size_t g_page_size = 0U;
    size_t ps = atomic_load_explicit(&g_page_size, memory_order_relaxed);
    if (ps == 0U) {
        long v = sysconf(_SC_PAGESIZE);
        if (v >= 4096L && ((size_t)v & ((size_t)v - 1U)) == 0U) {
            ps = (size_t)v;
        } else {
            ps = 4096U;
        }
        atomic_store_explicit(&g_page_size, ps, memory_order_relaxed);
    }
    return ps;
}

/* Open a regular file read-only (requiring O_DIRECT when requested), fstat it, and reject dirs. */
static velri_sys_io_status posix_open_regular_ro(const char *path, bool direct_io, int *out_fd,
                                                 struct stat *out_st, bool *out_direct,
                                                 char *err_msg, size_t err_cap) {
    int flags = O_RDONLY | O_CLOEXEC;
    if (direct_io) {
#if defined(O_DIRECT)
        flags |= O_DIRECT;
#else
        velri_io_errf(err_msg, err_cap, "direct I/O unavailable for '%s'", path);
        return VELRI_SYS_IO_ERR_IO;
#endif
    }
    int fd = open(path, flags);
    if (fd < 0) {
        velri_io_errf(err_msg, err_cap, "cannot open '%s'%s: %s", path,
                       direct_io ? " with direct I/O" : "", strerror(errno));
        return VELRI_SYS_IO_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        velri_io_errf(err_msg, err_cap, "cannot stat '%s': %s", path, strerror(e));
        return VELRI_SYS_IO_ERR_IO;
    }
    if (S_ISDIR(st.st_mode)) {
        close(fd);
        velri_io_errf(err_msg, err_cap, "'%s' is a directory", path);
        return VELRI_SYS_IO_ERR_IS_DIR;
    }
#if defined(O_DIRECT)
    if (direct_io) {
        int actual = fcntl(fd, F_GETFL);
        if (actual < 0 || !(actual & O_DIRECT) || !S_ISREG(st.st_mode)) {
            close(fd);
            velri_io_errf(err_msg, err_cap, "direct I/O unavailable for '%s'", path);
            return VELRI_SYS_IO_ERR_IO;
        }
    }
#endif
    *out_fd = fd;
    if (out_st) *out_st = st;
    if (out_direct) *out_direct = direct_io;
    return VELRI_SYS_IO_OK;
}

/* ---- Filesystem Prefix Reading ---- */

velri_sys_io_status velri_sys_read_file_prefix(const char *path, void *buf, size_t max_bytes,
                                               size_t *out_read, char *err_msg, size_t err_cap) {
    if (out_read) *out_read = 0U;
    if (!path || path[0] == '\0' || (!buf && max_bytes > 0U)) {
        velri_io_errf(err_msg, err_cap, "invalid arguments");
        return VELRI_SYS_IO_ERR_INVALID;
    }
    int fd = -1;
    velri_sys_io_status st_rc =
        posix_open_regular_ro(path, false, &fd, nullptr, nullptr, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) return st_rc;

    size_t total = 0U;
    uint8_t *dst = (uint8_t *)buf;
    while (total < max_bytes) {
        ssize_t n = read(fd, dst + total, max_bytes - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            close(fd);
            velri_io_errf(err_msg, err_cap, "cannot read '%s': %s", path, strerror(e));
            return VELRI_SYS_IO_ERR_IO;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    if (out_read) *out_read = total;
    return VELRI_SYS_IO_OK;
}

/* ---- Thread-Safe Positional Read-Only File Handle ---- */

struct velri_sys_file {
    int fd;
    uint64_t size;
    bool direct_io;
    size_t alignment;
};

velri_sys_io_status velri_sys_file_open_ro(const char *path, bool direct_io,
                                           velri_sys_file **out_file, char *err_msg,
                                           size_t err_cap) {
    if (!out_file) return VELRI_SYS_IO_ERR_INVALID;
    *out_file = nullptr;
    if (!path || path[0] == '\0') {
        velri_io_errf(err_msg, err_cap, "empty file path");
        return VELRI_SYS_IO_ERR_INVALID;
    }

    int fd = -1;
    struct stat st;
    bool used_direct = false;
    velri_sys_io_status st_rc =
        posix_open_regular_ro(path, direct_io, &fd, &st, &used_direct, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) return st_rc;
    if (st.st_size < 0) {
        close(fd);
        velri_io_errf(err_msg, err_cap, "invalid file size for '%s'", path);
        return VELRI_SYS_IO_ERR_IO;
    }

    velri_sys_file *f = (velri_sys_file *)calloc(1U, sizeof(*f));
    if (!f) {
        close(fd);
        velri_io_errf(err_msg, err_cap, "out of memory allocating file handle");
        return VELRI_SYS_IO_ERR_IO;
    }
    f->fd = fd;
    f->size = (uint64_t)st.st_size;
    f->direct_io = used_direct;
    f->alignment = velri_sys_page_size();
#if defined(__linux__) && defined(STATX_DIOALIGN)
    struct statx sx;
    if (used_direct && statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
        (sx.stx_mask & STATX_DIOALIGN)) {
        size_t align = sx.stx_dio_offset_align;
        if (!align || f->alignment % align || !sx.stx_dio_mem_align ||
            f->alignment % sx.stx_dio_mem_align) {
            velri_io_errf(err_msg, err_cap, "unsupported direct I/O alignment for '%s'", path);
            velri_sys_file_close(f);
            return VELRI_SYS_IO_ERR_IO;
        }
        f->alignment = align;
    }
#endif
    *out_file = f;
    return VELRI_SYS_IO_OK;
}

void velri_sys_file_close(velri_sys_file *file) {
    if (!file) {
        return;
    }
    if (file->fd >= 0) {
        close(file->fd);
    }
    free(file);
}

uint64_t velri_sys_file_size(const velri_sys_file *file) { return file ? file->size : 0U; }

size_t velri_sys_file_alignment(const velri_sys_file *file) { return file->alignment; }

bool velri_sys_file_is_direct(const velri_sys_file *file) { return file ? file->direct_io : false; }

velri_sys_io_status velri_sys_file_pread(const velri_sys_file *file, uint64_t offset, void *dst,
                                         size_t bytes, size_t *out_read) {
    if (out_read) {
        *out_read = 0U;
    }
    if (!file || file->fd < 0 || (!dst && bytes > 0U)) {
        return VELRI_SYS_IO_ERR_INVALID;
    }
    if (bytes == 0U || offset >= file->size) {
        return VELRI_SYS_IO_OK;
    }
    size_t total = 0U;
    uint8_t *out = (uint8_t *)dst;
    while (total < bytes && offset + (uint64_t)total < file->size) {
        uint64_t cur_off = offset + (uint64_t)total;
        if (cur_off > (uint64_t)INT64_MAX) {
            return VELRI_SYS_IO_ERR_INVALID;
        }
        size_t req = bytes - total;
        if (req > (size_t)SSIZE_MAX) {
            req = (size_t)SSIZE_MAX;
        }
        ssize_t n = pread(file->fd, out + total, req, (off_t)cur_off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return VELRI_SYS_IO_ERR_IO;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
        /* Direct I/O requires sector/page-aligned offset and buffer on every syscall: do not
         * retry from an unaligned short read (e.g. truncated file or FUSE partial read). */
        if (file->direct_io && (size_t)n < req) {
            size_t page = velri_sys_page_size();
            if (((size_t)n & (page - 1U)) != 0U) {
                break;
            }
        }
    }
    if (out_read) {
        *out_read = total;
    }
    return VELRI_SYS_IO_OK;
}

/* ---- Read-Only Memory-Mapped Files & Page-Cache Control ---- */

struct velri_sys_mmap {
    const uint8_t *base;
    size_t size;
    int fd; /* Kept open so `posix_fadvise` can evict clean pages from kernel page cache. */
};

velri_sys_mmap_status velri_sys_mmap_open_ro(const char *path, velri_sys_mmap **out_map,
                                             char *err_msg, size_t err_cap) {
    if (!out_map) return VELRI_SYS_MMAP_ERR_INVALID;
    *out_map = nullptr;
    if (!path || path[0] == '\0') {
        velri_io_errf(err_msg, err_cap, "empty file path");
        return VELRI_SYS_MMAP_ERR_INVALID;
    }

    int fd = -1;
    struct stat st;
    velri_sys_io_status st_rc =
        posix_open_regular_ro(path, false, &fd, &st, nullptr, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) {
        return (st_rc == VELRI_SYS_IO_ERR_IS_DIR) ? VELRI_SYS_MMAP_ERR_IS_DIR
                                                  : VELRI_SYS_MMAP_ERR_IO;
    }
    if (st.st_size == 0) {
        close(fd);
        velri_io_errf(err_msg, err_cap, "'%s' is empty", path);
        return VELRI_SYS_MMAP_ERR_EMPTY;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        velri_io_errf(err_msg, err_cap, "file size out of range for '%s'", path);
        return VELRI_SYS_MMAP_ERR_TOO_LARGE;
    }

    size_t file_size = (size_t)st.st_size;
    void *mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        int e = errno;
        close(fd);
        velri_io_errf(err_msg, err_cap, "mmap failed for '%s': %s", path, strerror(e));
        return VELRI_SYS_MMAP_ERR_IO;
    }

    velri_sys_mmap *m = (velri_sys_mmap *)calloc(1U, sizeof(*m));
    if (!m) {
        (void)munmap(mapped, file_size);
        close(fd);
        velri_io_errf(err_msg, err_cap, "out of memory allocating mmap handle");
        return VELRI_SYS_MMAP_ERR_NOMEM;
    }
    m->base = (const uint8_t *)mapped;
    m->size = file_size;
    m->fd = fd;
    *out_map = m;
    return VELRI_SYS_MMAP_OK;
}

void velri_sys_mmap_close(velri_sys_mmap *map) {
    if (!map) {
        return;
    }
    if (map->base && map->size > 0U) {
        (void)munmap((void *)map->base, map->size);
    }
    if (map->fd >= 0) {
        close(map->fd);
    }
    free(map);
}

const uint8_t *velri_sys_mmap_data(const velri_sys_mmap *map) {
    return map ? map->base : nullptr;
}

size_t velri_sys_mmap_size(const velri_sys_mmap *map) { return map ? map->size : 0U; }

/* Compute the strictly interior page-aligned subrange `[start, end)` within `[offset, offset+bytes)`.
 * Returns false if fewer than one full interior page lies inside the range. */
static bool inward_page_range(size_t map_size, size_t offset, size_t bytes, size_t *out_start,
                              size_t *out_len) {
    if (bytes == 0U || offset >= map_size) {
        return false;
    }
    if (bytes > map_size - offset) {
        bytes = map_size - offset;
    }
    size_t ps = velri_sys_page_size();
    size_t mask = ps - 1U;
    size_t rem = offset & mask;
    size_t start = offset;
    if (rem != 0U) {
        size_t add = ps - rem;
        if (offset > SIZE_MAX - add) {
            return false;
        }
        start = offset + add;
    }
    size_t end = (offset + bytes) & ~mask;
    if (end <= start) {
        return false;
    }
    *out_start = start;
    *out_len = end - start;
    return true;
}

void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    if (!map || !map->base || map->size == 0U) {
        return;
    }
    size_t start = 0U, len = 0U;
    if (!inward_page_range(map->size, offset, bytes, &start, &len)) {
        return;
    }
    /* Step 1: Unmap PTEs from this process (drops RSS and decrements page mapcount to 0 so
     * the kernel can immediately reclaim the underlying file-backed page-cache folios). */
#if defined(MADV_DONTNEED)
    (void)madvise((void *)(map->base + start), len, MADV_DONTNEED);
#endif
    /* Step 2: Evict the unmapped clean file pages from the OS page cache. */
#if defined(POSIX_FADV_DONTNEED)
    if (map->fd >= 0 && (uint64_t)start <= (uint64_t)INT64_MAX &&
        (uint64_t)len <= (uint64_t)INT64_MAX) {
        (void)posix_fadvise(map->fd, (off_t)start, (off_t)len, POSIX_FADV_DONTNEED);
    }
#endif
}

void velri_sys_mmap_prefetch(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    if (velri_stream_active()) return;
    if (!map || !map->base || map->size == 0U || bytes == 0U || offset >= map->size) {
        return;
    }
    size_t ps = velri_sys_page_size();
    if (ps == 0U || (ps & (ps - 1U)) != 0U) {
        return;
    }
    size_t clamped_bytes = bytes;
    if (clamped_bytes > map->size - offset) {
        clamped_bytes = map->size - offset;
    }
    size_t mask = ps - 1U;
    size_t start = offset & ~mask;
    size_t end_raw = offset + clamped_bytes;
    size_t end = (end_raw <= SIZE_MAX - mask) ? ((end_raw + mask) & ~mask) : map->size;
    if (end > map->size) {
        end = map->size;
    }
    if (end <= start) {
        return;
    }
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
    /* Linux may silently cap a single WILLNEED to the device readahead window.
     * Request page-aligned runs (128 KiB on the measured NVMe) rather than
     * leaving the rest of a multi-MiB range to synchronous mmap faults. */
    const size_t block = ps > 128U * 1024U ? ps : 128U * 1024U;
    while (start < end && !velri_stream_active()) {
        size_t len = end - start < block ? end - start : block;
        if (posix_fadvise(map->fd, (off_t)start, (off_t)len, POSIX_FADV_WILLNEED) != 0) break;
        start += len;
    }
#elif defined(MADV_WILLNEED)
    (void)madvise((void *)(map->base + start), end - start, MADV_WILLNEED);
#elif defined(POSIX_FADV_WILLNEED)
    if (map->fd >= 0 && (uint64_t)start <= (uint64_t)INT64_MAX &&
        (uint64_t)(end - start) <= (uint64_t)INT64_MAX) {
        (void)posix_fadvise(map->fd, (off_t)start, (off_t)(end - start), POSIX_FADV_WILLNEED);
    }
#endif
}

bool velri_sys_mkdir(const char *path) {
    if (!path || path[0] == '\0') {
        return false;
    }
    if (mkdir(path, 0755) == 0) {
        return true;
    }
    return errno == EEXIST;
}
