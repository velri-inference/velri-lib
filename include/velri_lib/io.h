#ifndef VELRI_LIB_IO_H
#define VELRI_LIB_IO_H

#include <velri_lib/platform.h>

#include <stddef.h>
#include <stdint.h>

/* Direct row reads and advisory mapped-file prefetch are distinct paths.
 * Only the latter uses the OS page cache. */

/* ---- System Page Size ---- */

/* Returns the OS virtual memory page size in bytes (power of two, >= 4096). */
size_t velri_sys_page_size(void);

/* ---- Filesystem Path Helpers & Prefix Reading (UTF-8 paths on all OSes) ---- */

/* Return pointer to filename component after the last '/' or '\' (or `path` itself). */
static inline const char *velri_sys_path_basename(const char *path) {
    if (!path) {
        return nullptr;
    }
    const char *base = path;
    for (const char *p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            base = p + 1;
        }
    }
    return base;
}

typedef enum {
    VELRI_SYS_IO_OK = 0,
    VELRI_SYS_IO_ERR_INVALID = 1,
    VELRI_SYS_IO_ERR_IS_DIR = 2,
    VELRI_SYS_IO_ERR_IO = 3,
    VELRI_SYS_IO_ERR_NOMEM = 4
} velri_sys_io_status;

/* Atomically open a regular file (UTF-8 path) and read up to `max_bytes` from offset 0.
 * Rejects directories (`IS_DIR`). Sets `*out_read` to bytes read (may be 0 for empty files). */
velri_sys_io_status velri_sys_read_file_prefix(const char *path, void *buf, size_t max_bytes,
                                               size_t *out_read, char *err_msg, size_t err_cap);

/* ---- Thread-Safe Positional Read-Only File Handle ---- */

typedef struct velri_sys_file velri_sys_file;

/* Open an existing regular file read-only for concurrent positional reads (`pread`).
 * When `direct_io` is true, requires OS unbuffered I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`)
 * and fails if unavailable. Never retry a failed direct open as buffered. */
velri_sys_io_status velri_sys_file_open_ro(const char *path, bool direct_io,
                                           velri_sys_file **out_file, char *err_msg,
                                           size_t err_cap);
void velri_sys_file_close(velri_sys_file *file);
uint64_t velri_sys_file_size(const velri_sys_file *file);
size_t velri_sys_file_alignment(const velri_sys_file *file);
bool velri_sys_file_is_direct(const velri_sys_file *file);

/* Thread-safe positional read of up to `bytes` starting at `offset` without mutating any shared
 * file cursor. For `direct_io` handles, `offset`, `bytes`, and `dst` alignment must satisfy OS
 * sector/page requirements (typically `velri_sys_page_size()`). */
velri_sys_io_status velri_sys_file_pread(const velri_sys_file *file, uint64_t offset, void *dst,
                                         size_t bytes, size_t *out_read);

bool velri_sys_file_read_exact(const velri_sys_file *file, uint64_t off, void *dst, size_t bytes);

/* Add tables before use. The reader owns files and stable handles until close,
 * after all concurrent reads finish. ctx is borrowed and callbacks must be reentrant.
 * Absent rows (including locate returning false) are zeroed. Otherwise the first
 * row_bytes of each destination contain the packed row for in-place decoding. */
typedef struct velri_sys_row_reader velri_sys_row_reader;
typedef struct velri_sys_row_table velri_sys_row_table;
typedef struct velri_sys_row_source {
    const char *path;
    uint64_t offset;
    uint32_t rows;
    size_t row_bytes, output_bytes;
    const void *ctx;
    bool (*locate)(const void *ctx, uint32_t id, uint64_t *offset);
    void (*decode)(const void *ctx, uint32_t id, void *dst, size_t bytes);
} velri_sys_row_source;

/* Active readers including the caller, based on measured per-row and wakeup costs. */
unsigned velri_sys_row_parallelism(size_t count, unsigned helpers, double row_ns, double wake_ns);
size_t velri_sys_rows_staging_bytes(uint32_t threads);
bool velri_sys_rows_is_direct(const velri_sys_row_table *table);
velri_sys_row_reader *velri_sys_rows_open(uint32_t threads);
void velri_sys_rows_close(velri_sys_row_reader *reader);
velri_sys_io_status velri_sys_rows_add(velri_sys_row_reader *reader, const velri_sys_row_source *src,
                                       velri_sys_row_table **out);
/* Independent destinations; all tables belong to one reader. IDs and
 * destination storage must remain valid until the entire batch returns. */
typedef struct {
    velri_sys_row_table *table;
    const int32_t *ids;
    size_t count;
    void *dst;
    size_t stride;
} velri_sys_row_request;
velri_sys_io_status velri_sys_rows_readv(const velri_sys_row_request *requests, size_t n);
velri_sys_io_status velri_sys_rows_read(velri_sys_row_table *table, const int32_t *ids,
                                        size_t count, void *dst, size_t stride);

/* ---- Read-Only Memory-Mapped Files & Page-Cache Control ---- */

typedef struct velri_sys_mmap velri_sys_mmap;

typedef enum {
    VELRI_SYS_MMAP_OK = 0,
    VELRI_SYS_MMAP_ERR_INVALID = 1,
    VELRI_SYS_MMAP_ERR_IO = 2,
    VELRI_SYS_MMAP_ERR_IS_DIR = 3,
    VELRI_SYS_MMAP_ERR_EMPTY = 4,
    VELRI_SYS_MMAP_ERR_TOO_LARGE = 5,
    VELRI_SYS_MMAP_ERR_NOMEM = 6
} velri_sys_mmap_status;

/* Map an existing regular non-empty file (UTF-8 path) read-only into process address space.
 * Rejects directories (`IS_DIR`), 0-byte files (`EMPTY`), and files exceeding `SIZE_MAX`. */
velri_sys_mmap_status velri_sys_mmap_open_ro(const char *path, velri_sys_mmap **out_map,
                                             char *err_msg, size_t err_cap);
void velri_sys_mmap_close(velri_sys_mmap *map);

const uint8_t *velri_sys_mmap_data(const velri_sys_mmap *map);
size_t velri_sys_mmap_size(const velri_sys_mmap *map);

/* Evict clean file-backed pages within `[offset, offset + bytes)` from both process working set
 * and OS page cache. Aligns strictly INWARD to full page boundaries so partial boundary pages
 * shared with neighboring tensors or container metadata are never disturbed.
 * Virtual addresses remain valid: subsequent reads transparently fault pages back from disk. */
void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes);

/* Advise the OS to asynchronously read-ahead the file-backed pages covering
 * `[offset, offset + bytes)` (aligned outward to full page boundaries). No-op if unsupported
 * or while a slot with streamed inputs runs in this library instance. */
void velri_sys_mmap_prefetch(const velri_sys_mmap *map, size_t offset, size_t bytes);

/* Issue advisory reads in consumption order for a batch starting at first. Returns
 * the next unprocessed index. All callbacks run synchronously. During streamed
 * execution the current item may be skipped without calling ranges; ordinary
 * demand reads are never suppressed. Callbacks must not be used for required work. */
typedef void (*velri_sys_range_fn)(void *ctx, const velri_sys_mmap *map, size_t offset, size_t bytes);
typedef void (*velri_sys_ranges_fn)(void *ctx, uint32_t index, velri_sys_range_fn emit, void *arg);
typedef struct {
    uint32_t fixed_mib; /* zero-initialize for automatic tuning per load */
    uint32_t window_mib;
    uint64_t started_ns, sample_bytes;
    double baseline;
    unsigned hold;
} velri_sys_prefetch;
void velri_sys_prefetch_update(velri_sys_prefetch *state, uint64_t now_ns);
uint32_t velri_sys_prefetch_batch(velri_sys_prefetch *state, uint32_t first, uint32_t count,
                                  velri_sys_ranges_fn ranges, void *ctx);

/* Create directory `path` if it does not already exist (UTF-8). Returns true on success or exists. */
bool velri_sys_mkdir(const char *path);

#endif /* VELRI_LIB_IO_H */
