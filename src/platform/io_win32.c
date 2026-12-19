#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN

#include "rows.h"
#include "io_error.h"

#include <limits.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

/* Convert a NUL-terminated UTF-8 path into a heap-allocated UTF-16LE wide string for `*W` APIs. */
static wchar_t *utf8_to_wide(const char *utf8) {
    if (!utf8 || utf8[0] == '\0') return nullptr;
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (needed <= 0) return nullptr;
    wchar_t *wide = (wchar_t *)malloc((size_t)needed * sizeof(wchar_t));
    if (!wide) return nullptr;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, wide, needed) != needed) {
        free(wide);
        return nullptr;
    }
    return wide;
}

/* ---- System Page Size ---- */

size_t velri_sys_page_size(void) {
    static _Atomic size_t g_page_size = 0U;
    size_t ps = atomic_load_explicit(&g_page_size, memory_order_relaxed);
    if (ps == 0U) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        size_t v = (size_t)si.dwPageSize;
        ps = (v >= 4096U && (v & (v - 1U)) == 0U) ? v : 4096U;
        atomic_store_explicit(&g_page_size, ps, memory_order_relaxed);
    }
    return ps;
}

/* Open a regular UTF-8 file read-only (requiring unbuffered I/O when requested). */
static velri_sys_io_status win32_open_regular_ro(const char *path, bool direct_io, HANDLE *out_fh,
                                                 bool *out_direct, char *err_msg, size_t err_cap) {
    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        velri_io_errf(err_msg, err_cap, "invalid UTF-8 path '%s'", path);
        return VELRI_SYS_IO_ERR_INVALID;
    }
    DWORD attrs = GetFileAttributesW(wpath);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0U) {
        free(wpath);
        velri_io_errf(err_msg, err_cap, "'%s' is a directory", path);
        return VELRI_SYS_IO_ERR_IS_DIR;
    }
    DWORD flags = FILE_ATTRIBUTE_NORMAL | (direct_io ? FILE_FLAG_NO_BUFFERING : 0U);
    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            flags, nullptr);
    DWORD open_err = GetLastError();
    free(wpath);
    if (fh == INVALID_HANDLE_VALUE) {
        velri_io_errf(err_msg, err_cap, "cannot open '%s' (win32 error %lu)", path,
                       (unsigned long)open_err);
        return VELRI_SYS_IO_ERR_IO;
    }
    *out_fh = fh;
    if (out_direct) *out_direct = direct_io;
    return VELRI_SYS_IO_OK;
}

/* ---- Filesystem Prefix Reading (UTF-8 -> UTF-16LE `*W` APIs) ---- */

velri_sys_io_status velri_sys_read_file_prefix(const char *path, void *buf, size_t max_bytes,
                                               size_t *out_read, char *err_msg, size_t err_cap) {
    if (out_read) *out_read = 0U;
    if (!path || path[0] == '\0' || (!buf && max_bytes > 0U)) {
        velri_io_errf(err_msg, err_cap, "invalid arguments");
        return VELRI_SYS_IO_ERR_INVALID;
    }
    HANDLE fh = INVALID_HANDLE_VALUE;
    velri_sys_io_status st_rc =
        win32_open_regular_ro(path, false, &fh, nullptr, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) return st_rc;
    size_t total = 0U;
    uint8_t *dst = (uint8_t *)buf;
    while (total < max_bytes) {
        size_t rem = max_bytes - total;
        DWORD chunk = (rem > (size_t)0x7FFFFFFFU) ? (DWORD)0x7FFFFFFFU : (DWORD)rem;
        DWORD got = 0U;
        if (!ReadFile(fh, dst + total, chunk, &got, nullptr)) {
            DWORD rerr = GetLastError();
            CloseHandle(fh);
            velri_io_errf(err_msg, err_cap, "cannot read '%s' (win32 error %lu)", path,
                           (unsigned long)rerr);
            return VELRI_SYS_IO_ERR_IO;
        }
        if (got == 0U) break;
        total += (size_t)got;
    }
    CloseHandle(fh);
    if (out_read) *out_read = total;
    return VELRI_SYS_IO_OK;
}

/* ---- Thread-Safe Positional Read-Only File Handle ---- */

struct velri_sys_file {
    HANDLE handle;
    uint64_t size;
    bool direct_io;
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
    HANDLE fh = INVALID_HANDLE_VALUE;
    bool used_direct = false;
    velri_sys_io_status st_rc =
        win32_open_regular_ro(path, direct_io, &fh, &used_direct, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) return st_rc;

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 0) {
        DWORD serr = GetLastError();
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "cannot stat '%s' (win32 error %lu)", path,
                       (unsigned long)serr);
        return VELRI_SYS_IO_ERR_IO;
    }

    velri_sys_file *f = (velri_sys_file *)calloc(1U, sizeof(*f));
    if (!f) {
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "out of memory allocating file handle");
        return VELRI_SYS_IO_ERR_IO;
    }
    f->handle = fh;
    f->size = (uint64_t)fsz.QuadPart;
    f->direct_io = used_direct;
    *out_file = f;
    return VELRI_SYS_IO_OK;
}

void velri_sys_file_close(velri_sys_file *file) {
    if (!file) {
        return;
    }
    if (file->handle && file->handle != INVALID_HANDLE_VALUE) {
        CloseHandle(file->handle);
    }
    free(file);
}

uint64_t velri_sys_file_size(const velri_sys_file *file) { return file ? file->size : 0U; }

size_t velri_sys_file_alignment(const velri_sys_file *file) {
    (void)file;
    return velri_sys_page_size();
}

bool velri_sys_file_is_direct(const velri_sys_file *file) { return file ? file->direct_io : false; }

velri_sys_io_status velri_sys_file_pread(const velri_sys_file *file, uint64_t offset, void *dst,
                                         size_t bytes, size_t *out_read) {
    if (out_read) {
        *out_read = 0U;
    }
    if (!file || !file->handle || file->handle == INVALID_HANDLE_VALUE || (!dst && bytes > 0U)) {
        return VELRI_SYS_IO_ERR_INVALID;
    }
    if (bytes == 0U || offset >= file->size) {
        return VELRI_SYS_IO_OK;
    }
    /* Synchronous handle, explicit OVERLAPPED offset: no shared seek and no
     * per-read event allocation. Windows serializes reads on this handle. */
    velri_sys_io_status ret = VELRI_SYS_IO_OK;
    size_t total = 0U;
    uint8_t *out = (uint8_t *)dst;
    while (total < bytes && offset + (uint64_t)total < file->size) {
        uint64_t cur_off = offset + (uint64_t)total;
        size_t rem = bytes - total;
        DWORD chunk = (rem > (size_t)0x7FFFFFFFU) ? (DWORD)0x7FFFFFFFU : (DWORD)rem;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.Offset = (DWORD)(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur_off >> 32U);
        DWORD got = 0U;
        if (!ReadFile(file->handle, out + total, chunk, &got, &ov)) {
            DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                ret = VELRI_SYS_IO_ERR_IO;
                break;
            }
        }
        if (got == 0U) {
            break;
        }
        total += (size_t)got;
        if (file->direct_io && got < chunk) {
            size_t page = velri_sys_page_size();
            if (((size_t)got & (page - 1U)) != 0U) {
                break;
            }
        }
    }
    if (ret == VELRI_SYS_IO_OK && out_read) {
        *out_read = total;
    }
    return ret;
}

/* ---- Read-Only Memory-Mapped Files & Page-Cache Control ---- */

/* PrefetchVirtualMemory is optional on the Windows 7 API baseline. */
typedef struct {
    PVOID VirtualAddress;
    SIZE_T NumberOfBytes;
} prefetch_range;
typedef BOOL (WINAPI *prefetch_fn)(HANDLE, ULONG_PTR, prefetch_range *, ULONG);

struct velri_sys_mmap {
    prefetch_fn prefetch;
    HANDLE file;
    HANDLE mapping;
    const uint8_t *base;
    size_t size;
};

velri_sys_mmap_status velri_sys_mmap_open_ro(const char *path, velri_sys_mmap **out_map,
                                             char *err_msg, size_t err_cap) {
    if (!out_map) return VELRI_SYS_MMAP_ERR_INVALID;
    *out_map = nullptr;
    if (!path || path[0] == '\0') {
        velri_io_errf(err_msg, err_cap, "empty file path");
        return VELRI_SYS_MMAP_ERR_INVALID;
    }

    HANDLE fh = INVALID_HANDLE_VALUE;
    velri_sys_io_status st_rc =
        win32_open_regular_ro(path, false, &fh, nullptr, err_msg, err_cap);
    if (st_rc != VELRI_SYS_IO_OK) {
        if (st_rc == VELRI_SYS_IO_ERR_INVALID) return VELRI_SYS_MMAP_ERR_INVALID;
        return (st_rc == VELRI_SYS_IO_ERR_IS_DIR) ? VELRI_SYS_MMAP_ERR_IS_DIR
                                                  : VELRI_SYS_MMAP_ERR_IO;
    }

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(fh, &fsz)) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "cannot stat '%s' (win32 error %lu)", path,
                       (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }
    if (fsz.QuadPart == 0) {
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "'%s' is empty", path);
        return VELRI_SYS_MMAP_ERR_EMPTY;
    }
    if (fsz.QuadPart < 0 || (uint64_t)fsz.QuadPart > (uint64_t)SIZE_MAX) {
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "file size out of range for '%s'", path);
        return VELRI_SYS_MMAP_ERR_TOO_LARGE;
    }

    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "CreateFileMapping failed for '%s' (win32 error %lu)",
                       path, (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }

    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        DWORD err = GetLastError();
        CloseHandle(mh);
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "MapViewOfFile failed for '%s' (win32 error %lu)", path,
                       (unsigned long)err);
        return VELRI_SYS_MMAP_ERR_IO;
    }

    velri_sys_mmap *m = (velri_sys_mmap *)calloc(1U, sizeof(*m));
    if (!m) {
        UnmapViewOfFile(view);
        CloseHandle(mh);
        CloseHandle(fh);
        velri_io_errf(err_msg, err_cap, "out of memory allocating mmap handle");
        return VELRI_SYS_MMAP_ERR_NOMEM;
    }
    m->file = fh;
    m->mapping = mh;
    HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    if (kernel) {
        FARPROC proc = GetProcAddress(kernel, "PrefetchVirtualMemory");
        static_assert(sizeof(proc) == sizeof(m->prefetch));
        memcpy(&m->prefetch, &proc, sizeof(proc));
    }
    m->base = (const uint8_t *)view;
    m->size = (size_t)fsz.QuadPart;
    *out_map = m;
    return VELRI_SYS_MMAP_OK;
}

void velri_sys_mmap_close(velri_sys_mmap *map) {
    if (!map) {
        return;
    }
    if (map->base) {
        UnmapViewOfFile(map->base);
    }
    if (map->mapping) {
        CloseHandle(map->mapping);
    }
    if (map->file && map->file != INVALID_HANDLE_VALUE) {
        CloseHandle(map->file);
    }
    free(map);
}

const uint8_t *velri_sys_mmap_data(const velri_sys_mmap *map) {
    return map ? map->base : nullptr;
}

size_t velri_sys_mmap_size(const velri_sys_mmap *map) { return map ? map->size : 0U; }

void velri_sys_mmap_evict(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    /* Windows trims clean read-only file-backed views automatically under memory pressure;
     * `DiscardVirtualMemory` applies only to private committed pages, so evict is a safe no-op. */
    (void)map;
    (void)offset;
    (void)bytes;
}

void velri_sys_mmap_prefetch(const velri_sys_mmap *map, size_t offset, size_t bytes) {
    if (velri_stream_active()) return;
    if (!map || !map->prefetch || !bytes || offset >= map->size) return;
    if (bytes > map->size - offset) bytes = map->size - offset;
    prefetch_range range = {(void *)(map->base + offset), bytes};
    (void)map->prefetch(GetCurrentProcess(), 1, &range, 0);
}

bool velri_sys_mkdir(const char *path) {
    if (!path || path[0] == '\0') {
        return false;
    }
    wchar_t *wpath = utf8_to_wide(path);
    if (!wpath) {
        return false;
    }
    BOOL ok = CreateDirectoryW(wpath, nullptr);
    DWORD err = ok ? ERROR_SUCCESS : GetLastError();
    free(wpath);
    return ok != FALSE || err == ERROR_ALREADY_EXISTS;
}
