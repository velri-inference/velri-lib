#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN

#include "os.h"

#include <malloc.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

/* ---- Aligned Memory ---- */

void *velri_os_aligned_alloc(size_t align, size_t bytes) {
    size_t eff_align = 0U, sz = 0U;
    if (!velri_os_aligned_size(align, bytes, &eff_align, &sz)) {
        return nullptr;
    }
    return _aligned_malloc(sz, eff_align);
}

void velri_os_aligned_free(void *ptr) { _aligned_free(ptr); }

/* ---- Monotonic Time & Sleep ---- */

uint64_t velri_os_monotonic_ns(void) {
    static _Atomic uint64_t g_qpf = 0;
    uint64_t freq = atomic_load_explicit(&g_qpf, memory_order_relaxed);
    if (freq == 0U) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        freq = (f.QuadPart > 0) ? (uint64_t)f.QuadPart : UINT64_C(1);
        atomic_store_explicit(&g_qpf, freq, memory_order_relaxed);
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    uint64_t q = (uint64_t)c.QuadPart;
    return (q / freq) * UINT64_C(1000000000) + ((q % freq) * UINT64_C(1000000000)) / freq;
}

void velri_os_sleep_ms(uint32_t ms) {
    if (ms > 0U) {
        Sleep(ms);
    }
}

/* ---- Dynamic Shared Library Loading ---- */

velri_os_lib *velri_os_dlopen(const char *const *candidates) {
    if (!candidates) {
        return nullptr;
    }
    for (size_t i = 0U; candidates[i] != nullptr; ++i) {
        HMODULE h = LoadLibraryA(candidates[i]);
        if (h) {
            return (velri_os_lib *)h;
        }
    }
    return nullptr;
}

void *velri_os_dlsym(velri_os_lib *lib, const char *symbol) {
    if (!lib || !symbol) {
        return nullptr;
    }
    FARPROC p = GetProcAddress((HMODULE)lib, symbol);
    void *out = nullptr;
    memcpy(&out, &p, sizeof(out));
    return out;
}

void velri_os_dlclose(velri_os_lib *lib) {
    if (lib) {
        FreeLibrary((HMODULE)lib);
    }
}

/* ---- Threads, Mutex, Condition Variable ---- */

struct velri_os_thread {
    HANDLE handle;
    velri_os_thread_fn fn;
    void *arg;
};

struct velri_os_mutex {
    CRITICAL_SECTION handle;
};

struct velri_os_cond {
    CONDITION_VARIABLE handle;
};

static DWORD WINAPI win32_thread_trampoline(LPVOID raw) {
    velri_os_thread *t = (velri_os_thread *)raw;
    t->fn(t->arg);
    return 0;
}

bool velri_os_thread_spawn(velri_os_thread **out_thread, velri_os_thread_fn fn, void *arg) {
    if (!out_thread || !fn) {
        return false;
    }
    *out_thread = nullptr;
    velri_os_thread *t = (velri_os_thread *)calloc(1U, sizeof(*t));
    if (!t) {
        return false;
    }
    t->fn = fn;
    t->arg = arg;
    t->handle = CreateThread(nullptr, 0, win32_thread_trampoline, t, 0, nullptr);
    if (!t->handle) {
        free(t);
        return false;
    }
    *out_thread = t;
    return true;
}

void velri_os_thread_join(velri_os_thread *thread) {
    if (!thread) {
        return;
    }
    WaitForSingleObject(thread->handle, INFINITE);
    CloseHandle(thread->handle);
    free(thread);
}

bool velri_os_mutex_create(velri_os_mutex **out_mtx) {
    if (!out_mtx) {
        return false;
    }
    *out_mtx = nullptr;
    velri_os_mutex *m = (velri_os_mutex *)calloc(1U, sizeof(*m));
    if (!m) {
        return false;
    }
    InitializeCriticalSection(&m->handle);
    *out_mtx = m;
    return true;
}

void velri_os_mutex_destroy(velri_os_mutex *mtx) {
    if (!mtx) {
        return;
    }
    DeleteCriticalSection(&mtx->handle);
    free(mtx);
}

void velri_os_mutex_lock(velri_os_mutex *mtx) { EnterCriticalSection(&mtx->handle); }

void velri_os_mutex_unlock(velri_os_mutex *mtx) { LeaveCriticalSection(&mtx->handle); }

static SRWLOCK g_static_locks[VELRI_OS_STATIC_LOCK_COUNT] = {
    [VELRI_OS_STATIC_LOCK_LOADER] = SRWLOCK_INIT,
};

void velri_os_static_lock_acquire(velri_os_static_lock_id id) {
    if (id < VELRI_OS_STATIC_LOCK_COUNT) {
        AcquireSRWLockExclusive(&g_static_locks[id]);
    }
}

void velri_os_static_lock_release(velri_os_static_lock_id id) {
    if (id < VELRI_OS_STATIC_LOCK_COUNT) {
        ReleaseSRWLockExclusive(&g_static_locks[id]);
    }
}

bool velri_os_cond_create(velri_os_cond **out_cv) {
    if (!out_cv) {
        return false;
    }
    *out_cv = nullptr;
    velri_os_cond *c = (velri_os_cond *)calloc(1U, sizeof(*c));
    if (!c) {
        return false;
    }
    InitializeConditionVariable(&c->handle);
    *out_cv = c;
    return true;
}

void velri_os_cond_destroy(velri_os_cond *cv) { free(cv); }

void velri_os_cond_wait(velri_os_cond *cv, velri_os_mutex *mtx) {
    SleepConditionVariableCS(&cv->handle, &mtx->handle, INFINITE);
}

void velri_os_cond_signal(velri_os_cond *cv) { WakeConditionVariable(&cv->handle); }

void velri_os_cond_broadcast(velri_os_cond *cv) { WakeAllConditionVariable(&cv->handle); }

/* ---- CPU Hints ---- */

int velri_os_hardware_threads(void) {
    DWORD nproc = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (nproc == 0U) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        nproc = si.dwNumberOfProcessors;
    }
    return (nproc > 0U && nproc < 65536U) ? (int)nproc : 1;
}

uint32_t velri_os_available_physical_cores(void) {
    /* Support both single-group (<=64 CPUs) and multi-group (>64 CPUs) Windows systems. */
    USHORT groups[64];
    USHORT num_groups = 64U;
    HANDLE process = GetCurrentProcess();
    if (!GetProcessGroupAffinity(process, &num_groups, groups) || num_groups == 0U) {
        return 0U;
    }
    DWORD_PTR single_allowed = 0, system_mask = 0;
    bool use_single_mask = (num_groups == 1U) &&
                           GetProcessAffinityMask(process, &single_allowed, &system_mask);

    DWORD bytes = 0U;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (bytes == 0U) {
        return 0U;
    }
    unsigned char *buf = (unsigned char *)malloc(bytes);
    if (!buf) {
        return 0U;
    }
    uint32_t count = 0U;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore,
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &bytes)) {
        for (DWORD offset = 0U; offset < bytes;) {
            const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *entry =
                (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + offset);
            bool matched = false;
            for (WORD i = 0; i < entry->Processor.GroupCount && !matched; ++i) {
                const GROUP_AFFINITY *mask = &entry->Processor.GroupMask[i];
                if (use_single_mask) {
                    if (mask->Group == groups[0] && (mask->Mask & single_allowed) != 0) {
                        matched = true;
                    }
                } else {
                    for (USHORT g = 0U; g < num_groups; ++g) {
                        if (mask->Group == groups[g] && mask->Mask != 0) {
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if (matched) {
                ++count;
            }
            offset += entry->Size;
        }
    }
    free(buf);
    return count;
}

bool velri_os_pin_supported(void) { return false; }

velri_os_pin_plan *velri_os_pin_acquire(size_t num_workers) {
    (void)num_workers;
    return nullptr;
}

void velri_os_pin_release(velri_os_pin_plan *plan) { (void)plan; }

bool velri_os_pin_worker(const velri_os_pin_plan *plan, size_t worker_id) {
    (void)plan;
    (void)worker_id;
    return false;
}

void velri_os_caller_guard_enter(const velri_os_pin_plan *plan, velri_os_affinity_guard *guard) {
    (void)plan;
    guard->plan = nullptr;
    guard->mask_bytes = 0U;
    guard->active = false;
}

void velri_os_caller_guard_leave(const velri_os_affinity_guard *guard) { (void)guard; }

void velri_os_cpu_relax(void) { YieldProcessor(); }

size_t velri_os_ctz64(uint64_t x) {
    if (x == 0U) {
        return 64U;
    }
#if defined(_MSC_VER)
    unsigned long idx = 0;
#if defined(_WIN64)
    _BitScanForward64(&idx, x);
    return (size_t)idx;
#else
    uint32_t lo = (uint32_t)x;
    if (lo != 0U) {
        _BitScanForward(&idx, lo);
        return (size_t)idx;
    }
    _BitScanForward(&idx, (uint32_t)(x >> 32));
    return 32U + (size_t)idx;
#endif
#else
    return (size_t)__builtin_ctzll(x);
#endif
}

/* ---- Persistent Per-User Binary Cache Files ---- */

static bool cache_filename_valid(const char *filename) {
    if (!filename || filename[0] == '\0' || filename[0] == '.') {
        return false;
    }
    for (const char *p = filename; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\') {
            return false;
        }
    }
    return true;
}

static void mkdir_parents_win32(const char *path) {
    if (!path || path[0] == '\0') {
        return;
    }
    char tmp[1024];
    int n = snprintf(tmp, sizeof(tmp), "%s", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) {
        return;
    }
    for (size_t i = 1U; tmp[i] != '\0'; ++i) {
        if ((tmp[i] == '\\' || tmp[i] == '/') && !(i == 2U && tmp[1] == ':')) {
            char saved = tmp[i];
            tmp[i] = '\0';
            (void)CreateDirectoryA(tmp, nullptr);
            tmp[i] = saved;
        }
    }
    (void)CreateDirectoryA(tmp, nullptr);
}

static bool resolve_cache_dir(char *out, size_t cap, bool create_dirs) {
    char base[512];
    DWORD got = GetEnvironmentVariableA("VELRI_CACHE_DIR", base, (DWORD)sizeof(base));
    if (got > 0U && got < (DWORD)sizeof(base)) {
        int n = snprintf(out, cap, "%s", base);
        if (n <= 0 || (size_t)n >= cap) {
            return false;
        }
        if (create_dirs) {
            mkdir_parents_win32(out);
        }
        return true;
    }
    got = GetEnvironmentVariableA("LOCALAPPDATA", base, (DWORD)sizeof(base));
    if (got == 0U || got >= (DWORD)sizeof(base)) {
        return false;
    }
    int n = snprintf(out, cap, "%s\\velri", base);
    if (n <= 0 || (size_t)n >= cap) {
        return false;
    }
    if (create_dirs) {
        mkdir_parents_win32(out);
    }
    return true;
}

bool velri_os_cache_read(const char *filename, size_t max_bytes, void **out_data,
                         size_t *out_bytes) {
    if (!out_data || !out_bytes) {
        return false;
    }
    *out_data = nullptr;
    *out_bytes = 0U;
    if (!cache_filename_valid(filename) || max_bytes == 0U) {
        return false;
    }
    char dir[640];
    if (!resolve_cache_dir(dir, sizeof(dir), false)) {
        return false;
    }
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s\\%s", dir, filename);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        return false;
    }
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0 ||
        (uint64_t)fsz.QuadPart > (uint64_t)max_bytes) {
        CloseHandle(h);
        return false;
    }
    size_t sz = (size_t)fsz.QuadPart;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        CloseHandle(h);
        return false;
    }
    size_t got = 0U;
    while (got < sz) {
        size_t rem = sz - got;
        DWORD req = (rem > (size_t)MAXDWORD) ? MAXDWORD : (DWORD)rem;
        DWORD nread = 0U;
        if (!ReadFile(h, buf + got, req, &nread, nullptr) || nread == 0U) {
            free(buf);
            CloseHandle(h);
            return false;
        }
        got += (size_t)nread;
    }
    CloseHandle(h);
    *out_data = buf;
    *out_bytes = sz;
    return true;
}

bool velri_os_cache_write_atomic(const char *filename, const void *data, size_t bytes) {
    if (!cache_filename_valid(filename) || !data || bytes == 0U) {
        return false;
    }
    char dir[640];
    if (!resolve_cache_dir(dir, sizeof(dir), true)) {
        return false;
    }
    char path[1024];
    char tmp_path[1120];
    static _Atomic uint32_t g_tmp_seq = 0U;
    uint32_t seq = atomic_fetch_add_explicit(&g_tmp_seq, 1U, memory_order_relaxed);
    int n1 = snprintf(path, sizeof(path), "%s\\%s", dir, filename);
    int n2 = snprintf(tmp_path, sizeof(tmp_path), "%s\\.%s.tmp.%lu.%u", dir, filename,
                      (unsigned long)GetCurrentProcessId(), (unsigned)seq);
    if (n1 <= 0 || (size_t)n1 >= sizeof(path) || n2 <= 0 || (size_t)n2 >= sizeof(tmp_path)) {
        return false;
    }
    HANDLE h = CreateFileA(tmp_path, GENERIC_WRITE, 0U, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const uint8_t *src = (const uint8_t *)data;
    size_t written = 0U;
    while (written < bytes) {
        size_t rem = bytes - written;
        DWORD req = (rem > (size_t)MAXDWORD) ? MAXDWORD : (DWORD)rem;
        DWORD nw = 0U;
        if (!WriteFile(h, src + written, req, &nw, nullptr) || nw == 0U) {
            CloseHandle(h);
            (void)DeleteFileA(tmp_path);
            return false;
        }
        written += (size_t)nw;
    }
    CloseHandle(h);
    if (!MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING)) {
        (void)DeleteFileA(tmp_path);
        return false;
    }
    return true;
}
