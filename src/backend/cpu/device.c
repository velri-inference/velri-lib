#include "backend.h"
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * CPU Backend Device Lifecycle, Option Validation, and Registration.
 *
 * Supported `backends.cpu` options:
 *   - `threads`:            "0" (auto) .. "256"
 *   - `reserve-cores`:      "0" .. "UINT32_MAX" (default 1)
 *   - `use-physical-cores`: "true" / "false" (default true)
 *   - `affinity`:           "auto" | "none" | "required"
 *   - `variant`:            "auto" | "base" | "avx2" | "avx512"
 *   - `prefill-chunk-size`: positive integer (optional preferred prefill chunk hint)
 */

typedef struct {
    uint32_t req_workers;
    uint32_t reserve_cores;
    uint32_t prefill_chunk;
    bool use_physical_cores;
    cpu_isa_variant req_var;
    velri_pool_affinity affinity;
} cpu_device_opts;

typedef struct {
    const char *name;
    int value;
} cpu_enum_opt;

static void set_opt_err(char *err_msg, size_t err_cap, const char *fmt, ...) {
    if (!err_msg || err_cap == 0U) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_msg, err_cap, fmt, ap);
    va_end(ap);
}

static bool parse_u32_opt(const char *s, uint32_t max_val, uint32_t *out) {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > (unsigned long)max_val) return false;
    *out = (uint32_t)v;
    return true;
}

static bool parse_enum_opt(const char *s, const cpu_enum_opt *tab, size_t count, int *out) {
    if (!s) return false;
    for (size_t i = 0U; i < count; ++i) {
        if (strcmp(s, tab[i].name) == 0) {
            *out = tab[i].value;
            return true;
        }
    }
    return false;
}

static bool parse_bool_opt(const char *s, bool *out) {
    static const cpu_enum_opt k_bools[] = {{"true", 1}, {"1", 1}, {"false", 0}, {"0", 0}};
    int v = 0;
    if (!parse_enum_opt(s, k_bools, sizeof(k_bools) / sizeof(k_bools[0]), &v)) return false;
    *out = (v != 0);
    return true;
}

static velri_status cpu_parse_option(const char *key, const char *value, cpu_device_opts *cfg,
                                     char *err_msg, size_t err_cap) {
    if (!key || !value) return VELRI_ERR_INVALID;
    if (strcmp(key, "threads") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, VELRI_POOL_MAX_WORKERS, &n)) {
            set_opt_err(err_msg, err_cap, "backends.cpu.threads must be 0..%u",
                        (unsigned)VELRI_POOL_MAX_WORKERS);
            return VELRI_ERR_INVALID;
        }
        if (cfg) cfg->req_workers = n;
        return VELRI_OK;
    }
    if (strcmp(key, "reserve-cores") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, UINT32_MAX, &n)) {
            set_opt_err(err_msg, err_cap, "backends.cpu.reserve-cores must be 0..%u", UINT32_MAX);
            return VELRI_ERR_INVALID;
        }
        if (cfg) cfg->reserve_cores = n;
        return VELRI_OK;
    }
    if (strcmp(key, "use-physical-cores") == 0) {
        bool b = false;
        if (!parse_bool_opt(value, &b)) {
            set_opt_err(err_msg, err_cap, "backends.cpu.use-physical-cores must be true or false");
            return VELRI_ERR_INVALID;
        }
        if (cfg) cfg->use_physical_cores = b;
        return VELRI_OK;
    }
    if (strcmp(key, "affinity") == 0) {
        static const cpu_enum_opt k_aff[] = {
            {"auto", VELRI_POOL_AFFINITY_AUTO},
            {"none", VELRI_POOL_AFFINITY_NONE},
            {"required", VELRI_POOL_AFFINITY_REQUIRED},
        };
        int v = 0;
        if (!parse_enum_opt(value, k_aff, sizeof(k_aff) / sizeof(k_aff[0]), &v)) {
            set_opt_err(err_msg, err_cap,
                        "backends.cpu.affinity must be 'auto', 'none', or 'required'");
            return VELRI_ERR_INVALID;
        }
        if ((velri_pool_affinity)v == VELRI_POOL_AFFINITY_REQUIRED && !velri_os_pin_supported()) {
            set_opt_err(err_msg, err_cap,
                        "backends.cpu.affinity='required': worker pinning is unavailable on this OS");
            return VELRI_ERR_UNSUPPORTED;
        }
        if (cfg) cfg->affinity = (velri_pool_affinity)v;
        return VELRI_OK;
    }
    if (strcmp(key, "variant") == 0) {
        static const cpu_enum_opt k_var[] = {
            {"auto", CPU_ISA_AUTO}, {"base", CPU_ISA_BASE},
            {"avx2", CPU_ISA_AVX2}, {"avx512", CPU_ISA_AVX512},
        };
        int v = 0;
        if (!parse_enum_opt(value, k_var, sizeof(k_var) / sizeof(k_var[0]), &v)) {
            set_opt_err(err_msg, err_cap,
                        "backends.cpu.variant must be 'auto', 'base', 'avx2', or 'avx512'");
            return VELRI_ERR_INVALID;
        }
        if (!velri_cpu_caps_variant_supported((cpu_isa_variant)v)) {
            set_opt_err(err_msg, err_cap,
                        "backends.cpu.variant='%s' unavailable on this host or build", value);
            return VELRI_ERR_UNSUPPORTED;
        }
        if (cfg) cfg->req_var = (cpu_isa_variant)v;
        return VELRI_OK;
    }
    if (strcmp(key, "prefill-chunk-size") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, UINT32_MAX, &n) || n == 0U) {
            set_opt_err(err_msg, err_cap,
                        "backends.cpu.prefill-chunk-size must be a positive integer");
            return VELRI_ERR_INVALID;
        }
        if (cfg) cfg->prefill_chunk = n;
        return VELRI_OK;
    }
    set_opt_err(err_msg, err_cap, "unknown backends.cpu option '%s'", key);
    return VELRI_ERR_INVALID;
}

static velri_status cpu_validate_option(const char *key, const char *value, char *err_msg,
                                        size_t err_cap) {
    return cpu_parse_option(key, value, nullptr, err_msg, err_cap);
}

static velri_status cpu_enumerate_devices(uint32_t *out_count) {
    if (!out_count) {
        return VELRI_ERR_INVALID;
    }
    *out_count = 1U;
    return VELRI_OK;
}

static void cpu_free_device_resources(velri_backend_device *dev) {
    if (!dev) {
        return;
    }
    velri_pool_destroy(dev->pool);
    for (uint32_t i = 0U; i < CPU_FALLBACK_SLOTS; ++i) {
        velri_os_aligned_free(dev->fallback_scratch[i]);
    }
    velri_os_aligned_free(dev->fallback_shared);
    velri_os_mutex_destroy(dev->fallback_mtx);
    for (uint32_t i = 0U; i < CPU_SPLITKV_SLOTS; ++i) {
        velri_os_aligned_free(dev->splitkv_slots[i]);
    }
    for (uint32_t i = 0U; i < CPU_CORR_SLOTS; ++i) {
        velri_os_aligned_free(dev->corr_slots[i]);
    }
    free(dev);
}

static velri_status cpu_open_device(uint32_t local_index, const velri_backend_option *opts,
                                    uint32_t num_opts, velri_backend_device **out_dev) {
    if (!out_dev || (num_opts > 0U && !opts)) {
        return VELRI_ERR_INVALID;
    }
    *out_dev = nullptr;
    if (local_index != 0U) {
        return VELRI_ERR_NOT_FOUND;
    }

    cpu_device_opts cfg = {
        .reserve_cores = 1U,
        .use_physical_cores = true,
        .req_var = CPU_ISA_AUTO,
        .affinity = VELRI_POOL_AFFINITY_AUTO,
    };
    for (uint32_t i = 0U; i < num_opts; ++i) {
        velri_status vst = cpu_parse_option(opts[i].key, opts[i].value, &cfg, nullptr, 0U);
        if (vst != VELRI_OK) {
            return vst;
        }
    }

    const slang_cpu_vtable *vt = velri_cpu_resolve_slang_vt(cfg.req_var);
    if (!vt) {
        return VELRI_ERR_UNSUPPORTED;
    }

    velri_backend_device *dev = (velri_backend_device *)calloc(1U, sizeof(*dev));
    if (!dev) {
        return VELRI_ERR_NOMEM;
    }
    if (!velri_os_mutex_create(&dev->fallback_mtx)) {
        free(dev);
        return VELRI_ERR_NOMEM;
    }

    size_t nw = cfg.req_workers;
    if (nw == 0U) {
        if (cfg.use_physical_cores) {
            uint32_t cores = velri_os_available_physical_cores();
            if (cores > 0U) {
                nw = cores;
            } else {
                const cpu_isa_info *ci = velri_cpu_caps_info();
                int hw = ci->hardware_threads > 0 ? ci->hardware_threads : 1;
                nw = (size_t)(hw > 16 ? hw / 2 : hw);
            }
        } else {
            const cpu_isa_info *ci = velri_cpu_caps_info();
            int hw = ci->hardware_threads > 0 ? ci->hardware_threads : 1;
            nw = (size_t)hw;
        }
        nw = (nw > cfg.reserve_cores) ? (nw - cfg.reserve_cores) : 1U;
        if (nw > (size_t)VELRI_POOL_MAX_WORKERS) {
            nw = (size_t)VELRI_POOL_MAX_WORKERS;
        }
    }
    dev->workers = nw;
    dev->preferred_prefill_chunk = cfg.prefill_chunk;
    dev->affinity = cfg.affinity;
    dev->resolved_variant = velri_cpu_caps_resolve_variant(cfg.req_var);
    dev->vt = vt;
    dev->w8a8 = &velri_w8a8_portable;
#if VELRI_X86_VARIANTS
    if (dev->resolved_variant == CPU_ISA_AVX2 || dev->resolved_variant == CPU_ISA_AVX512) {
        dev->w8a8 = &velri_w8a8_avx2;
    }
    if (dev->resolved_variant == CPU_ISA_AVX512 && velri_cpu_caps_info()->has_avx512_vnni) {
        dev->w8a8 = &velri_w8a8_vnni;
    }
#endif

    velri_status st = VELRI_ERR_NOMEM;
    for (uint32_t i = 0U; i < CPU_FALLBACK_SLOTS; ++i) {
        atomic_flag_clear(&dev->fallback_busy[i]);
        dev->fallback_scratch[i] =
            velri_os_aligned_alloc(CPU_MIN_ALIGN_BYTES, VELRI_POOL_SCRATCH_BYTES);
        if (!dev->fallback_scratch[i]) goto fail;
    }
    dev->fallback_shared = velri_os_aligned_alloc(CPU_MIN_ALIGN_BYTES, VELRI_POOL_SCRATCH_BYTES);
    if (!dev->fallback_shared) goto fail;
    for (uint32_t i = 0U; i < CPU_CORR_SLOTS; ++i) {
        atomic_flag_clear(&dev->corr_busy[i]);
        dev->corr_slots[i] = (uint32_t *)velri_os_aligned_alloc(
            CPU_MIN_ALIGN_BYTES, (size_t)CPU_CORR_CACHE_MAX_ROWS * sizeof(uint32_t));
        if (!dev->corr_slots[i]) goto fail;
    }
    for (uint32_t i = 0U; i < CPU_SPLITKV_SLOTS; ++i) {
        atomic_flag_clear(&dev->splitkv_busy[i]);
        if (nw > 1U) {
            dev->splitkv_slots[i] = (float *)velri_os_aligned_alloc(
                CPU_MIN_ALIGN_BYTES, (size_t)CPU_SPLITKV_SLOT_FLOATS * sizeof(float));
            if (!dev->splitkv_slots[i]) goto fail;
        }
    }

    if (nw > 1U) {
        st = velri_pool_create_ex(nw, cfg.affinity, &dev->pool);
        if (st != VELRI_OK) goto fail;
    }
    *out_dev = dev;
    return VELRI_OK;

fail:
    cpu_free_device_resources(dev);
    return st;
}

static velri_status cpu_query_caps(const velri_backend_device *dev, velri_device_caps *out_caps) {
    if (!dev || !out_caps) {
        return VELRI_ERR_INVALID;
    }
    memset(out_caps, 0, sizeof(*out_caps));
    snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "%s", "cpu");
    snprintf(out_caps->device_name, sizeof(out_caps->device_name), "Slang AOT CPU (workers=%zu)",
             dev->workers);
    snprintf(out_caps->variant_info, sizeof(out_caps->variant_info), "%s",
             velri_cpu_caps_variant_name(dev->resolved_variant));
    out_caps->local_index = 0U;
    out_caps->is_host_memory = true;
    out_caps->is_uma = true;
    out_caps->mem_total_known = false;
    out_caps->mem_total_bytes = 0U;
    out_caps->min_align_bytes = CPU_MIN_ALIGN_BYTES;
    out_caps->worker_count = (uint32_t)dev->workers;
    out_caps->preferred_prefill_chunk = dev->preferred_prefill_chunk;
    return VELRI_OK;
}

static velri_status cpu_apply_program_options(const velri_backend_device *dev,
                                              const velri_backend_option *opts, uint32_t num_opts,
                                              velri_device_caps *io_caps) {
    (void)dev;
    if (!io_caps || (num_opts > 0U && !opts)) {
        return VELRI_ERR_INVALID;
    }
    cpu_device_opts cfg = {.prefill_chunk = 0U};
    for (uint32_t i = 0U; i < num_opts; ++i) {
        velri_status st = cpu_parse_option(opts[i].key, opts[i].value, &cfg, nullptr, 0U);
        if (st != VELRI_OK) {
            return st;
        }
    }
    if (cfg.prefill_chunk > 0U) {
        io_caps->preferred_prefill_chunk = cfg.prefill_chunk;
    }
    return VELRI_OK;
}

static void cpu_close_device(velri_backend_device *dev) {
    cpu_free_device_resources(dev);
}

static bool cpu_option_compatible(const char *key, const char *active_or_null,
                                  const char *requested) {
    if (!key || !requested) {
        return false;
    }
    if (strcmp(key, "prefill-chunk-size") == 0) {
        return true;
    }
    if (strcmp(key, "use-physical-cores") == 0) {
        bool req_b = false;
        if (!parse_bool_opt(requested, &req_b)) {
            return false;
        }
        bool act_b = true;
        if (active_or_null && !parse_bool_opt(active_or_null, &act_b)) {
            return false;
        }
        return act_b == req_b;
    }
    if (active_or_null) {
        return strcmp(active_or_null, requested) == 0;
    }
    static const struct { const char *k; const char *def; } k_defs[] = {
        {"threads", "0"}, {"reserve-cores", "1"}, {"affinity", "auto"}, {"variant", "auto"},
    };
    for (size_t i = 0U; i < sizeof(k_defs) / sizeof(k_defs[0]); ++i) {
        if (strcmp(key, k_defs[i].k) == 0) {
            return strcmp(requested, k_defs[i].def) == 0;
        }
    }
    return false;
}

static const velri_backend_vtable g_cpu_vtable = {
    .name = "cpu",
    .contract_version = VELRI_BACKEND_CONTRACT_VERSION,
    .validate_option = cpu_validate_option,
    .option_compatible = cpu_option_compatible,
    .enumerate_devices = cpu_enumerate_devices,
    .open_device = cpu_open_device,
    .query_caps = cpu_query_caps,
    .apply_program_options = cpu_apply_program_options,
    .close_device = cpu_close_device,
    .alloc = velri_cpu_alloc,
    .free = velri_cpu_free,
    .copy_to_ram = velri_cpu_copy_to_ram,
    .copy_from_ram = velri_cpu_copy_from_ram,
    .zero_mem = velri_cpu_zero_mem,
    .query_alloc_count = velri_cpu_query_alloc_count,
    .describe_weight_pack = velri_cpu_describe_weight_pack,
    .pack_weight = velri_cpu_pack_weight,
    .query_operation = velri_cpu_query_operation,
    .query_region = velri_cpu_query_region,
    .prepare_op = nullptr,
    .prepare_region = velri_cpu_prepare_region,
    .destroy_prepared_op = velri_cpu_destroy_prepared_op,
    .plan_extend_lifetimes = velri_cpu_plan_extend_lifetimes,
    .submit = velri_cpu_submit,
    .submit_batch = velri_cpu_submit_batch,
    .wait = nullptr,
    .destroy_completion = nullptr,
    .capture_graph = nullptr,
    .destroy_captured_graph = nullptr,
    .replay_graph = nullptr,
};

const velri_backend_vtable *velri_backend_cpu_vtable(void) { return &g_cpu_vtable; }
