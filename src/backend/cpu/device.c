#include "backend.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * CPU Backend Device Lifecycle, Option Validation, and Registration.
 *
 * Supported `backends.cpu` options:
 *   - `threads`:            "0" (auto) .. "256"
 *   - `reserve-cores`:      "0" .. "UINT32_MAX" (default 1 when use-physical-cores=true)
 *   - `use-physical-cores`: "true" / "false" (default true)
 *   - `affinity`:           "auto" | "none" | "required"
 *   - `variant`:            "auto" | "base" | "avx2" | "avx512"
 *   - `prefill-chunk-size`: positive integer (optional preferred prefill chunk hint)
 */

static bool parse_u32_opt(const char *s, uint32_t max_val, uint32_t *out) {
    if (!s || s[0] < '0' || s[0] > '9') {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > (unsigned long)max_val) {
        return false;
    }
    *out = (uint32_t)v;
    return true;
}

static bool parse_bool_opt(const char *s, bool *out) {
    if (!s) return false;
    if (strcmp(s, "true") == 0 || strcmp(s, "1") == 0) {
        *out = true;
        return true;
    }
    if (strcmp(s, "false") == 0 || strcmp(s, "0") == 0) {
        *out = false;
        return true;
    }
    return false;
}

static bool parse_variant_opt(const char *s, cpu_isa_variant *out) {
    if (!s) return false;
    if (strcmp(s, "auto") == 0) { *out = CPU_ISA_AUTO; return true; }
    if (strcmp(s, "base") == 0) { *out = CPU_ISA_BASE; return true; }
    if (strcmp(s, "avx2") == 0) { *out = CPU_ISA_AVX2; return true; }
    if (strcmp(s, "avx512") == 0) { *out = CPU_ISA_AVX512; return true; }
    return false;
}

static bool parse_affinity_opt(const char *s, velri_pool_affinity *out) {
    if (!s) return false;
    if (strcmp(s, "auto") == 0) { *out = VELRI_POOL_AFFINITY_AUTO; return true; }
    if (strcmp(s, "none") == 0) { *out = VELRI_POOL_AFFINITY_NONE; return true; }
    if (strcmp(s, "required") == 0) { *out = VELRI_POOL_AFFINITY_REQUIRED; return true; }
    return false;
}

static velri_status cpu_validate_option(const char *key, const char *value, char *err_msg,
                                        size_t err_cap) {
    if (!key || !value) {
        return VELRI_ERR_INVALID;
    }
    if (strcmp(key, "threads") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, VELRI_POOL_MAX_WORKERS, &n)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.cpu.threads must be 0..%u",
                         (unsigned)VELRI_POOL_MAX_WORKERS);
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "reserve-cores") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, UINT32_MAX, &n)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.cpu.reserve-cores must be 0..%u",
                         UINT32_MAX);
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "use-physical-cores") == 0) {
        bool b = false;
        if (!parse_bool_opt(value, &b)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.cpu.use-physical-cores must be true or false");
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "affinity") == 0) {
        velri_pool_affinity aff = VELRI_POOL_AFFINITY_AUTO;
        if (!parse_affinity_opt(value, &aff)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.cpu.affinity must be 'auto', 'none', or 'required'");
            }
            return VELRI_ERR_INVALID;
        }
        if (aff == VELRI_POOL_AFFINITY_REQUIRED && !velri_os_pin_supported()) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap,
                         "backends.cpu.affinity='required': worker pinning is unavailable on this OS");
            }
            return VELRI_ERR_UNSUPPORTED;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "variant") == 0) {
        cpu_isa_variant v = CPU_ISA_AUTO;
        if (!parse_variant_opt(value, &v)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap,
                         "backends.cpu.variant must be 'auto', 'base', 'avx2', or 'avx512'");
            }
            return VELRI_ERR_INVALID;
        }
        if (!velri_cpu_caps_variant_supported(v)) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap, "backends.cpu.variant='%s' unavailable on this host or build",
                         value);
            }
            return VELRI_ERR_UNSUPPORTED;
        }
        return VELRI_OK;
    }
    if (strcmp(key, "prefill-chunk-size") == 0) {
        uint32_t n = 0U;
        if (!parse_u32_opt(value, UINT32_MAX, &n) || n == 0U) {
            if (err_msg && err_cap) {
                snprintf(err_msg, err_cap,
                         "backends.cpu.prefill-chunk-size must be a positive integer");
            }
            return VELRI_ERR_INVALID;
        }
        return VELRI_OK;
    }
    if (err_msg && err_cap) {
        snprintf(err_msg, err_cap, "unknown backends.cpu option '%s'", key);
    }
    return VELRI_ERR_INVALID;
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

    uint32_t req_workers = 0U;
    uint32_t reserve_cores = 1U;
    uint32_t prefill_chunk = 0U;
    bool use_physical_cores = true;
    cpu_isa_variant req_var = CPU_ISA_AUTO;
    velri_pool_affinity affinity = VELRI_POOL_AFFINITY_AUTO;

    for (uint32_t i = 0U; i < num_opts; ++i) {
        velri_status vst = cpu_validate_option(opts[i].key, opts[i].value, nullptr, 0U);
        if (vst != VELRI_OK) {
            return vst;
        }
        if (strcmp(opts[i].key, "threads") == 0) {
            (void)parse_u32_opt(opts[i].value, VELRI_POOL_MAX_WORKERS, &req_workers);
        } else if (strcmp(opts[i].key, "reserve-cores") == 0) {
            (void)parse_u32_opt(opts[i].value, UINT32_MAX, &reserve_cores);
        } else if (strcmp(opts[i].key, "use-physical-cores") == 0) {
            (void)parse_bool_opt(opts[i].value, &use_physical_cores);
        } else if (strcmp(opts[i].key, "affinity") == 0) {
            (void)parse_affinity_opt(opts[i].value, &affinity);
        } else if (strcmp(opts[i].key, "variant") == 0) {
            (void)parse_variant_opt(opts[i].value, &req_var);
        } else if (strcmp(opts[i].key, "prefill-chunk-size") == 0) {
            (void)parse_u32_opt(opts[i].value, UINT32_MAX, &prefill_chunk);
        }
    }

    const slang_cpu_vtable *vt = velri_cpu_resolve_slang_vt(req_var);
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

    size_t nw = req_workers;
    if (nw == 0U) {
        if (use_physical_cores) {
            uint32_t cores = velri_os_available_physical_cores();
            if (cores > 0U) {
                nw = cores > reserve_cores ? cores - reserve_cores : 1U;
            }
        }
        if (nw == 0U) {
            const cpu_isa_info *ci = velri_cpu_caps_info();
            int hw = ci->hardware_threads > 0 ? ci->hardware_threads : 1;
            nw = (size_t)(hw > 16 ? hw / 2 : hw);
            if (use_physical_cores && reserve_cores > 0U) {
                nw = nw > reserve_cores ? nw - reserve_cores : 1U;
            }
        }
        if (nw > (size_t)VELRI_POOL_MAX_WORKERS) {
            nw = (size_t)VELRI_POOL_MAX_WORKERS;
        }
    }
    dev->workers = nw;
    dev->preferred_prefill_chunk = prefill_chunk;
    dev->affinity = affinity;
    dev->resolved_variant = velri_cpu_caps_resolve_variant(req_var);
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

    for (uint32_t i = 0U; i < CPU_FALLBACK_SLOTS; ++i) {
        atomic_flag_clear(&dev->fallback_busy[i]);
        dev->fallback_scratch[i] =
            velri_os_aligned_alloc(CPU_MIN_ALIGN_BYTES, VELRI_POOL_SCRATCH_BYTES);
        if (!dev->fallback_scratch[i]) {
            cpu_free_device_resources(dev);
            return VELRI_ERR_NOMEM;
        }
    }
    dev->fallback_shared = velri_os_aligned_alloc(CPU_MIN_ALIGN_BYTES, VELRI_POOL_SCRATCH_BYTES);
    if (!dev->fallback_shared) {
        cpu_free_device_resources(dev);
        return VELRI_ERR_NOMEM;
    }
    for (uint32_t i = 0U; i < CPU_CORR_SLOTS; ++i) {
        atomic_flag_clear(&dev->corr_busy[i]);
        dev->corr_slots[i] = (uint32_t *)velri_os_aligned_alloc(
            CPU_MIN_ALIGN_BYTES, (size_t)CPU_CORR_CACHE_MAX_ROWS * sizeof(uint32_t));
        if (!dev->corr_slots[i]) {
            cpu_free_device_resources(dev);
            return VELRI_ERR_NOMEM;
        }
    }
    for (uint32_t i = 0U; i < CPU_SPLITKV_SLOTS; ++i) {
        atomic_flag_clear(&dev->splitkv_busy[i]);
        if (nw > 1U) {
            dev->splitkv_slots[i] = (float *)velri_os_aligned_alloc(
                CPU_MIN_ALIGN_BYTES, (size_t)CPU_SPLITKV_SLOT_FLOATS * sizeof(float));
            if (!dev->splitkv_slots[i]) {
                cpu_free_device_resources(dev);
                return VELRI_ERR_NOMEM;
            }
        }
    }

    if (nw > 1U) {
        velri_status st = velri_pool_create_ex(nw, affinity, &dev->pool);
        if (st != VELRI_OK) {
            cpu_free_device_resources(dev);
            return st;
        }
    }
    *out_dev = dev;
    return VELRI_OK;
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
    if (strcmp(key, "threads") == 0) {
        return strcmp(requested, "0") == 0;
    }
    if (strcmp(key, "reserve-cores") == 0) {
        return strcmp(requested, "1") == 0;
    }
    if (strcmp(key, "affinity") == 0) {
        return strcmp(requested, "auto") == 0;
    }
    if (strcmp(key, "variant") == 0) {
        return strcmp(requested, "auto") == 0;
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
