#include "core_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool validate_vtable(const velri_backend_vtable *vt) {
    if (!vt || !vt->name || vt->name[0] == '\0') {
        return false;
    }
    if (vt->contract_version != VELRI_BACKEND_CONTRACT_VERSION) {
        return false;
    }
    if (!vt->enumerate_devices || !vt->open_device || !vt->query_caps || !vt->close_device ||
        !vt->alloc || !vt->free || !vt->copy_to_ram || !vt->copy_from_ram ||
        !vt->query_operation || !vt->submit) {
        return false;
    }
    if ((vt->describe_weight_pack != nullptr) != (vt->pack_weight != nullptr)) {
        return false;
    }
    if (((vt->prepare_op != nullptr) || (vt->prepare_region != nullptr)) !=
        (vt->destroy_prepared_op != nullptr)) {
        return false;
    }
    if ((vt->wait != nullptr) != (vt->destroy_completion != nullptr)) {
        return false;
    }
    bool has_cap = (vt->capture_graph != nullptr);
    if ((vt->destroy_captured_graph != nullptr) != has_cap ||
        (vt->replay_graph != nullptr) != has_cap) {
        return false;
    }
    return true;
}

static bool backend_name_enabled(const velri_context_config *cfg, const char *name) {
    if (!cfg || !cfg->enabled_backends || cfg->num_enabled_backends == 0U) {
        return true;
    }
    for (uint32_t i = 0U; i < cfg->num_enabled_backends; ++i) {
        if (cfg->enabled_backends[i] && strcmp(cfg->enabled_backends[i], name) == 0) {
            return true;
        }
    }
    return false;
}

static velri_status filter_backend_options(const char *backend_name,
                                           const velri_backend_option *all_opts,
                                           uint32_t num_all_opts,
                                           velri_backend_option **out_filtered,
                                           uint32_t *out_count) {
    *out_filtered = nullptr;
    *out_count = 0U;
    if (!all_opts || num_all_opts == 0U) {
        return VELRI_OK;
    }
    uint32_t matched = 0U;
    for (uint32_t i = 0U; i < num_all_opts; ++i) {
        if (all_opts[i].backend_name && strcmp(all_opts[i].backend_name, backend_name) == 0) {
            matched++;
        }
    }
    if (matched == 0U) {
        return VELRI_OK;
    }
    velri_backend_option *arr = (velri_backend_option *)calloc(matched, sizeof(*arr));
    if (!arr) {
        return VELRI_ERR_NOMEM;
    }
    uint32_t k = 0U;
    for (uint32_t i = 0U; i < num_all_opts; ++i) {
        if (all_opts[i].backend_name && strcmp(all_opts[i].backend_name, backend_name) == 0) {
            arr[k++] = all_opts[i];
        }
    }
    *out_filtered = arr;
    *out_count = matched;
    return VELRI_OK;
}

velri_status velri_context_register_backend_with_options(velri_context *ctx,
                                                         const velri_backend_vtable *vtable,
                                                         const velri_backend_option *opts,
                                                         uint32_t num_opts) {
    if (!ctx || !validate_vtable(vtable)) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < ctx->num_backends; ++i) {
        if (strcmp(ctx->backends[i]->name, vtable->name) == 0) {
            return VELRI_ERR_INVALID;
        }
    }
    if (ctx->num_backends >= VELRI_MAX_BACKENDS) {
        return VELRI_ERR_NOMEM;
    }

    velri_backend_option *filtered = nullptr;
    uint32_t n_filtered = 0U;
    velri_status st = filter_backend_options(vtable->name, opts, num_opts, &filtered, &n_filtered);
    if (st != VELRI_OK) {
        return st;
    }

    if (vtable->validate_option) {
        for (uint32_t i = 0U; i < n_filtered; ++i) {
            st = vtable->validate_option(filtered[i].key, filtered[i].value, nullptr, 0U);
            if (st != VELRI_OK) {
                free(filtered);
                return st;
            }
        }
    }

    uint32_t count = 0U;
    st = vtable->enumerate_devices(&count);
    if (st != VELRI_OK) {
        free(filtered);
        return st;
    }

    uint32_t start_dev = ctx->num_devices;
    for (uint32_t idx = 0U; idx < count; ++idx) {
        if (ctx->num_devices >= VELRI_MAX_DEVICES) {
            break;
        }
        velri_backend_device *dev = nullptr;
        st = vtable->open_device(idx, filtered, n_filtered, &dev);
        if (st != VELRI_OK || !dev) {
            st = (st != VELRI_OK) ? st : VELRI_ERR_EXEC;
            goto rollback;
        }
        velri_device_caps caps;
        memset(&caps, 0, sizeof(caps));
        st = vtable->query_caps(dev, &caps);
        if (st != VELRI_OK) {
            vtable->close_device(dev);
            goto rollback;
        }
        ctx->devices[ctx->num_devices].vt = vtable;
        ctx->devices[ctx->num_devices].dev = dev;
        ctx->devices[ctx->num_devices].caps = caps;
        ctx->num_devices++;
    }

    free(filtered);
    ctx->backends[ctx->num_backends++] = vtable;
    return VELRI_OK;

rollback:
    free(filtered);
    for (uint32_t j = ctx->num_devices; j > start_dev; --j) {
        velri_device_entry *e = &ctx->devices[j - 1U];
        e->vt->close_device(e->dev);
        memset(e, 0, sizeof(*e));
    }
    ctx->num_devices = start_dev;
    return st;
}

velri_status velri_context_register_backend(velri_context *ctx,
                                            const velri_backend_vtable *vtable) {
    return velri_context_register_backend_with_options(ctx, vtable, nullptr, 0U);
}

static const velri_backend_vtable *find_builtin_backend(const char *backend_name) {
    if (!backend_name || backend_name[0] == '\0') {
        return nullptr;
    }
    for (size_t i = 0U; k_velri_builtin_backends[i] != nullptr; ++i) {
        const velri_backend_vtable *vt = k_velri_builtin_backends[i]();
        if (vt && vt->name && strcmp(vt->name, backend_name) == 0) {
            return vt;
        }
    }
    return nullptr;
}

bool velri_builtin_backend_exists(const char *backend_name) {
    return find_builtin_backend(backend_name) != nullptr;
}

velri_status velri_backend_validate_option(const char *backend_name, const char *key,
                                           const char *value, char *err_msg, size_t err_cap) {
    if (!backend_name || !key || !value) {
        return VELRI_ERR_INVALID;
    }
    const velri_backend_vtable *vt = find_builtin_backend(backend_name);
    if (vt) {
        return vt->validate_option ? vt->validate_option(key, value, err_msg, err_cap) : VELRI_OK;
    }
    if (err_msg && err_cap) {
        snprintf(err_msg, err_cap, "backend '%s' is not available in this build", backend_name);
    }
    return VELRI_ERR_NOT_FOUND;
}

velri_status velri_context_create(const velri_context_config *cfg, velri_context **out_ctx) {
    if (!out_ctx) {
        return VELRI_ERR_INVALID;
    }
    *out_ctx = nullptr;

    velri_context *ctx = (velri_context *)calloc(1U, sizeof(*ctx));
    if (!ctx) {
        return VELRI_ERR_NOMEM;
    }
    atomic_init(&ctx->refcount, 1U);
    atomic_init(&ctx->total_allocs, 0U);

    const velri_backend_option *opts = cfg ? cfg->options : nullptr;
    uint32_t num_opts = cfg ? cfg->num_options : 0U;

    for (size_t i = 0U; k_velri_builtin_backends[i] != nullptr; ++i) {
        const velri_backend_vtable *vt = k_velri_builtin_backends[i]();
        if (!vt || !vt->name || !backend_name_enabled(cfg, vt->name)) {
            continue;
        }
        velri_status st = velri_context_register_backend_with_options(ctx, vt, opts, num_opts);
        if (st != VELRI_OK) {
            /* Non-host optional accelerator without runtime driver may fail enumeration/open
             * with UNSUPPORTED; only fail context creation on invalid/unsupported explicit options
             * or host-memory backend failure. */
            bool has_explicit_opt = false;
            for (uint32_t k = 0U; k < num_opts; ++k) {
                if (opts[k].backend_name && strcmp(opts[k].backend_name, vt->name) == 0) {
                    has_explicit_opt = true;
                    break;
                }
            }
            if (has_explicit_opt || st != VELRI_ERR_UNSUPPORTED) {
                velri_context_release(ctx);
                return st;
            }
        }
    }

    *out_ctx = ctx;
    return VELRI_OK;
}

void velri_context_retain(velri_context *ctx) {
    if (ctx) {
        velri_ref_inc(&ctx->refcount);
    }
}

void velri_context_release(velri_context *ctx) {
    if (!ctx || !velri_ref_dec(&ctx->refcount)) {
        return;
    }
    for (uint32_t i = ctx->num_devices; i > 0U; --i) {
        velri_device_entry *e = &ctx->devices[i - 1U];
        if (e->vt && e->dev) {
            e->vt->close_device(e->dev);
        }
    }
    free(ctx);
}

void velri_context_destroy(velri_context *ctx) { velri_context_release(ctx); }

static thread_local uint64_t g_tls_device_allocs = 0U;

uint64_t velri_thread_device_allocs(void) { return g_tls_device_allocs; }

velri_status velri_device_alloc_tracked(velri_context *ctx, velri_device_id dev_id, size_t bytes,
                                        size_t align, velri_arena_kind kind, void **out_handle) {
    velri_device_entry *de = &ctx->devices[dev_id];
    velri_status st = de->vt->alloc(de->dev, bytes, align, kind, out_handle);
    if (st == VELRI_OK) {
        atomic_fetch_add_explicit(&ctx->total_allocs, 1U, memory_order_relaxed);
        g_tls_device_allocs++;
    }
    return st;
}

uint32_t velri_context_device_count(const velri_context *ctx) {
    return ctx ? ctx->num_devices : 0U;
}

velri_status velri_context_device_caps(const velri_context *ctx, velri_device_id device_id,
                                       velri_device_caps *out_caps) {
    if (!ctx || !out_caps || device_id >= ctx->num_devices) {
        return VELRI_ERR_INVALID;
    }
    *out_caps = ctx->devices[device_id].caps;
    return VELRI_OK;
}

velri_status velri_context_find_device(const velri_context *ctx, const char *backend_name,
                                       uint32_t local_index, velri_device_id *out_device_id) {
    if (!ctx || !backend_name || !out_device_id) {
        return VELRI_ERR_INVALID;
    }
    for (uint32_t i = 0U; i < ctx->num_devices; ++i) {
        const velri_device_entry *e = &ctx->devices[i];
        if (strcmp(e->vt->name, backend_name) == 0 && e->caps.local_index == local_index) {
            *out_device_id = i;
            return VELRI_OK;
        }
    }
    return VELRI_ERR_NOT_FOUND;
}
