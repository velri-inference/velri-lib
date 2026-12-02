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

bool velri_backend_option_compatible(const char *backend_name, const char *key,
                                     const char *active_or_null, const char *requested) {
    if (!backend_name || !key || !requested) {
        return false;
    }
    const velri_backend_vtable *vt = find_builtin_backend(backend_name);
    if (vt && vt->option_compatible) {
        return vt->option_compatible(key, active_or_null, requested);
    }
    return active_or_null != nullptr && strcmp(active_or_null, requested) == 0;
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
    atomic_init(&ctx->num_ext_ops, 0U);
    if (!velri_os_mutex_create(&ctx->ext_ops_mtx)) {
        free(ctx);
        return VELRI_ERR_NOMEM;
    }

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
    uint32_t n_ext = atomic_load_explicit(&ctx->num_ext_ops, memory_order_relaxed);
    for (uint32_t i = 0U; i < n_ext; ++i) {
        uint32_t np = atomic_load_explicit(&ctx->ext_ops[i].num_providers, memory_order_relaxed);
        for (uint32_t p = 0U; p < np; ++p) {
            free(ctx->ext_ops[i].providers[p].data);
        }
    }
    velri_os_mutex_destroy(ctx->ext_ops_mtx);
    free(ctx);
}

void velri_context_destroy(velri_context *ctx) { velri_context_release(ctx); }

uint64_t velri_context_sum_backend_allocs(const velri_context *ctx) {
    if (!ctx) {
        return 0U;
    }
    uint64_t total = 0U;
    for (uint32_t d = 0U; d < ctx->num_devices; ++d) {
        const velri_device_entry *de = &ctx->devices[d];
        if (!de->vt || !de->vt->query_alloc_count || !de->dev) {
            continue;
        }
        /* query_alloc_count is per-backend thread-local: query each backend vtable once. */
        bool seen = false;
        for (uint32_t j = 0U; j < d; ++j) {
            if (ctx->devices[j].vt == de->vt) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            total += de->vt->query_alloc_count(de->dev);
        }
    }
    return total;
}

velri_status velri_device_alloc_tracked(velri_context *ctx, velri_device_id dev_id, size_t bytes,
                                        size_t align, velri_arena_kind kind, void **out_handle) {
    velri_device_entry *de = &ctx->devices[dev_id];
    return de->vt->alloc(de->dev, bytes, align, kind, out_handle);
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

velri_status velri_context_device_caps_with_options(const velri_context *ctx,
                                                    velri_device_id device_id,
                                                    const velri_backend_option *opts,
                                                    uint32_t num_opts,
                                                    velri_device_caps *out_caps) {
    if (!ctx || !out_caps || device_id >= ctx->num_devices || (num_opts > 0U && !opts)) {
        return VELRI_ERR_INVALID;
    }
    const velri_device_entry *de = &ctx->devices[device_id];
    velri_device_caps caps = de->caps;
    if (num_opts > 0U && de->vt && de->vt->apply_program_options) {
        velri_backend_option stack_opts[32];
        velri_backend_option *filtered = stack_opts;
        if (num_opts > 32U) {
            filtered = (velri_backend_option *)malloc((size_t)num_opts * sizeof(*filtered));
            if (!filtered) {
                return VELRI_ERR_NOMEM;
            }
        }
        uint32_t n_filtered = 0U;
        for (uint32_t i = 0U; i < num_opts; ++i) {
            if (opts[i].backend_name && strcmp(opts[i].backend_name, de->vt->name) == 0) {
                filtered[n_filtered++] = opts[i];
            }
        }
        velri_status st = VELRI_OK;
        if (n_filtered > 0U) {
            st = de->vt->apply_program_options(de->dev, filtered, n_filtered, &caps);
        }
        if (filtered != stack_opts) {
            free(filtered);
        }
        if (st != VELRI_OK) {
            return st;
        }
    }
    *out_caps = caps;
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

static bool ext_op_desc_matches(const velri_ext_op_entry *a, const velri_ext_op_desc *b) {
    const velri_ext_op_desc *ad = &a->desc;
    return ad->user_data == b->user_data && ad->flags == b->flags &&
           ad->weight_storage_mask == b->weight_storage_mask &&
           ad->validate_bind_mask == b->validate_bind_mask && ad->validate_op == b->validate_op &&
           ad->validate_bind == b->validate_bind;
}

velri_status velri_context_register_ext_op(velri_context *ctx, const velri_ext_op_desc *desc,
                                           velri_ext_op_id *out_id) {
    if (!ctx || !desc || !desc->name || desc->name[0] == '\0' ||
        strlen(desc->name) >= VELRI_EXT_OP_NAME_MAX || !desc->validate_op) {
        return VELRI_ERR_INVALID;
    }
    if ((desc->flags & ~(uint32_t)VELRI_EXT_OP_FLAG_DYNAMIC_SEQ) != 0U ||
        desc->weight_storage_mask >= (1U << VELRI_OP_MAX_INPUTS) ||
        (desc->validate_bind_mask & ~desc->weight_storage_mask) != 0U) {
        return VELRI_ERR_INVALID;
    }

    velri_os_mutex_lock(ctx->ext_ops_mtx);
    uint32_t n = atomic_load_explicit(&ctx->num_ext_ops, memory_order_relaxed);
    for (uint32_t i = 0U; i < n; ++i) {
        if (strcmp(ctx->ext_ops[i].name, desc->name) == 0) {
            bool same = ext_op_desc_matches(&ctx->ext_ops[i], desc);
            velri_os_mutex_unlock(ctx->ext_ops_mtx);
            if (!same) {
                return VELRI_ERR_BUSY;
            }
            if (out_id) {
                *out_id = i;
            }
            return VELRI_OK;
        }
    }
    if (n >= VELRI_EXT_OP_MAX_REGISTERED) {
        velri_os_mutex_unlock(ctx->ext_ops_mtx);
        return VELRI_ERR_NOMEM;
    }

    velri_ext_op_entry *ent = &ctx->ext_ops[n];
    memset(ent, 0, sizeof(*ent));
    snprintf(ent->name, sizeof(ent->name), "%s", desc->name);
    ent->desc = *desc;
    ent->desc.name = ent->name;
    atomic_init(&ent->num_providers, 0U);
    atomic_store_explicit(&ctx->num_ext_ops, n + 1U, memory_order_release);
    velri_os_mutex_unlock(ctx->ext_ops_mtx);

    if (out_id) {
        *out_id = n;
    }
    return VELRI_OK;
}

velri_status velri_context_register_ext_op_provider(velri_context *ctx, velri_ext_op_id id,
                                                    const char *provider_abi,
                                                    const void *provider_ptr,
                                                    size_t provider_size) {
    if (!ctx || !provider_abi || provider_abi[0] == '\0' ||
        strlen(provider_abi) >= VELRI_EXT_PROVIDER_ABI_MAX || !provider_ptr ||
        provider_size == 0U) {
        return VELRI_ERR_INVALID;
    }

    velri_os_mutex_lock(ctx->ext_ops_mtx);
    uint32_t n = atomic_load_explicit(&ctx->num_ext_ops, memory_order_relaxed);
    if (id >= n) {
        velri_os_mutex_unlock(ctx->ext_ops_mtx);
        return VELRI_ERR_NOT_FOUND;
    }
    velri_ext_op_entry *ent = &ctx->ext_ops[id];
    uint32_t np = atomic_load_explicit(&ent->num_providers, memory_order_relaxed);
    for (uint32_t p = 0U; p < np; ++p) {
        if (strcmp(ent->providers[p].abi, provider_abi) == 0) {
            bool same = (ent->providers[p].size == provider_size &&
                         memcmp(ent->providers[p].data, provider_ptr, provider_size) == 0);
            velri_os_mutex_unlock(ctx->ext_ops_mtx);
            return same ? VELRI_OK : VELRI_ERR_BUSY;
        }
    }
    if (np >= VELRI_EXT_OP_MAX_PROVIDERS) {
        velri_os_mutex_unlock(ctx->ext_ops_mtx);
        return VELRI_ERR_NOMEM;
    }
    void *copy = malloc(provider_size);
    if (!copy) {
        velri_os_mutex_unlock(ctx->ext_ops_mtx);
        return VELRI_ERR_NOMEM;
    }
    memcpy(copy, provider_ptr, provider_size);
    snprintf(ent->providers[np].abi, sizeof(ent->providers[np].abi), "%s", provider_abi);
    ent->providers[np].data = copy;
    ent->providers[np].size = provider_size;
    atomic_store_explicit(&ent->num_providers, np + 1U, memory_order_release);
    velri_os_mutex_unlock(ctx->ext_ops_mtx);
    return VELRI_OK;
}

const void *velri_ext_op_find_provider(const velri_ext_op_desc *ext, const char *provider_abi,
                                       size_t *out_size) {
    if (out_size) {
        *out_size = 0U;
    }
    if (!ext || !provider_abi || provider_abi[0] == '\0') {
        return nullptr;
    }
    const velri_ext_op_entry *ent = (const velri_ext_op_entry *)ext;
    uint32_t np = atomic_load_explicit(&ent->num_providers, memory_order_acquire);
    for (uint32_t p = 0U; p < np; ++p) {
        if (strcmp(ent->providers[p].abi, provider_abi) == 0) {
            if (out_size) {
                *out_size = ent->providers[p].size;
            }
            return ent->providers[p].data;
        }
    }
    return nullptr;
}

velri_status velri_context_find_ext_op(const velri_context *ctx, const char *name,
                                       velri_ext_op_id *out_id) {
    if (!ctx || !name || name[0] == '\0' || !out_id) {
        return VELRI_ERR_INVALID;
    }
    uint32_t n = atomic_load_explicit(&ctx->num_ext_ops, memory_order_acquire);
    for (uint32_t i = 0U; i < n; ++i) {
        if (strcmp(ctx->ext_ops[i].name, name) == 0) {
            *out_id = i;
            return VELRI_OK;
        }
    }
    return VELRI_ERR_NOT_FOUND;
}

const velri_ext_op_desc *velri_context_get_ext_op(const velri_context *ctx, velri_ext_op_id id) {
    if (!ctx) {
        return nullptr;
    }
    uint32_t n = atomic_load_explicit(&ctx->num_ext_ops, memory_order_acquire);
    if (id >= n) {
        return nullptr;
    }
    return &ctx->ext_ops[id].desc;
}
