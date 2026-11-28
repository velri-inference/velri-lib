#include "blocks_internal.h"

#include <stdlib.h>

/*
 * Named Weight & State Manifest + Tied/Shared Replica Registration.
 */

typedef struct velri_weight_alias {
    velri_manifest_entry entry;
    bool cross_device;
    struct velri_weight_alias *next;
} velri_weight_alias;

static const velri_manifest_entry *manifest_find_entry(const velri_manifest_entry *entries,
                                                       uint32_t count, const char *name) {
    if (!entries || !name || name[0] == '\0') {
        return nullptr;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        if (strcmp(entries[i].name, name) == 0) {
            return &entries[i];
        }
    }
    return nullptr;
}

static const velri_manifest_entry *find_weight(const velri_manifest *m, const char *name,
                                               bool include_local_ties) {
    if (!m || !name) {
        return nullptr;
    }
    const velri_manifest_entry *physical = manifest_find_entry(m->weights, m->num_weights, name);
    if (physical) {
        return physical;
    }
    for (const velri_weight_alias *a = m->weight_aliases; a; a = a->next) {
        if ((include_local_ties || a->cross_device) && strcmp(a->entry.name, name) == 0) {
            return &a->entry;
        }
    }
    return nullptr;
}

void velri_manifest_init(velri_manifest *m) {
    if (!m) {
        return;
    }
    memset(m, 0, sizeof(*m));
    m->token_ids_in = VELRI_INVALID_ID;
    m->logits_out = VELRI_INVALID_ID;
}

void velri_manifest_destroy(velri_manifest *m) {
    if (!m) {
        return;
    }
    while (m->weight_aliases) {
        velri_weight_alias *alias = m->weight_aliases;
        m->weight_aliases = alias->next;
        free(alias);
    }
    free(m->weights);
    free(m->states);
    velri_manifest_init(m);
}

const velri_manifest_entry *velri_manifest_find_weight(const velri_manifest *m, const char *name) {
    /* Same-device ties historically have no separate weight to bind. */
    return find_weight(m, name, false);
}

const velri_manifest_entry *velri_manifest_find_state(const velri_manifest *m, const char *name) {
    return m ? manifest_find_entry(m->states, m->num_states, name) : nullptr;
}

/* Each named WEIGHT or STATE has its own namespace. Replicas may additionally name
 * their logical source. Reserve the manifest entry before adding anything to the graph. */
static velri_tensor alloc_registered_tensor(velri_builder *b, velri_storage_kind kind,
                                            velri_device_id store_dev, const char *name,
                                            const char *source_name, velri_dtype dtype,
                                            uint32_t rank, const size_t *dims) {
    if (!name) {
        return velri_blocks_alloc_tensor(b, kind, store_dev, dtype, rank, dims);
    }
    size_t name_len = strlen(name);
    size_t source_len = source_name ? strlen(source_name) : 0U;
    if (name_len == 0U || !dims || rank == 0U || rank > VELRI_MAX_RANK) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (name_len >= VELRI_MANIFEST_NAME_MAX || source_len >= VELRI_MANIFEST_NAME_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    velri_manifest *m = b->manifest;
    if (!m) {
        return velri_blocks_alloc_tensor(b, kind, store_dev, dtype, rank, dims);
    }
    bool is_weight = kind == VELRI_STORAGE_WEIGHT;
    velri_manifest_entry **entries = is_weight ? &m->weights : &m->states;
    uint32_t *count = is_weight ? &m->num_weights : &m->num_states;
    uint32_t *cap = is_weight ? &m->cap_weights : &m->cap_states;
    const velri_manifest_entry *existing =
        is_weight ? find_weight(m, name, true) : manifest_find_entry(*entries, *count, name);
    /* A local tie can later become the name of a physical replica of the same source. */
    if (existing && (!source_name || strcmp(velri_manifest_weight_source(existing), source_name) != 0 ||
                     velri_manifest_find_weight(m, name))) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (*count == UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    /* Names and dimensions may have been borrowed from this manifest before realloc. */
    velri_manifest_entry entry = {0};
    memcpy(entry.name, name, name_len + 1U);
    memcpy(entry.dims, dims, rank * sizeof(dims[0]));
    if (source_name) {
        memcpy(entry.source_name, source_name, source_len + 1U);
    }
    void *new_entries = nullptr;
    if (!velri_vec_ensure(*entries, &new_entries, cap, *count, 1U, sizeof(entry))) {
        velri_b_set_error(b, VELRI_ERR_NOMEM);
        return VELRI_TENSOR_NONE;
    }
    *entries = new_entries;

    velri_tensor t = velri_blocks_alloc_tensor(b, kind, store_dev, dtype, rank, entry.dims);
    if (t.valid) {
        entry.storage_id = t.storage_id;
        entry.view_id = t.view_id;
        entry.dtype = t.dtype;
        entry.rank = t.rank;
        entry.device_id = t.device_id;
        (*entries)[(*count)++] = entry;
    }
    return t;
}

static velri_tensor placed_storage(velri_builder *b, velri_storage_kind kind, const char *name,
                                   velri_dtype dtype, uint32_t rank, const size_t *dims) {
    velri_device_id store_dev = 0U;
    if (velri_b_resolve_devices(b, &store_dev, nullptr) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return alloc_registered_tensor(b, kind, store_dev, name, nullptr, dtype, rank, dims);
}

static velri_status remember_weight_alias(velri_manifest *manifest, const char *name,
                                          const velri_manifest_entry *local, bool cross_device) {
    velri_weight_alias *alias = malloc(sizeof(*alias));
    if (!alias) {
        return VELRI_ERR_NOMEM;
    }
    alias->entry = *local;
    strcpy(alias->entry.source_name, velri_manifest_weight_source(local));
    strcpy(alias->entry.name, name);
    alias->cross_device = cross_device;
    alias->next = manifest->weight_aliases;
    manifest->weight_aliases = alias;
    return VELRI_OK;
}

/* Every physical replica binds the canonical source. Additional tied names reuse it. */
static velri_tensor resolve_weight(velri_builder *b, const char *name, const char *tie_to,
                                   velri_dtype dtype, uint32_t rank, const size_t *dims) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    const char *lookup = tie_to ? tie_to : name;
    if (!b->manifest || !lookup || !lookup[0] || (name && !name[0]) ||
        !dims || rank == 0U || rank > VELRI_MAX_RANK) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (strlen(lookup) >= VELRI_MANIFEST_NAME_MAX ||
        (name && strlen(name) >= VELRI_MANIFEST_NAME_MAX)) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    const velri_manifest_entry *src = find_weight(b->manifest, lookup, true);
    if (tie_to && !src) {
        velri_b_set_error(b, VELRI_ERR_NOT_FOUND);
        return VELRI_TENSOR_NONE;
    }
    if (src && (src->dtype != dtype || src->rank != rank ||
                memcmp(src->dims, dims, rank * sizeof(*dims)) != 0)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    velri_device_id dev = 0U;
    if (velri_b_resolve_devices(b, &dev, nullptr) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!src) {
        return alloc_registered_tensor(b, VELRI_STORAGE_WEIGHT, dev, name, nullptr, dtype, rank,
                                       dims);
    }

    const char *source = velri_manifest_weight_source(src);
    const velri_manifest_entry *named = name && tie_to ? find_weight(b->manifest, name, true) : src;
    if (named && strcmp(velri_manifest_weight_source(named), source) != 0) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    bool cross_device = src->device_id != dev;
    if (named && tie_to && cross_device) {
        /* A local-only alias becomes visible to loaders on its first remote tie. */
        named = velri_manifest_find_weight(b->manifest, name);
    }
    const velri_manifest_entry *local = src;
    if (cross_device) {
        local = nullptr;
        for (uint32_t i = 0U; i < b->manifest->num_weights; ++i) {
            const velri_manifest_entry *candidate = &b->manifest->weights[i];
            if (candidate->device_id == dev &&
                strcmp(velri_manifest_weight_source(candidate), source) == 0) {
                local = candidate;
                break;
            }
        }
    }
    if (local) {
        velri_tensor_view view;
        velri_status st =
            velri_tensor_view_contiguous(local->storage_id, dtype, rank, dims, 0U, &view);
        if (st == VELRI_OK && name && !named) {
            st = remember_weight_alias(b->manifest, name, local, cross_device);
        }
        if (st != VELRI_OK) {
            velri_b_set_error(b, st);
            return VELRI_TENSOR_NONE;
        }
        return velri_blocks_tensor_from_view(&view, local->view_id, dev, false);
    }
    if (!name) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    char replica[VELRI_MANIFEST_NAME_MAX];
    if (named) {
        int n = snprintf(replica, sizeof(replica), "%s@dev%u", source, (unsigned)dev);
        if (n < 0 || (size_t)n >= sizeof(replica)) {
            velri_b_set_error(b, VELRI_ERR_OVERFLOW);
            return VELRI_TENSOR_NONE;
        }
        name = replica;
    }
    return alloc_registered_tensor(b, VELRI_STORAGE_WEIGHT, dev, name, source, dtype, rank, dims);
}

velri_tensor velri_b_weight(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                            const size_t *dims) {
    return placed_storage(b, VELRI_STORAGE_WEIGHT, name, dtype, rank, dims);
}

velri_tensor velri_b_weight_shared(velri_builder *b, const char *name, velri_dtype dtype,
                                   uint32_t rank, const size_t *dims) {
    return resolve_weight(b, name, nullptr, dtype, rank, dims);
}

velri_tensor velri_b_weight_tied(velri_builder *b, const char *name, const char *tie_to,
                                 velri_dtype dtype, uint32_t rank, const size_t *dims) {
    if (!tie_to) {
        return velri_b_weight(b, name, dtype, rank, dims);
    }
    return resolve_weight(b, name, tie_to, dtype, rank, dims);
}

velri_tensor velri_b_state(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                           const size_t *dims) {
    return placed_storage(b, VELRI_STORAGE_STATE, name, dtype, rank, dims);
}
