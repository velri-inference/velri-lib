#include "blocks_internal.h"

#include <stdlib.h>

/*
 * O(1) Hash-Indexed Named Weight & State Manifest + Growable String Arena.
 * Eliminates O(W^2) linear strcmp scans, 128-byte name caps, "@devN" name mangling,
 * and linked-list per-alias allocations, while emitting deterministic 64-bit `logical_id`
 * tags onto every graph storage for order-independent dual-plan slab sharing.
 */

enum {
    MANIFEST_STR_CHUNK_BYTES = 8192U,
    MANIFEST_HASH_INIT_CAP = 64U
};

enum {
    MANIFEST_SLOT_EMPTY = 0U,
    MANIFEST_SLOT_WEIGHT = 1U,
    MANIFEST_SLOT_ALIAS = 2U,
    MANIFEST_SLOT_STATE = 3U
};

typedef struct manifest_str_chunk {
    struct manifest_str_chunk *next;
    size_t used;
    size_t cap;
    char data[];
} manifest_str_chunk;

typedef struct {
    velri_manifest_entry entry;
    bool cross_device;
} manifest_alias;

typedef struct {
    uint64_t hash;
    uint32_t value; /* 1-based index into weights[] / aliases[] / states[] */
    uint8_t tag;
} manifest_hash_slot;

typedef struct {
    uint64_t hash;
    const char *source_name;
    velri_device_id device_id;
    uint32_t weight_idx; /* 1-based index into weights[] (0 == empty) */
} manifest_srcdev_slot;

struct velri_manifest_index {
    manifest_str_chunk *str_chunks;

    manifest_alias *aliases;
    uint32_t num_aliases;
    uint32_t cap_aliases;

    manifest_hash_slot *name_tab;
    uint32_t name_cap;
    uint32_t name_count;

    manifest_hash_slot *state_tab;
    uint32_t state_cap;
    uint32_t state_count;

    manifest_srcdev_slot *srcdev_tab;
    uint32_t srcdev_cap;
    uint32_t srcdev_count;
};

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_srcdev(const char *src, velri_device_id dev) {
    uint64_t h = fnv1a_str(src);
    h ^= (uint64_t)dev * 0x9e3779b97f4a7c15ULL;
    h *= 1099511628211ULL;
    return h;
}

static uint64_t manifest_logical_id(char kind_tag, const char *name) {
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t)(unsigned char)kind_tag;
    h *= 1099511628211ULL;
    h ^= (uint64_t)(unsigned char)':';
    h *= 1099511628211ULL;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static struct velri_manifest_index *ensure_index(velri_manifest *m) {
    if (!m->index) {
        m->index = (struct velri_manifest_index *)calloc(1U, sizeof(*m->index));
    }
    return m->index;
}

static const char *manifest_intern(struct velri_manifest_index *idx, const char *s, size_t len) {
    if (!s || len == 0U) {
        return "";
    }
    size_t need = len + 1U;
    manifest_str_chunk *c = idx->str_chunks;
    if (!c || need > c->cap - c->used) {
        size_t chunk_cap = (need > MANIFEST_STR_CHUNK_BYTES) ? need : MANIFEST_STR_CHUNK_BYTES;
        if (chunk_cap > SIZE_MAX - sizeof(manifest_str_chunk)) {
            return nullptr;
        }
        c = (manifest_str_chunk *)malloc(sizeof(manifest_str_chunk) + chunk_cap);
        if (!c) {
            return nullptr;
        }
        c->used = 0U;
        c->cap = chunk_cap;
        c->next = idx->str_chunks;
        idx->str_chunks = c;
    }
    char *dst = c->data + c->used;
    memcpy(dst, s, len);
    dst[len] = '\0';
    c->used += need;
    return dst;
}

static const char *hash_slot_name(const velri_manifest *m, const manifest_hash_slot *slot) {
    if (slot->tag == MANIFEST_SLOT_WEIGHT) {
        return m->weights[slot->value - 1U].name;
    }
    if (slot->tag == MANIFEST_SLOT_ALIAS) {
        return m->index->aliases[slot->value - 1U].entry.name;
    }
    if (slot->tag == MANIFEST_SLOT_STATE) {
        return m->states[slot->value - 1U].name;
    }
    return "";
}

static bool rehash_name_tab(velri_manifest *m, bool is_state, uint32_t new_cap) {
    struct velri_manifest_index *idx = m->index;
    manifest_hash_slot *nt = (manifest_hash_slot *)calloc(new_cap, sizeof(*nt));
    if (!nt) {
        return false;
    }
    manifest_hash_slot *old = is_state ? idx->state_tab : idx->name_tab;
    uint32_t old_cap = is_state ? idx->state_cap : idx->name_cap;
    uint32_t mask = new_cap - 1U;
    for (uint32_t i = 0U; i < old_cap; ++i) {
        if (old[i].tag == MANIFEST_SLOT_EMPTY) {
            continue;
        }
        uint32_t pos = (uint32_t)(old[i].hash & mask);
        while (nt[pos].tag != MANIFEST_SLOT_EMPTY) {
            pos = (pos + 1U) & mask;
        }
        nt[pos] = old[i];
    }
    free(old);
    if (is_state) {
        idx->state_tab = nt;
        idx->state_cap = new_cap;
    } else {
        idx->name_tab = nt;
        idx->name_cap = new_cap;
    }
    return true;
}

static bool ensure_name_tab_cap(velri_manifest *m, bool is_state) {
    struct velri_manifest_index *idx = m->index;
    uint32_t cap = is_state ? idx->state_cap : idx->name_cap;
    uint32_t count = is_state ? idx->state_count : idx->name_count;
    if (cap == 0U) {
        return rehash_name_tab(m, is_state, MANIFEST_HASH_INIT_CAP);
    }
    if ((uint64_t)(count + 1U) * 2ULL <= (uint64_t)cap) {
        return true;
    }
    if (cap > UINT32_MAX / 2U) {
        return false;
    }
    return rehash_name_tab(m, is_state, cap * 2U);
}

static manifest_hash_slot *lookup_name_slot(const velri_manifest *m, bool is_state,
                                            const char *name, uint64_t hash) {
    const struct velri_manifest_index *idx = m->index;
    if (!idx) {
        return nullptr;
    }
    manifest_hash_slot *tab = is_state ? idx->state_tab : idx->name_tab;
    uint32_t cap = is_state ? idx->state_cap : idx->name_cap;
    if (!tab || cap == 0U) {
        return nullptr;
    }
    uint32_t mask = cap - 1U;
    uint32_t pos = (uint32_t)(hash & mask);
    for (;;) {
        manifest_hash_slot *s = &tab[pos];
        if (s->tag == MANIFEST_SLOT_EMPTY) {
            return s;
        }
        if (s->hash == hash && strcmp(hash_slot_name(m, s), name) == 0) {
            return s;
        }
        pos = (pos + 1U) & mask;
    }
}

static bool rehash_srcdev_tab(struct velri_manifest_index *idx, uint32_t new_cap) {
    manifest_srcdev_slot *nt = (manifest_srcdev_slot *)calloc(new_cap, sizeof(*nt));
    if (!nt) {
        return false;
    }
    uint32_t mask = new_cap - 1U;
    for (uint32_t i = 0U; i < idx->srcdev_cap; ++i) {
        if (idx->srcdev_tab[i].weight_idx == 0U) {
            continue;
        }
        uint32_t pos = (uint32_t)(idx->srcdev_tab[i].hash & mask);
        while (nt[pos].weight_idx != 0U) {
            pos = (pos + 1U) & mask;
        }
        nt[pos] = idx->srcdev_tab[i];
    }
    free(idx->srcdev_tab);
    idx->srcdev_tab = nt;
    idx->srcdev_cap = new_cap;
    return true;
}

static bool insert_srcdev(struct velri_manifest_index *idx, const char *source_name,
                          velri_device_id dev, uint32_t weight_idx) {
    if (idx->srcdev_cap == 0U) {
        if (!rehash_srcdev_tab(idx, MANIFEST_HASH_INIT_CAP)) {
            return false;
        }
    } else if ((uint64_t)(idx->srcdev_count + 1U) * 2ULL > (uint64_t)idx->srcdev_cap) {
        if (idx->srcdev_cap > UINT32_MAX / 2U || !rehash_srcdev_tab(idx, idx->srcdev_cap * 2U)) {
            return false;
        }
    }
    uint64_t hash = fnv1a_srcdev(source_name, dev);
    uint32_t mask = idx->srcdev_cap - 1U;
    uint32_t pos = (uint32_t)(hash & mask);
    for (;;) {
        manifest_srcdev_slot *s = &idx->srcdev_tab[pos];
        if (s->weight_idx == 0U) {
            *s = (manifest_srcdev_slot){
                .hash = hash,
                .source_name = source_name,
                .device_id = dev,
                .weight_idx = weight_idx + 1U,
            };
            idx->srcdev_count++;
            return true;
        }
        if (s->hash == hash && s->device_id == dev && strcmp(s->source_name, source_name) == 0) {
            s->weight_idx = weight_idx + 1U;
            return true;
        }
        pos = (pos + 1U) & mask;
    }
}

static const velri_manifest_entry *find_weight_on_dev(const velri_manifest *m, const char *source,
                                                      velri_device_id dev) {
    if (!m || !source || !source[0]) {
        return nullptr;
    }
    const struct velri_manifest_index *idx = m->index;
    if (idx && idx->srcdev_tab && idx->srcdev_cap > 0U) {
        uint64_t hash = fnv1a_srcdev(source, dev);
        uint32_t mask = idx->srcdev_cap - 1U;
        uint32_t pos = (uint32_t)(hash & mask);
        for (;;) {
            const manifest_srcdev_slot *s = &idx->srcdev_tab[pos];
            if (s->weight_idx == 0U) {
                return nullptr;
            }
            if (s->hash == hash && s->device_id == dev && strcmp(s->source_name, source) == 0) {
                return &m->weights[s->weight_idx - 1U];
            }
            pos = (pos + 1U) & mask;
        }
    }
    for (uint32_t i = 0U; i < m->num_weights; ++i) {
        if (m->weights[i].device_id == dev &&
            strcmp(velri_manifest_weight_source(&m->weights[i]), source) == 0) {
            return &m->weights[i];
        }
    }
    return nullptr;
}

static const velri_manifest_entry *find_weight(const velri_manifest *m, const char *name,
                                               bool include_local_ties) {
    if (!m || !name || name[0] == '\0') {
        return nullptr;
    }
    if (m->index) {
        uint64_t hash = fnv1a_str(name);
        const manifest_hash_slot *s = lookup_name_slot(m, false, name, hash);
        if (!s || s->tag == MANIFEST_SLOT_EMPTY) {
            return nullptr;
        }
        if (s->tag == MANIFEST_SLOT_WEIGHT) {
            return &m->weights[s->value - 1U];
        }
        if (s->tag == MANIFEST_SLOT_ALIAS) {
            const manifest_alias *a = &m->index->aliases[s->value - 1U];
            return (include_local_ties || a->cross_device) ? &a->entry : nullptr;
        }
        return nullptr;
    }
    /* Fallback for stack-initialized manifests without an index. */
    for (uint32_t i = 0U; i < m->num_weights; ++i) {
        if (m->weights[i].name && strcmp(m->weights[i].name, name) == 0) {
            return &m->weights[i];
        }
    }
    return nullptr;
}

static const velri_manifest_entry *find_state(const velri_manifest *m, const char *name) {
    if (!m || !name || name[0] == '\0') {
        return nullptr;
    }
    if (m->index) {
        uint64_t hash = fnv1a_str(name);
        const manifest_hash_slot *s = lookup_name_slot(m, true, name, hash);
        if (s && s->tag == MANIFEST_SLOT_STATE) {
            return &m->states[s->value - 1U];
        }
        return nullptr;
    }
    for (uint32_t i = 0U; i < m->num_states; ++i) {
        if (m->states[i].name && strcmp(m->states[i].name, name) == 0) {
            return &m->states[i];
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
    if (m->index) {
        manifest_str_chunk *c = m->index->str_chunks;
        while (c) {
            manifest_str_chunk *next = c->next;
            free(c);
            c = next;
        }
        free(m->index->aliases);
        free(m->index->name_tab);
        free(m->index->state_tab);
        free(m->index->srcdev_tab);
        free(m->index);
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
    return find_state(m, name);
}

/* Each named WEIGHT or STATE has its own namespace. Replicas may additionally name
 * their logical source. Reserve index/vector capacity before adding to the graph. */
static velri_tensor alloc_registered_tensor(velri_builder *b, velri_storage_kind kind,
                                            velri_device_id store_dev, const char *name,
                                            const char *source_name, bool register_name_key,
                                            velri_dtype dtype, uint32_t rank, const size_t *dims,
                                            uint32_t storage_flags) {
    if (!name) {
        return velri_blocks_alloc_tensor_ex(b, kind, store_dev, dtype, rank, dims, storage_flags,
                                            0ULL);
    }
    size_t name_len = strlen(name);
    size_t source_len = source_name ? strlen(source_name) : 0U;
    if (name_len == 0U || !dims || rank == 0U || rank > VELRI_MAX_RANK) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    bool is_weight = (kind == VELRI_STORAGE_WEIGHT);
    const char *canonical_key = (is_weight && source_name && source_len > 0U) ? source_name : name;
    uint64_t lid = manifest_logical_id(is_weight ? 'W' : 'S', canonical_key);

    velri_manifest *m = b->manifest;
    if (!m) {
        return velri_blocks_alloc_tensor_ex(b, kind, store_dev, dtype, rank, dims, storage_flags,
                                            lid);
    }
    struct velri_manifest_index *idx = ensure_index(m);
    if (!idx) {
        velri_b_set_error(b, VELRI_ERR_NOMEM);
        return VELRI_TENSOR_NONE;
    }

    velri_manifest_entry **entries = is_weight ? &m->weights : &m->states;
    uint32_t *count = is_weight ? &m->num_weights : &m->num_states;
    uint32_t *cap = is_weight ? &m->cap_weights : &m->cap_states;

    if (register_name_key) {
        const velri_manifest_entry *existing =
            is_weight ? find_weight(m, name, true) : find_state(m, name);
        /* A local tie can later become the name of a physical replica of the same source. */
        if (existing && (!source_name ||
                         strcmp(velri_manifest_weight_source(existing), source_name) != 0 ||
                         velri_manifest_find_weight(m, name))) {
            velri_b_set_error(b, VELRI_ERR_INVALID);
            return VELRI_TENSOR_NONE;
        }
    }
    if (*count == UINT32_MAX) {
        velri_b_set_error(b, VELRI_ERR_OVERFLOW);
        return VELRI_TENSOR_NONE;
    }

    /* Copy dims/strings up front before any reallocs. */
    size_t dims_copy[VELRI_MAX_RANK] = {0};
    memcpy(dims_copy, dims, rank * sizeof(dims[0]));
    const char *intern_name = manifest_intern(idx, name, name_len);
    const char *intern_src =
        (source_name && source_len > 0U) ? manifest_intern(idx, source_name, source_len) : "";
    if (!intern_name || !intern_src) {
        velri_b_set_error(b, VELRI_ERR_NOMEM);
        return VELRI_TENSOR_NONE;
    }

    void *new_entries = nullptr;
    if (!velri_vec_ensure(*entries, &new_entries, cap, *count, 1U, sizeof(velri_manifest_entry)) ||
        (register_name_key && !ensure_name_tab_cap(m, !is_weight))) {
        velri_b_set_error(b, VELRI_ERR_NOMEM);
        return VELRI_TENSOR_NONE;
    }
    *entries = (velri_manifest_entry *)new_entries;

    /* Reserve srcdev hash slot before mutating graph so allocation cannot fail halfway. */
    if (is_weight && idx->srcdev_cap > 0U &&
        (uint64_t)(idx->srcdev_count + 1U) * 2ULL > (uint64_t)idx->srcdev_cap) {
        if (idx->srcdev_cap > UINT32_MAX / 2U || !rehash_srcdev_tab(idx, idx->srcdev_cap * 2U)) {
            velri_b_set_error(b, VELRI_ERR_NOMEM);
            return VELRI_TENSOR_NONE;
        }
    }

    velri_tensor t = velri_blocks_alloc_tensor_ex(b, kind, store_dev, dtype, rank, dims_copy,
                                                  storage_flags, lid);
    if (!t.valid) {
        return VELRI_TENSOR_NONE;
    }

    uint32_t entry_idx = *count;
    velri_manifest_entry entry = {0};
    entry.name = intern_name;
    entry.source_name = intern_src;
    entry.logical_id = lid;
    entry.storage_id = t.storage_id;
    entry.view_id = t.view_id;
    entry.dtype = t.dtype;
    entry.rank = t.rank;
    memcpy(entry.dims, dims_copy, rank * sizeof(dims_copy[0]));
    entry.device_id = t.device_id;
    (*entries)[entry_idx] = entry;
    (*count)++;

    if (register_name_key) {
        uint64_t hash = fnv1a_str(intern_name);
        manifest_hash_slot *slot = lookup_name_slot(m, !is_weight, intern_name, hash);
        if (slot->tag == MANIFEST_SLOT_EMPTY) {
            if (is_weight) {
                idx->name_count++;
            } else {
                idx->state_count++;
            }
        }
        slot->hash = hash;
        slot->value = entry_idx + 1U;
        slot->tag = is_weight ? MANIFEST_SLOT_WEIGHT : MANIFEST_SLOT_STATE;
    }
    if (is_weight) {
        const char *canon = intern_src[0] ? intern_src : intern_name;
        if (!insert_srcdev(idx, canon, store_dev, entry_idx)) {
            velri_b_set_error(b, VELRI_ERR_NOMEM);
            return VELRI_TENSOR_NONE;
        }
    }
    return t;
}

static velri_tensor placed_storage(velri_builder *b, velri_storage_kind kind, const char *name,
                                   velri_dtype dtype, uint32_t rank, const size_t *dims,
                                   uint32_t storage_flags) {
    velri_device_id store_dev = 0U;
    if (velri_b_resolve_devices(b, &store_dev, nullptr) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    return alloc_registered_tensor(b, kind, store_dev, name, nullptr, true, dtype, rank, dims,
                                   storage_flags);
}

static velri_status remember_weight_alias(velri_manifest *m, const char *name,
                                          const velri_manifest_entry *local, bool cross_device) {
    struct velri_manifest_index *idx = ensure_index(m);
    if (!idx || !ensure_name_tab_cap(m, false)) {
        return VELRI_ERR_NOMEM;
    }
    const char *src_name = velri_manifest_weight_source(local);
    uint64_t hash = fnv1a_str(name);
    manifest_hash_slot *slot = lookup_name_slot(m, false, name, hash);
    if (slot->tag == MANIFEST_SLOT_ALIAS) {
        manifest_alias *existing = &idx->aliases[slot->value - 1U];
        const char *kept_name = existing->entry.name;
        existing->entry = *local;
        existing->entry.name = kept_name;
        existing->entry.source_name = src_name;
        existing->cross_device = existing->cross_device || cross_device;
        return VELRI_OK;
    }
    if (slot->tag != MANIFEST_SLOT_EMPTY) {
        return VELRI_OK;
    }

    const char *intern_name = manifest_intern(idx, name, strlen(name));
    if (!intern_name) {
        return VELRI_ERR_NOMEM;
    }
    void *new_aliases = nullptr;
    if (!velri_vec_ensure(idx->aliases, &new_aliases, &idx->cap_aliases, idx->num_aliases, 1U,
                          sizeof(manifest_alias))) {
        return VELRI_ERR_NOMEM;
    }
    idx->aliases = (manifest_alias *)new_aliases;
    uint32_t aidx = idx->num_aliases++;
    manifest_alias *a = &idx->aliases[aidx];
    a->entry = *local;
    a->entry.name = intern_name;
    a->entry.source_name = src_name;
    a->cross_device = cross_device;

    slot->hash = hash;
    slot->value = aidx + 1U;
    slot->tag = MANIFEST_SLOT_ALIAS;
    idx->name_count++;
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
        return alloc_registered_tensor(b, VELRI_STORAGE_WEIGHT, dev, name, nullptr, true, dtype,
                                       rank, dims, 0U);
    }

    const char *source = velri_manifest_weight_source(src);
    const velri_manifest_entry *named = (name && tie_to) ? find_weight(b->manifest, name, true) : src;
    if (named && strcmp(velri_manifest_weight_source(named), source) != 0) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    bool cross_device = (src->device_id != dev);
    if (named && name && tie_to && cross_device) {
        /* A local-only alias becomes visible to loaders on its first remote tie. */
        named = velri_manifest_find_weight(b->manifest, name);
    }
    const velri_manifest_entry *local =
        cross_device ? find_weight_on_dev(b->manifest, source, dev) : src;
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

    /* New physical replica on `dev`: keep explicit alias name when unregistered/local-only,
     * otherwise store canonical `source` without "@devN" name mangling. */
    bool register_key = (name != nullptr && !named);
    const char *entry_name = register_key ? name : source;
    return alloc_registered_tensor(b, VELRI_STORAGE_WEIGHT, dev, entry_name, source, register_key,
                                   dtype, rank, dims, 0U);
}

velri_tensor velri_b_weight(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                            const size_t *dims) {
    return placed_storage(b, VELRI_STORAGE_WEIGHT, name, dtype, rank, dims, 0U);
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
    return placed_storage(b, VELRI_STORAGE_STATE, name, dtype, rank, dims, 0U);
}

velri_tensor velri_b_state_ex(velri_builder *b, const char *name, velri_dtype dtype, uint32_t rank,
                              const size_t *dims, uint32_t storage_flags) {
    return placed_storage(b, VELRI_STORAGE_STATE, name, dtype, rank, dims, storage_flags);
}
