#ifndef VELRI_LIB_TEST_GRAPH_HELPERS_H
#define VELRI_LIB_TEST_GRAPH_HELPERS_H

/*
 * Test-only graph construction helpers for `velri-lib/tests/` and `velri-lib/tools/`.
 * Built strictly on public `velri_b_*` MatOp builders and `velri_region_sdpa` (no
 * model/block/layer library APIs).
 */

#include "velri_lib/velri_lib.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    VTEST_ROLE_GENERIC = 0,
    VTEST_ROLE_NORM_WEIGHT = 1,
    VTEST_ROLE_ROPE_COS = 2,
    VTEST_ROLE_ROPE_SIN = 3,
    VTEST_ROLE_WEIGHT_SCALE = 4
} vtest_tensor_role;

typedef struct {
    velri_storage_id storage_id;
    velri_dtype dtype;
    uint32_t rank;
    size_t dims[VELRI_MAX_RANK];
    vtest_tensor_role role;
    uint64_t tag;
} vtest_tensor_rec;

typedef struct {
    vtest_tensor_rec *items;
    uint32_t count;
    uint32_t cap;
} vtest_tensor_list;

static inline void vtest_list_init(vtest_tensor_list *l) {
    memset(l, 0, sizeof(*l));
}

static inline void vtest_list_destroy(vtest_tensor_list *l) {
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static inline void vtest_list_push(vtest_tensor_list *l, velri_tensor t, vtest_tensor_role role,
                                   uint64_t tag) {
    if (!l || !t.valid) {
        return;
    }
    if (l->count == l->cap) {
        uint32_t ncap = l->cap ? l->cap * 2U : 32U;
        vtest_tensor_rec *np = (vtest_tensor_rec *)realloc(l->items, (size_t)ncap * sizeof(*np));
        if (!np) {
            fprintf(stderr, "FATAL: vtest_list_push OOM\n");
            exit(1);
        }
        l->items = np;
        l->cap = ncap;
    }
    vtest_tensor_rec r = {
        .storage_id = t.storage_id,
        .dtype = t.dtype,
        .rank = t.rank,
        .role = role,
        .tag = tag,
    };
    for (uint32_t d = 0U; d < t.rank; ++d) {
        r.dims[d] = t.dims[d];
    }
    l->items[l->count++] = r;
}

static inline size_t vtest_rec_elems(const vtest_tensor_rec *r) {
    size_t n = 1U;
    for (uint32_t d = 0U; d < r->rank; ++d) {
        n *= r->dims[d];
    }
    return n;
}

static inline size_t vtest_rec_bytes(const vtest_tensor_rec *r) {
    return vtest_rec_elems(r) * velri_dtype_bytes(r->dtype);
}

static inline velri_tensor vtest_alloc_storage_tensor(velri_graph *g, velri_storage_kind kind,
                                                      velri_device_id dev, uint64_t logical_id,
                                                      velri_dtype dtype, uint32_t rank,
                                                      const size_t *dims, uint32_t flags) {
    velri_tensor out = VELRI_TENSOR_NONE;
    size_t elems = 1U;
    for (uint32_t d = 0U; d < rank; ++d) {
        elems *= dims[d];
    }
    velri_storage_desc sd = {
        .kind = kind,
        .dtype = dtype,
        .byte_size = elems * velri_dtype_bytes(dtype),
        .align = 64U,
        .device_id = dev,
        .flags = flags,
        .logical_id = logical_id,
    };
    velri_storage_id sid = VELRI_INVALID_ID;
    if (velri_graph_add_storage(g, &sd, &sid) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_tensor_view tv;
    if (velri_tensor_view_contiguous(sid, dtype, rank, dims, 0U, &tv) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    velri_view_id vid = VELRI_INVALID_ID;
    if (velri_graph_add_view(g, &tv, &vid) != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    out.storage_id = sid;
    out.view_id = vid;
    out.dtype = dtype;
    out.rank = rank;
    for (uint32_t d = 0U; d < rank; ++d) {
        out.dims[d] = tv.dims[d];
        out.strides[d] = tv.strides[d];
    }
    out.byte_offset = 0U;
    out.device_id = dev;
    out.valid = true;
    return out;
}

static inline velri_tensor vtest_add_weight(velri_graph *g, velri_device_id store_dev,
                                            vtest_tensor_list *weights, uint64_t tag,
                                            velri_dtype dtype, uint32_t rank, const size_t *dims,
                                            vtest_tensor_role role) {
    velri_tensor t =
        vtest_alloc_storage_tensor(g, VELRI_STORAGE_WEIGHT, store_dev, tag, dtype, rank, dims, 0U);
    vtest_list_push(weights, t, role, tag);
    return t;
}

static inline velri_tensor vtest_add_state(velri_graph *g, velri_device_id store_dev,
                                           vtest_tensor_list *states, uint64_t tag,
                                           velri_dtype dtype, uint32_t rank, const size_t *dims,
                                           uint32_t flags) {
    velri_tensor t = vtest_alloc_storage_tensor(g, VELRI_STORAGE_STATE, store_dev, tag, dtype, rank,
                                                dims, flags);
    vtest_list_push(states, t, VTEST_ROLE_GENERIC, tag);
    return t;
}

static inline size_t vtest_ring_kv_slots(uint32_t max_ctx, uint32_t sliding_window,
                                         uint32_t step_tokens, size_t max_t, bool *out_ring) {
    *out_ring = false;
    if (sliding_window == 0U || sliding_window >= max_ctx) {
        return (size_t)max_ctx;
    }
    size_t st = (step_tokens > 0U && (size_t)step_tokens > max_t) ? (size_t)step_tokens : max_t;
    size_t need = (size_t)sliding_window + st - 1U;
    size_t aligned = (need + 15U) & ~(size_t)15U;
    if (aligned >= (size_t)max_ctx) {
        return (size_t)max_ctx;
    }
    *out_ring = true;
    return aligned;
}

typedef struct {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_ctx;
    uint32_t sliding_window;
    uint32_t ring_step_tokens;
    bool causal;
    bool f16_kv;
    velri_device_id store_dev;
    velri_device_id kv_store_dev;
    uint64_t id_base;
} vtest_dense_sdpa_cfg;

/* Test-only projection + SDPA + output-projection subgraph built purely on
 * `velri_b_linear` + `velri_region_sdpa`. */
static inline velri_tensor vtest_emit_dense_sdpa(velri_graph *g, velri_builder *b, velri_tensor x,
                                                 const vtest_dense_sdpa_cfg *cfg,
                                                 vtest_tensor_list *weights,
                                                 vtest_tensor_list *states,
                                                 velri_storage_id *out_k_cache,
                                                 velri_storage_id *out_v_cache) {
    const size_t d_model = x.dims[1];
    const size_t q_dim = (size_t)cfg->n_heads * cfg->head_dim;
    const size_t kv_dim = (size_t)cfg->n_kv_heads * cfg->head_dim;
    const size_t dq_w[2] = {q_dim, d_model};
    const size_t dkv_w[2] = {kv_dim, d_model};
    const size_t do_w[2] = {d_model, q_dim};

    velri_tensor wq = vtest_add_weight(g, cfg->store_dev, weights, cfg->id_base + 1ULL,
                                       VELRI_DTYPE_F32, 2U, dq_w, VTEST_ROLE_GENERIC);
    velri_tensor wk = vtest_add_weight(g, cfg->store_dev, weights, cfg->id_base + 2ULL,
                                       VELRI_DTYPE_F32, 2U, dkv_w, VTEST_ROLE_GENERIC);
    velri_tensor wv = vtest_add_weight(g, cfg->store_dev, weights, cfg->id_base + 3ULL,
                                       VELRI_DTYPE_F32, 2U, dkv_w, VTEST_ROLE_GENERIC);
    velri_tensor q = velri_b_linear(b, x, wq, VELRI_TENSOR_NONE);
    velri_tensor k = velri_b_linear(b, x, wk, VELRI_TENSOR_NONE);
    velri_tensor v = velri_b_linear(b, x, wv, VELRI_TENSOR_NONE);

    bool ring_kv = false;
    size_t kv_slots = vtest_ring_kv_slots(cfg->max_ctx, cfg->sliding_window, cfg->ring_step_tokens,
                                          x.dims[0], &ring_kv);
    const size_t dkv_c[3] = {kv_slots, cfg->n_kv_heads, cfg->head_dim};
    velri_dtype kv_dt = cfg->f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;
    velri_tensor kc = vtest_add_state(g, cfg->kv_store_dev, states, cfg->id_base + 10ULL, kv_dt, 3U,
                                      dkv_c, VELRI_STORAGE_FLAG_NO_ZERO_INIT);
    velri_tensor vc = vtest_add_state(g, cfg->kv_store_dev, states, cfg->id_base + 11ULL, kv_dt, 3U,
                                      dkv_c, VELRI_STORAGE_FLAG_NO_ZERO_INIT);
    if (out_k_cache) {
        *out_k_cache = kc.storage_id;
    }
    if (out_v_cache) {
        *out_v_cache = vc.storage_id;
    }

    const velri_sdpa_params sp = {
        .n_heads = cfg->n_heads,
        .n_kv_heads = cfg->n_kv_heads,
        .head_dim_k = cfg->head_dim,
        .head_dim_v = cfg->head_dim,
        .sliding_window = cfg->sliding_window,
        .max_ctx = ring_kv ? cfg->max_ctx : 0U,
        .scale = 0.0f,
        .causal = cfg->causal,
        .ring_kv = ring_kv,
    };
    velri_tensor attn = velri_region_sdpa(b, q, k, v, kc, vc, &sp);

    velri_tensor wo = vtest_add_weight(g, cfg->store_dev, weights, cfg->id_base + 4ULL,
                                       VELRI_DTYPE_F32, 2U, do_w, VTEST_ROLE_GENERIC);
    return velri_b_linear(b, attn, wo, VELRI_TENSOR_NONE);
}

typedef struct {
    uint32_t vocab;
    uint32_t dim;
    uint32_t ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_ctx;
    uint32_t n_layers;
    bool f16_kv;
} vtest_w8_graph_cfg;

typedef struct {
    velri_storage_id token_ids_in;
    velri_storage_id logits_out;
    vtest_tensor_list weights;
    vtest_tensor_list states;
} vtest_w8_graph_io;

static inline velri_tensor vtest_w8_proj_into(velri_graph *g, velri_builder *b, velri_device_id dev,
                                              velri_tensor qx, velri_tensor xs, size_t out_dim,
                                              velri_tensor out_or_none, vtest_tensor_list *weights,
                                              uint64_t id_base) {
    const size_t dw[2] = {out_dim, qx.dims[1]};
    const size_t ds[1] = {out_dim};
    velri_tensor w =
        vtest_add_weight(g, dev, weights, id_base, VELRI_DTYPE_I8, 2U, dw, VTEST_ROLE_GENERIC);
    velri_tensor ws = vtest_add_weight(g, dev, weights, id_base + 1ULL, VELRI_DTYPE_F32, 1U, ds,
                                       VTEST_ROLE_WEIGHT_SCALE);
    velri_tensor out = out_or_none;
    if (!out.valid) {
        const size_t dy[2] = {qx.dims[0], out_dim};
        out = velri_b_scratch(b, VELRI_DTYPE_F32, 2U, dy);
    }
    return velri_b_linear_scaled_into(b, qx, xs, w, ws, VELRI_TENSOR_NONE, out);
}

/* Test-only W8A8 Pre-Norm decode stack built purely on `velri_b_*` + `velri_region_sdpa`. */
static inline velri_status vtest_build_w8_decode_graph(velri_graph *g, velri_device_id dev,
                                                       const vtest_w8_graph_cfg *cfg,
                                                       vtest_w8_graph_io *io) {
    memset(io, 0, sizeof(*io));
    io->token_ids_in = VELRI_INVALID_ID;
    io->logits_out = VELRI_INVALID_ID;

    velri_builder *b = nullptr;
    velri_status st = velri_b_create(g, nullptr, dev, dev, nullptr, nullptr, &b);
    if (st != VELRI_OK) {
        return st;
    }

    const size_t d_ids[1] = {1U};
    const size_t d_tok[2] = {cfg->vocab, cfg->dim};
    const size_t d_norm[1] = {cfg->dim};
    const size_t d_rope[2] = {cfg->max_ctx, cfg->head_dim / 2U};
    const size_t d_kv_c[3] = {cfg->max_ctx, cfg->n_kv_heads, cfg->head_dim};
    const size_t q_dim = (size_t)cfg->n_heads * cfg->head_dim;
    const size_t kv_dim = (size_t)cfg->n_kv_heads * cfg->head_dim;
    const velri_dtype kv_dt = cfg->f16_kv ? VELRI_DTYPE_F16 : VELRI_DTYPE_F32;

    velri_tensor token_ids = velri_b_input(b, VELRI_DTYPE_I32, 1U, d_ids);
    velri_tensor tok_w = vtest_add_weight(g, dev, &io->weights, 1ULL, VELRI_DTYPE_F32, 2U, d_tok,
                                          VTEST_ROLE_GENERIC);
    velri_tensor x = velri_b_embedding(b, tok_w, token_ids, 0U, 1U);

    velri_tensor cos_t = vtest_add_weight(g, dev, &io->weights, 2ULL, VELRI_DTYPE_F32, 2U, d_rope,
                                          VTEST_ROLE_ROPE_COS);
    velri_tensor sin_t = vtest_add_weight(g, dev, &io->weights, 3ULL, VELRI_DTYPE_F32, 2U, d_rope,
                                          VTEST_ROLE_ROPE_SIN);

    for (uint32_t L = 0U; L < cfg->n_layers; ++L) {
        const uint64_t base = 100ULL + (uint64_t)L * 100ULL;

        velri_tensor nw1 = vtest_add_weight(g, dev, &io->weights, base + 1ULL, VELRI_DTYPE_F32, 1U,
                                            d_norm, VTEST_ROLE_NORM_WEIGHT);
        velri_tensor h = velri_b_rmsnorm(b, x, nw1, 1e-6f, false);
        velri_tensor hq = VELRI_TENSOR_NONE, hs = VELRI_TENSOR_NONE;
        (void)velri_b_quantize_row(b, h, &hq, &hs);

        velri_tensor q =
            vtest_w8_proj_into(g, b, dev, hq, hs, q_dim, VELRI_TENSOR_NONE, &io->weights, base + 10ULL);
        velri_tensor k =
            vtest_w8_proj_into(g, b, dev, hq, hs, kv_dim, VELRI_TENSOR_NONE, &io->weights, base + 12ULL);
        velri_tensor v =
            vtest_w8_proj_into(g, b, dev, hq, hs, kv_dim, VELRI_TENSOR_NONE, &io->weights, base + 14ULL);

        velri_tensor q3 = velri_b_reshape_2d_to_3d(b, q, cfg->n_heads, cfg->head_dim);
        velri_tensor k3 = velri_b_reshape_2d_to_3d(b, k, cfg->n_kv_heads, cfg->head_dim);
        (void)velri_b_rope_inplace(b, q3, cos_t, sin_t, cfg->head_dim, 0U, VELRI_ROPE_HALF);
        (void)velri_b_rope_inplace(b, k3, cos_t, sin_t, cfg->head_dim, 0U, VELRI_ROPE_HALF);

        velri_tensor kc = vtest_add_state(g, dev, &io->states, base + 50ULL, kv_dt, 3U, d_kv_c,
                                          VELRI_STORAGE_FLAG_NO_ZERO_INIT);
        velri_tensor vc = vtest_add_state(g, dev, &io->states, base + 51ULL, kv_dt, 3U, d_kv_c,
                                          VELRI_STORAGE_FLAG_NO_ZERO_INIT);
        const velri_sdpa_params sp = {
            .n_heads = cfg->n_heads,
            .n_kv_heads = cfg->n_kv_heads,
            .head_dim_k = cfg->head_dim,
            .head_dim_v = cfg->head_dim,
            .causal = true,
        };
        velri_tensor attn = velri_region_sdpa(b, q, k, v, kc, vc, &sp);

        velri_tensor aq = VELRI_TENSOR_NONE, as = VELRI_TENSOR_NONE;
        (void)velri_b_quantize_row(b, attn, &aq, &as);
        velri_tensor o = vtest_w8_proj_into(g, b, dev, aq, as, cfg->dim, VELRI_TENSOR_NONE,
                                            &io->weights, base + 16ULL);
        x = velri_b_add_inplace(b, x, o);

        velri_tensor nw2 = vtest_add_weight(g, dev, &io->weights, base + 2ULL, VELRI_DTYPE_F32, 1U,
                                            d_norm, VTEST_ROLE_NORM_WEIGHT);
        velri_tensor m = velri_b_rmsnorm(b, x, nw2, 1e-6f, false);
        velri_tensor mq = VELRI_TENSOR_NONE, ms = VELRI_TENSOR_NONE;
        (void)velri_b_quantize_row(b, m, &mq, &ms);

        velri_tensor gate =
            vtest_w8_proj_into(g, b, dev, mq, ms, cfg->ff, VELRI_TENSOR_NONE, &io->weights, base + 20ULL);
        velri_tensor up =
            vtest_w8_proj_into(g, b, dev, mq, ms, cfg->ff, VELRI_TENSOR_NONE, &io->weights, base + 22ULL);
        velri_tensor act = velri_b_gated_mlp_act_inplace(b, gate, up, VELRI_ACT_SILU, 0.0f);

        velri_tensor dq = VELRI_TENSOR_NONE, ds_q = VELRI_TENSOR_NONE;
        (void)velri_b_quantize_row(b, act, &dq, &ds_q);
        velri_tensor down = vtest_w8_proj_into(g, b, dev, dq, ds_q, cfg->dim, VELRI_TENSOR_NONE,
                                               &io->weights, base + 24ULL);
        x = velri_b_add_inplace(b, x, down);
    }

    velri_tensor nw_f = vtest_add_weight(g, dev, &io->weights, 90ULL, VELRI_DTYPE_F32, 1U, d_norm,
                                         VTEST_ROLE_NORM_WEIGHT);
    velri_tensor hf = velri_b_rmsnorm(b, x, nw_f, 1e-6f, false);
    const size_t d_log[2] = {1U, cfg->vocab};
    velri_tensor logits = velri_b_output(b, VELRI_DTYPE_F32, 2U, d_log);
    logits.is_seq_dynamic = hf.is_seq_dynamic;

    velri_tensor fq = VELRI_TENSOR_NONE, fs = VELRI_TENSOR_NONE;
    (void)velri_b_quantize_row(b, hf, &fq, &fs);
    (void)vtest_w8_proj_into(g, b, dev, fq, fs, cfg->vocab, logits, &io->weights, 92ULL);

    st = velri_b_status(b);
    velri_b_destroy(b);
    if (st == VELRI_OK) {
        io->token_ids_in = token_ids.storage_id;
        io->logits_out = logits.storage_id;
    }
    return st;
}

#endif /* VELRI_LIB_TEST_GRAPH_HELPERS_H */
