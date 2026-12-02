#include "blocks_internal.h"

static velri_tensor emit_block_norm(velri_builder *b, velri_tensor x, const char *prefix,
                                    const char *norm_name, const velri_norm_spec *spec,
                                    bool inplace) {
    if (!b || b->err != VELRI_OK) {
        return VELRI_TENSOR_NONE;
    }
    if (!x.valid || (x.rank != 2U && x.rank != 3U) || !norm_name || norm_name[0] == '\0') {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }
    if (!velri_blocks_validate_norm_spec(b, spec)) {
        return VELRI_TENSOR_NONE;
    }
    if (spec->kind == VELRI_NORM_LAYER && (x.rank != 2U || inplace)) {
        velri_b_set_error(b, VELRI_ERR_INVALID);
        return VELRI_TENSOR_NONE;
    }

    char w_name[VELRI_MANIFEST_NAME_MAX];
    if (!velri_blocks_format_name(b, w_name, prefix, norm_name, ".weight")) {
        return VELRI_TENSOR_NONE;
    }
    const size_t dim_norm[1] = {x.dims[x.rank - 1U]};
    velri_tensor norm_w = velri_b_weight(b, w_name, x.dtype, 1U, dim_norm);
    if (!norm_w.valid) {
        return VELRI_TENSOR_NONE;
    }

    if (spec->kind == VELRI_NORM_LAYER) {
        velri_tensor norm_b = VELRI_TENSOR_NONE;
        if (spec->has_bias) {
            char b_name[VELRI_MANIFEST_NAME_MAX];
            if (!velri_blocks_format_name(b, b_name, prefix, norm_name, ".bias")) {
                return VELRI_TENSOR_NONE;
            }
            norm_b = velri_b_weight(b, b_name, x.dtype, 1U, dim_norm);
            if (!norm_b.valid) {
                return VELRI_TENSOR_NONE;
            }
        }
        return velri_b_layernorm(b, x, norm_w, norm_b, spec->eps);
    }

    return inplace ? velri_b_rmsnorm_inplace(b, x, norm_w, spec->eps, spec->rms_unit_offset)
                   : velri_b_rmsnorm(b, x, norm_w, spec->eps, spec->rms_unit_offset);
}

velri_tensor velri_block_norm(velri_builder *b, velri_tensor x, const char *prefix,
                              const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm(b, x, prefix, norm_name, spec, false);
}

velri_tensor velri_block_norm_inplace(velri_builder *b, velri_tensor x, const char *prefix,
                                      const char *norm_name, const velri_norm_spec *spec) {
    return emit_block_norm(b, x, prefix, norm_name, spec, true);
}
