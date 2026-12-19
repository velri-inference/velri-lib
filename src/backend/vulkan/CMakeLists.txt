# Self-contained Vulkan 1.3 / SPIR-V 1.6 Backend Brick (`src/backend/vulkan/CMakeLists.txt`).
# Included only when "vulkan" is listed in VELRI_BACKENDS.

set(_vk_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan")
set(_vk_kernels "${_vk_dir}/kernels")
set(VELRI_VK_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan")
set(_vk_gen "${VELRI_VK_GEN_DIR}")
file(MAKE_DIRECTORY "${_vk_gen}")

include("${_vk_dir}/cmake/spirv_helpers.cmake")
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(VELRI_EMBED_SPV_SCRIPT "${VELRI_EMBED_SPV_SCRIPT}" PARENT_SCOPE)
endif()

find_path(VELRI_VULKAN_INCLUDE_DIR vulkan/vulkan.h
    HINTS "$ENV{HOME}/.local/opt/vulkan-headers/include" "$ENV{VULKAN_SDK}/Include"
          /usr/include /usr/local/include)
if(NOT VELRI_VULKAN_INCLUDE_DIR)
    find_path(VELRI_VULKAN_INCLUDE_DIR vulkan/vulkan.h
        HINTS "$ENV{HOME}/.local/opt/vulkan-headers/include" "$ENV{VULKAN_SDK}/Include"
              /usr/include /usr/local/include
        NO_CMAKE_FIND_ROOT_PATH)
endif()
if(NOT VELRI_VULKAN_INCLUDE_DIR)
    message(FATAL_ERROR "Vulkan backend brick requires Vulkan-Headers (vulkan/vulkan.h)")
endif()
velri_find_spirv_val()
velri_find_glsl_compiler()

set(_vk_glsl_deps
    "${CMAKE_CURRENT_SOURCE_DIR}/src/math/math_constants.h"
    "${_vk_dir}/vk_constants.h"
    "${_vk_dir}/vk_abi_types.h"
    "${_vk_kernels}/common/vk_common.glsl"
    "${_vk_kernels}/common/activations.glsl"
    "${_vk_kernels}/common/epilogue.glsl"
    "${_vk_kernels}/common/key_iter.glsl"
    "${_vk_kernels}/common/reductions.glsl"
    "${_vk_kernels}/common/reductions_wide.glsl"
    "${_vk_kernels}/fused/sdpa_args.glsl"
)

# Spec format: "<src>|<spv_name>|<entry_name>|<extra_flags_space_sep>"
function(velri_compile_vk_shaders out_header spv_dir header_path spec_list abi_header)
    file(MAKE_DIRECTORY "${spv_dir}")
    set(_entries)
    set(_spvs)
    set(_glsl_incs
        "${CMAKE_CURRENT_SOURCE_DIR}/src/math"
        "${_vk_dir}"
        "${_vk_kernels}"
        "${_vk_kernels}/common"
        "${_vk_kernels}/fused"
    )
    foreach(_spec IN LISTS spec_list)
        string(REPLACE "|" ";" _parts "${_spec}")
        list(LENGTH _parts _nparts)
        list(GET _parts 0 _src_path)
        list(GET _parts 1 _spv_name)
        list(GET _parts 2 _entry)
        set(_extra_caps)
        if(_nparts GREATER 3)
            list(GET _parts 3 _flags_str)
            if(_flags_str)
                separate_arguments(_extra_caps UNIX_COMMAND "${_flags_str}")
            endif()
        endif()

        set(_spv "${spv_dir}/${_spv_name}.spv")
        velri_add_glsl_spv_command(
            SOURCE "${_src_path}"
            OUTPUT "${_spv}"
            INCLUDE_DIRS ${_glsl_incs}
            DEFINES "VK_ENTRY_${_entry}=1" ${_extra_caps}
            DEPENDS ${_vk_glsl_deps}
        )
        list(APPEND _entries "${_spv_name}")
        list(APPEND _spvs "${_spv}")
    endforeach()

    string(JOIN ";" _entry_list_arg ${_entries})
    add_custom_command(
        OUTPUT "${header_path}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_DIR=${spv_dir}"
            "-DOUTPUT_HEADER=${header_path}"
            "-DENTRY_LIST=${_entry_list_arg}"
            -P "${VELRI_EMBED_SPV_SCRIPT}"
        DEPENDS ${_spvs} "${VELRI_EMBED_SPV_SCRIPT}"
        COMMENT "Embedding SPIR-V shaders -> ${header_path}"
        VERBATIM
    )
    if(abi_header)
        add_custom_command(
            OUTPUT "${abi_header}"
            COMMAND "${CMAKE_COMMAND}" "-DINPUTS=${_spvs}" "-DOUTPUT=${abi_header}"
                -P "${_vk_dir}/cmake/vk_abi.cmake"
            DEPENDS ${_spvs} "${_vk_dir}/cmake/vk_abi.cmake"
            COMMENT "Generating Vulkan ABI header & SPIR-V shared-memory budgets"
            VERBATIM
        )
    endif()
    set(${out_header} "${header_path}" PARENT_SCOPE)
endfunction()

# ---- Single-Source Production Pipeline Catalogue ----
# Every entry defines (ENUM_NAME, src, spv_suffix, req_caps, entry, extra_flags) ONCE.
# Generates `velri_vk_pipelines.h` (`VK_PIPELINES(X)`), `velri_vk_shaders.h`, and `velri_vk_abi.h`.

set(VELRI_VK_PROD_SPECS)
set(_vk_pipe_xmacro_lines)

function(velri_vk_pipe enum_name src spv_suffix req_caps)
    cmake_parse_arguments(P "" "ENTRY;FLAGS;REQ_SG" "" ${ARGN})
    if(NOT P_ENTRY)
        set(P_ENTRY "vk_${spv_suffix}")
    endif()
    if(NOT P_REQ_SG)
        set(P_REQ_SG "0U")
    endif()
    list(APPEND VELRI_VK_PROD_SPECS "${src}|vk_${spv_suffix}|${P_ENTRY}|${P_FLAGS}")
    list(APPEND _vk_pipe_xmacro_lines "    X(${enum_name}, ${spv_suffix}, ${req_caps}, ${P_REQ_SG})")
    set(VELRI_VK_PROD_SPECS "${VELRI_VK_PROD_SPECS}" PARENT_SCOPE)
    set(_vk_pipe_xmacro_lines "${_vk_pipe_xmacro_lines}" PARENT_SCOPE)
endfunction()

function(velri_vk_pipe_f16kv_pair enum_base src spv_base f32_caps f16_caps)
    velri_vk_pipe(${enum_base}_F32   "${src}" ${spv_base}_f32   "${f32_caps}")
    velri_vk_pipe(${enum_base}_F16KV "${src}" ${spv_base}_f16kv "${f16_caps}"
        ENTRY vk_${spv_base}_f32 FLAGS "-DVELRI_F16_KV=1")
    set(VELRI_VK_PROD_SPECS "${VELRI_VK_PROD_SPECS}" PARENT_SCOPE)
    set(_vk_pipe_xmacro_lines "${_vk_pipe_xmacro_lines}" PARENT_SCOPE)
endfunction()

# Normalization & RoPE
velri_vk_pipe(RMSNORM_F32               "${_vk_kernels}/norm.comp" rmsnorm_f32               "VK_CAP_NONE")
velri_vk_pipe(RMSNORM_BF16              "${_vk_kernels}/norm.comp" rmsnorm_bf16              "VK_CAP_INT16")
velri_vk_pipe(RMSNORM_F16               "${_vk_kernels}/norm.comp" rmsnorm_f16               "VK_CAP_F16_I8")
velri_vk_pipe(FUSED_ADD_RMSNORM_F32     "${_vk_kernels}/fused/batch_fusion.comp" fused_add_rmsnorm_f32 "VK_CAP_NONE")
velri_vk_pipe(FUSED_ADD_RMSNORM_G2_F32  "${_vk_kernels}/fused/batch_fusion.comp" fused_add_rmsnorm_g2_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(LAYERNORM_F32             "${_vk_kernels}/norm.comp" layernorm_f32             "VK_CAP_NONE")
velri_vk_pipe(ROPE_F32                  "${_vk_kernels}/rope.comp" rope_f32                  "VK_CAP_NONE")
velri_vk_pipe(ROPE_BF16                 "${_vk_kernels}/rope.comp" rope_bf16                 "VK_CAP_INT16")
velri_vk_pipe_f16kv_pair(FUSED_QK_NORM_ROPE "${_vk_kernels}/rope.comp" fused_qk_norm_rope "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(QSA_IDX_QK_PREP_F32       "${_vk_kernels}/rope.comp" qsa_idx_qk_prep_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(QSA_IDX_QK_PREP_F16KV     "${_vk_kernels}/rope.comp" qsa_idx_qk_prep_f16kv "VK_CAP_F16_KV"
    ENTRY vk_qsa_idx_qk_prep_f32 FLAGS "-DVELRI_F16_KV=1" REQ_SG 32U)

# Elementwise, FWHT, Ortho-DCT, Quantization, Argmax, and Batch Fusions
velri_vk_pipe(ACT_SILU_F32              "${_vk_kernels}/elementwise.comp" activation_silu_f32       "VK_CAP_NONE")
velri_vk_pipe(ACT_GELU_F32              "${_vk_kernels}/elementwise.comp" activation_gelu_f32       "VK_CAP_NONE")
velri_vk_pipe(ACT_GELU_EXACT_F32        "${_vk_kernels}/elementwise.comp" activation_gelu_exact_f32 "VK_CAP_NONE")
velri_vk_pipe(ACT_RELU_F32              "${_vk_kernels}/elementwise.comp" activation_relu_f32       "VK_CAP_NONE")
velri_vk_pipe(ACT_RELU2_F32             "${_vk_kernels}/elementwise.comp" activation_relu2_f32      "VK_CAP_NONE")
velri_vk_pipe(ACT_IDENTITY_F32          "${_vk_kernels}/elementwise.comp" activation_identity_f32   "VK_CAP_NONE")
velri_vk_pipe(ACT_SIGMOID_F32           "${_vk_kernels}/elementwise.comp" activation_sigmoid_f32    "VK_CAP_NONE")
velri_vk_pipe(ACT_SOFTPLUS_F32          "${_vk_kernels}/elementwise.comp" activation_softplus_f32   "VK_CAP_NONE")
velri_vk_pipe(ACT_SIGNED_SQRT_F32       "${_vk_kernels}/elementwise.comp" activation_signed_sqrt_f32 "VK_CAP_NONE")
velri_vk_pipe(ACT_EXP_F32               "${_vk_kernels}/elementwise.comp" activation_exp_f32        "VK_CAP_NONE")
velri_vk_pipe(GATED_SILU_F32            "${_vk_kernels}/fused/batch_fusion.comp" gated_silu_f32     "VK_CAP_NONE")
velri_vk_pipe(GATED_GELU_F32            "${_vk_kernels}/fused/batch_fusion.comp" gated_gelu_f32     "VK_CAP_NONE")
velri_vk_pipe(VEC_AXPBY_F32             "${_vk_kernels}/elementwise.comp" vec_axpby_f32             "VK_CAP_NONE")
velri_vk_pipe(VEC_MUL_F32               "${_vk_kernels}/elementwise.comp" vec_mul_f32               "VK_CAP_NONE")
velri_vk_pipe(MASK_F32                  "${_vk_kernels}/elementwise.comp" mask_f32                  "VK_CAP_NONE")
velri_vk_pipe(SOFTMAX_F32               "${_vk_kernels}/elementwise.comp" softmax_f32               "VK_CAP_NONE")
velri_vk_pipe(FWHT_F32                  "${_vk_kernels}/elementwise.comp" fwht_f32                  "VK_CAP_F16_I8")
velri_vk_pipe(ORTHO_DCT_FWHT_F32        "${_vk_kernels}/ortho.comp" ortho_dct_fwht_f32              "VK_CAP_F16_I8 | VK_CAP_SHARED_32K")
velri_vk_pipe(ORTHO_HADAMARD_STRIDED_F32 "${_vk_kernels}/ortho.comp" ortho_hadamard_strided_f32     "VK_CAP_F16_I8 | VK_CAP_SHARED_32K")
velri_vk_pipe(QUANTIZE_ROW_F32_I8       "${_vk_kernels}/elementwise.comp" quantize_row_f32_i8       "VK_CAP_F16_I8")
velri_vk_pipe(ARGMAX_F32                "${_vk_kernels}/elementwise.comp" argmax_f32                "VK_CAP_NONE")
velri_vk_pipe(RMS_QUANT                 "${_vk_kernels}/fused/batch_fusion.comp" rms_quant          "VK_CAP_F16_I8")
velri_vk_pipe(ADD_RMS_QUANT             "${_vk_kernels}/fused/batch_fusion.comp" add_rms_quant      "VK_CAP_F16_I8")
velri_vk_pipe(GATED_SILU_QUANT          "${_vk_kernels}/fused/batch_fusion.comp" gated_silu_quant   "VK_CAP_F16_I8")
velri_vk_pipe(STREAM_COMBINE_F32        "${_vk_kernels}/fused/batch_fusion.comp" stream_combine_f32 "VK_CAP_NONE")
velri_vk_pipe(RECURRENT_GATE_F32        "${_vk_kernels}/fused/batch_fusion.comp" recurrent_gate_f32 "VK_CAP_NONE")
velri_vk_pipe(GATED_RMSNORM_F32         "${_vk_kernels}/fused/batch_fusion.comp" gated_rmsnorm_f32  "VK_CAP_NONE")
velri_vk_pipe_f16kv_pair(PREFILL_ROPE_KV "${_vk_kernels}/fused/batch_fusion.comp" prefill_rope_kv "VK_CAP_NONE" "VK_CAP_F16_KV")

# GEMV & Decode Fusions
velri_vk_pipe(GEMV_F32                  "${_vk_kernels}/gemv.comp" gemv_f32           "VK_CAP_NONE")
velri_vk_pipe_f16kv_pair(RMS_QKV        "${_vk_kernels}/fused/decode_fusion.comp" rms_qkv "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(RMS_GATED_GEMV_F32        "${_vk_kernels}/fused/decode_fusion.comp" rms_gated_gemv_f32 "VK_CAP_NONE")
velri_vk_pipe(LN_GEMV_F32               "${_vk_kernels}/fused/decode_fusion.comp" ln_gemv_f32 "VK_CAP_NONE")
velri_vk_pipe(STREAM_MIX_DOWN_F32       "${_vk_kernels}/fused/decode_fusion.comp" stream_mix_down_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_COMBINE_DOWN_F32 "${_vk_kernels}/fused/decode_fusion.comp" stream_mix_combine_down_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_COMBINE_DOWN_GATED_F32 "${_vk_kernels}/fused/decode_fusion.comp" stream_mix_combine_down_gated_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(FUSED_GATED_ADD_RMSNORM_F32 "${_vk_kernels}/fused/decode_fusion.comp" fused_gated_add_rmsnorm_f32 "VK_CAP_NONE")
velri_vk_pipe(STREAM_MIX_UP_MEAN_F32    "${_vk_kernels}/fused/decode_fusion.comp" stream_mix_up_mean_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_INJECT_PREFILL_F32    "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_inject_prefill_f32    "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_F16W       "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_f16w       "VK_CAP_CM_F16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_f16w REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_F16W_COMP  "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_f16w_comp  "VK_CAP_CM_F16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_f16w FLAGS "-DUP_COMP_A=1" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_BF16W      "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_bf16w      "VK_CAP_CM_BF16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_bf16w REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_BF16W_COMP "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_bf16w_comp "VK_CAP_CM_BF16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_bf16w FLAGS "-DUP_COMP_A=1" REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_F32        "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_f32        "VK_CAP_CM_F16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_f32 REQ_SG 32U)
velri_vk_pipe(STREAM_MIX_UP_PREFILL_F32_COMP   "${_vk_kernels}/fused/stream_mix_prefill.comp" stream_mix_up_prefill_f32_comp   "VK_CAP_CM_F16 | VK_CAP_SHARED_32K"
    ENTRY vk_stream_mix_up_mean_prefill_f32 FLAGS "-DUP_COMP_A=1" REQ_SG 32U)
velri_vk_pipe(FUSED_GATED_RESIDUAL_F32  "${_vk_kernels}/fused/decode_fusion.comp" fused_gated_residual_f32 "VK_CAP_NONE")
velri_vk_pipe(FUSED_LINEAR_TOPK_F32     "${_vk_kernels}/fused/decode_fusion.comp" fused_linear_topk_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(FUSED_LINEAR_TOPK_F16_256 "${_vk_kernels}/fused/decode_fusion.comp" fused_linear_topk_f16_256 "VK_CAP_NONE"
    ENTRY vk_fused_linear_topk_f32 FLAGS "-DFLT_F16_256=1" REQ_SG 32U)
velri_vk_pipe(GDN_GATE_CONV1D_F32       "${_vk_kernels}/fused/decode_fusion.comp" gdn_gate_conv1d_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(GEMV_F16                  "${_vk_kernels}/gemv.comp" gemv_f16           "VK_CAP_F16_I8")
velri_vk_pipe(GEMV_BF16                 "${_vk_kernels}/gemv.comp" gemv_bf16          "VK_CAP_INT16")
velri_vk_pipe(GEMV_F32X_F16W            "${_vk_kernels}/gemv.comp" gemv_f32x_f16w     "VK_CAP_F16_KV")
velri_vk_pipe(GEMV_F32X_BF16W           "${_vk_kernels}/gemv.comp" gemv_f32x_bf16w    "VK_CAP_INT16")
velri_vk_pipe(GEMV_W8A8                 "${_vk_kernels}/gemv.comp" gemv_w8a8          "VK_CAP_F16_I8 | VK_CAP_INT_DOT")

# F32 & CoopMat GEMMs + Split-K Reduce
velri_vk_pipe(GEMM_F32                  "${_vk_kernels}/gemm_f32.comp"   gemm_f32           "VK_CAP_SHARED_32K")
velri_vk_pipe(GEMM_F32_128              "${_vk_kernels}/gemm_f32.comp"   gemm_f32_128       "VK_CAP_SHARED_32K")
velri_vk_pipe(GEMM_F32X_F16W_F32        "${_vk_kernels}/gemm_f32.comp"   gemm_f32x_f16w_f32 "VK_CAP_INT16 | VK_CAP_SHARED_32K")
velri_vk_pipe(GEMM_F32X_BF16W_F32       "${_vk_kernels}/gemm_f32.comp"   gemm_f32x_bf16w_f32 "VK_CAP_INT16 | VK_CAP_SHARED_32K")
velri_vk_pipe(GEMM_SHORT_F32            "${_vk_kernels}/gemm_short.comp" gemm_short_f32     "VK_CAP_NONE")
velri_vk_pipe(GEMV_ROWS_F32             "${_vk_kernels}/gemv.comp"       gemv_rows_f32      "VK_CAP_NONE")
velri_vk_pipe(SPLITK_REDUCE             "${_vk_kernels}/gemm_f32.comp"   splitk_reduce      "VK_CAP_NONE")
velri_vk_pipe(SPLITK_REDUCE_W8A8        "${_vk_kernels}/gemm_f32.comp"   splitk_reduce_w8a8 "VK_CAP_NONE")

velri_vk_pipe(GEMM_COOPMAT_F16                "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_f16                "VK_CAP_CM_F16")
velri_vk_pipe(GEMM_COOPMAT_BF16               "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_bf16               "VK_CAP_CM_BF16")
velri_vk_pipe(GEMM_COOPMAT_W8A8               "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8               "VK_CAP_CM_I8")
velri_vk_pipe(GEMM_COOPMAT_W8A8_128_K128      "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_128_k128      "VK_CAP_CM_I8 | VK_CAP_SHARED_48K")
velri_vk_pipe(GEMM_COOPMAT_F16_64             "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_f16_64             "VK_CAP_CM_F16")
velri_vk_pipe(GEMM_F32_AS_F16                 "${_vk_kernels}/gemm_coopmat.comp" gemm_f32_as_f16                 "VK_CAP_CM_F16")
velri_vk_pipe(GEMM_F32X_F16W                  "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_f16w                  "VK_CAP_CM_F16")
velri_vk_pipe(GEMM_F32X_F16W_128              "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_f16w_128              "VK_CAP_CM_F16")
velri_vk_pipe(GEMM_F32X_F16W_COMP             "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_f16w_comp             "VK_CAP_CM_F16"
    ENTRY vk_gemm_f32x_f16w FLAGS "-DCM_COMP_A=1")
velri_vk_pipe(GEMM_F32X_F16W_COMP_128         "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_f16w_comp_128         "VK_CAP_CM_F16 | VK_CAP_SHARED_32K"
    ENTRY vk_gemm_f32x_f16w_128 FLAGS "-DCM_COMP_A=1")
velri_vk_pipe(GEMM_F32X_F16W_COMP_32x128      "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_f16w_comp_32x128      "VK_CAP_CM_F16"
    ENTRY vk_gemm_f32x_f16w_32x128 FLAGS "-DCM_COMP_A=1")
velri_vk_pipe(GEMM_F32X_BF16W                 "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_bf16w                 "VK_CAP_CM_BF16")
velri_vk_pipe(GEMM_F32X_BF16W_128             "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_bf16w_128             "VK_CAP_CM_BF16")
velri_vk_pipe(GEMM_F32X_BF16W_COMP            "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_bf16w_comp            "VK_CAP_CM_BF16"
    ENTRY vk_gemm_f32x_bf16w FLAGS "-DCM_COMP_A=1")
velri_vk_pipe(GEMM_F32X_BF16W_COMP_128        "${_vk_kernels}/gemm_coopmat.comp" gemm_f32x_bf16w_comp_128        "VK_CAP_CM_BF16 | VK_CAP_SHARED_32K"
    ENTRY vk_gemm_f32x_bf16w_128 FLAGS "-DCM_COMP_A=1")
velri_vk_pipe(GEMM_COOPMAT_BF16_64            "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_bf16_64            "VK_CAP_CM_BF16")
velri_vk_pipe(GEMM_COOPMAT_W8A8_64            "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_64            "VK_CAP_CM_I8")
velri_vk_pipe(GEMM_COOPMAT_W8A8_64_K128       "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_64_k128       "VK_CAP_CM_I8")
velri_vk_pipe(GEMM_COOPMAT_W8A8_128x64        "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_128x64        "VK_CAP_CM_I8 | VK_CAP_SHARED_32K")
velri_vk_pipe(GEMM_COOPMAT_W8A8_MULTI         "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_multi         "VK_CAP_CM_I8")
velri_vk_pipe(GEMM_COOPMAT_W8A8_MULTI_K128    "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_multi_k128    "VK_CAP_CM_I8 | VK_CAP_SHARED_48K")
velri_vk_pipe(GEMM_COOPMAT_W8A8_MULTI_64_K128 "${_vk_kernels}/gemm_coopmat.comp" gemm_coopmat_w8a8_multi_64_k128 "VK_CAP_CM_I8")
velri_vk_pipe(GEMM_SHORT_W8A8                 "${_vk_kernels}/gemm_coopmat.comp" gemm_short_w8a8                 "VK_CAP_CM_I8")

# Gather, Slice, KV Append
velri_vk_pipe(EMBEDDING_F32             "${_vk_kernels}/gather_copy.comp" embedding_f32     "VK_CAP_NONE")
velri_vk_pipe(EMBEDDING_F16_F32         "${_vk_kernels}/gather_copy.comp" embedding_f16_f32 "VK_CAP_F16_KV")
velri_vk_pipe(EMBEDDING_BF16_F32        "${_vk_kernels}/gather_copy.comp" embedding_bf16_f32 "VK_CAP_INT16")
velri_vk_pipe(COPY_LAST_ROW_F32         "${_vk_kernels}/gather_copy.comp" copy_last_row_f32 "VK_CAP_NONE")
velri_vk_pipe_f16kv_pair(KV_APPEND      "${_vk_kernels}/gather_copy.comp" kv_append         "VK_CAP_NONE" "VK_CAP_F16_KV")

# SDPA Decode, Prefill, FlashAttention-2, Split-KV, Paged
velri_vk_pipe_f16kv_pair(ATTENTION_DECODE  "${_vk_kernels}/fused/sdpa_decode.comp"  attention_decode  "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(ATTENTION_PREFILL "${_vk_kernels}/fused/sdpa_decode.comp"  attention_prefill "VK_CAP_NONE" "VK_CAP_F16_KV")
foreach(_sg 16 32 64)
    velri_vk_pipe(FLASH_ATTENTION_SG${_sg}_F32 "${_vk_kernels}/fused/sdpa_prefill.comp"
        flash_attention_sg${_sg}_f32 "VK_CAP_NONE"
        ENTRY vk_flash_attention_f32 FLAGS "-DVELRI_FLASH_SG=${_sg}" REQ_SG ${_sg}U)
    velri_vk_pipe(FLASH_ATTENTION_SG${_sg}_F16KV "${_vk_kernels}/fused/sdpa_prefill.comp"
        flash_attention_sg${_sg}_f16kv "VK_CAP_F16_KV"
        ENTRY vk_flash_attention_f32 FLAGS "-DVELRI_FLASH_SG=${_sg} -DVELRI_F16_KV=1" REQ_SG ${_sg}U)
endforeach()

foreach(_d 64 128 256)
    set(_fa2_caps "VK_CAP_CM_F16 | VK_CAP_SUBGROUP_VOTE")
    if(NOT _d EQUAL 64)
        set(_fa2_caps "VK_CAP_CM_F16 | VK_CAP_SHARED_32K | VK_CAP_SUBGROUP_VOTE")
    endif()
    velri_vk_pipe(PREFILL_FA2_D${_d}_F32 "${_vk_kernels}/fused/sdpa_prefill.comp"
        prefill_fa2_d${_d}_f32 "${_fa2_caps}")
    velri_vk_pipe(PREFILL_FA2_D${_d}_F16KV "${_vk_kernels}/fused/sdpa_prefill.comp"
        prefill_fa2_d${_d}_f16kv "${_fa2_caps} | VK_CAP_F16_KV"
        ENTRY vk_prefill_fa2_d${_d}_f32 FLAGS "-DVELRI_F16_KV=1")
    velri_vk_pipe(PREFILL_FA2_D${_d}_COMP_F16KV "${_vk_kernels}/fused/sdpa_prefill.comp"
        prefill_fa2_d${_d}_comp_f16kv "${_fa2_caps} | VK_CAP_F16_KV"
        ENTRY vk_prefill_fa2_d${_d}_f32 FLAGS "-DVELRI_F16_KV=1 -DVELRI_F16_KV_COMP=1")
endforeach()

velri_vk_pipe_f16kv_pair(ATTENTION_WIDE    "${_vk_kernels}/fused/sdpa_decode.comp" attention_wide    "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(ATTENTION_SPLITKV "${_vk_kernels}/fused/sdpa_decode.comp" attention_splitkv "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(ATTENTION_SPLITKV_REDUCE_F32 "${_vk_kernels}/fused/sdpa_decode.comp" attention_splitkv_reduce_f32 "VK_CAP_NONE")
velri_vk_pipe(ATTENTION_GROUPED_F16KV      "${_vk_kernels}/fused/sdpa_decode.comp" attention_grouped_f16kv      "VK_CAP_F16_KV"
    ENTRY vk_attention_grouped_f32 FLAGS "-DVELRI_F16_KV=1")
velri_vk_pipe_f16kv_pair(ATTENTION_PAGED   "${_vk_kernels}/fused/sdpa_decode.comp" attention_paged   "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(ATTENTION_SPARSE  "${_vk_kernels}/fused/sdpa_sparse.comp" attention_sparse  "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(SDPA_INDIRECT_SETUP          "${_vk_kernels}/fused/sdpa_decode.comp" sdpa_indirect_setup "VK_CAP_NONE")

# Sequence & Sparse Routing MatOps (Conv1D, DeltaRule, TopK, IndexedLinear, AxisOp)
velri_vk_pipe(CONV1D_F32                   "${_vk_kernels}/conv1d.comp" conv1d_f32                   "VK_CAP_NONE")
velri_vk_pipe(CONV1D_F16W                  "${_vk_kernels}/conv1d.comp" conv1d_f16w                  "VK_CAP_F16_KV")
velri_vk_pipe(CONV1D_BF16W                 "${_vk_kernels}/conv1d.comp" conv1d_bf16w                 "VK_CAP_INT16")
velri_vk_pipe(DELTA_RULE_F32               "${_vk_kernels}/delta_rule.comp" delta_rule_f32           "VK_CAP_NONE")
velri_vk_pipe(DELTA_RULE_DECODE_F32        "${_vk_kernels}/delta_rule.comp" delta_rule_decode_f32    "VK_CAP_NONE")
velri_vk_pipe(DELTA_RULE_DECODE_GATED_F32  "${_vk_kernels}/delta_rule.comp" delta_rule_decode_gated_f32 "VK_CAP_NONE" REQ_SG 32U)
velri_vk_pipe(DELTA_RULE_PREFILL_F32       "${_vk_kernels}/delta_rule.comp" delta_rule_prefill_f32   "VK_CAP_SHARED_32K")
velri_vk_pipe(DELTA_RULE_PREFILL_CM_F32    "${_vk_kernels}/delta_rule.comp" delta_rule_prefill_cm_f32 "VK_CAP_CM_F16 | VK_CAP_SHARED_48K" REQ_SG 32U)
velri_vk_pipe(DELTA_RULE_PREFILL_CM_F16    "${_vk_kernels}/delta_rule.comp" delta_rule_prefill_cm_f16 "VK_CAP_CM_F16 | VK_CAP_SHARED_32K" REQ_SG 32U
    ENTRY vk_delta_rule_prefill_cm_f32 FLAGS "-DVELRI_DR_CM_F16=1")
velri_vk_pipe(TOPK_F32                     "${_vk_kernels}/topk.comp" topk_f32                       "VK_CAP_NONE")
velri_vk_pipe_f16kv_pair(BMM_SEQ_NT_TOPK   "${_vk_kernels}/topk.comp" bmm_seq_nt_topk "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(SPARSE_INDEX_TOPK "${_vk_kernels}/sparse_index_topk.comp" sparse_index_topk "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(INDEXED_LINEAR_F32           "${_vk_kernels}/indexed_linear.comp" indexed_linear_f32   "VK_CAP_NONE")
velri_vk_pipe(INDEXED_LINEAR_F16W          "${_vk_kernels}/indexed_linear.comp" indexed_linear_f16w  "VK_CAP_F16_KV")
velri_vk_pipe(INDEXED_LINEAR_BF16W         "${_vk_kernels}/indexed_linear.comp" indexed_linear_bf16w "VK_CAP_INT16")
velri_vk_pipe(AXIS_SUM_D_F32               "${_vk_kernels}/axis_op.comp" axis_sum_d_f32              "VK_CAP_NONE")
velri_vk_pipe(AXIS_ELEM_F32                "${_vk_kernels}/axis_op.comp" axis_elem_f32               "VK_CAP_NONE")

# Batched Linear & BMM-Seq
velri_vk_pipe(BATCHED_LINEAR_NT_F32        "${_vk_kernels}/batched_linear.comp" batched_linear_nt_f32 "VK_CAP_NONE")
velri_vk_pipe(BATCHED_LINEAR_NN_F32        "${_vk_kernels}/batched_linear.comp" batched_linear_nn_f32 "VK_CAP_NONE")
velri_vk_pipe_f16kv_pair(BMM_SEQ_NT        "${_vk_kernels}/batched_linear.comp" bmm_seq_nt "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(BMM_SEQ_NN        "${_vk_kernels}/batched_linear.comp" bmm_seq_nn "VK_CAP_NONE" "VK_CAP_F16_KV")

# Fast W8A8 T=1 Decode Suite
velri_vk_pipe(W8_FAST_EMBED             "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_embed             "VK_CAP_NONE")
velri_vk_pipe(W8_FAST_PREMETA_RMS_QUANT "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_premeta_rms_quant "VK_CAP_F16_I8")
velri_vk_pipe_f16kv_pair(W8_FAST_QKV    "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_qkv
    "VK_CAP_F16_I8 | VK_CAP_INT_DOT" "VK_CAP_F16_I8 | VK_CAP_INT_DOT | VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(W8_FAST_SDPA_GQA2  "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_sdpa_gqa2  "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe_f16kv_pair(W8_FAST_SDPA_SHORT "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_sdpa_short "VK_CAP_NONE" "VK_CAP_F16_KV")
velri_vk_pipe(W8_FAST_SDPA_REDUCE_F32   "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_sdpa_reduce_f32   "VK_CAP_NONE")
velri_vk_pipe(W8_FAST_GEMV_RES_S        "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_gemv_res_s        "VK_CAP_F16_I8 | VK_CAP_INT_DOT")
velri_vk_pipe(W8_FAST_GEMV_RES          "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_gemv_res          "VK_CAP_F16_I8 | VK_CAP_INT_DOT")
velri_vk_pipe(W8_FAST_GATED             "${_vk_kernels}/fused/w8_fast_decode.comp" w8_fast_gated             "VK_CAP_F16_I8 | VK_CAP_INT_DOT")

# Emit single-source X-macro header `velri_vk_pipelines.h` (rewrite only on change).
string(JOIN " \\\n" _vk_pipe_body ${_vk_pipe_xmacro_lines})
set(VELRI_VK_PIPELINES_HEADER "${_vk_gen}/velri_vk_pipelines.h")
set(_vk_pipe_header_content
"/* Generated from src/backend/vulkan/CMakeLists.txt — single source of truth for VK_PIPELINES. */\n#ifndef VELRI_VK_PIPELINES_H\n#define VELRI_VK_PIPELINES_H\n\n#define VK_PIPELINES(X) \\\n${_vk_pipe_body}\n\n#endif /* VELRI_VK_PIPELINES_H */\n")
set(_vk_pipe_write TRUE)
if(EXISTS "${VELRI_VK_PIPELINES_HEADER}")
    file(READ "${VELRI_VK_PIPELINES_HEADER}" _vk_pipe_old)
    if(_vk_pipe_old STREQUAL _vk_pipe_header_content)
        set(_vk_pipe_write FALSE)
    endif()
endif()
if(_vk_pipe_write)
    file(WRITE "${VELRI_VK_PIPELINES_HEADER}" "${_vk_pipe_header_content}")
endif()

set(VELRI_VK_ABI_HEADER "${_vk_gen}/velri_vk_abi.h")
velri_compile_vk_shaders(VELRI_VK_SHADER_HEADER
    "${_vk_gen}/spv"
    "${_vk_gen}/velri_vk_shaders.h"
    "${VELRI_VK_PROD_SPECS}" "${VELRI_VK_ABI_HEADER}"
)

if(VELRI_BUILD_BENCHMARKS)
    set(_ceil "${CMAKE_CURRENT_SOURCE_DIR}/tools/vk_ceilings.comp")
    set(VELRI_VK_CEIL_SPECS
        "${_ceil}|vk_ceiling_bw_f32x4|vk_ceiling_bw_f32x4|"
        "${_ceil}|vk_ceiling_bw_read_f32x4|vk_ceiling_bw_read_f32x4|"
        "${_ceil}|vk_ceiling_fma_f32|vk_ceiling_fma_f32|"
        "${_ceil}|vk_ceiling_coopmat_f16|vk_ceiling_coopmat_f16|"
        "${_ceil}|vk_ceiling_coopmat_bf16|vk_ceiling_coopmat_bf16|"
        "${_ceil}|vk_ceiling_coopmat_i8|vk_ceiling_coopmat_i8|"
    )
    velri_compile_vk_shaders(VELRI_VK_CEILING_HEADER
        "${_vk_gen}/spv_bench"
        "${_vk_gen}/velri_vk_ceilings.h"
        "${VELRI_VK_CEIL_SPECS}" ""
    )
endif()

set(_vk_c_sources
    "${_vk_dir}/device.c"
    "${_vk_dir}/memory.c"
    "${_vk_dir}/pipeline.c"
    "${_vk_dir}/lowering.c"
    "${_vk_dir}/dispatch.c"
    "${_vk_dir}/capture.c"
)
set_source_files_properties(${_vk_c_sources} PROPERTIES
    INCLUDE_DIRECTORIES "${_vk_dir};${_vk_dir}/include;${_vk_gen};${VELRI_VULKAN_INCLUDE_DIR}"
)
list(APPEND VELRI_BACKEND_SOURCES
    ${_vk_c_sources}
    "${VELRI_VK_SHADER_HEADER}"
    "${VELRI_VK_ABI_HEADER}"
)
list(APPEND VELRI_BACKEND_PUBLIC_INCLUDES "${_vk_dir}/include")
install(DIRECTORY "${_vk_dir}/include/velri_lib" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES
    "${_vk_dir}/cmake/spirv_helpers.cmake"
    "${_vk_dir}/cmake/embed_spv.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VelriLib)

function(velri_backend_vulkan_register_targets)
    if(VELRI_LIB_BUILD_TESTS)
        add_executable(test_vulkan_splitkv
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/test_vulkan_splitkv.c"
            "${VELRI_VK_ABI_HEADER}")
        target_include_directories(test_vulkan_splitkv PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/tests"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}")
        target_compile_options(test_vulkan_splitkv PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(test_vulkan_splitkv)
        target_link_libraries(test_vulkan_splitkv PRIVATE velri velri_typed_reference)
        add_test(NAME vulkan_splitkv COMMAND test_vulkan_splitkv)
        set_tests_properties(vulkan_splitkv PROPERTIES SKIP_RETURN_CODE 77)
        foreach(_sg 16 32 64)
            add_test(NAME vulkan_flash_sg${_sg} COMMAND test_vulkan_splitkv --flash-sg ${_sg})
            set_tests_properties(vulkan_flash_sg${_sg} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        add_executable(test_vulkan_flash_threshold
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/test_vulkan_flash_threshold.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/pipeline.c"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/dispatch.c"
            "${VELRI_VK_SHADER_HEADER}"
            "${VELRI_VK_ABI_HEADER}")
        target_compile_definitions(test_vulkan_flash_threshold PRIVATE VK_FLASH_PREFILL_MIN_ROWS=64U)
        target_include_directories(test_vulkan_flash_threshold PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/tests"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan/include"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}")
        target_compile_options(test_vulkan_flash_threshold PRIVATE ${VELRI_BASE_FLAGS})
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            target_compile_definitions(test_vulkan_flash_threshold PRIVATE VELRI_TEST_FAIL_RESERVE=1)
            target_link_options(test_vulkan_flash_threshold PRIVATE "LINKER:--wrap=velri_vk_ensure_arg_buf_locked")
        endif()
        velri_strict_target(test_vulkan_flash_threshold)
        target_link_libraries(test_vulkan_flash_threshold PRIVATE velri)
        add_test(NAME vulkan_flash_threshold COMMAND test_vulkan_flash_threshold)
        set_tests_properties(vulkan_flash_threshold PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(VELRI_BUILD_BENCHMARKS)
        add_executable(bench_vulkan "${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_vulkan.c"
            "${VELRI_VK_CEILING_HEADER}"
            "${VELRI_VK_ABI_HEADER}")
        target_include_directories(bench_vulkan PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/tests"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}"
        )
        target_compile_options(bench_vulkan PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_vulkan)
        target_link_libraries(bench_vulkan PRIVATE velri velri_typed_reference)
    endif()
endfunction()
