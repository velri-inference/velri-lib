# Self-contained Vulkan 1.3 / SPIR-V 1.6 Backend Brick (`src/backend/vulkan/CMakeLists.txt`).
# Included only when "vulkan" is listed in VELRI_BACKENDS.

set(_vk_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan")
set(_vk_kernels "${_vk_dir}/kernels")
set(_vk_gen "${VELRI_SLANG_GEN_DIR}/vulkan")
file(MAKE_DIRECTORY "${_vk_gen}")

velri_require_slangc()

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
find_program(VELRI_SPIRV_VAL NAMES spirv-val NO_CMAKE_FIND_ROOT_PATH)

set(_vk_deps
    ${VELRI_SLANG_MATH_DEPS}
    "${_vk_kernels}/vk_common.slang"
    "${_vk_kernels}/reductions.slang"
    "${_vk_kernels}/reductions_wide.slang"
    "${_vk_kernels}/norm.slang"
    "${_vk_kernels}/fused/sdpa_args.slang"
)

function(velri_compile_vk_shaders out_header spv_dir header_path spec_list abi_header)
    file(MAKE_DIRECTORY "${spv_dir}")
    set(_entries)
    set(_spvs)
    set(_reflections)
    foreach(_spec IN LISTS spec_list)
        string(REGEX REPLACE "\\|.*$" "" _src_path "${_spec}")
        string(REGEX REPLACE "^.*\\|" "" _entry "${_spec}")
        set(_spv "${spv_dir}/${_entry}.spv")
        set(_reflect_args)
        set(_reflect_output)
        if(abi_header)
            set(_reflect_output "${spv_dir}/${_entry}.json")
            set(_reflect_args -reflection-json "${_reflect_output}")
            list(APPEND _reflections "${_reflect_output}")
        endif()
        set(_slang_entry "${_entry}")
        set(_extra_caps)
        if(_entry MATCHES "^vk_prefill_nv_d(64|128|256)_(f32|f16kv)_(comp|fast)$")
            set(_nv_d "${CMAKE_MATCH_1}")
            set(_nv_kv "${CMAKE_MATCH_2}")
            set(_nv_mode "${CMAKE_MATCH_3}")
            set(_slang_entry "vk_prefill_nv_${_nv_kv}_${_nv_mode}")
            list(APPEND _extra_caps "-DVELRI_NV_D=${_nv_d}")
            if(_nv_kv STREQUAL "f16kv")
                list(APPEND _extra_caps -DVELRI_F16_KV=1)
            endif()
        elseif(_entry MATCHES "^vk_prefill_fa2_(d64|d128|d256)_comp_f16kv$")
            string(REGEX REPLACE "_comp_f16kv$" "_f32" _slang_entry "${_entry}")
            list(APPEND _extra_caps -DVELRI_F16_KV=1 -DVELRI_F16_KV_COMP=1)
        elseif(_entry MATCHES "_f16kv$")
            string(REGEX REPLACE "_f16kv$" "_f32" _slang_entry "${_entry}")
            list(APPEND _extra_caps -DVELRI_F16_KV=1)
        elseif(_entry MATCHES "_f16kv_")
            list(APPEND _extra_caps -DVELRI_F16_KV=1)
        endif()
        if(_entry STREQUAL "vk_gemm_coopmat_bf16" OR _entry STREQUAL "vk_gemm_coopmat_bf16_64" OR
           _entry STREQUAL "vk_gemm_f32x_bf16w" OR _entry STREQUAL "vk_gemm_f32x_bf16w_128" OR
           _entry STREQUAL "vk_ceiling_coopmat_bf16")
            list(APPEND _extra_caps -capability spvBFloat16KHR)
        endif()

        set(_val_cmd)
        set(_spv_comment "Slang AOT SPIR-V: ${_entry}.spv")
        if(VELRI_SPIRV_VAL)
            set(_val_cmd COMMAND "${VELRI_SPIRV_VAL}" --target-env vulkan1.3 "${_spv}")
            set(_spv_comment "Slang AOT SPIR-V + spirv-val: ${_entry}.spv")
        endif()
        add_custom_command(
            OUTPUT "${_spv}" ${_reflect_output}
            COMMAND "${VELRI_SLANGC}" "${_src_path}"
                -I "${VELRI_SLANG_MATH_DIR}" -I "${_vk_kernels}" -I "${_vk_kernels}/fused"
                -target spirv -profile spirv_1_6 -Wno-41012 -fvk-use-c-layout -O3
                ${_extra_caps} ${_reflect_args}
                -entry "${_slang_entry}" -stage compute -o "${_spv}"
            ${_val_cmd}
            DEPENDS "${_src_path}" ${_vk_deps}
            COMMENT "${_spv_comment}"
            VERBATIM
        )
        list(APPEND _entries "${_entry}")
        list(APPEND _spvs "${_spv}")
    endforeach()

    string(JOIN ";" _entry_list_arg ${_entries})
    add_custom_command(
        OUTPUT "${header_path}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_DIR=${spv_dir}"
            "-DOUTPUT_HEADER=${header_path}"
            "-DENTRY_LIST=${_entry_list_arg}"
            -P "${_vk_dir}/cmake/embed_spv.cmake"
        DEPENDS ${_spvs} "${_vk_dir}/cmake/embed_spv.cmake"
        COMMENT "Embedding SPIR-V shaders -> ${header_path}"
        VERBATIM
    )
    if(abi_header)
        add_custom_command(
            OUTPUT "${abi_header}"
            COMMAND "${CMAKE_COMMAND}" "-DINPUTS=${_reflections}" "-DOUTPUT=${abi_header}"
                -P "${_vk_dir}/cmake/vk_abi.cmake"
            DEPENDS ${_reflections} "${_vk_dir}/cmake/vk_abi.cmake"
            COMMENT "Generating Vulkan push-constant layouts from Slang reflection"
            VERBATIM
        )
    endif()
    set(${out_header} "${header_path}" PARENT_SCOPE)
endfunction()

set(VELRI_VK_PROD_SPECS
    "${_vk_kernels}/norm.slang|vk_rmsnorm_f32"
    "${_vk_kernels}/norm.slang|vk_rmsnorm_bf16"
    "${_vk_kernels}/norm.slang|vk_rmsnorm_f16"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_fused_add_rmsnorm_f32"
    "${_vk_kernels}/norm.slang|vk_layernorm_f32"
    "${_vk_kernels}/rope.slang|vk_rope_f32"
    "${_vk_kernels}/rope.slang|vk_rope_bf16"
    "${_vk_kernels}/elementwise.slang|vk_activation_silu_f32"
    "${_vk_kernels}/elementwise.slang|vk_activation_gelu_f32"
    "${_vk_kernels}/elementwise.slang|vk_activation_gelu_exact_f32"
    "${_vk_kernels}/elementwise.slang|vk_activation_relu_f32"
    "${_vk_kernels}/elementwise.slang|vk_activation_relu2_f32"
    "${_vk_kernels}/elementwise.slang|vk_activation_identity_f32"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_gated_silu_f32"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_gated_gelu_f32"
    "${_vk_kernels}/elementwise.slang|vk_vec_axpby_f32"
    "${_vk_kernels}/elementwise.slang|vk_vec_mul_f32"
    "${_vk_kernels}/elementwise.slang|vk_mask_f32"
    "${_vk_kernels}/elementwise.slang|vk_softmax_f32"
    "${_vk_kernels}/elementwise.slang|vk_fwht_f32"
    "${_vk_kernels}/ortho.slang|vk_ortho_dct_fwht_f32"
    "${_vk_kernels}/ortho.slang|vk_ortho_hadamard_strided_f32"
    "${_vk_kernels}/elementwise.slang|vk_quantize_row_f32_i8"
    "${_vk_kernels}/elementwise.slang|vk_argmax_f32"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_rms_quant"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_add_rms_quant"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_gated_silu_quant"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_prefill_rope_kv_f32"
    "${_vk_kernels}/fused/batch_fusion.slang|vk_prefill_rope_kv_f16kv"
    "${_vk_kernels}/gemv.slang|vk_gemv_f32"
    "${_vk_kernels}/fused/decode_fusion.slang|vk_rms_qkv_f32"
    "${_vk_kernels}/fused/decode_fusion.slang|vk_rms_qkv_f16kv"
    "${_vk_kernels}/fused/decode_fusion.slang|vk_rms_gated_gemv_f32"
    "${_vk_kernels}/gemv.slang|vk_gemv_f16"
    "${_vk_kernels}/gemv.slang|vk_gemv_bf16"
    "${_vk_kernels}/gemv.slang|vk_gemv_f32x_f16w"
    "${_vk_kernels}/gemv.slang|vk_gemv_f32x_bf16w"
    "${_vk_kernels}/gemv.slang|vk_gemv_w8a8"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_embed"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_premeta_rms_quant"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_qkv_f32"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_qkv_f16kv"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_gqa2_f32"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_gqa2_f16kv"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_short_f32"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_short_f16kv"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_f32"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_f16kv"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_sdpa_reduce_f32"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_gemv_res_s"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_gemv_res"
    "${_vk_kernels}/fused/w8_fast_decode.slang|vk_w8_fast_gated"
    "${_vk_kernels}/gemm_f32.slang|vk_gemm_f32"
    "${_vk_kernels}/gemm_f32.slang|vk_gemm_f32_128x256"
    "${_vk_kernels}/gemm_short.slang|vk_gemm_short_f32"
    "${_vk_kernels}/gemv.slang|vk_gemv_rows_f32"
    "${_vk_kernels}/gemm_f32.slang|vk_splitk_reduce"
    "${_vk_kernels}/gemm_f32.slang|vk_splitk_reduce_w8a8"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_f16"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_bf16"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_128_k128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_f16_64"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_f32_as_f16"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_f32x_f16w"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_f32x_f16w_128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_f32x_bf16w"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_f32x_bf16w_128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_bf16_64"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_128x64"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_64"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_64_k128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_multi"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_multi_k128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_coopmat_w8a8_multi_64_k128"
    "${_vk_kernels}/gemm_coopmat.slang|vk_gemm_short_w8a8"
    "${_vk_kernels}/gather_copy.slang|vk_embedding_f32"
    "${_vk_kernels}/gather_copy.slang|vk_embedding_f16_f32"
    "${_vk_kernels}/gather_copy.slang|vk_embedding_bf16_f32"
    "${_vk_kernels}/gather_copy.slang|vk_copy_last_row_f32"
    "${_vk_kernels}/gather_copy.slang|vk_kv_append_f32"
    "${_vk_kernels}/gather_copy.slang|vk_kv_append_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_decode_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_decode_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_prefill_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_prefill_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_flash_attention_f32"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_flash_attention_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d64_f32"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d64_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d64_comp_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d128_f32"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d128_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d128_comp_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d256_f32"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d256_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill.slang|vk_prefill_fa2_d256_comp_f16kv"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d64_f32_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d64_f32_fast"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d64_f16kv_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d64_f16kv_fast"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d128_f32_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d128_f32_fast"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d128_f16kv_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d128_f16kv_fast"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d256_f32_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d256_f32_fast"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d256_f16kv_comp"
    "${_vk_kernels}/fused/sdpa_prefill_nv.slang|vk_prefill_nv_d256_f16kv_fast"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_wide_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_wide_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_splitkv_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_splitkv_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_splitkv_reduce_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_grouped_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_paged_f32"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_attention_paged_f16kv"
    "${_vk_kernels}/fused/sdpa_decode.slang|vk_sdpa_indirect_setup"
    "${_vk_kernels}/batched_linear.slang|vk_batched_linear_nt_f32"
    "${_vk_kernels}/batched_linear.slang|vk_batched_linear_nn_f32"
    "${_vk_kernels}/batched_linear.slang|vk_bmm_seq_nt_f32"
    "${_vk_kernels}/batched_linear.slang|vk_bmm_seq_nt_f16kv"
    "${_vk_kernels}/batched_linear.slang|vk_bmm_seq_nn_f32"
    "${_vk_kernels}/batched_linear.slang|vk_bmm_seq_nn_f16kv"
)

set(VELRI_VK_ABI_HEADER "${_vk_gen}/velri_vk_abi.h")
velri_compile_vk_shaders(VELRI_VK_SHADER_HEADER
    "${_vk_gen}/spv"
    "${_vk_gen}/velri_vk_shaders.h"
    "${VELRI_VK_PROD_SPECS}" "${VELRI_VK_ABI_HEADER}"
)

if(VELRI_BUILD_BENCHMARKS)
    set(_ceil "${CMAKE_CURRENT_SOURCE_DIR}/tools/vk_ceilings.slang")
    set(VELRI_VK_CEIL_SPECS
        "${_ceil}|vk_ceiling_bw_f32x4"
        "${_ceil}|vk_ceiling_bw_read_f32x4"
        "${_ceil}|vk_ceiling_fma_f32"
        "${_ceil}|vk_ceiling_coopmat_f16"
        "${_ceil}|vk_ceiling_coopmat_bf16"
        "${_ceil}|vk_ceiling_coopmat_i8"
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
    INCLUDE_DIRECTORIES "${_vk_dir};${_vk_gen};${VELRI_VULKAN_INCLUDE_DIR}"
)
list(APPEND VELRI_BACKEND_SOURCES
    ${_vk_c_sources}
    "${VELRI_VK_SHADER_HEADER}"
    "${VELRI_VK_ABI_HEADER}"
)
set(VELRI_VK_GEN_DIR "${_vk_gen}")
set(VELRI_HAS_BACKEND_VULKAN TRUE)
