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
velri_find_spirv_val()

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
                ${VELRI_SPIRV_SLANGC_FLAGS}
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
            -P "${VELRI_EMBED_SPV_SCRIPT}"
        DEPENDS ${_spvs} "${VELRI_EMBED_SPV_SCRIPT}"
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

macro(velri_vk_add_specs list_var src)
    foreach(_e IN ITEMS ${ARGN})
        list(APPEND ${list_var} "${src}|${_e}")
    endforeach()
endmacro()

set(VELRI_VK_PROD_SPECS)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/norm.slang"
    vk_rmsnorm_f32 vk_rmsnorm_bf16 vk_rmsnorm_f16 vk_layernorm_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/rope.slang"
    vk_rope_f32 vk_rope_bf16)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/elementwise.slang"
    vk_activation_silu_f32 vk_activation_gelu_f32 vk_activation_gelu_exact_f32
    vk_activation_relu_f32 vk_activation_relu2_f32 vk_activation_identity_f32
    vk_vec_axpby_f32 vk_vec_mul_f32 vk_mask_f32 vk_softmax_f32 vk_fwht_f32
    vk_quantize_row_f32_i8 vk_argmax_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/ortho.slang"
    vk_ortho_dct_fwht_f32 vk_ortho_hadamard_strided_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/batch_fusion.slang"
    vk_fused_add_rmsnorm_f32 vk_gated_silu_f32 vk_gated_gelu_f32
    vk_rms_quant vk_add_rms_quant vk_gated_silu_quant
    vk_prefill_rope_kv_f32 vk_prefill_rope_kv_f16kv)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/gemv.slang"
    vk_gemv_f32 vk_gemv_f16 vk_gemv_bf16 vk_gemv_f32x_f16w vk_gemv_f32x_bf16w
    vk_gemv_w8a8 vk_gemv_rows_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/decode_fusion.slang"
    vk_rms_qkv_f32 vk_rms_qkv_f16kv vk_rms_gated_gemv_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/w8_fast_decode.slang"
    vk_w8_fast_embed vk_w8_fast_premeta_rms_quant vk_w8_fast_qkv_f32 vk_w8_fast_qkv_f16kv
    vk_w8_fast_sdpa_gqa2_f32 vk_w8_fast_sdpa_gqa2_f16kv
    vk_w8_fast_sdpa_short_f32 vk_w8_fast_sdpa_short_f16kv
    vk_w8_fast_sdpa_f32 vk_w8_fast_sdpa_f16kv vk_w8_fast_sdpa_reduce_f32
    vk_w8_fast_gemv_res_s vk_w8_fast_gemv_res vk_w8_fast_gated)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/gemm_f32.slang"
    vk_gemm_f32 vk_gemm_f32_128x256 vk_splitk_reduce vk_splitk_reduce_w8a8)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/gemm_short.slang"
    vk_gemm_short_f32)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/gemm_coopmat.slang"
    vk_gemm_coopmat_f16 vk_gemm_coopmat_bf16 vk_gemm_coopmat_w8a8
    vk_gemm_coopmat_w8a8_128_k128 vk_gemm_coopmat_f16_64 vk_gemm_f32_as_f16
    vk_gemm_f32x_f16w vk_gemm_f32x_f16w_128 vk_gemm_f32x_bf16w vk_gemm_f32x_bf16w_128
    vk_gemm_coopmat_bf16_64 vk_gemm_coopmat_w8a8_128x64 vk_gemm_coopmat_w8a8_64
    vk_gemm_coopmat_w8a8_64_k128 vk_gemm_coopmat_w8a8_multi
    vk_gemm_coopmat_w8a8_multi_k128 vk_gemm_coopmat_w8a8_multi_64_k128 vk_gemm_short_w8a8)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/gather_copy.slang"
    vk_embedding_f32 vk_embedding_f16_f32 vk_embedding_bf16_f32
    vk_copy_last_row_f32 vk_kv_append_f32 vk_kv_append_f16kv)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/sdpa_decode.slang"
    vk_attention_decode_f32 vk_attention_decode_f16kv
    vk_attention_prefill_f32 vk_attention_prefill_f16kv
    vk_attention_wide_f32 vk_attention_wide_f16kv
    vk_attention_splitkv_f32 vk_attention_splitkv_f16kv vk_attention_splitkv_reduce_f32
    vk_attention_grouped_f16kv vk_attention_paged_f32 vk_attention_paged_f16kv
    vk_sdpa_indirect_setup)
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/sdpa_prefill.slang"
    vk_flash_attention_f32 vk_flash_attention_f16kv)
foreach(_d 64 128 256)
    velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/sdpa_prefill.slang"
        vk_prefill_fa2_d${_d}_f32 vk_prefill_fa2_d${_d}_f16kv vk_prefill_fa2_d${_d}_comp_f16kv)
    velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/fused/sdpa_prefill_nv.slang"
        vk_prefill_nv_d${_d}_f32_comp vk_prefill_nv_d${_d}_f32_fast
        vk_prefill_nv_d${_d}_f16kv_comp vk_prefill_nv_d${_d}_f16kv_fast)
endforeach()
velri_vk_add_specs(VELRI_VK_PROD_SPECS "${_vk_kernels}/batched_linear.slang"
    vk_batched_linear_nt_f32 vk_batched_linear_nn_f32
    vk_bmm_seq_nt_f32 vk_bmm_seq_nt_f16kv vk_bmm_seq_nn_f32 vk_bmm_seq_nn_f16kv)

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
    INCLUDE_DIRECTORIES "${_vk_dir};${_vk_dir}/include;${_vk_gen};${VELRI_VULKAN_INCLUDE_DIR}"
)
list(APPEND VELRI_BACKEND_SOURCES
    ${_vk_c_sources}
    "${VELRI_VK_SHADER_HEADER}"
    "${VELRI_VK_ABI_HEADER}"
)
list(APPEND VELRI_BACKEND_PUBLIC_INCLUDES "${_vk_dir}/include")
install(DIRECTORY "${_vk_dir}/include/velri_lib" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(VELRI_VK_GEN_DIR "${_vk_gen}")

function(velri_backend_vulkan_register_targets)
    if(VELRI_LIB_BUILD_TESTS)
        add_executable(test_vulkan_splitkv
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/test_vulkan_splitkv.c"
            "${VELRI_VK_ABI_HEADER}")
        target_include_directories(test_vulkan_splitkv PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/vulkan"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}")
        target_compile_options(test_vulkan_splitkv PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(test_vulkan_splitkv)
        target_link_libraries(test_vulkan_splitkv PRIVATE velri)
        add_test(NAME vulkan_splitkv COMMAND test_vulkan_splitkv)
    endif()
    if(VELRI_BUILD_BENCHMARKS)
        add_executable(bench_vulkan "${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_vulkan.c"
            "${VELRI_VK_CEILING_HEADER}")
        target_include_directories(bench_vulkan PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}"
        )
        target_compile_options(bench_vulkan PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_vulkan)
        target_link_libraries(bench_vulkan PRIVATE velri velri_typed_reference)
    endif()
endfunction()
