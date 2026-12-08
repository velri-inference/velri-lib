# Self-contained CPU Backend Brick (`src/backend/cpu/CMakeLists.txt`).
# Included only when "cpu" is listed in VELRI_BACKENDS.

set(_cpu_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
set(_cpu_kernels "${_cpu_dir}/kernels")

option(VELRI_CPU_MULTIVERSION "Build x86-64 AVX2 and AVX-512 multi-ISA C23 kernel variants" ON)
set(VELRI_X86_VARIANTS 0)
if(VELRI_TARGET_X86_64 AND VELRI_CPU_MULTIVERSION)
    set(VELRI_X86_VARIANTS 1)
endif()

# Portable multi-ISA C23 CPU kernels (base, AVX2, AVX-512).
set(VELRI_CPU_C_KERNEL_SRCS
    "${_cpu_kernels}/norm.c"
    "${_cpu_kernels}/rope.c"
    "${_cpu_kernels}/elementwise.c"
    "${_cpu_kernels}/batch_fusion.c"
    "${_cpu_kernels}/gather_copy.c"
    "${_cpu_kernels}/linear.c"
    "${_cpu_kernels}/batched_linear.c"
    "${_cpu_kernels}/flash_sdpa.c"
    "${_cpu_kernels}/sequence_ops.c"
)
function(velri_add_cpu_kernel_variant isa mr nr32 nr64 soft_f16)
    set(target velri_cpu_kernels_${isa})
    add_library(${target} OBJECT ${VELRI_CPU_C_KERNEL_SRCS})
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    velri_strict_target(${target})
    target_include_directories(${target} PRIVATE
        "${_cpu_dir}"
        "${_cpu_kernels}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/math"
    )
    target_compile_definitions(${target} PRIVATE
        VELRI_ISA=${isa}
        VELRI_MR=${mr}
        VELRI_NR_F32=${nr32}
        VELRI_NR_F64=${nr64}
    )
    if(soft_f16)
        target_compile_definitions(${target} PRIVATE VELRI_SOFT_F16=1)
    endif()
    set(flags ${ARGN})
    if(NOT VELRI_MSVC_FRONTEND)
        list(APPEND flags -ffp-contract=fast -fno-math-errno)
    endif()
    target_compile_options(${target} PRIVATE ${flags})
    set(VELRI_BACKEND_OBJECT_TARGETS ${VELRI_BACKEND_OBJECT_TARGETS} ${target} PARENT_SCOPE)
endfunction()

set(_velri_base_mr 3)
set(_velri_base_soft_f16 1)
if(VELRI_TARGET_AARCH64)
    set(_velri_base_mr 4)
    set(_velri_base_soft_f16 0)
endif()
velri_add_cpu_kernel_variant(base ${_velri_base_mr} 16 8 ${_velri_base_soft_f16} ${VELRI_BASE_FLAGS})
if(VELRI_X86_VARIANTS)
    if(VELRI_MSVC_FRONTEND)
        set(_avx2_cc_flags /arch:AVX2)
        set(_avx512_cc_flags /arch:AVX512 /clang:-mprefer-vector-width=512)
        set(_avx512_bf16_cc_flags /arch:AVX512 /clang:-mavx512bf16 /clang:-mprefer-vector-width=512)
    else()
        set(_avx2_cc_flags ${VELRI_BASE_FLAGS} -mavx2 -mfma -mf16c)
        set(_avx512_cc_flags ${VELRI_BASE_FLAGS} -mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512)
        set(_avx512_bf16_cc_flags ${VELRI_BASE_FLAGS} -mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16 -mfma -mf16c -mprefer-vector-width=512)
    endif()
    velri_add_cpu_kernel_variant(avx2 3 32 16 0 ${_avx2_cc_flags})
    velri_add_cpu_kernel_variant(avx512 6 64 32 0 ${_avx512_cc_flags})

    # Single-TU AVX-512 BF16 (`vdpbf16ps`) linear_bf16_f32 variant compiled from `kernels/linear.c`.
    add_library(velri_cpu_linear_avx512_bf16 OBJECT "${_cpu_kernels}/linear.c")
    set_target_properties(velri_cpu_linear_avx512_bf16 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    velri_strict_target(velri_cpu_linear_avx512_bf16)
    target_include_directories(velri_cpu_linear_avx512_bf16 PRIVATE
        "${_cpu_dir}"
        "${_cpu_kernels}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/math"
    )
    target_compile_definitions(velri_cpu_linear_avx512_bf16 PRIVATE
        VELRI_ISA=avx512_bf16
        VELRI_MR=6
        VELRI_NR_F32=64
        VELRI_NR_F64=32
        VELRI_CPU_ONLY_BF16_DP=1
    )
    if(NOT VELRI_MSVC_FRONTEND)
        list(APPEND _avx512_bf16_cc_flags -ffp-contract=fast -fno-math-errno)
    endif()
    target_compile_options(velri_cpu_linear_avx512_bf16 PRIVATE ${_avx512_bf16_cc_flags})
    list(APPEND VELRI_BACKEND_OBJECT_TARGETS velri_cpu_linear_avx512_bf16)
endif()

set(_cpu_c_sources
    "${_cpu_dir}/cpu_caps.c"
    "${_cpu_dir}/pool.c"
    "${_cpu_dir}/device.c"
    "${_cpu_dir}/memory.c"
    "${_cpu_dir}/pipeline.c"
    "${_cpu_dir}/lowering.c"
    "${_cpu_dir}/dispatch.c"
)
set_source_files_properties(${_cpu_c_sources} PROPERTIES INCLUDE_DIRECTORIES "${_cpu_dir};${_cpu_dir}/include")
list(APPEND VELRI_BACKEND_SOURCES ${_cpu_c_sources})
list(APPEND VELRI_BACKEND_PUBLIC_INCLUDES "${_cpu_dir}/include")
install(DIRECTORY "${_cpu_dir}/include/velri_lib" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
list(APPEND VELRI_BACKEND_DEFS
    VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS}
)
list(APPEND VELRI_BACKEND_TEST_DEFS
    VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS}
)

# Canonical CPU W8A8 panel engine (portable, AVX2, AVX-512 VNNI).
function(velri_add_w8a8_variant variant)
    set(target velri_w8a8_${variant})
    add_library(${target} OBJECT "${_cpu_dir}/w8a8.c")
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    velri_strict_target(${target})
    target_compile_definitions(${target} PRIVATE
        VELRI_W8A8_VARIANT=${target}
        VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS})
    set(flags ${ARGN})
    if(VELRI_MSVC_FRONTEND)
        list(TRANSFORM flags PREPEND "/clang:")
    else()
        list(APPEND flags -ffp-contract=off)
    endif()
    target_compile_options(${target} PRIVATE ${VELRI_BASE_FLAGS} ${flags})
    set(VELRI_BACKEND_OBJECT_TARGETS ${VELRI_BACKEND_OBJECT_TARGETS} ${target} PARENT_SCOPE)
endfunction()
velri_add_w8a8_variant(portable)
if(VELRI_X86_VARIANTS)
    velri_add_w8a8_variant(avx2 -mavx2)
    velri_add_w8a8_variant(vnni -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mprefer-vector-width=512)
    target_compile_definitions(velri_w8a8_vnni PRIVATE VELRI_W8A8_USE_VNNI=1)
endif()

function(velri_backend_cpu_register_targets)
    if(VELRI_LIB_BUILD_TESTS)
        add_executable(test_cpu_pool "${CMAKE_CURRENT_SOURCE_DIR}/tests/backend/test_cpu_pool.c")
        target_include_directories(test_cpu_pool PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
        target_compile_options(test_cpu_pool PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(test_cpu_pool)
        target_link_libraries(test_cpu_pool PRIVATE velri)
        add_test(NAME cpu_pool COMMAND test_cpu_pool)
    endif()
    if(VELRI_BUILD_BENCHMARKS)
        add_executable(bench_cpu "${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_cpu.c")
        target_include_directories(bench_cpu PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
        target_compile_definitions(bench_cpu PRIVATE VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS})
        target_compile_options(bench_cpu PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_cpu)
        target_link_libraries(bench_cpu PRIVATE velri velri_typed_reference)
    endif()
endfunction()
