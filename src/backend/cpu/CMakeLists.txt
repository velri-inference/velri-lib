# Self-contained CPU Backend Brick (`src/backend/cpu/CMakeLists.txt`).
# Included only when "cpu" is listed in VELRI_BACKENDS.

set(_cpu_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
set(_cpu_kernels "${_cpu_dir}/kernels")
set(_cpu_gen "${VELRI_SLANG_GEN_DIR}/cpu")
file(MAKE_DIRECTORY "${_cpu_gen}")

option(VELRI_CPU_MULTIVERSION "Build x86-64 AVX2 and AVX-512 AOT variants from the single Slang source" ON)
set(VELRI_X86_VARIANTS 0)
if(VELRI_TARGET_X86_64 AND VELRI_CPU_MULTIVERSION)
    set(VELRI_X86_VARIANTS 1)
endif()

velri_require_slangc()

set(_cpu_deps
    ${VELRI_SLANG_MATH_DEPS}
    "${_cpu_dir}/cpu_constants.h"
    "${_cpu_kernels}/cpu_flags.slang"
    "${_cpu_kernels}/norm.slang"
    "${_cpu_kernels}/rope.slang"
    "${_cpu_kernels}/elementwise.slang"
    "${_cpu_kernels}/linear.slang"
    "${_cpu_kernels}/gather_copy.slang"
    "${_cpu_kernels}/batched_linear.slang"
    "${_cpu_kernels}/fused/batch_fusion.slang"
    "${_cpu_kernels}/fused/flash_sdpa.slang"
)

set(_velri_obj_ext "${CMAKE_C_OUTPUT_EXTENSION}")
if(NOT _velri_obj_ext)
    if(WIN32)
        set(_velri_obj_ext ".obj")
    else()
        set(_velri_obj_ext ".o")
    endif()
endif()

set(_velri_clang_target_flags)
if(CMAKE_C_COMPILER_TARGET)
    list(APPEND _velri_clang_target_flags "--target=${CMAKE_C_COMPILER_TARGET}")
endif()
if(CMAKE_SYSROOT)
    list(APPEND _velri_clang_target_flags "--sysroot=${CMAKE_SYSROOT}")
endif()
if(NOT WIN32)
    list(APPEND _velri_clang_target_flags -fPIC)
endif()
set(_velri_raw_c_flags "${CMAKE_C_FLAGS}")
separate_arguments(_velri_c_flag_list NATIVE_COMMAND "${_velri_raw_c_flags}")
set(_velri_next_is_target OFF)
foreach(_f IN LISTS _velri_c_flag_list)
    if(_velri_next_is_target)
        list(APPEND _velri_clang_target_flags "${_f}")
        set(_velri_next_is_target OFF)
    elseif(_f STREQUAL "-target")
        list(APPEND _velri_clang_target_flags "${_f}")
        set(_velri_next_is_target ON)
    elseif(_f MATCHES "^(--target=|--sysroot=|-mabi=|-mfpu=|-mfloat-abi=)")
        list(APPEND _velri_clang_target_flags "${_f}")
    elseif(NOT VELRI_X86_VARIANTS AND _f MATCHES "^(-march=|-mcpu=|-mtune=)")
        list(APPEND _velri_clang_target_flags "${_f}")
    endif()
endforeach()

set(VELRI_SLANG_CPU_MODE "AUTO" CACHE STRING
    "Slang CPU AOT lowering mode: AUTO (LLVM_IR for compatible Clang, OBJECT for GCC/older Clang), LLVM_IR, or OBJECT")
set_property(CACHE VELRI_SLANG_CPU_MODE PROPERTY STRINGS AUTO LLVM_IR OBJECT)

set(_strip_ll "${_cpu_dir}/cmake/strip_ll_target.cmake")
set(_velri_use_llvm_ir OFF)
if(VELRI_SLANG_CPU_MODE STREQUAL "LLVM_IR" OR
   (VELRI_SLANG_CPU_MODE STREQUAL "AUTO" AND CMAKE_C_COMPILER_ID MATCHES "Clang"))
    set(_probe_dir "${_cpu_gen}/probe")
    file(MAKE_DIRECTORY "${_probe_dir}")
    file(WRITE "${_probe_dir}/probe.slang"
        "[DllExport] export __extern_cpp float velri_probe(float a, float b) { return a * b + 1.0f; }\n")
    execute_process(
        COMMAND "${VELRI_SLANGC}" "${_probe_dir}/probe.slang"
            -target llvm-ir -O0 -fp-mode fast -o "${_probe_dir}/probe.ll"
        RESULT_VARIABLE _probe_slang_rc
        OUTPUT_QUIET ERROR_QUIET
    )
    set(_probe_clang_rc 1)
    if(_probe_slang_rc EQUAL 0)
        execute_process(
            COMMAND "${CMAKE_COMMAND}"
                "-DINPUT_LL=${_probe_dir}/probe.ll"
                "-DOUTPUT_LL=${_probe_dir}/probe_clean.ll"
                -P "${_strip_ll}"
            RESULT_VARIABLE _probe_strip_rc
        )
        if(_probe_strip_rc EQUAL 0)
            if(VELRI_MSVC_FRONTEND)
                set(_probe_cmd "${CMAKE_C_COMPILER}" ${_velri_clang_target_flags}
                    /O2 /fp:fast -Wno-override-module -Qunused-arguments
                    /c "${_probe_dir}/probe_clean.ll" "/Fo${_probe_dir}/probe${_velri_obj_ext}")
            else()
                set(_probe_cmd "${CMAKE_C_COMPILER}" ${_velri_clang_target_flags}
                    -O3 -ffast-math -fno-finite-math-only -fno-math-errno -Wno-override-module -Qunused-arguments
                    -c "${_probe_dir}/probe_clean.ll" -o "${_probe_dir}/probe${_velri_obj_ext}")
            endif()
            execute_process(
                COMMAND ${_probe_cmd}
                RESULT_VARIABLE _probe_clang_rc
                OUTPUT_QUIET ERROR_VARIABLE _probe_clang_err
            )
        endif()
    endif()
    if(_probe_clang_rc EQUAL 0)
        set(_velri_use_llvm_ir ON)
    elseif(VELRI_SLANG_CPU_MODE STREQUAL "LLVM_IR")
        message(FATAL_ERROR
            "VELRI_SLANG_CPU_MODE=LLVM_IR failed probe with ${CMAKE_C_COMPILER}:\n${_probe_clang_err}")
    endif()
endif()

if(_velri_use_llvm_ir)
    message(STATUS "Velri-lib CPU brick Slang AOT: target-neutral LLVM IR -> ${CMAKE_C_COMPILER}")
else()
    set(VELRI_SLANG_TARGET_TRIPLE "" CACHE STRING
        "Explicit LLVM target triple for slangc OBJECT mode (auto-detected when empty)")
    set(_velri_triple "${VELRI_SLANG_TARGET_TRIPLE}")
    if(NOT _velri_triple)
        if(WIN32)
            if(VELRI_TARGET_AARCH64)
                set(_velri_arch "aarch64")
            else()
                set(_velri_arch "x86_64")
            endif()
            if(VELRI_WINDOWS_MSVC_ABI)
                set(_velri_triple "${_velri_arch}-pc-windows-msvc")
            else()
                set(_velri_triple "${_velri_arch}-w64-windows-gnu")
            endif()
        elseif(CMAKE_C_COMPILER_TARGET)
            set(_velri_triple "${CMAKE_C_COMPILER_TARGET}")
        else()
            execute_process(
                COMMAND "${CMAKE_C_COMPILER}" -dumpmachine
                OUTPUT_VARIABLE _velri_dumpmachine
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE _velri_dm_rc
            )
            if(_velri_dm_rc EQUAL 0 AND _velri_dumpmachine)
                set(_velri_triple "${_velri_dumpmachine}")
            elseif(VELRI_TARGET_AARCH64)
                set(_velri_triple "aarch64-linux-gnu")
            else()
                set(_velri_triple "x86_64-linux-gnu")
            endif()
        endif()
    endif()
    if(_velri_triple MATCHES "^([^-]+)-.*mingw32")
        set(_velri_triple "${CMAKE_MATCH_1}-w64-windows-gnu")
    endif()
    message(STATUS "Velri-lib CPU brick Slang AOT: slangc host-object-code (${_velri_triple})")
endif()

set(VELRI_SLANG_CPU_ENTRY "${_cpu_kernels}/entry_cpu.slang")
set(VELRI_SLANG_CPU_OBJS)

function(velri_add_slang_cpu_variant isa mr nr_f32 nr_f64 llvm_features clang_isa_flags)
    set(_obj "${_cpu_gen}/slang_cpu_${isa}${_velri_obj_ext}")
    set(_slang_cmd "${VELRI_SLANGC}" "${VELRI_SLANG_CPU_ENTRY}"
        -I "${VELRI_SLANG_MATH_DIR}" -I "${_cpu_kernels}" -I "${_cpu_kernels}/fused" -I "${_cpu_dir}"
        -fp-mode fast -DVELRI_ISA=${isa} -DVELRI_MR=${mr}
        -DVELRI_NR_F32=${nr_f32} -DVELRI_NR_F64=${nr_f64} ${ARGN})

    if(_velri_use_llvm_ir)
        set(_raw_ll "${_cpu_gen}/slang_cpu_${isa}.raw.ll")
        set(_clean_ll "${_cpu_gen}/slang_cpu_${isa}.ll")
        list(APPEND _slang_cmd -target llvm-ir -O0 -o "${_raw_ll}")
        if(VELRI_MSVC_FRONTEND)
            set(_cc_cmd "${CMAKE_C_COMPILER}" ${_velri_clang_target_flags} ${clang_isa_flags}
                /O2 /fp:fast -Wno-override-module -Qunused-arguments
                /c "${_clean_ll}" "/Fo${_obj}")
        else()
            set(_cc_cmd "${CMAKE_C_COMPILER}" ${_velri_clang_target_flags} ${clang_isa_flags}
                -O3 -ffast-math -fno-finite-math-only -fno-math-errno -Wno-override-module -Qunused-arguments
                -c "${_clean_ll}" -o "${_obj}")
        endif()
        add_custom_command(
            OUTPUT "${_obj}"
            COMMAND ${_slang_cmd}
            COMMAND "${CMAKE_COMMAND}" "-DINPUT_LL=${_raw_ll}" "-DOUTPUT_LL=${_clean_ll}" -P "${_strip_ll}"
            COMMAND ${_cc_cmd}
            DEPENDS "${VELRI_SLANG_CPU_ENTRY}" ${_cpu_deps} "${_strip_ll}"
            COMMENT "Slang AOT CPU (${isa}, LLVM IR -> Clang): slang_cpu_${isa}${_velri_obj_ext}"
            VERBATIM
        )
    else()
        list(APPEND _slang_cmd -target host-object-code -O3 -llvm-target-triple "${_velri_triple}")
        if(llvm_features)
            list(APPEND _slang_cmd -llvm-features "${llvm_features}")
        endif()
        list(APPEND _slang_cmd -o "${_obj}")
        add_custom_command(
            OUTPUT "${_obj}"
            COMMAND ${_slang_cmd}
            DEPENDS "${VELRI_SLANG_CPU_ENTRY}" ${_cpu_deps}
            COMMENT "Slang AOT CPU (${isa}, ${_velri_triple}): slang_cpu_${isa}${_velri_obj_ext}"
            VERBATIM
        )
    endif()

    set_source_files_properties("${_obj}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(VELRI_SLANG_CPU_OBJS ${VELRI_SLANG_CPU_OBJS} "${_obj}" PARENT_SCOPE)
endfunction()

set(_velri_base_mr 3)
set(_velri_base_defs "-DVELRI_SOFT_F16=1")
if(VELRI_TARGET_AARCH64)
    set(_velri_base_mr 4)
    set(_velri_base_defs "")
endif()
velri_add_slang_cpu_variant(base ${_velri_base_mr} 16 8 "" "${VELRI_BASE_FLAGS}" ${_velri_base_defs})

if(VELRI_X86_VARIANTS)
    if(VELRI_MSVC_FRONTEND)
        set(_avx2_cc_flags /arch:AVX2)
        set(_avx512_cc_flags /arch:AVX512 /clang:-mprefer-vector-width=512)
    else()
        set(_avx2_cc_flags ${VELRI_BASE_FLAGS} -mavx2 -mfma -mf16c)
        set(_avx512_cc_flags ${VELRI_BASE_FLAGS} -mavx2 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c -mprefer-vector-width=512)
    endif()
    velri_add_slang_cpu_variant(avx2 3 32 16 "+avx2,+fma,+f16c" "${_avx2_cc_flags}")
    velri_add_slang_cpu_variant(avx512 6 64 32 "+avx2,+avx512f,+avx512bw,+avx512dq,+avx512vl,+fma,+f16c" "${_avx512_cc_flags}")
endif()

set(_cpu_c_sources
    "${_cpu_dir}/cpu_caps.c"
    "${_cpu_dir}/pool.c"
    "${_cpu_dir}/device.c"
    "${_cpu_dir}/memory.c"
    "${_cpu_dir}/pipeline.c"
    "${_cpu_dir}/lowering.c"
    "${_cpu_dir}/ortho.c"
    "${_cpu_dir}/dispatch.c"
)
set_source_files_properties(${_cpu_c_sources} PROPERTIES INCLUDE_DIRECTORIES "${_cpu_dir};${_cpu_dir}/include")
list(APPEND VELRI_BACKEND_SOURCES ${_cpu_c_sources} ${VELRI_SLANG_CPU_OBJS})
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
        add_executable(bench_slang_cpu "${CMAKE_CURRENT_SOURCE_DIR}/tools/bench_slang_cpu.c")
        target_include_directories(bench_slang_cpu PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
        target_compile_definitions(bench_slang_cpu PRIVATE VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS})
        target_compile_options(bench_slang_cpu PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_slang_cpu)
        target_link_libraries(bench_slang_cpu PRIVATE velri velri_typed_reference)
    endif()
endfunction()
