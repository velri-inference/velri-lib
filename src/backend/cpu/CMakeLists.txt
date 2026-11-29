# Self-contained CPU Backend Brick (`src/backend/cpu/CMakeLists.txt`).
# Included only when "cpu" is listed in VELRI_BACKENDS.

set(_cpu_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu")
set(_cpu_kernels "${_cpu_dir}/kernels")
set(_cpu_gen "${VELRI_SLANG_GEN_DIR}/cpu")
file(MAKE_DIRECTORY "${_cpu_gen}")

velri_require_slangc()

set(_cpu_deps
    "${_cpu_dir}/w8a8_layout.h"
    ${VELRI_SLANG_MATH_DEPS}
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
                    -O3 -ffast-math -fno-math-errno -Wno-override-module -Qunused-arguments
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
                -O3 -ffast-math -fno-math-errno -Wno-override-module -Qunused-arguments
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

function(velri_probe_slang_dot result cc input)
    set(${result} FALSE PARENT_SCOPE)
    get_filename_component(_dir "${input}" DIRECTORY)
    get_filename_component(_stem "${input}" NAME_WE)
    set(_obj "${_dir}/${_stem}.o")
    file(REMOVE "${_obj}" "${_dir}/${_stem}.s")
    execute_process(COMMAND "${cc}" ${ARGN} -save-temps=obj -c "${input}" -o "${_obj}"
        WORKING_DIRECTORY "${_dir}" RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if(NOT _rc EQUAL 0 OR NOT EXISTS "${_dir}/${_stem}.s")
        return()
    endif()
    file(STRINGS "${_dir}/${_stem}.s" _dot REGEX "vpdpbusd[ \t].*zmm" LIMIT_COUNT 1)
    if(_dot)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        try_compile(_links "${_dir}/link-${_stem}" "${_dir}/main.c" LINK_LIBRARIES "${_obj}")
        set(${result} ${_links} PARENT_SCOPE)
    endif()
endfunction()

function(velri_add_slang_cpu_dot)
    set(_probe "${_cpu_gen}/probe/dot")
    file(MAKE_DIRECTORY "${_probe}")
    file(WRITE "${_probe}/dot.slang" [=[
[DllExport] export __extern_cpp uint velri_probe_dot(Ptr<uint8_t, Access.Read> x,
    Ptr<int8_t, Access.Read> w, uint k) {
    uint sum = 0;
    for (uint i = 0; i < k; ++i) sum += uint(int(x[i]) * int(w[i]));
    return sum;
}
]=])
    file(WRITE "${_probe}/main.c" [=[
#include <stdint.h>
extern uint32_t velri_probe_dot(const uint8_t *, const int8_t *, uint32_t);
int main(void) { return (int)velri_probe_dot(0, 0, 0); }
]=])
    set(_flags -O3 -fPIC ${_avx512_cc_flags} -mavx512vnni)
    set(_source "${_cpu_kernels}/w8a8_dot.slang")
    set(_base "${_cpu_gen}/slang_cpu_dot")
    set(_deps "${_source}" "${VELRI_SLANG_MATH_DIR}/epilogue.slang" "${_cpu_kernels}/cpu_flags.slang" "${VELRI_SLANGC}")

    set(_clang_name clang)
    if(CMAKE_C_COMPILER_ID STREQUAL "Clang")
        set(_clang_name "${CMAKE_C_COMPILER}")
    endif()
    set(VELRI_SLANG_DOT_CLANG "${_clang_name}" CACHE STRING "Native Clang name or path for Slang W8A8 LLVM IR")
    find_program(_dot_clang NAMES "${VELRI_SLANG_DOT_CLANG}" NO_CACHE)
    if(_dot_clang)
        set(_llvm_flags ${_flags} -Wno-override-module -mllvm -force-vector-width=64
            -mllvm -enable-epilogue-vectorization -mllvm -epilogue-vectorization-force-VF=8)
        execute_process(COMMAND "${VELRI_SLANGC}" "${_probe}/dot.slang" -target llvm-ir -O0
            -o "${_probe}/raw.ll" RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
        if(_rc EQUAL 0)
            execute_process(COMMAND "${CMAKE_COMMAND}" "-DINPUT_LL=${_probe}/raw.ll"
                "-DOUTPUT_LL=${_probe}/llvm-dot.ll" -P "${_strip_ll}"
                RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
        endif()
        if(_rc EQUAL 0)
            velri_probe_slang_dot(_llvm "${_dot_clang}" "${_probe}/llvm-dot.ll" ${_llvm_flags})
        endif()
    endif()

    if(_llvm)
        add_custom_command(OUTPUT "${_base}.o" BYPRODUCTS "${_base}.raw.ll" "${_base}.ll"
            COMMAND "${VELRI_SLANGC}" "${_source}" -target llvm-ir -O0
                -I "${VELRI_SLANG_MATH_DIR}" -I "${_cpu_kernels}" -o "${_base}.raw.ll"
            COMMAND "${CMAKE_COMMAND}" "-DINPUT_LL=${_base}.raw.ll" "-DOUTPUT_LL=${_base}.ll" -P "${_strip_ll}"
            COMMAND "${_dot_clang}" ${_llvm_flags} -c "${_base}.ll" -o "${_base}.o"
            DEPENDS ${_deps} "${_strip_ll}" "${_dot_clang}" VERBATIM
            COMMENT "Slang AOT CPU (W8A8 byte dot, LLVM IR -> Clang)")
        message(STATUS "Velri-lib CPU brick Slang W8A8 dot: LLVM IR -> ${_dot_clang}")
    else()
        set(_gxx_names g++ g++-16 g++-15 g++-14)
        if(DEFINED VELRI_SLANG_GXX)
            set(_gxx_names "${VELRI_SLANG_GXX}")
        endif()
        find_program(_dot_gxx NAMES ${_gxx_names} NO_CACHE)
        if(NOT _dot_gxx)
            return()
        endif()
        list(APPEND _flags -std=c++17 -fno-exceptions -fno-rtti -fno-strict-aliasing)
        execute_process(COMMAND "${VELRI_SLANGC}" "${_probe}/dot.slang" -target cpp -O3
            -o "${_probe}/dot.cpp" RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
        if(_rc EQUAL 0)
            velri_probe_slang_dot(_gxx "${_dot_gxx}" "${_probe}/dot.cpp" ${_flags})
        endif()
        if(NOT _gxx)
            return()
        endif()
        add_custom_command(OUTPUT "${_base}.cpp"
            COMMAND "${VELRI_SLANGC}" "${_source}" -target cpp -O3
                -I "${VELRI_SLANG_MATH_DIR}" -I "${_cpu_kernels}" -o "${_base}.cpp"
            DEPENDS ${_deps} VERBATIM COMMENT "Slang AOT CPU (W8A8 byte dot -> C++)")
        add_custom_command(OUTPUT "${_base}.o"
            COMMAND "${_dot_gxx}" ${_flags} -MD -MF "${_base}.o.d" -c "${_base}.cpp" -o "${_base}.o"
            DEPENDS "${_base}.cpp" "${_dot_gxx}" DEPFILE "${_base}.o.d"
            VERBATIM COMMENT "Slang AOT CPU (W8A8 byte dot, G++)")
        message(STATUS "Velri-lib CPU brick Slang W8A8 dot: C++ -> ${_dot_gxx}")
    endif()
    set_source_files_properties("${_base}.o" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set(VELRI_SLANG_CPU_OBJS ${VELRI_SLANG_CPU_OBJS} "${_base}.o" PARENT_SCOPE)
    set(VELRI_HAS_SLANG_CPU_DOT 1 PARENT_SCOPE)
endfunction()

set(VELRI_HAS_SLANG_CPU_DOT 0)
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
    if(VELRI_SLANG_CPU_DOT AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING
       AND NOT CMAKE_SYSROOT AND NOT CMAKE_C_COMPILER_TARGET AND NOT VELRI_SLANG_TARGET_TRIPLE
       AND NOT _velri_raw_c_flags MATCHES "(^| )(-target |--target=|--sysroot=)")
        velri_add_slang_cpu_dot()
    endif()
endif()

set(_cpu_c_sources
    "${_cpu_dir}/cpu_caps.c"
    "${_cpu_dir}/device.c"
    "${_cpu_dir}/memory.c"
    "${_cpu_dir}/pipeline.c"
    "${_cpu_dir}/lowering.c"
    "${_cpu_dir}/ortho.c"
    "${_cpu_dir}/dispatch.c"
)
set_source_files_properties(${_cpu_c_sources} PROPERTIES INCLUDE_DIRECTORIES "${_cpu_dir}")
list(APPEND VELRI_BACKEND_SOURCES ${_cpu_c_sources} ${VELRI_SLANG_CPU_OBJS})
list(APPEND VELRI_BACKEND_DEFS
    VELRI_C23_W8A8=$<BOOL:${VELRI_C23_W8A8}>
    VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS}
    VELRI_HAS_SLANG_CPU_DOT=${VELRI_HAS_SLANG_CPU_DOT}
)

if(VELRI_C23_W8A8)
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
endif()

set(VELRI_HAS_BACKEND_CPU TRUE)
