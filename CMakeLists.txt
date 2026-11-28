cmake_minimum_required(VERSION 3.21)
project(VelriLib VERSION 0.7.0 LANGUAGES C)
include(GNUInstallDirs)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(VELRI_LIB_TESTS_DEFAULT ON)
else()
    set(VELRI_LIB_TESTS_DEFAULT OFF)
endif()
option(VELRI_LIB_BUILD_TESTS "Build Velri-lib's correctness and contract test suites" ${VELRI_LIB_TESTS_DEFAULT})
option(VELRI_BUILD_BENCHMARKS "Build CPU and Vulkan roofline benchmark tools" OFF)
option(VELRI_CPU_MULTIVERSION "Build x86-64 AVX2 and AVX-512 AOT variants from the single Slang source" ON)
option(VELRI_SLANG_CPU_DOT "Probe native compilers for Slang W8A8 byte-dot kernels on Linux x86-64" ON)
option(VELRI_C23_W8A8 "Use the temporary C23 CPU W8A8 panel kernel" ON)
option(VELRI_SANITIZE "Enable address and undefined-behavior sanitizers" OFF)
option(VELRI_ENABLE_VULKAN "Convenience toggle adding 'vulkan' to default VELRI_BACKENDS" OFF)

# Modular Lego backend list: supports "", "cpu", "vulkan", "cpu;vulkan", or any future brick under src/backend/<name>/
if(NOT DEFINED VELRI_BACKENDS)
    set(_default_backends "cpu")
    if(VELRI_ENABLE_VULKAN)
        list(APPEND _default_backends "vulkan")
    endif()
    set(VELRI_BACKENDS "${_default_backends}" CACHE STRING
        "Semicolon-separated list of backend bricks under src/backend/<name>/ (may be empty)")
endif()

if(VELRI_LIB_BUILD_TESTS)
    enable_testing()
endif()

if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "Velri-lib requires Clang (including clang-cl) or GCC with C23 support")
endif()

set(VELRI_MSVC_FRONTEND OFF)
if(MSVC OR CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(VELRI_MSVC_FRONTEND ON)
endif()
set(VELRI_WINDOWS_MSVC_ABI OFF)
if(WIN32 AND (MSVC OR CMAKE_C_SIMULATE_ID STREQUAL "MSVC"))
    set(VELRI_WINDOWS_MSVC_ABI ON)
endif()

include(CheckCCompilerFlag)
include(CheckCSourceCompiles)
if(VELRI_MSVC_FRONTEND)
    check_c_compiler_flag("/std:clatest" VELRI_HAS_C23_FLAG)
    if(NOT VELRI_HAS_C23_FLAG)
        message(FATAL_ERROR "Velri-lib requires C23 mode (/std:clatest); use Clang 18+ (clang-cl)")
    endif()
else()
    check_c_compiler_flag("-std=c23" VELRI_HAS_C23_FLAG)
    if(NOT VELRI_HAS_C23_FLAG)
        message(FATAL_ERROR "Velri-lib requires C23 mode; use Clang 18+ or GCC 14+")
    endif()
endif()

set(VELRI_X86_VARIANTS 0)
set(VELRI_BASE_FLAGS)
check_c_source_compiles("
#if !defined(__x86_64__) && !defined(_M_X64)
#error Not an x86-64 compiler target
#endif
int main(void) { return 0; }
" VELRI_TARGET_X86_64)
check_c_source_compiles("
#if !defined(__aarch64__) && !defined(_M_ARM64)
#error Not an AArch64 compiler target
#endif
int main(void) { return 0; }
" VELRI_TARGET_AARCH64)

if(VELRI_TARGET_X86_64)
    if(NOT VELRI_MSVC_FRONTEND AND NOT ANDROID)
        set(VELRI_BASE_FLAGS -march=x86-64)
    endif()
    if(VELRI_CPU_MULTIVERSION)
        set(VELRI_X86_VARIANTS 1)
    endif()
endif()

function(velri_strict_target target)
    if(VELRI_MSVC_FRONTEND)
        target_compile_options(${target} PRIVATE /W4 /fp:precise /std:clatest)
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        if(VELRI_SANITIZE)
            target_compile_options(${target} PRIVATE -fsanitize=address)
            target_link_options(${target} PUBLIC -fsanitize=address)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math)
        if(VELRI_WINDOWS_MSVC_ABI)
            target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        if(VELRI_SANITIZE)
            target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target} PUBLIC -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

# Shared Slang math discovery (slangc is only required if a selected backend brick requests it).
include(cmake/slang_common.cmake)

# Load each requested Lego backend brick symmetrically from src/backend/<name>/CMakeLists.txt.
set(VELRI_BACKEND_SOURCES)
set(VELRI_BACKEND_INCLUDES)
set(VELRI_BACKEND_DEFS)
set(VELRI_BACKEND_OBJECT_TARGETS)
set(VELRI_HAS_BACKEND_CPU FALSE)
set(VELRI_HAS_BACKEND_VULKAN FALSE)
set(VELRI_HAS_SLANG_CPU_DOT 0)

set(_be_decls "")
set(_be_entries "")
foreach(_be IN LISTS VELRI_BACKENDS)
    if(_be STREQUAL "")
        continue()
    endif()
    if(NOT _be MATCHES "^[a-z][a-z0-9_]*$")
        message(FATAL_ERROR "Invalid Velri-lib backend name: '${_be}'")
    endif()
    set(_be_cmake "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/${_be}/CMakeLists.txt")
    if(NOT EXISTS "${_be_cmake}")
        message(FATAL_ERROR "Unknown Velri-lib backend brick '${_be}' (missing ${_be_cmake})")
    endif()
    include("${_be_cmake}")
    string(APPEND _be_decls "extern const velri_backend_vtable *velri_backend_${_be}_vtable(void);\n")
    string(APPEND _be_entries "    velri_backend_${_be}_vtable,\n")
endforeach()

set(_builtin_backends_c "${CMAKE_CURRENT_BINARY_DIR}/generated/velri_builtin_backends.c")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(CONFIGURE OUTPUT "${_builtin_backends_c}" CONTENT [=[
/* Generated by CMake from VELRI_BACKENDS. Do not edit. */
#include "core_internal.h"
@_be_decls@
const velri_backend_getter k_velri_builtin_backends[] = {
@_be_entries@    nullptr,
};
]=] @ONLY)

if(WIN32)
    set(VELRI_PLATFORM_OS_SRC src/platform/os_win32.c)
else()
    find_package(Threads REQUIRED)
    set(VELRI_PLATFORM_OS_SRC src/platform/os_posix.c)
endif()

set(VELRI_SOURCES
    ${VELRI_PLATFORM_OS_SRC}
    src/platform/pool.c
    src/core/tensor.c
    src/core/runtime_ctx.c
    src/ops/registry.c
    src/graph/graph.c
    src/blocks/builder.c
    src/blocks/manifest.c
    src/blocks/norm.c
    src/blocks/embedding.c
    src/blocks/attention.c
    src/blocks/mlp.c
    src/blocks/lm_head.c
    src/layers/pre_norm.c
    src/plan/planner.c
    src/plan/arenas.c
    src/plan/lowering.c
    src/plan/schedule.c
    src/plan/weight_packing.c
    src/runtime/slot_state.c
    src/runtime/executor.c
    "${_builtin_backends_c}"
    ${VELRI_BACKEND_SOURCES}
)

add_library(velri STATIC ${VELRI_SOURCES})
add_library(VelriLib::velri ALIAS velri)
add_library(VelriLib::core ALIAS velri)
set_target_properties(velri PROPERTIES
    EXPORT_NAME velri
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(velri
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ops"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/blocks"
        ${VELRI_BACKEND_INCLUDES}
)
if(VELRI_BACKEND_DEFS)
    target_compile_definitions(velri PRIVATE ${VELRI_BACKEND_DEFS})
endif()
target_compile_options(velri PRIVATE ${VELRI_BASE_FLAGS})
if(VELRI_MSVC_FRONTEND)
    target_compile_options(velri INTERFACE /std:clatest)
endif()
velri_strict_target(velri)
foreach(_obj_tgt IN LISTS VELRI_BACKEND_OBJECT_TARGETS)
    target_sources(velri PRIVATE $<TARGET_OBJECTS:${_obj_tgt}>)
endforeach()

if(NOT WIN32)
    target_link_libraries(velri PUBLIC Threads::Threads PRIVATE ${CMAKE_DL_LIBS})
endif()
if(UNIX)
    target_link_libraries(velri PRIVATE m)
endif()

# Shared FP64/F32 reference library (used by tests and optional benchmarks)
if(VELRI_LIB_BUILD_TESTS OR VELRI_BUILD_BENCHMARKS)
    add_library(velri_typed_reference STATIC tests/reference/reference.c)
    target_include_directories(velri_typed_reference PUBLIC tests/reference PRIVATE include)
    if(VELRI_MSVC_FRONTEND)
        target_compile_options(velri_typed_reference PRIVATE ${VELRI_BASE_FLAGS})
    else()
        target_compile_options(velri_typed_reference PRIVATE ${VELRI_BASE_FLAGS} -ffp-contract=off)
    endif()
    velri_strict_target(velri_typed_reference)
    if(UNIX)
        target_link_libraries(velri_typed_reference PUBLIC m)
    endif()
endif()

# Correctness & Contract Test Suites
if(VELRI_LIB_BUILD_TESTS)
    add_executable(test_core_contract
        tests/core/test_core_contract.c
        tests/core/mock_async_backend.c
        tests/core/minimal_matops_backend.c
    )
    target_include_directories(test_core_contract PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/platform")
    target_compile_options(test_core_contract PRIVATE ${VELRI_BASE_FLAGS})
    velri_strict_target(test_core_contract)
    target_link_libraries(test_core_contract PRIVATE velri velri_typed_reference)
    add_test(NAME core_contract COMMAND test_core_contract)

    if(VELRI_HAS_BACKEND_CPU OR VELRI_HAS_BACKEND_VULKAN)
        add_executable(test_kernels tests/test_kernels.c tests/guard_buffer.c)
        target_include_directories(test_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_compile_definitions(test_kernels PRIVATE
            VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS}
            VELRI_HAS_SLANG_CPU_DOT=${VELRI_HAS_SLANG_CPU_DOT})
        target_compile_options(test_kernels PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(test_kernels)
        target_link_libraries(test_kernels PRIVATE velri velri_typed_reference)
        add_test(NAME velri_kernels COMMAND test_kernels)
    endif()
endif()

# Optional Benchmark Tools (excluded from production library & default test builds)
if(VELRI_BUILD_BENCHMARKS)
    if(VELRI_HAS_BACKEND_CPU)
        add_executable(bench_slang_cpu tools/bench_slang_cpu.c)
        target_include_directories(bench_slang_cpu PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/cpu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/ops")
        target_compile_definitions(bench_slang_cpu PRIVATE VELRI_X86_VARIANTS=${VELRI_X86_VARIANTS})
        target_compile_options(bench_slang_cpu PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_slang_cpu)
        target_link_libraries(bench_slang_cpu PRIVATE velri velri_typed_reference)
    endif()

    if(VELRI_HAS_BACKEND_VULKAN)
        add_executable(bench_vulkan tools/bench_vulkan.c "${VELRI_VK_CEILING_HEADER}")
        target_include_directories(bench_vulkan PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/platform"
            "${VELRI_VK_GEN_DIR}"
            "${VELRI_VULKAN_INCLUDE_DIR}"
        )
        target_compile_options(bench_vulkan PRIVATE ${VELRI_BASE_FLAGS})
        velri_strict_target(bench_vulkan)
        target_link_libraries(bench_vulkan PRIVATE velri velri_typed_reference)
    endif()
endif()

# Install CMake package exporting VelriLib::velri (+ VelriLib::core compatibility alias)
include(CMakePackageConfigHelpers)
install(TARGETS velri EXPORT VelriLibTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT VelriLibTargets NAMESPACE VelriLib::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VelriLib)
configure_package_config_file(cmake/VelriLibConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/VelriLibConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VelriLib)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/VelriLibConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY ExactVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/VelriLibConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/VelriLibConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/VelriLib)
