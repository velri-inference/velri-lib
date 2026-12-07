# Shared Khronos Slang AOT build helpers and portable math dependencies.
# Only invokes `find_program(slangc)` when a selected backend brick requests Slang AOT
# (so `-DVELRI_BACKENDS=""` builds zero-backend core without requiring `slangc`).

if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/../src/math/slang")
    get_filename_component(VELRI_SLANG_MATH_DIR "${CMAKE_CURRENT_LIST_DIR}/../src/math/slang" ABSOLUTE)
    get_filename_component(_velri_math_constants_h "${CMAKE_CURRENT_LIST_DIR}/../src/math/math_constants.h" ABSOLUTE)
    set(VELRI_SLANG_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/slang")
    set(VELRI_SLANG_MATH_DEPS
        "${_velri_math_constants_h}"
        "${VELRI_SLANG_MATH_DIR}/math_constants.h"
        "${VELRI_SLANG_MATH_DIR}/numeric.slang"
        "${VELRI_SLANG_MATH_DIR}/activations.slang"
        "${VELRI_SLANG_MATH_DIR}/epilogue.slang"
        "${VELRI_SLANG_MATH_DIR}/key_iter.slang"
    )
endif()

macro(velri_require_slangc)
    if(NOT VELRI_SLANGC)
        find_program(VELRI_SLANGC NAMES slangc
            HINTS "$ENV{HOME}/.local/bin" "$ENV{HOME}/.local/opt/slang/bin" "$ENV{SLANG_DIR}/bin"
            NO_CMAKE_FIND_ROOT_PATH)
        if(NOT VELRI_SLANGC)
            message(FATAL_ERROR
                "Selected Velri-lib backend requires Khronos `slangc` in PATH (or -DVELRI_SLANGC=...)")
        endif()
    endif()
    if(DEFINED VELRI_SLANG_GEN_DIR AND VELRI_SLANG_GEN_DIR)
        file(MAKE_DIRECTORY "${VELRI_SLANG_GEN_DIR}")
    endif()
endmacro()
