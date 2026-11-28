# Shared Khronos Slang AOT build helpers and portable math dependencies.
# Only invokes `find_program(slangc)` when a selected backend brick requests Slang AOT
# (so `-DVELRI_BACKENDS=""` builds zero-backend core without requiring `slangc`).

set(VELRI_SLANG_MATH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/math/slang")
set(VELRI_SLANG_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/slang")

set(VELRI_SLANG_MATH_DEPS
    "${VELRI_SLANG_MATH_DIR}/numeric.slang"
    "${VELRI_SLANG_MATH_DIR}/activations.slang"
    "${VELRI_SLANG_MATH_DIR}/epilogue.slang"
    "${VELRI_SLANG_MATH_DIR}/key_iter.slang"
)

macro(velri_require_slangc)
    if(NOT VELRI_SLANGC)
        find_program(VELRI_SLANGC NAMES slangc
            HINTS "$ENV{HOME}/.local/bin" "$ENV{HOME}/.local/opt/slang/bin"
            NO_CMAKE_FIND_ROOT_PATH)
        if(NOT VELRI_SLANGC)
            message(FATAL_ERROR
                "Selected Velri-lib backend requires Khronos `slangc` in PATH (or ~/.local/bin)")
        endif()
    endif()
    file(MAKE_DIRECTORY "${VELRI_SLANG_GEN_DIR}")
endmacro()
