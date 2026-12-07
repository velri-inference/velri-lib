# Shared SPIR-V 1.6 AOT helpers owned by the Vulkan backend brick.
# Included both in-tree from src/backend/vulkan/CMakeLists.txt and by installed
# VelriLibConfig.cmake when "vulkan" is in VELRI_LIB_BACKENDS.

set(VELRI_EMBED_SPV_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/embed_spv.cmake")

macro(velri_find_spirv_val)
    if(NOT VELRI_SPIRV_VAL)
        find_program(VELRI_SPIRV_VAL NAMES spirv-val NO_CMAKE_FIND_ROOT_PATH)
    endif()
endmacro()

macro(velri_find_glsl_compiler)
    if(NOT VELRI_GLSL_COMPILER)
        find_program(VELRI_GLSL_COMPILER NAMES glslc NO_CMAKE_FIND_ROOT_PATH)
    endif()
    if(NOT VELRI_GLSL_COMPILER)
        find_program(VELRI_GLSL_COMPILER NAMES glslangValidator NO_CMAKE_FIND_ROOT_PATH)
    endif()
    if(NOT VELRI_GLSL_COMPILER)
        message(FATAL_ERROR
            "Vulkan backend requires a GLSL 460 -> SPIR-V 1.6 compiler (`glslc` or `glslangValidator`). "
            "Install `glslc` (shaderc) or `glslang-tools`, or pass -DVELRI_GLSL_COMPILER=<path>.")
    endif()
    get_filename_component(_velri_glsl_name "${VELRI_GLSL_COMPILER}" NAME)
    string(TOLOWER "${_velri_glsl_name}" _velri_glsl_name_lc)
    if(_velri_glsl_name_lc MATCHES "glslang")
        set(VELRI_GLSL_COMPILER_KIND "glslang" CACHE INTERNAL "Detected GLSL compiler kind (glslc or glslang)")
        if(NOT VELRI_SPIRV_OPT)
            find_program(VELRI_SPIRV_OPT NAMES spirv-opt NO_CMAKE_FIND_ROOT_PATH)
        endif()
    else()
        set(VELRI_GLSL_COMPILER_KIND "glslc" CACHE INTERNAL "Detected GLSL compiler kind (glslc or glslang)")
    endif()
    set(_VELRI_GLSL_COMPILER_DETECTED "${VELRI_GLSL_COMPILER}" CACHE INTERNAL "GLSL compiler path matching VELRI_GLSL_COMPILER_KIND")
    unset(_velri_glsl_name)
    unset(_velri_glsl_name_lc)
endmacro()

# Compile a GLSL 460 compute shader (.comp) -> SPIR-V 1.6 (.spv) + optional spirv-val.
# Usage:
#   velri_add_glsl_spv_command(
#       SOURCE <path.comp>
#       OUTPUT <path.spv>
#       [INCLUDE_DIRS <dir1> ...]
#       [DEFINES <DEF1=1> ...]
#       [DEPENDS <dep1> ...]
#       [COMMENT <msg>]
#   )
function(velri_add_glsl_spv_command)
    cmake_parse_arguments(G "" "SOURCE;OUTPUT;COMMENT" "INCLUDE_DIRS;DEFINES;DEPENDS" ${ARGN})
    if(NOT G_SOURCE OR NOT G_OUTPUT)
        message(FATAL_ERROR "velri_add_glsl_spv_command requires SOURCE and OUTPUT")
    endif()
    if(NOT VELRI_GLSL_COMPILER OR NOT VELRI_GLSL_COMPILER_KIND OR
       NOT VELRI_GLSL_COMPILER STREQUAL _VELRI_GLSL_COMPILER_DETECTED)
        velri_find_glsl_compiler()
    endif()

    set(_inc_args)
    foreach(_d IN LISTS G_INCLUDE_DIRS)
        if(VELRI_GLSL_COMPILER_KIND STREQUAL "glslang")
            list(APPEND _inc_args "-I${_d}")
        else()
            list(APPEND _inc_args -I "${_d}")
        endif()
    endforeach()

    set(_def_args)
    foreach(_def IN LISTS G_DEFINES)
        if(_def MATCHES "^-D")
            list(APPEND _def_args "${_def}")
        else()
            list(APPEND _def_args "-D${_def}")
        endif()
    endforeach()

    if(VELRI_GLSL_COMPILER_KIND STREQUAL "glslang")
        if(VELRI_SPIRV_OPT)
            set(_tmp_spv "${G_OUTPUT}.unopt.spv")
            set(_compile_cmd
                COMMAND "${VELRI_GLSL_COMPILER}"
                    -V --target-env vulkan1.3 --target-env spirv1.6 -S comp
                    ${_inc_args} ${_def_args}
                    "${G_SOURCE}" -o "${_tmp_spv}"
                COMMAND "${VELRI_SPIRV_OPT}" -O "${_tmp_spv}" -o "${G_OUTPUT}"
                COMMAND "${CMAKE_COMMAND}" -E rm -f "${_tmp_spv}"
            )
        else()
            set(_compile_cmd
                COMMAND "${VELRI_GLSL_COMPILER}"
                    -V --target-env vulkan1.3 --target-env spirv1.6 -S comp
                    ${_inc_args} ${_def_args}
                    "${G_SOURCE}" -o "${G_OUTPUT}"
            )
        endif()
    else()
        set(_compile_cmd
            COMMAND "${VELRI_GLSL_COMPILER}"
                -fshader-stage=compute --target-env=vulkan1.3 --target-spv=spv1.6 -O
                ${_inc_args} ${_def_args}
                "${G_SOURCE}" -o "${G_OUTPUT}"
        )
    endif()

    set(_val_cmd)
    if(VELRI_SPIRV_VAL)
        set(_val_cmd COMMAND "${VELRI_SPIRV_VAL}" --target-env vulkan1.3 "${G_OUTPUT}")
    endif()

    if(NOT G_COMMENT)
        get_filename_component(_out_name "${G_OUTPUT}" NAME)
        if(VELRI_SPIRV_VAL)
            set(G_COMMENT "GLSL 460 SPIR-V + spirv-val: ${_out_name}")
        else()
            set(G_COMMENT "GLSL 460 SPIR-V: ${_out_name}")
        endif()
    endif()

    add_custom_command(
        OUTPUT "${G_OUTPUT}"
        ${_compile_cmd}
        ${_val_cmd}
        DEPENDS "${G_SOURCE}" ${G_DEPENDS}
        COMMENT "${G_COMMENT}"
        VERBATIM
    )
endfunction()
