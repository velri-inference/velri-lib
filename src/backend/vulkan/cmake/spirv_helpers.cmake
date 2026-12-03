# Shared SPIR-V 1.6 AOT helpers owned by the Vulkan backend brick.
# Included both in-tree from src/backend/vulkan/CMakeLists.txt and by installed
# VelriLibConfig.cmake when "vulkan" is in VELRI_LIB_BACKENDS.

set(VELRI_EMBED_SPV_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/embed_spv.cmake")
set(VELRI_SPIRV_SLANGC_FLAGS -target spirv -profile spirv_1_6 -Wno-41012 -fvk-use-c-layout -O3)

macro(velri_find_spirv_val)
    if(NOT VELRI_SPIRV_VAL)
        find_program(VELRI_SPIRV_VAL NAMES spirv-val NO_CMAKE_FIND_ROOT_PATH)
    endif()
endmacro()
