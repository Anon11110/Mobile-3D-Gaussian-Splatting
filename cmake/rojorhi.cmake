# RojoRHI and the targets that use it. ROJORHI_BACKEND selects metal4 (default on macOS), d3d12 (default
# on Windows), vulkan (default on Android) or null, which runs the tests without a GPU.

set(ROJORHI_DIR "${CMAKE_SOURCE_DIR}/rojo-rhi")
if(NOT EXISTS "${ROJORHI_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "RojoRHI not found. Run: git submodule update --init rojo-rhi")
endif()

if(WIN32 AND NOT DEFINED ROJORHI_BACKEND)
    set(ROJORHI_BACKEND d3d12 CACHE STRING "Backend for RojoRHI: null, d3d12, vulkan (for Android) or metal4")
endif()
# RojoRHI's own default on a macOS host is metal4, which it refuses for Android
if(ANDROID AND NOT DEFINED ROJORHI_BACKEND)
    set(ROJORHI_BACKEND vulkan CACHE STRING "Backend for RojoRHI: null, d3d12, vulkan (for Android) or metal4")
endif()
# RojoRHI declares its ImGui adapter, RojoRHI::RojoRHIImGui, for the Dear ImGui target named here.
set(ROJORHI_IMGUI_TARGET imgui)
set(ROJORHI_IMGUI ON)

# The release's own module fetches the Slang compiler it pins and checks its hash. It runs before RojoRHI is
# added, and RojoRHI gets the result, so one compiler packages the shader of its ImGui adapter and ours.
set(ROJORHI_SLANGC "" CACHE FILEPATH "Slang compiler for the shaders; empty to use the one set up in RojoRHI, or fetch it")
option(ROJORHI_FETCH_SLANG "Fetch the pinned Slang when no compiler is named or set up" ON)
include("${ROJORHI_DIR}/CMake/Slang.cmake")
rojorhi_slang_resolve(MSPLAT_SLANGC ROJORHI)
set(ROJORHI_SLANGC "${MSPLAT_SLANGC}")

add_subdirectory("${ROJORHI_DIR}" "${CMAKE_BINARY_DIR}/rojorhi" EXCLUDE_FROM_ALL)
message(STATUS "RojoRHI backend: ${ROJORHI_BACKEND}")

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

# For rojorhi_shader_target
include("${ROJORHI_DIR}/CMake/EmbedShader.cmake")

# Packages Slang entry files and embeds them in "RojoShaders.h" for `target`.
# Optional keywords: INCLUDE_DIRS <dir>... SOURCES <file>... (positional files without keywords remain supported).
# <name>.slang becomes rojoRHI::embedded::k<name>Library, so file names are UpperCamelCase.
# package_shaders.py takes the target of rojorhi_shader_target, and names a library <name>.<backend>lib, vulkan's
# <name>.vklib and a sets build's <name>.sets.vklib.
function(msplat_add_rojo_shaders target)
    cmake_parse_arguments(ARG "" "" "INCLUDE_DIRS;SOURCES" ${ARGN})
    set(sources ${ARG_SOURCES} ${ARG_UNPARSED_ARGUMENTS})
    rojorhi_shader_target(shader_target)
    if(shader_target STREQUAL "vulkan-sets")
        set(extension sets.vklib)
    elseif(shader_target STREQUAL "vulkan")
        set(extension vklib)
    else()
        set(extension ${ROJORHI_BACKEND}lib)
    endif()
    set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/${target}_shaders/${shader_target}")
    set(stamp "${out_dir}/RojoShaders.stamp")
    set(libraries "")
    foreach(source IN LISTS sources)
        get_filename_component(name "${source}" NAME_WE)
        list(APPEND libraries --library "${name}=${out_dir}/${name}.${extension}")
    endforeach()
    set(include_flags -I "${CMAKE_SOURCE_DIR}/shaders/slang")
    foreach(dir IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND include_flags -I "${dir}")
    endforeach()
    file(GLOB_RECURSE includes CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/slang/*.slang")
    file(GLOB tools CONFIGURE_DEPENDS "${ROJORHI_DIR}/Tools/*.py")

    add_custom_command(
        OUTPUT "${stamp}"
        BYPRODUCTS "${out_dir}/RojoShaders.h"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
        COMMAND "${Python3_EXECUTABLE}" "${ROJORHI_DIR}/Tools/package_shaders.py"
                --slangc "${MSPLAT_SLANGC}" --module-dir "${ROJORHI_DIR}/Shaders/RojoRHI"
                ${include_flags}
                --target ${shader_target} --out "${out_dir}" ${sources}
        COMMAND "${Python3_EXECUTABLE}" "${ROJORHI_DIR}/Tools/embed_library.py"
                --out "${out_dir}/RojoShaders.h" --format ${ROJORHI_BACKEND} ${libraries}
        COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
        DEPENDS ${sources} ${includes} ${tools} "${ROJORHI_DIR}/Shaders/RojoRHI/RojoRHI.slang" "${MSPLAT_SLANGC}"
        COMMENT "Packaging Slang shaders for ${target} (${shader_target})"
        VERBATIM)
    add_custom_target(${target}-shaders DEPENDS "${stamp}")
    add_dependencies(${target} ${target}-shaders)
    target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()

add_subdirectory("${CMAKE_SOURCE_DIR}/src/rojo" "${CMAKE_BINARY_DIR}/msplat-rojo")
add_subdirectory("${CMAKE_SOURCE_DIR}/src/rojo/train" "${CMAKE_BINARY_DIR}/msplat-train")
