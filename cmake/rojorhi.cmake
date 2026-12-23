# RojoRHI integration (optional, desktop only).
#
# The current RHI stays the default and is always built. MSPLAT_ENABLE_ROJORHI adds RojoRHI and the
# targets that use it. ROJORHI_BACKEND selects metal4 (macOS default), d3d12 (Windows) or null.

if(ANDROID)
    message(FATAL_ERROR "MSPLAT_ENABLE_ROJORHI: RojoRHI v1.3.3 does not create a device on Android")
endif()

set(ROJORHI_DIR "${MSPLAT_ROOT}/third-party/rojo-rhi")
if(NOT EXISTS "${ROJORHI_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "RojoRHI not found. Run: git submodule update --init third-party/rojo-rhi")
endif()

if(WIN32 AND NOT DEFINED ROJORHI_BACKEND)
    set(ROJORHI_BACKEND d3d12 CACHE STRING "Backend for RojoRHI: null, d3d12 or metal4")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/imgui_rojo.cmake")
add_subdirectory("${ROJORHI_DIR}" "${CMAKE_BINARY_DIR}/rojorhi" EXCLUDE_FROM_ALL)
message(STATUS "RojoRHI backend: ${ROJORHI_BACKEND}")

# The release's own module fetches the Slang compiler it pins and checks its hash.
set(STARTER_SLANGC "" CACHE FILEPATH "Slang compiler for RojoRHI shaders; empty to fetch the pinned one")
option(STARTER_FETCH_SLANG "Fetch the pinned Slang when no compiler is named" ON)
include("${ROJORHI_DIR}/Templates/Starter/cmake/Slang.cmake")
starter_slang_resolve(MSPLAT_SLANGC)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Packages Slang entry files and embeds them in a header for `target`, "RojoShaders.h" unless HEADER names another.
# <name>.slang becomes rojoRHI::embedded::k<name>Library, so file names are UpperCamelCase.
function(msplat_add_rojo_shaders target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "HEADER" "")
    set(sources ${arg_UNPARSED_ARGUMENTS})
    if(NOT arg_HEADER)
        set(arg_HEADER RojoShaders.h)
    endif()
    set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/${target}_shaders/${ROJORHI_BACKEND}")
    set(stamp "${out_dir}/RojoShaders.stamp")
    set(libraries "")
    foreach(source IN LISTS sources)
        get_filename_component(name "${source}" NAME_WE)
        list(APPEND libraries --library "${name}=${out_dir}/${name}.${ROJORHI_BACKEND}lib")
    endforeach()
    file(GLOB includes CONFIGURE_DEPENDS "${MSPLAT_ROOT}/shaders/slang/*.slang")
    file(GLOB tools CONFIGURE_DEPENDS "${ROJORHI_DIR}/Tools/*.py")

    add_custom_command(
        OUTPUT "${stamp}"
        BYPRODUCTS "${out_dir}/${arg_HEADER}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}"
        COMMAND "${Python3_EXECUTABLE}" "${ROJORHI_DIR}/Tools/package_shaders.py"
                --slangc "${MSPLAT_SLANGC}" --module-dir "${ROJORHI_DIR}/Shaders/RojoRHI"
                -I "${MSPLAT_ROOT}/shaders/slang"
                --target ${ROJORHI_BACKEND} --out "${out_dir}" ${sources}
        COMMAND "${Python3_EXECUTABLE}" "${ROJORHI_DIR}/Tools/embed_library.py"
                --out "${out_dir}/${arg_HEADER}" --format ${ROJORHI_BACKEND} ${libraries}
        COMMAND "${CMAKE_COMMAND}" -E touch "${stamp}"
        DEPENDS ${sources} ${includes} ${tools} "${ROJORHI_DIR}/Shaders/RojoRHI/RojoRHI.slang" "${MSPLAT_SLANGC}"
        COMMENT "Packaging Slang shaders for ${target} (${ROJORHI_BACKEND})"
        VERBATIM)
    add_custom_target(${target}-shaders DEPENDS "${stamp}")
    add_dependencies(${target} ${target}-shaders)
    target_include_directories(${target} PRIVATE "${out_dir}")
endfunction()

add_subdirectory("${MSPLAT_ROOT}/src/rojo" "${CMAKE_BINARY_DIR}/msplat-rojo")
include("${CMAKE_CURRENT_LIST_DIR}/rojorhi_imgui.cmake")
