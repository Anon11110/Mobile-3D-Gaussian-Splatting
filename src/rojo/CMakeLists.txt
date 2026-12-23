# Splat passes on RojoRHI, shared by rojo-renderer and rojo-tests

add_library(msplat-rojo STATIC
    compute_raster.h
    compute_raster.cpp
    cpu_sort.h
    cpu_sort.cpp
    radix_sorter.h
    radix_sorter.cpp
    splat_precompute.h
    splat_precompute.cpp
    splat_raster.h
    splat_raster.cpp
    splat_renderer.h
    splat_renderer.cpp
    splat_scene.h
    splat_scene.cpp
    splat_types.h
    transmittance_raster.h
    transmittance_raster.cpp
    # The CPU sorter, and the loader and its PLY reader; linking engine would bring in Vulkan
    ${MSPLAT_ROOT}/src/engine/sorting/cpu_splat_sorter.cpp
    ${MSPLAT_ROOT}/src/engine/splat/splat_loader.cpp
    ${MSPLAT_ROOT}/third-party/miniply/miniply.cpp
)
target_include_directories(msplat-rojo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(msplat-rojo PRIVATE ${MSPLAT_ROOT}/third-party/miniply)
target_link_libraries(msplat-rojo PUBLIC RojoRHI::RojoRHI core)
msplat_add_rojo_shaders(msplat-rojo
    ${MSPLAT_ROOT}/shaders/slang/ComputeRaster.slang
    ${MSPLAT_ROOT}/shaders/slang/ComputeRasterComposite.slang
    ${MSPLAT_ROOT}/shaders/slang/RadixSort.slang
    ${MSPLAT_ROOT}/shaders/slang/RadixSortWaves.slang
    ${MSPLAT_ROOT}/shaders/slang/SplatPrecompute.slang
    ${MSPLAT_ROOT}/shaders/slang/SplatRaster.slang
    ${MSPLAT_ROOT}/shaders/slang/TransmittanceRaster.slang
)
