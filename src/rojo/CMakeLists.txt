# Splat passes on RojoRHI, shared by rojo-renderer and rojo-tests

add_library(msplat-rojo STATIC
    compute_raster.h
    compute_raster.cpp
    cpu_sort.h
    cpu_sort.cpp
    depth_occluder.h
    depth_occluder.cpp
    mobile_ppw.h
    mobile_ppw.cpp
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
)
target_include_directories(msplat-rojo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(msplat-rojo PUBLIC RojoRHI::RojoRHI engine core)
msplat_add_rojo_shaders(msplat-rojo
    ${CMAKE_SOURCE_DIR}/shaders/slang/ComputeRaster.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/ComputeRasterComposite.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/ComputeRasterTileFp16.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/ComputeRasterTileFp32.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/DepthHiZ.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/OpaqueMesh.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/TileSchedule.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/RadixSort.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/RadixSortWaves.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/SplatPrecompute.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/SplatRaster.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/TransmittanceRaster.slang
    ${CMAKE_SOURCE_DIR}/shaders/slang/TransmittanceRasterTbdr.slang
)
