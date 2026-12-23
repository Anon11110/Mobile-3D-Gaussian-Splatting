# Splat passes on RojoRHI, shared by rojo-renderer and rojo-tests

add_library(msplat-rojo STATIC
    radix_sorter.h
    radix_sorter.cpp
    splat_precompute.h
    splat_precompute.cpp
    splat_raster.h
    splat_raster.cpp
    splat_types.h
)
target_include_directories(msplat-rojo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(msplat-rojo PUBLIC RojoRHI::RojoRHI)
msplat_add_rojo_shaders(msplat-rojo
    ${MSPLAT_ROOT}/shaders/slang/RadixSort.slang
    ${MSPLAT_ROOT}/shaders/slang/SplatPrecompute.slang
    ${MSPLAT_ROOT}/shaders/slang/SplatRaster.slang
)
