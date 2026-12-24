# The parts of the engine that draw through rhi/

set(ENGINE_RHI_HEADERS
    # Splat data structures
    ${MSPLAT_ROOT}/include/msplat/engine/splat/splat_mesh.h
    # Sorting
    ${MSPLAT_ROOT}/include/msplat/engine/sorting/splat_sort_backend.h
    ${MSPLAT_ROOT}/include/msplat/engine/sorting/gpu_splat_sorter.h
    # Scene
    ${MSPLAT_ROOT}/include/msplat/engine/scene/scene.h
    # Rendering
    ${MSPLAT_ROOT}/include/msplat/engine/rendering/shader_factory.h
    ${MSPLAT_ROOT}/include/msplat/engine/rendering/mesh_generator.h
    ${MSPLAT_ROOT}/include/msplat/engine/rendering/compute_splat_rasterizer.h
    # Shader IO (shared between C++ and HLSL)
    ${MSPLAT_ROOT}/shaders/shaderio.h
    # Compute rasterizer shader types
    ${MSPLAT_ROOT}/shaders/compute_raster_types.h
)

set(ENGINE_RHI_SOURCES
    # Splat data structures
    ${MSPLAT_ROOT}/src/engine/splat/splat_mesh.cpp
    # Sorting
    ${MSPLAT_ROOT}/src/engine/sorting/gpu_splat_sorter.cpp
    ${MSPLAT_ROOT}/src/engine/sorting/cpu_splat_sort_backend.cpp
    ${MSPLAT_ROOT}/src/engine/sorting/gpu_splat_sort_backend.cpp
    # Scene
    ${MSPLAT_ROOT}/src/engine/scene/scene.cpp
    # Rendering
    ${MSPLAT_ROOT}/src/engine/rendering/shader_factory.cpp
    ${MSPLAT_ROOT}/src/engine/rendering/mesh_generator.cpp
    ${MSPLAT_ROOT}/src/engine/rendering/compute_splat_rasterizer.cpp
)

add_library(engine-rhi STATIC ${ENGINE_RHI_SOURCES} ${ENGINE_RHI_HEADERS})

target_include_directories(engine-rhi PUBLIC ${MSPLAT_ROOT}/rhi/include)

target_link_libraries(engine-rhi PUBLIC engine RHI)

if(ENABLE_SORT_VERIFICATION)
    target_compile_definitions(engine-rhi PUBLIC ENABLE_SORT_VERIFICATION)
endif()

set_target_properties(engine-rhi PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
