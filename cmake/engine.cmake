# Engine static library: splat loading and CPU sorting

set(ENGINE_HEADERS
    # Splat data structures
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/splat/splat_soa.h
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/splat/splat_loader.h
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/splat/splat_writer.h
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/splat/splat_math.h
    # Dataset loaders
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/dataset/colmap_loader.h
    # Sorting
    ${CMAKE_SOURCE_DIR}/include/msplat/engine/sorting/cpu_splat_sorter.h
)

set(ENGINE_SOURCES
    # Splat data structures
    ${CMAKE_SOURCE_DIR}/src/engine/splat/splat_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/engine/splat/splat_writer.cpp
    # Dataset loaders
    ${CMAKE_SOURCE_DIR}/src/engine/dataset/colmap_loader.cpp
    # Sorting
    ${CMAKE_SOURCE_DIR}/src/engine/sorting/cpu_splat_sorter.cpp
    # Third-party
    ${CMAKE_SOURCE_DIR}/third-party/miniply/miniply.cpp
)

add_library(engine STATIC ${ENGINE_SOURCES} ${ENGINE_HEADERS})

target_include_directories(engine PRIVATE
    ${CMAKE_SOURCE_DIR}/third-party/miniply
    ${CMAKE_SOURCE_DIR}/third-party/stb
)

target_link_libraries(engine PUBLIC core)

set_target_properties(engine PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
