# Engine static library: splat loading and CPU sorting

set(ENGINE_HEADERS
    # Splat data structures
    ${MSPLAT_ROOT}/include/msplat/engine/splat/splat_soa.h
    ${MSPLAT_ROOT}/include/msplat/engine/splat/splat_loader.h
    ${MSPLAT_ROOT}/include/msplat/engine/splat/splat_math.h
    # Sorting
    ${MSPLAT_ROOT}/include/msplat/engine/sorting/cpu_splat_sorter.h
)

set(ENGINE_SOURCES
    # Splat data structures
    ${MSPLAT_ROOT}/src/engine/splat/splat_loader.cpp
    # Sorting
    ${MSPLAT_ROOT}/src/engine/sorting/cpu_splat_sorter.cpp
    # Third-party
    ${MSPLAT_ROOT}/third-party/miniply/miniply.cpp
)

add_library(engine STATIC ${ENGINE_SOURCES} ${ENGINE_HEADERS})

target_include_directories(engine PRIVATE ${MSPLAT_ROOT}/third-party/miniply)

target_link_libraries(engine PUBLIC core)

set_target_properties(engine PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
