# Examples directory

# Add unit tests
add_subdirectory(unit-tests)

# Add performance tests
add_subdirectory(perf-tests)

# Add 3DGS renderer
add_subdirectory(3dgs-renderer)

# Add the RojoRHI port
if(MSPLAT_ENABLE_ROJORHI)
    add_subdirectory(rojo-tests)
    add_subdirectory(rojo-renderer)
endif()
