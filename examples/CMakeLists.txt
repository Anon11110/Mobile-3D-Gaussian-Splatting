# Examples directory

# Add unit tests
add_subdirectory(unit-tests)

# Add performance tests
add_subdirectory(perf-tests)

# Add 3DGS renderer
add_subdirectory(3dgs-renderer)

# Add the RojoRHI port
add_subdirectory(rojo-tests)
if(APPLE OR WIN32)  # RojoRHI v1.3.3 presents on these only
    add_subdirectory(rojo-renderer)
endif()
