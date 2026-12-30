# Examples directory

# Add unit tests, which download large scenes when built, and performance tests. Android has only the programs below.
if(NOT ANDROID)
    add_subdirectory(unit-tests)
    add_subdirectory(perf-tests)
endif()

# Add the RojoRHI tests, renderer, and trainer
add_subdirectory(rojo-tests)
add_subdirectory(rojo-renderer)
add_subdirectory(rojo-train)
