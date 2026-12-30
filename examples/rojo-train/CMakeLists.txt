# Headless GPU-only 3D Gaussian Splatting trainer & benchmark CLI on RojoRHI

add_executable(rojo-train main.cpp)
target_include_directories(rojo-train PRIVATE ${CMAKE_SOURCE_DIR}/examples/rojo-tests)  # debug_failures.h
target_link_libraries(rojo-train PRIVATE msplat-train app)
target_compile_definitions(rojo-train PRIVATE "MSPLAT_ROJO_BACKEND=\"${ROJORHI_BACKEND}\"")
rojorhi_d3d12_copy_runtime(rojo-train)
set_target_properties(rojo-train PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)
