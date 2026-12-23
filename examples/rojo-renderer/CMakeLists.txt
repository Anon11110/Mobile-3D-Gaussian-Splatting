# Renderer on RojoRHI. Grows into the port of 3dgs-renderer; see docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md

add_executable(rojo-renderer main.cpp native_surface.h)

if(APPLE)
    target_sources(rojo-renderer PRIVATE native_surface.mm)
    target_link_libraries(rojo-renderer PRIVATE "-framework Cocoa" "-framework QuartzCore")
elseif(WIN32)
    target_sources(rojo-renderer PRIVATE native_surface_win32.cpp)
else()
    message(FATAL_ERROR "rojo-renderer: RojoRHI v1.3.3 presents on macOS and Windows only")
endif()

target_link_libraries(rojo-renderer PRIVATE RojoRHI::RojoRHI glfw)
rojorhi_d3d12_copy_runtime(rojo-renderer)
set_target_properties(rojo-renderer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
