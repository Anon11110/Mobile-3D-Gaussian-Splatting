# Renderer on RojoRHI. Grows into the port of 3dgs-renderer; see docs/ROJORHI_INTEGRATION_IMPLEMENTATION_PLAN.md

add_executable(rojo-renderer
    main.cpp
    models.h
    models.cpp
    models_ui.cpp
    backend_name.h
    capture.h
    capture.cpp
    check.h
    frame.h
    frame.cpp
    native_surface.h
    options.h
    options.cpp
    orbit.h
    orbit.cpp
    ppm.h
    ppm.cpp
    timings.h
    timings.cpp
    ui.h
    ui.cpp
    view.h
    view.cpp
    window.h
    window.cpp
    # The camera; linking app would bring in Vulkan
    ${CMAKE_SOURCE_DIR}/src/app/camera.cpp
)

if(APPLE)
    target_sources(rojo-renderer PRIVATE native_surface.mm)
    target_link_libraries(rojo-renderer PRIVATE "-framework Cocoa" "-framework QuartzCore")
elseif(WIN32)
    target_sources(rojo-renderer PRIVATE native_surface_win32.cpp)
else()
    message(FATAL_ERROR "rojo-renderer: RojoRHI v1.3.3 presents on macOS and Windows only")
endif()

target_include_directories(rojo-renderer PRIVATE ${CMAKE_SOURCE_DIR}/rhi/tests)  # debug_failures.h
target_link_libraries(rojo-renderer PRIVATE msplat-rojo msplat-rojo-imgui-adapter msplat-imgui-rojo core RojoRHI::RojoRHI glfw)
target_compile_definitions(rojo-renderer PRIVATE "MSPLAT_ROJO_BACKEND=\"${ROJORHI_BACKEND}\"")
rojorhi_d3d12_copy_runtime(rojo-renderer)
set_target_properties(rojo-renderer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
