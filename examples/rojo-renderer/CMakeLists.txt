# 3D Gaussian splat renderer on RojoRHI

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
)

if(APPLE)
    target_sources(rojo-renderer PRIVATE window.cpp native_surface.mm)
    target_link_libraries(rojo-renderer PRIVATE "-framework Cocoa" "-framework QuartzCore")
elseif(WIN32)
    target_sources(rojo-renderer PRIVATE window.cpp native_surface_win32.cpp)
else()
    target_sources(rojo-renderer PRIVATE window_android.cpp)
endif()

target_include_directories(rojo-renderer PRIVATE ${CMAKE_SOURCE_DIR}/examples/rojo-tests)  # debug_failures.h
target_link_libraries(rojo-renderer PRIVATE msplat-rojo RojoRHI::RojoRHIImGui imgui app RojoRHI::RojoRHI)
if(NOT ANDROID)
    target_link_libraries(rojo-renderer PRIVATE glfw)
endif()
target_compile_definitions(rojo-renderer PRIVATE "MSPLAT_ROJO_BACKEND=\"${ROJORHI_BACKEND}\"")
rojorhi_d3d12_copy_runtime(rojo-renderer)
set_target_properties(rojo-renderer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"  # The default scene is relative to it
)
