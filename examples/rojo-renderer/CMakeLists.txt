# 3D Gaussian splat renderer on RojoRHI

set(RENDERER_SOURCES
    models.h
    models.cpp
    models_ui.cpp
    backend_name.h
    capture.h
    capture.cpp
    check.h
    frame.h
    frame.cpp
    frame_loop.h
    frame_loop.cpp
    native_surface.h
    options.h
    options.cpp
    orbit.h
    orbit.cpp
    platform.h
    ppm.h
    ppm.cpp
    timings.h
    timings.cpp
    touch.h
    touch.cpp
    ui.h
    ui.cpp
    view.h
    view.cpp
    window.h
)
if(APPLE)
    list(APPEND RENDERER_SOURCES window.cpp native_surface.mm)
elseif(WIN32)
    list(APPEND RENDERER_SOURCES window.cpp native_surface_win32.cpp)
else()
    list(APPEND RENDERER_SOURCES window_android.h window_android.cpp)
endif()

add_executable(rojo-renderer main.cpp)
if(ANDROID)
    # The command-line program and the app are made of the same sources, which are compiled once, in a library.
    # Only main.cpp is compiled for each, as the app's build gives its main another name.
    add_library(rojo-renderer-lib STATIC ${RENDERER_SOURCES})
    target_link_libraries(rojo-renderer PRIVATE rojo-renderer-lib)
    set(renderer_target rojo-renderer-lib)
    set_target_properties(rojo-renderer-lib PROPERTIES ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
else()
    target_sources(rojo-renderer PRIVATE ${RENDERER_SOURCES})
    set(renderer_target rojo-renderer)
endif()

if(APPLE)
    target_link_libraries(rojo-renderer PRIVATE "-framework Cocoa" "-framework QuartzCore")
endif()

target_include_directories(${renderer_target} PUBLIC ${CMAKE_SOURCE_DIR}/examples/rojo-tests)  # debug_failures.h
target_link_libraries(${renderer_target} PUBLIC msplat-rojo RojoRHI::RojoRHIImGui imgui app RojoRHI::RojoRHI)
if(NOT ANDROID)
    target_link_libraries(rojo-renderer PRIVATE glfw)
endif()
target_compile_definitions(${renderer_target} PUBLIC "MSPLAT_ROJO_BACKEND=\"${ROJORHI_BACKEND}\"")
rojorhi_d3d12_copy_runtime(rojo-renderer)
set_target_properties(rojo-renderer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"  # The default scene is relative to it
)

if(ANDROID)
    # The NDK's glue between a NativeActivity and the program's own thread
    set(glue_dir "${CMAKE_ANDROID_NDK}/sources/android/native_app_glue")
    target_include_directories(rojo-renderer-lib PUBLIC "${glue_dir}")

    # The app: a NativeActivity without Java, which loads this library. Its entry, ANativeActivity_onCreate, is in the
    # glue's file, which is compiled into the library itself, since the linker would drop it from a static one.
    add_library(rojo-renderer-app SHARED main.cpp android_main.cpp "${glue_dir}/android_native_app_glue.c")
    target_link_libraries(rojo-renderer-app PRIVATE rojo-renderer-lib)
    target_compile_definitions(rojo-renderer-app PRIVATE main=rendererMain)  # A program may not call main
    set_target_properties(rojo-renderer-app PROPERTIES
        OUTPUT_NAME msplat
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )

    # Packages libmsplat.so as bin/msplat.apk. It needs the Android SDK, and a JDK: set JAVA_HOME to one.
    add_custom_target(rojo-renderer-apk
        COMMAND "${Python3_EXECUTABLE}" "${ROJORHI_DIR}/Tools/android_apk.py" "$<TARGET_FILE:rojo-renderer-app>"
                --package com.msplat.gaussiansplatting --out "${CMAKE_BINARY_DIR}/bin/msplat.apk"
        DEPENDS rojo-renderer-app
        COMMENT "Packaging msplat.apk"
        VERBATIM)
endif()
