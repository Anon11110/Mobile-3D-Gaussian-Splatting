cmake_minimum_required(VERSION 3.22.4)
project(Mobile-3D-Gaussian-Splatting VERSION 1.0.0 LANGUAGES C CXX)

# C++ Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT APPLE AND NOT WIN32 AND NOT ANDROID)
    message(FATAL_ERROR "Only macOS, Windows and Android are supported")
endif()

# Android 15 and later may use memory pages of 16 KB; before NDK r28, the linker aligns for 4 KB
if(ANDROID)
    add_link_options("-Wl,-z,max-page-size=16384")
endif()

# Build configuration
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Enable compile_commands.json for IDE integration (Debug and RelWithDebInfo)
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# Core library options
option(MSPLAT_USE_STD_CONTAINERS "Use system STL containers instead of custom implementations" OFF)

# Enable Objective-C++ before core (which compiles gpu_telemetry_apple.mm on macOS) and all subdirectories
if(APPLE)
    enable_language(OBJCXX)
endif()

# Include core library configuration
include(cmake/core.cmake)

# Include engine library configuration
include(cmake/engine.cmake)

# Add subdirectories
if(NOT ANDROID)
    include(cmake/glfw.cmake)  # GLFW does not support Android
endif()

# Include app library configuration
include(cmake/app.cmake)
include(cmake/imgui.cmake)
enable_testing()
include(cmake/rojorhi.cmake)
add_subdirectory(examples)

# Set startup project for Visual Studio
if(WIN32 AND CMAKE_GENERATOR MATCHES "Visual Studio")
    set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT rojo-renderer)
endif()
