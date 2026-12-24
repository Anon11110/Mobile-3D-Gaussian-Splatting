# 3DGS Renderer
add_executable(3dgs-renderer
    main.cpp
    3dgs_renderer_app.cpp
    3dgs_renderer_app.h
)

# Link with RHI, core, engine, app, and imgui libraries
target_link_libraries(3dgs-renderer PRIVATE engine-rhi engine app-rhi app core RHI imgui)

# Set C++ standard
target_compile_features(3dgs-renderer PRIVATE cxx_std_20)

if(ENABLE_SORT_VERIFICATION)
    target_compile_definitions(3dgs-renderer PRIVATE ENABLE_SORT_VERIFICATION)
endif()

# Apply Windows macro fix to this target
apply_windows_macro_fix(3dgs-renderer)

# Platform-specific settings
if(WIN32)
    set_target_properties(3dgs-renderer PROPERTIES
        WIN32_EXECUTABLE FALSE  # Console application
    )
endif()

# Set output directories
set_target_properties(3dgs-renderer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# For multi-config generators (e.g. Visual Studio), ensure per-config subdirs
if(MSVC)
    set_target_properties(3dgs-renderer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin/Debug
        RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin/Release
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO ${CMAKE_BINARY_DIR}/bin/RelWithDebInfo
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL ${CMAKE_BINARY_DIR}/bin/MinSizeRel
    )
endif()

# Ensure VS runs from the target's output directory so relative paths work
if(MSVC)
    set_property(TARGET 3dgs-renderer PROPERTY VS_DEBUGGER_WORKING_DIRECTORY $<TARGET_FILE_DIR:3dgs-renderer>)
endif()

# Use the improved shader compilation system
include(${CMAKE_SOURCE_DIR}/cmake/compileshaders.cmake)
# Compile shaders from the main shaders directory
add_hlsl_shader_directory(3dgs-renderer ${CMAKE_SOURCE_DIR}/shaders)

# Setup asset downloading and copying
include(${CMAKE_SOURCE_DIR}/cmake/copy_assets.cmake)
setup_splat_assets(3dgs-renderer)
