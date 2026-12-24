# The parts of the app library that draw through rhi/

# App library headers
set(APP_RHI_HEADERS
    ${MSPLAT_ROOT}/include/msplat/app/application.h
    ${MSPLAT_ROOT}/include/msplat/app/device_manager.h
    ${MSPLAT_ROOT}/include/msplat/app/platform_adapter.h
)

# Common sources
set(APP_RHI_SOURCES
    ${MSPLAT_ROOT}/src/app/device_manager.cpp
)

# Platform-specific sources
if(ANDROID)
    list(APPEND APP_RHI_SOURCES
        ${MSPLAT_ROOT}/src/app/android_adapter.cpp
    )
else()
    # Desktop platforms (Windows, Linux, macOS)
    list(APPEND APP_RHI_SOURCES
        ${MSPLAT_ROOT}/src/app/desktop_adapter.cpp
    )
endif()

add_library(app-rhi STATIC ${APP_RHI_SOURCES} ${APP_RHI_HEADERS})

# Platform-specific linking
if(ANDROID)
    # Find Android libraries
    find_library(android-lib android)
    find_library(log-lib log)

    target_link_libraries(app-rhi PUBLIC
        app
        RHI
        ${android-lib}
        ${log-lib}
    )

    # Include android_native_app_glue headers
    target_include_directories(app-rhi PUBLIC
        ${ANDROID_NDK}/sources/android/native_app_glue
    )
else()
    # Desktop platforms
    target_link_libraries(app-rhi PUBLIC
        app
        RHI
    )
endif()

set_target_properties(app-rhi PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
