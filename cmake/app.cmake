# App static library: the camera

add_library(app STATIC
    ${MSPLAT_ROOT}/include/msplat/app/camera.h
    ${MSPLAT_ROOT}/src/app/camera.cpp
)

target_link_libraries(app PUBLIC core)
if(NOT ANDROID)
    target_link_libraries(app PUBLIC glfw)
endif()

set_target_properties(app PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
