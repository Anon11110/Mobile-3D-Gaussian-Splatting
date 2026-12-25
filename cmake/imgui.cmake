# Dear ImGui and, away from Android, its GLFW backend. The submodule is at the commit RojoRHI's ImGui adapter is tested with.

set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/third-party/imgui")

add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_demo.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
)
if(NOT ANDROID)
    target_sources(imgui PRIVATE "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp")
    target_link_libraries(imgui PUBLIC glfw)
endif()

target_include_directories(imgui PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends")
target_compile_features(imgui PUBLIC cxx_std_20)

if(MSVC)
    target_compile_options(imgui PUBLIC /utf-8)
endif()

set_target_properties(imgui PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)
