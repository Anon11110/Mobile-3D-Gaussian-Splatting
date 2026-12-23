# Dear ImGui and its GLFW backend for the RojoRHI targets, without Vulkan.
#
# third-party/imgui is too old for RojoRHI's ImGui adapter and stays as it is for the current
# renderer, so this target uses its own download, at the commit the adapter is tested with.

include(FetchContent)
FetchContent_Declare(msplat_imgui_rojo
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG 83f668625ad45364de71d385aeb6a5dd04bee02e)
FetchContent_MakeAvailable(msplat_imgui_rojo)
set(imgui_dir "${msplat_imgui_rojo_SOURCE_DIR}")

add_library(msplat-imgui-rojo STATIC
    "${imgui_dir}/imgui.cpp"
    "${imgui_dir}/imgui_demo.cpp"
    "${imgui_dir}/imgui_draw.cpp"
    "${imgui_dir}/imgui_tables.cpp"
    "${imgui_dir}/imgui_widgets.cpp"
    "${imgui_dir}/backends/imgui_impl_glfw.cpp"
)
target_include_directories(msplat-imgui-rojo PUBLIC "${imgui_dir}" "${imgui_dir}/backends")
target_compile_features(msplat-imgui-rojo PUBLIC cxx_std_20)
target_link_libraries(msplat-imgui-rojo PUBLIC glfw)
if(MSVC)
    target_compile_options(msplat-imgui-rojo PUBLIC /utf-8)
endif()

# A program must not contain two Dear ImGui versions. CMake rejects a target that gets both this one and
# `imgui` through its own links or through PUBLIC ones. It does not see a static library's PRIVATE link.
set_target_properties(msplat-imgui-rojo PROPERTIES INTERFACE_MSPLAT_IMGUI fetched COMPATIBLE_INTERFACE_STRING MSPLAT_IMGUI)
set_target_properties(imgui PROPERTIES INTERFACE_MSPLAT_IMGUI submodule COMPATIBLE_INTERFACE_STRING MSPLAT_IMGUI)
