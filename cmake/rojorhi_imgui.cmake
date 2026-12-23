# RojoRHI's ImGui adapter, built from its sources because RojoRHI's CMake build has no target for it.
# This file can be deleted once it does.

set(adapter_dir "${ROJORHI_DIR}/Adapters/ImGui")

add_library(msplat-rojo-imgui-adapter STATIC
    "${adapter_dir}/Source/FrameRing.cpp"
    "${adapter_dir}/Source/ImGuiAdapter.cpp"
    "${adapter_dir}/Source/ImGuiViewports.cpp"
)
target_include_directories(msplat-rojo-imgui-adapter
    PUBLIC "${adapter_dir}/Include"
    PRIVATE "${adapter_dir}/Source"
)
target_link_libraries(msplat-rojo-imgui-adapter PUBLIC msplat-imgui-rojo RojoRHI::RojoRHI)
msplat_add_rojo_shaders(msplat-rojo-imgui-adapter HEADER ImGuiShaders.h "${adapter_dir}/Shaders/ImGui.slang")
