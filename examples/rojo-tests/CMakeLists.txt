# Headless GPU tests for the RojoRHI integration

add_executable(rojo-tests
    main.cpp
    test_async_compute.cpp
    test_compute_raster.cpp
    test_cpu_sort.cpp
    test_device.cpp
    test_frame_loop.cpp
    test_imgui.cpp
    test_models.cpp
    test_ppw_compute.cpp
    test_ppw_governor.cpp
    test_ppw_tbdr.cpp
    test_radix_sorter.cpp
    test_rojo_renderer.cpp
    test_rojo_ui.cpp
    test_scene_choice.cpp
    test_splat_pipeline.cpp
    test_splat_precompute.cpp
    test_splat_raster.cpp
    test_splat_scene.cpp
    test_timings.cpp
    test_touch.cpp
    test_train_dataset.cpp
    test_train_gradients.cpp
    test_train_optim.cpp
    test_transmittance_raster.cpp
    # The parts of rojo-renderer that need no window
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/capture.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/frame.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/frame_loop.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/models.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/models_ui.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/options.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/orbit.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/ppm.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/timings.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/touch.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/ui.cpp
    ${CMAKE_SOURCE_DIR}/examples/rojo-renderer/view.cpp
)

target_include_directories(rojo-tests PRIVATE ${CMAKE_SOURCE_DIR}/examples/rojo-renderer)
target_link_libraries(rojo-tests PRIVATE msplat-train RojoRHI::RojoRHIImGui app)
msplat_add_rojo_shaders(rojo-tests ${CMAKE_SOURCE_DIR}/shaders/slang/TestSquares.slang)

if(ROJORHI_BACKEND STREQUAL "null")
    target_compile_definitions(rojo-tests PRIVATE MSPLAT_ROJO_NULL=1)
elseif(ROJORHI_BACKEND STREQUAL "vulkan")
    target_compile_definitions(rojo-tests PRIVATE MSPLAT_ROJO_VULKAN=1)
endif()

rojorhi_d3d12_copy_runtime(rojo-tests)
set_target_properties(rojo-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME rojo-tests COMMAND rojo-tests)
# A broken sort can hang the GPU, and the tests wait for it without a limit
set_tests_properties(rojo-tests PROPERTIES TIMEOUT 300)
