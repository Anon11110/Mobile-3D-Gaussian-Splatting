# Headless GPU tests for the RojoRHI integration

add_executable(rojo-tests
    ${CMAKE_SOURCE_DIR}/rhi/tests/main.cpp
    test_device.cpp
)

target_include_directories(rojo-tests PRIVATE ${CMAKE_SOURCE_DIR}/rhi/tests)
target_link_libraries(rojo-tests PRIVATE RojoRHI::RojoRHI)
msplat_add_rojo_shaders(rojo-tests ${CMAKE_SOURCE_DIR}/shaders/slang/TestSquares.slang)

if(ROJORHI_BACKEND STREQUAL "null")
    target_compile_definitions(rojo-tests PRIVATE MSPLAT_ROJO_NULL=1)
endif()

rojorhi_d3d12_copy_runtime(rojo-tests)
set_target_properties(rojo-tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_test(NAME rojo-tests COMMAND rojo-tests)
