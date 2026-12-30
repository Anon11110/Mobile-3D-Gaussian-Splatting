# Core static library configuration

# Core library headers
set(CORE_HEADERS
    # Math headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/math.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/basics.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/vector.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/matrix.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/quaternion.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/affine.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/aabb.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/sphere.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/frustum.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/math/color.h

    # Logging headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/log.h

    # Timer headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/timer.h

    # VFS headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/vfs.h

    # Platform headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/platform.h

    # Parallel headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/parallel.h

    # Container headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/array.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/filesystem.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/functional.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/hash.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/memory.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/queue.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/string.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/unordered_map.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/unordered_set.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/containers/vector.h

    # Profiling headers
    ${CMAKE_SOURCE_DIR}/include/msplat/core/profiling/gpu_telemetry.h
    ${CMAKE_SOURCE_DIR}/include/msplat/core/profiling/memory_profiler.h
)

set(CORE_SOURCES
    # Math sources (header-only for now)
    # Logging sources
    ${CMAKE_SOURCE_DIR}/src/core/log.cpp

    # Timer sources
    ${CMAKE_SOURCE_DIR}/src/core/timer.cpp

    # VFS sources
    ${CMAKE_SOURCE_DIR}/src/core/vfs.cpp

    # Platform sources
    ${CMAKE_SOURCE_DIR}/src/core/platform.cpp

    # Parallel sources
    ${CMAKE_SOURCE_DIR}/src/core/parallel.cpp

    # Container sources
    ${CMAKE_SOURCE_DIR}/src/core/containers/filesystem.cpp

    # Profiling sources
    ${CMAKE_SOURCE_DIR}/src/core/profiling/gpu_telemetry.cpp
    ${CMAKE_SOURCE_DIR}/src/core/profiling/memory_profiler.cpp

    # Third-party sources
    ${CMAKE_SOURCE_DIR}/third-party/mimalloc/src/static.c

    # Add a dummy source file to create the library
    ${CMAKE_SOURCE_DIR}/src/core/core.cpp
)
if(APPLE)
    list(APPEND CORE_SOURCES ${CMAKE_SOURCE_DIR}/src/core/profiling/gpu_telemetry_apple.mm)
endif()

# Create core static library
add_library(core STATIC ${CORE_SOURCES} ${CORE_HEADERS})

# Public include directories
target_include_directories(core PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/msplat
    ${CMAKE_SOURCE_DIR}  # For third-party includes
    ${CMAKE_SOURCE_DIR}/third-party/glm
    ${CMAKE_SOURCE_DIR}/third-party/spdlog/include
    ${CMAKE_SOURCE_DIR}/third-party/mimalloc/include
)

# Require C++20 for C++ files and C11 for C files
target_compile_features(core PUBLIC cxx_std_20)
set_property(TARGET core PROPERTY C_STANDARD 11)
set_property(TARGET core PROPERTY C_STANDARD_REQUIRED ON)

# Add MSVC-specific flags
if(MSVC)
    target_compile_options(core PUBLIC /utf-8)
endif()

# Configure mimalloc for static linking
target_compile_definitions(core PRIVATE
    MI_STATIC_LIB
    MI_BUILD_SHARED=OFF
)

# std::pmr Detection
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX_FLAGS}")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_REQUIRED_FLAGS "-std=c++20")
endif()

check_cxx_source_compiles("
    #include <memory_resource>
    int main() {
        std::pmr::memory_resource* mr = std::pmr::get_default_resource();
        (void)mr;
        return 0;
    }
" MSPLAT_HAS_STD_PMR)

if(MSPLAT_USE_STD_CONTAINERS)
    # Explicitly requested std containers
    target_compile_definitions(core PUBLIC MSPLAT_USE_STD_CONTAINERS)
    message(STATUS "Container mode: std containers (explicitly requested)")
elseif(MSPLAT_HAS_STD_PMR)
    # std::pmr available, use custom pmr containers
    target_compile_definitions(core PUBLIC MSPLAT_HAS_STD_PMR=1)
    message(STATUS "Container mode: pmr containers")
else()
    # std::pmr not available, fall back to std containers
    target_compile_definitions(core PUBLIC MSPLAT_USE_STD_CONTAINERS)
    # Windows static linking doesn't support malloc override, requires DLL mode
    if(NOT WIN32)
        target_compile_definitions(core PRIVATE MI_OVERRIDE MI_MALLOC_OVERRIDE)
        message(STATUS "Container mode: std containers with mimalloc override (std::pmr not available)")
    else()
        message(STATUS "Container mode: std containers (std::pmr not available, Windows no override)")
    endif()
endif()

# ============================================================================
# Parallel CPU Sorting Configuration
# ============================================================================

option(MSPLAT_CPU_SORT_PARALLEL "Enable parallel CPU sorting" ON)

# Auto-detect std::execution support
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX_FLAGS}")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_REQUIRED_FLAGS "-std=c++20")
endif()

check_cxx_source_compiles("
    #include <execution>
    #include <algorithm>
    #include <vector>
    int main() {
        std::vector<int> v{3,1,2};
        std::sort(std::execution::par_unseq, v.begin(), v.end());
        return 0;
    }
" MSPLAT_HAS_STD_EXECUTION)

# Option to enable std::execution parallel policies (default based on detection)
option(MSPLAT_ENABLE_STD_PAR_SORT "Use std::execution parallel policies for sorting" ${MSPLAT_HAS_STD_EXECUTION})

if(MSPLAT_CPU_SORT_PARALLEL)
    target_compile_definitions(core PUBLIC MSPLAT_CPU_SORT_PARALLEL=1)
    message(STATUS "Parallel CPU sorting: ENABLED")
else()
    message(STATUS "Parallel CPU sorting: DISABLED")
endif()

if(MSPLAT_ENABLE_STD_PAR_SORT)
    target_compile_definitions(core PUBLIC MSPLAT_ENABLE_STD_PAR_SORT=1)
    message(STATUS "std::execution parallel policies: ENABLED")
else()
    message(STATUS "std::execution parallel policies: DISABLED")
endif()

# Link GLM (header-only, so just for interface)
target_link_libraries(core PUBLIC)

# Link psapi for memory profiling on Windows
if(WIN32)
    target_link_libraries(core PUBLIC psapi)
endif()

# Non-root GPU utilization & thermal telemetry on macOS (IOKit IOAccelerator + NSProcessInfo)
if(APPLE)
    target_link_libraries(core PUBLIC "-framework IOKit" "-framework Foundation")
endif()

# The NDK's own libraries
if(ANDROID)
    target_link_libraries(core PUBLIC android log)
endif()

# Set target properties
set_target_properties(core PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)