cmake_minimum_required(VERSION 3.20)
project(seq_change_conformal VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SCC_BUILD_TESTS "Build Catch2 unit & statistical tests" ON)
option(SCC_BUILD_BENCHMARKS "Build Google Benchmark suite" ON)
option(SCC_BUILD_PYTHON "Build nanobind Python bindings" OFF)

# 1. Core Header-Only Library Target (Zero external dependencies)
add_library(seq_change_conformal INTERFACE)
target_include_directories(seq_change_conformal INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

include(FetchContent)
set(GH "https://github.com")

# 2. Unit & Statistical Property Tests (Catch2 v3.7.1)
if(SCC_BUILD_TESTS)
    FetchContent_Declare(
            Catch2
            GIT_REPOSITORY "${GH}/catchorg/Catch2.git"
            GIT_TAG v3.7.1
            GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(scc_tests tests/test_math_and_alloc.cpp)
    target_link_libraries(scc_tests PRIVATE seq_change_conformal Catch2::Catch2WithMain)
    if(NOT MSVC)
        target_compile_options(scc_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    enable_testing()
    include(CTest)
    include(Catch)
    catch_discover_tests(scc_tests)
endif()

# 3. Microbenchmarks (Google Benchmark v1.9.1)
if(SCC_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
            googlebenchmark
            GIT_REPOSITORY "${GH}/google/benchmark.git"
            GIT_TAG v1.9.1
            GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(googlebenchmark)

    add_executable(latency_bench benchmarks/latency_bench.cpp)
    target_link_libraries(latency_bench PRIVATE seq_change_conformal benchmark::benchmark)

    if(MSVC)
        target_compile_options(latency_bench PRIVATE /W4 /O2)
    else()
        target_compile_options(latency_bench PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(latency_bench PRIVATE $<$<CONFIG:Release>:-O3 -march=native>)
    endif()
endif()

# 4. Python Bindings (nanobind v2.4.0)
if(SCC_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    FetchContent_Declare(
            nanobind
            GIT_REPOSITORY "${GH}/wjakob/nanobind.git"
            GIT_TAG v2.4.0
            GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(nanobind)

    nanobind_add_module(_scc_core python/bindings.cpp)
    target_link_libraries(_scc_core PRIVATE seq_change_conformal)
endif()
