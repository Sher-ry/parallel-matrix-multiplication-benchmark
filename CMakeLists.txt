cmake_minimum_required(VERSION 3.16)
project(parallel_matrix_multiplication_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_NATIVE_OPT "Enable -march=native for AVX2/FMA on host CPU" ON)

find_package(Threads REQUIRED)

add_executable(matmul_bench
    src/main.cpp
    src/matrix.cpp
    src/sys_info.cpp
    src/thread_pool.cpp
    src/kernels.cpp
    src/benchmark.cpp
)

target_include_directories(matmul_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(matmul_bench PRIVATE Threads::Threads)

target_compile_options(matmul_bench PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

if(ENABLE_NATIVE_OPT)
    target_compile_options(matmul_bench PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()
