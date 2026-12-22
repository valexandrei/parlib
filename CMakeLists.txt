cmake_minimum_required(VERSION 3.16)
project(parlib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Benchmark-urile fara optimizari sunt inutile: implicit Release (-O3)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_library(parlib src/reduce.cpp src/scan.cpp src/sort.cpp
        src/msort.cpp
        src/matmul.cpp
        src/bfs.cpp
        src/thread_pool.cpp
        src/pool_algos.cpp)
target_include_directories(parlib PUBLIC include)
target_link_libraries(parlib PUBLIC OpenMP::OpenMP_CXX Threads::Threads)
target_link_options(parlib PUBLIC ${OpenMP_CXX_FLAGS})
target_compile_options(parlib PRIVATE -Wall -Wextra)

add_executable(bench benchmarks/bench.cpp
        include/parlib/msort.h
        include/parlib/matmul.h
        include/parlib/bfs.h
        include/parlib/thread_pool.h
        include/parlib/parallel_for.h
        include/parlib/pool_algos.h
        benchmarks/bench_pool.h)
target_link_libraries(bench PRIVATE parlib)

enable_testing()

add_executable(test_reduce tests/test_reduce.cpp)
target_link_libraries(test_reduce PRIVATE parlib)
add_test(NAME reduce COMMAND test_reduce)

add_executable(test_scan tests/test_scan.cpp)
target_link_libraries(test_scan PRIVATE parlib)
add_test(NAME scan COMMAND test_scan)

add_executable(test_sort tests/testsort.cpp)
target_link_libraries(test_sort PRIVATE parlib)
add_test(NAME sort COMMAND test_sort)

add_executable(test_matmul tests/test_matmul.cpp)
target_link_libraries(test_matmul PRIVATE parlib)
add_test(NAME matmul COMMAND test_matmul)

add_executable(test_bfs tests/test_bfs.cpp)
target_link_libraries(test_bfs PRIVATE parlib)
add_test(NAME bfs COMMAND test_bfs)

add_executable(test_msort tests/test_msort.cpp)
target_link_libraries(test_msort PRIVATE parlib)
add_test(NAME msort COMMAND test_msort)

add_executable(test_thread_pool tests/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE parlib)
add_test(NAME thread_pool COMMAND test_thread_pool)