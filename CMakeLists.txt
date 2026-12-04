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

add_library(parlib src/reduce.cpp src/scan.cpp)
target_include_directories(parlib PUBLIC include)
target_link_libraries(parlib PUBLIC OpenMP::OpenMP_CXX)
target_link_options(parlib PUBLIC ${OpenMP_CXX_FLAGS})
target_compile_options(parlib PRIVATE -Wall -Wextra)

add_executable(bench benchmarks/bench.cpp)
target_link_libraries(bench PRIVATE parlib)

enable_testing()
add_executable(test_reduce tests/test_reduce.cpp)
target_link_libraries(test_reduce PRIVATE parlib)
add_test(NAME reduce COMMAND test_reduce)
