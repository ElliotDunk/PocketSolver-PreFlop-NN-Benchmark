cmake_minimum_required(VERSION 4.2)
project(PocketSolver_PreFlop_NN_Benchmark)

set(CMAKE_CXX_STANDARD 20)

include_directories(/usr/local/include)
link_directories(/usr/local/lib)

add_executable(PocketSolver_PreFlop_NN_Benchmark main.cpp)

target_compile_options(PocketSolver_PreFlop_NN_Benchmark PRIVATE
        -O3
        -march=haswell
        -mtune=haswell
        -ffast-math
        -funroll-loops
)

target_link_libraries(PocketSolver_PreFlop_NN_Benchmark PRIVATE onnxruntime)
