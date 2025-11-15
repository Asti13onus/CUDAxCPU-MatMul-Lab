cmake_minimum_required(VERSION 3.18)

project(matmul_arch
    LANGUAGES CXX CUDA
)

# Use C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenMP support
find_package(OpenMP REQUIRED)

# Generate compile_commands.json for clangd / LSP
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Optimize host code
add_compile_options(-O3 -march=native)

# CUDA settings
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA Architecture (you can add/change depending on GPU)
set(CMAKE_CUDA_ARCHITECTURES 75 86)

# Allow device linking + multiple CU files (fixes cross-CU calls)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)

# Gather source files (Using file(GLOB) is generally discouraged but kept here)
file(GLOB SRC_CPP src/*.cpp)
file(GLOB SRC_CU src/*.cu)

add_executable(matmul
    ${SRC_CPP}
    ${SRC_CU}
)

# Host flags for nvcc
target_compile_options(matmul PRIVATE 
    # Use fast math for CUDA compilation
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    # Add OpenMP compiler flag for C++ files
    $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
)

# Link CUDA runtime, cuBLAS, and crucially, OpenMP
target_link_libraries(matmul
    PUBLIC
        cuda
        cudart
        # This resolves the 'undefined reference' errors by including the necessary 
        # C/CUDA object files in the final link command run by NVCC.
        # It also links the required CUDA runtime and cuBLAS.
        cublas
        # Add OpenMP linkage
        OpenMP::OpenMP_CXX 
)
