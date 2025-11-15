# Advanced Matrix Multiplication Benchmarks (CUDA & CPU)

This repository contains various implementations of $N \times N$ matrix multiplication kernels designed for a course in Advanced Computer Systems Architecture. It includes implementations for:

CPU: Naive, Blocked, and OpenMP-parallelized.

GPU (CUDA): Naive (Global Memory), Warp Shuffled, and a highly-optimized Tiled & Transposed kernel using Shared Memory.

The project uses a Python script (benchmark_sweep.py) to systematically measure performance across different matrix sizes ($N$) and CUDA tile sizes, logging all data to a CSV file.

⚠️ Hardware and Software Requirements

Your executable is a CUDA hybrid application and requires a CUDA-enabled system to run.

NVIDIA GPU: A dedicated NVIDIA graphics card with modern Compute Capability (ideally 7.0 or higher).

CUDA Toolkit: Version 11.x or newer is recommended.

GCC/G++: A modern C++ compiler (v11+).

Python 3: Required for running the benchmarking sweep script.

🛠️ Reproduction Guide

## Step 1: Clone the Repository

> git clone matmul
> cd matmul

## Step 2: Building the Executable

This project must be compiled using the NVIDIA CUDA Compiler (nvcc) for the .cu files, and then linked with the C++ host code.

Navigate into the build directory and run:
> cmake ..
> make


### Verify the executable exists
In the ``build`` directory:

> ls -l matmul


If your build system uses explicit flags, ensure you compile with OpenMP support (for the CPU benchmark) and for a compute capability compatible with your GPU (e.g., sm_86 for RTX 30 series):

Example Manual Compilation Command (Adjust paths and capability as needed)
nvcc -std=c++17 main.cpp kernels.cu -o matmul -Xcompiler -fopenmp -arch=sm_86


## Step 3: Running the Full Benchmark Sweep

The benchmark_sweep.py script will iterate through the following parameters and execute ./matmul:

Matrix Size (N): 512, 1024, 2048, 4096, 8192

Tile Size (T): 8, 16, 32

Repeats: 5 (for time averaging)

Run the script from the root directory:

python3 benchmark_sweep.py


This will generate a file named matmul_benchmark_results.csv containing all time, GFLOPS, and error data for every kernel across all sweep configurations.

## Step 4: Deep Architectural Profiling (Nsight Compute)

To analyze the underlying architectural bottlenecks of the most optimized kernel (e.g., Shared Memory Conflicts), you must use the NVIDIA Nsight Compute profiler.

For this example, we will profile the GPU Tiled Transposed kernel at $N=4096$ with $TILE=32$.

Execute the Profiler:

nv-nsight-cu-cli --set full --kernel-regex 'matmul_tiled_transposed' ./matmul --size 4096 --tile 32 --repeats 1 > tiled_profile_4096.txt


Analyze tiled_profile_4096.txt: Review the output file, focusing on the Shared Memory Conflicts, DRAM Throughput, and Occupancy metrics to understand the architectural reasons for the kernel's performance.
