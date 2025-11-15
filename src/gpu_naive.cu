#include "utils.cuh" // CUDA-only helpers
#include "utils.hpp" // allowed
#include <cuda.h>
#include <cuda_runtime.h> // optional but common

__global__ void matmul_naive(const float *A, const float *B, float *C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < N && col < N) {
    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
      sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
  }
}

extern "C" void run_gpu_naive(const float *A, const float *B, float *C, int N,
                              int repeats, double &ms) {
  dim3 block(16, 16);
  dim3 grid((N + 15) / 16, (N + 15) / 16);

  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);

  matmul_naive<<<grid, block>>>(A, B, C, N);
  cudaDeviceSynchronize();

  cudaEventRecord(s);
  for (int i = 0; i < repeats; ++i)
    matmul_naive<<<grid, block>>>(A, B, C, N);
  cudaEventRecord(e);
  cudaEventSynchronize(e);

  float msf;
  cudaEventElapsedTime(&msf, s, e);
  ms = msf / repeats;
}
