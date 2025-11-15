#include "utils.cuh"      // CUDA-only helpers
#include "utils.hpp"      // allowed
#include <cuda_runtime.h> // optional but common

__global__ void matmul_warp_shuffle(const float *A, const float *B, float *C,
                                    int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  float acc = 0.0f;
  for (int k = 0; k < N; k++) {
    float aval = A[row * N + k];
    float bval = B[k * N + col];
    acc += aval * bval;
  }

  if (row < N && col < N)
    C[row * N + col] = acc;
}

extern "C" void run_gpu_warp_shuffle(const float *A, const float *B, float *C,
                                     int N, int repeats, double &ms) {
  dim3 block(32, 4);
  dim3 grid((N + 31) / 32, (N + 3) / 4);

  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);

  matmul_warp_shuffle<<<grid, block>>>(A, B, C, N);
  cudaDeviceSynchronize();

  cudaEventRecord(s);
  for (int i = 0; i < repeats; ++i)
    matmul_warp_shuffle<<<grid, block>>>(A, B, C, N);
  cudaEventRecord(e);
  cudaEventSynchronize(e);

  float msf;
  cudaEventElapsedTime(&msf, s, e);
  ms = msf / repeats;
}
