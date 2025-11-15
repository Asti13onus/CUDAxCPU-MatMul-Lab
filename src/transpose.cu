#include "utils.cuh"
#include "utils.hpp"
#include <cuda_runtime.h>

__global__ void transpose_kernel(const float *in, float *out, int N) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < N && y < N)
    out[x * N + y] = in[y * N + x];
}

void device_transpose(const float *d_in, float *d_out, int N) {
  dim3 block(16, 16);
  dim3 grid((N + 15) / 16, (N + 15) / 16);
  transpose_kernel<<<grid, block>>>(d_in, d_out, N);
  cudaDeviceSynchronize();
}
