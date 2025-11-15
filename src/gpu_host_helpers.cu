#include "utils.cuh"
#include <cuda_runtime.h>

// Allocate GPU buffers and copy host A and B to device
extern "C" {
void gpu_alloc_and_copy(float **dA, float **dB, float **dC, const float *A,
                        const float *B, size_t bytes) {
  gpuCheck(cudaMalloc((void **)dA, bytes), "malloc A");
  gpuCheck(cudaMalloc((void **)dB, bytes), "malloc B");
  gpuCheck(cudaMalloc((void **)dC, bytes), "malloc C");

  gpuCheck(cudaMemcpy(*dA, A, bytes, cudaMemcpyHostToDevice), "copy A");
  gpuCheck(cudaMemcpy(*dB, B, bytes, cudaMemcpyHostToDevice), "copy B");
}

// Copy device C back to host
void gpu_copy_back(float *hC, float *dC, size_t bytes) {
  gpuCheck(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost), "copy C back");
}

// Free all three GPU buffers
void gpu_free_all(float *dA, float *dB, float *dC) {
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
}

// Synchronize the device
void gpu_sync_device() {
  gpuCheck(cudaDeviceSynchronize(), "device synchronization");
}
}
