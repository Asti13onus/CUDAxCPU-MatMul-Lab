#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

inline void gpuCheck(cudaError_t e, const char *msg = nullptr) {
  if (e != cudaSuccess) {
    fprintf(stderr, "GPU Error: %s : %s\n", cudaGetErrorString(e),
            msg ? msg : "");
    exit(1);
  }
}
