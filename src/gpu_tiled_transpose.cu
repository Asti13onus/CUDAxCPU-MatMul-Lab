#include "utils.cuh"      // CUDA-only helpers
#include "utils.hpp"      // allowed
#include <cuda_runtime.h> // optional but common

// Extern declaration for the transpose function, assumed to exist elsewhere.
extern void device_transpose(const float *B, float *Btr, int N);

/**
 * Tiled Matrix Multiplication kernel C = A * B, assuming B is pre-transposed
 * (Btr). The computation performed is: C[row, col] = sum( A[row, k] * Btr[col,
 * k] ) This is a Row(A) . Row(Btr) dot product.
 */
template <int TILE>
__global__ void matmul_tiled_transposed(const float *A, const float *Btr,
                                        float *C, int N) {
  // Shared memory for tiles of A and Btr.
  // As[row_in_C][k_dim]
  // Bs[col_in_C][k_dim]
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int bx = blockIdx.x, by = blockIdx.y;
  int tx = threadIdx.x, ty = threadIdx.y;

  // Global coordinates for the C element being computed (C[row, col])
  int row = by * TILE + ty; // A row index
  int col = bx * TILE + tx; // Btr row index (C column index)

  float sum = 0.0f;

  // Loop over blocks in the K (inner) dimension
  for (int m = 0; m < (N + TILE - 1) / TILE; ++m) {
    // -------------------------------------------------------------------------
    // 1. Load data from Global Memory to Shared Memory
    // -------------------------------------------------------------------------

    // A Load: K-dimension index determined by tx (Shared Col Index)
    int aRow = row;
    int aCol = m * TILE + tx;

    // Btr Load:
    int bRow = col; // Row index of B^T (C column index)

    // *** CRITICAL FIX ***
    // The K-dimension index for Btr must be determined by 'ty' so that
    // when stored in shared memory at Bs[tx][ty], the 'ty' index aligns with
    // the final consumption loop index 'k'.
    int bCol = m * TILE + ty;

    // Load A tile:
    // As[SharedRow=ty][SharedCol=tx]
    As[ty][tx] = (aRow < N && aCol < N) ? A[aRow * N + aCol] : 0.0f;

    // Load Btr tile:
    // Bs[SharedRow=tx (C col)][SharedCol=ty (K-dim)]
    Bs[tx][ty] = (bRow < N && bCol < N) ? Btr[bRow * N + bCol] : 0.0f;

    // Synchronization: Wait for all threads to finish loading the current tile
    __syncthreads();

    // -------------------------------------------------------------------------
    // 2. Compute Dot Product (consumes the shared data)
    // -------------------------------------------------------------------------
#pragma unroll
    for (int k = 0; k < TILE; ++k) {
      // Both As[ty][k] and Bs[tx][k] now correctly access the same K-dimension
      // index 'k'.
      sum += As[ty][k] * Bs[tx][k];
    }

    // Synchronization: Wait for all threads to finish computing
    // before the next iteration overwrites shared memory
    __syncthreads();
  }

  // Write final result to Global Memory
  if (row < N && col < N)
    C[row * N + col] = sum;
}

// -----------------------------------------------------------------------------
// Host Wrapper Function (No change needed here, provided for completeness)
// -----------------------------------------------------------------------------
extern "C" void run_gpu_tiled_transposed(const float *A, const float *B,
                                         float *C, int N, int tile, int repeats,
                                         double &ms) {
  size_t bytes = (size_t)N * N * sizeof(float);
  float *dBtr;

  // 1. Transpose B on device
  gpuCheck(cudaMalloc(&dBtr, bytes));
  device_transpose(B, dBtr, N); // Assumes device_transpose exists

  dim3 block(tile, tile);
  dim3 grid((N + tile - 1) / tile, (N + tile - 1) / tile);

  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);

  // First warm-up run
  if (tile == 16)
    matmul_tiled_transposed<16><<<grid, block>>>(A, dBtr, C, N);
  else if (tile == 32)
    matmul_tiled_transposed<32><<<grid, block>>>(A, dBtr, C, N);
  else if (tile == 8)
    matmul_tiled_transposed<8><<<grid, block>>>(A, dBtr, C, N);
  else
    matmul_tiled_transposed<16><<<grid, block>>>(A, dBtr, C, N);

  cudaDeviceSynchronize();

  cudaEventRecord(s);
  for (int i = 0; i < repeats; ++i) {
    if (tile == 16)
      matmul_tiled_transposed<16><<<grid, block>>>(A, dBtr, C, N);
    else if (tile == 32)
      matmul_tiled_transposed<32><<<grid, block>>>(A, dBtr, C, N);
    else if (tile == 8)
      matmul_tiled_transposed<8><<<grid, block>>>(A, dBtr, C, N);
  }
  cudaEventRecord(e);
  cudaEventSynchronize(e);

  float msf;
  cudaEventElapsedTime(&msf, s, e);
  ms = msf / repeats;

  cudaFree(dBtr);
  cudaEventDestroy(s);
  cudaEventDestroy(e);
}
