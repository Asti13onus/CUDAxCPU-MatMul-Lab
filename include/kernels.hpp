#pragma once
#include <vector>

// CPU implementations (standard C++ linkage)
void cpu_naive(const std::vector<float> &A, const std::vector<float> &B,
               std::vector<float> &C, int N);

void cpu_blocked(const std::vector<float> &A, const std::vector<float> &B,
                 std::vector<float> &C, int N, int Bsize);

void cpu_omp(const std::vector<float> &A, const std::vector<float> &B,
             std::vector<float> &C, int N, int Bsize);

// GPU implementations (C-linkage required for C++ caller)
extern "C" {
void run_gpu_naive(const float *A, const float *B, float *C, int N, int repeats,
                   double &ms);

void device_transpose(const float *d_in, float *d_out, int N);

void run_gpu_tiled_transposed(const float *A, const float *B, float *C, int N,
                              int tile, int repeats, double &ms);

void run_gpu_warp_shuffle(const float *A, const float *B, float *C, int N,
                          int repeats, double &ms);

void run_gpu_wmma_stub(const float *A, const float *B, float *C, int N,
                       int repeats, double &ms);

void gpu_alloc_and_copy(float **dA, float **dB, float **dC, const float *hA,
                        const float *hB, size_t bytes);
void gpu_copy_back(float *hC, float *dC, size_t bytes);
void gpu_free_all(float *dA, float *dB, float *dC);
void gpu_sync_device(); // Added for completeness
}
