#include "utils.hpp"
#include <omp.h>

void cpu_omp(const std::vector<float> &A, const std::vector<float> &B,
             std::vector<float> &C, int N, int Bsize) {
#pragma omp parallel for collapse(2)
  for (int ii = 0; ii < N; ii += Bsize)
    for (int jj = 0; jj < N; jj += Bsize)
      for (int kk = 0; kk < N; kk += Bsize)
        for (int i = ii; i < std::min(ii + Bsize, N); ++i)
          for (int k = kk; k < std::min(kk + Bsize, N); ++k) {
            float a = A[i * N + k];
            for (int j = jj; j < std::min(jj + Bsize, N); ++j)
              C[i * N + j] += a * B[k * N + j];
          }
}
