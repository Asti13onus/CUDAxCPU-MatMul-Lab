#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "kernels.hpp" // Now includes all necessary function declarations
#include "utils.hpp"

static void usage(const char *prog) {
  std::cout << "Usage: " << prog << " [--size N] [--tile T] [--repeats R]\n"
            << "  --size N      : matrix dimension (N x N). default 1024\n"
            << "  --tile T      : tile size for tiled kernels. default 32\n"
            << "  --repeats R   : kernel repeats for averaging. default 5\n"
            << "Example: " << prog << " --size 2048 --tile 32 --repeats 5\n";
}

static double secs_to_gflops(double secs, int N) {
  if (secs <= 0)
    return 0.0;
  double flops = 2.0 * (double)N * (double)N * (double)N; // 2*N^3
  return flops / (secs * 1e9);
}

int main(int argc, char **argv) {
  int N = 1024;
  int tile = 32;
  int repeats = 5;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
      N = atoi(argv[++i]);
      continue;
    }
    if (strcmp(argv[i], "--tile") == 0 && i + 1 < argc) {
      tile = atoi(argv[++i]);
      continue;
    }
    if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
      repeats = atoi(argv[++i]);
      continue;
    }
    if (strcmp(argv[i], "--help") == 0) {
      usage(argv[0]);
      return 0;
    }
  }

  std::cout << "Matrix multiply architecture test\n";
  std::cout << "N=" << N << " tile=" << tile << " repeats=" << repeats
            << "\n\n";

  size_t bytes = (size_t)N * (size_t)N * sizeof(float);

  // allocate host matrices
  std::vector<float> A(N * N), B(N * N), C(N * N), Cref(N * N);
  rand_matrix(A, N, 1337);
  rand_matrix(B, N, 4242);

  // --- CPU Benchmarks ---

  const int N_NAIVE_MAX = 1024;
  double t_cpu_ref;

  // 1. Reference Calculation: Conditional based on N size
  std::fill(Cref.begin(), Cref.end(), 0.0f);
  {
    Timer t;
    t.reset();

    if (N <= N_NAIVE_MAX) {
      // For small N, use Naive for the most accurate baseline
      cpu_naive(A, B, Cref, N);
      t_cpu_ref = t.secs();
      std::cout << "CPU Naive (Ref)   : " << t_cpu_ref
                << " s, GFLOPS = " << secs_to_gflops(t_cpu_ref, N)
                << ", max_err = 0.0" << "\n";
    } else {
      // For large N, use Blocked for speed and print skip message
      std::cout << "Skipping CPU Naive reference calculation (N > "
                << N_NAIVE_MAX << "). Using CPU Blocked instead.\n";
      cpu_blocked(A, B, Cref, N, 64);
      t_cpu_ref = t.secs();
      std::cout << "CPU Blocked (Ref) : " << t_cpu_ref
                << " s, GFLOPS = " << secs_to_gflops(t_cpu_ref, N)
                << ", max_err = 0.0" << "\n";
    }
  }

  // 2. CPU Blocked Benchmark (Always run and report)
  std::fill(C.begin(), C.end(), 0.0f);
  {
    Timer t;
    t.reset();
    cpu_blocked(A, B, C, N, 64);
    double t_cpu_block = t.secs();
    // Compare against Cref (which is Naive for small N, Blocked for large N)
    std::cout << "CPU Blocked       : " << t_cpu_block
              << " s, GFLOPS = " << secs_to_gflops(t_cpu_block, N)
              << ", max_err = " << max_abs_err(Cref, C, N) << "\n";
  }

  // 3. CPU OpenMP Benchmark (uses Cref as ground truth)
  std::fill(C.begin(), C.end(), 0.0f);
  {
    Timer t;
    t.reset();
    cpu_omp(A, B, C, N, 64);
    double t_cpu_omp = t.secs();
    std::cout << "CPU OpenMP        : " << t_cpu_omp
              << " s, GFLOPS = " << secs_to_gflops(t_cpu_omp, N)
              << ", max_err = " << max_abs_err(Cref, C, N) << "\n";
  }

  // --- GPU Benchmarks ---

  // Declare host vector Cgpu to store GPU results
  std::vector<float> Cgpu(N * N);
  double ms_gpu; // Variable to store time in milliseconds

  // Declare device pointers dA, dB, dC
  float *dA = nullptr, *dB = nullptr, *dC = nullptr;

  // Allocate device memory and copy host A and B using the helper
  gpu_alloc_and_copy(&dA, &dB, &dC, A.data(), B.data(), bytes);

  // 4. GPU Naive Benchmark
  std::fill(Cgpu.begin(), Cgpu.end(), 0.0f);

  run_gpu_naive(dA, dB, dC, N, repeats, ms_gpu);
  gpu_copy_back(Cgpu.data(), dC, bytes);

  std::cout << "GPU Naive         : " << ms_gpu
            << " ms, GFLOPS = " << secs_to_gflops(ms_gpu / 1000.0, N)
            << ", max_err = " << max_abs_err(Cref, Cgpu, N) << "\n";

  // 5. GPU Warp Shuffle Benchmark
  std::fill(Cgpu.begin(), Cgpu.end(), 0.0f);

  run_gpu_warp_shuffle(dA, dB, dC, N, repeats, ms_gpu);
  gpu_copy_back(Cgpu.data(), dC, bytes);

  std::cout << "GPU Warp Shuf     : " << ms_gpu
            << " ms, GFLOPS = " << secs_to_gflops(ms_gpu / 1000.0, N)
            << ", max_err = " << max_abs_err(Cref, Cgpu, N) << "\n";

  // 6. GPU Tiled Transposed Benchmark
  std::fill(Cgpu.begin(), Cgpu.end(), 0.0f);

  run_gpu_tiled_transposed(dA, dB, dC, N, tile, repeats, ms_gpu);
  gpu_copy_back(Cgpu.data(), dC, bytes);

  std::cout << "GPU Tiled Tr      : " << ms_gpu
            << " ms, GFLOPS = " << secs_to_gflops(ms_gpu / 1000.0, N)
            << ", max_err = " << max_abs_err(Cref, Cgpu, N) << "\n";

  // Free all device buffers
  gpu_free_all(dA, dB, dC);

  return 0;
}
