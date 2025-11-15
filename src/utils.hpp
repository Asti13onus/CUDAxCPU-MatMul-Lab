#pragma once
#include <bits/stdc++.h>

struct Timer {
  using clock = std::chrono::high_resolution_clock;
  std::chrono::time_point<clock> t0;
  void reset() { t0 = clock::now(); }
  double secs() {
    return std::chrono::duration<double>(clock::now() - t0).count();
  }
};
inline void rand_matrix(std::vector<float> &M, int N, unsigned seed = 123) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  for (int i = 0; i < N * N; ++i)
    M[i] = d(rng);
}

inline float max_abs_err(const std::vector<float> &A,
                         const std::vector<float> &B, int N) {
  float mx = 0.0f;
  for (int i = 0; i < N * N; ++i) {
    // compute difference as float explicitly
    float diff = std::fabs(
        A[i] - B[i]); // std::fabs has float overload once <cmath> is included
    mx = std::max(mx, diff);
  }
  return mx;
}
