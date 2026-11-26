// Portability layer shared by the CUDA kernels and their CPU emulation.
//
// Kernel *bodies* (dp_bodies.h) are written against a block context `ctx` with
//   int64_t ctx.block;   // block index in the launch grid
//   int     ctx.tid;     // thread index inside the block
//   int     ctx.nthreads;// threads per block
//   void    ctx.sync();  // block-wide barrier (__syncthreads on the GPU)
// and never touch threadIdx/blockIdx directly, so the same source runs on the
// GPU (dp_kernels.cuh) and on the CPU emulator (dp_emulate.cpp).
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define KC_HD __host__ __device__ __forceinline__
#define KC_D __device__ __forceinline__
#else
#define KC_HD inline
#define KC_D inline
#endif

// Codes shared with the Python side (same values as numba_opt).
#define KC_KNAPSACK 0
#define KC_TOPK 1
#define KC_SHANNON 0
#define KC_GINI 1
#define KC_TSALLIS 2

namespace kc {

// INFINITY (not std::numeric_limits) so the same code is valid in device functions.
template <class T>
KC_HD T neg_inf() {
  return -static_cast<T>(INFINITY);
}

KC_HD float kexp(float x) { return expf(x); }
KC_HD double kexp(double x) { return exp(x); }
KC_HD float klog(float x) { return logf(x); }
KC_HD double klog(double x) { return log(x); }
KC_HD float ksqrt(float x) { return sqrtf(x); }
KC_HD double ksqrt(double x) { return sqrt(x); }
KC_HD float kpow15(float x) { return x * sqrtf(x); }
KC_HD double kpow15(double x) { return x * sqrt(x); }

template <class T>
KC_HD T kmin(T a, T b) {
  return a < b ? a : b;
}
template <class T>
KC_HD T kmax(T a, T b) {
  return a > b ? a : b;
}

// Offset of cell (b, i, c) in a row-major (B, n+1, width) table. 64-bit on
// purpose: B * (n+1) * (C+1) exceeds 2^31 for the large training configs.
KC_HD int64_t table_offset(int64_t b, int64_t i, int64_t c, int64_t n, int64_t width) {
  return (b * (n + 1) + i) * width + c;
}

}  // namespace kc
