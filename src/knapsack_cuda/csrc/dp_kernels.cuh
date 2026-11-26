// CUDA __global__ wrappers around the shared kernel bodies (dp_bodies.h).
// Torch-free on purpose, so the kernels can be compiled on their own.
#pragma once

#include <cstdint>

#include "dp_bodies.h"

namespace kc {

struct CudaCtx {
  int64_t block;
  int tid;
  int nthreads;
  __device__ __forceinline__ void sync() const { __syncthreads(); }
};

__device__ __forceinline__ CudaCtx cuda_ctx() {
  return CudaCtx{static_cast<int64_t>(blockIdx.x), static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x)};
}

// Largest block the launchers use. __launch_bounds__ makes the compiler keep
// the block kernels within the register budget of a 1024-thread block on any
// toolkit version, so wide launches cannot fail with "too many resources".
#define KC_MAX_BLOCK 1024

// Threads per block: an explicit override, else the next power of two of the
// row width clamped to [32, 1024] (always a multiple of the warp size).
inline int threads_for_width(int64_t width, int64_t threads_per_block) {
  if (threads_per_block > 0) return static_cast<int>(threads_per_block);
  int threads = 32;
  while (threads < width && threads < KC_MAX_BLOCK) threads *= 2;
  return threads;
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) value_kernel(const T* theta, const int64_t* weights, int64_t n, int64_t C, T gamma, int constraint,
                             int reg, T* V, T* Q, T* v_final) {
  value_body(cuda_ctx(), theta, weights, n, C, gamma, constraint, reg, V, Q, v_final);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) layer_kernel(const T* Q, const int64_t* weights, int64_t n, int64_t C, T* E) {
  layer_body(cuda_ctx(), Q, weights, n, C, E);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) rowdot_y_kernel(const T* E, const T* Q, int64_t n, int64_t C, T* y) {
  extern __shared__ unsigned char kc_shared[];
  rowdot_y_body(cuda_ctx(), E, Q, n, C, y, reinterpret_cast<T*>(kc_shared));
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) vdot_kernel(const T* Q, const int64_t* weights, const T* z, int64_t n, int64_t C, T* Vd) {
  vdot_body(cuda_ctx(), Q, weights, z, n, C, Vd);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) edot_kernel(const T* Q, const T* E, const T* Vd, const int64_t* weights, const T* z, int64_t n,
                            int64_t C, T gamma, int reg, T* Ed) {
  edot_body(cuda_ctx(), Q, E, Vd, weights, z, n, C, gamma, reg, Ed);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK) rowdot_vjp_kernel(const T* Q, const T* E, const T* Vd, const T* Ed, const int64_t* weights,
                                  const T* z, int64_t n, int64_t C, T gamma, int reg, T* out) {
  extern __shared__ unsigned char kc_shared[];
  rowdot_vjp_body(cuda_ctx(), Q, E, Vd, Ed, weights, z, n, C, gamma, reg, out, reinterpret_cast<T*>(kc_shared));
}

template <class T>
__global__ void sample_kernel(const T* Q, const int64_t* weights, const T* noise, T* out, int64_t batch, int64_t n,
                              int64_t C, int64_t S) {
  sample_body(cuda_ctx(), Q, weights, noise, out, batch, n, C, S);
}

// Forces instantiation of every kernel (used by the nvcc compile check).
template <class T>
void instantiate_all() {
  (void)&value_kernel<T>;
  (void)&layer_kernel<T>;
  (void)&rowdot_y_kernel<T>;
  (void)&vdot_kernel<T>;
  (void)&edot_kernel<T>;
  (void)&rowdot_vjp_kernel<T>;
  (void)&sample_kernel<T>;
}

}  // namespace kc
