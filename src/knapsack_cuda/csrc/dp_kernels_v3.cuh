// CUDA grid kernels of cuda_v3: one instance spans `tiles` consecutive blocks.
// Torch-free on purpose, so the kernels can be compiled on their own.
//
// The kernels must be launched with cudaLaunchCooperativeKernel and a grid of
// batch * tiles blocks that can all be resident at once (the launcher checks
// the occupancy-based capacity first). The grid context presents the same
// interface as the block and warp group contexts, so the v2 bodies run
// unchanged: tid and nthreads span the whole virtual group, sync() is
// grid.sync() (which also orders global memory), warps and reduction slots are
// per block, and row sums go to partials[index * tiles + tile].
#pragma once

#include <cooperative_groups.h>

#include <cstdint>

#include "dp_bodies_v2.h"
#include "dp_launch.h"

namespace kc {

struct CudaGridCtx {
  int64_t instance;
  int tid;
  int nthreads;
  int tiles;
  void* partials;
  static constexpr int warp_width = 32;

  __device__ __forceinline__ void sync() const { cooperative_groups::this_grid().sync(); }
  __device__ __forceinline__ int lane() const { return static_cast<int>(threadIdx.x & 31); }
  __device__ __forceinline__ int warp() const { return static_cast<int>(threadIdx.x >> 5); }
  __device__ __forceinline__ int nwarps() const { return static_cast<int>((blockDim.x + 31) >> 5); }
  __device__ __forceinline__ int block_tid() const { return static_cast<int>(threadIdx.x); }
  __device__ __forceinline__ int tile() const { return static_cast<int>(blockIdx.x % tiles); }
  template <class T>
  __device__ __forceinline__ T shfl_down(T v, int offset) const {
    return __shfl_down_sync(0xffffffffu, v, offset);
  }
};

__device__ __forceinline__ CudaGridCtx grid_ctx(int tiles, void* partials) {
  CudaGridCtx ctx;
  ctx.instance = static_cast<int64_t>(blockIdx.x / tiles);
  ctx.tid = static_cast<int>((blockIdx.x % tiles) * blockDim.x + threadIdx.x);
  ctx.nthreads = static_cast<int>(tiles * blockDim.x);
  ctx.tiles = tiles;
  ctx.partials = partials;
  return ctx;
}

// Reduction slots of this block (2 * warps values of T).
template <class T>
__device__ __forceinline__ T* grid_slots() {
  extern __shared__ __align__(16) unsigned char kc_shared_v3[];
  return reinterpret_cast<T*>(kc_shared_v3);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK)
    value_grid_kernel(const T* theta, const int64_t* weights, int64_t n, int64_t C, T gamma, int constraint, int reg,
                      T* Q, T* v_final, T* scratch, int tiles) {
  const CudaGridCtx ctx = grid_ctx(tiles, nullptr);
  value_rows_body(ctx, theta, weights, n, C, gamma, constraint, reg, scratch + ctx.instance * 2 * (C + 1), Q,
                  v_final);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK)
    layer_grid_kernel(const T* Q, const int64_t* weights, int64_t n, int64_t C, T* partials, T* scratch, int tiles) {
  const CudaGridCtx ctx = grid_ctx(tiles, partials);
  layer_rows_body<CudaGridCtx, T, true>(ctx, Q, weights, n, C, scratch + ctx.instance * 2 * (C + 1), grid_slots<T>(),
                                        nullptr, nullptr);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK)
    vdot_grid_kernel(const T* Q, const int64_t* weights, const T* z, int64_t n, int64_t C, T* Vd, T* scratch,
                     int tiles) {
  const CudaGridCtx ctx = grid_ctx(tiles, nullptr);
  vdot_rows_body(ctx, Q, weights, z, n, C, scratch + ctx.instance * 2 * (C + 1), Vd);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK)
    vjp_back_grid_kernel(const T* Q, const T* Vd, const int64_t* weights, const T* z, int64_t n, int64_t C, T gamma,
                         int reg, T* partials, T* scratch, int tiles) {
  const CudaGridCtx ctx = grid_ctx(tiles, partials);
  vjp_back_fused_body(ctx, Q, Vd, weights, z, n, C, gamma, reg, scratch + ctx.instance * 4 * (C + 1),
                      grid_slots<T>(), static_cast<T*>(nullptr));
}

// out[k] = sum of the block partials of entry k, in increasing block order.
template <class T>
__global__ void __launch_bounds__(256) reduce_partials_kernel(const T* partials, int tiles, int64_t count, T* out) {
  const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < count) out[k] = sum_partials(partials, tiles, k);
}

// Forces instantiation of every v3 kernel (used by the nvcc compile check).
template <class T>
void instantiate_all_v3() {
  (void)&value_grid_kernel<T>;
  (void)&layer_grid_kernel<T>;
  (void)&vdot_grid_kernel<T>;
  (void)&vjp_back_grid_kernel<T>;
  (void)&reduce_partials_kernel<T>;
}

}  // namespace kc
