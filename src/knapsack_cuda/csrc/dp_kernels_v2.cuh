// CUDA __global__ wrappers around the cuda_v2 kernel bodies (dp_bodies_v2.h).
// Torch-free on purpose, so the kernels can be compiled on their own.
//
// Two group shapes:
//  * block groups (kWarp = false): one block per instance, blockDim.x threads,
//    __syncthreads between rows;
//  * warp groups (kWarp = true): blockDim.x / 32 instances per block, one warp
//    each, __syncwarp between rows (no block-wide barrier at all, so the warps
//    of a block are independent and a warp past the batch simply returns).
// Each group owns a slice of the dynamic shared memory: its reduction slots,
// then (when the launch plan says so) its row buffers. Otherwise the rows live
// in global scratch, `rows * width` elements per instance.
#pragma once

#include <cstdint>

#include "dp_bodies_v2.h"
#include "dp_launch.h"

namespace kc {

template <bool kWarp>
struct CudaGroupCtx {
  int64_t instance;
  int tid;
  int nthreads;
  static constexpr int warp_width = 32;

  __device__ __forceinline__ void sync() const {
    if constexpr (kWarp) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  }
  __device__ __forceinline__ int lane() const { return tid & 31; }
  __device__ __forceinline__ int warp() const { return tid >> 5; }
  __device__ __forceinline__ int nwarps() const { return (nthreads + 31) >> 5; }
  // One block (or warp) per group: row sums go straight to their output.
  __device__ __forceinline__ int block_tid() const { return tid; }
  __device__ __forceinline__ int tile() const { return 0; }
  static constexpr int tiles = 1;
  static constexpr void* partials = nullptr;
  template <class T>
  __device__ __forceinline__ T shfl_down(T v, int offset) const {
    return __shfl_down_sync(0xffffffffu, v, offset);
  }
};

// Per-launch layout of the groups (from kc::LaunchPlan).
struct GroupArgs {
  int64_t batch;
  int64_t group_bytes;  // shared memory per group
  int64_t slot_bytes;   // reduction slots at the start of each group slice
  int64_t row_elems;    // rows * width: global scratch per instance
  int rows_in_shared;
};

// Fills ctx, slots and rows for the calling thread; false for a warp past the batch.
template <bool kWarp, class T>
__device__ __forceinline__ bool group_setup(const GroupArgs& g, T* scratch, CudaGroupCtx<kWarp>& ctx, T*& slots,
                                            T*& rows) {
  extern __shared__ __align__(16) unsigned char kc_shared_v2[];
  int64_t local = 0;
  if constexpr (kWarp) {
    local = threadIdx.x >> 5;
    ctx.instance = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + local;
    ctx.tid = static_cast<int>(threadIdx.x & 31);
    ctx.nthreads = 32;
  } else {
    ctx.instance = static_cast<int64_t>(blockIdx.x);
    ctx.tid = static_cast<int>(threadIdx.x);
    ctx.nthreads = static_cast<int>(blockDim.x);
  }
  if (ctx.instance >= g.batch) return false;
  unsigned char* base = kc_shared_v2 + local * g.group_bytes;
  slots = reinterpret_cast<T*>(base);
  rows = g.rows_in_shared ? reinterpret_cast<T*>(base + g.slot_bytes) : scratch + ctx.instance * g.row_elems;
  return true;
}

#define KC_V2_BOUNDS(kWarp) __launch_bounds__((kWarp) ? 32 * KC_WARP_GROUPS_PER_BLOCK : KC_MAX_BLOCK)

template <class T, bool kWarp>
__global__ void KC_V2_BOUNDS(kWarp)
    value_v2_kernel(const T* theta, const int64_t* weights, int64_t n, int64_t C, T gamma, int constraint, int reg,
                    T* Q, T* v_final, T* scratch, GroupArgs g) {
  CudaGroupCtx<kWarp> ctx;
  T* slots;
  T* rows;
  if (!group_setup(g, scratch, ctx, slots, rows)) return;
  value_rows_body(ctx, theta, weights, n, C, gamma, constraint, reg, rows, Q, v_final);
}

template <class T, bool kWarp, bool kFuse>
__global__ void KC_V2_BOUNDS(kWarp)
    layer_v2_kernel(const T* Q, const int64_t* weights, int64_t n, int64_t C, T* E, T* y, T* scratch, GroupArgs g) {
  CudaGroupCtx<kWarp> ctx;
  T* slots;
  T* rows;
  if (!group_setup(g, scratch, ctx, slots, rows)) return;
  layer_rows_body<CudaGroupCtx<kWarp>, T, kFuse>(ctx, Q, weights, n, C, rows, slots, E, y);
}

template <class T, bool kWarp>
__global__ void KC_V2_BOUNDS(kWarp)
    vdot_v2_kernel(const T* Q, const int64_t* weights, const T* z, int64_t n, int64_t C, T* Vd, T* scratch,
                   GroupArgs g) {
  CudaGroupCtx<kWarp> ctx;
  T* slots;
  T* rows;
  if (!group_setup(g, scratch, ctx, slots, rows)) return;
  vdot_rows_body(ctx, Q, weights, z, n, C, rows, Vd);
}

template <class T>
__global__ void __launch_bounds__(KC_MAX_BLOCK)
    edot_rows_kernel(const T* Q, const T* E, const T* Vd, const int64_t* weights, const T* z, int64_t n, int64_t C,
                     T gamma, int reg, T* Ed, T* scratch, GroupArgs g) {
  CudaGroupCtx<false> ctx;
  T* slots;
  T* rows;
  if (!group_setup(g, scratch, ctx, slots, rows)) return;
  edot_rows_body(ctx, Q, E, Vd, weights, z, n, C, gamma, reg, rows, Ed);
}

template <class T, bool kWarp>
__global__ void KC_V2_BOUNDS(kWarp)
    vjp_back_fused_kernel(const T* Q, const T* Vd, const int64_t* weights, const T* z, int64_t n, int64_t C, T gamma,
                          int reg, T* out, T* scratch, GroupArgs g) {
  CudaGroupCtx<kWarp> ctx;
  T* slots;
  T* rows;
  if (!group_setup(g, scratch, ctx, slots, rows)) return;
  vjp_back_fused_body(ctx, Q, Vd, weights, z, n, C, gamma, reg, rows, slots, out);
}

// Forces instantiation of every v2 kernel (used by the nvcc compile check).
template <class T>
void instantiate_all_v2() {
  (void)&value_v2_kernel<T, false>;
  (void)&value_v2_kernel<T, true>;
  (void)&layer_v2_kernel<T, false, false>;
  (void)&layer_v2_kernel<T, false, true>;
  (void)&layer_v2_kernel<T, true, false>;
  (void)&layer_v2_kernel<T, true, true>;
  (void)&vdot_v2_kernel<T, false>;
  (void)&vdot_v2_kernel<T, true>;
  (void)&edot_rows_kernel<T>;
  (void)&vjp_back_fused_kernel<T, false>;
  (void)&vjp_back_fused_kernel<T, true>;
}

}  // namespace kc
