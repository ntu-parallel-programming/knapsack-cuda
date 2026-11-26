// Host launchers of the cuda_v2 kernels (ATen tensors in, ATen tensors out).
// Same Python signatures as the emulated entry points in dp_emulate_v2.cpp.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <tuple>
#include <type_traits>
#include <vector>

#include "dp_kernels.cuh"
#include "dp_kernels_v2.cuh"

namespace kc_cuda {

namespace {

constexpr int kWarp = 32;

int64_t device_shared_limit(int device) {
  int bytes = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  return bytes;
}

void check_cuda(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
}

void check_weights(const at::Tensor& weights, int64_t batch, int64_t n) {
  check_cuda(weights, "weights");
  TORCH_CHECK(weights.scalar_type() == at::kLong, "weights must be int64");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch && weights.size(1) == n, "weights must be (B, n)");
}

// Launch plan plus the global scratch rows it may need.
struct GroupLaunch {
  kc::LaunchPlan plan;
  kc::GroupArgs args;
  at::Tensor scratch;
  bool warp;

  dim3 grid() const { return dim3(static_cast<unsigned>(plan.grid)); }
  dim3 block() const { return dim3(static_cast<unsigned>(warp ? kWarp * plan.groups_per_block : plan.threads)); }
  size_t shared() const { return static_cast<size_t>(plan.shared_bytes); }
  template <class T>
  T* scratch_ptr() const {
    return scratch.numel() ? scratch.data_ptr<T>() : nullptr;
  }
};

GroupLaunch make_launch(const at::Tensor& like, int64_t batch, int64_t width, int rows, int64_t threads,
                        bool warp_groups, bool allow_shared_rows) {
  TORCH_CHECK(threads >= 0 && threads % kWarp == 0 && threads <= KC_MAX_BLOCK,
              "threads per group must be 0 (automatic) or a multiple of 32 up to 1024");
  const int64_t limit = device_shared_limit(like.get_device());
  GroupLaunch launch;
  launch.warp = warp_groups;
  launch.plan = kc::plan_launch(batch, width, static_cast<int>(like.element_size()), rows,
                                static_cast<int>(warp_groups && threads == 0 ? kWarp : threads), warp_groups,
                                allow_shared_rows, limit, kWarp);
  TORCH_CHECK(launch.plan.shared_bytes <= limit, "launch needs more shared memory than the device offers");
  launch.args = kc::GroupArgs{batch, launch.plan.group_bytes, launch.plan.slot_bytes, rows * width,
                              launch.plan.rows_in_shared ? 1 : 0};
  launch.scratch = launch.plan.rows_in_shared ? like.new_empty({0}) : at::empty({batch * rows * width}, like.options());
  return launch;
}

// Beyond the default 48 KB a kernel must opt in to its dynamic shared memory.
template <class Kernel>
void allow_shared(Kernel kernel, const GroupLaunch& launch) {
  if (launch.plan.shared_bytes > KC_DEFAULT_SHARED_BYTES) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(launch.plan.shared_bytes)));
  }
}

// Calls f(std::integral_constant<bool, warp>) with the compile-time group shape.
template <class F>
void with_warp(bool warp, F&& f) {
  if (warp) {
    f(std::true_type{});
  } else {
    f(std::false_type{});
  }
}

}  // namespace

std::vector<at::Tensor> value_v2(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows) {
  check_cuda(theta, "theta");
  TORCH_CHECK(theta.dim() == 2, "theta must be (B, n)");
  const int64_t batch = theta.size(0), n = theta.size(1), width = capacity + 1;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(theta.device());
  auto Q = at::empty({batch, n + 1, width}, theta.options());
  auto v_final = at::empty({batch}, theta.options());
  if (batch == 0) return {v_final, Q};
  const GroupLaunch launch = make_launch(theta, batch, width, 2, threads, warp_groups, allow_shared_rows);
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_value_v2", [&] {
    with_warp(warp_groups, [&](auto w) {
      auto kernel = kc::value_v2_kernel<scalar_t, decltype(w)::value>;
      allow_shared(kernel, launch);
      kernel<<<launch.grid(), launch.block(), launch.shared(), stream>>>(
          theta.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), n, capacity, static_cast<scalar_t>(gamma),
          static_cast<int>(constraint), static_cast<int>(regularizer), Q.data_ptr<scalar_t>(),
          v_final.data_ptr<scalar_t>(), launch.scratch_ptr<scalar_t>(), launch.args);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
  });
  return {v_final, Q};
}

std::vector<at::Tensor> layer_v2(at::Tensor Q, at::Tensor weights, bool fused, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows) {
  check_cuda(Q, "Q");
  TORCH_CHECK(Q.dim() == 3, "Q must be (B, n+1, C+1)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto E = fused ? Q.new_empty({0}) : at::empty_like(Q);
  auto y = at::empty({batch, n}, Q.options());
  if (batch == 0) return {y, E};
  const GroupLaunch launch = make_launch(Q, batch, width, 2, threads, warp_groups, allow_shared_rows);
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_layer_v2", [&] {
    scalar_t* e = fused ? nullptr : E.data_ptr<scalar_t>();
    with_warp(warp_groups, [&](auto w) {
      constexpr bool kW = decltype(w)::value;
      auto kernel = fused ? kc::layer_v2_kernel<scalar_t, kW, true> : kc::layer_v2_kernel<scalar_t, kW, false>;
      allow_shared(kernel, launch);
      kernel<<<launch.grid(), launch.block(), launch.shared(), stream>>>(
          Q.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), n, C, e, y.data_ptr<scalar_t>(),
          launch.scratch_ptr<scalar_t>(), launch.args);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    if (!fused && n > 0) {
      // L1 keeps the v1 assembly: one block per (b, i).
      const int t = launch.plan.threads;
      kc::rowdot_y_kernel<scalar_t><<<batch * n, t, t * sizeof(scalar_t), stream>>>(
          e, Q.data_ptr<scalar_t>(), n, C, y.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {y, E};
}

at::Tensor vjp_v2(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
                  bool fused, int64_t threads, bool warp_groups, bool allow_shared_rows) {
  check_cuda(Q, "Q");
  check_cuda(z, "z");
  TORCH_CHECK(Q.dim() == 3, "Q must be (B, n+1, C+1)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  check_weights(weights, batch, n);
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.scalar_type() == Q.scalar_type(),
              "z must be (B, n) with the dtype of Q");
  TORCH_CHECK(fused || !warp_groups, "the unfused vjp (cuda_v2_rows) runs in block groups only");
  if (!fused) {
    check_cuda(E, "E");
    TORCH_CHECK(E.sizes() == Q.sizes() && E.scalar_type() == Q.scalar_type(),
                "E must match Q (the levels that keep the E table need it)");
  }
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto out = at::empty({batch, n}, Q.options());
  if (batch == 0) return out;
  auto Vd = at::empty_like(Q);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const GroupLaunch forward = make_launch(Q, batch, width, 2, threads, warp_groups, allow_shared_rows);
  const GroupLaunch backward = make_launch(Q, batch, width, fused ? 4 : 2, threads, warp_groups, allow_shared_rows);
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_vjp_v2", [&] {
    const scalar_t g = static_cast<scalar_t>(gamma);
    const int reg = static_cast<int>(regularizer);
    with_warp(warp_groups, [&](auto w) {
      auto kernel = kc::vdot_v2_kernel<scalar_t, decltype(w)::value>;
      allow_shared(kernel, forward);
      kernel<<<forward.grid(), forward.block(), forward.shared(), stream>>>(
          Q.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), z.data_ptr<scalar_t>(), n, C,
          Vd.data_ptr<scalar_t>(), forward.scratch_ptr<scalar_t>(), forward.args);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    if (fused) {
      with_warp(warp_groups, [&](auto w) {
        auto kernel = kc::vjp_back_fused_kernel<scalar_t, decltype(w)::value>;
        allow_shared(kernel, backward);
        kernel<<<backward.grid(), backward.block(), backward.shared(), stream>>>(
            Q.data_ptr<scalar_t>(), Vd.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), z.data_ptr<scalar_t>(),
            n, C, g, reg, out.data_ptr<scalar_t>(), backward.scratch_ptr<scalar_t>(), backward.args);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
      return;
    }
    auto Ed = at::empty_like(Q);
    auto kernel = kc::edot_rows_kernel<scalar_t>;
    allow_shared(kernel, backward);
    kernel<<<backward.grid(), backward.block(), backward.shared(), stream>>>(
        Q.data_ptr<scalar_t>(), E.data_ptr<scalar_t>(), Vd.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(),
        z.data_ptr<scalar_t>(), n, C, g, reg, Ed.data_ptr<scalar_t>(), backward.scratch_ptr<scalar_t>(),
        backward.args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n > 0) {
      const int t = backward.plan.threads;
      kc::rowdot_vjp_kernel<scalar_t><<<batch * n, t, t * sizeof(scalar_t), stream>>>(
          Q.data_ptr<scalar_t>(), E.data_ptr<scalar_t>(), Vd.data_ptr<scalar_t>(), Ed.data_ptr<scalar_t>(),
          weights.data_ptr<int64_t>(), z.data_ptr<scalar_t>(), n, C, g, reg, out.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return out;
}

// (threads, groups_per_block, rows_in_shared, shared_bytes, grid); shared_limit < 0 = current device's limit.
std::tuple<int64_t, int64_t, bool, int64_t, int64_t> launch_plan(int64_t batch, int64_t width, int64_t itemsize,
                                                                 int64_t rows, int64_t threads, bool warp_groups,
                                                                 bool allow_shared_rows, int64_t shared_limit,
                                                                 int64_t warp_width) {
  if (shared_limit < 0) {
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    shared_limit = device_shared_limit(device);
  }
  const kc::LaunchPlan p =
      kc::plan_launch(batch, width, static_cast<int>(itemsize), static_cast<int>(rows), static_cast<int>(threads),
                      warp_groups, allow_shared_rows, shared_limit, static_cast<int>(warp_width));
  return {p.threads, p.groups_per_block, p.rows_in_shared, p.shared_bytes, p.grid};
}

}  // namespace kc_cuda
