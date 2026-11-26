// Host launchers of the cuda_v1 kernels (ATen tensors in, ATen tensors out).
// Only the stream API is needed: ATen/cuda/CUDAContext.h would also pull in
// cuBLAS/cuSPARSE/cuSOLVER headers that a minimal toolkit does not ship.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <vector>

#include "dp_kernels.cuh"

namespace kc_cuda {

namespace {

void check_tables(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_weights(const at::Tensor& weights, int64_t batch, int64_t n) {
  TORCH_CHECK(weights.is_cuda() && weights.is_contiguous(), "weights must be a contiguous CUDA tensor");
  TORCH_CHECK(weights.scalar_type() == at::kLong, "weights must be int64");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch && weights.size(1) == n, "weights must be (B, n)");
}

}  // namespace

std::vector<at::Tensor> value(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                              int64_t constraint, int64_t regularizer, int64_t threads_per_block) {
  check_tables(theta, "theta");
  TORCH_CHECK(theta.dim() == 2, "theta must be (B, n)");
  const int64_t batch = theta.size(0), n = theta.size(1), width = capacity + 1;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(theta.device());
  auto V = at::empty({batch, n + 1, width}, theta.options());
  auto Q = at::empty_like(V);
  auto v_final = at::empty({batch}, theta.options());
  if (batch == 0) return {v_final, V, Q};
  const int threads = kc::threads_for_width(width, threads_per_block);
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_value", [&] {
    kc::value_kernel<scalar_t><<<batch, threads, 0, stream>>>(
        theta.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), n, capacity, static_cast<scalar_t>(gamma),
        static_cast<int>(constraint), static_cast<int>(regularizer), V.data_ptr<scalar_t>(), Q.data_ptr<scalar_t>(),
        v_final.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {v_final, V, Q};
}

std::vector<at::Tensor> layer(at::Tensor Q, at::Tensor weights, int64_t threads_per_block) {
  check_tables(Q, "Q");
  TORCH_CHECK(Q.dim() == 3, "Q must be (B, n+1, C+1)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto E = at::empty_like(Q);
  auto y = at::empty({batch, n}, Q.options());
  if (batch == 0) return {y, E};
  const int threads = kc::threads_for_width(width, threads_per_block);
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_layer", [&] {
    kc::layer_kernel<scalar_t><<<batch, threads, 0, stream>>>(Q.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(), n,
                                                              C, E.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n > 0) {
      kc::rowdot_y_kernel<scalar_t><<<batch * n, threads, threads * sizeof(scalar_t), stream>>>(
          E.data_ptr<scalar_t>(), Q.data_ptr<scalar_t>(), n, C, y.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return {y, E};
}

at::Tensor sample(at::Tensor Q, at::Tensor weights, at::Tensor noise, int64_t threads_per_block) {
  check_tables(Q, "Q");
  check_tables(noise, "noise");
  TORCH_CHECK(Q.dim() == 3 && noise.dim() == 3, "Q must be (B, n+1, C+1) and noise (B, S, n)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1, S = noise.size(1);
  TORCH_CHECK(noise.size(0) == batch && noise.size(2) == n && noise.scalar_type() == Q.scalar_type(),
              "noise must be (B, S, n) with the dtype of Q");
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto out = at::empty_like(noise);
  const int64_t total = batch * S;
  if (total == 0) return out;
  const int threads = threads_per_block > 0 ? static_cast<int>(threads_per_block) : 256;
  const int64_t grid = (total + threads - 1) / threads;
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_sample", [&] {
    kc::sample_kernel<scalar_t><<<grid, threads, 0, stream>>>(Q.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(),
                                                              noise.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(),
                                                              batch, n, C, S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return out;
}

at::Tensor vjp(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
               int64_t threads_per_block) {
  check_tables(Q, "Q");
  check_tables(E, "E");
  check_tables(z, "z");
  TORCH_CHECK(Q.dim() == 3 && E.sizes() == Q.sizes(), "Q and E must be (B, n+1, C+1)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.scalar_type() == Q.scalar_type(),
              "z must be (B, n) with the dtype of Q");
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto Vd = at::empty_like(Q);
  auto Ed = at::empty_like(Q);
  auto out = at::empty({batch, n}, Q.options());
  if (batch == 0) return out;
  const int threads = kc::threads_for_width(width, threads_per_block);
  auto stream = c10::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_vjp", [&] {
    const scalar_t g = static_cast<scalar_t>(gamma);
    const int reg = static_cast<int>(regularizer);
    kc::vdot_kernel<scalar_t><<<batch, threads, 0, stream>>>(Q.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(),
                                                             z.data_ptr<scalar_t>(), n, C, Vd.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    kc::edot_kernel<scalar_t><<<batch, threads, 0, stream>>>(
        Q.data_ptr<scalar_t>(), E.data_ptr<scalar_t>(), Vd.data_ptr<scalar_t>(), weights.data_ptr<int64_t>(),
        z.data_ptr<scalar_t>(), n, C, g, reg, Ed.data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (n > 0) {
      kc::rowdot_vjp_kernel<scalar_t><<<batch * n, threads, threads * sizeof(scalar_t), stream>>>(
          Q.data_ptr<scalar_t>(), E.data_ptr<scalar_t>(), Vd.data_ptr<scalar_t>(), Ed.data_ptr<scalar_t>(),
          weights.data_ptr<int64_t>(), z.data_ptr<scalar_t>(), n, C, g, reg, out.data_ptr<scalar_t>());
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
  return out;
}

}  // namespace kc_cuda
