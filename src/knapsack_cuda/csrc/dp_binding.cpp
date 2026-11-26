// Python bindings of the cuda_v1 kernels (same signatures as the CPU emulation).
#include <torch/extension.h>

#include <vector>

namespace kc_cuda {
std::vector<at::Tensor> value(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                              int64_t constraint, int64_t regularizer, int64_t threads_per_block);
std::vector<at::Tensor> layer(at::Tensor Q, at::Tensor weights, int64_t threads_per_block);
at::Tensor sample(at::Tensor Q, at::Tensor weights, at::Tensor noise, int64_t threads_per_block);
at::Tensor vjp(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
               int64_t threads_per_block);
}  // namespace kc_cuda

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "cuda_v1 kernels for the differentiable Knapsack / Top-k DP";
  m.def("value", &kc_cuda::value, "Algorithm 1: values V, probabilities Q, v_final");
  m.def("layer", &kc_cuda::layer, "Algorithm 2: relaxed operator y and marginals E");
  m.def("sample", &kc_cuda::sample, "Algorithm 3: ancestral samples from uniforms");
  m.def("vjp", &kc_cuda::vjp, "Algorithm 4: vector-Jacobian product");
}
