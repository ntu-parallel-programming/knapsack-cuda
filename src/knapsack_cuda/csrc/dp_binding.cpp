// Python bindings of the CUDA kernels, v1, v2 and v3 (same signatures as the CPU emulation).
#include <torch/extension.h>

#include <tuple>
#include <vector>

namespace kc_cuda {
std::vector<at::Tensor> value(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                              int64_t constraint, int64_t regularizer, int64_t threads_per_block);
std::vector<at::Tensor> layer(at::Tensor Q, at::Tensor weights, int64_t threads_per_block);
at::Tensor sample(at::Tensor Q, at::Tensor weights, at::Tensor noise, int64_t threads_per_block);
at::Tensor vjp(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
               int64_t threads_per_block);
std::vector<at::Tensor> value_v2(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows);
std::vector<at::Tensor> layer_v2(at::Tensor Q, at::Tensor weights, bool fused, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows);
at::Tensor vjp_v2(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
                  bool fused, int64_t threads, bool warp_groups, bool allow_shared_rows);
std::tuple<int64_t, int64_t, bool, int64_t, int64_t> launch_plan(int64_t batch, int64_t width, int64_t itemsize,
                                                                 int64_t rows, int64_t threads, bool warp_groups,
                                                                 bool allow_shared_rows, int64_t shared_limit,
                                                                 int64_t warp_width);
std::vector<at::Tensor> value_v3(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, int64_t tiles);
at::Tensor layer_v3(at::Tensor Q, at::Tensor weights, int64_t threads, int64_t tiles);
at::Tensor vjp_v3(at::Tensor Q, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer, int64_t threads,
                  int64_t tiles);
int64_t grid_capacity(int64_t threads, int64_t itemsize);
}  // namespace kc_cuda

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "CUDA kernels (v1, v2, v3) for the differentiable Knapsack / Top-k DP";
  m.def("value", &kc_cuda::value, "Algorithm 1: values V, probabilities Q, v_final");
  m.def("layer", &kc_cuda::layer, "Algorithm 2: relaxed operator y and marginals E");
  m.def("sample", &kc_cuda::sample, "Algorithm 3: ancestral samples from uniforms");
  m.def("vjp", &kc_cuda::vjp, "Algorithm 4: vector-Jacobian product");
  namespace py = pybind11;
  m.def("value_v2", &kc_cuda::value_v2, "Algorithm 1, rows in shared memory: v_final, Q", py::arg("theta"),
        py::arg("weights"), py::arg("capacity"), py::arg("gamma"), py::arg("constraint"), py::arg("regularizer"),
        py::arg("threads"), py::arg("warp_groups"), py::arg("allow_shared_rows"));
  m.def("layer_v2", &kc_cuda::layer_v2, "Algorithm 2 (fused or with the E table): y, E", py::arg("Q"),
        py::arg("weights"), py::arg("fused"), py::arg("threads"), py::arg("warp_groups"),
        py::arg("allow_shared_rows"));
  m.def("vjp_v2", &kc_cuda::vjp_v2, "Algorithm 4 (fused or with the E-dot table)", py::arg("Q"), py::arg("E"),
        py::arg("weights"), py::arg("z"), py::arg("gamma"), py::arg("regularizer"), py::arg("fused"),
        py::arg("threads"), py::arg("warp_groups"), py::arg("allow_shared_rows"));
  m.def("launch_plan", &kc_cuda::launch_plan, "launch plan of the v2 kernels", py::arg("batch"), py::arg("width"),
        py::arg("itemsize"), py::arg("rows"), py::arg("threads"), py::arg("warp_groups"),
        py::arg("allow_shared_rows"), py::arg("shared_limit") = -1, py::arg("warp_width") = 32);
  m.def("value_v3", &kc_cuda::value_v3, "Algorithm 1, one instance over several blocks (cooperative launch)",
        py::arg("theta"), py::arg("weights"), py::arg("capacity"), py::arg("gamma"), py::arg("constraint"),
        py::arg("regularizer"), py::arg("threads"), py::arg("tiles"));
  m.def("layer_v3", &kc_cuda::layer_v3, "Algorithm 2 (fused), one instance over several blocks", py::arg("Q"),
        py::arg("weights"), py::arg("threads"), py::arg("tiles"));
  m.def("vjp_v3", &kc_cuda::vjp_v3, "Algorithm 4 (fused), one instance over several blocks", py::arg("Q"),
        py::arg("weights"), py::arg("z"), py::arg("gamma"), py::arg("regularizer"), py::arg("threads"),
        py::arg("tiles"));
  m.def("grid_capacity", &kc_cuda::grid_capacity, "resident blocks of the grid kernels (0: no cooperative launch)",
        py::arg("threads"), py::arg("itemsize"));
}
