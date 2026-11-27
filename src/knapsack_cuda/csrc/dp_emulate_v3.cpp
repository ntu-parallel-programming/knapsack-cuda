// CPU emulation of the cuda_v3 grid launches: one emulated group per instance
// of `tiles * threads` threads, split into `tiles` blocks of `threads`. The
// group barrier stands for grid.sync() (instances are independent, so a barrier
// per instance is equivalent). Row buffers are global scratch, reduction slots
// are per block, and row sums go through per-block partials reduced afterwards
// in a fixed order. Every buffer starts as NaN.
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "dp_bodies_v2.h"
#include "dp_emulate_sched.h"

namespace kc_emu {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

template <class T>
class GridEmu {
 public:
  GridEmu(int64_t batch, int64_t width, int64_t items, int rows, int threads, int tiles, int64_t warp_width,
          const std::string& schedule)
      : batch_(batch), width_(width), rows_(rows), threads_(threads), tiles_(tiles) {
    TORCH_CHECK(threads >= 1 && tiles >= 1, "threads and tiles must be positive");
    warp_width_ = warp_width > 0 ? static_cast<int>(warp_width) : std::max(1, threads / 2);
    schedule_ = parse_schedule(schedule);
    nwarps_ = (threads + warp_width_ - 1) / warp_width_;
    scratch_.assign(static_cast<size_t>(batch * rows * width), nan());
    slots_.assign(static_cast<size_t>(batch * tiles * 2 * nwarps_), nan());
    partials_.assign(static_cast<size_t>(std::max<int64_t>(batch * items * tiles, 1)), nan());
  }

  // body(ctx, slots of the thread's block, row buffers of the instance)
  void run(const std::function<void(const EmuGroupCtx&, T*, T*)>& body) {
    launch_groups(
        batch_, tiles_ * threads_, warp_width_, schedule_,
        [&](const EmuGroupCtx& ctx) {
          T* slots = slots_.data() + (ctx.instance * tiles_ + ctx.tile()) * 2 * nwarps_;
          T* rows = scratch_.data() + ctx.instance * rows_ * width_;
          body(ctx, slots, rows);
        },
        kDefaultTimeout, threads_, partials_.data());
  }

  // out[k] = sum of the block partials of entry k, k < count.
  void reduce(T* out, int64_t count) const {
    for (int64_t k = 0; k < count; ++k) out[k] = kc::sum_partials(partials_.data(), tiles_, k);
  }

 private:
  static T nan() { return std::numeric_limits<T>::quiet_NaN(); }
  int64_t batch_, width_;
  int rows_, threads_, tiles_;
  int warp_width_ = 1, nwarps_ = 1;
  Schedule schedule_ = Schedule::kReverse;
  std::vector<T> scratch_, slots_, partials_;
};

void check_theta_weights(const at::Tensor& theta, const at::Tensor& weights) {
  TORCH_CHECK(theta.dim() == 2 && theta.is_contiguous(), "theta must be a contiguous (B, n) tensor");
  TORCH_CHECK(weights.sizes() == theta.sizes() && weights.is_contiguous() && weights.scalar_type() == at::kLong,
              "weights must be a contiguous int64 tensor matching theta");
}

void check_q(const at::Tensor& Q, const at::Tensor& weights) {
  TORCH_CHECK(Q.dim() == 3 && Q.is_contiguous(), "Q must be a contiguous (B, n+1, C+1) tensor");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == Q.size(0) && weights.size(1) == Q.size(1) - 1 &&
                  weights.is_contiguous() && weights.scalar_type() == at::kLong,
              "weights must be a contiguous int64 (B, n) tensor");
}

std::vector<at::Tensor> value_v3(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, int64_t tiles,
                                 int64_t warp_width, const std::string& schedule) {
  check_theta_weights(theta, weights);
  const int64_t batch = theta.size(0), n = theta.size(1), width = capacity + 1;
  auto Q = at::full({batch, n + 1, width}, kNaN, theta.options());
  auto v_final = at::full({batch}, kNaN, theta.options());
  if (batch == 0) return {v_final, Q};
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_emu_value_v3", [&] {
    const scalar_t* th = theta.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* q = Q.data_ptr<scalar_t>();
    scalar_t* vf = v_final.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    GridEmu<scalar_t> grid(batch, width, n, 2, static_cast<int>(threads), static_cast<int>(tiles), warp_width,
                           schedule);
    grid.run([&](const EmuGroupCtx& ctx, scalar_t*, scalar_t* rows) {
      kc::value_rows_body(ctx, th, w, n, capacity, g, static_cast<int>(constraint), static_cast<int>(regularizer),
                          rows, q, vf);
    });
  });
  return {v_final, Q};
}

at::Tensor layer_v3(at::Tensor Q, at::Tensor weights, int64_t threads, int64_t tiles, int64_t warp_width,
                    const std::string& schedule) {
  check_q(Q, weights);
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  auto y = at::full({batch, n}, kNaN, Q.options());
  if (batch == 0) return y;
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_layer_v3", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    GridEmu<scalar_t> grid(batch, width, n, 2, static_cast<int>(threads), static_cast<int>(tiles), warp_width,
                           schedule);
    grid.run([&](const EmuGroupCtx& ctx, scalar_t* slots, scalar_t* rows) {
      kc::layer_rows_body<EmuGroupCtx, scalar_t, true>(ctx, q, w, n, C, rows, slots, nullptr, nullptr);
    });
    grid.reduce(y.data_ptr<scalar_t>(), batch * n);
  });
  return y;
}

at::Tensor vjp_v3(at::Tensor Q, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
                  int64_t threads, int64_t tiles, int64_t warp_width, const std::string& schedule) {
  check_q(Q, weights);
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.is_contiguous() &&
                  z.scalar_type() == Q.scalar_type(),
              "z must be a contiguous (B, n) tensor with the dtype of Q");
  auto out = at::full({batch, n}, kNaN, Q.options());
  if (batch == 0) return out;
  auto Vd = at::full_like(Q, kNaN);
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_vjp_v3", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    const scalar_t* zz = z.data_ptr<scalar_t>();
    scalar_t* vd = Vd.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    const int reg = static_cast<int>(regularizer);
    GridEmu<scalar_t> forward(batch, width, n, 2, static_cast<int>(threads), static_cast<int>(tiles), warp_width,
                              schedule);
    forward.run([&](const EmuGroupCtx& ctx, scalar_t*, scalar_t* rows) {
      kc::vdot_rows_body(ctx, q, w, zz, n, C, rows, vd);
    });
    GridEmu<scalar_t> backward(batch, width, n, 4, static_cast<int>(threads), static_cast<int>(tiles), warp_width,
                               schedule);
    backward.run([&](const EmuGroupCtx& ctx, scalar_t* slots, scalar_t* rows) {
      kc::vjp_back_fused_body(ctx, q, vd, w, zz, n, C, g, reg, rows, slots, static_cast<scalar_t*>(nullptr));
    });
    backward.reduce(out.data_ptr<scalar_t>(), batch * n);
  });
  return out;
}

}  // namespace

void register_v3(pybind11::module& m) {
  namespace py = pybind11;
  m.def("value_v3", &value_v3, "Algorithm 1, one instance over several blocks (emulated)", py::arg("theta"),
        py::arg("weights"), py::arg("capacity"), py::arg("gamma"), py::arg("constraint"), py::arg("regularizer"),
        py::arg("threads"), py::arg("tiles"), py::arg("warp_width") = 0, py::arg("schedule") = "reverse");
  m.def("layer_v3", &layer_v3, "Algorithm 2 (fused), one instance over several blocks (emulated)", py::arg("Q"),
        py::arg("weights"), py::arg("threads"), py::arg("tiles"), py::arg("warp_width") = 0,
        py::arg("schedule") = "reverse");
  m.def("vjp_v3", &vjp_v3, "Algorithm 4 (fused), one instance over several blocks (emulated)", py::arg("Q"),
        py::arg("weights"), py::arg("z"), py::arg("gamma"), py::arg("regularizer"), py::arg("threads"),
        py::arg("tiles"), py::arg("warp_width") = 0, py::arg("schedule") = "reverse");
}

}  // namespace kc_emu
