// CPU emulation of the CUDA kernels: runs the very same kernel bodies
// (dp_bodies.h, dp_bodies_v2.h) with OS threads and barriers, so indexing,
// -inf handling, reductions and barrier placement are exercised without a
// GPU. The scheduling machinery lives in dp_emulate_sched.h, the v2 entry
// points in dp_emulate_v2.cpp.
#include <torch/extension.h>

#include <string>
#include <vector>

#include "dp_bodies.h"
#include "dp_emulate_sched.h"

namespace kc_emu {
void register_v2(pybind11::module& m);
void register_v3(pybind11::module& m);
}  // namespace kc_emu

namespace {

using kc_emu::EmuCtx;
using kc_emu::launch;

int resolve_threads(int64_t threads_per_block) { return threads_per_block > 0 ? static_cast<int>(threads_per_block) : 1; }

void check_inputs(const at::Tensor& theta, const at::Tensor& weights) {
  TORCH_CHECK(theta.dim() == 2 && theta.is_contiguous(), "theta must be a contiguous (B, n) tensor");
  TORCH_CHECK(weights.sizes() == theta.sizes() && weights.is_contiguous(), "weights must match theta");
  TORCH_CHECK(weights.scalar_type() == at::kLong, "weights must be int64");
}

std::vector<at::Tensor> value(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                              int64_t constraint, int64_t regularizer, int64_t threads_per_block) {
  check_inputs(theta, weights);
  const int64_t batch = theta.size(0), n = theta.size(1);
  auto V = at::empty({batch, n + 1, capacity + 1}, theta.options());
  auto Q = at::empty_like(V);
  auto v_final = at::empty({batch}, theta.options());
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_emu_value", [&] {
    const scalar_t* th = theta.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* v = V.data_ptr<scalar_t>();
    scalar_t* q = Q.data_ptr<scalar_t>();
    scalar_t* vf = v_final.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    launch(batch, resolve_threads(threads_per_block), [&](const EmuCtx& ctx) {
      kc::value_body(ctx, th, w, n, capacity, g, static_cast<int>(constraint), static_cast<int>(regularizer), v, q,
                     vf);
    });
  });
  return {v_final, V, Q};
}

std::vector<at::Tensor> layer(at::Tensor Q, at::Tensor weights, int64_t threads_per_block) {
  TORCH_CHECK(Q.dim() == 3 && Q.is_contiguous(), "Q must be a contiguous (B, n+1, C+1) tensor");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1;
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch && weights.size(1) == n, "weights must be (B, n)");
  auto E = at::empty_like(Q);
  auto y = at::empty({batch, n}, Q.options());
  const int threads = resolve_threads(threads_per_block);
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_layer", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* e = E.data_ptr<scalar_t>();
    scalar_t* yy = y.data_ptr<scalar_t>();
    launch(batch, threads, [&](const EmuCtx& ctx) { kc::layer_body(ctx, q, w, n, C, e); });
    if (n > 0) {
      std::vector<scalar_t> scratch(static_cast<size_t>(batch * n * threads));
      launch(batch * n, threads, [&](const EmuCtx& ctx) {
        kc::rowdot_y_body(ctx, e, q, n, C, yy, scratch.data() + ctx.block * threads);
      });
    }
  });
  return {y, E};
}

at::Tensor sample(at::Tensor Q, at::Tensor weights, at::Tensor noise, int64_t threads_per_block) {
  TORCH_CHECK(Q.dim() == 3 && Q.is_contiguous() && noise.dim() == 3 && noise.is_contiguous(), "bad shapes");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1, S = noise.size(1);
  TORCH_CHECK(noise.size(0) == batch && noise.size(2) == n && noise.scalar_type() == Q.scalar_type(), "bad noise");
  auto out = at::empty_like(noise);
  const int threads = resolve_threads(threads_per_block);
  const int64_t grid = (batch * S + threads - 1) / threads;
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_sample", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    const scalar_t* u = noise.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    launch(grid, threads, [&](const EmuCtx& ctx) { kc::sample_body(ctx, q, w, u, o, batch, n, C, S); });
  });
  return out;
}

at::Tensor vjp(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
               int64_t threads_per_block) {
  TORCH_CHECK(Q.dim() == 3 && Q.is_contiguous() && E.sizes() == Q.sizes() && E.is_contiguous(), "bad tables");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1;
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.is_contiguous(), "z must be (B, n)");
  auto Vd = at::empty_like(Q);
  auto Ed = at::empty_like(Q);
  auto out = at::empty({batch, n}, Q.options());
  const int threads = resolve_threads(threads_per_block);
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_vjp", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const scalar_t* e = E.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    const scalar_t* zz = z.data_ptr<scalar_t>();
    scalar_t* vd = Vd.data_ptr<scalar_t>();
    scalar_t* ed = Ed.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    const int reg = static_cast<int>(regularizer);
    launch(batch, threads, [&](const EmuCtx& ctx) { kc::vdot_body(ctx, q, w, zz, n, C, vd); });
    launch(batch, threads, [&](const EmuCtx& ctx) { kc::edot_body(ctx, q, e, vd, w, zz, n, C, g, reg, ed); });
    if (n > 0) {
      std::vector<scalar_t> scratch(static_cast<size_t>(batch * n * threads));
      launch(batch * n, threads, [&](const EmuCtx& ctx) {
        kc::rowdot_vjp_body(ctx, q, e, vd, ed, w, zz, n, C, g, reg, o, scratch.data() + ctx.block * threads);
      });
    }
  });
  return out;
}

int64_t table_offset(int64_t b, int64_t i, int64_t c, int64_t n, int64_t width) {
  return kc::table_offset(b, i, c, n, width);
}

void divergent_sync(int64_t threads, double timeout_s) {
  launch(1, static_cast<int>(threads), [](const EmuCtx& ctx) {
    if (ctx.tid == 0) ctx.sync();  // only one thread reaches the barrier
  }, timeout_s);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "CPU emulation of the knapsack CUDA kernels";
  m.def("value", &value, "Algorithm 1 (emulated)");
  m.def("layer", &layer, "Algorithm 2 (emulated)");
  m.def("sample", &sample, "Algorithm 3 (emulated)");
  m.def("vjp", &vjp, "Algorithm 4 (emulated)");
  m.def("_table_offset", &table_offset);
  m.def("_divergent_sync", &divergent_sync);
  kc_emu::register_v2(m);
  kc_emu::register_v3(m);
}
