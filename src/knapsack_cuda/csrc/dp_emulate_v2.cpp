// CPU emulation of the cuda_v2 kernels and of the machinery they rely on.
// Every row buffer, reduction slot and global scratch row starts as NaN, so a
// read of a row that was never written poisons the result.
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "dp_bodies.h"
#include "dp_bodies_v2.h"
#include "dp_emulate_sched.h"
#include "dp_launch.h"

namespace kc_emu {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------------------
// Test probes of the machinery
// ---------------------------------------------------------------------------

// Pascal recurrence r_i[c] = r_{i-1}[c] + r_{i-1}[c-1] on two ping-pong row
// buffers, with (or without) the row barrier. Returns the last row.
at::Tensor race_probe(int64_t threads, int64_t width, int64_t rows, const std::string& schedule,
                      bool with_barrier) {
  const Schedule s = parse_schedule(schedule);
  std::vector<double> buffers(static_cast<size_t>(2 * width), kNaN);
  launch_groups(1, static_cast<int>(threads), 1, s, [&](const EmuGroupCtx& ctx) {
    double* buf = buffers.data();
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) buf[c] = c == 0 ? 1.0 : 0.0;
    if (with_barrier) ctx.sync();
    for (int64_t i = 1; i < rows; ++i) {
      const double* prev = buf + ((i - 1) & 1) * width;
      double* cur = buf + (i & 1) * width;
      for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) cur[c] = prev[c] + (c >= 1 ? prev[c - 1] : 0.0);
      if (with_barrier) ctx.sync();
    }
  });
  auto out = at::empty({width}, at::kDouble);
  const double* last = buffers.data() + ((rows - 1) & 1) * width;
  std::copy(last, last + width, out.data_ptr<double>());
  return out;
}

void divergent_sync_v2(int64_t threads, const std::string& schedule) {
  launch_groups(1, static_cast<int>(threads), 1, parse_schedule(schedule), [](const EmuGroupCtx& ctx) {
    if (ctx.tid == 0) ctx.sync();  // only one thread reaches the barrier
  });
}

// Per-row totals of values[r, tid] through row_sum_post / row_sum_emit, with
// one group barrier per row, exactly as the fused kernels use them. With
// block_threads > 0 the group is split into blocks: per-block slots, per-block
// partials, then sum_partials.
at::Tensor warp_sum_probe(at::Tensor values, int64_t warp_width, const std::string& schedule, int64_t block_threads) {
  TORCH_CHECK(values.dim() == 2 && values.scalar_type() == at::kDouble && values.is_contiguous(),
              "values must be a contiguous float64 (rows, threads) tensor");
  const int64_t rows = values.size(0);
  const int threads = static_cast<int>(values.size(1));
  const int block = block_threads > 0 ? static_cast<int>(block_threads) : threads;
  const int tiles = threads / std::max(block, 1);
  const int nwarps = (block + static_cast<int>(warp_width) - 1) / static_cast<int>(warp_width);
  std::vector<double> slots(static_cast<size_t>(tiles * 2 * nwarps), kNaN);
  std::vector<double> partials(static_cast<size_t>(rows * std::max(tiles, 1)), kNaN);
  auto out = at::full({rows}, kNaN, at::kDouble);
  const double* v = values.data_ptr<double>();
  double* o = out.data_ptr<double>();
  launch_groups(
      1, threads, static_cast<int>(warp_width), parse_schedule(schedule),
      [&](const EmuGroupCtx& ctx) {
        double* mine = slots.data() + ctx.tile() * 2 * nwarps;
        for (int64_t r = 0; r < rows; ++r) {
          kc::row_sum_post(ctx, v[r * threads + ctx.tid], mine, r);
          ctx.sync();
          kc::row_sum_emit(ctx, static_cast<const double*>(mine), r, o, r);
        }
      },
      kDefaultTimeout, static_cast<int>(block_threads), block_threads > 0 ? partials.data() : nullptr);
  if (block_threads > 0) {
    for (int64_t r = 0; r < rows; ++r) o[r] = kc::sum_partials(partials.data(), tiles, r);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Emulated launches of the v2 kernels
// ---------------------------------------------------------------------------

constexpr int64_t kEmuSharedLimit = 101376;  // sm_89 opt-in limit

struct EmuOptions {
  int warp_width;      // 0: max(1, threads / 2); warp groups always use threads
  int64_t shared_limit;
  Schedule schedule;
};

int resolve_warp_width(int threads, bool warp_groups, int warp_width) {
  if (warp_groups) return threads;
  if (warp_width > 0) return std::min(warp_width, threads);
  return std::max(1, threads / 2);
}

// Shared memory of every emulated block and the global scratch rows, all NaN.
template <class T>
class EmuLaunch {
 public:
  EmuLaunch(int64_t batch, int64_t width, int rows, int threads, bool warp_groups, bool allow_shared,
            const EmuOptions& opt)
      : batch_(batch), width_(width), rows_(rows) {
    if (threads == 0) threads = kc::threads_for_width(width, 0);
    warp_width_ = resolve_warp_width(threads, warp_groups, opt.warp_width);
    plan_ = kc::plan_launch(batch, width, static_cast<int>(sizeof(T)), rows, threads, warp_groups, allow_shared,
                            opt.shared_limit, warp_width_);
    schedule_ = opt.schedule;
    shared_.assign(static_cast<size_t>(plan_.grid * plan_.shared_bytes / static_cast<int64_t>(sizeof(T))), nan());
    if (!plan_.rows_in_shared) {
      scratch_.assign(static_cast<size_t>(batch * rows * width), nan());
    }
  }

  int threads() const { return plan_.threads; }

  // Runs body(ctx, slots, rows) for every instance (groups past the batch return at once).
  void run(const std::function<void(const EmuGroupCtx&, T*, T*)>& body) {
    const int64_t gpb = plan_.groups_per_block;
    const int64_t per_block = plan_.shared_bytes / static_cast<int64_t>(sizeof(T));
    const int64_t per_group = plan_.group_bytes / static_cast<int64_t>(sizeof(T));
    const int64_t slot_elems = plan_.slot_bytes / static_cast<int64_t>(sizeof(T));
    launch_groups(plan_.grid * gpb, plan_.threads, warp_width_, schedule_, [&](const EmuGroupCtx& ctx) {
      if (ctx.instance >= batch_) return;  // whole group leaves, as on the GPU
      T* group = shared_.data() + (ctx.instance / gpb) * per_block + (ctx.instance % gpb) * per_group;
      T* rows = plan_.rows_in_shared ? group + slot_elems : scratch_.data() + ctx.instance * rows_ * width_;
      body(ctx, group, rows);
    });
  }

 private:
  static T nan() { return std::numeric_limits<T>::quiet_NaN(); }
  int64_t batch_, width_;
  int rows_;
  int warp_width_ = 1;
  kc::LaunchPlan plan_{};
  Schedule schedule_ = Schedule::kReverse;
  std::vector<T> shared_;
  std::vector<T> scratch_;
};

EmuOptions options(int64_t warp_width, int64_t shared_limit, const std::string& schedule) {
  return EmuOptions{static_cast<int>(warp_width), shared_limit, parse_schedule(schedule)};
}

void check_theta_weights(const at::Tensor& theta, const at::Tensor& weights) {
  TORCH_CHECK(theta.dim() == 2 && theta.is_contiguous(), "theta must be a contiguous (B, n) tensor");
  TORCH_CHECK(weights.sizes() == theta.sizes() && weights.is_contiguous(), "weights must match theta");
  TORCH_CHECK(weights.scalar_type() == at::kLong, "weights must be int64");
}

std::vector<at::Tensor> value_v2(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows, int64_t warp_width, int64_t shared_limit,
                                 const std::string& schedule) {
  check_theta_weights(theta, weights);
  const int64_t batch = theta.size(0), n = theta.size(1), width = capacity + 1;
  const EmuOptions opt = options(warp_width, shared_limit, schedule);
  auto Q = at::full({batch, n + 1, width}, kNaN, theta.options());  // every cell must be written
  auto v_final = at::full({batch}, kNaN, theta.options());
  if (batch == 0) return {v_final, Q};
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_emu_value_v2", [&] {
    const scalar_t* th = theta.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* q = Q.data_ptr<scalar_t>();
    scalar_t* vf = v_final.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    EmuLaunch<scalar_t> launch(batch, width, 2, static_cast<int>(threads), warp_groups, allow_shared_rows, opt);
    launch.run([&](const EmuGroupCtx& ctx, scalar_t*, scalar_t* rows) {
      kc::value_rows_body(ctx, th, w, n, capacity, g, static_cast<int>(constraint), static_cast<int>(regularizer),
                          rows, q, vf);
    });
  });
  return {v_final, Q};
}

void check_tables(const at::Tensor& Q, const at::Tensor& weights) {
  TORCH_CHECK(Q.dim() == 3 && Q.is_contiguous(), "Q must be a contiguous (B, n+1, C+1) tensor");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == Q.size(0) && weights.size(1) == Q.size(1) - 1 &&
                  weights.is_contiguous() && weights.scalar_type() == at::kLong,
              "weights must be a contiguous int64 (B, n) tensor");
}

std::vector<at::Tensor> layer_v2(at::Tensor Q, at::Tensor weights, bool fused, int64_t threads, bool warp_groups,
                                 bool allow_shared_rows, int64_t warp_width, int64_t shared_limit,
                                 const std::string& schedule) {
  check_tables(Q, weights);
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  const EmuOptions opt = options(warp_width, shared_limit, schedule);
  auto E = fused ? Q.new_empty({0}) : at::full_like(Q, kNaN);
  auto y = at::full({batch, n}, kNaN, Q.options());
  if (batch == 0) return {y, E};
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_layer_v2", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* e = fused ? nullptr : E.data_ptr<scalar_t>();
    scalar_t* yy = y.data_ptr<scalar_t>();
    EmuLaunch<scalar_t> launch(batch, width, 2, static_cast<int>(threads), warp_groups, allow_shared_rows, opt);
    if (fused) {
      launch.run([&](const EmuGroupCtx& ctx, scalar_t* slots, scalar_t* rows) {
        kc::layer_rows_body<EmuGroupCtx, scalar_t, true>(ctx, q, w, n, C, rows, slots, nullptr, yy);
      });
      return;
    }
    launch.run([&](const EmuGroupCtx& ctx, scalar_t* slots, scalar_t* rows) {
      kc::layer_rows_body<EmuGroupCtx, scalar_t, false>(ctx, q, w, n, C, rows, slots, e, yy);
    });
    if (n > 0) {
      const int t = launch.threads();
      std::vector<scalar_t> scratch(static_cast<size_t>(batch * n * t));
      kc_emu::launch(batch * n, t, [&](const EmuCtx& ctx) {
        kc::rowdot_y_body(ctx, e, q, n, C, yy, scratch.data() + ctx.block * t);
      });
    }
  });
  return {y, E};
}

at::Tensor vjp_v2(at::Tensor Q, at::Tensor E, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer,
                  bool fused, int64_t threads, bool warp_groups, bool allow_shared_rows, int64_t warp_width,
                  int64_t shared_limit, const std::string& schedule) {
  check_tables(Q, weights);
  TORCH_CHECK(fused || (E.sizes() == Q.sizes() && E.is_contiguous() && E.scalar_type() == Q.scalar_type()),
              "E must match Q (the levels that keep the E table need it)");
  const int64_t batch = Q.size(0), n = Q.size(1) - 1, width = Q.size(2), C = width - 1;
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.is_contiguous() &&
                  z.scalar_type() == Q.scalar_type(),
              "z must be a contiguous (B, n) tensor with the dtype of Q");
  const EmuOptions opt = options(warp_width, shared_limit, schedule);
  auto out = at::full({batch, n}, kNaN, Q.options());
  if (batch == 0) return out;
  auto Vd = at::full_like(Q, kNaN);
  auto Ed = fused ? Q.new_empty({0}) : at::full_like(Q, kNaN);
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_emu_vjp_v2", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const scalar_t* e = fused ? nullptr : E.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    const scalar_t* zz = z.data_ptr<scalar_t>();
    scalar_t* vd = Vd.data_ptr<scalar_t>();
    scalar_t* ed = fused ? nullptr : Ed.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    const scalar_t g = static_cast<scalar_t>(gamma);
    const int reg = static_cast<int>(regularizer);
    EmuLaunch<scalar_t> forward(batch, width, 2, static_cast<int>(threads), warp_groups, allow_shared_rows, opt);
    forward.run([&](const EmuGroupCtx& ctx, scalar_t*, scalar_t* rows) {
      kc::vdot_rows_body(ctx, q, w, zz, n, C, rows, vd);
    });
    if (fused) {
      EmuLaunch<scalar_t> backward(batch, width, 4, static_cast<int>(threads), warp_groups, allow_shared_rows, opt);
      backward.run([&](const EmuGroupCtx& ctx, scalar_t* slots, scalar_t* rows) {
        kc::vjp_back_fused_body(ctx, q, vd, w, zz, n, C, g, reg, rows, slots, o);
      });
      return;
    }
    EmuLaunch<scalar_t> backward(batch, width, 2, static_cast<int>(threads), warp_groups, allow_shared_rows, opt);
    backward.run([&](const EmuGroupCtx& ctx, scalar_t*, scalar_t* rows) {
      kc::edot_rows_body(ctx, q, e, vd, w, zz, n, C, g, reg, rows, ed);
    });
    if (n > 0) {
      const int t = backward.threads();
      std::vector<scalar_t> scratch(static_cast<size_t>(batch * n * t));
      kc_emu::launch(batch * n, t, [&](const EmuCtx& ctx) {
        kc::rowdot_vjp_body(ctx, q, e, vd, ed, w, zz, n, C, g, reg, o, scratch.data() + ctx.block * t);
      });
    }
  });
  return out;
}

// (threads, groups_per_block, rows_in_shared, shared_bytes, grid)
pybind11::tuple launch_plan(int64_t batch, int64_t width, int64_t itemsize, int64_t rows, int64_t threads,
                            bool warp_groups, bool allow_shared_rows, int64_t shared_limit, int64_t warp_width) {
  const kc::LaunchPlan p = kc::plan_launch(batch, width, static_cast<int>(itemsize), static_cast<int>(rows),
                                           static_cast<int>(threads), warp_groups, allow_shared_rows, shared_limit,
                                           static_cast<int>(warp_width));
  return pybind11::make_tuple(p.threads, p.groups_per_block, p.rows_in_shared, p.shared_bytes, p.grid);
}

}  // namespace

void register_v2(pybind11::module& m) {
  m.def("launch_plan", &launch_plan, "launch plan of the v2 kernels", pybind11::arg("batch"), pybind11::arg("width"),
        pybind11::arg("itemsize"), pybind11::arg("rows"), pybind11::arg("threads"), pybind11::arg("warp_groups"),
        pybind11::arg("allow_shared_rows"), pybind11::arg("shared_limit"), pybind11::arg("warp_width") = 32);
  m.def("value_v2", &value_v2, "Algorithm 1, rows in shared memory (emulated)", pybind11::arg("theta"),
        pybind11::arg("weights"), pybind11::arg("capacity"), pybind11::arg("gamma"), pybind11::arg("constraint"),
        pybind11::arg("regularizer"), pybind11::arg("threads"), pybind11::arg("warp_groups"),
        pybind11::arg("allow_shared_rows"), pybind11::arg("warp_width") = 0,
        pybind11::arg("shared_limit") = kEmuSharedLimit, pybind11::arg("schedule") = "reverse");
  m.def("layer_v2", &layer_v2, "Algorithm 2, rows in shared memory, optionally fused (emulated)", pybind11::arg("Q"),
        pybind11::arg("weights"), pybind11::arg("fused"), pybind11::arg("threads"), pybind11::arg("warp_groups"),
        pybind11::arg("allow_shared_rows"), pybind11::arg("warp_width") = 0,
        pybind11::arg("shared_limit") = kEmuSharedLimit, pybind11::arg("schedule") = "reverse");
  m.def("vjp_v2", &vjp_v2, "Algorithm 4, rows in shared memory, optionally fused (emulated)", pybind11::arg("Q"), pybind11::arg("E"),
        pybind11::arg("weights"), pybind11::arg("z"), pybind11::arg("gamma"), pybind11::arg("regularizer"),
        pybind11::arg("fused"), pybind11::arg("threads"), pybind11::arg("warp_groups"),
        pybind11::arg("allow_shared_rows"), pybind11::arg("warp_width") = 0,
        pybind11::arg("shared_limit") = kEmuSharedLimit, pybind11::arg("schedule") = "reverse");
  m.def("_race_probe", &race_probe, "Pascal recurrence on ping-pong rows (scheduler test)");
  m.def("_divergent_sync_v2", &divergent_sync_v2, "only thread 0 reaches the barrier (scheduler test)");
  m.def("_warp_sum_probe", &warp_sum_probe, "deferred per-row sums (reduction test)", pybind11::arg("values"),
        pybind11::arg("warp_width"), pybind11::arg("schedule"), pybind11::arg("block_threads") = 0);
}

}  // namespace kc_emu
