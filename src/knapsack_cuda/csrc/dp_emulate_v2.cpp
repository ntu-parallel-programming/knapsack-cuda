// CPU emulation of the cuda_v2 kernels and of the machinery they rely on.
// Every row buffer, reduction slot and global scratch row starts as NaN, so a
// read of a row that was never written poisons the result.
#include <torch/extension.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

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

// Per-row totals of values[r, tid] through row_sum_post / row_sum_collect,
// with one group barrier per row, exactly as the fused kernels use them.
at::Tensor warp_sum_probe(at::Tensor values, int64_t warp_width, const std::string& schedule) {
  TORCH_CHECK(values.dim() == 2 && values.scalar_type() == at::kDouble && values.is_contiguous(),
              "values must be a contiguous float64 (rows, threads) tensor");
  const int64_t rows = values.size(0);
  const int threads = static_cast<int>(values.size(1));
  const int nwarps = (threads + static_cast<int>(warp_width) - 1) / static_cast<int>(warp_width);
  std::vector<double> slots(static_cast<size_t>(2 * nwarps), kNaN);
  auto out = at::empty({rows}, at::kDouble);
  const double* v = values.data_ptr<double>();
  double* o = out.data_ptr<double>();
  launch_groups(1, threads, static_cast<int>(warp_width), parse_schedule(schedule), [&](const EmuGroupCtx& ctx) {
    for (int64_t r = 0; r < rows; ++r) {
      kc::row_sum_post(ctx, v[r * threads + ctx.tid], slots.data(), r);
      ctx.sync();
      if (ctx.tid == 0) o[r] = kc::row_sum_collect(ctx, slots.data(), r);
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
  m.def("_race_probe", &race_probe, "Pascal recurrence on ping-pong rows (scheduler test)");
  m.def("_divergent_sync_v2", &divergent_sync_v2, "only thread 0 reaches the barrier (scheduler test)");
  m.def("_warp_sum_probe", &warp_sum_probe, "deferred per-row sums (reduction test)");
}

}  // namespace kc_emu
