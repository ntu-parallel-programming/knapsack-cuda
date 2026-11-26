// CPU emulation of the CUDA kernels: runs the very same kernel bodies
// (dp_bodies.h) with `threads` OS threads per block and a block barrier, so
// indexing, -inf handling, reductions and barrier placement are exercised
// without a GPU. Blocks of one launch run concurrently in waves.
#include <torch/extension.h>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "dp_bodies.h"

namespace {

constexpr int kMaxConcurrentThreads = 256;
constexpr double kDefaultTimeout = 30.0;

class Barrier {
 public:
  Barrier(int count, double timeout_s) : count_(count), timeout_(timeout_s) {}

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (broken_) throw std::runtime_error(message());
    const uint64_t generation = generation_;
    if (++arrived_ == count_) {
      arrived_ = 0;
      ++generation_;
      cv_.notify_all();
      return;
    }
    const bool released = cv_.wait_for(lock, std::chrono::duration<double>(timeout_),
                                       [&] { return generation_ != generation || broken_; });
    if (!released || broken_) {
      broken_ = true;
      cv_.notify_all();
      throw std::runtime_error(message());
    }
  }

 private:
  static std::string message() {
    return "barrier timeout: divergent sync? (not every thread of the block reached ctx.sync())";
  }
  std::mutex mutex_;
  std::condition_variable cv_;
  int count_;
  int arrived_ = 0;
  uint64_t generation_ = 0;
  bool broken_ = false;
  double timeout_;
};

struct EmuCtx {
  int64_t block;
  int tid;
  int nthreads;
  Barrier* barrier;
  void sync() const { barrier->wait(); }
};

// Runs body(ctx) for every (block, thread) of a grid.
void launch(int64_t grid, int threads, const std::function<void(const EmuCtx&)>& body,
            double timeout_s = kDefaultTimeout) {
  TORCH_CHECK(threads >= 1, "threads per block must be >= 1");
  const int64_t per_wave = std::max<int64_t>(1, kMaxConcurrentThreads / threads);
  for (int64_t first = 0; first < grid; first += per_wave) {
    const int64_t last = std::min(grid, first + per_wave);
    std::vector<std::unique_ptr<Barrier>> barriers;
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(static_cast<size_t>((last - first) * threads));
    for (int64_t b = first; b < last; ++b) {
      barriers.emplace_back(std::make_unique<Barrier>(threads, timeout_s));
      Barrier* barrier = barriers.back().get();
      for (int t = 0; t < threads; ++t) {
        const size_t slot = static_cast<size_t>((b - first) * threads + t);
        workers.emplace_back([&, b, t, barrier, slot] {
          try {
            body(EmuCtx{b, t, threads, barrier});
          } catch (...) {
            errors[slot] = std::current_exception();
          }
        });
      }
    }
    for (auto& w : workers) w.join();
    for (auto& e : errors) {
      if (e) std::rethrow_exception(e);
    }
  }
}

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
  m.def("_table_offset", &table_offset);
  m.def("_divergent_sync", &divergent_sync);
}
