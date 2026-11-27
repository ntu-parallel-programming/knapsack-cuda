// Execution machinery of the CPU emulator.
//
// v1 bodies run with `launch` (all threads of a block concurrently, one
// barrier per block). v2 bodies run with `launch_groups`, which adds emulated
// warps (warp barriers and shuffles) and a choice of schedule:
//  * concurrent: every thread of a group is an OS thread running freely;
//  * forward / reverse: the threads of a group run one at a time, in tid
//    order or reverse tid order, handing over at every barrier. A missing
//    barrier then lets one thread run ahead and read rows its neighbours
//    have not written yet: a deterministic wrong result, not a rare one.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kc_emu {

constexpr int kMaxConcurrentThreads = 256;
constexpr double kDefaultTimeout = 30.0;

inline const char* divergent_message() {
  return "barrier timeout: divergent sync? (not every thread of the block reached ctx.sync())";
}

// Raised in the other threads of a group after one of them failed.
struct GroupAborted : std::runtime_error {
  GroupAborted() : std::runtime_error("another thread of the group failed") {}
};

class Barrier {
 public:
  Barrier(int count, double timeout_s) : count_(count), timeout_(timeout_s) {}

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) throw GroupAborted();
    if (broken_) throw std::runtime_error(divergent_message());
    const uint64_t generation = generation_;
    if (++arrived_ == count_) {
      arrived_ = 0;
      ++generation_;
      cv_.notify_all();
      return;
    }
    const bool released = cv_.wait_for(lock, std::chrono::duration<double>(timeout_),
                                       [&] { return generation_ != generation || broken_ || aborted_; });
    if (aborted_) throw GroupAborted();
    if (!released || broken_) {
      broken_ = true;
      cv_.notify_all();
      throw std::runtime_error(divergent_message());
    }
  }

  void abort() {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  int count_;
  int arrived_ = 0;
  uint64_t generation_ = 0;
  bool broken_ = false;
  bool aborted_ = false;
  double timeout_;
};

// ---------------------------------------------------------------------------
// v1: one block barrier
// ---------------------------------------------------------------------------

struct EmuCtx {
  int64_t block;
  int tid;
  int nthreads;
  Barrier* barrier;
  void sync() const { barrier->wait(); }
};

// Runs body(ctx) for every (block, thread) of a grid.
inline void launch(int64_t grid, int threads, const std::function<void(const EmuCtx&)>& body,
                   double timeout_s = kDefaultTimeout) {
  if (threads < 1) throw std::invalid_argument("threads per block must be >= 1");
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

// ---------------------------------------------------------------------------
// v2: groups with emulated warps and selectable schedules
// ---------------------------------------------------------------------------

enum class Schedule { kConcurrent, kForward, kReverse };

inline Schedule parse_schedule(const std::string& name) {
  if (name == "concurrent") return Schedule::kConcurrent;
  if (name == "forward") return Schedule::kForward;
  if (name == "reverse") return Schedule::kReverse;
  throw std::runtime_error("unknown emulator schedule '" + name + "' (expected concurrent, forward or reverse)");
}

// Synchronisation of one group. Barrier key -1 is the group barrier, key w >= 0
// the barrier of emulated warp w.
class GroupSync {
 public:
  virtual ~GroupSync() = default;
  virtual void start(int tid) = 0;
  virtual void barrier(int tid, int key) = 0;
  virtual void finish(int tid) = 0;
  virtual void abort() = 0;
};

class ConcurrentSync final : public GroupSync {
 public:
  ConcurrentSync(int nthreads, int warp_width, double timeout_s) : group_(nthreads, timeout_s) {
    for (int first = 0; first < nthreads; first += warp_width) {
      warps_.emplace_back(std::make_unique<Barrier>(std::min(warp_width, nthreads - first), timeout_s));
    }
  }
  void start(int) override {}
  void barrier(int, int key) override { (key < 0 ? group_ : *warps_[static_cast<size_t>(key)]).wait(); }
  void finish(int) override {}
  void abort() override {
    group_.abort();
    for (auto& w : warps_) w->abort();
  }

 private:
  Barrier group_;
  std::vector<std::unique_ptr<Barrier>> warps_;
};

// One thread at a time. A thread that blocks at a barrier or finishes passes
// the baton to the next runnable thread in schedule order (cyclically); the
// thread that completes a barrier hands it to the first released thread.
class SerialSync final : public GroupSync {
 public:
  SerialSync(int nthreads, int warp_width, bool reverse)
      : n_(nthreads), warp_width_(warp_width), state_(static_cast<size_t>(nthreads), kRunnable),
        key_(static_cast<size_t>(nthreads), 0), pos_(static_cast<size_t>(nthreads)) {
    for (int k = 0; k < n_; ++k) order_.push_back(reverse ? n_ - 1 - k : k);
    for (int k = 0; k < n_; ++k) pos_[static_cast<size_t>(order_[static_cast<size_t>(k)])] = k;
    arrived_warp_.assign(static_cast<size_t>((n_ + warp_width_ - 1) / warp_width_), 0);
    baton_ = order_[0];
  }

  void start(int tid) override {
    std::unique_lock<std::mutex> lock(mutex_);
    wait_for_turn(lock, tid);
  }

  void barrier(int tid, int key) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_) throw GroupAborted();
    state_[static_cast<size_t>(tid)] = kBlocked;
    key_[static_cast<size_t>(tid)] = key;
    int& arrived = key < 0 ? arrived_group_ : arrived_warp_[static_cast<size_t>(key)];
    if (++arrived == members(key)) {
      // The released threads keep running, the first of them in schedule order:
      // after a warp barrier that warp runs ahead of the others, so a missing
      // group barrier lets it read rows the other warps have not written yet.
      arrived = 0;
      int first = -1;
      for (int k = 0; k < n_; ++k) {
        const int t = order_[static_cast<size_t>(k)];
        if (state_[static_cast<size_t>(t)] == kBlocked && key_[static_cast<size_t>(t)] == key) {
          state_[static_cast<size_t>(t)] = kRunnable;
          if (first < 0) first = t;
        }
      }
      baton_ = first;
      cv_.notify_all();
    } else {
      pass_baton(tid);
    }
    wait_for_turn(lock, tid);
  }

  void finish(int tid) override {
    std::unique_lock<std::mutex> lock(mutex_);
    state_[static_cast<size_t>(tid)] = kDone;
    pass_baton(tid);
  }

  void abort() override {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    cv_.notify_all();
  }

 private:
  enum State { kRunnable, kBlocked, kDone };

  int members(int key) const { return key < 0 ? n_ : std::min(warp_width_, n_ - key * warp_width_); }

  void wait_for_turn(std::unique_lock<std::mutex>& lock, int tid) {
    cv_.wait(lock, [&] { return aborted_ || divergent_ || baton_ == tid; });
    if (divergent_) throw std::runtime_error("divergent sync: no thread of the group can run, but some never finished");
    if (aborted_) throw GroupAborted();
  }

  // Caller holds the lock.
  void pass_baton(int from) {
    for (int k = 1; k <= n_; ++k) {
      const int t = order_[static_cast<size_t>((pos_[static_cast<size_t>(from)] + k) % n_)];
      if (state_[static_cast<size_t>(t)] == kRunnable) {
        baton_ = t;
        cv_.notify_all();
        return;
      }
    }
    baton_ = -1;
    if (std::any_of(state_.begin(), state_.end(), [](State s) { return s != kDone; })) {
      divergent_ = true;
      cv_.notify_all();
      throw std::runtime_error("divergent sync: no thread of the group can run, but some never finished");
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  int n_;
  int warp_width_;
  std::vector<State> state_;
  std::vector<int> key_;
  std::vector<int> pos_;
  std::vector<int> order_;
  std::vector<int> arrived_warp_;
  int arrived_group_ = 0;
  int baton_;
  bool aborted_ = false;
  bool divergent_ = false;
};

// Group context of the v2/v3 bodies (same members as the CUDA group contexts).
// A group may be split into blocks of `block_threads` threads (a grid launch:
// one group per instance spanning several blocks). Warps, reduction slots and
// block_tid() are then per block, tile() is the block's index in the group, and
// row sums are emitted to `partials` (one value per block) instead of `out`.
struct EmuGroupCtx {
  int64_t instance;
  int tid;
  int nthreads;
  int warp_width;
  GroupSync* group;
  double* shuffle;  // nthreads values shared by the group
  int block_threads = 0;  // 0: the whole group is one block
  int tiles = 1;
  void* partials = nullptr;

  int block_size() const { return block_threads > 0 ? block_threads : nthreads; }
  void sync() const { group->barrier(tid, -1); }
  int lane() const { return tid % warp_width; }
  int warp() const { return (tid % block_size()) / warp_width; }
  int nwarps() const { return (block_size() + warp_width - 1) / warp_width; }
  int block_tid() const { return tid % block_size(); }
  int tile() const { return tid / block_size(); }

  // Value of lane `lane() + offset` of this warp, 0 when that lane does not exist.
  template <class T>
  T shfl_down(T v, int offset) const {
    const int key = tid / warp_width;  // warps never straddle blocks
    const int lanes = std::min(warp_width, block_size() - warp() * warp_width);
    shuffle[tid] = static_cast<double>(v);
    group->barrier(tid, key);
    const int src = lane() + offset;
    const T out = src < lanes ? static_cast<T>(shuffle[tid - lane() + src]) : T(0);
    group->barrier(tid, key);
    return out;
  }
};

// Runs body(ctx) for every thread of `groups` groups of `threads` threads.
// With block_threads > 0 each group is split into blocks of that size (see
// EmuGroupCtx) and block row sums go to `partials`.
inline void launch_groups(int64_t groups, int threads, int warp_width, Schedule schedule,
                          const std::function<void(const EmuGroupCtx&)>& body,
                          double timeout_s = kDefaultTimeout, int block_threads = 0, void* partials = nullptr) {
  if (threads < 1) throw std::invalid_argument("threads per group must be >= 1");
  if (warp_width < 1 || warp_width > threads) throw std::invalid_argument("warp width must be in [1, threads]");
  if (block_threads > 0 && (threads % block_threads != 0 || block_threads % warp_width != 0)) {
    throw std::invalid_argument("warp width must divide the block size, and the block size the group size");
  }
  const int tiles = block_threads > 0 ? threads / block_threads : 1;
  const int64_t per_wave = std::max<int64_t>(1, kMaxConcurrentThreads / threads);
  for (int64_t first = 0; first < groups; first += per_wave) {
    const int64_t last = std::min(groups, first + per_wave);
    const size_t count = static_cast<size_t>(last - first);
    std::vector<std::unique_ptr<GroupSync>> syncs;
    std::vector<std::vector<double>> shuffles(count, std::vector<double>(static_cast<size_t>(threads)));
    for (size_t g = 0; g < count; ++g) {
      if (schedule == Schedule::kConcurrent) {
        syncs.emplace_back(std::make_unique<ConcurrentSync>(threads, warp_width, timeout_s));
      } else {
        syncs.emplace_back(std::make_unique<SerialSync>(threads, warp_width, schedule == Schedule::kReverse));
      }
    }
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(count * static_cast<size_t>(threads));
    std::vector<char> aborted(errors.size(), 0);
    for (size_t g = 0; g < count; ++g) {
      GroupSync* sync = syncs[g].get();
      double* shuffle = shuffles[g].data();
      const int64_t instance = first + static_cast<int64_t>(g);
      for (int t = 0; t < threads; ++t) {
        const size_t slot = g * static_cast<size_t>(threads) + static_cast<size_t>(t);
        workers.emplace_back([&, sync, shuffle, instance, t, slot] {
          try {
            sync->start(t);
            body(EmuGroupCtx{instance, t, threads, warp_width, sync, shuffle, block_threads, tiles, partials});
            sync->finish(t);
          } catch (const GroupAborted&) {
            errors[slot] = std::current_exception();
            aborted[slot] = 1;
          } catch (...) {
            errors[slot] = std::current_exception();
            sync->abort();
          }
        });
      }
    }
    for (auto& w : workers) w.join();
    // Report the original failure, not the aborts it caused in other threads.
    for (size_t k = 0; k < errors.size(); ++k) {
      if (errors[k] && !aborted[k]) std::rethrow_exception(errors[k]);
    }
    for (auto& e : errors) {
      if (e) std::rethrow_exception(e);
    }
  }
}

}  // namespace kc_emu
