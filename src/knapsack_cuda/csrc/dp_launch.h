// Launch configuration of the kernels (host side, torch-free).
//
// Shared by the CUDA launchers and the CPU emulator, so the rules (threads
// per group, groups per block, shared or global row buffers) are unit tested
// on the CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

// Largest block the launchers use. __launch_bounds__ makes the compiler keep
// the block kernels within the register budget of a 1024-thread block on any
// toolkit version, so wide launches cannot fail with "too many resources".
#define KC_MAX_BLOCK 1024
// Instances per block of the warp-group kernels (one warp each).
#define KC_WARP_GROUPS_PER_BLOCK 4
// Dynamic shared memory a block may use without opting in.
#define KC_DEFAULT_SHARED_BYTES 49152

namespace kc {

// Threads per block: an explicit override, else the next power of two of the
// row width clamped to [32, 1024] (always a multiple of the warp size).
inline int threads_for_width(int64_t width, int64_t threads_per_block) {
  if (threads_per_block > 0) return static_cast<int>(threads_per_block);
  int threads = 32;
  while (threads < width && threads < KC_MAX_BLOCK) threads *= 2;
  return threads;
}

inline int64_t round16(int64_t bytes) { return (bytes + 15) / 16 * 16; }

struct LaunchPlan {
  int threads;           // threads per group (one group per instance)
  int groups_per_block;  // instances per block (1 for block groups)
  bool rows_in_shared;   // row buffers in shared memory, else in global scratch
  int64_t slot_bytes;    // reduction slots per group (always in shared memory)
  int64_t row_bytes;     // row buffers per group
  int64_t group_bytes;   // shared memory per group: slots, then rows if shared
  int64_t shared_bytes;  // dynamic shared memory per block
  int64_t grid;          // blocks
};

// `rows` row buffers of `width` elements of `itemsize` bytes per group.
// `threads == 0` applies the v1 rule. Warp groups pack several instances per
// block (one warp each) and shrink the packing until their rows fit.
inline LaunchPlan plan_launch(int64_t batch, int64_t width, int itemsize, int rows, int threads, bool warp_groups,
                              bool allow_shared_rows, int64_t shared_limit, int warp_width) {
  if (threads == 0) threads = threads_for_width(width, 0);
  if (threads < 1 || warp_width < 1) throw std::runtime_error("threads and warp width must be positive");
  if (warp_groups && threads != warp_width) {
    throw std::runtime_error("warp groups need threads per group == warp width");
  }
  LaunchPlan p{};
  p.threads = threads;
  const int64_t nwarps = (threads + warp_width - 1) / warp_width;
  p.slot_bytes = round16(2 * nwarps * itemsize);
  p.row_bytes = round16(static_cast<int64_t>(rows) * width * itemsize);
  const int64_t packed = warp_groups ? std::min<int64_t>(KC_WARP_GROUPS_PER_BLOCK, std::max<int64_t>(batch, 1)) : 1;
  int64_t gpb = packed;
  while (gpb > 1 && gpb * (p.slot_bytes + p.row_bytes) > shared_limit) --gpb;
  p.rows_in_shared = allow_shared_rows && gpb * (p.slot_bytes + p.row_bytes) <= shared_limit;
  if (!p.rows_in_shared) gpb = packed;
  p.groups_per_block = static_cast<int>(gpb);
  p.group_bytes = p.slot_bytes + (p.rows_in_shared ? p.row_bytes : 0);
  p.shared_bytes = gpb * p.group_bytes;
  p.grid = batch > 0 ? (batch + gpb - 1) / gpb : 0;
  return p;
}

}  // namespace kc
