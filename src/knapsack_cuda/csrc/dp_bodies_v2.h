// cuda_v2 kernel bodies, written once for the GPU and the emulator.
//
// Bodies are written against a *group context* `ctx` (one group = the threads
// working on one batch instance):
//   int64_t ctx.instance;     // batch index of this group
//   int     ctx.tid;          // thread index inside the group
//   int     ctx.nthreads;     // threads per group
//   int     ctx.warp_width;   // threads per (emulated) warp
//   void    ctx.sync();       // group barrier (__syncthreads or __syncwarp)
//   int     ctx.lane(), ctx.warp(), ctx.nwarps();
//   T       ctx.shfl_down(T v, int offset);  // lane + offset of this warp
// Row buffers are passed in as a pointer (shared memory or global scratch);
// a body never knows which.
#pragma once

#include "dp_cells.h"
#include "kc_portable.h"

namespace kc {

// Sum over the lanes of one warp; the result is valid in lane 0. Lanes that do
// not exist contribute 0 (the emulator's partial last warp), so the tree is
// exact for any warp width.
template <class Ctx, class T>
KC_D T warp_sum(const Ctx& ctx, T v) {
  int span = 1;
  while (span < ctx.warp_width) span *= 2;
  for (int offset = span / 2; offset > 0; offset /= 2) {
    v += ctx.shfl_down(v, offset);
  }
  return v;
}

// Deferred per-row sums. Every thread posts its partial for a row before the
// row barrier, and thread 0 collects the total after that barrier, while the
// next row is computed. Slots hold 2 * nwarps values (one set per row parity),
// so a post for row r + 2 can never overwrite a set still being collected.
// Neither helper contains a group barrier: they ride on the row barrier.
template <class Ctx, class T>
KC_D void row_sum_post(const Ctx& ctx, T partial, T* slots, int64_t parity) {
  const T s = warp_sum(ctx, partial);
  if (ctx.lane() == 0) {
    slots[(parity & 1) * ctx.nwarps() + ctx.warp()] = s;
  }
}

template <class Ctx, class T>
KC_D T row_sum_collect(const Ctx& ctx, const T* slots, int64_t parity) {
  T total = T(0);
  const int64_t base = (parity & 1) * ctx.nwarps();
  for (int w = 0; w < ctx.nwarps(); ++w) {
    total += slots[base + w];
  }
  return total;
}

}  // namespace kc
