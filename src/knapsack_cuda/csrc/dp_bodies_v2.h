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

// Row buffer k (of `width` elements) of a ping-pong pair.
template <class T>
KC_HD T* row_buffer(T* rows, int64_t k, int64_t width) {
  return rows + (k & 1) * width;
}

// Algorithm 1 with the V rows in two ping-pong buffers (L1 and later): row i
// of V lives in buffer i & 1 and only Q is written to global memory. The cell
// arithmetic is that of value_body, so Q is identical to cuda_v1.
template <class Ctx, class T>
KC_D void value_rows_body(const Ctx& ctx, const T* theta, const int64_t* weights, int64_t n, int64_t C, T gamma,
                          int constraint, int reg, T* rows, T* Q, T* v_final) {
  const int64_t b = ctx.instance;
  const int64_t width = C + 1;
  const T ninf = neg_inf<T>();

  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    rows[c] = (c == 0 || constraint == KC_KNAPSACK) ? T(0) : ninf;
    Q[table_offset(b, 0, c, n, width)] = T(0);
  }
  ctx.sync();

  for (int64_t i = 1; i <= n; ++i) {
    const T ti = theta[b * n + (i - 1)];
    const int64_t wi = weights[b * n + (i - 1)];
    const T* prev = row_buffer(rows, i - 1, width);
    T* cur = row_buffer(rows, i, width);
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T v_skip = prev[c];
      T v_pick = ninf;
      if (c >= wi) {
        const T p = prev[c - wi];
        if (p > ninf) {
          v_pick = p + ti;
        }
      }
      const int64_t o = table_offset(b, i, c, n, width);
      if (v_skip <= ninf && v_pick <= ninf) {
        cur[c] = ninf;
        Q[o] = T(0);
      } else {
        T v, q;
        smooth_max(v_skip, v_pick, gamma, reg, v, q);
        cur[c] = v;
        Q[o] = q;
      }
    }
    ctx.sync();
  }

  if (ctx.tid == 0) {
    v_final[b] = row_buffer(rows, n, width)[C];
  }
}

}  // namespace kc
