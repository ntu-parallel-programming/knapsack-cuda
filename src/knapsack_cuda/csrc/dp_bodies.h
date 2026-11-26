// Kernel bodies of Algorithms 1-4, written once for the GPU and the emulator.
//
// Pattern (race-free by construction): in each DP row step a thread reads only
// the neighbouring row computed in the previous step and writes only the
// current row, for the columns c = tid, tid + nthreads, ...; then ctx.sync().
// With nthreads == 1 the same loops cover every column sequentially.
#pragma once

#include "dp_cells.h"
#include "kc_portable.h"

namespace kc {

// Algorithm 1: smoothed DP values V and pick probabilities Q for one instance
// (block = batch index). Writes v_final[b] = V[b, n, C].
template <class Ctx, class T>
KC_D void value_body(const Ctx& ctx, const T* theta, const int64_t* weights, int64_t n, int64_t C, T gamma,
                     int constraint, int reg, T* V, T* Q, T* v_final) {
  const int64_t b = ctx.block;
  const int64_t width = C + 1;
  const T ninf = neg_inf<T>();

  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    const int64_t o = table_offset(b, 0, c, n, width);
    V[o] = (c == 0 || constraint == KC_KNAPSACK) ? T(0) : ninf;
    Q[o] = T(0);
  }
  ctx.sync();

  for (int64_t i = 1; i <= n; ++i) {
    const T ti = theta[b * n + (i - 1)];
    const int64_t wi = weights[b * n + (i - 1)];
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T v_skip = V[table_offset(b, i - 1, c, n, width)];
      T v_pick = ninf;
      if (c >= wi) {
        const T prev = V[table_offset(b, i - 1, c - wi, n, width)];
        if (prev > ninf) {
          v_pick = prev + ti;
        }
      }
      const int64_t o = table_offset(b, i, c, n, width);
      if (v_skip <= ninf && v_pick <= ninf) {
        V[o] = ninf;
        Q[o] = T(0);
      } else {
        T v, q;
        smooth_max(v_skip, v_pick, gamma, reg, v, q);
        V[o] = v;
        Q[o] = q;
      }
    }
    ctx.sync();
  }

  if (ctx.tid == 0) {
    v_final[b] = V[table_offset(b, n, C, n, width)];
  }
}

}  // namespace kc
