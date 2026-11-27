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
//   int     ctx.block_tid(), ctx.tile();     // thread in its block, block in the group
//   int     ctx.tiles;  void* ctx.partials;  // grid groups: blocks per group, row partials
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

// The row sum of one item, after the row barrier. A block (or warp) group
// writes the total of its slots straight to out[index]. In a grid group the
// slots are per block: each block writes its partial to
// partials[index * tiles + tile], and sum_partials adds them up afterwards in a
// fixed order, so the result never depends on timing.
template <class Ctx, class T>
KC_D void row_sum_emit(const Ctx& ctx, const T* slots, int64_t parity, T* out, int64_t index) {
  if (ctx.block_tid() == 0) {
    const T total = row_sum_collect(ctx, slots, parity);
    if (ctx.partials == nullptr) {
      out[index] = total;
    } else {
      static_cast<T*>(ctx.partials)[index * ctx.tiles + ctx.tile()] = total;
    }
  }
}

// Sum of the `tiles` block partials of entry k, in increasing block order.
template <class T>
KC_HD T sum_partials(const T* partials, int tiles, int64_t k) {
  T total = T(0);
  for (int t = 0; t < tiles; ++t) {
    total += partials[k * tiles + t];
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

// Algorithm 2, backward recursion with the E rows in two ping-pong buffers.
// kFuse = false (L1): every E row is also written to the global E table and y
// is assembled afterwards by the row-dot kernel. kFuse = true (L2): no E table;
// the step that computes E[i] from E[i+1] also accumulates
// y[b, i] = sum_c E[i+1, c] Q[i+1, c] through the deferred row sums.
template <class Ctx, class T, bool kFuse>
KC_D void layer_rows_body(const Ctx& ctx, const T* Q, const int64_t* weights, int64_t n, int64_t C, T* rows,
                          T* slots, T* E, T* y) {
  const int64_t b = ctx.instance;
  const int64_t width = C + 1;
  T* last = row_buffer(rows, n, width);
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    const T e = (c == C) ? T(1) : T(0);
    last[c] = e;
    if constexpr (!kFuse) E[table_offset(b, n, c, n, width)] = e;
  }
  ctx.sync();
  for (int64_t i = n - 1; i >= 0; --i) {
    const int64_t w_next = weights[b * n + i];
    const T* up_row = row_buffer(rows, i + 1, width);
    T* cur = row_buffer(rows, i, width);
    T partial = T(0);
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T q_up = Q[table_offset(b, i + 1, c, n, width)];
      const T e_up = up_row[c];
      T val = e_up * (T(1) - q_up);
      if (c + w_next <= C) {
        val += up_row[c + w_next] * Q[table_offset(b, i + 1, c + w_next, n, width)];
      }
      cur[c] = val;
      if constexpr (kFuse) {
        partial += e_up * q_up;
      } else {
        E[table_offset(b, i, c, n, width)] = val;
      }
    }
    if constexpr (kFuse) row_sum_post(ctx, partial, slots, i);
    ctx.sync();
    if constexpr (kFuse) row_sum_emit(ctx, slots, i, y, b * n + i);
  }
}

// Algorithm 4, forward recursion with the V-dot rows in two ping-pong buffers;
// every row is also written to the V-dot table (the backward reads it).
template <class Ctx, class T>
KC_D void vdot_rows_body(const Ctx& ctx, const T* Q, const int64_t* weights, const T* z, int64_t n, int64_t C,
                         T* rows, T* Vd) {
  const int64_t b = ctx.instance;
  const int64_t width = C + 1;
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    rows[c] = T(0);
    Vd[table_offset(b, 0, c, n, width)] = T(0);
  }
  ctx.sync();
  for (int64_t i = 1; i <= n; ++i) {
    const T zi = z[b * n + (i - 1)];
    const int64_t wi = weights[b * n + (i - 1)];
    const T* prev = row_buffer(rows, i - 1, width);
    T* cur = row_buffer(rows, i, width);
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T q = Q[table_offset(b, i, c, n, width)];
      const T pick = (c >= wi) ? prev[c - wi] + zi : T(0);
      const T val = pick * q + prev[c] * (T(1) - q);
      cur[c] = val;
      Vd[table_offset(b, i, c, n, width)] = val;
    }
    ctx.sync();
  }
}

// Algorithm 4, backward recursion of L1: E-dot rows in two ping-pong buffers,
// also written to the E-dot table for the row-dot assembly; E from its table.
template <class Ctx, class T>
KC_D void edot_rows_body(const Ctx& ctx, const T* Q, const T* E, const T* Vd, const int64_t* weights, const T* z,
                         int64_t n, int64_t C, T gamma, int reg, T* rows, T* Ed) {
  const int64_t b = ctx.instance;
  const int64_t width = C + 1;
  T* last = row_buffer(rows, n, width);
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    last[c] = T(0);
    Ed[table_offset(b, n, c, n, width)] = T(0);
  }
  ctx.sync();
  for (int64_t i = n - 1; i >= 0; --i) {
    const int64_t w_next = weights[b * n + i];
    const T z_next = z[b * n + i];
    const T* up_row = row_buffer(rows, i + 1, width);
    T* cur = row_buffer(rows, i, width);
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const int64_t up = table_offset(b, i + 1, c, n, width);
      const T vd = Vd[table_offset(b, i, c, n, width)];
      const T q_skip = Q[up];
      const T prev_skip = (c >= w_next) ? Vd[table_offset(b, i, c - w_next, n, width)] : T(0);
      T val = up_row[c] * (T(1) - q_skip) - E[up] * dq_dv(q_skip, gamma, reg) * (prev_skip - vd + z_next);
      if (c + w_next <= C) {
        const int64_t pick = table_offset(b, i + 1, c + w_next, n, width);
        const T q_pick = Q[pick];
        val += up_row[c + w_next] * q_pick +
               E[pick] * dq_dv(q_pick, gamma, reg) * (vd - Vd[table_offset(b, i, c + w_next, n, width)] + z_next);
      }
      cur[c] = val;
      Ed[table_offset(b, i, c, n, width)] = val;
    }
    ctx.sync();
  }
}

// Algorithm 4, fused backward of L2: one sweep that recomputes E (exactly as
// layer_rows_body), computes E-dot (as edot_body) and accumulates the output
// of item i + 1 (as rowdot_vjp_body) from E[i+1], E-dot[i+1], Q[i+1], V-dot[i].
// `rows` holds four buffers: the E pair, then the E-dot pair. No E or E-dot table.
template <class Ctx, class T>
KC_D void vjp_back_fused_body(const Ctx& ctx, const T* Q, const T* Vd, const int64_t* weights, const T* z, int64_t n,
                              int64_t C, T gamma, int reg, T* rows, T* slots, T* out) {
  const int64_t b = ctx.instance;
  const int64_t width = C + 1;
  T* e_rows = rows;
  T* ed_rows = rows + 2 * width;
  T* e_last = row_buffer(e_rows, n, width);
  T* ed_last = row_buffer(ed_rows, n, width);
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    e_last[c] = (c == C) ? T(1) : T(0);
    ed_last[c] = T(0);
  }
  ctx.sync();
  for (int64_t i = n - 1; i >= 0; --i) {
    const int64_t w_next = weights[b * n + i];
    const T z_next = z[b * n + i];
    const T* e_up = row_buffer(e_rows, i + 1, width);
    const T* ed_up = row_buffer(ed_rows, i + 1, width);
    T* e_cur = row_buffer(e_rows, i, width);
    T* ed_cur = row_buffer(ed_rows, i, width);
    T partial = T(0);
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T q_skip = Q[table_offset(b, i + 1, c, n, width)];
      const T vd = Vd[table_offset(b, i, c, n, width)];
      const T prev_skip = (c >= w_next) ? Vd[table_offset(b, i, c - w_next, n, width)] : T(0);
      const T dq_skip = dq_dv(q_skip, gamma, reg);
      T e_val = e_up[c] * (T(1) - q_skip);
      T ed_val = ed_up[c] * (T(1) - q_skip) - e_up[c] * dq_skip * (prev_skip - vd + z_next);
      if (c + w_next <= C) {
        const T q_pick = Q[table_offset(b, i + 1, c + w_next, n, width)];
        e_val += e_up[c + w_next] * q_pick;
        ed_val += ed_up[c + w_next] * q_pick +
                  e_up[c + w_next] * dq_dv(q_pick, gamma, reg) *
                      (vd - Vd[table_offset(b, i, c + w_next, n, width)] + z_next);
      }
      e_cur[c] = e_val;
      ed_cur[c] = ed_val;
      partial += ed_up[c] * q_skip + e_up[c] * (prev_skip - vd + z_next) * dq_skip;
    }
    row_sum_post(ctx, partial, slots, i);
    ctx.sync();
    row_sum_emit(ctx, slots, i, out, b * n + i);
  }
}

}  // namespace kc
