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

// Block-wide sum of one partial value per thread (any thread count).
// `scratch` holds nthreads elements shared by the block.
template <class Ctx, class T>
KC_D T block_sum(const Ctx& ctx, T partial, T* scratch) {
  scratch[ctx.tid] = partial;
  ctx.sync();
  for (int stride = 1; stride < ctx.nthreads; stride *= 2) {
    if (ctx.tid % (2 * stride) == 0 && ctx.tid + stride < ctx.nthreads) {
      scratch[ctx.tid] += scratch[ctx.tid + stride];
    }
    ctx.sync();
  }
  const T total = scratch[0];
  ctx.sync();
  return total;
}

// Algorithm 2, backward recursion: marginal state probabilities E.
template <class Ctx, class T>
KC_D void layer_body(const Ctx& ctx, const T* Q, const int64_t* weights, int64_t n, int64_t C, T* E) {
  const int64_t b = ctx.block;
  const int64_t width = C + 1;
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    E[table_offset(b, n, c, n, width)] = (c == C) ? T(1) : T(0);
  }
  ctx.sync();
  for (int64_t i = n - 1; i >= 0; --i) {
    const int64_t w_next = weights[b * n + i];
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const int64_t up = table_offset(b, i + 1, c, n, width);
      T val = E[up] * (T(1) - Q[up]);
      if (c + w_next <= C) {
        const int64_t pick = table_offset(b, i + 1, c + w_next, n, width);
        val += E[pick] * Q[pick];
      }
      E[table_offset(b, i, c, n, width)] = val;
    }
    ctx.sync();
  }
}

// Algorithm 2, assembly: y[b, i-1] = sum_c E[b, i, c] * Q[b, i, c].
// One block per (b, i): block = b * n + (i - 1).
template <class Ctx, class T>
KC_D void rowdot_y_body(const Ctx& ctx, const T* E, const T* Q, int64_t n, int64_t C, T* y, T* scratch) {
  const int64_t b = ctx.block / n;
  const int64_t i = ctx.block % n + 1;
  const int64_t width = C + 1;
  T partial = T(0);
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    const int64_t o = table_offset(b, i, c, n, width);
    partial += E[o] * Q[o];
  }
  const T total = block_sum(ctx, partial, scratch);
  if (ctx.tid == 0) {
    y[b * n + (i - 1)] = total;
  }
}

// Algorithm 4, forward recursion: directional derivative of the values.
template <class Ctx, class T>
KC_D void vdot_body(const Ctx& ctx, const T* Q, const int64_t* weights, const T* z, int64_t n, int64_t C, T* Vd) {
  const int64_t b = ctx.block;
  const int64_t width = C + 1;
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    Vd[table_offset(b, 0, c, n, width)] = T(0);
  }
  ctx.sync();
  for (int64_t i = 1; i <= n; ++i) {
    const T zi = z[b * n + (i - 1)];
    const int64_t wi = weights[b * n + (i - 1)];
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const T q = Q[table_offset(b, i, c, n, width)];
      const T pick = (c >= wi) ? Vd[table_offset(b, i - 1, c - wi, n, width)] + zi : T(0);
      Vd[table_offset(b, i, c, n, width)] = pick * q + Vd[table_offset(b, i - 1, c, n, width)] * (T(1) - q);
    }
    ctx.sync();
  }
}

// Algorithm 4, backward recursion: directional derivative of the marginals.
template <class Ctx, class T>
KC_D void edot_body(const Ctx& ctx, const T* Q, const T* E, const T* Vd, const int64_t* weights, const T* z,
                    int64_t n, int64_t C, T gamma, int reg, T* Ed) {
  const int64_t b = ctx.block;
  const int64_t width = C + 1;
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    Ed[table_offset(b, n, c, n, width)] = T(0);
  }
  ctx.sync();
  for (int64_t i = n - 1; i >= 0; --i) {
    const int64_t w_next = weights[b * n + i];
    const T z_next = z[b * n + i];
    for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
      const int64_t up = table_offset(b, i + 1, c, n, width);
      const T vd = Vd[table_offset(b, i, c, n, width)];
      const T q_skip = Q[up];
      const T prev_skip = (c >= w_next) ? Vd[table_offset(b, i, c - w_next, n, width)] : T(0);
      T val = Ed[up] * (T(1) - q_skip) - E[up] * dq_dv(q_skip, gamma, reg) * (prev_skip - vd + z_next);
      if (c + w_next <= C) {
        const int64_t pick = table_offset(b, i + 1, c + w_next, n, width);
        const T q_pick = Q[pick];
        val += Ed[pick] * q_pick +
               E[pick] * dq_dv(q_pick, gamma, reg) * (vd - Vd[table_offset(b, i, c + w_next, n, width)] + z_next);
      }
      Ed[table_offset(b, i, c, n, width)] = val;
    }
    ctx.sync();
  }
}

// Algorithm 4, assembly: one block per (b, i), block = b * n + (i - 1).
template <class Ctx, class T>
KC_D void rowdot_vjp_body(const Ctx& ctx, const T* Q, const T* E, const T* Vd, const T* Ed, const int64_t* weights,
                          const T* z, int64_t n, int64_t C, T gamma, int reg, T* out, T* scratch) {
  const int64_t b = ctx.block / n;
  const int64_t i = ctx.block % n + 1;
  const int64_t width = C + 1;
  const T zi = z[b * n + (i - 1)];
  const int64_t wi = weights[b * n + (i - 1)];
  T partial = T(0);
  for (int64_t c = ctx.tid; c < width; c += ctx.nthreads) {
    const int64_t o = table_offset(b, i, c, n, width);
    const T q = Q[o];
    const T v_prev = Vd[table_offset(b, i - 1, c, n, width)];
    const T prev = (c >= wi) ? Vd[table_offset(b, i - 1, c - wi, n, width)] : T(0);
    partial += Ed[o] * q + E[o] * (prev - v_prev + zi) * dq_dv(q, gamma, reg);
  }
  const T total = block_sum(ctx, partial, scratch);
  if (ctx.tid == 0) {
    out[b * n + (i - 1)] = total;
  }
}

// Algorithm 3 for one (b, s) pair: ancestral sampling driven by uniforms.
// noise and out are (B, S, n); flat = b * S + s.
template <class T>
KC_HD void sample_one(const T* Q, const int64_t* weights, const T* noise, T* out, int64_t n, int64_t C, int64_t S,
                      int64_t flat) {
  const int64_t b = flat / S;
  const int64_t width = C + 1;
  int64_t c = C;
  for (int64_t i = n; i >= 1; --i) {
    const int64_t wi = weights[b * n + (i - 1)];
    const bool pick = c >= wi && noise[flat * n + (i - 1)] < Q[table_offset(b, i, c, n, width)];
    out[flat * n + (i - 1)] = pick ? T(1) : T(0);
    if (pick) c -= wi;
  }
}

template <class Ctx, class T>
KC_D void sample_body(const Ctx& ctx, const T* Q, const int64_t* weights, const T* noise, T* out, int64_t batch,
                      int64_t n, int64_t C, int64_t S) {
  const int64_t flat = ctx.block * ctx.nthreads + ctx.tid;
  if (flat < batch * S) {
    sample_one(Q, weights, noise, out, n, C, S, flat);
  }
}

}  // namespace kc
