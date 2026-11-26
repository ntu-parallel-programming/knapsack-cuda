// Per-cell math of the smoothed DP, identical to the official implementation
// (diff_knapsack._omega_value_and_choice / _omega_derivative) and to numba_opt.
#pragma once

#include "kc_portable.h"

namespace kc {

// Smoothed max of (skip, pick) -> value v and pick probability q.
// Precondition: at least one of v_skip, v_pick is finite.
template <class T>
KC_HD void smooth_max(T v_skip, T v_pick, T gamma, int reg, T& v, T& q) {
  const T ninf = neg_inf<T>();
  if (reg == KC_SHANNON) {
    const T m = kmax(v_skip, v_pick);
    v = m + gamma * klog(kexp((v_skip - m) / gamma) + kexp((v_pick - m) / gamma));
    q = kexp((v_pick - v) / gamma);
    return;
  }
  if (v_pick > ninf && v_skip > ninf) {
    const T delta = v_skip - v_pick;
    if (reg == KC_GINI) {
      q = kmin(kmax((-delta + gamma) / (T(2) * gamma), T(0)), T(1));
    } else {
      const T c_bar = kmin(kmax(-delta / (T(2) * gamma), T(-1)), T(1));
      q = T(0.5) * (T(1) + c_bar * ksqrt(T(2) - c_bar * c_bar));
    }
  } else if (v_pick > ninf) {
    q = T(1);
  } else {
    q = T(0);
  }
  if (q <= T(0)) {
    v = v_skip;
    return;
  }
  if (q >= T(1)) {
    v = v_pick;
    return;
  }
  const T delta = v_skip - v_pick;
  if (reg == KC_GINI) {
    v = v_skip - q * delta + gamma * q * (T(1) - q);
  } else {
    v = v_skip - delta * q + (T(4) * gamma / T(3)) * (T(1) - kpow15(q) - kpow15(T(1) - q));
  }
}

// Derivative of the pick probability with respect to the pick value.
template <class T>
KC_HD T dq_dv(T q, T gamma, int reg) {
  if (reg == KC_SHANNON) {
    return q * (T(1) - q) / gamma;
  }
  if (q > T(0) && q < T(1)) {
    if (reg == KC_GINI) {
      return T(1) / (T(2) * gamma);
    }
    return (T(1) / gamma) / (T(1) / ksqrt(q) + T(1) / ksqrt(T(1) - q));
  }
  return T(0);
}

}  // namespace kc
