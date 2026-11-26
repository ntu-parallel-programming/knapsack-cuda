"""Fixed CPU baseline: the official algorithms with integer dispatch.

The official implementation compares *string* arguments
(``regularizer == "shannon"``) inside helpers that run once per DP cell.
Under ``parallel=True`` this makes the multi-threaded code slower than the
single-threaded one (threads contend on the shared string object) and adds
serial overhead. This module keeps the exact same recursions and ``-inf``
semantics, but

* dispatches constraint/regularizer through integer codes,
* supports float32 and float64 storage (the dtype of ``theta``),
* parallelises over the batch, or over capacities within each DP row when the
  batch is too small to occupy the threads (official code nests ``prange``,
  which Numba serialises, so it is batch-parallel only). In ``"auto"`` mode a
  batch smaller than the thread count triggers a one-off measurement of both
  strategies per (op, shape) on a small probe problem, and the faster one is kept,
* writes every table cell explicitly, so tables are allocated with
  ``np.empty`` and first-touched by the worker threads.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

import numpy as np
from numba import njit, prange

from knapsack_cuda.backends.base import (
    Backend,
    BackendUnavailable,
    DPState,
    Inputs,
    numba_threads,
    resolve_threads,
    validate,
)

KNAPSACK, TOPK = 0, 1
SHANNON, GINI, TSALLIS = 0, 1, 2
CONSTRAINT_CODES = {"knapsack": KNAPSACK, "topk": TOPK}
REGULARIZER_CODES = {"shannon": SHANNON, "gini": GINI, "tsallis": TSALLIS}
PARALLEL_MODES = ("auto", "batch", "capacity")
T = TypeVar("T")

NEG_INF = -np.inf


# ----------------------------------------------------------------------------
# Per-cell helpers (inlined into every driver)
# ----------------------------------------------------------------------------


@njit(inline="always", cache=True)
def _smooth_max(v_skip, v_pick, gamma, reg):
    """Smoothed max of (skip, pick) and the pick probability q."""
    if reg == SHANNON:
        v_max = max(v_skip, v_pick)
        v_val = v_max + gamma * np.log(np.exp((v_skip - v_max) / gamma) + np.exp((v_pick - v_max) / gamma))
        return v_val, np.exp((v_pick - v_val) / gamma)

    if v_pick > NEG_INF and v_skip > NEG_INF:
        delta = v_skip - v_pick
        if reg == GINI:
            q = min(max((-delta + gamma) / (2.0 * gamma), 0.0), 1.0)
        else:
            c_bar = min(max(-delta / (2.0 * gamma), -1.0), 1.0)
            q = 0.5 * (1.0 + c_bar * np.sqrt(2.0 - c_bar * c_bar))
    elif v_pick > NEG_INF:
        q = 1.0
    else:
        q = 0.0

    if q <= 0.0:
        return v_skip, q
    if q >= 1.0:
        return v_pick, q
    delta = v_skip - v_pick
    if reg == GINI:
        return v_skip - q * delta + gamma * q * (1.0 - q), q
    return v_skip - delta * q + (4.0 * gamma / 3.0) * (1.0 - q**1.5 - (1.0 - q) ** 1.5), q


@njit(inline="always", cache=True)
def _dq_dv(q, gamma, reg):
    """Derivative of the pick probability w.r.t. the pick value."""
    if reg == SHANNON:
        return q * (1.0 - q) / gamma
    if 0.0 < q < 1.0:
        if reg == GINI:
            return 1.0 / (2.0 * gamma)
        return (1.0 / gamma) / (1.0 / np.sqrt(q) + 1.0 / np.sqrt(1.0 - q))
    return 0.0


@njit(inline="always", cache=True)
def _init_value_row(V, b, constraint):
    V[b, 0, 0] = 0.0
    fill = 0.0 if constraint == KNAPSACK else NEG_INF
    for c in range(1, V.shape[2]):
        V[b, 0, c] = fill


@njit(inline="always", cache=True)
def _value_cell(V, Q, b, i, c, ti, wi, gamma, reg):
    v_skip = V[b, i - 1, c]
    v_pick = NEG_INF
    if c >= wi:
        prev = V[b, i - 1, c - wi]
        if prev > NEG_INF:
            v_pick = prev + ti
    if v_skip <= NEG_INF and v_pick <= NEG_INF:
        V[b, i, c] = NEG_INF
        Q[b, i, c] = 0.0
        return
    v_val, q = _smooth_max(v_skip, v_pick, gamma, reg)
    V[b, i, c] = v_val
    Q[b, i, c] = q


@njit(inline="always", cache=True)
def _layer_cell(E, Q, b, i, c, w_next, capacity):
    val = E[b, i + 1, c] * (1.0 - Q[b, i + 1, c])
    if c + w_next <= capacity:
        val += E[b, i + 1, c + w_next] * Q[b, i + 1, c + w_next]
    E[b, i, c] = val


@njit(inline="always", cache=True)
def _vdot_cell(Vd, Q, b, i, c, zi, wi):
    q = Q[b, i, c]
    pick = 0.0
    if c >= wi:
        pick = Vd[b, i - 1, c - wi] + zi
    Vd[b, i, c] = pick * q + Vd[b, i - 1, c] * (1.0 - q)


@njit(inline="always", cache=True)
def _edot_cell(Ed, Vd, E, Q, b, i, c, w_next, z_next, capacity, gamma, reg):
    q_skip = Q[b, i + 1, c]
    dq_skip = -_dq_dv(q_skip, gamma, reg)
    prev_skip = 0.0
    if c >= w_next:
        prev_skip = Vd[b, i, c - w_next]
    val = Ed[b, i + 1, c] * (1.0 - q_skip) + E[b, i + 1, c] * dq_skip * (prev_skip - Vd[b, i, c] + z_next)
    if c + w_next <= capacity:
        q_pick = Q[b, i + 1, c + w_next]
        dq_pick = _dq_dv(q_pick, gamma, reg)
        val += Ed[b, i + 1, c + w_next] * q_pick + E[b, i + 1, c + w_next] * dq_pick * (
            Vd[b, i, c] - Vd[b, i, c + w_next] + z_next
        )
    Ed[b, i, c] = val


@njit(inline="always", cache=True)
def _vjp_row_sum(Ed, Vd, E, Q, b, i, zi, wi, gamma, reg):
    total = 0.0
    for c in range(Q.shape[2]):
        q = Q[b, i, c]
        prev = 0.0
        if c >= wi:
            prev = Vd[b, i - 1, c - wi]
        total += Ed[b, i, c] * q + E[b, i, c] * (prev - Vd[b, i - 1, c] + zi) * _dq_dv(q, gamma, reg)
    return total


@njit(inline="always", cache=True)
def _y_row_sum(E, Q, b, i):
    total = 0.0
    for c in range(Q.shape[2]):
        total += E[b, i, c] * Q[b, i, c]
    return total


# ----------------------------------------------------------------------------
# Algorithm 1: values
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _value_batch(theta, weights, gamma, constraint, reg, V, Q):
    batch, n = theta.shape
    width = V.shape[2]
    for b in prange(batch):
        _init_value_row(V, b, constraint)
        for c in range(width):
            Q[b, 0, c] = 0.0
        for i in range(1, n + 1):
            ti = theta[b, i - 1]
            wi = weights[b, i - 1]
            for c in range(width):
                _value_cell(V, Q, b, i, c, ti, wi, gamma, reg)


@njit(parallel=True, cache=True)
def _value_capacity(theta, weights, gamma, constraint, reg, V, Q):
    batch, n = theta.shape
    width = V.shape[2]
    for b in range(batch):
        _init_value_row(V, b, constraint)
        for c in prange(width):
            Q[b, 0, c] = 0.0
        for i in range(1, n + 1):
            ti = theta[b, i - 1]
            wi = weights[b, i - 1]
            for c in prange(width):
                _value_cell(V, Q, b, i, c, ti, wi, gamma, reg)


# ----------------------------------------------------------------------------
# Algorithm 2: relaxed operator
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _layer_batch(Q, weights, E, y):
    batch, n_plus_1, width = Q.shape
    n, capacity = n_plus_1 - 1, width - 1
    for b in prange(batch):
        for c in range(width):
            E[b, n, c] = 0.0
        E[b, n, capacity] = 1.0
        for i in range(n - 1, -1, -1):
            w_next = weights[b, i]
            for c in range(width):
                _layer_cell(E, Q, b, i, c, w_next, capacity)
        for i in range(1, n + 1):
            y[b, i - 1] = _y_row_sum(E, Q, b, i)


@njit(parallel=True, cache=True)
def _layer_capacity(Q, weights, E, y):
    batch, n_plus_1, width = Q.shape
    n, capacity = n_plus_1 - 1, width - 1
    for b in range(batch):
        for c in prange(width):
            E[b, n, c] = 0.0
        E[b, n, capacity] = 1.0
        for i in range(n - 1, -1, -1):
            w_next = weights[b, i]
            for c in prange(width):
                _layer_cell(E, Q, b, i, c, w_next, capacity)
        for i in prange(1, n + 1):
            y[b, i - 1] = _y_row_sum(E, Q, b, i)


# ----------------------------------------------------------------------------
# Algorithm 3: ancestral sampling with explicit uniforms
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _sample_kernel(Q, weights, noise, out):
    batch, num_samples, n = noise.shape
    capacity = Q.shape[2] - 1
    for flat in prange(batch * num_samples):
        b = flat // num_samples
        s = flat % num_samples
        c = capacity
        for i in range(n, 0, -1):
            wi = weights[b, i - 1]
            pick = c >= wi and noise[b, s, i - 1] < Q[b, i, c]
            if pick:
                out[b, s, i - 1] = 1.0
                c -= wi
            else:
                out[b, s, i - 1] = 0.0


def sample_with_noise(Q: np.ndarray, weights: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Algorithm 3 driven by uniforms ``noise`` of shape (B, S, n)."""
    out = np.empty(noise.shape, dtype=Q.dtype)
    _sample_kernel(Q, weights, noise.astype(Q.dtype, copy=False), out)
    return out


# ----------------------------------------------------------------------------
# Algorithm 4: vector-Jacobian product
# ----------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _vjp_batch(z, weights, Q, E, gamma, reg, Vd, Ed, out):
    batch, n_plus_1, width = Q.shape
    n, capacity = n_plus_1 - 1, width - 1
    for b in prange(batch):
        for c in range(width):
            Vd[b, 0, c] = 0.0
            Ed[b, n, c] = 0.0
        for i in range(1, n + 1):
            zi = z[b, i - 1]
            wi = weights[b, i - 1]
            for c in range(width):
                _vdot_cell(Vd, Q, b, i, c, zi, wi)
        for i in range(n - 1, -1, -1):
            w_next = weights[b, i]
            z_next = z[b, i]
            for c in range(width):
                _edot_cell(Ed, Vd, E, Q, b, i, c, w_next, z_next, capacity, gamma, reg)
        for i in range(1, n + 1):
            out[b, i - 1] = _vjp_row_sum(Ed, Vd, E, Q, b, i, z[b, i - 1], weights[b, i - 1], gamma, reg)


@njit(parallel=True, cache=True)
def _vjp_capacity(z, weights, Q, E, gamma, reg, Vd, Ed, out):
    batch, n_plus_1, width = Q.shape
    n, capacity = n_plus_1 - 1, width - 1
    for b in range(batch):
        for c in prange(width):
            Vd[b, 0, c] = 0.0
            Ed[b, n, c] = 0.0
        for i in range(1, n + 1):
            zi = z[b, i - 1]
            wi = weights[b, i - 1]
            for c in prange(width):
                _vdot_cell(Vd, Q, b, i, c, zi, wi)
        for i in range(n - 1, -1, -1):
            w_next = weights[b, i]
            z_next = z[b, i]
            for c in prange(width):
                _edot_cell(Ed, Vd, E, Q, b, i, c, w_next, z_next, capacity, gamma, reg)
        for i in prange(1, n + 1):
            out[b, i - 1] = _vjp_row_sum(Ed, Vd, E, Q, b, i, z[b, i - 1], weights[b, i - 1], gamma, reg)


# ----------------------------------------------------------------------------
# Backend
# ----------------------------------------------------------------------------


class NumbaOptBackend(Backend):
    """Integer-dispatch Numba implementation of Algorithms 1-4 (CPU)."""

    name = "numba_opt"
    # Rows of the probe problem used to compare the two parallel strategies.
    PROBE_ROWS = 16

    def __init__(
        self,
        device: str = "cpu",
        dtype: str = "float64",
        threads: int | None = None,
        parallel: str = "auto",
    ) -> None:
        if device != "cpu":
            raise BackendUnavailable("numba_opt runs on the CPU only")
        if parallel not in PARALLEL_MODES:
            raise BackendUnavailable(f"unknown parallel mode {parallel!r}; expected one of {PARALLEL_MODES}")
        super().__init__(device, dtype, threads)
        self._threads = resolve_threads(threads)
        self._np_dtype = np.dtype(dtype)
        self.parallel = parallel
        self._decisions: dict[tuple[str, int, int, str], str] = {}
        self._last: dict[str, str] = {}

    def to_device(self, a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=self._np_dtype)

    def weights_to_device(self, w: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(w, dtype=np.int64)

    def to_numpy(self, a) -> np.ndarray:
        return np.asarray(a)

    def describe(self, op: str) -> str:
        if op == "step":
            modes = [self._last.get(o) for o in ("value", "layer", "vjp")]
            if None in modes:
                return ""
            if len(set(modes)) == 1:
                return f"parallel={modes[0]}"
            return "parallel=" + ",".join(f"{o}:{m}" for o, m in zip(("value", "layer", "vjp"), modes))
        mode = self._last.get(op)
        return f"parallel={mode}" if mode else ""

    # -- choosing the parallel strategy ---------------------------------
    def _tuned(self, batch: int) -> bool:
        return self.parallel == "auto" and batch < self._threads

    def warm_up(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        """Choose the strategy of every op for this shape before anything is timed."""
        batch, _n = inputs.theta.shape
        width = inputs.capacity + 1
        if self._tuned(batch) and ("value", batch, width, regularizer) not in self._decisions:
            self._tune_shape(inputs, regularizer, gamma)

    def _mode(self, op: str, inputs: Inputs, regularizer: str, gamma: float) -> str:
        batch = inputs.theta.shape[0]
        if self.parallel != "auto":
            mode = self.parallel
        elif not self._tuned(batch):
            mode = "batch"
        else:
            key = (op, batch, inputs.capacity + 1, regularizer)
            if key not in self._decisions:
                self._tune_shape(inputs, regularizer, gamma)
            mode = self._decisions[key]
        self._last[op] = mode
        return mode

    def _tune_shape(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        """Time both strategies of every op on a probe with the same batch and width.

        The cost of a DP row depends on the batch and the width, not on the
        item index, so a probe with few rows ranks the strategies like the full
        problem at a small fraction of its cost.
        """
        batch, n = inputs.theta.shape
        rows = min(n, self.PROBE_ROWS)
        probe = Inputs(
            theta=np.ascontiguousarray(inputs.theta[:, :rows]),
            weights=np.ascontiguousarray(inputs.weights[:, :rows]),
            capacity=inputs.capacity,
            constraint=inputs.constraint,
        )
        V, Q = self._value_impl(probe, regularizer, gamma, "batch")
        state = DPState(V[:, rows, probe.capacity].copy(), V, Q, probe, regularizer, float(gamma))
        y, E = self._layer_impl(state, "batch")
        state = state.with_layer(y, E)
        z = np.ones((batch, rows), dtype=self._np_dtype)
        width = inputs.capacity + 1
        runners = {
            "value": lambda mode: self._value_impl(probe, regularizer, gamma, mode),
            "layer": lambda mode: self._layer_impl(state, mode),
            "vjp": lambda mode: self._vjp_impl(state, z, mode),
        }
        for op, run in runners.items():
            self._decisions[(op, batch, width, regularizer)] = self._faster(run)

    @staticmethod
    def _faster(run: Callable[[str], T]) -> str:
        """Best of three timed runs per strategy, after one untimed run (JIT / cache load)."""
        best: dict[str, float] = {}
        for mode in ("batch", "capacity"):
            run(mode)
            times = []
            for _ in range(3):
                start = time.perf_counter()
                run(mode)
                times.append(time.perf_counter() - start)
            best[mode] = min(times)
        return min(best, key=best.get)

    # -- kernels with an explicit strategy ------------------------------
    def _empty(self, batch: int, n: int, capacity: int) -> np.ndarray:
        return np.empty((batch, n + 1, capacity + 1), dtype=self._np_dtype)

    def _value_impl(self, inputs: Inputs, regularizer: str, gamma: float, mode: str):
        batch, n = inputs.theta.shape
        V = self._empty(batch, n, inputs.capacity)
        Q = self._empty(batch, n, inputs.capacity)
        kernel = _value_batch if mode == "batch" else _value_capacity
        with numba_threads(self._threads):
            kernel(
                inputs.theta,
                inputs.weights,
                self._np_dtype.type(gamma),
                CONSTRAINT_CODES[inputs.constraint],
                REGULARIZER_CODES[regularizer],
                V,
                Q,
            )
        return V, Q

    def _layer_impl(self, state: DPState, mode: str):
        batch, n_plus_1, _width = state.Q.shape
        E = np.empty_like(state.Q)
        y = np.empty((batch, n_plus_1 - 1), dtype=self._np_dtype)
        kernel = _layer_batch if mode == "batch" else _layer_capacity
        with numba_threads(self._threads):
            kernel(state.Q, state.inputs.weights, E, y)
        return y, E

    def _vjp_impl(self, state: DPState, z: np.ndarray, mode: str) -> np.ndarray:
        batch, n_plus_1, _width = state.Q.shape
        Vd = np.empty_like(state.Q)
        Ed = np.empty_like(state.Q)
        out = np.empty((batch, n_plus_1 - 1), dtype=self._np_dtype)
        kernel = _vjp_batch if mode == "batch" else _vjp_capacity
        with numba_threads(self._threads):
            kernel(
                np.ascontiguousarray(z, dtype=self._np_dtype),
                state.inputs.weights,
                state.Q,
                state.E,
                self._np_dtype.type(state.gamma),
                REGULARIZER_CODES[state.regularizer],
                Vd,
                Ed,
                out,
            )
        return out

    # -- Algorithms 1-4 -------------------------------------------------
    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        n = inputs.theta.shape[1]
        mode = self._mode("value", inputs, regularizer, gamma)
        V, Q = self._value_impl(inputs, regularizer, gamma, mode)
        return DPState(V[:, n, inputs.capacity].copy(), V, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        mode = self._mode("layer", state.inputs, state.regularizer, state.gamma)
        y, E = self._layer_impl(state, mode)
        return state.with_layer(y, E)

    def sample(self, state: DPState, num_samples: int, seed: int) -> np.ndarray:
        batch, n = state.inputs.theta.shape
        noise = np.random.default_rng(seed).random((batch, int(num_samples), n), dtype=self._np_dtype)
        self._last["sample"] = "samples"
        with numba_threads(self._threads):
            return sample_with_noise(state.Q, state.inputs.weights, noise)

    def vjp(self, state: DPState, z: np.ndarray) -> np.ndarray:
        mode = self._mode("vjp", state.inputs, state.regularizer, state.gamma)
        return self._vjp_impl(state, z, mode)


__all__ = ["NumbaOptBackend", "sample_with_noise"]
