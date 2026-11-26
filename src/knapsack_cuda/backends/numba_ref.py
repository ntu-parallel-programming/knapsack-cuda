"""The official Numba implementation, called unchanged ("as published")."""

from __future__ import annotations

import numpy as np

from knapsack_cuda.backends.base import (
    Backend,
    BackendUnavailable,
    DPState,
    Inputs,
    numba_threads,
    resolve_threads,
    validate,
)
from knapsack_cuda.reference import diff_knapsack as dk

_OFFICIAL_CONSTRAINT = {"knapsack": "knapsack", "topk": "top_k"}


class NumbaRefBackend(Backend):
    """Wraps ``reference/diff_knapsack.py``; float64 on CPU only.

    ``threads`` controls ``numba.set_num_threads`` around each call. Note the
    official code nests ``prange`` loops, and Numba only parallelises the
    outermost one, so it is parallel over the batch dimension only.
    Sampling uses Numba's internal RNG, so ``seed`` is ignored.
    """

    name = "numba_ref"

    def __init__(self, device: str = "cpu", dtype: str = "float64", threads: int | None = None) -> None:
        if device != "cpu":
            raise BackendUnavailable("numba_ref runs on the CPU only")
        if dtype != "float64":
            raise BackendUnavailable("numba_ref supports float64 only (as published)")
        super().__init__(device, dtype, threads)
        self._threads = resolve_threads(threads)

    def to_device(self, a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=np.float64)

    def weights_to_device(self, w: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(w, dtype=np.int64)

    def to_numpy(self, a) -> np.ndarray:
        return np.asarray(a)

    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        with numba_threads(self._threads):
            v_final, v_table, q_table = dk.dp_value(
                inputs.theta,
                inputs.capacity,
                float(gamma),
                inputs.weights,
                _OFFICIAL_CONSTRAINT[inputs.constraint],
                regularizer,
            )
        return DPState(v_final, v_table, q_table, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        with numba_threads(self._threads):
            y, e_table = dk.dp_layer(state.V, state.Q, state.inputs.weights)
        return state.with_layer(y, e_table)

    def sample(self, state: DPState, num_samples: int, seed: int) -> np.ndarray:
        with numba_threads(self._threads):
            return dk.dp_sample(state.Q, state.inputs.weights, int(num_samples))

    def vjp(self, state: DPState, z: np.ndarray) -> np.ndarray:
        with numba_threads(self._threads):
            return dk.dp_vjp(
                z, state.V, state.Q, state.E, state.gamma, state.inputs.weights, state.regularizer
            )
