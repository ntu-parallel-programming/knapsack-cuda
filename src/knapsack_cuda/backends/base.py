"""Backend interface shared by every implementation of Algorithms 1-4.

A backend owns its array type (numpy arrays, torch tensors, ...). The
benchmark harness only talks to this interface, so new implementations
(e.g. the future CUDA extension) plug in by registering a subclass.
"""

from __future__ import annotations

import abc
import contextlib
from dataclasses import dataclass, replace
from typing import Any, Iterator

import numpy as np

from knapsack_cuda.problems import CONSTRAINTS, Problem

REGULARIZERS = ("shannon", "gini", "tsallis")
DTYPES = ("float32", "float64")
OPS = ("value", "layer", "sample", "vjp", "step")


class BackendUnavailable(RuntimeError):
    """The requested backend/device/dtype/thread combination cannot run here."""


@dataclass
class Inputs:
    """Device-resident problem inputs in the backend's native array type."""

    theta: Any  # (B, n)
    weights: Any  # (B, n) integer
    capacity: int
    constraint: str


@dataclass
class DPState:
    """Intermediate results passed between Algorithms 1-4."""

    v_final: Any  # (B,) smoothed optimal values
    V: Any  # (B, n+1, C+1) DP values
    Q: Any  # (B, n+1, C+1) local choice probabilities
    inputs: Inputs
    regularizer: str
    gamma: float
    E: Any = None  # (B, n+1, C+1) marginal state probabilities (Algorithm 2)
    y: Any = None  # (B, n) relaxed operator output (Algorithm 2)

    def with_layer(self, y: Any, E: Any) -> "DPState":
        return replace(self, y=y, E=E)


def validate(constraint: str, regularizer: str) -> None:
    if constraint not in CONSTRAINTS:
        raise ValueError(f"unknown constraint {constraint!r}; expected one of {CONSTRAINTS}")
    if regularizer not in REGULARIZERS:
        raise ValueError(f"unknown regularizer {regularizer!r}; expected one of {REGULARIZERS}")


def max_numba_threads() -> int:
    import numba

    return int(numba.config.NUMBA_NUM_THREADS)


def resolve_threads(threads: int | None) -> int:
    """``None`` means every thread Numba may use."""
    limit = max_numba_threads()
    if threads is None:
        return limit
    if not 1 <= threads <= limit:
        raise BackendUnavailable(f"requested {threads} threads but Numba allows 1..{limit} threads")
    return int(threads)


@contextlib.contextmanager
def numba_threads(threads: int) -> Iterator[None]:
    """Run the enclosed Numba calls with ``threads`` threads, then restore."""
    import numba

    previous = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


class Backend(abc.ABC):
    """One implementation of the differentiable Knapsack/Top-k DP."""

    name: str = "abstract"

    def __init__(self, device: str, dtype: str, threads: int | None) -> None:
        if dtype not in DTYPES:
            raise BackendUnavailable(f"unsupported dtype {dtype!r}; expected one of {DTYPES}")
        self.device = device
        self.dtype = dtype
        self.threads = threads

    @property
    def label(self) -> str:
        parts = [self.name, self.device, self.dtype]
        if self.threads is not None:
            parts.append(f"{self.threads}T")
        return "/".join(parts)

    # -- array plumbing -------------------------------------------------
    @abc.abstractmethod
    def to_device(self, a: np.ndarray) -> Any:
        """Copy a float numpy array to the backend (cast to ``self.dtype``)."""

    @abc.abstractmethod
    def to_numpy(self, a: Any) -> np.ndarray: ...

    def weights_to_device(self, w: np.ndarray) -> Any:
        return self.to_device(w)

    def synchronize(self) -> None:
        """Block until queued device work finished (no-op on CPU)."""

    def resident_tables(self, op: str) -> float:
        """Peak memory of ``op`` in units of one (B, n+1, C+1) table of ``self.dtype``.

        Used by the benchmark's memory guard. Backends with large temporaries
        override this so the guard stays conservative.
        """
        from knapsack_cuda.bench.guards import RESIDENT_TABLES, TABLE_HEADROOM

        return RESIDENT_TABLES[op] + TABLE_HEADROOM

    def describe(self, op: str) -> str:
        """Backend-specific configuration used by the last ``op`` call (recorded in results)."""
        return ""

    def warm_up(self, inputs: "Inputs", regularizer: str, gamma: float) -> None:
        """Untimed per-shape preparation (e.g. tuning) before a configuration is measured."""

    def prepare(self, problem: Problem) -> Inputs:
        return Inputs(
            theta=self.to_device(problem.theta),
            weights=self.weights_to_device(problem.weights),
            capacity=int(problem.capacity),
            constraint=problem.constraint,
        )

    # -- Algorithms 1-4 -------------------------------------------------
    @abc.abstractmethod
    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        """Algorithm 1: smoothed DP values and choice probabilities."""

    @abc.abstractmethod
    def layer(self, state: DPState) -> DPState:
        """Algorithm 2: relaxed operator ``y`` and marginals ``E``."""

    @abc.abstractmethod
    def sample(self, state: DPState, num_samples: int, seed: int) -> Any:
        """Algorithm 3: ancestral samples of shape (B, num_samples, n)."""

    @abc.abstractmethod
    def vjp(self, state: DPState, z: Any) -> Any:
        """Algorithm 4: vector-Jacobian product ``z^T dy/dtheta`` (B, n)."""

    def step(self, inputs: Inputs, z: Any, regularizer: str, gamma: float) -> Any:
        """Hidden-layer forward + backward: Algorithms 1, 2 and 4."""
        state = self.layer(self.value(inputs, regularizer, gamma))
        return self.vjp(state, z)
