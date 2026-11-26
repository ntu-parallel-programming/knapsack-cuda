"""Problem-instance generators for the Knapsack and Top-k benchmarks.

The training-regime generator follows the data protocol of the paper's
Section E.1 (PyEPO ``genData``): integer item weights uniform on {3, ..., 8},
capacity equal to half the expected total weight, and item values obtained
from a degree-3 polynomial of Gaussian features with multiplicative noise.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

CONSTRAINTS = ("knapsack", "topk")

WEIGHT_LOW, WEIGHT_HIGH = 3, 8  # inclusive, paper Section E.1
MEAN_WEIGHT = 0.5 * (WEIGHT_LOW + WEIGHT_HIGH)


@dataclass(frozen=True)
class Problem:
    """A batch of DP instances sharing one capacity."""

    theta: np.ndarray  # (B, n) float64 item values
    weights: np.ndarray  # (B, n) int64 item weights
    capacity: int  # Knapsack capacity C, or k for Top-k
    constraint: str  # "knapsack" | "topk"
    seed: int

    @property
    def batch(self) -> int:
        return int(self.theta.shape[0])

    @property
    def n(self) -> int:
        return int(self.theta.shape[1])


def knapsack_capacity(n: int) -> int:
    """Half of the expected total weight of ``n`` items."""
    return math.floor(0.5 * MEAN_WEIGHT * n)


def topk_k(n: int) -> int:
    """Default subset size for Top-k benchmarks: 10% of the items, rounded half up."""
    return max(1, (n + 5) // 10)


def pyepo_theta(
    rng: np.random.Generator,
    batch: int,
    n: int,
    p: int = 5,
    deg: int = 3,
    noise: float = 0.3,
) -> np.ndarray:
    """Item values from the paper's Section E.1 polynomial model.

    ``theta_j = ceil((((B x)_j / sqrt(p) + 3)^deg / 3.5^deg + 1) * 5 * eps_j)``
    with ``B_ij ~ Bernoulli(0.5)``, ``x ~ N(0, I_p)`` and
    ``eps_j ~ U(1 - noise, 1 + noise)``.
    """
    b = rng.integers(0, 2, size=(batch, n, p)).astype(np.float64)
    x = rng.standard_normal(size=(batch, p, 1))
    bx = (b @ x)[..., 0]
    eps = rng.uniform(1.0 - noise, 1.0 + noise, size=(batch, n))
    values = ((bx / math.sqrt(p) + 3.0) ** deg / 3.5**deg + 1.0) * 5.0 * eps
    return np.ceil(values)


def make_knapsack(batch: int, n: int, seed: int) -> Problem:
    """Training-regime Knapsack instances (paper Section E.1)."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(WEIGHT_LOW, WEIGHT_HIGH + 1, size=(batch, n), dtype=np.int64)
    theta = pyepo_theta(rng, batch, n)
    return Problem(theta, weights, knapsack_capacity(n), "knapsack", seed)


def make_topk(batch: int, n: int, seed: int, k: int | None = None) -> Problem:
    """Top-k instances: unit weights and capacity ``k``."""
    rng = np.random.default_rng(seed)
    theta = pyepo_theta(rng, batch, n)
    weights = np.ones((batch, n), dtype=np.int64)
    return Problem(theta, weights, topk_k(n) if k is None else int(k), "topk", seed)


def make_large_capacity(batch: int, n: int, capacity: int, seed: int) -> Problem:
    """Knapsack instances whose weights scale with ``capacity``.

    Weights are uniform on {1, ..., floor(4C / n)} so that the expected total
    weight is about 2C and the capacity constraint stays binding.
    """
    rng = np.random.default_rng(seed)
    w_max = max(1, (4 * capacity) // n)
    weights = rng.integers(1, w_max + 1, size=(batch, n), dtype=np.int64)
    weights = np.minimum(weights, capacity)
    theta = pyepo_theta(rng, batch, n)
    return Problem(theta, weights, int(capacity), "knapsack", seed)


def make_problem(constraint: str, batch: int, n: int, capacity: int, seed: int) -> Problem:
    """Dispatch used by the benchmark runner."""
    if constraint == "topk":
        return make_topk(batch, n, seed, k=capacity)
    if constraint == "knapsack":
        if capacity == knapsack_capacity(n):
            return make_knapsack(batch, n, seed)
        return make_large_capacity(batch, n, capacity, seed)
    raise ValueError(f"unknown constraint {constraint!r}")


def case_seed(constraint: str, batch: int, n: int, capacity: int, base: int = 0) -> int:
    """Deterministic seed shared by every backend for the same instance."""
    return base + zlib.crc32(f"{constraint}:{batch}:{n}:{capacity}".encode())
