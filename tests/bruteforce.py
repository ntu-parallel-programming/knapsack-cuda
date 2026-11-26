"""Exhaustive-enumeration helpers used as ground truth in tests (small n only)."""

from __future__ import annotations

import itertools

import numpy as np


def feasible_sets(weights: np.ndarray, capacity: int, constraint: str) -> np.ndarray:
    """All feasible 0/1 selections, shape (m, n)."""
    n = len(weights)
    ys = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.float64)
    if constraint == "knapsack":
        mask = ys @ weights <= capacity
    elif constraint == "topk":
        mask = ys.sum(axis=1) == capacity
    else:
        raise ValueError(constraint)
    return ys[mask]


def shannon_value_and_marginals(
    theta: np.ndarray, weights: np.ndarray, capacity: int, constraint: str, gamma: float
) -> tuple[float, np.ndarray]:
    """``gamma * logsumexp(<theta, y> / gamma)`` and the Gibbs marginals."""
    ys = feasible_sets(weights, capacity, constraint)
    scores = ys @ theta / gamma
    m = scores.max()
    probs = np.exp(scores - m)
    z = probs.sum()
    value = gamma * (m + np.log(z))
    return float(value), (probs / z) @ ys


def hard_argmax(theta: np.ndarray, weights: np.ndarray, capacity: int, constraint: str) -> np.ndarray:
    ys = feasible_sets(weights, capacity, constraint)
    return ys[np.argmax(ys @ theta)]


def check_operator_invariants(
    y: np.ndarray, weights: np.ndarray, capacity: int, constraint: str, atol: float = 1e-9
) -> None:
    """Relaxed outputs live in the convex hull of the feasible set."""
    y = np.asarray(y, dtype=np.float64)
    assert np.all(np.isfinite(y))
    assert y.min() >= -atol and y.max() <= 1.0 + atol
    totals = (y * weights).sum(axis=-1)
    if constraint == "knapsack":
        assert np.all(totals <= capacity + atol * max(1, capacity))
    else:
        np.testing.assert_allclose(y.sum(axis=-1), capacity, atol=atol * max(1, capacity))


def check_samples_feasible(samples: np.ndarray, weights: np.ndarray, capacity: int, constraint: str) -> None:
    """``samples`` has shape (B, S, n) with 0/1 entries."""
    samples = np.asarray(samples)
    assert set(np.unique(samples)).issubset({0.0, 1.0})
    totals = (samples * weights[:, None, :]).sum(axis=-1)
    if constraint == "knapsack":
        assert np.all(totals <= capacity)
    else:
        assert np.all(samples.sum(axis=-1) == capacity)


def reference_sample(q_table: np.ndarray, weights: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Pure-Python Algorithm 3 driven by explicit uniforms ``noise`` (B, S, n)."""
    batch, num_samples, n = noise.shape
    capacity = q_table.shape[2] - 1
    out = np.zeros((batch, num_samples, n))
    for b in range(batch):
        for s in range(num_samples):
            c = capacity
            for i in range(n, 0, -1):
                w = weights[b, i - 1]
                if c >= w and noise[b, s, i - 1] < q_table[b, i, c]:
                    out[b, s, i - 1] = 1.0
                    c -= w
    return out
