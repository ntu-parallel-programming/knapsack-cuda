"""Validate the vendored official implementation against exhaustive enumeration.

If any of these fail, our understanding of the oracle is wrong and every
backend comparison built on it is suspect.
"""

import numpy as np
import pytest

from bruteforce import (
    check_operator_invariants,
    check_samples_feasible,
    hard_argmax,
    shannon_value_and_marginals,
)
from knapsack_cuda.reference import diff_knapsack as dk

REGULARIZERS = ("shannon", "gini", "tsallis")
OFFICIAL_CONSTRAINT = {"knapsack": "knapsack", "topk": "top_k"}


def small_instance(constraint: str, seed: int, n: int = 8):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 3.0, size=(1, n))
    if constraint == "knapsack":
        weights = rng.integers(1, 5, size=(1, n))
        capacity = 8
    else:
        weights = np.ones((1, n), dtype=np.int64)
        capacity = 3
    return theta, weights, capacity


def forward(theta, weights, capacity, constraint, regularizer, gamma):
    values, v_table, q_table = dk.dp_value(
        theta, capacity, gamma, weights, OFFICIAL_CONSTRAINT[constraint], regularizer
    )
    y, e_table = dk.dp_layer(v_table, q_table, weights)
    return values, v_table, q_table, e_table, y


@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("seed", range(5))
def test_shannon_matches_gibbs(constraint, seed):
    gamma = 1.0
    theta, weights, capacity = small_instance(constraint, seed)
    values, _, _, _, y = forward(theta, weights, capacity, constraint, "shannon", gamma)
    ref_value, ref_y = shannon_value_and_marginals(theta[0], weights[0], capacity, constraint, gamma)
    np.testing.assert_allclose(values[0], ref_value, rtol=1e-10)
    np.testing.assert_allclose(y[0], ref_y, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("regularizer", ["gini", "tsallis"])
@pytest.mark.parametrize("seed", range(5))
def test_sparse_regularizers_recover_argmax(constraint, regularizer, seed):
    # Distinct powers of two make every subset sum unique, so all DP
    # comparisons have gaps >= 1 >> gamma and Proposition 2 applies exactly.
    rng = np.random.default_rng(seed)
    n = 8
    theta = (2.0 ** rng.permutation(n))[None, :]
    _, weights, capacity = small_instance(constraint, seed, n)
    _, _, _, _, y = forward(theta, weights, capacity, constraint, regularizer, 1e-3)
    np.testing.assert_array_equal(y[0], hard_argmax(theta[0], weights[0], capacity, constraint))


@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("regularizer", REGULARIZERS)
@pytest.mark.parametrize("gamma", [0.5, 5.0])
def test_invariants_all_regularizers(constraint, regularizer, gamma):
    for seed in range(3):
        theta, weights, capacity = small_instance(constraint, seed)
        _, _, _, _, y = forward(theta, weights, capacity, constraint, regularizer, gamma)
        check_operator_invariants(y, weights, capacity, constraint)


@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("regularizer", ["shannon", "tsallis"])
def test_vjp_matches_finite_differences(constraint, regularizer):
    gamma, eps = 5.0, 1e-5
    theta, weights, capacity = small_instance(constraint, 11)
    z = np.random.default_rng(12).standard_normal(theta.shape)
    _, v_table, q_table, e_table, _ = forward(theta, weights, capacity, constraint, regularizer, gamma)
    vjp = dk.dp_vjp(z, v_table, q_table, e_table, gamma, weights, regularizer)
    *_, y_plus = forward(theta + eps * z, weights, capacity, constraint, regularizer, gamma)
    *_, y_minus = forward(theta - eps * z, weights, capacity, constraint, regularizer, gamma)
    # The Jacobian is a Hessian (symmetric), so the VJP equals the JVP.
    np.testing.assert_allclose(vjp, (y_plus - y_minus) / (2 * eps), atol=1e-6)


@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("regularizer", REGULARIZERS)
def test_samples_feasible_and_unbiased(constraint, regularizer):
    num_samples = 20_000
    theta, weights, capacity = small_instance(constraint, 21)
    _, _, q_table, _, y = forward(theta, weights, capacity, constraint, regularizer, 1.0)
    samples = dk.dp_sample(q_table, weights, num_samples)
    check_samples_feasible(samples, weights, capacity, constraint)
    np.testing.assert_allclose(samples.mean(axis=1), y, atol=5 / np.sqrt(num_samples))


@pytest.mark.parametrize("regularizer", REGULARIZERS)
@pytest.mark.parametrize("gamma", [1e-3, 5.0])
def test_overweight_item_never_selected(regularizer, gamma):
    weights = np.array([[7, 2, 3, 2], [6, 1, 1, 1]])
    theta = np.array([[9.0, 1.0, 1.0, 1.0], [1.0, 2.0, 2.0, 2.0]])
    capacity = 6
    _, _, q_table, _, y = forward(theta, weights, capacity, "knapsack", regularizer, gamma)
    assert y[0, 0] == 0.0
    check_operator_invariants(y, weights, capacity, "knapsack")
    samples = dk.dp_sample(q_table, weights, 2_000)
    assert np.all(samples[0, :, 0] == 0.0)
    check_samples_feasible(samples, weights, capacity, "knapsack")
