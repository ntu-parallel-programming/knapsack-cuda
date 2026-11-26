import numpy as np

from knapsack_cuda.problems import (
    Problem,
    case_seed,
    knapsack_capacity,
    make_knapsack,
    make_large_capacity,
    make_problem,
    make_topk,
    topk_k,
)


def test_knapsack_shapes_and_ranges():
    p = make_knapsack(batch=8, n=50, seed=1)
    assert isinstance(p, Problem)
    assert p.theta.shape == (8, 50) and p.theta.dtype == np.float64
    assert p.weights.shape == (8, 50) and p.weights.dtype == np.int64
    assert p.weights.min() >= 3 and p.weights.max() <= 8
    assert p.capacity == 137 == knapsack_capacity(50)
    assert p.constraint == "knapsack"
    assert p.theta.min() >= 1.0
    np.testing.assert_array_equal(p.theta, np.ceil(p.theta))
    assert (p.batch, p.n) == (8, 50)


def test_topk_weights_all_one_and_k():
    p = make_topk(batch=4, n=50, seed=2)
    assert p.constraint == "topk"
    assert np.all(p.weights == 1)
    assert p.capacity == 5 == topk_k(50)
    assert topk_k(10) == 1
    assert topk_k(3) == 1


def test_large_capacity_weights_bounded():
    p = make_large_capacity(batch=2, n=100, capacity=10_000, seed=3)
    assert p.capacity == 10_000
    assert p.weights.min() >= 1 and p.weights.max() <= 400
    assert np.all(p.weights <= p.capacity)
    # The capacity stays binding: expected total weight is about 2C.
    assert np.all(p.weights.sum(axis=1) > p.capacity)


def test_same_seed_same_problem():
    a = make_knapsack(batch=3, n=20, seed=7)
    b = make_knapsack(batch=3, n=20, seed=7)
    c = make_knapsack(batch=3, n=20, seed=8)
    np.testing.assert_array_equal(a.theta, b.theta)
    np.testing.assert_array_equal(a.weights, b.weights)
    assert not np.array_equal(a.theta, c.theta)


def test_make_problem_dispatch():
    assert make_problem("knapsack", 2, 50, 137, 0).weights.max() <= 8
    assert make_problem("knapsack", 2, 50, 5000, 0).capacity == 5000
    assert make_problem("topk", 2, 50, 5, 0).constraint == "topk"


def test_case_seed_stable():
    assert case_seed("knapsack", 32, 50, 137) == 386408111
    assert case_seed("knapsack", 32, 50, 137, base=5) == 386408116


def test_topk_k_rounds_half_up():
    assert topk_k(25) == 3
    assert topk_k(15) == 2
    assert topk_k(250) == 25
