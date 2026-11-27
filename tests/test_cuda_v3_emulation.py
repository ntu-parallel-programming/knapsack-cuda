"""cuda_v3 machinery and kernel bodies on the CPU emulator.

A grid launch runs one emulated group per instance whose threads are split
into blocks: warps and reduction slots are per block, and every block writes
its row partial sums to a `partials` array that is reduced in a fixed order.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from knapsack_cuda.backends._cuda_build import load_emulation
from knapsack_cuda.problems import make_knapsack, make_large_capacity, make_topk
from knapsack_cuda.reference import diff_knapsack as dk

CONSTRAINT_CODES = {"knapsack": 0, "topk": 1}
REGULARIZER_CODES = {"shannon": 0, "gini": 1, "tsallis": 2}
GAMMA = 5.0


def _zero_weights():
    p = make_knapsack(batch=3, n=12, seed=4)
    weights = p.weights.copy()
    weights[:, ::3] = 0
    return dataclasses.replace(p, weights=weights)


PROBLEMS = {
    "knapsack": lambda: make_knapsack(batch=3, n=12, seed=0),
    "topk": lambda: make_topk(batch=3, n=12, seed=1, k=4),
    "large_c": lambda: make_large_capacity(batch=2, n=10, capacity=60, seed=2),
    "zero_weights": _zero_weights,
    "c0": lambda: dataclasses.replace(make_knapsack(batch=2, n=6, seed=5), capacity=0),
    "narrow": lambda: make_large_capacity(batch=2, n=6, capacity=6, seed=9),  # width 7 < tiles * threads
}


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


# ---------------------------------------------------------------------------
# Two-stage row sums: per-block partials, then a fixed-order sum over blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads,block,warp", [(4, 2, 1), (6, 3, 3), (8, 4, 2), (6, 2, 2)])
@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_two_stage_row_sums(emu, threads, block, warp, schedule):
    values = torch.arange(3 * threads, dtype=torch.float64).reshape(3, threads) + 0.25
    out = emu._warp_sum_probe(values, warp, schedule, block_threads=block)
    assert torch.allclose(out, values.sum(dim=1))


def test_warp_width_must_divide_block(emu):
    with pytest.raises(Exception, match="warp width"):
        emu._warp_sum_probe(torch.zeros(1, 6, dtype=torch.float64), 4, "forward", block_threads=3)


# ---------------------------------------------------------------------------
# Grid entries: one instance spans several blocks
# ---------------------------------------------------------------------------


def th(p):
    return torch.as_tensor(p.theta).contiguous()


def w(p):
    return torch.as_tensor(p.weights, dtype=torch.int64).contiguous()


def official(p, regularizer):
    constraint = "top_k" if p.constraint == "topk" else "knapsack"
    values, v_table, q_table = dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, constraint, regularizer)
    y, e_table = dk.dp_layer(v_table, q_table, p.weights)
    z = np.random.default_rng(3).standard_normal(p.theta.shape)
    vjp = dk.dp_vjp(z, v_table, q_table, e_table, GAMMA, p.weights, regularizer)
    return values, q_table, y, z, vjp


def grid_run(emu, p, regularizer, threads, tiles, **kw):
    reg = REGULARIZER_CODES[regularizer]
    v, q = emu.value_v3(th(p), w(p), p.capacity, GAMMA, CONSTRAINT_CODES[p.constraint], reg, threads, tiles, **kw)
    y = emu.layer_v3(q, w(p), threads, tiles, **kw)
    z = torch.as_tensor(np.random.default_rng(3).standard_normal(p.theta.shape))
    out = emu.vjp_v3(q, w(p), z, GAMMA, reg, threads, tiles, **kw)
    return v, q, y, out


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
@pytest.mark.parametrize("threads,tiles", [(2, 2), (3, 3), (4, 3), (2, 5)])
@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_grid_entries_match_official(emu, problem_key, regularizer, threads, tiles, schedule):
    p = PROBLEMS[problem_key]()
    values, q_ref, y_ref, _, vjp_ref = official(p, regularizer)
    v, q, y, out = grid_run(emu, p, regularizer, threads, tiles, schedule=schedule)
    np.testing.assert_allclose(v.numpy(), values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q.numpy(), q_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out.numpy(), vjp_ref, rtol=1e-9, atol=1e-9 * max(1.0, float(np.abs(vjp_ref).max())))


@pytest.mark.parametrize("problem_key", ["knapsack", "topk", "large_c"])
def test_grid_equals_block_level(emu, problem_key):
    p = PROBLEMS[problem_key]()
    v_grid, q_grid, y_grid, vjp_grid = grid_run(emu, p, "tsallis", 2, 3)
    v_blk, q_blk = emu.value_v2(th(p), w(p), p.capacity, GAMMA, CONSTRAINT_CODES[p.constraint], 2, 6, False, True)
    assert torch.equal(q_grid, q_blk) and torch.equal(v_grid, v_blk)
    y_blk, _ = emu.layer_v2(q_blk, w(p), True, 6, False, True)
    z = torch.as_tensor(np.random.default_rng(3).standard_normal(p.theta.shape))
    vjp_blk = emu.vjp_v2(q_blk, q_blk.new_empty(0), w(p), z, GAMMA, 2, True, 6, False, True)
    np.testing.assert_allclose(y_grid.numpy(), y_blk.numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_grid.numpy(), vjp_blk.numpy(), rtol=1e-12, atol=1e-12)


def test_grid_is_deterministic(emu):
    p = PROBLEMS["large_c"]()
    first = grid_run(emu, p, "shannon", 2, 3, schedule="concurrent")
    second = grid_run(emu, p, "shannon", 2, 3, schedule="concurrent")
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_grid_empty_shapes(emu):
    p = make_knapsack(batch=2, n=5, seed=7)
    v, q = emu.value_v3(th(p)[:0], w(p)[:0], p.capacity, GAMMA, 0, 0, 2, 3)
    assert v.shape == (0,) and q.shape == (0, 6, p.capacity + 1)
    assert emu.layer_v3(q, w(p)[:0], 2, 3).shape == (0, 5)
    v, q = emu.value_v3(th(p)[:, :0].contiguous(), w(p)[:, :0].contiguous(), 7, GAMMA, 0, 0, 2, 3)
    assert torch.equal(v, torch.zeros(2, dtype=torch.float64)) and q.shape == (2, 1, 8)
    weights = w(p)[:, :0].contiguous()
    assert emu.layer_v3(q, weights, 2, 3).shape == (2, 0)
    assert emu.vjp_v3(q, weights, torch.zeros(2, 0, dtype=torch.float64), GAMMA, 0, 2, 3).shape == (2, 0)


def test_gpu_empty_items_check_runs_on_the_emulator():
    """The body of the GPU n = 0 test, run here so its own construction is checked without a GPU."""
    from test_cuda_v3_gpu import check_empty_items

    from knapsack_cuda.backends import get_backend

    check_empty_items(get_backend("cuda_v3_emu", launch="grid2x2"))
