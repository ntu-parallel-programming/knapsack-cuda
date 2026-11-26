"""cuda_v2 kernel bodies and emulator machinery, run on the CPU.

The serial schedules run the threads of a group one at a time between
barriers, in forward or reverse order, so a missing barrier gives a
deterministic wrong result instead of a rare one.
"""

from __future__ import annotations

import dataclasses
import math
import time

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
}


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


def pascal_row(width: int, rows: int) -> list[int]:
    last = rows - 1
    return [math.comb(last, c) if c <= last else 0 for c in range(width)]


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_race_probe_with_barrier_is_exact(emu, schedule):
    out = emu._race_probe(4, 9, 6, schedule, True).numpy()
    assert np.array_equal(out, pascal_row(9, 6))


@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_serial_schedule_detects_missing_barrier(emu, schedule):
    out = emu._race_probe(4, 9, 6, schedule, False).numpy()
    assert not np.array_equal(np.nan_to_num(out, nan=-1.0), pascal_row(9, 6))


@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_divergent_sync_is_detected_without_timeout(emu, schedule):
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="divergent sync"):
        emu._divergent_sync_v2(3, schedule)
    assert time.perf_counter() - t0 < 1.0


def test_unknown_schedule_is_rejected(emu):
    with pytest.raises(RuntimeError, match="schedule"):
        emu._race_probe(2, 4, 3, "sideways", True)


# ---------------------------------------------------------------------------
# Deferred row sums (the reduction of the fused kernels)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "threads,warp_width", [(1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (4, 4), (5, 4)]
)
@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_deferred_row_sums(emu, threads, warp_width, schedule):
    values = torch.arange(3 * threads, dtype=torch.float64).reshape(3, threads) + 0.5
    out = emu._warp_sum_probe(values, warp_width, schedule)
    assert torch.allclose(out, values.sum(dim=1))


# ---------------------------------------------------------------------------
# L1 value: rows in shared memory, no V table
# ---------------------------------------------------------------------------


def th(p):
    return torch.as_tensor(p.theta).contiguous()


def w(p):
    return torch.as_tensor(p.weights, dtype=torch.int64).contiguous()


def official_value(p, regularizer):
    constraint = "top_k" if p.constraint == "topk" else "knapsack"
    return dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, constraint, regularizer)


def value_v2(emu, p, regularizer, threads, warp_groups=False, allow_shared=True, **kw):
    return emu.value_v2(th(p), w(p), p.capacity, GAMMA, CONSTRAINT_CODES[p.constraint],
                        REGULARIZER_CODES[regularizer], threads, warp_groups, allow_shared, **kw)  # fmt: skip


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
@pytest.mark.parametrize("threads,warp_groups", [(1, False), (3, False), (4, False), (2, True)])
@pytest.mark.parametrize("schedule", ["forward", "reverse"])
@pytest.mark.parametrize("allow_shared", [True, False])
def test_value_v2_matches_official(emu, problem_key, regularizer, threads, warp_groups, schedule, allow_shared):
    p = PROBLEMS[problem_key]()
    values, _, q_ref = official_value(p, regularizer)
    v, q = value_v2(emu, p, regularizer, threads, warp_groups, allow_shared, schedule=schedule)
    np.testing.assert_allclose(v.numpy(), values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q.numpy(), q_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
def test_value_v2_equals_v1_bitwise(emu, problem_key, regularizer):
    p = PROBLEMS[problem_key]()
    v1_final, _, v1_q = emu.value(th(p), w(p), p.capacity, GAMMA, CONSTRAINT_CODES[p.constraint],
                                  REGULARIZER_CODES[regularizer], 3)  # fmt: skip
    v2_final, v2_q = value_v2(emu, p, regularizer, 3)
    assert torch.equal(v2_q, v1_q)
    assert torch.equal(v2_final, v1_final)


def test_value_v2_float32(emu):
    p = PROBLEMS["knapsack"]()
    values, _, q_ref = official_value(p, "shannon")
    v, q = emu.value_v2(th(p).float(), w(p), p.capacity, GAMMA, 0, 0, 4, False, True)
    assert v.dtype == torch.float32 and q.dtype == torch.float32
    np.testing.assert_allclose(v.numpy(), values, rtol=1e-5)
    np.testing.assert_allclose(q.numpy(), q_ref, atol=1e-5)


@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_value_v2_warp_group_tail(emu, schedule):
    # 5 instances in blocks of 4 warp groups: the second block has 3 groups past the batch.
    p = make_knapsack(batch=5, n=8, seed=6)
    assert emu.launch_plan(5, p.capacity + 1, 8, 2, 2, True, True, 101376, warp_width=2)[1] == 4
    values, _, q_ref = official_value(p, "gini")
    v, q = value_v2(emu, p, "gini", 2, True, True, schedule=schedule)
    np.testing.assert_allclose(v.numpy(), values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q.numpy(), q_ref, rtol=1e-12, atol=1e-12)


def test_value_v2_empty_shapes(emu):
    p = make_knapsack(batch=2, n=5, seed=7)
    v, q = emu.value_v2(th(p)[:0], w(p)[:0], p.capacity, GAMMA, 0, 0, 2, False, True)
    assert v.shape == (0,) and q.shape == (0, 6, p.capacity + 1)
    v, q = emu.value_v2(th(p)[:, :0].contiguous(), w(p)[:, :0].contiguous(), 7, GAMMA, 0, 0, 2, False, True)
    assert torch.equal(v, torch.zeros(2, dtype=torch.float64))
    assert torch.equal(q, torch.zeros(2, 1, 8, dtype=torch.float64))


# ---------------------------------------------------------------------------
# L1 layer and vjp (rows in shared memory, tables kept)
# ---------------------------------------------------------------------------


def official_all(p, regularizer):
    values, v_table, q_table = official_value(p, regularizer)
    y, e_table = dk.dp_layer(v_table, q_table, p.weights)
    z = np.random.default_rng(3).standard_normal(p.theta.shape)
    vjp = dk.dp_vjp(z, v_table, q_table, e_table, GAMMA, p.weights, regularizer)
    return q_table, y, e_table, z, vjp


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_rows_level_tables_match_official(emu, problem_key, regularizer, schedule):
    p = PROBLEMS[problem_key]()
    q_table, y_ref, e_ref, _, _ = official_all(p, regularizer)
    y, E = emu.layer_v2(torch.as_tensor(q_table), w(p), False, 3, False, True, schedule=schedule)
    np.testing.assert_allclose(E.numpy(), e_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
@pytest.mark.parametrize("schedule", ["forward", "reverse"])
@pytest.mark.parametrize("allow_shared", [True, False])
def test_rows_level_vjp_matches_official(emu, problem_key, regularizer, schedule, allow_shared):
    p = PROBLEMS[problem_key]()
    q_table, _, e_table, z, vjp_ref = official_all(p, regularizer)
    out = emu.vjp_v2(torch.as_tensor(q_table), torch.as_tensor(e_table), w(p), torch.as_tensor(z), GAMMA,
                     REGULARIZER_CODES[regularizer], False, 3, False, allow_shared, schedule=schedule)  # fmt: skip
    scale = max(1.0, float(np.abs(vjp_ref).max()))
    np.testing.assert_allclose(out.numpy(), vjp_ref, rtol=1e-9, atol=1e-9 * scale)


def test_rows_level_layer_equals_v1_bitwise(emu):
    p = PROBLEMS["knapsack"]()
    _, _, q = emu.value(th(p), w(p), p.capacity, GAMMA, 0, 2, 3)
    y1, E1 = emu.layer(q, w(p), 3)
    y2, E2 = emu.layer_v2(q, w(p), False, 3, False, True)
    assert torch.equal(E2, E1) and torch.equal(y2, y1)


def test_rows_level_empty_shapes(emu):
    q = torch.zeros(0, 4, 6, dtype=torch.float64)
    y, E = emu.layer_v2(q, torch.zeros(0, 3, dtype=torch.int64), False, 2, False, True)
    assert y.shape == (0, 3) and E.shape == (0, 4, 6)
    q = torch.zeros(2, 1, 6, dtype=torch.float64)
    weights = torch.zeros(2, 0, dtype=torch.int64)
    y, E = emu.layer_v2(q, weights, False, 2, False, True)
    assert y.shape == (2, 0) and torch.equal(E[:, 0, :], torch.tensor([[0, 0, 0, 0, 0, 1.0]] * 2))
    out = emu.vjp_v2(q, E, weights, torch.zeros(2, 0, dtype=torch.float64), GAMMA, 0, False, 2, False, True)
    assert out.shape == (2, 0)


# ---------------------------------------------------------------------------
# L2 fused: row reductions inside the sweeps, no E / E-dot tables
# ---------------------------------------------------------------------------

FUSED_PROBLEMS = {**PROBLEMS, "batch5": lambda: make_knapsack(batch=5, n=9, seed=8)}


@pytest.mark.parametrize("problem_key", list(FUSED_PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
@pytest.mark.parametrize("threads,warp_groups", [(1, False), (5, False), (4, False), (2, True)])
@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_fused_level_equals_rows_level(emu, problem_key, regularizer, threads, warp_groups, schedule):
    p = FUSED_PROBLEMS[problem_key]()
    _, q = value_v2(emu, p, regularizer, 3)
    z = torch.as_tensor(np.random.default_rng(9).standard_normal(p.theta.shape))
    reg = REGULARIZER_CODES[regularizer]
    y_rows, E = emu.layer_v2(q, w(p), False, 3, False, True)
    vjp_rows = emu.vjp_v2(q, E, w(p), z, GAMMA, reg, False, 3, False, True)
    y, E_fused = emu.layer_v2(q, w(p), True, threads, warp_groups, True, schedule=schedule)
    assert E_fused.numel() == 0
    out = emu.vjp_v2(q, q.new_empty(0), w(p), z, GAMMA, reg, True, threads, warp_groups, True, schedule=schedule)
    np.testing.assert_allclose(y.numpy(), y_rows.numpy(), rtol=1e-12, atol=1e-12)
    scale = max(1.0, float(vjp_rows.abs().max()))
    np.testing.assert_allclose(out.numpy(), vjp_rows.numpy(), rtol=1e-12, atol=1e-12 * scale)


@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_fused_level_global_rows(emu, schedule):
    p = PROBLEMS["large_c"]()
    q_table, y_ref, _, z, vjp_ref = official_all(p, "tsallis")
    q = torch.as_tensor(q_table)
    y, _ = emu.layer_v2(q, w(p), True, 4, False, False, schedule=schedule)
    out = emu.vjp_v2(q, q.new_empty(0), w(p), torch.as_tensor(z), GAMMA, 2, True, 4, False, False, schedule=schedule)
    np.testing.assert_allclose(y.numpy(), y_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out.numpy(), vjp_ref, rtol=1e-9, atol=1e-9 * max(1.0, float(np.abs(vjp_ref).max())))


def test_fused_empty_shapes(emu):
    q = torch.zeros(0, 4, 6, dtype=torch.float64)
    y, E = emu.layer_v2(q, torch.zeros(0, 3, dtype=torch.int64), True, 2, False, True)
    assert y.shape == (0, 3) and E.numel() == 0
    q = torch.zeros(2, 1, 6, dtype=torch.float64)
    weights = torch.zeros(2, 0, dtype=torch.int64)
    y, _ = emu.layer_v2(q, weights, True, 2, False, True)
    assert y.shape == (2, 0)
    out = emu.vjp_v2(q, q.new_empty(0), weights, torch.zeros(2, 0, dtype=torch.float64), GAMMA, 0, True, 2, False, True)
    assert out.shape == (2, 0)


# ---------------------------------------------------------------------------
# The GPU launch cases, emulated: same packing of groups per block and tails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", __import__("test_cuda_v2_gpu").LAUNCH_CASES, ids=str)
def test_emulated_launch_cases_match_numba_opt(emu, case):
    from knapsack_cuda.backends import get_backend

    dtype, launch, batch, capacity = case
    warp = launch.startswith("warp")
    backend = get_backend("cuda_v2_emu", dtype=dtype, launch="warp2" if warp else "block4")
    p = make_large_capacity(batch=batch, n=5, capacity=capacity, seed=batch)
    ref = get_backend("numba_opt", dtype="float64")
    ref_state = ref.layer(ref.value(ref.prepare(p), "shannon", GAMMA))
    z = np.random.default_rng(5).standard_normal(p.theta.shape)
    state = backend.layer(backend.value(backend.prepare(p), "shannon", GAMMA))
    vjp = backend.to_numpy(backend.vjp(state, backend.to_device(z)))
    rel = 1e-9 if dtype == "float64" else 5e-3
    for got, want in ((backend.to_numpy(state.y), ref_state.y), (vjp, ref.vjp(ref_state, z))):
        np.testing.assert_allclose(got, want, rtol=0, atol=rel * max(1.0, float(np.abs(want).max())))
    if warp:
        itemsize = 8 if dtype == "float64" else 4
        groups = emu.launch_plan(batch, capacity + 1, itemsize, 4, 32, True, True, 101376)[1]
        assert f"groups={groups} " in backend.describe("vjp")
