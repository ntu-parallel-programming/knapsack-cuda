"""The CUDA kernel bodies, run on the CPU by the emulator, against the official code."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from knapsack_cuda.backends._cuda_build import load_emulation
from knapsack_cuda.problems import make_knapsack, make_large_capacity, make_topk
from knapsack_cuda.reference import diff_knapsack as dk

CONSTRAINT_CODES = {"knapsack": 0, "topk": 1}
REGULARIZER_CODES = {"shannon": 0, "gini": 1, "tsallis": 2}
GAMMA = 5.0

PROBLEMS = {
    "knapsack": lambda: make_knapsack(batch=3, n=12, seed=0),
    "topk": lambda: make_topk(batch=3, n=12, seed=1, k=4),
    "large_c": lambda: make_large_capacity(batch=2, n=10, capacity=60, seed=2),
}


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


def official_value(p, regularizer):
    constraint = "top_k" if p.constraint == "topk" else "knapsack"
    return dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, constraint, regularizer)


@pytest.mark.parametrize("threads", [1, 3, 4])
@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", list(REGULARIZER_CODES))
def test_emulated_value_matches_official(emu, threads, problem_key, regularizer):
    p = PROBLEMS[problem_key]()
    v_final, V, Q = emu.value(
        torch.as_tensor(p.theta),
        torch.as_tensor(p.weights),
        p.capacity,
        GAMMA,
        CONSTRAINT_CODES[p.constraint],
        REGULARIZER_CODES[regularizer],
        threads,
    )
    ref_values, ref_V, ref_Q = official_value(p, regularizer)
    np.testing.assert_allclose(v_final.numpy(), ref_values, rtol=1e-12)
    np.testing.assert_array_equal(np.isneginf(V.numpy()), np.isneginf(ref_V))
    finite = np.isfinite(ref_V)
    np.testing.assert_allclose(V.numpy()[finite], ref_V[finite], rtol=1e-12)
    np.testing.assert_allclose(Q.numpy(), ref_Q, rtol=1e-12, atol=1e-15)


def test_emulated_value_float32(emu):
    p = PROBLEMS["knapsack"]()
    v_final, _, _ = emu.value(
        torch.as_tensor(p.theta, dtype=torch.float32), torch.as_tensor(p.weights), p.capacity, GAMMA, 0, 0, 2
    )
    assert v_final.dtype == torch.float32
    ref_values, _, _ = official_value(p, "shannon")
    np.testing.assert_allclose(v_final.numpy(), ref_values, rtol=1e-5)


def test_table_offset_is_64_bit(emu):
    assert emu._table_offset(4095, 1000, 2750, 1000, 2751) == (4095 * 1001 + 1000) * 2751 + 2750


def test_divergent_sync_is_detected(emu):
    with pytest.raises(RuntimeError, match="divergent"):
        emu._divergent_sync(4, 0.5)


@pytest.mark.parametrize("threads", [2, 3, 5])
@pytest.mark.parametrize(
    "make", [lambda: make_topk(batch=2, n=10, seed=3, k=1), lambda: make_knapsack(batch=2, n=9, seed=4)],
    ids=["topk_k1", "knapsack_n9"],
)
@pytest.mark.parametrize("regularizer", ["shannon", "tsallis"])
def test_emulation_thread_counts(threads, make, regularizer):
    """Fewer columns than threads, or a column count not divisible by the threads."""
    from knapsack_cuda.backends import get_backend

    p = make()
    z = torch.as_tensor(np.random.default_rng(7).standard_normal(p.theta.shape))

    def run(t):
        backend = get_backend("cuda_v1_emu", dtype="float64", threads=t)
        state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
        return state.y.numpy(), backend.vjp(state, z).numpy()

    y1, vjp1 = run(1)
    yt, vjpt = run(threads)
    np.testing.assert_allclose(yt, y1, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(vjpt, vjp1, rtol=1e-12, atol=1e-14)
