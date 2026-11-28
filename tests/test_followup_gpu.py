"""Follow-up backends on the GPU (skipped without CUDA): run by the pytest gate before the follow-up suite."""

from __future__ import annotations

import numpy as np
import pytest

from knapsack_cuda.backends import BackendUnavailable, get_backend
from knapsack_cuda.problems import make_knapsack, make_topk

pytestmark = pytest.mark.cuda


def backend_or_skip(name, dtype):
    try:
        return get_backend(name, device="cuda", dtype=dtype)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("make", [lambda: make_knapsack(batch=4, n=30, seed=3), lambda: make_topk(batch=4, n=30, seed=4)])
def test_torch_graph_replays_the_eager_step(dtype, make):
    graph = backend_or_skip("torch_graph", dtype)
    eager = get_backend("torch_naive", device="cuda", dtype=dtype)
    problem = make()
    inputs = graph.prepare(problem)
    z = graph.to_device(np.random.default_rng(5).standard_normal(problem.theta.shape))
    want = eager.to_numpy(eager.step(inputs, z, "shannon", 5.0))
    for _ in range(3):  # capture, then replays on the same tensors
        got = graph.to_numpy(graph.step(inputs, z, "shannon", 5.0))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-4 if dtype == "float32" else 1e-10)
    graph.release()


@pytest.mark.parametrize("name", ["cuda_v2_heuristic", "cuda_v3_heuristic"])
def test_heuristic_launch_matches_the_reference(name):
    backend = backend_or_skip(name, "float64")
    reference = get_backend("numba_opt", dtype="float64")
    problem = make_knapsack(batch=4, n=30, seed=6)
    z_np = np.random.default_rng(7).standard_normal(problem.theta.shape)
    got = backend.to_numpy(backend.step(backend.prepare(problem), backend.to_device(z_np), "tsallis", 5.0))
    want = reference.to_numpy(reference.step(reference.prepare(problem), reference.to_device(z_np), "tsallis", 5.0))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
