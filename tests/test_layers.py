"""DifferentiableKnapsack: forward = relaxed operator, backward = Algorithm 4."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from knapsack_cuda.backends import get_backend
from knapsack_cuda.layers import DifferentiableKnapsack, knapsack_layer

BACKENDS = {
    "torch_naive": lambda dtype: get_backend("torch_naive", dtype=dtype),
    "cuda_v1_emu": lambda dtype: get_backend("cuda_v1_emu", dtype=dtype, threads=4),
    "cuda_v2_fused_emu": lambda dtype: get_backend("cuda_v2_fused_emu", dtype=dtype, threads=3),
    "cuda_v2_emu": lambda dtype: get_backend("cuda_v2_emu", dtype=dtype),
    "cuda_v3_emu_grid": lambda dtype: get_backend("cuda_v3_emu", dtype=dtype, launch="grid3x2"),
}


def small_problem(dtype=torch.float64):
    rng = np.random.default_rng(0)
    theta = torch.as_tensor(rng.uniform(0.0, 3.0, size=(2, 6)), dtype=dtype)
    weights = torch.as_tensor(rng.integers(1, 5, size=(2, 6)), dtype=torch.int64)
    return theta, weights, 10


@pytest.mark.parametrize("backend_name", list(BACKENDS))
@pytest.mark.parametrize("regularizer", ["shannon", "tsallis"])
def test_gradcheck(backend_name, regularizer):
    backend = BACKENDS[backend_name]("float64")
    theta, weights, capacity = small_problem()
    theta.requires_grad_(True)

    def fn(t):
        return DifferentiableKnapsack.apply(t, weights, capacity, 5.0, "knapsack", regularizer, backend)

    assert torch.autograd.gradcheck(fn, (theta,), eps=1e-6, atol=1e-5)


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_layer_matches_backend_output(backend_name):
    backend = BACKENDS[backend_name]("float64")
    theta, weights, capacity = small_problem()
    y = knapsack_layer(theta, weights, capacity, gamma=5.0, regularizer="gini", backend=backend)
    from knapsack_cuda.backends.base import Inputs

    state = backend.layer(backend.value(Inputs(theta, weights, capacity, "knapsack"), "gini", 5.0))
    np.testing.assert_allclose(y.detach().numpy(), backend.to_numpy(state.y), rtol=1e-12)


def test_layer_accepts_non_contiguous_theta():
    theta, weights, capacity = small_problem(torch.float32)
    base = theta.t().contiguous().clone().requires_grad_(True)  # (n, B)
    view = base.t()  # (B, n), not contiguous
    assert not view.is_contiguous()
    y = knapsack_layer(view, weights, capacity, gamma=5.0)
    y.sum().backward()
    assert base.grad is not None and base.grad.shape == base.shape
    assert y.dtype == torch.float32


def test_default_backend_selection():
    theta, weights, capacity = small_problem()
    y = knapsack_layer(theta, weights, capacity, gamma=5.0)
    assert y.shape == theta.shape and not y.requires_grad


def test_negative_weights_are_rejected():
    theta, weights, capacity = small_problem()
    weights[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        knapsack_layer(theta, weights, capacity)


@pytest.mark.cuda
def test_knapsack_layer_gradcheck_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    theta, weights, capacity = small_problem()
    theta = theta.cuda().requires_grad_(True)

    def fn(t):
        return knapsack_layer(t, weights.cuda(), capacity, gamma=5.0, regularizer="tsallis")

    assert torch.autograd.gradcheck(fn, (theta,), eps=1e-6, atol=1e-5)


@pytest.mark.cuda
def test_default_backend_on_cuda_is_cuda_v3():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from knapsack_cuda.layers import _default_backend

    theta, weights, capacity = small_problem()
    knapsack_layer(theta.cuda(), weights.cuda(), capacity)
    assert _default_backend("cuda_v3", "cuda", "float64").name == "cuda_v3"
    assert _default_backend.cache_info().currsize >= 1


def test_default_cuda_backend_uses_the_fixed_launch_rule(monkeypatch):
    """The layer must be reproducible and must not autotune inside a training step."""
    from knapsack_cuda import layers

    calls = []
    monkeypatch.setattr(layers, "get_backend", lambda name, **kwargs: calls.append((name, kwargs)) or name)
    layers._default_backend.cache_clear()
    try:
        assert layers._default_backend("cuda_v3", "cuda", "float32") == "cuda_v3"
    finally:
        layers._default_backend.cache_clear()
    assert calls == [("cuda_v3", {"device": "cuda", "dtype": "float32", "launch": "heuristic"})]
