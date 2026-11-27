"""Differentiable Knapsack / Top-k layer for PyTorch models.

``knapsack_layer(theta, weights, capacity)`` returns the relaxed operator
``y = E_pi[Y]`` (Algorithm 2). Its backward pass is the vector-Jacobian
product of Algorithm 4, computed by the same backend. On CUDA tensors the
default backend is our ``cuda_v3`` kernel; on CPU tensors ``torch_naive``.
"""

from __future__ import annotations

import functools

import torch

from knapsack_cuda.backends import Backend, get_backend
from knapsack_cuda.backends.base import Inputs


class DifferentiableKnapsack(torch.autograd.Function):
    """y = relaxed Knapsack/Top-k operator of theta; backward via Algorithm 4."""

    @staticmethod
    def forward(ctx, theta, weights, capacity, gamma, constraint, regularizer, backend: Backend):
        dtype = getattr(torch, backend.dtype)
        device = torch.device(backend.device)
        inputs = Inputs(
            theta=theta.detach().to(device=device, dtype=dtype).contiguous(),
            weights=torch.as_tensor(weights, device=device, dtype=torch.int64).contiguous(),
            capacity=int(capacity),
            constraint=constraint,
        )
        state = backend.layer(backend.value(inputs, regularizer, float(gamma)))
        ctx.backend = backend
        ctx.state = state
        ctx.out_dtype = theta.dtype
        ctx.out_device = theta.device
        # clone() leaves inference mode tensors (torch_naive) usable by autograd.
        return state.y.clone().to(device=theta.device, dtype=theta.dtype)

    @staticmethod
    def backward(ctx, grad_y):
        backend: Backend = ctx.backend
        # The DP tables stay on ctx until the graph is freed (backward may run more than once).
        grad = backend.vjp(ctx.state, grad_y.detach().contiguous())
        grad = grad.clone().to(device=ctx.out_device, dtype=ctx.out_dtype)
        return grad, None, None, None, None, None, None


@functools.lru_cache(maxsize=8)
def _default_backend(name: str, device: str, dtype: str) -> Backend:
    # Our kernels with their fixed launch rule: reproducible run to run, and no autotuning inside a training step.
    options = {"launch": "heuristic"} if name in ("cuda_v2", "cuda_v3") else {}
    return get_backend(name, device=device, dtype=dtype, **options)


def knapsack_layer(
    theta: torch.Tensor,
    weights,
    capacity: int,
    *,
    gamma: float = 1.0,
    constraint: str = "knapsack",
    regularizer: str = "shannon",
    backend: Backend | None = None,
) -> torch.Tensor:
    """Relaxed Knapsack (or Top-k with unit weights and ``capacity = k``) operator.

    ``theta`` is (B, n); ``weights`` (B, n) integers. Gradients flow to ``theta``.
    """
    weights = torch.as_tensor(weights, dtype=torch.int64)
    if weights.numel() and int(weights.min()) < 0:
        raise ValueError("weights must be non-negative integers")
    if backend is None:
        dtype = "float32" if theta.dtype == torch.float32 else "float64"
        if theta.is_cuda:
            backend = _default_backend("cuda_v3", "cuda", dtype)
        else:
            backend = _default_backend("torch_naive", "cpu", dtype)
    return DifferentiableKnapsack.apply(theta, weights, int(capacity), float(gamma), constraint, regularizer, backend)
