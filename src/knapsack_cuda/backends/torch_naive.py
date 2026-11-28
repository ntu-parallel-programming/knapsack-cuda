"""PyTorch eager "framework baseline".

Each DP row is computed with a handful of batched tensor ops over the
(batch, capacity) slab, with a Python loop over items, i.e. the natural way
to write the wavefront in a deep-learning framework without custom kernels.
On a GPU this issues O(n) small kernel launches per algorithm, which is
exactly the overhead a fused CUDA kernel removes.
"""

from __future__ import annotations

import numpy as np

from knapsack_cuda.backends.base import Backend, BackendUnavailable, DPState, Inputs, validate

NEG_INF = float("-inf")


def _import_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise BackendUnavailable(
            "PyTorch is not installed; run `uv sync --extra cpu` (or cu126 / cu130)"
        ) from exc
    return torch


class TorchNaiveBackend(Backend):
    """Algorithms 1-4 in PyTorch eager mode (CPU or CUDA).

    Every recursion, including the final reductions, works one DP row at a
    time, so temporaries stay O(B * C) and the peak memory is the DP tables
    plus a few rows.
    """

    name = "torch_naive"
    # Measured peak (tables of the working dtype) plus headroom for per-row
    # temporaries and int64 index rows (tests/test_memory_model.py).
    RESIDENT_TABLES = {"value": 3.0, "layer": 4.0, "sample": 3.0, "vjp": 6.5, "step": 6.5}

    def __init__(self, device: str = "cpu", dtype: str = "float64", threads: int | None = None) -> None:
        torch = _import_torch()
        if threads is not None:
            raise BackendUnavailable("torch_naive does not take a thread count")
        if device not in ("cpu", "cuda"):
            raise BackendUnavailable(f"unsupported device {device!r} for torch_naive")
        if device == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailable("CUDA requested but torch.cuda.is_available() is False")
        super().__init__(device, dtype, threads)
        self.torch = torch
        self._dtype = getattr(torch, dtype)
        self._device = torch.device(device)

    # -- array plumbing -------------------------------------------------
    def to_device(self, a: np.ndarray):
        return self.torch.as_tensor(np.asarray(a), dtype=self._dtype, device=self._device)

    def weights_to_device(self, w: np.ndarray):
        return self.torch.as_tensor(np.asarray(w), dtype=self.torch.int64, device=self._device)

    def to_numpy(self, a) -> np.ndarray:
        if isinstance(a, self.torch.Tensor):
            return a.detach().cpu().numpy()
        return np.asarray(a)

    def synchronize(self) -> None:
        if self._device.type == "cuda":
            self.torch.cuda.synchronize(self._device)

    def resident_tables(self, op: str) -> float:
        return self.RESIDENT_TABLES[op]

    def _full(self, shape, value):
        return self.torch.full(shape, value, dtype=self._dtype, device=self._device)

    # -- regularizer-specific pieces -----------------------------------
    def _smooth_max(self, skip, pick, gamma: float, regularizer: str):
        torch = self.torch
        skip_ok = skip > NEG_INF
        pick_ok = pick > NEG_INF
        both_inf = ~skip_ok & ~pick_ok
        if regularizer == "shannon":
            m = torch.where(both_inf, torch.zeros_like(skip), torch.maximum(skip, pick))
            v = m + gamma * torch.log(torch.exp((skip - m) / gamma) + torch.exp((pick - m) / gamma))
            v_safe = torch.where(both_inf, torch.zeros_like(v), v)
            q = torch.where(both_inf, torch.zeros_like(v), torch.exp((pick - v_safe) / gamma))
            return torch.where(both_inf, torch.full_like(v, NEG_INF), v), q

        both_ok = skip_ok & pick_ok
        delta = torch.where(both_ok, skip - pick, torch.zeros_like(skip))
        if regularizer == "gini":
            q_int = ((-delta + gamma) / (2.0 * gamma)).clamp(0.0, 1.0)
        else:
            c_bar = (-delta / (2.0 * gamma)).clamp(-1.0, 1.0)
            q_int = 0.5 * (1.0 + c_bar * torch.sqrt(2.0 - c_bar * c_bar))
        q = torch.where(both_ok, q_int, pick_ok.to(skip.dtype))
        if regularizer == "gini":
            interior = skip - q * delta + gamma * q * (1.0 - q)
        else:
            interior = skip - delta * q + (4.0 * gamma / 3.0) * (1.0 - q**1.5 - (1.0 - q) ** 1.5)
        v = torch.where(q <= 0.0, skip, torch.where(q >= 1.0, pick, interior))
        return v, q

    def _dq_dv(self, q, gamma: float, regularizer: str):
        torch = self.torch
        if regularizer == "shannon":
            return q * (1.0 - q) / gamma
        interior = (q > 0.0) & (q < 1.0)
        if regularizer == "gini":
            return torch.where(interior, torch.full_like(q, 1.0 / (2.0 * gamma)), torch.zeros_like(q))
        q_safe = q.clamp(1e-30, 1.0 - 1e-7) if q.dtype == torch.float32 else q.clamp(1e-300, 1.0 - 1e-16)
        deriv = (1.0 / gamma) / (1.0 / torch.sqrt(q_safe) + 1.0 / torch.sqrt(1.0 - q_safe))
        return torch.where(interior, deriv, torch.zeros_like(q))

    # -- Algorithms 1-4 -------------------------------------------------
    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        torch = self.torch
        with torch.inference_mode():
            theta, weights, capacity = inputs.theta, inputs.weights, inputs.capacity
            batch, n = theta.shape
            width = capacity + 1
            V = self._full((batch, n + 1, width), NEG_INF)
            Q = self._full((batch, n + 1, width), 0.0)
            V[:, 0, 0] = 0.0
            V[:, 0, 1:] = 0.0 if inputs.constraint == "knapsack" else NEG_INF
            cols = torch.arange(width, device=self._device)
            for i in range(1, n + 1):
                prev = V[:, i - 1]
                idx = cols - weights[:, i - 1 : i]
                gathered = prev.gather(1, idx.clamp_min(0))
                pick_ok = (idx >= 0) & (gathered > NEG_INF)
                v_pick = torch.where(pick_ok, gathered + theta[:, i - 1 : i], torch.full_like(prev, NEG_INF))
                V[:, i], Q[:, i] = self._smooth_max(prev, v_pick, float(gamma), regularizer)
            return DPState(V[:, n, capacity].clone(), V, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        torch = self.torch
        with torch.inference_mode():
            Q, weights, capacity = state.Q, state.inputs.weights, state.inputs.capacity
            batch, n_plus_1, width = Q.shape
            n = n_plus_1 - 1
            E = self._full((batch, n_plus_1, width), 0.0)
            E[:, n, capacity] = 1.0
            y = self._full((batch, n), 0.0)
            cols = torch.arange(width, device=self._device)
            for i in range(n - 1, -1, -1):
                flow = E[:, i + 1] * Q[:, i + 1]
                y[:, i] = flow.sum(dim=-1)
                idx = cols + weights[:, i : i + 1]
                pick = flow.gather(1, idx.clamp_max(capacity)) * (idx <= capacity)
                E[:, i] = E[:, i + 1] * (1.0 - Q[:, i + 1]) + pick
            return state.with_layer(y, E)

    def sample(self, state: DPState, num_samples: int, seed: int):
        torch = self.torch
        with torch.inference_mode():
            Q, weights, capacity = state.Q, state.inputs.weights, state.inputs.capacity
            batch, n_plus_1, _ = Q.shape
            n = n_plus_1 - 1
            generator = torch.Generator(device=self._device)
            generator.manual_seed(int(seed))
            noise = torch.rand((batch, num_samples, n), generator=generator, dtype=self._dtype, device=self._device)
            remaining = torch.full((batch, num_samples), capacity, dtype=torch.int64, device=self._device)
            out = self._full((batch, num_samples, n), 0.0)
            for i in range(n, 0, -1):
                wi = weights[:, i - 1 : i]
                q = Q[:, i].gather(1, remaining)
                pick = (remaining >= wi) & (noise[:, :, i - 1] < q)
                out[:, :, i - 1] = pick.to(self._dtype)
                remaining = remaining - pick.to(torch.int64) * wi
            return out

    def vjp(self, state: DPState, z):
        torch = self.torch
        with torch.inference_mode():
            Q, E = state.Q, state.E
            weights, capacity = state.inputs.weights, state.inputs.capacity
            gamma, regularizer = state.gamma, state.regularizer
            batch, n_plus_1, width = Q.shape
            n = n_plus_1 - 1
            z = z.to(dtype=self._dtype, device=self._device)
            cols = torch.arange(width, device=self._device)
            zero = torch.zeros((batch, width), dtype=self._dtype, device=self._device)

            # Forward recursion: directional derivative of the values.
            Vd = self._full((batch, n_plus_1, width), 0.0)
            for i in range(1, n + 1):
                idx = cols - weights[:, i - 1 : i]
                prev = Vd[:, i - 1]
                pick = torch.where(idx >= 0, prev.gather(1, idx.clamp_min(0)) + z[:, i - 1 : i], zero)
                q = Q[:, i]
                Vd[:, i] = pick * q + prev * (1.0 - q)

            # Backward recursion: directional derivative of the marginals.
            Ed = self._full((batch, n_plus_1, width), 0.0)
            for i in range(n - 1, -1, -1):
                w_next = weights[:, i : i + 1]
                z_next = z[:, i : i + 1]
                vd = Vd[:, i]
                q_skip = Q[:, i + 1]
                idx_m = cols - w_next
                prev_skip = torch.where(idx_m >= 0, vd.gather(1, idx_m.clamp_min(0)), zero)
                val = Ed[:, i + 1] * (1.0 - q_skip) - E[:, i + 1] * self._dq_dv(q_skip, gamma, regularizer) * (
                    prev_skip - vd + z_next
                )
                idx_p = cols + w_next
                idx_pc = idx_p.clamp_max(capacity)
                q_pick = Q[:, i + 1].gather(1, idx_pc)
                term = Ed[:, i + 1].gather(1, idx_pc) * q_pick + E[:, i + 1].gather(1, idx_pc) * self._dq_dv(
                    q_pick, gamma, regularizer
                ) * (vd - vd.gather(1, idx_pc) + z_next)
                Ed[:, i] = val + torch.where(idx_p <= capacity, term, zero)

            # Assembly, one row at a time.
            out = self._full((batch, n), 0.0)
            for i in range(1, n + 1):
                q = Q[:, i]
                v_prev = Vd[:, i - 1]
                idx = cols - weights[:, i - 1 : i]
                prev = torch.where(idx >= 0, v_prev.gather(1, idx.clamp_min(0)), zero)
                delta = prev - v_prev + z[:, i - 1 : i]
                out[:, i - 1] = (Ed[:, i] * q + E[:, i] * delta * self._dq_dv(q, gamma, regularizer)).sum(dim=-1)
            return out


class _CudaGraph:
    """Capture ``fn`` once into a CUDA graph and replay it (``torch.cuda.CUDAGraph``)."""

    def __init__(self, torch, fn):
        # Warm up on a side stream (required before capture), free the warm-up memory, then capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = fn()

    def replay(self):
        self.graph.replay()
        return self.output


class TorchGraphBackend(TorchNaiveBackend):
    """The PyTorch baseline with each ``step`` captured once into a CUDA graph and then replayed.

    A graph removes the CPU cost of launching the O(n) small kernels per sweep, the main overhead of the
    eager version. The graph is captured on the first ``step`` with given input tensors (the untimed
    warm-up call of the benchmark) and replayed while the same tensors are passed. It reads its inputs
    from, and writes its output to, fixed addresses, so the returned tensor is overwritten by the next
    replay. Only ``step`` uses a graph, the other ops run eagerly.
    """

    name = "torch_graph"
    # The warm-up memory is freed before capture and the capture reuses freed blocks in its private pool, so
    # the peak is the eager peak (measured 5.0 to 5.8 tables for torch_naive's step).
    RESIDENT_TABLES = TorchNaiveBackend.RESIDENT_TABLES

    def __init__(self, device: str = "cpu", dtype: str = "float64", threads: int | None = None, graph_factory=None):
        if device != "cuda" and graph_factory is None:
            raise BackendUnavailable("torch_graph needs CUDA graphs (device cuda)")
        super().__init__(device, dtype, threads)
        self._graph_factory = graph_factory or (lambda fn: _CudaGraph(self.torch, fn))
        self._cached = None  # (theta, weights, z, regularizer, gamma, graph)

    def step(self, inputs: Inputs, z, regularizer: str, gamma: float):
        cached = self._cached
        # Identity of the tensors (not their id(), which can be reused), so a graph never replays on stale addresses.
        if cached is None or not (
            cached[0] is inputs.theta and cached[1] is inputs.weights and cached[2] is z
            and cached[3] == regularizer and cached[4] == gamma
        ):  # fmt: skip
            cached = None  # drop every reference to the old graph so its memory pool is freed before capture
            self.release()
            eager = super().step
            graph = self._graph_factory(lambda: eager(inputs, z, regularizer, gamma))
            self._cached = cached = (inputs.theta, inputs.weights, z, regularizer, gamma, graph)
        return cached[5].replay()

    def release(self) -> None:
        """Drop the captured graph and its memory (the runner calls this after each shape)."""
        self._cached = None
        if self._device.type == "cuda":
            self.torch.cuda.empty_cache()

    def describe(self, op: str) -> str:
        return "cuda_graph" if op == "step" else "eager"
