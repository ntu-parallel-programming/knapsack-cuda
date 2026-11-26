"""Our CUDA kernels (v1) and their CPU emulation, behind the Backend interface.

``cuda_v1`` launches one kernel per algorithm: one thread block per batch
instance, threads striding over the capacity dimension, one barrier per DP
row, all tables in global memory. ``cuda_v1_emu`` runs the very same kernel
bodies on the CPU (threads per block are OS threads) and exists for testing
without a GPU; it is not a benchmark backend.
"""

from __future__ import annotations

from knapsack_cuda.backends.base import Backend, BackendUnavailable, DPState, Inputs, validate
from knapsack_cuda.backends.torch_naive import TorchNaiveBackend

CONSTRAINT_CODES = {"knapsack": 0, "topk": 1}
REGULARIZER_CODES = {"shannon": 0, "gini": 1, "tsallis": 2}


class _ExtensionBackend(TorchNaiveBackend):
    """Tensor plumbing of torch_naive, Algorithms 1-4 from a compiled extension."""

    def __init__(self, device: str, dtype: str, threads: int | None, ext, threads_per_block: int) -> None:
        super().__init__(device=device, dtype=dtype, threads=None)
        self.threads = threads
        self._ext = ext
        self._tpb = int(threads_per_block)

    def resident_tables(self, op: str) -> float:
        # The kernels allocate only the DP tables (no full-size temporaries).
        return Backend.resident_tables(self, op)

    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        v_final, V, Q = self._ext.value(
            inputs.theta.contiguous(),
            inputs.weights.contiguous(),
            int(inputs.capacity),
            float(gamma),
            CONSTRAINT_CODES[inputs.constraint],
            REGULARIZER_CODES[regularizer],
            self._tpb,
        )
        return DPState(v_final, V, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        y, E = self._ext.layer(state.Q, state.inputs.weights.contiguous(), self._tpb)
        return state.with_layer(y, E)

    def sample(self, state: DPState, num_samples: int, seed: int):
        torch = self.torch
        batch, n = state.inputs.theta.shape
        generator = torch.Generator(device=self._device)
        generator.manual_seed(int(seed))
        noise = torch.rand((batch, int(num_samples), n), generator=generator, dtype=self._dtype, device=self._device)
        return self._ext.sample(state.Q, state.inputs.weights.contiguous(), noise, self._tpb)

    def vjp(self, state: DPState, z):
        z = z.to(dtype=self._dtype, device=self._device).contiguous()
        return self._ext.vjp(
            state.Q,
            state.E,
            state.inputs.weights.contiguous(),
            z,
            float(state.gamma),
            REGULARIZER_CODES[state.regularizer],
            self._tpb,
        )


class EmulatedCudaV1Backend(_ExtensionBackend):
    """The cuda_v1 kernel bodies run on the CPU; ``threads`` = emulated threads per block."""

    name = "cuda_v1_emu"

    def __init__(self, device: str = "cpu", dtype: str = "float64", threads: int | None = None) -> None:
        if device != "cpu":
            raise BackendUnavailable("cuda_v1_emu runs on the CPU only")
        from knapsack_cuda.backends._cuda_build import load_emulation

        super().__init__("cpu", dtype, threads, load_emulation(), threads or 1)
