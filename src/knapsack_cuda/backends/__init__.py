"""Backend registry."""

from __future__ import annotations

from knapsack_cuda.backends.base import (
    DTYPES,
    OPS,
    REGULARIZERS,
    Backend,
    BackendUnavailable,
    DPState,
    Inputs,
)

# Our CUDA kernels in ablation-ladder order: each level adds one optimisation.
CUDA_BACKENDS = ("cuda_v1", "cuda_v2_rows", "cuda_v2_fused", "cuda_v2", "cuda_v3")
# The CUDA kernels of the main suites (the intermediate levels run in the ablation suite only).
MAIN_CUDA_BACKENDS = ("cuda_v1", "cuda_v2", "cuda_v3")
# The reference implementations.
BASELINE_BACKENDS = ("numba_ref", "numba_opt", "torch_naive")
# Variants of the follow-up suite: the PyTorch baseline replayed as a CUDA graph, and cuda_v2/cuda_v3
# with the fixed launch rule that knapsack_layer uses (launch="heuristic") instead of tuned launches.
EXTRA_BASELINE_BACKENDS = ("torch_graph",)
EXTRA_CUDA_BACKENDS = ("cuda_v2_heuristic", "cuda_v3_heuristic")
BACKEND_NAMES = (*BASELINE_BACKENDS, *CUDA_BACKENDS, *EXTRA_BASELINE_BACKENDS, *EXTRA_CUDA_BACKENDS)
# Backends that run on the GPU when one is available.
GPU_BACKENDS = ("torch_naive", *CUDA_BACKENDS, *EXTRA_BASELINE_BACKENDS, *EXTRA_CUDA_BACKENDS)


def get_backend(
    name: str,
    *,
    device: str = "cpu",
    dtype: str = "float64",
    threads: int | None = None,
    **options,
) -> Backend:
    """Instantiate a backend, raising ``BackendUnavailable`` with a reason.

    ``options`` are backend-specific (e.g. ``parallel`` for ``numba_opt``).
    """
    if name == "numba_ref":
        from knapsack_cuda.backends.numba_ref import NumbaRefBackend

        return NumbaRefBackend(device=device, dtype=dtype, threads=threads, **options)
    if name == "numba_opt":
        from knapsack_cuda.backends.numba_opt import NumbaOptBackend

        return NumbaOptBackend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v1":
        from knapsack_cuda.backends.cuda_v1 import CudaV1Backend

        return CudaV1Backend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v1_emu":
        # Test-only: the CUDA kernel bodies emulated on the CPU (not in BACKEND_NAMES).
        from knapsack_cuda.backends.cuda_v1 import EmulatedCudaV1Backend

        return EmulatedCudaV1Backend(device=device, dtype=dtype, threads=threads, **options)
    if name in ("cuda_v2_rows", "cuda_v2_fused", "cuda_v2"):
        from knapsack_cuda.backends import cuda_v2

        cls = {"cuda_v2_rows": cuda_v2.CudaV2RowsBackend, "cuda_v2_fused": cuda_v2.CudaV2FusedBackend,
               "cuda_v2": cuda_v2.CudaV2Backend}[name]  # fmt: skip
        return cls(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v3":
        from knapsack_cuda.backends.cuda_v3 import CudaV3Backend

        return CudaV3Backend(device=device, dtype=dtype, threads=threads, **options)
    if name in ("cuda_v2_heuristic", "cuda_v3_heuristic"):
        # The fixed launch rule of knapsack_layer, never timed (see cuda_v2 / cuda_v3).
        base = name.removesuffix("_heuristic")
        return get_backend(base, device=device, dtype=dtype, threads=threads, launch="heuristic", **options)
    if name == "torch_graph":
        from knapsack_cuda.backends.torch_naive import TorchGraphBackend

        return TorchGraphBackend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v3_emu":
        # Test-only: the cuda_v3 kernel bodies emulated on the CPU (with an emulated grid capacity).
        from knapsack_cuda.backends.cuda_v3 import EmulatedCudaV3Backend

        return EmulatedCudaV3Backend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v2_emu":
        # Test-only: the cuda_v2 kernel bodies emulated on the CPU (tuned over small groups).
        from knapsack_cuda.backends.cuda_v2 import EmulatedCudaV2Backend

        return EmulatedCudaV2Backend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v2_rows_emu":
        # Test-only: the cuda_v2_rows kernel bodies emulated on the CPU.
        from knapsack_cuda.backends.cuda_v2 import EmulatedCudaV2RowsBackend

        return EmulatedCudaV2RowsBackend(device=device, dtype=dtype, threads=threads, **options)
    if name == "cuda_v2_fused_emu":
        # Test-only: the cuda_v2_fused kernel bodies emulated on the CPU.
        from knapsack_cuda.backends.cuda_v2 import EmulatedCudaV2FusedBackend

        return EmulatedCudaV2FusedBackend(device=device, dtype=dtype, threads=threads, **options)
    if name == "torch_naive":
        from knapsack_cuda.backends.torch_naive import TorchNaiveBackend

        return TorchNaiveBackend(device=device, dtype=dtype, threads=threads, **options)
    raise BackendUnavailable(f"unknown backend {name!r}; choose from {BACKEND_NAMES}")


__all__ = [
    "BACKEND_NAMES",
    "BASELINE_BACKENDS",
    "CUDA_BACKENDS",
    "GPU_BACKENDS",
    "MAIN_CUDA_BACKENDS",
    "DTYPES",
    "OPS",
    "REGULARIZERS",
    "Backend",
    "BackendUnavailable",
    "DPState",
    "Inputs",
    "get_backend",
]
