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

BACKEND_NAMES = ("numba_ref",)


def get_backend(
    name: str,
    *,
    device: str = "cpu",
    dtype: str = "float64",
    threads: int | None = None,
) -> Backend:
    """Instantiate a backend, raising ``BackendUnavailable`` with a reason."""
    if name == "numba_ref":
        from knapsack_cuda.backends.numba_ref import NumbaRefBackend

        return NumbaRefBackend(device=device, dtype=dtype, threads=threads)
    raise BackendUnavailable(f"unknown backend {name!r}; choose from {BACKEND_NAMES}")


__all__ = [
    "BACKEND_NAMES",
    "DTYPES",
    "OPS",
    "REGULARIZERS",
    "Backend",
    "BackendUnavailable",
    "DPState",
    "Inputs",
    "get_backend",
]
