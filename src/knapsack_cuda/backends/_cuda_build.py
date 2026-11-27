"""Just-in-time builds of the CUDA kernels and of their CPU emulation.

Both extensions compile on first use with ``torch.utils.cpp_extension.load``
(cached under ``~/.cache/torch_extensions``). Any build problem becomes a
``BackendUnavailable`` carrying the tail of the compiler output.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from knapsack_cuda.backends.base import BackendUnavailable

CSRC = Path(__file__).resolve().parents[1] / "csrc"
_TAIL_LINES = 20


def _failure(what: str, exc: BaseException) -> BackendUnavailable:
    lines = str(exc).strip().splitlines()
    tail = "\n".join(lines[-_TAIL_LINES:])
    return BackendUnavailable(f"building the {what} failed: {type(exc).__name__}\n{tail}")


@functools.cache
def load_emulation():
    """CPU build of the kernel bodies (tests and development without a GPU)."""
    try:
        from torch.utils import cpp_extension

        return cpp_extension.load(
            name="knapsack_cuda_emu",
            sources=[str(CSRC / name) for name in ("dp_emulate.cpp", "dp_emulate_v2.cpp", "dp_emulate_v3.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cflags=["-O3", "-pthread"],
            extra_ldflags=["-pthread"],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as BackendUnavailable
        raise _failure("CPU emulation extension", exc) from exc


_cuda_state: dict[str, object] = {}


def _build_cuda():
    import torch

    if not torch.cuda.is_available():
        raise BackendUnavailable("CUDA requested but torch.cuda.is_available() is False")
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME is None:
        raise BackendUnavailable(
            "cannot build the CUDA kernels: no CUDA Toolkit (nvcc) found. Install the CUDA Toolkit whose major "
            f"version matches torch's CUDA {torch.version.cuda} and set CUDA_HOME if it is not on PATH"
        )
    cuda_flags = ["-O3", "-lineinfo"]
    host = os.environ.get("CUDAHOSTCXX")
    if host:
        cuda_flags += ["-ccbin", host]  # nvcc host compiler (e.g. an older g++ for an older toolkit)
    try:
        return cpp_extension.load(
            name="knapsack_cuda_kernels",
            sources=[str(CSRC / name) for name in ("dp_cuda.cu", "dp_cuda_v2.cu", "dp_cuda_v3.cu", "dp_binding.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cuda_cflags=cuda_flags,
            extra_cflags=["-O3"],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as BackendUnavailable
        raise _failure("CUDA kernel extension", exc) from exc


def load_cuda():
    """The CUDA kernel extension (v1, v2 and v3), built for the current GPU on first use.

    Set ``TORCH_CUDA_ARCH_LIST`` (e.g. ``"8.9"``) to force the architecture and
    ``CUDAHOSTCXX`` to choose nvcc's host compiler. The outcome, success or
    failure, is cached for the life of the process, so a failing build is not
    retried by every test or benchmark case.
    """
    if "module" in _cuda_state:
        return _cuda_state["module"]
    if "error" in _cuda_state:
        raise _cuda_state["error"]
    try:
        _cuda_state["module"] = _build_cuda()
    except BackendUnavailable as exc:
        _cuda_state["error"] = exc
        raise
    return _cuda_state["module"]


load_cuda.cache_clear = _cuda_state.clear  # type: ignore[attr-defined]
