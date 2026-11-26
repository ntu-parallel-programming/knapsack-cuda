"""Just-in-time builds of the CUDA kernels and of their CPU emulation.

Both extensions compile on first use with ``torch.utils.cpp_extension.load``
(cached under ``~/.cache/torch_extensions``). Any build problem becomes a
``BackendUnavailable`` carrying the tail of the compiler output.
"""

from __future__ import annotations

import functools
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
            sources=[str(CSRC / "dp_emulate.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cflags=["-O3", "-pthread"],
            extra_ldflags=["-pthread"],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as BackendUnavailable
        raise _failure("CPU emulation extension", exc) from exc


@functools.cache
def load_cuda():
    """The cuda_v1 CUDA extension, built for the current GPU on first use.

    Set ``TORCH_CUDA_ARCH_LIST`` (e.g. ``"8.9"``) to force the architecture.
    Only successful builds are cached, so a fixed environment is picked up by
    the next call.
    """
    import torch

    if not torch.cuda.is_available():
        raise BackendUnavailable("CUDA requested but torch.cuda.is_available() is False")
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME is None:
        raise BackendUnavailable(
            "cannot build cuda_v1: no CUDA Toolkit (nvcc) found. Install the CUDA Toolkit whose major "
            f"version matches torch's CUDA {torch.version.cuda} and set CUDA_HOME if it is not on PATH"
        )
    try:
        return cpp_extension.load(
            name="knapsack_cuda_v1",
            sources=[str(CSRC / "dp_cuda.cu"), str(CSRC / "dp_binding.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cuda_cflags=["-O3", "-lineinfo"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as BackendUnavailable
        raise _failure("cuda_v1 CUDA extension", exc) from exc
