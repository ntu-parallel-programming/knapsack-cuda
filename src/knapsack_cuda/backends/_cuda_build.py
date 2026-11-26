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
        from torch.utils.cpp_extension import load

        return load(
            name="knapsack_cuda_emu",
            sources=[str(CSRC / "dp_emulate.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cflags=["-O3", "-pthread"],
            extra_ldflags=["-pthread"],
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as BackendUnavailable
        raise _failure("CPU emulation extension", exc) from exc


def load_cuda():
    """The CUDA extension (added in the next step)."""
    raise BackendUnavailable("the cuda_v1 extension is not available yet")
