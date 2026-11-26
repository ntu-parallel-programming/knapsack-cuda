"""Feasibility checks that keep a long benchmark run bounded."""

from __future__ import annotations

import os
from pathlib import Path

# Number of (B, n+1, C+1) tables resident while each op runs:
# value: V, Q | layer: V, Q, E | sample: V, Q | vjp/step: V, Q, E, V-dot, E-dot.
RESIDENT_TABLES = {"value": 2, "layer": 3, "sample": 2, "vjp": 5, "step": 5}
# Extra fraction of a table for small arrays, page rounding and allocator noise.
TABLE_HEADROOM = 0.1


def table_bytes(op: str, batch: int, n: int, capacity: int, itemsize: int, tables: float | None = None) -> int:
    """Analytic memory footprint of an op: ``tables`` (B, n+1, C+1) tables."""
    tables = RESIDENT_TABLES[op] if tables is None else tables
    return int(tables * batch * (n + 1) * (capacity + 1) * itemsize)


def _available_host_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def memory_budget(device: str, fraction: float) -> int:
    """Bytes an op may use: a fraction of free device (or host) memory."""
    if device == "cuda":
        import torch

        free, _total = torch.cuda.mem_get_info()
        return int(free * fraction)
    return int(_available_host_bytes() * fraction)


class SeriesSkipper:
    """Skip configs that are at least as large as one that already timed out."""

    def __init__(self) -> None:
        self._slow: dict[tuple, list[tuple[int, ...]]] = {}

    def mark_slow(self, series: tuple, size: tuple[int, ...]) -> None:
        self._slow.setdefault(series, []).append(tuple(size))

    def should_skip(self, series: tuple, size: tuple[int, ...]) -> bool:
        return any(
            all(m <= s for m, s in zip(marked, size)) for marked in self._slow.get(series, [])
        )
