"""Autotuning of the cuda_v2 launch configuration (L3).

For each shape key the tuner times every candidate group shape on a probe
problem with the same batch size and row width but few rows, and keeps the
fastest. The cost of one DP row depends on the batch and the width, not on
the row index, so a short probe ranks the candidates like the full problem.
The probe is still large enough that its tables do not fit in the L2 cache
when the real tables do not.
"""

from __future__ import annotations

import math
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

BLOCK_SIZES = (64, 128, 256, 512, 1024)
# Fixed rule (no timing): warp groups up to this row width (at most 4 columns per lane).
WARP_GROUP_MAX_WIDTH = 128
MIN_PROBE_ROWS = 16
PROBE_L2_MULTIPLE = 4
DEFAULT_L2_BYTES = 72 << 20  # RTX 4090
# cuda_v3 multi-block (grid) launches.
GRID_THREADS = (256, 1024)
GRID_MIN_WIDTH = 8192  # fixed rule: rows at least this wide
GRID_COLUMNS_PER_BLOCK = 4096  # fixed rule: about 4 columns per thread of a 1024-thread block
GRID_SWITCH_MARGIN = 0.10  # a grid launch must be at least 10% faster than the cuda_v2 choice


@dataclass(frozen=True)
class LaunchConfig:
    """Threads per block, whether instances are packed as one warp each, and blocks per instance.

    ``tiles > 1`` is a cuda_v3 grid launch: one instance spans ``tiles`` blocks.
    """

    threads: int
    warp_groups: bool
    tiles: int = 1

    def label(self) -> str:
        if self.tiles > 1:
            return f"grid{self.tiles}x{self.threads}"
        return f"warp{self.threads}" if self.warp_groups else f"block{self.threads}"

    @classmethod
    def parse(cls, text: str) -> LaunchConfig:
        grid = re.fullmatch(r"grid(\d+)x(\d+)", text)
        if grid:
            tiles, threads = int(grid.group(1)), int(grid.group(2))
            if tiles < 2:
                raise ValueError(f"launch {text!r}: a grid launch needs at least 2 blocks per instance")
            return cls(threads, False, tiles)
        for prefix, warp in (("warp", True), ("block", False)):
            if text.startswith(prefix) and text[len(prefix) :].isdigit():
                return cls(int(text[len(prefix) :]), warp)
        raise ValueError(
            f"unknown launch {text!r}; expected 'auto', 'heuristic', 'warp32', 'block<threads>' or 'grid<tiles>x<threads>'"
        )


def next_pow2(x: int) -> int:
    return 1 << max(0, int(x) - 1).bit_length()


def cuda_candidates(width: int) -> list[LaunchConfig]:
    """Warp groups, then block groups up to the next power of two of the width (at least 64)."""
    limit = max(64, next_pow2(width))
    return [LaunchConfig(32, True)] + [LaunchConfig(t, False) for t in BLOCK_SIZES if t <= limit]


def heuristic_config(width: int) -> LaunchConfig:
    """Deterministic launch: warp groups for narrow rows, else one block per instance (v1 rule, at least 64)."""
    if width <= WARP_GROUP_MAX_WIDTH:
        return LaunchConfig(32, True)
    return LaunchConfig(min(BLOCK_SIZES[-1], max(BLOCK_SIZES[0], next_pow2(width))), False)


def grid_candidates(
    batch: int, width: int, capacity: Callable[[int], int], threads_options: Sequence[int] = GRID_THREADS
) -> list[LaunchConfig]:
    """Grid launches worth timing: as many blocks per instance as can be resident, at most one per ``threads`` columns."""
    out = []
    for threads in threads_options:
        tiles = min(capacity(threads) // max(batch, 1), math.ceil(width / threads))
        if tiles >= 2:
            out.append(LaunchConfig(threads, False, tiles))
    return out


def grid_heuristic(
    batch: int,
    width: int,
    capacity: Callable[[int], int],
    *,
    threads: int = 1024,
    min_width: int = GRID_MIN_WIDTH,
    columns_per_block: int = GRID_COLUMNS_PER_BLOCK,
) -> LaunchConfig | None:
    """Fixed rule: a grid launch for wide rows when at least two blocks per instance can be resident."""
    per_instance = capacity(threads) // max(batch, 1)
    if width < min_width or per_instance < 2:
        return None
    return LaunchConfig(threads, False, min(per_instance, math.ceil(width / columns_per_block)))


_SHARED_DECISIONS: dict[tuple, tuple[object, dict]] = {}


def shared_decisions(scope: tuple, owner: object) -> dict:
    """Decisions shared by every tuner of the same scope and ``owner`` (the timer) in this process.

    cuda_v2 and cuda_v3 with the same timer share one store. The owner is keyed
    by identity, so any callable works (also one that cannot be hashed), and the
    store keeps it alive so its id is never reused by another object.
    """
    return _SHARED_DECISIONS.setdefault((*scope, id(owner)), (owner, {}))[1]


def probe_rows(batch: int, n: int, width: int, itemsize: int, l2_bytes: int, *, at_least: int = 0) -> int:
    """Rows of the tuning probe: enough to overflow the L2 cache a few times (and ``at_least``), at most n."""
    per_row = max(1, batch * width * itemsize)
    return min(n, max(MIN_PROBE_ROWS, at_least, math.ceil(PROBE_L2_MULTIPLE * l2_bytes / per_row)))


class LaunchTuner:
    """Fastest candidate per shape key, cached. Ties keep the earlier candidate."""

    def __init__(self, timer: Callable[[Callable[[], object]], float], decisions: dict | None = None) -> None:
        self.timer = timer
        self.decisions: dict[tuple, LaunchConfig] = {} if decisions is None else decisions

    def best(self, key: tuple, candidates: Sequence[LaunchConfig], run: Callable[[LaunchConfig], object]) -> LaunchConfig:
        if key not in self.decisions:
            best, best_time = None, math.inf
            for cfg in candidates:
                elapsed = self.timer(lambda cfg=cfg: run(cfg))
                if elapsed < best_time:
                    best, best_time = cfg, elapsed
            self.decisions[key] = best if best is not None else candidates[0]
        return self.decisions[key]


def cuda_event_timer(fn: Callable[[], object], repeats: int = 3) -> float:
    """Median time of ``fn`` in ms over ``repeats`` calls, after one warmup call."""
    import torch

    fn()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def perf_counter_timer(fn: Callable[[], object], repeats: int = 1) -> float:
    """Median wall time of ``fn`` in ms (the CPU emulator)."""
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)
