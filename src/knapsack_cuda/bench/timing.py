"""Wall-clock measurement with warmup, adaptive repeats and timeouts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class TimingResult:
    times_ms: list[float]  # timed calls (or the warmup call alone on timeout)
    first_ms: float  # untimed-for-statistics warmup call (includes JIT compile)
    timed_out: bool

    @property
    def repeats(self) -> int:
        return len(self.times_ms)

    @property
    def median_ms(self) -> float:
        return float(np.median(self.times_ms))

    @property
    def p10_ms(self) -> float:
        return float(np.percentile(self.times_ms, 10))

    @property
    def p90_ms(self) -> float:
        return float(np.percentile(self.times_ms, 90))

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.times_ms))

    @property
    def std_ms(self) -> float:
        return float(np.std(self.times_ms, ddof=1)) if self.repeats > 1 else 0.0

    @property
    def compile_ms(self) -> float:
        """First-call overhead (Numba JIT, CUDA context, allocator warmup)."""
        return max(0.0, self.first_ms - self.median_ms)


def _timed_call(fn: Callable[[], Any], synchronize: Callable[[], None], cuda: bool) -> float:
    synchronize()
    if cuda:
        import torch

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        synchronize()
        return float(start.elapsed_time(end))
    t0 = time.perf_counter_ns()
    fn()
    synchronize()
    return (time.perf_counter_ns() - t0) / 1e6


def time_callable(
    fn: Callable[[], Any],
    *,
    synchronize: Callable[[], None],
    cuda: bool,
    min_repeats: int = 5,
    min_total_s: float = 0.5,
    max_repeats: int = 100,
    long_call_s: float = 10.0,
    long_call_repeats: int = 3,
    max_call_s: float = 60.0,
) -> TimingResult:
    """Time ``fn`` after one warmup call.

    Repeats until at least ``min_repeats`` calls and ``min_total_s`` seconds
    were measured (at most ``max_repeats``). Calls longer than ``long_call_s``
    limit the run to ``long_call_repeats`` calls. A call longer than
    ``max_call_s`` stops measuring and marks the result ``timed_out``.
    """
    first_ms = _timed_call(fn, synchronize, cuda)
    if first_ms > max_call_s * 1e3:
        return TimingResult([first_ms], first_ms, timed_out=True)

    limit = long_call_repeats if first_ms > long_call_s * 1e3 else max_repeats
    times: list[float] = []
    while len(times) < limit:
        t = _timed_call(fn, synchronize, cuda)
        times.append(t)
        if t > max_call_s * 1e3:
            return TimingResult(times, first_ms, timed_out=True)
        if t > long_call_s * 1e3:
            limit = min(limit, long_call_repeats)
        if len(times) >= min_repeats and sum(times) >= min_total_s * 1e3:
            break
    return TimingResult(times, first_ms, timed_out=False)
