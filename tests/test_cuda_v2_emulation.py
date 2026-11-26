"""cuda_v2 kernel bodies and emulator machinery, run on the CPU.

The serial schedules run the threads of a group one at a time between
barriers, in forward or reverse order, so a missing barrier gives a
deterministic wrong result instead of a rare one.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from knapsack_cuda.backends._cuda_build import load_emulation


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


def pascal_row(width: int, rows: int) -> list[int]:
    last = rows - 1
    return [math.comb(last, c) if c <= last else 0 for c in range(width)]


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_race_probe_with_barrier_is_exact(emu, schedule):
    out = emu._race_probe(4, 9, 6, schedule, True).numpy()
    assert np.array_equal(out, pascal_row(9, 6))


@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_serial_schedule_detects_missing_barrier(emu, schedule):
    out = emu._race_probe(4, 9, 6, schedule, False).numpy()
    assert not np.array_equal(np.nan_to_num(out, nan=-1.0), pascal_row(9, 6))


@pytest.mark.parametrize("schedule", ["forward", "reverse"])
def test_divergent_sync_is_detected_without_timeout(emu, schedule):
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="divergent sync"):
        emu._divergent_sync_v2(3, schedule)
    assert time.perf_counter() - t0 < 1.0


def test_unknown_schedule_is_rejected(emu):
    with pytest.raises(RuntimeError, match="schedule"):
        emu._race_probe(2, 4, 3, "sideways", True)


# ---------------------------------------------------------------------------
# Deferred row sums (the reduction of the fused kernels)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "threads,warp_width", [(1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (4, 4), (5, 4)]
)
@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_deferred_row_sums(emu, threads, warp_width, schedule):
    values = torch.arange(3 * threads, dtype=torch.float64).reshape(3, threads) + 0.5
    out = emu._warp_sum_probe(values, warp_width, schedule)
    assert torch.allclose(out, values.sum(dim=1))
