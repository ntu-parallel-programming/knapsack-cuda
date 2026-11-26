import os
import time

import numpy as np
import pytest

from knapsack_cuda.bench.guards import (
    RESIDENT_TABLES,
    SeriesSkipper,
    memory_budget,
    table_bytes,
)
from knapsack_cuda.bench.timing import TimingResult, time_callable


def noop_sync():
    pass


def test_time_callable_fast_function_hits_max_repeats():
    result = time_callable(lambda: None, synchronize=noop_sync, cuda=False)
    assert isinstance(result, TimingResult)
    assert result.repeats == 100
    assert not result.timed_out


def test_time_callable_stops_after_min_total_time():
    result = time_callable(lambda: time.sleep(0.002), synchronize=noop_sync, cuda=False, min_total_s=0.05)
    assert 5 < result.repeats < 100
    assert sum(result.times_ms) >= 50.0
    assert result.median_ms >= 2.0
    assert result.p10_ms <= result.median_ms <= result.p90_ms


def test_time_callable_min_repeats():
    result = time_callable(lambda: time.sleep(0.02), synchronize=noop_sync, cuda=False, min_total_s=0.05)
    assert result.repeats == 5


def test_time_callable_long_call():
    result = time_callable(lambda: time.sleep(0.02), synchronize=noop_sync, cuda=False, long_call_s=0.01)
    assert result.repeats == 3
    assert not result.timed_out


def test_time_callable_timeout():
    result = time_callable(lambda: time.sleep(0.03), synchronize=noop_sync, cuda=False, max_call_s=0.01)
    assert result.timed_out
    assert result.repeats == 1
    assert result.median_ms >= 30.0


def test_compile_ms_is_first_call_overhead():
    calls = []

    def fn():
        time.sleep(0.05 if not calls else 0.001)
        calls.append(1)

    result = time_callable(fn, synchronize=noop_sync, cuda=False, min_total_s=0.0)
    assert result.first_ms >= 50.0
    assert result.compile_ms == pytest.approx(result.first_ms - result.median_ms)
    assert result.compile_ms > 40.0


def test_synchronize_called_around_each_call():
    count = {"n": 0}

    def sync():
        count["n"] += 1

    result = time_callable(lambda: None, synchronize=sync, cuda=False, max_repeats=7)
    # one warmup + 7 timed calls, each synchronised before and after
    assert result.repeats == 7
    assert count["n"] == 2 * (1 + 7)


def test_table_bytes():
    assert table_bytes("step", batch=2, n=3, capacity=4, itemsize=8) == 5 * 2 * 4 * 5 * 8
    assert set(RESIDENT_TABLES) == {"value", "layer", "sample", "vjp", "step"}
    assert table_bytes("value", 1, 1, 1, 4) == 2 * 1 * 2 * 2 * 4


def test_memory_budget_cpu():
    budget = memory_budget("cpu", 0.5)
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    assert 0 < budget <= 0.5 * total


def test_series_skipper_componentwise():
    skipper = SeriesSkipper()
    series = ("a", "numba_ref", "value")
    skipper.mark_slow(series, (32, 100, 275))
    assert skipper.should_skip(series, (32, 100, 275))
    assert skipper.should_skip(series, (256, 100, 275))
    assert skipper.should_skip(series, (32, 250, 687))
    assert not skipper.should_skip(series, (1, 1000, 2750))
    assert not skipper.should_skip(series, (256, 50, 137))
    assert not skipper.should_skip(("a", "other", "value"), (256, 100, 275))


def test_timing_result_statistics():
    r = TimingResult(times_ms=[1.0, 2.0, 3.0, 4.0], first_ms=10.0, timed_out=False)
    assert r.median_ms == 2.5
    assert r.mean_ms == 2.5
    assert r.std_ms == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert r.compile_ms == 7.5
