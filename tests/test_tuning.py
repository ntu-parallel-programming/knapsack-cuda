"""Launch-configuration autotuner of cuda_v2 (L3)."""

from __future__ import annotations

import numpy as np
import pytest

from knapsack_cuda.backends import get_backend
from knapsack_cuda.backends import BackendUnavailable
from knapsack_cuda.backends._tuning import (
    LaunchConfig,
    LaunchTuner,
    cuda_candidates,
    grid_candidates,
    grid_heuristic,
    heuristic_config,
    probe_rows,
)
from knapsack_cuda.problems import make_knapsack, make_large_capacity, make_topk

GAMMA = 5.0


def test_tuner_picks_fastest_and_caches():
    costs = {LaunchConfig(32, True): 3.0, LaunchConfig(64, False): 1.0, LaunchConfig(128, False): 2.0}
    calls = []
    tuner = LaunchTuner(timer=lambda fn: (fn(), costs[calls[-1]])[1])

    def run(cfg):
        calls.append(cfg)

    assert tuner.best(("value", 1), list(costs), run) == LaunchConfig(64, False)
    n_calls = len(calls)
    assert tuner.best(("value", 1), list(costs), run) == LaunchConfig(64, False)
    assert len(calls) == n_calls


def test_tuner_ties_keep_first():
    candidates = [LaunchConfig(32, True), LaunchConfig(64, False)]
    tuner = LaunchTuner(timer=lambda fn: (fn(), 1.0)[1])
    assert tuner.best(("layer", 2), candidates, lambda cfg: None) == candidates[0]


def test_candidates():
    assert [c.label() for c in cuda_candidates(11)] == ["warp32", "block64"]
    assert [c.label() for c in cuda_candidates(100)] == ["warp32", "block64", "block128"]
    assert [c.label() for c in cuda_candidates(2751)][-1] == "block1024"


def test_label_round_trip():
    for cfg in (LaunchConfig(32, True), LaunchConfig(256, False)):
        assert LaunchConfig.parse(cfg.label()) == cfg
    with pytest.raises(ValueError, match="launch"):
        LaunchConfig.parse("sideways8")


def test_probe_rows():
    assert probe_rows(1, 50, 28, 4, 72 << 20) == 50
    assert probe_rows(4096, 1000, 2751, 4, 72 << 20) == 16
    assert probe_rows(8, 0, 100, 8, 72 << 20) == 0


def _run(backend, p, regularizer="shannon"):
    state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
    z = backend.to_device(np.random.default_rng(1).standard_normal(p.theta.shape))
    return backend.to_numpy(state.y), backend.to_numpy(backend.vjp(state, z))


@pytest.mark.parametrize("make", [lambda: make_knapsack(5, 9, seed=2), lambda: make_topk(6, 20, seed=3, k=4)])
def test_emulated_auto_matches_forced(make):
    p = make()
    auto = get_backend("cuda_v2_emu", threads=None)
    forced = get_backend("cuda_v2_emu", threads=2)
    y_auto, vjp_auto = _run(auto, p)
    y_forced, vjp_forced = _run(forced, p)
    np.testing.assert_allclose(y_auto, y_forced, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_auto, vjp_forced, rtol=1e-12, atol=1e-12)
    for op in ("value", "layer", "vjp"):
        assert auto.describe(op).split()[0] in {"warp2", "block2", "block4"}


def test_emulated_auto_tunes_once_per_shape():
    timed = []

    def timer(fn):
        fn()
        timed.append(1)
        return float(len(timed))

    backend = get_backend("cuda_v2_emu", threads=None, timer=timer)
    p = make_knapsack(4, 6, seed=4)
    inputs = backend.prepare(p)
    backend.warm_up(inputs, "gini", GAMMA)
    after_warm_up = len(timed)
    assert after_warm_up > 0
    _run(backend, p, "gini")
    assert len(timed) == after_warm_up
    _run(backend, make_knapsack(3, 6, seed=4), "gini")  # new batch size: new shape key
    assert len(timed) > after_warm_up


def test_emulated_forced_launch_does_not_tune():
    backend = get_backend("cuda_v2_emu", threads=None, launch="warp2", timer=lambda fn: pytest.fail("tuned"))
    _run(backend, make_knapsack(5, 7, seed=6))
    assert backend.describe("layer").startswith("warp2 groups=")


def test_cuda_v2_resident_tables_match_fused_level():
    backend = get_backend("cuda_v2_emu", threads=2)
    assert [backend.resident_tables(op) for op in ("value", "layer", "vjp", "step")] == pytest.approx(
        [1.2, 1.2, 2.2, 2.2]
    )


# ---------------------------------------------------------------------------
# Fixed launch rule (default of knapsack_layer): deterministic, never timed
# ---------------------------------------------------------------------------


def test_heuristic_config():
    assert [heuristic_config(w).label() for w in (2, 101, 128, 129, 276, 2751)] == [
        "warp32", "warp32", "warp32", "block256", "block512", "block1024",
    ]


@pytest.mark.parametrize("make,label", [
    (lambda: make_topk(5, 30, seed=1, k=3), "warp2"),
    (lambda: make_knapsack(3, 60, seed=2), "block4"),
])  # fmt: skip
def test_heuristic_launch_never_tunes(make, label):
    backend = get_backend("cuda_v2_emu", launch="heuristic", timer=lambda fn: pytest.fail("tuned"))
    p = make()
    backend.warm_up(backend.prepare(p), "shannon", GAMMA)
    _run(backend, p)
    assert backend.describe("vjp").startswith(label)


def test_heuristic_runs_are_bitwise_reproducible():
    p = make_knapsack(4, 12, seed=3)
    first = _run(get_backend("cuda_v2_emu", launch="heuristic"), p)
    second = _run(get_backend("cuda_v2_emu", launch="heuristic"), p)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


# ---------------------------------------------------------------------------
# Forced launches are validated when the backend is built
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("launch", ["warp64", "warp0", "block48", "block2048", "block0", "sideways8"])
def test_cuda_v2_rejects_impossible_launches(launch):
    with pytest.raises(ValueError, match="launch"):
        get_backend("cuda_v2", device="cuda", launch=launch)


@pytest.mark.parametrize("launch", ["auto", "heuristic", "warp32", "block64", "block1024"])
def test_cuda_v2_accepts_valid_launches(launch):
    try:
        get_backend("cuda_v2", device="cuda", launch=launch)
    except BackendUnavailable:
        pass  # no GPU here: the launch itself was accepted


@pytest.mark.parametrize("launch", ["warp0", "block0"])
def test_emulated_cuda_v2_rejects_empty_groups(launch):
    with pytest.raises(ValueError, match="launch"):
        get_backend("cuda_v2_emu", launch=launch)


# ---------------------------------------------------------------------------
# Top-k probes cover the first k rows, which are cheaper (columns above i are -inf)
# ---------------------------------------------------------------------------


def test_probe_rows_lower_bound():
    assert probe_rows(4096, 1000, 101, 8, 72 << 20) == 92
    assert probe_rows(4096, 1000, 101, 8, 72 << 20, at_least=117) == 117
    assert probe_rows(4096, 50, 101, 8, 72 << 20, at_least=117) == 50


def test_topk_probe_covers_k():
    backend = get_backend("cuda_v2_emu", timer=lambda fn: (fn(), 1.0)[1])
    real, seen = backend._ext, []

    class Spy:
        def __getattr__(self, name):
            return getattr(real, name)

        def value_v2(self, theta, *args, **kwargs):
            seen.append(theta.shape[1])
            return real.value_v2(theta, *args, **kwargs)

    backend._ext = Spy()
    p = make_topk(batch=3, n=40, seed=1, k=30)
    backend.warm_up(backend.prepare(p), "shannon", GAMMA)
    assert seen and min(seen) >= 30


# ---------------------------------------------------------------------------
# cuda_v3: multi-block (grid) launches
# ---------------------------------------------------------------------------

CAPACITY = {256: 384, 1024: 128}.__getitem__


def test_grid_candidates():
    assert [c.label() for c in grid_candidates(1, 100_001, CAPACITY)] == ["grid384x256", "grid98x1024"]
    assert [c.label() for c in grid_candidates(8, 30_001, CAPACITY)] == ["grid48x256", "grid16x1024"]
    assert grid_candidates(256, 276, CAPACITY) == []
    assert grid_candidates(4, 300, CAPACITY) == [LaunchConfig(256, False, tiles=2)]
    assert grid_candidates(1, 100_001, lambda threads: 0) == []


def test_grid_heuristic():
    assert grid_heuristic(1, 100_001, CAPACITY) == LaunchConfig(1024, False, tiles=25)
    assert grid_heuristic(8, 30_001, CAPACITY) == LaunchConfig(1024, False, tiles=8)
    assert grid_heuristic(8, 8_000, CAPACITY) is None
    assert grid_heuristic(128, 100_001, CAPACITY) is None


def test_grid_label_round_trip():
    assert LaunchConfig.parse("grid16x1024") == LaunchConfig(1024, False, tiles=16)
    assert LaunchConfig(1024, False, tiles=16).label() == "grid16x1024"
    with pytest.raises(ValueError, match="launch"):
        LaunchConfig.parse("grid1x256")


class CostedExt:
    """Wraps the emulation module: each timed call costs cost(threads, warp_groups, tiles)."""

    def __init__(self, real, cost):
        self.real, self.cost, self.last = real, cost, None

    def __getattr__(self, name):
        return getattr(self.real, name)

    def _record(self, threads, warp, tiles):
        self.last = (threads, warp, tiles)

    def value_v2(self, *args, **kwargs):
        self._record(args[6], args[7], 1)
        return self.real.value_v2(*args, **kwargs)

    def layer_v2(self, *args, **kwargs):
        self._record(args[3], args[4], 1)
        return self.real.layer_v2(*args, **kwargs)

    def vjp_v2(self, *args, **kwargs):
        self._record(args[7], args[8], 1)
        return self.real.vjp_v2(*args, **kwargs)

    def value_v3(self, *args, **kwargs):
        self._record(args[6], False, args[7])
        return self.real.value_v3(*args, **kwargs)

    def layer_v3(self, *args, **kwargs):
        self._record(args[2], False, args[3])
        return self.real.layer_v3(*args, **kwargs)

    def vjp_v3(self, *args, **kwargs):
        self._record(args[5], False, args[6])
        return self.real.vjp_v3(*args, **kwargs)


def costed_v3(grid_cost):
    def cost(threads, warp, tiles):
        if tiles > 1:
            return grid_cost
        return {(2, True): 1.0, (2, False): 1.2, (4, False): 1.1}[(threads, warp)]

    holder = {}

    def timer(fn):
        fn()
        return cost(*holder["ext"].last)

    backend = get_backend("cuda_v3_emu", timer=timer, grid_capacity=8)
    holder["ext"] = backend._ext = CostedExt(backend._ext, cost)
    return backend


@pytest.mark.parametrize("grid_cost,expected", [(0.95, "warp2"), (0.85, "grid8x2")])
def test_v3_keeps_the_v2_decision_unless_grid_wins_by_margin(grid_cost, expected):
    backend = costed_v3(grid_cost)
    p = make_large_capacity(1, 6, 199, seed=1)
    backend.warm_up(backend.prepare(p), "shannon", GAMMA)
    _run(backend, p)
    for op in ("value", "layer", "vjp"):
        assert backend.describe(op).startswith(expected)


def test_v3_reuses_the_v2_decision_without_retiming():
    timed = []

    def timer(fn):
        fn()
        timed.append(1)
        return float(len(timed))

    p = make_knapsack(4, 6, seed=8)
    v2 = get_backend("cuda_v2_emu", timer=timer)
    v2.warm_up(v2.prepare(p), "gini", GAMMA)
    after_v2 = len(timed)
    v3 = get_backend("cuda_v3_emu", timer=timer, grid_capacity=1)  # 1 // 4 = 0 tiles: no grid candidate
    v3.warm_up(v3.prepare(p), "gini", GAMMA)
    assert len(timed) == after_v2
    _run(v2, p, "gini")
    _run(v3, p, "gini")
    for op in ("value", "layer", "vjp"):
        assert v3.describe(op) == v2.describe(op)


def test_v3_forced_grid_beyond_capacity_raises():
    backend = get_backend("cuda_v3_emu", launch="grid9x2", grid_capacity=8)
    with pytest.raises(ValueError, match="capacity"):
        _run(backend, make_large_capacity(1, 6, 199, seed=1))


def test_v3_forced_grid_matches_official():
    p = make_large_capacity(2, 8, 199, seed=2)
    ref = get_backend("numba_opt", dtype="float64")
    want = _run(ref, p)
    backend = get_backend("cuda_v3_emu", launch="grid4x2", grid_capacity=8)
    got = _run(backend, p)
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-9, atol=1e-9 * max(1.0, float(np.abs(w).max())))
    assert backend.describe("vjp") == "grid4x2 rows=global"


@pytest.mark.parametrize("make,label", [
    (lambda: make_large_capacity(1, 6, 199, seed=1), "grid7x2"),
    (lambda: make_knapsack(1, 10, seed=2), "warp2"),
])  # fmt: skip
def test_v3_heuristic_uses_grid_only_for_wide_rows(make, label):
    backend = get_backend("cuda_v3_emu", launch="heuristic", grid_capacity=8, grid_min_width=64,
                          timer=lambda fn: pytest.fail("tuned"))  # fmt: skip
    p = make()
    _run(backend, p)
    assert backend.describe("value").startswith(label)


def test_v2_rejects_grid_launches():
    with pytest.raises(ValueError, match="cuda_v3"):
        get_backend("cuda_v2_emu", launch="grid2x2")


@pytest.mark.parametrize("launch", ["grid2x48", "grid4x2048", "grid1x256", "warp64"])
def test_cuda_v3_rejects_impossible_launches(launch):
    with pytest.raises(ValueError, match="launch"):
        get_backend("cuda_v3", device="cuda", launch=launch)


@pytest.mark.parametrize("launch", ["auto", "heuristic", "grid16x1024", "grid2x256", "warp32", "block128"])
def test_cuda_v3_accepts_valid_launches(launch):
    try:
        get_backend("cuda_v3", device="cuda", launch=launch)
    except BackendUnavailable:
        pass  # no GPU here: the launch itself was accepted


def test_v3_resolves_the_launch_once_per_op():
    """Where cuda_v3 runs the cuda_v2 launch, it must not pay for choosing the launch twice."""
    backend = get_backend("cuda_v3_emu", grid_capacity=1, timer=lambda fn: (fn(), 1.0)[1])
    p = make_knapsack(4, 6, seed=8)
    backend.warm_up(backend.prepare(p), "shannon", GAMMA)
    calls = []
    original = backend._launch_config
    backend._launch_config = lambda family, *args: calls.append(family) or original(family, *args)
    _run(backend, p)
    assert calls == ["value", "layer", "vjp"]


def test_unhashable_timer_is_accepted():
    """Any callable works as a timer, also one that cannot be hashed (e.g. a dataclass with __call__)."""
    import dataclasses

    @dataclasses.dataclass
    class Timer:
        calls: int = 0

        def __call__(self, fn):
            fn()
            self.calls += 1
            return float(self.calls)

    timer = Timer()
    backend = get_backend("cuda_v2_emu", timer=timer)
    _run(backend, make_knapsack(3, 6, seed=1))
    assert timer.calls > 0
