"""Launch-configuration autotuner of cuda_v2 (L3)."""

from __future__ import annotations

import numpy as np
import pytest

from knapsack_cuda.backends import get_backend
from knapsack_cuda.backends import BackendUnavailable
from knapsack_cuda.backends._tuning import LaunchConfig, LaunchTuner, cuda_candidates, heuristic_config, probe_rows
from knapsack_cuda.problems import make_knapsack, make_topk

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
