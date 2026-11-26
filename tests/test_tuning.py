"""Launch-configuration autotuner of cuda_v2 (L3)."""

from __future__ import annotations

import numpy as np
import pytest

from knapsack_cuda.backends import get_backend
from knapsack_cuda.backends._tuning import LaunchConfig, LaunchTuner, cuda_candidates, probe_rows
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
