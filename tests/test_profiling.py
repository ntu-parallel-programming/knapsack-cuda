"""Tests of the Nsight Compute profiling driver (CPU only: the child runs on the kernel emulator)."""

from __future__ import annotations

import json

from knapsack_cuda.bench import profile_one


def test_run_profiled_step_brackets_one_step(monkeypatch):
    events = []
    real_get_backend = profile_one.get_backend

    def counting_get_backend(*args, **kwargs):
        backend = real_get_backend(*args, **kwargs)
        step = backend.step

        def counted(*a, **k):
            events.append("step")
            return step(*a, **k)

        backend.step = counted
        return backend

    monkeypatch.setattr(profile_one, "get_backend", counting_get_backend)
    result = profile_one.run_profiled_step(
        "cuda_v1_emu", "float64", "knapsack", 2, 5, 13, device="cpu",
        start=lambda: events.append("start"), stop=lambda: events.append("stop"),
    )  # fmt: skip
    assert events == ["step", "step", "start", "step", "stop"]
    assert set(result) == {"value", "layer", "vjp"}


def test_profile_one_main_prints_json(capsys):
    code = profile_one.main(
        ["--backend", "cuda_v1_emu", "--device", "cpu", "--dtype", "float32", "--constraint", "knapsack",
         "--batch", "2", "--n", "5", "--capacity", "13", "--no-profiler"]
    )  # fmt: skip
    assert code == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(profile_one.PREFIX)]
    assert len(lines) == 1
    assert set(json.loads(lines[0][len(profile_one.PREFIX) :])) == {"value", "layer", "vjp"}
