"""Follow-up experiments: CUDA graph PyTorch baseline, fixed launch rule, extra CPU thread counts, latency."""

from __future__ import annotations

import csv
from collections import Counter

import numpy as np
import pytest

from knapsack_cuda.backends import BackendUnavailable, get_backend
from knapsack_cuda.backends.torch_naive import TorchGraphBackend
from knapsack_cuda.bench import cli, runner
from knapsack_cuda.bench.latency import measure_launch_latency
from knapsack_cuda.bench.suites import REGULARIZERS, SUITE_FILES, build_suite
from knapsack_cuda.problems import make_knapsack


class FakeGraph:
    """Stands in for a CUDA graph on the CPU: captures by calling once, replays by calling again."""

    captures = 0

    def __init__(self, fn):
        FakeGraph.captures += 1
        self.fn = fn
        self.output = fn()

    def replay(self):
        self.output = self.fn()
        return self.output


@pytest.fixture
def graph_backend():
    FakeGraph.captures = 0
    return TorchGraphBackend(device="cpu", dtype="float64", graph_factory=FakeGraph)


def _inputs(backend, seed=0):
    problem = make_knapsack(batch=3, n=7, seed=seed)
    z = backend.to_device(np.random.default_rng(seed).standard_normal((3, 7)))
    return backend.prepare(problem), z


def test_torch_graph_matches_eager_and_captures_once(graph_backend):
    eager = get_backend("torch_naive", device="cpu", dtype="float64")
    inputs, z = _inputs(graph_backend)
    first = graph_backend.to_numpy(graph_backend.step(inputs, z, "gini", 5.0)).copy()
    second = graph_backend.to_numpy(graph_backend.step(inputs, z, "gini", 5.0))
    want = eager.to_numpy(eager.step(inputs, z, "gini", 5.0))
    np.testing.assert_allclose(first, want, rtol=0, atol=1e-12)
    np.testing.assert_allclose(second, want, rtol=0, atol=1e-12)
    assert FakeGraph.captures == 1
    assert graph_backend.describe("step") == "cuda_graph"


def test_torch_graph_recaptures_for_new_inputs_and_releases(graph_backend):
    inputs, z = _inputs(graph_backend)
    graph_backend.step(inputs, z, "shannon", 5.0)
    other, z2 = _inputs(graph_backend, seed=1)
    graph_backend.step(other, z2, "shannon", 5.0)
    graph_backend.step(other, z2, "tsallis", 5.0)  # a different regularizer is a different graph
    assert FakeGraph.captures == 3
    graph_backend.release()
    assert graph_backend._cached is None
    graph_backend.step(other, z2, "tsallis", 5.0)
    assert FakeGraph.captures == 4


def test_torch_graph_needs_cuda():
    with pytest.raises(BackendUnavailable, match="CUDA graphs"):
        get_backend("torch_graph", device="cpu", dtype="float32")


@pytest.mark.parametrize("name", ["cuda_v2_heuristic", "cuda_v3_heuristic"])
def test_heuristic_names_use_the_fixed_launch_rule(name, monkeypatch):
    import knapsack_cuda.backends as registry

    seen = {}
    real = registry.get_backend

    def spy(backend, **kwargs):
        if backend in ("cuda_v2", "cuda_v3"):
            seen.update(backend=backend, **kwargs)
            return "built"
        return real(backend, **kwargs)

    monkeypatch.setattr(registry, "get_backend", spy)
    assert real(name, device="cuda", dtype="float32") == "built"
    assert seen == {"backend": name.removesuffix("_heuristic"), "device": "cuda", "dtype": "float32",
                    "threads": None, "launch": "heuristic"}  # fmt: skip


def test_followup_suite_cases():
    cases = build_suite("followup", gpu_device="cuda", max_threads=20)
    assert {c.op for c in cases} == {"step"}
    assert {c.suite for c in cases} == {"followup_a", "followup_b"}
    variants = Counter((c.variant.backend, c.variant.dtype, c.variant.threads) for c in cases if c.suite == "followup_a")
    per_variant = 2 * len(REGULARIZERS) * 5 * 7  # constraints x regularizers x batches x items
    assert variants == {
        **{("numba_opt", "float32", t): per_variant for t in (1, 8, 12)},
        **{("numba_opt", "float64", t): per_variant for t in (8, 12)},
        **{(b, d, None): per_variant for b in ("torch_graph", "cuda_v2_heuristic", "cuda_v3_heuristic")
           for d in ("float32", "float64")},
    }  # fmt: skip
    assert {c.constraint for c in cases if c.suite == "followup_b"} == {"knapsack"}
    assert SUITE_FILES["followup"] == "followup.csv"


def test_followup_suite_without_gpu_or_many_threads():
    cases = build_suite("followup", gpu_device="cpu", max_threads=8)
    assert {(c.variant.backend, c.variant.dtype, c.variant.threads) for c in cases} == {("numba_opt", "float32", 1)}


def test_isolated_run_includes_the_extra_backends(monkeypatch):
    commands = []

    class Done:
        returncode = 0

    monkeypatch.setattr(cli.subprocess, "run", lambda cmd: commands.append(cmd) or Done())
    assert cli._run_isolated(["--suite", "followup"]) == 0
    groups = [cmd[cmd.index("--backends") + 1].split(",") for cmd in commands]
    assert "torch_graph" in groups[0] and "numba_opt" in groups[0]
    assert {"cuda_v2_heuristic", "cuda_v3_heuristic", "cuda_v3"} <= set(groups[1])


def test_runner_releases_backends_after_each_shape(tmp_path, monkeypatch):
    released = []

    class Releasing(TorchGraphBackend):
        def release(self):
            released.append(self._cached is not None)  # True when a captured graph is dropped
            super().release()

    real = runner.get_backend

    def fake_get_backend(name, **kwargs):
        if name == "torch_graph":
            return Releasing(device="cpu", dtype=kwargs["dtype"], graph_factory=FakeGraph)
        return real(name, **kwargs)

    monkeypatch.setattr(runner, "get_backend", fake_get_backend)
    cases = [c for c in build_suite("followup", gpu_device="cuda", max_threads=20)
             if c.variant.backend == "torch_graph" and c.variant.dtype == "float64" and c.batch == 1
             and c.n in (10, 25) and c.regularizer == "shannon" and c.suite == "followup_a"]  # fmt: skip
    cases = [c.__class__(**{**c.__dict__, "variant": c.variant.__class__("torch_graph", "cpu", "float64", None)})
             for c in cases]  # fmt: skip
    out = tmp_path / "followup.csv"
    runner.run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r",
                     log=lambda *_: None)  # fmt: skip
    rows = list(csv.DictReader(open(out, newline="")))
    assert len(rows) == len(cases) == 4
    assert {r["status"] for r in rows} == {"ok"}
    assert {r["backend_config"] for r in rows} == {"cuda_graph"}
    # One graph per shape, each dropped by the runner when its shape is done (and none left behind).
    assert sum(released) == len({(c.constraint, c.batch, c.n) for c in cases})


def test_latency_without_gpu_reports_unavailable(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert measure_launch_latency() == {"available": False, "reason": "no CUDA device"}


def test_measure_latency_script_exits_without_gpu(tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = Path(__file__).resolve().parents[1] / "scripts" / "measure_latency.py"
    spec = importlib.util.spec_from_file_location("measure_latency", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--out", str(tmp_path)]) == 1
    assert "no CUDA device" in capsys.readouterr().err
    assert not list(tmp_path.rglob("latency.json"))


def test_release_failure_does_not_escape_the_runner(tmp_path, monkeypatch):
    """A release that raises (as on a broken CUDA context) must not replace the error of the group."""

    class Broken(TorchGraphBackend):
        def step(self, *args, **kwargs):
            raise RuntimeError("step failed")

        def release(self):
            raise RuntimeError("release failed")

    monkeypatch.setattr(runner, "get_backend", lambda name, **kw: Broken(device="cpu", dtype=kw["dtype"],
                                                                         graph_factory=FakeGraph))  # fmt: skip
    case = next(c for c in build_suite("followup", gpu_device="cuda", max_threads=20)
                if c.variant.backend == "torch_graph" and c.batch == 1 and c.n == 10)  # fmt: skip
    case = case.__class__(**{**case.__dict__, "variant": case.variant.__class__("torch_graph", "cpu", "float64", None)})
    out = tmp_path / "followup.csv"
    runner.run_cases([case], out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r",
                     log=lambda *_: None)  # fmt: skip
    rows = list(csv.DictReader(open(out, newline="")))
    assert [r["status"] for r in rows] == ["error"]
    assert "step failed" in rows[0]["error"]


def test_new_capture_starts_after_the_old_graph_is_gone(graph_backend):
    import weakref

    inputs, z = _inputs(graph_backend)
    graph_backend.step(inputs, z, "shannon", 5.0)
    old = weakref.ref(graph_backend._cached[5])
    alive_during_capture = []

    def factory(fn):
        alive_during_capture.append(old() is not None)
        return FakeGraph(fn)

    graph_backend._graph_factory = factory
    other, z2 = _inputs(graph_backend, seed=1)
    graph_backend.step(other, z2, "shannon", 5.0)
    assert alive_during_capture == [False]


def test_load_results_adds_the_base_suite(tmp_path):
    from knapsack_cuda.analysis.load import load_results
    from knapsack_cuda.bench.runner import CSV_COLUMNS

    out = tmp_path / "gpu"
    out.mkdir()
    (out / "env.json").write_text("{}")
    for name, suite in (("suite_a.csv", "a"), ("followup.csv", "followup_a")):
        with open(out / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerow({c: "" for c in CSV_COLUMNS} | {"suite": suite, "backend": "numba_opt", "device": "cpu",
                             "dtype": "float32", "threads": "1", "status": "ok", "median_ms": "1"})  # fmt: skip
    df, _ = load_results(tmp_path)
    assert sorted(zip(df["suite"], df["base_suite"])) == [("a", "a"), ("followup_a", "a")]
