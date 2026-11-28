"""End-to-end tests of the benchmark harness (CPU only, tiny grids)."""

from __future__ import annotations

import csv
import json

import pytest

from knapsack_cuda.bench import cli
from knapsack_cuda.bench.env import device_tag
from knapsack_cuda.bench.runner import CSV_COLUMNS, run_cases
from knapsack_cuda.bench.suites import Case, Variant, build_suite
from knapsack_cuda.problems import case_seed, knapsack_capacity

FAST = ["--min-total-seconds", "0", "--single-process"]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    code = cli.main(["--suite", "quick", "--device", "cpu", "--out", str(out), "--tag", "t", *FAST])
    return code, out / "t"


def test_quick_suite_end_to_end(quick_run):
    code, out_dir = quick_run
    assert code == 0
    with open(out_dir / "quick.csv", newline="") as f:
        header = next(csv.reader(f))
    assert header == CSV_COLUMNS
    rows = read_rows(out_dir / "quick.csv")
    assert len(rows) == len(build_suite("quick", gpu_device="cpu", max_threads=_max_threads()))
    assert {r["status"] for r in rows} == {"ok"}
    assert {r["op"] for r in rows} == {"value", "layer", "sample", "vjp", "step"}
    for r in rows:
        assert float(r["median_ms"]) > 0
        if r["op"] in ("value", "layer", "vjp", "step"):
            assert float(r[_err_column(r["op"])]) < 1e-3
    env = json.loads((out_dir / "env.json").read_text())
    for key in ("git_commit", "is_wsl", "packages", "cpu_logical_cores", "numba_num_threads", "runs"):
        assert key in env
    assert "hostname" not in env
    assert {r["run_id"] for r in rows} == {env["runs"][-1]["run_id"]}


def _err_column(op):
    return {"value": "max_abs_err_value", "layer": "max_abs_err_y", "vjp": "max_abs_err_vjp", "step": "max_abs_err_vjp"}[op]


def _max_threads():
    import numba

    return numba.config.NUMBA_NUM_THREADS


def test_resume_skips_existing_rows(quick_run):
    _, out_dir = quick_run
    before = read_rows(out_dir / "quick.csv")
    code = cli.main(
        ["--suite", "quick", "--device", "cpu", "--out", str(out_dir.parent), "--tag", "t", "--resume", *FAST]
    )
    assert code == 0
    assert len(read_rows(out_dir / "quick.csv")) == len(before)
    env = json.loads((out_dir / "env.json").read_text())
    assert len(env["runs"]) == 2


def small_cases(op="value", sizes=((1, 10), (4, 10), (4, 20)), variant=None):
    variant = variant or Variant("numba_opt", "cpu", "float64", 1)
    cases = []
    for batch, n in sizes:
        capacity = knapsack_capacity(n)
        cases.append(
            Case("test", variant, "knapsack", "shannon", op, batch, n, capacity, 0, case_seed("knapsack", batch, n, capacity))
        )
    return cases


def test_resume_tolerates_truncated_csv(tmp_path):
    out = tmp_path / "x.csv"
    cases = small_cases()
    run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r1", log=lambda *_: None)
    text = out.read_text()
    out.write_text(text[: len(text) - 15])  # cut the last row mid-line
    run_cases(cases, out, resume=True, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r2", log=lambda *_: None)
    rows = read_rows(out)
    keys = [(r["batch"], r["n"], r["op"]) for r in rows]
    assert len(rows) == len(cases)
    assert len(set(keys)) == len(keys)
    assert all(len(r) == len(CSV_COLUMNS) and None not in r.values() for r in rows)


def test_oom_predicted(tmp_path):
    out = tmp_path / "x.csv"
    run_cases(small_cases(), out, resume=False, max_call_s=60, mem_fraction=1e-12, min_total_s=0.0, run_id="r", log=lambda *_: None)
    assert {r["status"] for r in read_rows(out)} == {"oom_predicted"}


def test_series_skip_after_timeout(tmp_path):
    out = tmp_path / "x.csv"
    run_cases(small_cases(), out, resume=False, max_call_s=1e-9, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    assert [r["status"] for r in read_rows(out)] == ["timeout_single", "skipped_time", "skipped_time"]


def test_dependent_ops_skipped_after_upstream_timeout(tmp_path):
    out = tmp_path / "x.csv"
    variant = Variant("numba_opt", "cpu", "float64", 1)
    cases = [c for op in ("value", "layer", "vjp") for c in small_cases(op, sizes=((1, 10),), variant=variant)]
    run_cases(cases, out, resume=False, max_call_s=1e-9, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    statuses = {r["op"]: r["status"] for r in read_rows(out)}
    assert statuses == {"value": "timeout_single", "layer": "skipped_time", "vjp": "skipped_time"}


def test_unavailable_variant_is_reported(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    out = tmp_path / "x.csv"
    cases = small_cases(sizes=((1, 10),), variant=Variant("torch_naive", "cuda", "float32", None))
    cases += small_cases(sizes=((1, 10),))
    run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    rows = read_rows(out)
    assert [r["status"] for r in rows] == ["unavailable", "ok"]
    assert "CUDA" in rows[0]["error"]


def test_build_suite_grids():
    cases = build_suite("a", gpu_device="cuda", max_threads=20)
    official = [c for c in cases if c.variant.backend == "numba_ref"]
    others = [c for c in cases if c.variant.backend != "numba_ref"]
    assert {c.batch for c in others} == {1, 32, 256, 1024, 4096}
    assert {c.n for c in others} == {10, 25, 50, 100, 250, 500, 1000}
    assert {c.batch for c in official} == {1, 32, 256}
    assert {c.n for c in official} == {10, 25, 50, 100, 250}
    assert {c.variant.threads for c in official} == {1, 20}
    assert {c.regularizer for c in cases} == {"shannon", "gini", "tsallis"}
    assert {c.constraint for c in cases} == {"knapsack", "topk"}
    assert {c.num_samples for c in cases if c.op == "sample"} == {1, 16}
    assert {(c.variant.device, c.variant.dtype) for c in cases if c.variant.backend == "torch_naive"} == {
        ("cuda", "float32"),
        ("cuda", "float64"),
    }
    assert len({c.key() for c in cases}) == len(cases)

    b = build_suite("b", gpu_device="cuda", max_threads=20)
    assert {c.capacity for c in b} == {1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000}
    assert {c.batch for c in b} == {1, 8} and {c.n for c in b} == {100, 1000}

    cuda_variants = {(c.variant.backend, c.variant.dtype) for c in cases if c.variant.backend == "cuda_v1"}
    assert cuda_variants == {("cuda_v1", "float32"), ("cuda_v1", "float64")}
    assert {c.variant.device for c in cases if c.variant.backend == "cuda_v1"} == {"cuda"}
    assert any(c.variant.backend == "cuda_v1" for c in build_suite("b", gpu_device="cuda", max_threads=20))
    assert any(c.variant.backend == "cuda_v1" for c in build_suite("quick", gpu_device="cuda", max_threads=20))
    for name in ("quick", "a", "b"):
        assert not any(c.variant.backend == "cuda_v1" for c in build_suite(name, gpu_device="cpu", max_threads=20))

    scaling = build_suite("cpu_scaling", gpu_device="cuda", max_threads=4)
    assert {c.variant.threads for c in scaling} == {1, 2, 4}
    assert len({c.key() for c in scaling}) == len(scaling)


def test_device_tag():
    assert device_tag({"gpu_name": "NVIDIA GeForce RTX 4090"}) == "rtx4090"
    assert device_tag({"gpu_name": "NVIDIA H100 80GB HBM3"}) == "h10080gbhbm3"
    assert device_tag({"gpu_name": None}).startswith("cpu-")


# ----------------------------------------------------------------------------
# Regression tests from the final review
# ----------------------------------------------------------------------------


class _WrappedBackend:
    """Delegates to a real backend; individual ops can be overridden."""

    def __init__(self, inner, **overrides):
        self._inner = inner
        for name, fn in overrides.items():
            setattr(self, name, fn)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _patch_backend(monkeypatch, factory):
    from knapsack_cuda.bench import runner

    real = runner.get_backend

    def fake(name, **kwargs):
        # Only the variant under test (1 thread); the accuracy reference uses all threads.
        backend = real(name, **kwargs)
        return factory(backend) if kwargs.get("threads") == 1 else backend

    monkeypatch.setattr(runner, "get_backend", fake)


def test_multiline_errors_do_not_corrupt_resume(tmp_path, monkeypatch):
    def factory(inner):
        def vjp(state, z):
            raise RuntimeError("CUDA error: an illegal memory access\nCUDA kernel errors might be\nreported asynchronously")

        return _WrappedBackend(inner, vjp=vjp)

    _patch_backend(monkeypatch, factory)
    out = tmp_path / "x.csv"
    variant = Variant("numba_opt", "cpu", "float64", 1)
    cases = [c for op in ("value", "vjp", "step") for c in small_cases(op, sizes=((1, 10), (4, 10)), variant=variant)]
    kwargs = dict(max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    run_cases(cases, out, resume=False, **kwargs)
    for _ in range(3):
        run_cases(cases, out, resume=True, **kwargs)
    rows = read_rows(out)
    assert len(rows) == len(cases)
    assert all(len(r) == len(CSV_COLUMNS) and None not in r.values() for r in rows)
    errors = [r for r in rows if r["status"] == "error"]
    assert len(errors) == 2 and all("\n" not in r["error"] for r in errors)
    import pandas as pd

    assert len(pd.read_csv(out)) == len(cases)


def test_failed_op_releases_upstream_state(tmp_path, monkeypatch):
    import gc
    import weakref

    live = []  # weak references to every DP state the backend produced

    def factory(inner):
        def value(inputs, regularizer, gamma):
            gc.collect()
            assert all(ref() is None for ref in live), "a stale DP state is still alive while recomputing"
            state = inner.value(inputs, regularizer, gamma)
            live.append(weakref.ref(state))
            return state

        def layer(state):
            raise MemoryError("simulated out of memory")

        return _WrappedBackend(inner, value=value, layer=layer)

    _patch_backend(monkeypatch, factory)
    out = tmp_path / "x.csv"
    variant = Variant("numba_opt", "cpu", "float64", 1)
    cases = [c for op in ("value", "layer", "sample") for c in small_cases(op, sizes=((1, 10),), variant=variant)]
    run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    statuses = {r["op"]: r["status"] for r in read_rows(out)}
    assert statuses == {"value": "ok", "layer": "oom", "sample": "ok"}


def test_backend_filter_without_resume_keeps_other_backends(tmp_path):
    common = ["--suite", "quick", "--device", "cpu", "--out", str(tmp_path), "--tag", "t", *FAST]
    assert cli.main([*common, "--backends", "numba_opt"]) == 0
    first = read_rows(tmp_path / "t" / "quick.csv")
    assert cli.main([*common, "--backends", "numba_ref"]) == 0
    rows = read_rows(tmp_path / "t" / "quick.csv")
    assert {r["backend"] for r in rows} == {"numba_opt", "numba_ref"}
    assert sum(r["backend"] == "numba_opt" for r in rows) == len(first)
    env = json.loads((tmp_path / "t" / "env.json").read_text())
    assert len(env["runs"]) == 2


def test_retry_reruns_rows_with_given_statuses(tmp_path):
    out = tmp_path / "x.csv"
    cases = small_cases()
    kwargs = dict(max_call_s=60, min_total_s=0.0, run_id="r", log=lambda *_: None)
    run_cases(cases, out, resume=False, mem_fraction=1e-12, **kwargs)
    assert {r["status"] for r in read_rows(out)} == {"oom_predicted"}
    run_cases(cases, out, resume=True, mem_fraction=0.8, **kwargs)
    assert {r["status"] for r in read_rows(out)} == {"oom_predicted"}
    run_cases(cases, out, resume=True, retry={"oom_predicted"}, mem_fraction=0.8, **kwargs)
    rows = read_rows(out)
    assert len(rows) == len(cases) and {r["status"] for r in rows} == {"ok"}


def test_cli_rejects_unknown_retry_status(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--suite", "quick", "--out", str(tmp_path), "--resume", "--retry", "bogus"])


def test_auto_device_fails_fast_when_gpu_present_but_cuda_unavailable(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from knapsack_cuda.bench import cli as cli_module

    monkeypatch.setattr(cli_module.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code = cli.main(["--suite", "quick", "--device", "auto", "--out", str(tmp_path), "--tag", "t", *FAST])
    assert code == 2
    assert not (tmp_path / "t").exists()


def test_backend_config_column_records_parallel_mode(quick_run):
    _, out_dir = quick_run
    rows = [r for r in read_rows(out_dir / "quick.csv") if r["backend"] == "numba_opt"]
    assert rows and all(r["backend_config"].startswith("parallel=") for r in rows)


def test_runner_warms_up_each_group_before_timing(tmp_path, monkeypatch):
    events = []

    def factory(inner):
        def warm_up(inputs, regularizer, gamma):
            events.append("warm_up")
            return inner.warm_up(inputs, regularizer, gamma)

        def value(inputs, regularizer, gamma):
            events.append("value")
            return inner.value(inputs, regularizer, gamma)

        return _WrappedBackend(inner, warm_up=warm_up, value=value)

    _patch_backend(monkeypatch, factory)
    variant = Variant("numba_opt", "cpu", "float64", 1)
    cases = small_cases("value", sizes=((1, 10), (4, 10)), variant=variant)
    run_cases(cases, tmp_path / "x.csv", resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    assert events.count("warm_up") == 2
    assert events[0] == "warm_up" and events[events.index("warm_up", 1) - 1] == "value"


def test_resume_does_not_rewrite_a_clean_file(tmp_path):
    import time

    out = tmp_path / "x.csv"
    cases = small_cases()
    kwargs = dict(max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    run_cases(cases, out, resume=False, **kwargs)
    before = out.stat().st_mtime_ns
    time.sleep(0.02)
    run_cases(cases, out, resume=True, **kwargs)
    assert out.stat().st_mtime_ns == before


def test_repair_replaces_the_file_atomically(tmp_path, monkeypatch):
    import os

    from knapsack_cuda.bench import runner

    out = tmp_path / "x.csv"
    cases = small_cases()
    kwargs = dict(max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    run_cases(cases, out, resume=False, **kwargs)
    out.write_text(out.read_text()[:-15])
    replaced = []
    real_replace = os.replace

    def spy(src, dst):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", spy)
    run_cases(cases, out, resume=True, **kwargs)
    assert replaced and replaced[0][1] == str(out)
    assert len(read_rows(out)) == len(cases)


def test_reference_failure_keeps_the_measurement(tmp_path, monkeypatch):
    from knapsack_cuda.bench import runner

    def broken(self, *args, **kwargs):
        raise MemoryError("reference does not fit")

    monkeypatch.setattr(runner._Reference, "get", broken)
    out = tmp_path / "x.csv"
    run_cases(small_cases(sizes=((1, 10),)), out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    row = read_rows(out)[0]
    assert row["status"] == "ok" and float(row["median_ms"]) > 0 and row["max_abs_err_value"] == ""


def test_reference_is_computed_once_per_problem(tmp_path, monkeypatch):
    from knapsack_cuda.bench import runner

    computed = []
    real = runner._Reference._compute

    def counting(self, problem, regularizer, gamma, z):
        computed.append((problem.batch, problem.n, problem.constraint, regularizer))
        return real(self, problem, regularizer, gamma, z)

    monkeypatch.setattr(runner._Reference, "_compute", counting)
    cases = [c for c in build_suite("quick", gpu_device="cpu", max_threads=_max_threads()) if c.variant.backend != "torch_naive"]
    run_cases(cases, tmp_path / "x.csv", resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    assert len(computed) == len(set(computed)) == 8


def test_bad_header_is_reported_before_any_suite_runs(tmp_path):
    from knapsack_cuda.bench.runner import run

    out = tmp_path / "t"
    out.mkdir()
    (out / "suite_b.csv").write_text("suite,backend,old_column\n")
    with pytest.raises(ValueError, match="suite_b.csv"):
        run(["quick", "b"], out_root=tmp_path, tag="t", device="cpu", backends=None, resume=True,
            max_call_s=60, mem_fraction=0.8, min_total_s=0.0, log=lambda *_: None)  # fmt: skip
    assert not (out / "quick.csv").exists()


def test_retry_is_allowed_with_backend_filter(tmp_path):
    common = ["--suite", "quick", "--device", "cpu", "--out", str(tmp_path), "--tag", "t", *FAST]
    assert cli.main([*common, "--backends", "numba_opt", "--retry", "error"]) == 0


def test_cpu_only_backends_run_when_gpu_torch_is_missing(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from knapsack_cuda.bench import cli as cli_module

    monkeypatch.setattr(cli_module.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    code = cli.main(["--suite", "quick", "--device", "auto", "--backends", "numba_opt", "--out", str(tmp_path), "--tag", "t", *FAST])
    assert code == 0


def test_p_core_count_detection():
    from knapsack_cuda.bench.env import p_core_count

    assert p_core_count("Intel(R) Core(TM) Ultra 7 265K") == 8
    assert p_core_count("AMD Ryzen 9 7950X 16-Core Processor") is None
    assert p_core_count(None) is None


def _fake_children(monkeypatch, codes):
    import subprocess as sp

    from knapsack_cuda.bench import cli as cli_module

    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, codes[len(calls) - 1])

    monkeypatch.setattr(cli_module.subprocess, "run", fake_run)
    return calls


def test_default_run_uses_two_processes(tmp_path, monkeypatch):
    calls = _fake_children(monkeypatch, [0, 0])
    argv = ["--suite", "quick", "--device", "cpu", "--out", str(tmp_path), "--tag", "t"]
    assert cli.main(argv) == 0
    assert len(calls) == 2
    groups = ("numba_ref,numba_opt,torch_naive,torch_graph",
              "cuda_v1,cuda_v2_rows,cuda_v2_fused,cuda_v2,cuda_v3,cuda_v2_heuristic,cuda_v3_heuristic")  # fmt: skip
    for cmd, group in zip(calls, groups):
        assert cmd[1:3] == ["-m", "knapsack_cuda.bench.cli"]
        assert cmd[3 : 3 + len(argv)] == argv
        assert cmd[-3:] == ["--backends", group, "--single-process"]
    assert not (tmp_path / "t").exists()  # the parent itself runs nothing


def test_child_failure_is_returned(tmp_path, monkeypatch):
    calls = _fake_children(monkeypatch, [3, 0])
    assert cli.main(["--suite", "quick", "--device", "cpu", "--out", str(tmp_path)]) == 3
    assert len(calls) == 2  # our CUDA backends still run after a baseline failure


def test_context_loss_writes_the_row_and_stops(tmp_path, monkeypatch):
    from knapsack_cuda.bench import runner

    def factory(inner):
        def value(inputs, regularizer, gamma):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

        return _WrappedBackend(inner, value=value)

    _patch_backend(monkeypatch, factory)
    monkeypatch.setattr(runner, "_device_alive", lambda device: False)
    out = tmp_path / "x.csv"
    cases = small_cases(sizes=((1, 10), (4, 10)), variant=Variant("numba_opt", "cpu", "float64", 1))
    with pytest.raises(runner.CudaContextLost):
        run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    rows = read_rows(out)
    assert len(rows) == 1 and rows[0]["status"] == "error" and "illegal memory access" in rows[0]["error"]


def test_release_failure_does_not_lose_the_row(tmp_path, monkeypatch):
    from knapsack_cuda.bench import runner

    def factory(inner):
        def layer(state):
            raise RuntimeError("boom")

        return _WrappedBackend(inner, layer=layer)

    def broken_release(device):
        raise RuntimeError("CUDA error: unspecified launch failure")

    _patch_backend(monkeypatch, factory)
    monkeypatch.setattr(runner, "_release_device_memory", broken_release)
    out = tmp_path / "x.csv"
    variant = Variant("numba_opt", "cpu", "float64", 1)
    cases = [c for op in ("value", "layer") for c in small_cases(op, sizes=((1, 10),), variant=variant)]
    run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    assert [r["status"] for r in read_rows(out)] == ["ok", "error"]


def test_cuda_group_relaunches_after_context_loss(tmp_path, monkeypatch):
    from knapsack_cuda.bench.cli import EXIT_CONTEXT_LOST

    calls = _fake_children(monkeypatch, [0, EXIT_CONTEXT_LOST, EXIT_CONTEXT_LOST, 0])
    assert cli.main(["--suite", "quick", "--device", "cpu", "--out", str(tmp_path)]) == 0
    assert len(calls) == 4
    assert "--resume" not in calls[1] and all("--resume" in c for c in calls[2:])
    cuda_group = "cuda_v1,cuda_v2_rows,cuda_v2_fused,cuda_v2,cuda_v3,cuda_v2_heuristic,cuda_v3_heuristic"
    assert all(cuda_group in c for c in calls[1:])


def test_context_loss_exit_code(tmp_path, monkeypatch):
    from knapsack_cuda.bench import cli as cli_module
    from knapsack_cuda.bench import runner

    def lost(*args, **kwargs):
        raise runner.CudaContextLost("illegal memory access")

    monkeypatch.setattr(cli_module, "run", lost)
    assert cli.main(["--suite", "quick", "--device", "cpu", "--out", str(tmp_path), "--single-process"]) == cli_module.EXIT_CONTEXT_LOST


def test_relaunch_drops_retry(tmp_path, monkeypatch):
    """A relaunch must not retry (and re-run) the error row its predecessor just wrote."""
    from knapsack_cuda.bench.cli import EXIT_CONTEXT_LOST

    calls = _fake_children(monkeypatch, [0, EXIT_CONTEXT_LOST, 0])
    argv = ["--suite", "quick", "--device", "cpu", "--out", str(tmp_path), "--resume", "--retry", "error"]
    assert cli.main(argv) == 0
    assert "--retry" in calls[1]
    assert "--retry" not in calls[2] and "--resume" in calls[2]


def test_relaunch_budget_allows_many_faulting_series(tmp_path, monkeypatch):
    from knapsack_cuda.bench.cli import EXIT_CONTEXT_LOST

    codes = [0] + [EXIT_CONTEXT_LOST] * 40 + [0]
    calls = _fake_children(monkeypatch, codes)
    assert cli.main(["--suite", "quick", "--device", "cpu", "--out", str(tmp_path)]) == 0
    assert len(calls) == len(codes)


def test_resume_skips_what_depends_on_a_faulted_row(tmp_path, monkeypatch):
    """After a lost context, the resumed run must not re-trigger the fault via dependent ops or larger sizes."""
    from knapsack_cuda.bench import runner

    variant = Variant("numba_opt", "cpu", "float64", 1)
    ops = ("value", "layer", "sample", "vjp", "step")
    cases = [c for size in ((1, 10), (4, 10)) for op in ops for c in small_cases(op, sizes=(size,), variant=variant)]
    out = tmp_path / "x.csv"
    kwargs = dict(max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)

    def factory(inner):
        def value(inputs, regularizer, gamma):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

        return _WrappedBackend(inner, value=value)

    with monkeypatch.context() as m:
        _patch_backend(m, factory)
        m.setattr(runner, "_device_alive", lambda device: False)
        with pytest.raises(runner.CudaContextLost):
            run_cases(cases, out, resume=False, **kwargs)
    first = read_rows(out)
    assert len(first) == 1 and first[0]["error"].startswith("CUDA context lost")

    run_cases(cases, out, resume=True, **kwargs)  # healthy backend now
    rows = {(r["op"], r["batch"]): r["status"] for r in read_rows(out)}
    assert rows[("value", "1")] == "error"
    for op in ("layer", "sample", "vjp", "step"):
        assert rows[(op, "1")] == "skipped_fault", op
    assert rows[("value", "4")] == "skipped_fault"  # larger size of the faulted series


def test_context_loss_found_after_a_group_is_not_blamed_on_the_next(tmp_path, monkeypatch):
    from knapsack_cuda.bench import runner

    monkeypatch.setattr(runner, "_device_alive", lambda device: False)
    out = tmp_path / "x.csv"
    cases = small_cases(sizes=((1, 10), (4, 10)), variant=Variant("numba_opt", "cpu", "float64", 1))
    with pytest.raises(runner.CudaContextLost):
        run_cases(cases, out, resume=False, max_call_s=60, mem_fraction=0.8, min_total_s=0.0, run_id="r", log=lambda *_: None)
    rows = read_rows(out)
    assert [(r["batch"], r["status"]) for r in rows] == [("1", "ok")]


def test_ablation_suite_grid():
    from knapsack_cuda.backends import CUDA_BACKENDS
    from knapsack_cuda.bench.suites import ABLATION_SHAPES

    cases = build_suite("ablation", gpu_device="cuda", max_threads=4)
    assert {c.variant.backend for c in cases} == set(CUDA_BACKENDS)
    assert {c.op for c in cases} == {"value", "layer", "vjp", "step"}
    assert {c.regularizer for c in cases} == {"shannon"}
    assert {c.variant.dtype for c in cases} == {"float32", "float64"}
    assert {(c.constraint, c.batch, c.n, c.capacity) for c in cases} == set(ABLATION_SHAPES)
    assert len({c.key() for c in cases}) == len(cases)
    assert build_suite("ablation", gpu_device="cpu", max_threads=4) == []


def test_main_suites_use_main_cuda_kernels():
    from knapsack_cuda.backends import MAIN_CUDA_BACKENDS

    for name in ("quick", "a", "b"):
        cases = build_suite(name, gpu_device="cuda", max_threads=4)
        assert {c.variant.backend for c in cases if c.variant.backend.startswith("cuda")} == set(MAIN_CUDA_BACKENDS)


def test_cuda_backends_form_the_ladder():
    from knapsack_cuda.backends import BACKEND_NAMES, CUDA_BACKENDS, GPU_BACKENDS, MAIN_CUDA_BACKENDS

    assert CUDA_BACKENDS == ("cuda_v1", "cuda_v2_rows", "cuda_v2_fused", "cuda_v2", "cuda_v3")
    assert MAIN_CUDA_BACKENDS == ("cuda_v1", "cuda_v2", "cuda_v3")
    assert set(CUDA_BACKENDS) <= set(BACKEND_NAMES) and set(CUDA_BACKENDS) <= set(GPU_BACKENDS)


def test_suite_all_includes_ablation(tmp_path, monkeypatch):
    from knapsack_cuda.bench import cli as cli_module

    seen = {}
    monkeypatch.setattr(cli_module, "_run_suites", lambda args, suites, backends, retry: seen.update(suites=suites))
    assert cli.main(["--suite", "all", "--device", "cpu", "--out", str(tmp_path), "--single-process"]) == 0
    assert seen["suites"] == ["a", "b", "cpu_scaling", "ablation"]


def test_sanitizer_script_emulated():
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "check_kernels_sanitizer.py"
    result = subprocess.run([sys.executable, str(script), "--emulate"], capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "all kernels match" in result.stdout


def test_gpu_smoke_sanitizer_disables_the_caching_allocator():
    """memcheck only sees out-of-bounds accesses outside a cudaMalloc block, so PyTorch must not pool memory."""
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "scripts" / "gpu_smoke.sh").read_text()
    lines = [line for line in script.splitlines() if "--tool" in line]
    assert lines and all("PYTORCH_NO_CUDA_MEMORY_CACHING=1" in line for line in lines)


def test_sanitizer_script_reaches_gpu_only_launch_shapes():
    """The sanitizer must see warp groups with fewer than 4 groups per block and opted-in shared memory."""
    import importlib.util
    from pathlib import Path

    from knapsack_cuda.backends._cuda_build import load_emulation

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_kernels_sanitizer.py"
    spec = importlib.util.spec_from_file_location("check_kernels_sanitizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    emu = load_emulation()
    plans = []
    for make in module.PROBLEMS.values():
        p = make()
        plans += [emu.launch_plan(p.theta.shape[0], p.capacity + 1, 8, rows, 32, True, True, 101376) for rows in (2, 4)]
    assert {plan[1] for plan in plans} >= {3, 4}
    assert any(plan[2] and plan[3] > 49152 for plan in plans)
    assert ("cuda_v2", {"launch": "warp32"}) in module.GPU_CONFIGS
    assert any(name == "cuda_v3" and options.get("launch", "").startswith("grid") for name, options in module.GPU_CONFIGS)
    assert any(name == "cuda_v3_emu" and options.get("launch", "").startswith("grid")
               for name, options in module.EMULATED_CONFIGS)  # fmt: skip


def test_ablation_has_a_multi_block_shape():
    from knapsack_cuda.bench.suites import ABLATION_SHAPES

    assert ("knapsack", 1, 100, 100_000) in ABLATION_SHAPES


def test_gpu_smoke_reports_cooperative_support():
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "scripts" / "gpu_smoke.sh").read_text()
    assert "grid_capacity" in script
    assert "cuda_v3 runs as cuda_v2" in script
