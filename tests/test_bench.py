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

FAST = ["--min-total-seconds", "0"]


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

    scaling = build_suite("cpu_scaling", gpu_device="cuda", max_threads=4)
    assert {c.variant.threads for c in scaling} == {1, 2, 4}
    assert len({c.key() for c in scaling}) == len(scaling)


def test_device_tag():
    assert device_tag({"gpu_name": "NVIDIA GeForce RTX 4090"}) == "rtx4090"
    assert device_tag({"gpu_name": "NVIDIA H100 80GB HBM3"}) == "h10080gbhbm3"
    assert device_tag({"gpu_name": None}).startswith("cpu-")
