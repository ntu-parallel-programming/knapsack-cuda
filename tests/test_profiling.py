"""Tests of the Nsight Compute profiling driver (CPU only: the child runs on the kernel emulator)."""

from __future__ import annotations

import csv
import importlib.util
import json
import stat
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from knapsack_cuda.analysis.load import load_profile, profile_summary
from knapsack_cuda.backends import get_backend
from knapsack_cuda.bench import profile_one, profiling
from knapsack_cuda.bench.suites import ABLATION_SHAPES
from knapsack_cuda.problems import make_knapsack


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


# -- ncu output parsing and the orchestrator ---------------------------------------------------

_IDS = '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC"'
_METRICS = ",".join(f'"{m}"' for m in profiling.PROFILE_METRICS)
_UNITS = ",".join('""' for _ in range(11)) + "," + ",".join(f'"{u}"' for u in ["x"] * len(profiling.PROFILE_METRICS))


def _values(time_ns: str, read: str, write: str, pct: str) -> str:
    by_name = {
        "gpu__time_duration.sum": time_ns, "dram__bytes_read.sum": read, "dram__bytes_write.sum": write,
        "dram__throughput.avg.pct_of_peak_sustained_elapsed": pct,
    }  # fmt: skip
    return ",".join(f'"{by_name.get(m, "1")}"' for m in profiling.PROFILE_METRICS)


def _kernel_row(launch_id: int, name: str, values: str) -> str:
    return f'"{launch_id}","4242","python3.12","host","{name}","1","7","(256, 1, 1)","(128, 1, 1)","0","8.9",{values}'


CANNED = "\n".join(
    [
        f"{_IDS},{_METRICS}",
        _UNITS,
        _kernel_row(0, "void value_v2_kernel<float, (int)1>(Params)", _values("1,000,000", "1,234,567", "2,048", "10")),
        _kernel_row(1, "void layer_v2_kernel<float>(Params)", _values("3,000,000", "n/a", "4,096", "50")),
        _kernel_row(2, "void vdot_v2_kernel<float>(Params)", _values("2,000,000", "512", "256", "30")),
    ]
)


def test_parse_ncu_raw_csv_units_row_and_separators():
    frame = profiling.parse_ncu_raw_csv(CANNED)
    assert list(frame["launch_id"]) == [0, 1, 2]
    assert frame["kernel"][0] == "void value_v2_kernel<float, (int)1>(Params)"
    assert frame["gpu__time_duration.sum"][0] == 1_000_000.0
    assert frame["dram__bytes_read.sum"][0] == 1_234_567.0
    assert frame["dram__bytes_read.sum"].isna()[1]
    assert frame["block_size"][0] == "(256, 1, 1)"


def test_parse_ncu_raw_csv_without_units_row_and_with_tool_messages():
    lines = CANNED.splitlines()
    text = "\n".join(["==PROF== Disconnected from process 4242", lines[0], *lines[2:]])
    frame = profiling.parse_ncu_raw_csv(text)
    assert len(frame) == 3
    assert frame["dram__bytes_write.sum"][1] == 4096.0


def test_parse_ncu_raw_csv_empty():
    assert profiling.parse_ncu_raw_csv("==WARNING== No kernels were profiled.\n").empty


def test_profile_configs_cover_ablation():
    configs = profiling.profile_configs()
    assert len(configs) == len(ABLATION_SHAPES) * 2 * 5
    shapes = {(c.constraint, c.batch, c.n, c.capacity) for c in configs}
    assert shapes == set(ABLATION_SHAPES)
    for shape in ABLATION_SHAPES:
        sub = [c for c in configs if (c.constraint, c.batch, c.n, c.capacity) == shape]
        assert {(c.backend, c.dtype) for c in sub} == {
            (b, d) for b in ("cuda_v1", "cuda_v2_rows", "cuda_v2_fused", "cuda_v2", "cuda_v3")
            for d in ("float32", "float64")
        }  # fmt: skip


FAKE_NCU = """\
import os, pathlib, sys
args = sys.argv[1:]
mode = os.environ.get("FAKE_NCU_MODE", "ok")
if "--version" in args:
    print("NVIDIA (R) Nsight Compute Command Line Profiler")
    print("Version 2024.3.2.0 (build 34861637) (public-release)")
    sys.exit(0)
if "--import" in args:
    print(pathlib.Path(os.environ["FAKE_NCU_CSV"]).read_text())
    sys.exit(0)
backend = args[args.index("--backend") + 1]
pinned = args[args.index("--launches") + 1] if "--launches" in args else ""
with open(os.environ["FAKE_NCU_LOG"], "a") as log:
    log.write(backend + " " + pinned + "\\n")
if mode == "hang":
    import subprocess, time
    child = subprocess.Popen(["sleep", "60"])
    pathlib.Path(os.environ["FAKE_NCU_PID"]).write_text(str(child.pid))
    time.sleep(60)
if mode == "perm":
    print("==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters.")
    sys.exit(1)
if mode.startswith("fail:") and backend == mode.split(":", 1)[1]:
    print("==ERROR== The application returned an error code (1).")
    sys.exit(1)
pathlib.Path(args[args.index("-o") + 1]).write_text("report")
launches = {"value": "block256 rows=shared", "layer": "block256 rows=shared", "vjp": "warp32 groups=4 rows=shared"}
if pinned and mode != "ignore-pins":
    launches = {f: label + " rows=shared" for f, label in (item.split("=") for item in pinned.split(","))}
if "--json-out" in args:
    import json
    pathlib.Path(args[args.index("--json-out") + 1]).write_text(json.dumps(launches))
if mode == "errline":
    print("==ERROR== Failed to profile kernel 'vdot_v2_kernel' in process 4242")
"""


@pytest.fixture
def fake_ncu(tmp_path, monkeypatch):
    script = tmp_path / "fake_ncu"
    script.write_text(f"#!{sys.executable}\n{FAKE_NCU}")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    canned = tmp_path / "canned.csv"
    canned.write_text(CANNED)
    log = tmp_path / "ncu.log"
    monkeypatch.setenv("FAKE_NCU_CSV", str(canned))
    monkeypatch.setenv("FAKE_NCU_LOG", str(log))
    return script, log


TWO = [
    profiling.ProfileConfig("cuda_v1", "float32", "knapsack", 256, 100, 275),
    profiling.ProfileConfig("cuda_v2", "float32", "knapsack", 256, 100, 275),
]


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_run_profiling_with_fake_ncu(tmp_path, fake_ncu):
    script, _ = fake_ncu
    counts = profiling.run_profiling(tmp_path / "out", ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"ok": 2}
    rows = _rows(tmp_path / "out" / "profile.csv")
    assert len(rows) == 6  # three kernels per configuration
    assert {r["status"] for r in rows} == {"ok"}
    assert (
        rows[0]["backend_config"]
        == "value: block256 rows=shared | layer: block256 rows=shared | vjp: warp32 groups=4 rows=shared"
    )
    assert float(rows[0]["gpu__time_duration.sum"]) == 1_000_000.0
    assert rows[0]["ncu_version"] == "2024.3.2.0"
    assert [r["launch_source"] for r in rows[::3]] == ["fixed", "tuned"]  # no ablation.csv to pin from
    env = json.loads((tmp_path / "out" / "profile_env.json").read_text())
    assert env["ncu_version"] == "2024.3.2.0"
    assert env["metrics"] == list(profiling.PROFILE_METRICS)


def test_run_profiling_records_error_and_resume_retries(tmp_path, fake_ncu, monkeypatch):
    script, log = fake_ncu
    out = tmp_path / "out"
    monkeypatch.setenv("FAKE_NCU_MODE", "fail:cuda_v2")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"error": 1, "ok": 1}
    error = [r for r in _rows(out / "profile.csv") if r["status"] == "error"]
    assert len(error) == 1 and error[0]["backend"] == "cuda_v2"
    assert "error code" in error[0]["error"]

    log.write_text("")
    monkeypatch.setenv("FAKE_NCU_MODE", "ok")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, resume=True, log=lambda *_: None)
    assert counts == {"ok": 1}
    assert log.read_text().split() == ["cuda_v2"]
    rows = _rows(out / "profile.csv")
    assert {r["status"] for r in rows} == {"ok"}
    assert sorted({r["backend"] for r in rows}) == ["cuda_v1", "cuda_v2"]
    assert len(rows) == 6
    env = json.loads((out / "profile_env.json").read_text())
    assert len(env["runs"]) == 2


def test_first_configuration_failure_stops_the_run(tmp_path, fake_ncu, monkeypatch):
    script, log = fake_ncu
    monkeypatch.setenv("FAKE_NCU_MODE", "fail:cuda_v1")
    counts = profiling.run_profiling(tmp_path / "out", ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"error": 1}
    assert log.read_text().split() == ["cuda_v1"]


def test_error_message_with_zero_exit_code_is_an_error(tmp_path, fake_ncu, monkeypatch):
    script, _ = fake_ncu
    monkeypatch.setenv("FAKE_NCU_MODE", "errline")
    counts = profiling.run_profiling(tmp_path / "out", ncu=str(script), configs=TWO[:1], log=lambda *_: None)
    assert counts == {"error": 1}
    assert "Failed to profile kernel" in _rows(tmp_path / "out" / "profile.csv")[0]["error"]


def test_missing_kernel_family_is_an_error(tmp_path, fake_ncu, monkeypatch):
    script, _ = fake_ncu
    no_layer = tmp_path / "no_layer.csv"
    no_layer.write_text("\n".join(line for line in CANNED.splitlines() if "layer_" not in line))
    monkeypatch.setenv("FAKE_NCU_CSV", str(no_layer))
    counts = profiling.run_profiling(tmp_path / "out", ncu=str(script), configs=TWO[:1], log=lambda *_: None)
    assert counts == {"error": 1}
    assert _rows(tmp_path / "out" / "profile.csv")[0]["error"] == "no layer kernel in the report"


def test_timeout_ends_the_whole_process_group(tmp_path, fake_ncu, monkeypatch):
    script, _ = fake_ncu
    pid_file = tmp_path / "grandchild.pid"
    monkeypatch.setenv("FAKE_NCU_MODE", "hang")
    monkeypatch.setenv("FAKE_NCU_PID", str(pid_file))
    counts = profiling.run_profiling(
        tmp_path / "out", ncu=str(script), configs=TWO[:1], timeout_s=3, log=lambda *_: None
    )
    assert counts == {"error": 1}
    assert "timed out" in _rows(tmp_path / "out" / "profile.csv")[0]["error"]
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and _alive(grandchild):
        time.sleep(0.1)
    assert not _alive(grandchild)


def _alive(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/stat").read_text().split()[2]
    except FileNotFoundError:
        return False
    return status != "Z"


def _write_ablation(out: Path, rows: list[tuple[str, str, str]]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ablation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backend", "dtype", "constraint", "batch", "n", "capacity",
                                               "regularizer", "op", "status", "backend_config"])  # fmt: skip
        writer.writeheader()
        for backend, op, config in rows:
            writer.writerow({"backend": backend, "dtype": "float32", "constraint": "knapsack", "batch": 256,
                             "n": 100, "capacity": 275, "regularizer": "shannon", "op": op, "status": "ok",
                             "backend_config": config})  # fmt: skip


PINNED = [
    ("cuda_v2", "value", "block512 rows=shared"),
    ("cuda_v2", "layer", "warp32 groups=4 rows=shared"),
    ("cuda_v2", "vjp", "block128 rows=shared"),
    ("cuda_v2", "step", "block128 rows=shared"),
]


def test_benchmark_launches_reads_the_ablation_suite(tmp_path):
    _write_ablation(tmp_path, [*PINNED, ("cuda_v1", "value", ""), ("cuda_v3", "value", "grid4x256 rows=global")])
    launches = profiling.benchmark_launches(tmp_path / "ablation.csv")
    assert launches == {
        ("cuda_v2", "float32", "knapsack", "256", "100", "275"): {
            "value": "block512",
            "layer": "warp32",
            "vjp": "block128",
        }
    }  # cuda_v3 lacks layer and vjp rows, cuda_v1 is not tuned
    assert profiling.benchmark_launches(tmp_path / "missing.csv") == {}


def test_tuned_levels_profile_the_benchmark_launches(tmp_path, fake_ncu):
    script, log = fake_ncu
    out = tmp_path / "out"
    _write_ablation(out, PINNED)
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"ok": 2}
    calls = log.read_text().splitlines()
    assert calls == ["cuda_v1 ", "cuda_v2 value=block512,layer=warp32,vjp=block128"]
    rows = _rows(out / "profile.csv")
    assert [r["launch_source"] for r in rows[::3]] == ["fixed", "benchmark"]
    assert rows[3]["backend_config"].startswith("value: block512")


def test_launches_that_differ_from_the_benchmark_are_an_error(tmp_path, fake_ncu, monkeypatch):
    script, _ = fake_ncu
    out = tmp_path / "out"
    _write_ablation(out, PINNED)
    monkeypatch.setenv("FAKE_NCU_MODE", "ignore-pins")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"ok": 1, "error": 1}
    assert "differ from the benchmark" in _rows(out / "profile.csv")[-1]["error"]


def test_permission_error_stops_run(tmp_path, fake_ncu, monkeypatch):
    script, _ = fake_ncu
    monkeypatch.setenv("FAKE_NCU_MODE", "perm")
    with pytest.raises(profiling.CounterPermissionError, match="Manage GPU Performance Counters"):
        profiling.run_profiling(tmp_path / "out", ncu=str(script), configs=TWO, log=lambda *_: None)
    path = tmp_path / "out" / "profile.csv"
    assert not path.exists() or _rows(path) == []


def test_find_ncu_explicit_and_missing(tmp_path, monkeypatch):
    exe = tmp_path / "ncu"
    exe.write_text("")
    assert profiling.find_ncu(str(exe)) == str(exe)
    with pytest.raises(FileNotFoundError):
        profiling.find_ncu(str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "nocuda"))
    monkeypatch.setattr(profiling, "SEARCH_DIRS", (tmp_path / "nowhere",))
    monkeypatch.setattr(profiling, "DEFAULT_CUDA_HOME", tmp_path / "nocuda")
    with pytest.raises(FileNotFoundError, match="CUDA Toolkit"):
        profiling.find_ncu(None)


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "profile_kernels.py"
    spec = importlib.util.spec_from_file_location("profile_kernels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_kernels_cli_only_one_level(tmp_path, fake_ncu, capsys):
    script, _ = fake_ncu
    code = _load_script().main(["--ncu", str(script), "--out", str(tmp_path), "--tag", "t", "--only", "cuda_v3"])
    assert code == 0
    rows = _rows(tmp_path / "t" / "profile.csv")
    assert {r["backend"] for r in rows} == {"cuda_v3"}
    assert {r["status"] for r in rows} == {"ok"}
    assert len({(r["dtype"], r["batch"], r["n"], r["capacity"]) for r in rows}) == len(ABLATION_SHAPES) * 2
    assert "done: ok=14" in capsys.readouterr().out


def test_profile_kernels_cli_rejects_unknown_level(tmp_path, fake_ncu):
    script, _ = fake_ncu
    assert _load_script().main(["--ncu", str(script), "--out", str(tmp_path), "--only", "cuda_v9"]) == 2


def test_profile_kernels_cli_reports_permission_error(tmp_path, fake_ncu, monkeypatch, capsys):
    script, _ = fake_ncu
    monkeypatch.setenv("FAKE_NCU_MODE", "perm")
    assert _load_script().main(["--ncu", str(script), "--out", str(tmp_path), "--tag", "t"]) == 2
    assert "Manage GPU Performance Counters" in capsys.readouterr().err


# -- analysis -------------------------------------------------------------------------------------


def _profile_frame(rows):
    base = {"backend": "cuda_v2", "dtype": "float32", "constraint": "knapsack", "batch": 256, "n": 100,
            "capacity": 275, "status": "ok"}  # fmt: skip
    return pd.DataFrame([{**base, **r} for r in rows])


def test_profile_summary_weights_by_time():
    frame = _profile_frame(
        [
            {"gpu__time_duration.sum": 1e6, "dram__bytes_read.sum": 100.0, "dram__bytes_write.sum": 50.0,
             "dram__throughput.avg.pct_of_peak_sustained_elapsed": 10.0,
             "sm__throughput.avg.pct_of_peak_sustained_elapsed": 20.0,
             "sm__warps_active.avg.pct_of_peak_sustained_active": 30.0, "lts__t_sector_hit_rate.pct": 40.0},
            {"gpu__time_duration.sum": 3e6, "dram__bytes_read.sum": 300.0, "dram__bytes_write.sum": 150.0,
             "dram__throughput.avg.pct_of_peak_sustained_elapsed": 50.0,
             "sm__throughput.avg.pct_of_peak_sustained_elapsed": 60.0,
             "sm__warps_active.avg.pct_of_peak_sustained_active": 70.0, "lts__t_sector_hit_rate.pct": 80.0},
        ]
    )  # fmt: skip
    summary = profile_summary(frame)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["kernels"] == 2
    assert row["time_ms"] == pytest.approx(4.0)
    assert row["dram_bytes"] == pytest.approx(600.0)
    assert row["dram_gbps"] == pytest.approx(600.0 / 4e6)  # bytes per ns is GB/s
    assert row["dram_pct"] == pytest.approx(40.0)
    assert row["sm_pct"] == pytest.approx(50.0)
    assert row["occupancy_pct"] == pytest.approx(60.0)
    assert row["l2_hit_pct"] == pytest.approx(70.0)


def test_profile_summary_ignores_failed_configurations():
    frame = _profile_frame([{"status": "error", "gpu__time_duration.sum": float("nan")}])
    assert profile_summary(frame).empty


def test_load_profile(tmp_path, fake_ncu):
    script, _ = fake_ncu
    profiling.run_profiling(tmp_path / "rtx", ncu=str(script), configs=TWO, log=lambda *_: None)
    frame = load_profile(tmp_path)
    assert set(frame["device_tag"]) == {"rtx"}
    assert len(frame) == 6
    assert frame["batch"].dtype.kind == "i"
    assert len(profile_summary(frame)) == 2
    assert load_profile(tmp_path / "nothing").empty


def test_find_ncu_picks_newest_install_under_cuda_home(tmp_path, monkeypatch):
    for version in ("2023.1.0", "2024.3.2", "2022.4.1"):
        exe = tmp_path / f"nsight-compute-{version}" / "ncu"
        exe.parent.mkdir()
        exe.write_text("")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(profiling, "SEARCH_DIRS", ())
    monkeypatch.setattr(profiling, "DEFAULT_CUDA_HOME", tmp_path / "nocuda")
    assert profiling.find_ncu(None) == str(tmp_path / "nsight-compute-2024.3.2" / "ncu")


def test_find_ncu_falls_back_to_the_default_cuda_home(tmp_path, monkeypatch):
    exe = tmp_path / "cuda" / "bin" / "ncu"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(profiling, "DEFAULT_CUDA_HOME", tmp_path / "cuda")
    monkeypatch.setattr(profiling, "SEARCH_DIRS", ())
    assert profiling.find_ncu(None) == str(exe)


def test_rerunning_one_level_keeps_the_other_levels(tmp_path, fake_ncu):
    script, log = fake_ncu
    out = tmp_path / "out"
    profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    log.write_text("")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO[1:], log=lambda *_: None)
    assert counts == {"ok": 1}
    assert log.read_text().split() == ["cuda_v2"]
    rows = _rows(out / "profile.csv")
    assert sorted(r["backend"] for r in rows) == ["cuda_v1"] * 3 + ["cuda_v2"] * 3
    env = json.loads((out / "profile_env.json").read_text())
    assert len(env["runs"]) == 2  # the kept cuda_v1 rows still point at a recorded run


# -- pinned launches (profile what the benchmark ran) ---------------------------------------------


def _no_tuning(backend, monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("tuned although the launches were pinned")

    monkeypatch.setattr(backend, "_tune", fail)


@pytest.mark.parametrize(
    ("name", "options", "launches"),
    [
        ("cuda_v2_emu", {}, {"value": "block4", "layer": "warp2", "vjp": "block8"}),
        ("cuda_v3_emu", {"grid_capacity": 32}, {"value": "grid2x2", "layer": "block4", "vjp": "grid4x2"}),
    ],
)
def test_pin_launches_replaces_tuning(name, options, launches, monkeypatch):
    backend = get_backend(name, device="cpu", dtype="float64", **options)
    problem = make_knapsack(batch=3, n=6, seed=0)
    inputs = backend.prepare(problem)
    backend.pin_launches(inputs, "shannon", launches)
    _no_tuning(backend, monkeypatch)
    backend.warm_up(inputs, "shannon", 5.0)
    backend.step(inputs, backend.to_device(problem.theta * 0 + 1), "shannon", 5.0)
    assert {f: backend.describe(f).split()[0] for f in launches} == launches


def test_pin_launches_rejects_invalid_labels():
    backend = get_backend("cuda_v2_emu", device="cpu", dtype="float64")
    inputs = backend.prepare(make_knapsack(batch=3, n=6, seed=0))
    with pytest.raises(ValueError):
        backend.pin_launches(inputs, "shannon", {"value": "grid2x4"})  # grid launches need cuda_v3
    with pytest.raises(ValueError):
        backend.pin_launches(inputs, "shannon", {"value": "fast"})


def test_run_profiled_step_with_pinned_launches(monkeypatch):
    launches = {"value": "block4", "layer": "warp2", "vjp": "block8"}
    result = profile_one.run_profiled_step(
        "cuda_v2_emu", "float64", "knapsack", 2, 5, 13, device="cpu",
        start=lambda: None, stop=lambda: None, launches=launches,
    )  # fmt: skip
    assert {f: v.split()[0] for f, v in result.items()} == launches


def test_profile_one_parses_launches_and_writes_json(tmp_path):
    out = tmp_path / "launches.json"
    code = profile_one.main(
        ["--backend", "cuda_v2_emu", "--device", "cpu", "--dtype", "float64", "--constraint", "knapsack",
         "--batch", "2", "--n", "5", "--capacity", "13", "--no-profiler",
         "--launches", "value=block4,layer=warp2,vjp=block8", "--json-out", str(out)]
    )  # fmt: skip
    assert code == 0
    assert {f: v.split()[0] for f, v in json.loads(out.read_text()).items()} == {
        "value": "block4",
        "layer": "warp2",
        "vjp": "block8",
    }


def test_profile_summary_handles_missing_values():
    frame = _profile_frame(
        [
            {"gpu__time_duration.sum": 1e6, "dram__throughput.avg.pct_of_peak_sustained_elapsed": 10.0,
             "dram__bytes_read.sum": float("nan"), "dram__bytes_write.sum": float("nan")},
            {"gpu__time_duration.sum": 1e6, "dram__throughput.avg.pct_of_peak_sustained_elapsed": float("nan"),
             "dram__bytes_read.sum": float("nan"), "dram__bytes_write.sum": float("nan")},
        ]
    )  # fmt: skip
    row = profile_summary(frame).iloc[0]
    assert row["dram_pct"] == pytest.approx(10.0)  # the kernel without a value is left out, not counted as 0
    assert pd.isna(row["dram_bytes"]) and pd.isna(row["dram_gbps"])
    no_time = _profile_frame([{"gpu__time_duration.sum": float("nan"), "dram__bytes_read.sum": 1.0}])
    row = profile_summary(no_time).iloc[0]
    assert pd.isna(row["time_ms"]) and pd.isna(row["dram_gbps"])


def test_profile_summary_weights_l2_hit_rate_by_sectors():
    frame = _profile_frame(
        [
            {"gpu__time_duration.sum": 1e6, "lts__t_sector_hit_rate.pct": 90.0, "lts__t_sectors.sum": 100.0},
            {"gpu__time_duration.sum": 9e6, "lts__t_sector_hit_rate.pct": 10.0, "lts__t_sectors.sum": 300.0},
        ]
    )  # fmt: skip
    assert profile_summary(frame).iloc[0]["l2_hit_pct"] == pytest.approx(30.0)


def test_error_text_keeps_the_programs_exception():
    output = "\n".join(
        [
            "Traceback (most recent call last):",
            '  File "x.py", line 1, in <module>',
            "knapsack_cuda.backends.base.BackendUnavailable: CUDA requested but torch.cuda.is_available() is False",
            "==ERROR== The application returned an error code (1).",
            "==WARNING== No kernels were profiled.",
        ]
    )
    text = profiling._tool_errors(output)
    assert text.startswith("knapsack_cuda.backends.base.BackendUnavailable: CUDA requested")
    assert text.endswith("==ERROR== The application returned an error code (1).")
