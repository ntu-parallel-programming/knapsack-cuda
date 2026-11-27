"""Tests of the Nsight Compute profiling driver (CPU only: the child runs on the kernel emulator)."""

from __future__ import annotations

import csv
import importlib.util
import json
import stat
import sys
from pathlib import Path

import pandas as pd
import pytest

from knapsack_cuda.analysis.load import load_profile, profile_summary
from knapsack_cuda.bench import profile_one, profiling
from knapsack_cuda.bench.suites import ABLATION_SHAPES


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
        _kernel_row(0, "void value_kernel<float, (int)1>(Params)", _values("1,000,000", "1,234,567", "2,048", "10")),
        _kernel_row(1, "void vjp_kernel<float>(Params)", _values("3,000,000", "n/a", "4,096", "50")),
    ]
)


def test_parse_ncu_raw_csv_units_row_and_separators():
    frame = profiling.parse_ncu_raw_csv(CANNED)
    assert list(frame["launch_id"]) == [0, 1]
    assert frame["kernel"][0] == "void value_kernel<float, (int)1>(Params)"
    assert frame["gpu__time_duration.sum"][0] == 1_000_000.0
    assert frame["dram__bytes_read.sum"][0] == 1_234_567.0
    assert frame["dram__bytes_read.sum"].isna()[1]
    assert frame["block_size"][0] == "(256, 1, 1)"


def test_parse_ncu_raw_csv_without_units_row_and_with_tool_messages():
    lines = CANNED.splitlines()
    text = "\n".join(["==PROF== Disconnected from process 4242", lines[0], *lines[2:]])
    frame = profiling.parse_ncu_raw_csv(text)
    assert len(frame) == 2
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
with open(os.environ["FAKE_NCU_LOG"], "a") as log:
    log.write(backend + "\\n")
if mode == "perm":
    print("==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters.")
    sys.exit(1)
if mode.startswith("fail:") and backend == mode.split(":", 1)[1]:
    print("==ERROR== The application returned an error code (1).")
    sys.exit(1)
pathlib.Path(args[args.index("-o") + 1]).write_text("report")
print('PROFILE_ONE {"value": "block256 rows=shared", "layer": "block256 rows=shared", "vjp": "warp32 groups=4 rows=shared"}')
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
    assert len(rows) == 4  # two kernels per configuration
    assert {r["status"] for r in rows} == {"ok"}
    assert (
        rows[0]["backend_config"]
        == "value: block256 rows=shared | layer: block256 rows=shared | vjp: warp32 groups=4 rows=shared"
    )
    assert float(rows[0]["gpu__time_duration.sum"]) == 1_000_000.0
    assert rows[0]["ncu_version"] == "2024.3.2.0"
    env = json.loads((tmp_path / "out" / "profile_env.json").read_text())
    assert env["ncu_version"] == "2024.3.2.0"
    assert env["metrics"] == list(profiling.PROFILE_METRICS)


def test_run_profiling_records_error_and_resume_retries(tmp_path, fake_ncu, monkeypatch):
    script, log = fake_ncu
    out = tmp_path / "out"
    monkeypatch.setenv("FAKE_NCU_MODE", "fail:cuda_v1")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    assert counts == {"error": 1, "ok": 1}
    error = [r for r in _rows(out / "profile.csv") if r["status"] == "error"]
    assert len(error) == 1 and error[0]["backend"] == "cuda_v1"
    assert "error code" in error[0]["error"]

    log.write_text("")
    monkeypatch.setenv("FAKE_NCU_MODE", "ok")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO, resume=True, log=lambda *_: None)
    assert counts == {"ok": 1}
    assert log.read_text().split() == ["cuda_v1"]
    rows = _rows(out / "profile.csv")
    assert {r["status"] for r in rows} == {"ok"}
    assert sorted({r["backend"] for r in rows}) == ["cuda_v1", "cuda_v2"]
    assert len(rows) == 4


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
    assert len(frame) == 4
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
    assert profiling.find_ncu(None) == str(tmp_path / "nsight-compute-2024.3.2" / "ncu")


def test_rerunning_one_level_keeps_the_other_levels(tmp_path, fake_ncu):
    script, log = fake_ncu
    out = tmp_path / "out"
    profiling.run_profiling(out, ncu=str(script), configs=TWO, log=lambda *_: None)
    log.write_text("")
    counts = profiling.run_profiling(out, ncu=str(script), configs=TWO[1:], log=lambda *_: None)
    assert counts == {"ok": 1}
    assert log.read_text().split() == ["cuda_v2"]
    rows = _rows(out / "profile.csv")
    assert sorted(r["backend"] for r in rows) == ["cuda_v1", "cuda_v1", "cuda_v2", "cuda_v2"]
