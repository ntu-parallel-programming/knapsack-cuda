"""Hardware-counter profiles of the CUDA ladder with Nsight Compute (``ncu``).

For every ablation shape, ladder level and precision, ``ncu`` runs
``python -m knapsack_cuda.bench.profile_one`` with ``--profile-from-start off``, so only the kernels
of one ``step`` are profiled (after compilation, autotuning and warm-up). The report is read back as
the raw CSV page and stored as one row per kernel launch in ``results/<tag>/profile.csv``.
One ``ncu`` process per configuration keeps the mapping from kernels to configurations trivial and
confines a failure to its own configuration.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import pandas as pd

from knapsack_cuda.backends import CUDA_BACKENDS
from knapsack_cuda.bench.env import git_state, new_run_id
from knapsack_cuda.bench.profile_one import PREFIX
from knapsack_cuda.bench.suites import ABLATION_SHAPES

PROFILE_METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "lts__t_sector_hit_rate.pct",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_per_block_static",
)
PROFILE_DTYPES = ("float32", "float64")
KERNEL_NAME_COLUMNS = ("Kernel Name", "Function Name", "Demangled Name")
SEARCH_DIRS = (Path("/opt/nvidia/nsight-compute"),)
PERMISSION_HELP = (
    "Nsight Compute may not read the GPU performance counters (ERR_NVGPUCTRPERM).\n"
    "On Windows with WSL2: open the NVIDIA Control Panel on Windows, choose Desktop > Enable Developer\n"
    "Settings, then Developer > Manage GPU Performance Counters > 'Allow access to the GPU performance\n"
    "counters to all users', apply, and run the profiling again.\n"
    "On native Linux: see NVIDIA's ERR_NVGPUCTRPERM page (driver option NVreg_RestrictProfilingToAdminUsers=0)."
)


class CounterPermissionError(RuntimeError):
    """The driver refused access to the GPU performance counters."""


@dataclass(frozen=True)
class ProfileConfig:
    backend: str
    dtype: str
    constraint: str
    batch: int
    n: int
    capacity: int

    def key(self) -> tuple[str, ...]:
        return tuple(str(v) for v in astuple(self))

    def args(self) -> list[str]:
        return [
            "--backend", self.backend, "--dtype", self.dtype, "--constraint", self.constraint,
            "--batch", str(self.batch), "--n", str(self.n), "--capacity", str(self.capacity),
        ]  # fmt: skip

    def label(self) -> str:
        return f"{self.backend}/{self.dtype} {self.constraint} B={self.batch} n={self.n} C={self.capacity}"


CONFIG_COLUMNS = [f.name for f in fields(ProfileConfig)]
PROFILE_COLUMNS = [
    *CONFIG_COLUMNS, "regularizer", "op", "status", "error", "backend_config",
    "launch_id", "kernel", "block_size", "grid_size", *PROFILE_METRICS, "run_id", "ncu_version",
]  # fmt: skip


def profile_configs() -> list[ProfileConfig]:
    """Every ablation shape x precision x ladder level (in ladder order)."""
    return [
        ProfileConfig(backend, dtype, constraint, batch, n, capacity)
        for constraint, batch, n, capacity in ABLATION_SHAPES
        for dtype in PROFILE_DTYPES
        for backend in CUDA_BACKENDS
    ]


# -- ncu output ---------------------------------------------------------------------------------
def _number(text: str) -> float:
    text = text.strip().replace(",", "")
    if not text or text.lower() == "n/a":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def parse_ncu_raw_csv(text: str) -> pd.DataFrame:
    """One row per profiled kernel launch from ``ncu --import r --csv --page raw``.

    Tool messages before the header, the units row after it and thousands separators are handled.
    """
    columns = ["launch_id", "kernel", "block_size", "grid_size", *PROFILE_METRICS]
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith('"ID"')), None)
    if start is None:
        return pd.DataFrame(columns=columns)
    reader = csv.reader(io.StringIO("\n".join(lines[start:])))
    header = next(reader)
    index = {name: i for i, name in enumerate(header)}
    name_column = next((index[c] for c in KERNEL_NAME_COLUMNS if c in index), None)
    records = []
    for row in reader:
        if len(row) != len(header) or not row[0].strip().isdigit():
            continue  # the units row or a trailing tool message
        record = {
            "launch_id": int(row[0]),
            "kernel": row[name_column] if name_column is not None else "",
            "block_size": row[index["Block Size"]] if "Block Size" in index else "",
            "grid_size": row[index["Grid Size"]] if "Grid Size" in index else "",
        }
        for metric in PROFILE_METRICS:
            record[metric] = _number(row[index[metric]]) if metric in index else math.nan
        records.append(record)
    return pd.DataFrame(records, columns=columns)


def _version_key(path: Path) -> tuple:
    return tuple(int(p) for p in re.findall(r"\d+", path.parent.name))


def find_ncu(explicit: str | None = None) -> str:
    """The ``ncu`` executable: ``explicit``, then PATH, then the CUDA Toolkit, then Nsight Compute installs."""
    if explicit:
        if Path(explicit).is_file() or shutil.which(explicit):
            return explicit
        raise FileNotFoundError(f"ncu not found at {explicit!r}")
    found = shutil.which("ncu")
    if found:
        return found
    homes = [Path(h) for h in (os.environ.get("CUDA_HOME"), "/usr/local/cuda") if h]
    for home in homes:
        if (home / "bin" / "ncu").is_file():
            return str(home / "bin" / "ncu")
    # Nsight Compute installs: <CUDA_HOME>/nsight-compute-<version>/ncu or /opt/nvidia/nsight-compute/<version>/ncu.
    candidates = [p for home in homes for p in home.glob("nsight-compute-*/ncu")]
    candidates += [p for d in SEARCH_DIRS for p in d.glob("*/ncu")]
    installs = sorted((p for p in candidates if p.is_file()), key=_version_key)
    if installs:
        return str(installs[-1])
    raise FileNotFoundError(
        "Nsight Compute (ncu) was not found. It ships with the CUDA Toolkit (cuda-toolkit-12-6 installs it, "
        "usually as /usr/local/cuda/bin/ncu). Add it to PATH or pass --ncu PATH."
    )


def ncu_version(ncu: str) -> str:
    try:
        out = subprocess.run([ncu, "--version"], capture_output=True, text=True, timeout=60, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    match = re.search(r"Version\s+([0-9][0-9.]*)", out)
    return match.group(1) if match else ""


def profile_command(
    ncu: str, report: Path, config: ProfileConfig, python: str, replay_mode: str = "kernel", clock_control: str = "base"
) -> list[str]:
    return [
        ncu, "--profile-from-start", "off", "--target-processes", "all", "--replay-mode", replay_mode,
        "--clock-control", clock_control,
        "--metrics", ",".join(PROFILE_METRICS), "-f", "-o", str(report),
        python, "-m", "knapsack_cuda.bench.profile_one", *config.args(),
    ]  # fmt: skip


def import_command(ncu: str, report: Path) -> list[str]:
    return [ncu, "--import", str(report), "--csv", "--page", "raw", "--print-units", "base"]


# -- orchestration ------------------------------------------------------------------------------
def gpu_name_and_driver() -> tuple[str | None, str | None]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60, check=False,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None, None
    first = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in first.split(",")]
    return (parts[0] or None, parts[1] if len(parts) > 1 else None) if first else (None, None)


def _tool_errors(output: str) -> str:
    errors = [line.strip() for line in output.splitlines() if "==ERROR==" in line or "Error" in line]
    lines = errors or [line.strip() for line in output.splitlines() if line.strip()]
    return " ".join(lines[-3:])[:500] or "no output"


def _launches(stdout: str) -> str | None:
    for line in stdout.splitlines():
        if line.startswith(PREFIX):
            launches = json.loads(line[len(PREFIX) :])
            return " | ".join(f"{family}: {launch}" for family, launch in launches.items())
    return None


def _profile_one(config, *, ncu, python, replay_mode, clock_control, timeout_s) -> tuple[str, str, str, pd.DataFrame]:
    """(status, error, backend_config, kernels) of one configuration."""
    empty = pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "profile.ncu-rep"
        try:
            proc = subprocess.run(
                profile_command(ncu, report, config, python, replay_mode, clock_control),
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return "error", f"timed out after {timeout_s:.0f} s", "", empty
        output = proc.stdout + "\n" + proc.stderr
        if "ERR_NVGPUCTRPERM" in output:
            raise CounterPermissionError(PERMISSION_HELP)
        launches = _launches(proc.stdout)
        if proc.returncode != 0 or launches is None:
            return "error", _tool_errors(output), launches or "", empty
        if not report.is_file():
            return "error", "no report was written (no kernels were profiled)", launches, empty
        imported = subprocess.run(import_command(ncu, report), capture_output=True, text=True, timeout=600, check=False)
        kernels = parse_ncu_raw_csv(imported.stdout)
        if kernels.empty:
            return (
                "error",
                "no kernels in the report " + _tool_errors(imported.stdout + imported.stderr),
                launches,
                empty,
            )
        return "ok", "", launches, kernels


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, rows: list[dict], *, append: bool) -> None:
    new = not append or not path.is_file()
    with open(path, "w" if new else "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def _write_env(out_dir: Path, run: dict, *, resume: bool) -> None:
    path = out_dir / "profile_env.json"
    previous = json.loads(path.read_text()) if resume and path.is_file() else {}
    runs = [*previous.get("runs", []), run]
    path.write_text(json.dumps({**run, "runs": runs}, indent=2) + "\n")


def run_profiling(
    out_dir: Path | str,
    *,
    ncu: str,
    python: str = sys.executable,
    resume: bool = False,
    configs: list[ProfileConfig] | None = None,
    replay_mode: str = "kernel",
    clock_control: str = "base",
    timeout_s: float = 1800.0,
    log: Callable[[str], None] = print,
) -> Counter:
    """Profile every configuration and write ``profile.csv`` and ``profile_env.json`` in ``out_dir``.

    With ``resume`` the configurations already profiled successfully are kept and skipped, and
    failed ones are profiled again. Returns the number of configurations per status.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "profile.csv"
    configs = profile_configs() if configs is None else list(configs)
    selected = {c.key() for c in configs}
    existing = _read_rows(path)
    # Rows of configurations outside this run are kept as they are. Rows of the selected ones are
    # replaced, except, with ``resume``, the successful ones (those configurations are skipped).
    kept = [
        r for r in existing
        if tuple(r[c] for c in CONFIG_COLUMNS) not in selected or (resume and r["status"] == "ok")
    ]  # fmt: skip
    done = {tuple(r[c] for c in CONFIG_COLUMNS) for r in kept if r["status"] == "ok"}
    _write_rows(path, kept, append=False)
    todo = [c for c in configs if c.key() not in done]

    version = ncu_version(ncu)
    gpu, driver = gpu_name_and_driver()
    run_id = new_run_id()
    _write_env(
        out_dir,
        {
            "timestamp": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), "run_id": run_id,
            **git_state(), "ncu": ncu, "ncu_version": version, "gpu_name": gpu, "driver_version": driver,
            "metrics": list(PROFILE_METRICS), "replay_mode": replay_mode,
            "clock_control": clock_control, "cache_control": "all (ncu default)",
            "regularizer": "shannon", "op": "step",
        },
        resume=resume,
    )  # fmt: skip
    log(f"profiling {len(todo)} of {len(configs)} configurations with ncu {version or '(unknown version)'}")

    counts: Counter = Counter()
    for i, config in enumerate(todo, 1):
        status, error, launches, kernels = _profile_one(
            config, ncu=ncu, python=python, replay_mode=replay_mode, clock_control=clock_control, timeout_s=timeout_s
        )
        base = {
            **dict(zip(CONFIG_COLUMNS, astuple(config))), "regularizer": "shannon", "op": "step",
            "status": status, "error": error, "backend_config": launches, "run_id": run_id, "ncu_version": version,
        }  # fmt: skip
        rows = [{**base, **k} for k in kernels.to_dict("records")] if status == "ok" else [base]
        _write_rows(path, rows, append=True)
        counts[status] += 1
        if status == "ok":
            total_ms = kernels["gpu__time_duration.sum"].sum() / 1e6
            log(f"[{i}/{len(todo)}] {config.label()} -> ok ({len(kernels)} kernels, {total_ms:.3f} ms)")
        else:
            log(f"[{i}/{len(todo)}] {config.label()} -> error: {error}")
    return counts
