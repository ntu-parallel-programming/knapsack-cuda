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
import signal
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
    "lts__t_sectors.sum",
    "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "launch__grid_size",
    "launch__block_size",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic",
    "launch__shared_mem_per_block_static",
)
PROFILE_DTYPES = ("float32", "float64")
FAMILIES = ("value", "layer", "vjp")
# Levels whose launch configuration is autotuned (pinned to the benchmark's choice when profiling).
TUNED_BACKENDS = ("cuda_v2", "cuda_v3")
# Kernel name fragments of each family: every profiled step must contain all three.
FAMILY_KERNELS = {
    "value": ("value_",),
    "layer": ("layer_", "rowdot_y"),
    "vjp": ("vdot_", "vjp_", "edot_", "rowdot_vjp"),
}
KERNEL_NAME_COLUMNS = ("Kernel Name", "Function Name", "Demangled Name")
DEFAULT_CUDA_HOME = Path("/usr/local/cuda")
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


def missing_families(kernels: pd.DataFrame) -> list[str]:
    """Kernel families of a ``step`` (value, layer, vjp) with no kernel in ``kernels``."""
    names = [str(k) for k in kernels["kernel"]]
    return [f for f, parts in FAMILY_KERNELS.items() if not any(part in name for name in names for part in parts)]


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
    *CONFIG_COLUMNS, "regularizer", "op", "status", "error", "backend_config", "launch_source",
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
    homes = [Path(h) for h in (os.environ.get("CUDA_HOME"), DEFAULT_CUDA_HOME) if h]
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
    ncu: str,
    report: Path,
    config: ProfileConfig,
    python: str,
    replay_mode: str = "kernel",
    clock_control: str = "base",
    child_args: list[str] | None = None,
) -> list[str]:
    return [
        ncu, "--profile-from-start", "off", "--target-processes", "all", "--replay-mode", replay_mode,
        "--clock-control", clock_control, "--metrics", ",".join(PROFILE_METRICS), "-f", "-o", str(report),
        python, "-m", "knapsack_cuda.bench.profile_one", *config.args(), *(child_args or []),
    ]  # fmt: skip


def import_command(ncu: str, report: Path) -> list[str]:
    return [ncu, "--import", str(report), "--csv", "--page", "raw", "--print-units", "base"]


def benchmark_launches(ablation_csv: Path) -> dict[tuple[str, ...], dict[str, str]]:
    """Launch label per kernel family that the ``ablation`` suite tuned and timed, per configuration.

    Keyed like ``ProfileConfig.key()``. Only the autotuned levels (cuda_v2, cuda_v3) with all three
    families measured are returned.
    """
    launches: dict[tuple[str, ...], dict[str, str]] = {}
    if not Path(ablation_csv).is_file():
        return launches
    with open(ablation_csv, newline="") as f:
        for row in csv.DictReader(f):
            if (
                row.get("backend") in TUNED_BACKENDS and row.get("op") in FAMILIES and row.get("status") == "ok"
                and row.get("regularizer") == "shannon" and (row.get("backend_config") or "").strip()
            ):  # fmt: skip
                key = tuple(row[c] for c in CONFIG_COLUMNS)
                launches.setdefault(key, {})[row["op"]] = row["backend_config"].split()[0]
    return {k: v for k, v in launches.items() if set(v) == set(FAMILIES)}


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
    """The profiled program's exception (last line of its traceback) and ncu's error lines."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    exception = [
        line
        for line in lines
        if not line.startswith("==") and re.match(r"^[\w.]+(Error|Exception|Unavailable)\b", line)
    ]
    errors = [line for line in lines if "==ERROR==" in line]
    picked = exception[-1:] + errors[-2:] or lines[-3:]
    return " ".join(picked)[:500] or "no output"


def _run(cmd: list[str], timeout_s: float) -> tuple[int | None, str, str]:
    """Run ``cmd`` in its own process group, so a timeout also ends the processes it started
    (the ``ncu`` launcher is a shell script that runs the real front end and the profiled program)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        out, err = proc.communicate()
        return None, out or "", err or ""
    return proc.returncode, out, err


def _launches_from(json_path: Path, stdout: str) -> dict[str, str] | None:
    if json_path.is_file():
        return json.loads(json_path.read_text())
    for line in stdout.splitlines():
        if line.startswith(PREFIX):
            return json.loads(line[len(PREFIX) :])
    return None


def _describe(launches: dict[str, str]) -> str:
    return " | ".join(f"{family}: {launch}" for family, launch in launches.items())


def _profile_one(
    config, *, ncu, python, replay_mode, clock_control, timeout_s, pinned
) -> tuple[str, str, str, pd.DataFrame]:
    """(status, error, backend_config, kernels) of one configuration."""
    empty = pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "profile.ncu-rep"
        json_out = Path(tmp) / "launches.json"
        child_args = ["--json-out", str(json_out)]
        if pinned:
            child_args += ["--launches", ",".join(f"{f}={label}" for f, label in pinned.items())]
        try:
            code, out, err = _run(
                profile_command(ncu, report, config, python, replay_mode, clock_control, child_args), timeout_s
            )
        except OSError as exc:
            return "error", f"could not start ncu: {exc}", "", empty
        output = out + "\n" + err
        if "ERR_NVGPUCTRPERM" in output:
            raise CounterPermissionError(PERMISSION_HELP)
        if code is None:
            return "error", f"timed out after {timeout_s:.0f} s", "", empty
        launches = _launches_from(json_out, out)
        described = _describe(launches) if launches else ""
        if code != 0 or launches is None or "==ERROR==" in output:
            return "error", _tool_errors(output), described, empty
        if pinned and {f: launches.get(f, "").split(" ")[0] for f in pinned} != pinned:
            return "error", f"launches differ from the benchmark ({_describe(pinned)})", described, empty
        if not report.is_file():
            return "error", "no report was written (no kernels were profiled)", described, empty
        try:
            code, out, err = _run(import_command(ncu, report), 600.0)
        except OSError as exc:
            return "error", f"could not read the report: {exc}", described, empty
        if code is None:
            return "error", "reading the report timed out", described, empty
        kernels = parse_ncu_raw_csv(out)
        if kernels.empty:
            return "error", "no kernels in the report " + _tool_errors(out + "\n" + err), described, empty
        missing = missing_families(kernels)
        if missing:
            return "error", f"no {', '.join(missing)} kernel in the report", described, empty
        return "ok", "", described, kernels


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Replace ``path`` atomically, so an interrupted run never leaves a partial configuration."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _write_env(out_dir: Path, run: dict, *, keep_history: bool) -> None:
    path = out_dir / "profile_env.json"
    previous = json.loads(path.read_text()) if keep_history and path.is_file() else {}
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
    pin_launches: bool = True,
    log: Callable[[str], None] = print,
) -> Counter:
    """Profile every configuration and write ``profile.csv`` and ``profile_env.json`` in ``out_dir``.

    cuda_v2 and cuda_v3 run the launches the ``ablation`` suite tuned and timed (``ablation.csv`` in
    ``out_dir``) unless ``pin_launches`` is false or the suite has no row for the configuration.
    With ``resume`` the configurations already profiled successfully are kept and skipped, and failed
    ones are profiled again. Rows of configurations outside ``configs`` are kept as they are. The run
    stops after its first configuration if that one fails. Returns the number of configurations per status.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "profile.csv"
    configs = profile_configs() if configs is None else list(configs)
    selected = {c.key() for c in configs}
    # Rows of configurations outside this run are kept. Rows of the selected ones are replaced,
    # except, with ``resume``, the successful ones (those configurations are skipped).
    rows = [
        r for r in _read_rows(path)
        if tuple(r[c] for c in CONFIG_COLUMNS) not in selected or (resume and r["status"] == "ok")
    ]  # fmt: skip
    done = {tuple(r[c] for c in CONFIG_COLUMNS) for r in rows if r["status"] == "ok"}
    todo = [c for c in configs if c.key() not in done]
    launches = benchmark_launches(out_dir / "ablation.csv") if pin_launches else {}

    version = ncu_version(ncu)
    gpu, driver = gpu_name_and_driver()
    run_id = new_run_id()
    run = {
        "timestamp": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), "run_id": run_id, **git_state(),
        "ncu": ncu, "ncu_version": version, "gpu_name": gpu, "driver_version": driver,
        "metrics": list(PROFILE_METRICS), "replay_mode": replay_mode, "clock_control": clock_control,
        "cache_control": "all (ncu default)", "regularizer": "shannon", "op": "step",
        "launches": "pinned to ablation.csv" if launches else "tuned in the profiled process",
    }  # fmt: skip
    keep_history = bool(rows)
    log(f"profiling {len(todo)} of {len(configs)} configurations with ncu {version or '(unknown version)'}")

    counts: Counter = Counter()
    for i, config in enumerate(todo, 1):
        pinned = launches.get(config.key()) if config.backend in TUNED_BACKENDS else None
        status, error, described, kernels = _profile_one(
            config, ncu=ncu, python=python, replay_mode=replay_mode, clock_control=clock_control,
            timeout_s=timeout_s, pinned=pinned,
        )  # fmt: skip
        source = "benchmark" if pinned else ("tuned" if config.backend in TUNED_BACKENDS else "fixed")
        base = {
            **dict(zip(CONFIG_COLUMNS, astuple(config))), "regularizer": "shannon", "op": "step",
            "status": status, "error": error, "backend_config": described, "launch_source": source,
            "run_id": run_id, "ncu_version": version,
        }  # fmt: skip
        rows += [{**base, **k} for k in kernels.to_dict("records")] if status == "ok" else [base]
        if i == 1:
            _write_env(out_dir, run, keep_history=keep_history)
        _write_rows(path, rows)
        counts[status] += 1
        if status == "ok":
            total_ms = kernels["gpu__time_duration.sum"].sum() / 1e6
            log(f"[{i}/{len(todo)}] {config.label()} -> ok ({len(kernels)} kernels, {total_ms:.3f} ms)")
        else:
            log(f"[{i}/{len(todo)}] {config.label()} -> error: {error}")
            if i == 1 and len(todo) > 1:
                log("the first configuration failed, stopping. Fix the problem above and rerun with --resume.")
                break
    return counts
