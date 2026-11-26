"""Hardware/software metadata recorded next to every results directory.

No raw hostname or user information is stored, because results are
committed to a shared repository.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import platform
import re
import socket
import subprocess
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def _cpuinfo() -> tuple[str | None, int | None]:
    """CPU model name and number of physical cores (Linux only)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return platform.processor() or None, None
    model = None
    cores: set[tuple[str, str]] = set()
    phys = core = None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name" and model is None:
            model = value
        elif key == "physical id":
            phys = value
        elif key == "core id":
            core = value
        elif not line.strip():
            if phys is not None and core is not None:
                cores.add((phys, core))
            phys = core = None
    if phys is not None and core is not None:
        cores.add((phys, core))
    return model, (len(cores) or None)


# Logical CPUs on performance cores for hybrid CPUs whose topology is not
# visible from inside WSL2 (no /sys/devices/cpu_core there).
KNOWN_P_CORE_THREADS = {
    "Core(TM) Ultra 7 265K": 8,
}


def p_core_count(cpu_model: str | None) -> int | None:
    """Performance-core logical CPUs of a known hybrid CPU model, else None."""
    if not cpu_model:
        return None
    for name, count in KNOWN_P_CORE_THREADS.items():
        if name in cpu_model:
            return count
    return None


def _detect_p_cores(cpu_model: str | None) -> int | None:
    """Hybrid-CPU P-core logical CPUs from sysfs (native Linux), else the model table."""
    cpulist = Path("/sys/devices/cpu_core/cpus")
    try:
        count = 0
        for part in cpulist.read_text().strip().split(","):
            low, _, high = part.partition("-")
            count += int(high or low) - int(low) + 1
        if count:
            return count
    except (OSError, ValueError):
        pass
    return p_core_count(cpu_model)


def _ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return None


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("numpy", "numba", "torch", "knapsack-cuda"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _numba_info() -> dict:
    import numba

    from knapsack_cuda.backends.numba_opt import NumbaOptBackend
    from knapsack_cuda.problems import make_knapsack

    # threading_layer() is only defined after a parallel region has run.
    backend = NumbaOptBackend(threads=None)
    backend.value(backend.prepare(make_knapsack(2, 4, 0)), "shannon", 1.0)
    try:
        layer = numba.threading_layer()
    except ValueError:
        layer = None
    return {"numba_num_threads": int(numba.config.NUMBA_NUM_THREADS), "numba_threading_layer": layer}


def _gpu_info() -> dict:
    info = {
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "gpu_compute_capability": None,
        "gpu_sm_count": None,
        "gpu_count": 0,
        "torch_cuda_version": None,
        "driver_version": None,
    }
    try:
        import torch
    except ImportError:
        return info
    info["torch_cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_memory_bytes=int(props.total_memory),
            gpu_compute_capability=f"{props.major}.{props.minor}",
            gpu_sm_count=int(props.multi_processor_count),
            gpu_count=int(torch.cuda.device_count()),
        )
    smi = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if smi:
        info["driver_version"] = smi.splitlines()[0].strip()
    return info


def git_state() -> dict:
    commit = _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT)
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None}


def new_run_id() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def collect_env(cli_args: dict) -> dict:
    """Everything needed to trace a results directory back to its setup."""
    model, physical = _cpuinfo()
    env = {
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "cli_args": cli_args,
        **git_state(),
        "os": platform.platform(),
        "is_wsl": is_wsl(),
        "python": platform.python_version(),
        "packages": _package_versions(),
        "cpu_model": model,
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": physical,
        "cpu_p_cores": _detect_p_cores(model),
        "ram_bytes": _ram_bytes(),
        **_numba_info(),
        **_gpu_info(),
    }
    return env


def device_tag(env: dict) -> str:
    """Directory name for a machine's results, e.g. ``rtx4090``."""
    name = env.get("gpu_name")
    if name:
        slug = re.sub(r"\b(nvidia|geforce)\b", "", name.lower())
        slug = re.sub(r"[^a-z0-9]", "", slug)
        if slug:
            return slug
    digest = hashlib.sha1(socket.gethostname().encode()).hexdigest()[:6]
    return f"cpu-{digest}"
