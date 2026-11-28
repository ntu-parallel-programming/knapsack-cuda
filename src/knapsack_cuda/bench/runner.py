"""Execute benchmark cases and append one CSV row per case.

Cases sharing a problem (variant, constraint, regularizer, shape, seed) form
a group: the instance is generated once, ops run in the order value, layer,
sample, vjp, step, and the output of a timed op is reused as the untimed
input of the ops that depend on it.
"""

from __future__ import annotations

import csv
import gc
import io
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from knapsack_cuda.backends import Backend, BackendUnavailable, get_backend
from knapsack_cuda.bench.env import collect_env, device_tag, new_run_id
from knapsack_cuda.bench.guards import SeriesSkipper, memory_budget, table_bytes
from knapsack_cuda.bench.suites import SUITE_FILES, Case, Variant, build_suite
from knapsack_cuda.bench.timing import TimingResult, time_callable
from knapsack_cuda.problems import Problem, make_problem

CSV_COLUMNS = [
    "suite", "backend", "device", "dtype", "constraint", "regularizer", "op",
    "batch", "n", "capacity", "num_samples", "threads", "gamma", "seed",
    "status", "error", "repeats", "median_ms", "p10_ms", "p90_ms", "mean_ms",
    "std_ms", "compile_ms", "est_table_bytes", "peak_mem_bytes",
    "max_abs_err_value", "max_abs_err_y", "max_abs_err_vjp", "backend_config", "run_id",
]  # fmt: skip
KEY_COLUMNS = [
    "suite", "backend", "device", "dtype", "threads", "constraint",
    "regularizer", "op", "batch", "n", "capacity", "num_samples",
]  # fmt: skip
STATUSES = ("ok", "timeout_single", "skipped_time", "oom_predicted", "oom", "unavailable", "error", "skipped_fault")
UPSTREAM = {"layer": "value", "sample": "value", "vjp": "layer"}
# Error rows written just before a process stopped because its CUDA context broke.
CONTEXT_LOST_PREFIX = "CUDA context lost: "
# Ops whose computation includes another op (a fault in the latter recurs in the former).
FAULT_DEPENDS = {
    "value": (), "layer": ("value",), "sample": ("value",), "vjp": ("value", "layer"), "step": ("value", "layer", "vjp"),
}  # fmt: skip
ERROR_COLUMN = {"value": "max_abs_err_value", "layer": "max_abs_err_y", "vjp": "max_abs_err_vjp", "step": "max_abs_err_vjp"}
REFERENCE_VARIANT = Variant("numba_opt", "cpu", "float64", None)


# ----------------------------------------------------------------------------
# CSV handling
# ----------------------------------------------------------------------------


def _one_line(text: str, limit: int = 500) -> str:
    """Collapse whitespace so every CSV record stays on one physical line."""
    return " ".join(str(text).split())[:limit]


def check_header(path: Path) -> None:
    """Raise if an existing results file was written with another column layout."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open(newline="") as f:
        header = next(csv.reader(f), None)
    if header != CSV_COLUMNS:
        raise ValueError(
            f"{path} was written with a different column layout; move it away "
            "(or re-run without --resume/--backends) before continuing"
        )


def _repair_and_read_keys(
    path: Path, retry: set[str] | frozenset[str] = frozenset(), drop_backends: set[str] | frozenset[str] = frozenset()
) -> set[tuple[str, ...]]:
    """Repair an interrupted CSV and return the keys of rows to keep.

    Records are parsed with the csv module (not line by line), a trailing
    incomplete record is dropped, and rows whose status is in ``retry`` or
    whose backend is in ``drop_backends`` are removed so they run again.
    The file is only rewritten when something was dropped, and then
    atomically (temporary file + rename).
    """
    if not path.exists() or path.stat().st_size == 0:
        return set()
    check_header(path)
    with path.open(newline="") as f:
        text = f.read()
    records = list(csv.reader(io.StringIO(text, newline="")))
    truncated = bool(text) and not text.endswith("\n")
    if truncated:
        records = records[:-1]  # the last record was cut mid-write
    status_at, backend_at = CSV_COLUMNS.index("status"), CSV_COLUMNS.index("backend")
    kept = [
        r
        for r in records[1:]
        if len(r) == len(CSV_COLUMNS) and r[status_at] not in retry and r[backend_at] not in drop_backends
    ]
    if truncated or len(kept) != len(records) - 1:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            writer.writerows(kept)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    key_at = [CSV_COLUMNS.index(c) for c in KEY_COLUMNS]
    return {tuple(r[i] for i in key_at) for r in kept}


def _case_key(case: Case) -> tuple[str, ...]:
    v = case.variant
    values = {
        "suite": case.suite, "backend": v.backend, "device": v.device, "dtype": v.dtype,
        "threads": "" if v.threads is None else v.threads, "constraint": case.constraint,
        "regularizer": case.regularizer, "op": case.op, "batch": case.batch, "n": case.n,
        "capacity": case.capacity, "num_samples": case.num_samples,
    }  # fmt: skip
    return tuple(str(values[c]) for c in KEY_COLUMNS)


def _group_strings(backend, device, dtype, threads, constraint, regularizer, batch, n, capacity) -> tuple[str, ...]:
    return tuple(str(x) for x in (backend, device, dtype, threads, constraint, regularizer, batch, n, capacity))


def _series_strings(suite, backend, device, dtype, threads, constraint, regularizer, op, num_samples) -> tuple[str, ...]:
    return tuple(str(x) for x in (suite, backend, device, dtype, threads, constraint, regularizer, op, num_samples))


def _case_strings(case: Case) -> tuple[tuple[str, ...], tuple[str, ...]]:
    v = case.variant
    threads = "" if v.threads is None else v.threads
    group = _group_strings(v.backend, v.device, v.dtype, threads, case.constraint, case.regularizer, case.batch,
                           case.n, case.capacity)  # fmt: skip
    series = _series_strings(case.suite, v.backend, v.device, v.dtype, threads, case.constraint, case.regularizer,
                             case.op, case.num_samples)  # fmt: skip
    return group, series


class FaultMemory:
    """Faults recorded by earlier processes, so a resumed run does not re-trigger them."""

    def __init__(self) -> None:
        self.faulted_ops: dict[tuple[str, ...], set[str]] = {}
        self.skipper = SeriesSkipper()

    @classmethod
    def from_csv(cls, path: Path) -> FaultMemory:
        memory = cls()
        if not path.exists() or path.stat().st_size == 0:
            return memory
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["status"] != "error" or not r["error"].startswith(CONTEXT_LOST_PREFIX):
                    continue
                group = _group_strings(r["backend"], r["device"], r["dtype"], r["threads"], r["constraint"],
                                       r["regularizer"], r["batch"], r["n"], r["capacity"])  # fmt: skip
                memory.faulted_ops.setdefault(group, set()).add(r["op"])
                series = _series_strings(r["suite"], r["backend"], r["device"], r["dtype"], r["threads"],
                                         r["constraint"], r["regularizer"], r["op"], r["num_samples"])  # fmt: skip
                memory.skipper.mark_slow(series, (int(r["batch"]), int(r["n"]), int(r["capacity"])))
        return memory


def _base_row(case: Case, run_id: str, itemsize: int, tables: float | None = None) -> dict:
    v = case.variant
    row = {c: "" for c in CSV_COLUMNS}
    row.update(
        suite=case.suite, backend=v.backend, device=v.device, dtype=v.dtype,
        constraint=case.constraint, regularizer=case.regularizer, op=case.op,
        batch=case.batch, n=case.n, capacity=case.capacity, num_samples=case.num_samples,
        threads="" if v.threads is None else v.threads, gamma=case.gamma, seed=case.seed,
        est_table_bytes=table_bytes(case.op, case.batch, case.n, case.capacity, itemsize, tables),
        run_id=run_id,
    )  # fmt: skip
    return row


def _fill_timing(row: dict, result: TimingResult) -> None:
    row.update(
        repeats=result.repeats,
        median_ms=f"{result.median_ms:.6g}",
        p10_ms=f"{result.p10_ms:.6g}",
        p90_ms=f"{result.p90_ms:.6g}",
        mean_ms=f"{result.mean_ms:.6g}",
        std_ms=f"{result.std_ms:.6g}",
        compile_ms=f"{result.compile_ms:.6g}",
    )


# ----------------------------------------------------------------------------
# Accuracy reference
# ----------------------------------------------------------------------------


class _Reference:
    """numba_opt/float64 outputs per (problem, regularizer), computed lazily."""

    def __init__(self, max_cells: int, mem_fraction: float) -> None:
        self.max_cells = max_cells
        self.mem_fraction = mem_fraction
        self._key = None
        self._value: dict | None = None
        self._backend: Backend | None = None

    def get(self, problem: Problem, regularizer: str, gamma: float, z: np.ndarray) -> dict | None:
        key = (problem.constraint, problem.batch, problem.n, problem.capacity, problem.seed, regularizer, gamma)
        if key == self._key:
            return self._value
        self._key, self._value = key, None
        cells = problem.batch * (problem.n + 1) * (problem.capacity + 1)
        if cells > self.max_cells or table_bytes("step", problem.batch, problem.n, problem.capacity, 8) > memory_budget(
            "cpu", self.mem_fraction
        ):
            return None
        self._value = self._compute(problem, regularizer, gamma, z)
        return self._value

    def _compute(self, problem: Problem, regularizer: str, gamma: float, z: np.ndarray) -> dict:
        if self._backend is None:
            self._backend = get_backend("numba_opt", dtype="float64", threads=None)
        b = self._backend
        state = b.layer(b.value(b.prepare(problem), regularizer, gamma))
        value = {"value": state.v_final, "layer": state.y, "vjp": b.vjp(state, z)}
        value["step"] = value["vjp"]
        return value


# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    try:
        import torch

        return isinstance(exc, torch.cuda.OutOfMemoryError)
    except ImportError:  # pragma: no cover
        return False


class CudaContextLost(RuntimeError):
    """A device fault (e.g. an illegal memory access) left the CUDA context unusable."""


def _release_device_memory(device: str) -> None:
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def _safe_release(device: str) -> None:
    """Release memory without letting a broken CUDA context hide the current row."""
    try:
        _release_device_memory(device)
    except Exception:  # noqa: BLE001 - reported through _device_alive / the next row
        pass


def _device_alive(device: str) -> bool:
    """False once a sticky CUDA error has broken the context of this process."""
    if device != "cuda":
        return True
    try:
        import torch

        torch.cuda.synchronize()
        return True
    except Exception:  # noqa: BLE001
        return False


def _group_key(case: Case):
    return (case.variant, case.constraint, case.regularizer, case.batch, case.n, case.capacity, case.seed, case.gamma)


def run_cases(
    cases: list[Case],
    out_csv: Path,
    *,
    resume: bool,
    max_call_s: float,
    mem_fraction: float,
    min_total_s: float = 0.5,
    reference_max_cells: int = 500_000_000,
    run_id: str | None = None,
    retry: set[str] | frozenset[str] = frozenset(),
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Run ``cases`` and append rows to ``out_csv``. Returns status counts.

    With ``resume``, rows already in the file are kept and skipped, except
    rows whose status is in ``retry``, which are removed and run again.
    """
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    done = _repair_and_read_keys(out_csv, retry=set(retry)) if resume else set()
    faults = FaultMemory.from_csv(out_csv) if resume else FaultMemory()
    if not resume or not out_csv.exists() or out_csv.stat().st_size == 0:
        with out_csv.open("w", newline="") as f:
            csv.writer(f).writerow(CSV_COLUMNS)

    counts = {s: 0 for s in STATUSES}
    skipper = SeriesSkipper()
    reference = _Reference(reference_max_cells, mem_fraction)
    backends: dict[Variant, Backend | BackendUnavailable] = {}
    todo = [c for c in cases if _case_key(c) not in done]
    total, finished, start = len(todo), 0, time.perf_counter()
    if len(todo) < len(cases):
        log(f"resume: {len(cases) - len(todo)} rows already present, {len(todo)} to run")

    with out_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)

        def emit(row: dict) -> None:
            nonlocal finished
            writer.writerow(row)
            f.flush()
            counts[row["status"]] += 1
            finished += 1
            elapsed = time.perf_counter() - start
            eta = elapsed / finished * (total - finished)
            log(
                f"[{finished}/{total} eta {eta / 60:.1f} min] {row['backend']}/{row['device']}/{row['dtype']}"
                f"/{row['threads'] or '-'}T {row['constraint']} {row['regularizer']} {row['op']}"
                f" B={row['batch']} n={row['n']} C={row['capacity']} S={row['num_samples']}"
                f" -> {row['status']} {row['median_ms'] and row['median_ms'] + ' ms'}"
            )

        for _, group_iter in itertools.groupby(todo, key=_group_key):
            group = list(group_iter)
            _run_group(group, emit, backends, skipper, reference, run_id, max_call_s, mem_fraction, min_total_s, faults)
    return counts


def _run_group(group, emit, backends, skipper, reference, run_id, max_call_s, mem_fraction, min_total_s, faults):
    first = group[0]
    variant = first.variant
    itemsize = 4 if variant.dtype == "float32" else 8

    if variant not in backends:
        try:
            backends[variant] = get_backend(variant.backend, device=variant.device, dtype=variant.dtype, threads=variant.threads)
        except BackendUnavailable as exc:
            backends[variant] = exc
    backend = backends[variant]
    if isinstance(backend, BackendUnavailable):
        for case in group:
            row = _base_row(case, run_id, itemsize)
            row.update(status="unavailable", error=_one_line(backend))
            emit(row)
        return

    problem = make_problem(first.constraint, first.batch, first.n, first.capacity, first.seed)
    z_np = np.random.default_rng(first.seed + 1).standard_normal((first.batch, first.n))
    budget = memory_budget(variant.device, mem_fraction)
    cuda = variant.device == "cuda"
    outputs: dict[str, object] = {}  # op -> last output (DPState or array)
    status_by_op: dict[str, str] = {}
    for faulted in faults.faulted_ops.get(_case_strings(first)[0], ()):
        status_by_op[faulted] = "faulted"
    inputs = z = None

    try:
        for case in group:
            row = _base_row(case, run_id, itemsize, backend.resident_tables(case.op))
            op = case.op
            upstream = UPSTREAM.get(op)
            failure = None
            fn = None
            lost_after_measuring = False
            if faults.skipper.should_skip(_case_strings(case)[1], case.size()):
                row.update(status="skipped_fault", error="a smaller config of this series lost the CUDA context")
            elif any(status_by_op.get(d) in ("faulted", "skipped_fault") for d in FAULT_DEPENDS[op]):
                row.update(status="skipped_fault", error="an op this one depends on lost the CUDA context")
            elif skipper.should_skip(case.series(), case.size()):
                row.update(status="skipped_time", error="a smaller config of this series exceeded the time limit")
            elif upstream and status_by_op.get(upstream) in ("timeout_single", "skipped_time"):
                row.update(status="skipped_time", error=f"upstream op {upstream!r} exceeded the time limit")
            elif int(row["est_table_bytes"]) > budget:
                row.update(
                    status="oom_predicted",
                    error=f"needs about {int(row['est_table_bytes']) / 2**30:.2f} GiB, budget {budget / 2**30:.2f} GiB",
                )
            else:
                try:
                    if inputs is None:
                        inputs = backend.prepare(problem)
                        z = backend.to_device(z_np)
                        backend.warm_up(inputs, first.regularizer, first.gamma)
                    _ensure_upstream(op, backend, inputs, case, outputs)
                    fn = _make_call(op, backend, inputs, z, case, outputs)
                    if cuda:
                        import torch

                        torch.cuda.reset_peak_memory_stats()
                    result = time_callable(
                        fn, synchronize=backend.synchronize, cuda=cuda, max_call_s=max_call_s, min_total_s=min_total_s
                    )
                    _fill_timing(row, result)
                    row["backend_config"] = backend.describe(op)
                    row["status"] = "ok"
                    if cuda:
                        peak = torch.cuda.max_memory_allocated()
                        row["peak_mem_bytes"] = peak
                        if peak > torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory:
                            # Windows drivers may spill to system memory instead of failing.
                            row.update(status="oom", error="peak memory exceeded device memory (driver system-memory fallback)")
                    if result.timed_out:
                        row["status"] = "timeout_single"
                        skipper.mark_slow(case.series(), case.size())
                    if row["status"] == "ok":
                        try:
                            _fill_errors(row, op, backend, outputs, reference, problem, case, z_np)
                        except Exception:  # noqa: BLE001 - accuracy is optional, the timing stands
                            gc.collect()
                            lost_after_measuring = not _device_alive(variant.device)
                except Exception as exc:  # noqa: BLE001 - every failure becomes a row
                    failure = ("oom", type(exc).__name__) if _is_oom(exc) else ("error", f"{type(exc).__name__}: {exc}")
                if failure is not None:
                    # Outside the except block, so the traceback no longer pins the failed frames.
                    fn = None
                    outputs.clear()
                    row.update(status=failure[0], error=_one_line(failure[1]))
                    if failure[0] == "error" and not _device_alive(variant.device):
                        # Keep the failing row, marked so a resumed run skips what depends on it,
                        # then stop: every later CUDA call in this process would fail.
                        row["error"] = _one_line(CONTEXT_LOST_PREFIX + failure[1])
                        emit(row)
                        raise CudaContextLost(row["error"])
                    _safe_release(variant.device)
                if lost_after_measuring:
                    emit(row)  # the measurement itself completed
                    raise CudaContextLost("lost after measuring the previous config")
            fn = None
            status_by_op.setdefault(op, row["status"])
            emit(row)
    finally:
        outputs.clear()
        del inputs, z
        release = getattr(backend, "release", None)
        if release is not None:
            try:
                release()  # e.g. a captured CUDA graph and its memory pool (torch_graph)
            except Exception:  # noqa: BLE001 - a broken context is reported by _device_alive below
                pass
        _safe_release(variant.device)
    # A sticky error swallowed above must stop this process here, not be blamed on the next config.
    if not _device_alive(variant.device):
        raise CudaContextLost("lost while finishing a config")


def _ensure_upstream(op, backend, inputs, case, outputs) -> None:
    """Compute (untimed) the DP state an op needs if no timed op produced it."""
    if op in ("layer", "sample") and "value" not in outputs:
        outputs["value"] = backend.value(inputs, case.regularizer, case.gamma)
    if op == "vjp" and "layer" not in outputs:
        if "value" not in outputs:
            outputs["value"] = backend.value(inputs, case.regularizer, case.gamma)
        outputs["layer"] = backend.layer(outputs["value"])


def _make_call(op, backend, inputs, z, case, outputs) -> Callable[[], None]:
    if op == "value":
        def call():
            outputs["value"] = None  # free the previous tables before allocating new ones
            outputs["value"] = backend.value(inputs, case.regularizer, case.gamma)
    elif op == "layer":
        state = outputs["value"]

        def call():
            outputs["layer"] = None
            outputs["layer"] = backend.layer(state)
    elif op == "sample":
        state = outputs["value"]

        def call():
            outputs["sample"] = None
            outputs["sample"] = backend.sample(state, case.num_samples, case.seed)
    elif op == "vjp":
        state = outputs["layer"]

        def call():
            outputs["vjp"] = None
            outputs["vjp"] = backend.vjp(state, z)
    elif op == "step":
        # Free the cached tables first so step's own allocations fit.
        outputs.clear()

        def call():
            outputs["step"] = None
            outputs["step"] = backend.step(inputs, z, case.regularizer, case.gamma)
    else:
        raise ValueError(f"unknown op {op!r}")
    return call


def _fill_errors(row, op, backend, outputs, reference, problem, case, z_np) -> None:
    column = ERROR_COLUMN.get(op)
    if column is None:
        return
    ref = reference.get(problem, case.regularizer, case.gamma, z_np)
    if ref is None:
        return
    out = outputs[op]
    if op == "value":
        out = out.v_final
    elif op == "layer":
        out = out.y
    got = backend.to_numpy(out).astype(np.float64)
    err = float(np.max(np.abs(got - ref[op]))) if got.size else 0.0
    row[column] = f"{err:.3e}" if math.isfinite(err) else "inf"


# ----------------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------------


def resolve_gpu_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _update_env(out_dir: Path, env: dict, run_id: str, keep_history: bool) -> None:
    path = out_dir / "env.json"
    runs = []
    if keep_history and path.exists():
        try:
            runs = json.loads(path.read_text()).get("runs", [])
        except (json.JSONDecodeError, OSError):
            runs = []
    runs.append(
        {
            "run_id": run_id,
            "timestamp": env["timestamp"],
            "git_commit": env["git_commit"],
            "git_dirty": env["git_dirty"],
            "cli_args": env["cli_args"],
            "packages": env["packages"],
        }
    )
    path.write_text(json.dumps({**env, "runs": runs}, indent=2) + "\n")


def run(
    suites: list[str],
    *,
    out_root: Path,
    tag: str | None,
    device: str,
    backends: set[str] | None,
    resume: bool,
    max_call_s: float,
    mem_fraction: float,
    min_total_s: float = 0.5,
    retry: set[str] | frozenset[str] = frozenset(),
    cli_args: dict | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Run suites into ``out_root/<tag>/`` and return that directory.

    Without ``resume`` the selected rows are replaced: every row when no
    ``backends`` filter is given, otherwise only the rows of those backends
    (rows of other backends are kept).
    """
    env = collect_env(cli_args or {})
    tag = tag or device_tag(env)
    out_dir = Path(out_root) / tag
    if resume or backends:
        # Fail before hours of work, not when a later suite's file is opened.
        for suite in suites:
            check_header(out_dir / SUITE_FILES[suite])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = new_run_id()
    _update_env(out_dir, env, run_id, keep_history=resume or bool(backends))
    gpu_device = resolve_gpu_device(device)
    log(f"results -> {out_dir} (run {run_id}, gpu device {gpu_device})")
    for suite in suites:
        cases = build_suite(suite, gpu_device=gpu_device, max_threads=env["numba_num_threads"])
        if backends:
            cases = [c for c in cases if c.variant.backend in backends]
        log(f"suite {suite}: {len(cases)} cases")
        if not cases:
            log(f"suite {suite}: nothing to run (check --backends)")
            continue
        out_csv = out_dir / SUITE_FILES[suite]
        if backends and not resume:
            _repair_and_read_keys(out_csv, drop_backends=backends)
        counts = run_cases(
            cases,
            out_csv,
            resume=resume or bool(backends),
            max_call_s=max_call_s,
            mem_fraction=mem_fraction,
            min_total_s=min_total_s,
            run_id=run_id,
            retry=retry,
            log=log,
        )
        log(f"suite {suite} done: " + ", ".join(f"{k}={v}" for k, v in counts.items() if v))
    return out_dir
