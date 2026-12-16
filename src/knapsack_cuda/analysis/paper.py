"""Figures, numbers and tables of the MiniConf paper (``docs/paper``), all computed from ``results/``.

``write_paper_artifacts`` is called by the last section of ``notebooks/evaluation.ipynb``. It writes

* ``figures/*.pdf``: the data figures, drawn at print size (3.33 in or 7 in wide, text of at least 8 pt),
* ``generated/numbers.tex``: every measured number of the text as a macro, used as ``\\pn{key}``,
* ``generated/tab_*.tex``: the results tables (``tabular`` environments, captions stay in the paper).

Speedups over the CPU use, for every case, the fastest measured Numba-Opt run (1, 8, 12 or all threads) of
at least the precision of the GPU variant (``cpu_best``). Rows of the follow-up suite (``followup_a`` and
``followup_b``) repeat the training steps of suites A and B with more variants, and count as rows of the
suite they repeat wherever cases are compared.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from knapsack_cuda.analysis.load import ablation_ratios, ok_rows, profile_summary, shape_label
from knapsack_cuda.analysis.plots import (
    DIVERGING,
    MUTED,
    TEXT,
    apply_style,
    backend_color,
)
from knapsack_cuda.backends import CUDA_BACKENDS
from knapsack_cuda.backends._tuning import GRID_COLUMNS_PER_BLOCK, GRID_MIN_WIDTH
from knapsack_cuda.bench.suites import ABLATION_SHAPES

COLUMN = 3.33  # inches, one column of the ACM sigplan format
PAGE = 7.0  # inches, both columns
LEVELS = dict(zip(CUDA_BACKENDS, ("L0", "L1", "L2", "L3", "L4")))
NAMES = {**LEVELS, "numba_opt": "Numba-Opt", "numba_ref": "Official", "torch_naive": "PyTorch",
         "torch_graph": "PyTorch graph", "cuda_v2_heuristic": "L3 fixed", "cuda_v3_heuristic": "L4 fixed"}  # fmt: skip
PRECISION = {"float32": "FP32", "float64": "FP64"}
CASE = ["suite", "constraint", "regularizer", "op", "batch", "n", "capacity", "num_samples"]
# Facts about the machine that env.json does not record (reported by the authors who ran the benchmarks).
HOST_FACTS = {"os": "Windows 11, WSL2, Ubuntu 22.04", "nvcc": "12.6 (V12.6.85)", "gxx": "11.4.0"}
TIE_EPS = 1e-12
SHAPE_KEY = ["suite", "constraint", "regularizer", "batch", "n", "capacity", "dtype"]
TIE_GAMMA = 5.0  # the temperature of the benchmark
TIE_GAMMA_SHIFT = 2.0**-10  # moves gamma off the integers, so delta = +-gamma no longer occurs exactly
SHAPE_IDS = {shape: f"S{i + 1}" for i, shape in enumerate(ABLATION_SHAPES)}
TIE_SHAPE = ("knapsack", 4096, 50, 137)
FOLLOWUP_PREFIX = "followup_"
# Fixed and tuned launches are compared on steps of at least this many milliseconds. Shorter steps vary
# by tens of percent between the two runs even when both use the same launch, longer ones by about 1%.
HEUR_MIN_MS = 1.0
# L4 against L3 with identical launches: very short steps (host work shows) and longer ones (it does not).
TINY_MS, LONGER_MS = 0.1, 0.2
# Suite A regions quoted by the paper: large problems, and the sizes of the original Knapsack experiments.
BIG_BATCH, BIG_N = 256, 100
ORIG_BATCH, ORIG_MAX_N = 32, 100
# Rows of the summary table that split the Suite A Knapsack cases into these two regimes.
REGIMES = {
    "big": ("Large", lambda r: (r["batch"] >= BIG_BATCH) & (r["n"] >= BIG_N)),
    "orig": ("Original", lambda r: (r["batch"] == ORIG_BATCH) & (r["n"] <= ORIG_MAX_N)),
}
PYTORCH = ("torch_naive", "torch_graph")


# -- formatting ---------------------------------------------------------------------------------
def fmt_x(value: float) -> str:
    """Speedups and ratios: two significant digits below 10 (trailing zeros kept, 0.40), whole numbers above."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if abs(value) >= 9.95:
        return fmt_int(round(value))
    return f"{value:#.2g}".rstrip(".")


def fmt_ms(value: float) -> str:
    """Times: three significant digits below 1000 ms, whole milliseconds above (thin-space separator from
    five digits on)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if value >= 1000:
        return fmt_int(round(value))
    return f"{float(f'{value:.3g}'):g}"


def fmt_pct(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.0f}"


def fmt_int(value: float) -> str:
    """Integers, with a thin-space thousands separator from five digits on (4096, 30\\,000)."""
    if abs(int(value)) < 10_000:
        return str(int(value))
    return f"{int(value):,}".replace(",", "\\,")


def fmt_sci(value: float, digits: int = 2) -> str:
    """``$4.7\\times10^{-14}$`` (``0`` for zero)."""
    if value is None or not np.isfinite(value):
        return "n/a"
    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10**exponent
    text = f"{mantissa:.{digits - 1}f}"
    if text.startswith("10"):
        mantissa, exponent = mantissa / 10, exponent + 1
        text = f"{mantissa:.{digits - 1}f}"
    if exponent == 0:
        return f"${text}$"
    if text in ("1", "1.0"):
        return f"$10^{{{exponent}}}$"
    return f"${text}\\times10^{{{exponent}}}$"


# -- data selection -----------------------------------------------------------------------------
def _tagged(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    return df[df["device_tag"] == tag] if "device_tag" in df.columns else df


def _base_suites(df: pd.DataFrame) -> pd.DataFrame:
    """Follow-up rows relabelled with the suite they repeat (``followup_a`` becomes ``a``)."""
    if "suite" not in df.columns:
        return df
    base = df["base_suite"] if "base_suite" in df.columns else df["suite"].astype("string").str.removeprefix(FOLLOWUP_PREFIX)
    return df.assign(suite=base.astype(object))


def _cases(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Measured rows of one machine, follow-up rows under the suite they repeat."""
    return ok_rows(_base_suites(_tagged(df, tag)))


def cpu_best(df: pd.DataFrame, tag: str, backend: str = "numba_opt") -> pd.DataFrame:
    """Per case and target precision, the fastest measured run of a CPU backend that is at least as precise.

    Every measured thread count counts (suites A and B together with their follow-up runs). For FP64 this
    is the fastest FP64 run. For FP32 it is the fastest run in FP32 or FP64, because an FP64 result serves
    wherever an FP32 one does.
    Columns: ``CASE + ["dtype", "cpu_ms", "cpu_threads", "cpu_dtype"]``.
    """
    columns = [*CASE, "dtype", "cpu_ms", "cpu_threads", "cpu_dtype"]
    ok = _cases(df, tag)
    rows = ok[(ok["backend"] == backend) & (ok["device"] == "cpu")]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    best = rows.loc[rows.groupby([*CASE, "dtype"])["median_ms"].idxmin()][[*CASE, "dtype", "median_ms", "threads"]]
    best = best.rename(columns={"median_ms": "cpu_ms", "threads": "cpu_threads"}).assign(cpu_dtype=best["dtype"])
    fp64 = best[best["dtype"] == "float64"]
    as_fp32 = fp64.assign(dtype="float32")
    both = pd.concat([best, as_fp32], ignore_index=True)
    out = both.loc[both.groupby([*CASE, "dtype"])["cpu_ms"].idxmin()]
    return out[columns].reset_index(drop=True)


def gpu_speedups(df: pd.DataFrame, tag: str, backends: Iterable[str], op: str = "step") -> pd.DataFrame:
    """Speedup of GPU variants over the best Numba-Opt run of at least their precision (``cpu_best``), per case."""
    ok = _cases(df, tag)
    gpu = ok[ok["backend"].isin(list(backends)) & (ok["device"] == "cuda") & (ok["op"] == op)]
    merged = gpu.merge(cpu_best(df, tag), on=[*CASE, "dtype"], how="inner")
    merged["speedup"] = merged["cpu_ms"] / merged["median_ms"]
    return merged


def pair_speedups(df: pd.DataFrame, tag: str, backend: str, over: str | Iterable[str], op: str = "step") -> pd.DataFrame:
    """Speedup of ``backend`` over ``over`` (both GPU) on the same case and precision.

    ``over`` may name several backends, then each case uses the fastest of them that was measured.
    Columns ``backend_config`` and ``over_config`` hold the launch of each side.
    """
    over = [over] if isinstance(over, str) else list(over)
    ok = _cases(df, tag)
    ok = ok[(ok["op"] == op) & (ok["device"] == "cuda")]
    a = ok[ok["backend"] == backend][[*CASE, "dtype", "median_ms", "backend_config"]]
    b = ok[ok["backend"].isin(over)]
    b = b.loc[b.groupby([*CASE, "dtype"])["median_ms"].idxmin()] if not b.empty else b
    b = b[[*CASE, "dtype", "median_ms", "backend_config"]].rename(columns={"median_ms": "over_ms", "backend_config": "over_config"})
    merged = a.merge(b, on=[*CASE, "dtype"])
    merged["speedup"] = merged["over_ms"] / merged["median_ms"]
    return merged


def _launch(labels: pd.Series) -> pd.Series:
    """The launch of a ``backend_config`` label (``block256``, ``warp32``, ``grid98x1024``) without the
    ``rows=`` and ``groups=`` details that also depend on the kernel family."""
    return labels.astype("string").str.split().str[0]


def _one(df: pd.DataFrame, **eq) -> pd.Series | None:
    sub = df
    for column, value in eq.items():
        sub = sub[sub[column] == value]
    return None if sub.empty else sub.iloc[0]


# |delta| at which the pick probability of a sparse regularizer reaches 0 or 1, in units of gamma
# (dp_cells.h: Gini q = clip((gamma - delta) / (2 gamma), 0, 1), 1.5-Tsallis saturates at |delta| = 2 gamma).
SATURATION = {"gini": 1.0, "tsallis": 2.0}
BOUNDARY_TOL = 1e-12


def _coincidences(
    V, E, theta, weights, capacity: int, edge: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per instance: does a cell with nonzero marginal probability ``E`` have ``delta`` at the saturation
    boundary ``|delta| = edge`` (first array), at ``delta = +edge``, where the pick probability goes to 0
    (second array), or at ``delta = 0`` (third array), up to ``BOUNDARY_TOL``?

    The tolerance absorbs rounding: in the benchmark, live cells lie within about 3e-14 of the boundary or
    more than 4e-8 away from it. Near ``delta = 0`` a few live cells lie between 1e-13 and 1e-8, real near
    ties that the tolerance does not count.

    ``delta = V[i-1, c] - (theta_i + V[i-1, c - w_i])`` is the difference between skipping and picking item
    ``i`` in cell ``(i, c)``. Only cells with ``E > 0`` enter the VJP.
    """
    batch, n = theta.shape
    cols = np.arange(capacity + 1)
    at_edge = np.zeros(batch, dtype=bool)
    at_upper = np.zeros(batch, dtype=bool)
    at_zero = np.zeros(batch, dtype=bool)
    for i in range(1, n + 1):
        src = cols[None, :] - weights[:, i - 1][:, None]
        prev = V[:, i - 1, :]
        with np.errstate(invalid="ignore"):
            pick = theta[:, i - 1][:, None] + np.take_along_axis(prev, np.clip(src, 0, None), axis=1)
            delta = prev - pick
            live = (src >= 0) & (E[:, i, :] > 0) & np.isfinite(delta)
            at_zero |= (live & (np.abs(delta) < BOUNDARY_TOL)).any(axis=1)
            if edge is not None:
                at_edge |= (live & (np.abs(np.abs(delta) - edge) < BOUNDARY_TOL)).any(axis=1)
                at_upper |= (live & (np.abs(delta - edge) < BOUNDARY_TOL)).any(axis=1)
    return at_edge, at_upper, at_zero


def tie_sensitivity(
    regularizer: str, *, shape=TIE_SHAPE, eps: float = TIE_EPS, seed: int = 3, gamma: float = TIE_GAMMA
) -> dict:
    """How much the reference VJP (Numba-Opt, FP64) moves when ``theta`` moves by about ``eps``, and why.

    The benchmark's ``theta`` are integers and ``gamma`` is 5, so the difference ``delta`` between skipping
    and taking an item often equals special values up to rounding. For the sparse regularizers the pick
    probability saturates at 0 or 1 at ``|delta| = SATURATION * gamma``. The Gini probability is piecewise
    linear, so its derivative, and with it the VJP, jumps there. The 1.5-Tsallis derivative goes to 0
    continuously, as ``sqrt(q)`` at ``delta = 2 gamma``. There, however, ``q = (1 + c sqrt(2 - c^2)) / 2`` with
    ``c`` close to -1 cancels in FP64, so a cell on that boundary up to rounding gets ``q = 0`` or ``q = 2^-54``
    from its last bit, and the computed derivative jumps between 0 and ``2^-27 / gamma``, about 1.5e-9. On the
    ``q -> 1`` side ``q`` rounds to exactly 1 and does not flip. Running with ``gamma`` off the integers
    removes the boundary cells and leaves the cells with ``delta = 0``.

    Returns the largest VJP change, the share of instances whose VJP changes by more than ``1e-6``, the
    largest change of the layer output ``y`` and, for the sparse regularizers, the share of instances with
    a live cell at the saturation boundary, at its ``q -> 0`` side ``delta = +SATURATION * gamma`` or at
    ``delta = 0``, and the share of the changed instances that have a boundary cell.
    """
    from knapsack_cuda.backends import get_backend
    from knapsack_cuda.problems import Problem, case_seed, make_problem

    constraint, batch, n, capacity = shape
    backend = get_backend("numba_opt", dtype="float64")
    problem = make_problem(constraint, batch, n, capacity, case_seed(constraint, batch, n, capacity))
    z = np.random.default_rng(case_seed(constraint, batch, n, capacity) + 1).standard_normal((batch, n))
    noise = eps * np.random.default_rng(seed).standard_normal(problem.theta.shape)
    moved = Problem(problem.theta + noise, problem.weights, problem.capacity, problem.constraint, problem.seed)

    def run(p):
        state = backend.layer(backend.value(backend.prepare(p), regularizer, gamma))
        return state, backend.to_numpy(backend.vjp(state, backend.to_device(z))), backend.to_numpy(state.y)

    (state, vjp0, y0), (_, vjp1, y1) = run(problem), run(moved)
    change = np.abs(vjp0 - vjp1)
    changed = change.max(axis=1) > 1e-6
    result = {
        "max_vjp_change": float(change.max()),
        "share_changed": float(changed.mean()),
        "max_y_change": float(np.abs(y0 - y1).max()),
    }
    if regularizer in SATURATION:
        at_edge, at_upper, at_zero = _coincidences(
            backend.to_numpy(state.V), backend.to_numpy(state.E), np.asarray(problem.theta, dtype=float),
            np.asarray(problem.weights), capacity, SATURATION[regularizer] * gamma,
        )  # fmt: skip
        result.update(
            share_at_edge=float(at_edge.mean()),
            share_at_upper=float(at_upper.mean()),
            share_at_zero=float(at_zero.mean()),
            changed_at_edge=float(at_edge[changed].mean()) if changed.any() else math.nan,
        )
    return result


def tie_checks(*, gamma: float = TIE_GAMMA, **kwargs) -> dict:
    """The perturbation checks quoted by the paper: every regularizer at ``gamma``, and Gini with ``gamma``
    moved off the integers (key ``ginishift``)."""
    checks = {reg: tie_sensitivity(reg, gamma=gamma, **kwargs) for reg in ("shannon", "gini", "tsallis")}
    checks["ginishift"] = tie_sensitivity("gini", gamma=gamma + TIE_GAMMA_SHIFT, **kwargs)
    return checks


# -- numbers ------------------------------------------------------------------------------------
class Numbers(dict):
    """key -> (formatted value, provenance comment)."""

    def put(self, key: str, value: str, why: str) -> None:
        if not all(c.isalnum() or c in ".-" for c in key):
            raise ValueError(f"bad number key {key!r}")
        self[key] = (value, why)


def _summary_stats(sp: pd.Series) -> dict:
    return {
        "median": float(sp.median()) if len(sp) else math.nan,
        "max": float(sp.max()) if len(sp) else math.nan,
        "min": float(sp.min()) if len(sp) else math.nan,
        "slow": float((sp < 1).mean() * 100) if len(sp) else math.nan,
        "cases": len(sp),
    }


WORKLOADS = [("a.knap", "a", "knapsack"), ("a.topk", "a", "topk"), ("b.knap", "b", "knapsack")]


HEADLINE = {"cuda_v1": "l0", "cuda_v2": "l3", "cuda_v3": "l4", "torch_naive": "pt", "torch_graph": "ptg",
            "cuda_v2_heuristic": "l3h", "cuda_v3_heuristic": "l4h"}  # fmt: skip


def headline_stats(df: pd.DataFrame, tag: str) -> dict:
    """(workload, backend, dtype) -> stats of the ``step`` speedup over the best CPU run."""
    sp = gpu_speedups(df, tag, list(HEADLINE))
    out = {}
    for key, suite, constraint in WORKLOADS:
        for (backend, dtype), rows in sp[(sp["suite"] == suite) & (sp["constraint"] == constraint)].groupby(
            ["backend", "dtype"]
        ):
            out[(key, backend, dtype)] = _summary_stats(rows["speedup"])
    return out


def paper_numbers(
    df: pd.DataFrame,
    env: dict,
    profile: pd.DataFrame,
    profile_env: dict,
    tag: str,
    tie: dict | None = None,
    latency: dict | None = None,
) -> Numbers:
    """Every measured number the paper quotes, formatted for LaTeX, with its provenance."""
    nums = Numbers()
    tagged = _tagged(df, tag)

    # Platform and method.
    gib = 2**30
    nums.put("env.gpu", str(env.get("gpu_name", "n/a")).replace("NVIDIA GeForce ", ""), "env.json gpu_name")
    nums.put("env.sms", str(env.get("gpu_sm_count", "n/a")), "env.json gpu_sm_count")
    nums.put("env.gpumem", f"{env.get('gpu_memory_bytes', 0) / gib:.0f}", "env.json gpu_memory_bytes (GiB)")
    nums.put("env.cc", str(env.get("gpu_compute_capability", "n/a")), "env.json gpu_compute_capability")
    nums.put("env.driver", str(env.get("driver_version", "n/a")), "env.json driver_version")
    cpu = str(env.get("cpu_model", "n/a")).replace("(R)", "").replace("(TM)", "")
    nums.put("env.cpu", " ".join(cpu.split()), "env.json cpu_model")
    nums.put("env.cores", str(env.get("cpu_logical_cores", "n/a")), "env.json cpu_logical_cores")
    nums.put("env.pcores", str(env.get("cpu_p_cores", "n/a")), "env.json cpu_p_cores")
    nums.put("env.ram", f"{env.get('ram_bytes', 0) / gib:.1f}", "env.json ram_bytes (GiB visible to WSL2)")
    nums.put("env.threads", str(env.get("numba_num_threads", "n/a")), "env.json numba_num_threads")
    packages = env.get("packages", {})
    nums.put("env.torch", str(packages.get("torch", "n/a")).split("+")[0], "env.json packages.torch")
    nums.put("env.numba", str(packages.get("numba", "n/a")), "env.json packages.numba")
    nums.put("env.numpy", str(packages.get("numpy", "n/a")), "env.json packages.numpy")
    nums.put("env.python", str(env.get("python", "n/a")), "env.json python")
    nums.put("env.cuda", str(env.get("torch_cuda_version", "n/a")), "env.json torch_cuda_version")
    nums.put("env.layer", str(env.get("numba_threading_layer", "n/a")), "env.json numba_threading_layer")
    ncu = str((profile_env or {}).get("ncu_version", "n/a"))
    nums.put("env.ncu", re.sub(r"\.0$", "", ncu), "profile_env.json ncu_version")
    args = env.get("cli_args", {})
    nums.put("method.maxcall", f"{args.get('max_call_seconds', 60):g}", "env.json cli_args.max_call_seconds")
    nums.put("method.mintotal", f"{args.get('min_total_seconds', 0.5):g}", "env.json cli_args.min_total_seconds")
    nums.put("method.memfrac", f"{100 * args.get('mem_fraction', 0.8):.0f}", "env.json cli_args.mem_fraction (%)")
    errors = tagged["error"] if "error" in tagged.columns else pd.Series(pd.NA, dtype="string", index=tagged.index)
    budgets = errors.astype("string").str.extract(r"budget ([0-9.]+) GiB")[0].astype(float)
    for device, name in (("cuda", "gpu"), ("cpu", "cpu")):
        on = budgets[(tagged["device"] == device) & budgets.notna()] if "device" in tagged.columns else budgets.iloc[:0]
        if len(on):
            nums.put(f"method.budget.{name}.min", f"{on.min():.0f}", f"smallest memory budget (GiB) in the reasons of unmeasured {device} rows")
            nums.put(f"method.budget.{name}.max", f"{on.max():.0f}", f"largest memory budget (GiB) of unmeasured {device} rows")
    for suite in ("a", "b", "ablation", "cpu_scaling"):
        nums.put(f"cases.{suite.replace('_', '')}", fmt_int((tagged["suite"] == suite).sum()), f"rows of suite {suite}")
    nums.put("cases.total", fmt_int(len(tagged)), "rows of all suites")
    nums.put("cases.measured", fmt_int((tagged["status"] == "ok").sum()), "rows of all suites with status ok")
    shapes = tagged[tagged["suite"].isin(["a", "b"])].drop_duplicates(["suite", "constraint", "batch", "n", "capacity"])
    nums.put("cases.shapes", fmt_int(len(shapes)), "distinct (suite, constraint, B, n, C) of suites a and b")
    stepped = _base_suites(ok_rows(tagged))
    stepped = stepped[stepped["suite"].isin(["a", "b"]) & (stepped["op"] == "step")]
    measured = stepped.drop_duplicates(["suite", "constraint", "batch", "n", "capacity"])
    nums.put("cases.shapes.measured", fmt_int(len(measured)), "those shapes with at least one measured training step")
    followup = tagged["suite"].astype("string").str.startswith(FOLLOWUP_PREFIX)
    nums.put("cases.followup", fmt_int(followup.sum()), "rows of the follow-up suite")

    # Headline speedups of the training step.
    stats = headline_stats(df, tag)
    for (key, backend, dtype), st in stats.items():
        name = HEADLINE[backend]
        for stat in ("median", "max", "min"):
            nums.put(f"{key}.{name}.{PRECISION[dtype].lower()}.{stat}", fmt_x(st[stat]),
                     f"{key} step {backend} {dtype} over the fastest numba_opt run of at least {dtype} precision, {stat} of {st['cases']} cases")  # fmt: skip
        nums.put(f"{key}.{name}.{PRECISION[dtype].lower()}.slow", fmt_pct(st["slow"]),
                 f"{key} step {backend} {dtype}: % of cases slower than the fastest numba_opt run of at least {dtype} precision")  # fmt: skip
        if name in ("pt", "ptg"):
            nums.put(f"{key}.{name}.{PRECISION[dtype].lower()}.inv", fmt_x(1 / st["median"]),
                     f"{key} step {backend} {dtype}: median slowdown against the CPU (1 / median speedup)")  # fmt: skip
        nums.put(f"{key}.{name}.{PRECISION[dtype].lower()}.cases", str(st["cases"]), f"{key} {backend} {dtype} cases")
    allsp = gpu_speedups(df, tag, ["cuda_v3"])
    for dtype in ("float32", "float64"):
        rows = allsp[(allsp["suite"] == "a") & (allsp["dtype"] == dtype)]["speedup"]
        nums.put(f"a.l4.{PRECISION[dtype].lower()}.slow", fmt_pct((rows < 1).mean() * 100),
                 f"suite a step cuda_v3 {dtype}: % slower than best numba_opt")  # fmt: skip
    batch_stats = {}
    for key, suite, constraint in WORKLOADS[:2]:
        rows = allsp[(allsp["suite"] == suite) & (allsp["constraint"] == constraint)]
        for (dtype, batch), group in rows.groupby(["dtype", "batch"]):
            st = _summary_stats(group["speedup"])
            batch_stats[(key, int(batch), dtype)] = st
            p = PRECISION[dtype].lower()
            nums.put(f"{key}.l4.{p}.b{batch}.median", fmt_x(st["median"]), f"{key} step cuda_v3 {dtype} B={batch}: median speedup")
            nums.put(f"{key}.l4.{p}.b{batch}.slow", fmt_pct(st["slow"]), f"{key} step cuda_v3 {dtype} B={batch}: % slower")
    steps = ok_rows(tagged)
    steps = steps[steps["backend"].str.startswith("cuda_v") & (steps["op"] == "step")
                  & steps["suite"].astype("string").str.removeprefix(FOLLOWUP_PREFIX).isin(["a", "b"])]  # fmt: skip
    spread = (steps["p90_ms"] - steps["p10_ms"]) / steps["median_ms"] * 100
    nums.put("var.spread50", fmt_x(spread.median()), "step rows of our CUDA levels (suites a+b and follow-up): median of (p90-p10)/median in %")
    nums.put("var.spread90", fmt_pct(spread.quantile(0.9)), "same rows: 90th percentile of (p90-p10)/median in %")
    short = steps["median_ms"] < 1.0
    nums.put("var.spread90.short", fmt_pct(spread[short].quantile(0.9)), "same, steps under 1 ms only")
    nums.put("var.spread90.long", fmt_x(spread[~short].quantile(0.9)), "same, steps of at least 1 ms only")
    nums.put("var.repeats.min", str(int(tagged.loc[tagged["status"] == "ok", "repeats"].min())), "fewest timed calls of a measured row")
    # PyTorch: L4 over the faster of eager and graph replay, and graph replay over eager.
    l4pt = pair_speedups(df, tag, "cuda_v3", PYTORCH)
    graph = pair_speedups(df, tag, "torch_graph", "torch_naive")
    for key, suite, constraint in WORKLOADS:
        for dtype in ("float32", "float64"):
            p = PRECISION[dtype].lower()
            rows = l4pt[(l4pt["suite"] == suite) & (l4pt["constraint"] == constraint) & (l4pt["dtype"] == dtype)]["speedup"]
            st = _summary_stats(rows)
            for stat in ("median", "max", "min"):
                nums.put(f"{key}.l4pt.{p}.{stat}", fmt_x(st[stat]),
                         f"{key} step cuda_v3 over the faster of torch_naive and torch_graph {dtype}, {stat} of {st['cases']} cases")  # fmt: skip
    # Summary table rows for the Suite A Knapsack regimes: L4 tuned, L4 with the fixed rule, L4 over PyTorch.
    tuned = gpu_speedups(df, tag, ["cuda_v3"])
    fixed = gpu_speedups(df, tag, ["cuda_v3_heuristic"])
    for name, (_label, select) in REGIMES.items():
        for dtype in ("float32", "float64"):
            p = PRECISION[dtype].lower()
            why = f"suite a knapsack {dtype}, regime {name}"

            def pick(frame, why=why, dtype=dtype, select=select):
                sub = frame[(frame["suite"] == "a") & (frame["constraint"] == "knapsack") & (frame["dtype"] == dtype)]
                return sub[select(sub)]["speedup"]

            st = _summary_stats(pick(tuned))
            for stat in ("median", "max"):
                nums.put(f"a.knap.{name}.l4.{p}.{stat}", fmt_x(st[stat]), f"{why}: cuda_v3 {stat} speedup over the best CPU run")
            nums.put(f"a.knap.{name}.l4.{p}.slow", fmt_pct(st["slow"]), f"{why}: % of cuda_v3 cases slower than the CPU")
            nums.put(f"a.knap.{name}.l4.{p}.cases", str(st["cases"]), f"{why}: cuda_v3 cases")
            nums.put(f"a.knap.{name}.l4h.{p}.median", fmt_x(_summary_stats(pick(fixed))["median"]),
                     f"{why}: cuda_v3_heuristic median speedup over the best CPU run")  # fmt: skip
            nums.put(f"a.knap.{name}.l4pt.{p}.median", fmt_x(_summary_stats(pick(l4pt))["median"]),
                     f"{why}: cuda_v3 median speedup over the faster of torch_naive and torch_graph")  # fmt: skip
    eager = gpu_speedups(df, tag, ["torch_naive"])
    for key, suite, constraint in WORKLOADS:
        for dtype in ("float32", "float64"):
            p = PRECISION[dtype].lower()
            rows = graph[(graph["suite"] == suite) & (graph["constraint"] == constraint) & (graph["dtype"] == dtype)]
            for stat, value in (("median", rows["speedup"].median()), ("p10", rows["speedup"].quantile(0.1)),
                                ("p90", rows["speedup"].quantile(0.9))):  # fmt: skip
                nums.put(f"{key}.graphx.{p}.{stat}", fmt_x(value), f"{key} step torch_graph over torch_naive {dtype}, {stat}")
            nums.put(f"{key}.graphx.{p}.cases", fmt_int(len(rows)), f"{key} {dtype}: cases measured by both PyTorch variants")
            e = eager[(eager["suite"] == suite) & (eager["constraint"] == constraint) & (eager["dtype"] == dtype)]
            shared = e.merge(rows[CASE], on=CASE)
            nums.put(f"{key}.pt.{p}.sharedslow", fmt_pct((shared["speedup"] < 1).mean() * 100),
                     f"{key} step torch_naive {dtype}: % slower than the CPU on the cases torch_graph also measured")  # fmt: skip
            nums.put(f"{key}.ptonly.{p}", fmt_int(len(e) - len(shared)), f"{key} {dtype}: cases measured eagerly but not as a graph")

    # Fixed launch rule against tuned launches (steps of at least HEUR_MIN_MS, see HEUR_MIN_MS).
    nums.put("heur.minms", f"{HEUR_MIN_MS:g}", "smallest tuned step time (ms) in the fixed-rule comparison")
    nums.put("rule.gridmin", fmt_int(GRID_MIN_WIDTH), "fixed rule: narrowest row (columns) that gets a grid launch")
    nums.put("rule.cols", fmt_int(GRID_COLUMNS_PER_BLOCK), "fixed rule: columns per 1024-thread block of a grid launch")
    agreement = []
    for tuned in ("cuda_v2", "cuda_v3"):
        level = LEVELS[tuned].lower()
        pair = pair_speedups(df, tag, f"{tuned}_heuristic", tuned)
        pair = pair[pair["suite"].isin(["a", "b"])]
        # A step row records only the launch of the VJP. The tuner chooses value and layer launches separately,
        # while the fixed rule gives one launch to all three, so a pair runs the same launches only if the tuned
        # value and layer launches (from the value and layer rows of the same case) equal the fixed one too.
        families = _cases(df, tag)
        families = families[(families["backend"] == tuned) & families["op"].isin(["value", "layer"])]
        families = families.pivot_table(index=SHAPE_KEY, columns="op", values="backend_config", aggfunc="first")
        pair = pair.merge(families, left_on=SHAPE_KEY, right_index=True, how="left")
        ratio = pair["median_ms"] / pair["over_ms"]  # fixed / tuned
        long = pair["over_ms"] >= HEUR_MIN_MS
        r = ratio[long]
        nums.put(f"heur.{level}.cases", fmt_int(long.sum()), f"{tuned}: cases with a tuned step of at least {HEUR_MIN_MS} ms")
        nums.put(f"heur.{level}.median", fmt_x(r.median()), f"{tuned}: median of fixed/tuned step time on those cases")
        nums.put(f"heur.{level}.p90", fmt_x(r.quantile(0.9)), f"{tuned}: 90th percentile of fixed/tuned")
        nums.put(f"heur.{level}.max", fmt_x(r.max()), f"{tuned}: largest fixed/tuned")
        # The rows=shared|global suffix of a label depends on the family (the fused VJP keeps four rows, value
        # and layer two), so value and layer are compared by their launch token alone.
        fixed = _launch(pair["backend_config"])
        same = ((pair["backend_config"] == pair["over_config"]) & (fixed == _launch(pair["value"]))
                & (fixed == _launch(pair["layer"]))).fillna(False).astype(bool)  # fmt: skip
        nums.put(f"heur.{level}.within", fmt_pct(((r > 1 / 1.1) & (r < 1.1)).mean() * 100), f"{tuned}: % of those cases within 10%")
        nums.put(f"heur.{level}.slower", fmt_pct((r >= 1.1).mean() * 100), f"{tuned}: % of those cases at least 10% slower")
        nums.put(f"heur.{level}.same", fmt_pct(same[long].mean() * 100),
                 f"{tuned}: % of those cases where the fixed rule picks the tuned launches of all three families")  # fmt: skip
        nums.put(f"heur.{level}.diffslower", fmt_pct((ratio[long & ~same] >= 1.1).mean() * 100),
                 f"{tuned}: % of the long cases with other launches where the fixed rule is at least 10% slower")  # fmt: skip
        agree = ratio[long & same]
        if len(agree):
            agreement.append(max(1 - agree.quantile(0.1), agree.quantile(0.9) - 1) * 100)
        bfp64 = r[(pair.loc[long, "suite"] == "b") & (pair.loc[long, "dtype"] == "float64")]
        nums.put(f"heur.{level}.bfp64.median", fmt_x(bfp64.median()), f"{tuned}: median fixed/tuned on the long suite b FP64 cases")
        for dtype in ("float32", "float64"):
            rd = r[pair.loc[long, "dtype"] == dtype]
            nums.put(f"heur.{level}.{PRECISION[dtype].lower()}.median", fmt_x(rd.median()), f"{tuned} {dtype}: median fixed/tuned")
        same_short = pair[~long & same]
        rs = same_short["median_ms"] / same_short["over_ms"]
        nums.put(f"heur.{level}.noise.p10", fmt_x(rs.quantile(0.1)), f"{tuned}: shorter steps with the same launches, 10th percentile of the ratio")
        nums.put(f"heur.{level}.noise.p90", fmt_x(rs.quantile(0.9)), f"{tuned}: same, 90th percentile")
        if tuned == "cuda_v3" and long.any():
            worst = pair[long].loc[r.idxmax()]
            nums.put("heur.worst.ratio", fmt_x(r.max()), "largest fixed/tuned step time of cuda_v3")
            nums.put("heur.worst.prec", PRECISION[worst["dtype"]], "its precision")
            nums.put("heur.worst.suite", str(worst["suite"]).upper(), "its suite")
            nums.put("heur.worst.batch", str(int(worst["batch"])), "its batch size")
            nums.put("heur.worst.n", fmt_int(worst["n"]), "its number of items")
            nums.put("heur.worst.c", fmt_int(worst["capacity"]), "its capacity")
            for side, config in (("fixed", worst["backend_config"]), ("tuned", worst["over_config"])):
                launch = str(config).split()[0]
                if launch.startswith("grid"):
                    blocks, threads = launch[4:].split("x")
                    nums.put(f"heur.worst.{side}.blocks", blocks, f"blocks per instance of the {side} launch ({launch})")
                    nums.put(f"heur.worst.{side}.threads", threads, f"threads per block of the {side} launch ({launch})")

    configs = _cases(df, tag)
    configs = configs[configs["suite"].isin(["a", "b"]) & configs["backend"].isin(["cuda_v2", "cuda_v3"])
                      & configs["op"].isin(["value", "layer", "step"])]  # fmt: skip
    launches = configs.pivot_table(index=[*SHAPE_KEY, "backend"], columns="op", values="backend_config", aggfunc="first")
    times = configs[configs["op"] == "step"].set_index([*SHAPE_KEY, "backend"])["median_ms"]
    if {"cuda_v2", "cuda_v3"} <= set(launches.index.get_level_values("backend")):
        l3l, l4l = launches.xs("cuda_v2", level="backend"), launches.xs("cuda_v3", level="backend")
        both = l3l.index.intersection(l4l.index)
        same_run = (l3l.loc[both] == l4l.loc[both]).all(axis=1)
        t3 = times.xs("cuda_v2", level="backend").reindex(both)
        t4 = times.xs("cuda_v3", level="backend").reindex(both)
        ratio34 = (t4 / t3)[same_run]
        t3s = t3[same_run]
        nums.put("l4l3.tinyms", f"{TINY_MS:g}", "L3 step time (ms) up to which a step counts as very short")
        nums.put("l4l3.longms", f"{LONGER_MS:g}", "L3 step time (ms) from which a step counts as longer")
        nums.put("l4l3.tiny.median", fmt_x(ratio34[t3s <= TINY_MS].median()),
                 "main run, identical launches: median L4/L3 step time for L3 steps of at most 0.1 ms")  # fmt: skip
        nums.put("l4l3.tiny.cases", fmt_int((t3s <= TINY_MS).sum()), "number of those cases")
        nums.put("l4l3.long.median", fmt_x(ratio34[t3s >= LONGER_MS].median()),
                 "main run, identical launches: median L4/L3 step time for L3 steps of at least 0.2 ms")  # fmt: skip
    if agreement:
        nums.put("heur.agree", fmt_pct(max(*agreement, 1.0)),
                 "L3 and L4, long cases with the same launch: largest distance from 1 of the 10th or 90th percentile of fixed/tuned, % (at least 1)")  # fmt: skip

    # CPU baseline: which thread count is fastest (cases where all of 1, 8, 12 and all threads were measured).
    runner_up = {}
    cpu = _cases(df, tag)
    cpu = cpu[(cpu["backend"] == "numba_opt") & (cpu["op"] == "step") & cpu["suite"].isin(["a", "b"])]
    for dtype in ("float32", "float64"):
        p = PRECISION[dtype].lower()
        wide = cpu[cpu["dtype"] == dtype].pivot_table(index=CASE, columns="threads", values="median_ms").dropna()
        if wide.empty:
            continue
        winners = wide.idxmin(axis=1)
        counts = [str(int(t)) for t in wide.columns]
        listed = counts[0] if len(counts) == 1 else ", ".join(counts[:-1]) + " and " + counts[-1]
        nums.put(f"cpu.counts.{p}", listed, f"Numba-Opt {dtype} thread counts measured on every case")
        nums.put(f"cpu.win.{p}.cases", fmt_int(len(wide)), f"Numba-Opt {dtype}: cases with every thread count measured")
        for threads in wide.columns:
            nums.put(f"cpu.win.{p}.t{int(threads)}", fmt_pct((winners == threads).mean() * 100),
                     f"Numba-Opt {dtype}: % of cases where {int(threads)} threads are fastest")  # fmt: skip
        top = wide.columns.max()
        middle = [t for t in wide.columns if 1 < t < top]
        nums.put(f"cpu.win.{p}.mid", fmt_pct(winners.isin(middle).mean() * 100),
                 f"Numba-Opt {dtype}: % of cases where an intermediate thread count is fastest")  # fmt: skip
        gain = wide[top] / wide.min(axis=1)
        ordered = np.sort(wide.to_numpy(), axis=1)
        runner_up[p] = ordered[:, 1] / ordered[:, 0] if ordered.shape[1] > 1 else np.array([])
        nums.put(f"cpu.topgap.{p}.median", fmt_x(gain.median()), f"Numba-Opt {dtype}: median all-thread time over best time")
        nums.put(f"cpu.topgap.{p}.max", fmt_x(gain.max()), f"Numba-Opt {dtype}: largest all-thread time over best time")
    both = cpu.pivot_table(index=[*CASE, "threads"], columns="dtype", values="median_ms").dropna()
    if {"float32", "float64"} <= set(both.columns) and not both.empty:
        ratio32 = (both["float32"] / both["float64"]).groupby(level="threads").median()
        nums.put("cpu.fp32over64.t1", fmt_x(ratio32.get(1, math.nan)), "Numba-Opt: median FP32 / FP64 step time with 1 thread")
        nums.put("cpu.fp32over64.top", fmt_x(ratio32.iloc[-1]), "Numba-Opt: median FP32 / FP64 step time with all threads")
    # The same CPU configuration measured in two suites (the scaling suite repeats some of suites A and B).
    repeat = _cases(df, tag)
    repeat = repeat[(repeat["backend"] == "numba_opt") & (repeat["op"] == "step")]
    rkey = ["constraint", "regularizer", "batch", "n", "capacity", "dtype", "threads"]
    pairs = repeat[repeat["suite"] == "cpu_scaling"].merge(repeat[repeat["suite"].isin(["a", "b"])], on=rkey)
    if not pairs.empty:
        r = pairs["median_ms_x"] / pairs["median_ms_y"]
        nums.put("cpu.repeat.max", fmt_pct((np.maximum(r, 1 / r).max() - 1) * 100),
                 "largest % difference between two measurements of the same Numba-Opt configuration")  # fmt: skip
        nums.put("cpu.repeat.pairs", str(len(pairs)), "number of such repeated configurations")
        rmax = np.maximum(r, 1 / r).max()
        for p, ratios in runner_up.items():
            if len(ratios):
                nums.put(f"cpu.win.{p}.close", fmt_pct((ratios <= rmax).mean() * 100),
                         f"Numba-Opt {p}: % of cases whose second-fastest thread count is within cpu.repeat.max of the fastest")  # fmt: skip
    f32 = cpu_best(df, tag)
    f32 = f32[(f32["dtype"] == "float32") & f32["suite"].isin(["a", "b"]) & (f32["op"] == "step")]
    nums.put("cpu.fp32from64", fmt_pct((f32["cpu_dtype"] == "float64").mean() * 100),
             "suites a+b step: % of cases whose FP32 baseline is an FP64 run")  # fmt: skip

    # Worked examples (knapsack, Shannon, step).
    ok = _cases(df, tag)
    best = cpu_best(df, tag)

    def ms(suite, backend, dtype, batch, n, capacity=None, constraint="knapsack", threads=None):
        sel = dict(suite=suite, backend=backend, dtype=dtype, batch=batch, n=n, constraint=constraint,
                   regularizer="shannon", op="step")  # fmt: skip
        if capacity is not None:
            sel["capacity"] = capacity
        if threads is not None:
            sel["threads"] = threads
        row = _one(ok, **sel)
        return float(row["median_ms"]) if row is not None else math.nan

    def best_ms(suite, dtype, batch, n, capacity=None, constraint="knapsack"):
        sel = dict(suite=suite, dtype=dtype, batch=batch, n=n, constraint=constraint, regularizer="shannon", op="step")
        if capacity is not None:
            sel["capacity"] = capacity
        row = _one(best, **sel)
        return (float(row["cpu_ms"]), int(row["cpu_threads"])) if row is not None else (math.nan, 0)

    for batch, n in ((256, 100), (1, 10), (1, 100), (4096, 100)):
        key = f"ex.{batch}.{n}"
        for dtype in ("float32", "float64"):
            p = PRECISION[dtype].lower()
            cpu_ms, cpu_threads = best_ms("a", dtype, batch, n)
            nums.put(f"{key}.cpu.{p}", fmt_ms(cpu_ms), f"suite a knapsack shannon step B={batch} n={n} best numba_opt {dtype}")
            nums.put(f"{key}.cputhreads.{p}", str(cpu_threads), "its thread count")
            for backend, name in (("torch_naive", "pt"), ("torch_graph", "ptg"), ("cuda_v1", "l0"), ("cuda_v2", "l3"),
                                  ("cuda_v3", "l4"), ("cuda_v2_heuristic", "l3h"), ("cuda_v3_heuristic", "l4h")):  # fmt: skip
                nums.put(f"{key}.{name}.{p}", fmt_ms(ms("a", backend, dtype, batch, n)),
                         f"suite a knapsack shannon step B={batch} n={n} {backend} {dtype} median ms")  # fmt: skip
            nums.put(f"{key}.l4x.{p}", fmt_x(cpu_ms / ms("a", "cuda_v3", dtype, batch, n)), "speedup of that example")
    l4a = ok[(ok["suite"] == "a") & (ok["backend"] == "cuda_v3") & (ok["op"] == "step") & (ok["dtype"] == "float32")]
    nums.put("a.l4.floor", fmt_ms(l4a["median_ms"].min()), "smallest suite a step time of cuda_v3 FP32 (ms)")
    knap32 = allsp[(allsp["suite"] == "a") & (allsp["constraint"] == "knapsack") & (allsp["dtype"] == "float32")]
    if not knap32.empty:
        under = knap32["median_ms"] < 1.0
        nums.put("a.knap.l4.fp32.shortshare", fmt_pct(under.mean() * 100), "suite a knapsack cuda_v3 FP32: % of steps under 1 ms")
        nums.put("a.knap.l4.fp32.shortmedian", fmt_x(knap32.loc[under, "speedup"].median()), "same: median speedup of the steps under 1 ms")
        nums.put("a.knap.l4.fp32.longmedian", fmt_x(knap32.loc[~under, "speedup"].median()), "same: median speedup of the steps of at least 1 ms")
    knap = allsp[(allsp["suite"] == "a") & (allsp["constraint"] == "knapsack")]
    big = knap[(knap["dtype"] == "float32") & (knap["batch"] >= BIG_BATCH) & (knap["n"] >= BIG_N)]["speedup"]
    if len(big):
        why = f"suite a knapsack cuda_v3 FP32, B >= {BIG_BATCH} and n >= {BIG_N}"
        nums.put("a.knap.l4.fp32.big.min", fmt_x(big.min()), f"{why}: smallest speedup")
        nums.put("a.knap.l4.fp32.big.max", fmt_x(big.max()), f"{why}: largest speedup")
        nums.put("a.knap.l4.fp32.big.median", fmt_x(big.median()), f"{why}: median speedup")
        nums.put("a.knap.l4.fp32.big.cases", fmt_int(len(big)), f"{why}: cases")
    for dtype in ("float32", "float64"):
        orig = knap[(knap["dtype"] == dtype) & (knap["batch"] == ORIG_BATCH) & (knap["n"] <= ORIG_MAX_N)]["speedup"]
        if len(orig):
            why = f"suite a knapsack cuda_v3 {dtype}, B = {ORIG_BATCH} and n <= {ORIG_MAX_N} (the original experiments)"
            p = PRECISION[dtype].lower()
            nums.put(f"a.knap.l4.{p}.orig.median", fmt_x(orig.median()), f"{why}: median speedup")
            nums.put(f"a.knap.l4.{p}.orig.slow", fmt_pct((orig < 1).mean() * 100), f"{why}: % slower than the CPU")
    l3l4 = gpu_speedups(df, tag, ["cuda_v2", "cuda_v3"])
    l3l4 = l3l4[(l3l4["suite"] == "a") & (l3l4["constraint"] == "knapsack") & (l3l4["dtype"] == "float32")]
    paired = l3l4.pivot_table(index=CASE, columns="backend", values="median_ms").dropna()
    if {"cuda_v2", "cuda_v3"} <= set(paired.columns):
        nums.put("a.knap.l4l3.fp32.median", fmt_x((paired["cuda_v3"] / paired["cuda_v2"]).median()),
                 f"suite a knapsack FP32: median over {len(paired)} cases of the cuda_v3 / cuda_v2 step time")  # fmt: skip

    # Suite B: large capacity.
    cmax = int(tagged.loc[tagged["suite"] == "b", "capacity"].max()) if (tagged["suite"] == "b").any() else 0
    nums.put("b.cmax", fmt_int(cmax), "largest capacity of suite b")
    for dtype in ("float32", "float64"):
        p = PRECISION[dtype].lower()
        l3 = ms("b", "cuda_v2", dtype, 1, 1000, cmax)
        l4 = ms("b", "cuda_v3", dtype, 1, 1000, cmax)
        cpu_ms, _ = best_ms("b", dtype, 1, 1000, cmax)
        nums.put(f"b.big.l3.{p}", fmt_ms(l3), f"suite b B=1 n=1000 C={cmax} shannon step cuda_v2 {dtype}")
        nums.put(f"b.big.l4.{p}", fmt_ms(l4), f"suite b B=1 n=1000 C={cmax} shannon step cuda_v3 {dtype}")
        nums.put(f"b.big.cpu.{p}", fmt_ms(cpu_ms), f"suite b B=1 n=1000 C={cmax} best numba_opt {dtype}")
        nums.put(f"b.big.l4l3.{p}", fmt_x(l3 / l4), "cuda_v3 over cuda_v2 at that shape")
        nums.put(f"b.big.l4cpu.{p}", fmt_x(cpu_ms / l4), "cuda_v3 over best numba_opt at that shape")
    allb = tagged[(tagged["suite"] == "b") & (tagged["op"] == "step")]
    for backend, name in (("cuda_v1", "l0"), ("cuda_v3", "l4"), ("torch_naive", "pt"), ("numba_opt", "cpu")):
        rows = allb[allb["backend"] == backend]
        nums.put(f"b.notrun.{name}", fmt_pct((rows["status"] != "ok").mean() * 100),
                 f"suite b step {backend}: % of cases not measured (memory or time limit)")  # fmt: skip
    alla = tagged[(tagged["suite"] == "a") & (tagged["op"] == "step")]
    for backend, name in (("cuda_v1", "l0"), ("cuda_v3", "l4"), ("torch_naive", "pt")):
        rows = alla[alla["backend"] == backend]
        nums.put(f"a.notrun.{name}", fmt_int((rows["status"] != "ok").sum()),
                 f"suite a step {backend}: cases not measured")  # fmt: skip

    # Ablation.
    for dtype in ("float32", "float64"):
        p = PRECISION[dtype].lower()
        table = ablation_ratios(df, tag, suite="ablation", op="step", dtype=dtype, column="median_ms", level_over_base=False)
        for backend in CUDA_BACKENDS[1:]:
            if backend in table.columns and table[backend].notna().any():
                level = LEVELS[backend].lower()
                nums.put(f"abl.{level}.{p}.min", fmt_x(table[backend].min()), f"ablation step {backend} over cuda_v1 {dtype}, min over shapes")
                nums.put(f"abl.{level}.{p}.max", fmt_x(table[backend].max()), f"ablation step {backend} over cuda_v1 {dtype}, max over shapes")
        s7 = shape_label(*ABLATION_SHAPES[-1])
        if {"cuda_v2", "cuda_v3"} <= set(table.columns) and s7 in table.index:
            nums.put(f"abl.s7.l4l3.{p}", fmt_x(table.loc[s7, "cuda_v3"] / table.loc[s7, "cuda_v2"]), f"S7 {dtype}: step speedup of cuda_v3 over cuda_v2")
        mem = ablation_ratios(df, tag, suite="ablation", op="step", dtype=dtype, column="peak_mem_bytes", level_over_base=True)
        if "cuda_v2_fused" in mem.columns and mem["cuda_v2_fused"].notna().any():
            nums.put(f"abl.mem.l2.{p}.min", fmt_x(mem["cuda_v2_fused"].min()), f"ablation peak memory cuda_v2_fused/cuda_v1 {dtype}, min")
            nums.put(f"abl.mem.l2.{p}.max", fmt_x(mem["cuda_v2_fused"].max()), f"ablation peak memory cuda_v2_fused/cuda_v1 {dtype}, max")
        cfg = _one(ok, suite="ablation", backend="cuda_v3", dtype=dtype, constraint="knapsack", batch=1, op="step")
        if cfg is not None and str(cfg["backend_config"]).startswith("grid"):
            tiles, threads = str(cfg["backend_config"]).split()[0][4:].split("x")
            nums.put(f"abl.tiles.{p}", tiles, f"cuda_v3 {dtype} blocks per instance at the B=1 ablation shape")
            nums.put(f"abl.tilethreads.{p}", threads, f"cuda_v3 {dtype} threads per block at the B=1 ablation shape")  # fmt: skip
    s1 = ok[(ok["suite"] == "ablation") & (ok["op"] == "step") & (ok["dtype"] == "float32") & (ok["batch"] == 256)
            & (ok["constraint"] == "knapsack")].set_index("backend")  # fmt: skip
    if {"cuda_v2", "cuda_v3"} <= set(s1.index) and s1.loc["cuda_v2", "backend_config"] == s1.loc["cuda_v3", "backend_config"]:
        diff = abs(s1.loc["cuda_v3", "median_ms"] / s1.loc["cuda_v2", "median_ms"] - 1) * 100
        nums.put("abl.s1.samelaunch", fmt_pct(diff), "S1 FP32: % difference of the L3 and L4 medians, which run the same launch")
        spread = ((s1["p90_ms"] - s1["p10_ms"]) / s1["median_ms"]).loc[["cuda_v2", "cuda_v3"]].min() * 100
        nums.put("abl.s1.spread", fmt_pct(spread), "S1 FP32: smaller (p90 - p10) / median of the L3 and L4 calls, %")
    s2 = ok[(ok["suite"] == "ablation") & (ok["op"] == "step") & (ok["dtype"] == "float32") & (ok["batch"] == 1024)].set_index("backend")
    for backend in ("cuda_v2_fused", "cuda_v2"):
        if backend in s2.index:
            label = str(s2.loc[backend, "backend_config"]).split()[0]
            nums.put(f"abl.s2.{LEVELS[backend].lower()}.threads", label.replace("block", "").replace("warp", ""),
                     f"S2 FP32 {backend}: threads per group of the VJP launch ({label})")  # fmt: skip
    s2v = ok[(ok["suite"] == "ablation") & (ok["op"] == "value") & (ok["dtype"] == "float32") & (ok["batch"] == 1024)
             & (ok["backend"] == "cuda_v2")]  # fmt: skip
    if not s2v.empty:
        label = str(s2v.iloc[0]["backend_config"]).split()[0]
        nums.put("abl.s2.l3.valuethreads", label.replace("block", "").replace("warp", ""),
                 f"S2 FP32 cuda_v2: threads per group of the value launch ({label})")  # fmt: skip

    # Hardware counters.
    if profile is not None and not profile.empty:
        summary = profile_summary(_tagged(profile, tag))
        bench = ok[(ok["suite"] == "ablation") & (ok["op"] == "step")][["backend", "dtype", "constraint", "batch", "n", "capacity", "median_ms"]]
        joined = summary.merge(bench, on=["backend", "dtype", "constraint", "batch", "n", "capacity"])
        ratio = joined["time_ms"] / joined["median_ms"]
        nums.put("prof.ratio.median", fmt_x(ratio.median()), "ncu kernel time / benchmark median, median over configurations")
        nums.put("prof.ratio.min", fmt_x(ratio.min()), "same, min")
        nums.put("prof.ratio.max", fmt_x(ratio.max()), "same, max")
        nums.put("prof.configs", str(len(summary)), "profiled configurations")
        key = ["dtype", "constraint", "batch", "n", "capacity"]
        base = summary[summary["backend"] == "cuda_v1"].set_index(key)["dram_bytes"]
        for backend in ("cuda_v2_rows", "cuda_v2_fused"):
            level = summary[summary["backend"] == backend].set_index(key)["dram_bytes"]
            rel = (level / base).dropna()
            name = LEVELS[backend].lower()
            nums.put(f"prof.dram.{name}.min", fmt_x(rel.min()), f"DRAM bytes {backend}/cuda_v1, min over shapes and precisions")
            nums.put(f"prof.dram.{name}.max", fmt_x(rel.max()), f"DRAM bytes {backend}/cuda_v1, max")
            rel32 = rel[rel.index.get_level_values("dtype") == "float32"]
            nums.put(f"prof.dram.{name}.fp32.min", fmt_x(rel32.min()), f"DRAM bytes {backend}/cuda_v1, FP32 only, min")
            nums.put(f"prof.dram.{name}.fp32.max", fmt_x(rel32.max()), f"DRAM bytes {backend}/cuda_v1, FP32 only, max")

        def prof(backend, dtype, batch, n, column):
            row = _one(summary, backend=backend, dtype=dtype, batch=batch, n=n)
            return float(row[column]) if row is not None else math.nan

        for backend in ("cuda_v1", "cuda_v2_fused", "cuda_v2"):
            name = LEVELS[backend].lower()
            nums.put(f"prof.1024.{name}.gbps", fmt_ms(prof(backend, "float32", 1024, 250, "dram_gbps")), f"{backend} FP32 B=1024 n=250 achieved DRAM GB/s")
            nums.put(f"prof.1024.{name}.dram", fmt_pct(prof(backend, "float32", 1024, 250, "dram_pct")), f"{backend} FP32 B=1024 n=250 DRAM throughput % of peak")
            nums.put(f"prof.1024.{name}.gb", fmt_x(prof(backend, "float32", 1024, 250, "dram_bytes") / 1e9), f"{backend} FP32 B=1024 n=250 DRAM GB per step")
        # Shapes with at least 256 instances fill all SMs, so their SM throughput reflects the kernels and not idle SMs.
        fp64 = summary[(summary["dtype"] == "float64") & (summary["batch"] >= 256)]
        nums.put("prof.fp64.sm.min", fmt_pct(fp64["sm_pct"].min()), "SM throughput % of FP64 configurations with B >= 256, min")
        nums.put("prof.fp64.sm.max", fmt_pct(fp64["sm_pct"].max()), "same, max")
        nums.put("prof.fp64.dram.max", fmt_pct(fp64["dram_pct"].max()), "DRAM throughput % of those configurations, max")
        fp32 = summary[(summary["dtype"] == "float32") & (summary["batch"] >= 256)]
        nums.put("prof.fp32.sm.max", fmt_pct(fp32["sm_pct"].max()), "SM throughput % of FP32 configurations with B >= 256, max")
        nums.put("prof.fp32.sm.min", fmt_pct(fp32["sm_pct"].min()), "same, min")
        if "fp64_pipe_pct" in summary.columns and summary["fp64_pipe_pct"].notna().any():
            nums.put("prof.fp64.pipe.min", fmt_pct(fp64["fp64_pipe_pct"].min()),
                     "FP64 pipe busy, % of active SM cycles, FP64 configurations with B >= 256, min")  # fmt: skip
            nums.put("prof.fp64.pipe.max", fmt_pct(fp64["fp64_pipe_pct"].max()), "same, max")
            all32 = summary[summary["dtype"] == "float32"]
            nums.put("prof.fp32.pipe64.max", fmt_pct(all32["fp64_pipe_pct"].max()), "FP64 pipe busy in any FP32 configuration, max %")
            nums.put("prof.fp32.fma.min", fmt_pct(fp32["fma_pipe_pct"].min()), "FMA pipe busy, % of active cycles, FP32 with B >= 256, min")
            nums.put("prof.fp32.fma.max", fmt_pct(fp32["fma_pipe_pct"].max()), "same, max")
        if "fp64_pipe_pct" in summary.columns:
            for sid, shape in (("s6", ABLATION_SHAPES[-2]), ("s7", ABLATION_SHAPES[-1])):
                row = _one(summary, backend="cuda_v2", dtype="float64", constraint=shape[0], batch=shape[1], n=shape[2], capacity=shape[3])
                if row is not None:
                    nums.put(f"prof.{sid}.l3.fp64pipe", fmt_pct(row["fp64_pipe_pct"]), f"{sid.upper()} cuda_v2 FP64: FP64 pipe busy, % of active cycles")
                    nums.put(f"prof.{sid}.l3.sm", fmt_pct(row["sm_pct"]) if row["sm_pct"] >= 1 else fmt_x(row["sm_pct"]),
                             f"{sid.upper()} cuda_v2 FP64: SM throughput % of peak")  # fmt: skip
            pipes = []
            for shape in ABLATION_SHAPES[-2:]:
                row = _one(summary, backend="cuda_v2", dtype="float64", constraint=shape[0], batch=shape[1], n=shape[2], capacity=shape[3])
                if row is not None:
                    pipes.append(float(row["fp64_pipe_pct"]))
            if pipes:
                nums.put("prof.s67.l3.fp64pipe.min", fmt_pct(min(pipes)), "S6 and S7 cuda_v2 FP64: smaller FP64 pipe busy %")
        v3 = summary[summary["backend"] == "cuda_v3"]
        if not v3.empty:
            nums.put("lat.stepkernels", str(int(v3["kernels"].min())), "kernels of one cuda_v3 step without grid launches (profile)")
            if latency and latency.get("available"):
                nums.put("lat.stepus", fmt_ms(float(v3["kernels"].min()) * float(latency["kernel_us"])),
                         "those kernels queued from a stream, microseconds (kernels x latency.json kernel_us)")  # fmt: skip
        for backend in ("cuda_v2", "cuda_v3"):
            name = LEVELS[backend].lower()
            for column, label in (("sm_pct", "sm"), ("dram_pct", "dram"), ("dram_gbps", "gbps"), ("l2_hit_pct", "l2")):
                value = prof(backend, "float32", 1, 100, column)
                nums.put(f"prof.b1.{name}.{label}", fmt_ms(value) if label == "gbps" else fmt_pct(value) if value >= 1 else fmt_x(value),
                         f"{backend} FP32 B=1 n=100 C=1e5 {column}")  # fmt: skip

    # CPU scaling.
    cs = ok[(ok["suite"] == "cpu_scaling") & (ok["op"] == "step")]

    def scaling(backend, batch, n, threads):
        row = _one(cs, backend=backend, batch=batch, n=n, threads=threads)
        return float(row["median_ms"]) if row is not None else math.nan

    if not cs.empty:
        top = int(cs["threads"].max())
        p_cores = env.get("cpu_p_cores") or 8
        for t in sorted({1, int(p_cores), 12, top}):
            nums.put(f"cpu.strong.{t}", fmt_ms(scaling("numba_opt", 256, 100, t)), f"cpu_scaling numba_opt B=256 n=100 {t}T ms")
            nums.put(f"cpu.large.{t}", fmt_ms(scaling("numba_opt", 1, 1000, t)), f"cpu_scaling numba_opt B=1 n=1000 C=1e5 {t}T ms")
            nums.put(f"cpu.ref.{t}", fmt_ms(scaling("numba_ref", 256, 100, t)), f"cpu_scaling numba_ref B=256 n=100 {t}T ms")
        s1 = scaling("numba_opt", 256, 100, 1)
        nums.put("cpu.strong.sp.p", fmt_x(s1 / scaling("numba_opt", 256, 100, int(p_cores))), "numba_opt strong speedup at the P-core count")
        nums.put("cpu.strong.sp.top", fmt_x(s1 / scaling("numba_opt", 256, 100, top)), "numba_opt strong speedup at all threads")
        larges = {t: scaling("numba_opt", 1, 1000, t) for t in sorted(cs["threads"].dropna().unique())}
        best_t = min(larges, key=larges.get)
        nums.put("cpu.large.bestthreads", str(int(best_t)), "thread count with the fastest large-C step")
        nums.put("cpu.large.best", fmt_ms(larges[best_t]), "its time (ms)")
        nums.put("cpu.large.toppenalty", fmt_x(larges[top] / larges[best_t]), "all-thread time / best-thread time at large C")
        b_rows = ok[(ok["suite"] == "b") & (ok["backend"] == "numba_opt") & (ok["dtype"] == "float64") & (ok["batch"] == 1)
                    & (ok["n"] == 1000) & (ok["capacity"] == 100_000) & (ok["regularizer"] == "shannon") & (ok["op"] == "step")]  # fmt: skip
        if not b_rows.empty:
            b_best = b_rows.loc[b_rows["median_ms"].idxmin()]
            nums.put("cpu.large.b.threads", str(int(b_best["threads"])), "fastest thread count of that shape in suite b (with follow-up)")
            nums.put("cpu.large.b.gap", fmt_x(float(b_best["median_ms"]) / larges[best_t]),
                     "best suite b FP64 time of the same shape / best time of the scaling suite")  # fmt: skip
        nums.put("cpu.ref.slowdown", fmt_x(scaling("numba_ref", 256, 100, top) / scaling("numba_ref", 256, 100, 1)), "Official all-thread / 1T time")
        nums.put("cpu.ref.over.opt", fmt_x(scaling("numba_ref", 256, 100, 1) / s1), "Official 1T / Numba-Opt 1T time")
        weak = cs[(cs["backend"] == "numba_opt") & (cs["n"] == 100) & (cs["batch"] == 32 * cs["threads"])].set_index("threads")["median_ms"]
        if 1 in weak.index and top in weak.index:
            nums.put("cpu.weak.top", fmt_x(weak[1] / weak[top]), "weak-scaling efficiency at all threads")

    # Launch and synchronization latency (results/<tag>/latency.json, microseconds).
    if latency and latency.get("available"):
        for key, name in (("sync_us", "sync"), ("launch_sync_us", "launchsync"), ("issue_us", "issue"),
                          ("kernel_us", "kernel"), ("graph_kernel_us", "graph")):  # fmt: skip
            nums.put(f"lat.{name}", fmt_ms(float(latency[key])), f"latency.json {key}")
        nums.put("lat.graphx", fmt_x(float(latency["kernel_us"]) / float(latency["graph_kernel_us"])),
                 "queued kernel time from a stream over the same from a CUDA graph")  # fmt: skip
        # Sensitivity: charge each GPU step the host synchronization that CUDA events do not see.
        sync_ms = (float(latency["launch_sync_us"]) - float(latency["kernel_us"])) / 1e3
        nums.put("lat.syncus", fmt_ms(sync_ms * 1e3), "launch_sync_us - kernel_us: host synchronization per step (us)")
        charged = gpu_speedups(df, tag, ["cuda_v3"])
        charged = charged[(charged["suite"] == "a") & (charged["dtype"] == "float32")]
        for constraint, short in (("knapsack", "knap"), ("topk", "topk")):
            rows = charged[charged["constraint"] == constraint]
            nums.put(f"lat.charged.{short}", fmt_x((rows["cpu_ms"] / (rows["median_ms"] + sync_ms)).median()),
                     f"suite a {constraint} FP32: median cuda_v3 speedup with the host synchronization added to each step")  # fmt: skip
    # Accuracy against the FP64 reference.
    err = ok[ok["backend"] == "cuda_v3"]
    for reg in ("shannon", "gini", "tsallis"):
        for dtype in ("float32", "float64"):
            rows = err[(err["regularizer"] == reg) & (err["dtype"] == dtype)]
            for column, name in (("max_abs_err_value", "value"), ("max_abs_err_y", "y"), ("max_abs_err_vjp", "vjp")):
                nums.put(f"acc.{reg}.{PRECISION[dtype].lower()}.{name}", fmt_sci(rows[column].max()),
                         f"cuda_v3 {reg} {dtype} max {column} over all suites")  # fmt: skip
    fp64 = err[err["dtype"] == "float64"]
    nums.put("acc.fp64.valuey.max", fmt_sci(fp64[["max_abs_err_value", "max_abs_err_y"]].max().max()),
             "cuda_v3 FP64: largest value or y error over all regularizers")  # fmt: skip
    gini = err[(err["regularizer"] == "gini") & (err["dtype"] == "float64") & err["max_abs_err_vjp"].notna()]
    nums.put("acc.gini.share", fmt_pct((gini["max_abs_err_vjp"] > 1e-6).mean() * 100), "% of cuda_v3 FP64 Gini VJP cases with error > 1e-6")
    ref = ok[ok["backend"] == "numba_ref"]
    nums.put("acc.official", fmt_sci(ref[["max_abs_err_value", "max_abs_err_y", "max_abs_err_vjp"]].max().max()),
             "largest distance of the official code to numba_opt FP64")  # fmt: skip
    pt = ok[(ok["backend"] == "torch_naive") & (ok["regularizer"] == "gini") & (ok["dtype"] == "float64")]
    nums.put("acc.gini.pt", fmt_sci(pt["max_abs_err_vjp"].max()), "PyTorch FP64 Gini max VJP error")
    if tie:
        nums.put("tie.eps", fmt_sci(TIE_EPS, 1), "perturbation of theta in the tie check")
        _constraint, batch, n, _capacity = TIE_SHAPE
        nums.put("tie.batch", str(batch), "tie check batch")
        nums.put("tie.n", str(n), "tie check n")
        for reg, result in tie.items():
            nums.put(f"tie.{reg}.vjp", fmt_sci(result["max_vjp_change"]), f"{reg}: largest VJP change")
            nums.put(f"tie.{reg}.share", fmt_pct(100 * result["share_changed"]), f"{reg}: % of instances whose VJP moves > 1e-6")
            nums.put(f"tie.{reg}.y", fmt_sci(result["max_y_change"]), f"{reg}: largest change of y")
            if "share_at_edge" in result:
                nums.put(f"tie.{reg}.edgeshare", fmt_pct(100 * result["share_at_edge"]),
                         f"{reg}: % of instances with a live cell (E > 0) at the saturation boundary, up to rounding")  # fmt: skip
                if "share_at_upper" in result:
                    nums.put(f"tie.{reg}.uppershare", fmt_pct(100 * result["share_at_upper"]),
                             f"{reg}: % of instances with a live cell at delta = +boundary (q -> 0 side)")  # fmt: skip
                nums.put(f"tie.{reg}.zeroshare", fmt_pct(100 * result["share_at_zero"]),
                         f"{reg}: % of instances with a live cell at delta = 0, up to rounding")  # fmt: skip
                if np.isfinite(result["changed_at_edge"]):
                    nums.put(f"tie.{reg}.movededge", fmt_pct(100 * result["changed_at_edge"]),
                             f"{reg}: % of the instances whose VJP moves that have a live cell at the saturation boundary")  # fmt: skip
    return nums


def write_numbers_tex(numbers: Numbers, path: Path | str) -> None:
    lines = [
        "% Generated by knapsack_cuda.analysis.paper from results/ (notebooks/evaluation.ipynb). Do not edit.",
        "% Each value is used in the paper as \\pn{key}.",
    ]
    for key in sorted(numbers):
        value, why = numbers[key]
        lines.append(f"\\expandafter\\def\\csname pn@{key}\\endcsname{{{value}}}% {why}")
    Path(path).write_text("\n".join(lines) + "\n")


# -- tables -------------------------------------------------------------------------------------
def table_platform(nums: Numbers) -> str:
    v = {k: val for k, (val, _) in nums.items()}
    rows = [
        ("GPU", f"NVIDIA GeForce {v['env.gpu']}, {v['env.sms']} SMs, {v['env.gpumem']} GiB, compute capability {v['env.cc']}"),
        ("CPU", f"{v['env.cpu']}, {v['env.cores']} cores ({v['env.pcores']} performance cores)"),
        ("Host memory", f"{v['env.ram']} GiB available to the Linux guest"),
        ("System", f"{HOST_FACTS['os']}, NVIDIA driver {v['env.driver']}"),
        ("CUDA", f"nvcc {HOST_FACTS['nvcc']}, g++ {HOST_FACTS['gxx']}, runtime {v['env.cuda']}"),
        ("Software", f"Python {v['env.python']}, PyTorch {v['env.torch']}, NumPy {v['env.numpy']}"),
        ("CPU baselines", f"Numba {v['env.numba']}, {v['env.layer'].upper() if v['env.layer'] == 'omp' else v['env.layer']} threading layer"),
        ("Profiler", f"Nsight Compute {v['env.ncu']}"),
    ]  # fmt: skip
    body = "\n".join(f"    {a} & {b} \\\\" for a, b in rows)
    return f"\\begin{{tabularx}}{{\\columnwidth}}{{@{{}}lX@{{}}}}\n    \\toprule\n{body}\n    \\bottomrule\n\\end{{tabularx}}\n"


def table_summary(nums: Numbers) -> str:
    v = {k: val for k, (val, _) in nums.items()}
    labels = {"a.knap": "Knapsack A", "a.topk": "Top-k A", "b.knap": "Knapsack B"}
    rows = [(key, labels[key]) for key, _suite, _c in WORKLOADS]
    # The Suite A Knapsack regimes follow the Knapsack A rows.
    rows[1:1] = [(f"a.knap.{name}", f"\\quad {label}") for name, (label, _select) in REGIMES.items()]
    lines = []
    for i, (key, label) in enumerate(rows):
        for p in ("fp32", "fp64"):
            get = lambda s, k=key, p=p: v.get(f"{k}.l4.{p}.{s}", "n/a")  # noqa: E731
            fixed = v.get(f"{key}.l4h.{p}.median", "n/a")
            pt = v.get(f"{key}.l4pt.{p}.median", "n/a")
            name = label if p == "fp32" else ""
            lines.append(f"    {name} & {p.upper()} & {get('cases')} & {get('median')} & {get('max')} & {get('slow')}\\% & {fixed} & {pt} \\\\")
        if i < len(rows) - 1:
            lines.append("    \\midrule")
    body = "\n".join(lines)
    return (
        "\\begin{tabular}{@{}llrrrrrr@{}}\n    \\toprule\n"
        "    & & & \\multicolumn{4}{c}{Over Numba-Opt} & Over \\\\\n"
        "    \\cmidrule(lr){4-7}\n"
        "    Workload & Prec. & $N$ & Median & Max & Slower & Fixed & PyTorch \\\\\n    \\midrule\n"
        f"{body}\n    \\bottomrule\n\\end{{tabular}}\n"
    )


def table_ablation(df: pd.DataFrame, tag: str) -> str:
    tables = {
        dtype: ablation_ratios(df, tag, suite="ablation", op="step", dtype=dtype, column="median_ms", level_over_base=False)
        for dtype in ("float32", "float64")
    }
    shapes = [shape_label(*s) for s in ABLATION_SHAPES]
    lines = []
    for shape in shapes:
        kind, rest = shape.split(" ", 1)
        cells = []
        for dtype in ("float32", "float64"):
            row = tables[dtype].loc[shape] if shape in tables[dtype].index else None
            for backend in CUDA_BACKENDS[1:]:
                value = row[backend] if row is not None and backend in row.index else math.nan
                cells.append(fmt_x(value))
        constraint, batch, n, capacity = ABLATION_SHAPES[shapes.index(shape)]
        last = "k" if constraint == "topk" else "C"
        rest = f"$B={fmt_int(batch)}$, $n={fmt_int(n)}$, ${last}={fmt_int(capacity)}$"
        sid = SHAPE_IDS[ABLATION_SHAPES[shapes.index(shape)]]
        lines.append(f"    {sid} & {kind} & {rest} & " + " & ".join(cells) + " \\\\")
    levels = " & ".join(LEVELS[b] for b in CUDA_BACKENDS[1:])
    return (
        "\\begin{tabular}{@{}lllrrrrrrrr@{}}\n    \\toprule\n"
        "    & & & \\multicolumn{4}{c}{FP32} & \\multicolumn{4}{c}{FP64} \\\\\n"
        "    \\cmidrule(lr){4-7} \\cmidrule(l){8-11}\n"
        f"    & Problem & Shape & {levels} & {levels} \\\\\n    \\midrule\n"
        + "\n".join(lines)
        + "\n    \\bottomrule\n\\end{tabular}\n"
    )


def table_accuracy(nums: Numbers) -> str:
    v = {k: val for k, (val, _) in nums.items()}
    lines = []
    for reg in ("shannon", "gini", "tsallis"):
        for p in ("fp32", "fp64"):
            cells = [v.get(f"acc.{reg}.{p}.{q}", "n/a") for q in ("value", "y", "vjp")]
            label = reg.capitalize() if p == "fp32" else ""
            lines.append(f"    {label} & {p.upper()} & " + " & ".join(cells) + " \\\\")
        if reg != "tsallis":
            lines.append("    \\midrule")
    return (
        "\\begin{tabular}{@{}llrrr@{}}\n    \\toprule\n"
        "    Regularizer & Prec. & Value & $y$ & VJP \\\\\n    \\midrule\n"
        + "\n".join(lines)
        + "\n    \\bottomrule\n\\end{tabular}\n"
    )


# -- figures ------------------------------------------------------------------------------------
# "savefig.bbox": "standard" keeps the figure at exactly COLUMN or PAGE inches. A tight bounding box would
# make it slightly wider, and LaTeX would then scale its 8 pt text below 8 pt.
PAPER_RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
            "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2, "lines.markersize": 3.5,
            "savefig.bbox": "standard"}  # fmt: skip


def _plain(value: float, _pos=None) -> str:
    """Tick label without exponents (whose superscripts would print below 8 pt): 0.01, 10, 1000, 10k, 1M."""
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e4:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def _log_axes(ax, x: bool = True, y: bool = True) -> None:
    """Log scales with plain major labels and no minor labels."""
    for use, axis, set_scale in ((x, ax.xaxis, ax.set_xscale), (y, ax.yaxis, ax.set_yscale)):
        if use:
            set_scale("log")
            axis.set_major_formatter(plt.FuncFormatter(_plain))
            axis.set_minor_formatter(plt.NullFormatter())


# Marker per implementation, so that lines of similar colour (the two CPU codes, the two PyTorch
# variants) stay apart without colour.
LINE_MARKER = {"numba_ref": "s", "torch_naive": "^", "torch_graph": "v"}


def _style(backend: str, dtype: str) -> dict:
    color = backend_color(backend)
    return {"color": color, "linestyle": "--" if dtype == "float32" else "-", "marker": LINE_MARKER.get(backend, "o"),
            "markerfacecolor": color, "markeredgewidth": 0.8}  # fmt: skip


def _label(backend: str, dtype: str) -> str:
    return f"{NAMES.get(backend, backend)} {PRECISION[dtype]}"


def _series(df, tag, *, suite, constraint="knapsack", regularizer="shannon", op="step"):
    """Rows of one plot: GPU variants by backend and precision, the CPU backends as their best thread count."""
    ok = _cases(df, tag)
    ok = ok[(ok["suite"] == suite) & (ok["constraint"] == constraint) & (ok["regularizer"] == regularizer) & (ok["op"] == op)]
    gpu = ok[ok["device"] == "cuda"][[*CASE, "backend", "dtype", "median_ms"]]
    cpu = ok[ok["device"] == "cpu"]
    if not cpu.empty:
        cpu = cpu.loc[cpu.groupby([*CASE, "backend", "dtype"])["median_ms"].idxmin()][[*CASE, "backend", "dtype", "median_ms"]]
    return pd.concat([gpu, cpu], ignore_index=True)


def _legend(fig, entries, ncols=4):
    handles = [Line2D([], [], label=_label(b, d), **_style(b, d)) for b, d in entries]
    fig.legend(handles=handles, loc="outside upper center", ncols=ncols, handlelength=2.4, columnspacing=1.2)


MAIN_LINES = [
    ("numba_ref", "float64"), ("numba_opt", "float64"), ("numba_opt", "float32"), ("torch_naive", "float32"),
    ("torch_graph", "float32"), ("cuda_v1", "float32"), ("cuda_v3", "float32"), ("cuda_v3", "float64"),
]  # fmt: skip


def fig_step_vs_n(df, tag, batches=(1, 256, 4096)):
    """F1: step time vs n for three batch sizes (knapsack, Shannon)."""
    data = _series(df, tag, suite="a")
    if data.empty:
        return None
    fig, axes = plt.subplots(1, len(batches), figsize=(PAGE, 2.35), sharey=True, layout="constrained", squeeze=False)
    entries = [e for e in MAIN_LINES if ((data["backend"] == e[0]) & (data["dtype"] == e[1])).any()]
    for ax, batch in zip(axes[0], batches):
        panel = data[data["batch"] == batch]
        for backend, dtype in entries:
            line = panel[(panel["backend"] == backend) & (panel["dtype"] == dtype)].sort_values("n")
            if not line.empty:
                ax.plot(line["n"], line["median_ms"], **_style(backend, dtype))
        _log_axes(ax)
        ax.set_title(f"B = {batch}")
        ax.set_xlabel("Number of items n")
    axes[0, 0].set_ylabel("Step time (ms)")
    _legend(fig, entries)
    return fig


def fig_speedup_heatmaps(df, tag):
    """F2: speedup of L4 over the best CPU run in the same precision, batch x n, knapsack and top-k."""
    sp = gpu_speedups(df, tag, ["cuda_v3"])
    sp = sp[(sp["suite"] == "a") & (sp["regularizer"] == "shannon")]
    if sp.empty:
        return None
    batches = sorted(sp["batch"].unique())
    items = sorted(sp["n"].unique())
    span = max(0.3, float(np.nanmax(np.abs(np.log10(sp["speedup"])))))
    norm = mcolors.TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)
    fig, axes = plt.subplots(2, 2, figsize=(PAGE, 0.27 * len(batches) * 2 + 1.5), layout="constrained", squeeze=False)
    image = None
    for r, constraint in enumerate(("knapsack", "topk")):
        for c, dtype in enumerate(("float32", "float64")):
            ax = axes[r, c]
            rows = sp[(sp["constraint"] == constraint) & (sp["dtype"] == dtype)]
            grid = rows.pivot_table(index="batch", columns="n", values="speedup").reindex(index=batches, columns=items)
            values = grid.to_numpy(dtype=float)
            image = ax.imshow(np.log10(values), cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
            for (i, j), val in np.ndenumerate(values):
                if np.isnan(val):
                    ax.text(j, i, "n/a", ha="center", va="center", color=MUTED, fontsize=8)
                else:
                    strong = abs(np.log10(val)) > 0.6 * span
                    ax.text(j, i, fmt_x(val), ha="center", va="center", fontsize=8, color="white" if strong else TEXT)
            ax.set_xticks(range(len(items)), [str(n) for n in items])
            ax.set_yticks(range(len(batches)), [str(b) for b in batches])
            ax.grid(False)
            ax.set_title(f"{'Knapsack' if constraint == 'knapsack' else 'Top-k'}, {PRECISION[dtype]}")
            if r == 1:
                ax.set_xlabel("Number of items n")
            if c == 0:
                ax.set_ylabel("Batch size B")
    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
    ticks = [t for t in (-2, -1, 0, 1, 2) if -span <= t <= span]
    cbar.set_ticks(ticks, labels=[f"{10.0**t:g}×" for t in ticks])
    cbar.set_label("L4 speedup over Numba-Opt")
    return fig


CAPACITY_LINES = [
    ("numba_opt", "float64"), ("numba_opt", "float32"), ("torch_naive", "float32"), ("torch_graph", "float32"),
    ("cuda_v1", "float32"), ("cuda_v2", "float32"), ("cuda_v3", "float32"), ("cuda_v3", "float64"),
]  # fmt: skip


def fig_capacity(df, tag, env, batch=1):
    """F3: step time vs capacity (suite B) for n = 100 and 1000, and the estimated memory at n = 1000."""
    data = _series(df, tag, suite="b")
    data = data[data["batch"] == batch]
    if data.empty:
        return None
    rows_all = _tagged(df, tag)
    rows_all = rows_all[(rows_all["suite"] == "b") & (rows_all["batch"] == batch) & (rows_all["op"] == "step")
                        & (rows_all["regularizer"] == "shannon")]  # fmt: skip
    items = sorted(data["n"].unique())
    fig, axes = plt.subplots(1, len(items) + 1, figsize=(PAGE, 2.35), layout="constrained", squeeze=False)
    entries = [e for e in CAPACITY_LINES if ((data["backend"] == e[0]) & (data["dtype"] == e[1])).any()]
    for ax, n in zip(axes[0], items):
        panel = data[data["n"] == n]
        for backend, dtype in entries:
            line = panel[(panel["backend"] == backend) & (panel["dtype"] == dtype)].sort_values("capacity")
            if not line.empty:
                ax.plot(line["capacity"], line["median_ms"], **_style(backend, dtype))
        _log_axes(ax)
        ax.set_title(f"n = {n}, B = {batch}")
        ax.set_xlabel("Capacity C")
    axes[0, 0].set_ylabel("Step time (ms)")
    ax_m = axes[0, -1]
    largest = rows_all[rows_all["n"] == items[-1]]
    for backend, dtype in (("torch_naive", "float32"), ("cuda_v1", "float32"), ("cuda_v3", "float32")):
        line = largest[(largest["backend"] == backend) & (largest["dtype"] == dtype)].drop_duplicates("capacity")
        line = line.sort_values("capacity")
        if not line.empty and line["est_table_bytes"].notna().any():
            ax_m.plot(line["capacity"], line["est_table_bytes"] / 2**30, **{**_style(backend, dtype), "marker": None})
    _log_axes(ax_m)
    limit = (env or {}).get("gpu_memory_bytes")
    if limit:
        low, high = ax_m.get_ylim()
        ax_m.set_ylim(low, max(high, limit / 2**30 * 4))
        ax_m.axhline(limit / 2**30, color=TEXT, linewidth=0.8, linestyle=":")
        ax_m.text(0.02, limit / 2**30, "GPU memory", transform=ax_m.get_yaxis_transform(), va="bottom", fontsize=8, color=TEXT)
    ax_m.set_xlabel("Capacity C")
    ax_m.set_ylabel("Estimated memory (GiB)")
    ax_m.set_title(f"Memory, n = {items[-1]}")
    _legend(fig, entries)
    return fig


def fig_ablation(df, tag):
    """F4: step speedup of L1 to L4 over L0 for every ablation shape, FP32 and FP64 (log scale)."""
    tables = {d: ablation_ratios(df, tag, suite="ablation", op="step", dtype=d, column="median_ms", level_over_base=False)
              for d in ("float32", "float64")}  # fmt: skip
    if all(t.empty for t in tables.values()):
        return None
    shapes = [s for s in (shape_label(*s) for s in ABLATION_SHAPES) if any(s in t.index for t in tables.values())]
    fig, axes = plt.subplots(2, 1, figsize=(PAGE, 3.6), sharex=True, layout="constrained")
    levels = list(CUDA_BACKENDS[1:])
    width = 0.8 / len(levels)
    x = np.arange(len(shapes))
    for ax, dtype in zip(axes, ("float32", "float64")):
        table = tables[dtype].reindex(shapes)
        for k, backend in enumerate(levels):
            values = table[backend].to_numpy(dtype=float) if backend in table.columns else np.full(len(shapes), np.nan)
            ax.bar(x + (k - (len(levels) - 1) / 2) * width, values, width=width * 0.92, color=backend_color(backend))
        ax.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_yscale("log")
        ax.set_ylabel(f"Speedup over L0, {PRECISION[dtype]}")
        ax.grid(axis="x", visible=False)
    ids = {shape_label(*s): SHAPE_IDS[s] for s in ABLATION_SHAPES}
    labels = []
    for s in shapes:
        kind, rest = s.split(" ", 1)
        b, n, c = rest.split(" ")
        labels.append(f"{ids[s]}: {kind}\n{b} {n}\n{c}".replace("=", " = "))
    axes[-1].set_xticks(x, labels)
    for ax in axes:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    handles = [Patch(color=backend_color(b), label=LEVELS[b]) for b in levels]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(levels))
    return fig


def fig_cpu_scaling(df, tag, env):
    """F5: strong scaling of the CPU baselines and weak-scaling efficiency of Numba-Opt."""
    ok = ok_rows(_tagged(df, tag))
    cs = ok[(ok["suite"] == "cpu_scaling") & (ok["op"] == "step")]
    if cs.empty:
        return None
    fig, (ax_s, ax_w) = plt.subplots(2, 1, figsize=(COLUMN, 3.3), layout="constrained", height_ratios=(1.35, 1.0))
    series = [  # the caption gives n and C of each series
        ("numba_opt", 256, 100, "Numba-Opt, B = 256", "o", "-"),
        ("numba_opt", 1, 1000, "Numba-Opt, B = 1", "^", "-"),
        ("numba_ref", 256, 100, "Official, B = 256", "s", "--"),
    ]
    top = int(cs["threads"].max())
    for backend, batch, n, label, marker, style in series:
        rows = cs[(cs["backend"] == backend) & (cs["batch"] == batch) & (cs["n"] == n)].sort_values("threads")
        base = rows[rows["threads"] == 1]["median_ms"]
        if not rows.empty and not base.empty:
            ax_s.plot(rows["threads"], base.iloc[0] / rows["median_ms"], color=backend_color(backend), marker=marker,
                      linestyle=style, label=label)  # fmt: skip
    ax_s.plot(np.arange(1, top + 1), np.arange(1, top + 1), color=MUTED, linestyle=":", linewidth=0.8, label="Ideal")
    weak = cs[(cs["backend"] == "numba_opt") & (cs["n"] == 100) & (cs["batch"] == 32 * cs["threads"])].sort_values("threads")
    base = weak[weak["threads"] == 1]["median_ms"]
    if not weak.empty and not base.empty:
        ax_w.plot(weak["threads"], base.iloc[0] / weak["median_ms"], color=backend_color("numba_opt"), marker="o",
                  label="B = 32 × threads")  # fmt: skip
    ax_w.axhline(1.0, color=MUTED, linestyle=":", linewidth=0.8, label="Ideal")
    ticks = sorted(int(t) for t in cs["threads"].unique())
    p_cores = (env or {}).get("cpu_p_cores")
    p_line = []
    for ax in (ax_s, ax_w):
        ax.set_xticks(ticks)
        ax.set_xlabel("Threads")
        if p_cores and int(p_cores) < top:
            ax.axvline(int(p_cores), color=MUTED, linestyle="--", linewidth=0.7)
            p_line = [Line2D([], [], color=MUTED, linestyle="--", linewidth=0.7, label=f"{int(p_cores)} performance cores")]
    ax_s.set_ylabel("Speedup over 1 thread")
    ax_s.set_yscale("log", base=2)
    ax_s.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_w.set_ylabel("Weak-scaling efficiency")
    ax_w.set_ylim(0, 1.1)
    handles = ax_s.get_legend_handles_labels()[0] + p_line
    ax_s.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=8, handlelength=1.8,
                ncols=2, borderaxespad=0.0, columnspacing=1.0)  # fmt: skip
    ax_w.legend(loc="center right", fontsize=8, handlelength=1.8)
    return fig


LEVEL_HATCH = dict(zip(CUDA_BACKENDS, ("", "", "////", "....", "xxxx")))
LEVEL_MARKER = dict(zip(CUDA_BACKENDS, ("o", "s", "^", "D", "P")))


def fig_profile(df, profile, tag):
    """F6: DRAM traffic of one step relative to L0, and SM against DRAM throughput for every configuration.

    Levels differ in colour and in hatching (bars) or marker shape (points), so the figure reads in grey.
    """
    if profile is None or profile.empty:
        return None
    summary = profile_summary(_tagged(profile, tag))
    if summary.empty:
        return None
    key = ["dtype", "constraint", "batch", "n", "capacity"]
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(PAGE, 2.6), layout="constrained", width_ratios=(1.2, 1.0))
    shapes = [s for s in ABLATION_SHAPES if ((summary["constraint"] == s[0]) & (summary["batch"] == s[1])
                                              & (summary["n"] == s[2]) & (summary["capacity"] == s[3])).any()]  # fmt: skip
    levels = list(CUDA_BACKENDS[1:])
    width = 0.8 / len(levels)
    fp32 = summary[summary["dtype"] == "float32"].set_index(key[1:])
    base = fp32[fp32["backend"] == "cuda_v1"]["dram_bytes"]
    x = np.arange(len(shapes))
    for k, backend in enumerate(levels):
        level = fp32[fp32["backend"] == backend]["dram_bytes"]
        rel = [float(level.get(s, np.nan) / base.get(s, np.nan)) for s in shapes]
        ax_t.bar(x + (k - (len(levels) - 1) / 2) * width, rel, width=width * 0.92, color=backend_color(backend),
                 hatch=LEVEL_HATCH[backend], edgecolor="white", linewidth=0.0, label=LEVELS[backend])  # fmt: skip
    ax_t.axhline(1.0, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    ax_t.set_xticks(x, [SHAPE_IDS[s] for s in shapes])
    ax_t.set_xlabel("Ablation shape")
    ax_t.set_ylabel("DRAM bytes relative to L0 (FP32)")
    ax_t.set_ylim(0, 1.3)
    ax_t.grid(axis="x", visible=False)
    ax_t.legend(loc="upper center", ncols=len(levels), handlelength=1.6, columnspacing=1.0)
    for backend in CUDA_BACKENDS:
        color = backend_color(backend)
        for dtype in ("float32", "float64"):
            rows = summary[(summary["backend"] == backend) & (summary["dtype"] == dtype)]
            ax_s.scatter(rows["dram_pct"], rows["sm_pct"], marker=LEVEL_MARKER[backend], s=22, zorder=3,
                         facecolors=color if dtype == "float32" else "white", edgecolors=color, linewidths=0.9)  # fmt: skip
    s7 = ABLATION_SHAPES[-1]
    # Labels of the single wide instance in the empty lower right corner, joined to the markers by leader lines.
    for backend, place in (("cuda_v2", (0.6, 0.06)), ("cuda_v3", (0.6, 0.18))):
        row = _one(summary, backend=backend, dtype="float32", constraint=s7[0], batch=s7[1], n=s7[2], capacity=s7[3])
        if row is not None:
            ax_s.annotate(f"S7, {LEVELS[backend]}, FP32", (row["dram_pct"], row["sm_pct"]), xytext=place,
                          textcoords="axes fraction", fontsize=8, color=TEXT, va="center", ha="left",
                          arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6, "shrinkB": 3})  # fmt: skip
    ax_s.set_xlabel("DRAM throughput (% of peak)")
    ax_s.set_ylabel("SM throughput (% of peak)")
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0, 100)
    handles = [Line2D([], [], marker=LEVEL_MARKER[b], color=backend_color(b), linestyle="none", label=LEVELS[b])
               for b in CUDA_BACKENDS]  # fmt: skip
    handles += [Line2D([], [], marker="o", color=MUTED, linestyle="none", label="FP32"),
                Line2D([], [], marker="o", markerfacecolor="white", color=MUTED, linestyle="none", label="FP64")]  # fmt: skip
    ax_s.legend(handles=handles, loc="upper right", ncols=2, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.3)
    return fig


def save_pdf(fig, path: Path) -> None:
    """Vector PDF without a creation date, so a rerun on the same data gives the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


def write_paper_artifacts(
    df: pd.DataFrame,
    envs: dict,
    profile: pd.DataFrame | None,
    profile_env: dict | None,
    tag: str,
    out_dir: Path | str,
    *,
    tie: dict | None = None,
    latency: dict | None = None,
) -> list[Path]:
    """Write every figure, number and table of the paper under ``out_dir`` (``docs/paper``)."""
    out_dir = Path(out_dir)
    figures, generated = out_dir / "figures", out_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    env = envs.get(tag, {})
    nums = paper_numbers(df, env, profile if profile is not None else pd.DataFrame(), profile_env or {}, tag, tie, latency)
    written = []
    write_numbers_tex(nums, generated / "numbers.tex")
    written.append(generated / "numbers.tex")
    tables = {
        "tab_platform": table_platform(nums), "tab_summary": table_summary(nums),
        "tab_ablation": table_ablation(df, tag), "tab_accuracy": table_accuracy(nums),
    }  # fmt: skip
    for name, text in tables.items():
        (generated / f"{name}.tex").write_text("% Generated from results/ by notebooks/evaluation.ipynb. Do not edit.\n" + text)
        written.append(generated / f"{name}.tex")
    with plt.rc_context(PAPER_RC):
        builders = {
            "step_vs_n": lambda: fig_step_vs_n(df, tag),
            "speedup_heatmaps": lambda: fig_speedup_heatmaps(df, tag),
            "capacity": lambda: fig_capacity(df, tag, env),
            "cpu_scaling": lambda: fig_cpu_scaling(df, tag, env),
            "profile": lambda: fig_profile(df, profile, tag),
        }
        for name, build in builders.items():
            fig = build()
            if fig is not None:
                save_pdf(fig, figures / f"{name}.pdf")
                written.append(figures / f"{name}.pdf")
    return written


apply_style()
