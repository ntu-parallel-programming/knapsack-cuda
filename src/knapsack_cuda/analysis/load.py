"""Load ``results/<device-tag>/`` directories into one DataFrame."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from knapsack_cuda.backends import CUDA_BACKENDS
from knapsack_cuda.bench.suites import ABLATION_SHAPES, SUITE_FILES

CONSTRAINT_TITLES = {"knapsack": "Knapsack", "topk": "Top-k"}
SHAPE_COLUMNS = ["constraint", "batch", "n", "capacity"]

NUMERIC = [
    "batch", "n", "capacity", "num_samples", "threads", "gamma", "seed", "repeats",
    "median_ms", "p10_ms", "p90_ms", "mean_ms", "std_ms", "compile_ms",
    "est_table_bytes", "peak_mem_bytes", "max_abs_err_value", "max_abs_err_y", "max_abs_err_vjp",
]  # fmt: skip
MATCH_COLUMNS = ["device_tag", "suite", "constraint", "regularizer", "op", "batch", "n", "capacity", "num_samples"]


def variant_label(backend: str, device: str, dtype: str, threads) -> str:
    parts = [backend, device, dtype]
    if pd.notna(threads):
        parts.append(f"{int(threads)}T")
    return "/".join(parts)


def load_results(root: Path | str = "results") -> tuple[pd.DataFrame, dict[str, dict]]:
    """Concatenate every suite CSV under ``root/*/`` and read each ``env.json``."""
    root = Path(root)
    frames, envs = [], {}
    for env_path in sorted(root.glob("*/env.json")):
        tag = env_path.parent.name
        envs[tag] = json.loads(env_path.read_text())
        for filename in SUITE_FILES.values():
            path = env_path.parent / filename
            if path.exists() and path.stat().st_size > 0:
                frame = pd.read_csv(path, dtype={"error": "string", "run_id": "string"})
                frame.insert(0, "device_tag", tag)
                frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["device_tag", "variant", *NUMERIC]), envs
    df = pd.concat(frames, ignore_index=True)
    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["threads"] = df["threads"].astype("Int64")
    df["variant"] = [
        variant_label(b, d, t, th) for b, d, t, th in zip(df["backend"], df["device"], df["dtype"], df["threads"])
    ]
    # Rows of the follow-up suite (followup_a, followup_b) repeat cases of suites A and B with other variants.
    df["base_suite"] = df["suite"].astype("string").str.removeprefix("followup_")
    return df, envs


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["status"] == "ok") & df["median_ms"].notna()]


def headline_baseline(df: pd.DataFrame, tag: str) -> str | None:
    """``numba_opt/cpu/float64/<max>T``: the multi-threaded fixed CPU baseline."""
    rows = df[(df["device_tag"] == tag) & (df["backend"] == "numba_opt") & (df["dtype"] == "float64")]
    if rows.empty or rows["threads"].isna().all():
        return None
    return variant_label("numba_opt", "cpu", "float64", rows["threads"].max())


def speedup(df: pd.DataFrame, baseline_variant: str, on: list[str] | None = None) -> pd.DataFrame:
    """Baseline median time divided by each variant's median, on matching configs."""
    on = on or MATCH_COLUMNS
    ok = ok_rows(df)
    base = ok[ok["variant"] == baseline_variant][on + ["median_ms"]].rename(columns={"median_ms": "baseline_ms"})
    merged = ok.merge(base, on=on, how="inner")
    merged["speedup"] = merged["baseline_ms"] / merged["median_ms"]
    return merged


def shape_label(constraint: str, batch: int, n: int, capacity: int) -> str:
    """``Knapsack B=256 n=100 C=275`` or ``Top-k B=4096 n=100 k=10``."""
    last = f"k={int(capacity)}" if constraint == "topk" else f"C={int(capacity)}"
    return f"{CONSTRAINT_TITLES.get(constraint, constraint)} B={int(batch)} n={int(n)} {last}"


def ablation_ratios(
    df: pd.DataFrame, tag: str | None, *, suite: str, op: str, dtype: str, column: str, level_over_base: bool
) -> pd.DataFrame:
    """Per shape and ladder level, ``column`` of the level relative to ``cuda_v1``.

    ``level_over_base=False`` gives base / level (a speedup), ``True`` gives
    level / base (e.g. relative memory). Only shapes where ``cuda_v1`` was
    measured appear; a level that was not measured is NaN.
    """
    base, levels = CUDA_BACKENDS[0], list(CUDA_BACKENDS[1:])
    if df.empty or column not in df.columns:
        return pd.DataFrame(columns=levels)
    sub = ok_rows(df)
    sub = sub[(sub["suite"] == suite) & (sub["op"] == op) & (sub["dtype"] == dtype) & (sub["device"] == "cuda")]
    if tag is not None:
        sub = sub[sub["device_tag"] == tag]
    sub = sub[sub["backend"].isin(CUDA_BACKENDS) & sub[column].notna()]
    if sub.empty or base not in set(sub["backend"]):
        return pd.DataFrame(columns=levels)
    table = sub.pivot_table(index=SHAPE_COLUMNS, columns="backend", values=column, aggfunc="min")
    table = table[table[base].notna()]
    out = pd.DataFrame(index=table.index)
    for level in levels:
        values = table[level] if level in table.columns else float("nan")
        out[level] = values / table[base] if level_over_base else table[base] / values
    order = {shape: i for i, shape in enumerate(ABLATION_SHAPES)}
    keys = sorted(out.index, key=lambda k: (order.get(tuple(k), len(order)), k))
    out = out.loc[keys]
    out.index = [shape_label(*k) for k in keys]
    return out


def ablation_table(
    df: pd.DataFrame, tag: str | None = None, *, suite: str = "ablation", op: str = "step", dtype: str = "float32"
) -> pd.DataFrame:
    """Speedup of every cuda_v2 ladder level over cuda_v1, per ablation shape."""
    return ablation_ratios(df, tag, suite=suite, op=op, dtype=dtype, column="median_ms", level_over_base=False)


# -- Nsight Compute profiles (results/<tag>/profile.csv) ------------------------------------------
PROFILE_KEY = ["backend", "dtype", "constraint", "batch", "n", "capacity"]
PROFILE_PERCENTS = {
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "fp64_pipe_pct": "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
    "fma_pipe_pct": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
}
PROFILE_WEIGHTS = {"l2_hit_pct": "lts__t_sectors.sum"}  # weights other than kernel time
PROFILE_INPUTS = [
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    *PROFILE_PERCENTS.values(), *PROFILE_WEIGHTS.values(),
]  # fmt: skip


def load_latency(root: Path | str, tag: str) -> dict:
    """``root/<tag>/latency.json`` (launch and synchronization latency, written by
    ``scripts/measure_latency.py``), or ``{}`` when it was not measured."""
    path = Path(root) / tag / "latency.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_profile(root: Path | str = "results") -> pd.DataFrame:
    """Every ``root/*/profile.csv`` (one row per kernel launch) with a ``device_tag`` column."""
    from knapsack_cuda.bench.profiling import PROFILE_COLUMNS, PROFILE_METRICS

    frames = []
    for path in sorted(Path(root).glob("*/profile.csv")):
        if path.stat().st_size > 0:
            frame = pd.read_csv(path, dtype={"error": "string", "backend_config": "string", "kernel": "string"})
            frame.insert(0, "device_tag", path.parent.name)
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["device_tag", *PROFILE_COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    for column in ["batch", "n", "capacity"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("int64")
    for column in PROFILE_METRICS:
        # Profiles written before a metric was added have no column for it.
        df[column] = pd.to_numeric(df[column], errors="coerce") if column in df.columns else float("nan")
    return df


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Mean of ``values`` weighted by ``weights`` over the rows where both are known."""
    known = values.notna() & weights.notna()
    total = float(weights[known].sum())
    return float((values[known] * weights[known]).sum() / total) if total > 0 else math.nan


def profile_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per profiled configuration: total kernel time and DRAM traffic of one ``step``,
    achieved DRAM bandwidth (bytes per ns, i.e. GB/s), and the percentage metrics averaged over the
    kernels (weighted by kernel time, the L2 hit rate by L2 sectors when they were collected)."""
    ok = df[df["status"] == "ok"]
    keys = (["device_tag"] if "device_tag" in ok.columns else []) + PROFILE_KEY
    columns = [*keys, "kernels", "time_ms", "dram_bytes", "dram_gbps", *PROFILE_PERCENTS]
    if ok.empty:
        return pd.DataFrame(columns=columns)
    records = []
    for key, group in ok.groupby(keys, sort=False):
        group = group.reindex(columns=list(dict.fromkeys([*group.columns, *PROFILE_INPUTS])))
        time_ns = group["gpu__time_duration.sum"]
        traffic = group["dram__bytes_read.sum"].add(group["dram__bytes_write.sum"], fill_value=0)
        dram = float(traffic.sum(min_count=1))
        total_ns = float(time_ns.sum(min_count=1))
        record = dict(zip(keys, key))
        record.update(
            kernels=len(group), time_ms=total_ns / 1e6, dram_bytes=dram,
            dram_gbps=dram / total_ns if total_ns > 0 else math.nan,
        )  # fmt: skip
        for name, metric in PROFILE_PERCENTS.items():
            weights = group[PROFILE_WEIGHTS.get(name, "gpu__time_duration.sum")]
            if weights.isna().all():
                weights = time_ns
            record[name] = _weighted_mean(group[metric], weights)
        records.append(record)
    return pd.DataFrame(records, columns=columns)
