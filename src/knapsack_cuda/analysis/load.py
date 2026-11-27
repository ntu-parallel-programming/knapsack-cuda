"""Load ``results/<device-tag>/`` directories into one DataFrame."""

from __future__ import annotations

import json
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
