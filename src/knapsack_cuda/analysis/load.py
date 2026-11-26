"""Load ``results/<device-tag>/`` directories into one DataFrame."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from knapsack_cuda.bench.suites import SUITE_FILES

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
