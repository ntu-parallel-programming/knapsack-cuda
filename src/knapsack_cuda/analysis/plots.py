"""Paper figures for the evaluation notebook.

Every ``fig_*`` function takes the DataFrame from ``load_results``, a device
tag and that device's ``env`` dict, and returns a matplotlib Figure, or
``None`` when the needed rows are absent. Only rows with ``status == "ok"``
are plotted as measurements. Other statuses are marked where relevant.

Colour encodes the backend (fixed order, never cycled). Line style encodes
precision (solid for float64, dashed for float32). Square markers denote
single-threaded CPU runs.
"""

from __future__ import annotations

import logging
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from knapsack_cuda.analysis.load import ablation_ratios, headline_baseline, ok_rows, speedup
from knapsack_cuda.backends import BACKEND_NAMES, CUDA_BACKENDS

# Categorical slots of the validated reference palette (light surface).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Our CUDA kernels: one blue ramp in ladder order, later optimisation steps
# darker (steps 250/300/350/400/600 of the reference blue). The main figures
# show cuda_v1, cuda_v2 and cuda_v3 next to the baselines, and those three
# together with the baselines pass the categorical validator. The intermediate
# levels only appear in the ablation figure, where each bar is also labelled on
# its axis, so identity never rests on colour alone.
CUDA_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#1757ac"]
# Baselines: fixed categorical hues.
# torch_graph is a darker step of the torch_naive green, numba_ref a darker yellow than the reference slot,
# so that every pair of lines in the paper figures passes the colour-vision checks of the palette validator.
BASELINE_COLORS = {"numba_opt": "#f47230", "torch_naive": "#00b894", "torch_graph": "#008066", "numba_ref": "#d8b200"}
# Remaining categorical slots for anything else (hashed, so independent of drawing order).
OTHER_COLORS = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BACKEND_ORDER = [*CUDA_BACKENDS, *BASELINE_COLORS]
_KNOWN_BACKENDS = BACKEND_ORDER + [b for b in BACKEND_NAMES if b not in BACKEND_ORDER]
REGULARIZER_COLORS = {"gini": PALETTE[5], "tsallis": PALETTE[6]}
OP_NAMES = {"value": "Value", "layer": "Layer", "sample": "Sampling", "vjp": "VJP", "step": "Step"}
CONSTRAINT_NAMES = {"knapsack": "Knapsack", "topk": "Top-k"}
REGULARIZER_NAMES = {"shannon": "Shannon", "gini": "Gini", "tsallis": "Tsallis"}
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "speedup", ["#b8292f", "#ec4647", "#efefef", "#257de0", "#0f4a96"]
)


def apply_style() -> None:
    """Times-like serif text, recessive axes, vector-friendly output."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update(
        {
            "font.family": ["serif"],
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "lines.linewidth": 1.5,
            "lines.markersize": 4.5,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


apply_style()


# ----------------------------------------------------------------------------
# Encoding helpers
# ----------------------------------------------------------------------------


def _backend_slot(backend: str) -> int:
    """Legend rank: our CUDA kernels, then the baselines, then everything else."""
    if backend in _KNOWN_BACKENDS:
        return _KNOWN_BACKENDS.index(backend)
    return len(_KNOWN_BACKENDS) + zlib.crc32(backend.encode()) % len(OTHER_COLORS)


def backend_color(backend: str) -> str:
    """Fixed colour per backend, independent of drawing order."""
    if backend in CUDA_BACKENDS:
        return CUDA_RAMP[min(CUDA_BACKENDS.index(backend), len(CUDA_RAMP) - 1)]
    if backend in BASELINE_COLORS:
        return BASELINE_COLORS[backend]
    return OTHER_COLORS[zlib.crc32(backend.encode()) % len(OTHER_COLORS)]


def _parse(variant: str) -> tuple[str, str, str, int | None]:
    parts = variant.split("/")
    threads = int(parts[3][:-1]) if len(parts) > 3 else None
    return parts[0], parts[1], parts[2], threads


def pretty_label(variant: str) -> str:
    backend, device, dtype, threads = _parse(variant)
    precision = "FP32" if dtype == "float32" else "FP64"
    where = f"{threads} thread{'s' if threads != 1 else ''}" if threads is not None else device.upper()
    return f"{backend} {precision} ({where})"


def line_style(variant: str) -> dict:
    backend, _device, dtype, threads = _parse(variant)
    return {
        "color": backend_color(backend),
        "linestyle": "--" if dtype == "float32" else "-",
        "marker": "s" if threads == 1 else "o",
        "markerfacecolor": "white" if threads == 1 else backend_color(backend),
        "markeredgewidth": 1.2,
    }


def _variant_order(variants) -> list[str]:
    def key(v):
        backend, device, dtype, threads = _parse(v)
        return (_backend_slot(backend), device, dtype != "float64", -(threads or 10**6))

    return sorted(set(variants), key=key)


def _select(df: pd.DataFrame, tag: str, suite: str, ok: bool = True, **eq) -> pd.DataFrame:
    if df.empty:
        return df
    sub = df[(df["device_tag"] == tag) & (df["suite"] == suite)]
    for column, value in eq.items():
        sub = sub[sub[column] == value]
    return ok_rows(sub) if ok else sub


def _pick(available, preferred) -> list:
    """Preferred values that exist, else up to three spread-out available ones."""
    available = sorted(set(int(a) for a in available))
    chosen = [p for p in preferred if p in available]
    if chosen:
        return chosen
    if len(available) <= 3:
        return available
    return [available[0], available[len(available) // 2], available[-1]]


def _closest(available, target: int) -> int | None:
    available = sorted(set(int(a) for a in available))
    if not available:
        return None
    return min(available, key=lambda a: (abs(np.log(a) - np.log(target)), -a))


def _figure_legend(fig, variants, extra=None) -> None:
    """Shared legend above the panels (figure must use the constrained layout)."""
    handles = [Line2D([], [], label=pretty_label(v), **line_style(v)) for v in variants]
    handles += extra or []
    fig.legend(handles=handles, loc="outside upper center", ncols=min(4, len(handles)))


def _side_legend(ax, variants) -> None:
    """Legend to the right of a single-panel figure."""
    handles = [Line2D([], [], label=pretty_label(v), **line_style(v)) for v in variants]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))


def _fmt_ms(value: float) -> str:
    if value >= 100:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _fmt_speedup(value: float) -> str:
    """Two significant digits below 10, whole numbers above."""
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:.2g}"


# ----------------------------------------------------------------------------
# Suite A figures
# ----------------------------------------------------------------------------


def fig_step_vs_n(df, tag, env=None, *, suite="a", op="step", constraint="knapsack", batches=(1, 256, 4096)):
    """Time per call vs number of items, one panel per (batch, regularizer)."""
    sub = _select(df, tag, suite, op=op, constraint=constraint)
    if sub.empty:
        return None
    batches = _pick(sub["batch"], batches)
    regs = [r for r in ("shannon", "gini", "tsallis") if r in set(sub["regularizer"])]
    fig, axes = plt.subplots(
        len(batches), len(regs), figsize=(2.4 * len(regs) + 0.6, 2.0 * len(batches) + 0.8),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )  # fmt: skip
    variants = _variant_order(sub["variant"])
    for r, batch in enumerate(batches):
        for c, reg in enumerate(regs):
            ax = axes[r, c]
            panel = sub[(sub["batch"] == batch) & (sub["regularizer"] == reg)]
            for v in variants:
                line = panel[panel["variant"] == v].sort_values("n")
                if not line.empty:
                    ax.plot(line["n"], line["median_ms"], **line_style(v))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{REGULARIZER_NAMES[reg]}, B = {batch}")
            if r == len(batches) - 1:
                ax.set_xlabel("Number of items n")
            if c == 0:
                ax.set_ylabel(f"{OP_NAMES[op]} time (ms)")
    _figure_legend(fig, variants)
    return fig


def fig_speedup_heatmap(
    df, tag, env=None, *, suite="a", op="step", constraint="knapsack", regularizer="shannon", baseline=None, max_panels=4
):
    """Speedup over the headline CPU baseline on the batch x n grid."""
    baseline = baseline or (headline_baseline(df, tag) if not df.empty else None)
    if baseline is None:
        return None
    sub = _select(df, tag, suite, op=op, constraint=constraint, regularizer=regularizer)
    if sub.empty:
        return None
    s = speedup(sub, baseline)
    targets = [v for v in _variant_order(s["variant"]) if v != baseline]
    # The first and the last level of our CUDA ladder first (where it starts and where it ends), then the
    # other GPU variants, then the CPU ones.
    levels = [b for b in CUDA_BACKENDS if any(_parse(v)[0] == b for v in targets)]
    ends = {levels[0], levels[-1]} if levels else set()
    targets = sorted(targets, key=lambda v: (_parse(v)[0] not in ends, _parse(v)[1] == "cpu"))[:max_panels]
    if not targets:
        return None
    batches = sorted(sub["batch"].unique())
    items = sorted(sub["n"].unique())
    logs = np.log10(s[s["variant"].isin(targets)]["speedup"].to_numpy())
    span = max(0.3, float(np.nanmax(np.abs(logs)))) if logs.size else 1.0
    norm = mcolors.TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)
    panel_width = max(2.0, 0.42 * len(items))
    fig, axes = plt.subplots(
        1, len(targets), figsize=(panel_width * len(targets) + 1.4, 0.35 * len(batches) + 1.6),
        squeeze=False, layout="constrained",
    )  # fmt: skip
    image = None
    for ax, v in zip(axes[0], targets):
        grid = (
            s[s["variant"] == v].pivot_table(index="batch", columns="n", values="speedup")
            .reindex(index=batches, columns=items)
        )  # fmt: skip
        values = np.log10(grid.to_numpy(dtype=float))
        image = ax.imshow(values, cmap=DIVERGING, norm=norm, aspect="auto", origin="lower")
        for (i, j), val in np.ndenumerate(grid.to_numpy(dtype=float)):
            if np.isnan(val):
                ax.text(j, i, "n/a", ha="center", va="center", color=MUTED, fontsize=6.5)
            else:
                strong = abs(np.log10(val)) > 0.6 * span
                ax.text(j, i, _fmt_speedup(val), ha="center", va="center", fontsize=6.5, color="white" if strong else TEXT)
        ax.set_xticks(range(len(items)), [str(n) for n in items])
        ax.set_yticks(range(len(batches)), [str(b) for b in batches])
        ax.set_xlabel("Number of items n")
        ax.set_title(pretty_label(v))
        ax.grid(False)
    axes[0, 0].set_ylabel("Batch size B")
    cbar = fig.colorbar(image, ax=axes[0].tolist(), shrink=0.9)
    ticks = [t for t in (-3, -2, -1, 0, 1, 2, 3) if -span <= t <= span]
    cbar.set_ticks(ticks, labels=[f"{10.0**t:g}×" for t in ticks])
    cbar.set_label(f"Speedup over {pretty_label(baseline)}")
    fig.suptitle(f"{OP_NAMES[op]} speedup ({CONSTRAINT_NAMES[constraint]}, {REGULARIZER_NAMES[regularizer]})")
    return fig


def fig_throughput_vs_batch(df, tag, env=None, *, suite="a", op="step", constraint="knapsack", regularizer="shannon", n=100):
    """Instances processed per second vs batch size."""
    sub = _select(df, tag, suite, op=op, constraint=constraint, regularizer=regularizer)
    if sub.empty:
        return None
    n = _closest(sub["n"], n)
    sub = sub[sub["n"] == n]
    variants = _variant_order(sub["variant"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for v in variants:
        line = sub[sub["variant"] == v].sort_values("batch")
        ax.plot(line["batch"], line["batch"] / (line["median_ms"] / 1e3), **line_style(v))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch size B")
    ax.set_ylabel(f"{OP_NAMES[op]} throughput (instances/s)")
    ax.set_title(f"{CONSTRAINT_NAMES[constraint]}, {REGULARIZER_NAMES[regularizer]}, n = {n}")
    _side_legend(ax, variants)
    fig.tight_layout()
    return fig


def _representative(sub, batch, n):
    pairs = sub.groupby(["batch", "n"]).size().index.tolist()
    if not pairs:
        return None
    if (batch, n) in pairs:
        return batch, n
    return max(pairs, key=lambda p: (min(p[0], batch) * min(p[1], n), p))


def fig_op_breakdown(df, tag, env=None, *, suite="a", constraint="knapsack", regularizer="shannon", batch=256, n=100):
    """Time of each algorithm at one representative configuration."""
    sub = _select(df, tag, suite, constraint=constraint, regularizer=regularizer)
    if sub.empty:
        return None
    config = _representative(sub, batch, n)
    batch, n = config
    sub = sub[(sub["batch"] == batch) & (sub["n"] == n)]
    max_samples = sub.loc[sub["op"] == "sample", "num_samples"].max()
    panels = [("value", "Value (Alg. 1)"), ("layer", "Layer (Alg. 2)"), ("sample", "Sampling (Alg. 3)"), ("vjp", "VJP (Alg. 4)")]
    panels = [(op, title) for op, title in panels if op in set(sub["op"])]
    if not panels:
        return None
    variants = _variant_order(sub["variant"])
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels) + 1.2, 0.32 * len(variants) + 1.3), sharey=True, squeeze=False)
    for ax, (op, title) in zip(axes[0], panels):
        rows = sub[sub["op"] == op]
        if op == "sample":
            rows = rows[rows["num_samples"] == max_samples]
            title = f"Sampling (Alg. 3, S = {int(max_samples)})"
        values = [rows.loc[rows["variant"] == v, "median_ms"].min() for v in variants]
        y = np.arange(len(variants))
        for yi, v, val in zip(y, variants, values):
            if np.isnan(val):
                ax.text(0, yi, " n/a", va="center", fontsize=7, color=MUTED)
                continue
            backend, _, dtype, _ = _parse(v)
            ax.barh(yi, val, height=0.7, color=backend_color(backend), hatch="////" if dtype == "float32" else None,
                    edgecolor="white", linewidth=0.0)  # fmt: skip
            ax.text(val, yi, f" {_fmt_ms(val)}", va="center", fontsize=7, color=TEXT)
        ax.set_yticks(y, [pretty_label(v) for v in variants])
        ax.invert_yaxis()
        ax.set_xlim(0, np.nanmax(values) * 1.35 if np.isfinite(np.nanmax(values)) else 1)
        ax.set_xlabel("Time (ms)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Per-algorithm time ({CONSTRAINT_NAMES[constraint]}, {REGULARIZER_NAMES[regularizer]}, B = {batch}, n = {n})")
    if any(_parse(v)[2] == "float32" for v in variants):
        fig.legend(
            handles=[Patch(facecolor=MUTED, label="FP64"), Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="FP32")],
            loc="upper right", ncols=2,
        )  # fmt: skip
    fig.tight_layout()
    return fig


def fig_regularizer_cost(df, tag, env=None, *, suite="a", op="step", constraint="knapsack", batch=256, n=100):
    """Cost of Gini / Tsallis relative to Shannon for each implementation."""
    sub = _select(df, tag, suite, op=op, constraint=constraint)
    if sub.empty or "shannon" not in set(sub["regularizer"]):
        return None
    config = _representative(sub, batch, n)
    batch, n = config
    sub = sub[(sub["batch"] == batch) & (sub["n"] == n)]
    others = [r for r in ("gini", "tsallis") if r in set(sub["regularizer"])]
    if not others:
        return None
    variants = _variant_order(sub["variant"])
    fig, ax = plt.subplots(figsize=(5.4, 0.38 * len(variants) * len(others) + 1.2))
    height = 0.8 / len(others)
    for k, reg in enumerate(others):
        ratios = []
        for v in variants:
            rows = sub[sub["variant"] == v].set_index("regularizer")["median_ms"]
            ratios.append(rows.get(reg, np.nan) / rows.get("shannon", np.nan))
        y = np.arange(len(variants)) + (k - (len(others) - 1) / 2) * height
        ax.barh(y, ratios, height=height * 0.92, color=REGULARIZER_COLORS[reg], label=reg.capitalize())
        for yi, ratio in zip(y, ratios):
            if np.isfinite(ratio):
                ax.text(ratio, yi, f" {ratio:.2f}", va="center", fontsize=7)
    ax.axvline(1.0, color=MUTED, linewidth=1.0, linestyle=":")
    ax.set_yticks(np.arange(len(variants)), [pretty_label(v) for v in variants])
    ax.invert_yaxis()
    ax.set_xlabel(f"{OP_NAMES[op]} time relative to Shannon")
    ax.set_title(f"{CONSTRAINT_NAMES[constraint]}, B = {batch}, n = {n}")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    return fig


def fig_precision(df, tag, env=None, *, suite="a", op="step", constraint="knapsack", regularizer="shannon", batch=256):
    """FP64/FP32 time ratio and FP32 error vs n."""
    sub = _select(df, tag, suite, op=op, constraint=constraint, regularizer=regularizer)
    if sub.empty:
        return None
    batch = _closest(sub["batch"], batch)
    sub = sub[sub["batch"] == batch]
    fig, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    drawn_t = drawn_e = False
    groups = sub.assign(key=[(b, d, t) for b, d, t in zip(sub["backend"], sub["device"], sub["threads"])])
    for (backend, device, threads), rows in groups.groupby("key", sort=False):
        f32 = rows[rows["dtype"] == "float32"].set_index("n")["median_ms"]
        f64 = rows[rows["dtype"] == "float64"].set_index("n")["median_ms"]
        common = sorted(set(f32.index) & set(f64.index))
        if common:
            v64 = rows[rows["dtype"] == "float64"]["variant"].iloc[0]
            style = line_style(v64)
            label = pretty_label(v64).replace("FP64 ", "")
            ax_t.plot(common, [f64[c] / f32[c] for c in common], label=label, **style)
            drawn_t = True
    for v in _variant_order(sub[sub["dtype"] == "float32"]["variant"]):
        line = sub[(sub["variant"] == v) & sub["max_abs_err_vjp"].notna()].sort_values("n")
        if not line.empty:
            ax_e.plot(line["n"], line["max_abs_err_vjp"].clip(lower=1e-16), label=pretty_label(v), **line_style(v))
            drawn_e = True
    if not (drawn_t or drawn_e):
        plt.close(fig)
        return None
    ax_t.axhline(1.0, color=MUTED, linewidth=1.0, linestyle=":")
    for ax in (ax_t, ax_e):
        ax.set_xscale("log")
        ax.set_xlabel("Number of items n")
    ax_t.set_ylabel("Time ratio FP64 / FP32")
    ax_t.set_title(f"Runtime ratio ({OP_NAMES[op]}, B = {batch})")
    ax_e.set_yscale("log")
    ax_e.set_ylabel("Max. absolute VJP error")
    ax_e.set_title("FP32 accuracy")
    if drawn_t:
        ax_t.legend()
    if drawn_e:
        ax_e.legend()
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Suite B and CPU scaling
# ----------------------------------------------------------------------------


def fig_capacity_scaling(df, tag, env=None, *, suite="b", op="step", regularizer="shannon", batch=1):
    """Time and memory vs capacity C; failed configs are marked."""
    all_rows = _select(df, tag, suite, ok=False, op=op, regularizer=regularizer, batch=batch)
    if all_rows.empty:
        return None
    ok = ok_rows(all_rows)
    items = sorted(all_rows["n"].unique())
    fig, axes = plt.subplots(1, len(items) + 1, figsize=(3.1 * (len(items) + 1), 3.3), squeeze=False, layout="constrained")
    variants = _variant_order(all_rows["variant"])
    failed_handle = Line2D([], [], color=MUTED, marker="x", linestyle="none", label="Not measured")
    any_failed = bool((all_rows["status"] != "ok").any())
    for ax, n in zip(axes[0], items):
        panel = ok[ok["n"] == n]
        for v in variants:
            line = panel[panel["variant"] == v].sort_values("capacity")
            if not line.empty:
                ax.plot(line["capacity"], line["median_ms"], **line_style(v))
        failed = all_rows[(all_rows["n"] == n) & (all_rows["status"] != "ok")]
        ax.set_xscale("log")
        if not panel.empty:
            ax.set_yscale("log")
        if not failed.empty:
            top = ax.get_ylim()[1]
            for v in variants:
                pts = failed[failed["variant"] == v]
                ax.scatter(pts["capacity"], [top] * len(pts), marker="x", color=line_style(v)["color"], s=22, clip_on=False, zorder=3)
        ax.set_xlabel("Capacity C")
        ax.set_ylabel(f"{OP_NAMES[op]} time (ms)")
        ax.set_title(f"n = {n}, B = {batch}")
    ax_m = axes[0, -1]
    # Estimates are backend-specific: one line per backend and precision, at the largest n.
    n_max = items[-1]
    largest = all_rows[all_rows["n"] == n_max]
    for (backend, dtype), rows in largest.groupby(["backend", "dtype"], sort=False):
        rows = rows.drop_duplicates("capacity").sort_values("capacity")
        if rows["est_table_bytes"].notna().any():
            precision = "FP32" if dtype == "float32" else "FP64"
            ax_m.plot(rows["capacity"], rows["est_table_bytes"] / 2**30, color=backend_color(backend),
                      linestyle="--" if dtype == "float32" else "-", marker=None, label=f"{backend} {precision}")  # fmt: skip
    env = env or {}
    ax_m.set_xscale("log")
    ax_m.set_yscale("log")
    limits = [(v / 2**30, label) for v, label in ((env.get("gpu_memory_bytes"), "GPU memory"), (env.get("ram_bytes"), "Host RAM")) if v]
    if limits and ax_m.lines:
        low, high = ax_m.get_ylim()
        ax_m.set_ylim(low, max(high, max(v for v, _ in limits) * 3))
        # Label the lower limit below its line and the upper one above, so close limits stay legible.
        for k, (value, label) in enumerate(sorted(limits)):
            below = k == 0 and len(limits) > 1
            ax_m.axhline(value, color=TEXT, linewidth=0.9, linestyle=":")
            ax_m.text(ax_m.get_xlim()[1], value, f"{label} ", ha="right", va="top" if below else "bottom", fontsize=7, color=TEXT)
    ax_m.set_xlabel("Capacity C")
    ax_m.set_ylabel("Estimated peak memory (GiB)")
    ax_m.set_title(f"Estimated memory ({OP_NAMES[op]}, n = {n_max})")
    if ax_m.lines:
        # Below the panel, so it never covers the curves or the memory limit labels.
        ax_m.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
    _figure_legend(fig, variants, extra=[failed_handle] if any_failed else None)
    return fig


def fig_cpu_scaling(df, tag, env=None, *, suite="cpu_scaling", op="step"):
    """Strong scaling (speedup vs threads) and weak-scaling efficiency."""
    sub = _select(df, tag, suite, op=op)
    if sub.empty:
        return None
    env = env or {}
    max_threads = int(env.get("numba_num_threads") or sub["threads"].max())
    fig, (ax_s, ax_w) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    configs = [
        ("numba_opt", 256, 100, "numba_opt, B = 256, n = 100", "o", "-"),
        ("numba_opt", 1, 1000, r"numba_opt, B = 1, n = 1000, C = $10^5$", "^", "-"),
        ("numba_ref", 256, 100, "numba_ref, B = 256, n = 100", "o", "--"),
    ]
    drawn = False
    for backend, batch, n, label, marker, style in configs:
        rows = sub[(sub["backend"] == backend) & (sub["batch"] == batch) & (sub["n"] == n)].sort_values("threads")
        base = rows[rows["threads"] == 1]["median_ms"]
        if rows.empty or base.empty:
            continue
        ax_s.plot(rows["threads"], base.iloc[0] / rows["median_ms"], color=backend_color(backend), marker=marker,
                  linestyle=style, label=label)  # fmt: skip
        drawn = True
    weak = sub[(sub["backend"] == "numba_opt") & (sub["n"] == 100) & (sub["batch"] == 32 * sub["threads"])].sort_values("threads")
    weak_base = weak[weak["threads"] == 1]["median_ms"]
    if not weak.empty and not weak_base.empty:
        ax_w.plot(weak["threads"], weak_base.iloc[0] / weak["median_ms"], color=backend_color("numba_opt"), marker="o",
                  label="numba_opt, B = 32 × threads, n = 100")  # fmt: skip
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    threads = np.arange(1, max_threads + 1)
    ax_s.plot(threads, threads, color=MUTED, linestyle=":", linewidth=1.0, label="Ideal")
    ax_w.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0, label="Ideal")
    ticks = sorted(int(t) for t in sub["threads"].dropna().unique())
    p_cores = env.get("cpu_p_cores")
    for ax in (ax_s, ax_w):
        ax.set_xticks(ticks)
        if p_cores and int(p_cores) < max_threads:
            ax.axvline(int(p_cores), color=MUTED, linestyle="--", linewidth=0.8)
            ax.text(int(p_cores), ax.get_ylim()[1], " P-core count", va="top", fontsize=7, color=MUTED)
        ax.set_xlabel("Threads")
        ax.legend(fontsize=7)
    ax_s.set_ylabel("Speedup over 1 thread")
    ax_s.set_title(f"Strong scaling ({OP_NAMES[op]})")
    ax_w.set_ylabel("Weak-scaling efficiency")
    ax_w.set_ylim(bottom=0)
    ax_w.set_title(f"Weak scaling ({OP_NAMES[op]})")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Ablation of the CUDA optimisation ladder
# ----------------------------------------------------------------------------

# What each level adds on top of the previous one (figure notes).
LEVEL_NAMES = {
    "cuda_v2_rows": "cuda_v2_rows (rows in shared memory)",
    "cuda_v2_fused": "cuda_v2_fused (fused reductions, fewer tables)",
    "cuda_v2": "cuda_v2 (warp groups, tuned launch)",
    "cuda_v3": "cuda_v3 (several blocks per instance)",
}


def _shape_tick(label: str) -> str:
    """``Knapsack B=256 n=100 C=275`` -> two lines (panel title)."""
    kind, rest = label.split(" ", 1)
    return f"{kind}\n{rest}"


# Axis labels of the ablation panels, in ladder order.
LEVEL_TICKS = {"cuda_v2_rows": "rows", "cuda_v2_fused": "fused", "cuda_v2": "v2", "cuda_v3": "v3"}


def _ablation_bars(table, *, title, ylabel, reference_label, label_values):
    """Small multiples: one panel per shape, one labelled bar per ladder level, a reference line at 1.

    Each panel has its own y scale, so a very large speedup on one shape does not flatten the others.
    """
    levels = list(table.columns)
    ncols = min(4, len(table))
    nrows = int(np.ceil(len(table) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.85 * ncols + 0.6, 2.05 * nrows + 1.0), squeeze=False)
    x = np.arange(len(levels))
    for ax, (shape, row) in zip(axes.flat, table.iterrows()):
        values = row.to_numpy(dtype=float)
        top = max(1.2, float(np.nanmax(values)) * 1.22) if np.isfinite(values).any() else 1.2
        for xi, level in zip(x, levels):
            value = row[level]
            if not np.isfinite(value):
                ax.text(xi, 0.03 * top, "n/a", ha="center", va="bottom", fontsize=6, color=MUTED)
                continue
            ax.bar(xi, value, width=0.72, color=backend_color(level), edgecolor="white", linewidth=0.0)
            if label_values:
                ax.text(xi, value, f"{_fmt_speedup(value)}×", ha="center", va="bottom", fontsize=6.5, color=TEXT)
        ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_xticks(x, [LEVEL_TICKS.get(level, level) for level in levels])
        ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_ylim(0, top)
        ax.set_title(_shape_tick(shape), fontsize=8)
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(table) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    notes = ", ".join(LEVEL_NAMES.get(level, level) for level in levels)
    fig.suptitle(title)
    fig.text(0.5, 0.005, f"Dashed line: {reference_label}. Levels: {notes}.", ha="center", va="bottom", fontsize=7,
             color=MUTED, wrap=True)  # fmt: skip
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_ablation(df, tag, env=None, *, suite="ablation", op="step", dtype="float32"):
    """Speedup of each optimisation level over cuda_v1, per representative shape."""
    table = ablation_ratios(df, tag, suite=suite, op=op, dtype=dtype, column="median_ms", level_over_base=False)
    if table.empty or table.isna().all().all():
        return None
    precision = "FP32" if dtype == "float32" else "FP64"
    return _ablation_bars(
        table, title=f"Speedup of each optimisation over cuda_v1 ({OP_NAMES[op]}, {precision})",
        ylabel="Speedup over cuda_v1", reference_label="cuda_v1", label_values=True,
    )  # fmt: skip


def fig_ablation_memory(df, tag, env=None, *, suite="ablation", op="step", dtype="float32"):
    """Measured peak GPU memory of each optimisation level relative to cuda_v1."""
    table = ablation_ratios(df, tag, suite=suite, op=op, dtype=dtype, column="peak_mem_bytes", level_over_base=True)
    if table.empty or table.isna().all().all():
        return None
    precision = "FP32" if dtype == "float32" else "FP64"
    return _ablation_bars(
        table, title=f"Peak GPU memory relative to cuda_v1 ({OP_NAMES[op]}, {precision})",
        ylabel="Peak memory relative to cuda_v1", reference_label="cuda_v1", label_values=False,
    )  # fmt: skip


# ----------------------------------------------------------------------------
# Tables and output
# ----------------------------------------------------------------------------


def summary_table(df, tag, *, op="step", suites=("a", "b"), baseline: str | None = None) -> pd.DataFrame:
    """Best and median speedup of each variant over ``baseline`` (default: the headline CPU baseline)."""
    columns = ["suite", "variant", "configs", "max_speedup", "median_speedup", "best_config"]
    baseline = baseline or (headline_baseline(df, tag) if not df.empty else None)
    if baseline is None:
        return pd.DataFrame(columns=columns)
    out = []
    for suite in suites:
        sub = _select(df, tag, suite, ok=False, op=op)
        if sub.empty:
            continue
        s = speedup(sub, baseline)
        for v, rows in s[s["variant"] != baseline].groupby("variant"):
            best = rows.loc[rows["speedup"].idxmax()]
            out.append(
                {
                    "suite": suite,
                    "variant": pretty_label(v),
                    "configs": len(rows),
                    "max_speedup": round(float(rows["speedup"].max()), 3),
                    "median_speedup": round(float(rows["speedup"].median()), 3),
                    "best_config": (
                        f"{CONSTRAINT_NAMES.get(best['constraint'], best['constraint'])}, "
                        f"{REGULARIZER_NAMES.get(best['regularizer'], best['regularizer'])}, "
                        f"B = {best['batch']}, n = {best['n']}, C = {best['capacity']}"
                    ),
                }
            )
    return pd.DataFrame(out, columns=columns)


def save_figure(fig, name: str, out_dir: Path | str = Path("notebooks/figures")) -> None:
    """Write ``name.pdf`` (for LaTeX) and ``name.png``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")
