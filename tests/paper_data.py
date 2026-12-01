"""A synthetic results directory with every backend of the RTX 4090 run (for figure and paper tests).

Times follow simple rules so tests can predict speedups: the CPU baseline takes ``B * n * C / 1e6`` ms
with 20 threads (FP64) and less in FP32, the GPU levels are faster by fixed factors, and a few cases
are OOM or slower on the GPU, as in the real run. The follow-up suite adds Numba-Opt with 8 and 12
threads (12 threads win for B = 8), PyTorch as a CUDA graph (4x faster than eager), and L3 and L4 with
the fixed launch rule (L4 3x slower on single instances of suite B, where the tuner picks more blocks).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from knapsack_cuda.analysis.load import variant_label

GPU_FACTORS = {"torch_naive": 0.5, "cuda_v1": 4.0, "cuda_v2_rows": 4.0, "cuda_v2_fused": 6.0, "cuda_v2": 8.0, "cuda_v3": 8.0}
BATCHES = (1, 256, 4096)
ITEMS = (10, 100, 1000)
ENV = {
    "gpu_name": "NVIDIA GeForce RTX 4090", "gpu_memory_bytes": 25756696576, "gpu_sm_count": 128,
    "gpu_compute_capability": "8.9", "driver_version": "591.86", "torch_cuda_version": "12.6",
    "cpu_model": "Intel(R) Core(TM) Ultra 7 265K", "cpu_logical_cores": 20, "cpu_p_cores": 8,
    "ram_bytes": 29426352128, "os": "Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.35",
    "is_wsl": True, "python": "3.12.16", "numba_num_threads": 20, "numba_threading_layer": "omp",
    "packages": {"numpy": "2.5.5", "numba": "0.68.1", "torch": "2.14.1+cu126"},
    "git_commit": "3d64c98", "runs": [],
}  # fmt: skip
PROFILE_ENV = {"ncu_version": "2024.3.2.0", "clock_control": "base", "gpu_name": "NVIDIA GeForce RTX 4090"}
LATENCY = {"available": True, "gpu_name": "NVIDIA GeForce RTX 4090", "sync_us": 1.8, "launch_sync_us": 27.0,
           "issue_us": 5.4, "kernel_us": 6.3, "graph_kernel_us": 0.92}  # fmt: skip
REGULARIZERS = ("shannon", "gini", "tsallis")


def _capacity(constraint: str, n: int) -> int:
    return max(1, n // 10) if constraint == "topk" else int(2.75 * n)


def _row(suite, backend, device, dtype, threads, constraint, reg, op, batch, n, capacity, ms, status="ok", **extra):
    row = dict(
        device_tag="rtx4090", suite=suite, backend=backend, device=device, dtype=dtype, threads=threads,
        constraint=constraint, regularizer=reg, op=op, batch=batch, n=n, capacity=capacity, num_samples=0,
        status=status, median_ms=ms if status == "ok" else np.nan, est_table_bytes=8.0 * batch * n * capacity,
        p10_ms=ms * 0.97 if status == "ok" else np.nan, p90_ms=ms * 1.05 if status == "ok" else np.nan,
        repeats=5 if status == "ok" else np.nan,
        peak_mem_bytes=np.nan, max_abs_err_value=np.nan, max_abs_err_y=np.nan, max_abs_err_vjp=np.nan,
        backend_config="",
    )  # fmt: skip
    row.update(extra)
    return row


def _cpu_ms(batch, n, capacity, dtype, threads):
    work = batch * n * capacity / 1e6
    ms = {1: work * 6.0, 8: work * 1.4, 12: work * 1.2, 20: work}[threads]  # 20 threads about 6x faster than 1
    if batch == 1 and threads == 1:
        ms = work * 0.5  # one instance: the single thread wins
    if batch == 8 and threads == 12:
        ms = work * 0.8  # a few wide instances: 12 threads beat 20
    return ms * (0.7 if dtype == "float32" else 1.0) + 0.01


def _gpu_ms(backend, batch, n, capacity, dtype):
    base = _cpu_ms(batch, n, capacity, dtype, 20)
    factor = GPU_FACTORS[backend] * (0.25 if batch == 1 and backend != "cuda_v3" else 1.0)
    return base / factor + 0.05


def _launch(backend, suite, batch):
    """Launch of the tuned levels: a grid of 64 blocks for single instances of suite B."""
    return "grid64x256 rows=global" if backend == "cuda_v3" and suite == "b" and batch == 1 else "block256 rows=shared"


def suite_rows(suite: str, shapes) -> list[dict]:
    rows = []
    for (constraint, batch, n, capacity), reg, op in itertools.product(shapes, ("shannon", "gini", "tsallis"), ("step",)):
        for dtype, threads in itertools.product(("float32", "float64"), (1, 20)):
            ms = _cpu_ms(batch, n, capacity, dtype, threads)
            rows.append(_row(suite, "numba_opt", "cpu", dtype, threads, constraint, reg, op, batch, n, capacity, ms))
        if suite == "a" and batch <= 256 and n <= 100:
            for threads in (1, 20):
                ms = _cpu_ms(batch, n, capacity, "float64", threads) * 4
                rows.append(_row(suite, "numba_ref", "cpu", "float64", threads, constraint, reg, op, batch, n, capacity, ms))
        for backend in ("torch_naive", "cuda_v1", "cuda_v2", "cuda_v3"):
            for dtype in ("float32", "float64"):
                ms = _gpu_ms(backend, batch, n, capacity, dtype)
                oom = backend == "cuda_v1" and batch == 4096 and n == 1000
                errs = dict(max_abs_err_value=1e-12 if dtype == "float64" else 1e-5,
                            max_abs_err_y=1e-13 if dtype == "float64" else 1e-6,
                            max_abs_err_vjp=(5e-2 if reg == "gini" else 1e-9) if dtype == "float64" else 1e-4)  # fmt: skip
                rows.append(_row(suite, backend, "cuda", dtype, pd.NA, constraint, reg, op, batch, n, capacity, ms,
                                 status="oom_predicted" if oom else "ok", backend_config=_launch(backend, suite, batch),
                                 **errs))  # fmt: skip
                if backend in ("cuda_v2", "cuda_v3"):  # the tuner's value and layer launches (same as the VJP here)
                    for family in ("value", "layer"):
                        rows.append(_row(suite, backend, "cuda", dtype, pd.NA, constraint, reg, family, batch, n, capacity,
                                         ms / 3, backend_config=_launch(backend, suite, batch)))  # fmt: skip
    return rows


def followup_rows(suite: str, shapes) -> list[dict]:
    """The follow-up suite: the steps of ``suite`` with more CPU thread counts, PyTorch graphs and fixed launches."""
    rows = []
    label = f"followup_{suite}"
    for (constraint, batch, n, capacity), reg in itertools.product(shapes, REGULARIZERS):
        for dtype, threads in itertools.product(("float32", "float64"), (8, 12)):
            ms = _cpu_ms(batch, n, capacity, dtype, threads)
            rows.append(_row(label, "numba_opt", "cpu", dtype, threads, constraint, reg, "step", batch, n, capacity, ms))
        for dtype in ("float32", "float64"):
            eager = _gpu_ms("torch_naive", batch, n, capacity, dtype)
            rows.append(_row(label, "torch_graph", "cuda", dtype, pd.NA, constraint, reg, "step", batch, n, capacity,
                             eager / 4, backend_config="cuda_graph"))  # fmt: skip
            for tuned in ("cuda_v2", "cuda_v3"):
                ms = _gpu_ms(tuned, batch, n, capacity, dtype)
                wide = tuned == "cuda_v3" and suite == "b" and batch == 1
                rows.append(_row(label, f"{tuned}_heuristic", "cuda", dtype, pd.NA, constraint, reg, "step", batch, n,
                                 capacity, ms * 3 if wide else ms,
                                 backend_config="grid8x1024 rows=global" if wide else _launch(tuned, suite, batch)))  # fmt: skip
    return rows


def ablation_rows() -> list[dict]:
    rows = []
    for constraint, batch, n, capacity in (("knapsack", 256, 100, 275), ("knapsack", 1, 100, 100_000)):
        for dtype, op in itertools.product(("float32", "float64"), ("value", "layer", "vjp", "step")):
            for k, backend in enumerate(("cuda_v1", "cuda_v2_rows", "cuda_v2_fused", "cuda_v2", "cuda_v3")):
                speed = [1.0, 1.0, 2.0, 3.0, 3.0 if batch > 1 else 30.0][k]
                peak = [5e9, 4e9, 2e9, 2e9, 2e9][k]
                rows.append(_row("ablation", backend, "cuda", dtype, pd.NA, constraint, "shannon", op, batch, n,
                                 capacity, 10.0 / speed, peak_mem_bytes=peak, backend_config="block256 rows=shared"))  # fmt: skip
    return rows


def cpu_scaling_rows() -> list[dict]:
    rows = []
    for threads in (1, 2, 4, 8, 12, 16, 20):
        strong = 150.0 / min(threads, 8) * (1.1 if threads > 8 else 1.0)
        rows.append(_row("cpu_scaling", "numba_opt", "cpu", "float64", threads, "knapsack", "shannon", "step", 256, 100, 275, strong))
        large = 2700.0 / min(threads, 3) * (2.4 if threads == 20 else 1.0)
        rows.append(_row("cpu_scaling", "numba_opt", "cpu", "float64", threads, "knapsack", "shannon", "step", 1, 1000, 100_000, large))
        rows.append(_row("cpu_scaling", "numba_opt", "cpu", "float64", threads, "knapsack", "shannon", "step", 32 * threads, 100, 275, 15.0 * (1 + 0.2 * threads)))
        rows.append(_row("cpu_scaling", "numba_ref", "cpu", "float64", threads, "knapsack", "shannon", "step", 256, 100, 275, 600.0 * (1 + 0.05 * threads)))
    return rows  # fmt: skip


def synthetic_results() -> tuple[pd.DataFrame, dict]:
    """The DataFrame ``load_results`` would return for a run like the RTX 4090 one, and its envs."""
    shapes_a = [(c, b, n, _capacity(c, n)) for c in ("knapsack", "topk") for b in BATCHES for n in ITEMS]
    shapes_b = [("knapsack", b, n, c) for b in (1, 8) for n in (100, 1000) for c in (1_000, 100_000, 1_000_000)]
    rows = suite_rows("a", shapes_a) + suite_rows("b", shapes_b) + ablation_rows() + cpu_scaling_rows()
    rows += followup_rows("a", shapes_a) + followup_rows("b", shapes_b)
    df = pd.DataFrame(rows)
    df["base_suite"] = df["suite"].str.removeprefix("followup_")
    df["threads"] = df["threads"].astype("Int64")
    df["variant"] = [variant_label(b, d, t, th) for b, d, t, th in zip(df["backend"], df["device"], df["dtype"], df["threads"])]
    # numba_ref also reports its distance to numba_opt (the reference of the error columns).
    ref = df["backend"] == "numba_ref"
    df.loc[ref, ["max_abs_err_value", "max_abs_err_y", "max_abs_err_vjp"]] = 2.2e-16
    return df, {"rtx4090": dict(ENV)}


def synthetic_profile() -> pd.DataFrame:
    """Per-kernel profile rows: three kernels per configuration, DRAM traffic falling along the ladder."""
    rows = []
    traffic = {"cuda_v1": 10.0, "cuda_v2_rows": 9.4, "cuda_v2_fused": 3.6, "cuda_v2": 3.6, "cuda_v3": 3.6}
    for (constraint, batch, n, capacity), dtype in itertools.product(
        (("knapsack", 256, 100, 275), ("knapsack", 1, 100, 100_000)), ("float32", "float64")
    ):
        for backend, gb in traffic.items():
            fast = backend == "cuda_v3" and batch == 1
            for k, name in enumerate(("value_v2_kernel", "layer_v2_kernel", "vdot_v2_kernel")):
                rows.append(dict(
                    device_tag="rtx4090", backend=backend, dtype=dtype, constraint=constraint, batch=batch, n=n,
                    capacity=capacity, status="ok", kernel=f"void {name}<float>()", launch_id=k,
                    **{"gpu__time_duration.sum": 1e6 if fast else 3e6, "dram__bytes_read.sum": gb * 1e8,
                       "dram__bytes_write.sum": gb * 0.5e8,
                       "dram__throughput.avg.pct_of_peak_sustained_elapsed": 40.0 if dtype == "float32" else 8.0,
                       "sm__throughput.avg.pct_of_peak_sustained_elapsed": (30.0 if dtype == "float32" else 80.0) if batch > 1 or fast else 0.5,
                       "sm__warps_active.avg.pct_of_peak_sustained_active": 60.0,
                       "lts__t_sector_hit_rate.pct": 40.0, "lts__t_sectors.sum": 1e6,
                       "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active": 0.0 if dtype == "float32" else 80.0,
                       "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active": 20.0 if dtype == "float32" else 1.0},
                ))  # fmt: skip
    return pd.DataFrame(rows)
