"""Analysis helpers used by notebooks/evaluation.ipynb."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from knapsack_cuda.analysis import plots  # noqa: E402
from knapsack_cuda.analysis.load import headline_baseline, load_results, speedup  # noqa: E402
from knapsack_cuda.bench.env import collect_env  # noqa: E402
from knapsack_cuda.bench.runner import run_cases  # noqa: E402
from knapsack_cuda.bench.suites import SUITE_FILES, build_suite  # noqa: E402

FIGURES = [
    plots.fig_step_vs_n,
    plots.fig_speedup_heatmap,
    plots.fig_throughput_vs_batch,
    plots.fig_op_breakdown,
    plots.fig_regularizer_cost,
    plots.fig_precision,
    plots.fig_capacity_scaling,
    plots.fig_cpu_scaling,
]


def _max_threads():
    import numba

    return numba.config.NUMBA_NUM_THREADS


@pytest.fixture(scope="module")
def mini_results(tmp_path_factory):
    """A real (tiny) run of every suite on the CPU."""
    root = tmp_path_factory.mktemp("results")
    out = root / "mini"
    out.mkdir()
    threads = _max_threads()
    filters = {
        "a": lambda c: c.batch in (1, 32) and c.n in (10, 25) and c.regularizer in ("shannon", "gini"),
        "b": lambda c: c.batch == 1 and c.n == 100 and c.capacity <= 3_000 and c.regularizer == "shannon",
        "cpu_scaling": lambda c: c.n == 100 and c.variant.backend == "numba_opt",
    }
    for suite, keep in filters.items():
        cases = [c for c in build_suite(suite, gpu_device="cpu", max_threads=threads) if keep(c)]
        run_cases(cases, out / SUITE_FILES[suite], resume=False, max_call_s=60, mem_fraction=0.8,
                  min_total_s=0.0, run_id="r", log=lambda *_: None)  # fmt: skip
    (out / "env.json").write_text(json.dumps(collect_env({})))
    return root


@pytest.fixture(scope="module")
def loaded(mini_results):
    return load_results(mini_results)


def test_load_and_speedup(loaded):
    df, envs = loaded
    assert set(df["device_tag"]) == {"mini"} and "mini" in envs
    assert {"suite", "variant", "median_ms", "status"} <= set(df.columns)
    baseline = headline_baseline(df, "mini")
    assert baseline == f"numba_opt/cpu/float64/{_max_threads()}T"
    s = speedup(df[df["device_tag"] == "mini"], baseline)
    self_speedup = s[s["variant"] == baseline]["speedup"]
    assert len(self_speedup) > 0
    np.testing.assert_allclose(self_speedup, 1.0)
    assert (s["speedup"] > 0).all()


@pytest.mark.parametrize("fig_fn", FIGURES, ids=lambda f: f.__name__)
def test_all_figures_render(loaded, fig_fn):
    df, envs = loaded
    fig = fig_fn(df, "mini", env=envs["mini"])
    assert isinstance(fig, Figure)
    assert fig.axes
    plots.plt.close(fig)


def test_summary_table(loaded):
    df, _ = loaded
    table = plots.summary_table(df, "mini")
    assert {"suite", "variant", "max_speedup", "median_speedup", "best_config"} <= set(table.columns)
    assert len(table) > 0


def synthetic_failed_frame() -> pd.DataFrame:
    rows = []
    for tag in ("gpu1", "gpu2"):
        for status, median in (("ok", 1.0), ("oom", np.nan), ("skipped_time", np.nan), ("oom_predicted", np.nan)):
            rows.append(
                dict(device_tag=tag, suite="a", backend="torch_naive", device="cuda", dtype="float32",
                     threads=pd.NA, constraint="knapsack", regularizer="shannon", op="step", batch=1,
                     n=10, capacity=27, num_samples=0, status=status, median_ms=median,
                     est_table_bytes=1e9, max_abs_err_vjp=np.nan, variant="torch_naive/cuda/float32")
            )  # fmt: skip
    df = pd.DataFrame(rows)
    df["threads"] = df["threads"].astype("Int64")
    return df


@pytest.mark.parametrize("fig_fn", FIGURES, ids=lambda f: f.__name__)
@pytest.mark.parametrize("frame", ["synthetic", "empty"])
def test_figures_tolerate_missing_and_failed_rows(fig_fn, frame):
    df = synthetic_failed_frame() if frame == "synthetic" else synthetic_failed_frame().iloc[0:0]
    fig = fig_fn(df, "gpu1", env={"gpu_memory_bytes": None, "numba_num_threads": 4})
    assert fig is None or isinstance(fig, Figure)
    if fig is not None:
        plots.plt.close(fig)
    table = plots.summary_table(df, "gpu1")
    assert isinstance(table, pd.DataFrame)


def test_style_uses_times_family():
    plots.apply_style()
    assert matplotlib.rcParams["font.serif"][0] == "Times New Roman"
    assert matplotlib.rcParams["font.family"] == ["serif"]
    assert matplotlib.rcParams["mathtext.fontset"] == "stix"


def test_save_figure(tmp_path, loaded):
    df, envs = loaded
    fig = plots.fig_step_vs_n(df, "mini", env=envs["mini"])
    plots.save_figure(fig, "step_vs_n", tmp_path)
    assert (tmp_path / "step_vs_n.pdf").stat().st_size > 0
    assert (tmp_path / "step_vs_n.png").stat().st_size > 0
