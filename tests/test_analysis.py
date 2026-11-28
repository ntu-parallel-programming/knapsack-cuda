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
from knapsack_cuda.analysis.load import ablation_table, headline_baseline, load_results, speedup  # noqa: E402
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


# The ablation figures need CUDA rows, which a CPU-only run never has.
ABLATION_FIGURES = [plots.fig_ablation, plots.fig_ablation_memory]


@pytest.mark.parametrize("fig_fn", FIGURES + ABLATION_FIGURES, ids=lambda f: f.__name__)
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


def test_speedup_labels_keep_two_significant_digits():
    assert plots._fmt_speedup(0.0042) == "0.0042"
    assert plots._fmt_speedup(0.46) == "0.46"
    assert plots._fmt_speedup(3.14) == "3.1"
    assert plots._fmt_speedup(578.2) == "578"


def test_memory_limit_labels_do_not_overlap(loaded):
    df, envs = loaded
    env = dict(envs["mini"], gpu_memory_bytes=24 * 2**30, ram_bytes=28 * 2**30)
    fig = plots.fig_capacity_scaling(df, "mini", env=env)
    texts = {t.get_text().strip(): t for t in fig.axes[-1].texts}
    assert texts["GPU memory"].get_va() != texts["Host RAM"].get_va()
    plots.plt.close(fig)


def test_failed_marker_legend_is_generic():
    df = synthetic_failed_frame().assign(suite="b", capacity=1000)
    fig = plots.fig_capacity_scaling(df, "gpu1", env={})
    labels = [t.get_text() for legend in fig.legends for t in legend.get_texts()]
    assert "Not measured" in labels
    plots.plt.close(fig)


def test_heatmap_against_single_thread_baseline(loaded):
    df, envs = loaded
    fig = plots.fig_speedup_heatmap(df, "mini", env=envs["mini"], baseline="numba_ref/cpu/float64/1T")
    assert isinstance(fig, Figure)
    plots.plt.close(fig)


def test_memory_panel_draws_each_backend(loaded):
    df, envs = loaded
    rows = df[(df["suite"] == "b") & (df["op"] == "step") & (df["regularizer"] == "shannon")].copy()
    fake = rows[rows["backend"] == "numba_opt"].copy()
    fake["backend"], fake["device"] = "fake_gpu", "cuda"
    fake["variant"] = "fake_gpu/cuda/" + fake["dtype"]
    fake["threads"] = pd.NA
    fake["est_table_bytes"] = fake["est_table_bytes"] * 1.3
    frame = pd.concat([rows, fake], ignore_index=True)
    fig = plots.fig_capacity_scaling(frame, "mini", env=envs["mini"])
    ys = {round(float(line.get_ydata()[0]), 9) for line in fig.axes[-1].lines if len(line.get_ydata()) > 1}
    numba_y = float(rows["est_table_bytes"].min()) / 2**30
    assert any(abs(y - numba_y) < 1e-9 for y in ys) and any(abs(y - 1.3 * numba_y) < 1e-9 for y in ys)
    plots.plt.close(fig)


def test_p_core_line_only_with_known_p_cores(loaded):
    df, envs = loaded
    fake = df[df["suite"] == "cpu_scaling"].copy()
    fig = plots.fig_cpu_scaling(fake, "mini", env={"numba_num_threads": 16})
    assert not any("P-core" in t.get_text() for ax in fig.axes for t in ax.texts)
    plots.plt.close(fig)
    fig = plots.fig_cpu_scaling(fake, "mini", env={"numba_num_threads": 20, "cpu_p_cores": 8})
    assert any("P-core" in t.get_text() for ax in fig.axes for t in ax.texts)
    plots.plt.close(fig)


def test_backend_colours_do_not_depend_on_call_order():
    import importlib

    first = {name: plots.backend_color(name) for name in ("zz_new_b", "zz_new_a")}
    importlib.reload(plots)
    second = {name: plots.backend_color(name) for name in ("zz_new_a", "zz_new_b")}
    assert first == second
    assert plots.backend_color("cuda_v1") == "#84b9f3"
    assert plots.backend_color("cuda_v2") == "#338ced"
    assert plots.backend_color("cuda_v3") == "#1757ac"
    assert plots.backend_color("numba_opt") == "#f47230"
    assert plots.backend_color("torch_naive") == "#00b894"
    assert plots.backend_color("torch_graph") == "#008066"
    assert plots.backend_color("numba_ref") == "#d8b200"
    order = plots._variant_order(["numba_ref/cpu/float64/1T", "torch_naive/cuda/float32", "cuda_v1/cuda/float32",
                                  "numba_opt/cpu/float64/4T"])  # fmt: skip
    assert [v.split("/")[0] for v in order] == ["cuda_v1", "numba_opt", "torch_naive", "numba_ref"]


def test_summary_table_with_custom_baseline(loaded):
    df, _ = loaded
    table = plots.summary_table(df, "mini", baseline="numba_ref/cpu/float64/1T")
    assert len(table) > 0
    assert any(v.startswith("numba_opt") for v in table["variant"])
    assert not any(v.startswith("numba_ref FP64 (1 thread)") for v in table["variant"])


# ---------------------------------------------------------------------------
# Ablation of the CUDA optimisation ladder
# ---------------------------------------------------------------------------

ABLATION_LEVELS = ["cuda_v1", "cuda_v2_rows", "cuda_v2_fused", "cuda_v2", "cuda_v3"]


def synthetic_ablation_df(times: dict, peaks: dict | None = None, op="step", dtype="float32") -> pd.DataFrame:
    peaks = peaks or {b: 1e9 for b in times}
    rows = []
    for constraint, batch, n, capacity, scale in (("knapsack", 256, 100, 275, 1.0), ("topk", 4096, 100, 10, 3.0)):
        for backend, ms in times.items():
            rows.append(
                dict(device_tag="gpu", suite="ablation", backend=backend, device="cuda", dtype=dtype,
                     threads=pd.NA, constraint=constraint, regularizer="shannon", op=op, batch=batch, n=n,
                     capacity=capacity, num_samples=0, status="ok", median_ms=ms * scale,
                     peak_mem_bytes=peaks[backend], variant=f"{backend}/cuda/{dtype}")
            )  # fmt: skip
    df = pd.DataFrame(rows)
    df["threads"] = df["threads"].astype("Int64")
    return df


TIMES = {"cuda_v1": 10.0, "cuda_v2_rows": 5.0, "cuda_v2_fused": 4.0, "cuda_v2": 2.0}


def test_ablation_table_speedups():
    from knapsack_cuda.backends import CUDA_BACKENDS

    table = ablation_table(synthetic_ablation_df({**TIMES, "cuda_v3": 1.0}), "gpu")
    assert list(table.columns) == list(CUDA_BACKENDS[1:])
    assert table.loc["Knapsack B=256 n=100 C=275"].tolist() == [2.0, 2.5, 5.0, 10.0]
    assert table.loc["Top-k B=4096 n=100 k=10"].tolist() == [2.0, 2.5, 5.0, 10.0]


def test_ablation_table_needs_the_baseline():
    df = synthetic_ablation_df({k: v for k, v in TIMES.items() if k != "cuda_v1"})
    assert ablation_table(df, "gpu").empty


def _panels(fig) -> list:
    return [ax for ax in fig.axes if ax.patches]


def test_fig_ablation_bars():
    fig = plots.fig_ablation(synthetic_ablation_df({**TIMES, "cuda_v3": 1.0}), "gpu")
    assert isinstance(fig, Figure)
    panels = _panels(fig)
    assert len(panels) == 2  # one panel per shape
    for ax in panels:
        assert [round(p.get_height(), 9) for p in ax.patches] == [2.0, 2.5, 5.0, 10.0]
        assert [t.get_text() for t in ax.get_xticklabels()] == [plots.LEVEL_TICKS[b] for b in ABLATION_LEVELS[1:]]
    plots.plt.close(fig)


def test_fig_ablation_memory_bars():
    peaks = {"cuda_v1": 5e9, "cuda_v2_rows": 4e9, "cuda_v2_fused": 2e9, "cuda_v2": 2e9, "cuda_v3": 2e9}
    fig = plots.fig_ablation_memory(synthetic_ablation_df({**TIMES, "cuda_v3": 1.0}, peaks), "gpu")
    assert isinstance(fig, Figure)
    for ax in _panels(fig):
        assert [round(p.get_height(), 9) for p in ax.patches] == [0.8, 0.4, 0.4, 0.4]
    plots.plt.close(fig)


def test_ablation_figures_without_cuda_rows(loaded):
    df, envs = loaded
    assert plots.fig_ablation(df, "mini", env=envs["mini"]) is None
    assert plots.fig_ablation_memory(df, "mini", env=envs["mini"]) is None


def _luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def test_cuda_ramp_is_ordered():
    lum = [_luminance(plots.backend_color(b)) for b in ABLATION_LEVELS]
    assert all(a > b for a, b in zip(lum, lum[1:]))


# -- figure layout fixes ---------------------------------------------------------------------


def test_heatmap_keeps_the_first_and_last_ladder_levels():
    from paper_data import synthetic_results

    df, envs = synthetic_results()
    fig = plots.fig_speedup_heatmap(df, "rtx4090", env=envs["rtx4090"], baseline="numba_opt/cpu/float64/20T")
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert any(t.startswith("cuda_v3") for t in titles)
    assert any(t.startswith("cuda_v1") for t in titles)
    assert not any(t.startswith("cuda_v2") for t in titles)
    plots.plt.close(fig)


def test_ablation_panels_have_their_own_scale():
    df = synthetic_ablation_df({**TIMES, "cuda_v3": 1.0})
    topk = df["constraint"] == "topk"
    df.loc[topk & (df["backend"] == "cuda_v3"), "median_ms"] = 30.0 / 60.0  # 60x on one shape only
    fig = plots.fig_ablation(df, "gpu")
    tops = sorted(round(ax.get_ylim()[1], 6) for ax in _panels(fig))
    assert tops[0] < 20 < tops[1]
    plots.plt.close(fig)


def test_capacity_memory_legend_is_outside_the_data(loaded):
    df, envs = loaded
    fig = plots.fig_capacity_scaling(df, "mini", env=envs["mini"])
    fig.canvas.draw()
    ax_m = fig.axes[-1]
    legend = ax_m.get_legend()
    assert legend is not None
    assert legend.get_window_extent().y1 <= ax_m.get_window_extent().y0
    plots.plt.close(fig)
