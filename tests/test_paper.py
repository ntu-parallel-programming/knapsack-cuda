"""The paper's figures, numbers and tables (knapsack_cuda.analysis.paper) on synthetic results."""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from paper_data import LATENCY, PROFILE_ENV, synthetic_profile, synthetic_results  # noqa: E402

from knapsack_cuda.analysis import paper  # noqa: E402


@pytest.fixture(scope="module")
def data():
    df, envs = synthetic_results()
    return df, envs, synthetic_profile()


def test_formatting():
    assert paper.fmt_x(0.534) == "0.53"
    assert paper.fmt_x(6.27) == "6.3"
    assert paper.fmt_x(136.9) == "137"
    assert paper.fmt_x(float("nan")) == "n/a"
    assert paper.fmt_ms(0.24883) == "0.249"
    assert paper.fmt_ms(34.12) == "34.1"
    assert paper.fmt_ms(2015.7) == "2016"
    assert paper.fmt_ms(30_000.4) == "30\\,000"
    assert paper.fmt_x(0.4) == "0.40" and paper.fmt_x(1.012) == "1.0" and paper.fmt_x(9.96) == "10"
    assert paper.fmt_int(4096) == "4096"
    assert paper.fmt_sci(4.674e-14) == "$4.7\\times10^{-14}$"
    assert paper.fmt_sci(0.05877) == "$5.9\\times10^{-2}$"
    assert paper.fmt_sci(9.99e-3) == "$10^{-2}$"
    assert paper.fmt_sci(0.0) == "0"
    assert paper.fmt_int(14940) == "14\\,940"
    assert paper.fmt_x(12_345.6) == "12\\,346" and paper.fmt_x(-123.4) == "-123" and paper.fmt_x(-0.4) == "-0.40"


def test_cpu_best_takes_the_faster_thread_count_per_precision(data):
    df, _, _ = data
    best = paper.cpu_best(df, "rtx4090")
    one = best[(best["suite"] == "a") & (best["batch"] == 1)]
    many = best[(best["suite"] == "a") & (best["batch"] == 256)]
    assert set(one["cpu_threads"]) == {1} and set(many["cpu_threads"]) == {20}
    assert set(best["dtype"]) == {"float32", "float64"}


def test_cpu_best_counts_the_followup_thread_counts(data):
    df, _, _ = data
    best = paper.cpu_best(df, "rtx4090")
    assert not best["suite"].str.startswith("followup").any()
    few = best[(best["suite"] == "b") & (best["batch"] == 8)]
    assert set(few["cpu_threads"]) == {12}
    # Without the base_suite column (results loaded before the follow-up), the suite name decides.
    assert paper.cpu_best(df.drop(columns="base_suite"), "rtx4090").equals(best)


def test_pair_speedups_over_several_backends_take_the_fastest(data):
    df, _, _ = data
    both = paper.pair_speedups(df, "rtx4090", "cuda_v3", paper.PYTORCH)
    graph = paper.pair_speedups(df, "rtx4090", "cuda_v3", "torch_graph")
    assert len(both) == len(graph)
    assert np.allclose(both.sort_values(paper.CASE + ["dtype"])["speedup"].to_numpy(),
                       graph.sort_values(paper.CASE + ["dtype"])["speedup"].to_numpy())  # fmt: skip
    assert {"backend_config", "over_config"} <= set(both.columns)


def test_followup_numbers(data):
    df, envs, profile = data
    nums = paper.paper_numbers(df, envs["rtx4090"], profile, PROFILE_ENV, "rtx4090", latency=LATENCY)
    v = {k: val for k, (val, _) in nums.items()}
    assert v["a.knap.graphx.fp32.median"] == "4.0" and v["a.knap.ptonly.fp32"] == "0"
    assert v["a.knap.pt.fp32.inv"] == paper.fmt_x(1 / float(v["a.knap.pt.fp32.median"]))
    assert v["heur.l3.median"] == "1.0" and v["heur.l3.same"] == "100"
    assert v["heur.l4.max"] == "3.0" and v["heur.worst.suite"] == "B" and v["heur.worst.batch"] == "1"
    assert (v["heur.worst.fixed.blocks"], v["heur.worst.fixed.threads"]) == ("8", "1024")
    assert (v["heur.worst.tuned.blocks"], v["heur.worst.tuned.threads"]) == ("64", "256")
    assert v["rule.gridmin"] == "8192" and v["rule.cols"] == "4096"
    assert v["cpu.counts.fp64"] == "1, 8, 12 and 20"
    assert v["cpu.large.b.threads"] == "1"
    assert v["lat.launchsync"] == "27" and v["lat.graph"] == "0.92" and v["lat.graphx"] == "6.8"
    assert v["prof.fp64.pipe.max"] == "80" and v["prof.fp32.pipe64.max"] == "0"
    assert v["cases.followup"] == paper.fmt_int(df["suite"].str.startswith("followup").sum())
    # Without latency.json the latency numbers are simply missing.
    assert "lat.sync" not in paper.paper_numbers(df, envs["rtx4090"], profile, PROFILE_ENV, "rtx4090")
    # The host synchronization charged per step is the launch with a synchronization minus one kernel.
    assert v["lat.syncus"] == paper.fmt_ms(LATENCY["launch_sync_us"] - LATENCY["kernel_us"])
    # B >= 256 and n >= 100: batches 256 and 4096 with 100 or 1000 items, three regularizers each.
    assert v["a.knap.l4.fp32.big.cases"] == "12"
    assert "a.knap.l4.fp32.orig.median" not in v  # the synthetic grid has no B = 32
    # Summary table regimes: the large problems exist in the synthetic grid, the original sizes do not.
    assert v["a.knap.big.l4.fp32.cases"] == "12" and v["a.knap.big.l4h.fp32.median"] != "n/a"
    assert v["a.knap.orig.l4.fp32.cases"] == "0"
    table = paper.table_summary(nums)
    assert "Large" in table and "Original" in table and "Fixed" in table
    # Every synthetic shape has a measured step (only L0 runs out of memory at its largest shape).
    assert v["cases.shapes.measured"] == v["cases.shapes"]


def _numbers(df, envs, profile):
    return {k: val for k, (val, _) in paper.paper_numbers(df, envs["rtx4090"], profile, PROFILE_ENV, "rtx4090").items()}


def test_fixed_rule_same_launch_compares_the_launches_of_all_families(data):
    df, envs, profile = data
    tuned = (df["backend"] == "cuda_v2") & df["op"].isin(["value", "layer"])
    # One launch can carry another rows= detail in another family (the fused VJP keeps four rows).
    detail = df.copy()
    detail.loc[tuned, "backend_config"] = detail.loc[tuned, "backend_config"].str.replace("rows=shared", "rows=global")
    assert _numbers(detail, envs, profile)["heur.l3.same"] == "100"
    # A tuned value launch other than the fixed one: the step does not run the same launches.
    other = df.copy()
    other.loc[tuned & (df["op"] == "value"), "backend_config"] = "warp32 groups=4"
    assert _numbers(other, envs, profile)["heur.l3.same"] == "0"


def test_gpu_speedups_compare_the_same_precision(data):
    df, _, _ = data
    sp = paper.gpu_speedups(df, "rtx4090", ["cuda_v3"])
    row = sp[(sp["suite"] == "a") & (sp["batch"] == 256) & (sp["n"] == 100) & (sp["constraint"] == "knapsack")
             & (sp["regularizer"] == "shannon") & (sp["dtype"] == "float32")].iloc[0]  # fmt: skip
    # GPU time = cpu20(FP32) / 8 + 0.05, and the best CPU run is cpu20(FP32).
    assert row["speedup"] == pytest.approx(row["cpu_ms"] / (row["cpu_ms"] / 8 + 0.05))


def test_numbers_cover_the_paper_and_are_latex_safe(data):
    df, envs, profile = data
    tie = {"gini": {"max_vjp_change": 0.43, "share_changed": 0.39, "max_y_change": 9e-13, "share_at_edge": 0.68,
                    "share_at_zero": 0.61, "changed_at_edge": 1.0},
           "ginishift": {"max_vjp_change": 3.5e-13, "share_changed": 0.0, "max_y_change": 9e-13,
                         "share_at_edge": 0.0, "share_at_zero": 0.56, "changed_at_edge": float("nan")}}  # fmt: skip
    nums = paper.paper_numbers(df, envs["rtx4090"], profile, PROFILE_ENV, "rtx4090", tie)
    for key in ["a.knap.l4.fp32.median", "a.knap.l4.fp32.max", "a.knap.l4.fp32.slow", "b.knap.l4.fp64.median",
                "a.topk.l4.fp64.median", "a.knap.l4pt.fp32.median", "ex.256.100.l4.fp32", "b.big.l4l3.fp32",
                "abl.l4.fp32.max", "abl.l2.fp64.min", "prof.dram.l2.min", "prof.ratio.median", "cpu.large.toppenalty",
                "cpu.weak.top", "acc.gini.fp64.vjp", "acc.official", "tie.gini.vjp", "tie.gini.movededge",
                "tie.gini.edgeshare", "tie.ginishift.zeroshare", "tie.ginishift.vjp", "env.gpu", "cases.total"]:  # fmt: skip
        assert key in nums, key
    assert nums["env.gpu"][0] == "RTX 4090"
    assert nums["env.ncu"][0] == "2024.3.2"
    assert nums["cases.total"][0] == paper.fmt_int(len(df))
    assert "tie.ginishift.movededge" not in nums  # no instance moved, so there is no share to report
    for key, (value, why) in nums.items():
        assert ";" not in value and "--" not in value, key
        assert re.fullmatch(r"[a-z0-9.\-]+", key), key
        assert why
    # cuda_v3 at B = 1 is 4x faster relative to the other GPU levels in the synthetic data.
    assert float(nums["b.big.l4l3.fp32"][0]) > 1


def test_tables_are_tabulars(data):
    df, envs, profile = data
    nums = paper.paper_numbers(df, envs["rtx4090"], profile, PROFILE_ENV, "rtx4090")
    for text in (paper.table_platform(nums), paper.table_summary(nums), paper.table_ablation(df, "rtx4090"),
                 paper.table_accuracy(nums)):  # fmt: skip
        assert text.startswith("\\begin{tabular") and text.rstrip().endswith(("\\end{tabular}", "\\end{tabularx}"))
        assert ";" not in text and "--" not in text
        assert "nan" not in text
    assert "nvcc 12.6 (V12.6.85)" in paper.table_platform(nums)


def test_write_paper_artifacts_is_deterministic(data, tmp_path):
    df, envs, profile = data
    first = paper.write_paper_artifacts(df, envs, profile, PROFILE_ENV, "rtx4090", tmp_path / "one", latency=LATENCY)
    second = paper.write_paper_artifacts(df, envs, profile, PROFILE_ENV, "rtx4090", tmp_path / "two", latency=LATENCY)
    names = sorted(p.relative_to(tmp_path / "one").as_posix() for p in first)
    assert names == [
        "figures/capacity.pdf", "figures/cpu_scaling.pdf", "figures/profile.pdf",
        "figures/speedup_heatmaps.pdf", "figures/step_vs_n.pdf", "generated/numbers.tex",
        "generated/tab_ablation.tex", "generated/tab_accuracy.tex", "generated/tab_platform.tex",
        "generated/tab_summary.tex",
    ]  # fmt: skip
    for a, b in zip(sorted(first), sorted(second)):
        assert a.read_bytes() == b.read_bytes(), a.name
    # Figures keep their print width exactly, so LaTeX does not scale their 8 pt text down.
    for path in first:
        if path.suffix == ".pdf":
            box = re.search(rb"/MediaBox \[\s*0 0 ([0-9.]+) ([0-9.]+)\s*\]", path.read_bytes())
            assert box, path.name
            assert float(box.group(1)) / 72 == pytest.approx(paper.PAGE) or float(box.group(1)) / 72 == pytest.approx(
                paper.COLUMN), path.name


def test_plain_tick_labels():
    assert [paper._plain(v) for v in (0.01, 1, 10, 1000, 10_000, 100_000, 1_000_000)] == [
        "0.01", "1", "10", "1000", "10k", "100k", "1M"]  # fmt: skip


def test_figures_are_print_size(data):
    df, envs, profile = data
    with matplotlib.pyplot.rc_context(paper.PAPER_RC):
        figs = [paper.fig_step_vs_n(df, "rtx4090"), paper.fig_speedup_heatmaps(df, "rtx4090"),
                paper.fig_capacity(df, "rtx4090", envs["rtx4090"]), paper.fig_ablation(df, "rtx4090"),
                paper.fig_cpu_scaling(df, "rtx4090", envs["rtx4090"]), paper.fig_profile(df, profile, "rtx4090")]  # fmt: skip
        for fig in figs:
            width = fig.get_size_inches()[0]
            assert width == pytest.approx(paper.PAGE) or width == pytest.approx(paper.COLUMN)
            sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
            assert min(sizes) >= 8
            texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
            assert not any(";" in t or "--" in t for t in texts)
            matplotlib.pyplot.close(fig)


def test_tie_sensitivity_small_problem(monkeypatch):
    result = paper.tie_sensitivity("shannon", shape=("knapsack", 4, 6, 16))
    assert set(result) == {"max_vjp_change", "share_changed", "max_y_change"}
    assert result["max_vjp_change"] < 1e-6 and np.isfinite(result["max_y_change"])


def test_tie_sensitivity_locates_the_gini_jumps_at_the_saturation_boundary():
    shape = ("knapsack", 8, 6, 16)
    result = paper.tie_sensitivity("gini", shape=shape)
    assert {"share_at_edge", "share_at_zero", "changed_at_edge"} <= set(result)
    # Some instances move, and every one of them has a live cell at |delta| = gamma.
    assert result["share_changed"] > 0 and result["changed_at_edge"] == 1.0
    # With gamma off the integers no cell lies on the boundary and nothing moves.
    shifted = paper.tie_sensitivity("gini", shape=shape, gamma=paper.TIE_GAMMA + paper.TIE_GAMMA_SHIFT)
    assert shifted["share_at_edge"] == 0 and shifted["share_changed"] == 0
    assert shifted["max_vjp_change"] < 1e-9


def _one_item(theta, weight, capacity, prev=None, live=None):
    """V, E, theta, weights of one instance with one item. ``prev`` is row 0 of V, ``live`` the columns of
    row 1 with probability mass."""
    V = np.zeros((1, 2, capacity + 1))
    if prev is not None:
        V[0, 0] = prev
    E = np.zeros_like(V)
    E[0, 1, live if live is not None else slice(None)] = 1.0
    return V, E, np.array([[float(theta)]]), np.array([[weight]])


@pytest.mark.parametrize(
    ("theta", "weight", "prev", "live", "edge", "upper", "zero"),
    [
        (5.0, 1, None, [1], True, False, False),  # delta = -5: on the boundary, where q goes to 1
        (-5.0, 1, None, [1], True, True, False),  # delta = +5: on the side where q goes to 0
        (5.0 - 1e-14, 1, None, [1], True, False, False),  # off by rounding only: still on the boundary
        (-5.0 + 1e-14, 1, None, [1], True, True, False),
        (5.0 - 1e-6, 1, None, [1], False, False, False),  # really off the boundary
        (0.0, 1, None, [1], False, False, True),  # equal options
        (1e-10, 1, None, [1], False, False, False),  # a real near tie, not rounding
        (5.0, 1, None, [], False, False, False),  # no probability mass: does not enter the VJP
        (5.0, 2, None, [0, 1], False, False, False),  # columns below the weight cannot take the item
        (0.0, 1, [-np.inf, 0.0, 0.0], [1], False, False, False),  # taking leads to an infeasible state
    ],
)  # fmt: skip
def test_coincidences(theta, weight, prev, live, edge, upper, zero):
    V, E, th, w = _one_item(theta, weight, 2, prev=prev, live=live)
    at_edge, at_upper, at_zero = paper._coincidences(V, E, th, w, 2, 5.0)
    assert (bool(at_edge[0]), bool(at_upper[0]), bool(at_zero[0])) == (edge, upper, zero)


def test_cpu_best_uses_fp64_when_it_beats_fp32(data):
    df, _, _ = data
    df = df.copy()
    slow = (df["backend"] == "numba_opt") & (df["dtype"] == "float32") & (df["batch"] == 1) & (df["suite"] == "a")
    df.loc[slow, "median_ms"] *= 100  # an FP32 run far slower than the FP64 one
    best = paper.cpu_best(df, "rtx4090")
    rows = best[(best["suite"] == "a") & (best["batch"] == 1) & (best["dtype"] == "float32")]
    assert set(rows["cpu_dtype"]) == {"float64"}
    fp64 = best[(best["suite"] == "a") & (best["batch"] == 1) & (best["dtype"] == "float64")]
    merged = rows.merge(fp64, on=paper.CASE, suffixes=("_32", "_64"))
    assert (merged["cpu_ms_32"] == merged["cpu_ms_64"]).all()
