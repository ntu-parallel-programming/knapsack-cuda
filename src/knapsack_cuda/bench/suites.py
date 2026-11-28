"""Benchmark grids (spec section 7.4)."""

from __future__ import annotations

from dataclasses import dataclass

from knapsack_cuda.backends import CUDA_BACKENDS, EXTRA_BASELINE_BACKENDS, EXTRA_CUDA_BACKENDS, MAIN_CUDA_BACKENDS
from knapsack_cuda.problems import case_seed, knapsack_capacity, topk_k

SUITES = ("quick", "a", "b", "cpu_scaling", "ablation", "followup")
SUITE_FILES = {
    "quick": "quick.csv", "a": "suite_a.csv", "b": "suite_b.csv", "cpu_scaling": "cpu_scaling.csv",
    "ablation": "ablation.csv", "followup": "followup.csv",
}  # fmt: skip

REGULARIZERS = ("shannon", "gini", "tsallis")
CONSTRAINTS = ("knapsack", "topk")
SAMPLE_COUNTS = (1, 16)
GAMMA = 5.0

SUITE_A_BATCHES = (1, 32, 256, 1024, 4096)
SUITE_A_ITEMS = (10, 25, 50, 100, 250, 500, 1000)
OFFICIAL_BATCHES = (1, 32, 256)
OFFICIAL_ITEMS = (10, 25, 50, 100, 250)

SUITE_B_BATCHES = (1, 8)
SUITE_B_ITEMS = (100, 1000)
SUITE_B_CAPACITIES = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)

SCALING_THREADS = (1, 2, 4, 8, 12, 16, 20)
# Follow-up suite: extra thread counts of the CPU baseline (the main suites have 1 and all threads in
# FP64 and all threads in FP32), the PyTorch baseline replayed as a CUDA graph, and the fixed launch rule.
FOLLOWUP_THREADS = {"float32": (1, 8, 12), "float64": (8, 12)}

# Ablation of the CUDA optimisation ladder: representative training shapes, one
# large-capacity shape whose rows do not fit in shared memory (global-row path),
# and one single instance with very wide rows (where several blocks per instance matter).
ABLATION_SHAPES = [
    ("knapsack", 256, 100, 275),
    ("knapsack", 1024, 250, 687),
    ("knapsack", 32, 1000, 2750),
    ("topk", 4096, 100, 10),
    ("topk", 256, 1000, 100),
    ("knapsack", 8, 100, 30_000),
    ("knapsack", 1, 100, 100_000),
]
ABLATION_OPS = [("value", 0), ("layer", 0), ("vjp", 0), ("step", 0)]


@dataclass(frozen=True)
class Variant:
    backend: str
    device: str
    dtype: str
    threads: int | None  # None for backends without a thread knob

    @property
    def label(self) -> str:
        parts = [self.backend, self.device, self.dtype]
        if self.threads is not None:
            parts.append(f"{self.threads}T")
        return "/".join(parts)


@dataclass(frozen=True)
class Case:
    suite: str
    variant: Variant
    constraint: str
    regularizer: str
    op: str
    batch: int
    n: int
    capacity: int
    num_samples: int  # 0 unless op == "sample"
    seed: int
    gamma: float = GAMMA

    def key(self) -> tuple[str, ...]:
        """Row identity used by --resume (everything but the seed)."""
        v = self.variant
        return tuple(
            str(x)
            for x in (
                self.suite,
                v.backend,
                v.device,
                v.dtype,
                "" if v.threads is None else v.threads,
                self.constraint,
                self.regularizer,
                self.op,
                self.batch,
                self.n,
                self.capacity,
                self.num_samples,
            )
        )

    def series(self) -> tuple:
        """Cases whose cost grows with (batch, n, capacity)."""
        return (self.suite, self.variant, self.constraint, self.regularizer, self.op, self.num_samples)

    def size(self) -> tuple[int, int, int]:
        return (self.batch, self.n, self.capacity)


def _op_specs() -> list[tuple[str, int]]:
    return [("value", 0), ("layer", 0)] + [("sample", s) for s in SAMPLE_COUNTS] + [("vjp", 0), ("step", 0)]


def _capacity(constraint: str, n: int) -> int:
    return knapsack_capacity(n) if constraint == "knapsack" else topk_k(n)


def _cases(suite, variants, constraints, regularizers, shapes, ops=None) -> list[Case]:
    """``shapes`` yields (constraint, batch, n, capacity)."""
    ops = ops or _op_specs()
    out = []
    for variant in variants:
        for constraint in constraints:
            for regularizer in regularizers:
                for c, batch, n, capacity in shapes:
                    if c != constraint:
                        continue
                    seed = case_seed(constraint, batch, n, capacity)
                    for op, num_samples in ops:
                        out.append(
                            Case(suite, variant, constraint, regularizer, op, batch, n, capacity, num_samples, seed)
                        )
    return out


def _training_shapes(batches, items) -> list[tuple[str, int, int, int]]:
    return [(c, b, n, _capacity(c, n)) for c in CONSTRAINTS for n in items for b in batches]


def _sort(cases: list[Case]) -> list[Case]:
    """Order by growing size, then problem, then variant, then op.

    Growing size first means every series (variant, op, ...) sees its small
    cases before larger ones, as the time guard requires. Keeping all variants
    of one problem adjacent lets the runner compute the accuracy reference once
    per problem, and spreads every variant over the whole run.
    """
    order = {s: i for i, s in enumerate(["value", "layer", "sample", "vjp", "step"])}
    return sorted(
        cases,
        key=lambda c: (
            c.batch * (c.n + 1) * (c.capacity + 1),
            c.batch,
            c.n,
            c.capacity,
            c.constraint,
            c.regularizer,
            c.variant.backend,
            c.variant.device,
            c.variant.dtype,
            -1 if c.variant.threads is None else c.variant.threads,
            order[c.op],
            c.num_samples,
        ),
    )


def _dedupe(cases: list[Case]) -> list[Case]:
    seen, out = set(), []
    for c in cases:
        if c.key() not in seen:
            seen.add(c.key())
            out.append(c)
    return out


def _cuda_variants(gpu_device: str, backends=MAIN_CUDA_BACKENDS) -> list[Variant]:
    """Our CUDA kernels, only when the benchmark targets a GPU."""
    if gpu_device != "cuda":
        return []
    return [Variant(b, "cuda", dt, None) for b in backends for dt in ("float32", "float64")]


def _main_variants(gpu_device: str, max_threads: int) -> list[Variant]:
    return [
        Variant("numba_opt", "cpu", "float64", max_threads),
        Variant("numba_opt", "cpu", "float32", max_threads),
        Variant("numba_opt", "cpu", "float64", 1),
        Variant("torch_naive", gpu_device, "float32", None),
        Variant("torch_naive", gpu_device, "float64", None),
        *_cuda_variants(gpu_device),
    ]


def build_suite(name: str, *, gpu_device: str, max_threads: int) -> list[Case]:
    """All cases of one suite, ordered for execution."""
    if name == "quick":
        variants = [
            Variant("numba_ref", "cpu", "float64", 1),
            Variant("numba_opt", "cpu", "float64", max_threads),
            Variant("torch_naive", gpu_device, "float32", None),
            *[v for v in _cuda_variants(gpu_device) if v.dtype == "float32"],
        ]
        cases = _cases("quick", variants, CONSTRAINTS, ("shannon",), _training_shapes((1, 32), (10, 50)))
    elif name == "a":
        cases = _cases(
            "a", _main_variants(gpu_device, max_threads), CONSTRAINTS, REGULARIZERS,
            _training_shapes(SUITE_A_BATCHES, SUITE_A_ITEMS),
        )
        official = [Variant("numba_ref", "cpu", "float64", 1), Variant("numba_ref", "cpu", "float64", max_threads)]
        cases += _cases(
            "a", official, CONSTRAINTS, REGULARIZERS, _training_shapes(OFFICIAL_BATCHES, OFFICIAL_ITEMS)
        )
    elif name == "b":
        shapes = [
            ("knapsack", b, n, c) for n in SUITE_B_ITEMS for c in SUITE_B_CAPACITIES for b in SUITE_B_BATCHES
        ]
        cases = _cases("b", _main_variants(gpu_device, max_threads), ("knapsack",), REGULARIZERS, shapes)
    elif name == "cpu_scaling":
        threads = sorted({t for t in SCALING_THREADS if t <= max_threads} | {max_threads})
        step = [("step", 0)]
        strong = [("knapsack", 256, 100, knapsack_capacity(100))]
        strong_large_c = [("knapsack", 1, 1000, 100_000)]
        cases = []
        for t in threads:
            opt = [Variant("numba_opt", "cpu", "float64", t)]
            cases += _cases("cpu_scaling", opt, ("knapsack",), ("shannon",), strong + strong_large_c, step)
            weak = [("knapsack", 32 * t, 100, knapsack_capacity(100))]
            cases += _cases("cpu_scaling", opt, ("knapsack",), ("shannon",), weak, step)
            ref = [Variant("numba_ref", "cpu", "float64", t)]
            cases += _cases("cpu_scaling", ref, ("knapsack",), ("shannon",), strong, step)
    elif name == "followup":
        # Rows are labelled followup_a / followup_b: the same cases as suites A and B (step only), with variants
        # those suites do not have. The analysis merges them by case.
        variants = [
            Variant("numba_opt", "cpu", dtype, t)
            for dtype, counts in FOLLOWUP_THREADS.items()
            for t in counts
            if t < max_threads
        ]
        if gpu_device == "cuda":
            variants += [Variant(b, "cuda", dt, None) for b in (*EXTRA_BASELINE_BACKENDS, *EXTRA_CUDA_BACKENDS)
                         for dt in ("float32", "float64")]  # fmt: skip
        step = [("step", 0)]
        cases = _cases("followup_a", variants, CONSTRAINTS, REGULARIZERS,
                       _training_shapes(SUITE_A_BATCHES, SUITE_A_ITEMS), step)  # fmt: skip
        shapes_b = [("knapsack", b, n, c) for n in SUITE_B_ITEMS for c in SUITE_B_CAPACITIES for b in SUITE_B_BATCHES]
        cases += _cases("followup_b", variants, ("knapsack",), REGULARIZERS, shapes_b, step)
    elif name == "ablation":
        variants = _cuda_variants(gpu_device, CUDA_BACKENDS)
        cases = _cases("ablation", variants, CONSTRAINTS, ("shannon",), ABLATION_SHAPES, ABLATION_OPS)
    else:
        raise ValueError(f"unknown suite {name!r}; expected one of {SUITES}")
    return _sort(_dedupe(cases))
