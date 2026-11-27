"""Every registered backend must reproduce the vendored official implementation."""

from __future__ import annotations

import functools

import numpy as np
import pytest

from bruteforce import check_operator_invariants, check_samples_feasible, reference_sample
from knapsack_cuda.backends import BackendUnavailable, get_backend
from knapsack_cuda.problems import Problem, make_knapsack, make_large_capacity, make_topk
from knapsack_cuda.reference import diff_knapsack as dk

REGULARIZERS = ("shannon", "gini", "tsallis")
GAMMA = 5.0

# (backend, device, dtype, threads); threads=None means "all available".
VARIANTS = [
    ("numba_ref", "cpu", "float64", 1),
    ("numba_ref", "cpu", "float64", None),
    ("numba_opt", "cpu", "float64", 1),
    ("numba_opt", "cpu", "float64", None),
    ("numba_opt", "cpu", "float32", 1),
    ("numba_opt", "cpu", "float32", None),
    ("torch_naive", "cpu", "float64", None),
    ("torch_naive", "cpu", "float32", None),
    ("torch_naive", "cuda", "float64", None),
    ("torch_naive", "cuda", "float32", None),
    ("cuda_v1", "cuda", "float64", None),
    ("cuda_v1", "cuda", "float32", None),
    ("cuda_v2_rows", "cuda", "float64", None),
    ("cuda_v2_rows", "cuda", "float32", None),
    ("cuda_v2_fused", "cuda", "float64", None),
    ("cuda_v2_fused", "cuda", "float32", None),
    ("cuda_v2", "cuda", "float64", None),
    ("cuda_v2", "cuda", "float32", None),
    ("cuda_v3", "cuda", "float64", None),
    ("cuda_v3", "cuda", "float32", None),
    ("cuda_v1_emu", "cpu", "float64", 1),
    ("cuda_v1_emu", "cpu", "float64", 4),
    ("cuda_v1_emu", "cpu", "float32", 1),
    ("cuda_v1_emu", "cpu", "float32", 4),
    ("cuda_v2_rows_emu", "cpu", "float64", 1),
    ("cuda_v2_rows_emu", "cpu", "float64", 4),
    ("cuda_v2_rows_emu", "cpu", "float32", 4),
    ("cuda_v2_fused_emu", "cpu", "float64", 1),
    ("cuda_v2_fused_emu", "cpu", "float64", 4),
    ("cuda_v2_fused_emu", "cpu", "float32", 4),
    ("cuda_v2_emu", "cpu", "float64", None),
    ("cuda_v2_emu", "cpu", "float32", 4),
    ("cuda_v3_emu", "cpu", "float64", None),
    ("cuda_v3_emu", "cpu", "float32", 4),
]


def variant_id(v):
    name, device, dtype, threads = v
    return f"{name}-{device}-{dtype}-{'all' if threads is None else threads}T"


VARIANT_PARAMS = [
    pytest.param(v, id=variant_id(v), marks=[pytest.mark.cuda] if v[1] == "cuda" else [])
    for v in VARIANTS
]


def make_backend(variant):
    name, device, dtype, threads = variant
    try:
        return get_backend(name, device=device, dtype=dtype, threads=threads)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))


PROBLEMS = {
    "knapsack": lambda: make_knapsack(batch=3, n=12, seed=0),
    "topk": lambda: make_topk(batch=3, n=12, seed=1, k=4),
    "large_c": lambda: make_large_capacity(batch=2, n=10, capacity=60, seed=2),
}


@functools.cache
def official(problem_key: str, regularizer: str):
    p = PROBLEMS[problem_key]()
    constraint = "top_k" if p.constraint == "topk" else "knapsack"
    values, v_table, q_table = dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, constraint, regularizer)
    y, e_table = dk.dp_layer(v_table, q_table, p.weights)
    z = np.random.default_rng(3).standard_normal(p.theta.shape)
    vjp = dk.dp_vjp(z, v_table, q_table, e_table, GAMMA, p.weights, regularizer)
    return p, z, values, y, vjp


def tolerances(dtype: str, reference: np.ndarray) -> dict:
    if dtype == "float64":
        return {"rtol": 1e-9, "atol": 1e-9 * max(1.0, float(np.abs(reference).max()))}
    # float32: ~n*C accumulated roundings of values up to ~1e2 at n <= 12.
    return {"rtol": 0.0, "atol": 1e-4 * max(1.0, float(np.abs(reference).max()))}


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", REGULARIZERS)
def test_backend_matches_official(variant, problem_key, regularizer):
    backend = make_backend(variant)
    p, z, ref_values, ref_y, ref_vjp = official(problem_key, regularizer)
    inputs = backend.prepare(p)
    state = backend.value(inputs, regularizer, GAMMA)
    state = backend.layer(state)
    vjp = backend.vjp(state, backend.to_device(z))
    step = backend.step(inputs, backend.to_device(z), regularizer, GAMMA)
    backend.synchronize()

    values = backend.to_numpy(state.v_final)
    y = backend.to_numpy(state.y)
    np.testing.assert_allclose(values, ref_values, **tolerances(variant[2], ref_values))
    np.testing.assert_allclose(y, ref_y, **tolerances(variant[2], ref_y))
    np.testing.assert_allclose(backend.to_numpy(vjp), ref_vjp, **tolerances(variant[2], ref_vjp))
    np.testing.assert_allclose(backend.to_numpy(step), ref_vjp, **tolerances(variant[2], ref_vjp))
    check_operator_invariants(y, p.weights, p.capacity, p.constraint, atol=1e-5)


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
@pytest.mark.parametrize("problem_key", ["knapsack", "topk"])
def test_backend_samples_unbiased(variant, problem_key):
    backend = make_backend(variant)
    p, _, _, ref_y, _ = official(problem_key, "shannon")
    state = backend.layer(backend.value(backend.prepare(p), "shannon", GAMMA))
    num_samples = 20_000
    samples = backend.to_numpy(backend.sample(state, num_samples, seed=0))
    assert samples.shape == (p.batch, num_samples, p.n)
    check_samples_feasible(samples, p.weights, p.capacity, p.constraint)
    np.testing.assert_allclose(samples.mean(axis=1), ref_y, atol=5 / np.sqrt(num_samples))


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
@pytest.mark.parametrize("regularizer", REGULARIZERS)
def test_backend_overweight_item_never_selected(variant, regularizer):
    backend = make_backend(variant)
    weights = np.array([[7, 2, 3, 2], [6, 1, 1, 1]], dtype=np.int64)
    theta = np.array([[9.0, 1.0, 1.0, 1.0], [1.0, 2.0, 2.0, 2.0]])
    p = Problem(theta, weights, 6, "knapsack", seed=0)
    state = backend.layer(backend.value(backend.prepare(p), regularizer, 1e-3))
    y = backend.to_numpy(state.y)
    assert y[0, 0] == 0.0
    samples = backend.to_numpy(backend.sample(state, 500, seed=1))
    assert np.all(samples[0, :, 0] == 0.0)
    check_samples_feasible(samples, weights, 6, "knapsack")


def test_get_backend_rejects_unknown():
    with pytest.raises(BackendUnavailable, match="unknown backend"):
        get_backend("does_not_exist")


def test_numba_ref_rejects_float32():
    with pytest.raises(BackendUnavailable, match="float64"):
        get_backend("numba_ref", dtype="float32")


def test_numba_rejects_too_many_threads():
    import numba

    with pytest.raises(BackendUnavailable, match="threads"):
        get_backend("numba_ref", threads=numba.config.NUMBA_NUM_THREADS + 1)


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
@pytest.mark.parametrize("constraint", ["knapsack", "topk"])
@pytest.mark.parametrize("regularizer", REGULARIZERS)
def test_extreme_ratio_finite(variant, constraint, regularizer):
    """Large theta/gamma must not overflow (notably Shannon in float32)."""
    backend = make_backend(variant)
    rng = np.random.default_rng(5)
    theta = rng.uniform(0.0, 50.0, size=(2, 30))
    if constraint == "knapsack":
        weights = rng.integers(3, 9, size=(2, 30)).astype(np.int64)
        capacity = 82
    else:
        weights = np.ones((2, 30), dtype=np.int64)
        capacity = 3
    p = Problem(theta, weights, capacity, constraint, seed=0)
    state = backend.layer(backend.value(backend.prepare(p), regularizer, 0.05))
    z = backend.to_device(rng.standard_normal(theta.shape))
    vjp = backend.to_numpy(backend.vjp(state, z))
    assert np.all(np.isfinite(backend.to_numpy(state.v_final)))
    assert np.all(np.isfinite(vjp))
    check_operator_invariants(backend.to_numpy(state.y), weights, capacity, constraint, atol=1e-4)


@pytest.mark.parametrize("problem_key", list(PROBLEMS))
@pytest.mark.parametrize("regularizer", REGULARIZERS)
@pytest.mark.parametrize("batch", [1, 8])
def test_numba_opt_parallel_paths_agree(problem_key, regularizer, batch):
    base = PROBLEMS[problem_key]()
    p = Problem(
        np.repeat(base.theta[:1], batch, axis=0) + np.arange(batch)[:, None] * 0.1,
        np.repeat(base.weights[:1], batch, axis=0),
        base.capacity,
        base.constraint,
        seed=0,
    )
    z = np.random.default_rng(4).standard_normal(p.theta.shape)
    constraint = "top_k" if p.constraint == "topk" else "knapsack"
    ref_v, v_table, q_table = dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, constraint, regularizer)
    ref_y, e_table = dk.dp_layer(v_table, q_table, p.weights)
    ref_vjp = dk.dp_vjp(z, v_table, q_table, e_table, GAMMA, p.weights, regularizer)
    for parallel in ("batch", "capacity"):
        backend = get_backend("numba_opt", dtype="float64", threads=None, parallel=parallel)
        state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
        np.testing.assert_allclose(state.v_final, ref_v, rtol=1e-12)
        np.testing.assert_allclose(state.y, ref_y, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(backend.vjp(state, z), ref_vjp, rtol=1e-12, atol=1e-14)
        np.testing.assert_array_equal(state.Q, q_table)


def test_numba_opt_sample_matches_python_reference():
    from knapsack_cuda.backends.numba_opt import sample_with_noise

    p = make_knapsack(batch=3, n=12, seed=9)
    backend = get_backend("numba_opt", dtype="float64")
    state = backend.layer(backend.value(backend.prepare(p), "tsallis", 1.0))
    noise = np.random.default_rng(10).random((3, 50, 12))
    np.testing.assert_array_equal(
        sample_with_noise(state.Q, state.inputs.weights, noise),
        reference_sample(state.Q, p.weights, noise),
    )


def test_numba_opt_rejects_unknown_parallel_mode():
    with pytest.raises(BackendUnavailable, match="parallel"):
        get_backend("numba_opt", parallel="diagonal")


def test_torch_unavailable_device():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    with pytest.raises(BackendUnavailable, match="CUDA"):
        get_backend("torch_naive", device="cuda")


def test_torch_naive_rejects_thread_count():
    pytest.importorskip("torch")
    with pytest.raises(BackendUnavailable, match="thread"):
        get_backend("torch_naive", threads=2)


def test_numba_opt_auto_mode_picks_the_faster_kernel(monkeypatch):
    """For B < threads, "auto" times both strategies once and keeps the faster."""
    import time

    import numba

    from knapsack_cuda.backends import numba_opt

    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs at least 2 Numba threads")
    slow_batch = numba_opt._value_batch

    def delayed(*args):
        time.sleep(0.05)
        return slow_batch(*args)

    monkeypatch.setattr(numba_opt, "_value_batch", delayed)
    p = make_knapsack(batch=1, n=12, seed=0)
    backend = get_backend("numba_opt", dtype="float64", threads=None)
    state = backend.value(backend.prepare(p), "shannon", GAMMA)
    assert backend.describe("value") == "parallel=capacity"
    ref_values, *_ = dk.dp_value(p.theta, p.capacity, GAMMA, p.weights, "knapsack", "shannon")
    np.testing.assert_allclose(state.v_final, ref_values, rtol=1e-12)
    # The decision is cached per (op, shape): later calls do not time both kernels again.
    start = time.perf_counter()
    backend.value(backend.prepare(p), "shannon", GAMMA)
    assert time.perf_counter() - start < 0.04


def test_numba_opt_large_batch_uses_batch_parallelism():
    p = make_knapsack(batch=64, n=12, seed=0)
    backend = get_backend("numba_opt", dtype="float64", threads=1)
    backend.value(backend.prepare(p), "shannon", GAMMA)
    assert backend.describe("value") == "parallel=batch"


def test_backend_describe_defaults_to_empty():
    backend = get_backend("numba_ref", threads=1)
    assert backend.describe("value") == ""


def _record_calls(monkeypatch, module, name, delay_first=0.0, delay=0.0):
    """Wrap a numba_opt kernel, recording the item count of every call."""
    import time

    original = getattr(module, name)
    calls = []

    def wrapper(*args):
        calls.append(args[0].shape[1] if args[0].ndim == 2 else args[0].shape)
        time.sleep(delay_first if len(calls) == 1 else delay)
        return original(*args)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def test_numba_opt_tuning_uses_a_small_probe(monkeypatch):
    """Tuning must not run both strategies on the full problem."""
    import numba

    from knapsack_cuda.backends import numba_opt

    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs at least 2 Numba threads")
    batch_calls = _record_calls(monkeypatch, numba_opt, "_value_batch")
    capacity_calls = _record_calls(monkeypatch, numba_opt, "_value_capacity")
    p = make_knapsack(batch=1, n=200, seed=0)
    backend = get_backend("numba_opt", dtype="float64", threads=None)
    backend.value(backend.prepare(p), "shannon", GAMMA)
    full = [n for n in batch_calls + capacity_calls if n == 200]
    assert len(full) == 1, (batch_calls, capacity_calls)
    assert all(n <= 16 for n in batch_calls + capacity_calls if n != 200)


def test_numba_opt_warm_up_moves_tuning_out_of_the_call(monkeypatch):
    import numba

    from knapsack_cuda.backends import numba_opt

    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs at least 2 Numba threads")
    p = make_knapsack(batch=1, n=40, seed=0)
    backend = get_backend("numba_opt", dtype="float64", threads=None)
    inputs = backend.prepare(p)
    backend.warm_up(inputs, "shannon", GAMMA)
    batch_calls = _record_calls(monkeypatch, numba_opt, "_value_batch")
    capacity_calls = _record_calls(monkeypatch, numba_opt, "_value_capacity")
    backend.value(inputs, "shannon", GAMMA)
    assert len(batch_calls) + len(capacity_calls) == 1


def test_numba_opt_tuning_ignores_first_call_overhead(monkeypatch):
    """A slow first call (JIT compile or cache load) must not decide the strategy."""
    import numba

    from knapsack_cuda.backends import numba_opt

    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs at least 2 Numba threads")
    _record_calls(monkeypatch, numba_opt, "_value_batch", delay_first=0.02, delay=0.02)
    _record_calls(monkeypatch, numba_opt, "_value_capacity", delay_first=0.2, delay=0.0)
    p = make_knapsack(batch=1, n=12, seed=0)
    backend = get_backend("numba_opt", dtype="float64", threads=None)
    backend.value(backend.prepare(p), "shannon", GAMMA)
    assert backend.describe("value") == "parallel=capacity"


# ----------------------------------------------------------------------------
# GPU-only coverage for launch shapes the small problems above never reach.
# They run in `pytest -m cuda` (and therefore in scripts/gpu_smoke.sh).
# ----------------------------------------------------------------------------


def _cuda_v1_or_skip(dtype="float64", **options):
    try:
        return get_backend("cuda_v1", device="cuda", dtype=dtype, **options)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))


def _compare_with_numba_opt(backend, p, regularizer, rel):
    ref = get_backend("numba_opt", dtype="float64")
    ref_state = ref.layer(ref.value(ref.prepare(p), regularizer, GAMMA))
    z = np.random.default_rng(8).standard_normal(p.theta.shape)
    ref_vjp = ref.vjp(ref_state, z)
    state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
    vjp = backend.to_numpy(backend.vjp(state, backend.to_device(z)))
    for got, want in ((backend.to_numpy(state.v_final), ref_state.v_final), (backend.to_numpy(state.y), ref_state.y), (vjp, ref_vjp)):
        np.testing.assert_allclose(got, want, rtol=0, atol=rel * max(1.0, float(np.abs(want).max())))


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("regularizer", ["shannon", "tsallis"])
def test_cuda_v1_wide_rows_match_numba_opt(dtype, regularizer):
    """Width 2751: 1024-thread blocks, each thread handling several columns (suite A n=1000)."""
    backend = _cuda_v1_or_skip(dtype)
    _compare_with_numba_opt(backend, make_knapsack(batch=2, n=1000, seed=11), regularizer, 1e-9 if dtype == "float64" else 5e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("problem_key", list(PROBLEMS))
def test_cuda_v1_threads_per_block_32(problem_key):
    """32 threads for widths 34 and 61: every thread loops over two columns."""
    backend = _cuda_v1_or_skip(threads_per_block=32)
    _compare_with_numba_opt(backend, PROBLEMS[problem_key](), "gini", 1e-9)


@pytest.mark.cuda
def test_cuda_v1_long_fp64_launch():
    """A single multi-second FP64 launch (suite B scale): watchdog and long-kernel behaviour."""
    backend = _cuda_v1_or_skip("float64")
    p = make_large_capacity(batch=1, n=1000, capacity=100_000, seed=12)
    ref = get_backend("numba_opt", dtype="float64")
    want = ref.value(ref.prepare(p), "shannon", GAMMA).v_final
    got = backend.to_numpy(backend.value(backend.prepare(p), "shannon", GAMMA).v_final)
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_rows_backend_resident_tables():
    b = get_backend("cuda_v2_rows_emu", dtype="float64", threads=2)
    assert [b.resident_tables(op) for op in ("value", "layer", "vjp", "step")] == pytest.approx([1.2, 2.2, 4.2, 4.2])


def test_fused_backend_resident_tables():
    b = get_backend("cuda_v2_fused_emu", dtype="float64", threads=2)
    assert [b.resident_tables(op) for op in ("value", "layer", "vjp", "step")] == pytest.approx([1.2, 1.2, 2.2, 2.2])


def test_fused_layer_keeps_no_E():
    b = get_backend("cuda_v2_fused_emu", threads=2)
    state = b.layer(b.value(b.prepare(make_knapsack(2, 6, seed=0)), "shannon", 5.0))
    assert state.E is None and state.V is None


def test_rows_level_rejects_state_without_E():
    fused, rows = get_backend("cuda_v2_fused_emu", threads=2), get_backend("cuda_v2_rows_emu", threads=2)
    state = fused.layer(fused.value(fused.prepare(make_knapsack(1, 4, seed=0)), "shannon", 5.0))
    with pytest.raises(ValueError, match="no E table"):
        rows.vjp(state, rows.to_device(np.ones((1, 4))))
