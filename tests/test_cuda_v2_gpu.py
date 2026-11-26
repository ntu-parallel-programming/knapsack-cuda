"""cuda_v2 kernels on the GPU: launch shapes the emulator cannot reach.

All tests need a CUDA device (``pytest -m cuda``, run by scripts/gpu_smoke.sh).
They compare against numba_opt in FP64 at the widths where the launch
configuration changes: around one warp, around one 1024-thread block, and
around the FP64 shared-memory limit of four row buffers.
"""

from __future__ import annotations

import numpy as np
import pytest

from knapsack_cuda.backends import BackendUnavailable, get_backend
from knapsack_cuda.backends._tuning import cuda_candidates
from knapsack_cuda.problems import make_knapsack, make_large_capacity, make_topk

pytestmark = pytest.mark.cuda

GAMMA = 5.0
LEVELS = ["cuda_v2_rows", "cuda_v2_fused"]


def backend_or_skip(name, dtype="float64", **options):
    try:
        return get_backend(name, device="cuda", dtype=dtype, **options)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))


def tolerance(dtype):
    return 1e-9 if dtype == "float64" else 5e-3


def compare_with_numba_opt(backend, p, regularizer, rel):
    ref = get_backend("numba_opt", dtype="float64")
    ref_state = ref.layer(ref.value(ref.prepare(p), regularizer, GAMMA))
    z = np.random.default_rng(8).standard_normal(p.theta.shape)
    ref_vjp = ref.vjp(ref_state, z)
    state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
    vjp = backend.to_numpy(backend.vjp(state, backend.to_device(z)))
    pairs = ((backend.to_numpy(state.v_final), ref_state.v_final), (backend.to_numpy(state.y), ref_state.y),
             (vjp, ref_vjp))  # fmt: skip
    for got, want in pairs:
        np.testing.assert_allclose(got, want, rtol=0, atol=rel * max(1.0, float(np.abs(want).max())))


@pytest.mark.parametrize("name", LEVELS)
@pytest.mark.parametrize("width", [31, 32, 33, 1023, 1024, 1025])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gpu_levels_match_numba_opt(name, width, dtype):
    backend = backend_or_skip(name, dtype)
    p = make_large_capacity(batch=3, n=40, capacity=width - 1, seed=width)
    compare_with_numba_opt(backend, p, "shannon", tolerance(dtype))


@pytest.mark.parametrize("name", LEVELS)
@pytest.mark.parametrize("regularizer", ["gini", "tsallis"])
def test_gpu_levels_topk(name, regularizer):
    compare_with_numba_opt(backend_or_skip(name), make_topk(batch=7, n=200, seed=3, k=20), regularizer, 1e-9)


# Most row buffers any kernel of a level uses (L1: two, the fused backward: four).
LEVEL_ROWS = {"cuda_v2_rows": 2, "cuda_v2_fused": 4}
# Widths on both sides of the sm_89 shared-memory limit (101376 bytes per block) for those rows.
BOUNDARY_CASES = [
    ("cuda_v2_rows", "float64", 6304, True),
    ("cuda_v2_rows", "float64", 6305, False),
    ("cuda_v2_rows", "float32", 12640, True),
    ("cuda_v2_rows", "float32", 12641, False),
    ("cuda_v2_fused", "float64", 3152, True),
    ("cuda_v2_fused", "float64", 3153, False),
    ("cuda_v2_fused", "float32", 6320, True),
    ("cuda_v2_fused", "float32", 6321, False),
]


@pytest.mark.parametrize("name,dtype,width,in_shared", BOUNDARY_CASES)
def test_gpu_shared_limit_boundary(name, dtype, width, in_shared):
    import torch

    backend = backend_or_skip(name, dtype)
    if torch.cuda.get_device_capability() == (8, 9):
        itemsize = 8 if dtype == "float64" else 4
        assert backend._ext.launch_plan(2, width, itemsize, LEVEL_ROWS[name], 0, False, True)[2] is in_shared
    p = make_large_capacity(batch=2, n=30, capacity=width - 1, seed=4)
    compare_with_numba_opt(backend, p, "shannon", tolerance(dtype))


@pytest.mark.parametrize("name", LEVELS)
def test_gpu_forced_global_rows(name):
    p = make_knapsack(batch=4, n=100, seed=5)
    shared = backend_or_skip(name)
    forced = backend_or_skip(name, allow_shared_rows=False)
    a = shared.layer(shared.value(shared.prepare(p), "shannon", GAMMA))
    b = forced.layer(forced.value(forced.prepare(p), "shannon", GAMMA))
    np.testing.assert_allclose(forced.to_numpy(b.y), shared.to_numpy(a.y), rtol=1e-12, atol=1e-12)
    assert "rows=global" in forced.describe("layer")
    compare_with_numba_opt(forced, p, "tsallis", 1e-9)


def test_gpu_long_fp64_launch():
    """A single multi-second FP64 launch on the global-row fallback (suite B scale)."""
    backend = backend_or_skip("cuda_v2_fused", "float64")
    p = make_large_capacity(batch=1, n=1000, capacity=100_000, seed=12)
    ref = get_backend("numba_opt", dtype="float64")
    want = ref.value(ref.prepare(p), "shannon", GAMMA).v_final
    got = backend.to_numpy(backend.value(backend.prepare(p), "shannon", GAMMA).v_final)
    np.testing.assert_allclose(got, want, rtol=1e-9)


# Launch shapes the tuner uses in suite A and the ablation, chosen so that every
# packing of warp groups (1 to 4 per block) and opted-in shared memory are reached.
LAUNCH_CASES = [
    ("float64", "warp32", 1, 700),  # one warp group per block (B = 1)
    ("float64", "warp32", 2, 700),  # two groups per block (B = 2)
    ("float64", "warp32", 3, 1000),  # four FP64 rows of width 1001: three groups fit in a block
    ("float64", "warp32", 5, 1000),  # three groups per block and a tail block
    ("float64", "warp32", 5, 687),  # suite A n = 250: four groups in 88 KB of opted-in shared memory
    ("float32", "warp32", 7, 1000),  # FP32: four groups per block and a tail block
    ("float64", "block64", 3, 1000),
    ("float64", "block1024", 2, 2750),
]


def launch_problem(batch: int, capacity: int):
    if capacity == 687:
        return make_knapsack(batch=batch, n=250, seed=16)
    return make_large_capacity(batch=batch, n=40, capacity=capacity, seed=batch)


@pytest.mark.parametrize("dtype,launch,batch,capacity", LAUNCH_CASES)
def test_gpu_forced_launch_matches_numba_opt(dtype, launch, batch, capacity):
    backend = backend_or_skip("cuda_v2", dtype, launch=launch)
    compare_with_numba_opt(backend, launch_problem(batch, capacity), "shannon", tolerance(dtype))
    assert backend.describe("vjp").startswith(launch)


@pytest.mark.parametrize("batch", [5, 7])
@pytest.mark.parametrize("regularizer", ["shannon", "gini"])
def test_gpu_warp_groups_tail(batch, regularizer):
    """Batches that leave warps past the end of the last block."""
    backend = backend_or_skip("cuda_v2", "float64", launch="warp32")
    compare_with_numba_opt(backend, make_topk(batch=batch, n=50, seed=batch, k=5), regularizer, 1e-9)


@pytest.mark.parametrize("make", [lambda: make_knapsack(64, 100, seed=14), lambda: make_topk(256, 100, seed=15, k=10)])
def test_gpu_autotuned_matches_numba_opt(make):
    backend = backend_or_skip("cuda_v2", "float64")
    p = make()
    backend.warm_up(backend.prepare(p), "shannon", GAMMA)
    compare_with_numba_opt(backend, p, "shannon", 1e-9)
    assert backend.describe("value").split()[0] in {c.label() for c in cuda_candidates(p.capacity + 1)}
