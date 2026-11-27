"""cuda_v3 grid launches on the GPU (``pytest -m cuda``, run by scripts/gpu_smoke.sh).

Only a GPU can check the cooperative launch itself: grid.sync(), the block to
(instance, tile) mapping, the resident-block capacity and the final reduction
kernel. Results are compared with numba_opt in FP64.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from knapsack_cuda.backends import BackendUnavailable, get_backend
from knapsack_cuda.problems import make_large_capacity

pytestmark = pytest.mark.cuda

GAMMA = 5.0


def backend_or_skip(dtype="float64", **options):
    try:
        return get_backend("cuda_v3", device="cuda", dtype=dtype, **options)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))


def tolerance(dtype):
    return 1e-9 if dtype == "float64" else 5e-3


def outputs(backend, p, z, regularizer="shannon"):
    state = backend.layer(backend.value(backend.prepare(p), regularizer, GAMMA))
    vjp = backend.vjp(state, backend.to_device(z))
    return [backend.to_numpy(x) for x in (state.v_final, state.y, vjp)]


def compare_with_numba_opt(backend, p, rel, regularizer="shannon"):
    ref = get_backend("numba_opt", dtype="float64")
    z = np.random.default_rng(8).standard_normal(p.theta.shape)
    for got, want in zip(outputs(backend, p, z, regularizer), outputs(ref, p, z, regularizer)):
        np.testing.assert_allclose(got, want, rtol=0, atol=rel * max(1.0, float(np.abs(want).max())))


def max_tiles(backend, threads, batch):
    itemsize = 4 if backend.dtype == "float32" else 8
    return backend._ext.grid_capacity(threads, itemsize) // batch


def test_gpu_supports_cooperative_launch():
    import torch

    backend = backend_or_skip()
    if torch.cuda.get_device_capability() == (8, 9):
        assert max_tiles(backend, 1024, 1) > 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("width", [30_001, 100_001])
@pytest.mark.parametrize("threads", [256, 1024])
@pytest.mark.parametrize("which", ["two", "max"])
def test_gpu_forced_grid_matches_numba_opt(dtype, batch, width, threads, which):
    probe = backend_or_skip(dtype)
    tiles = 2 if which == "two" else max_tiles(probe, threads, batch)
    if tiles < 2:
        pytest.skip("fewer than two resident blocks per instance")
    backend = backend_or_skip(dtype, launch=f"grid{tiles}x{threads}")
    compare_with_numba_opt(backend, make_large_capacity(batch=batch, n=20, capacity=width - 1, seed=batch), tolerance(dtype))
    assert backend.describe("vjp") == f"grid{tiles}x{threads} rows=global"


def check_empty_items(backend):
    """n = 0 through a grid launch: empty y and VJP (also run on the emulator by test_cuda_v3_emulation)."""
    p = make_large_capacity(batch=2, n=1, capacity=999, seed=3)
    p = dataclasses.replace(p, theta=p.theta[:, :0], weights=p.weights[:, :0])
    state = backend.layer(backend.value(backend.prepare(p), "shannon", GAMMA))
    assert backend.to_numpy(state.y).shape == (2, 0)
    assert backend.to_numpy(backend.vjp(state, backend.to_device(np.zeros((2, 0))))).shape == (2, 0)


def test_gpu_grid_empty_items():
    check_empty_items(backend_or_skip(launch="grid2x256"))


def test_gpu_grid_is_deterministic():
    backend = backend_or_skip(launch="grid4x256")
    p = make_large_capacity(batch=2, n=30, capacity=20_000, seed=4)
    z = np.random.default_rng(1).standard_normal(p.theta.shape)
    first, second = outputs(backend, p, z), outputs(backend, p, z)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_gpu_oversize_grid_raises_instead_of_hanging():
    probe = backend_or_skip()
    tiles = max_tiles(probe, 1024, 1) + 1
    backend = backend_or_skip(launch=f"grid{tiles}x1024")
    p = make_large_capacity(batch=1, n=4, capacity=100_000, seed=5)
    with pytest.raises((RuntimeError, ValueError), match="resident"):
        backend.value(backend.prepare(p), "shannon", GAMMA)


def test_gpu_auto_and_heuristic_agree():
    p = make_large_capacity(batch=1, n=50, capacity=100_000, seed=6)
    auto = backend_or_skip()
    fixed = backend_or_skip(launch="heuristic")
    auto.warm_up(auto.prepare(p), "shannon", GAMMA)
    z = np.random.default_rng(2).standard_normal(p.theta.shape)
    for a, b in zip(outputs(auto, p, z), outputs(fixed, p, z)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * max(1.0, float(np.abs(b).max())))
    assert fixed.describe("value").startswith("grid")


def test_gpu_long_fp64_grid_sweep():
    """B = 1, n = 1000, C = 1e5: a long cooperative sweep (watchdog behaviour under WSL2)."""
    backend = backend_or_skip("float64", launch="heuristic")
    p = make_large_capacity(batch=1, n=1000, capacity=100_000, seed=12)
    ref = get_backend("numba_opt", dtype="float64")
    want = ref.value(ref.prepare(p), "shannon", GAMMA).v_final
    got = backend.to_numpy(backend.value(backend.prepare(p), "shannon", GAMMA).v_final)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert backend.describe("value").startswith("grid")
