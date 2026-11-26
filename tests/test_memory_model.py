"""The memory guard must not underestimate what an op really allocates.

Each op runs in a fresh subprocess so that the peak resident set size can be
attributed to it. The measured growth, in units of one (B, n+1, C+1) table,
must stay below the backend's ``resident_tables(op)`` estimate.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent(
    """
    import json, resource, sys
    import numpy as np
    from knapsack_cuda.backends import get_backend
    from knapsack_cuda.problems import make_large_capacity

    name, dtype, op, regularizer = sys.argv[1:5]
    backend = get_backend(name, dtype=dtype)
    small = make_large_capacity(1, 8, 64, seed=0)
    z_small = backend.to_device(np.ones((1, 8)))
    # Warm up every code path so that lazy imports and JIT do not count.
    backend.vjp(backend.layer(backend.value(backend.prepare(small), regularizer, 5.0)), z_small)
    backend.sample(backend.value(backend.prepare(small), regularizer, 5.0), 2, 0)
    big = make_large_capacity(1, 40, 120_000, seed=1)
    inputs = backend.prepare(big)
    z = backend.to_device(np.ones((1, 40)))
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if op == "value":
        out = backend.value(inputs, regularizer, 5.0)
    elif op == "layer":
        out = backend.layer(backend.value(inputs, regularizer, 5.0))
    elif op == "vjp":
        out = backend.vjp(backend.layer(backend.value(inputs, regularizer, 5.0)), z)
    else:
        out = backend.step(inputs, z, regularizer, 5.0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    table = 41 * 120_001 * np.dtype(dtype).itemsize
    print(json.dumps({"tables": (peak - base) * 1024 / table, "estimate": backend.resident_tables(op)}))
    """
)


def measure(backend: str, dtype: str, op: str, regularizer: str) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, backend, dtype, op, regularizer],
        capture_output=True, text=True, check=True, timeout=600,
    )  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("op", ["value", "layer", "vjp", "step"])
def test_torch_naive_memory_estimate_is_conservative(dtype, op):
    pytest.importorskip("torch")
    result = measure("torch_naive", dtype, op, "tsallis")
    assert result["tables"] <= result["estimate"], result


@pytest.mark.parametrize("op", ["value", "vjp", "step"])
def test_numba_opt_memory_estimate_is_conservative(op):
    result = measure("numba_opt", "float64", op, "tsallis")
    assert result["tables"] <= result["estimate"], result


@pytest.mark.parametrize("name", ["numba_ref", "numba_opt", "torch_naive"])
@pytest.mark.parametrize("op", ["value", "layer", "sample", "vjp", "step"])
def test_memory_estimates_keep_headroom(name, op):
    """Exact table counts leave no room for allocator noise (the gate would flake)."""
    from knapsack_cuda.backends import BackendUnavailable, get_backend
    from knapsack_cuda.bench.guards import RESIDENT_TABLES

    try:
        backend = get_backend(name)
    except BackendUnavailable as exc:
        pytest.skip(str(exc))
    assert backend.resident_tables(op) >= RESIDENT_TABLES[op] + 0.1
