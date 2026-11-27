"""Run every cuda_v2 kernel once on small problems and check the results.

Meant to run under NVIDIA compute-sanitizer (memcheck, racecheck, synccheck),
which scripts/gpu_smoke.sh does when the tool is installed:

    uv run compute-sanitizer --tool racecheck --error-exitcode 1 python scripts/check_kernels_sanitizer.py

Every level runs with rows in shared memory and with the global-row fallback,
cuda_v2 with warp groups and with block groups, and cuda_v3 with grid launches
(one instance over several blocks, cooperative launch). Results are compared with
numba_opt in FP64. ``--emulate`` runs the same configurations on the CPU
emulator instead (no GPU needed), which is how this script is tested.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from knapsack_cuda.backends import get_backend
from knapsack_cuda.problems import make_knapsack, make_large_capacity, make_topk

GAMMA = 5.0

GPU_CONFIGS = [
    ("cuda_v2_rows", {}),
    ("cuda_v2_rows", {"allow_shared_rows": False}),
    ("cuda_v2_fused", {}),
    ("cuda_v2_fused", {"allow_shared_rows": False}),
    ("cuda_v2", {"launch": "warp32"}),
    ("cuda_v2", {"launch": "warp32", "allow_shared_rows": False}),
    ("cuda_v2", {"launch": "block64"}),
    ("cuda_v3", {"launch": "grid2x256"}),
    ("cuda_v3", {"launch": "grid4x1024"}),
]
EMULATED_CONFIGS = [
    ("cuda_v2_rows_emu", {"threads": 3}),
    ("cuda_v2_rows_emu", {"threads": 3, "allow_shared_rows": False}),
    ("cuda_v2_fused_emu", {"threads": 3}),
    ("cuda_v2_fused_emu", {"threads": 3, "allow_shared_rows": False}),
    ("cuda_v2_emu", {"launch": "warp2"}),
    ("cuda_v2_emu", {"launch": "warp2", "allow_shared_rows": False}),
    ("cuda_v2_emu", {"launch": "block4"}),
    ("cuda_v3_emu", {"launch": "grid2x2", "grid_capacity": 32}),
    ("cuda_v3_emu", {"launch": "grid4x4", "grid_capacity": 32}),
]
# Narrow rows (four warp groups per block), plus wide FP64 rows: with four row
# buffers of width 1001 only three warp groups fit in a block (and they need
# opted-in shared memory), and B = 2 packs two groups per block.
PROBLEMS = {
    "knapsack B=5 n=12": lambda: make_knapsack(batch=5, n=12, seed=0),
    "top-k B=5 n=12 k=4": lambda: make_topk(batch=5, n=12, seed=1, k=4),
    "knapsack B=5 n=4 C=1000": lambda: make_large_capacity(batch=5, n=4, capacity=1000, seed=3),
    "knapsack B=2 n=4 C=700": lambda: make_large_capacity(batch=2, n=4, capacity=700, seed=4),
    "knapsack B=1 n=4 C=3000": lambda: make_large_capacity(batch=1, n=4, capacity=3000, seed=5),
}


def outputs(backend, problem, z):
    state = backend.layer(backend.value(backend.prepare(problem), "tsallis", GAMMA))
    vjp = backend.vjp(state, backend.to_device(z))
    return [backend.to_numpy(x) for x in (state.v_final, state.y, vjp)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emulate", action="store_true", help="run the CPU emulation of the kernels")
    args = parser.parse_args(argv)
    configs = EMULATED_CONFIGS if args.emulate else GPU_CONFIGS
    device = "cpu" if args.emulate else "cuda"
    reference = get_backend("numba_opt", dtype="float64")
    failures = 0
    for label, make in PROBLEMS.items():
        problem = make()
        z = np.random.default_rng(2).standard_normal(problem.theta.shape)
        want = outputs(reference, problem, z)
        for name, options in configs:
            backend = get_backend(name, device=device, dtype="float64", **options)
            got = outputs(backend, problem, z)
            ok = all(np.allclose(g, w, rtol=0, atol=1e-9 * max(1.0, float(np.abs(w).max()))) for g, w in zip(got, want))
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name} {options} on {label}")
    if failures:
        print(f"{failures} kernel configurations disagree with numba_opt")
        return 1
    print("all kernels match numba_opt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
