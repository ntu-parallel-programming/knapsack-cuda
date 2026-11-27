"""Run one ``step`` of a benchmark configuration inside a profiler range.

``scripts/profile_kernels.py`` starts this module under ``ncu --profile-from-start off``, once per
configuration. The backend, the problem and the cotangent ``z`` are built exactly as the benchmark
runner builds them. The untimed preparation (compilation, autotuning, allocator warm-up) runs first,
so only the kernels of one ``step`` (Algorithms 1, 2 and 4) run between ``cudaProfilerStart`` and
``cudaProfilerStop``. ``--launches`` pins the launch configuration of each kernel family (the one
the benchmark tuned and timed) so that cuda_v2 and cuda_v3 do not tune again. The launch used by each
family is printed as one JSON line prefixed with ``PROFILE_ONE`` and written to ``--json-out``.

    python -m knapsack_cuda.bench.profile_one --backend cuda_v3 --dtype float32 \\
        --constraint knapsack --batch 1 --n 100 --capacity 100000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from knapsack_cuda.backends import get_backend
from knapsack_cuda.bench.suites import GAMMA
from knapsack_cuda.problems import case_seed, make_problem

PREFIX = "PROFILE_ONE "
REGULARIZER = "shannon"


def _cuda_profiler() -> tuple[Callable[[], None], Callable[[], None]]:
    import torch

    def start() -> None:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()

    def stop() -> None:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()

    return start, stop


def run_profiled_step(
    backend_name: str,
    dtype: str,
    constraint: str,
    batch: int,
    n: int,
    capacity: int,
    *,
    device: str = "cuda",
    start: Callable[[], None] | None = None,
    stop: Callable[[], None] | None = None,
    warm_steps: int = 2,
    launches: dict[str, str] | None = None,
) -> dict[str, str]:
    """Prepare like the benchmark runner, then run one ``step`` between ``start()`` and ``stop()``.

    ``launches`` (family -> label, e.g. ``{"value": "block256"}``) replaces the autotuning of
    cuda_v2 and cuda_v3. Returns the launch configuration the backend used for each kernel family.
    """
    if start is None or stop is None:
        start, stop = _cuda_profiler()
    seed = case_seed(constraint, batch, n, capacity)
    problem = make_problem(constraint, batch, n, capacity, seed)
    z_np = np.random.default_rng(seed + 1).standard_normal((batch, n))
    backend = get_backend(backend_name, device=device, dtype=dtype)
    inputs = backend.prepare(problem)
    z = backend.to_device(z_np)
    if launches:
        if not hasattr(backend, "pin_launches"):
            raise ValueError(f"{backend_name} has no tuned launch configuration to pin")
        backend.pin_launches(inputs, REGULARIZER, launches)
    backend.warm_up(inputs, REGULARIZER, GAMMA)
    for _ in range(warm_steps):
        backend.step(inputs, z, REGULARIZER, GAMMA)
    backend.synchronize()
    start()
    out = backend.step(inputs, z, REGULARIZER, GAMMA)
    backend.synchronize()
    stop()
    del out
    return {family: backend.describe(family) for family in ("value", "layer", "vjp")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", required=True)
    parser.add_argument("--dtype", required=True, choices=("float32", "float64"))
    parser.add_argument("--constraint", required=True, choices=("knapsack", "topk"))
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--launches", default="", help="pinned launches, e.g. value=block256,layer=warp32,vjp=block64")
    parser.add_argument("--json-out", default=None, help="also write the launches used to this JSON file")
    parser.add_argument("--no-profiler", action="store_true", help="do not call cudaProfilerStart/Stop (tests)")
    args = parser.parse_args(argv)
    noop = (lambda: None, lambda: None) if args.no_profiler else (None, None)
    pinned = dict(item.split("=", 1) for item in args.launches.split(",") if item)
    launches = run_profiled_step(
        args.backend, args.dtype, args.constraint, args.batch, args.n, args.capacity,
        device=args.device, start=noop[0], stop=noop[1], launches=pinned or None,
    )  # fmt: skip
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(launches))
    print(PREFIX + json.dumps(launches), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
