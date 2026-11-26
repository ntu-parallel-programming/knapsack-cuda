"""Command-line entry point: ``python scripts/run_benchmarks.py --help``."""

from __future__ import annotations

import argparse
from pathlib import Path

from knapsack_cuda.backends import BACKEND_NAMES
from knapsack_cuda.bench.runner import run
from knapsack_cuda.bench.suites import SUITES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark differentiable Knapsack/Top-k DP implementations and write CSV results.",
    )
    p.add_argument("--suite", choices=[*SUITES, "all"], default="all", help="which grid to run (default: all = a, b, cpu_scaling)")
    p.add_argument("--backends", default=None, help=f"comma-separated subset of {','.join(BACKEND_NAMES)}")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="device for GPU-capable backends")
    p.add_argument("--tag", default=None, help="results sub-directory (default: derived from the GPU name)")
    p.add_argument("--out", default="results", help="results root directory (default: results)")
    p.add_argument("--max-call-seconds", type=float, default=60.0, help="per-call time limit (default: 60)")
    p.add_argument("--mem-fraction", type=float, default=0.8, help="fraction of free memory an op may use (default: 0.8)")
    p.add_argument("--min-total-seconds", type=float, default=0.5, help="minimum measured time per case (default: 0.5)")
    p.add_argument("--resume", action="store_true", help="keep existing rows and only run missing cases")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    suites = ["a", "b", "cpu_scaling"] if args.suite == "all" else [args.suite]
    backends = None
    if args.backends:
        backends = {b.strip() for b in args.backends.split(",") if b.strip()}
        unknown = backends - set(BACKEND_NAMES)
        if unknown:
            raise SystemExit(f"unknown backends: {sorted(unknown)}; choose from {BACKEND_NAMES}")
    run(
        suites,
        out_root=Path(args.out),
        tag=args.tag,
        device=args.device,
        backends=backends,
        resume=args.resume,
        max_call_s=args.max_call_seconds,
        mem_fraction=args.mem_fraction,
        min_total_s=args.min_total_seconds,
        cli_args=vars(args),
    )
    return 0
