"""Command-line entry point: ``python scripts/run_benchmarks.py --help``."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from knapsack_cuda.backends import (
    BACKEND_NAMES,
    BASELINE_BACKENDS,
    CUDA_BACKENDS,
    EXTRA_BASELINE_BACKENDS,
    EXTRA_CUDA_BACKENDS,
    GPU_BACKENDS,
)
from knapsack_cuda.bench.runner import STATUSES, CudaContextLost, run

# Exit code of a run whose CUDA context was lost (EX_TEMPFAIL): the parent
# relaunches that backend group with --resume.
EXIT_CONTEXT_LOST = 75
# Every relaunch makes progress (the faulting row is written first, and the
# resumed run skips whatever depends on it), so this only guards against a
# runaway loop.
MAX_RELAUNCHES = 200
from knapsack_cuda.bench.suites import SUITES

ALL_SUITES = ("a", "b", "cpu_scaling", "ablation")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark differentiable Knapsack/Top-k DP implementations and write CSV results.",
    )
    p.add_argument("--suite", choices=[*SUITES, "all"], default="all", help="which grid to run (default: all = a, b, cpu_scaling, ablation)")
    p.add_argument("--backends", default=None, help=f"comma-separated subset of {','.join(BACKEND_NAMES)}")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="device for GPU-capable backends")
    p.add_argument("--tag", default=None, help="results sub-directory (default: derived from the GPU name)")
    p.add_argument("--out", default="results", help="results root directory (default: results)")
    p.add_argument("--max-call-seconds", type=float, default=60.0, help="per-call time limit (default: 60)")
    p.add_argument("--mem-fraction", type=float, default=0.8, help="fraction of free memory an op may use (default: 0.8)")
    p.add_argument("--min-total-seconds", type=float, default=0.5, help="minimum measured time per case (default: 0.5)")
    p.add_argument("--resume", action="store_true", help="keep existing rows and only run missing cases")
    p.add_argument(
        "--single-process",
        action="store_true",
        help="run every backend in this process (default: baselines and our CUDA kernels in two child processes)",
    )
    p.add_argument(
        "--retry",
        default="",
        help="with --resume, also re-run rows with these statuses (comma-separated, e.g. error,unavailable)",
    )
    return p


def _cuda_misconfigured(device: str, backends: set[str] | None) -> str | None:
    """A GPU is installed but PyTorch cannot use it: refuse to silently fall back to the CPU."""
    if device != "auto" or shutil.which("nvidia-smi") is None:
        return None
    if backends is not None and not backends & set(GPU_BACKENDS):
        return None  # only CPU backends selected
    try:
        import torch
    except ImportError:
        return "nvidia-smi is present but PyTorch is not installed (run `uv sync --extra cu126`)"
    if not torch.cuda.is_available():
        return (
            "nvidia-smi is present but torch.cuda.is_available() is False "
            f"(torch {torch.__version__}). Install a CUDA build with `uv sync --extra cu126` "
            "or pass --device cpu to benchmark the CPU only."
        )
    return None


def _without_retry(argv: list[str]) -> list[str]:
    """argv minus --retry: a relaunch must keep the error row its predecessor wrote."""
    out, skip_next = [], False
    for token in argv:
        if skip_next:
            skip_next = False
        elif token == "--retry":
            skip_next = True
        elif not token.startswith("--retry="):
            out.append(token)
    return out


def _run_isolated(argv: list[str]) -> int:
    """Baselines first, then our CUDA kernels, each in its own process.

    A crash of our kernels (e.g. an illegal memory access) breaks the CUDA
    context of its process only, so the baseline rows stay valid.
    """
    first_failure = 0
    for group in ((*BASELINE_BACKENDS, *EXTRA_BASELINE_BACKENDS), (*CUDA_BACKENDS, *EXTRA_CUDA_BACKENDS)):
        cmd = [sys.executable, "-m", "knapsack_cuda.bench.cli", *argv, "--backends", ",".join(group), "--single-process"]
        code = subprocess.run(cmd).returncode
        relaunches = 0
        # The failing row was written before the child exited, so a resumed
        # child continues after it. Bounded in case every case keeps faulting.
        relaunch = [sys.executable, "-m", "knapsack_cuda.bench.cli", *_without_retry(argv), "--backends",
                    ",".join(group), "--single-process", "--resume"]  # fmt: skip
        while code == EXIT_CONTEXT_LOST and relaunches < MAX_RELAUNCHES:
            relaunches += 1
            print(f"CUDA context lost in {','.join(group)}: resuming in a new process ({relaunches}/{MAX_RELAUNCHES})")
            code = subprocess.run(relaunch).returncode
        if code and not first_failure:
            first_failure = code
    return first_failure


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    suites = list(ALL_SUITES) if args.suite == "all" else [args.suite]
    retry = {s.strip() for s in args.retry.split(",") if s.strip()}
    if retry - set(STATUSES):
        parser.error(f"unknown --retry statuses {sorted(retry - set(STATUSES))}; choose from {STATUSES}")
    if retry and not (args.resume or args.backends):
        parser.error("--retry needs --resume (or --backends, which keeps the other rows)")
    backends = None
    if args.backends:
        backends = {b.strip() for b in args.backends.split(",") if b.strip()}
        unknown = backends - set(BACKEND_NAMES)
        if unknown:
            raise SystemExit(f"unknown backends: {sorted(unknown)}; choose from {BACKEND_NAMES}")
    problem = _cuda_misconfigured(args.device, backends)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if backends is None and not args.single_process:
        return _run_isolated(argv)
    try:
        _run_suites(args, suites, backends, retry)
    except CudaContextLost as exc:
        print(f"error: the CUDA context was lost ({exc}); resume in a new process with --resume", file=sys.stderr)
        return EXIT_CONTEXT_LOST
    return 0


def _run_suites(args, suites, backends, retry) -> None:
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
        retry=retry,
        cli_args=vars(args),
    )


if __name__ == "__main__":
    sys.exit(main())
