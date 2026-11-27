"""Profile the CUDA ladder on the ablation shapes with Nsight Compute.

Writes results/<tag>/profile.csv (one row per kernel launch of one ``step``) and
results/<tag>/profile_env.json. Run through scripts/run_profiling.sh, or:

    uv run python scripts/profile_kernels.py              # all 70 configurations
    uv run python scripts/profile_kernels.py --resume     # keep finished ones, retry failed ones
    uv run python scripts/profile_kernels.py --only cuda_v3 --ncu /usr/local/cuda/bin/ncu

cuda_v2 and cuda_v3 run the launch configurations that the ablation suite tuned and timed
(results/<tag>/ablation.csv), so the profile describes the measured kernels. --tune tunes again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from knapsack_cuda.backends import CUDA_BACKENDS
from knapsack_cuda.bench.env import device_tag
from knapsack_cuda.bench.profiling import (
    CounterPermissionError,
    find_ncu,
    gpu_name_and_driver,
    profile_configs,
    run_profiling,
)


def _torch_gpu_name() -> str | None:
    """The GPU name as the benchmark records it, when nvidia-smi is not available."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - only used to name the results directory
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results", help="results root (default: results)")
    parser.add_argument("--tag", default=None, help="results sub-directory (default: derived from the GPU name)")
    parser.add_argument("--resume", action="store_true", help="skip configurations already profiled successfully")
    parser.add_argument("--ncu", default=None, help="path of the ncu executable (default: searched)")
    parser.add_argument("--only", default=None, help=f"comma-separated subset of {','.join(CUDA_BACKENDS)}")
    parser.add_argument("--replay-mode", default="kernel", choices=("kernel", "application"))
    parser.add_argument(
        "--clock-control", default="base", choices=("base", "none"), help="ncu clock control (default: lock to base)"
    )
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per configuration")
    parser.add_argument(
        "--tune", action="store_true", help="let cuda_v2/cuda_v3 tune again instead of using ablation.csv's launches"
    )
    args = parser.parse_args(argv)

    try:
        ncu = find_ncu(args.ncu)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    configs = profile_configs()
    if args.only:
        wanted = {b.strip() for b in args.only.split(",") if b.strip()}
        unknown = wanted - set(CUDA_BACKENDS)
        if unknown:
            print(f"unknown backends: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        configs = [c for c in configs if c.backend in wanted]
    tag = args.tag or device_tag({"gpu_name": gpu_name_and_driver()[0] or _torch_gpu_name()})
    out_dir = Path(args.out) / tag
    print(f"results -> {out_dir / 'profile.csv'} (ncu: {ncu})", flush=True)
    try:
        counts = run_profiling(
            out_dir, ncu=ncu, resume=args.resume, configs=configs, replay_mode=args.replay_mode,
            clock_control=args.clock_control, timeout_s=args.timeout, pin_launches=not args.tune,
            log=lambda line: print(line, flush=True),
        )  # fmt: skip
    except CounterPermissionError as exc:
        print(exc, file=sys.stderr)
        return 2
    print("done: " + ", ".join(f"{status}={count}" for status, count in sorted(counts.items())), flush=True)
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
