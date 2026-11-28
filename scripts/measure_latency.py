"""Measure GPU launch and synchronization latency and write results/<tag>/latency.json.

    uv run python scripts/measure_latency.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from knapsack_cuda.bench.env import device_tag, git_state
from knapsack_cuda.bench.latency import measure_launch_latency


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results", help="results root (default: results)")
    parser.add_argument("--tag", default=None, help="results sub-directory (default: derived from the GPU name)")
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args(argv)
    result = measure_launch_latency(repeats=args.repeats)
    if not result.get("available"):
        print(f"latency not measured: {result.get('reason')}", file=sys.stderr)
        return 1
    result.update(timestamp=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **git_state())
    out_dir = Path(args.out) / (args.tag or device_tag({"gpu_name": result["gpu_name"]}))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k.endswith("_us")}, indent=2))
    print(f"written to {out_dir / 'latency.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
