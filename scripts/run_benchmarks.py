#!/usr/bin/env python
"""Run the benchmark suites and write results to results/<device-tag>/.

Usage (from the repository root):

    uv run python scripts/run_benchmarks.py --suite all
    uv run python scripts/run_benchmarks.py --suite a --resume
    uv run python scripts/run_benchmarks.py --help
"""

import sys

from knapsack_cuda.bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
