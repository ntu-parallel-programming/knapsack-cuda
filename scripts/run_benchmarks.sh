#!/usr/bin/env bash
# One-command benchmark run: sync the environment, gate on the test suite,
# then run the benchmarks (the baselines and our CUDA kernels in two separate
# processes). Extra arguments go to scripts/run_benchmarks.py.
# Run bash scripts/gpu_smoke.sh first on a new machine.
#
#   bash scripts/run_benchmarks.sh                    # all suites
#   bash scripts/run_benchmarks.sh --suite a --resume # continue an interrupted run
#   TORCH_EXTRA=cu130 bash scripts/run_benchmarks.sh  # CUDA 13 wheels (driver >= 580)
set -euo pipefail

cd "$(dirname "$0")/.."

TORCH_EXTRA="${TORCH_EXTRA:-cu126}"
echo "==> uv sync --extra ${TORCH_EXTRA}"
uv sync --extra "${TORCH_EXTRA}"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "==> nvidia-smi"
    nvidia-smi
else
    echo "==> nvidia-smi not found: GPU variants will be reported as unavailable"
fi

echo "==> correctness gate: pytest"
uv run pytest -q

echo "==> benchmarks"
uv run python scripts/run_benchmarks.py "$@"
