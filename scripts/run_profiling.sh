#!/usr/bin/env bash
# Hardware-counter profile of the CUDA ladder with Nsight Compute (about 15 to 30 minutes).
# Profiles one step of every ablation shape, ladder level and precision and writes
# results/<tag>/profile.csv and results/<tag>/profile_env.json.
# Extra arguments go to scripts/profile_kernels.py.
#
#   bash scripts/run_profiling.sh                  # all 70 configurations
#   bash scripts/run_profiling.sh --resume         # keep finished configurations, retry failed ones
#   bash scripts/run_profiling.sh --ncu /path/ncu  # use a specific ncu
set -euo pipefail

cd "$(dirname "$0")/.."

TORCH_EXTRA="${TORCH_EXTRA:-cu126}"
echo "==> uv sync --extra ${TORCH_EXTRA}"
uv sync --extra "${TORCH_EXTRA}"

echo "==> check the profiling child on the GPU (one small step, no profiler)"
uv run python -m knapsack_cuda.bench.profile_one --backend cuda_v3 --dtype float32 --constraint knapsack \
    --batch 8 --n 100 --capacity 275 --no-profiler

echo "==> Nsight Compute profiling"
uv run python scripts/profile_kernels.py "$@"
