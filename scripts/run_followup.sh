#!/usr/bin/env bash
# Follow-up experiments for the paper (about two hours on the RTX 4090):
#   * Numba-Opt with more thread counts (FP32: 1, 8, 12, FP64: 8, 12),
#   * the PyTorch baseline replayed as a CUDA graph (torch_graph),
#   * cuda_v2 and cuda_v3 with the fixed launch rule of knapsack_layer (launch="heuristic"),
# all on the step of suites A and B, written to results/<tag>/followup.csv, then the GPU launch latency
# (results/<tag>/latency.json). Rerunning resumes where the previous run stopped.
# Extra arguments go to scripts/run_benchmarks.py.
set -euo pipefail

cd "$(dirname "$0")/.."

TORCH_EXTRA="${TORCH_EXTRA:-cu126}"
echo "==> uv sync --extra ${TORCH_EXTRA}"
uv sync --extra "${TORCH_EXTRA}"

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "==> nvidia-smi"
    nvidia-smi
fi

echo "==> correctness gate: pytest"
uv run pytest -q

echo "==> follow-up suite"
uv run python scripts/run_benchmarks.py --suite followup --resume "$@"

echo "==> GPU launch latency"
uv run python scripts/measure_latency.py

echo "==> summary"
uv run python - <<'PY'
import csv
from collections import Counter
from pathlib import Path

for path in sorted(Path("results").glob("*/followup.csv")):
    rows = list(csv.DictReader(path.open(newline="")))
    counts = Counter((r["backend"], r["dtype"], r["threads"] or "-", r["status"]) for r in rows)
    print(path)
    for key, count in sorted(counts.items()):
        print("  " + " ".join(key), count)
PY
