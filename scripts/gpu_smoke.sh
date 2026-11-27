#!/usr/bin/env bash
# Short GPU check to run on the RTX 4090 machine before the overnight
# benchmark: builds our CUDA kernels, runs every GPU test, checks the cuda_v2
# kernels with compute-sanitizer (if installed), runs the quick suite on the
# GPU, and prints a summary. If anything fails, paste the whole output
# back so it can be fixed before the long run.
#
#   bash scripts/gpu_smoke.sh
#   TORCH_EXTRA=cu130 bash scripts/gpu_smoke.sh   # CUDA 13 wheels
set -uo pipefail

cd "$(dirname "$0")/.."

TORCH_EXTRA="${TORCH_EXTRA:-cu126}"
status=0

echo "==> uv sync --extra ${TORCH_EXTRA}"
uv sync --extra "${TORCH_EXTRA}" || exit 1

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "error: nvidia-smi not found; this check needs the GPU machine" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -1

echo "==> GPU tests (build of the CUDA extension, every backend on the GPU)"
uv run pytest -m "cuda or nvcc" -q -rfEs || status=1

echo "==> cooperative launch (cuda_v3: several blocks per instance)"
uv run python - <<'PY' || status=1
from knapsack_cuda.backends._cuda_build import load_cuda

capacity = load_cuda().grid_capacity(1024, 8)
print(f"  grid_capacity(1024 threads, FP64) = {capacity} resident blocks")
if capacity == 0:
    print("  WARNING: no cooperative launch on this device, cuda_v3 runs as cuda_v2 (multi-block disabled)")
PY

echo "==> compute-sanitizer on the cuda_v2 and cuda_v3 kernels (memcheck, racecheck, synccheck)"
sanitizer="$(command -v compute-sanitizer || true)"
if [ -z "${sanitizer}" ] && [ -x "${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer" ]; then
    sanitizer="${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer"
fi
if [ -n "${sanitizer}" ]; then
    # Without PyTorch's caching allocator every tensor is its own cudaMalloc block,
    # so memcheck also sees a stray access just past the end of a tensor.
    for tool in memcheck racecheck synccheck; do
        echo "  -> ${tool}"
        PYTORCH_NO_CUDA_MEMORY_CACHING=1 uv run "${sanitizer}" --tool "${tool}" --error-exitcode 1 python scripts/check_kernels_sanitizer.py || status=1
    done
else
    echo "  skipped: compute-sanitizer not found (it ships with the CUDA Toolkit)"
fi

echo "==> quick suite on the GPU (results/_smoke, not committed)"
uv run python scripts/run_benchmarks.py --suite quick --device cuda --tag _smoke || status=1

echo "==> summary"
uv run python - <<'PY' || status=1
import csv
from collections import Counter
from pathlib import Path

path = Path("results/_smoke/quick.csv")
if not path.exists():
    raise SystemExit("no results/_smoke/quick.csv was written")
rows = list(csv.DictReader(path.open(newline="")))
counts = Counter((r["backend"], r["device"], r["dtype"], r["status"]) for r in rows)
for key, count in sorted(counts.items()):
    print("  " + "/".join(key[:3]) + f": {key[3]} x {count}")
bad = [r for r in rows if r["status"] != "ok"]
for r in bad:
    print(f"  NOT OK: {r['backend']}/{r['device']}/{r['dtype']} {r['constraint']} {r['op']} "
          f"B={r['batch']} n={r['n']} -> {r['status']}: {r['error']}")
cuda_rows = [r for r in rows if r["backend"].startswith("cuda_")]
if not cuda_rows:
    raise SystemExit("no cuda_* rows: our CUDA kernels did not run")
if bad:
    raise SystemExit(f"{len(bad)} rows are not ok")
print(f"  all {len(rows)} rows ok")
PY

if [ "${status}" -eq 0 ]; then
    echo "==> GPU smoke check passed: ready for bash scripts/run_benchmarks.sh"
else
    echo "==> GPU smoke check FAILED: paste this output back before the overnight run"
fi
exit "${status}"
