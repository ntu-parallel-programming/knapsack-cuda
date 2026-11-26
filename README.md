# knapsack-cuda

Parallel implementations and benchmarks of the differentiable Knapsack and Top-k
operators of *Differentiable Knapsack and Top-k Operators via Dynamic Programming*
(Vivier-Ardisson, Sander, Parmentier and Blondel, arXiv:2601.21775,
[`docs/2601.21775v2.pdf`](docs/2601.21775v2.pdf)).
The paper's official implementation ([google-deepmind/diff-knapsack](https://github.com/google-deepmind/diff-knapsack))
is CPU-only Numba. This repository adds reference baselines, a reproducible benchmark
harness and an evaluation notebook. Custom CUDA kernels come next and plug into the
same harness.

## Repository layout

```
src/knapsack_cuda/
  reference/diff_knapsack.py   official implementation, vendored unmodified (oracle)
  problems.py                  instance generators (paper Section E.1 protocol)
  backends/                    Backend interface + implementations
    numba_ref.py               official code "as published"
    numba_opt.py               fixed CPU baseline (headline denominator)
    torch_naive.py             PyTorch eager framework baseline (CPU / CUDA)
    cuda_v1.py                 our CUDA kernels (and their CPU emulation for tests)
  csrc/                        CUDA / C++ sources of the kernels (shared kernel bodies)
  layers.py                    differentiable layer (torch.autograd.Function)
  bench/                       timing, guards, suites, runner, CLI
  analysis/                    loading results and drawing figures
scripts/gpu_smoke.sh           five-minute GPU check before the overnight run
scripts/run_benchmarks.sh      one-command benchmark run
scripts/run_benchmarks.py      benchmark CLI
notebooks/evaluation.ipynb     figures from results/
results/<device-tag>/          committed benchmark results (one directory per machine)
tests/                         correctness tests (pytest)
```

## Baselines

| Backend | What it is | Precision | Parallelism |
|---|---|---|---|
| `numba_ref` | The official `diff_knapsack.py`, called unchanged ("as published"). | FP64 | Numba `prange`, batch only (nested `prange` loops are serialised by Numba) |
| `numba_opt` | Same recursions and `-inf` semantics, with integer instead of string dispatch. **Headline CPU baseline** at all threads. | FP32 / FP64 | Over the batch, or over capacities within each DP row. For batches smaller than the thread count, both strategies are timed once per shape on a 16-row probe before any measurement, and the faster one is used (recorded in `backend_config`) |
| `torch_naive` | PyTorch eager: batched tensor ops per DP row, Python loop over items. | FP32 / FP64 | Vectorised over (batch, capacity), with O(n) kernel launches |

Why `numba_opt` exists: the official helpers compare string arguments
(`regularizer == "shannon"`) once per DP cell. Under `parallel=True` the threads then
contend and the multi-threaded code becomes *slower* than single-threaded (knapsack,
Shannon, B = 64, n = 100, `step`: 228 ms with 1 thread vs 982 ms with 4 threads). With
integer dispatch the same algorithm takes 71 ms and 21 ms. Using the official code as the
denominator would inflate every speedup, so `numba_opt` is the headline baseline and
`numba_ref` is kept as the oracle and an "as published" reference point.

All backends are tested against the official code, which is in turn tested against
brute-force enumeration (`tests/`).

## Our CUDA kernels

`cuda_v1` is the first version of our own kernels for Algorithms 1 to 4:

* one thread block per batch instance, threads striding over the capacity dimension and one
  `__syncthreads()` per DP row, so the whole DP of an algorithm is a single kernel launch instead of
  O(n) framework kernels,
* all DP tables in global memory (64-bit offsets), FP32 and FP64,
* the row sums of Algorithm 2 and of the VJP as block reductions, and one thread per sample for
  Algorithm 3.

Later versions (shared-memory rows, fewer tables, fusion, multi-block instances) are added as
further backends (`cuda_v2`, ...), so the notebook shows each optimisation step.

The extension is compiled on first use with `torch.utils.cpp_extension` (cached in
`~/.cache/torch_extensions`). It needs `nvcc` from a CUDA Toolkit whose major version matches
PyTorch's CUDA (see Setup) and `ninja` (installed by `uv sync`). The architecture of the current
GPU is detected automatically. Set `TORCH_CUDA_ARCH_LIST="8.9"` to force sm_89.

For use in a model:

```python
from knapsack_cuda.layers import knapsack_layer

y = knapsack_layer(theta, weights, capacity, gamma=1.0, regularizer="tsallis")  # (B, n), differentiable
```

On CUDA tensors this runs `cuda_v1`, on CPU tensors `torch_naive`.

### Verification without a GPU

The kernel bodies (`csrc/dp_bodies.h`) are written once against a small block context, and the
same source also runs on the CPU: the emulator executes every block with several OS threads and
a barrier that reports divergent `__syncthreads()` instead of hanging. The test suite runs every
backend test on this emulation (`cuda_v1_emu`) and compiles all kernels and the extension sources
with `nvcc` for sm_89 when `nvcc` is installed. What only a GPU can show (real launches, timing,
memory, device numerics) is covered by `scripts/gpu_smoke.sh` and the CUDA tests.

## Setup on the RTX 4090 machine (Windows + WSL2)

1. Install the latest NVIDIA **Windows** driver. Do not install a Linux display driver inside WSL.
   WSL2 exposes the Windows driver, so `nvidia-smi` works inside WSL.
2. In Ubuntu (WSL2), install the CUDA Toolkit from NVIDIA's **WSL-Ubuntu** repository.
   Its major version must match the PyTorch extra:
   12.x for `cu126` (default), or 13.x for `cu130` (requires driver >= 580).
   The toolkit (`nvcc`) is needed to build our CUDA kernels. The baselines only need the driver.
3. In the NVIDIA Control Panel on Windows, set *Manage 3D settings > CUDA - Sysmem Fallback Policy*
   to *Prefer No Sysmem Fallback*. Otherwise the driver may silently move GPU allocations to host
   memory when the GPU is full, which produces very slow timings instead of an out-of-memory error.
   The runner also marks rows whose peak GPU memory exceeds the device memory as `oom`.
   GPU work in WSL2 goes through the Windows display driver. If a long single kernel fails with
   "the launch timed out and was terminated", raise the Windows TDR delay (registry value `TdrDelay`
   under `HKLM\System\CurrentControlSet\Control\GraphicsDrivers`, e.g. 60 seconds) and reboot.
   `scripts/gpu_smoke.sh` includes a multi-second FP64 launch to reveal this early.
4. Give WSL2 enough memory. By default it gets 50% of host RAM (16 GB of 32 GB). Create
   `%UserProfile%\.wslconfig` on Windows:
   ```ini
   [wsl2]
   memory=28GB
   ```
   then run `wsl --shutdown` from PowerShell. The memory guard reads `MemAvailable` inside WSL.
5. Optional, for Times New Roman in figures (otherwise the Times-like STIX font is used):
   ```bash
   sudo apt install ttf-mscorefonts-installer && rm -rf ~/.cache/matplotlib
   ```
6. Install [uv](https://docs.astral.sh/uv/) and the environment:
   ```bash
   uv sync --extra cu126
   ```
   Extras `cpu`, `cu126` and `cu130` select the PyTorch 2.14.1 build and are mutually exclusive.

Work inside the WSL file system (e.g. `~/knapsack-cuda`), not under `/mnt/c`, for file-system speed.

## Running the benchmarks

First, on a new machine or after pulling new kernels, run the GPU smoke check (about five minutes):

```bash
bash scripts/gpu_smoke.sh
```

It builds the CUDA extension, runs every GPU test and the quick suite on the GPU (results in the
ignored `results/_smoke/`) and ends with a summary. If it reports a failure, paste the whole output
back before starting the long run. Things only this check can verify: the extension builds with
your toolkit, the kernels launch (including 1024-thread blocks, threads handling several columns
and a multi-second FP64 launch), their results match the reference on the device, CUDA timing and
peak memory are recorded, and no kernel faults.

Then the full run:

```bash
bash scripts/run_benchmarks.sh
```

This syncs the environment (`TORCH_EXTRA`, default `cu126`), prints `nvidia-smi`, runs the
whole test suite as a correctness gate (including the CUDA tests) and then runs all suites
(`a`, `b`, `cpu_scaling`). The baselines and our CUDA kernels run in two separate processes, so a
crash in our kernels cannot affect the baseline rows (`--single-process` turns this off). If a
kernel fault breaks the CUDA context, the failing configuration is recorded as `error` and the CUDA
process is restarted with `--resume`, so the remaining configurations still run. The restarted
process records the ops that depend on the failing one and the larger sizes of its series as
`skipped_fault` instead of running them again. There is no overall time limit. Expect several hours, so an
overnight run is the intended use. Results go to `results/<device-tag>/` (e.g.
`results/rtx4090/`). Commit that directory afterwards.

Run it on an otherwise idle machine. Other CPU-heavy processes (including a second benchmark
or test run) distort the multi-threaded CPU timings considerably. For an overnight run, start it
inside `tmux` (or with `nohup`), and disable sleep and automatic update restarts on Windows.
If `nvidia-smi` is available but PyTorch cannot use CUDA, the script stops immediately instead of
silently benchmarking the CPU (unless only CPU backends are selected with `--backends`).

Useful variants (arguments are forwarded to `scripts/run_benchmarks.py`):

```bash
bash scripts/run_benchmarks.sh --suite quick          # about a minute, smoke test
bash scripts/run_benchmarks.sh --suite a --resume     # continue an interrupted run
bash scripts/run_benchmarks.sh --resume --retry error,unavailable  # also re-run failed rows
bash scripts/run_benchmarks.sh --backends torch_naive # re-run one backend, keep the others' rows
TORCH_EXTRA=cu130 bash scripts/run_benchmarks.sh      # CUDA 13 wheels
uv run python scripts/run_benchmarks.py --help        # all options, without the sync/test gate
```

`--resume` keeps existing rows and runs only missing ones, also after a crash that left a
truncated CSV record. With `--retry STATUS,...` (together with `--resume` or `--backends`) it also
re-runs rows with those statuses (after fixing a kernel fault, `--retry error,skipped_fault` re-runs
the faulting rows and everything skipped because of them). Results files are only rewritten when rows are dropped, and then
atomically, so an interrupted restart cannot lose them.
`--backends NAME,...` without `--resume` replaces only the rows of those backends and keeps
every other backend's rows, so new backends (e.g. the CUDA extension) are added to an existing
results directory without re-running the baselines.

### Suites

| Suite | Purpose | Grid |
|---|---|---|
| `a` | Training regime (main story) | Knapsack and top-k, regularizers Shannon, Gini and Tsallis, B in {1, 32, 256, 1024, 4096}, n in {10, 25, 50, 100, 250, 500, 1000}. C = floor(2.75 n) for knapsack and k = 10% of n (rounded half up) for top-k. The official `numba_ref` runs on B <= 256 and n <= 250 only. |
| `b` | Scalability in the capacity | Knapsack with all regularizers, B in {1, 8}, n in {100, 1000}, C from 1e3 to 1e6. Weights are uniform on {1, ..., 4C/n}. |
| `cpu_scaling` | CPU strong/weak scaling | `numba_opt` (and `numba_ref`) `step` with 1, 2, 4, 8, 12, 16 and 20 threads (capped at the machine). Strong scaling uses B = 256, n = 100 and B = 1, n = 1000, C = 1e5. Weak scaling uses B = 32 x threads. |
| `quick` | Smoke test | B in {1, 32}, n in {10, 50}, Shannon only. |

Operations timed per configuration: `value` (Algorithm 1), `layer` (Algorithm 2), `sample`
(Algorithm 3, 1 and 16 samples), `vjp` (Algorithm 4) and `step` (Algorithms 1 + 2 + 4: one
hidden-layer forward and backward pass). gamma = 5 throughout (the paper's value).

### Methodology

* Inputs, and the upstream DP state an op needs, are prepared before timing. Each op is timed in
  isolation on device-resident data. Host-device transfers are excluded for every backend.
  Allocation of the DP tables inside an op is included, as in the official implementation.
* Configurations run from small to large, with all implementations of one problem back to back, so
  slow drift (thermals, background load) affects every implementation alike.
* Before a configuration is measured, each backend gets an untimed per-shape preparation (for
  `numba_opt`, choosing its parallel strategy). One untimed warmup call per configuration then
  absorbs Numba JIT compilation and CUDA context start-up. Its overhead is reported separately as
  `compile_ms`.
* Each configuration gets at least 5 timed calls and 0.5 s in total, and at most 100 calls. Once a call exceeds 10 s, 3 calls are taken.
  CUDA calls are timed with CUDA events around a synchronised call, CPU calls with `perf_counter_ns`.
* Guards keep a run bounded: configurations whose estimated memory (DP tables plus a measured
  per-backend headroom) exceeds 80% of free memory are
  recorded as `oom_predicted`. A call over `--max-call-seconds` (60 s) is recorded as
  `timeout_single` and larger configurations of that series as `skipped_time`. After a kernel
  fault, the ops that depend on the failing one and larger configurations of its series are
  recorded as `skipped_fault`.
* Each row records the max absolute error of the op's output against `numba_opt` FP64
  (`max_abs_err_*`, empty when the reference would be too large).
* Speedups are computed only on configurations that both implementations measured. Nothing is
  extrapolated.

### Results format

`results/<device-tag>/env.json` holds the hardware and software description (GPU, driver, CUDA,
CPU model and cores, P-core count of known hybrid CPUs, RAM, WSL flag, package versions, Numba
threads and threading layer) and a
`runs` list with the git commit and options of every run that wrote to the directory. No hostname
is stored.

`suite_a.csv`, `suite_b.csv`, `cpu_scaling.csv` (and `quick.csv`) hold one row per measured case:

| Column | Meaning |
|---|---|
| `suite, backend, device, dtype, threads` | what ran (`threads` empty for GPU backends) |
| `constraint, regularizer, op, batch, n, capacity, num_samples, gamma, seed` | the case |
| `status` | `ok`, `timeout_single`, `skipped_time`, `oom_predicted`, `oom`, `unavailable`, `error` or `skipped_fault` (details in `error`) |
| `repeats, median_ms, p10_ms, p90_ms, mean_ms, std_ms` | timing statistics over the timed calls |
| `compile_ms` | first-call overhead (JIT / warmup) |
| `est_table_bytes` | estimated peak memory of the op (backend-specific model, checked against measurements in `tests/test_memory_model.py`) |
| `peak_mem_bytes` | measured peak CUDA memory (GPU backends only) |
| `max_abs_err_value, max_abs_err_y, max_abs_err_vjp` | error against the FP64 reference |
| `backend_config` | backend-specific configuration used, e.g. the `numba_opt` parallel strategy |
| `run_id` | which entry of `env.json`'s `runs` produced the row |

## Evaluation notebook

```bash
uv run jupyter lab notebooks/evaluation.ipynb
```

The notebook reads every `results/*/` directory and draws the figures with English labels in
Times New Roman. It also saves each figure as PDF and PNG under `notebooks/figures/<device-tag>/`.
Set `KNAPSACK_RESULTS_DIR` to read results from elsewhere. To execute it headless:

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output evaluation.ipynb
```

## Tests

```bash
uv run pytest
```

CUDA tests are marked `cuda` and are skipped automatically without a GPU. The `nvcc` compile checks
are skipped when `nvcc` is not installed. Set `CUDAHOSTCXX` if your `nvcc` needs an older host
compiler (e.g. `CUDAHOSTCXX=g++-12` for CUDA 12.0) and `KC_STRICT_WARNINGS=1` to treat kernel
warnings as errors.

## License and attribution

`src/knapsack_cuda/reference/diff_knapsack.py` is Copyright 2026 Google LLC and is distributed
under the Apache License 2.0 (see `src/knapsack_cuda/reference/LICENSE` and its README for the
upstream commit and checksum).
