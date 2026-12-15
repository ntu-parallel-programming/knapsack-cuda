# knapsack-cuda

GPU implementations and benchmarks of the differentiable Knapsack and Top-k operators of
*Differentiable Knapsack and Top-k Operators via Dynamic Programming* (Vivier-Ardisson, Sander,
Parmentier and Blondel, arXiv:2601.21775, [`docs/2601.21775v2.pdf`](docs/2601.21775v2.pdf)).
The paper's official implementation ([google-deepmind/diff-knapsack](https://github.com/google-deepmind/diff-knapsack))
is CPU-only Numba. This repository contains:

* five successive CUDA implementations of the smoothed dynamic programs, L0 to L4 (`cuda_v1` to
  `cuda_v3`), and a differentiable PyTorch layer built on them,
* CPU and PyTorch baselines, a reproducible benchmark harness, and the measurements used in the
  paper (`results/rtx4090/`),
* an evaluation notebook that turns the measurements into the paper's figures, numbers and tables,
* the paper *Parallelizing Differentiable Knapsack and Top-k Dynamic Programs on GPUs*
  (NTU-PP-MiniConf 2026), with its LaTeX sources in [`docs/paper/`](docs/paper/).

Main results on an RTX 4090 (Section 4 of the paper): every measured single-precision Knapsack
training step with 256 to 4096 instances of at least 100 items runs 64× to 137× faster than the
fastest run of a tuned CPU implementation at several thread counts, and the median speedup for one
or eight instances with capacities from 10^3 to 10^6 is 48×. At the sizes of the original paper's
Knapsack experiments (32 instances of at most 100 items), the GPU only matches the CPU.

## Hardware and environment

All measurements in `results/rtx4090/` and in the paper come from one workstation:

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 (Ada Lovelace, compute capability 8.9), 128 SMs, 24 GiB |
| CPU | Intel Core Ultra 7 265K, 20 cores (8 performance and 12 efficient cores), 20 threads |
| Memory | 32 GB, of which 28 GB are assigned to WSL2 (27.4 GiB visible to Linux) |
| Operating system | Windows 11 with WSL2, Ubuntu 22.04 (kernel 6.6.87.2-microsoft-standard-WSL2) |
| Driver and CUDA | NVIDIA driver 591.86, CUDA Toolkit 12.6 (nvcc V12.6.85), g++ 11.4.0 |
| Python packages | Python 3.12.16, PyTorch 2.14.1 (cu126 build), NumPy 2.5.5, Numba 0.68.1 (OpenMP threading layer) |
| Profiler | Nsight Compute 2024.3.2 |

The GPU clocks were not locked. `results/rtx4090/env.json` records the hardware and package
versions together with the git commit and options of every run, and `results/rtx4090/profile_env.json`
those of the profiling run. The kernels were developed and tested only on this GPU (sm_89).
Reproducing the measurements needs an NVIDIA GPU with cooperative launch support (for `cuda_v3`), a
CUDA Toolkit whose major version matches the PyTorch build, Python 3.12 or 3.13 and
[uv](https://docs.astral.sh/uv/). Without a GPU, the tests run the kernels on a CPU emulator.

## Reproducing the paper

The measurements are committed, so the paper can be rebuilt from them without a GPU:

```bash
uv sync --extra cpu
uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output-dir /tmp --output evaluation-executed.ipynb
cd docs/paper && make
```

The notebook reads `results/rtx4090/` and writes the paper's figures, numbers and tables to
`docs/paper/figures/` and `docs/paper/generated/`. Building the PDF needs TeX Live 2023 or later
(see [`docs/paper/README.md`](docs/paper/README.md)).

To measure everything again on a GPU machine, follow [Setup](#setup-on-the-rtx-4090-machine-windows--wsl2)
and then run, in this order:

| Step | Command | Time on the RTX 4090 | Output in `results/<device-tag>/` |
|---|---|---|---|
| 1. GPU smoke check | `bash scripts/gpu_smoke.sh` | about ten minutes | nothing (the quick suite goes to the ignored `results/_smoke/`) |
| 2. Main suites | `bash scripts/run_benchmarks.sh` | several hours | `suite_a.csv`, `suite_b.csv`, `cpu_scaling.csv`, `ablation.csv`, `env.json` |
| 3. Follow-up experiments | `bash scripts/run_followup.sh` | about two hours | `followup.csv`, `latency.json` |
| 4. Hardware counters | `bash scripts/run_profiling.sh` | about half an hour | `profile.csv`, `profile_env.json` |

Step 4 reuses the launches tuned in step 2, so it comes after it. Then run the notebook with
`KNAPSACK_PAPER_TAG=<device-tag>` to build the paper's figures, numbers and tables from the new
directory. Each step is described in detail below.

## Repository layout

```
src/knapsack_cuda/
  reference/diff_knapsack.py   official implementation, vendored unmodified (oracle)
  problems.py                  instance generators (paper Section E.1 protocol)
  backends/                    Backend interface + implementations
    numba_ref.py               official code "as published"
    numba_opt.py               fixed CPU baseline (headline denominator)
    torch_naive.py             PyTorch eager framework baseline (CPU / CUDA) and its CUDA-graph variant
    cuda_v1.py                 our first CUDA kernels (and their CPU emulation for tests)
    cuda_v2.py                 the optimisation ladder cuda_v2_rows, cuda_v2_fused, cuda_v2
    cuda_v3.py                 cuda_v3: several blocks per instance (cooperative launch)
    _tuning.py                 launch-configuration autotuner of cuda_v2 and cuda_v3
  csrc/                        CUDA / C++ sources of the kernels (shared kernel bodies)
  layers.py                    differentiable layer (torch.autograd.Function)
  bench/                       timing, guards, suites, runner, CLI
  analysis/                    loading results and drawing figures
scripts/gpu_smoke.sh           short GPU check before the overnight run
scripts/check_kernels_sanitizer.py  runs every cuda_v2 and cuda_v3 kernel once (for compute-sanitizer)
scripts/run_benchmarks.sh      one-command benchmark run
scripts/run_benchmarks.py      benchmark CLI
scripts/run_profiling.sh       one-command Nsight Compute profile of the CUDA ladder
scripts/run_followup.sh        follow-up experiments (more CPU thread counts, CUDA graph PyTorch, fixed launch rule)
scripts/measure_latency.py     GPU launch and synchronization latency
scripts/profile_kernels.py     profiling CLI
notebooks/evaluation.ipynb     figures from results/, and the paper's figures, numbers and tables
docs/paper/                    the paper (LaTeX sources, generated figures and tables, compiled PDF)
docs/2601.21775v2.pdf          the original paper of the operators (for reference)
docs/final_project.pdf         the course's project description (for reference)
docs/paper_template.zip        the course's paper template (for reference)
results/<device-tag>/          committed benchmark results (one directory per machine, rtx4090 for the paper)
tests/                         correctness tests (pytest)
LICENSE                        Apache License 2.0
```

## Baselines

| Backend | What it is | Precision | Parallelism |
|---|---|---|---|
| `numba_ref` | The official `diff_knapsack.py`, called unchanged ("as published"). | FP64 | Numba `prange`, batch only (nested `prange` loops are serialised by Numba) |
| `numba_opt` | Same recursions and `-inf` semantics, with integer instead of string dispatch. **Headline CPU baseline** at all threads. | FP32 / FP64 | Over the batch, or over capacities within each DP row. For batches smaller than the thread count, both strategies are timed once per shape on a 16-row probe before any measurement, and the faster one is used (recorded in `backend_config`) |
| `torch_naive` | PyTorch eager: batched tensor ops per DP row, Python loop over items. | FP32 / FP64 | Vectorised over (batch, capacity), with O(n) kernel launches |
| `torch_graph` | The `torch_naive` step captured once per shape in a CUDA graph and replayed (follow-up run). | FP32 / FP64 | Same kernels as `torch_naive`, without the Python loop and the launch overhead |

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

### Optimisation ladder (`cuda_v2`)

The optimised kernels are a ladder of backends. Each level adds one optimisation to the previous
one, so the `ablation` suite can attribute the speedup and the memory saving to each step:

| Level | Backend | Adds | Tables kept (value, layer, vjp) |
|---|---|---|---|
| L0 | `cuda_v1` | baseline kernels described above | 2, 3, 5 |
| L1 | `cuda_v2_rows` | the DP row recurrences run on two row buffers per instance in shared memory, so the V table is gone | 1, 2, 4 |
| L2 | `cuda_v2_fused` | the row sums of `y` and of the VJP are fused into the sweeps, and the VJP recomputes E on the fly, so only Q and V-dot are stored | 1, 1, 2 |
| L3 | `cuda_v2` | narrow rows run as one warp per instance (several instances per block), and the launch configuration is autotuned per shape | 1, 1, 2 |
| L4 | `cuda_v3` | when there are few instances with wide rows, one instance runs on several blocks (one cooperative launch per sweep, `grid.sync()` between rows) | 1, 1, 2 |

"Tables kept" counts the (B, n+1, C+1) tables resident while an op runs, which is what the
memory guard uses, so `cuda_v2` reaches configurations that `cuda_v1` cannot (e.g. B = 1024,
n = 1000 in FP32). Rows that do not fit in shared memory (the opt-in limit is 99 KB per block on
sm_89) fall back to two or four rows of global scratch per instance. That keeps the table savings
but not the speed of shared memory. Sampling (Algorithm 3) uses the `cuda_v1` kernel at every level.

### Several blocks per instance (`cuda_v3`)

With B = 1 or 8 (suite B), one block per instance uses only 1 to 8 of the GPU's SMs. `cuda_v3`
lets one instance span `tiles` blocks. Each sweep of the DP is one cooperative launch, and the
blocks meet at `grid.sync()` after every row (the row recurrence reads columns `c - w` that
belong to other blocks). The rows then live in global memory. Row sums (`y` and the VJP output)
are reduced per block and then added up in a fixed order by a small kernel, so results are
bitwise reproducible, with no atomics. A cooperative launch only works if all its blocks are
resident at once, so the number of blocks is checked against the occupancy-based capacity
before every launch, and an oversize request raises instead of hanging. Without cooperative
launch support `cuda_v3` runs exactly like `cuda_v2`.

`cuda_v3` starts from the decision `cuda_v2` makes for the same shape and switches to a grid
launch (e.g. `grid16x1024` in `backend_config`) only when it is at least 10% faster on the probe,
so it never runs a different launch than `cuda_v2` where several blocks do not help.

`cuda_v2` chooses, per shape (batch size and row width), between warp groups and block groups of
64 to 1024 threads. Before a configuration is measured, each candidate is timed on a probe with
the same batch and width but only enough rows to overflow the L2 cache a few times, and the fastest
is used. The choice is recorded in `backend_config` (e.g. `warp32 groups=4 rows=shared`).
`launch="warp32"` or `launch="block256"` forces a configuration, and `launch="heuristic"` uses a
fixed rule: warp groups for rows of up to 128 columns, otherwise one block per instance.

The extension is compiled on first use with `torch.utils.cpp_extension` (cached in
`~/.cache/torch_extensions`). It needs `nvcc` from a CUDA Toolkit whose major version matches
PyTorch's CUDA (see Setup) and `ninja` (installed by `uv sync`). The architecture of the current
GPU is detected automatically. Set `TORCH_CUDA_ARCH_LIST="8.9"` to force sm_89.

For use in a model:

```python
from knapsack_cuda.layers import knapsack_layer

y = knapsack_layer(theta, weights, capacity, gamma=1.0, regularizer="tsallis")  # (B, n), differentiable
```

On CUDA tensors this runs `cuda_v3` with its fixed launch rule (several blocks per instance for
rows of at least 8192 columns when at least two blocks per instance fit, otherwise the `cuda_v2`
rule), so results are reproducible from run to run and no tuning happens inside a training step.
On CPU tensors it runs `torch_naive`. To autotune instead, pass
`backend=get_backend("cuda_v3", device="cuda", dtype="float32", launch="auto")`.

### Verification without a GPU

The kernel bodies (`csrc/dp_bodies.h`, `csrc/dp_bodies_v2.h`) are written once against a small
block or group context, and the same source also runs on the CPU: the emulator executes every
block with several OS threads and a barrier that reports divergent `__syncthreads()` instead of
hanging. The test suite runs every backend test on this emulation (`cuda_v1_emu`, `cuda_v2_rows_emu`,
`cuda_v2_fused_emu`, `cuda_v2_emu`) and compiles all kernels and the extension sources with `nvcc`
for sm_89 when `nvcc` is installed.

For the v2 kernels the emulator also runs the threads of a group one at a time between barriers,
in forward or reverse order, and fills every row buffer with NaN before a launch. A missing barrier
then lets one thread read a row its neighbours have not written yet, which gives a wrong result on
every run instead of a rare race. The rules that choose shared or global rows and the number of
instances per block are a torch-free header (`csrc/dp_launch.h`) tested on the CPU. What only a GPU
can show (real launches, timing, memory, device numerics) is covered by `scripts/gpu_smoke.sh` and
the CUDA tests.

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

First, on a new machine or after pulling new kernels, run the GPU smoke check (about ten minutes):

```bash
bash scripts/gpu_smoke.sh
```

It builds the CUDA extension, runs every GPU test, prints whether cooperative launch is available
(needed by `cuda_v3`, otherwise it warns and `cuda_v3` runs as `cuda_v2`), checks every `cuda_v2`
and `cuda_v3` kernel with `compute-sanitizer` (memcheck, racecheck and synccheck, if the tool is
installed with the CUDA Toolkit), runs the quick suite on the GPU (results in the ignored `results/_smoke/`) and ends
with a summary. If it reports a failure, paste the whole output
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
(`a`, `b`, `cpu_scaling`, `ablation`). The baselines and our CUDA kernels run in two separate processes, so a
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
| `ablation` | Contribution of each CUDA optimisation | All levels from `cuda_v1` to `cuda_v3`, FP32 and FP64, Shannon only, ops `value`, `layer`, `vjp` and `step`, on knapsack (B, n) = (256, 100), (1024, 250), (32, 1000), top-k (4096, 100), (256, 1000), knapsack B = 8, n = 100, C = 30000 (rows too wide for shared memory) and knapsack B = 1, n = 100, C = 100000 (where several blocks per instance matter most). Runs only on a GPU. |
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
  `numba_opt`, choosing its parallel strategy, for `cuda_v2` and `cuda_v3`, tuning their launch configurations). One untimed warmup call per configuration then
  absorbs Numba JIT compilation and CUDA context start-up. Its overhead is reported separately as
  `compile_ms`.
* Each configuration gets at least 5 timed calls and 0.5 s in total, and at most 100 calls. Once a call exceeds 10 s, 3 calls are taken.
  CUDA calls are timed with CUDA events around a synchronised call, CPU calls with `perf_counter_ns`.
  The GPU clocks are not locked.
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

`suite_a.csv`, `suite_b.csv`, `cpu_scaling.csv`, `ablation.csv` (and `quick.csv`) hold one row per
measured case:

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
| `backend_config` | backend-specific configuration used, e.g. the `numba_opt` parallel strategy or the `cuda_v2` launch (`block256 rows=shared`) |
| `run_id` | which entry of `env.json`'s `runs` produced the row |

## Profiling the kernels

`bash scripts/run_profiling.sh` collects hardware counters with Nsight Compute (`ncu`) for one
`step` (value, layer and VJP kernels) of every `ablation` shape, every ladder level (`cuda_v1` to
`cuda_v3`) and both precisions: 70 configurations in about half an hour. Each configuration runs in
its own `ncu` process. The backend, problem and cotangent are prepared exactly as in the benchmark,
and only the kernels of one `step` are profiled (`--profile-from-start off` with
`cudaProfilerStart/Stop`). `cuda_v2` and `cuda_v3` do not tune again: they run the launch
configuration of each kernel family that the `ablation` suite tuned and timed (read from
`results/<device-tag>/ablation.csv`), so the profile describes the kernels that were measured
(`--tune` tunes instead).

The counters are: kernel time, DRAM bytes read and written, DRAM and SM throughput as a percentage of
peak, achieved occupancy, L2 hit rate and L2 sectors, and the launch configuration (grid, block,
registers, shared memory). Two `ncu` defaults shape what they mean:

* The clocks are locked to the base clocks, not the boost clocks of the benchmark, so kernel times are
  longer than the measured ones (`--clock-control none` keeps the boost clocks, for systems where
  locking fails).
* The caches are flushed before every replay pass, so each kernel starts with a cold L2. In the
  benchmark's `step`, layer and VJP can find part of the Q table still in the 72 MB L2 when it fits
  (the smaller ablation shapes), so their DRAM reads and L2 hit rate in the profile are an upper and
  a lower bound for those shapes.

Prerequisites:

* `ncu` ships with the CUDA Toolkit (`cuda-toolkit-12-6` installs it). The script looks on `PATH`,
  in `$CUDA_HOME/bin`, `/usr/local/cuda/bin`, `$CUDA_HOME/nsight-compute-*` and
  `/opt/nvidia/nsight-compute/*`, or takes `--ncu PATH`.
* Under WSL2, profiling needs Windows 11 and an NVIDIA driver of version 525 or later, and the
  counters must be enabled on Windows (they are restricted to administrators by default): NVIDIA
  Control Panel, *Desktop > Enable Developer Settings*, then *Developer > Manage GPU Performance
  Counters > Allow access to the GPU performance counters to all users*. Without it the run stops at
  once with `ERR_NVGPUCTRPERM` and prints these instructions.

```bash
bash scripts/run_profiling.sh             # all configurations
bash scripts/run_profiling.sh --resume    # keep the finished configurations, retry failed ones
```

The script first runs one small step without the profiler, so a broken environment fails within
seconds. If the first configuration fails under `ncu`, the run stops there with the message. Later
failures are recorded and the run continues. A configuration counts as failed if `ncu` reports an
error, the launches differ from the benchmark's, or a kernel family is missing from the report.

`results/<device-tag>/profile.csv` holds one row per profiled kernel launch: the configuration
(`backend, dtype, constraint, batch, n, capacity`), `status` and `error`, the launch of each kernel
family (`backend_config`) and where it came from (`launch_source`: `benchmark`, `tuned`, or `fixed`
for the levels without tuning), the kernel name, and one column per metric (`gpu__time_duration.sum`
in ns, `dram__bytes_read.sum` in bytes, and so on). A failed configuration is one row with
`status=error`. The file is rewritten atomically after every configuration. `profile_env.json`
records the `ncu` version, GPU, driver, git commit and options of every run.
`knapsack_cuda.analysis.load.profile_summary` adds up the kernels of each configuration (time, DRAM
traffic, achieved bandwidth) and averages the percentages (weighted by kernel time, the L2 hit rate by
L2 sectors).

## Follow-up experiments

`bash scripts/run_followup.sh` (about two hours) adds measurements that answer questions about the main
suites, on the `step` of every configuration of suites A and B:

* `numba_opt` with more thread counts: FP32 with 1, 8 and 12 threads, FP64 with 8 and 12 threads (the
  main suites have FP64 with 1 and all threads and FP32 with all threads),
* `torch_graph`: the PyTorch baseline with each `step` captured once into a CUDA graph and replayed,
  which removes the CPU cost of its per-row kernel launches. Its `compile_ms` includes the eager warm-up,
  the capture and the instantiation of the graph,
* `cuda_v2_heuristic` and `cuda_v3_heuristic`: `cuda_v2` and `cuda_v3` with the fixed launch rule that
  `knapsack_layer` uses, instead of the launches tuned per shape.

The rows go to `results/<device-tag>/followup.csv`, with the suite column `followup_a` or `followup_b` and
otherwise the same cases (and seeds) as suites A and B. `load_results` adds a `base_suite` column (`a` or
`b`) to join them. The script runs the test suite first and resumes an interrupted run. It ends with
`scripts/measure_latency.py`, which writes to `results/<device-tag>/latency.json` (microseconds):

| Key | Meaning |
|---|---|
| `sync_us` | `torch.cuda.synchronize()` with nothing queued (host clock) |
| `launch_sync_us` | one tiny PyTorch op followed by a synchronization (host clock) |
| `issue_us` | host time to issue one tiny PyTorch op (dispatcher and kernel launch) |
| `kernel_us` | device time per tiny kernel when the kernels are already queued (CUDA events) |
| `graph_kernel_us` | the same, when the kernels are replayed from a CUDA graph |

The profiling (`scripts/run_profiling.sh`) also collects the FP64 and FMA pipe utilization
(`sm__pipe_fp64_cycles_active`, `sm__pipe_fma_cycles_active`). The FMA pipe also executes integer
multiply-adds such as index arithmetic, so read it with care for FP64 kernels. A profiling run rewrites
`profile.csv` as it goes, so if a run is aborted, restore the committed profile with
`git checkout results/<device-tag>/profile.csv`.

## Evaluation notebook

```bash
uv run jupyter lab notebooks/evaluation.ipynb
```

The notebook reads every `results/*/` directory and draws the figures with English labels in
Times New Roman. It also saves each figure as PDF and PNG under `notebooks/figures/<device-tag>/`.
The ablation section shows, for each shape of the `ablation` suite, the speedup of every
`cuda_v2` level over `cuda_v1` and its measured peak GPU memory relative to `cuda_v1`.
Its last section writes the figures (`docs/paper/figures/`), the measured numbers and the results
tables (`docs/paper/generated/`) of the paper, see `docs/paper/README.md`. Set `KNAPSACK_RESULTS_DIR` to
read results from elsewhere. To execute it headless:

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

## Future work

Left out on purpose to keep the kernels verifiable before the deadline: pipelining the
multi-block sweeps with per-block flags instead of a grid-wide barrier, CUDA graphs for the
small-problem launch overhead, a compile-time choice of shared or global rows (so the compiler
can emit shared-memory loads and stores), faster sampling (Algorithm 3), and sub-warp groups for
very narrow Top-k rows. The paper also lists what was not measured: the time of the launch tuning,
and the effect of the layer on end-to-end training.

## License and attribution

Copyright 2026 the knapsack-cuda authors. The code in this repository is licensed under the Apache
License 2.0 (see [`LICENSE`](LICENSE)), except for the following files, which keep their own terms:

* `src/knapsack_cuda/reference/diff_knapsack.py` is Copyright 2026 Google LLC and is distributed
  under the Apache License 2.0 (see `src/knapsack_cuda/reference/LICENSE` and its README for the
  upstream commit and checksum).
* `docs/paper/acmart.cls` and `docs/paper/ACM-Reference-Format.bst` belong to the ACM `acmart`
  class and are distributed under the LaTeX Project Public License 1.3c
  (`docs/paper/LICENSE-acmart.txt`).
* `docs/2601.21775v2.pdf` is the original paper by Vivier-Ardisson et al. (arXiv:2601.21775), and
  `docs/final_project.pdf` and `docs/paper_template.zip` are the course's project description and
  paper template. They are included for reference, and their copyright remains with their authors.
