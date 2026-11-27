"""Our optimised CUDA kernels (v2), one backend per level of the ablation ladder.

Every level builds on the previous one:

* ``cuda_v2_rows`` (L1): the DP row recurrences run on rows kept in shared
  memory (two ping-pong buffers per instance), so the V table is gone.
* ``cuda_v2_fused`` (L2): the row reductions (``y`` and the VJP assembly) are
  fused into the sweeps; the vjp recomputes E on the fly, so only Q and V-dot
  are stored.
* ``cuda_v2`` (L3): warp-per-instance groups for narrow rows and an autotuned
  launch configuration.

Sampling (Algorithm 3) reuses the cuda_v1 kernel at every level. The ``_emu``
variants run the same kernel bodies on the CPU emulator and exist for tests.
"""

from __future__ import annotations

from knapsack_cuda.backends.base import BackendUnavailable, DPState, Inputs, validate
from knapsack_cuda.backends.cuda_v1 import CONSTRAINT_CODES, REGULARIZER_CODES, _ExtensionBackend

EMULATED_SHARED_LIMIT = 101376  # sm_89 opt-in shared memory per block


class _V2Backend(_ExtensionBackend):
    """Common plumbing of the v2 levels (GPU or emulated, depending on ``ext``)."""

    level = 0
    fused = False
    # Peak memory per op in (B, n+1, C+1) tables, plus headroom for scratch rows.
    RESIDENT: dict[str, float] = {}
    HEADROOM = 0.2

    def __init__(
        self,
        device: str,
        dtype: str,
        threads: int | None,
        ext,
        *,
        threads_per_group: int = 0,
        allow_shared_rows: bool = True,
        ext_kwargs: dict | None = None,
    ) -> None:
        super().__init__(device, dtype, threads, ext, threads_per_group)
        self._allow_shared = bool(allow_shared_rows)
        self._ext_kwargs = dict(ext_kwargs or {})

    def resident_tables(self, op: str) -> float:
        return self.RESIDENT[op] + self.HEADROOM

    # -- launch description (recorded as backend_config) -----------------
    SHARED_LIMIT = -1  # -1: the device's opt-in limit (CUDA); the emulator passes its own

    def _plan_warp_width(self, threads: int, warp: bool) -> int:
        return 32

    def _remember(self, family: str, batch: int, width: int, threads: int, warp: bool, tiles: int = 1) -> None:
        self._last_launch = getattr(self, "_last_launch", {})
        self._last_launch[family] = (batch, width, threads, warp, tiles)

    def describe(self, op: str) -> str:
        family = {"value": "value", "layer": "layer", "vjp": "vjp", "step": "vjp"}.get(op)
        last = getattr(self, "_last_launch", {}).get(family)
        if last is None:
            return ""
        batch, width, threads, warp, tiles = last
        if tiles > 1:
            return f"grid{tiles}x{threads} rows=global"
        rows = 4 if (family == "vjp" and self.fused) else 2
        itemsize = 4 if self.dtype == "float32" else 8
        shared_limit = self._ext_kwargs.get("shared_limit", self.SHARED_LIMIT)
        t, groups, in_shared, _, _ = self._ext.launch_plan(
            batch, width, itemsize, rows, threads, warp, self._allow_shared, shared_limit,
            self._plan_warp_width(threads, warp),
        )  # fmt: skip
        kind = f"warp{t} groups={groups}" if warp else f"block{t}"
        return f"{kind} rows={'shared' if in_shared else 'global'}"

    def _launch(self, family: str, inputs: Inputs, regularizer: str, gamma: float) -> tuple[int, bool]:
        """(threads per group, warp groups) for a kernel family; L3 overrides this."""
        return self._tpb, False

    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        threads, warp = self._launch("value", inputs, regularizer, gamma)
        self._remember("value", inputs.theta.shape[0], int(inputs.capacity) + 1, threads, warp)
        v_final, Q = self._ext.value_v2(
            inputs.theta.contiguous(), inputs.weights.contiguous(), int(inputs.capacity), float(gamma),
            CONSTRAINT_CODES[inputs.constraint], REGULARIZER_CODES[regularizer], threads, warp,
            self._allow_shared, **self._ext_kwargs,
        )  # fmt: skip
        return DPState(v_final, None, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        threads, warp = self._launch("layer", state.inputs, state.regularizer, state.gamma)
        self._remember("layer", state.Q.shape[0], state.Q.shape[2], threads, warp)
        y, E = self._ext.layer_v2(
            state.Q, state.inputs.weights.contiguous(), self.fused, threads, warp, self._allow_shared,
            **self._ext_kwargs,
        )  # fmt: skip
        return state.with_layer(y, None if self.fused else E)

    def vjp(self, state: DPState, z):
        if not self.fused and state.E is None:
            raise ValueError(
                "this DPState has no E table (it comes from a fused level); run layer and vjp with the same backend"
            )
        z = z.to(dtype=self._dtype, device=self._device).contiguous()
        E = state.E if not self.fused else state.Q.new_empty(0)
        threads, warp = self._launch("vjp", state.inputs, state.regularizer, state.gamma)
        self._remember("vjp", state.Q.shape[0], state.Q.shape[2], threads, warp)
        return self._ext.vjp_v2(
            state.Q, E, state.inputs.weights.contiguous(), z, float(state.gamma),
            REGULARIZER_CODES[state.regularizer], self.fused, threads, warp, self._allow_shared,
            **self._ext_kwargs,
        )  # fmt: skip


class _RowsLevel:
    level = 1
    fused = False
    RESIDENT = {"value": 1.0, "layer": 2.0, "sample": 1.0, "vjp": 4.0, "step": 4.0}


class _FusedLevel:
    level = 2
    fused = True
    RESIDENT = {"value": 1.0, "layer": 1.0, "sample": 1.0, "vjp": 2.0, "step": 2.0}


def _emulation_kwargs(schedule: str, shared_limit: int) -> dict:
    return {"schedule": schedule, "shared_limit": int(shared_limit)}


class _GpuV2Backend(_V2Backend):
    """A v2 level on the GPU. ``threads_per_block`` overrides the v1 launch rule (0 = automatic)."""

    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "float64",
        threads: int | None = None,
        threads_per_block: int = 0,
        allow_shared_rows: bool = True,
    ) -> None:
        if threads is not None:
            raise BackendUnavailable(f"{self.name} does not take a thread count")
        if device != "cuda":
            raise BackendUnavailable(f"{self.name} runs on CUDA devices only")
        from knapsack_cuda.backends._cuda_build import load_cuda

        super().__init__(
            "cuda", dtype, None, load_cuda(), threads_per_group=threads_per_block, allow_shared_rows=allow_shared_rows
        )


class CudaV2RowsBackend(_RowsLevel, _GpuV2Backend):
    name = "cuda_v2_rows"


class EmulatedCudaV2RowsBackend(_RowsLevel, _V2Backend):
    """cuda_v2_rows kernel bodies on the CPU; ``threads`` = emulated threads per group."""

    name = "cuda_v2_rows_emu"

    def _plan_warp_width(self, threads: int, warp: bool) -> int:
        return threads if warp else max(1, threads // 2)

    def __init__(
        self,
        device: str = "cpu",
        dtype: str = "float64",
        threads: int | None = None,
        *,
        schedule: str = "reverse",
        allow_shared_rows: bool = True,
        shared_limit: int = EMULATED_SHARED_LIMIT,
    ) -> None:
        if device != "cpu":
            raise BackendUnavailable(f"{self.name} runs on the CPU only")
        from knapsack_cuda.backends._cuda_build import load_emulation

        super().__init__(
            "cpu", dtype, threads, load_emulation(), threads_per_group=threads or 1,
            allow_shared_rows=allow_shared_rows, ext_kwargs=_emulation_kwargs(schedule, shared_limit),
        )  # fmt: skip


class CudaV2FusedBackend(_FusedLevel, _GpuV2Backend):
    name = "cuda_v2_fused"


class EmulatedCudaV2FusedBackend(_FusedLevel, EmulatedCudaV2RowsBackend):
    """cuda_v2_fused kernel bodies on the CPU; ``threads`` = emulated threads per group."""

    name = "cuda_v2_fused_emu"


class _TunedLevel(_FusedLevel):
    """L3: the fused kernels with a per-shape launch configuration (warp or block groups).

    ``launch`` is "auto" (time the candidates once per shape), "heuristic" (a
    fixed rule, deterministic and never timed) or a forced "warp<t>" / "block<t>".
    Tuning decisions live in a store shared by every backend of the same scope in
    the process, so cuda_v3 starts from exactly the decision cuda_v2 made.
    """

    level = 3

    def _setup_tuning(self, launch: str, timer, candidates, l2_bytes: int, heuristic) -> None:
        from knapsack_cuda.backends._tuning import LaunchConfig

        self._mode = launch if launch in ("auto", "heuristic") else "forced"
        self._forced = None
        if self._mode == "forced":
            self._forced = LaunchConfig.parse(launch)
            self._check_launch(self._forced)
        self._timer = timer
        self._tuner_obj = None
        self._candidates = candidates
        self._heuristic = heuristic
        self._l2_bytes = int(l2_bytes)

    @property
    def _tuner(self):
        """Tuner over the shared decision store of this scope (built on first use, after the extension)."""
        from knapsack_cuda.backends._tuning import LaunchTuner, shared_decisions

        if self._tuner_obj is None:
            ext_name = getattr(self._ext, "__name__", type(self._ext).__name__)
            scope = ("v2", ext_name, self.dtype, self._allow_shared, tuple(sorted(self._ext_kwargs.items())))
            self._tuner_obj = LaunchTuner(self._timer, shared_decisions(scope, owner=self._timer))
        return self._tuner_obj

    def _check_launch(self, cfg) -> None:
        if cfg.threads < 1:
            raise ValueError(f"launch {cfg.label()!r} has no threads")
        if cfg.tiles > 1:
            raise ValueError(f"launch {cfg.label()!r}: grid launches (several blocks per instance) need cuda_v3")

    @staticmethod
    def _key(family: str, inputs: Inputs, regularizer: str) -> tuple:
        return (family, inputs.constraint, regularizer, int(inputs.theta.shape[0]), int(inputs.capacity) + 1)

    def _launch_config(self, family: str, inputs: Inputs, regularizer: str, gamma: float):
        if self._mode == "forced":
            return self._forced
        if self._mode == "heuristic":
            return self._heuristic(int(inputs.capacity) + 1)
        key = self._key(family, inputs, regularizer)
        if key not in self._tuner.decisions:
            self._tune(inputs, regularizer, gamma)
        return self._tuner.decisions[key]

    def _launch(self, family: str, inputs: Inputs, regularizer: str, gamma: float) -> tuple[int, bool]:
        cfg = self._launch_config(family, inputs, regularizer, gamma)
        return cfg.threads, cfg.warp_groups

    def warm_up(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        if self._mode == "auto" and self._key("value", inputs, regularizer) not in self._tuner.decisions:
            self._tune(inputs, regularizer, gamma)

    def pin_launches(self, inputs: Inputs, regularizer: str, launches: dict[str, str]) -> None:
        """Use these launches (family -> label such as "block256", e.g. a benchmark's ``backend_config``)
        for this shape instead of tuning (``launch="auto"`` only)."""
        from knapsack_cuda.backends._tuning import LaunchConfig

        for family, label in launches.items():
            cfg = LaunchConfig.parse(label)
            self._check_launch(cfg)
            self._tuner.decisions[self._key(family, inputs, regularizer)] = cfg

    # -- probe runs (cuda_v3 dispatches grid configurations to its own kernels) --
    def _run_value(self, cfg, probe):
        return self._ext.value_v2(probe.theta, probe.weights, probe.capacity, probe.gamma, probe.cc, probe.rc,
                                  cfg.threads, cfg.warp_groups, self._allow_shared, **self._ext_kwargs)  # fmt: skip

    def _run_layer(self, cfg, probe, Q):
        return self._ext.layer_v2(Q, probe.weights, True, cfg.threads, cfg.warp_groups, self._allow_shared,
                                  **self._ext_kwargs)  # fmt: skip

    def _run_vjp(self, cfg, probe, Q):
        return self._ext.vjp_v2(Q, Q.new_empty(0), probe.weights, probe.z, probe.gamma, probe.rc, True, cfg.threads,
                                cfg.warp_groups, self._allow_shared, **self._ext_kwargs)  # fmt: skip

    def _make_probe(self, inputs: Inputs, regularizer: str, gamma: float):
        """A short problem with the same batch and width (None when there is nothing to run)."""
        from types import SimpleNamespace

        from knapsack_cuda.backends._tuning import MIN_PROBE_ROWS, probe_rows

        batch, n = (int(s) for s in inputs.theta.shape)
        if batch == 0 or n == 0:
            return None
        width = int(inputs.capacity) + 1
        itemsize = 4 if self.dtype == "float32" else 8
        # Top-k rows i < k are cheaper (columns above i are -inf), so the probe covers the first k rows.
        at_least = width + MIN_PROBE_ROWS if inputs.constraint == "topk" else 0
        rows = probe_rows(batch, n, width, itemsize, self._l2_bytes, at_least=at_least)
        theta = inputs.theta[:, :rows].contiguous()
        return SimpleNamespace(
            theta=theta, weights=inputs.weights[:, :rows].contiguous(), capacity=int(inputs.capacity),
            gamma=float(gamma), cc=CONSTRAINT_CODES[inputs.constraint], rc=REGULARIZER_CODES[regularizer],
            z=theta.new_ones(theta.shape),
        )  # fmt: skip

    def _tune(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        """Time every candidate of the three kernel families on a short probe of this shape."""
        width = int(inputs.capacity) + 1
        candidates = self._candidates(width)
        keys = {f: self._key(f, inputs, regularizer) for f in ("value", "layer", "vjp")}
        probe = self._make_probe(inputs, regularizer, gamma)
        if probe is None:
            for key in keys.values():
                self._tuner.decisions.setdefault(key, candidates[0])
            return
        best = self._tuner.best(keys["value"], candidates, lambda cfg: self._run_value(cfg, probe))
        Q = self._run_value(best, probe)[1]
        self._tuner.best(keys["layer"], candidates, lambda cfg: self._run_layer(cfg, probe, Q))
        self._tuner.best(keys["vjp"], candidates, lambda cfg: self._run_vjp(cfg, probe, Q))


def check_cuda_threads(cfg) -> None:
    """Thread counts a CUDA launch can use: one full warp per warp group, 32 to 1024 (multiple of 32) per block."""
    if cfg.warp_groups and cfg.threads != 32:
        raise ValueError(f"launch {cfg.label()!r}: warp groups have exactly 32 threads (use 'warp32')")
    if not cfg.warp_groups and not (32 <= cfg.threads <= 1024 and cfg.threads % 32 == 0):
        raise ValueError(f"launch {cfg.label()!r}: block threads must be a multiple of 32 from 32 to 1024")


def _device_l2_bytes() -> int:
    from knapsack_cuda.backends._tuning import DEFAULT_L2_BYTES

    try:
        import torch

        return int(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "L2_cache_size", 0)) or (
            DEFAULT_L2_BYTES
        )
    except Exception:  # noqa: BLE001 - the probe size is a heuristic
        return DEFAULT_L2_BYTES


class CudaV2Backend(_TunedLevel, _GpuV2Backend):
    """cuda_v2 on the GPU. ``launch``: "auto" (tuned per shape), "heuristic", "warp32" or "block<threads>"."""

    name = "cuda_v2"

    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "float64",
        threads: int | None = None,
        launch: str = "auto",
        allow_shared_rows: bool = True,
        timer=None,
    ) -> None:
        from knapsack_cuda.backends._tuning import cuda_candidates, cuda_event_timer, heuristic_config

        # Checked before the extension is built, so a bad launch fails at once, with or without a GPU.
        self._setup_tuning(launch, timer or cuda_event_timer, cuda_candidates, 0, heuristic_config)
        super().__init__(device, dtype, threads, 0, allow_shared_rows)
        self._l2_bytes = _device_l2_bytes()

    def _check_launch(self, cfg) -> None:
        super()._check_launch(cfg)
        check_cuda_threads(cfg)


# Small group shapes for the emulator (OS threads): warp groups of 2, blocks of 2 and 4.
def _emulated_candidates(width: int):
    from knapsack_cuda.backends._tuning import LaunchConfig

    return [LaunchConfig(2, True), LaunchConfig(2, False), LaunchConfig(4, False)]


def _emulated_heuristic(width: int):
    from knapsack_cuda.backends._tuning import WARP_GROUP_MAX_WIDTH, LaunchConfig

    return LaunchConfig(2, True) if width <= WARP_GROUP_MAX_WIDTH else LaunchConfig(4, False)


class EmulatedCudaV2Backend(_TunedLevel, EmulatedCudaV2RowsBackend):
    """cuda_v2 kernel bodies on the CPU. ``threads=None`` tunes over small emulated groups."""

    name = "cuda_v2_emu"

    def __init__(
        self,
        device: str = "cpu",
        dtype: str = "float64",
        threads: int | None = None,
        *,
        launch: str | None = None,
        schedule: str = "reverse",
        allow_shared_rows: bool = True,
        shared_limit: int = EMULATED_SHARED_LIMIT,
        timer=None,
    ) -> None:
        from knapsack_cuda.backends._tuning import perf_counter_timer

        super().__init__(
            device, dtype, threads, schedule=schedule, allow_shared_rows=allow_shared_rows, shared_limit=shared_limit
        )
        if launch is None:
            launch = "auto" if threads is None else f"block{threads}"
        self._setup_tuning(launch, timer or perf_counter_timer, _emulated_candidates, 0, _emulated_heuristic)
