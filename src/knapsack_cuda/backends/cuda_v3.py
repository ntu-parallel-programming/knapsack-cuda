"""cuda_v3 (ladder level L4): cuda_v2 plus several blocks per instance.

For a few instances with wide rows (suite B), one instance runs on ``tiles``
blocks: one cooperative launch per sweep, ``grid.sync()`` between DP rows, rows
in global memory, and row sums reduced per block and then in a fixed order
(bitwise reproducible). Everywhere else it runs exactly the cuda_v2 launch:
tuning starts from the decision cuda_v2 makes for the same shape (a shared
store) and switches to a grid launch only when it is at least 10% faster on
the probe.
"""

from __future__ import annotations

from knapsack_cuda.backends.base import DPState, Inputs, validate
from knapsack_cuda.backends.cuda_v1 import CONSTRAINT_CODES, REGULARIZER_CODES
from knapsack_cuda.backends.cuda_v2 import (
    EMULATED_SHARED_LIMIT,
    EmulatedCudaV2RowsBackend,
    _device_l2_bytes,
    _emulated_candidates,
    _emulated_heuristic,
    _GpuV2Backend,
    _TunedLevel,
    check_cuda_threads,
)


class _GridLevel(_TunedLevel):
    """L4: the L3 launch choice, or a grid launch when several blocks per instance win."""

    level = 4

    def _setup_grid(self, capacity, grid_threads, heuristic) -> None:
        self._capacity = capacity  # blocks that can be resident for a thread count
        self._grid_threads = tuple(grid_threads)
        self._grid_heuristic = heuristic
        self._grid_decisions: dict[tuple, object] = {}
        self._resolved: dict[str, object] = {}  # launch chosen by value/layer/vjp, consumed by _launch

    def _check_launch(self, cfg) -> None:
        if cfg.tiles > 1:
            if cfg.threads < 1:
                raise ValueError(f"launch {cfg.label()!r} has no threads")
            return
        super()._check_launch(cfg)

    def _check_capacity(self, cfg, batch: int) -> None:
        capacity = self._capacity(cfg.threads)
        if batch * cfg.tiles > capacity:
            raise ValueError(
                f"launch {cfg.label()!r}: {batch} x {cfg.tiles} blocks exceed the grid capacity of {capacity} "
                "blocks that can be resident at once"
            )

    def _launch_config(self, family: str, inputs: Inputs, regularizer: str, gamma: float):
        batch, width = int(inputs.theta.shape[0]), int(inputs.capacity) + 1
        if self._mode == "forced":
            cfg = self._forced
        elif self._mode == "heuristic":
            cfg = self._grid_heuristic(batch, width, self._capacity) or self._heuristic(width)
        else:
            key = self._key(family, inputs, regularizer)
            if key not in self._grid_decisions:
                self._tune(inputs, regularizer, gamma)
            cfg = self._grid_decisions[key]
        if cfg.tiles > 1:
            self._check_capacity(cfg, batch)
        return cfg

    def _launch(self, family: str, inputs: Inputs, regularizer: str, gamma: float) -> tuple[int, bool]:
        # The launch was already chosen by value/layer/vjp below: do not choose it twice per op.
        cfg = self._resolved.pop(family, None) or self._launch_config(family, inputs, regularizer, gamma)
        return cfg.threads, cfg.warp_groups

    def _fallback(self, family: str, cfg, call):
        """Run the inherited cuda_v2 path with the launch already chosen."""
        self._resolved[family] = cfg
        try:
            return call()
        finally:
            self._resolved.pop(family, None)

    def warm_up(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        if self._mode == "auto" and self._key("value", inputs, regularizer) not in self._grid_decisions:
            self._tune(inputs, regularizer, gamma)

    def pin_launches(self, inputs: Inputs, regularizer: str, launches: dict[str, str]) -> None:
        from knapsack_cuda.backends._tuning import LaunchConfig

        batch = int(inputs.theta.shape[0])
        for family, label in launches.items():
            cfg = LaunchConfig.parse(label)
            self._check_launch(cfg)
            if cfg.tiles > 1:
                self._check_capacity(cfg, batch)
            self._grid_decisions[self._key(family, inputs, regularizer)] = cfg

    def _tune(self, inputs: Inputs, regularizer: str, gamma: float) -> None:
        from knapsack_cuda.backends._tuning import GRID_SWITCH_MARGIN, grid_candidates

        super()._tune(inputs, regularizer, gamma)  # the cuda_v2 decision (shared, timed only once)
        keys = {f: self._key(f, inputs, regularizer) for f in ("value", "layer", "vjp")}
        base = {f: self._tuner.decisions[key] for f, key in keys.items()}
        batch, width = int(inputs.theta.shape[0]), int(inputs.capacity) + 1
        grids = grid_candidates(batch, width, self._capacity, self._grid_threads)
        probe = self._make_probe(inputs, regularizer, gamma) if grids else None
        if probe is None:
            for f, key in keys.items():
                self._grid_decisions[key] = base[f]
            return
        timer = self._tuner.timer
        Q = self._run_value(base["value"], probe)[1]
        runs = {
            "value": lambda cfg: self._run_value(cfg, probe),
            "layer": lambda cfg: self._run_layer(cfg, probe, Q),
            "vjp": lambda cfg: self._run_vjp(cfg, probe, Q),
        }
        for f, key in keys.items():
            t_base = timer(lambda: runs[f](base[f]))
            best, t_best = None, float("inf")
            for cfg in grids:
                elapsed = timer(lambda cfg=cfg: runs[f](cfg))
                if elapsed < t_best:
                    best, t_best = cfg, elapsed
            self._grid_decisions[key] = best if t_best <= (1.0 - GRID_SWITCH_MARGIN) * t_base else base[f]

    # -- grid entry points ------------------------------------------------
    def _v3_kwargs(self) -> dict:
        return {k: v for k, v in self._ext_kwargs.items() if k == "schedule"}

    def _run_value(self, cfg, probe):
        if cfg.tiles == 1:
            return super()._run_value(cfg, probe)
        return self._ext.value_v3(probe.theta, probe.weights, probe.capacity, probe.gamma, probe.cc, probe.rc,
                                  cfg.threads, cfg.tiles, **self._v3_kwargs())  # fmt: skip

    def _run_layer(self, cfg, probe, Q):
        if cfg.tiles == 1:
            return super()._run_layer(cfg, probe, Q)
        return self._ext.layer_v3(Q, probe.weights, cfg.threads, cfg.tiles, **self._v3_kwargs())

    def _run_vjp(self, cfg, probe, Q):
        if cfg.tiles == 1:
            return super()._run_vjp(cfg, probe, Q)
        return self._ext.vjp_v3(Q, probe.weights, probe.z, probe.gamma, probe.rc, cfg.threads, cfg.tiles,
                                **self._v3_kwargs())  # fmt: skip

    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        cfg = self._launch_config("value", inputs, regularizer, gamma)
        if cfg.tiles == 1:
            return self._fallback("value", cfg, lambda: super(_GridLevel, self).value(inputs, regularizer, gamma))
        self._remember("value", inputs.theta.shape[0], int(inputs.capacity) + 1, cfg.threads, False, cfg.tiles)
        v_final, Q = self._ext.value_v3(
            inputs.theta.contiguous(), inputs.weights.contiguous(), int(inputs.capacity), float(gamma),
            CONSTRAINT_CODES[inputs.constraint], REGULARIZER_CODES[regularizer], cfg.threads, cfg.tiles,
            **self._v3_kwargs(),
        )  # fmt: skip
        return DPState(v_final, None, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        cfg = self._launch_config("layer", state.inputs, state.regularizer, state.gamma)
        if cfg.tiles == 1:
            return self._fallback("layer", cfg, lambda: super(_GridLevel, self).layer(state))
        self._remember("layer", state.Q.shape[0], state.Q.shape[2], cfg.threads, False, cfg.tiles)
        y = self._ext.layer_v3(state.Q, state.inputs.weights.contiguous(), cfg.threads, cfg.tiles, **self._v3_kwargs())
        return state.with_layer(y, None)

    def vjp(self, state: DPState, z):
        cfg = self._launch_config("vjp", state.inputs, state.regularizer, state.gamma)
        if cfg.tiles == 1:
            return self._fallback("vjp", cfg, lambda: super(_GridLevel, self).vjp(state, z))
        self._remember("vjp", state.Q.shape[0], state.Q.shape[2], cfg.threads, False, cfg.tiles)
        z = z.to(dtype=self._dtype, device=self._device).contiguous()
        return self._ext.vjp_v3(
            state.Q, state.inputs.weights.contiguous(), z, float(state.gamma), REGULARIZER_CODES[state.regularizer],
            cfg.threads, cfg.tiles, **self._v3_kwargs(),
        )  # fmt: skip


class CudaV3Backend(_GridLevel, _GpuV2Backend):
    """cuda_v3 on the GPU. ``launch``: "auto", "heuristic", "warp32", "block<t>" or "grid<tiles>x<t>"."""

    name = "cuda_v3"

    def __init__(
        self,
        device: str = "cuda",
        dtype: str = "float64",
        threads: int | None = None,
        launch: str = "auto",
        allow_shared_rows: bool = True,
        timer=None,
    ) -> None:
        from knapsack_cuda.backends._tuning import (
            GRID_THREADS,
            cuda_candidates,
            cuda_event_timer,
            grid_heuristic,
            heuristic_config,
        )

        # Checked before the extension is built, so a bad launch fails at once, with or without a GPU.
        self._setup_tuning(launch, timer or cuda_event_timer, cuda_candidates, 0, heuristic_config)
        super().__init__(device, dtype, threads, 0, allow_shared_rows)
        self._l2_bytes = _device_l2_bytes()
        itemsize = 4 if dtype == "float32" else 8
        capacities: dict[int, int] = {}

        def capacity(threads: int) -> int:
            if threads not in capacities:
                capacities[threads] = int(self._ext.grid_capacity(threads, itemsize))
            return capacities[threads]

        self._setup_grid(capacity, GRID_THREADS, grid_heuristic)

    def _check_launch(self, cfg) -> None:
        super()._check_launch(cfg)
        check_cuda_threads(cfg)


class EmulatedCudaV3Backend(_GridLevel, EmulatedCudaV2RowsBackend):
    """cuda_v3 kernel bodies on the CPU.

    ``grid_capacity`` stands for the blocks that can be resident at once, and
    ``grid_min_width`` scales the fixed rule down to emulator sizes.
    """

    name = "cuda_v3_emu"

    def __init__(
        self,
        device: str = "cpu",
        dtype: str = "float64",
        threads: int | None = None,
        *,
        launch: str | None = None,
        grid_capacity: int = 8,
        grid_min_width: int = 64,
        schedule: str = "reverse",
        allow_shared_rows: bool = True,
        shared_limit: int = EMULATED_SHARED_LIMIT,
        timer=None,
    ) -> None:
        from functools import partial

        from knapsack_cuda.backends._tuning import grid_heuristic, perf_counter_timer

        super().__init__(
            device, dtype, threads, schedule=schedule, allow_shared_rows=allow_shared_rows, shared_limit=shared_limit
        )
        if launch is None:
            launch = "auto" if threads is None else f"block{threads}"
        self._setup_grid(
            lambda threads: int(grid_capacity), (2,),
            partial(grid_heuristic, threads=2, min_width=grid_min_width, columns_per_block=32),
        )  # fmt: skip
        self._setup_tuning(launch, timer or perf_counter_timer, _emulated_candidates, 0, _emulated_heuristic)

