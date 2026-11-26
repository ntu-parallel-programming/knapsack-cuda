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

    def _launch(self, family: str, inputs: Inputs, regularizer: str, gamma: float) -> tuple[int, bool]:
        """(threads per group, warp groups) for a kernel family; L3 overrides this."""
        return self._tpb, False

    def value(self, inputs: Inputs, regularizer: str, gamma: float) -> DPState:
        validate(inputs.constraint, regularizer)
        threads, warp = self._launch("value", inputs, regularizer, gamma)
        v_final, Q = self._ext.value_v2(
            inputs.theta.contiguous(), inputs.weights.contiguous(), int(inputs.capacity), float(gamma),
            CONSTRAINT_CODES[inputs.constraint], REGULARIZER_CODES[regularizer], threads, warp,
            self._allow_shared, **self._ext_kwargs,
        )  # fmt: skip
        return DPState(v_final, None, Q, inputs, regularizer, float(gamma))

    def layer(self, state: DPState) -> DPState:
        threads, warp = self._launch("layer", state.inputs, state.regularizer, state.gamma)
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


class EmulatedCudaV2RowsBackend(_RowsLevel, _V2Backend):
    """cuda_v2_rows kernel bodies on the CPU; ``threads`` = emulated threads per group."""

    name = "cuda_v2_rows_emu"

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


class EmulatedCudaV2FusedBackend(_FusedLevel, EmulatedCudaV2RowsBackend):
    """cuda_v2_fused kernel bodies on the CPU; ``threads`` = emulated threads per group."""

    name = "cuda_v2_fused_emu"
