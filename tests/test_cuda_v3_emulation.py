"""cuda_v3 machinery and kernel bodies on the CPU emulator.

A grid launch runs one emulated group per instance whose threads are split
into blocks: warps and reduction slots are per block, and every block writes
its row partial sums to a `partials` array that is reduced in a fixed order.
"""

from __future__ import annotations

import pytest
import torch

from knapsack_cuda.backends._cuda_build import load_emulation


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


# ---------------------------------------------------------------------------
# Two-stage row sums: per-block partials, then a fixed-order sum over blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads,block,warp", [(4, 2, 1), (6, 3, 3), (8, 4, 2), (6, 2, 2)])
@pytest.mark.parametrize("schedule", ["forward", "reverse", "concurrent"])
def test_two_stage_row_sums(emu, threads, block, warp, schedule):
    values = torch.arange(3 * threads, dtype=torch.float64).reshape(3, threads) + 0.25
    out = emu._warp_sum_probe(values, warp, schedule, block_threads=block)
    assert torch.allclose(out, values.sum(dim=1))


def test_warp_width_must_divide_block(emu):
    with pytest.raises(Exception, match="warp width"):
        emu._warp_sum_probe(torch.zeros(1, 6, dtype=torch.float64), 4, "forward", block_threads=3)
