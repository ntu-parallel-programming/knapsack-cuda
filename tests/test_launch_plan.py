"""Launch plan of the cuda_v2 kernels: threads, groups per block, shared or global rows.

The plan is a torch-free header shared by the CUDA launcher and the emulator,
so its rules are checked here on the CPU, at the sm_89 opt-in shared memory
limit of 101376 bytes.
"""

from __future__ import annotations

import pytest

from knapsack_cuda.backends._cuda_build import load_emulation

LIMIT = 101376


@pytest.fixture(scope="module")
def emu():
    return load_emulation()


def test_v1_thread_rule_is_reused(emu):
    assert [emu.launch_plan(1, w, 8, 2, 0, False, True, LIMIT)[0] for w in (1, 33, 2000)] == [32, 64, 1024]


def test_fp64_four_rows_boundary(emu):
    assert emu.launch_plan(7, 3152, 8, 4, 1024, False, True, LIMIT) == (1024, 1, True, 101376, 7)
    assert emu.launch_plan(7, 3153, 8, 4, 1024, False, True, LIMIT) == (1024, 1, False, 512, 7)


def test_suite_a_widest_rows_fit(emu):
    assert emu.launch_plan(32, 2751, 8, 2, 0, False, True, LIMIT)[2:4] == (True, 44528)
    assert emu.launch_plan(32, 2751, 8, 4, 0, False, True, LIMIT)[2:4] == (True, 88544)


def test_fp32_four_rows_boundary(emu):
    assert emu.launch_plan(1, 6272, 4, 4, 1024, False, True, LIMIT)[2] is True
    assert emu.launch_plan(1, 6336, 4, 4, 1024, False, True, LIMIT)[2] is False


def test_warp_groups_shrink_to_fit(emu):
    assert emu.launch_plan(10, 1024, 8, 4, 32, True, True, LIMIT) == (32, 3, True, 98352, 4)
    assert emu.launch_plan(2, 1024, 8, 4, 32, True, True, LIMIT) == (32, 2, True, 65568, 1)


def test_warp_groups_global_rows(emu):
    assert emu.launch_plan(10, 1024, 8, 4, 32, True, False, LIMIT) == (32, 4, False, 64, 3)
    assert emu.launch_plan(10, 4000, 8, 4, 32, True, True, LIMIT) == (32, 4, False, 64, 3)


def test_empty_batch_has_empty_grid(emu):
    assert emu.launch_plan(0, 100, 4, 2, 0, False, True, LIMIT)[4] == 0


def test_emulated_warp_width(emu):
    # 5 threads in emulated warps of 2 -> 3 warps -> slots 2 * 3 * 8 = 48 bytes.
    assert emu.launch_plan(1, 10, 8, 2, 5, False, True, LIMIT, warp_width=2) == (5, 1, True, 48 + 160, 1)


def test_warp_groups_need_threads_equal_to_warp_width(emu):
    with pytest.raises(RuntimeError, match="warp groups"):
        emu.launch_plan(4, 10, 8, 2, 64, True, True, LIMIT)
