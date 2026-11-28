"""Latency of launching and synchronizing small GPU work on this machine.

The smallest training steps of the benchmark are dominated by fixed costs, not by the DP. This module
measures those costs with trivial kernels, so the paper can compare them with the fastest steps.
``scripts/measure_latency.py`` writes the result to ``results/<tag>/latency.json``.
"""

from __future__ import annotations

import statistics
import time


def measure_launch_latency(repeats: int = 200, burst: int = 1000) -> dict:
    """Times in microseconds (medians over ``repeats``), or ``{"available": False}`` without a GPU.

    * ``sync_us``: ``torch.cuda.synchronize()`` with nothing queued, measured on the host.
    * ``launch_sync_us``: one tiny kernel launch followed by a synchronization, measured on the host.
    * ``launch_us``: time per kernel of ``burst`` tiny kernels launched back to back, on the host clock
      (the CPU cost of issuing a launch, the kernels themselves take far less).
    * ``kernel_gap_us``: the same burst on the GPU clock (CUDA events), i.e. the device time per tiny kernel.
    """
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "PyTorch is not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "no CUDA device"}
    x = torch.zeros(1, device="cuda")
    for _ in range(100):  # context, allocator and kernel warm-up
        x.add_(1.0)
    torch.cuda.synchronize()

    def host_median(fn) -> float:
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - start) / 1e3)
        return statistics.median(samples)

    def launch_sync():
        x.add_(1.0)
        torch.cuda.synchronize()

    sync_us = host_median(torch.cuda.synchronize)
    launch_sync_us = host_median(launch_sync)

    host, device = [], []
    for _ in range(max(1, repeats // 20)):
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        start_event.record()
        for _ in range(burst):
            x.add_(1.0)
        end_event.record()
        host.append((time.perf_counter_ns() - start) / 1e3 / burst)
        torch.cuda.synchronize()
        device.append(start_event.elapsed_time(end_event) * 1e3 / burst)
    return {
        "available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "repeats": repeats,
        "burst": burst,
        "sync_us": sync_us,
        "launch_sync_us": launch_sync_us,
        "launch_us": statistics.median(host),
        "kernel_gap_us": statistics.median(device),
    }
