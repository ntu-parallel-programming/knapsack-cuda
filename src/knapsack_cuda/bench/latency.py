"""Latency of launching and synchronizing small GPU work on this machine.

The smallest training steps of the benchmark are dominated by fixed costs, not by the DP. This module
measures those costs with trivial kernels, so the paper can compare them with the fastest steps.
``scripts/measure_latency.py`` writes the result to ``results/<tag>/latency.json``.
"""

from __future__ import annotations

import statistics
import time

# GPU cycles to spin before a burst, so that the whole burst is queued before the device reaches it
# (tens of milliseconds at the RTX 4090's clocks, far longer than issuing the burst).
SPIN_CYCLES = 100_000_000


def measure_launch_latency(repeats: int = 200, burst: int = 1000) -> dict:
    """Times in microseconds (medians), or ``{"available": False, ...}`` without a GPU.

    * ``sync_us``: ``torch.cuda.synchronize()`` with nothing queued, on the host clock.
    * ``launch_sync_us``: one tiny PyTorch op (a one-element add) followed by a synchronization, on the
      host clock: the fixed cost of the smallest possible GPU step.
    * ``issue_us``: host time to issue one tiny PyTorch op (dispatcher plus kernel launch), from bursts of
      ``burst`` ops.
    * ``kernel_us``: device time per tiny kernel when the burst is already queued (the GPU is kept busy
      by a spin kernel while the host issues the burst), from CUDA events.
    * ``graph_kernel_us``: device time per tiny kernel when the same burst is replayed from a CUDA graph.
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

    def burst_ops():
        for _ in range(burst):
            x.add_(1.0)

    def device_per_kernel(run_burst) -> float:
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        torch.cuda._sleep(SPIN_CYCLES)  # keep the GPU busy until the burst is queued
        start_event.record()
        run_burst()
        end_event.record()
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event) * 1e3 / burst

    sync_us = host_median(torch.cuda.synchronize)
    launch_sync_us = host_median(launch_sync)

    rounds = max(3, repeats // 20)
    issue = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        burst_ops()
        issue.append((time.perf_counter_ns() - start) / 1e3 / burst)
        torch.cuda.synchronize()
    kernel = [device_per_kernel(burst_ops) for _ in range(rounds)]

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        burst_ops()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        burst_ops()
    graph_kernel = [device_per_kernel(graph.replay) for _ in range(rounds)]

    return {
        "available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "repeats": repeats,
        "burst": burst,
        "sync_us": sync_us,
        "launch_sync_us": launch_sync_us,
        "issue_us": statistics.median(issue),
        "kernel_us": statistics.median(kernel),
        "graph_kernel_us": statistics.median(graph_kernel),
    }
