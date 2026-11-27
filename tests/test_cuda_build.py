"""Build checks for the CUDA extension.

Without a GPU the kernels cannot run here, but they can be compiled: the
`nvcc` tests compile every kernel (float and double) and the extension
sources to object files for sm_89 whenever `nvcc` is available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest
import torch

from knapsack_cuda.backends import BackendUnavailable
from knapsack_cuda.backends._cuda_build import CSRC, load_cuda

NVCC = shutil.which("nvcc")
needs_nvcc = pytest.mark.skipif(NVCC is None, reason="nvcc is not installed")


def _host_compiler() -> list[str]:
    host = os.environ.get("CUDAHOSTCXX")
    return ["-ccbin", host] if host else []


def _strict() -> list[str]:
    return ["-Werror", "all-warnings"] if os.environ.get("KC_STRICT_WARNINGS") == "1" else []


def _torch_flags() -> list[str]:
    from torch.utils.cpp_extension import include_paths

    flags = [f"-I{p}" for p in include_paths(device_type="cpu")]
    flags += [f"-I{sysconfig.get_paths()['include']}", f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"]
    return flags + ["-DTORCH_EXTENSION_NAME=knapsack_cuda_kernels"]


def _compile(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, f"{' '.join(cmd)}\n{result.stdout}\n{result.stderr}"


@pytest.mark.nvcc
@needs_nvcc
def test_kernels_compile_with_nvcc(tmp_path):
    unit = tmp_path / "instantiate.cu"
    unit.write_text(
        '#include "dp_kernels.cuh"\n'
        "template void kc::instantiate_all<float>();\n"
        "template void kc::instantiate_all<double>();\n"
    )
    _compile(
        [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
         *_strict(), str(unit), "-o", str(tmp_path / "instantiate.o")]
    )  # fmt: skip


def _cuda_build_headers(tmp_path) -> list[str]:
    """CPU wheels of torch lack one generated CUDA header; provide its content for the compile check."""
    from torch.utils.cpp_extension import include_paths

    name = "c10/cuda/impl/cuda_cmake_macros.h"
    if any((Path(p) / name).exists() for p in include_paths(device_type="cpu")):
        return []
    stub = tmp_path / "stub_include" / name
    stub.parent.mkdir(parents=True)
    stub.write_text("#pragma once\n#define C10_CUDA_BUILD_SHARED_LIBS\n")
    return [f"-I{tmp_path / 'stub_include'}"]


@pytest.mark.nvcc
@needs_nvcc
def test_extension_sources_compile_with_nvcc(tmp_path):
    headers = _cuda_build_headers(tmp_path)
    _compile(
        [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
         *_torch_flags(), *headers, str(CSRC / "dp_cuda.cu"), "-o", str(tmp_path / "dp_cuda.o")]
    )  # fmt: skip
    for launcher in ("dp_cuda_v2.cu", "dp_cuda_v3.cu"):
        _compile(
            [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
             *_torch_flags(), *headers, str(CSRC / launcher), "-o", str(tmp_path / (launcher + ".o"))]
        )  # fmt: skip
    cxx = os.environ.get("CUDAHOSTCXX") or os.environ.get("CXX") or "c++"
    _compile([cxx, "-c", "-std=c++20", "-O3", "-fPIC", f"-I{CSRC}", *_torch_flags(), str(CSRC / "dp_binding.cpp"),
              "-o", str(tmp_path / "dp_binding.o")])  # fmt: skip


def test_build_failure_message(monkeypatch):
    from torch.utils import cpp_extension

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", "/usr")

    def broken(**kwargs):
        raise RuntimeError("line1\nerror: boom")

    monkeypatch.setattr(cpp_extension, "load", broken)
    load_cuda.cache_clear()
    with pytest.raises(BackendUnavailable, match="error: boom"):
        load_cuda()
    load_cuda.cache_clear()


def test_missing_toolkit_message(monkeypatch):
    from torch.utils import cpp_extension

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", None)
    load_cuda.cache_clear()
    with pytest.raises(BackendUnavailable, match="CUDA Toolkit"):
        load_cuda()
    load_cuda.cache_clear()


@pytest.mark.cuda
def test_cuda_v1_builds_when_gpu_present():
    """With a GPU, a failing build must fail the gate instead of skipping tests."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    try:
        load_cuda()
    except BackendUnavailable as exc:
        pytest.fail(f"cuda_v1 failed to build on a machine with a GPU:\n{exc}")


BLOCK_KERNELS = ("value_kernel", "layer_kernel", "rowdot_y_kernel", "vdot_kernel", "edot_kernel", "rowdot_vjp_kernel")


@pytest.mark.nvcc
@needs_nvcc
def test_block_kernels_declare_launch_bounds(tmp_path):
    """Without __launch_bounds__(1024) another toolkit may exceed 64 registers and fail every wide launch."""
    unit = tmp_path / "instantiate.cu"
    unit.write_text('#include "dp_kernels.cuh"\ntemplate void kc::instantiate_all<double>();\n')
    ptx = tmp_path / "kernels.ptx"
    _compile([NVCC, "-ptx", "-std=c++20", "-arch=sm_89", f"-I{CSRC}", *_host_compiler(), str(unit), "-o", str(ptx)])
    entries = ptx.read_text().split(".entry")[1:]
    for name in BLOCK_KERNELS:
        matching = [e for e in entries if name in e.split("(")[0]]
        assert matching, f"{name} not found in PTX"
        header = matching[0].split("{")[0]
        assert ".maxntid 1024" in header, f"{name} lacks __launch_bounds__(1024)"


@pytest.mark.nvcc
@needs_nvcc
@pytest.mark.parametrize("launcher", ["dp_cuda.cu", "dp_cuda_v2.cu", "dp_cuda_v3.cu"])
def test_launcher_does_not_need_cuda_math_libraries(tmp_path, launcher):
    """A minimal toolkit (nvcc + cudart headers) must be enough to build the extension."""
    result = subprocess.run(
        [NVCC, "-M", "-std=c++20", "-arch=sm_89", f"-I{CSRC}", *_host_compiler(), *_torch_flags(),
         *_cuda_build_headers(tmp_path), str(CSRC / launcher)],
        capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    for library in ("cublas", "cusparse", "cusolver"):
        assert library not in result.stdout, f"{launcher} pulls in {library} headers"


@pytest.mark.nvcc
@needs_nvcc
def test_v2_kernels_compile_with_nvcc(tmp_path):
    unit = tmp_path / "instantiate_v2.cu"
    unit.write_text(
        '#include "dp_kernels_v2.cuh"\n'
        "template void kc::instantiate_all_v2<float>();\n"
        "template void kc::instantiate_all_v2<double>();\n"
    )
    _compile(
        [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
         *_strict(), str(unit), "-o", str(tmp_path / "instantiate_v2.o")]
    )  # fmt: skip


BLOCK_KERNELS_V2 = ("value_v2_kernel", "layer_v2_kernel", "vdot_v2_kernel", "edot_rows_kernel", "vjp_back_fused_kernel")
WARP_KERNELS_V2 = ("value_v2_kernel", "layer_v2_kernel", "vdot_v2_kernel", "vjp_back_fused_kernel")


@pytest.mark.nvcc
@needs_nvcc
def test_v2_kernels_declare_launch_bounds(tmp_path):
    """Block-group kernels are bounded at 1024 threads, warp-group kernels at 4 warps (128)."""
    unit = tmp_path / "instantiate_v2.cu"
    unit.write_text('#include "dp_kernels_v2.cuh"\ntemplate void kc::instantiate_all_v2<double>();\n')
    ptx = tmp_path / "kernels_v2.ptx"
    _compile([NVCC, "-ptx", "-std=c++20", "-arch=sm_89", f"-I{CSRC}", *_host_compiler(), str(unit), "-o", str(ptx)])
    entries = ptx.read_text().split(".entry")[1:]
    for name in BLOCK_KERNELS_V2:
        headers = [e.split("{")[0] for e in entries if name in e.split("(")[0]]
        assert headers, f"{name} not found in PTX"
        assert all(".maxntid 1024" in h or ".maxntid 128" in h for h in headers), f"{name} lacks launch bounds"
        assert any(".maxntid 1024" in h for h in headers), f"{name} has no block-group instantiation"
        if name in WARP_KERNELS_V2:
            assert any(".maxntid 128" in h for h in headers), f"{name} has no warp-group instantiation"


def test_cuda_build_uses_both_launchers(monkeypatch):
    from torch.utils import cpp_extension

    captured = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", "/usr")
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: captured.update(kwargs) or "module")
    load_cuda.cache_clear()
    assert load_cuda() == "module"
    load_cuda.cache_clear()
    assert captured["name"] == "knapsack_cuda_kernels"
    assert [Path(s).name for s in captured["sources"]] == ["dp_cuda.cu", "dp_cuda_v2.cu", "dp_cuda_v3.cu", "dp_binding.cpp"]


def test_cudahostcxx_is_forwarded_to_nvcc(monkeypatch):
    from torch.utils import cpp_extension

    captured = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", "/usr")
    monkeypatch.setattr(cpp_extension, "load", lambda **kwargs: captured.update(kwargs) or "module")
    monkeypatch.setenv("CUDAHOSTCXX", "g++-12")
    load_cuda.cache_clear()
    assert load_cuda() == "module"
    load_cuda.cache_clear()
    flags = captured["extra_cuda_cflags"]
    assert flags[flags.index("-ccbin") + 1] == "g++-12"


def test_build_failure_is_cached(monkeypatch):
    from torch.utils import cpp_extension

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", "/usr")

    def broken(**kwargs):
        calls.append(1)
        raise RuntimeError("error: boom")

    monkeypatch.setattr(cpp_extension, "load", broken)
    load_cuda.cache_clear()
    for _ in range(3):
        with pytest.raises(BackendUnavailable):
            load_cuda()
    load_cuda.cache_clear()
    assert len(calls) == 1


@pytest.mark.nvcc
@needs_nvcc
def test_v3_kernels_compile_with_nvcc(tmp_path):
    unit = tmp_path / "instantiate_v3.cu"
    unit.write_text(
        '#include "dp_kernels_v3.cuh"\n'
        "template void kc::instantiate_all_v3<float>();\n"
        "template void kc::instantiate_all_v3<double>();\n"
    )
    _compile(
        [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
         *_strict(), str(unit), "-o", str(tmp_path / "instantiate_v3.o")]
    )  # fmt: skip


GRID_KERNELS = ("value_grid_kernel", "layer_grid_kernel", "vdot_grid_kernel", "vjp_back_grid_kernel")


@pytest.mark.nvcc
@needs_nvcc
def test_v3_kernels_declare_launch_bounds(tmp_path):
    """Every grid kernel is bounded at 1024 threads per block."""
    unit = tmp_path / "instantiate_v3.cu"
    unit.write_text('#include "dp_kernels_v3.cuh"\ntemplate void kc::instantiate_all_v3<double>();\n')
    ptx = tmp_path / "kernels_v3.ptx"
    _compile([NVCC, "-ptx", "-std=c++20", "-arch=sm_89", f"-I{CSRC}", *_host_compiler(), str(unit), "-o", str(ptx)])
    entries = ptx.read_text().split(".entry")[1:]
    for name in GRID_KERNELS:
        headers = [e.split("{")[0] for e in entries if name in e.split("(")[0]]
        assert headers, f"{name} not found in PTX"
        assert all(".maxntid 1024" in h for h in headers), f"{name} lacks __launch_bounds__(1024)"
