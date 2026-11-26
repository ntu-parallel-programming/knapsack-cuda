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
    return flags + ["-DTORCH_EXTENSION_NAME=knapsack_cuda_v1"]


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
    _compile(
        [NVCC, "-c", "-std=c++20", "-arch=sm_89", "-O3", "-Xcompiler", "-fPIC", f"-I{CSRC}", *_host_compiler(),
         *_torch_flags(), *_cuda_build_headers(tmp_path), str(CSRC / "dp_cuda.cu"), "-o", str(tmp_path / "dp_cuda.o")]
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
