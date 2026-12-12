"""Probe installed inference backends, not just the host's display adapters."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Literal


Device = Literal["auto", "cpu", "gpu"]


@lru_cache(maxsize=8)
def server_devices(executable: Path) -> tuple[str, ...] | None:
    """An empty tuple means CPU only. None means the executable cannot run."""
    try:
        result = subprocess.run(
            [str(executable), "--list-devices"], cwd=executable.parent, timeout=6,
            capture_output=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    lines = (result.stdout + "\n" + result.stderr).splitlines()
    return tuple(re.sub(r"\s*\(\d+ MiB,.*$", "", line.strip()) for line in lines
                 if re.match(r"\s*(CUDA|Vulkan|Metal|HIP|ROCm|SYCL|OpenCL|MUSA|CANN)\d*:", line, re.I))


def llama_server(models_dir: Path) -> Path | None:
    configured = os.environ.get("CONTINUUM_LLAMA_SERVER", "").strip()
    if configured:
        paths = [Path(configured).expanduser()]
    else:
        name = "llama-server.exe" if os.name == "nt" else "llama-server"
        paths = [Path(name), *sorted((models_dir / "tools").glob(f"*/{name}"), reverse=True)]
    cpu = None
    for path in paths:
        if runner := shutil.which(str(path)):
            executable = Path(runner).resolve()
            devices = server_devices(executable)
            if devices:
                return executable
            if devices == () and cpu is None:
                cpu = executable
    return cpu


@lru_cache(maxsize=1)
def python_gpu() -> bool | None:
    try:
        import llama_cpp

        return hasattr(llama_cpp, "llama_supports_gpu_offload") and bool(llama_cpp.llama_supports_gpu_offload())
    except (ImportError, OSError, RuntimeError):
        return None


def llama_runtime(models_dir: Path) -> tuple[str | None, Path | None, tuple[str, ...]]:
    server = llama_server(models_dir)
    if server and (devices := server_devices(server)):
        return "llama-server", server, devices
    python = python_gpu()
    if python:
        return "llama-cpp-python", None, ("llama.cpp GPU",)
    if server:
        return "llama-server", server, ()
    return ("llama-cpp-python" if python is not None else None), None, ()


def onnx_session(model_file: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    available = ort.get_available_providers()
    gpu = next((name for name in ("CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider",
                                  "CoreMLExecutionProvider") if name in available), None)
    if gpu == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if gpu:
        try:
            return ort.InferenceSession(str(model_file), sess_options=opts, providers=[gpu, "CPUExecutionProvider"])
        except Exception as exc:
            # Provider-specific ONNX Runtime exceptions need not subclass RuntimeError.
            logging.getLogger(__name__).warning("%s failed (%s), retrying on CPU", gpu, type(exc).__name__)
    return ort.InferenceSession(str(model_file), sess_options=opts, providers=["CPUExecutionProvider"])
