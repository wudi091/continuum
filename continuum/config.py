from __future__ import annotations

import os
from pathlib import Path


def default_data_dir() -> Path:
    """Cross-platform Continuum data directory (Windows / Linux / macOS)."""
    env = os.environ.get("CONTINUUM_DATA_DIR")
    if env and env.strip():
        return Path(env).expanduser().resolve()
    return (Path.home() / ".continuum").resolve()


def default_models_dir() -> Path:
    """Cross-platform local model weights directory."""
    env = os.environ.get("CONTINUUM_MODELS_DIR")
    if env and env.strip():
        return Path(env).expanduser().resolve()
    repo_models = Path(__file__).resolve().parents[1] / "models"
    if repo_models.is_dir() and (repo_models.parent / "pyproject.toml").is_file():
        return repo_models
    return (default_data_dir() / "models").resolve()


def default_cpu_threads(*, cap: int = 8) -> int:
    """Portable physical-core estimate across Windows, Linux, and macOS (x86_64 & ARM64)."""
    env = os.environ.get("CONTINUUM_CPU_THREADS")
    if env and env.isdigit() and int(env) >= 1:
        return int(env)
    logical = os.cpu_count() or 4
    # On hyper-threaded CPUs logical/2 approximates physical cores; always >= 1
    return max(1, min(cap, max(1, logical // 2)))


def join_posix_relpath(root: Path, relpath: str) -> Path:
    """Safely join a POSIX-style relative path (e.g. 'events/v000001.jsonl') onto root on any OS."""
    parts = [part for part in relpath.replace("\\", "/").split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        raise ValueError(f"Unsafe relative path traversal rejected: {relpath}")
    return root.joinpath(*parts)
