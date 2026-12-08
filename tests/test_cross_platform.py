from __future__ import annotations

import re
from pathlib import Path

import pytest

from continuum.config import default_cpu_threads, default_data_dir, join_posix_relpath
from continuum.vault.store import VaultStore


_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")
_WIN_ONLY_API_RE = re.compile(r"\b(?:windll|msvcrt|winreg)\b")


def test_core_modules_contain_no_windows_hardcoding() -> None:
    """Static portability guard: core packages must never hardcode Windows drive paths or unguarded Win32 APIs."""
    pkg_root = Path(__file__).resolve().parents[1] / "continuum"
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        text = py_file.read_text(encoding="utf-8")

        # No hardcoded drive letters like C:\ or D:\ anywhere in continuum/
        assert not _WIN_DRIVE_RE.search(text), f"Hardcoded Windows drive path found in continuum/{rel}"

        # Win32-only APIs are forbidden in all non-GUI core modules
        if rel != "desktop_gui.py":
            assert not _WIN_ONLY_API_RE.search(text), f"Windows-only API found in core module continuum/{rel}"


def test_posix_relpath_safety_and_cross_os_vault_portability(tmp_path: Path) -> None:
    # Rejects path traversal attempts on any OS
    with pytest.raises(ValueError, match="Unsafe relative path traversal"):
        join_posix_relpath(tmp_path, "../etc/passwd")
    with pytest.raises(ValueError, match="Unsafe relative path traversal"):
        join_posix_relpath(tmp_path, r"events\..\..\secret.txt")

    # Handles both POSIX '/' and Windows '\' relpaths identically
    p1 = join_posix_relpath(tmp_path, "events/v000001.jsonl")
    p2 = join_posix_relpath(tmp_path, r"events\v000001.jsonl")
    assert p1 == p2 == (tmp_path / "events" / "v000001.jsonl")

    # Managed vault assets always store portable POSIX forward-slash relpaths
    vault = VaultStore(tmp_path / "vault")
    asset = vault.make_managed_asset(b"portable-bytes", "demo.txt")
    assert asset.blob_relpath is not None
    assert "\\" not in asset.blob_relpath
    assert vault.resolve_asset_path(asset) is not None


def test_config_env_overrides_and_cpu_threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_dir = tmp_path / "portable_data"
    monkeypatch.setenv("CONTINUUM_DATA_DIR", str(custom_dir))
    monkeypatch.setenv("CONTINUUM_CPU_THREADS", "3")
    assert default_data_dir() == custom_dir.resolve()
    assert default_cpu_threads() == 3
