"""Atomic, SHA-256 manifest-verified Backup & Restore for Continuum (`vault + auth.db + app state`)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock

from continuum.auth.service import UnifiedAuthService
from continuum.index.sqlite_index import STATE_INDEX_PATH, SQLiteReadIndex
from continuum.records import RecordWriter
from continuum.vault.store import VaultStore

BACKUP_FORMAT = "continuum-backup-v1"
_BACKUP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,120}\.zip$")
_MAX_RESTORE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB zip-bomb guard
_RESTORE_DIR = ".restore"
_REQUIRED_MEMBERS = {"backup_manifest.json", "vault/manifest.json", "auth/auth.db", "state/app_state.json"}


class BackupError(ValueError):
    """Raised when backup creation, validation, or restoration fails."""


def _harden_posix(path: Path, mode: int) -> None:
    if os.name != "nt":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def backups_dir(data_root: Path) -> Path:
    d = data_root / "backups"
    d.mkdir(parents=True, exist_ok=True)
    _harden_posix(d, 0o700)
    return d


def validate_backup_name(name: str) -> str:
    cleaned = (name or "").strip()
    if not _BACKUP_NAME_RE.fullmatch(cleaned) or ".." in cleaned:
        raise BackupError("非法的备份文件名。")
    return cleaned


def _safe_zip_relpath(member_name: str) -> str:
    if not member_name or member_name.startswith("/") or "\\" in member_name or ":" in member_name:
        raise BackupError(f"备份包包含非法路径: {member_name}")
    parts = member_name.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        raise BackupError(f"备份包包含目录穿越路径: {member_name}")
    return member_name


def create_backup_archive(state: Any, *, custom_name: str | None = None) -> dict[str, Any]:
    """Create a transactionally consistent, SHA-256 manifest-verified zip backup under Vault write lock."""
    bdir = backups_dir(state.data_root)
    now = datetime.now(timezone.utc)
    if custom_name:
        clean = custom_name.strip()
        if not clean.endswith(".zip"):
            clean += ".zip"
        filename = validate_backup_name(clean)
    else:
        filename = f"continuum_backup_{now.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(3)}.zip"

    target_zip = bdir / filename
    if target_zip.exists():
        raise BackupError(f"备份文件已存在: {filename}")

    tmp_zip = bdir / f".tmp_{secrets.token_hex(8)}.zip"
    files_manifest: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="continuum_bkp_") as tmpdir:
        tmp_path = Path(tmpdir)
        auth_snapshot = tmp_path / "auth.db"
        state.auth.store.backup_to(auth_snapshot)
        app_state_bytes = json.dumps(
            state.index.export_app_state(), ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8")

        try:
            with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                # 1. Immutable Vault directory (skip lock file)
                vault_root = state.vault.root
                if vault_root.exists():
                    for item in sorted(vault_root.rglob("*")):
                        if not item.is_file():
                            continue
                        if item.name.endswith(".lock"):
                            continue
                        rel = f"vault/{item.relative_to(vault_root).as_posix()}"
                        zf.write(item, arcname=rel)
                        files_manifest[rel] = {
                            "sha256": _sha256_file(item),
                            "size": item.stat().st_size,
                        }

                # 2. Online SQLite backup of auth/auth.db
                zf.write(auth_snapshot, arcname="auth/auth.db")
                files_manifest["auth/auth.db"] = {
                    "sha256": _sha256_file(auth_snapshot),
                    "size": auth_snapshot.stat().st_size,
                }

                # 3. Runtime app_clients, record_schemas & app_kv snapshot
                zf.writestr("state/app_state.json", app_state_bytes)
                files_manifest["state/app_state.json"] = {
                    "sha256": _sha256_bytes(app_state_bytes),
                    "size": len(app_state_bytes),
                }

                # 4. Integrity manifest
                manifest = {
                    "format": BACKUP_FORMAT,
                    "created_at": now.isoformat(),
                    "active_version": state.index.get_active_version(),
                    "file_count": len(files_manifest),
                    "files": files_manifest,
                }
                zf.writestr(
                    "backup_manifest.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8"),
                )

            os.replace(tmp_zip, target_zip)
            _harden_posix(target_zip, 0o600)
        except Exception:
            if tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
            raise

    return {
        "name": filename,
        "size_bytes": target_zip.stat().st_size,
        "sha256": _sha256_file(target_zip),
        "created_at": now.isoformat(),
        "active_version": manifest["active_version"],
        "file_count": manifest["file_count"],
    }


def list_backups(data_root: Path) -> list[dict[str, Any]]:
    bdir = backups_dir(data_root)
    items: list[dict[str, Any]] = []
    for path in sorted(bdir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.name.startswith(".tmp_"):
            continue
        meta: dict[str, Any] = {
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "modified_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(),
            "active_version": None,
            "file_count": None,
            "created_at": None,
        }
        try:
            with zipfile.ZipFile(path, "r") as zf:
                if "backup_manifest.json" in zf.namelist():
                    m = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
                    meta["created_at"] = m.get("created_at")
                    meta["active_version"] = m.get("active_version")
                    meta["file_count"] = m.get("file_count")
        except Exception:
            meta["corrupted"] = True
        items.append(meta)
    return items


def verify_backup_archive(zip_path: Path) -> dict[str, Any]:
    """Verify archive safety (no Zip Slip, symlinks, or zip bombs) and exact SHA-256 of every member."""
    if not zip_path.is_file():
        raise BackupError(f"备份文件不存在: {zip_path.name}")
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        raise BackupError("备份文件不是有效的 ZIP 归档。") from exc

    with zf:
        total_uncompressed = 0
        member_names: set[str] = set()
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _safe_zip_relpath(info.filename)
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise BackupError(f"备份包禁止包含符号链接: {rel}")
            total_uncompressed += info.file_size
            if total_uncompressed > _MAX_RESTORE_UNCOMPRESSED_BYTES:
                raise BackupError("备份包解压体积超出安全上限 (2 GiB)。")
            if rel in member_names:
                raise BackupError(f"备份包包含重复文件: {rel}")
            member_names.add(rel)

        missing = _REQUIRED_MEMBERS - member_names
        if missing:
            raise BackupError(f"备份包缺少必要文件: {', '.join(sorted(missing))}")

        try:
            manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
        except Exception as exc:
            raise BackupError("backup_manifest.json 解析失败。") from exc

        if not isinstance(manifest, dict):
            raise BackupError("backup_manifest.json 必须为 JSON 对象。")
        if manifest.get("format") != BACKUP_FORMAT:
            raise BackupError(f"不支持的备份格式: {manifest.get('format')}")

        declared = manifest.get("files")
        if not isinstance(declared, dict):
            raise BackupError("backup_manifest.json 缺少 files 校验表。")

        expected_members = set(declared.keys()) | {"backup_manifest.json"}
        if member_names != expected_members:
            raise BackupError("备份包文件集合与清单不一致（疑似文件缺失或被篡改）。")

        for rel, spec in declared.items():
            if not (rel.startswith("vault/") or rel == "auth/auth.db" or rel == "state/app_state.json"):
                raise BackupError(f"备份包包含非法的受保护路径: {rel}")
            if not isinstance(spec, dict) or spec.get("size") != zf.getinfo(rel).file_size:
                raise BackupError(f"文件大小校验失败: {rel}")
            try:
                with zf.open(rel) as member:
                    digest = hashlib.file_digest(member, "sha256").hexdigest()
            except (zipfile.BadZipFile, RuntimeError) as exc:
                raise BackupError(f"无法读取备份文件: {rel}") from exc
            if digest != spec.get("sha256"):
                raise BackupError(f"SHA-256 完整性校验失败（文件已损坏或被篡改）: {rel}")

        return {
            "valid": True,
            "format": BACKUP_FORMAT,
            "created_at": manifest.get("created_at"),
            "active_version": manifest.get("active_version"),
            "file_count": len(declared),
            "uncompressed_bytes": total_uncompressed,
        }


def _rollback_restore(root: Path, work: Path) -> None:
    journal = work / "plan.json"
    plan = json.loads(journal.read_text(encoding="utf-8"))
    for rel, had_original in reversed(list(plan.items())):
        live = root / _safe_zip_relpath(rel)
        saved = work / "original" / rel
        if saved.exists() or not had_original:
            if live.exists():
                discard = work / "discard" / secrets.token_hex(8)
                discard.parent.mkdir(exist_ok=True)
                os.replace(live, discard)
            if saved.exists():
                os.replace(saved, live)
    journal.unlink()


def recover_pending_restore(root: Path) -> None:
    """Roll back an interrupted file switch before the Vault or SQLite files are opened."""
    work = root / _RESTORE_DIR
    if work.exists():
        with FileLock(str(root / "vault" / ".write.lock"), timeout=30):
            if (work / "plan.json").exists():
                _rollback_restore(root, work)
            shutil.rmtree(work, ignore_errors=True)


def _open_stores(state: Any) -> None:
    auth = UnifiedAuthService(state.data_root)
    try:
        index = SQLiteReadIndex(state.data_root / STATE_INDEX_PATH)
    except BaseException:
        auth.close()
        raise
    state.auth = auth
    state.index = index
    state.writer = RecordWriter(state.vault, index)


def _switch_restore_files(state: Any, work: Path) -> None:
    root = state.data_root
    incoming = work / "incoming"
    vault_files = {
        f"vault/{entry.name}"
        for vault in (root / "vault", incoming / "vault")
        for entry in vault.iterdir()
        if not entry.name.endswith(".lock")
    }
    db_files = (
        base + suffix for base in ("auth/auth.db", STATE_INDEX_PATH.as_posix()) for suffix in ("", "-wal", "-shm")
    )
    journal = work / "plan.json"
    state.auth.close()
    state.index.close()
    stores_open = False
    try:
        plan = {rel: (root / rel).exists() for rel in (*sorted(vault_files), *db_files)}
        pending = work / "plan.tmp"
        with pending.open("w", encoding="utf-8") as stream:
            json.dump(plan, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, journal)
        for rel, had_original in plan.items():
            target = root / rel
            replacement = incoming / rel
            if had_original:
                saved = work / "original" / rel
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, saved)
            if replacement.exists():
                os.replace(replacement, target)
        _open_stores(state)
        stores_open = True
        state._bootstrap_admin_client(state.admin_token)
        journal.unlink()
    except BaseException:
        if stores_open:
            state.auth.close()
            state.index.close()
        if journal.exists():
            _rollback_restore(root, work)
        _open_stores(state)
        raise


def restore_backup_archive(state: Any, zip_path: Path) -> dict[str, Any]:
    """Prepare the replacement and keep the live files recoverable until the switch commits."""
    verification = verify_backup_archive(zip_path)
    work = state.data_root / _RESTORE_DIR
    if work.exists():
        raise BackupError("存在未完成的恢复，请重启后再试。")
    work.mkdir()
    _harden_posix(work, 0o700)
    staging = work / "incoming"
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename == "backup_manifest.json":
                    continue
                rel = _safe_zip_relpath(info.filename)
                dest = staging / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, dest.open("wb") as target:
                    shutil.copyfileobj(source, target)

        try:
            with closing(sqlite3.connect(staging / "auth" / "auth.db")) as auth_db:
                if auth_db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise BackupError("备份的认证数据库完整性检查失败。")
                auth_db.execute("SELECT id FROM owner_account LIMIT 1").fetchone()
            app_state = json.loads((staging / "state" / "app_state.json").read_text(encoding="utf-8"))
            staged_index = staging / STATE_INDEX_PATH
            state.index.backup_to(staged_index)
            with closing(SQLiteReadIndex(staged_index)) as index:
                index.import_app_state(app_state)
                vault = VaultStore(staging / "vault")
                restored_ver = index.rebuild_from_vault(vault)
        except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            raise BackupError(f"备份数据无法恢复: {exc}") from exc

        was_worker_running = bool(state._worker_thread and state._worker_thread.is_alive())
        state.stop_background_worker(timeout=None)
        try:
            _switch_restore_files(state, work)
        finally:
            if was_worker_running and not (work / "plan.json").exists():
                state.start_background_worker()

        return {
            "restored": True,
            "active_version": restored_ver,
            "backup_created_at": verification["created_at"],
            "file_count": verification["file_count"],
        }
    finally:
        if not (work / "plan.json").exists():
            shutil.rmtree(work, ignore_errors=True)
