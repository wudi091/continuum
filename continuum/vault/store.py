from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from filelock import FileLock

from continuum.config import join_posix_relpath
from continuum.domain.models import (
    AssetRecord,
    BatchManifestEntry,
    CoverageWindow,
    EventRecord,
    MediaKind,
    StorageMode,
    VaultManifest,
)


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic"}
_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
_TEXT_EXTS = {".md", ".txt", ".log", ".csv", ".yaml", ".yml", ".toml", ".py"}
_JSON_EXTS = {".json", ".jsonl"}


def classify_media_kind(path: Path) -> tuple[MediaKind, str]:
    ext = path.suffix.lower()
    mime, _ = mimetypes.guess_type(str(path))
    if ext in _IMAGE_EXTS:
        return MediaKind.IMAGE, mime or "image/jpeg"
    if ext in _AUDIO_EXTS:
        return MediaKind.AUDIO, mime or "audio/mpeg"
    if ext in _VIDEO_EXTS:
        return MediaKind.VIDEO, mime or "video/mp4"
    if ext in _JSON_EXTS:
        return MediaKind.JSON, mime or "application/json"
    if ext in _TEXT_EXTS:
        return MediaKind.TEXT, mime or "text/plain"
    return MediaKind.BINARY, mime or "application/octet-stream"


def sha256_file_streaming(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute SHA256 by streaming 1 MB chunks (safe for multi-GB video/audio files)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class VaultStore:
    """Immutable local source of truth:
    - Managed small blobs (SHA256 content-addressed in vault/blobs/)
    - Zero-copy linked external media references (assets/vXXXXXX.jsonl)
    - Append-only bi-temporal event batches (events/vXXXXXX.jsonl)
    - Atomic manifest.json + sources.json
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.blobs_dir = self.root / "blobs"
        self.events_dir = self.root / "events"
        self.assets_dir = self.root / "assets"
        self.manifest_path = self.root / "manifest.json"
        self.sources_path = self.root / "sources.json"
        self.write_lock = FileLock(str(self.root / ".write.lock"), timeout=30)
        self.writer_queue = threading.RLock()
        self._manifest_cache: VaultManifest | None = None
        self._manifest_stamp: tuple[int, int, int] | None = None

        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        with self.write_lock:
            if not self.manifest_path.exists():
                self._write_manifest_atomic(VaultManifest())
            if not self.sources_path.exists():
                self._write_json_atomic(self.sources_path, {"watched_dirs": []})

    def put_blob(self, data: bytes, suffix: str = "") -> str:
        """Store raw bytes under SHA256 content-addressed path (idempotent)."""
        digest = hashlib.sha256(data).hexdigest()
        clean_suffix = suffix if (not suffix or suffix.startswith(".")) else f".{suffix}"
        subdir = self.blobs_dir / digest[:2]
        subdir.mkdir(parents=True, exist_ok=True)
        target = subdir / f"{digest}{clean_suffix}"
        with self.write_lock:
            if not target.exists():
                self._write_bytes_atomic(target, data)
        return f"sha256:{digest}"

    def make_managed_asset(self, data: bytes, filename: str) -> AssetRecord:
        """Store bytes into managed vault/blobs/ and return a full AssetRecord."""
        p = Path(filename)
        blob_id = self.put_blob(data, suffix=p.suffix)
        digest = blob_id.split(":", 1)[1]
        kind, mime = classify_media_kind(p)
        clean_suffix = p.suffix if (not p.suffix or p.suffix.startswith(".")) else f".{p.suffix}"
        return AssetRecord(
            asset_id=blob_id,
            storage_mode=StorageMode.MANAGED,
            media_kind=kind,
            mime_type=mime,
            filename=p.name,
            blob_relpath=f"blobs/{digest[:2]}/{digest}{clean_suffix}",
            size_bytes=len(data),
        )

    def build_linked_asset(self, external_path: Path | str) -> AssetRecord:
        """Create a zero-copy AssetRecord referencing an external file by streaming SHA256."""
        p = Path(external_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"External file not found: {p}")
        st = p.stat()
        digest = sha256_file_streaming(p)
        kind, mime = classify_media_kind(p)
        return AssetRecord(
            asset_id=f"sha256:{digest}",
            storage_mode=StorageMode.LINKED,
            media_kind=kind,
            mime_type=mime,
            filename=p.name,
            source_path=str(p),
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            captured_at=datetime.fromtimestamp(st.st_mtime, tz=timezone.utc),
        )

    def resolve_asset_path(self, asset: AssetRecord) -> Path | None:
        """Return actual on-disk path for either managed or linked asset (portable across OSes)."""
        if asset.storage_mode == StorageMode.MANAGED and asset.blob_relpath:
            p = join_posix_relpath(self.root, asset.blob_relpath)
            return p if p.exists() else None
        if asset.source_path:
            p = Path(asset.source_path)
            return p if p.exists() else None
        if asset.asset_id.startswith("sha256:"):
            digest = asset.asset_id.split(":", 1)[1]
            sub = self.blobs_dir / digest[:2]
            if sub.exists():
                matches = list(sub.glob(f"{digest}*"))
                if matches:
                    return matches[0]
        return None

    def register_source_dir(self, directory: Path | str, *, label: str = "") -> dict[str, object]:
        d = str(Path(directory).resolve())
        with self.write_lock:
            data = json.loads(self.sources_path.read_text(encoding="utf-8"))
            dirs: list[dict[str, object]] = data.get("watched_dirs", [])
            if not any(item.get("path") == d for item in dirs):
                dirs.append(
                    {
                        "path": d,
                        "label": label or Path(d).name,
                        "added_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                data["watched_dirs"] = dirs
                self._write_json_atomic(self.sources_path, data)
            return data

    def list_source_dirs(self) -> list[dict[str, object]]:
        data = json.loads(self.sources_path.read_text(encoding="utf-8"))
        return list(data.get("watched_dirs", []))

    def read_manifest(self) -> VaultManifest:
        return VaultManifest.model_validate_json(self.manifest_path.read_bytes())

    def _stamp(self) -> tuple[int, int, int]:
        stat = self.manifest_path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def _locked_manifest(self) -> VaultManifest:
        # Writers replace the file atomically, including commits by other backend processes.
        stamp = self._stamp()
        if self._manifest_cache is None or stamp != self._manifest_stamp:
            self._manifest_cache = self.read_manifest()
            self._manifest_stamp = stamp
        return self._manifest_cache

    def batches_after(self, version: int) -> list[BatchManifestEntry]:
        with self.write_lock:
            batches = self._locked_manifest().batches
            if version and (version > len(batches) or batches[version - 1].version_id != version):
                return [entry for entry in batches if entry.version_id > version]
            return batches[version:]

    def commit_batch(
        self,
        events: Iterable[EventRecord],
        coverage_windows: list[CoverageWindow] | None = None,
        assets: Iterable[AssetRecord] | None = None,
    ) -> BatchManifestEntry:
        """Append immutable event & optional asset batches and advance archive_version atomically."""
        with self.write_lock:
            manifest = self._locked_manifest()
            next_version = manifest.latest_version + 1
            event_list = list(events)
            asset_list = list(assets) if assets is not None else []

            normalized_events = [
                ev.model_copy(update={"archive_version": next_version}) for ev in event_list
            ]
            batch_relpath = f"events/v{next_version:06d}.jsonl"
            batch_abs = self.root / batch_relpath
            ev_lines = [ev.model_dump_json() for ev in normalized_events]
            ev_content = ("\n".join(ev_lines) + ("\n" if ev_lines else "")).encode("utf-8")
            batch_sha256 = hashlib.sha256(ev_content).hexdigest()
            self._write_bytes_atomic(batch_abs, ev_content)

            assets_relpath: str | None = None
            assets_sha256: str | None = None
            if asset_list:
                normalized_assets = [
                    a.model_copy(update={"archive_version": next_version}) for a in asset_list
                ]
                assets_relpath = f"assets/v{next_version:06d}.jsonl"
                a_abs = self.root / assets_relpath
                a_lines = [a.model_dump_json() for a in normalized_assets]
                a_content = ("\n".join(a_lines) + "\n").encode("utf-8")
                assets_sha256 = hashlib.sha256(a_content).hexdigest()
                self._write_bytes_atomic(a_abs, a_content)

            entry = BatchManifestEntry(
                version_id=next_version,
                batch_relpath=batch_relpath,
                batch_sha256=batch_sha256,
                event_count=len(normalized_events),
                assets_relpath=assets_relpath,
                assets_sha256=assets_sha256,
                asset_count=len(asset_list),
                committed_at=datetime.now(timezone.utc),
                coverage_windows=coverage_windows or [],
            )
            updated = manifest.model_copy(update={
                "batches": [*manifest.batches, entry.model_copy(deep=True)], "latest_version": next_version,
            })
            self._write_manifest_atomic(updated)
            self._manifest_cache = updated
            self._manifest_stamp = self._stamp()
            return entry

    def read_batch_events(self, entry: BatchManifestEntry) -> list[EventRecord]:
        batch_abs = join_posix_relpath(self.root, entry.batch_relpath)
        raw_bytes = batch_abs.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != entry.batch_sha256:
            raise ValueError(
                f"Checksum mismatch for {entry.batch_relpath}: expected {entry.batch_sha256}, got {actual_sha}"
            )
        events: list[EventRecord] = []
        for line in raw_bytes.decode("utf-8").splitlines():
            if line.strip():
                events.append(EventRecord.model_validate_json(line))
        return events

    def read_batch_assets(self, entry: BatchManifestEntry) -> list[AssetRecord]:
        if not entry.assets_relpath:
            return []
        a_abs = join_posix_relpath(self.root, entry.assets_relpath)
        raw_bytes = a_abs.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if entry.assets_sha256 and actual_sha != entry.assets_sha256:
            raise ValueError(
                f"Asset checksum mismatch for {entry.assets_relpath}: expected {entry.assets_sha256}, got {actual_sha}"
            )
        assets: list[AssetRecord] = []
        for line in raw_bytes.decode("utf-8").splitlines():
            if line.strip():
                assets.append(AssetRecord.model_validate_json(line))
        return assets

    @staticmethod
    def _write_bytes_atomic(path: Path, data: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _write_manifest_atomic(self, manifest: VaultManifest) -> None:
        self._write_bytes_atomic(self.manifest_path, manifest.model_dump_json().encode("utf-8"))

    @classmethod
    def _write_json_atomic(cls, path: Path, data: object) -> None:
        encoded = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        cls._write_bytes_atomic(path, encoded)
