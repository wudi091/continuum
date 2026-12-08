from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from continuum.domain.models import AsyncJobRecord
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.vault.store import VaultStore


JobHandler = Callable[[AsyncJobRecord], None]


@dataclass
class WorkerRunStats:
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    dead_lettered: int = 0


class AsyncJobWorker:
    """Reliable, crash-recoverable async queue worker backed by SQLite/PG `async_jobs`."""

    def __init__(
        self,
        *,
        vault: VaultStore,
        index: SQLiteReadIndex,
        cache_dir: Path | str,
        embedder: Any | None = None,
        provider: Any | None = None,
    ) -> None:
        self.vault = vault
        self.index = index
        self.cache_dir = Path(cache_dir)
        self.thumbs_dir = self.cache_dir / "thumbs"
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.provider = provider
        self.last_indexed_count = 0
        self._handlers: dict[str, JobHandler] = {}
        self._register_builtin_handlers()

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    def _register_builtin_handlers(self) -> None:
        self.register_handler("thumb", self._handle_thumb)
        self.register_handler("embed", self._handle_embed)
        self.register_handler("enrich", self._handle_enrich)

    def _handle_thumb(self, job: AsyncJobRecord) -> None:
        if not job.asset_id:
            raise ValueError("thumb job missing asset_id")
        asset = self.index.get_asset(job.asset_id)
        if asset is None:
            raise FileNotFoundError(f"Asset not found in index: {job.asset_id}")
        src_path = self.vault.resolve_asset_path(asset)
        if src_path is None:
            raise FileNotFoundError(f"Asset file missing on disk: {asset.source_path}")

        from PIL import Image

        digest = asset.asset_id.split(":", 1)[1]
        sub = self.thumbs_dir / digest[:2]
        sub.mkdir(parents=True, exist_ok=True)
        out_path = sub / f"{digest}.jpg"
        tmp_path = out_path.with_suffix(".jpg.tmp")

        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((320, 320))
            rgb.save(tmp_path, format="JPEG", quality=82)
        os.replace(tmp_path, out_path)
        self.index.update_asset_thumb(asset.asset_id, f"thumbs/{digest[:2]}/{digest}.jpg")

    def _handle_embed(self, job: AsyncJobRecord) -> None:
        if self.embedder is None:
            raise RuntimeError("No embedder configured on worker")
        self.last_indexed_count += self.index.index_embeddings(self.embedder)

    def _handle_enrich(self, job: AsyncJobRecord) -> None:
        if self.provider is None:
            raise RuntimeError("No local LLM provider configured on worker")
        self.index.enrich_missing_events(self.provider)

    def run_once(
        self,
        *,
        job_types: list[str] | None = None,
        stale_timeout_sec: int = 300,
    ) -> tuple[bool, AsyncJobRecord | None]:
        job = self.index.claim_next_job(
            job_types=job_types, stale_timeout_sec=stale_timeout_sec
        )
        if job is None:
            return False, None

        handler = self._handlers.get(job.job_type)
        if handler is None:
            self.index.fail_job(job.job_id, f"No handler registered for job_type={job.job_type}")
            return True, job

        try:
            handler(job)
            self.index.complete_job(job.job_id)
        except Exception as exc:
            self.index.fail_job(job.job_id, str(exc))
        return True, job

    def drain(
        self,
        *,
        job_types: list[str] | None = None,
        max_jobs: int = 100,
        stale_timeout_sec: int = 300,
    ) -> WorkerRunStats:
        stats = WorkerRunStats()
        self.last_indexed_count = 0
        for _ in range(max_jobs):
            claimed, job = self.run_once(
                job_types=job_types, stale_timeout_sec=stale_timeout_sec
            )
            if not claimed or job is None:
                break
            stats.processed += 1
            refreshed = next(
                (j for j in self.index.list_jobs() if j.job_id == job.job_id), None
            )
            if refreshed is None:
                continue
            if refreshed.status == "done":
                stats.succeeded += 1
            elif refreshed.status == "dead":
                stats.failed += 1
                stats.dead_lettered += 1
            else:
                stats.failed += 1
        return stats
