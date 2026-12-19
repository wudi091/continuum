from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from continuum.api.aggregation import AggregateRequest, aggregate
from continuum.api.auth_routes import _request_origin_and_rp, _request_public_url, register_auth_routes
from continuum.api.mcp_routes import register_mcp_routes
from continuum.api.backup import (
    BackupError,
    backups_dir,
    create_backup_archive,
    list_backups,
    recover_pending_restore,
    restore_backup_archive,
    validate_backup_name,
    verify_backup_archive,
)
from continuum.api.realtime import RealtimeHub, format_sse
from continuum.auth.service import (
    MAX_SERVICE_TOKEN_TTL_DAYS,
    SESSION_TTL_HOURS,
    AuthError,
    UnifiedAuthService,
    validate_redirect_uri,
)
from continuum.auth.store import to_iso, utcnow
from continuum.config import default_data_dir, default_models_dir
from continuum.domain.models import (
    AppClientRecord,
    AssetRecord,
    EventRecord,
    EvidenceRef,
    PrivacyLevel,
    RecordRole,
    SourceKind,
    StorageMode,
    TimePrecision,
)
from continuum.domain.table_schema import EvidenceState, InstallationConflict, InvalidRecord, RecordConflict, TableDefinition
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.devices import Device
from continuum.mcp_server.gateway import ALL_MCP_TOOL_NAMES, ContinuumMCPGateway
from continuum.records import RecordWriter
from continuum.retrieval.calendar import search_bound, search_range, search_timezone
from continuum.retrieval.intent_reader import SearchIntentReader, SearchModel
from continuum.retrieval.query_planner import build_table_catalog, execute_unified_plan, prewarm_messages, table_label
from continuum.retrieval.query_templates import (
    list_preset_templates,
    match_preset_template,
    resolve_explicit_template,
)
from continuum.retrieval.record_search import fallback_search
from continuum.retrieval.table_relations import expand_serialized_records, reverse_search_via_relations
from continuum.retrieval.search_answer import should_synthesize_answer, synthesize_answer
from continuum.retrieval.search_models import SearchModelError, SearchModels
from continuum.retrieval.source_evidence import EvidenceMode, EvidenceSource, SourceEvidenceReader, recap, select_subjects, verdict
from continuum.retrieval.structured_runtime import PlanningUnavailable, StructuredPlanner
from continuum.vault.store import VaultStore, classify_media_kind
from continuum.worker.runner import AsyncJobWorker


_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_SHA256_BLOB_RE = re.compile(r"^sha256:([0-9a-f]{64})$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _parse_iso_dt(raw: str, *, end_of_day: bool = False) -> datetime:
    s = raw.strip()
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            if end_of_day:
                return dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            return dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid ISO datetime: {raw}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_identifier(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not _ID_RE.match(cleaned):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid {field_name}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$",
        )
    return cleaned


def _parse_roles(raw_roles: list[str] | None) -> list[RecordRole] | None:
    if raw_roles is None:
        return None
    out: list[RecordRole] = []
    for item in raw_roles:
        try:
            out.append(RecordRole(item.strip().lower()))
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid role '{item}': expected one of fact, entity, catalog",
            ) from exc
    return out


# ---------------- Request Schemas ----------------


SESSION_COOKIE_NAME = "continuum_session"


def _validate_mcp_tools(raw_tools: list[str] | None) -> list[str] | None:
    if raw_tools is None:
        return None
    valid_set = set(ALL_MCP_TOOL_NAMES)
    cleaned: list[str] = []
    for item in raw_tools:
        name = item.strip()
        if name not in valid_set:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown MCP tool '{name}'; allowed tools: {list(ALL_MCP_TOOL_NAMES)}",
            )
        if name not in cleaned:
            cleaned.append(name)
    # Preserve canonical tool order
    return [t for t in ALL_MCP_TOOL_NAMES if t in set(cleaned)]


def _validate_writable_tables(raw: list[str] | None) -> list[str] | None:
    if raw is None:
        return None
    cleaned: set[str] = set()
    for item in raw:
        parts = str(item).strip().split("/")
        if len(parts) != 2:
            raise HTTPException(status_code=422, detail=f"Invalid writable_tables entry '{item}': expected 'domain/kind'")
        dom = _validate_identifier(parts[0], "domain")
        kind = _validate_identifier(parts[1], "kind")
        cleaned.add(f"{dom}/{kind}")
    return sorted(cleaned)


class CreateAppRequest(BaseModel):
    app_id: str
    name: str = Field(min_length=1, max_length=120)
    client_kind: Literal["app", "mcp"] = "app"
    allowed_domains: list[str] | None = None
    writable_domains: list[str] | None = None
    writable_tables: list[str] | None = None
    allowed_mcp_tools: list[str] | None = None
    max_privacy_level: int = Field(default=1, ge=0, le=2)
    can_write: bool = True
    is_admin: bool = False
    redirect_uris: list[str] = Field(default_factory=list)
    require_dpop: bool = True
    issue_service_token: bool | None = None
    service_token_ttl_days: int = Field(default=30, ge=1, le=MAX_SERVICE_TOKEN_TTL_DAYS)


class UpdateAppRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    allowed_domains: list[str] | None = None
    writable_domains: list[str] | None = None
    writable_tables: list[str] | None = None
    allowed_mcp_tools: list[str] | None = None
    max_privacy_level: int | None = Field(default=None, ge=0, le=2)
    can_write: bool | None = None


class InstallAppRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    domain: str
    tables: dict[str, TableDefinition] = Field(default_factory=dict)
    max_privacy_level: PrivacyLevel = PrivacyLevel.L1_CONTROLLED
    can_write: bool = True
    redirect_uris: list[str] = Field(default_factory=list)
    require_dpop: bool = True
    issue_service_token: bool | None = None
    service_token_ttl_days: int = Field(default=30, ge=1, le=MAX_SERVICE_TOKEN_TTL_DAYS)


class CreateRecordRequest(BaseModel):
    domain: str = Field(min_length=1, max_length=64)
    kind: str = Field(min_length=1, max_length=64)
    role: RecordRole = RecordRole.FACT
    entity_id: str | None = None
    local_id: str | None = Field(
        default=None, min_length=1, max_length=256,
        description="Stable source key scoped to domain and kind. Use the returned entity_id for references and edits.",
    )
    occurred_at: str | None = None
    occurred_end: str | None = None
    time_precision: TimePrecision = TimePrecision.SECOND
    source_id: str | None = None
    source_kind: SourceKind = SourceKind.AUTHORITATIVE
    privacy_level: int | None = Field(default=None, ge=0, le=2)
    data: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    summary: str = ""
    idempotency_key: str | None = None


class UpdateRecordRequest(BaseModel):
    domain: str | None = Field(default=None, min_length=1, max_length=64)
    kind: str | None = Field(default=None, min_length=1, max_length=64)
    role: RecordRole | None = None
    occurred_at: str | None = None
    occurred_end: str | None = None
    time_precision: TimePrecision | None = None
    privacy_level: int | None = Field(default=None, ge=0, le=2)
    data: dict[str, Any] | None = None
    merge: bool = True
    unset_keys: list[str] = Field(default_factory=list)
    tags: list[str] | None = None
    evidence_refs: list[EvidenceRef] | None = None
    summary: str | None = None
    expected_revision: int | None = Field(default=None, ge=1)


class QueryRecordsRequest(BaseModel):
    domains: list[str] | None = None
    roles: list[str] | None = None
    kind: str | None = None
    kinds: list[str] | None = None
    source_id: str | None = None
    where: dict[str, Any] | None = None
    tags: list[str] | None = None
    q: str | None = None
    start: str | None = None
    end: str | None = None
    since_version: int | None = Field(default=None, ge=0)
    version: int | None = Field(default=None, ge=1)
    sort: str = "-occurred_at"
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)
    expand_relations: bool = False


class KVPutRequest(BaseModel):
    value: Any


class SearchRequest(BaseModel):
    query: str = Field(default="", max_length=500)
    template: str | None = Field(default=None, max_length=128, description="Explicit preset template ID (Stage 1)")
    template_params: dict[str, Any] = Field(default_factory=dict, description="Optional parameters for preset template")
    previous_query: str | None = Field(default=None, max_length=500)
    kind: str | None = Field(default=None, min_length=1, max_length=64)
    start: str | None = None
    end: str | None = None
    timezone: str = Field(default="UTC", description="IANA timezone for calendar phrases and local timestamps")
    evidence: EvidenceState | Literal["any"] | None = Field(
        default=None, description="Required source-declared action state. Omit to infer, or use any for topic search."
    )
    domains: list[str] | None = None
    include_reference: bool = False
    roles: list[str] | None = None  # Deprecated legacy filter; table reference_only now governs default search scope
    top_k: int = Field(default=10, ge=1, le=50)
    version: int | None = Field(default=None, ge=1)
    lexical_only: bool = False
    expand_relations: bool = True
    related_query: str | None = Field(default=None, max_length=200)
    related_where: dict[str, Any] | None = None
    relation: str | None = Field(default=None, max_length=64)
    include_trace: bool = False


class EvidenceSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: EvidenceMode = "answer"
    group_by: str | None = Field(default=None, max_length=64, description="Visible data field identifying a shared subject")
    start: str | None = None
    end: str | None = None
    timezone: str = "UTC"
    domains: list[str] | None = None
    roles: list[str] | None = None
    version: int | None = Field(default=None, ge=1)


class SearchModelDownloadRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class SearchModelActivationRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=1024)
    device: Device = "auto"


# ---------------- Runtime Container ----------------


class UnifiedBackendState:
    """Self-hosted multi-app personal backend with a single Vault-backed record truth."""

    def __init__(
        self,
        data_root: Path,
        *,
        models_dir: Path | None = None,
        admin_token: str | None = None,
        enable_semantic_search: bool = True,
        enable_background_worker: bool = True,
        worker_poll_interval: float = 2.0,
        embedder: Any | None = None,
        reranker: Any | None = None,
        search_model: SearchModel | None = None,
        max_blob_bytes: int = 50 * 1024 * 1024,
    ) -> None:
        self.data_root = data_root.expanduser().resolve()
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.models_dir = (models_dir or default_models_dir()).expanduser().resolve()
        self.max_blob_bytes = max_blob_bytes
        self.enable_semantic_search = enable_semantic_search
        self.enable_background_worker = enable_background_worker
        self.worker_poll_interval = max(0.05, float(worker_poll_interval))

        recover_pending_restore(self.data_root)
        self.vault = VaultStore(self.data_root / "vault")
        self.index = SQLiteReadIndex.open_backend(self.data_root, self.vault)
        self.auth = UnifiedAuthService(self.data_root)
        self.realtime = RealtimeHub()
        self.writer = RecordWriter(self.vault, self.index)
        self.index.sync_from_vault(self.vault)

        with self.vault.write_lock:
            self.admin_token = self._bootstrap_admin_client(admin_token)
        self._retrieval_lock = threading.Lock()
        self._index_op_lock = threading.Lock()
        self._injected_retrieval = embedder is not None or reranker is not None
        self._retrieval_initialized = self._injected_retrieval
        def configured_search_reader() -> SearchIntentReader | None:
            if (
                os.environ.get("CONTINUUM_SEARCH_ENDPOINT", "").strip()
                or os.environ.get("CONTINUUM_SEARCH_MODEL", "").strip()
                or (enable_semantic_search and not self._injected_retrieval)
            ):
                return SearchIntentReader.discover(self.models_dir)
            return None

        self.search_models = SearchModels(
            self.models_dir, self.data_root / "search-model.txt", configured_search_reader, search_model,
        )
        self._embedder: Any | None = embedder
        self._reranker: Any | None = reranker

        self._worker_stop = threading.Event()
        self._worker_wake = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._worker_last_run_at: str | None = None
        self._worker_last_indexed_count: int = 0
        self._worker_total_indexed: int = 0
        self._worker_last_error: str | None = None

    def has_embedding_engine(self) -> bool:
        if not self.enable_semantic_search:
            return False
        if self._embedder is not None:
            return True
        return (self.models_dir / "embeddings" / "bge-small-zh-v1.5" / "model.onnx").is_file()

    def has_reranker_engine(self) -> bool:
        if not self.enable_semantic_search:
            return False
        if self._reranker is not None:
            return True
        return (self.models_dir / "reranker" / "bge-reranker-base" / "model.onnx").is_file()

    def _bootstrap_admin_client(self, explicit_token: str | None) -> str | None:
        """Ensure the built-in admin app identity exists without ever writing plaintext keys to disk.

        By default, admin access uses Unified Auth (Passkey / Argon2id + TOTP -> HttpOnly Cookie + CSRF).
        An explicit `admin_token` argument or `CONTINUUM_ADMIN_TOKEN` env var is only honored when provided.
        """
        token = (explicit_token or os.environ.get("CONTINUUM_ADMIN_TOKEN") or "").strip()
        token_hash = _hash_token(token) if token else f"disabled_static_key:{secrets.token_hex(32)}"
        self.index.upsert_admin_client(
            app_id="admin",
            name="Continuum 管理台",
            token_hash=token_hash,
        )
        return token or None

    def get_retrieval_models(self) -> tuple[Any | None, Any | None]:
        """Lazily load local ONNX embedder & reranker on first semantic search or worker pass."""
        if not self.enable_semantic_search:
            return None, None
        if self._retrieval_initialized:
            return self._embedder, self._reranker
        with self._retrieval_lock:
            if self._retrieval_initialized:
                return self._embedder, self._reranker
            emb_dir = self.models_dir / "embeddings" / "bge-small-zh-v1.5"
            rr_dir = self.models_dir / "reranker" / "bge-reranker-base"
            if (emb_dir / "model.onnx").is_file():
                from continuum.retrieval.embedder import LocalONNXEmbedder

                self._embedder = LocalONNXEmbedder(emb_dir)
            if (rr_dir / "model.onnx").is_file():
                from continuum.retrieval.reranker import LocalONNXReranker

                self._reranker = LocalONNXReranker(rr_dir)
            self._retrieval_initialized = True
            return self._embedder, self._reranker

    def start_background_worker(self) -> None:
        if not self.enable_background_worker or not self.has_embedding_engine():
            return
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._worker_stop.clear()
        self._worker_wake.set()
        self._worker_thread = threading.Thread(
            target=self._embedding_worker_loop,
            name="continuum-embed-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def notify_embedding_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_wake.set()

    def stop_background_worker(self, timeout: float | None = 5.0) -> None:
        self._worker_stop.set()
        self._worker_wake.set()
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._worker_thread = None

    def _drain_embeddings_once(self) -> int:
        embedder, _ = self.get_retrieval_models()
        if embedder is None:
            return 0
        with self._index_op_lock:
            indexed = 0
            worker = AsyncJobWorker(
                vault=self.vault,
                index=self.index,
                cache_dir=self.data_root / "cache",
                embedder=embedder,
            )
            stats = worker.drain(job_types=["embed"], max_jobs=200)
            if stats.processed > 0:
                indexed += worker.last_indexed_count
            # Catch up any active records that predate job enqueueing (e.g. startup/rebuild)
            if stats.processed < 200 and self.index.has_embedding_work():
                indexed += self.index.index_embeddings(embedder)
            self._worker_last_run_at = to_iso(utcnow())
            self._worker_last_indexed_count = indexed
            self._worker_total_indexed += indexed
            self._worker_last_error = None
            return indexed

    def _embedding_worker_loop(self) -> None:
        while not self._worker_stop.is_set():
            try:
                if self.index.has_embedding_work():
                    self._drain_embeddings_once()
            except Exception as exc:
                self._worker_last_error = str(exc)
            self._worker_wake.wait(timeout=self.worker_poll_interval)
            self._worker_wake.clear()

    def run_embedding_sync(self, *, force: bool = False) -> dict[str, Any]:
        if not self.has_embedding_engine():
            raise RuntimeError("Semantic embedding model is not enabled or not found on disk")
        embedder, _ = self.get_retrieval_models()
        if embedder is None:
            raise RuntimeError("Semantic embedding model failed to initialize")
        t0 = time.perf_counter()
        with self._index_op_lock:
            cleared = self.index.clear_embeddings() if force else 0
            indexed = self.index.index_embeddings(embedder)
            worker = AsyncJobWorker(
                vault=self.vault,
                index=self.index,
                cache_dir=self.data_root / "cache",
                embedder=embedder,
            )
            worker.drain(job_types=["embed"], max_jobs=200)
            self._worker_last_run_at = to_iso(utcnow())
            self._worker_last_indexed_count = indexed
            self._worker_total_indexed += indexed
            self._worker_last_error = None
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "cleared_count": cleared,
            "indexed_count": indexed,
            "elapsed_ms": elapsed_ms,
            "embedding": self.get_embedding_status(),
        }

    def get_embedding_status(self) -> dict[str, Any]:
        stats = self.index.get_embedding_stats()
        total = stats["total_indexable"]
        indexed = stats["indexed_count"]
        coverage_pct = round((indexed / total) * 100.0, 1) if total > 0 else 100.0
        return {
            **stats,
            "coverage_pct": coverage_pct,
            "enabled": self.enable_semantic_search,
            "embedder_ready": self.has_embedding_engine(),
            "reranker_ready": self.has_reranker_engine(),
            "embedder_model": "bge-small-zh-v1.5" if self.has_embedding_engine() else None,
            "reranker_model": "bge-reranker-base" if self.has_reranker_engine() else None,
            "embedder_provider": getattr(self._embedder, "provider", None),
            "reranker_provider": getattr(self._reranker, "provider", None),
            "worker_running": bool(self._worker_thread is not None and self._worker_thread.is_alive()),
            "last_run_at": self._worker_last_run_at,
            "last_indexed_count": self._worker_last_indexed_count,
            "total_indexed": self._worker_total_indexed,
            "last_error": self._worker_last_error,
        }

    @property
    def intent_reader(self) -> SearchIntentReader | None:
        return self.search_models.reader

    @intent_reader.setter
    def intent_reader(self, reader: SearchIntentReader | None) -> None:
        self.search_models.reader = reader

    def close(self) -> None:
        self.stop_background_worker()
        self.search_models.close()
        if not self._injected_retrieval:
            if self._embedder is not None and hasattr(self._embedder, "close"):
                self._embedder.close()
                self._embedder = None
            if self._reranker is not None and hasattr(self._reranker, "close"):
                self._reranker.close()
                self._reranker = None
        self.auth.close()
        self.index.close()


# ---------------- Authorization & Serialization Helpers ----------------


def _resolve_read_domains(app: AppClientRecord, requested: list[str] | None) -> list[str] | None:
    if app.allowed_domains is None:
        return requested
    allowed_set = set(app.allowed_domains)
    if requested is None:
        return list(app.allowed_domains)
    unauthorized = [d for d in requested if d not in allowed_set]
    if unauthorized:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"App '{app.app_id}' is not permitted to access domains: {unauthorized}",
        )
    return requested


def _assert_can_write(app: AppClientRecord, *, domain: str, privacy_level: PrivacyLevel) -> None:
    if not app.can_write:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"App '{app.app_id}' has read-only access",
        )
    if app.allowed_domains is not None and domain not in app.allowed_domains:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"App '{app.app_id}' is not permitted to write domain '{domain}'",
        )
    if privacy_level < app.max_privacy_level:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"App '{app.app_id}' has privacy floor L{int(app.max_privacy_level)} "
                f"and cannot write L{int(privacy_level)} records"
            ),
        )


def _assert_kv_access(app: AppClientRecord, namespace: str, *, write: bool) -> str:
    ns = _validate_identifier(namespace, "namespace")
    if not app.is_admin and ns != app.app_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"App '{app.app_id}' may only access KV namespace '{app.app_id}'",
        )
    if write and not app.can_write:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"App '{app.app_id}' has read-only access",
        )
    return ns


def _serialize_record(ev: EventRecord, app: AppClientRecord) -> tuple[dict[str, Any], int]:
    """Serialize an EventRecord into the unified frontend Record shape under caller privacy rules."""
    sanitized, redacted = ContinuumMCPGateway._sanitize_event_for_caller(ev, app.max_privacy_level)
    schema_fields = {} if ev.schema_version is None else {"schema_version": ev.schema_version}
    if app.max_privacy_level >= PrivacyLevel.L2_AGGREGATE:
        return (
            {
                "entity_id": sanitized["entity_id"],
                "event_id": sanitized["event_id"],
                "revision": sanitized["revision"],
                "role": sanitized["record_role"],
                "archive_version": sanitized["archive_version"],
                "domain": sanitized["domain"],
                "kind": sanitized["event_type"],
                "occurred_at": sanitized["event_time_start"],
                "privacy_level": sanitized["privacy_level"],
                "data": sanitized["payload"],
                **schema_fields,
            },
            redacted,
        )

    return (
        {
            "entity_id": sanitized["entity_id"],
            "event_id": sanitized["event_id"],
            "revision": sanitized["revision"],
            "role": sanitized["record_role"],
            "archive_version": sanitized["archive_version"],
            "domain": sanitized["domain"],
            "kind": sanitized["event_type"],
            "occurred_at": sanitized["event_time_start"],
            "occurred_end": ev.event_time_end.isoformat(),
            "time_precision": ev.time_precision.value,
            "source_id": sanitized["source_id"],
            "source_kind": sanitized["source_kind"],
            "privacy_level": sanitized["privacy_level"],
            "is_tombstone": ev.is_tombstone,
            "tags": sanitized["tags"],
            "summary": sanitized["text_summary"],
            "data": sanitized["payload"],
            "evidence_refs": sanitized["evidence_refs"],
            **schema_fields,
        },
        redacted,
    )


# ---------------- FastAPI Factory ----------------


def create_backend_app(
    data_root: Path | str | None = None,
    *,
    models_dir: Path | str | None = None,
    admin_token: str | None = None,
    cors_origins: list[str] | None = None,
    enable_semantic_search: bool = True,
    enable_background_worker: bool = True,
    worker_poll_interval: float = 2.0,
    embedder: Any | None = None,
    reranker: Any | None = None,
    search_model: SearchModel | None = None,
    evidence_model: SearchModel | None = None,
    structured_prewarm: bool = False,
    structured_timeout: float | None = None,
    structured_record_limit: int = 2048,
    max_blob_bytes: int = 50 * 1024 * 1024,
) -> FastAPI:
    if structured_timeout is None:
        structured_timeout = 90.0
    if not 0 < structured_timeout < float("inf") or structured_record_limit < 1:
        raise ValueError("Structured search needs a positive timeout and record limit")
    root_path = Path(data_root) if data_root is not None else default_data_dir()
    m_path = Path(models_dir) if models_dir is not None else default_models_dir()

    state = UnifiedBackendState(
        root_path,
        models_dir=m_path,
        admin_token=admin_token,
        enable_semantic_search=enable_semantic_search,
        enable_background_worker=enable_background_worker,
        worker_poll_interval=worker_poll_interval,
        embedder=embedder,
        reranker=reranker,
        search_model=search_model,
        max_blob_bytes=max_blob_bytes,
    )
    evidence_reader = SourceEvidenceReader(evidence_model) if evidence_model is not None else None

    def complete_search_json(messages, schema, *, max_tokens):
        reader = evidence_reader or state.intent_reader
        return reader.complete_json(messages, schema, max_tokens=max_tokens) if reader else None

    planner = StructuredPlanner(complete_search_json, structured_timeout)

    def build_prewarm_messages() -> list[dict[str, str]]:
        tables = state.index.list_table_schemas(None)
        stats = state.index.table_catalog_stats(
            roles=[RecordRole.FACT, RecordRole.ENTITY],
            max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
        )
        return prewarm_messages(build_table_catalog(tables, stats=stats))

    prewarm_fn = build_prewarm_messages if structured_prewarm else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.start_background_worker()
        try:
            restored = state.search_models.restore(planner, prewarm_messages=prewarm_fn)
            if not restored and structured_prewarm and state.intent_reader:
                planner.prewarm_reader(state.intent_reader, prefix_messages=prewarm_fn)
            yield
        finally:
            await run_in_threadpool(planner.close)
            await run_in_threadpool(state.close)

    app = FastAPI(
        title="Continuum Unified Personal Backend",
        version="1.0.0",
        description=(
            "Self-hosted, local-first personal BaaS: unified Vault-backed records "
            "(fact/entity/catalog), fixed entity_id with optimistic locking & history, "
            "multi-app scoped tokens, per-app KV, SHA256 blobs, and role-filtered hybrid search."
        ),
        lifespan=lifespan,
    )
    app.state.backend = state

    restoring = False
    active_requests = 0
    requests_drained = asyncio.Event()
    requests_drained.set()

    def enter_state_request() -> bool:
        nonlocal active_requests
        if restoring:
            return False
        active_requests += 1
        if active_requests > 1:
            requests_drained.clear()
        return True

    def leave_state_request() -> None:
        nonlocal active_requests
        active_requests -= 1
        if active_requests <= 1:
            requests_drained.set()

    @app.middleware("http")
    async def isolate_restore(request: Request, call_next):
        if not enter_state_request():
            return JSONResponse({"detail": "Backup restore in progress"}, status_code=503, headers={"Retry-After": "1"})
        try:
            return await call_next(request)
        finally:
            leave_state_request()

    admin_dir = Path(__file__).with_name("static") / "admin"
    sdk_file = Path(__file__).with_name("static") / "sdk" / "continuum.js"
    admin_assets = StaticFiles(directory=admin_dir / "assets")
    app.mount("/assets", admin_assets, name="admin-assets")
    app.mount("/admin/assets", admin_assets)

    @app.get("/sdk/continuum.js", include_in_schema=False)
    def serve_frontend_sdk() -> FileResponse:
        return FileResponse(
            sdk_file,
            media_type="application/javascript; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )

    def console_page(filename: str) -> FileResponse:
        return FileResponse(admin_dir / filename, headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            ),
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/", include_in_schema=False)
    def admin_console() -> FileResponse:
        return console_page("index.html")

    @app.get("/search", include_in_schema=False)
    def archive_search() -> FileResponse:
        return console_page("search.html")

    @app.get("/admin", include_in_schema=False)
    @app.get("/admin/", include_in_schema=False)
    def redirect_legacy_admin(request: Request) -> RedirectResponse:
        query = request.url.query
        return RedirectResponse(f"/?{query}" if query else "/", headers={"Cache-Control": "no-store"})

    if cors_origins is None:
        raw_cors = os.environ.get("CONTINUUM_CORS_ORIGINS", "*").strip()
        origins = [o.strip() for o in raw_cors.split(",") if o.strip()] or ["*"]
    else:
        origins = cors_origins

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["ETag", "Content-Range", "Accept-Ranges", "DPoP-Nonce", "WWW-Authenticate"],
    )

    # -------- Unified Auth Dependencies (DPoP / OAuth 2.1 / Service Token / HttpOnly Cookie + CSRF) --------

    def _set_session_cookie(response: Response, request: Request, raw_cookie: str) -> None:
        origin, _ = _request_origin_and_rp(request)
        is_https = origin.startswith("https://")
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=raw_cookie,
            max_age=SESSION_TTL_HOURS * 3600,
            path="/",
            httponly=True,
            secure=is_https,
            samesite="lax",
        )

    def _clear_session_cookie(response: Response, request: Request) -> None:
        origin, _ = _request_origin_and_rp(request)
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/",
            httponly=True,
            secure=origin.startswith("https://"),
            samesite="lax",
        )

    def _expected_origin(request: Request) -> str:
        origin, _ = _request_origin_and_rp(request)
        return origin

    def _verify_csrf(request: Request, session: dict[str, Any]) -> None:
        if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
            return
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF protection rejected cross-site request",
            )
        origin_hdr = (request.headers.get("origin") or "").strip().rstrip("/")
        if origin_hdr and origin_hdr != _expected_origin(request):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF protection rejected mismatched Origin header",
            )
        csrf_hdr = (request.headers.get("x-continuum-csrf") or "").strip()
        if not csrf_hdr or not hmac.compare_digest(csrf_hdr, str(session["csrf_token"])):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing or invalid X-Continuum-CSRF header",
            )

    bearer = HTTPBearer(auto_error=False)

    def _authenticate_request(request: Request, *, continuing_stream: bool = False) -> AppClientRecord:
        request.state.oauth_scopes = None
        auth_header = (request.headers.get("authorization") or "").strip()
        ip_addr = request.client.host if request.client else "unknown"
        ua = request.headers.get("user-agent", "")

        if auth_header:
            parts = auth_header.split(None, 1)
            if len(parts) != 2 or not parts[1].strip():
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Malformed Authorization header",
                    headers={"WWW-Authenticate": "DPoP, Bearer"},
                )
            scheme, raw_token = parts[0].lower(), parts[1].strip()

            if scheme not in {"dpop", "bearer"}:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=f"Unsupported Authorization scheme: {parts[0]}",
                    headers={"WWW-Authenticate": "DPoP, Bearer"},
                )

            try:
                if scheme == "bearer":
                    grant = state.auth.authenticate_bearer_request(raw_token, touch=not continuing_stream)
                elif continuing_stream:
                    grant = state.auth.recheck_dpop_grant(raw_token)
                else:
                    grant = state.auth.authenticate_dpop_request(
                        access_token=raw_token,
                        dpop_header=request.headers.get("dpop"),
                        method=request.method,
                        request_url=_request_public_url(request),
                        ip_address=ip_addr,
                        user_agent=ua,
                    )
            except AuthError as exc:
                headers = {"WWW-Authenticate": exc.www_authenticate or 'DPoP error="invalid_token"'}
                raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers) from exc

            if grant is not None:
                client = state.index.get_app_client(grant.app_id)
                if client is None or client.revoked_at is not None:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="App client is revoked or missing",
                        headers={"WWW-Authenticate": "DPoP, Bearer"},
                    )
                request.state.oauth_scopes = grant.scopes
                request.state.oauth_scheme = "DPoP" if scheme == "dpop" else "Bearer"
                return client

            # Explicit bootstrap token or a legacy App grant.
            client = state.index.get_app_by_token_hash(_hash_token(raw_token))
            if client is not None:
                return client
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid, expired, or revoked token",
                headers={"WWW-Authenticate": "DPoP, Bearer"},
            )

        # Same-origin HttpOnly Cookie session authentication (Admin Console & SSO)
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            session = state.auth.authenticate_browser_session(cookie_val)
            if session is not None:
                _verify_csrf(request, session)
                request.state.browser_session = session
                admin_client = state.index.get_app_client("admin")
                if admin_client is not None and admin_client.revoked_at is None:
                    return admin_client

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required (DPoP token, Bearer token, or authenticated session)",
            headers={"WWW-Authenticate": "DPoP, Bearer"},
        )

    def get_current_app(
        request: Request,
        _bearer_doc: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> AppClientRecord:
        return _authenticate_request(request)

    def check_scope(request: Request, scope: str) -> None:
        scopes = request.state.oauth_scopes
        if scopes is not None and scope not in scopes:
            scheme = request.state.oauth_scheme
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"OAuth scope '{scope}' is required",
                headers={"WWW-Authenticate": f'{scheme} error="insufficient_scope", scope="{scope}"'},
            )

    def require_scope(scope: str) -> Callable[..., AppClientRecord]:
        def authorize(request: Request, client: AppClientRecord = Depends(get_current_app)) -> AppClientRecord:
            check_scope(request, scope)
            return client

        return authorize

    records_read = require_scope("records:read")
    records_write = require_scope("records:write")
    kv_access = require_scope("kv")
    blob_access = require_scope("blobs")
    search_access = require_scope("search")

    def require_admin(request: Request, client: AppClientRecord = Depends(get_current_app)) -> AppClientRecord:
        if not client.is_admin or request.state.oauth_scopes is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required",
            )
        return client

    register_auth_routes(
        app,
        state,
        require_admin=require_admin,
        set_session_cookie=_set_session_cookie,
        clear_session_cookie=_clear_session_cookie,
        validate_app_id=_validate_identifier,
    )
    register_mcp_routes(
        app,
        state,
        get_current_app=get_current_app,
        serialize_record=_serialize_record,
        planner=planner,
        has_search_model=lambda: bool(evidence_reader or state.intent_reader),
        structured_record_limit=structured_record_limit,
    )

    def serialized_write(*, recover_index: bool = True) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorate(endpoint: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(endpoint)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                guard = state.writer.transaction() if recover_index else state.vault.write_lock
                try:
                    with guard:
                        return endpoint(*args, **kwargs)
                except InvalidRecord as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                except (InstallationConflict, RecordConflict) as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                except Timeout as exc:
                    raise HTTPException(status_code=503, detail="Vault is busy", headers={"Retry-After": "1"}) from exc

            return wrapped

        return decorate

    def blob_file(blob_id: str, asset: AssetRecord | None) -> Path | None:
        file_path = state.vault.resolve_asset_path(asset) if asset is not None else None
        if file_path is not None and file_path.is_file():
            return file_path
        # Older Vaults can reference blobs written without an AssetRecord.
        digest = blob_id.removeprefix("sha256:")
        subdir = state.vault.blobs_dir / digest[:2]
        return next((p for p in subdir.glob(f"{digest}*") if p.is_file()), None)

    def missing_blob(blob_id: str) -> HTTPException:
        return HTTPException(status_code=404, detail=f"Blob not found: {blob_id}", headers={"Cache-Control": "no-store"})

    def assert_blob_references(
        client: AppClientRecord, refs: list[EvidenceRef], previous: list[EvidenceRef] | None = None,
    ) -> None:
        known = {ref.blob_id.strip() for ref in (previous or [])}
        for ref in refs:
            blob_id = ref.blob_id.strip()
            if blob_id in known:
                continue
            if not _SHA256_BLOB_RE.fullmatch(blob_id):
                raise HTTPException(status_code=422, detail="Invalid evidence_refs blob_id: expected sha256:<64-hex>")
            if not state.index.blob_access(blob_id, client)[0] or blob_file(blob_id, state.index.get_asset(blob_id)) is None:
                raise missing_blob(blob_id)
            known.add(blob_id)

    # -------- 1. System & Admin Routes --------

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_version": state.index.get_active_version(),
        }

    @app.get("/v1/status")
    def get_status(client: AppClientRecord = Depends(get_current_app)) -> dict[str, Any]:
        manifest = state.vault.read_manifest()
        emb_status = state.get_embedding_status()
        has_tables = bool(state.index.list_table_schemas(client.allowed_domains))
        search_status = planner.status()
        if search_status != "warming" and not (evidence_reader or state.intent_reader):
            search_status = "unavailable"
        return {
            "active_version": state.index.get_active_version(),
            "vault_batches": len(manifest.batches),
            "assets_total": len(state.index.list_assets()),
            "pending_jobs": state.index.pending_job_count(),
            "semantic_search_ready": emb_status["embedder_ready"],
            "reranker_ready": emb_status["reranker_ready"],
            "structured_search": search_status if has_tables else "disabled",
            "intent_search": search_status if (evidence_reader or state.intent_reader) or search_status == "warming" else "disabled",
            "embedding": emb_status,
            "caller": client.model_dump(mode="json"),
        }

    @app.get("/v1/search/models")
    def list_search_models(_admin: AppClientRecord = Depends(require_admin)) -> dict[str, Any]:
        return state.search_models.status()

    @app.post("/v1/search/models/download", status_code=202)
    def download_search_model(
        req: SearchModelDownloadRequest, _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            started = state.search_models.download(req.url)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not started:
            raise HTTPException(status_code=409, detail="已有模型正在下载。")
        return state.search_models.status()

    @app.delete("/v1/search/models/download", status_code=202)
    def cancel_model_download(_admin: AppClientRecord = Depends(require_admin)) -> dict[str, Any]:
        state.search_models.cancel_download()
        return state.search_models.status()

    @app.put("/v1/search/models/active", status_code=202)
    def activate_search_model(
        req: SearchModelActivationRequest, _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            state.search_models.activate(req.model_id, planner, device=req.device, prewarm_messages=prewarm_fn)
        except SearchModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except PlanningUnavailable as exc:
            raise HTTPException(status_code=409, detail="模型正在准备，请稍后再试。") from exc
        return state.search_models.status()

    @app.post("/v1/embeddings/reindex")
    async def reindex_embeddings(
        force: bool = Query(default=False),
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        if not state.has_embedding_engine():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Local ONNX embedding model is disabled or unavailable",
            )
        try:
            res = await run_in_threadpool(state.run_embedding_sync, force=force)
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        state.auth.store.record_auth_event(
            event_type="embeddings_reindexed",
            actor=f"app:{admin.app_id}",
            detail={
                "force": force,
                "cleared_count": res["cleared_count"],
                "indexed_count": res["indexed_count"],
                "elapsed_ms": res["elapsed_ms"],
            },
        )
        return res

    @app.get("/v1/audit")
    def list_audit(
        limit: int = Query(default=50, ge=1, le=500),
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        logs = state.index.list_audit_logs(limit=limit)
        return {
            "count": len(logs),
            "logs": [entry.model_dump(mode="json") for entry in logs],
        }

    @app.post("/v1/rebuild")
    @serialized_write(recover_index=False)
    def rebuild_index(admin: AppClientRecord = Depends(require_admin)) -> dict[str, Any]:
        t0 = time.perf_counter()
        ver = state.index.rebuild_from_vault(state.vault)
        state.notify_embedding_worker()
        ms = round((time.perf_counter() - t0) * 1000, 2)
        state.index.record_audit(
            caller=f"app:{admin.app_id}",
            tool_name="http:rebuild",
            archive_version=ver,
            max_privacy_level=admin.max_privacy_level,
            returned_ids=[],
        )
        return {"active_version": ver, "rebuild_ms": ms}

    # -------- 1b. Atomic Backups & Verified Restore (Admin) --------

    @app.get("/v1/backups")
    def get_backups(_admin: AppClientRecord = Depends(require_admin)) -> dict[str, Any]:
        items = list_backups(state.data_root)
        return {"count": len(items), "backups": items}

    @app.post("/v1/backups", status_code=status.HTTP_201_CREATED)
    @serialized_write(recover_index=False)
    def create_backup(
        name: str | None = Query(default=None),
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            info = create_backup_archive(state, custom_name=name)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        state.auth.store.record_auth_event(
            event_type="backup_created",
            actor=f"app:{admin.app_id}",
            detail={"name": info["name"], "size_bytes": info["size_bytes"]},
        )
        return {"backup": info}

    @app.get("/v1/backups/{name}")
    def download_backup(
        name: str,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> FileResponse:
        try:
            clean = validate_backup_name(name)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        target = backups_dir(state.data_root) / clean
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Backup not found: {clean}")
        return FileResponse(
            target,
            media_type="application/zip",
            filename=clean,
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.post("/v1/backups/{name}/verify")
    def verify_backup(
        name: str,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            clean = validate_backup_name(name)
            return verify_backup_archive(backups_dir(state.data_root) / clean)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/v1/backups/{name}")
    def remove_backup(
        name: str,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            clean = validate_backup_name(name)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        target = backups_dir(state.data_root) / clean
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Backup not found: {clean}")
        target.unlink()
        return {"deleted": True, "name": clean}

    async def perform_restore(zip_path: Path, admin: AppClientRecord, detail: dict[str, str]) -> dict[str, Any]:
        nonlocal restoring
        if restoring:
            raise HTTPException(status_code=503, detail="Backup restore in progress", headers={"Retry-After": "1"})

        def restore() -> dict[str, Any]:
            with state.vault.write_lock:
                result = restore_backup_archive(state, zip_path)
                state.auth.store.record_auth_event(
                    event_type="backup_restored",
                    actor=f"app:{admin.app_id}",
                    detail={**detail, "active_version": result["active_version"]},
                )
                return result

        restoring = True
        try:
            await requests_drained.wait()
            return await run_in_threadpool(restore)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Timeout as exc:
            raise HTTPException(status_code=503, detail="Vault is busy", headers={"Retry-After": "1"}) from exc
        finally:
            restoring = False

    @app.post("/v1/backups/restore")
    async def restore_backup_by_name(
        name: str = Query(...),
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            clean = validate_backup_name(name)
        except BackupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return await perform_restore(backups_dir(state.data_root) / clean, admin, {"name": clean})

    @app.post("/v1/backups/upload-restore")
    async def upload_and_restore_backup(
        file: UploadFile = File(...),
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        if file.size == 0:
            raise HTTPException(status_code=422, detail="上传的备份文件为空。")
        tmp_zip = backups_dir(state.data_root) / f".upload_restore_{secrets.token_hex(8)}.zip"

        def spool_archive() -> None:
            with tmp_zip.open("wb") as target:
                shutil.copyfileobj(file.file, target)

        try:
            await run_in_threadpool(spool_archive)
            return await perform_restore(tmp_zip, admin, {"source": file.filename or "upload.zip"})
        finally:
            tmp_zip.unlink(missing_ok=True)

    # -------- 2. Multi-App Registration & Revocation (Admin) --------

    def issue_initial_app_token(app_id: str, ttl_days: int, request: Request) -> tuple[str, str]:
        svc = state.auth.issue_service_token(
            app_id=app_id,
            label="Initial Service Token",
            expires_in_days=ttl_days,
            ip_address=request.client.host if request.client else "unknown",
            user_agent=request.headers.get("user-agent", ""),
        )
        return svc["api_token"], svc["token"]["expires_at"]

    @app.post("/v1/apps", status_code=status.HTTP_201_CREATED)
    @serialized_write(recover_index=False)
    def create_app_client(
        req: CreateAppRequest,
        request: Request,
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        app_id = _validate_identifier(req.app_id, "app_id")
        clean_name = req.name.strip()
        if not clean_name:
            raise HTTPException(status_code=422, detail="Client name cannot be blank")
        cleaned_domains: list[str] | None = None
        if req.allowed_domains is not None:
            cleaned_domains = sorted({_validate_identifier(d, "domain") for d in req.allowed_domains})
        cleaned_writable: list[str] | None = None
        if req.writable_domains is not None:
            cleaned_writable = sorted({_validate_identifier(d, "domain") for d in req.writable_domains})
            if cleaned_domains is not None and cleaned_writable:
                cleaned_domains = sorted(set(cleaned_domains) | set(cleaned_writable))
        cleaned_tables = _validate_writable_tables(req.writable_tables)
        if cleaned_tables and cleaned_writable is not None:
            w_set = set(cleaned_writable)
            cleaned_tables = [t for t in cleaned_tables if t.split("/", 1)[0] in w_set]
        try:
            validated_uris = [validate_redirect_uri(u) for u in req.redirect_uris]
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

        cleaned_tools = _validate_mcp_tools(req.allowed_mcp_tools)
        sentinel_hash = f"oauth2_only:{secrets.token_hex(32)}"
        oauth_cfg = None
        issued_token = None
        token_expires_at = None

        def provision() -> None:
            nonlocal oauth_cfg, issued_token, token_expires_at
            with state.auth.store.transaction():
                if validated_uris or not req.require_dpop:
                    oauth_cfg = state.auth.configure_oauth_client(
                        app_id=app_id, redirect_uris=validated_uris, require_dpop=req.require_dpop,
                    )
                should_issue = req.issue_service_token if req.issue_service_token is not None else not validated_uris
                if should_issue:
                    issued_token, token_expires_at = issue_initial_app_token(app_id, req.service_token_ttl_days, request)

        if req.client_kind == "mcp" and req.max_privacy_level >= int(PrivacyLevel.L2_AGGREGATE):
            cleaned_writable = []
            cleaned_tables = None

        try:
            record = state.index.register_app_client(
                app_id=app_id,
                name=clean_name,
                token_hash=sentinel_hash,
                client_kind=req.client_kind,
                allowed_domains=cleaned_domains,
                writable_domains=cleaned_writable,
                writable_tables=cleaned_tables,
                allowed_mcp_tools=cleaned_tools,
                max_privacy_level=PrivacyLevel(req.max_privacy_level),
                can_write=req.can_write,
                is_admin=req.is_admin,
                provision=provision,
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"App '{app_id}' already exists",
            ) from exc

        state.index.record_audit(
            caller=f"app:{admin.app_id}",
            tool_name="http:apps.create",
            archive_version=state.index.get_active_version(),
            max_privacy_level=admin.max_privacy_level,
            returned_ids=[app_id],
        )
        return {
            "app": record.model_dump(mode="json"),
            "api_token": issued_token,
            "token_expires_at": token_expires_at,
            "oauth": oauth_cfg,
        }

    @app.put("/v1/apps/{app_id}/installation")
    @serialized_write()
    def install_app(
        app_id: str,
        req: InstallAppRequest,
        request: Request,
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        """Install a frontend and its table definitions with the owner's approval."""
        clean_id = _validate_identifier(app_id, "app_id")
        domain = _validate_identifier(req.domain, "domain")
        tables = {_validate_identifier(kind, "kind"): table for kind, table in req.tables.items()}
        if len(tables) != len(req.tables):
            raise HTTPException(status_code=422, detail="Duplicate table names after normalization")
        if not req.name.strip():
            raise HTTPException(status_code=422, detail="App name cannot be blank")
        try:
            validated_uris = [validate_redirect_uri(u) for u in req.redirect_uris]
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

        sentinel_hash = f"oauth2_only:{secrets.token_hex(32)}"
        grant = AppClientRecord(
            app_id=clean_id,
            name=req.name.strip(),
            allowed_domains=[domain],
            max_privacy_level=req.max_privacy_level,
            can_write=req.can_write,
            created_at=datetime.now(timezone.utc),
        )
        oauth_cfg = None
        issued_token = None
        token_expires_at = None

        def provision(created: bool) -> None:
            nonlocal oauth_cfg, issued_token, token_expires_at
            with state.auth.store.transaction():
                oauth_cfg = state.auth.store.get_oauth_client(clean_id)
                if created or validated_uris or oauth_cfg is None:
                    oauth_cfg = state.auth.configure_oauth_client(
                        app_id=clean_id, redirect_uris=validated_uris, require_dpop=req.require_dpop,
                    )
                should_issue = req.issue_service_token
                if should_issue is None:
                    should_issue = not oauth_cfg["redirect_uris"]
                # A prior release could commit the grant before attempting to issue its first token.
                if should_issue and (created or not state.auth.store.list_service_tokens(clean_id)):
                    issued_token, token_expires_at = issue_initial_app_token(clean_id, req.service_token_ttl_days, request)

        app_client, created, installed_tables = state.writer.install_app(
            grant, domain, tables, sentinel_hash, provision=provision,
        )

        state.index.record_audit(
            caller=f"app:{admin.app_id}",
            tool_name="http:apps.installation",
            archive_version=state.index.get_active_version(),
            max_privacy_level=admin.max_privacy_level,
            returned_ids=[clean_id],
        )
        return {
            "app": app_client.model_dump(mode="json"),
            "created": created,
            "api_token": issued_token,
            "token_expires_at": token_expires_at,
            "oauth": oauth_cfg,
            "tables": [table.model_dump(mode="json") for table in installed_tables],
        }

    @app.get("/v1/record-schemas")
    def list_record_schemas(
        domain: str | None = None,
        kind: str | None = None,
        schema_version: int | None = Query(default=None, ge=1),
        client: AppClientRecord = Depends(records_read),
    ) -> dict[str, Any]:
        domains = _resolve_read_domains(client, [domain] if domain is not None else None)
        tables = state.index.list_table_schemas(domains, kind=kind, schema_version=schema_version)
        return {
            "tables": [dict(table.model_dump(mode="json"), search_label=table_label(table)) for table in tables],
            "domains": state.index.list_domains(domains),
        }

    @app.get("/v1/apps")
    def list_apps(
        include_revoked: bool = Query(default=False),
        client_kind: Literal["app", "mcp"] | None = Query(default=None),
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        apps = state.index.list_app_clients(include_revoked=include_revoked)
        if client_kind is not None:
            apps = [a for a in apps if a.client_kind == client_kind]
        oauth_map = state.auth.store.list_oauth_clients()
        families = state.auth.store.list_oauth_families(include_revoked=False)
        svc_tokens = state.auth.store.list_service_tokens(include_revoked=False)
        now_iso = to_iso(utcnow())

        fam_counts: dict[str, int] = {}
        for fam in families:
            fam_counts[fam["app_id"]] = fam_counts.get(fam["app_id"], 0) + 1
        svc_counts: dict[str, int] = {}
        for tok in svc_tokens:
            if tok["expires_at"] > now_iso:
                svc_counts[tok["app_id"]] = svc_counts.get(tok["app_id"], 0) + 1

        enriched = []
        for a in apps:
            item = a.model_dump(mode="json")
            item["oauth"] = oauth_map.get(a.app_id)
            item["active_oauth_sessions"] = fam_counts.get(a.app_id, 0)
            item["active_service_tokens"] = svc_counts.get(a.app_id, 0)
            enriched.append(item)
        return {
            "count": len(enriched),
            "apps": enriched,
        }

    @app.patch("/v1/apps/{app_id}")
    @serialized_write(recover_index=False)
    def update_app_client_permissions(
        app_id: str,
        req: UpdateAppRequest,
        request: Request,
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        clean_id = _validate_identifier(app_id, "app_id")
        if clean_id == "admin":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot modify bootstrap admin client",
            )
        clean_name: str | None = None
        if req.name is not None:
            clean_name = req.name.strip()
            if not clean_name:
                raise HTTPException(status_code=422, detail="Client name cannot be blank")

        update_domains = "allowed_domains" in req.model_fields_set
        cleaned_domains: list[str] | None = None
        if update_domains and req.allowed_domains is not None:
            cleaned_domains = sorted({_validate_identifier(d, "domain") for d in req.allowed_domains})

        update_writable = "writable_domains" in req.model_fields_set
        cleaned_writable: list[str] | None = None
        if update_writable and req.writable_domains is not None:
            cleaned_writable = sorted({_validate_identifier(d, "domain") for d in req.writable_domains})
            if update_domains and cleaned_domains is not None and cleaned_writable:
                cleaned_domains = sorted(set(cleaned_domains) | set(cleaned_writable))

        update_tables = "writable_tables" in req.model_fields_set
        cleaned_tables = _validate_writable_tables(req.writable_tables) if update_tables else None

        update_tools = "allowed_mcp_tools" in req.model_fields_set
        cleaned_tools = _validate_mcp_tools(req.allowed_mcp_tools) if update_tools else None

        existing_client = state.index.get_app_client(clean_id)
        if existing_client is None or existing_client.revoked_at is not None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Active client not found: {clean_id}")
        eff_priv_val = (
            req.max_privacy_level
            if req.max_privacy_level is not None
            else int(existing_client.max_privacy_level)
        )
        if existing_client.client_kind == "mcp" and eff_priv_val >= int(PrivacyLevel.L2_AGGREGATE):
            update_writable = True
            cleaned_writable = []
            update_tables = True
            cleaned_tables = None
        elif update_writable and not update_tables and existing_client.writable_tables is not None:
            eff_w = set(cleaned_writable or [])
            pruned = [t for t in existing_client.writable_tables if t.split("/", 1)[0] in eff_w]
            if pruned != existing_client.writable_tables:
                update_tables = True
                cleaned_tables = pruned if pruned else None

        updated = state.index.update_app_client(
            clean_id,
            name=clean_name,
            update_allowed_domains=update_domains,
            allowed_domains=cleaned_domains,
            update_writable_domains=update_writable,
            writable_domains=cleaned_writable,
            update_writable_tables=update_tables,
            writable_tables=cleaned_tables,
            update_allowed_mcp_tools=update_tools,
            allowed_mcp_tools=cleaned_tools,
            max_privacy_level=PrivacyLevel(req.max_privacy_level) if req.max_privacy_level is not None else None,
            can_write=req.can_write,
        )
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Active client not found: {clean_id}")

        state.index.record_audit(
            caller=f"app:{admin.app_id}",
            tool_name="http:apps.update",
            archive_version=state.index.get_active_version(),
            max_privacy_level=admin.max_privacy_level,
            returned_ids=[clean_id],
        )
        state.auth.store.record_auth_event(
            event_type="client_permissions_updated",
            actor=f"owner:{admin.app_id}",
            app_id=clean_id,
            ip_address=request.client.host if request.client else "unknown",
            user_agent=request.headers.get("user-agent", ""),
            detail={
                "client_kind": updated.client_kind,
                "allowed_domains": updated.allowed_domains,
                "writable_domains": updated.writable_domains,
                "writable_tables": updated.writable_tables,
                "allowed_mcp_tools": updated.allowed_mcp_tools,
                "max_privacy_level": int(updated.max_privacy_level),
                "can_write": updated.can_write,
            },
        )
        return {"app": updated.model_dump(mode="json")}

    @app.delete("/v1/apps/{app_id}")
    @serialized_write(recover_index=False)
    def revoke_app(
        app_id: str,
        admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        clean_id = _validate_identifier(app_id, "app_id")
        if clean_id == "admin":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot revoke bootstrap admin client",
            )
        revoked_at = datetime.now(timezone.utc)
        if not state.index.revoke_app_client(clean_id, revoked_at=revoked_at):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Active app not found: {clean_id}")
        state.auth.store.revoke_all_for_app(clean_id, reason="app_revoked", now_iso=to_iso(revoked_at))
        state.index.record_audit(
            caller=f"app:{admin.app_id}",
            tool_name="http:apps.revoke",
            archive_version=state.index.get_active_version(),
            max_privacy_level=admin.max_privacy_level,
            returned_ids=[clean_id],
        )
        return {"revoked": True, "app_id": clean_id, "revoked_at": revoked_at.isoformat()}

    # -------- 3. Unified Vault-Backed Records (Entities + Facts + Catalogs) --------

    @app.post("/v1/records", status_code=status.HTTP_201_CREATED)
    @serialized_write()
    def create_record(
        req: CreateRecordRequest,
        response: Response,
        idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
        client: AppClientRecord = Depends(records_write),
    ) -> dict[str, Any]:
        domain = _validate_identifier(req.domain, "domain")
        kind = _validate_identifier(req.kind, "kind")
        if req.local_id is not None and (req.entity_id is not None or not req.local_id.strip()):
            raise HTTPException(status_code=422, detail="Supply one nonblank local_id or entity_id")
        priv = (
            PrivacyLevel(req.privacy_level)
            if req.privacy_level is not None
            else max(PrivacyLevel.L1_CONTROLLED, client.max_privacy_level)
        )
        _assert_can_write(client, domain=domain, privacy_level=priv)

        raw_idem = (req.idempotency_key or idempotency_key_header or "").strip()
        request_id = state.writer.request_id(f"app:{client.app_id}", raw_idem) if raw_idem else None
        if request_id:
            existing_idem = state.index.lookup_write_idempotency(request_id)
            if existing_idem is None:
                existing_idem = state.index.lookup_write_idempotency(f"{client.app_id}:{raw_idem}")
            if existing_idem is not None:
                eid, ver = existing_idem
                ev = state.index.get_event(eid, archive_version=ver, max_privacy_level=client.max_privacy_level)
                response.status_code = status.HTTP_200_OK
                state.index.record_audit(
                    caller=f"app:{client.app_id}",
                    tool_name="http:records.create",
                    archive_version=ver,
                    max_privacy_level=client.max_privacy_level,
                    returned_ids=[eid],
                )
                obj = (
                    _serialize_record(ev, client)[0]
                    if ev is not None and (client.allowed_domains is None or ev.domain in client.allowed_domains)
                    else {"event_id": eid}
                )
                return {
                    "status": "duplicate_ignored",
                    "archive_version": ver,
                    "record": obj,
                }

        assert_blob_references(client, req.evidence_refs)
        if req.local_id is not None:
            identity = json.dumps([domain, kind, req.local_id], ensure_ascii=False, separators=(",", ":"))
            entity_id = "rec_" + hashlib.sha256(identity.encode()).hexdigest()[:48]
        elif req.entity_id:
            entity_id = _validate_identifier(req.entity_id, "entity_id")
        else:
            entity_id = f"rec_{uuid.uuid4().hex[:16]}"
        # Reject creating a duplicate active entity_id; if previously deleted, continue revision monotonically
        if state.index.get_record_by_entity(entity_id, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY) is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Active record with entity_id '{entity_id}' already exists",
            )
        next_rev = state.index.get_latest_entity_revision(entity_id) + 1

        dt_start = _parse_iso_dt(req.occurred_at) if req.occurred_at else datetime.now(timezone.utc)
        dt_end = _parse_iso_dt(req.occurred_end, end_of_day=True) if req.occurred_end else dt_start
        if dt_end < dt_start:
            raise HTTPException(status_code=422, detail="occurred_end must be >= occurred_at")

        clean_tags = sorted({t.strip() for t in req.tags if t.strip()})
        eid = f"ev_{uuid.uuid4().hex[:16]}"
        record = EventRecord(
            event_id=eid,
            entity_id=entity_id,
            revision=next_rev,
            record_role=req.role,
            archive_version=1,
            domain=domain,
            event_type=kind,
            event_time_start=dt_start,
            event_time_end=dt_end,
            time_precision=req.time_precision,
            source_id=(req.source_id or f"app:{client.app_id}").strip(),
            source_kind=req.source_kind,
            privacy_level=priv,
            tags=clean_tags,
            payload=req.data,
            evidence_refs=req.evidence_refs,
            text_summary=req.summary,
        )
        ver = state.writer.commit(record, request_id=request_id, privacy_floor=client.max_privacy_level)
        if req.role != RecordRole.CATALOG:
            state.index.enqueue_job(
                idempotency_key=f"embed:{eid}",
                job_type="embed",
                target_event_id=eid,
            )
            state.notify_embedding_worker()

        stored_full = state.index.get_event(eid, archive_version=ver, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY)
        stored = state.index.get_event(eid, archive_version=ver, max_privacy_level=client.max_privacy_level)
        obj, redacted = _serialize_record(stored or record, client)
        state.realtime.publish_record(
            action="create",
            event=stored_full or record,
            archive_version=ver,
            serialize_for_app=_serialize_record,
        )
        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.create",
            archive_version=ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[entity_id],
            redacted_count=redacted,
        )
        return {
            "status": "committed",
            "archive_version": ver,
            "record": obj,
        }

    def _run_records_query(
        *,
        client: AppClientRecord,
        domains: list[str] | None,
        roles: list[RecordRole] | None,
        kind: str | None,
        kinds: list[str] | None = None,
        source_id: str | None,
        where: dict[str, Any] | None,
        tags: list[str] | None,
        q: str | None,
        start: str | None,
        end: str | None,
        since_version: int | None,
        version: int | None,
        sort: str,
        limit: int,
        offset: int,
        expand_relations: bool = False,
    ) -> dict[str, Any]:
        eff_domains = _resolve_read_domains(client, domains)
        dt_start = _parse_iso_dt(start) if start else None
        dt_end = _parse_iso_dt(end, end_of_day=True) if end else None
        target_ver = version if version is not None else state.index.get_active_version()

        try:
            records, total, deleted_entities = state.index.query_records(
                start=dt_start,
                end=dt_end,
                domains=eff_domains,
                roles=roles,
                event_type=kind,
                event_types=kinds,
                source_id=source_id,
                where=where,
                tags=tags,
                q=q,
                since_version=since_version,
                archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                sort=sort,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        serialized: list[dict[str, Any]] = []
        redacted_total = 0
        for ev in records:
            obj, r_cnt = _serialize_record(ev, client)
            serialized.append(obj)
            redacted_total += r_cnt

        if expand_relations and serialized:
            rel_schemas = {f"{t.domain}/{t.kind}": t for t in state.index.list_table_schemas(eff_domains)}
            expand_serialized_records(
                state.index,
                serialized,
                schemas_by_id=rel_schemas,
                archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                allowed_domains=client.allowed_domains,
            )

        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.query",
            archive_version=target_ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[e.entity_id or e.event_id for e in records],
            redacted_count=redacted_total,
        )
        return {
            "archive_version": target_ver,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + len(serialized)) < total,
            "records": serialized,
            "deleted_entity_ids": deleted_entities,
        }

    @app.get("/v1/records")
    def list_records(
        domain: str | None = Query(default=None),
        domains: str | None = Query(default=None),
        role: str | None = Query(default=None),
        roles: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        kinds: str | None = Query(default=None),
        source_id: str | None = Query(default=None),
        where: str | None = Query(default=None, description="JSON filter object over data"),
        tags: str | None = Query(default=None),
        q: str | None = Query(default=None),
        start: str | None = Query(default=None),
        end: str | None = Query(default=None),
        since_version: int | None = Query(default=None, ge=0),
        version: int | None = Query(default=None, ge=1),
        sort: str = Query(default="-occurred_at"),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        expand_relations: bool = Query(default=False),
        client: AppClientRecord = Depends(records_read),
    ) -> dict[str, Any]:
        dom_list: list[str] | None = None
        if domains:
            dom_list = [d.strip() for d in domains.split(",") if d.strip()]
        elif domain:
            dom_list = [domain.strip()]

        role_strs: list[str] | None = None
        if roles:
            role_strs = [r.strip() for r in roles.split(",") if r.strip()]
        elif role:
            role_strs = [role.strip()]
        parsed_roles = _parse_roles(role_strs)

        parsed_where: dict[str, Any] | None = None
        if where:
            try:
                raw_w = json.loads(where)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid JSON in 'where': {exc}") from exc
            if not isinstance(raw_w, dict):
                raise HTTPException(status_code=422, detail="'where' must be a JSON object")
            parsed_where = raw_w

        tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
        kind_list = [k.strip() for k in kinds.split(",") if k.strip()] if kinds else None
        return _run_records_query(
            client=client,
            domains=dom_list,
            roles=parsed_roles,
            kind=kind,
            kinds=kind_list,
            source_id=source_id,
            where=parsed_where,
            tags=tag_list,
            q=q,
            start=start,
            end=end,
            since_version=since_version,
            version=version,
            sort=sort,
            limit=limit,
            offset=offset,
            expand_relations=expand_relations,
        )

    @app.post("/v1/records/query")
    def query_records_post(
        req: QueryRecordsRequest,
        client: AppClientRecord = Depends(records_read),
    ) -> dict[str, Any]:
        return _run_records_query(
            client=client,
            domains=req.domains,
            roles=_parse_roles(req.roles),
            kind=req.kind,
            kinds=req.kinds,
            source_id=req.source_id,
            where=req.where,
            tags=req.tags,
            q=req.q,
            start=req.start,
            end=req.end,
            since_version=req.since_version,
            version=req.version,
            sort=req.sort,
            limit=req.limit,
            offset=req.offset,
            expand_relations=req.expand_relations,
        )

    @app.post("/v1/records/aggregate")
    def aggregate_records(req: AggregateRequest, client: AppClientRecord = Depends(records_read)):
        """Combine metrics by shared keys across authorized tables, using one archive snapshot."""
        _resolve_read_domains(client, req.domains())
        try:
            return aggregate(state.index, req, client, _serialize_record)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/records/{entity_id}")
    def get_record(
        entity_id: str,
        version: int | None = Query(default=None, ge=1),
        client: AppClientRecord = Depends(records_read),
    ) -> dict[str, Any]:
        target_ver = version if version is not None else state.index.get_active_version()
        ev = state.index.get_record_by_entity(
            entity_id,
            archive_version=target_ver,
            max_privacy_level=client.max_privacy_level,
        )
        if ev is None or (client.allowed_domains is not None and ev.domain not in client.allowed_domains):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Record not found: {entity_id}")
        obj, redacted = _serialize_record(ev, client)
        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.get",
            archive_version=target_ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[ev.entity_id or ev.event_id],
            redacted_count=redacted,
        )
        return {"archive_version": target_ver, "record": obj}

    @app.get("/v1/records/{entity_id}/history")
    def get_record_history(
        entity_id: str,
        client: AppClientRecord = Depends(records_read),
    ) -> dict[str, Any]:
        history = state.index.get_entity_history(
            entity_id,
            max_privacy_level=client.max_privacy_level,
        )
        if client.allowed_domains is not None:
            allowed = set(client.allowed_domains)
            history = [ev for ev in history if ev.domain in allowed]
        if not history:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No history for: {entity_id}")

        items: list[dict[str, Any]] = []
        redacted_total = 0
        for ev in history:
            obj, r_cnt = _serialize_record(ev, client)
            items.append(obj)
            redacted_total += r_cnt

        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.history",
            archive_version=state.index.get_active_version(),
            max_privacy_level=client.max_privacy_level,
            returned_ids=[entity_id],
            redacted_count=redacted_total,
        )
        return {
            "entity_id": entity_id,
            "count": len(items),
            "revisions": items,
        }

    @app.patch("/v1/records/{entity_id}")
    @serialized_write()
    def update_record(
        entity_id: str,
        req: UpdateRecordRequest,
        client: AppClientRecord = Depends(records_write),
    ) -> dict[str, Any]:
        existing = state.index.get_record_by_entity(
            entity_id, max_privacy_level=client.max_privacy_level
        )
        if existing is None or (
            client.allowed_domains is not None and existing.domain not in client.allowed_domains
        ):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Active record not found: {entity_id}")

        new_domain = _validate_identifier(req.domain, "domain") if req.domain is not None else existing.domain
        new_kind = _validate_identifier(req.kind, "kind") if req.kind is not None else existing.event_type
        new_priv = PrivacyLevel(req.privacy_level) if req.privacy_level is not None else existing.privacy_level
        _assert_can_write(client, domain=existing.domain, privacy_level=existing.privacy_level)
        _assert_can_write(client, domain=new_domain, privacy_level=new_priv)

        if req.expected_revision is not None and existing.revision != req.expected_revision:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": "Optimistic lock conflict: record was modified by another client",
                    "expected_revision": req.expected_revision,
                    "current_revision": existing.revision,
                },
            )

        if req.evidence_refs is not None:
            assert_blob_references(client, req.evidence_refs, existing.evidence_refs)

        if req.data is not None:
            next_data = {**existing.payload, **req.data} if req.merge else dict(req.data)
        else:
            next_data = dict(existing.payload)
        for k in req.unset_keys:
            next_data.pop(k, None)

        next_tags = (
            sorted({t.strip() for t in req.tags if t.strip()})
            if req.tags is not None
            else list(existing.tags)
        )
        next_role = req.role if req.role is not None else existing.record_role

        dt_start = _parse_iso_dt(req.occurred_at) if req.occurred_at else existing.event_time_start
        dt_end = (
            _parse_iso_dt(req.occurred_end, end_of_day=True)
            if req.occurred_end
            else (dt_start if req.occurred_at and dt_start > existing.event_time_end else existing.event_time_end)
        )
        if dt_end < dt_start:
            raise HTTPException(status_code=422, detail="occurred_end must be >= occurred_at")

        stable_entity_id = existing.entity_id or existing.event_id
        new_eid = f"ev_{uuid.uuid4().hex[:16]}"
        revised = EventRecord(
            event_id=new_eid,
            entity_id=stable_entity_id,
            revision=existing.revision + 1,
            record_role=next_role,
            archive_version=1,
            domain=new_domain,
            event_type=new_kind,
            event_time_start=dt_start,
            event_time_end=dt_end,
            time_precision=req.time_precision if req.time_precision is not None else existing.time_precision,
            source_id=existing.source_id,
            source_kind=existing.source_kind,
            privacy_level=new_priv,
            supersedes_event_id=existing.event_id,
            is_tombstone=False,
            tags=next_tags,
            payload=next_data,
            evidence_refs=req.evidence_refs if req.evidence_refs is not None else existing.evidence_refs,
            text_summary=req.summary if req.summary is not None else existing.text_summary,
        )
        ver = state.writer.commit(revised, previous=existing, privacy_floor=client.max_privacy_level)
        if next_role != RecordRole.CATALOG:
            state.index.enqueue_job(
                idempotency_key=f"embed:{new_eid}",
                job_type="embed",
                target_event_id=new_eid,
            )
            state.notify_embedding_worker()

        stored_full = state.index.get_event(new_eid, archive_version=ver, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY)
        stored = state.index.get_event(new_eid, archive_version=ver, max_privacy_level=client.max_privacy_level)
        obj, redacted = _serialize_record(stored or revised, client)
        state.realtime.publish_record(
            action="update",
            event=stored_full or revised,
            archive_version=ver,
            serialize_for_app=_serialize_record,
        )
        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.update",
            archive_version=ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[stable_entity_id],
            redacted_count=redacted,
        )
        return {
            "status": "updated",
            "archive_version": ver,
            "record": obj,
        }

    @app.delete("/v1/records/{entity_id}")
    @serialized_write()
    def delete_record(
        entity_id: str,
        expected_revision: int | None = Query(default=None, ge=1),
        client: AppClientRecord = Depends(records_write),
    ) -> dict[str, Any]:
        existing = state.index.get_record_by_entity(
            entity_id, max_privacy_level=client.max_privacy_level
        )
        if existing is None or (
            client.allowed_domains is not None and existing.domain not in client.allowed_domains
        ):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Active record not found: {entity_id}")
        _assert_can_write(client, domain=existing.domain, privacy_level=existing.privacy_level)

        if expected_revision is not None and existing.revision != expected_revision:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": "Optimistic lock conflict on delete",
                    "expected_revision": expected_revision,
                    "current_revision": existing.revision,
                },
            )

        stable_entity_id = existing.entity_id or existing.event_id
        tomb_id = f"ev_del_{uuid.uuid4().hex[:14]}"
        tombstone = EventRecord(
            event_id=tomb_id,
            entity_id=stable_entity_id,
            revision=existing.revision + 1,
            schema_version=existing.schema_version,
            record_role=existing.record_role,
            archive_version=1,
            domain=existing.domain,
            event_type=existing.event_type,
            event_time_start=existing.event_time_start,
            event_time_end=existing.event_time_end,
            time_precision=existing.time_precision,
            source_id=f"app:{client.app_id}",
            source_kind=SourceKind.AUTHORITATIVE,
            privacy_level=existing.privacy_level,
            supersedes_event_id=existing.event_id,
            is_tombstone=True,
            tags=list(existing.tags),
            payload={"deleted_entity_id": stable_entity_id, "deleted_event_id": existing.event_id},
            text_summary=f"Deleted {stable_entity_id}",
        )
        ver = state.writer.commit(tombstone, previous=existing, privacy_floor=client.max_privacy_level)
        stored_tomb = state.index.get_event(tomb_id, archive_version=ver, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY)
        state.realtime.publish_record(
            action="delete",
            event=stored_tomb or tombstone,
            archive_version=ver,
            serialize_for_app=_serialize_record,
        )
        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:records.delete",
            archive_version=ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[stable_entity_id],
        )
        return {
            "status": "deleted",
            "archive_version": ver,
            "entity_id": stable_entity_id,
            "revision": tombstone.revision,
            "tombstone_event_id": tomb_id,
        }

    # -------- 3b. Realtime Record Subscriptions (SSE with Domain & Privacy Enforcement) --------

    @app.get("/v1/realtime")
    async def realtime_stream(
        request: Request,
        domains: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        max_events: int | None = Query(default=None, ge=1, le=10000),
        heartbeat_sec: float = Query(default=20.0, ge=0.1, le=60.0),
        client: AppClientRecord = Depends(records_read),
    ) -> StreamingResponse:
        dom_list = [d.strip() for d in domains.split(",") if d.strip()] if domains else None
        eff_domains = _resolve_read_domains(client, dom_list)
        starting_version = state.index.get_active_version()
        sub = state.realtime.subscribe(app=client, domains=eff_domains, kind=kind)

        def subscription_is_authorized() -> bool:
            try:
                live = _authenticate_request(request, continuing_stream=True)
                check_scope(request, "records:read")
            except HTTPException:
                return False
            return (
                live.app_id == client.app_id
                and live.allowed_domains == client.allowed_domains
                and live.max_privacy_level == client.max_privacy_level
            )

        async def _event_gen():
            delivered = 0
            try:
                yield format_sse(
                    "connected",
                    {
                        "subscription_id": sub.sub_id,
                        "app_id": client.app_id,
                        "domains": eff_domains,
                        "kind": sub.kind,
                        "active_version": starting_version,
                    },
                )
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        payload = await asyncio.wait_for(sub.queue.get(), timeout=heartbeat_sec)
                    except asyncio.TimeoutError:
                        payload = None
                    # A queued event was serialized using the grant at connection time.
                    if not enter_state_request():
                        break
                    try:
                        permitted = await run_in_threadpool(subscription_is_authorized)
                    finally:
                        leave_state_request()
                    if not permitted:
                        break
                    if payload is None:
                        yield ": ping\n\n"
                        continue
                    yield format_sse("record", payload)
                    delivered += 1
                    if max_events is not None and delivered >= max_events:
                        break
            finally:
                state.realtime.unsubscribe(sub.sub_id)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    # -------- 4. Per-App Mutable KV State (Drafts, Settings, UI State) --------

    @app.get("/v1/kv/{namespace}")
    def list_kv(
        namespace: str,
        prefix: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
        client: AppClientRecord = Depends(kv_access),
    ) -> dict[str, Any]:
        ns = _assert_kv_access(client, namespace, write=False)
        items = state.index.kv_list(ns, prefix=prefix, limit=limit)
        return {
            "namespace": ns,
            "count": len(items),
            "items": [i.model_dump(mode="json") for i in items],
        }

    @app.get("/v1/kv/{namespace}/{key}")
    def get_kv(
        namespace: str,
        key: str,
        client: AppClientRecord = Depends(kv_access),
    ) -> dict[str, Any]:
        ns = _assert_kv_access(client, namespace, write=False)
        entry = state.index.kv_get(ns, key)
        if entry is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"KV key not found: {ns}/{key}")
        return entry.model_dump(mode="json")

    @app.put("/v1/kv/{namespace}/{key}")
    def put_kv(
        namespace: str,
        key: str,
        req: KVPutRequest,
        client: AppClientRecord = Depends(kv_access),
    ) -> dict[str, Any]:
        ns = _assert_kv_access(client, namespace, write=True)
        entry = state.index.kv_set(ns, key, req.value)
        return entry.model_dump(mode="json")

    @app.delete("/v1/kv/{namespace}/{key}")
    def delete_kv(
        namespace: str,
        key: str,
        client: AppClientRecord = Depends(kv_access),
    ) -> dict[str, Any]:
        ns = _assert_kv_access(client, namespace, write=True)
        if not state.index.kv_delete(ns, key):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"KV key not found: {ns}/{key}")
        return {"deleted": True, "namespace": ns, "key": key}

    # -------- 5. Content-Addressed Blob Upload & Range Download --------

    @app.post("/v1/blobs", status_code=status.HTTP_201_CREATED)
    async def upload_blob(
        request: Request,
        x_filename: str | None = Header(default=None, alias="X-Filename"),
        client: AppClientRecord = Depends(blob_access),
    ) -> dict[str, Any]:
        if not client.can_write:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"App '{client.app_id}' has read-only access",
            )
        if client.max_privacy_level >= PrivacyLevel.L2_AGGREGATE:
            raise HTTPException(status_code=403, detail="Aggregate-only clients cannot upload attachments")

        content_type = (request.headers.get("content-type") or "").lower()
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            up = form.get("file")
            if up is None or not hasattr(up, "read"):
                raise HTTPException(status_code=422, detail="Multipart upload requires a 'file' field")
            raw_bytes = await up.read()
            filename = Path(getattr(up, "filename", None) or x_filename or "upload.bin").name
        else:
            raw_bytes = await request.body()
            filename = Path(x_filename or "upload.bin").name

        if not raw_bytes:
            raise HTTPException(status_code=422, detail="Empty file body")
        if len(raw_bytes) > state.max_blob_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Blob exceeds limit of {state.max_blob_bytes} bytes",
            )

        return await run_in_threadpool(store_uploaded_blob, raw_bytes, filename, client)

    @serialized_write()
    def store_uploaded_blob(raw_bytes: bytes, filename: str, client: AppClientRecord) -> dict[str, Any]:
        filename = filename or "upload.bin"
        blob_id = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
        media_kind, mime_type = classify_media_kind(Path(filename))
        existing = state.index.get_asset(blob_id)
        if (
            existing is None or existing.storage_mode != StorageMode.MANAGED
            or blob_file(blob_id, existing) is None
        ):
            asset = state.vault.make_managed_asset(raw_bytes, filename)
            state.vault.commit_batch([], assets=[asset])
            state.index.sync_from_vault(state.vault)
        if not state.index.blob_access(blob_id, client)[0]:
            state.index.record_blob_upload(blob_id, client.app_id, mime_type)

        state.index.record_audit(
            caller=f"app:{client.app_id}",
            tool_name="http:blobs.upload",
            archive_version=state.index.get_active_version(),
            max_privacy_level=client.max_privacy_level,
            returned_ids=[blob_id],
        )
        return {
            "blob_id": blob_id,
            "asset_id": blob_id,
            "filename": filename,
            "mime_type": mime_type,
            "media_kind": media_kind.value,
            "size_bytes": len(raw_bytes),
            "deduplicated": existing is not None,
            "url": f"/v1/blobs/{blob_id}",
        }

    @app.get("/v1/blobs/{blob_id:path}")
    def download_blob(
        blob_id: str,
        range_header: str | None = Header(default=None, alias="Range"),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
        client: AppClientRecord = Depends(blob_access),
    ) -> Response:
        blob_id = blob_id.strip()
        m = _SHA256_BLOB_RE.fullmatch(blob_id)
        if not m:
            raise HTTPException(status_code=400, detail="Invalid blob_id: expected sha256:<64-hex>")
        allowed, upload_mime_type = state.index.blob_access(blob_id, client)
        if not allowed:
            raise missing_blob(blob_id)
        asset = state.index.get_asset(blob_id)
        file_path = blob_file(blob_id, asset)
        if file_path is None:
            raise missing_blob(blob_id)

        etag = f'"{m.group(1)}"'
        base_headers = {
            "ETag": etag,
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        }
        if if_none_match and if_none_match.strip() == etag:
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=base_headers)

        mime_type = upload_mime_type or (asset.mime_type if asset is not None else "application/octet-stream")
        file_size = file_path.stat().st_size
        if range_header:
            rm = _RANGE_RE.match(range_header.strip())
            if not rm:
                raise HTTPException(status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE, detail="Invalid Range")
            start_s, end_s = rm.group(1), rm.group(2)
            if not start_s and not end_s:
                raise HTTPException(status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE, detail="Empty Range")
            if not start_s:
                suffix_len = int(end_s)
                start_b = max(0, file_size - suffix_len)
                end_b = file_size - 1
            else:
                start_b = int(start_s)
                end_b = int(end_s) if end_s else file_size - 1
            if start_b >= file_size or start_b > end_b:
                raise HTTPException(
                    status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                    detail="Range out of bounds",
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
            end_b = min(end_b, file_size - 1)
            length = end_b - start_b + 1
            with file_path.open("rb") as f:
                f.seek(start_b)
                chunk = f.read(length)
            return Response(
                content=chunk,
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                media_type=mime_type,
                headers={
                    **base_headers,
                    "Content-Range": f"bytes {start_b}-{end_b}/{file_size}",
                    "Content-Length": str(length),
                },
            )

        data = file_path.read_bytes()
        return Response(
            content=data,
            status_code=status.HTTP_200_OK,
            media_type=mime_type,
            headers={**base_headers, "Content-Length": str(len(data))},
        )

    # -------- 6. 3-Stage Search (1: Preset Template -> 2: Model Plan -> 3: Model Answer; No RAG) --------

    @app.get("/v1/search/templates")
    def get_search_templates(
        domains: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        client: AppClientRecord = Depends(search_access),
    ) -> dict[str, Any]:
        req_domains = [d.strip() for d in domains.split(",") if d.strip()] if domains else None
        eff_domains = _resolve_read_domains(client, req_domains)
        catalog = build_table_catalog(state.index.list_table_schemas(eff_domains, kind=kind))
        return {"templates": list_preset_templates(catalog)}

    @app.post("/v1/search")
    def search_records(
        req: SearchRequest,
        request: Request,
        client: AppClientRecord = Depends(search_access),
    ) -> dict[str, Any]:
        if not req.query.strip() and not req.template and not (req.related_query and req.related_query.strip()) and not req.related_where:
            raise HTTPException(status_code=422, detail="Either query, template, related_query, or related_where is required")
        trace = {} if req.include_trace else None
        started = time.perf_counter()
        result = run_search(req, request, client, trace)
        retrieved = time.perf_counter()
        active_reader = evidence_reader or state.intent_reader
        answer_fn = (
            planner.complete_ephemeral
            if not req.lexical_only and should_synthesize_answer(active_reader)
            else None
        )
        question_for_answer = (
            req.query.strip()
            or (f"执行预设模板 {req.template}" if req.template else (req.related_query or "").strip() or "跨表关联筛选")
        )
        answer_text, answer_source = synthesize_answer(
            question_for_answer, result["search_plan"], result["results"],
            result.get("structured"), answer_fn, fallback=result.get("search_fallback"),
        )
        result["answer"] = answer_text
        result["answer_source"] = answer_source
        if trace is not None:
            trace["search_ms"] = round((retrieved - started) * 1000, 2)
            trace["answer_ms"] = round((time.perf_counter() - retrieved) * 1000, 2)
            result["trace"] = trace
        return result

    def run_search(req: SearchRequest, request: Request, client: AppClientRecord, trace: dict | None) -> dict[str, Any]:
        eff_domains = _resolve_read_domains(client, req.domains)
        explicit_roles = req.roles is not None
        ref_tables = state.index.list_reference_tables(eff_domains)
        if explicit_roles:
            eff_roles: list[RecordRole] | None = _parse_roles(req.roles)
            exclude_tables: list[tuple[str, str]] | None = None
        elif req.kind or req.include_reference:
            eff_roles = None
            exclude_tables = None
        else:
            eff_roles = [RecordRole.FACT, RecordRole.ENTITY]
            exclude_tables = ref_tables or None
        target_ver = req.version if req.version is not None else state.index.get_active_version()
        try:
            zone = search_timezone(req.timezone)
            bounds = search_range(req.start, req.end, zone)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        schemas = state.index.list_table_schemas(eff_domains, kind=req.kind)
        schemas_by_id = {f"{t.domain}/{t.kind}": t for t in schemas}
        table_stats = state.index.table_catalog_stats(
            domains=eff_domains,
            roles=eff_roles if explicit_roles else None,
            archive_version=target_ver,
            max_privacy_level=client.max_privacy_level,
        )
        catalog = build_table_catalog(schemas, stats=table_stats)
        question = f"{req.previous_query}；追问：{req.query}" if req.previous_query else req.query
        fallback: str | None = None
        planned_topic: str | None = None
        planned_windows: list[tuple[datetime | None, datetime | None]] | None = None
        planned_evidence: EvidenceState | None = None
        intent_source: Literal["literal", "model", "template"] | None = None

        def _maybe_expand(rows_list: list[dict[str, Any]], matched_keys: dict[tuple[str, str], set[str]] | None = None) -> None:
            if not req.expand_relations or not rows_list:
                return
            expand_serialized_records(
                state.index,
                rows_list,
                schemas_by_id=schemas_by_id,
                archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                allowed_domains=client.allowed_domains,
                matched_keys_by_rel=matched_keys,
            )

        # Explicit Cross-Table Reverse Filter (related_query / related_where)
        clean_rel_q = (req.related_query or "").strip()
        clean_rel_where = req.related_where if isinstance(req.related_where, dict) and req.related_where else None
        if clean_rel_q or clean_rel_where:
            rel_events, matched_keys = reverse_search_via_relations(
                state.index,
                schemas=schemas,
                related_query=clean_rel_q or None,
                related_where=clean_rel_where,
                relation_name=(req.relation or "").strip() or None,
                roles=eff_roles,
                exclude_tables=exclude_tables,
                start=bounds[0],
                end=bounds[1],
                archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                allowed_domains=client.allowed_domains,
                limit=req.top_k,
                scan_limit=structured_record_limit,
            )
            rel_rows: list[dict[str, Any]] = []
            redacted_total = 0
            for ev in rel_events:
                obj, r_cnt = _serialize_record(ev, client)
                rel_rows.append(obj)
                redacted_total += r_cnt
            _maybe_expand(rel_rows, matched_keys)
            rel_plan: dict[str, Any] = {
                "topic": req.query.strip() or clean_rel_q or "跨表关联筛选",
                "timezone": zone.key,
                "intent_source": "relation",
                "related_query": clean_rel_q or None,
                "related_where": clean_rel_where,
                **({"relation": req.relation} if req.relation else {}),
                **({"kind": req.kind} if req.kind else {}),
            }
            state.index.record_audit(
                caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                returned_ids=[row["entity_id"] for row in rel_rows],
                redacted_count=redacted_total,
            )
            return {
                "archive_version": target_ver,
                "privacy_floor": int(client.max_privacy_level),
                "roles": [r.value for r in (eff_roles or [])],
                "mode": "relation",
                "search_plan": rel_plan,
                "count": len(rel_rows),
                "results": rel_rows,
            }

        # ---- Stage 1: Preset Query Templates (Explicit or High-Confidence Match) ----
        template_hit = None
        if req.template:
            template_hit = resolve_explicit_template(
                req.template, req.template_params, catalog, zone, question=req.query,
            )
            if template_hit is None:
                raise HTTPException(status_code=422, detail=f"Unknown or invalid preset template: {req.template}")
        elif not req.lexical_only and not req.previous_query and catalog.tables:
            template_hit = match_preset_template(req.query, catalog, zone)

        if template_hit is not None:
            draft, date_map, template_id = template_hit
            plan_started = time.perf_counter()
            if draft.mode == "report":
                check_scope(request, "records:read")
            mode, search_plan, structured, rows, redacted_total, out_roles = execute_unified_plan(
                draft, catalog, date_map,
                question=req.query or template_id, index=state.index, client=client,
                serialize=lambda ev: _serialize_record(ev, client),
                serialize_for_report=_serialize_record,
                zone=zone, bounds=bounds, roles=eff_roles, privacy=client.max_privacy_level,
                evidence=req.evidence, version=target_ver, limit=req.top_k,
                scan_limit=structured_record_limit, trace=trace,
                exclude_tables=exclude_tables, explicit_roles=explicit_roles,
            )
            assert structured is not None
            _maybe_expand(rows)
            search_plan["intent_source"] = "template"
            search_plan["template"] = template_id
            structured["elapsed_ms"] = round((time.perf_counter() - plan_started) * 1000)
            state.index.record_audit(
                caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                returned_ids=list(dict.fromkeys(
                    row["entity_id"] for row in [*rows, *structured.get("contributors", [])]
                )),
                redacted_count=redacted_total,
            )
            return {
                "archive_version": target_ver, "privacy_floor": int(client.max_privacy_level),
                "roles": [r.value for r in (out_roles or [])], "mode": mode,
                "search_plan": search_plan, "count": len(rows), "results": rows, "structured": structured,
            }

        # ---- Stage 2: Model-Generated Unified Query Plan ----
        has_model = bool(evidence_reader or state.intent_reader) or planner.status() == "warming"
        if not req.lexical_only and has_model:
            literal_hit = (
                not catalog.tables and not req.previous_query and len(req.query.strip()) <= 24
                and not any(ch in req.query for ch in ("?", "？", "吗", "么", "几", "多少"))
                and state.index.query_records(
                    domains=eff_domains, roles=eff_roles, event_type=req.kind,
                    start=bounds[0], end=bounds[1], q=req.query.strip(),
                    evidence=None if req.evidence == "any" else req.evidence,
                    archive_version=target_ver, max_privacy_level=client.max_privacy_level,
                    limit=1, count_total=False,
                )[0]
            )
            if literal_hit:
                intent_source = "literal"
                has_model = False

        if not req.lexical_only and has_model:
            plan_started = time.perf_counter()
            planned = None
            try:
                planned = planner.plan(question, catalog, zone)
            except PlanningUnavailable as exc:
                fallback = exc.reason
                if catalog.tables:
                    structured = {
                        "operation": "unresolved", "reason": exc.reason,
                        "elapsed_ms": round((time.perf_counter() - plan_started) * 1000),
                    }
                    search_plan = {"topic": req.query, "timezone": zone.key, "evidence": req.evidence}
                    state.index.record_audit(
                        caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
                        max_privacy_level=client.max_privacy_level, returned_ids=[], redacted_count=0,
                    )
                    return {
                        "archive_version": target_ver, "privacy_floor": int(client.max_privacy_level),
                        "roles": [r.value for r in (eff_roles or [])], "mode": "structured",
                        "search_plan": search_plan, "count": 0, "results": [], "structured": structured,
                    }

            if planned is None and catalog.tables and fallback is None:
                structured = {
                    "operation": "unresolved", "reason": "unsupported",
                    "elapsed_ms": round((time.perf_counter() - plan_started) * 1000),
                }
                search_plan = {"topic": req.query, "timezone": zone.key, "evidence": req.evidence}
                state.index.record_audit(
                    caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
                    max_privacy_level=client.max_privacy_level, returned_ids=[], redacted_count=0,
                )
                return {
                    "archive_version": target_ver, "privacy_floor": int(client.max_privacy_level),
                    "roles": [r.value for r in (eff_roles or [])], "mode": "structured",
                    "search_plan": search_plan, "count": 0, "results": [], "structured": structured,
                }

            if planned is not None:
                draft, date_map = planned
                if draft.mode == "report":
                    check_scope(request, "records:read")
                mode, search_plan, structured, rows, redacted_total, out_roles = execute_unified_plan(
                    draft, catalog, date_map,
                    question=req.query, index=state.index, client=client,
                    serialize=lambda ev: _serialize_record(ev, client),
                    serialize_for_report=_serialize_record,
                    zone=zone, bounds=bounds, roles=eff_roles, privacy=client.max_privacy_level,
                    evidence=req.evidence, version=target_ver, limit=req.top_k,
                    scan_limit=structured_record_limit, trace=trace,
                    exclude_tables=exclude_tables, explicit_roles=explicit_roles,
                )
                if mode != "search":
                    assert structured is not None
                    _maybe_expand(rows)
                    structured["elapsed_ms"] = round((time.perf_counter() - plan_started) * 1000)
                    state.index.record_audit(
                        caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
                        max_privacy_level=client.max_privacy_level,
                        returned_ids=list(dict.fromkeys(
                            row["entity_id"] for row in [*rows, *structured.get("contributors", [])]
                        )),
                        redacted_count=redacted_total,
                    )
                    return {
                        "archive_version": target_ver, "privacy_floor": int(client.max_privacy_level),
                        "roles": [r.value for r in (out_roles or [])], "mode": mode,
                        "search_plan": search_plan, "count": len(rows), "results": rows, "structured": structured,
                    }
                planned_topic = search_plan.get("topic")
                planned_evidence = search_plan.get("planned_evidence")
                intent_source = "model"
                raw_win = search_plan.get("date_windows") or []
                if raw_win:
                    planned_windows = [
                        (datetime.fromisoformat(w["start"]) if w["start"] else None,
                         datetime.fromisoformat(w["end"]) if w["end"] else None)
                        for w in raw_win
                    ]

        # Lightweight lexical/filter lookup (no vector RAG)
        try:
            plan, (mode, matched, _) = fallback_search(
                state.index, req.query,
                topic=planned_topic, start=req.start, end=req.end, planned_windows=planned_windows,
                timezone_name=req.timezone, evidence=req.evidence, planned_evidence=planned_evidence,
                intent_source="literal" if req.lexical_only else intent_source,
                domains=eff_domains, roles=eff_roles, exclude_tables=exclude_tables, kind=req.kind,
                archive_version=target_ver, max_privacy_level=client.max_privacy_level,
                limit=req.top_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        matched_rel_keys: dict[tuple[str, str], set[str]] | None = None
        if plan.topic and len(matched) < req.top_k and any(t.definition.relations for t in schemas):
            rel_events, rel_keys = reverse_search_via_relations(
                state.index,
                schemas=schemas,
                related_query=plan.topic,
                roles=eff_roles,
                exclude_tables=exclude_tables,
                start=plan.start,
                end=plan.end,
                archive_version=target_ver,
                max_privacy_level=client.max_privacy_level,
                allowed_domains=client.allowed_domains,
                limit=req.top_k,
                scan_limit=structured_record_limit,
            )
            if rel_events:
                matched_rel_keys = rel_keys
                seen_eids = {ev.entity_id or ev.event_id for ev, _ in matched}
                for rev_ev in rel_events:
                    eid = rev_ev.entity_id or rev_ev.event_id
                    if eid not in seen_eids and len(matched) < req.top_k:
                        matched.append((rev_ev, None))
                        seen_eids.add(eid)
                if mode == "lexical" and matched_rel_keys:
                    mode = "relation"

        results: list[dict[str, Any]] = []
        redacted_total = 0
        for ev, score in matched:
            obj, r_cnt = _serialize_record(ev, client)
            obj["score"] = score
            results.append(obj)
            redacted_total += r_cnt
        _maybe_expand(results, matched_rel_keys)

        state.index.record_audit(
            caller=f"app:{client.app_id}", tool_name="http:search", archive_version=target_ver,
            max_privacy_level=client.max_privacy_level,
            returned_ids=[ev.entity_id or ev.event_id for ev, _ in matched],
            redacted_count=redacted_total,
        )
        return {
            "archive_version": target_ver,
            "privacy_floor": int(client.max_privacy_level),
            "roles": [r.value for r in (eff_roles or [])],
            "mode": mode,
            "search_plan": plan.model_dump(mode="json"),
            "count": len(results),
            "results": results,
            **({"search_fallback": fallback} if fallback else {}),
        }

    if evidence_reader is not None:
        @app.post("/v1/search/evidence")
        def search_source_evidence(
            req: EvidenceSearchRequest,
            client: AppClientRecord = Depends(search_access),
        ) -> dict[str, Any]:
            domains = _resolve_read_domains(client, req.domains)
            roles = _parse_roles(req.roles) if req.roles is not None else [RecordRole.FACT, RecordRole.ENTITY]
            version = req.version if req.version is not None else state.index.get_active_version()
            try:
                zone = search_timezone(req.timezone)
                lower = search_bound(req.start, zone, upper=False)
                upper = search_bound(req.end, zone, upper=True)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if lower and upper and lower > upper:
                raise HTTPException(status_code=422, detail="Invalid evidence search time range")

            try:
                records, _, _ = state.index.query_records(
                    domains=domains, roles=roles, archive_version=version,
                    max_privacy_level=client.max_privacy_level, start=lower, end=upper, limit=-1,
                )
                sources = []
                for record in records:
                    view, _ = ContinuumMCPGateway._sanitize_event_for_caller(record, client.max_privacy_level)
                    summary = view.get("text_summary", "")
                    if not summary.strip():
                        continue
                    entity_id = view["entity_id"]
                    group = view["payload"].get(req.group_by) if req.group_by else None
                    subject = group if isinstance(group, str) and group.strip() else entity_id
                    sources.append(EvidenceSource(record.event_id, entity_id, subject, view["source_id"],
                                                  summary, record.event_time_start))
                candidates = select_subjects(req.query, sources)
                count = len(candidates)
                if count > 64:
                    raise HTTPException(status_code=422, detail="Narrow the evidence search to at most 64 source excerpts")
                citations = evidence_reader.read(req.query, candidates, mode=req.mode, zone=zone)
            except (ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(status_code=503, detail="Source evidence inference unavailable") from exc

            state.index.record_audit(
                caller=f"app:{client.app_id}", tool_name="http:search:evidence", archive_version=version,
                max_privacy_level=client.max_privacy_level,
                returned_ids=list(dict.fromkeys(cite.event_id for cite in citations)), redacted_count=0,
            )
            response: dict[str, Any] = dict(archive_version=version, sources_considered=count, citations=citations)
            if req.mode == "schedule":
                return {**response, "dates": sorted({cite.date for cite in citations if cite.date})}
            outcomes = recap(citations)
            if req.mode == "confirmed-list":
                return {**response, "items": [subject for subject, value in outcomes.items() if value == "yes"],
                        "recap": outcomes}
            return {**response, "verdict": verdict(citations), "recap": outcomes}

    return app


def run_server() -> None:
    import uvicorn

    host = os.environ.get("CONTINUUM_HOST", "127.0.0.1")
    port = int(os.environ.get("CONTINUUM_PORT", "8765"))
    enable_sem = os.environ.get("CONTINUUM_ENABLE_SEMANTIC", "0").strip() != "0"
    app = create_backend_app(enable_semantic_search=enable_sem,
                             structured_prewarm=os.environ.get("CONTINUUM_SEARCH_PREWARM", "1") != "0",
                             structured_timeout=float(os.environ.get("CONTINUUM_STRUCTURED_TIMEOUT", "18")),
                             structured_record_limit=int(os.environ.get("CONTINUUM_STRUCTURED_RECORD_LIMIT", "2048")))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
