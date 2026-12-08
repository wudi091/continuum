from __future__ import annotations

from datetime import datetime
from enum import IntEnum, StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class PrivacyLevel(IntEnum):
    L0_LOCAL_ONLY = 0      # Raw chat logs, full transcripts, private notes (never leaves local)
    L1_CONTROLLED = 1      # Short vetted excerpts / structured record metadata
    L2_AGGREGATE = 2       # Derived metrics, counts, coverage summaries


class TimePrecision(StrEnum):
    SECOND = "second"
    MINUTE = "minute"
    DAY = "day"
    MONTH = "month"


class SourceKind(StrEnum):
    AUTHORITATIVE = "authoritative"
    AGENT_REPORTED = "agent_reported"
    DERIVED_PROPOSAL = "derived_proposal"


class StorageMode(StrEnum):
    MANAGED = "managed"    # Content-addressed copy stored inside vault/blobs/
    LINKED = "linked"      # Zero-copy external reference kept in place on disk


class RecordRole(StrEnum):
    """Distinguishes AI-meaningful history/entities from app-internal reference catalogs."""

    FACT = "fact"          # Timestamped real-world events -> timeline, AI search & review
    ENTITY = "entity"      # Long-lived mutable business records (tasks, books, notes) -> searchable
    CATALOG = "catalog"    # App dictionaries/templates (exercise lib, categories) -> excluded from AI by default


class MediaKind(StrEnum):
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    TEXT = "text"
    JSON = "json"
    BINARY = "binary"


class EvidenceRef(BaseModel):
    blob_id: str
    locator: dict[str, Any] = Field(default_factory=dict)


class AssetRecord(BaseModel):
    """Immutable-hash-keyed media/file asset supporting both managed & zero-copy linked modes."""

    asset_id: str  # "sha256:<64-hex>"
    archive_version: int = Field(default=1, ge=1)
    storage_mode: StorageMode = StorageMode.MANAGED
    media_kind: MediaKind = MediaKind.BINARY
    mime_type: str = "application/octet-stream"
    filename: str = ""
    source_path: str | None = None  # Original external path for linked assets
    blob_relpath: str | None = None  # Relative path inside vault for managed assets
    size_bytes: int = Field(default=0, ge=0)
    mtime_ns: int | None = None
    captured_at: datetime | None = None
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None
    thumb_relpath: str | None = None
    missing_on_disk: bool = False
    extra_meta: dict[str, Any] = Field(default_factory=dict)


class EventRecord(BaseModel):
    event_id: str
    entity_id: str | None = None
    revision: int = Field(default=1, ge=1)
    record_role: RecordRole = RecordRole.FACT
    archive_version: int = Field(default=1, ge=1)
    domain: str
    event_type: str
    event_time_start: datetime
    event_time_end: datetime
    time_precision: TimePrecision = TimePrecision.DAY
    source_id: str
    source_kind: SourceKind = SourceKind.AUTHORITATIVE
    privacy_level: PrivacyLevel = PrivacyLevel.L1_CONTROLLED
    supersedes_event_id: str | None = None
    is_tombstone: bool = False
    tags: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    text_summary: str = ""
    schema_version: int | None = Field(default=None, ge=1)
    write_request_id: str | None = None

    @model_validator(mode="after")
    def _validate_record(self) -> "EventRecord":
        if self.event_time_end < self.event_time_start:
            raise ValueError("event_time_end must be >= event_time_start")
        if not self.entity_id:
            self.entity_id = self.event_id
        return self


class CoverageWindow(BaseModel):
    source_id: str
    domain: str
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def _validate_range(self) -> "CoverageWindow":
        if self.end < self.start:
            raise ValueError("coverage end must be >= start")
        return self


class BatchManifestEntry(BaseModel):
    version_id: int = Field(ge=1)
    batch_relpath: str
    batch_sha256: str
    event_count: int = Field(ge=0)
    assets_relpath: str | None = None
    assets_sha256: str | None = None
    asset_count: int = Field(default=0, ge=0)
    committed_at: datetime
    coverage_windows: list[CoverageWindow] = Field(default_factory=list)


class VaultManifest(BaseModel):
    schema_version: int = 2
    latest_version: int = 0
    batches: list[BatchManifestEntry] = Field(default_factory=list)


class AsyncJobRecord(BaseModel):
    job_id: int = 0
    idempotency_key: str
    job_type: str  # "thumb" | "embed" | "enrich" | "asr" | "ocr" | "rollup"
    asset_id: str | None = None
    target_event_id: str | None = None
    status: str = "pending"  # "pending" | "running" | "done" | "failed" | "dead"
    attempts: int = 0
    max_attempts: int = 3
    payload: dict[str, Any] = Field(default_factory=dict)
    error_msg: str | None = None


class CompiledRollup(BaseModel):
    rollup_id: str
    rollup_kind: str  # "weekly" | "monthly" | "ledger_snapshot"
    archive_version: int
    window_start: datetime
    window_end: datetime
    title: str
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence_event_ids: list[str] = Field(default_factory=list)
    created_at: datetime


class ProposalRecord(BaseModel):
    proposal_id: str
    archive_version: int
    proposal_type: str  # "event_link" | "commitment_transition" | "decision_transition" | "event_append"
    confidence: float = Field(ge=0.0, le=1.0)
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    status: str = "pending"  # "pending" | "accepted" | "rejected"


class AuditLogRecord(BaseModel):
    audit_id: int = 0
    caller: str
    tool_name: str
    archive_version: int
    max_privacy_level: PrivacyLevel
    returned_ids: list[str] = Field(default_factory=list)
    redacted_count: int = 0
    created_at: datetime


class AppClientRecord(BaseModel):
    """Registered frontend / agent client identity (never carries token hashes)."""

    app_id: str
    name: str
    client_kind: Literal["app", "mcp"] = "app"
    allowed_domains: list[str] | None = None  # None means unrestricted across all domains
    allowed_mcp_tools: list[str] | None = None  # None means all tools permitted by role/domains
    max_privacy_level: PrivacyLevel = PrivacyLevel.L1_CONTROLLED
    can_write: bool = True
    is_admin: bool = False
    created_at: datetime
    revoked_at: datetime | None = None


class KVEntry(BaseModel):
    """Per-app mutable configuration / state entry separated from immutable timeline events."""

    namespace: str
    key: str
    value: Any
    updated_at: datetime


class QueryPlan(BaseModel):
    question: str
    start: datetime
    end: datetime
    domains: list[str] = Field(default_factory=list)
    archive_version: int | None = None
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY
    metrics: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class ReviewClaim(BaseModel):
    claim_id: str
    topic: str
    statement: str
    status: str  # "supported" | "insufficient_data" | "superseded"
    evidence_event_ids: list[str] = Field(default_factory=list)
    evidence_blob_ids: list[str] = Field(default_factory=list)
    numeric_value: float | None = None


class ReviewResult(BaseModel):
    archive_version: int
    window_start: datetime
    window_end: datetime
    model_id: str
    coverage_gaps: list[str] = Field(default_factory=list)
    claims: list[ReviewClaim] = Field(default_factory=list)
    narrative: str
    citation_guard_passed: bool = True
    rejected_ungrounded_claims: int = 0


class ReviewDiff(BaseModel):
    from_version: int
    to_version: int
    changed_claims: list[dict[str, Any]] = Field(default_factory=list)
    added_evidence_event_ids: list[str] = Field(default_factory=list)
    removed_evidence_event_ids: list[str] = Field(default_factory=list)
    coverage_changes: dict[str, Any] = Field(default_factory=dict)
