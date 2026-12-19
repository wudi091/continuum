from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from continuum.domain.models import (
    AppClientRecord,
    AssetRecord,
    AsyncJobRecord,
    AuditLogRecord,
    CompiledRollup,
    CoverageWindow,
    EventRecord,
    EvidenceRef,
    KVEntry,
    MediaKind,
    PrivacyLevel,
    ProposalRecord,
    RecordRole,
    SourceKind,
    StorageMode,
    TimePrecision,
)
from continuum.domain.table_schema import EvidenceState, InstallationConflict, RegisteredTable
from continuum.index.base import ReadIndex, SimulatedCrashError
from continuum.index.substring import candidate_rows, install_trigrams
from continuum.vault.store import VaultStore


STATE_INDEX_PATH = Path("state/index.db")
_PENDING_VECTOR = ("embedding_ready = 0 AND is_tombstone = 0 "
                   "AND superseded_at_version IS NULL AND record_role != 'catalog'")

# A record's schema version determines which table rule it uses.
# A missing rule in a table that declares other states evaluates to false.
_EVIDENCE_SQL = """
    COALESCE((
        SELECT CASE
            WHEN NOT EXISTS (SELECT 1 FROM json_each(s.definition_json, '$.search_evidence')) THEN NULL
            WHEN json_type(s.definition_json, ?) IS NULL THEN 0
            ELSE NOT EXISTS (
                SELECT 1 FROM json_each(s.definition_json, ?) wanted
                WHERE NOT EXISTS (
                    SELECT 1 FROM json_each(events_idx.payload_json) actual
                    WHERE actual.key = wanted.key AND actual.atom IS wanted.atom
                      AND (actual.type = wanted.type OR (
                        actual.type IN ('integer', 'real') AND wanted.type IN ('integer', 'real')
                      ))
                )
            )
        END FROM record_schemas s
        WHERE s.domain = events_idx.domain AND s.kind = events_idx.event_type
          AND s.schema_version = events_idx.schema_version
    ), CASE
        WHEN json_type(payload_json, '$.status') IS NOT NULL THEN
            CASE lower(json_extract(payload_json, '$.status'))
                WHEN 'scheduled' THEN 'planned' WHEN 'canceled' THEN 'cancelled'
                ELSE lower(json_extract(payload_json, '$.status')) END = ?
        ELSE ? = 'planned' AND COALESCE(json_type(payload_json, '$.active'), 'true') = 'true'
            AND (lower(event_type) IN ('plan', 'schedule')
                 OR lower(event_type) GLOB '*_plan' OR lower(event_type) GLOB '*_schedule')
    END)
"""


def _search_text(entity_id: str, domain: str, kind: str, tags: list[str], summary: str, payload_json: str) -> str:
    return f"{entity_id} {domain} {kind} {' '.join(tags)} {summary} {payload_json}".lower()


def _to_iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _from_iso_utc(raw: str) -> datetime:
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    return datetime.fromisoformat(raw)


def _visible_record_scope(
    version: int, privacy_level: PrivacyLevel, domains: list[str] | None, roles: list[RecordRole] | None,
) -> tuple[list[str], list[object]]:
    if version <= 0 or domains == [] or roles == []:
        return ["0"], []
    clauses = [
        "archive_version <= ?", "(superseded_at_version IS NULL OR superseded_at_version > ?)",
        "is_tombstone = 0", "privacy_level >= ?",
    ]
    params: list[object] = [version, version, int(privacy_level)]
    if domains is not None:
        clauses.append("domain IN (" + ",".join("?" for _ in domains) + ")")
        params.extend(domains)
    if roles is not None:
        clauses.append("record_role IN (" + ",".join("?" for _ in roles) + ")")
        params.extend(role.value for role in roles)
    return clauses, params


def _registered_table(domain: str, kind: str, version: int, definition: str) -> RegisteredTable:
    return RegisteredTable(domain=domain, kind=kind, schema_version=version, definition=json.loads(definition))


class SQLiteReadIndex(ReadIndex):
    """Thread-safe, WAL-tuned SQLite V2 implementation of Continuum's full 8-table storage layer."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._validated_table = lru_cache(maxsize=512)(_registered_table)
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @classmethod
    def open_backend(cls, data_root: Path, vault: VaultStore) -> Self:
        """Open durable application state, migrating the previous SQLite location once."""
        db_path = data_root / STATE_INDEX_PATH
        legacy_path = data_root / "cache" / "index.db"
        with vault.write_lock:
            if not db_path.exists() and legacy_path.is_file():
                db_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=db_path.parent) as work:
                    staged_path = Path(work) / db_path.name
                    legacy_uri = f"{legacy_path.resolve().as_uri()}?mode=ro"
                    with closing(sqlite3.connect(legacy_uri, uri=True)) as source, closing(
                        sqlite3.connect(staged_path)
                    ) as target:
                        source.backup(target)
                    os.replace(staged_path, db_path)
            return cls(db_path)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def backup_to(self, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            target = sqlite3.connect(target_path)
            try:
                self._conn.backup(target)
            finally:
                target.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS archive_versions (
                        version_id    INTEGER PRIMARY KEY,
                        status        TEXT NOT NULL CHECK (status IN ('building', 'committed', 'failed')),
                        batch_path    TEXT NOT NULL,
                        batch_sha256  TEXT NOT NULL,
                        assets_path   TEXT,
                        assets_sha256 TEXT,
                        committed_at  TEXT
                    );

                    CREATE TABLE IF NOT EXISTS active_pointer (
                        id                INTEGER PRIMARY KEY CHECK (id = 1),
                        active_version_id INTEGER NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS assets_idx (
                        asset_id        TEXT PRIMARY KEY,
                        archive_version INTEGER NOT NULL,
                        storage_mode    TEXT NOT NULL CHECK (storage_mode IN ('managed', 'linked')),
                        media_kind      TEXT NOT NULL,
                        mime_type       TEXT NOT NULL,
                        filename        TEXT NOT NULL,
                        source_path     TEXT,
                        blob_relpath    TEXT,
                        size_bytes      INTEGER NOT NULL DEFAULT 0,
                        mtime_ns        INTEGER,
                        captured_at     TEXT,
                        width           INTEGER,
                        height          INTEGER,
                        duration_sec    REAL,
                        thumb_relpath   TEXT,
                        missing_on_disk INTEGER NOT NULL DEFAULT 0,
                        extra_meta_json TEXT NOT NULL DEFAULT '{}'
                    );
                    CREATE INDEX IF NOT EXISTS idx_assets_path ON assets_idx (source_path);
                    CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets_idx (media_kind, captured_at);

                    CREATE TABLE IF NOT EXISTS events_idx (
                        event_id              TEXT PRIMARY KEY,
                        entity_id             TEXT NOT NULL DEFAULT '',
                        revision              INTEGER NOT NULL DEFAULT 1,
                        schema_version        INTEGER,
                        record_role           TEXT NOT NULL DEFAULT 'fact',
                        archive_version       INTEGER NOT NULL,
                        superseded_at_version INTEGER,
                        domain                TEXT NOT NULL,
                        event_type            TEXT NOT NULL,
                        event_time_start      TEXT NOT NULL,
                        event_time_end        TEXT NOT NULL,
                        time_precision        TEXT NOT NULL,
                        source_id             TEXT NOT NULL,
                        source_kind           TEXT NOT NULL,
                        privacy_level         INTEGER NOT NULL,
                        is_tombstone          INTEGER NOT NULL DEFAULT 0,
                        supersedes_event_id   TEXT,
                        tags_json             TEXT NOT NULL DEFAULT '[]',
                        payload_json          TEXT NOT NULL,
                        evidence_refs_json    TEXT NOT NULL,
                        text_summary          TEXT NOT NULL,
                        search_text           TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_events_ver
                        ON events_idx (archive_version, superseded_at_version, domain);
                    CREATE INDEX IF NOT EXISTS idx_events_time
                        ON events_idx (domain, event_time_start, event_time_end);
                    CREATE INDEX IF NOT EXISTS idx_events_table
                        ON events_idx (domain, event_type, archive_version);
                    CREATE INDEX IF NOT EXISTS idx_events_table_timeline
                        ON events_idx (domain, event_type, event_time_start, event_id);
                    CREATE INDEX IF NOT EXISTS idx_events_entity
                        ON events_idx (entity_id, revision);
                    CREATE INDEX IF NOT EXISTS idx_events_role
                        ON events_idx (record_role, domain, archive_version);

                    CREATE TABLE IF NOT EXISTS source_coverage (
                        source_id       TEXT NOT NULL,
                        domain          TEXT NOT NULL,
                        archive_version INTEGER NOT NULL,
                        start_time      TEXT NOT NULL,
                        end_time        TEXT NOT NULL,
                        PRIMARY KEY (source_id, domain, archive_version)
                    );

                    CREATE TABLE IF NOT EXISTS event_embeddings (
                        event_id TEXT PRIMARY KEY,
                        dim      INTEGER NOT NULL,
                        vec      BLOB NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS event_enrichments (
                        event_id      TEXT PRIMARY KEY,
                        semantic_tags TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS async_jobs (
                        job_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        idempotency_key TEXT UNIQUE NOT NULL,
                        job_type        TEXT NOT NULL,
                        asset_id        TEXT,
                        target_event_id TEXT,
                        status          TEXT NOT NULL DEFAULT 'pending'
                                        CHECK (status IN ('pending', 'running', 'done', 'failed', 'dead')),
                        attempts        INTEGER NOT NULL DEFAULT 0,
                        max_attempts    INTEGER NOT NULL DEFAULT 3,
                        payload_json    TEXT NOT NULL DEFAULT '{}',
                        locked_at       TEXT,
                        error_msg       TEXT,
                        updated_at      TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_jobs_status ON async_jobs (status, job_type, job_id);

                    CREATE TABLE IF NOT EXISTS compiled_rollups (
                        rollup_id          TEXT PRIMARY KEY,
                        rollup_kind        TEXT NOT NULL,
                        archive_version    INTEGER NOT NULL,
                        window_start       TEXT NOT NULL,
                        window_end         TEXT NOT NULL,
                        title              TEXT NOT NULL,
                        summary            TEXT NOT NULL,
                        metrics_json       TEXT NOT NULL DEFAULT '{}',
                        evidence_ids_json  TEXT NOT NULL DEFAULT '[]',
                        created_at         TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS proposals (
                        proposal_id     TEXT PRIMARY KEY,
                        archive_version INTEGER NOT NULL,
                        proposal_type   TEXT NOT NULL,
                        confidence      REAL NOT NULL,
                        payload_json    TEXT NOT NULL,
                        evidence_json   TEXT NOT NULL,
                        status          TEXT NOT NULL DEFAULT 'pending'
                                        CHECK (status IN ('pending', 'accepted', 'rejected'))
                    );

                    CREATE TABLE IF NOT EXISTS write_idempotency (
                        idempotency_key TEXT PRIMARY KEY,
                        event_id        TEXT NOT NULL,
                        archive_version INTEGER NOT NULL,
                        created_at      TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS mcp_audit_log (
                        audit_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        caller            TEXT NOT NULL,
                        tool_name         TEXT NOT NULL,
                        archive_version   INTEGER NOT NULL,
                        max_privacy_level INTEGER NOT NULL,
                        returned_ids_json TEXT NOT NULL,
                        redacted_count    INTEGER NOT NULL DEFAULT 0,
                        created_at        TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS app_clients (
                        app_id                  TEXT PRIMARY KEY,
                        name                    TEXT NOT NULL,
                        client_kind             TEXT NOT NULL DEFAULT 'app'
                                                CHECK (client_kind IN ('app', 'mcp')),
                        token_hash              TEXT UNIQUE NOT NULL,
                        allowed_domains_json    TEXT,
                        writable_domains_json   TEXT,
                        writable_tables_json    TEXT,
                        allowed_mcp_tools_json  TEXT,
                        max_privacy_level       INTEGER NOT NULL DEFAULT 1
                                                CHECK (max_privacy_level IN (0, 1, 2)),
                        can_write               INTEGER NOT NULL DEFAULT 1,
                        is_admin                INTEGER NOT NULL DEFAULT 0,
                        created_at              TEXT NOT NULL,
                        revoked_at              TEXT
                    );

                    CREATE TABLE IF NOT EXISTS app_kv (
                        namespace  TEXT NOT NULL,
                        key        TEXT NOT NULL,
                        value_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (namespace, key)
                    );

                    CREATE TABLE IF NOT EXISTS record_schemas (
                        domain         TEXT NOT NULL,
                        kind           TEXT NOT NULL,
                        schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
                        definition_json TEXT NOT NULL,
                        PRIMARY KEY (domain, kind, schema_version)
                    );

                    CREATE TABLE IF NOT EXISTS blob_uploads (
                        blob_id         TEXT NOT NULL,
                        app_id          TEXT NOT NULL,
                        archive_version INTEGER NOT NULL,
                        mime_type       TEXT NOT NULL,
                        PRIMARY KEY (blob_id, app_id)
                    );
                    """
                )
                # Idempotent column upgrade for pre-existing SQLite index files
                self._conn.execute("BEGIN IMMEDIATE")
                existing_cols = {
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(events_idx)").fetchall()
                }
                if "entity_id" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN entity_id TEXT NOT NULL DEFAULT ''")
                    self._conn.execute("UPDATE events_idx SET entity_id = event_id WHERE entity_id = ''")
                if "revision" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
                if "schema_version" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN schema_version INTEGER")
                if "record_role" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN record_role TEXT NOT NULL DEFAULT 'fact'")
                if "tags_json" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")
                if "search_text" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN search_text TEXT")
                # Resume interrupted upgrades and cover records written by older clients.
                if self._conn.execute("SELECT 1 FROM events_idx WHERE search_text IS NULL LIMIT 1").fetchone():
                    self._conn.execute("DROP TRIGGER IF EXISTS events_fts_insert")
                    def backfill(entity, domain, kind, tags, summary, payload):
                        return _search_text(entity, domain, kind, json.loads(tags), summary, payload)

                    self._conn.create_function("backfill_text", 6, backfill)
                    self._conn.execute("""
                        UPDATE events_idx SET search_text = backfill_text(
                            COALESCE(NULLIF(entity_id, ''), event_id), domain, event_type,
                            tags_json, text_summary, payload_json
                        ) WHERE search_text IS NULL
                    """)
                self._trigrams = install_trigrams(self._conn)
                if "embedding_ready" not in existing_cols:
                    self._conn.execute("ALTER TABLE events_idx ADD COLUMN embedding_ready INTEGER NOT NULL DEFAULT 0")
                    self._conn.execute("""
                        UPDATE events_idx SET embedding_ready = 1
                        WHERE event_id IN (SELECT event_id FROM event_embeddings)
                    """)
                self._conn.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_pending_vectors ON events_idx(archive_version)
                    WHERE {_PENDING_VECTOR}
                """)
                # Search, enrichment and background jobs all populate or invalidate this cache.
                self._conn.execute("""
                    CREATE TRIGGER IF NOT EXISTS vector_insert AFTER INSERT ON event_embeddings BEGIN
                        UPDATE events_idx SET embedding_ready = 1 WHERE event_id = new.event_id;
                    END
                """)
                self._conn.execute("""
                    CREATE TRIGGER IF NOT EXISTS vector_delete AFTER DELETE ON event_embeddings BEGIN
                        UPDATE events_idx SET embedding_ready = 0 WHERE event_id = old.event_id;
                    END
                """)
                self._conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_recent
                    ON events_idx(event_time_start, COALESCE(NULLIF(entity_id, ''), event_id))
                """)
                app_cols = {
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(app_clients)").fetchall()
                }
                if "client_kind" not in app_cols:
                    self._conn.execute("ALTER TABLE app_clients ADD COLUMN client_kind TEXT NOT NULL DEFAULT 'app'")
                if "allowed_mcp_tools_json" not in app_cols:
                    self._conn.execute("ALTER TABLE app_clients ADD COLUMN allowed_mcp_tools_json TEXT")
                if "writable_domains_json" not in app_cols:
                    self._conn.execute("ALTER TABLE app_clients ADD COLUMN writable_domains_json TEXT")
                if "writable_tables_json" not in app_cols:
                    self._conn.execute("ALTER TABLE app_clients ADD COLUMN writable_tables_json TEXT")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_entity ON events_idx (entity_id, revision)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_role ON events_idx (record_role, domain, archive_version)"
                )
                if self._conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'event_blob_refs'").fetchone() is None:
                    self._conn.execute(
                        "CREATE TABLE event_blob_refs (event_id TEXT NOT NULL, blob_id TEXT NOT NULL, "
                        "PRIMARY KEY (event_id, blob_id))"
                    )
                    self._conn.execute("CREATE INDEX idx_event_blob_refs_blob ON event_blob_refs (blob_id)")
                    records = self._conn.execute(
                        "SELECT event_id, evidence_refs_json FROM events_idx WHERE evidence_refs_json <> '[]'"
                    )
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO event_blob_refs (event_id, blob_id) VALUES (?, ?)",
                        ((event_id, ref["blob_id"].strip()) for event_id, raw in records for ref in json.loads(raw)),
                    )

    def get_active_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT active_version_id FROM active_pointer WHERE id = 1"
            ).fetchone()
            return int(row["active_version_id"]) if row else 0

    def rebuild_from_vault(self, vault: VaultStore) -> int:
        """Wipe all rebuildable projection tables and deterministically rebuild from Vault truth."""
        with vault.write_lock, self._lock:
            with self._conn:
                self._conn.executescript(
                    """
                    DELETE FROM active_pointer;
                    DELETE FROM source_coverage;
                    DELETE FROM event_embeddings;
                    DELETE FROM event_enrichments;
                    DELETE FROM event_blob_refs;
                    DELETE FROM events_idx;
                    DELETE FROM assets_idx;
                    DELETE FROM archive_versions;
                    """
                )
            version = self.sync_from_vault(vault)
            with self._conn:
                self._conn.execute(
                    """
                    DELETE FROM write_idempotency
                    WHERE NOT EXISTS (
                        SELECT 1 FROM events_idx AS e
                        WHERE e.event_id = write_idempotency.event_id
                          AND e.archive_version = write_idempotency.archive_version
                    )
                    """
                )
            return version

    def sync_from_vault(
        self,
        vault: VaultStore,
        *,
        fail_after_events: int | None = None,
    ) -> int:
        with vault.write_lock, self._lock:
            active = self.get_active_version()

            for entry in vault.batches_after(active):
                # Clean up any partial rows from a prior crashed attempt of this version
                with self._conn:
                    self._conn.execute(
                        "DELETE FROM event_blob_refs WHERE event_id IN "
                        "(SELECT event_id FROM events_idx WHERE archive_version = ?)",
                        (entry.version_id,),
                    )
                    self._conn.execute(
                        "DELETE FROM events_idx WHERE archive_version = ?",
                        (entry.version_id,),
                    )
                    self._conn.execute(
                        "DELETE FROM assets_idx WHERE archive_version = ?",
                        (entry.version_id,),
                    )
                    self._conn.execute(
                        "UPDATE events_idx SET superseded_at_version = NULL WHERE superseded_at_version = ?",
                        (entry.version_id,),
                    )
                    self._conn.execute(
                        "DELETE FROM source_coverage WHERE archive_version = ?",
                        (entry.version_id,),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO archive_versions
                            (version_id, status, batch_path, batch_sha256, assets_path, assets_sha256, committed_at)
                        VALUES (?, 'building', ?, ?, ?, ?, NULL)
                        ON CONFLICT(version_id) DO UPDATE SET
                            status = 'building',
                            batch_path = excluded.batch_path,
                            batch_sha256 = excluded.batch_sha256,
                            assets_path = excluded.assets_path,
                            assets_sha256 = excluded.assets_sha256,
                            committed_at = NULL
                        """,
                        (
                            entry.version_id,
                            entry.batch_relpath,
                            entry.batch_sha256,
                            entry.assets_relpath,
                            entry.assets_sha256,
                        ),
                    )

                events = vault.read_batch_events(entry)
                assets = vault.read_batch_assets(entry)
                processed = 0
                cur = self._conn.cursor()
                try:
                    cur.execute("BEGIN")
                    # Project assets first (idempotent upsert by sha256 asset_id, updating latest source_path on move)
                    for asset in assets:
                        cur.execute(
                            """
                            INSERT INTO assets_idx (
                                asset_id, archive_version, storage_mode, media_kind, mime_type,
                                filename, source_path, blob_relpath, size_bytes, mtime_ns,
                                captured_at, width, height, duration_sec, thumb_relpath,
                                missing_on_disk, extra_meta_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(asset_id) DO UPDATE SET
                                storage_mode = CASE WHEN excluded.blob_relpath IS NOT NULL
                                                    THEN excluded.storage_mode ELSE assets_idx.storage_mode END,
                                blob_relpath = COALESCE(excluded.blob_relpath, assets_idx.blob_relpath),
                                mime_type = CASE WHEN excluded.blob_relpath IS NOT NULL
                                                 THEN excluded.mime_type ELSE assets_idx.mime_type END,
                                media_kind = CASE WHEN excluded.blob_relpath IS NOT NULL
                                                  THEN excluded.media_kind ELSE assets_idx.media_kind END,
                                filename = excluded.filename,
                                source_path = COALESCE(excluded.source_path, assets_idx.source_path),
                                mtime_ns = COALESCE(excluded.mtime_ns, assets_idx.mtime_ns),
                                width = COALESCE(excluded.width, assets_idx.width),
                                height = COALESCE(excluded.height, assets_idx.height),
                                duration_sec = COALESCE(excluded.duration_sec, assets_idx.duration_sec),
                                thumb_relpath = COALESCE(excluded.thumb_relpath, assets_idx.thumb_relpath),
                                missing_on_disk = excluded.missing_on_disk
                            """,
                            (
                                asset.asset_id,
                                entry.version_id,
                                asset.storage_mode.value,
                                asset.media_kind.value,
                                asset.mime_type,
                                asset.filename,
                                asset.source_path,
                                asset.blob_relpath,
                                asset.size_bytes,
                                asset.mtime_ns,
                                _to_iso_utc(asset.captured_at) if asset.captured_at else None,
                                asset.width,
                                asset.height,
                                asset.duration_sec,
                                asset.thumb_relpath,
                                1 if asset.missing_on_disk else 0,
                                json.dumps(asset.extra_meta, ensure_ascii=False),
                            ),
                        )

                    for ev in events:
                        if fail_after_events is not None and processed >= fail_after_events:
                            cur.execute(
                                "UPDATE archive_versions SET status = 'failed' WHERE version_id = ?",
                                (entry.version_id,),
                            )
                            self._conn.commit()
                            raise SimulatedCrashError(
                                f"Simulated crash while indexing v{entry.version_id} after {processed} events"
                            )

                        payload_json = json.dumps(ev.payload, ensure_ascii=False)
                        try:
                            cur.execute(
                                """
                                INSERT INTO events_idx (
                                    event_id, entity_id, revision, schema_version, record_role,
                                    archive_version, superseded_at_version, domain, event_type,
                                    event_time_start, event_time_end, time_precision, source_id, source_kind,
                                    privacy_level, is_tombstone, supersedes_event_id, tags_json, payload_json,
                                    evidence_refs_json, text_summary, search_text
                                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    ev.event_id,
                                    ev.entity_id or ev.event_id,
                                    ev.revision,
                                    ev.schema_version,
                                    ev.record_role.value,
                                    entry.version_id,
                                    ev.domain,
                                    ev.event_type,
                                    _to_iso_utc(ev.event_time_start),
                                    _to_iso_utc(ev.event_time_end),
                                    ev.time_precision.value,
                                    ev.source_id,
                                    ev.source_kind.value,
                                    int(ev.privacy_level),
                                    1 if ev.is_tombstone else 0,
                                    ev.supersedes_event_id,
                                    json.dumps(ev.tags, ensure_ascii=False),
                                    payload_json,
                                    json.dumps(
                                        [ref.model_dump(mode="json") for ref in ev.evidence_refs],
                                        ensure_ascii=False,
                                    ),
                                    ev.text_summary,
                                    _search_text(ev.entity_id or ev.event_id, ev.domain, ev.event_type,
                                                 ev.tags, ev.text_summary, payload_json),
                                ),
                            )
                        except sqlite3.IntegrityError as exc:
                            self._conn.rollback()
                            raise ValueError(
                                f"Duplicate event_id '{ev.event_id}' already exists; "
                                "use supersedes_event_id with a new event_id for revisions."
                            ) from exc

                        cur.executemany(
                            "INSERT OR IGNORE INTO event_blob_refs (event_id, blob_id) VALUES (?, ?)",
                            ((ev.event_id, ref.blob_id.strip()) for ref in ev.evidence_refs),
                        )
                        if ev.supersedes_event_id:
                            cur.execute("DELETE FROM event_embeddings WHERE event_id = ?", (ev.supersedes_event_id,))
                            cur.execute(
                                """
                                UPDATE events_idx
                                SET superseded_at_version = ?
                                WHERE event_id = ? AND (superseded_at_version IS NULL OR superseded_at_version > ?)
                                """,
                                (entry.version_id, ev.supersedes_event_id, entry.version_id),
                            )
                        if ev.write_request_id:
                            cur.execute(
                                """
                                INSERT INTO write_idempotency
                                    (idempotency_key, event_id, archive_version, created_at)
                                VALUES (?, ?, ?, ?)
                                ON CONFLICT(idempotency_key) DO UPDATE SET
                                    event_id = excluded.event_id,
                                    archive_version = excluded.archive_version,
                                    created_at = excluded.created_at
                                """,
                                (ev.write_request_id, ev.event_id, entry.version_id, _to_iso_utc(entry.committed_at)),
                            )
                        processed += 1

                    now_iso = _to_iso_utc(datetime.now(timezone.utc))
                    for cov in entry.coverage_windows:
                        cur.execute(
                            """
                            INSERT OR REPLACE INTO source_coverage
                                (source_id, domain, archive_version, start_time, end_time)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                cov.source_id,
                                cov.domain,
                                entry.version_id,
                                _to_iso_utc(cov.start),
                                _to_iso_utc(cov.end),
                            ),
                        )
                    cur.execute(
                        "UPDATE archive_versions SET status = 'committed', committed_at = ? WHERE version_id = ?",
                        (now_iso, entry.version_id),
                    )
                    cur.execute(
                        """
                        INSERT INTO active_pointer (id, active_version_id) VALUES (1, ?)
                        ON CONFLICT(id) DO UPDATE SET active_version_id = excluded.active_version_id
                        """,
                        (entry.version_id,),
                    )
                    self._conn.commit()
                except SimulatedCrashError:
                    raise
                except Exception:
                    if self._conn.in_transaction:
                        self._conn.rollback()
                    raise
                finally:
                    cur.close()
                active = entry.version_id

            return active

    # ---------------- Assets CRUD & Integrity ----------------

    @staticmethod
    def _row_to_asset(row: sqlite3.Row) -> AssetRecord:
        return AssetRecord(
            asset_id=row["asset_id"],
            archive_version=row["archive_version"],
            storage_mode=StorageMode(row["storage_mode"]),
            media_kind=MediaKind(row["media_kind"]),
            mime_type=row["mime_type"],
            filename=row["filename"],
            source_path=row["source_path"],
            blob_relpath=row["blob_relpath"],
            size_bytes=row["size_bytes"],
            mtime_ns=row["mtime_ns"],
            captured_at=_from_iso_utc(row["captured_at"]) if row["captured_at"] else None,
            width=row["width"],
            height=row["height"],
            duration_sec=row["duration_sec"],
            thumb_relpath=row["thumb_relpath"],
            missing_on_disk=bool(row["missing_on_disk"]),
            extra_meta=json.loads(row["extra_meta_json"]),
        )

    def get_asset(self, asset_id: str) -> AssetRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM assets_idx WHERE asset_id = ?",
                (asset_id,),
            ).fetchone()
            return self._row_to_asset(row) if row else None

    def blob_access(self, blob_id: str, app: AppClientRecord) -> tuple[bool, str | None]:
        """Resolve access through a live record or an unassociated upload's own MIME type."""
        if app.is_admin and app.allowed_domains is None and app.max_privacy_level == PrivacyLevel.L0_LOCAL_ONLY:
            return True, None
        if app.max_privacy_level >= PrivacyLevel.L2_AGGREGATE:
            return False, None

        # Draft grants end at the first later association, even if that record is removed.
        domains = app.allowed_domains
        domain_clause = "1" if domains is None else "0"
        if domains:
            domain_clause = "r.domain IN (" + ",".join("?" for _ in domains) + ")"
        with self._lock:
            row = self._conn.execute(
                f"""
                WITH refs AS (
                    SELECT e.archive_version, e.superseded_at_version, e.domain, e.privacy_level,
                           a.active_version_id AS active_version
                    FROM event_blob_refs AS b
                    JOIN events_idx AS e ON e.event_id = b.event_id
                    JOIN active_pointer AS a ON e.archive_version <= a.active_version_id
                    WHERE b.blob_id = ? AND e.is_tombstone = 0
                )
                SELECT EXISTS (
                    SELECT 1 FROM refs AS r
                    WHERE (r.superseded_at_version IS NULL OR r.superseded_at_version > r.active_version)
                      AND r.privacy_level >= ? AND {domain_clause}
                ) AS via_record, (
                    SELECT u.mime_type FROM blob_uploads AS u
                    JOIN active_pointer AS a ON u.archive_version <= a.active_version_id
                    WHERE u.blob_id = ? AND u.app_id = ?
                      AND NOT EXISTS (SELECT 1 FROM refs WHERE archive_version > u.archive_version)
                ) AS draft_mime_type
                """,
                (blob_id, int(app.max_privacy_level), *(domains or []), blob_id, app.app_id),
            ).fetchone()
        return (True, None) if row["via_record"] else (row["draft_mime_type"] is not None, row["draft_mime_type"])

    def record_blob_upload(self, blob_id: str, app_id: str, mime_type: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO blob_uploads (blob_id, app_id, archive_version, mime_type) VALUES (?, ?, ?, ?)
                ON CONFLICT (blob_id, app_id) DO UPDATE SET
                    archive_version = excluded.archive_version, mime_type = excluded.mime_type
                """,
                (blob_id, app_id, self.get_active_version(), mime_type),
            )

    def list_assets(self, *, media_kind: MediaKind | None = None) -> list[AssetRecord]:
        with self._lock:
            if media_kind is not None:
                rows = self._conn.execute(
                    "SELECT * FROM assets_idx WHERE media_kind = ? ORDER BY captured_at DESC, asset_id ASC",
                    (media_kind.value,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM assets_idx ORDER BY captured_at DESC, asset_id ASC"
                ).fetchall()
            return [self._row_to_asset(r) for r in rows]

    def find_asset_by_source_path(self, source_path: str) -> AssetRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM assets_idx WHERE source_path = ?",
                (source_path,),
            ).fetchone()
            return self._row_to_asset(row) if row else None

    def update_asset_location(
        self, asset_id: str, *, new_path: str, filename: str, mtime_ns: int
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE assets_idx
                SET source_path = ?, filename = ?, mtime_ns = ?, missing_on_disk = 0
                WHERE asset_id = ?
                """,
                (new_path, filename, mtime_ns, asset_id),
            )

    def update_asset_thumb(self, asset_id: str, thumb_relpath: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE assets_idx SET thumb_relpath = ? WHERE asset_id = ?",
                (thumb_relpath, asset_id),
            )

    def verify_linked_assets_on_disk(self) -> dict[str, int]:
        """Check all linked assets on disk and update `missing_on_disk` flags."""
        present = 0
        missing = 0
        with self._lock:
            rows = self._conn.execute(
                "SELECT asset_id, source_path FROM assets_idx WHERE storage_mode = 'linked'"
            ).fetchall()
            with self._conn:
                for r in rows:
                    sp = r["source_path"]
                    exists = bool(sp and Path(sp).is_file())
                    self._conn.execute(
                        "UPDATE assets_idx SET missing_on_disk = ? WHERE asset_id = ?",
                        (0 if exists else 1, r["asset_id"]),
                    )
                    if exists:
                        present += 1
                    else:
                        missing += 1
        return {"present": present, "missing": missing}

    # ---------------- Persistent Async Job Queue ----------------

    def enqueue_job(
        self,
        *,
        idempotency_key: str,
        job_type: str,
        asset_id: str | None = None,
        target_event_id: str | None = None,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
    ) -> AsyncJobRecord:
        now_iso = _to_iso_utc(datetime.now(timezone.utc))
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM async_jobs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_job(existing)
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO async_jobs
                        (idempotency_key, job_type, asset_id, target_event_id, status, attempts, max_attempts, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', 0, ?, ?, ?)
                    """,
                    (
                        idempotency_key,
                        job_type,
                        asset_id,
                        target_event_id,
                        max_attempts,
                        json.dumps(payload or {}, ensure_ascii=False),
                        now_iso,
                    ),
                )
                jid = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (jid,)).fetchone()
            return self._row_to_job(row)

    def claim_next_job(
        self,
        *,
        job_types: list[str] | None = None,
        stale_timeout_sec: int = 300,
    ) -> AsyncJobRecord | None:
        """Atomically reclaim stale running locks and claim the next pending job."""
        now = datetime.now(timezone.utc)
        now_iso = _to_iso_utc(now)
        stale_cutoff = _to_iso_utc(now - timedelta(seconds=stale_timeout_sec))

        with self._lock:
            with self._conn:
                # Reclaim crashed workers' stale locks
                self._conn.execute(
                    """
                    UPDATE async_jobs
                    SET status = CASE WHEN attempts >= max_attempts THEN 'dead' ELSE 'pending' END,
                        locked_at = NULL,
                        error_msg = COALESCE(error_msg, 'reclaimed_stale_lock'),
                        updated_at = ?
                    WHERE status = 'running' AND locked_at IS NOT NULL AND locked_at <= ?
                    """,
                    (now_iso, stale_cutoff),
                )

                if job_types:
                    ph = ",".join("?" for _ in job_types)
                    row = self._conn.execute(
                        f"SELECT * FROM async_jobs WHERE status = 'pending' AND job_type IN ({ph}) ORDER BY job_id ASC LIMIT 1",
                        job_types,
                    ).fetchone()
                else:
                    row = self._conn.execute(
                        "SELECT * FROM async_jobs WHERE status = 'pending' ORDER BY job_id ASC LIMIT 1"
                    ).fetchone()

                if row is None:
                    return None

                jid = int(row["job_id"])
                self._conn.execute(
                    """
                    UPDATE async_jobs
                    SET status = 'running', attempts = attempts + 1, locked_at = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (now_iso, now_iso, jid),
                )
            updated = self._conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (jid,)).fetchone()
            return self._row_to_job(updated)

    def complete_job(self, job_id: int) -> None:
        now_iso = _to_iso_utc(datetime.now(timezone.utc))
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE async_jobs SET status = 'done', locked_at = NULL, error_msg = NULL, updated_at = ? WHERE job_id = ?",
                (now_iso, job_id),
            )

    def fail_job(self, job_id: int, error_msg: str) -> str:
        """Record failure; re-queue to 'pending' while attempts < max_attempts, else 'dead'."""
        now_iso = _to_iso_utc(datetime.now(timezone.utc))
        with self._lock:
            row = self._conn.execute(
                "SELECT attempts, max_attempts FROM async_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return "missing"
            next_status = "dead" if int(row["attempts"]) >= int(row["max_attempts"]) else "pending"
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE async_jobs
                    SET status = ?, locked_at = NULL, error_msg = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (next_status, error_msg[:1000], now_iso, job_id),
                )
            return next_status

    def job_status(self, job_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT status FROM async_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return row[0] if row else None

    def pending_job_count(self) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM async_jobs WHERE status IN ('pending', 'running')"
            ).fetchone()[0]

    def list_jobs(self, *, status: str | None = None) -> list[AsyncJobRecord]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM async_jobs WHERE status = ? ORDER BY job_id ASC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM async_jobs ORDER BY job_id ASC").fetchall()
            return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> AsyncJobRecord:
        return AsyncJobRecord(
            job_id=int(row["job_id"]),
            idempotency_key=str(row["idempotency_key"]),
            job_type=str(row["job_type"]),
            asset_id=row["asset_id"],
            target_event_id=row["target_event_id"],
            status=str(row["status"]),
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            payload=json.loads(row["payload_json"]),
            error_msg=row["error_msg"],
        )

    # ---------------- Compiled Rollups, Proposals, Idempotency & Audit ----------------

    def save_rollup(self, rollup: CompiledRollup) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO compiled_rollups
                    (rollup_id, rollup_kind, archive_version, window_start, window_end, title, summary, metrics_json, evidence_ids_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rollup.rollup_id,
                    rollup.rollup_kind,
                    rollup.archive_version,
                    _to_iso_utc(rollup.window_start),
                    _to_iso_utc(rollup.window_end),
                    rollup.title,
                    rollup.summary,
                    json.dumps(rollup.metrics, ensure_ascii=False),
                    json.dumps(rollup.evidence_event_ids, ensure_ascii=False),
                    _to_iso_utc(rollup.created_at),
                ),
            )

    def list_rollups(self, *, rollup_kind: str | None = None) -> list[CompiledRollup]:
        with self._lock:
            if rollup_kind:
                rows = self._conn.execute(
                    "SELECT * FROM compiled_rollups WHERE rollup_kind = ? ORDER BY window_start DESC",
                    (rollup_kind,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM compiled_rollups ORDER BY window_start DESC"
                ).fetchall()
            return [
                CompiledRollup(
                    rollup_id=r["rollup_id"],
                    rollup_kind=r["rollup_kind"],
                    archive_version=r["archive_version"],
                    window_start=_from_iso_utc(r["window_start"]),
                    window_end=_from_iso_utc(r["window_end"]),
                    title=r["title"],
                    summary=r["summary"],
                    metrics=json.loads(r["metrics_json"]),
                    evidence_event_ids=json.loads(r["evidence_ids_json"]),
                    created_at=_from_iso_utc(r["created_at"]),
                )
                for r in rows
            ]

    def create_proposal(self, proposal: ProposalRecord) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO proposals
                    (proposal_id, archive_version, proposal_type, confidence, payload_json, evidence_json, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    proposal.proposal_id,
                    proposal.archive_version,
                    proposal.proposal_type,
                    proposal.confidence,
                    json.dumps(proposal.payload, ensure_ascii=False),
                    json.dumps(proposal.evidence_ids, ensure_ascii=False),
                    proposal.status,
                ),
            )

    def list_proposals(self, *, status: str | None = None) -> list[ProposalRecord]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM proposals WHERE status = ? ORDER BY proposal_id ASC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM proposals ORDER BY proposal_id ASC").fetchall()
            return [self._row_to_proposal(row) for row in rows]

    @staticmethod
    def _row_to_proposal(row: sqlite3.Row) -> ProposalRecord:
        return ProposalRecord(
            proposal_id=row["proposal_id"],
            archive_version=row["archive_version"],
            proposal_type=row["proposal_type"],
            confidence=float(row["confidence"]),
            payload=json.loads(row["payload_json"]),
            evidence_ids=json.loads(row["evidence_json"]),
            status=row["status"],
        )

    def get_proposal(self, proposal_id: str) -> ProposalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
            ).fetchone()
            return self._row_to_proposal(row) if row else None

    def update_proposal_status(self, proposal_id: str, status: str) -> ProposalRecord | None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE proposals SET status = ? WHERE proposal_id = ?",
                (status, proposal_id),
            )
            return self.get_proposal(proposal_id)

    def lookup_write_idempotency(self, key: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT w.event_id, w.archive_version FROM write_idempotency AS w
                JOIN events_idx AS e ON e.event_id = w.event_id AND e.archive_version = w.archive_version
                JOIN active_pointer AS a ON e.archive_version <= a.active_version_id
                WHERE w.idempotency_key = ?
                """,
                (key,),
            ).fetchone()
            return (str(row["event_id"]), int(row["archive_version"])) if row else None

    def record_write_idempotency(self, key: str, event_id: str, archive_version: int) -> None:
        now_iso = _to_iso_utc(datetime.now(timezone.utc))
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO write_idempotency (idempotency_key, event_id, archive_version, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, event_id, archive_version, now_iso),
            )

    def record_audit(
        self,
        *,
        caller: str,
        tool_name: str,
        archive_version: int,
        max_privacy_level: PrivacyLevel,
        returned_ids: list[str],
        redacted_count: int = 0,
    ) -> AuditLogRecord:
        now = datetime.now(timezone.utc)
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO mcp_audit_log
                    (caller, tool_name, archive_version, max_privacy_level, returned_ids_json, redacted_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    caller,
                    tool_name,
                    archive_version,
                    int(max_privacy_level),
                    json.dumps(returned_ids, ensure_ascii=False),
                    redacted_count,
                    _to_iso_utc(now),
                ),
            )
            aid = int(cur.lastrowid)
        return AuditLogRecord(
            audit_id=aid,
            caller=caller,
            tool_name=tool_name,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
            returned_ids=returned_ids,
            redacted_count=redacted_count,
            created_at=now,
        )

    def count_recent_mcp_writes(self, caller: str, window_seconds: int) -> int:
        """Count committed MCP mutations (add/update/delete) by `caller` within the trailing window."""
        cutoff = _to_iso_utc(datetime.now(timezone.utc) - timedelta(seconds=max(1, int(window_seconds))))
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM mcp_audit_log
                WHERE caller = ? AND tool_name IN ('add', 'update', 'delete') AND created_at >= ?
                """,
                (caller, cutoff),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def list_audit_logs(self, *, limit: int = 100) -> list[AuditLogRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mcp_audit_log ORDER BY audit_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                AuditLogRecord(
                    audit_id=int(r["audit_id"]),
                    caller=r["caller"],
                    tool_name=r["tool_name"],
                    archive_version=int(r["archive_version"]),
                    max_privacy_level=PrivacyLevel(int(r["max_privacy_level"])),
                    returned_ids=json.loads(r["returned_ids_json"]),
                    redacted_count=int(r["redacted_count"]),
                    created_at=_from_iso_utc(r["created_at"]),
                )
                for r in rows
            ]

    # ---------------- Multi-App Clients & Per-App KV Store ----------------

    @staticmethod
    def _row_to_app_client(row: sqlite3.Row) -> AppClientRecord:
        cols = set(row.keys())
        allowed_raw = row["allowed_domains_json"]
        writable_raw = row["writable_domains_json"] if "writable_domains_json" in cols else None
        tables_raw = row["writable_tables_json"] if "writable_tables_json" in cols else None
        tools_raw = row["allowed_mcp_tools_json"] if "allowed_mcp_tools_json" in cols else None
        kind_val = str(row["client_kind"]) if "client_kind" in cols and row["client_kind"] else "app"
        return AppClientRecord(
            app_id=str(row["app_id"]),
            name=str(row["name"]),
            client_kind="mcp" if kind_val == "mcp" else "app",
            allowed_domains=json.loads(allowed_raw) if allowed_raw is not None else None,
            writable_domains=json.loads(writable_raw) if writable_raw is not None else None,
            writable_tables=json.loads(tables_raw) if tables_raw is not None else None,
            allowed_mcp_tools=json.loads(tools_raw) if tools_raw is not None else None,
            max_privacy_level=PrivacyLevel(int(row["max_privacy_level"])),
            can_write=bool(row["can_write"]),
            is_admin=bool(row["is_admin"]),
            created_at=_from_iso_utc(row["created_at"]),
            revoked_at=_from_iso_utc(row["revoked_at"]) if row["revoked_at"] else None,
        )

    def register_app_client(
        self,
        *,
        app_id: str,
        name: str,
        token_hash: str,
        client_kind: str = "app",
        allowed_domains: list[str] | None = None,
        writable_domains: list[str] | None = None,
        writable_tables: list[str] | None = None,
        allowed_mcp_tools: list[str] | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L1_CONTROLLED,
        can_write: bool = True,
        is_admin: bool = False,
        provision: Callable[[], None] | None = None,
    ) -> AppClientRecord:
        app = AppClientRecord(
            app_id=app_id,
            name=name,
            client_kind="mcp" if client_kind == "mcp" else "app",
            allowed_domains=allowed_domains,
            writable_domains=writable_domains,
            writable_tables=writable_tables,
            allowed_mcp_tools=allowed_mcp_tools,
            max_privacy_level=max_privacy_level,
            can_write=can_write,
            is_admin=is_admin,
            created_at=datetime.now(timezone.utc),
        )
        with self._lock, self._conn:
            self._insert_app_client(app, token_hash)
            if provision is not None:
                provision()
        return app

    def _insert_app_client(self, app: AppClientRecord, token_hash: str) -> None:
        self._conn.execute(
            """
            INSERT INTO app_clients (
                app_id, name, client_kind, token_hash, allowed_domains_json,
                writable_domains_json, writable_tables_json, allowed_mcp_tools_json, max_privacy_level, can_write, is_admin, created_at, revoked_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                app.app_id,
                app.name,
                app.client_kind,
                token_hash,
                json.dumps(app.allowed_domains, ensure_ascii=False) if app.allowed_domains is not None else None,
                json.dumps(app.writable_domains, ensure_ascii=False) if app.writable_domains is not None else None,
                json.dumps(app.writable_tables, ensure_ascii=False) if app.writable_tables is not None else None,
                json.dumps(app.allowed_mcp_tools, ensure_ascii=False) if app.allowed_mcp_tools is not None else None,
                int(app.max_privacy_level),
                int(app.can_write),
                int(app.is_admin),
                _to_iso_utc(app.created_at),
            ),
        )

    def update_app_client(
        self,
        app_id: str,
        *,
        name: str | None = None,
        update_allowed_domains: bool = False,
        allowed_domains: list[str] | None = None,
        update_writable_domains: bool = False,
        writable_domains: list[str] | None = None,
        update_writable_tables: bool = False,
        writable_tables: list[str] | None = None,
        update_allowed_mcp_tools: bool = False,
        allowed_mcp_tools: list[str] | None = None,
        max_privacy_level: PrivacyLevel | None = None,
        can_write: bool | None = None,
    ) -> AppClientRecord | None:
        with self._lock, self._conn:
            existing = self.get_app_client(app_id)
            if existing is None or existing.revoked_at is not None:
                return None
            new_name = name if name is not None else existing.name
            new_domains = allowed_domains if update_allowed_domains else existing.allowed_domains
            new_writable = writable_domains if update_writable_domains else existing.writable_domains
            new_tables = writable_tables if update_writable_tables else existing.writable_tables
            new_tools = allowed_mcp_tools if update_allowed_mcp_tools else existing.allowed_mcp_tools
            new_priv = max_privacy_level if max_privacy_level is not None else existing.max_privacy_level
            new_write = can_write if can_write is not None else existing.can_write
            self._conn.execute(
                """
                UPDATE app_clients
                SET name = ?, allowed_domains_json = ?, writable_domains_json = ?, writable_tables_json = ?,
                    allowed_mcp_tools_json = ?, max_privacy_level = ?, can_write = ?
                WHERE app_id = ? AND revoked_at IS NULL
                """,
                (
                    new_name,
                    json.dumps(new_domains, ensure_ascii=False) if new_domains is not None else None,
                    json.dumps(new_writable, ensure_ascii=False) if new_writable is not None else None,
                    json.dumps(new_tables, ensure_ascii=False) if new_tables is not None else None,
                    json.dumps(new_tools, ensure_ascii=False) if new_tools is not None else None,
                    int(new_priv),
                    int(new_write),
                    app_id,
                ),
            )
            return self.get_app_client(app_id)

    def commit_app_installation(
        self,
        app: AppClientRecord,
        token_hash: str,
        schema_changes: list[RegisteredTable],
        *,
        provision: Callable[[bool], None] | None = None,
    ) -> tuple[AppClientRecord, bool]:
        """Activate the App and all new schema versions in one metadata transaction."""
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            existing = self.get_app_client(app.app_id)
            if existing is None:
                self._insert_app_client(app, token_hash)
            elif (
                existing.revoked_at is not None
                or existing.is_admin
                or existing.allowed_domains != app.allowed_domains
                or existing.can_write != app.can_write
                or existing.max_privacy_level != app.max_privacy_level
            ):
                raise InstallationConflict(f"App '{app.app_id}' has a different or revoked grant")

            self._conn.executemany(
                """
                INSERT INTO record_schemas (domain, kind, schema_version, definition_json)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (table.domain, table.kind, table.schema_version, table.definition.model_dump_json())
                    for table in schema_changes
                ],
            )
            created = existing is None
            if provision is not None:
                provision(created)
            return (existing or app), created

    def list_table_schemas(
        self,
        domains: list[str] | None = None,
        *,
        kind: str | None = None,
        schema_version: int | None = None,
        searchable_only: bool = False,
    ) -> list[RegisteredTable]:
        if domains == []:
            return []
        where: list[str] = []
        params: list[object] = []
        if searchable_only:
            where.append("json_extract(r.definition_json, '$.search_fields') <> '{}'")
        if domains is not None:
            where.append("r.domain IN (" + ",".join("?" for _ in domains) + ")")
            params.extend(domains)
        if kind is not None:
            where.append("r.kind = ?")
            params.append(kind)
        if schema_version is None:
            where.append(
                "r.schema_version = (SELECT MAX(v.schema_version) FROM record_schemas v "
                "WHERE v.domain = r.domain AND v.kind = r.kind)"
            )
        else:
            where.append("r.schema_version = ?")
            params.append(schema_version)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT r.* FROM record_schemas r WHERE {' AND '.join(where)} ORDER BY r.domain, r.kind",
                params,
            ).fetchall()
        # SQL still selects the granted versions on every call. A restore may replace
        # a schema at the same version, so the full contract is part of the cache key.
        return [self._validated_table(
            row["domain"], row["kind"], row["schema_version"], row["definition_json"]
        ).model_copy(deep=True) for row in rows]

    def list_reference_tables(self, domains: list[str] | None = None) -> list[tuple[str, str]]:
        """Return (domain, kind) pairs for tables marked reference_only."""
        return [
            (table.domain, table.kind)
            for table in self.list_table_schemas(domains)
            if table.definition.reference_only
        ]

    def table_catalog_stats(
        self,
        *,
        domains: list[str] | None = None,
        roles: list[RecordRole] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        sample_limit: int = 2,
    ) -> dict[str, dict[str, Any]]:
        """Summarize caller-visible record counts, dominant role, and short summary samples per table."""
        ver = archive_version if archive_version is not None else self.get_active_version()
        clauses, params = _visible_record_scope(ver, max_privacy_level, domains, roles)
        if clauses == ["0"]:
            return {}
        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT domain, event_type, record_role, COUNT(*) AS cnt "
                f"FROM events_idx WHERE {where_sql} "
                f"GROUP BY domain, event_type, record_role",
                params,
            ).fetchall()
            grouped: dict[str, dict[str, Any]] = {}
            role_counts: dict[str, dict[str, int]] = {}
            for row in rows:
                tid = f"{row['domain']}/{row['event_type']}"
                cnt = int(row["cnt"])
                grouped.setdefault(tid, {"count": 0, "role": None, "samples": []})["count"] += cnt
                rc = role_counts.setdefault(tid, {})
                rc[row["record_role"]] = rc.get(row["record_role"], 0) + cnt
            for tid, rc in role_counts.items():
                grouped[tid]["role"] = max(rc.items(), key=lambda item: (item[1], item[0]))[0]
            if sample_limit > 0:
                for tid, info in grouped.items():
                    if info["count"] <= 0:
                        continue
                    dom, kind = tid.split("/", 1)
                    sample_rows = self._conn.execute(
                        f"SELECT text_summary FROM events_idx "
                        f"WHERE {where_sql} AND domain = ? AND event_type = ? AND TRIM(text_summary) <> '' "
                        f"ORDER BY event_time_start DESC LIMIT ?",
                        [*params, dom, kind, max(sample_limit * 4, 8)],
                    ).fetchall()
                    samples: list[str] = []
                    for srow in sample_rows:
                        text = " ".join(str(srow["text_summary"]).split())
                        if not text:
                            continue
                        if len(text) > 28:
                            text = text[:28] + "…"
                        if text not in samples:
                            samples.append(text)
                        if len(samples) >= sample_limit:
                            break
                    info["samples"] = samples
        return grouped

    def list_domains(self, allowed_domains: list[str] | None = None) -> list[str]:
        """List all known data spaces across live records, registered schemas, and writable MCP clients."""
        if allowed_domains == []:
            return []
        with self._lock:
            found: set[str] = set()
            for row in self._conn.execute(
                """
                SELECT DISTINCT domain FROM events_idx
                WHERE is_tombstone = 0 AND superseded_at_version IS NULL
                """
            ).fetchall():
                if row["domain"]:
                    found.add(str(row["domain"]))
            for row in self._conn.execute("SELECT DISTINCT domain FROM record_schemas").fetchall():
                if row["domain"]:
                    found.add(str(row["domain"]))
            for row in self._conn.execute(
                """
                SELECT app_id FROM app_clients
                WHERE client_kind = 'mcp' AND revoked_at IS NULL AND can_write = 1
                """
            ).fetchall():
                if row["app_id"]:
                    found.add(str(row["app_id"]))
        if allowed_domains is not None:
            allowed_set = set(allowed_domains)
            found = {d for d in found if d in allowed_set}
        return sorted(found)

    def list_visible_record_domains(
        self, *, archive_version: int, max_privacy_level: PrivacyLevel,
        domains: list[str] | None, roles: list[RecordRole],
    ) -> list[str]:
        """Find the domains this caller can actually search at the requested snapshot."""
        clauses, params = _visible_record_scope(archive_version, max_privacy_level, domains, roles)
        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(f"SELECT DISTINCT domain FROM events_idx WHERE {where_sql} ORDER BY domain",
                                      params).fetchall()
        return [str(row["domain"]) for row in rows]

    def upsert_admin_client(self, *, app_id: str, name: str, token_hash: str) -> AppClientRecord:
        """Idempotently ensure the bootstrap admin client exists with the given token hash."""
        now = datetime.now(timezone.utc)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO app_clients (
                    app_id, name, token_hash, allowed_domains_json,
                    max_privacy_level, can_write, is_admin, created_at, revoked_at
                ) VALUES (?, ?, ?, NULL, 0, 1, 1, ?, NULL)
                ON CONFLICT(app_id) DO UPDATE SET
                    name = excluded.name,
                    token_hash = excluded.token_hash,
                    max_privacy_level = 0,
                    can_write = 1,
                    is_admin = 1,
                    revoked_at = NULL
                """,
                (app_id, name, token_hash, _to_iso_utc(now)),
            )
            row = self._conn.execute(
                "SELECT * FROM app_clients WHERE app_id = ?", (app_id,)
            ).fetchone()
            assert row is not None
            return self._row_to_app_client(row)

    def get_app_by_token_hash(self, token_hash: str) -> AppClientRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM app_clients WHERE token_hash = ? AND revoked_at IS NULL",
                (token_hash,),
            ).fetchone()
            return self._row_to_app_client(row) if row else None

    def get_app_client(self, app_id: str) -> AppClientRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM app_clients WHERE app_id = ?",
                (app_id,),
            ).fetchone()
            return self._row_to_app_client(row) if row else None

    def list_app_clients(self, *, include_revoked: bool = False) -> list[AppClientRecord]:
        with self._lock:
            if include_revoked:
                rows = self._conn.execute(
                    "SELECT * FROM app_clients ORDER BY created_at ASC, app_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM app_clients WHERE revoked_at IS NULL ORDER BY created_at ASC, app_id ASC"
                ).fetchall()
            return [self._row_to_app_client(r) for r in rows]

    def revoke_app_client(self, app_id: str, *, revoked_at: datetime | None = None) -> bool:
        revoked_iso = _to_iso_utc(revoked_at or datetime.now(timezone.utc))
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE app_clients SET revoked_at = ? WHERE app_id = ? AND revoked_at IS NULL",
                (revoked_iso, app_id),
            )
            return cur.rowcount > 0

    def kv_set(self, namespace: str, key: str, value: Any) -> KVEntry:
        now = datetime.now(timezone.utc)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO app_kv (namespace, key, value_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (namespace, key, json.dumps(value, ensure_ascii=False), _to_iso_utc(now)),
            )
        return KVEntry(namespace=namespace, key=key, value=value, updated_at=now)

    def kv_get(self, namespace: str, key: str) -> KVEntry | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM app_kv WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
            if row is None:
                return None
            return KVEntry(
                namespace=str(row["namespace"]),
                key=str(row["key"]),
                value=json.loads(row["value_json"]),
                updated_at=_from_iso_utc(row["updated_at"]),
            )

    def kv_list(self, namespace: str, *, prefix: str | None = None, limit: int = 200) -> list[KVEntry]:
        with self._lock:
            if prefix:
                rows = self._conn.execute(
                    "SELECT * FROM app_kv WHERE namespace = ? AND key LIKE ? ORDER BY key ASC LIMIT ?",
                    (namespace, f"{prefix}%", limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM app_kv WHERE namespace = ? ORDER BY key ASC LIMIT ?",
                    (namespace, limit),
                ).fetchall()
            return [
                KVEntry(
                    namespace=str(r["namespace"]),
                    key=str(r["key"]),
                    value=json.loads(r["value_json"]),
                    updated_at=_from_iso_utc(r["updated_at"]),
                )
                for r in rows
            ]

    def kv_delete(self, namespace: str, key: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM app_kv WHERE namespace = ? AND key = ?",
                (namespace, key),
            )
            return cur.rowcount > 0

    # ---------------- Unified Entity-Event Filtering & Querying ----------------

    @staticmethod
    def _extract_nested(data: dict[str, Any], path: str) -> tuple[bool, Any]:
        cur: Any = data
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return False, None
        return True, cur

    @classmethod
    def _matches_where(cls, data: dict[str, Any], where: dict[str, Any]) -> bool:
        for field_path, cond in where.items():
            exists, val = cls._extract_nested(data, field_path)
            if isinstance(cond, dict):
                for op, target in cond.items():
                    if op == "exists":
                        if bool(exists) != bool(target):
                            return False
                        continue
                    if op == "eq":
                        if not exists or val != target:
                            return False
                    elif op == "ne":
                        if exists and val == target:
                            return False
                    elif op == "in":
                        if not exists or not isinstance(target, list) or val not in target:
                            return False
                    elif op == "nin":
                        if exists and isinstance(target, list) and val in target:
                            return False
                    elif op == "contains":
                        if not exists:
                            return False
                        if isinstance(val, str) and isinstance(target, str):
                            if target.lower() not in val.lower():
                                return False
                        elif isinstance(val, list):
                            if target not in val:
                                return False
                        else:
                            return False
                    elif op in ("gt", "gte", "lt", "lte"):
                        if not exists or val is None or target is None:
                            return False
                        try:
                            if op == "gt" and not (val > target):
                                return False
                            if op == "gte" and not (val >= target):
                                return False
                            if op == "lt" and not (val < target):
                                return False
                            if op == "lte" and not (val <= target):
                                return False
                        except TypeError:
                            return False
                    else:
                        raise ValueError(f"Unsupported filter operator: {op}")
            else:
                if not exists or val != cond:
                    return False
        return True

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> EventRecord:
        eid = str(row["event_id"])
        ent = str(row["entity_id"]) if row["entity_id"] else eid
        return EventRecord(
            event_id=eid,
            entity_id=ent,
            revision=int(row["revision"]),
            schema_version=row["schema_version"],
            record_role=RecordRole(str(row["record_role"] or "fact")),
            archive_version=row["archive_version"],
            domain=row["domain"],
            event_type=row["event_type"],
            event_time_start=_from_iso_utc(row["event_time_start"]),
            event_time_end=_from_iso_utc(row["event_time_end"]),
            time_precision=TimePrecision(row["time_precision"]),
            source_id=row["source_id"],
            source_kind=SourceKind(row["source_kind"]),
            privacy_level=PrivacyLevel(row["privacy_level"]),
            supersedes_event_id=row["supersedes_event_id"],
            is_tombstone=bool(row["is_tombstone"]),
            tags=json.loads(row["tags_json"] or "[]"),
            payload=json.loads(row["payload_json"]),
            evidence_refs=[
                EvidenceRef.model_validate(x)
                for x in json.loads(row["evidence_refs_json"])
            ],
            text_summary=row["text_summary"],
        )

    def get_event(
        self,
        event_id: str,
        *,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> EventRecord | None:
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= 0:
                return None
            row = self._conn.execute(
                """
                SELECT *
                FROM events_idx
                WHERE event_id = ?
                  AND archive_version <= ?
                  AND (superseded_at_version IS NULL OR superseded_at_version > ?)
                  AND is_tombstone = 0
                  AND privacy_level >= ?
                """,
                (event_id, target_ver, target_ver, int(max_privacy_level)),
            ).fetchone()
            return self._row_to_event(row) if row else None

    def get_record_by_entity(
        self,
        entity_id: str,
        *,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> EventRecord | None:
        """Fetch active revision for stable `entity_id` (falling back to exact `event_id`)."""
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= 0:
                return None
            row = self._conn.execute(
                """
                SELECT *
                FROM events_idx
                WHERE (entity_id = ? OR event_id = ?)
                  AND archive_version <= ?
                  AND (superseded_at_version IS NULL OR superseded_at_version > ?)
                  AND is_tombstone = 0
                  AND privacy_level >= ?
                ORDER BY revision DESC, archive_version DESC
                LIMIT 1
                """,
                (entity_id, entity_id, target_ver, target_ver, int(max_privacy_level)),
            ).fetchone()
            return self._row_to_event(row) if row else None

    def get_latest_entity_revision(self, entity_id: str) -> int:
        """Return highest revision ever committed for `entity_id` (including tombstones), or 0."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(revision) AS max_rev FROM events_idx WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
            return int(row["max_rev"]) if (row and row["max_rev"] is not None) else 0

    def iter_current_table_records(self, domain: str, kind: str) -> Iterator[EventRecord]:
        with self._lock:
            version = self.get_active_version()
            rows = self._conn.execute(
                """
                SELECT * FROM events_idx
                WHERE domain = ? AND event_type = ?
                  AND archive_version <= ?
                  AND (superseded_at_version IS NULL OR superseded_at_version > ?)
                  AND is_tombstone = 0
                """,
                (domain, kind, version, version),
            ).fetchall()
        return (self._row_to_event(row) for row in rows)

    def has_active_table_reference(
        self,
        domain: str,
        kind: str,
        fields: list[str],
        target_id: str,
        *,
        more_visible_than: PrivacyLevel | None = None,
    ) -> bool:
        where = """
            e.domain = ? AND e.event_type = ? AND e.archive_version <= ?
            AND (e.superseded_at_version IS NULL OR e.superseded_at_version > ?)
            AND e.is_tombstone = 0 AND e.entity_id <> ?
            AND (? IS NULL OR e.privacy_level > ?)
        """
        placeholders = ",".join("?" for _ in fields)
        with self._lock:
            version = self.get_active_version()
            params = (domain, kind, version, version, target_id, more_visible_than, more_visible_than)
            try:
                return self._conn.execute(
                    f"""
                    SELECT 1 FROM events_idx e, json_each(e.payload_json) AS field
                    WHERE {where}
                      AND field.key IN ({placeholders}) AND field.type = 'text' AND field.value = ?
                    LIMIT 1
                    """,
                    (*params, *fields, target_id),
                ).fetchone() is not None
            except sqlite3.OperationalError as exc:
                if str(exc) not in ("no such table: json_each", "no such module: json_each"):
                    raise
                # Older SQLite builds can omit JSON support.
                rows = self._conn.execute(f"SELECT e.payload_json FROM events_idx e WHERE {where}", params).fetchall()
        for (raw_json,) in rows:
            payload = json.loads(raw_json)
            if any(payload.get(name) == target_id for name in fields):
                return True
        return False

    def permits_untyped_writes(self, domain: str, kind: str) -> bool:
        """Keep open domains and legacy tables usable when another table opts into schemas."""
        with self._lock:
            managed = self._conn.execute(
                "SELECT 1 FROM record_schemas WHERE domain = ? LIMIT 1", (domain,)
            ).fetchone()
            if managed is None:
                return True
            legacy = self._conn.execute(
                """
                SELECT 1 FROM events_idx
                WHERE domain = ? AND event_type = ?
                  AND archive_version <= ? AND schema_version IS NULL
                LIMIT 1
                """,
                (domain, kind, self.get_active_version()),
            ).fetchone()
            return legacy is not None

    def get_entity_history(
        self,
        entity_id: str,
        *,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> list[EventRecord]:
        """Return the complete immutable Vault revision trail for `entity_id` (including tombstones)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM events_idx
                WHERE entity_id = ?
                  AND privacy_level >= ?
                ORDER BY revision ASC, archive_version ASC, event_id ASC
                """,
                (entity_id, int(max_privacy_level)),
            ).fetchall()
            return [self._row_to_event(r) for r in rows]

    def list_tombstoned_entities_since(
        self,
        since_version: int,
        *,
        domains: list[str] | None = None,
        roles: list[RecordRole] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> list[str]:
        """Return entity_ids soft-deleted in `(since_version, target_ver]` that are not currently active."""
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= since_version:
                return []
            if domains is not None and len(domains) == 0:
                return []
            if roles is not None and len(roles) == 0:
                return []

            sql = """
                SELECT DISTINCT t.entity_id
                FROM events_idx t
                WHERE t.is_tombstone = 1
                  AND t.archive_version > ?
                  AND t.archive_version <= ?
                  AND t.privacy_level >= ?
                  AND NOT EXISTS (
                      SELECT 1 FROM events_idx a
                      WHERE a.entity_id = t.entity_id
                        AND a.archive_version <= ?
                        AND (a.superseded_at_version IS NULL OR a.superseded_at_version > ?)
                        AND a.is_tombstone = 0
                  )
            """
            params: list[object] = [since_version, target_ver, int(max_privacy_level), target_ver, target_ver]
            if domains is not None:
                ph = ",".join("?" for _ in domains)
                sql += f" AND t.domain IN ({ph})"
                params.extend(domains)
            if roles is not None:
                ph = ",".join("?" for _ in roles)
                sql += f" AND t.record_role IN ({ph})"
                params.extend(r.value for r in roles)
            sql += " ORDER BY t.entity_id ASC"
            rows = self._conn.execute(sql, params).fetchall()
            return [str(r["entity_id"]) for r in rows]

    def iter_metric_records(
        self, domain: str, kind: str, version: int, privacy: PrivacyLevel,
        start: datetime | None, end: datetime | None,
        before: tuple[datetime, str] | None = None,
        *, include_catalog: bool = False, batch_size: int = 512,
    ) -> Iterator[EventRecord]:
        roles = None if include_catalog else [RecordRole.FACT, RecordRole.ENTITY]
        clauses, params = _visible_record_scope(version, privacy, [domain], roles)
        clauses.append("event_type = ?")
        params.append(kind)
        if start:
            clauses.append("event_time_end >= ?")
            params.append(_to_iso_utc(start))
        if end:
            clauses.append("event_time_start <= ?")
            params.append(_to_iso_utc(end))
        # Page by immutable event key, releasing the connection between batches.
        cursor = (_to_iso_utc(before[0]), before[1]) if before else ()
        while True:
            boundary = "AND (event_time_start, event_id) < (?, ?)" if cursor else ""
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT * FROM events_idx WHERE {' AND '.join(clauses)} {boundary} "
                    "ORDER BY event_time_start DESC, event_id DESC LIMIT ?", (*params, *cursor, batch_size),
                ).fetchall()
            yield from (self._row_to_event(row) for row in rows)
            if len(rows) < batch_size:
                return
            cursor = rows[-1]["event_time_start"], rows[-1]["event_id"]

    def query_records(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        time_windows: tuple[tuple[datetime | None, datetime | None], ...] | None = None,
        domains: list[str] | None = None,
        roles: list[RecordRole] | None = None,
        event_type: str | None = None,
        event_types: list[str] | None = None,
        exclude_tables: list[tuple[str, str]] | None = None,
        source_id: str | None = None,
        where: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        q: str | None = None,
        required_terms: tuple[str, ...] = (),
        summary_contains: str | None = None,
        count_total: bool = True,
        record_filter: Callable[[EventRecord], bool] | None = None,
        evidence: EvidenceState | None = None,
        since_version: int | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        sort: str = "-occurred_at",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[EventRecord], int, list[str]]:
        """Unified query engine over Vault-backed records (structured JSON filter, sort, sync & pagination)."""
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= 0:
                return [], 0, []
            if domains is not None and len(domains) == 0:
                return [], 0, []
            if roles is not None and len(roles) == 0:
                return [], 0, []

            clauses, params = _visible_record_scope(target_ver, max_privacy_level, domains, roles)

            if evidence is not None:
                rule_path = f"$.search_evidence.{evidence}"
                clauses.append(_EVIDENCE_SQL)
                params.extend((rule_path, rule_path, evidence, evidence))
            if start is not None:
                clauses.append("event_time_end >= ?")
                params.append(_to_iso_utc(start))
            if end is not None:
                clauses.append("event_time_start <= ?")
                params.append(_to_iso_utc(end))
            if time_windows is not None:
                alternatives = []
                for lower, upper in time_windows:
                    if lower is not None and upper is not None and lower > upper:
                        continue
                    conditions = []
                    if lower is not None:
                        conditions.append("event_time_end >= ?")
                        params.append(_to_iso_utc(lower))
                    if upper is not None:
                        conditions.append("event_time_start <= ?")
                        params.append(_to_iso_utc(upper))
                    alternatives.append("(" + (" AND ".join(conditions) or "1") + ")")
                if not alternatives:
                    return [], 0, []
                clauses.append("(" + " OR ".join(alternatives) + ")")
            if event_type:
                clauses.append("event_type = ?")
                params.append(event_type)
            if event_types is not None:
                if not event_types:
                    return [], 0, []
                clauses.append("event_type IN (" + ",".join("?" for _ in event_types) + ")")
                params.extend(event_types)
            if exclude_tables:
                for ex_dom, ex_kind in exclude_tables:
                    clauses.append("NOT (domain = ? AND event_type = ?)")
                    params.extend((ex_dom, ex_kind))
            if summary_contains:
                # Match only the excerpt visible to the caller, before ordering and pagination.
                if max_privacy_level >= PrivacyLevel.L2_AGGREGATE:
                    return [], 0, []
                clauses.append("instr(lower(substr(text_summary, 1, 240)), lower(?)) > 0")
                params.append(summary_contains)
            if source_id:
                clauses.append("source_id = ?")
                params.append(source_id)
            if since_version is not None:
                clauses.append("archive_version > ?")
                params.append(since_version)

            deleted_ids = (
                self.list_tombstoned_entities_since(
                    since_version,
                    domains=domains,
                    roles=roles,
                    archive_version=target_ver,
                    max_privacy_level=max_privacy_level,
                )
                if since_version is not None
                else []
            )
            desc = sort.startswith("-")
            sort_field = sort[1:] if desc else sort
            terms = tuple(dict.fromkeys(t.strip().lower() for t in (q, *required_terms) if t and t.strip()))
            candidates = None
            if terms and self._trigrams:
                candidates = candidate_rows(self._conn, max(terms, key=len))
                if candidates is not None:
                    if not candidates:
                        return [], 0, deleted_ids
                    clauses.append("rowid IN (" + ",".join("?" for _ in candidates) + ")")
                    params.extend(candidates)
            for term in terms:
                clauses.append("instr(search_text, ?) > 0")
                params.append(term)
            where_sql = " AND ".join(clauses)
            entity_expr = "COALESCE(NULLIF(entity_id, ''), event_id)"
            order_columns = {
                "occurred_at": "event_time_start",
                "event_time_start": "event_time_start",
                "archive_version": "archive_version",
                "revision": "revision",
                "entity_id": entity_expr,
            }
            order_column = order_columns.get(sort_field)
            if order_column and not (where or tags or record_filter) and offset >= 0:
                direction = "DESC" if desc else "ASC"
                # Top-k on a common term can stop as soon as the ordered scan fills a page.
                recent = (terms and candidates is None and not count_total and order_column == "event_time_start"
                          and domains is None and not event_type and not event_types and not exclude_tables and limit > 0)
                index_hint = "INDEXED BY idx_events_recent" if recent else ""
                rows = self._conn.execute(
                    f"SELECT * FROM events_idx {index_hint} WHERE {where_sql} "
                    f"ORDER BY {order_column} {direction}, {entity_expr} {direction} LIMIT ? OFFSET ?",
                    [*params, limit, offset],
                ).fetchall()
                total = len(rows) if not count_total or (limit < 0 and offset == 0) else self._conn.execute(
                    f"SELECT COUNT(*) FROM events_idx WHERE {where_sql}", params
                ).fetchone()[0]
                return [self._row_to_event(row) for row in rows], total, deleted_ids

            rows = self._conn.execute(
                f"SELECT * FROM events_idx WHERE {where_sql}",
                params,
            ).fetchall()
            records = [self._row_to_event(r) for r in rows]

            req_tags = {t.strip() for t in (tags or []) if t.strip()}

            filtered: list[EventRecord] = []
            for rec in records:
                if record_filter is not None and not record_filter(rec):
                    continue
                if req_tags and not req_tags.issubset(set(rec.tags)):
                    continue
                if where and not self._matches_where(rec.payload, where):
                    continue
                filtered.append(rec)

            def _sort_key(rec: EventRecord) -> tuple[int, int, Any]:
                if sort_field in ("occurred_at", "event_time_start"):
                    return (0, 0, rec.event_time_start.timestamp())
                if sort_field == "archive_version":
                    return (0, 0, float(rec.archive_version))
                if sort_field == "revision":
                    return (0, 0, float(rec.revision))
                if sort_field == "entity_id":
                    return (0, 1, rec.entity_id or rec.event_id)
                if sort_field.startswith("data."):
                    data_path = sort_field[5:]
                elif sort_field.startswith("payload."):
                    data_path = sort_field[8:]
                else:
                    data_path = sort_field
                exists, val = self._extract_nested(rec.payload, data_path)
                if not exists or val is None:
                    return (1, 2, "")
                if isinstance(val, bool):
                    return (0, 0, float(int(val)))
                if isinstance(val, (int, float)):
                    return (0, 0, float(val))
                return (0, 1, str(val))

            present = [r for r in filtered if _sort_key(r)[0] == 0]
            missing = [r for r in filtered if _sort_key(r)[0] == 1]
            present.sort(
                key=lambda r: (_sort_key(r)[1], _sort_key(r)[2], r.entity_id or r.event_id),
                reverse=desc,
            )
            missing.sort(key=lambda r: r.entity_id or r.event_id)
            ordered = present + missing

            return ordered[offset : offset + limit if limit >= 0 else None], len(ordered), deleted_ids

    def query_events(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        roles: list[RecordRole] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        keywords: list[str] | None = None,
    ) -> list[EventRecord]:
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= 0:
                return []
            if roles is not None and len(roles) == 0:
                return []

            sql = """
                SELECT *
                FROM events_idx
                WHERE archive_version <= ?
                  AND (superseded_at_version IS NULL OR superseded_at_version > ?)
                  AND is_tombstone = 0
                  AND privacy_level >= ?
                  AND event_time_end >= ?
                  AND event_time_start <= ?
            """
            params: list[object] = [
                target_ver,
                target_ver,
                int(max_privacy_level),
                _to_iso_utc(start),
                _to_iso_utc(end),
            ]

            if roles is not None:
                ph = ",".join("?" for _ in roles)
                sql += f" AND record_role IN ({ph})"
                params.extend(r.value for r in roles)
            else:
                # Signal-vs-noise guard: app catalog/dictionary records never pollute AI timelines by default
                sql += " AND record_role != 'catalog'"

            if domains:
                placeholders = ",".join("?" for _ in domains)
                sql += f" AND domain IN ({placeholders})"
                params.extend(domains)

            sql += " ORDER BY event_time_start ASC, event_id ASC"
            rows = self._conn.execute(sql, params).fetchall()

            results: list[EventRecord] = []
            kw_lower = [k.lower() for k in (keywords or []) if k.strip()]
            for row in rows:
                if kw_lower:
                    haystack = (
                        f"{row['domain']} {row['event_type']} {row['text_summary']} {row['payload_json']}"
                    ).lower()
                    if not any(k in haystack for k in kw_lower):
                        continue
                results.append(self._row_to_event(row))
            return results

    def get_coverage(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        archive_version: int | None = None,
    ) -> list[CoverageWindow]:
        with self._lock:
            target_ver = archive_version if archive_version is not None else self.get_active_version()
            if target_ver <= 0:
                return []

            sql = """
                SELECT source_id, domain, start_time, end_time
                FROM source_coverage
                WHERE archive_version <= ?
                  AND end_time >= ?
                  AND start_time <= ?
            """
            params: list[object] = [target_ver, _to_iso_utc(start), _to_iso_utc(end)]
            if domains:
                placeholders = ",".join("?" for _ in domains)
                sql += f" AND domain IN ({placeholders})"
                params.extend(domains)
            sql += " ORDER BY domain ASC, source_id ASC, start_time ASC"

            rows = self._conn.execute(sql, params).fetchall()
            return [
                CoverageWindow(
                    source_id=row["source_id"],
                    domain=row["domain"],
                    start=_from_iso_utc(row["start_time"]),
                    end=_from_iso_utc(row["end_time"]),
                )
                for row in rows
            ]

    def enrich_missing_events(self, provider: Any) -> int:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.event_id, e.event_time_start, e.text_summary, e.payload_json
                FROM events_idx e
                LEFT JOIN event_enrichments enr ON e.event_id = enr.event_id
                WHERE enr.event_id IS NULL AND e.is_tombstone = 0 AND e.record_role != 'catalog'
                ORDER BY e.event_time_start ASC
                """
            ).fetchall()
            if not rows:
                return 0

            sys_prompt = (
                "你是个人档案语义索引器。请为每条个人记录补充 4~6 个简短中文检索标签"
                "（包含上位概念、常见口语同义词与相关场景），用空格分隔，不要解释，不超过 28 字。"
            )
            enriched = 0
            with self._conn:
                for r in rows:
                    eid = str(r["event_id"])
                    summary = str(r["text_summary"])
                    payload_s = str(r["payload_json"])
                    resp = provider._llama.create_chat_completion(
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": f"记录：{summary}\n附加字段：{payload_s}\n标签："},
                        ],
                        temperature=0.0,
                        max_tokens=48,
                    )
                    tags = str(resp["choices"][0]["message"]["content"]).strip().replace("\n", " ")[:80]
                    self._conn.execute(
                        "INSERT OR REPLACE INTO event_enrichments (event_id, semantic_tags) VALUES (?, ?)",
                        (eid, tags),
                    )
                    self._conn.execute("DELETE FROM event_embeddings WHERE event_id = ?", (eid,))
                    enriched += 1
            return enriched

    def get_enrichment_map(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT event_id, semantic_tags FROM event_enrichments").fetchall()
            return {str(r["event_id"]): str(r["semantic_tags"]) for r in rows}

    def clear_embeddings(self) -> int:
        """Delete all cached vectors so the next indexing pass recomputes them cleanly."""
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM event_embeddings")
            return int(cur.rowcount)

    def get_embedding_stats(self) -> dict[str, int]:
        """Return live embedding coverage and embed async-queue counts."""
        with self._lock:
            total_indexable, indexed_count = self._conn.execute("""
                SELECT COUNT(*), COALESCE(SUM(embedding_ready), 0) FROM events_idx
                WHERE is_tombstone = 0 AND superseded_at_version IS NULL AND record_role != 'catalog'
            """).fetchone()
            pending_jobs = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM async_jobs WHERE job_type = 'embed' AND status IN ('pending', 'running')"
                ).fetchone()[0]
            )
            failed_jobs = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM async_jobs WHERE job_type = 'embed' AND status IN ('failed', 'dead')"
                ).fetchone()[0]
            )
            done_jobs = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM async_jobs WHERE job_type = 'embed' AND status = 'done'"
                ).fetchone()[0]
            )
            return {
                "total_indexable": total_indexable,
                "indexed_count": indexed_count,
                "missing_count": total_indexable - indexed_count,
                "pending_jobs": pending_jobs,
                "failed_jobs": failed_jobs,
                "done_jobs": done_jobs,
            }

    @staticmethod
    def _format_embedding_doc(
        *,
        date_part: str,
        domain: str,
        event_type: str,
        text_summary: str,
        tags_list: list[str],
        semantic_tags: str,
        payload_json: str,
    ) -> str:
        all_tags = " ".join(t for t in [*tags_list, semantic_tags.strip()] if t).strip()
        tag_part = f" [标签: {all_tags}]" if all_tags else ""
        payload_part = "" if payload_json.strip() in ("", "{}") else f" {payload_json}"
        return f"{date_part} [{domain}/{event_type}] {text_summary}{tag_part}{payload_part}"

    def has_embedding_work(self) -> bool:
        with self._lock:
            return self._conn.execute(f"""
                SELECT 1 FROM async_jobs WHERE job_type = 'embed' AND status IN ('pending', 'running')
                UNION ALL SELECT 1 FROM events_idx WHERE {_PENDING_VECTOR}
                LIMIT 1
            """).fetchone() is not None

    def index_embeddings(self, embedder: Any, *, batch_size: int = 32, event_id: str | None = None) -> int:
        import numpy as np

        total_indexed = 0
        chunk_limit = max(1, int(batch_size))
        scope = "AND e.event_id = ?" if event_id is not None else ""
        params = (event_id,) if event_id is not None else ()

        while True:
            with self._lock:
                rows = self._conn.execute(
                    f"""
                    SELECT e.event_id, e.domain, e.event_type, e.event_time_start,
                           e.text_summary, e.tags_json, e.payload_json,
                           COALESCE(enr.semantic_tags, '') AS semantic_tags
                    FROM events_idx e
                    LEFT JOIN event_enrichments enr ON e.event_id = enr.event_id
                    WHERE {_PENDING_VECTOR} {scope} AND e.archive_version <= ?
                    ORDER BY e.archive_version
                    LIMIT ?
                    """,
                    (*params, self.get_active_version(), chunk_limit),
                ).fetchall()
            if not rows:
                break

            docs: list[str] = []
            for r in rows:
                try:
                    raw_tags = json.loads(r["tags_json"] or "[]")
                    tags_list = [str(t) for t in raw_tags if str(t).strip()]
                except Exception:
                    tags_list = []
                docs.append(
                    self._format_embedding_doc(
                        date_part=str(r["event_time_start"])[:10],
                        domain=str(r["domain"]),
                        event_type=str(r["event_type"]),
                        text_summary=str(r["text_summary"]),
                        tags_list=tags_list,
                        semantic_tags=str(r["semantic_tags"]),
                        payload_json=str(r["payload_json"]),
                    )
                )

            # Execute CPU/ONNX encoding OUTSIDE self._lock so concurrent HTTP reads/writes never stall!
            vecs: np.ndarray = embedder.encode_documents(docs)
            with self._lock, self._conn:
                for row, vec in zip(rows, vecs, strict=True):
                    arr = np.asarray(vec, dtype=np.float32)
                    inserted = self._conn.execute(
                        f"""INSERT OR IGNORE INTO event_embeddings (event_id, dim, vec)
                            SELECT e.event_id, ?, ? FROM events_idx e
                            LEFT JOIN event_enrichments r USING (event_id)
                            WHERE e.event_id = ? AND {_PENDING_VECTOR} AND COALESCE(r.semantic_tags, '') = ?""",
                        (int(arr.shape[0]), arr.tobytes(), row["event_id"], row["semantic_tags"]),
                    )
                    total_indexed += inserted.rowcount
            if len(rows) < chunk_limit:
                break

        return total_indexed

    def hybrid_search(
        self,
        query: str,
        start: datetime,
        end: datetime,
        *,
        embedder: Any,
        reranker: Any | None = None,
        domains: list[str] | None = None,
        roles: list[RecordRole] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        top_k: int = 4,
        min_cosine: float = 0.30,
        min_rerank_prob: float = 0.008,
    ) -> list[tuple[EventRecord, float, float]]:
        if domains is not None and len(domains) == 0:
            return []
        candidates = self.query_events(
            start,
            end,
            domains=domains,
            roles=roles,
            archive_version=archive_version,
            max_privacy_level=max_privacy_level,
        )
        return self.rank_events(query, candidates, embedder=embedder, reranker=reranker, top_k=top_k,
                                min_cosine=min_cosine, min_rerank_prob=min_rerank_prob)

    def rank_events(
        self, query: str, candidates: list[EventRecord], *, embedder: Any, reranker: Any | None = None,
        top_k: int = 4, min_cosine: float = 0.30, min_rerank_prob: float = 0.008,
        trace: dict | None = None,
    ) -> list[tuple[EventRecord, float, float]]:
        """Rank an already scoped set of visible event revisions."""
        import numpy as np

        if not candidates:
            return []

        # A cold search embeds only its selected revisions. Historical vectors can
        # be used in memory; cache a vector only while its revision and tags are current.
        ids = [e.event_id for e in candidates]
        enr_map: dict[str, str] = {}
        vec_map: dict[str, np.ndarray] = {}
        with self._lock:
            for offset in range(0, len(ids), 500):
                batch = ids[offset:offset + 500]
                ph = ",".join("?" for _ in batch)
                for row in self._conn.execute(
                    f"SELECT e.event_id, v.vec, r.semantic_tags FROM events_idx e "
                    f"LEFT JOIN event_embeddings v USING (event_id) LEFT JOIN event_enrichments r USING (event_id) "
                    f"WHERE e.event_id IN ({ph})", batch,
                ):
                    if row["vec"] is not None:
                        vec_map[row["event_id"]] = np.frombuffer(row["vec"], dtype=np.float32)
                    if row["semantic_tags"]:
                        enr_map[row["event_id"]] = row["semantic_tags"]

        def document(ev: EventRecord) -> str:
            return self._format_embedding_doc(
                date_part=ev.event_time_start.strftime("%Y-%m-%d"), domain=ev.domain, event_type=ev.event_type,
                text_summary=ev.text_summary, tags_list=ev.tags, semantic_tags=enr_map.get(ev.event_id, ""),
                payload_json=json.dumps(ev.payload, ensure_ascii=False),
            )

        missing = [ev for ev in candidates if ev.event_id not in vec_map]
        if missing:
            vectors = embedder.encode_documents([document(ev) for ev in missing])
            cache_rows = []
            for ev, vector in zip(missing, vectors, strict=True):
                vec = np.asarray(vector, dtype=np.float32)
                vec_map[ev.event_id] = vec
                cache_rows.append((len(vec), vec.tobytes(), ev.event_id, enr_map.get(ev.event_id, "")))
            with self._lock, self._conn:
                self._conn.executemany(
                    """INSERT OR IGNORE INTO event_embeddings (event_id, dim, vec)
                       SELECT e.event_id, ?, ? FROM events_idx e LEFT JOIN event_enrichments r USING (event_id)
                       WHERE e.event_id = ? AND e.is_tombstone = 0 AND e.superseded_at_version IS NULL
                         AND e.record_role != 'catalog' AND COALESCE(r.semantic_tags, '') = ?""", cache_rows,
                )

        q_vec = np.asarray(embedder.encode_query(query), dtype=np.float32)
        q_clean = query.strip().lower()
        q_bigrams = {q_clean[i : i + 2] for i in range(max(1, len(q_clean) - 1))} if q_clean else set()

        cos_scores: dict[str, float] = {}
        lex_scores: dict[str, float] = {}
        for ev in candidates:
            v = vec_map.get(ev.event_id)
            cos = float(np.dot(q_vec, v)) if v is not None else 0.0
            cos_scores[ev.event_id] = cos

            tags = enr_map.get(ev.event_id, "")
            rec_tags = " ".join(ev.tags)
            hay = (
                f"{ev.domain} {ev.event_type} {ev.text_summary} {rec_tags} {tags} "
                f"{json.dumps(ev.payload, ensure_ascii=False)}"
            ).lower()
            h_bi = {hay[i : i + 2] for i in range(max(1, len(hay) - 1))}
            lex_scores[ev.event_id] = float(len(q_bigrams & h_bi))

        sem_ranked = sorted(candidates, key=lambda e: cos_scores[e.event_id], reverse=True)
        lex_ranked = sorted(candidates, key=lambda e: (lex_scores[e.event_id], cos_scores[e.event_id]), reverse=True)
        sem_rank = {e.event_id: idx + 1 for idx, e in enumerate(sem_ranked)}
        lex_rank = {e.event_id: idx + 1 for idx, e in enumerate(lex_ranked)}

        recall_pool: list[tuple[EventRecord, float, float]] = []
        for ev in candidates:
            cos = cos_scores[ev.event_id]
            lex = lex_scores[ev.event_id]
            rrf = (1.5 / (15.0 + sem_rank[ev.event_id])) + (
                (0.8 / (15.0 + lex_rank[ev.event_id])) if lex >= 1.0 else 0.0
            )
            if cos >= min_cosine or lex >= 2.0:
                recall_pool.append((ev, rrf, cos))
        recall_pool.sort(key=lambda item: (item[1], item[2]), reverse=True)
        if trace is not None:
            trace["recalled"] = trace.get("recalled", 0) + len(recall_pool)

        if reranker is None:
            return recall_pool[:top_k]

        shortlist = [ev for ev, _, _ in recall_pool[:max(10, top_k)]]
        if not shortlist:
            return []

        probs = reranker.score(query, [document(ev) for ev in shortlist])
        if trace is not None:
            trace["reranked"] = trace.get("reranked", 0) + len(shortlist)
        paired = sorted(
            [(ev, prob, cos_scores[ev.event_id]) for ev, prob in zip(shortlist, probs)],
            key=lambda x: x[1],
            reverse=True,
        )
        if not paired or paired[0][1] < min_rerank_prob:
            return []

        top_prob = paired[0][1]
        rel_floor = max(min_rerank_prob, top_prob * 0.12)
        kept = [
            item
            for item in paired
            if item[1] >= rel_floor or (item[1] >= min_rerank_prob and item[2] >= 0.55)
        ]
        return kept[:top_k]

    def export_app_state(self) -> dict[str, Any]:
        """Export durable app state for atomic backups."""
        with self._lock:
            apps = [dict(r) for r in self._conn.execute("SELECT * FROM app_clients ORDER BY app_id").fetchall()]
            schemas = [
                dict(r)
                for r in self._conn.execute(
                    "SELECT * FROM record_schemas ORDER BY domain, kind, schema_version"
                ).fetchall()
            ]
            kv = [
                dict(r)
                for r in self._conn.execute("SELECT * FROM app_kv ORDER BY namespace, key").fetchall()
            ]
            uploads = [
                dict(r) for r in self._conn.execute("SELECT * FROM blob_uploads ORDER BY blob_id, app_id").fetchall()
            ]
            return {"app_clients": apps, "record_schemas": schemas, "app_kv": kv, "blob_uploads": uploads}

    def import_app_state(self, snapshot: dict[str, Any]) -> None:
        """Atomically replace durable app state from a verified backup snapshot."""
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM app_clients")
                self._conn.execute("DELETE FROM record_schemas")
                self._conn.execute("DELETE FROM app_kv")
                self._conn.execute("DELETE FROM blob_uploads")
                for row in snapshot.get("app_clients", []):
                    self._conn.execute(
                        """
                        INSERT INTO app_clients (
                            app_id, name, token_hash, client_kind, allowed_domains_json,
                            writable_domains_json, writable_tables_json,
                            allowed_mcp_tools_json, max_privacy_level, can_write, is_admin,
                            created_at, revoked_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["app_id"],
                            row["name"],
                            row["token_hash"],
                            row.get("client_kind") or "app",
                            row["allowed_domains_json"],
                            row.get("writable_domains_json"),
                            row.get("writable_tables_json"),
                            row.get("allowed_mcp_tools_json"),
                            row["max_privacy_level"],
                            row["can_write"],
                            row["is_admin"],
                            row["created_at"],
                            row["revoked_at"],
                        ),
                    )
                for row in snapshot.get("record_schemas", []):
                    self._conn.execute(
                        """
                        INSERT INTO record_schemas (domain, kind, schema_version, definition_json)
                        VALUES (?, ?, ?, ?)
                        """,
                        (row["domain"], row["kind"], row["schema_version"], row["definition_json"]),
                    )
                for row in snapshot.get("app_kv", []):
                    self._conn.execute(
                        """
                        INSERT INTO app_kv (namespace, key, value_json, updated_at)
                        VALUES (?, ?, ?, ?)
                        """,
                        (row["namespace"], row["key"], row["value_json"], row["updated_at"]),
                    )
                self._conn.executemany(
                    "INSERT INTO blob_uploads (blob_id, app_id, archive_version, mime_type) VALUES (?, ?, ?, ?)",
                    ((r["blob_id"], r["app_id"], r["archive_version"], r["mime_type"])
                     for r in snapshot.get("blob_uploads", [])),
                )
