-- Continuum V2 PostgreSQL 16 + pgvector Schema
-- Fully aligned with SQLiteReadIndex V2 (rebuildable read model from immutable local Vault)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS btree_gist;

-- 1. Archive versions & single-row atomic active pointer
CREATE TABLE IF NOT EXISTS archive_versions (
    version_id    BIGINT PRIMARY KEY,
    status        TEXT NOT NULL CHECK (status IN ('building', 'committed', 'failed')),
    batch_path    TEXT NOT NULL,
    batch_sha256  TEXT NOT NULL,
    assets_path   TEXT,
    assets_sha256 TEXT,
    committed_at  TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS active_pointer (
    id                SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    active_version_id BIGINT NOT NULL REFERENCES archive_versions(version_id)
);

-- 2. Dual-mode media/file assets (managed in vault/blobs OR zero-copy linked external paths)
CREATE TABLE IF NOT EXISTS assets_idx (
    asset_id        TEXT PRIMARY KEY,
    archive_version BIGINT NOT NULL REFERENCES archive_versions(version_id),
    storage_mode    TEXT NOT NULL CHECK (storage_mode IN ('managed', 'linked')),
    media_kind      TEXT NOT NULL,
    mime_type       TEXT NOT NULL,
    filename        TEXT NOT NULL,
    source_path     TEXT,
    blob_relpath    TEXT,
    size_bytes      BIGINT NOT NULL DEFAULT 0,
    mtime_ns        BIGINT,
    captured_at     TIMESTAMPTZ,
    width           INT,
    height          INT,
    duration_sec    DOUBLE PRECISION,
    thumb_relpath   TEXT,
    missing_on_disk BOOLEAN NOT NULL DEFAULT FALSE,
    extra_meta      JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_assets_path ON assets_idx (source_path);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets_idx (media_kind, captured_at);

-- 3. Unified bi-temporal entity/event read index (Vault single source of truth)
CREATE TABLE IF NOT EXISTS events_idx (
    event_id              TEXT PRIMARY KEY,
    entity_id             TEXT NOT NULL,
    revision              INT NOT NULL DEFAULT 1,
    record_role           TEXT NOT NULL DEFAULT 'fact' CHECK (record_role IN ('fact', 'entity', 'catalog')),
    archive_version       BIGINT NOT NULL REFERENCES archive_versions(version_id),
    superseded_at_version BIGINT,
    domain                TEXT NOT NULL,
    event_type            TEXT NOT NULL,
    event_range           TSTZRANGE NOT NULL,
    time_precision        TEXT NOT NULL,
    source_id             TEXT NOT NULL,
    source_kind           TEXT NOT NULL,
    privacy_level         SMALLINT NOT NULL CHECK (privacy_level IN (0, 1, 2)),
    is_tombstone          BOOLEAN NOT NULL DEFAULT FALSE,
    supersedes_event_id   TEXT,
    tags                  JSONB NOT NULL DEFAULT '[]'::jsonb,
    payload               JSONB NOT NULL,
    evidence_refs         JSONB NOT NULL DEFAULT '[]'::jsonb,
    text_summary          TEXT NOT NULL DEFAULT '',
    fts                   TSVECTOR
);
ALTER TABLE events_idx ADD COLUMN IF NOT EXISTS schema_version INT CHECK (schema_version >= 1);
CREATE INDEX IF NOT EXISTS idx_events_range  ON events_idx USING GIST (event_range);
CREATE INDEX IF NOT EXISTS idx_events_fts    ON events_idx USING GIN (fts);
CREATE INDEX IF NOT EXISTS idx_events_ver    ON events_idx (archive_version, superseded_at_version, domain);
CREATE INDEX IF NOT EXISTS idx_events_entity ON events_idx (entity_id, revision);
CREATE INDEX IF NOT EXISTS idx_events_role   ON events_idx (record_role, domain, archive_version);
CREATE INDEX IF NOT EXISTS idx_events_data   ON events_idx USING GIN (payload);

-- 4. Semantic enrichments & hybrid retrieval vector index (bge-small-zh-v1.5 = 512 dims)
CREATE TABLE IF NOT EXISTS event_enrichments (
    event_id      TEXT PRIMARY KEY REFERENCES events_idx(event_id),
    semantic_tags TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS event_embeddings (
    event_id  TEXT PRIMARY KEY REFERENCES events_idx(event_id),
    embedding VECTOR(512) NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_emb_hnsw ON event_embeddings USING HNSW (embedding vector_cosine_ops);

-- 5. Source coverage manifest (powers coverage-aware abstention)
CREATE TABLE IF NOT EXISTS source_coverage (
    source_id       TEXT NOT NULL,
    domain          TEXT NOT NULL,
    archive_version BIGINT NOT NULL,
    covered_range   TSTZRANGE NOT NULL,
    PRIMARY KEY (source_id, domain, archive_version)
);

-- 6. Persistent idempotent async job queue (SKIP LOCKED)
CREATE TABLE IF NOT EXISTS async_jobs (
    job_id          BIGSERIAL PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    job_type        TEXT NOT NULL,
    asset_id        TEXT,
    target_event_id TEXT,
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'done', 'failed', 'dead')),
    attempts        INT NOT NULL DEFAULT 0,
    max_attempts    INT NOT NULL DEFAULT 3,
    payload         JSONB NOT NULL DEFAULT '{}'::jsonb,
    locked_at       TIMESTAMPTZ,
    error_msg       TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON async_jobs (status, job_type, job_id);

-- 7. Version-bound compiled rollups (weekly/monthly memories & ledger snapshots)
CREATE TABLE IF NOT EXISTS compiled_rollups (
    rollup_id          TEXT PRIMARY KEY,
    rollup_kind        TEXT NOT NULL,
    archive_version    BIGINT NOT NULL REFERENCES archive_versions(version_id),
    window_range       TSTZRANGE NOT NULL,
    title              TEXT NOT NULL,
    summary            TEXT NOT NULL,
    metrics            JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence_event_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 8. Proposal staging, write idempotency & MCP outbound audit log
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id     TEXT PRIMARY KEY,
    archive_version BIGINT NOT NULL,
    proposal_type   TEXT NOT NULL,
    confidence      REAL NOT NULL,
    payload         JSONB NOT NULL,
    evidence_ids    JSONB NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'rejected'))
);

CREATE TABLE IF NOT EXISTS write_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    event_id        TEXT NOT NULL,
    archive_version BIGINT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS mcp_audit_log (
    audit_id          BIGSERIAL PRIMARY KEY,
    caller            TEXT NOT NULL,
    tool_name         TEXT NOT NULL,
    archive_version   BIGINT NOT NULL,
    max_privacy_level SMALLINT NOT NULL,
    returned_ids      JSONB NOT NULL,
    redacted_count    INT NOT NULL DEFAULT 0,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 9. Registered frontend / agent clients & per-app mutable KV state
CREATE TABLE IF NOT EXISTS app_clients (
    app_id               TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    token_hash           TEXT UNIQUE NOT NULL,
    allowed_domains      JSONB,
    max_privacy_level    SMALLINT NOT NULL DEFAULT 1 CHECK (max_privacy_level IN (0, 1, 2)),
    can_write            BOOLEAN NOT NULL DEFAULT TRUE,
    is_admin             BOOLEAN NOT NULL DEFAULT FALSE,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at           TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS app_kv (
    namespace  TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, key)
);

CREATE TABLE IF NOT EXISTS record_schemas (
    domain          TEXT NOT NULL,
    kind            TEXT NOT NULL,
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    definition_json JSONB NOT NULL,
    PRIMARY KEY (domain, kind, schema_version)
);
