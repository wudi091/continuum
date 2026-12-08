from __future__ import annotations

from datetime import datetime
from pathlib import Path

from continuum.domain.models import CoverageWindow, EventRecord, PrivacyLevel
from continuum.index.base import ReadIndex
from continuum.vault.store import VaultStore


class PostgresReadIndex(ReadIndex):
    """Drop-in PostgreSQL 16 + pgvector adapter (requires `psycopg` and PG16 running)."""

    def __init__(self, dsn: str, schema_sql_path: Path | None = None) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is not installed. Run `pip install -e .[pg]` after installing PostgreSQL 16."
            ) from exc
        self._psycopg = psycopg
        self.dsn = dsn
        self.schema_sql_path = schema_sql_path or (
            Path(__file__).resolve().parents[2] / "sql" / "001_init.sql"
        )

    def init_schema(self) -> None:
        sql = self.schema_sql_path.read_text(encoding="utf-8")
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()

    def get_active_version(self) -> int:
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT active_version_id FROM active_pointer WHERE id = 1")
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def sync_from_vault(
        self,
        vault: VaultStore,
        *,
        fail_after_events: int | None = None,
    ) -> int:
        raise NotImplementedError(
            "PostgreSQL projector will be activated once local PostgreSQL 16 is installed."
        )

    def rebuild_from_vault(self, vault: VaultStore) -> int:
        raise NotImplementedError(
            "PostgreSQL projector will be activated once local PostgreSQL 16 is installed."
        )

    def query_events(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
        keywords: list[str] | None = None,
    ) -> list[EventRecord]:
        raise NotImplementedError(
            "PostgreSQL query path will be activated once local PostgreSQL 16 is installed."
        )

    def get_coverage(
        self,
        start: datetime,
        end: datetime,
        *,
        domains: list[str] | None = None,
        archive_version: int | None = None,
    ) -> list[CoverageWindow]:
        raise NotImplementedError(
            "PostgreSQL coverage path will be activated once local PostgreSQL 16 is installed."
        )
