"""Isolated SQLite persistence layer for Continuum Unified Auth (`auth/auth.db`).

Stored in `auth/auth.db` so Vault rebuilds never touch owner credentials,
Passkeys, TOTP secrets, active sessions, OAuth 2.1 token families, or revocations.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def from_iso(raw: str) -> datetime:
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    return datetime.fromisoformat(raw)


def _harden_posix_permissions(path: Path, mode: int) -> None:
    if os.name != "nt":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


class AuthStore:
    """Thread-safe WAL SQLite store for all Continuum identity, session, OAuth 2.1, and DPoP state."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        _harden_posix_permissions(self.db_path.parent, 0o700)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE transactions
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        _harden_posix_permissions(self.db_path, 0o600)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS owner_account (
                    id              INTEGER PRIMARY KEY CHECK (id = 1),
                    username        TEXT NOT NULL,
                    display_name    TEXT NOT NULL,
                    password_hash   TEXT NOT NULL,
                    totp_secret     TEXT,
                    totp_enabled    INTEGER NOT NULL DEFAULT 0,
                    totp_last_step  INTEGER,
                    password_login_disabled INTEGER NOT NULL DEFAULT 0,
                    token_version   INTEGER NOT NULL DEFAULT 1,
                    created_at      TEXT NOT NULL,
                    updated_at      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS passkey_credentials (
                    credential_id    TEXT PRIMARY KEY,
                    label            TEXT NOT NULL,
                    public_key_cose  BLOB NOT NULL,
                    cose_alg         INTEGER NOT NULL,
                    sign_count       INTEGER NOT NULL DEFAULT 0,
                    transports_json  TEXT NOT NULL DEFAULT '[]',
                    backup_eligible  INTEGER NOT NULL DEFAULT 0,
                    backup_state     INTEGER NOT NULL DEFAULT 0,
                    aaguid           TEXT NOT NULL DEFAULT '',
                    created_at       TEXT NOT NULL,
                    last_used_at     TEXT
                );

                CREATE TABLE IF NOT EXISTS recovery_codes (
                    code_id     TEXT PRIMARY KEY,
                    code_hash   TEXT UNIQUE NOT NULL,
                    used_at     TEXT,
                    created_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS auth_challenges (
                    challenge_id   TEXT PRIMARY KEY,
                    purpose        TEXT NOT NULL,
                    challenge_b64  TEXT NOT NULL,
                    payload_json   TEXT NOT NULL DEFAULT '{}',
                    expires_at     TEXT NOT NULL,
                    consumed_at    TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_challenges_exp ON auth_challenges (expires_at);

                CREATE TABLE IF NOT EXISTS browser_sessions (
                    session_id     TEXT PRIMARY KEY,
                    token_hash     TEXT UNIQUE NOT NULL,
                    csrf_token     TEXT NOT NULL,
                    token_version  INTEGER NOT NULL DEFAULT 1,
                    auth_method    TEXT NOT NULL,
                    user_agent     TEXT NOT NULL DEFAULT '',
                    ip_address     TEXT NOT NULL DEFAULT '',
                    created_at     TEXT NOT NULL,
                    last_seen_at   TEXT NOT NULL,
                    expires_at     TEXT NOT NULL,
                    revoked_at     TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_browser_sessions_exp ON browser_sessions (expires_at);

                CREATE TABLE IF NOT EXISTS oauth_clients (
                    app_id                 TEXT PRIMARY KEY,
                    redirect_uris_json     TEXT NOT NULL DEFAULT '[]',
                    require_dpop           INTEGER NOT NULL DEFAULT 1,
                    access_token_ttl_sec   INTEGER NOT NULL DEFAULT 900,
                    refresh_token_ttl_sec  INTEGER NOT NULL DEFAULT 2592000,
                    updated_at             TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS oauth_auth_codes (
                    code_hash              TEXT PRIMARY KEY,
                    app_id                 TEXT NOT NULL,
                    redirect_uri           TEXT NOT NULL,
                    code_challenge         TEXT NOT NULL,
                    code_challenge_method  TEXT NOT NULL CHECK (code_challenge_method = 'S256'),
                    scope                  TEXT NOT NULL DEFAULT '',
                    dpop_jkt               TEXT,
                    session_id             TEXT NOT NULL,
                    family_id              TEXT,
                    expires_at             TEXT NOT NULL,
                    consumed_at            TEXT
                );

                CREATE TABLE IF NOT EXISTS oauth_token_families (
                    family_id      TEXT PRIMARY KEY,
                    app_id         TEXT NOT NULL,
                    dpop_jkt       TEXT,
                    scope          TEXT NOT NULL DEFAULT '',
                    user_agent     TEXT NOT NULL DEFAULT '',
                    ip_address     TEXT NOT NULL DEFAULT '',
                    created_at     TEXT NOT NULL,
                    last_used_at   TEXT NOT NULL,
                    revoked_at     TEXT,
                    revoke_reason  TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_oauth_families_app ON oauth_token_families (app_id, revoked_at);

                CREATE TABLE IF NOT EXISTS oauth_access_tokens (
                    token_hash  TEXT PRIMARY KEY,
                    family_id   TEXT NOT NULL,
                    app_id      TEXT NOT NULL,
                    dpop_jkt    TEXT,
                    scope       TEXT NOT NULL DEFAULT '',
                    expires_at  TEXT NOT NULL,
                    revoked_at  TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_oauth_access_family ON oauth_access_tokens (family_id);

                CREATE TABLE IF NOT EXISTS oauth_refresh_tokens (
                    token_hash  TEXT PRIMARY KEY,
                    family_id   TEXT NOT NULL,
                    app_id      TEXT NOT NULL,
                    dpop_jkt    TEXT,
                    generation  INTEGER NOT NULL DEFAULT 1,
                    expires_at  TEXT NOT NULL,
                    used_at     TEXT,
                    revoked_at  TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_oauth_refresh_family ON oauth_refresh_tokens (family_id);

                CREATE TABLE IF NOT EXISTS service_tokens (
                    token_id      TEXT PRIMARY KEY,
                    app_id        TEXT NOT NULL,
                    label         TEXT NOT NULL,
                    token_hash    TEXT UNIQUE NOT NULL,
                    created_at    TEXT NOT NULL,
                    expires_at    TEXT NOT NULL,
                    last_used_at  TEXT,
                    revoked_at    TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_service_tokens_app ON service_tokens (app_id, revoked_at);

                CREATE TABLE IF NOT EXISTS dpop_jti_cache (
                    jti_hash    TEXT PRIMARY KEY,
                    expires_at  TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_dpop_jti_exp ON dpop_jti_cache (expires_at);

                CREATE TABLE IF NOT EXISTS login_rate_limits (
                    bucket           TEXT PRIMARY KEY,
                    failed_count     INTEGER NOT NULL DEFAULT 0,
                    first_failed_at  TEXT NOT NULL,
                    locked_until     TEXT
                );

                CREATE TABLE IF NOT EXISTS auth_events (
                    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type   TEXT NOT NULL,
                    actor        TEXT NOT NULL,
                    app_id       TEXT,
                    ip_address   TEXT NOT NULL DEFAULT '',
                    user_agent   TEXT NOT NULL DEFAULT '',
                    detail_json  TEXT NOT NULL DEFAULT '{}',
                    created_at   TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_auth_events_time ON auth_events (event_id DESC);
                """
            )
            cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(owner_account)").fetchall()}
            if "password_login_disabled" not in cols:
                self._conn.execute(
                    "ALTER TABLE owner_account ADD COLUMN password_login_disabled INTEGER NOT NULL DEFAULT 0"
                )

    def backup_to(self, target_path: Path) -> None:
        """Create a transactionally consistent online SQLite backup copy of auth.db."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dst = sqlite3.connect(str(target_path))
            try:
                self._conn.backup(dst)
            finally:
                dst.close()

    def _begin_immediate(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        self._conn.execute("COMMIT")

    def _rollback(self) -> None:
        if self._conn.in_transaction:
            self._conn.execute("ROLLBACK")

    @contextmanager
    def transaction(self):
        with self._lock:
            if self._conn.in_transaction:
                yield self._conn
                return
            self._begin_immediate()
            try:
                yield self._conn
                self._commit()
            except BaseException:
                self._rollback()
                raise

    def execute_in_tx(self, fn):
        """Run ``fn(conn)`` inside an atomic serialized BEGIN IMMEDIATE transaction."""
        with self.transaction() as conn:
            return fn(conn)

    # ---------------- Owner Account ----------------

    def get_owner(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM owner_account WHERE id = 1").fetchone()
            return dict(row) if row else None

    def create_owner_atomic(
        self,
        *,
        username: str,
        display_name: str,
        password_hash: str,
        recovery_code_hashes: list[tuple[str, str]],
        now_iso: str,
    ) -> bool:
        def _tx(conn: sqlite3.Connection) -> bool:
            existing = conn.execute("SELECT 1 FROM owner_account WHERE id = 1").fetchone()
            if existing is not None:
                return False
            conn.execute(
                """
                INSERT INTO owner_account (
                    id, username, display_name, password_hash,
                    totp_secret, totp_enabled, totp_last_step, token_version,
                    created_at, updated_at
                ) VALUES (1, ?, ?, ?, NULL, 0, NULL, 1, ?, ?)
                """,
                (username, display_name, password_hash, now_iso, now_iso),
            )
            conn.executemany(
                "INSERT INTO recovery_codes (code_id, code_hash, used_at, created_at) VALUES (?, ?, NULL, ?)",
                [(cid, chash, now_iso) for cid, chash in recovery_code_hashes],
            )
            return True

        return self.execute_in_tx(_tx)

    def update_owner_password(
        self,
        *,
        password_hash: str,
        bump_token_version: bool,
        keep_session_id: str | None,
        now_iso: str,
    ) -> int:
        def _tx(conn: sqlite3.Connection) -> int:
            if bump_token_version:
                conn.execute(
                    "UPDATE owner_account SET password_hash = ?, token_version = token_version + 1, updated_at = ? WHERE id = 1",
                    (password_hash, now_iso),
                )
            else:
                conn.execute(
                    "UPDATE owner_account SET password_hash = ?, updated_at = ? WHERE id = 1",
                    (password_hash, now_iso),
                )
            row = conn.execute("SELECT token_version FROM owner_account WHERE id = 1").fetchone()
            new_ver = int(row["token_version"])
            if bump_token_version:
                if keep_session_id:
                    conn.execute(
                        "UPDATE browser_sessions SET token_version = ? WHERE session_id = ? AND revoked_at IS NULL",
                        (new_ver, keep_session_id),
                    )
                    conn.execute(
                        "UPDATE browser_sessions SET revoked_at = ? WHERE session_id != ? AND revoked_at IS NULL",
                        (now_iso, keep_session_id),
                    )
                else:
                    conn.execute(
                        "UPDATE browser_sessions SET revoked_at = ? WHERE revoked_at IS NULL",
                        (now_iso,),
                    )
            return new_ver

        return self.execute_in_tx(_tx)

    def enable_totp(self, *, secret: str, first_step: int, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE owner_account
                SET totp_secret = ?, totp_enabled = 1, totp_last_step = ?, updated_at = ?
                WHERE id = 1
                """,
                (secret, first_step, now_iso),
            )

        self.execute_in_tx(_tx)

    def disable_totp(self, *, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE owner_account
                SET totp_secret = NULL, totp_enabled = 0, totp_last_step = NULL, updated_at = ?
                WHERE id = 1
                """,
                (now_iso,),
            )

        self.execute_in_tx(_tx)

    def set_password_login_disabled(self, disabled: bool, *, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE owner_account SET password_login_disabled = ?, updated_at = ? WHERE id = 1",
                (int(disabled), now_iso),
            )

        self.execute_in_tx(_tx)

    def claim_totp_step(self, step: int) -> bool:
        """Atomically advance totp_last_step to prevent same-window replay."""
        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                """
                UPDATE owner_account
                SET totp_last_step = ?
                WHERE id = 1 AND totp_enabled = 1 AND (totp_last_step IS NULL OR totp_last_step < ?)
                """,
                (step, step),
            )
            return cur.rowcount == 1

        return self.execute_in_tx(_tx)

    # ---------------- Recovery Codes ----------------

    def count_unused_recovery_codes(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM recovery_codes WHERE used_at IS NULL"
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def replace_recovery_codes(self, code_hashes: list[tuple[str, str]], now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM recovery_codes")
            conn.executemany(
                "INSERT INTO recovery_codes (code_id, code_hash, used_at, created_at) VALUES (?, ?, NULL, ?)",
                [(cid, chash, now_iso) for cid, chash in code_hashes],
            )

        self.execute_in_tx(_tx)

    def consume_recovery_code(self, code_hash: str, now_iso: str) -> bool:
        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE recovery_codes SET used_at = ? WHERE code_hash = ? AND used_at IS NULL",
                (now_iso, code_hash),
            )
            return cur.rowcount == 1

        return self.execute_in_tx(_tx)

    # ---------------- Passkey Credentials ----------------

    def list_passkeys(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM passkey_credentials ORDER BY created_at DESC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["transports"] = json.loads(d.pop("transports_json") or "[]")
                d["backup_eligible"] = bool(d["backup_eligible"])
                d["backup_state"] = bool(d["backup_state"])
                out.append(d)
            return out

    def get_passkey(self, credential_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM passkey_credentials WHERE credential_id = ?",
                (credential_id,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["transports"] = json.loads(d.pop("transports_json") or "[]")
            d["backup_eligible"] = bool(d["backup_eligible"])
            d["backup_state"] = bool(d["backup_state"])
            return d

    def insert_passkey(
        self,
        *,
        credential_id: str,
        label: str,
        public_key_cose: bytes,
        cose_alg: int,
        sign_count: int,
        transports: list[str],
        backup_eligible: bool,
        backup_state: bool,
        aaguid: str,
        now_iso: str,
    ) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO passkey_credentials (
                    credential_id, label, public_key_cose, cose_alg, sign_count,
                    transports_json, backup_eligible, backup_state, aaguid, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    credential_id,
                    label,
                    public_key_cose,
                    cose_alg,
                    sign_count,
                    json.dumps(transports),
                    int(backup_eligible),
                    int(backup_state),
                    aaguid,
                    now_iso,
                ),
            )

        self.execute_in_tx(_tx)

    def update_passkey_usage(
        self,
        *,
        credential_id: str,
        sign_count: int,
        backup_eligible: bool,
        backup_state: bool,
        now_iso: str,
    ) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE passkey_credentials
                SET sign_count = ?, backup_eligible = ?, backup_state = ?, last_used_at = ?
                WHERE credential_id = ?
                """,
                (sign_count, int(backup_eligible), int(backup_state), now_iso, credential_id),
            )

        self.execute_in_tx(_tx)

    def delete_passkey(self, credential_id: str) -> bool:
        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "DELETE FROM passkey_credentials WHERE credential_id = ?",
                (credential_id,),
            )
            return cur.rowcount == 1

        return self.execute_in_tx(_tx)

    # ---------------- Single-Use Expiring Challenges ----------------

    def create_challenge(
        self,
        *,
        challenge_id: str,
        purpose: str,
        challenge_b64: str,
        payload: dict[str, Any],
        expires_at_iso: str,
        now_iso: str,
    ) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM auth_challenges WHERE expires_at <= ?", (now_iso,))
            conn.execute(
                """
                INSERT INTO auth_challenges (
                    challenge_id, purpose, challenge_b64, payload_json, expires_at, consumed_at
                ) VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (challenge_id, purpose, challenge_b64, json.dumps(payload), expires_at_iso),
            )

        self.execute_in_tx(_tx)

    def peek_challenge(self, challenge_id: str, *, purpose: str, now_iso: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM auth_challenges
                WHERE challenge_id = ? AND purpose = ? AND consumed_at IS NULL AND expires_at > ?
                """,
                (challenge_id, purpose, now_iso),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            return d

    def consume_challenge(self, challenge_id: str, *, purpose: str, now_iso: str) -> dict[str, Any] | None:
        def _tx(conn: sqlite3.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                """
                SELECT * FROM auth_challenges
                WHERE challenge_id = ? AND purpose = ? AND consumed_at IS NULL AND expires_at > ?
                """,
                (challenge_id, purpose, now_iso),
            ).fetchone()
            if row is None:
                return None
            cur = conn.execute(
                "UPDATE auth_challenges SET consumed_at = ? WHERE challenge_id = ? AND consumed_at IS NULL",
                (now_iso, challenge_id),
            )
            if cur.rowcount != 1:
                return None
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            return d

        return self.execute_in_tx(_tx)

    # ---------------- Browser Sessions (HttpOnly Cookie) ----------------

    def create_browser_session(
        self,
        *,
        session_id: str,
        token_hash: str,
        csrf_token: str,
        token_version: int,
        auth_method: str,
        user_agent: str,
        ip_address: str,
        now_iso: str,
        expires_at_iso: str,
    ) -> dict[str, Any]:
        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            conn.execute(
                """
                INSERT INTO browser_sessions (
                    session_id, token_hash, csrf_token, token_version, auth_method,
                    user_agent, ip_address, created_at, last_seen_at, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    session_id,
                    token_hash,
                    csrf_token,
                    token_version,
                    auth_method,
                    user_agent[:300],
                    ip_address[:100],
                    now_iso,
                    now_iso,
                    expires_at_iso,
                ),
            )
            return dict(
                conn.execute(
                    "SELECT * FROM browser_sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
            )

        return self.execute_in_tx(_tx)

    def get_active_browser_session(self, token_hash: str, *, now_iso: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT s.*, o.token_version AS owner_token_version
                FROM browser_sessions s
                JOIN owner_account o ON o.id = 1
                WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?
                """,
                (token_hash, now_iso),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            if int(d["token_version"]) != int(d["owner_token_version"]):
                return None
            return d

    def touch_browser_session(self, session_id: str, *, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE browser_sessions SET last_seen_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                (now_iso, session_id),
            )

        self.execute_in_tx(_tx)

    def list_browser_sessions(self, *, now_iso: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, auth_method, user_agent, ip_address,
                       created_at, last_seen_at, expires_at, revoked_at
                FROM browser_sessions
                WHERE revoked_at IS NULL AND expires_at > ?
                ORDER BY last_seen_at DESC
                """,
                (now_iso,),
            ).fetchall()
            return [dict(r) for r in rows]

    def revoke_browser_session(self, session_id: str, *, now_iso: str) -> bool:
        def _tx(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE browser_sessions SET revoked_at = ? WHERE session_id = ? AND revoked_at IS NULL",
                (now_iso, session_id),
            )
            return cur.rowcount == 1

        return self.execute_in_tx(_tx)

    def revoke_all_sessions_and_tokens(self, *, keep_session_id: str | None, now_iso: str) -> dict[str, int]:
        def _tx(conn: sqlite3.Connection) -> dict[str, int]:
            if keep_session_id:
                c1 = conn.execute(
                    "UPDATE browser_sessions SET revoked_at = ? WHERE session_id != ? AND revoked_at IS NULL",
                    (now_iso, keep_session_id),
                ).rowcount
            else:
                c1 = conn.execute(
                    "UPDATE browser_sessions SET revoked_at = ? WHERE revoked_at IS NULL",
                    (now_iso,),
                ).rowcount
            c2 = conn.execute(
                "UPDATE oauth_token_families SET revoked_at = ?, revoke_reason = 'all_sessions_revoked' WHERE revoked_at IS NULL",
                (now_iso,),
            ).rowcount
            conn.execute("UPDATE oauth_access_tokens SET revoked_at = ? WHERE revoked_at IS NULL", (now_iso,))
            conn.execute("UPDATE oauth_refresh_tokens SET revoked_at = ? WHERE revoked_at IS NULL", (now_iso,))
            return {"browser_sessions_revoked": c1, "oauth_families_revoked": c2}

        return self.execute_in_tx(_tx)

    # ---------------- OAuth 2.1 Clients ----------------

    def upsert_oauth_client(
        self,
        *,
        app_id: str,
        redirect_uris: list[str],
        require_dpop: bool,
        access_token_ttl_sec: int,
        refresh_token_ttl_sec: int,
        now_iso: str,
    ) -> dict[str, Any]:
        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            conn.execute(
                """
                INSERT INTO oauth_clients (
                    app_id, redirect_uris_json, require_dpop,
                    access_token_ttl_sec, refresh_token_ttl_sec, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(app_id) DO UPDATE SET
                    redirect_uris_json = excluded.redirect_uris_json,
                    require_dpop = excluded.require_dpop,
                    access_token_ttl_sec = excluded.access_token_ttl_sec,
                    refresh_token_ttl_sec = excluded.refresh_token_ttl_sec,
                    updated_at = excluded.updated_at
                """,
                (
                    app_id,
                    json.dumps(redirect_uris),
                    int(require_dpop),
                    int(access_token_ttl_sec),
                    int(refresh_token_ttl_sec),
                    now_iso,
                ),
            )
            return self._row_to_oauth_client(
                conn.execute("SELECT * FROM oauth_clients WHERE app_id = ?", (app_id,)).fetchone()
            )

        return self.execute_in_tx(_tx)

    @staticmethod
    def _row_to_oauth_client(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "app_id": str(row["app_id"]),
            "redirect_uris": json.loads(row["redirect_uris_json"] or "[]"),
            "require_dpop": bool(row["require_dpop"]),
            "access_token_ttl_sec": int(row["access_token_ttl_sec"]),
            "refresh_token_ttl_sec": int(row["refresh_token_ttl_sec"]),
            "updated_at": str(row["updated_at"]),
        }

    def get_oauth_client(self, app_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM oauth_clients WHERE app_id = ?", (app_id,)
            ).fetchone()
            return self._row_to_oauth_client(row) if row else None

    def list_oauth_clients(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM oauth_clients").fetchall()
            return {str(r["app_id"]): self._row_to_oauth_client(r) for r in rows}

    # ---------------- OAuth 2.1 Auth Codes, Families & Tokens ----------------

    def store_auth_code(
        self,
        *,
        code_hash: str,
        app_id: str,
        redirect_uri: str,
        code_challenge: str,
        scope: str,
        dpop_jkt: str | None,
        session_id: str,
        expires_at_iso: str,
    ) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO oauth_auth_codes (
                    code_hash, app_id, redirect_uri, code_challenge,
                    code_challenge_method, scope, dpop_jkt, session_id,
                    family_id, expires_at, consumed_at
                ) VALUES (?, ?, ?, ?, 'S256', ?, ?, ?, NULL, ?, NULL)
                """,
                (code_hash, app_id, redirect_uri, code_challenge, scope, dpop_jkt, session_id, expires_at_iso),
            )

        self.execute_in_tx(_tx)

    def revoke_family_in_conn(self, conn: sqlite3.Connection, family_id: str, *, reason: str, now_iso: str) -> bool:
        cur = conn.execute(
            """
            UPDATE oauth_token_families
            SET revoked_at = ?, revoke_reason = ?
            WHERE family_id = ? AND revoked_at IS NULL
            """,
            (now_iso, reason, family_id),
        )
        conn.execute(
            "UPDATE oauth_access_tokens SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL",
            (now_iso, family_id),
        )
        conn.execute(
            "UPDATE oauth_refresh_tokens SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL",
            (now_iso, family_id),
        )
        return cur.rowcount == 1

    def revoke_oauth_family(self, family_id: str, *, reason: str, now_iso: str) -> bool:
        return self.execute_in_tx(
            lambda conn: self.revoke_family_in_conn(conn, family_id, reason=reason, now_iso=now_iso)
        )

    def revoke_all_for_app(self, app_id: str, *, reason: str, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE oauth_auth_codes SET consumed_at = ? WHERE app_id = ? AND consumed_at IS NULL",
                (now_iso, app_id),
            )
            conn.execute(
                "UPDATE oauth_token_families SET revoked_at = ?, revoke_reason = ? WHERE app_id = ? AND revoked_at IS NULL",
                (now_iso, reason, app_id),
            )
            conn.execute(
                "UPDATE oauth_access_tokens SET revoked_at = ? WHERE app_id = ? AND revoked_at IS NULL",
                (now_iso, app_id),
            )
            conn.execute(
                "UPDATE oauth_refresh_tokens SET revoked_at = ? WHERE app_id = ? AND revoked_at IS NULL",
                (now_iso, app_id),
            )
            conn.execute(
                "UPDATE service_tokens SET revoked_at = ? WHERE app_id = ? AND revoked_at IS NULL",
                (now_iso, app_id),
            )

        self.execute_in_tx(_tx)

    def list_oauth_families(self, *, include_revoked: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT * FROM oauth_token_families"
            if not include_revoked:
                sql += " WHERE revoked_at IS NULL"
            sql += " ORDER BY last_used_at DESC"
            rows = self._conn.execute(sql).fetchall()
            return [dict(r) for r in rows]

    def get_oauth_access_token(self, token_hash: str, *, now_iso: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT a.*, f.revoked_at AS family_revoked_at
                FROM oauth_access_tokens a
                JOIN oauth_token_families f ON f.family_id = a.family_id
                WHERE a.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            if d["revoked_at"] is not None or d["family_revoked_at"] is not None:
                return None
            if d["expires_at"] <= now_iso:
                return None
            return d

    # ---------------- DPoP JTI Replay Cache ----------------

    def record_dpop_jti_if_fresh(self, jti_hash: str, *, now_iso: str, expires_at_iso: str) -> bool:
        """Atomically insert a DPoP jti hash; returns False if already seen (replay!)."""
        def _tx(conn: sqlite3.Connection) -> bool:
            conn.execute("DELETE FROM dpop_jti_cache WHERE expires_at <= ?", (now_iso,))
            existing = conn.execute(
                "SELECT 1 FROM dpop_jti_cache WHERE jti_hash = ?", (jti_hash,)
            ).fetchone()
            if existing is not None:
                return False
            conn.execute(
                "INSERT INTO dpop_jti_cache (jti_hash, expires_at) VALUES (?, ?)",
                (jti_hash, expires_at_iso),
            )
            return True

        return self.execute_in_tx(_tx)

    # ---------------- Expiring Scoped Service Tokens ----------------

    def create_service_token(
        self,
        *,
        token_id: str,
        app_id: str,
        label: str,
        token_hash: str,
        now_iso: str,
        expires_at_iso: str,
    ) -> dict[str, Any]:
        def _tx(conn: sqlite3.Connection) -> dict[str, Any]:
            conn.execute(
                """
                INSERT INTO service_tokens (
                    token_id, app_id, label, token_hash, created_at, expires_at, last_used_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (token_id, app_id, label, token_hash, now_iso, expires_at_iso),
            )
            row = conn.execute(
                "SELECT token_id, app_id, label, created_at, expires_at, last_used_at, revoked_at FROM service_tokens WHERE token_id = ?",
                (token_id,),
            ).fetchone()
            return dict(row)

        return self.execute_in_tx(_tx)

    def lookup_service_token(self, token_hash: str, *, now_iso: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT token_id, app_id, label, created_at, expires_at, last_used_at, revoked_at
                FROM service_tokens
                WHERE token_hash = ? AND revoked_at IS NULL AND expires_at > ?
                """,
                (token_hash, now_iso),
            ).fetchone()
            return dict(row) if row else None

    def touch_service_token(self, token_id: str, *, now_iso: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE service_tokens SET last_used_at = ? WHERE token_id = ?",
                (now_iso, token_id),
            )

        self.execute_in_tx(_tx)

    def list_service_tokens(self, app_id: str | None = None, *, include_revoked: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT token_id, app_id, label, created_at, expires_at, last_used_at, revoked_at FROM service_tokens WHERE 1=1"
            params: list[Any] = []
            if app_id is not None:
                sql += " AND app_id = ?"
                params.append(app_id)
            if not include_revoked:
                sql += " AND revoked_at IS NULL"
            sql += " ORDER BY created_at DESC"
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def revoke_service_token(self, token_id: str, *, app_id: str | None, now_iso: str) -> bool:
        def _tx(conn: sqlite3.Connection) -> bool:
            if app_id is not None:
                cur = conn.execute(
                    "UPDATE service_tokens SET revoked_at = ? WHERE token_id = ? AND app_id = ? AND revoked_at IS NULL",
                    (now_iso, token_id, app_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE service_tokens SET revoked_at = ? WHERE token_id = ? AND revoked_at IS NULL",
                    (now_iso, token_id),
                )
            return cur.rowcount == 1

        return self.execute_in_tx(_tx)

    # ---------------- Brute-Force Rate Limiting ----------------

    def check_rate_limit(self, bucket: str, *, now_iso: str) -> str | None:
        """Returns locked_until ISO string if currently locked, else None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT locked_until FROM login_rate_limits WHERE bucket = ?", (bucket,)
            ).fetchone()
            if row and row["locked_until"] and str(row["locked_until"]) > now_iso:
                return str(row["locked_until"])
            return None

    def record_auth_failure(
        self,
        bucket: str,
        *,
        now_dt: datetime,
        window_seconds: int = 900,
        max_attempts: int = 5,
        lockout_seconds: int = 300,
    ) -> tuple[int, str | None]:
        now_iso = to_iso(now_dt)

        def _tx(conn: sqlite3.Connection) -> tuple[int, str | None]:
            row = conn.execute(
                "SELECT failed_count, first_failed_at, locked_until FROM login_rate_limits WHERE bucket = ?",
                (bucket,),
            ).fetchone()
            if row is None:
                count = 1
                first_iso = now_iso
            else:
                elapsed = (now_dt - from_iso(str(row["first_failed_at"]))).total_seconds()
                if elapsed > window_seconds:
                    count = 1
                    first_iso = now_iso
                else:
                    count = int(row["failed_count"]) + 1
                    first_iso = str(row["first_failed_at"])

            locked_until_iso: str | None = None
            if count >= max_attempts:
                multiplier = 3 if count >= max_attempts * 2 else 1
                from datetime import timedelta

                locked_until_iso = to_iso(now_dt + timedelta(seconds=lockout_seconds * multiplier))

            conn.execute(
                """
                INSERT INTO login_rate_limits (bucket, failed_count, first_failed_at, locked_until)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(bucket) DO UPDATE SET
                    failed_count = excluded.failed_count,
                    first_failed_at = excluded.first_failed_at,
                    locked_until = excluded.locked_until
                """,
                (bucket, count, first_iso, locked_until_iso),
            )
            return count, locked_until_iso

        return self.execute_in_tx(_tx)

    def clear_rate_limit(self, bucket: str) -> None:
        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM login_rate_limits WHERE bucket = ?", (bucket,))

        self.execute_in_tx(_tx)

    # ---------------- Security Audit Log ----------------

    def record_auth_event(
        self,
        *,
        event_type: str,
        actor: str,
        app_id: str | None = None,
        ip_address: str = "",
        user_agent: str = "",
        detail: dict[str, Any] | None = None,
        now_iso: str | None = None,
    ) -> None:
        ts = now_iso or to_iso(utcnow())

        def _tx(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO auth_events (
                    event_type, actor, app_id, ip_address, user_agent, detail_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    actor,
                    app_id,
                    ip_address[:100],
                    user_agent[:300],
                    json.dumps(detail or {}, ensure_ascii=False),
                    ts,
                ),
            )

        self.execute_in_tx(_tx)

    def list_auth_events(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM auth_events ORDER BY event_id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["detail"] = json.loads(d.pop("detail_json") or "{}")
                out.append(d)
            return out
