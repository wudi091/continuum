from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from continuum.domain.models import (
    AppClientRecord,
    EventRecord,
    PrivacyLevel,
    RecordRole,
    SourceKind,
    TimePrecision,
)
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.records import RecordWriter
from continuum.vault.store import VaultStore


_SENSITIVE_PAYLOAD_KEYS = frozenset(
    {"raw_text", "secret", "password", "token", "api_key", "phone", "id_card", "address", "private_note"}
)

ALL_MCP_TOOL_NAMES: tuple[str, ...] = ("search", "add")

DEFAULT_CALLER_POLICIES: dict[str, PrivacyLevel] = {
    "local_trusted": PrivacyLevel.L0_LOCAL_ONLY,
    "cloud_agent": PrivacyLevel.L1_CONTROLLED,
    "claude_code": PrivacyLevel.L1_CONTROLLED,
    "codex": PrivacyLevel.L1_CONTROLLED,
    "aggregate_only": PrivacyLevel.L2_AGGREGATE,
}


def _caller_space(caller: str) -> str:
    raw = caller.strip()
    if raw.startswith("mcp:"):
        raw = raw[4:].strip()
    return raw or "memory"


def _parse_dt(raw: str, *, end_of_day: bool = False) -> datetime:
    s = raw.strip()
    if len(s) == 10:
        dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if end_of_day:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class ContinuumMCPGateway:
    """Privacy-enforcing, audited MCP gateway exposing `search` and `add`.

    Security invariants:
    - Unknown callers default strictly to L1_CONTROLLED (L0 raw data NEVER leaves local).
    - Sensitive payload keys are scrubbed for any non-L0 caller and counted in `redacted_count`.
    - Every tool call writes a mandatory record to `mcp_audit_log`.
    - External writes (`add`) enforce `can_write`, `allowed_domains`, and `privacy_floor`, and are
      tagged `agent_reported`.
    """

    def __init__(
        self,
        *,
        vault: VaultStore,
        index: SQLiteReadIndex,
        embedder: Any | None = None,
        reranker: Any | None = None,
        caller_policies: dict[str, PrivacyLevel] | None = None,
    ) -> None:
        self.vault = vault
        self.index = index
        self._writer = RecordWriter(vault, index)
        self.embedder = embedder
        self.reranker = reranker
        self.caller_policies = dict(DEFAULT_CALLER_POLICIES)
        if caller_policies:
            self.caller_policies.update(caller_policies)

    def resolve_privacy_floor(
        self, caller: str, override: PrivacyLevel | None = None
    ) -> PrivacyLevel:
        if override is not None:
            return PrivacyLevel(override)
        # Fail-closed default: unknown external callers can NEVER read L0 local-only data
        return self.caller_policies.get(caller, PrivacyLevel.L1_CONTROLLED)

    @staticmethod
    def _resolve_domains(
        requested: list[str] | None,
        allowed_domains: list[str] | None,
        *,
        caller: str,
    ) -> list[str] | None:
        if allowed_domains is None:
            return requested
        allowed_set = set(allowed_domains)
        if requested is None:
            return list(allowed_domains)
        unauthorized = [d for d in requested if d not in allowed_set]
        if unauthorized:
            raise PermissionError(
                f"Caller '{caller}' is not permitted to access domains: {unauthorized}"
            )
        return requested

    @staticmethod
    def _sanitize_event_for_caller(
        ev: EventRecord, privacy_floor: PrivacyLevel
    ) -> tuple[dict[str, Any], int]:
        redacted = 0
        payload = dict(ev.payload)
        if privacy_floor > PrivacyLevel.L0_LOCAL_ONLY:
            for key in list(payload.keys()):
                if key.lower() in _SENSITIVE_PAYLOAD_KEYS:
                    payload.pop(key)
                    redacted += 1

        if privacy_floor >= PrivacyLevel.L2_AGGREGATE:
            # L2 callers only receive aggregate-safe numeric fields & high-level metadata
            numeric_payload = {
                k: v
                for k, v in payload.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if len(numeric_payload) < len(payload):
                redacted += len(payload) - len(numeric_payload)
            return (
                {
                    "event_id": ev.event_id,
                    "entity_id": ev.entity_id or ev.event_id,
                    "revision": ev.revision,
                    "record_role": ev.record_role.value,
                    "archive_version": ev.archive_version,
                    "domain": ev.domain,
                    "event_type": ev.event_type,
                    "event_time_start": ev.event_time_start.isoformat(),
                    "privacy_level": int(ev.privacy_level),
                    "payload": numeric_payload,
                },
                redacted,
            )

        return (
            {
                "event_id": ev.event_id,
                "entity_id": ev.entity_id or ev.event_id,
                "revision": ev.revision,
                "record_role": ev.record_role.value,
                "archive_version": ev.archive_version,
                "domain": ev.domain,
                "event_type": ev.event_type,
                "event_time_start": ev.event_time_start.isoformat(),
                "source_id": ev.source_id,
                "source_kind": ev.source_kind.value,
                "privacy_level": int(ev.privacy_level),
                "tags": list(ev.tags),
                "text_summary": ev.text_summary[:240],
                "payload": payload,
                "evidence_refs": [r.model_dump(mode="json") for r in ev.evidence_refs],
            },
            redacted,
        )

    # ---------------- Tool 1: search ----------------

    def search(
        self,
        *,
        caller: str,
        query: str | None = None,
        domains: list[str] | None = None,
        kind: str | None = None,
        tags: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        limit: int = 10,
        archive_version: int | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        eff_domains = self._resolve_domains(domains, allowed_domains, caller=caller)
        target_ver = archive_version if archive_version is not None else self.index.get_active_version()
        clamped_limit = max(1, min(int(limit), 100))
        dt_s = _parse_dt(start, end_of_day=False) if start else None
        dt_e = _parse_dt(end, end_of_day=True) if end else None
        q_clean = (query or "").strip() or None
        default_roles = [RecordRole.FACT, RecordRole.ENTITY]

        # Count privacy-blocked items in the exact same filter slice
        _, total_allowed, _ = self.index.query_records(
            start=dt_s,
            end=dt_e,
            domains=eff_domains,
            roles=default_roles,
            event_type=kind,
            tags=tags,
            q=q_clean,
            archive_version=target_ver,
            max_privacy_level=priv_floor,
            sort="-occurred_at",
            limit=1,
            offset=0,
        )
        _, total_l0, _ = self.index.query_records(
            start=dt_s,
            end=dt_e,
            domains=eff_domains,
            roles=default_roles,
            event_type=kind,
            tags=tags,
            q=q_clean,
            archive_version=target_ver,
            max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
            sort="-occurred_at",
            limit=1,
            offset=0,
        )
        blocked_count = max(0, total_l0 - total_allowed)

        matched: list[tuple[EventRecord, float | None]]
        if q_clean and self.embedder is not None:
            mode = "hybrid"
            hits = self.index.hybrid_search(
                q_clean,
                dt_s or _parse_dt("1970-01-01", end_of_day=False),
                dt_e or _parse_dt("2100-12-31", end_of_day=True),
                embedder=self.embedder,
                reranker=self.reranker,
                domains=eff_domains,
                roles=default_roles,
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                top_k=clamped_limit * 2 if (kind or tags) else clamped_limit,
            )
            req_tags = {t.strip() for t in (tags or []) if t.strip()}
            filtered_hits: list[tuple[EventRecord, float | None]] = []
            for ev, score, _ in hits:
                if kind and ev.event_type != kind:
                    continue
                if req_tags and not req_tags.issubset(set(ev.tags)):
                    continue
                filtered_hits.append((ev, round(score, 4)))
                if len(filtered_hits) >= clamped_limit:
                    break
            matched = filtered_hits
        else:
            mode = "lexical" if q_clean else "filter"
            evs, _, _ = self.index.query_records(
                start=dt_s,
                end=dt_e,
                domains=eff_domains,
                roles=default_roles,
                event_type=kind,
                tags=tags,
                q=q_clean,
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                sort="-occurred_at",
                limit=clamped_limit,
                offset=0,
            )
            if not evs and q_clean and " " in q_clean:
                kws = [w for w in q_clean.split() if w.strip()]
                ev_hits = self.index.query_events(
                    dt_s or _parse_dt("1970-01-01", end_of_day=False),
                    dt_e or _parse_dt("2100-12-31", end_of_day=True),
                    domains=eff_domains,
                    roles=default_roles,
                    archive_version=target_ver,
                    max_privacy_level=priv_floor,
                    keywords=kws,
                )
                req_tags = {t.strip() for t in (tags or []) if t.strip()}
                evs = [
                    e
                    for e in ev_hits
                    if (not kind or e.event_type == kind) and (not req_tags or req_tags.issubset(set(e.tags)))
                ][:clamped_limit]
            matched = [(ev, 1.0 if q_clean else None) for ev in evs]

        items: list[dict[str, Any]] = []
        field_redactions = 0
        for ev, score in matched:
            obj, r_cnt = self._sanitize_event_for_caller(ev, priv_floor)
            if score is not None:
                obj["score"] = score
            items.append(obj)
            field_redactions += r_cnt

        total_redacted = blocked_count + field_redactions
        returned_ids = [ev.event_id for ev, _ in matched]
        self.index.record_audit(
            caller=caller,
            tool_name="search",
            archive_version=target_ver,
            max_privacy_level=priv_floor,
            returned_ids=returned_ids,
            redacted_count=total_redacted,
        )
        return {
            "archive_version": target_ver,
            "privacy_floor": int(priv_floor),
            "mode": mode,
            "count": len(items),
            "redacted_count": total_redacted,
            "results": items,
        }

    # ---------------- Tool 2: add ----------------

    def add(
        self,
        *,
        caller: str,
        content: str,
        domain: str | None = None,
        kind: str = "memory",
        data: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        event_time: str | None = None,
        idempotency_key: str | None = None,
        privacy_level: PrivacyLevel | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
        can_write: bool | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        if can_write is False:
            raise PermissionError(f"Caller '{caller}' has read-only access")

        eff_domain = (domain or "").strip() or _caller_space(caller)
        if allowed_domains is not None and eff_domain not in allowed_domains:
            raise PermissionError(f"Caller '{caller}' is not permitted to write domain '{eff_domain}'")

        eff_priv = (
            PrivacyLevel(privacy_level)
            if privacy_level is not None
            else PrivacyLevel(max(int(PrivacyLevel.L1_CONTROLLED), int(priv_floor)))
        )
        if eff_priv < priv_floor:
            raise PermissionError(
                f"Caller '{caller}' has privacy floor L{int(priv_floor)} "
                f"and cannot write L{int(eff_priv)} events"
            )

        eff_content = content.strip()
        if not eff_content:
            raise ValueError("content is required")
        eff_kind = (kind or "memory").strip() or "memory"
        if tags is not None and not isinstance(tags, list):
            raise ValueError("tags must be a list of strings")
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]

        source_id = caller if caller.startswith("mcp:") else f"mcp:{caller}"
        idem_clean = (idempotency_key or "").strip()
        request_id = (
            self._writer.request_id(source_id, idem_clean)
            if idem_clean
            else f"{source_id}:auto:{uuid.uuid4().hex}"
        )

        with self._writer.transaction():
            existing = self.index.lookup_write_idempotency(request_id) if idem_clean else None
            if existing is None and idem_clean:
                legacy = self.index.lookup_write_idempotency(idem_clean)
                if legacy is not None:
                    old = self.index.get_event(legacy[0], archive_version=legacy[1], max_privacy_level=priv_floor)
                    if old is not None and old.source_id in (source_id, f"mcp:{caller}"):
                        existing = legacy
            if existing is None:
                dt = _parse_dt(event_time, end_of_day=False) if event_time else datetime.now(timezone.utc)
                eid = f"ev_agent_{uuid.uuid4().hex[:12]}"
                record = EventRecord(
                    event_id=eid,
                    archive_version=1,
                    domain=eff_domain,
                    event_type=eff_kind,
                    event_time_start=dt,
                    event_time_end=dt,
                    time_precision=TimePrecision.MINUTE,
                    source_id=source_id,
                    source_kind=SourceKind.AGENT_REPORTED,
                    privacy_level=eff_priv,
                    tags=clean_tags,
                    payload=dict(data or {}),
                    text_summary=eff_content,
                )
                ver = self._writer.commit(record, request_id=request_id, privacy_floor=priv_floor)
                result_status = "committed"
            else:
                eid, ver = existing
                result_status = "duplicate_ignored"

            self.index.enqueue_job(
                idempotency_key=f"embed:{eid}",
                job_type="embed",
                target_event_id=eid,
            )
            self.index.record_audit(
                caller=caller,
                tool_name="add",
                archive_version=ver,
                max_privacy_level=priv_floor,
                returned_ids=[eid],
                redacted_count=0,
            )
            return {
                "status": result_status,
                "event_id": eid,
                "domain": eff_domain,
                "kind": eff_kind,
                "archive_version": ver,
            }

    # ---------------- Unified Auth App Tool Registry & Dispatcher ----------------

    @staticmethod
    def tools_for_app(app: AppClientRecord) -> list[dict[str, Any]]:
        """Return MCP JSON Schema tool definitions permitted for `app`."""
        tools: list[dict[str, Any]] = [
            {
                "name": "search",
                "description": (
                    f"Search personal memory across permitted data spaces (and this client's own space '{app.app_id}') "
                    "using semantic/lexical matching or filters (domain, kind, tags, time range), enforcing privacy floor and redaction."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Optional search query; omit to browse recent records matching filters",
                        },
                        "domains": {"type": "array", "items": {"type": "string"}},
                        "kind": {"type": "string", "description": "Optional record type filter (e.g. expense, workout, memory)"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "start": {"type": "string", "description": "Optional inclusive ISO date (YYYY-MM-DD) or timestamp"},
                        "end": {"type": "string", "description": "Optional inclusive ISO date (YYYY-MM-DD) or timestamp"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
                        "archive_version": {"type": "integer", "minimum": 1},
                    },
                },
            },
        ]

        if app.can_write:
            tools.append(
                {
                    "name": "add",
                    "description": (
                        f"Add a new memory record into this client's dedicated personal space ('{app.app_id}') "
                        "within its privacy floor."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "required": ["content"],
                        "properties": {
                            "content": {"type": "string", "description": "Human-readable memory or event summary"},
                            "kind": {"type": "string", "default": "memory", "description": "Record type (e.g. memory, note, preference)"},
                            "data": {"type": "object", "description": "Optional structured JSON fields"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "event_time": {"type": "string", "description": "Optional ISO date/timestamp (defaults to now UTC)"},
                            "idempotency_key": {"type": "string", "description": "Optional deduplication key for safe retries"},
                            "privacy_level": {"type": "integer", "minimum": 0, "maximum": 2},
                        },
                    },
                }
            )

        if app.allowed_mcp_tools is not None:
            allowed_set = set(app.allowed_mcp_tools)
            tools = [t for t in tools if t["name"] in allowed_set]
        return tools

    def call_tool_for_app(
        self,
        app: AppClientRecord,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dispatch an MCP tool call enforcing `app`'s Unified Auth RBAC, tool exposure, domain scope, and privacy floor."""
        if tool_name not in ALL_MCP_TOOL_NAMES:
            raise KeyError(f"Unknown MCP tool: {tool_name}")
        if app.allowed_mcp_tools is not None and tool_name not in set(app.allowed_mcp_tools):
            raise PermissionError(f"MCP tool '{tool_name}' is not exposed for client '{app.app_id}'")
        args = dict(arguments or {})
        caller = f"mcp:{app.app_id}"

        if tool_name == "search":
            search_allowed = (
                None
                if app.allowed_domains is None
                else list(dict.fromkeys([*app.allowed_domains, app.app_id]))
            )
            return self.search(
                query=args.get("query"),
                domains=args.get("domains"),
                kind=args.get("kind"),
                tags=args.get("tags"),
                start=args.get("start"),
                end=args.get("end"),
                limit=int(args.get("limit", 10)),
                archive_version=args.get("archive_version"),
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=search_allowed,
            )

        if tool_name == "add":
            raw_domain = args.get("domain")
            if raw_domain is not None and str(raw_domain).strip() and str(raw_domain).strip() != app.app_id:
                raise PermissionError(
                    f"MCP client '{app.app_id}' writes exclusively to its own space '{app.app_id}', "
                    f"not '{str(raw_domain).strip()}'"
                )
            raw_priv = args.get("privacy_level")
            eff_priv = PrivacyLevel(int(raw_priv)) if raw_priv is not None else None
            raw_data = args.get("data")
            return self.add(
                content=str(args["content"]),
                domain=app.app_id,
                kind=str(args.get("kind") or "memory"),
                data=raw_data if isinstance(raw_data, dict) else {},
                tags=args.get("tags"),
                event_time=args.get("event_time"),
                idempotency_key=args.get("idempotency_key"),
                privacy_level=eff_priv,
                can_write=app.can_write,
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=None,
            )

        raise KeyError(f"Unknown MCP tool: {tool_name}")
