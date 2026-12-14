from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from continuum.domain.models import (
    AppClientRecord,
    EventRecord,
    PrivacyLevel,
    RecordRole,
    SourceKind,
    TimePrecision,
)
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.domain.table_schema import EvidenceState
from continuum.records import RecordWriter
from continuum.retrieval.calendar import search_range, search_timezone
from continuum.retrieval.intent_reader import SearchIntentReader
from continuum.retrieval.query_planner import build_table_catalog, execute_unified_plan, plan_unified_query
from continuum.retrieval.query_templates import match_preset_template, resolve_explicit_template
from continuum.retrieval.record_search import fallback_search
from continuum.retrieval.search_answer import should_synthesize_answer, synthesize_answer
from continuum.retrieval.structured_runtime import PlanningUnavailable, StructuredPlanner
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
        intent_reader: SearchIntentReader | None = None,
        planner: StructuredPlanner | None = None,
        caller_policies: dict[str, PrivacyLevel] | None = None,
        structured_record_limit: int = 2048,
    ) -> None:
        self.vault = vault
        self.index = index
        self._writer = RecordWriter(vault, index)
        self.embedder = embedder
        self.reranker = reranker
        self.intent_reader = intent_reader
        self.planner = planner
        self.structured_record_limit = structured_record_limit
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
                "time_precision": ev.time_precision.value,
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
        template: str | None = None,
        template_params: dict[str, Any] | None = None,
        domains: list[str] | None = None,
        kind: str | None = None,
        tags: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        timezone_name: str = "UTC",
        evidence: EvidenceState | Literal["any"] | None = None,
        limit: int = 10,
        archive_version: int | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        eff_domains = self._resolve_domains(domains, allowed_domains, caller=caller)
        target_ver = archive_version if archive_version is not None else self.index.get_active_version()
        clamped_limit = max(1, min(int(limit), 100))
        default_roles = [RecordRole.FACT, RecordRole.ENTITY]

        zone = search_timezone(timezone_name)
        bounds = search_range(start, end, zone)
        structured = None
        items: list[dict[str, Any]] = []
        matched: list[tuple[EventRecord, float | None]] = []
        blocked_count = 0
        planned_topic: str | None = None
        planned_windows: list[tuple[datetime | None, datetime | None]] | None = None
        planned_evidence: EvidenceState | None = None
        intent_source: Literal["literal", "model", "template"] | None = None

        query_text = (query or "").strip()
        table_stats = self.index.table_catalog_stats(
            domains=eff_domains,
            roles=default_roles,
            archive_version=target_ver,
            max_privacy_level=priv_floor,
        )
        catalog = build_table_catalog(self.index.list_table_schemas(eff_domains, kind=kind), stats=table_stats)
        active_reader = self.intent_reader
        if should_synthesize_answer(active_reader) and (self.planner is not None or active_reader is not None):
            answer_fn = (
                self.planner.complete_ephemeral
                if self.planner is not None
                else active_reader.complete_json
            )
        else:
            answer_fn = None

        report_client = AppClientRecord(
            app_id=caller, name=caller, client_kind="mcp",
            allowed_domains=eff_domains, max_privacy_level=priv_floor,
            can_write=False, is_admin=False, created_at=datetime.now(timezone.utc),
        )

        def _serialize_report_row(ev: EventRecord, _c: AppClientRecord) -> tuple[dict[str, Any], int]:
            obj, r_cnt = self._sanitize_event_for_caller(ev, priv_floor)
            return {**obj, "data": obj["payload"]}, r_cnt

        # Stage 1: Preset Query Template (Explicit or High-Confidence Match)
        planned = None
        matched_tpl_id: str | None = None
        if template:
            hit = resolve_explicit_template(
                template, template_params or {}, catalog, zone, question=query_text,
            )
            if hit is not None:
                planned = (hit[0], hit[1])
                matched_tpl_id = hit[2]
        elif query_text and catalog.tables:
            hit = match_preset_template(query_text, catalog, zone)
            if hit is not None:
                planned = (hit[0], hit[1])
                matched_tpl_id = hit[2]

        # Stage 2: Model-Generated Unified Query Plan
        if planned is None and query_text and (self.planner is not None or self.intent_reader is not None):
            try:
                if self.planner is not None:
                    planned = self.planner.plan(query_text, catalog, zone)
                elif self.intent_reader is not None:
                    planned = plan_unified_query(query_text, catalog, zone, self.intent_reader.complete_json)
            except PlanningUnavailable:
                planned = None

        if planned is not None:
            draft, date_map = planned
            mode, search_plan, structured, items, blocked_count, _ = execute_unified_plan(
                draft, catalog, date_map,
                question=query_text or (matched_tpl_id or ""), index=self.index, client=report_client,
                serialize=lambda ev: self._sanitize_event_for_caller(ev, priv_floor),
                serialize_for_report=_serialize_report_row,
                zone=zone, bounds=bounds, roles=default_roles, privacy=priv_floor,
                evidence=evidence, version=target_ver, limit=clamped_limit,
                scan_limit=self.structured_record_limit, tags=tags, count_redactions=True,
            )
            if matched_tpl_id is not None:
                search_plan["intent_source"] = "template"
                search_plan["template"] = matched_tpl_id
            if mode == "search":
                structured = None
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
            else:
                returned_ids = [row["event_id"] for row in items]
                if structured and structured.get("contributors"):
                    returned_ids = [row["event_id"] for row in structured["contributors"]]
                self.index.record_audit(
                    caller=caller, tool_name="search", archive_version=target_ver,
                    max_privacy_level=priv_floor, returned_ids=returned_ids, redacted_count=blocked_count,
                )
                ans_text, ans_source = synthesize_answer(
                    query_text or (matched_tpl_id or ""), search_plan, items, structured, answer_fn,
                )
                return {
                    "archive_version": target_ver, "privacy_floor": int(priv_floor), "mode": mode,
                    "search_plan": search_plan, "answer": ans_text, "answer_source": ans_source,
                    **({"structured": structured} if structured else {}),
                    "count": len(items), "redacted_count": blocked_count, "results": items,
                }

        # Lightweight SQLite lexical/filter fallback (no vector RAG)
        plan, (mode, matched, blocked_count) = fallback_search(
            self.index, query_text,
            topic=planned_topic, start=start, end=end, planned_windows=planned_windows,
            timezone_name=timezone_name, evidence=evidence, planned_evidence=planned_evidence,
            intent_source=intent_source, domains=eff_domains, roles=default_roles, kind=kind, tags=tags,
            archive_version=target_ver, max_privacy_level=priv_floor, limit=clamped_limit,
            count_redactions=True,
        )
        search_plan = plan.model_dump(mode="json")

        field_redactions = 0
        for ev, score in matched:
            obj, r_cnt = self._sanitize_event_for_caller(ev, priv_floor)
            if score is not None:
                obj["score"] = score
            items.append(obj)
            field_redactions += r_cnt

        total_redacted = blocked_count + field_redactions
        returned_ids = [row["event_id"] for row in items]
        self.index.record_audit(
            caller=caller,
            tool_name="search",
            archive_version=target_ver,
            max_privacy_level=priv_floor,
            returned_ids=returned_ids,
            redacted_count=total_redacted,
        )
        ans_text, ans_source = synthesize_answer(query_text, search_plan, items, None, answer_fn)
        return {
            "archive_version": target_ver,
            "privacy_floor": int(priv_floor),
            "mode": mode,
            "search_plan": search_plan,
            "answer": ans_text,
            "answer_source": ans_source,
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
                        "template": {
                            "type": "string",
                            "description": "Optional preset query template ID (e.g. latest, count, sum, or domain/kind/name)",
                        },
                        "template_params": {
                            "type": "object",
                            "description": "Optional parameters for the selected preset template",
                        },
                        "domains": {"type": "array", "items": {"type": "string"}},
                        "kind": {"type": "string", "description": "Optional record type filter (e.g. expense, workout, memory)"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "start": {"type": "string", "description": "Optional inclusive ISO date (YYYY-MM-DD) or timestamp"},
                        "end": {"type": "string", "description": "Optional inclusive ISO date (YYYY-MM-DD) or timestamp"},
                        "timezone": {"type": "string", "description": "IANA timezone for calendar phrases and local timestamps", "default": "UTC"},
                        "evidence": {"type": "string", "enum": ["planned", "completed", "cancelled", "any"],
                                     "description": "Required source-declared action state. Omit for automatic intent selection."},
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
                template=args.get("template"),
                template_params=args.get("template_params"),
                domains=args.get("domains"),
                kind=args.get("kind"),
                tags=args.get("tags"),
                start=args.get("start"),
                end=args.get("end"),
                timezone_name=args.get("timezone", "UTC"),
                evidence=args.get("evidence"),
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
