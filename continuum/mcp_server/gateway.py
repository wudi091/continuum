from __future__ import annotations

import os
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
from continuum.domain.table_schema import EvidenceState, RecordConflict
from continuum.records import RecordWriter
from continuum.retrieval.calendar import search_range, search_timezone
from continuum.retrieval.intent_reader import SearchIntentReader
from continuum.retrieval.query_planner import build_table_catalog, execute_unified_plan, plan_unified_query
from continuum.retrieval.query_templates import match_preset_template, resolve_explicit_template
from continuum.retrieval.record_search import fallback_search
from continuum.retrieval.table_relations import expand_serialized_records, reverse_search_via_relations
from continuum.retrieval.search_answer import should_synthesize_answer, synthesize_answer
from continuum.retrieval.structured_runtime import PlanningUnavailable, StructuredPlanner
from continuum.vault.store import VaultStore


_SENSITIVE_PAYLOAD_KEYS = frozenset(
    {"raw_text", "secret", "password", "token", "api_key", "phone", "id_card", "address", "private_note"}
)

ALL_MCP_TOOL_NAMES: tuple[str, ...] = ("search", "list_schemas", "add", "update", "delete")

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
        write_burst_limit: int | None = None,
        write_burst_window_seconds: int | None = None,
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
        self.write_burst_limit = (
            max(0, int(write_burst_limit))
            if write_burst_limit is not None
            else max(0, int(os.environ.get("CONTINUUM_MCP_WRITE_BURST_LIMIT", "30")))
        )
        self.write_burst_window_seconds = (
            max(1, int(write_burst_window_seconds))
            if write_burst_window_seconds is not None
            else max(1, int(os.environ.get("CONTINUUM_MCP_WRITE_BURST_WINDOW", "300")))
        )

    def _check_write_burst(self, caller: str, tool_name: str, priv_floor: PrivacyLevel) -> None:
        if self.write_burst_limit <= 0:
            return
        recent = self.index.count_recent_mcp_writes(caller, self.write_burst_window_seconds)
        if recent >= self.write_burst_limit:
            self.index.record_audit(
                caller=caller,
                tool_name=f"{tool_name}:rate_limited",
                archive_version=self.index.get_active_version(),
                max_privacy_level=priv_floor,
                returned_ids=[],
                redacted_count=0,
            )
            raise PermissionError(
                f"MCP write burst limit exceeded for '{caller}' "
                f"(max {self.write_burst_limit} mutations per {self.write_burst_window_seconds}s). "
                "Please pause before writing more records."
            )

    def _table_write_denial_reason(
        self,
        domain: str,
        kind: str,
        *,
        caller: str,
        writable_domains: list[str] | None,
        writable_tables: list[str] | None,
        is_reference_only: bool | None = None,
    ) -> str | None:
        if writable_domains is not None and domain not in set(writable_domains):
            return f"domain '{domain}' is read-only for caller '{caller}'"
        table_id = f"{domain}/{kind}"
        own_space = _caller_space(caller)
        if writable_tables is not None and domain != own_space:
            if table_id not in set(writable_tables):
                return f"table '{table_id}' is not in writable_tables allowlist for '{caller}'"
            return None
        if is_reference_only is None:
            schemas = self.index.list_table_schemas([domain], kind=kind)
            is_reference_only = bool(schemas and schemas[0].definition.reference_only)
        if is_reference_only and (writable_tables is None or table_id not in set(writable_tables)):
            return f"table '{table_id}' is marked reference_only and write-protected for MCP by default"
        return None

    def resolve_privacy_floor(
        self, caller: str, override: PrivacyLevel | None = None
    ) -> PrivacyLevel:
        if override is not None:
            return PrivacyLevel(override)
        # Fail-closed default: unknown external callers can NEVER read L0 local-only data
        return self.caller_policies.get(caller, PrivacyLevel.L1_CONTROLLED)

    @staticmethod
    def readable_domains_for_app(app: AppClientRecord) -> list[str] | None:
        if app.allowed_domains is None:
            return None
        return list(dict.fromkeys([*app.allowed_domains, *(app.writable_domains or []), app.app_id]))

    @staticmethod
    def writable_domains_for_app(app: AppClientRecord) -> list[str]:
        if not app.can_write:
            return []
        return list(dict.fromkeys([app.app_id, *(app.writable_domains or [])]))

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
        include_reference: bool = False,
        roles: list[str] | None = None,
        lexical_only: bool = False,
        expand_relations: bool = True,
        related_query: str | None = None,
        related_where: dict[str, Any] | None = None,
        relation: str | None = None,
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
        explicit_roles = roles is not None
        ref_tables = self.index.list_reference_tables(eff_domains)
        if explicit_roles:
            eff_roles: list[RecordRole] | None = [RecordRole(str(r).strip().lower()) for r in roles or []]
            if not eff_roles:
                eff_roles = [RecordRole.FACT, RecordRole.ENTITY]
            exclude_tables: list[tuple[str, str]] | None = None
        elif kind or include_reference:
            eff_roles = None
            exclude_tables = None
        else:
            eff_roles = [RecordRole.FACT, RecordRole.ENTITY]
            exclude_tables = ref_tables or None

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
        schemas = self.index.list_table_schemas(eff_domains, kind=kind)
        schemas_by_id = {f"{t.domain}/{t.kind}": t for t in schemas}
        table_stats = self.index.table_catalog_stats(
            domains=eff_domains,
            roles=eff_roles if explicit_roles else None,
            archive_version=target_ver,
            max_privacy_level=priv_floor,
        )
        catalog = build_table_catalog(schemas, stats=table_stats)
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

        def _maybe_expand(rows: list[dict[str, Any]], matched_keys: dict[tuple[str, str], set[str]] | None = None) -> None:
            if not expand_relations or not rows:
                return
            expand_serialized_records(
                self.index,
                rows,
                schemas_by_id=schemas_by_id,
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                allowed_domains=allowed_domains,
                matched_keys_by_rel=matched_keys,
            )

        # Explicit Cross-Table Reverse Filter (related_query / related_where)
        clean_rel_q = (related_query or "").strip()
        clean_rel_where = related_where if isinstance(related_where, dict) and related_where else None
        if clean_rel_q or clean_rel_where:
            rel_events, matched_keys = reverse_search_via_relations(
                self.index,
                schemas=schemas,
                related_query=clean_rel_q or None,
                related_where=clean_rel_where,
                relation_name=(relation or "").strip() or None,
                roles=eff_roles,
                exclude_tables=exclude_tables,
                start=bounds[0],
                end=bounds[1],
                tags=tags,
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                allowed_domains=allowed_domains,
                limit=clamped_limit,
                scan_limit=self.structured_record_limit,
            )
            field_redactions = 0
            for ev in rel_events:
                obj, r_cnt = self._sanitize_event_for_caller(ev, priv_floor)
                items.append(obj)
                field_redactions += r_cnt
            _maybe_expand(items, matched_keys)
            rel_plan: dict[str, Any] = {
                "topic": query_text or clean_rel_q or "跨表关联筛选",
                "timezone": zone.key,
                "intent_source": "relation",
                "related_query": clean_rel_q or None,
                "related_where": clean_rel_where,
                **({"relation": relation} if relation else {}),
                **({"kind": kind} if kind else {}),
            }
            self.index.record_audit(
                caller=caller,
                tool_name="search",
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                returned_ids=[row["event_id"] for row in items],
                redacted_count=field_redactions,
            )
            ans_text, ans_source = synthesize_answer(
                rel_plan["topic"], rel_plan, items, None, answer_fn,
            )
            return {
                "archive_version": target_ver,
                "privacy_floor": int(priv_floor),
                "mode": "relation",
                "search_plan": rel_plan,
                "answer": ans_text,
                "answer_source": ans_source,
                "count": len(items),
                "redacted_count": field_redactions,
                "results": items,
            }

        # Stage 1: Preset Query Template (Explicit or High-Confidence Match)
        planned = None
        matched_tpl_id: str | None = None
        if not lexical_only:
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
        if not lexical_only and planned is None and query_text and (self.planner is not None or self.intent_reader is not None):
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
                zone=zone, bounds=bounds, roles=eff_roles, privacy=priv_floor,
                evidence=evidence, version=target_ver, limit=clamped_limit,
                scan_limit=self.structured_record_limit, tags=tags, count_redactions=True,
                exclude_tables=exclude_tables, explicit_roles=explicit_roles,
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
                _maybe_expand(items)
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
            intent_source=intent_source, domains=eff_domains, roles=eff_roles, exclude_tables=exclude_tables, kind=kind, tags=tags,
            archive_version=target_ver, max_privacy_level=priv_floor, limit=clamped_limit,
            count_redactions=True,
        )
        search_plan = plan.model_dump(mode="json")

        matched_rel_keys: dict[tuple[str, str], set[str]] | None = None
        if plan.topic and len(matched) < clamped_limit and any(t.definition.relations for t in schemas):
            rel_events, rel_keys = reverse_search_via_relations(
                self.index,
                schemas=schemas,
                related_query=plan.topic,
                roles=eff_roles,
                exclude_tables=exclude_tables,
                start=plan.start,
                end=plan.end,
                tags=tags,
                archive_version=target_ver,
                max_privacy_level=priv_floor,
                allowed_domains=allowed_domains,
                limit=clamped_limit,
                scan_limit=self.structured_record_limit,
            )
            if rel_events:
                matched_rel_keys = rel_keys
                seen_eids = {ev.entity_id or ev.event_id for ev, _ in matched}
                for rev_ev in rel_events:
                    eid = rev_ev.entity_id or rev_ev.event_id
                    if eid not in seen_eids and len(matched) < clamped_limit:
                        matched.append((rev_ev, None))
                        seen_eids.add(eid)
                if mode == "lexical" and matched_rel_keys:
                    mode = "relation"

        field_redactions = 0
        for ev, score in matched:
            obj, r_cnt = self._sanitize_event_for_caller(ev, priv_floor)
            if score is not None:
                obj["score"] = score
            items.append(obj)
            field_redactions += r_cnt
        _maybe_expand(items, matched_rel_keys)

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

    # ---------------- Tool 2: list_schemas ----------------

    def list_schemas(
        self,
        *,
        caller: str,
        domains: list[str] | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
        writable_domains: list[str] | None = None,
        writable_tables: list[str] | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        eff_domains = self._resolve_domains(domains, allowed_domains, caller=caller)
        writable_set = set(writable_domains or [])
        tables = self.index.list_table_schemas(eff_domains)
        ver = self.index.get_active_version()
        out_tables = []
        for t in tables:
            denial = self._table_write_denial_reason(
                t.domain,
                t.kind,
                caller=caller,
                writable_domains=list(writable_set),
                writable_tables=writable_tables,
                is_reference_only=bool(t.definition.reference_only),
            )
            entry = {
                "domain": t.domain,
                "kind": t.kind,
                "schema_version": t.schema_version,
                "writable": denial is None,
                "description": t.definition.description,
                "reference_only": bool(t.definition.reference_only),
                "search_aliases": list(t.definition.search_aliases),
                "data_schema": t.definition.data_schema,
                "references": dict(t.definition.references),
                "relations": {k: v.model_dump(mode="json") for k, v in t.definition.relations.items()},
                "search_fields": {k: v.model_dump(mode="json") for k, v in t.definition.search_fields.items()},
                "search_templates": {k: v.model_dump(mode="json") for k, v in t.definition.search_templates.items()},
            }
            if denial is not None:
                entry["write_protected_reason"] = denial
            out_tables.append(entry)
        self.index.record_audit(
            caller=caller,
            tool_name="list_schemas",
            archive_version=ver,
            max_privacy_level=priv_floor,
            returned_ids=[f"{t.domain}/{t.kind}" for t in tables],
            redacted_count=0,
        )
        return {
            "archive_version": ver,
            "writable_domains": sorted(writable_set),
            "writable_tables": list(writable_tables) if writable_tables is not None else None,
            "count": len(out_tables),
            "tables": out_tables,
        }

    # ---------------- Tool 3: add ----------------

    def add(
        self,
        *,
        caller: str,
        content: str,
        domain: str | None = None,
        kind: str = "memory",
        role: str = "fact",
        entity_id: str | None = None,
        data: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        event_time: str | None = None,
        idempotency_key: str | None = None,
        privacy_level: PrivacyLevel | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
        writable_tables: list[str] | None = None,
        can_write: bool | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        if can_write is False:
            raise PermissionError(f"Caller '{caller}' has read-only access")

        eff_domain = (domain or "").strip() or _caller_space(caller)
        eff_kind = (kind or "memory").strip() or "memory"
        denial = self._table_write_denial_reason(
            eff_domain,
            eff_kind,
            caller=caller,
            writable_domains=allowed_domains,
            writable_tables=writable_tables,
        )
        if denial is not None:
            raise PermissionError(f"Write refused: {denial}")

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
        try:
            eff_role = RecordRole((role or "fact").strip().lower())
        except ValueError as exc:
            raise ValueError(f"Invalid role '{role}': expected one of fact, entity, catalog") from exc
        if tags is not None and not isinstance(tags, list):
            raise ValueError("tags must be a list of strings")
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        clean_eid = entity_id.strip() if isinstance(entity_id, str) and entity_id.strip() else None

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
                self._check_write_burst(caller, "add", priv_floor)
                dt = _parse_dt(event_time, end_of_day=False) if event_time else datetime.now(timezone.utc)
                eid = f"ev_agent_{uuid.uuid4().hex[:12]}"
                stable_entity_id = clean_eid or eid
                record = EventRecord(
                    event_id=eid,
                    entity_id=stable_entity_id,
                    revision=1,
                    record_role=eff_role,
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
                rev = 1
            else:
                eid, ver = existing
                old_rec = self.index.get_event(eid, archive_version=ver, max_privacy_level=priv_floor)
                stable_entity_id = (old_rec.entity_id or eid) if old_rec is not None else eid
                rev = old_rec.revision if old_rec is not None else 1
                result_status = "duplicate_ignored"

            self.index.enqueue_job(
                idempotency_key=f"embed:{eid}",
                job_type="embed",
                target_event_id=eid,
            )
            self.index.record_audit(
                caller=caller,
                tool_name="add" if result_status == "committed" else "add:duplicate",
                archive_version=ver,
                max_privacy_level=priv_floor,
                returned_ids=[eid],
                redacted_count=0,
            )
            return {
                "status": result_status,
                "event_id": eid,
                "entity_id": stable_entity_id,
                "revision": rev,
                "domain": eff_domain,
                "kind": eff_kind,
                "archive_version": ver,
            }

    # ---------------- Tool 4: update ----------------

    def update(
        self,
        *,
        caller: str,
        entity_id: str,
        content: str | None = None,
        data: dict[str, Any] | None = None,
        merge: bool = True,
        unset_keys: list[str] | None = None,
        tags: list[str] | None = None,
        event_time: str | None = None,
        privacy_level: PrivacyLevel | None = None,
        expected_revision: int | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
        writable_tables: list[str] | None = None,
        can_write: bool | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        if can_write is False:
            raise PermissionError(f"Caller '{caller}' has read-only access")
        clean_eid = entity_id.strip()
        if not clean_eid:
            raise ValueError("entity_id is required")
        if tags is not None and not isinstance(tags, list):
            raise ValueError("tags must be a list of strings")
        if unset_keys is not None and not isinstance(unset_keys, list):
            raise ValueError("unset_keys must be a list of strings")

        source_id = caller if caller.startswith("mcp:") else f"mcp:{caller}"
        with self._writer.transaction():
            existing = self.index.get_record_by_entity(clean_eid, max_privacy_level=priv_floor)
            if existing is None:
                raise ValueError(f"Active record not found: {clean_eid}")
            denial = self._table_write_denial_reason(
                existing.domain,
                existing.event_type,
                caller=caller,
                writable_domains=allowed_domains,
                writable_tables=writable_tables,
            )
            if denial is not None:
                raise PermissionError(f"Update refused: {denial}")
            self._check_write_burst(caller, "update", priv_floor)
            if expected_revision is not None and existing.revision != expected_revision:
                raise RecordConflict(
                    f"Revision conflict: expected {expected_revision}, current is {existing.revision}"
                )
            eff_priv = PrivacyLevel(privacy_level) if privacy_level is not None else existing.privacy_level
            if eff_priv < priv_floor:
                raise PermissionError(
                    f"Caller '{caller}' has privacy floor L{int(priv_floor)} "
                    f"and cannot set privacy level L{int(eff_priv)}"
                )

            if data is not None:
                new_payload = {**existing.payload, **data} if merge else dict(data)
            else:
                new_payload = dict(existing.payload)
            for key in (unset_keys or []):
                new_payload.pop(str(key), None)

            new_dt = _parse_dt(event_time, end_of_day=False) if event_time else existing.event_time_start
            new_end = new_dt if event_time else existing.event_time_end
            new_summary = content.strip() if content is not None else existing.text_summary
            new_tags = [str(t).strip() for t in tags if str(t).strip()] if tags is not None else list(existing.tags)

            stable_entity_id = existing.entity_id or existing.event_id
            new_eid = f"ev_agent_{uuid.uuid4().hex[:12]}"
            updated = EventRecord(
                event_id=new_eid,
                entity_id=stable_entity_id,
                revision=existing.revision + 1,
                schema_version=existing.schema_version,
                record_role=existing.record_role,
                archive_version=1,
                domain=existing.domain,
                event_type=existing.event_type,
                event_time_start=new_dt,
                event_time_end=new_end,
                time_precision=existing.time_precision,
                source_id=source_id,
                source_kind=SourceKind.AGENT_REPORTED,
                privacy_level=eff_priv,
                supersedes_event_id=existing.event_id,
                tags=new_tags,
                evidence_refs=list(existing.evidence_refs),
                payload=new_payload,
                text_summary=new_summary,
            )
            ver = self._writer.commit(updated, previous=existing, privacy_floor=priv_floor)
            self.index.enqueue_job(
                idempotency_key=f"embed:{new_eid}",
                job_type="embed",
                target_event_id=new_eid,
            )
            self.index.record_audit(
                caller=caller,
                tool_name="update",
                archive_version=ver,
                max_privacy_level=priv_floor,
                returned_ids=[stable_entity_id],
                redacted_count=0,
            )
            return {
                "status": "updated",
                "event_id": new_eid,
                "entity_id": stable_entity_id,
                "revision": updated.revision,
                "domain": existing.domain,
                "kind": existing.event_type,
                "archive_version": ver,
            }

    # ---------------- Tool 5: delete ----------------

    def delete(
        self,
        *,
        caller: str,
        entity_id: str,
        expected_revision: int | None = None,
        privacy_floor: PrivacyLevel | None = None,
        allowed_domains: list[str] | None = None,
        writable_tables: list[str] | None = None,
        can_write: bool | None = None,
    ) -> dict[str, Any]:
        priv_floor = self.resolve_privacy_floor(caller, privacy_floor)
        if can_write is False:
            raise PermissionError(f"Caller '{caller}' has read-only access")
        clean_eid = entity_id.strip()
        if not clean_eid:
            raise ValueError("entity_id is required")

        source_id = caller if caller.startswith("mcp:") else f"mcp:{caller}"
        with self._writer.transaction():
            existing = self.index.get_record_by_entity(clean_eid, max_privacy_level=priv_floor)
            if existing is None:
                raise ValueError(f"Active record not found: {clean_eid}")
            denial = self._table_write_denial_reason(
                existing.domain,
                existing.event_type,
                caller=caller,
                writable_domains=allowed_domains,
                writable_tables=writable_tables,
            )
            if denial is not None:
                raise PermissionError(f"Delete refused: {denial}")
            self._check_write_burst(caller, "delete", priv_floor)
            if expected_revision is not None and existing.revision != expected_revision:
                raise RecordConflict(
                    f"Revision conflict: expected {expected_revision}, current is {existing.revision}"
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
                source_id=source_id,
                source_kind=SourceKind.AGENT_REPORTED,
                privacy_level=existing.privacy_level,
                supersedes_event_id=existing.event_id,
                is_tombstone=True,
                tags=list(existing.tags),
                payload={"deleted_entity_id": stable_entity_id, "deleted_event_id": existing.event_id},
                text_summary=f"Deleted {stable_entity_id}",
            )
            ver = self._writer.commit(tombstone, previous=existing, privacy_floor=priv_floor)
            self.index.record_audit(
                caller=caller,
                tool_name="delete",
                archive_version=ver,
                max_privacy_level=priv_floor,
                returned_ids=[stable_entity_id],
                redacted_count=0,
            )
            return {
                "status": "deleted",
                "tombstone_event_id": tomb_id,
                "entity_id": stable_entity_id,
                "revision": tombstone.revision,
                "domain": existing.domain,
                "kind": existing.event_type,
                "archive_version": ver,
            }

    # ---------------- Unified Auth App Tool Registry & Dispatcher ----------------

    @staticmethod
    def tools_for_app(app: AppClientRecord) -> list[dict[str, Any]]:
        """Return MCP JSON Schema tool definitions permitted for `app`."""
        writable_list = ContinuumMCPGateway.writable_domains_for_app(app)
        writable_desc = ", ".join(writable_list) if writable_list else app.app_id
        tools: list[dict[str, Any]] = [
            {
                "name": "search",
                "description": (
                    f"Search personal memory across permitted data spaces (and this client's own space '{app.app_id}') "
                    "using preset templates, structured query planning, or filters (domain, kind, tags, time range), "
                    "enforcing privacy floor and redaction."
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
                        "kind": {"type": "string", "description": "Optional record table filter (e.g. session, exercise_catalog, memory); specifying kind also searches reference_only tables."},
                        "include_reference": {
                            "type": "boolean",
                            "default": False,
                            "description": "Include static reference/config tables (e.g. catalogs) when browsing without a specific kind.",
                        },
                        "lexical_only": {
                            "type": "boolean",
                            "default": False,
                            "description": "Skip LLM query planning and run fast SQLite lexical/filter lookup directly (ideal for ID or keyword lookups in catalogs).",
                        },
                        "expand_relations": {
                            "type": "boolean",
                            "default": True,
                            "description": "Automatically resolve declared cross-table links (attaching resolved_relations with target summaries/fields).",
                        },
                        "related_query": {
                            "type": "string",
                            "description": "Cross-table reverse filter: find records linking to target items matching these space-separated keywords (e.g. '胸部 杠铃' or '杠铃卧推').",
                        },
                        "related_where": {
                            "type": "object",
                            "description": "Cross-table reverse filter by exact target field values (e.g. {'body_part_zh': '胸部'}).",
                        },
                        "relation": {
                            "type": "string",
                            "description": "Optional specific declared relation name to filter on (omit to check all declared relations on the table).",
                        },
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
            {
                "name": "list_schemas",
                "description": (
                    "Inspect registered table schemas, descriptions, required fields, and read/write permissions "
                    "for authorized app domains before creating or updating structured records."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "domains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of domains to inspect; omit to list all readable domains.",
                        },
                    },
                },
            },
        ]

        if app.can_write:
            add_props: dict[str, Any] = {
                "content": {"type": "string", "description": "Human-readable record summary"},
                "kind": {"type": "string", "default": "memory", "description": "Record table kind (e.g. session, expense, memory)"},
                "entity_id": {"type": "string", "description": "Optional stable entity ID"},
                "data": {"type": "object", "description": "Structured JSON payload matching the target table schema"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "event_time": {"type": "string", "description": "Optional ISO date/timestamp (defaults to now UTC)"},
                "idempotency_key": {"type": "string", "description": "Optional deduplication key for safe retries"},
                "privacy_level": {"type": "integer", "minimum": 0, "maximum": 2},
            }
            if len(writable_list) > 1:
                add_props = {
                    "domain": {
                        "type": "string",
                        "enum": writable_list,
                        "description": f"Target writable app/domain (defaults to '{app.app_id}'). Permitted: {writable_desc}",
                    },
                    **add_props,
                }
            tools.extend(
                [
                    {
                        "name": "add",
                        "description": (
                            f"Create a new record in a writable domain ({writable_desc}; defaults to '{app.app_id}') "
                            "within the client's privacy floor, validated against registered table schemas."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "required": ["content"],
                            "properties": add_props,
                        },
                    },
                    {
                        "name": "update",
                        "description": (
                            f"Update an existing record by entity_id in a writable domain ({writable_desc}), "
                            "creating a new bi-temporal revision validated against table schemas."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "required": ["entity_id"],
                            "properties": {
                                "entity_id": {"type": "string", "description": "Stable entity_id of the record to update"},
                                "content": {"type": "string", "description": "Optional updated human-readable summary"},
                                "data": {"type": "object", "description": "Optional structured JSON fields to update"},
                                "merge": {"type": "boolean", "default": True, "description": "Merge data into existing payload (true) or replace it (false)"},
                                "unset_keys": {"type": "array", "items": {"type": "string"}, "description": "Optional payload keys to remove"},
                                "tags": {"type": "array", "items": {"type": "string"}},
                                "event_time": {"type": "string", "description": "Optional updated ISO date/timestamp"},
                                "privacy_level": {"type": "integer", "minimum": 0, "maximum": 2},
                                "expected_revision": {"type": "integer", "minimum": 1, "description": "Optional optimistic lock revision"},
                            },
                        },
                    },
                    {
                        "name": "delete",
                        "description": (
                            f"Soft-delete (tombstone) an existing record by entity_id in a writable domain ({writable_desc}), "
                            "preserving full bi-temporal history."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "required": ["entity_id"],
                            "properties": {
                                "entity_id": {"type": "string", "description": "Stable entity_id of the record to delete"},
                                "expected_revision": {"type": "integer", "minimum": 1, "description": "Optional optimistic lock revision"},
                            },
                        },
                    },
                ]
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
        read_allowed = self.readable_domains_for_app(app)
        write_allowed = self.writable_domains_for_app(app)

        if tool_name == "search":
            return self.search(
                query=args.get("query"),
                template=args.get("template"),
                template_params=args.get("template_params"),
                domains=args.get("domains"),
                kind=args.get("kind"),
                include_reference=bool(args.get("include_reference", False)),
                roles=args.get("roles"),
                lexical_only=bool(args.get("lexical_only", False)),
                expand_relations=bool(args.get("expand_relations", True)),
                related_query=args.get("related_query"),
                related_where=args.get("related_where") if isinstance(args.get("related_where"), dict) else None,
                relation=args.get("relation"),
                tags=args.get("tags"),
                start=args.get("start"),
                end=args.get("end"),
                timezone_name=args.get("timezone", "UTC"),
                evidence=args.get("evidence"),
                limit=int(args.get("limit", 10)),
                archive_version=args.get("archive_version"),
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=read_allowed,
            )

        if tool_name == "list_schemas":
            return self.list_schemas(
                domains=args.get("domains"),
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=read_allowed,
                writable_domains=write_allowed,
                writable_tables=app.writable_tables,
            )

        if tool_name == "add":
            raw_domain = args.get("domain")
            target_domain = str(raw_domain).strip() if raw_domain is not None and str(raw_domain).strip() else app.app_id
            if not app.can_write:
                raise PermissionError(f"Caller '{caller}' has read-only access")
            if target_domain not in write_allowed:
                raise PermissionError(
                    f"MCP client '{app.app_id}' is not permitted to write to domain '{target_domain}' "
                    f"(writable domains: {write_allowed})"
                )
            raw_priv = args.get("privacy_level")
            eff_priv = PrivacyLevel(int(raw_priv)) if raw_priv is not None else None
            raw_data = args.get("data")
            return self.add(
                content=str(args["content"]),
                domain=target_domain,
                kind=str(args.get("kind") or "memory"),
                role=str(args.get("role") or "fact"),
                entity_id=args.get("entity_id"),
                data=raw_data if isinstance(raw_data, dict) else {},
                tags=args.get("tags"),
                event_time=args.get("event_time"),
                idempotency_key=args.get("idempotency_key"),
                privacy_level=eff_priv,
                can_write=app.can_write,
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=write_allowed,
                writable_tables=app.writable_tables,
            )

        if tool_name == "update":
            if not app.can_write:
                raise PermissionError(f"Caller '{caller}' has read-only access")
            raw_priv = args.get("privacy_level")
            eff_priv = PrivacyLevel(int(raw_priv)) if raw_priv is not None else None
            raw_rev = args.get("expected_revision")
            eff_rev = int(raw_rev) if raw_rev is not None else None
            raw_data = args.get("data")
            return self.update(
                entity_id=str(args["entity_id"]),
                content=str(args["content"]) if "content" in args and args["content"] is not None else None,
                data=raw_data if isinstance(raw_data, dict) else None,
                merge=bool(args.get("merge", True)),
                unset_keys=args.get("unset_keys"),
                tags=args.get("tags"),
                event_time=args.get("event_time"),
                privacy_level=eff_priv,
                expected_revision=eff_rev,
                can_write=app.can_write,
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=write_allowed,
                writable_tables=app.writable_tables,
            )

        if tool_name == "delete":
            if not app.can_write:
                raise PermissionError(f"Caller '{caller}' has read-only access")
            raw_rev = args.get("expected_revision")
            eff_rev = int(raw_rev) if raw_rev is not None else None
            return self.delete(
                entity_id=str(args["entity_id"]),
                expected_revision=eff_rev,
                can_write=app.can_write,
                caller=caller,
                privacy_floor=app.max_privacy_level,
                allowed_domains=write_allowed,
                writable_tables=app.writable_tables,
            )

        raise KeyError(f"Unknown MCP tool: {tool_name}")
