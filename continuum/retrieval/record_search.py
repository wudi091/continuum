"""Lightweight lexical & filter fallback lookup (no vector RAG or reranking)."""

from __future__ import annotations

from datetime import datetime
from functools import partial
from typing import Any, Literal

from pydantic import BaseModel, Field

from continuum.domain.models import EventRecord, PrivacyLevel, RecordRole
from continuum.domain.table_schema import EvidenceState
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar, search_range, search_timezone


class SearchDateWindow(BaseModel):
    start: datetime | None
    end: datetime | None
    expression: str | None = None


class RecordSearchPlan(BaseModel):
    topic: str
    start: datetime | None = None
    end: datetime | None = None
    timezone: str = "UTC"
    evidence: EvidenceState | None = None
    intent_source: Literal["literal", "model", "template"] | None = None
    date_windows: list[SearchDateWindow] = Field(default_factory=list)


def _count_blocked(
    index: SQLiteReadIndex, scope_args: dict[str, Any], privacy: PrivacyLevel, *, q: str | None = None,
) -> int:
    if privacy <= PrivacyLevel.L0_LOCAL_ONLY:
        return 0
    _, total_all, _ = index.query_records(**scope_args, q=q, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY, limit=0)
    _, total_vis, _ = index.query_records(**scope_args, q=q, max_privacy_level=privacy, limit=0)
    return max(0, total_all - total_vis)


def fallback_search(
    index: SQLiteReadIndex,
    query: str,
    *,
    topic: str | None = None,
    start: str | None = None,
    end: str | None = None,
    planned_windows: list[tuple[datetime | None, datetime | None]] | None = None,
    timezone_name: str = "UTC",
    evidence: EvidenceState | Literal["any"] | None = None,
    planned_evidence: EvidenceState | None = None,
    intent_source: Literal["literal", "model", "template"] | None = None,
    domains: list[str] | None = None,
    roles: list[RecordRole] | None = None,
    exclude_tables: list[tuple[str, str]] | None = None,
    kind: str | None = None,
    tags: list[str] | None = None,
    archive_version: int | None = None,
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    limit: int = 10,
    count_redactions: bool = False,
    now: datetime | None = None,
) -> tuple[RecordSearchPlan, tuple[str, list[tuple[EventRecord, float | None]], int]]:
    """Pure SQLite lexical/filter lookup (RAG disabled in search pipeline)."""
    zone = search_timezone(timezone_name)
    req_start, req_end = search_range(start, end, zone)
    eff_evidence: EvidenceState | None = (
        None if evidence == "any" else (evidence if evidence is not None else planned_evidence)
    )
    eff_topic = (topic if topic is not None else query).strip()

    windows: list[SearchDateWindow] = []
    if planned_windows:
        for lo, hi in planned_windows:
            eff_lo = max((b for b in (lo, req_start) if b is not None), default=None)
            eff_hi = min((b for b in (hi, req_end) if b is not None), default=None)
            if eff_lo is None or eff_hi is None or eff_lo <= eff_hi:
                windows.append(SearchDateWindow(start=eff_lo, end=eff_hi))
    elif req_start is None and req_end is None and eff_topic and intent_source is None:
        current = now.astimezone(zone) if now else datetime.now(zone)
        mentions = calendar_mentions(query, partial(resolve_calendar, zone=zone, now=current))
        if len(mentions) == 1:
            m = mentions[0]
            windows.append(SearchDateWindow(start=m.start, end=m.end, expression=query[m.offset:m.end_offset]))
            stripped = (query[:m.offset] + " " + query[m.end_offset:]).strip()
            if stripped:
                eff_topic = stripped

    time_windows = tuple((w.start, w.end) for w in windows) if windows else None
    plan = RecordSearchPlan(
        topic=eff_topic,
        start=windows[0].start if len(windows) == 1 else req_start,
        end=windows[0].end if len(windows) == 1 else req_end,
        timezone=zone.key,
        evidence=eff_evidence,
        intent_source=intent_source,
        date_windows=windows,
    )

    scope_args: dict[str, Any] = dict(
        domains=domains,
        roles=roles,
        exclude_tables=exclude_tables,
        event_type=kind,
        tags=tags,
        start=None if time_windows else req_start,
        end=None if time_windows else req_end,
        time_windows=time_windows,
        evidence=eff_evidence,
        archive_version=archive_version,
    )

    if not eff_topic:
        rows, _, _ = index.query_records(
            **scope_args, max_privacy_level=max_privacy_level, limit=limit, count_total=False,
        )
        blocked = _count_blocked(index, scope_args, max_privacy_level) if count_redactions else 0
        return plan, ("filter", [(ev, None) for ev in rows], blocked)

    rows, _, _ = index.query_records(
        **scope_args, q=eff_topic, max_privacy_level=max_privacy_level, limit=limit, count_total=False,
    )
    blocked = _count_blocked(index, scope_args, max_privacy_level, q=eff_topic) if count_redactions else 0
    return plan, ("lexical", [(ev, None) for ev in rows], blocked)
