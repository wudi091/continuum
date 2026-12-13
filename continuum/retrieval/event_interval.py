"""Compose ordered event lookups and subtract their local calendar dates."""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from continuum.domain.models import EventRecord, PrivacyLevel, RecordRole, TimePrecision
from continuum.domain.table_schema import EvidenceState
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.structured_query import StructuredQuery


DAY_MEASURE = re.compile(r"多少天|几天|多久|多长时间")
_LENGTH = re.compile(
    r"(?:一共|总共|共)?(?:已经是?)?"
    r"(?:(?P<gap>(?:之间|中间|时间)?(?:间隔|相隔|相差|隔|差)(?:了|着|是)?)|(?P<passed>过去了?|过了))?"
    rf"有?(?:{DAY_MEASURE.pattern})(?:(?P<ago>[之以]?前(?:的事)?)|(?P<absence>没(?:有)?再?去?))?"
)
_TODAY = re.compile(
    r"距今(?:天)?|至今|(?:截止到?|截至|直到|到|至|离|距离?)(?:今天|现在|如今)|(?:今天|现在|如今)(?:距离?|离)"
)
_LINK = re.compile(r"和|跟|与|到|至|距离?|离")


def interval_operands(text: str, order: re.Pattern) -> tuple[Literal["since", "gap", "pair", "absence"], tuple[str, ...]] | None:
    """Consume only the relation. The regular table compiler validates the remaining operands."""
    length = _LENGTH.search(text)
    if not length or _LENGTH.search(text, length.end()):
        return None
    if length["absence"]:
        return "absence", (text[:length.start()] + "上次" + text[length.end():],)
    text = text[:length.start()] + ("哪天" if length["ago"] else "") + text[length.end():]
    text, today = _TODAY.subn("", text)
    text = text.removeprefix("从").removeprefix("自")
    text, distance = re.subn(r"^我?(?:距离?|离)", "", text)
    positions = list(order.finditer(text))
    if today or length["ago"] or distance or (length["passed"] and len(positions) == 1):
        return "since", (text,)
    if len(positions) == 2:
        first, second = positions
        link = _LINK.search(text, first.end(), second.start())
        if link and (length["gap"] or length["passed"] or link[0] not in ("和", "跟", "与")):
            # Adjacent ranks share the surrounding subject and window, e.g. 本月第一次和最后一次游泳.
            if first.end() == link.start() and second.start() == link.end():
                return "gap", tuple(text[:first.start()] + rank[0] + text[second.end():] for rank in positions)
            left, right = text[:link.start()], text[link.end():]
            if right == second[0]:
                right = left[:first.start()] + second[0] + left[first.end():]
            # A coordinated pair can share a leading date. "从…到…" gives two independent bounds.
            return ("pair" if link[0] in ("和", "跟", "与") else "gap"), (left, right)
    return ("gap", (text,)) if length["gap"] else None


@dataclass(frozen=True)
class DayDifference:
    operands: tuple[StructuredQuery, ...]
    now: datetime

    def execute(
        self, index: SQLiteReadIndex, question: str, bounds: tuple[datetime | None, datetime | None],
        roles: list[RecordRole], evidence: EvidenceState | Literal["any"] | None, version: int,
        privacy: PrivacyLevel, *, tags: list[str] | None = None, count_redactions: bool = False, trace: dict | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], list[tuple[StructuredQuery, EventRecord]], int]:
        # Freeze both the archive and the clock. Future entries cannot be a previous occurrence.
        lower, upper = bounds
        bounds = lower, min(upper, self.now) if upper else self.now
        matches = {}
        selected_roles = set()
        selections = []
        blocked = 0
        counted = []
        for operand in self.operands:
            scope, detail = operand.selection(question, self.now.tzinfo, bounds, roles, evidence)
            selected_roles.update(scope["roles"])
            selections.append(detail)
            scope.update(tags=tags, archive_version=version)
            population = {k: v for k, v in scope.items() if k not in ("sort", "offset")}
            count = (count_redactions and privacy > PrivacyLevel.L0_LOCAL_ONLY
                     and not operand.summary_contains and population not in counted)
            rows, visible, _ = index.query_records(**scope, max_privacy_level=privacy, limit=1, count_total=count)
            if trace is not None:
                trace.setdefault("reads", []).append(len(rows))
            if count:
                counted.append(population)
                _, total, _ = index.query_records(**population, limit=0)
                blocked += total - visible
            if rows:
                event, = rows
                matches.setdefault(event.event_id, (operand, event))

        since = len(self.operands) == 1
        plan = selections[0].copy()
        plan["roles"] = [role for role in roles if role in selected_roles]
        if since:
            plan["as_of"] = self.now.date().isoformat()
        else:
            plan["compare_with"] = selections[1]
        events = [event for _, event in matches.values()]
        answer = dict(operation="days", matched_records=len(events), unit="自然日", value=None)
        if len(events) != len(self.operands):
            answer.update(reason="insufficient_records")
        elif any(event.time_precision == TimePrecision.MONTH for event in events):
            answer.update(reason="imprecise_date")
        else:
            dates = [event.event_time_start.astimezone(self.now.tzinfo).date() for event in events]
            answer["contributors"] = [
                dict(entity_id=event.entity_id or event.event_id, event_id=event.event_id, date=day.isoformat())
                for event, day in zip(events, dates)
            ]
            if since:
                dates.append(self.now.date())
            start, end = sorted(dates)
            answer.update(value=(end - start).days, start=start.isoformat(), end=end.isoformat())
        return plan, answer, list(matches.values()), blocked
