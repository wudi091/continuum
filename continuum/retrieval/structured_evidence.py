from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from operator import eq, ge, gt, le, lt
from typing import Any, Literal
from unicodedata import normalize
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, ValidationError

from continuum.retrieval.calendar import _CHINESE_NUMERALS, _decimal, calendar_mentions, resolve_calendar
from continuum.retrieval.intent_reader import _object
from continuum.retrieval.record_keys import key_candidates, matching_keys, validated_keys


Operation = Literal["exists", "contains", "eq", "gte", "gt", "lte", "lt"]
_OPERATIONS = {"eq": eq, "gte": ge, "gt": gt, "lte": le, "lt": lt}
_INTEGER = re.compile(r"[+-]?[0-9]+")
_CHINESE_INTEGER = re.compile(f"[{''.join(sorted(_CHINESE_NUMERALS))}]+")
_PLAN = (
    "将问题转为一个字段条件，只输出 JSON，不回答问题。输出 field、op、literal、member、dates。"
    "先区分实际事件、日志登记和模板。验证实际事件时应选实际事件所在的表，即使问题提到了模板。"
    "问动作实际做了没有，选择执行字段。只问某一项有没有登记进日志，选择清单字段。"
    "字段支持 exists 时可直接查是否有证据。contains 的 literal 抄原问题里的名称部分。"
    "数值比较也从原问题逐字抄对应的数值，例如‘不少于三组’→op=gte,literal=三。"
    "无 literal 或 member 则为空字符串；需要 member 时从所选字段的候选编号挑对应的一项。"
    "dates 只选限制目标事件的日期编号。没限定时间就空数组。字段和运算按提供的目录选择。"
    "问题无法由一个字段条件和给定日期完整表达时（包括排序、最新一条），选择 unsupported。"
)


@dataclass(frozen=True)
class FieldObservation:
    value: str | int | bool
    pointers: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceField:
    domain: str
    kind: str
    description: str
    operations: tuple[Operation, ...]
    observe: Callable[[Mapping[str, Any], str], FieldObservation | None]
    members: Mapping[str, str] = field(default_factory=dict)
    closed: bool = True
    sum_unit: str | None = None
    sum_presence: Callable[[Mapping[str, Any], str], FieldObservation | None] | None = None
    project: Callable[[Mapping[str, Any], EvidenceField], dict[str, Any]] | None = None
    single_record: bool = False


class FieldCondition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    field: str
    op: Operation
    literal: str
    member: str


class _Intent(FieldCondition):
    dates: list[int]


@dataclass(frozen=True)
class FieldQuery:
    field_name: str
    field: EvidenceField
    op: Operation
    value: str | int
    member: str
    windows: tuple[tuple[datetime | None, datetime | None], ...]
    negated: bool = False
    quote: str = ""


@dataclass(frozen=True)
class FieldCitation:
    event_id: str
    entity_id: str
    subject: str
    source_id: str
    state: Literal["yes", "no"]
    field: str
    pointers: tuple[str, ...]
    value: str | int | bool


def _normal(value: str) -> str:
    return "".join(normalize("NFKC", value).casefold().split())


def _integer(value: str) -> int | None:
    if _INTEGER.fullmatch(value):
        return int(value)
    if match := _CHINESE_INTEGER.fullmatch(value):
        return int(_decimal(match))
    return None


def bind_field_condition(
    intent: FieldCondition, fields: Mapping[str, EvidenceField], anchor: str,
    windows: tuple[tuple[datetime | None, datetime | None], ...] = (), *, negated: bool = False,
) -> FieldQuery | None:
    spec = fields.get(intent.field)
    if spec is None or intent.op not in spec.operations:
        return None
    if (spec.members and intent.member not in spec.members) or (not spec.members and intent.member):
        return None
    literal = _normal(intent.literal)
    if intent.op != "exists" and (not literal or literal not in _normal(anchor)):
        return None
    value: str | int = literal
    if intent.op in _OPERATIONS:
        number = _integer(literal)
        if number is None:
            return None
        value = number
    return FieldQuery(intent.field, spec, intent.op, value, intent.member, windows, negated, anchor)


def plan_field_query(
    question: str, fields: Mapping[str, EvidenceField], domains: list[str], zone: ZoneInfo,
    complete_json: Callable[..., str | dict[str, Any]],
) -> FieldQuery | None:
    choices = {key: spec for key, spec in fields.items() if spec.domain in domains}
    if not choices:
        return None
    dates = dict(enumerate(calendar_mentions(question, partial(resolve_calendar, zone=zone))[:12], 1))
    schema = _object({
        "field": {"enum": ["unsupported", *choices]}, "op": {"enum": ["exists", "contains", *_OPERATIONS]},
        "literal": {"type": "string"}, "member": {"type": "string"},
        "dates": {"type": "array", "items": {"enum": list(dates) or [0]}, "maxItems": len(dates)},
    })
    members = {key: label for spec in choices.values() for key, label in spec.members.items()}
    payload = {
        "fields": {name: [spec.kind, spec.description, *spec.operations] for name, spec in choices.items()},
        "members": members, "dates": {i: question[d.offset:d.end_offset] for i, d in dates.items()}, "question": question,
    }
    response = complete_json([{"role": "system", "content": _PLAN},
                              {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}],
                             schema, max_tokens=140)
    try:
        intent = _Intent.model_validate_json(response) if isinstance(response, str) else _Intent.model_validate(response)
    except ValidationError:
        return None
    if any(i not in dates for i in intent.dates):
        return None
    # A single calendar expression determines the window. Multiple expressions require selection.
    selected_dates = list(dates) if len(dates) == 1 else intent.dates
    if dates and not selected_dates:
        return None
    text_without_dates = question
    for mention in reversed(list(dates.values())):
        text_without_dates = text_without_dates[:mention.offset] + " " + text_without_dates[mention.end_offset:]
    windows = tuple(dict.fromkeys((dates[i].start, dates[i].end) for i in selected_dates))
    return bind_field_condition(intent, choices, text_without_dates, windows)


def read_field_observation(
    spec: EvidenceField, record: Mapping[str, Any], member: str, *,
    observe: Callable[[Mapping[str, Any], str], FieldObservation | None] | None = None,
) -> FieldObservation | None:
    if "payload" in record and "data" not in record:
        # MCP exposes the same sanitized record under different top-level names.
        keys = {"data": "payload", "kind": "event_type", "occurred_at": "event_time_start", "summary": "text_summary"}
        canonical = {key: record[source] for key, source in keys.items() if source in record}
        result = read_field_observation(spec, canonical, member, observe=observe)
        if result is None:
            return None
        pointers = []
        for pointer in result.pointers:
            root, separator, path = pointer[1:].partition("/")
            pointers.append("/" + keys[root] + separator + path)
        return FieldObservation(result.value, tuple(pointers))
    observation = (observe or spec.observe)(record, member)
    if observation is None or not observation.pointers:
        return None
    pointers = tuple(dict.fromkeys((*observation.pointers, "/kind", "/occurred_at")))
    if any(not _has_pointer(record, pointer) for pointer in pointers):
        return None
    return FieldObservation(observation.value, pointers)


def ground_exclusion(query: FieldQuery, records: Iterable[Mapping[str, Any]]) -> FieldQuery | None:
    """Keep a truncated exclusion from matching a broader title than its source phrase."""
    if not query.negated or query.op != "contains" or not isinstance(query.value, str):
        return query
    phrase, literal = _normal(query.quote), query.value
    ends = [match.end() for match in re.finditer(re.escape(literal), phrase)]
    if any(end == len(phrase) or not phrase[end].isalnum() for end in ends):
        return query

    # The same anchored span must be present in a visible record. A completion
    # can only narrow the exclusion, and an ambiguous match cannot remove rows.
    values = set()
    for record in records:
        observed = read_field_observation(query.field, record, query.member)
        if observed and isinstance(observed.value, str):
            values.add(_normal(observed.value))
    if not any(literal in value for value in values):
        return query
    completions = {phrase[end - len(literal):] for end in ends
                   if any(phrase[end - len(literal):] in value for value in values)}
    if len(completions) == 1:
        return replace(query, value=completions.pop())
    return None


def field_matches(query: FieldQuery, observation: FieldObservation | None) -> bool | None:
    if observation is None:
        return None
    actual = observation.value
    if query.op == "exists":
        matched = bool(actual)
    elif query.op == "contains" and isinstance(actual, str) and isinstance(query.value, str):
        matched = query.value in _normal(actual)
    elif query.op in _OPERATIONS and type(actual) is int and type(query.value) is int:
        matched = _OPERATIONS[query.op](actual, query.value)
    else:
        return None
    if not matched and not query.field.closed:
        return None
    return not matched if query.negated else matched


def field_citations(
    query: FieldQuery, records: Iterable[Mapping[str, Any]], *, group_by: str | None, question: str,
) -> list[FieldCitation]:
    keys = validated_keys(question, key_candidates(question))
    citations = []
    for record in records:
        entity_id = record["entity_id"]
        group = record.get("data", {}).get(group_by) if group_by else None
        subject = group if isinstance(group, str) and group.strip() else entity_id
        if keys and not matching_keys(f"{subject} {entity_id} {record.get('summary', '')}", keys):
            continue
        observation = read_field_observation(query.field, record, query.member)
        if observation is None or (matched := field_matches(query, observation)) is None:
            continue
        citations.append(FieldCitation(record["event_id"], entity_id, subject, record.get("source_id", ""),
                                      "yes" if matched else "no", query.field_name, observation.pointers,
                                      observation.value))
    return citations


def _has_pointer(document: Mapping[str, Any], pointer: str) -> bool:
    if not pointer.startswith("/"):
        return False
    current: Any = document
    for fragment in pointer[1:].split("/"):
        key = fragment.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and key in current:
            current = current[key]
        elif isinstance(current, list) and key.isascii() and key.isdecimal() and int(key) < len(current):
            current = current[int(key)]
        else:
            return False
    return True
