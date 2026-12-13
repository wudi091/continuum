from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from continuum.domain.models import EventRecord, PrivacyLevel, RecordRole
from continuum.domain.table_schema import EvidenceState
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar
from continuum.retrieval.intent_reader import _object
from continuum.retrieval.structured_evidence import (
    EvidenceField,
    FieldCondition,
    FieldQuery,
    bind_field_condition,
    field_matches,
    ground_exclusion,
    read_field_observation,
)
from continuum.retrieval.table_fields import TableView


class _Filter(FieldCondition):
    quote: str
    negated: bool


class _Measure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    field: str
    member: str
    quote: str
    grouping: str


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: Literal["search", "unsupported", "list", "sum"]
    view: str
    dates: list[int] = Field(max_length=12)
    order: Literal["all", "latest", "earliest"]
    filters: list[_Filter] = Field(max_length=4)
    measure: _Measure


class _ListReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    can_list: bool


class _AggregationReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation: Literal["sum", "average", "grouped", "other"]
    quote: str


@dataclass(frozen=True)
class StructuredQuery:
    mode: Literal["list", "sum", "count", "clarify"]
    domain: str
    kind: str
    windows: tuple[tuple[datetime | None, datetime | None], ...]
    order: Literal["all", "latest", "earliest"]
    filters: tuple[FieldQuery, ...]
    measure: EvidenceField | None = None
    member: str = ""
    measure_label: str = ""
    view: TableView | None = None
    source: Literal["model", "schema", "offline"] = "model"
    summary_contains: str | None = None
    take: int = 1
    offset: int = 0
    summary_aspect: str | None = None
    clarification: str = ""
    table_label: str = ""

    def selection(
        self, question: str, zone: ZoneInfo, bounds: tuple[datetime | None, datetime | None],
        roles: list[RecordRole], evidence: EvidenceState | Literal["any"] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Apply caller constraints to either planner's output and explain the actual selection."""
        start_at, end_at = bounds
        windows = []
        for lower, upper in self.windows or ((None, None),):
            lo = max((bound for bound in (lower, start_at) if bound is not None), default=None)
            hi = min((bound for bound in (upper, end_at) if bound is not None), default=None)
            if lo is None or hi is None or lo <= hi:
                windows.append((lo, hi))
        if self.view and self.view.role:
            roles = [role for role in roles if role == self.view.role]
        scope = dict(domains=[self.domain], event_type=self.kind, roles=roles, time_windows=tuple(windows),
                     summary_contains=self.summary_contains, offset=self.offset,
                     evidence=None if evidence == "any" else evidence,
                     sort="occurred_at" if self.order == "earliest" else "-occurred_at")
        explanation = dict(topic=question, timezone=zone.key, evidence=evidence, domain=self.domain, kind=self.kind,
                           order=self.order, intent_source=self.source,
                           date_windows=[{"start": lo.isoformat() if lo else None, "end": hi.isoformat() if hi else None}
                                         for lo, hi in windows])
        if not windows:
            explanation["date_expression"] = "日期条件没有交集"
        if self.table_label:
            explanation["table_label"] = self.table_label
        if self.summary_contains:
            explanation["summary_contains"] = self.summary_contains
        if self.summary_aspect:
            explanation["summary_aspect"] = self.summary_aspect
        if self.measure is not None:
            explanation["measure"] = self.measure_label
        if self.order != "all":
            explanation.update(take=self.take, offset=self.offset)
        return scope, explanation

    def projector(self, fields: Mapping[str, EvidenceField]) -> Callable | None:
        specs = [spec for spec in fields.values() if spec.project is not None
                 and (spec.domain, spec.kind) == (self.domain, self.kind)]
        if not specs and self.view and self.view.projection:
            specs.append(self.view.projection)
        if not specs:
            return None

        def project(row: Mapping[str, Any]) -> dict[str, Any]:
            return {key: value for spec in specs for key, value in spec.project(row, spec).items()}

        return project


_INSTRUCTIONS = (
    "将一条档案请求编译为可执行计划，只输出 JSON。"
    "先确定要求返回的结果。查看实际记录或明细用 list，求一个数值指标合计用 sum；"
    "普通档案关键词或主题搜索用 search；需要多份独立结果、比较或目录之外的统计用 unsupported。"
    "view 选择被查询的记录类型，dates 选择限制这些记录的日期编号。"
    "sum 的 measure 先确定统计对象。field 指定可求和的指标，member 指定被统计的成员。"
    "quote 必须逐字抄出指标对象的名称，有 member 时抄成员名称，省略合计、几组等求值措辞。"
    "grouping 抄出任何按时段、类别或逐条分别统计的要求，只求一个总数时留空。"
    "list 用 order 表达只看最新或最早一条，否则是 all。"
    "filters 只包含决定记录是否入选的条件，每个 quote 逐字抄录该条件的完整原文。"
    "若条件排除匹配的记录，保留被排除项的运算和值且 negated=true。筛选值 literal 抄自该条件。"
    "只将明确限定了哪些记录入选的独立条件放入 filters。被统计的成员名称属于 measure.quote。"
    "只查明细时 measure 各字段都为空字符串。给定目录无法完整表达条件时用 unsupported。"
)

_SCALAR_EXAMPLES = (
    "特别注意，quote 要抄用户问题中的词，不要抄字段编号。没有分组要求时 grouping 填空字符串，"
    "没有额外条件时 filters 填空数组，绝不补充默认条件。问“我总共走了多少步？”只有统计对象“步”"
    "和求和运算，不含筛选值。例如目录中有 walk/day/steps（步数，单位步），输出 "
    '{"mode":"sum","view":"walk/day","measure":{"quote":"步","field":"walk/day/steps","member":"","grouping":""},'
    '"dates":[],"order":"all","filters":[]}。问“看最新一条散步记录”则输出 '
    '{"mode":"list","view":"walk/day","measure":{"quote":"","field":"","member":"","grouping":""},'
    '"dates":[],"order":"latest","filters":[]}。'
)


def _decode_plan(response: str | dict[str, Any] | None) -> _Plan | None:
    try:
        return _Plan.model_validate_json(response) if isinstance(response, str) else _Plan.model_validate(response)
    except ValidationError:
        return None


def plan_structured_query(
    question: str, fields: Mapping[str, EvidenceField], zone: ZoneInfo,
    complete_json: Callable[..., str | dict[str, Any] | None],
) -> StructuredQuery | Literal["search"] | None:
    views = {f"{spec.domain}/{spec.kind}": (spec.domain, spec.kind) for spec in fields.values()}
    date_mentions = calendar_mentions(question, partial(resolve_calendar, zone=zone))
    if len(date_mentions) > 12:
        return None
    dates = dict(enumerate(date_mentions, 1))
    operators = sorted({op for spec in fields.values() for op in spec.operations})
    sums = [name for name, spec in fields.items() if spec.sum_unit]
    members = dict.fromkeys(key for spec in fields.values() for key in spec.members)
    member_type = {"enum": ["", *members]}
    predicate = _object({
        "quote": {"type": "string"}, "field": {"enum": list(fields)},
        "op": {"enum": operators}, "literal": {"type": "string"}, "member": member_type,
        "negated": {"type": "boolean"},
    })
    schema = _object({
        "mode": {"enum": ["search", "unsupported", "list", "sum"]},
        "view": {"enum": ["", *views]},
        "measure": _object({"quote": {"type": "string"}, "field": {"enum": ["", *sums]}, "member": member_type,
                            "grouping": {"type": "string"}}),
        "dates": {"type": "array", "items": {"enum": list(dates) or [0]}, "maxItems": len(dates)},
        "order": {"enum": ["all", "latest", "earliest"]},
        "filters": {"type": "array", "items": predicate, "maxItems": 4},
    })
    payload = {
        "views": list(views),
        "members": {view: {key: label for spec in fields.values() if (spec.domain, spec.kind) == scope
                           for key, label in spec.members.items()} for view, scope in views.items()},
        "fields": {
            name: {"view": f"{spec.domain}/{spec.kind}", "description": spec.description,
                   "ops": spec.operations, "sum_unit": spec.sum_unit, "needs_member": bool(spec.members)}
            for name, spec in fields.items()
        },
        "dates": {i: question[m.offset:m.end_offset] for i, m in dates.items()},
        "question": question,
    }
    instructions = _INSTRUCTIONS if members else _INSTRUCTIONS + _SCALAR_EXAMPLES
    messages = [{"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
    response = complete_json(messages, schema, max_tokens=360)
    draft = _decode_plan(response)
    if draft is None:
        return None
    if draft.mode == "unsupported" and draft.view in views and draft.filters and not any(draft.measure.model_dump().values()):
        review = {
            "question": question,
            "task": ("判断草稿中的字段和筛选能否完整回答原问题。查看一份记录清单或动作明细时填 can_list=true。"
                     "negated 支持排除条件。要求分组、核实事实或返回多份结果时填 false。只输出 can_list。"),
        }
        review_reply = complete_json([
            *messages, {"role": "assistant", "content": draft.model_dump_json()},
            {"role": "user", "content": json.dumps(review, ensure_ascii=False)},
        ], _object({"can_list": {"type": "boolean"}}), max_tokens=24)
        try:
            decision = (_ListReview.model_validate_json(review_reply) if isinstance(review_reply, str)
                        else _ListReview.model_validate(review_reply))
        except ValidationError:
            return None
        if not decision.can_list:
            return None
        draft = draft.model_copy(update={"mode": "list"})
    if draft.mode == "search":
        return "search"
    scope = views.get(draft.view)
    if draft.mode == "unsupported" or scope is None or any(index not in dates for index in draft.dates):
        return None
    selected_dates = list(dates) if len(dates) == 1 else draft.dates
    if dates and not selected_dates:
        return None
    windows = tuple(dict.fromkeys((dates[i].start, dates[i].end) for i in selected_dates))
    choices = {name: spec for name, spec in fields.items() if (spec.domain, spec.kind) == scope}
    date_quotes = set(payload["dates"].values())
    selected_quotes = {payload["dates"][i] for i in selected_dates}
    filters = []
    filter_quotes = []
    for condition in draft.filters:
        quote = condition.quote.strip()
        if quote in date_quotes:
            if condition.negated or quote not in selected_quotes:
                return None
            continue
        bound = bind_field_condition(condition, choices, quote, negated=condition.negated)
        if not quote or quote not in question or bound is None:
            return None
        filters.append(bound)
        filter_quotes.append(quote)
    if draft.mode == "list":
        if any(draft.measure.model_dump().values()):
            return None
        return StructuredQuery("list", *scope, windows, draft.order, tuple(filters))
    measure = choices.get(draft.measure.field)
    member, quote = draft.measure.member, draft.measure.quote.strip()
    if (measure is None or not measure.sum_unit or not quote or draft.order != "all" or draft.measure.grouping.strip()
            or (measure.members and member not in measure.members) or (not measure.members and member)):
        return None
    if not any(all(condition in question[:span.start()] or condition in question[span.end():]
                   for condition in filter_quotes) for span in re.finditer(re.escape(quote), question)):
        return None
    # Check the requested arithmetic independently of the field binding. The
    # schema can express an unsupported operation without losing its meaning.
    operations = ["sum", "average", "grouped", "other"]
    review = {
        "question": question, "subject": quote,
        "aggregation": ("只复核原问题所求的数值运算。把范围内的值合成一个总数为 sum，求平均为 average，"
                        "按时间或类别分别给结果为 grouped，其余为 other。quote 抄原问题中说明运算口径的完整片段。"),
    }
    response = complete_json([
        *messages, {"role": "assistant", "content": "已定位统计对象。"},
        {"role": "user", "content": json.dumps(review, ensure_ascii=False)},
    ], _object({"operation": {"enum": operations}, "quote": {"type": "string"}}), max_tokens=64)
    try:
        decision = (_AggregationReview.model_validate_json(response) if isinstance(response, str)
                    else _AggregationReview.model_validate(response))
    except ValidationError:
        return None
    if decision.operation != "sum" or not decision.quote.strip() or decision.quote.strip() not in question:
        return None
    return StructuredQuery("sum", *scope, windows, "all", tuple(filters), measure, member, quote)


def query_structured_records(
    index: SQLiteReadIndex, plan: StructuredQuery, selection: dict[str, Any], privacy: PrivacyLevel,
    limit: int, serialize: Callable[[EventRecord], tuple[dict[str, Any], int]], *,
    scan_limit: int, project_record: Callable | None = None, count_redactions: bool = False, trace: dict | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Use the same selection, evidence budget and arithmetic for HTTP and MCP."""
    scan = bool(plan.filters) or (plan.order == "all" and plan.measure is not None)
    paged = not scan and plan.measure is None and (plan.order == "all" or plan.take > limit)
    read_limit = limit if plan.order == "all" else min(limit, plan.take)
    if scan:
        read_limit = scan_limit
    elif plan.measure is not None:
        # Ordered totals need all requested operands, even when returning a one-row preview.
        if plan.take > scan_limit:
            return {"operation": "unresolved", "reason": "range_too_large"}, [], 0
        read_limit = plan.take
    count_blocked = count_redactions and privacy > PrivacyLevel.L0_LOCAL_ONLY and not plan.summary_contains
    events, available, _ = index.query_records(
        **selection, max_privacy_level=privacy, limit=read_limit, count_total=scan or paged or count_blocked,
    )
    if trace is not None:
        trace["reads"] = [len(events)]
        if scan or paged:
            trace["available"] = available
    if scan and available > read_limit:
        return {"operation": "unresolved", "reason": "range_too_large"}, [], 0
    if plan.measure and plan.order != "all" and plan.take > 1 and len(events) < plan.take:
        return {"operation": "unresolved", "reason": "insufficient_records", "matched_records": len(events)}, [], 0
    answer, results, redacted = execute_structured_query(
        plan, (serialize(event) for event in events), limit, project_record=project_record,
    )
    if paged:
        answer["matched_records"] = available if plan.order == "all" else min(plan.take, max(0, available - plan.offset))
    if plan.mode == "count":
        answer.update(value=available, unit="条")
    if count_blocked:
        _, total, _ = index.query_records(**selection, limit=0)
        redacted += total - available
    return answer, results, redacted


def execute_structured_query(
    plan: StructuredQuery, records: Iterable[tuple[dict[str, Any], int]], limit: int,
    *, project_record: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    filters = list(plan.filters)
    if any(query.negated and query.op == "contains" for query in filters):
        records = list(records)
        visible = [row for row, _ in records]
        for index, query in enumerate(filters):
            bound = ground_exclusion(query, visible)
            if bound is None:
                return {"operation": "unresolved", "reason": "ambiguous_filter"}, [], 0
            filters[index] = bound

    results = []
    contributors = []
    count = total = redacted_total = unverified = 0
    for obj, redacted in records:
        matches = [field_matches(query, read_field_observation(query.field, obj, query.member)) for query in filters]
        if False in matches:
            continue
        if None in matches:
            unverified += 1
            continue
        if plan.measure is not None:
            observed = read_field_observation(plan.measure, obj, plan.member)
            if observed is None or type(observed.value) is not int:
                presence = (read_field_observation(plan.measure, obj, plan.member, observe=plan.measure.sum_presence)
                            if plan.measure.sum_presence is not None else None)
                if presence is None or presence.value is not False:
                    unverified += 1
                continue
            total += observed.value
            obj["measure"] = {"value": observed.value, "pointers": observed.pointers}
            contributors.append({"event_id": obj["event_id"], "entity_id": obj["entity_id"], **obj["measure"]})
        count += 1
        if len(results) < limit:
            if project_record is not None and (plan.measure is None or plan.view):
                obj.update(project_record(obj))
            results.append(obj)
            redacted_total += redacted
        if plan.order != "all" and count >= plan.take:
            break

    if unverified and (plan.measure is not None or plan.order != "all"):
        return {"operation": "unresolved", "reason": "missing_evidence", "unverified_records": unverified}, [], 0
    structured = {"operation": plan.mode, "matched_records": count, "unverified_records": unverified,
                  "filters": [{"field": query.field_name, "op": query.op, "value": query.value,
                               "member": query.member, "negated": query.negated} for query in filters]}
    if plan.measure is not None:
        structured.update(value=total if count else None, unit=plan.measure.sum_unit,
                          label=plan.measure_label, contributors=contributors)
    return structured, results, redacted_total
