"""Unified small-model query planner and deterministic executor for structured data & reports."""

from __future__ import annotations

import json
import re
from calendar import monthrange
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from decimal import Decimal
from functools import partial
from math import isfinite
from operator import eq, ge, gt, le, lt, ne
from typing import Any, Literal
from unicodedata import normalize
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from continuum.api.aggregation import AggregateRequest, Metric, PeerFilter, Ratio, aggregate
from continuum.domain.models import AppClientRecord, EventRecord, PrivacyLevel, RecordRole
from continuum.domain.table_schema import EvidenceState, RegisteredTable
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar
from continuum.retrieval.intent_reader import _object
from continuum.retrieval.relations import GroupSelectionError, Link

FilterOp = Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "exists"]
MetricOp = Literal["count", "sum", "avg", "min", "max"]
HavingOp = Literal["gt", "gte", "eq", "lt", "lte"]
PeerOp = Literal["", "gt", "lt", "gte", "lte"]
PlanMode = Literal["list", "count", "sum", "days", "report", "search", "clarify", "unsupported"]

_CMP_OPS = {"eq": eq, "ne": ne, "gt": gt, "gte": ge, "lt": lt, "lte": le}
_WHERE_OPS = {"eq": "eq", "ne": "ne", "gt": "gt", "gte": "gte", "lt": "lt", "lte": "lte"}


class FilterDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    op: FilterOp
    value: str | int | float | bool | None = None
    negated: bool = False


class DayOperandDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: str
    order: Literal["latest", "earliest"] = "latest"
    offset: int = Field(default=0, ge=0, le=50)
    dates: list[int] = Field(default_factory=list, max_length=12)
    summary_contains: str = ""


class ReportMetricDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    table: str
    op: MetricOp
    field: str = ""
    where: list[FilterDraft] = Field(default_factory=list, max_length=6)


class ReportRatioDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    numerator: str
    denominator: str
    factor: float = 1.0


class HavingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    op: HavingOp
    value: int | float


class PeerFilterDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statistic: Literal["", "median", "mean"] = ""
    metric: str = ""
    op: PeerOp = ""


class ReportDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group_by: str
    metrics: list[ReportMetricDraft] = Field(default_factory=list, max_length=6)
    ratios: list[ReportRatioDraft] = Field(default_factory=list, max_length=4)
    sort_by: str = ""
    sort_order: Literal["", "desc", "asc"] = ""
    limit: int = Field(default=0, ge=0, le=50)
    having: list[HavingDraft] = Field(default_factory=list, max_length=4)
    peer_filter: PeerFilterDraft = Field(default_factory=PeerFilterDraft)
    include_groups: list[str] = Field(default_factory=list, max_length=20)
    exclude_groups: list[str] = Field(default_factory=list, max_length=20)
    compare: Literal["", "previous_period", "year_over_year"] = ""


class UnifiedPlanDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: PlanMode
    table: str = ""
    dates: list[int] = Field(default_factory=list, max_length=12)
    order: Literal["all", "latest", "earliest"] = "all"
    take: int = Field(default=1, ge=0, le=50)
    offset: int = Field(default=0, ge=0, le=50)
    evidence: Literal["", "planned", "completed", "cancelled"] = ""
    summary_contains: str = ""
    filters: list[FilterDraft] = Field(default_factory=list, max_length=6)
    measure: str = ""
    operands: list[DayOperandDraft] = Field(default_factory=list, max_length=2)
    report: ReportDraft | None = None
    topic: str = ""
    clarification: str = ""


def _infer_fk_targets(tid: str, tbl: RegisteredTable, tables: Mapping[str, RegisteredTable]) -> dict[str, list[str]]:
    """Generic foreign-key inference between registered tables (explicit references + field-name stems)."""
    out: dict[str, list[str]] = {}
    for fname, target in tbl.definition.references.items():
        dst = target if "/" in target else f"{tbl.domain}/{target}"
        if dst in tables:
            out.setdefault(fname, []).append(dst)
    props = tbl.definition.data_schema.get("properties", {})
    for fname, prop in props.items():
        if fname in tbl.definition.references:
            continue
        if not isinstance(prop, dict) or prop.get("type") not in ("string", "integer"):
            continue
        low = fname.lower()
        for dst_id, dst_tbl in tables.items():
            if dst_id == tid:
                continue
            stems = {dst_tbl.domain.lower(), dst_tbl.kind.lower()}
            stems |= {s[:-1] for s in list(stems) if s.endswith("s") and len(s) > 2}
            if any(
                low == s or low.startswith(s + "_")
                for s in stems if s not in ("entry", "record", "item")
            ):
                out.setdefault(fname, []).append(dst_id)
    return out


@dataclass(frozen=True)
class TableCatalog:
    """Authorized installed table catalog exposed to the unified planner."""

    tables: dict[str, RegisteredTable]
    stats: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        has_stats = bool(self.stats)
        for tid, table in sorted(self.tables.items()):
            defn = table.definition
            props = defn.data_schema.get("properties", {})
            fk_targets = _infer_fk_targets(tid, table, self.tables)
            fields: dict[str, dict[str, Any]] = {}
            for fname, prop in props.items():
                if not isinstance(prop, dict):
                    continue
                entry: dict[str, Any] = {"type": prop.get("type")}
                if prop.get("title"):
                    entry["title"] = prop["title"]
                if "enum" in prop and isinstance(prop["enum"], list):
                    entry["enum"] = prop["enum"][:20]
                if fname in defn.search_fields:
                    sf = defn.search_fields[fname]
                    entry["desc"] = sf.description
                    if sf.sum_unit:
                        entry["unit"] = sf.sum_unit
                    if sf.single_record:
                        entry["single_record"] = True
                elif isinstance(prop.get("description"), str) and prop["description"].strip():
                    entry["desc"] = prop["description"].strip()[:160]
                if fname in fk_targets:
                    entry["ref"] = fk_targets[fname][0] if len(fk_targets[fname]) == 1 else fk_targets[fname]
                fields[fname] = entry
            item: dict[str, Any] = {"title": table_label(table), "fields": fields}
            table_desc = (defn.description or str(defn.data_schema.get("description") or "")).strip()
            if table_desc:
                item["desc"] = table_desc[:240]
            if defn.search_aliases:
                item["aliases"] = list(defn.search_aliases)
            st = self.stats.get(tid) if has_stats else None
            if defn.search_role is not None:
                item["role"] = defn.search_role.value
            elif st and st.get("role"):
                item["role"] = str(st["role"])
            if has_stats:
                rec_count = int(st.get("count", 0)) if st else 0
                item["records"] = rec_count
                if rec_count > 0 and not table_desc and not defn.search_aliases and st and st.get("samples"):
                    item["samples"] = [str(s) for s in st["samples"][:2]]
            if defn.search_summary_terms:
                item["topics"] = list(defn.search_summary_terms)
            if defn.search_summary_aspects:
                item["aspects"] = list(defn.search_summary_aspects)
            if defn.search_evidence:
                item["states"] = sorted(defn.search_evidence)
            out[tid] = item
        return out


def build_table_catalog(
    tables: Iterable[RegisteredTable],
    stats: Mapping[str, Mapping[str, Any]] | None = None,
) -> TableCatalog:
    return TableCatalog({f"{t.domain}/{t.kind}": t for t in tables}, stats=dict(stats) if stats else {})


def table_label(table: RegisteredTable) -> str:
    defn = table.definition
    return (
        defn.data_schema.get("title")
        or (defn.search_aliases[0] if defn.search_aliases else "")
        or table.kind
    )


_SYSTEM_PROMPT = """你是 Continuum 个人结构化档案的统一查询规划器。只输出严格符合 JSON Schema 的查询计划，绝不编造数据或计算结果。

根据提供的 tables（已授权的表目录）、dates（从原问题解析出的日期编号）和 question，选择最合适的 mode：
- list：查看或筛选单张表的记录。order 可选 all/latest/earliest；如“最近两次”填 order=latest, take=2, offset=0；“上上次/倒数第二次”填 order=latest, take=1, offset=1；“第一次”填 order=earliest, take=1, offset=0。
- count：统计单张表符合条件的总条数（不分组）。
- sum：对单张表某个数值字段求和（field 填入 measure）。若问单条记录的指标（如“上次花了多少分钟”），配合 order=latest, take=1, offset=0。
- days：计算日期间隔天数。必须在 operands 里填 1 项（该条记录距今天数）或 2 项（两条记录相隔天数，可跨表）；非 days 模式 operands 填 []。
- report：按分组维度做跨表或单表统计、排名、比例、均值/中位数筛选、汇总阈值筛选或同比环比。凡是问“哪一种/哪一类/哪个最多或最少”（需要按某字段分组再排名）必须用 report（配合 sort_order 和 limit=1），不要用 count/list。group_by 必须从合法表名或“表名/字段名”中选择；metrics 列指标，每个指标含 name、table、op(count/sum/avg/min/max)、field（count 时留空）和 where。执行引擎会自动沿字段 ref 关联链（包括多跳间接关联，如 A→B→C）把各指标表汇总到 group_by 维度，只要存在 ref 路径即可放心选用该指标表。
- search：普通关键词/语义找资料、非结构化回忆，把核心主题写入 topic。
- clarify：有多个表或字段都匹配、或问题没说清查哪张表/哪个指标（例如只问“某月总共是多少”而目录里有多张可统计的表）时，必须选 clarify 在 clarification 里简短反问，不要替用户乱猜。
- unsupported：当前目录和能力确实无法准确回答时选用。

约束：
1. table、field、group_by 只能从 tables 目录中精确选用，严禁臆造字段名或占位符（如 date、__GROUP__）。
2. 时间范围只能通过顶层 dates 填入给定日期编号（如 [1]），绝对不要在 filters 或 where 里写日期条件！未限定时间填 []。
3. 若表存在方向/状态/类型等枚举字段，且问题明确限定了其中某一种取值，必须在 filters 或 where 中写出该枚举条件。
4. filters/where 中排除条件设 negated=true；op 仅用 eq/ne/gt/gte/lt/lte/contains/exists。
5. 若字段标记 single_record=true，不可跨多条记录求和。
6. 问环比/同比时，在 report.compare 填 previous_period 或 year_over_year，不要自己拆成两个指标！
7. 问高于/低于中位数或均值时，填 report.peer_filter（如 {"statistic":"median","metric":"指标名","op":"gt"}），不要自己建 avg 指标！
8. 问分组汇总值超过/低于某个具体数值阈值时，必须在 report.having 中填入条件（如 [{"metric":"总量","op":"gt","value":200}]），不要只排序不筛选！

结构示例（字段与表名均仅为占位示范，实际必须严格从输入 tables 中选取）：
- 排除筛选求和：{"mode":"sum","table":"a/t1","dates":[1],"order":"all","take":0,"offset":0,"filters":[{"field":"tag","op":"eq","value":"X","negated":true},{"field":"status","op":"eq","value":"ok","negated":false}],"measure":"val","operands":[]}
- 分组报表+环比：{"mode":"report","table":"","dates":[1],"order":"all","take":0,"offset":0,"filters":[],"measure":"","operands":[],"report":{"group_by":"b/t2","metrics":[{"name":"总量","table":"a/t1","op":"sum","field":"val","where":[{"field":"status","op":"eq","value":"ok","negated":false}]}],"sort_by":"总量","sort_order":"desc","limit":0,"having":[],"peer_filter":{"statistic":"","metric":"","op":""},"compare":"previous_period"}}
- 标量分组+中位数筛选：{"mode":"report","table":"","dates":[1],"order":"all","take":0,"offset":0,"filters":[],"measure":"","operands":[],"report":{"group_by":"a/t1/tag","metrics":[{"name":"总量","table":"a/t1","op":"sum","field":"val","where":[{"field":"status","op":"eq","value":"ok","negated":false}]}],"sort_by":"总量","sort_order":"desc","limit":0,"having":[],"peer_filter":{"statistic":"median","metric":"总量","op":"gt"},"compare":""}}"""


def _opt_object(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def _plan_json_schema(table_summary: Mapping[str, Mapping[str, Any]], date_ids: list[int]) -> dict[str, Any]:
    table_ids = list(table_summary)
    table_enum = ["", *table_ids]
    all_fields = sorted({
        fname for info in table_summary.values() for fname in info.get("fields", {})
    })
    field_schema: dict[str, Any] = {"enum": ["", *all_fields]} if all_fields else {"type": "string"}
    nonempty_field_schema: dict[str, Any] = {"enum": all_fields} if all_fields else {"type": "string"}
    group_by_options = [
        "",
        *table_ids,
        *(
            f"{tid}/{fname}"
            for tid, info in table_summary.items()
            for fname in info.get("fields", {})
        ),
    ]
    group_by_schema: dict[str, Any] = {"enum": group_by_options} if table_ids else {"type": "string"}
    date_item = {"enum": date_ids} if date_ids else {"type": "integer"}
    filter_schema = _opt_object({
        "field": nonempty_field_schema,
        "op": {"enum": ["eq", "ne", "gt", "gte", "lt", "lte", "contains", "exists"]},
        "value": {"type": ["string", "number", "boolean", "null"]},
        "negated": {"type": "boolean"},
    }, ["field", "op", "value", "negated"])
    operand_schema = _opt_object({
        "table": {"enum": table_ids or [""]},
        "order": {"enum": ["latest", "earliest"]},
        "offset": {"type": "integer"},
        "dates": {"type": "array", "items": date_item, "maxItems": len(date_ids)},
        "summary_contains": {"type": "string"},
    }, ["table", "order", "offset", "dates"])
    metric_schema = _opt_object({
        "name": {"type": "string"},
        "table": {"enum": table_ids or [""]},
        "op": {"enum": ["count", "sum", "avg", "min", "max"]},
        "field": field_schema,
        "where": {"type": "array", "items": filter_schema, "maxItems": 6},
    }, ["name", "table", "op", "field", "where"])
    ratio_schema = _opt_object({
        "name": {"type": "string"},
        "numerator": {"type": "string"},
        "denominator": {"type": "string"},
        "factor": {"type": "number"},
    }, ["name", "numerator", "denominator"])
    having_schema = _opt_object({
        "metric": {"type": "string"},
        "op": {"enum": ["gt", "gte", "eq", "lt", "lte"]},
        "value": {"type": "number"},
    }, ["metric", "op", "value"])
    peer_schema = _opt_object({
        "statistic": {"enum": ["", "median", "mean"]},
        "metric": {"type": "string"},
        "op": {"enum": ["", "gt", "lt", "gte", "lte"]},
    }, ["statistic", "metric", "op"])
    report_schema = _opt_object({
        "group_by": group_by_schema,
        "metrics": {"type": "array", "items": metric_schema, "maxItems": 6},
        "ratios": {"type": "array", "items": ratio_schema, "maxItems": 4},
        "sort_by": {"type": "string"},
        "sort_order": {"enum": ["", "desc", "asc"]},
        "limit": {"type": "integer"},
        "having": {"type": "array", "items": having_schema, "maxItems": 4},
        "peer_filter": peer_schema,
        "include_groups": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "exclude_groups": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "compare": {"enum": ["", "previous_period", "year_over_year"]},
    }, ["group_by", "metrics", "sort_by", "sort_order", "limit", "having", "peer_filter", "compare"])
    return _opt_object({
        "mode": {"enum": ["list", "count", "sum", "days", "report", "search", "clarify", "unsupported"]},
        "table": {"enum": table_enum},
        "dates": {"type": "array", "items": date_item, "maxItems": len(date_ids)},
        "order": {"enum": ["all", "latest", "earliest"]},
        "take": {"type": "integer"},
        "offset": {"type": "integer"},
        "evidence": {"enum": ["", "planned", "completed", "cancelled"]},
        "summary_contains": {"type": "string"},
        "filters": {"type": "array", "items": filter_schema, "maxItems": 6},
        "measure": field_schema,
        "operands": {"type": "array", "items": operand_schema, "maxItems": 2},
        "report": {"anyOf": [report_schema, {"type": "null"}]},
        "topic": {"type": "string"},
        "clarification": {"type": "string"},
    }, ["mode", "table", "dates", "order", "take", "offset", "filters", "measure", "operands"])


def prewarm_messages(catalog: TableCatalog) -> list[dict[str, str]]:
    """Build a canonical prefix prompt so llama-server warms _SYSTEM_PROMPT + catalog into KV cache."""
    payload = {
        "tables": catalog.summary(),
        "dates": {},
        "question": "",
    }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
    ]


def plan_unified_query(
    question: str,
    catalog: TableCatalog,
    zone: ZoneInfo,
    complete_json: Callable[..., str | dict[str, Any] | None],
    *,
    now: datetime | None = None,
) -> tuple[UnifiedPlanDraft, dict[int, tuple[datetime | None, datetime | None, str]]] | None:
    """Invoke the small model once to compile a natural-language question into a UnifiedPlanDraft."""
    current = now.astimezone(zone) if now else datetime.now(zone)
    mentions = calendar_mentions(question, partial(resolve_calendar, zone=zone, now=current))[:12]
    date_map = {
        i: (m.start, m.end, question[m.offset:m.end_offset])
        for i, m in enumerate(mentions, 1)
    }
    table_summary = catalog.summary()
    schema = _plan_json_schema(table_summary, list(date_map))
    payload = {
        "tables": table_summary,
        "dates": {str(i): expr for i, (_, _, expr) in date_map.items()},
        "question": question,
    }
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
    ]
    raw = complete_json(messages, schema, max_tokens=480)
    if raw is None:
        return None
    try:
        draft = (
            UnifiedPlanDraft.model_validate_json(raw)
            if isinstance(raw, str)
            else UnifiedPlanDraft.model_validate(raw)
        )
    except ValidationError:
        return None
    return draft, date_map


# ---------------- Deterministic Execution ----------------


def _norm_str(value: str) -> str:
    return "".join(normalize("NFKC", value).casefold().split())


def _merge_windows(
    selected_ids: list[int],
    date_map: Mapping[int, tuple[datetime | None, datetime | None, str]],
    bounds: tuple[datetime | None, datetime | None],
) -> tuple[list[tuple[datetime | None, datetime | None]], bool]:
    """Intersect model-selected calendar windows with caller request bounds."""
    if any(i not in date_map for i in selected_ids):
        return [], False
    start_at, end_at = bounds
    raw_windows = [(date_map[i][0], date_map[i][1]) for i in selected_ids] if selected_ids else [(None, None)]
    merged: list[tuple[datetime | None, datetime | None]] = []
    for lo, hi in raw_windows:
        eff_lo = max((b for b in (lo, start_at) if b is not None), default=None)
        eff_hi = min((b for b in (hi, end_at) if b is not None), default=None)
        if eff_lo is None or eff_hi is None or eff_lo <= eff_hi:
            merged.append((eff_lo, eff_hi))
    return merged, True


def _record_payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return row.get("data", row.get("payload", {}))


def _pointer_prefix(row: Mapping[str, Any]) -> str:
    return "/data/" if "data" in row else "/payload/"


def _eval_filter(filt: FilterDraft, row: Mapping[str, Any]) -> bool | None:
    if filt.field in ("$summary", "summary"):
        val: Any = row.get("summary", row.get("text_summary", ""))
    else:
        val = _record_payload(row).get(filt.field)
    if filt.op == "exists":
        result = val is not None and (not isinstance(val, str) or bool(val.strip())) and val is not False
    elif val is None:
        return None
    elif filt.op == "contains":
        if not isinstance(val, str) or not isinstance(filt.value, str):
            return None
        result = _norm_str(filt.value) in _norm_str(val)
    elif filt.op in ("eq", "ne"):
        if isinstance(val, str) and isinstance(filt.value, str):
            result = _CMP_OPS[filt.op](_norm_str(val), _norm_str(filt.value))
        elif type(val) is bool or type(filt.value) is bool:
            if type(val) is not type(filt.value):
                return None
            result = _CMP_OPS[filt.op](val, filt.value)
        elif isinstance(val, (int, float)) and isinstance(filt.value, (int, float)):
            result = _CMP_OPS[filt.op](val, filt.value)
        else:
            return None
    else:
        if type(val) not in (int, float) or type(filt.value) not in (int, float):
            return None
        result = _CMP_OPS[filt.op](val, filt.value)
    return (not result) if filt.negated else result


def _validate_filters(filters: list[FilterDraft], table: RegisteredTable) -> bool:
    props = table.definition.data_schema.get("properties", {})
    for filt in filters:
        if filt.field not in props and filt.field not in ("$summary", "summary"):
            return False
    return True


def _entity_label_field(table: RegisteredTable) -> str | None:
    props = table.definition.data_schema.get("properties", {})
    for preferred in ("name", "title", "label"):
        if isinstance(props.get(preferred), dict) and props[preferred].get("type") == "string":
            return preferred
    for fname, prop in props.items():
        if isinstance(prop, dict) and prop.get("type") == "string":
            return fname
    return None


def _target_match_fields(target: RegisteredTable) -> tuple[str, ...]:
    props = target.definition.data_schema.get("properties", {})
    fields = ["$id"]
    for key in ("code", "name", "title", "label", "aliases"):
        if key in props and key not in fields:
            fields.append(key)
    return tuple(fields)


def _find_link_chain(
    source_id: str, target_id: str, catalog: TableCatalog
) -> tuple[str, list[Link]] | None:
    """Resolve (group_by_field, links) from source table to target entity table via declared references or keys."""
    if source_id == target_id:
        return "$id", []
    tables = catalog.tables
    if source_id not in tables or target_id not in tables:
        return None

    # Build directed adjacency: table_id -> list[(src_field, dst_table_id, Link)]
    adj: dict[str, list[tuple[str, str, Link]]] = {tid: [] for tid in tables}
    for tid, tbl in tables.items():
        fk_map = _infer_fk_targets(tid, tbl, tables)
        for field_name, targets in fk_map.items():
            is_explicit = field_name in tbl.definition.references
            for dst in targets:
                dst_tbl = tables[dst]
                match_fields = ("$id",) if is_explicit else _target_match_fields(dst_tbl)
                adj[tid].append((
                    field_name, dst,
                    Link(domain=dst_tbl.domain, kind=dst_tbl.kind, match=match_fields, value="$id"),
                ))

    # BFS shortest path from source_id to target_id (max depth 3)
    queue: deque[tuple[str, str | None, list[Link]]] = deque([(source_id, None, [])])
    visited = {source_id}
    while queue:
        cur, first_field, path = queue.popleft()
        if len(path) >= 3:
            continue
        for field_name, dst, link in adj.get(cur, ()):
            start_field = first_field or field_name
            next_path = [*path, link]
            if dst == target_id:
                # Set intermediate links to forward the next hop's key if multi-hop
                return start_field, next_path
            if dst not in visited:
                visited.add(dst)
                # For intermediate hop, we need the outgoing field to target; defer link.value when extending
                for next_field, next_dst, next_link in adj.get(dst, ()):
                    if next_dst == target_id:
                        hop = link.model_copy(update={"value": next_field})
                        return start_field, [*path, hop, next_link]
                queue.append((dst, start_field, next_path))
    return None


def _shift_window(
    start: datetime, end: datetime, mode: Literal["previous_period", "year_over_year"], zone: ZoneInfo
) -> tuple[datetime, datetime]:
    s_loc, e_loc = start.astimezone(zone), end.astimezone(zone)
    if mode == "year_over_year":
        def shift_year(dt: datetime) -> datetime:
            y = dt.year - 1
            d = min(dt.day, monthrange(y, dt.month)[1])
            return dt.replace(year=y, day=d)

        return shift_year(s_loc), shift_year(e_loc)
    # Check full calendar month
    if (s_loc.year, s_loc.month) == (e_loc.year, e_loc.month) and s_loc.day == 1 and e_loc.day == monthrange(e_loc.year, e_loc.month)[1]:
        py, pm = (s_loc.year - 1, 12) if s_loc.month == 1 else (s_loc.year, s_loc.month - 1)
        last_day = monthrange(py, pm)[1]
        return (
            datetime(py, pm, 1, 0, 0, 0, tzinfo=zone),
            datetime(py, pm, last_day, 23, 59, 59, 999999, tzinfo=zone),
        )
    span = e_loc - s_loc + timedelta(microseconds=1)
    return s_loc - span, s_loc - timedelta(microseconds=1)


def _build_metric_where(filters: list[FilterDraft]) -> dict[str, Any] | None:
    where: dict[str, Any] = {}
    for filt in filters:
        if filt.op == "exists":
            want = True if filt.value is None else bool(filt.value)
            if filt.negated:
                want = not want
            existing = where.get(filt.field)
            if isinstance(existing, dict):
                existing["exists"] = want
            else:
                where[filt.field] = {"exists": want}
            continue
        if filt.op == "contains":
            if filt.negated:
                return None
            existing = where.get(filt.field)
            if isinstance(existing, dict):
                existing["contains"] = filt.value
            else:
                where[filt.field] = {"contains": filt.value}
            continue
        op_key = _WHERE_OPS[filt.op]
        if filt.negated:
            inv = {"eq": "ne", "ne": "eq", "gt": "lte", "gte": "lt", "lt": "gte", "lte": "gt"}
            op_key = inv[op_key]
        if op_key == "eq" and filt.field not in where:
            where[filt.field] = filt.value
        else:
            existing = where.get(filt.field)
            if isinstance(existing, dict):
                existing[op_key] = filt.value
            elif filt.field in where:
                where[filt.field] = {"eq": existing, op_key: filt.value}
            else:
                where[filt.field] = {op_key: filt.value}
    return where


def _execute_report(
    draft: UnifiedPlanDraft,
    catalog: TableCatalog,
    date_map: Mapping[int, tuple[datetime | None, datetime | None, str]],
    index: SQLiteReadIndex,
    client: AppClientRecord,
    serialize: Callable[[EventRecord, AppClientRecord], tuple[dict[str, Any], int]],
    zone: ZoneInfo,
    bounds: tuple[datetime | None, datetime | None],
    version: int,
    question: str,
) -> tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]], int]:
    rep = draft.report
    base_plan: dict[str, Any] = {"topic": question, "timezone": zone.key, "intent_source": "model"}
    if rep is None or not rep.metrics or not rep.group_by:
        return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0

    windows, ok = _merge_windows(draft.dates, date_map, bounds)
    if not ok or len(windows) > 1:
        return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions"}, [], 0
    win_start, win_end = windows[0] if windows else (None, None)
    if win_start or win_end:
        base_plan["date_windows"] = [{
            "start": win_start.isoformat() if win_start else None,
            "end": win_end.isoformat() if win_end else None,
        }]

    group_target = rep.group_by
    is_entity_group = group_target in catalog.tables
    scalar_group_table: str | None = None
    scalar_group_field: str | None = None
    if not is_entity_group:
        parts = group_target.split("/")
        if len(parts) == 3 and f"{parts[0]}/{parts[1]}" in catalog.tables:
            scalar_group_table = f"{parts[0]}/{parts[1]}"
            scalar_group_field = parts[2]
            src_tbl = catalog.tables[scalar_group_table]
            if scalar_group_field not in src_tbl.definition.data_schema.get("properties", {}):
                return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
            # If the grouped field is itself a unique foreign key to an entity table,
            # promote to entity-table grouping so multi-table joins and entity labels work seamlessly.
            fk_targets = _infer_fk_targets(scalar_group_table, src_tbl, catalog.tables).get(scalar_group_field, [])
            if len(fk_targets) == 1 and fk_targets[0] in catalog.tables:
                group_target = fk_targets[0]
                is_entity_group = True
                scalar_group_table = None
                scalar_group_field = None
        else:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0

    metrics: dict[str, Metric] = {}
    columns: dict[str, dict[str, str]] = {}
    name_to_key: dict[str, str] = {}

    for idx, m in enumerate(rep.metrics):
        if m.table not in catalog.tables:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
        tbl = catalog.tables[m.table]
        props = tbl.definition.data_schema.get("properties", {})
        if m.op == "count":
            field = None
        else:
            if not m.field or m.field not in props:
                return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
            sf = tbl.definition.search_fields.get(m.field)
            if m.op == "sum" and sf and sf.single_record:
                msg = f"{sf.description}是单条记录指标，不能跨多条记录相加。"
                return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions", "message": msg}, [], 0
            field = m.field
        if not _validate_filters(m.where, tbl):
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
        where = _build_metric_where(m.where)
        if where is None:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0

        if is_entity_group:
            resolved = _find_link_chain(m.table, group_target, catalog)
            if resolved is None:
                return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
            group_field, links = resolved
        else:
            if m.table != scalar_group_table:
                return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
            group_field, links = scalar_group_field, []

        key = f"m{idx}"
        name_to_key[m.name] = key
        unit = ""
        if field and field in tbl.definition.search_fields and tbl.definition.search_fields[field].sum_unit:
            unit = tbl.definition.search_fields[field].sum_unit or ""
        elif m.op == "count":
            unit = "条"
        columns[key] = {"title": m.name, "unit": unit}
        metrics[key] = Metric(
            domain=tbl.domain, kind=tbl.kind, op=m.op, field=field,
            group_by=group_field, links=links, where=where,
        )

    ratios: dict[str, Ratio] = {}
    for idx, r in enumerate(rep.ratios):
        num = name_to_key.get(r.numerator)
        den = name_to_key.get(r.denominator)
        if not num or not den or not isfinite(r.factor):
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
        key = f"r{idx}"
        name_to_key[r.name] = key
        columns[key] = {"title": r.name, "unit": "%" if r.factor == 100 else ""}
        ratios[key] = Ratio(numerator=num, denominator=den, factor=r.factor)

    def _resolve_metric_key(ref_name: str) -> str | None:
        if not ref_name:
            return None
        if ref_name in name_to_key:
            return name_to_key[ref_name]
        fuzzy = [k for n, k in name_to_key.items() if ref_name in n or n in ref_name]
        return fuzzy[0] if len(fuzzy) == 1 else None

    having: dict[str, dict[HavingOp, int | float]] = {}
    for h in rep.having:
        mk = _resolve_metric_key(h.metric)
        if not mk:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
        having.setdefault(mk, {})[h.op] = h.value

    relative = None
    if rep.peer_filter.statistic and rep.peer_filter.metric and rep.peer_filter.op:
        mk = _resolve_metric_key(rep.peer_filter.metric)
        if not mk:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0
        relative = PeerFilter(statistic=rep.peer_filter.statistic, conditions={mk: rep.peer_filter.op})

    sort_key = _resolve_metric_key(rep.sort_by) if rep.sort_by else None
    if rep.sort_by and not sort_key:
        return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0

    entity_label = (
        _entity_label_field(catalog.tables[group_target])
        if is_entity_group and all(m.links for m in metrics.values())
        else None
    )
    try:
        agg_req = AggregateRequest(
            metrics=metrics,
            ratios=ratios,
            having=having,
            relative=relative,
            include_groups=rep.include_groups,
            exclude_groups=rep.exclude_groups,
            entity_label=entity_label,
            start=win_start.isoformat() if win_start else None,
            end=win_end.isoformat() if win_end else None,
            timezone=zone.key,
            version=version,
        )
        agg_result = aggregate(index, agg_req, client, serialize)
    except (ValidationError, ValueError, GroupSelectionError) as exc:
        return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions", "message": str(exc)}, [], 0

    all_groups = list(agg_result["groups"])
    total_groups = len(all_groups)
    ranking: dict[str, Any] | None = None
    display_groups = all_groups
    if sort_key:
        descending = (rep.sort_order or "desc") == "desc"
        complete = [g for g in all_groups if not g["metrics"][sort_key].get("reason") and g["metrics"][sort_key]["value"] is not None]
        incomplete = len(all_groups) - len(complete)
        complete.sort(key=lambda g: Decimal(str(g["metrics"][sort_key]["value"])), reverse=descending)
        limit_n = rep.limit or 50
        if len(complete) > limit_n:
            cutoff = Decimal(str(complete[limit_n - 1]["metrics"][sort_key]["value"]))
            display_groups = [
                g for idx, g in enumerate(complete)
                if idx < limit_n or Decimal(str(g["metrics"][sort_key]["value"])) == cutoff
            ]
        else:
            display_groups = complete
        ranking = {"metric": sort_key, "descending": descending, "limit": limit_n, "incomplete": incomplete}
    elif rep.limit:
        display_groups = all_groups[:rep.limit]

    matched_groups = len(display_groups)
    structured: dict[str, Any] = {
        "operation": "report",
        "groups": display_groups,
        "columns": columns,
        "ranking": ranking,
        "total_groups": total_groups,
        "matched_groups": matched_groups,
        "issues": agg_result["issues"],
        "query": agg_req.model_dump(mode="json", exclude_none=True),
        "contributors": [
            {"entity_id": str(g["key"]), "event_id": str(g["key"])}
            for g in display_groups
        ],
    }
    if "benchmark" in agg_result:
        structured["benchmark"] = {
            **agg_result["benchmark"],
            "statistic": rep.peer_filter.statistic,
        }

    # Optional period comparison (same archive version, shifted date window)
    if rep.compare and win_start and win_end:
        prev_start, prev_end = _shift_window(win_start, win_end, rep.compare, zone)
        prev_req = agg_req.model_copy(update={
            "start": prev_start.isoformat(), "end": prev_end.isoformat(),
            "having": {}, "relative": None,
        })
        prev_result = aggregate(index, prev_req, client, serialize)
        prev_by_key = {g["key"]: g["metrics"] for g in prev_result["groups"]}
        mode_label = "同比" if rep.compare == "year_over_year" else "环比"
        structured["comparison"] = {
            "mode": mode_label, "start": prev_start.isoformat(), "end": prev_end.isoformat(),
        }
        for group in structured["groups"]:
            prev_metrics = prev_by_key.get(group["key"], {})
            for mk, cell in group["metrics"].items():
                cur_val = cell.get("value")
                prev_cell = prev_metrics.get(mk, {})
                prev_val = prev_cell.get("value")
                if cell.get("reason") or cur_val is None:
                    cell["change_reason"] = "current_incomplete"
                elif prev_cell.get("reason"):
                    cell["change_reason"] = "previous_incomplete"
                elif prev_val is None:
                    cell["change_reason"] = "no_previous"
                elif prev_val == 0:
                    cell["change_reason"] = "zero_previous"
                else:
                    pct = (Decimal(str(cur_val)) - Decimal(str(prev_val))) * Decimal("100") / Decimal(str(prev_val))
                    cell["change_percent"] = float(round(pct, 2))

    return "report", base_plan, structured, [], 0


def execute_unified_plan(
    draft: UnifiedPlanDraft,
    catalog: TableCatalog,
    date_map: Mapping[int, tuple[datetime | None, datetime | None, str]],
    *,
    question: str,
    index: SQLiteReadIndex,
    client: AppClientRecord | None,
    serialize: Callable[[EventRecord], tuple[dict[str, Any], int]],
    serialize_for_report: Callable[[EventRecord, AppClientRecord], tuple[dict[str, Any], int]] | None,
    zone: ZoneInfo,
    bounds: tuple[datetime | None, datetime | None],
    roles: list[RecordRole],
    privacy: PrivacyLevel,
    evidence: EvidenceState | Literal["any"] | None,
    version: int,
    limit: int,
    scan_limit: int,
    tags: list[str] | None = None,
    count_redactions: bool = False,
    now: datetime | None = None,
    trace: dict[str, Any] | None = None,
    allow_declared_catalog: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any] | None, list[dict[str, Any]], int, list[RecordRole]]:
    """Deterministically validate and execute a UnifiedPlanDraft.

    Returns (mode, search_plan, structured, results, redacted_total, effective_roles).
    Returns mode='search' with structured=None when execution should delegate to fallback search.
    """
    current = now.astimezone(zone) if now else datetime.now(zone)
    base_plan: dict[str, Any] = {
        "topic": question, "timezone": zone.key, "evidence": evidence, "intent_source": "model",
    }

    if draft.mode == "search":
        windows, ok = _merge_windows(draft.dates, date_map, bounds)
        search_plan = {
            **base_plan,
            "topic": draft.topic.strip() or question,
            "date_windows": [{"start": lo.isoformat() if lo else None, "end": hi.isoformat() if hi else None}
                             for lo, hi in windows] if ok and draft.dates else [],
            "planned_evidence": draft.evidence or None,
        }
        return "search", search_plan, None, [], 0, roles

    if draft.mode == "clarify":
        msg = draft.clarification.strip() or "条件还不够明确，请说明要查哪类记录或时间范围。"
        base_plan["table_choices"] = [{"domain": "", "kind": "", "clarification": msg}]
        return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions", "message": msg}, [], 0, roles

    if draft.mode == "unsupported":
        return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles

    if draft.mode == "report":
        if client is None or serialize_for_report is None:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles
        mode, plan, structured, rows, redacted = _execute_report(
            draft, catalog, date_map, index, client, serialize_for_report, zone, bounds, version, question,
        )
        return mode, plan, structured, rows, redacted, roles

    if draft.mode == "days":
        if len(draft.operands) not in (1, 2):
            return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions"}, [], 0, roles
        fetched: list[tuple[RegisteredTable, DayOperandDraft, EventRecord | None, dict[str, Any]]] = []
        blocked = 0
        for op in draft.operands:
            tbl = catalog.tables.get(op.table)
            if tbl is None:
                return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles
            windows, ok = _merge_windows(op.dates, date_map, bounds)
            if not ok:
                return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions"}, [], 0, roles
            if tbl.definition.search_role:
                if tbl.definition.search_role == RecordRole.CATALOG and (RecordRole.CATALOG in roles or allow_declared_catalog):
                    op_roles = [RecordRole.CATALOG]
                else:
                    op_roles = [r for r in roles if r == tbl.definition.search_role]
            else:
                op_roles = roles
            eff_ev = None if evidence == "any" else (evidence or (draft.evidence or None))
            events, _, _ = index.query_records(
                domains=[tbl.domain], event_type=tbl.kind, roles=op_roles,
                time_windows=tuple(windows) if windows else None,
                summary_contains=op.summary_contains.strip() or None,
                evidence=eff_ev, tags=tags, archive_version=version, max_privacy_level=privacy,
                sort="occurred_at" if op.order == "earliest" else "-occurred_at",
                offset=op.offset, limit=1, count_total=False,
            )
            if count_redactions and privacy > PrivacyLevel.L0_LOCAL_ONLY:
                _, total_all, _ = index.query_records(
                    domains=[tbl.domain], event_type=tbl.kind, roles=op_roles,
                    time_windows=tuple(windows) if windows else None,
                    evidence=eff_ev, tags=tags, archive_version=version, limit=0,
                )
                _, vis_all, _ = index.query_records(
                    domains=[tbl.domain], event_type=tbl.kind, roles=op_roles,
                    time_windows=tuple(windows) if windows else None,
                    evidence=eff_ev, tags=tags, archive_version=version, max_privacy_level=privacy, limit=0,
                )
                blocked += max(0, total_all - vis_all)
            op_plan = {
                "table_label": table_label(tbl), "domain": tbl.domain, "kind": tbl.kind,
                "order": op.order, "take": 1, "offset": op.offset,
                **({"summary_contains": op.summary_contains} if op.summary_contains else {}),
            }
            fetched.append((tbl, op, events[0] if events else None, op_plan))

        search_plan = {**base_plan, **fetched[0][3]}
        if len(fetched) == 1:
            search_plan["as_of"] = current.date().isoformat()
        else:
            search_plan["compare_with"] = fetched[1][3]

        matched_events = [ev for _, _, ev, _ in fetched if ev is not None]
        if len(matched_events) < len(fetched):
            return (
                "structured", search_plan,
                {"operation": "days", "value": None, "reason": "insufficient_records", "matched_records": len(matched_events)},
                [], blocked, roles,
            )
        if any(ev.time_precision.value == "month" for ev in matched_events):
            return (
                "structured", search_plan,
                {"operation": "days", "value": None, "reason": "imprecise_date", "matched_records": len(matched_events)},
                [], blocked, roles,
            )

        dates_local = [ev.event_time_start.astimezone(zone).date() for ev in matched_events]
        if len(dates_local) == 1:
            days_val = abs((current.date() - dates_local[0]).days)
            start_iso, end_iso = dates_local[0].isoformat(), current.date().isoformat()
        else:
            days_val = abs((dates_local[1] - dates_local[0]).days)
            start_iso, end_iso = dates_local[0].isoformat(), dates_local[1].isoformat()

        results: list[dict[str, Any]] = []
        contributors: list[dict[str, Any]] = []
        redacted_fields = 0
        for ev, d_loc in zip(matched_events, dates_local):
            row, r_cnt = serialize(ev)
            contributors.append({
                "event_id": row["event_id"], "entity_id": row["entity_id"], "date": d_loc.isoformat(),
            })
            if len(results) < limit:
                results.append(row)
                redacted_fields += r_cnt

        structured = {
            "operation": "days", "value": days_val, "unit": "自然日",
            "start": start_iso, "end": end_iso,
            "matched_records": len(matched_events), "contributors": contributors,
        }
        return "structured", search_plan, structured, results, blocked + redacted_fields, roles

    # ---- Single-table, whole-domain, or whole-archive modes: list / count / sum ----
    tbl = catalog.tables.get(draft.table)
    scope_domains: list[str] | None = None
    scope_kind: str | None = None
    scope_label = ""
    if tbl is not None:
        if not _validate_filters(draft.filters, tbl):
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles
        scope_domains = [tbl.domain]
        scope_kind = tbl.kind
        scope_label = table_label(tbl)
    elif draft.mode in ("list", "count") and not draft.filters:
        known_domains = sorted({t.domain for t in catalog.tables.values()})
        if not draft.table:
            scope_domains = known_domains or None
            scope_label = "档案记录"
        elif draft.table in known_domains:
            scope_domains = [draft.table]
            scope_label = f"{draft.table}记录"
        else:
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles
    else:
        return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, roles

    windows, ok = _merge_windows(draft.dates, date_map, bounds)
    if not ok:
        return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions"}, [], 0, roles

    if tbl and tbl.definition.search_role:
        if tbl.definition.search_role == RecordRole.CATALOG and (RecordRole.CATALOG in roles or allow_declared_catalog):
            eff_roles = [RecordRole.CATALOG]
        else:
            eff_roles = [r for r in roles if r == tbl.definition.search_role]
    else:
        eff_roles = roles
    eff_evidence = None if evidence == "any" else (evidence or (draft.evidence or None))
    sort_dir = "occurred_at" if draft.order == "earliest" else "-occurred_at"
    eff_take = max(1, draft.take)

    measure_field: str | None = None
    measure_unit = ""
    measure_label = ""
    if draft.mode == "sum":
        assert tbl is not None
        props = tbl.definition.data_schema.get("properties", {})
        prop = props.get(draft.measure)
        if not draft.measure or not isinstance(prop, dict) or prop.get("type") not in ("integer", "number"):
            return "structured", base_plan, {"operation": "unresolved", "reason": "unsupported"}, [], 0, eff_roles
        sf = tbl.definition.search_fields.get(draft.measure)
        if sf and sf.single_record and not (draft.order in ("latest", "earliest") and eff_take == 1):
            msg = f"{sf.description}是单条记录指标，需要指定具体某一条记录（例如最近一次或第一次）。"
            base_plan["table_choices"] = [{"domain": tbl.domain, "kind": tbl.kind, "clarification": msg}]
            return "structured", base_plan, {"operation": "unresolved", "reason": "uncertain_conditions", "message": msg}, [], 0, eff_roles
        measure_field = draft.measure
        measure_unit = (sf.sum_unit if sf and sf.sum_unit else "") or ""
        measure_label = (sf.description if sf else prop.get("title") or draft.measure)

    search_plan: dict[str, Any] = {
        **base_plan,
        **({"domain": scope_domains[0]} if scope_domains and len(scope_domains) == 1 else {}),
        **({"kind": scope_kind} if scope_kind else {}),
        "table_label": scope_label,
        "order": draft.order,
        "date_windows": [{"start": lo.isoformat() if lo else None, "end": hi.isoformat() if hi else None}
                         for lo, hi in windows],
    }
    if draft.summary_contains:
        search_plan["summary_contains"] = draft.summary_contains
    if draft.order != "all":
        search_plan.update(take=eff_take, offset=draft.offset)
    if measure_field:
        search_plan["measure"] = measure_label

    if not windows:
        search_plan["date_expression"] = "日期条件没有交集"
        structured = {
            "operation": draft.mode, "matched_records": 0, "unverified_records": 0, "filters": [],
            **({"value": 0, "unit": "条"} if draft.mode == "count" else {}),
            **({"value": None, "unit": measure_unit, "label": measure_label, "contributors": []} if draft.mode == "sum" else {}),
        }
        return "structured", search_plan, structured, [], 0, eff_roles

    has_filters = bool(draft.filters)
    needs_scan = has_filters or (draft.order == "all" and draft.mode == "sum")
    paged = not needs_scan and draft.mode != "sum" and (draft.order == "all" or eff_take > limit)
    read_limit = limit if draft.order == "all" else min(limit, eff_take)
    if needs_scan:
        read_limit = scan_limit
    elif draft.mode == "sum":
        if eff_take > scan_limit:
            return "structured", search_plan, {"operation": "unresolved", "reason": "range_too_large"}, [], 0, eff_roles
        read_limit = eff_take

    count_blocked = count_redactions and privacy > PrivacyLevel.L0_LOCAL_ONLY and not draft.summary_contains
    events, available, _ = index.query_records(
        domains=scope_domains, event_type=scope_kind, roles=eff_roles,
        time_windows=tuple(windows),
        summary_contains=draft.summary_contains.strip() or None,
        evidence=eff_evidence, tags=tags, archive_version=version, max_privacy_level=privacy,
        sort=sort_dir, offset=0 if has_filters else draft.offset,
        limit=read_limit, count_total=needs_scan or paged or count_blocked or draft.mode == "count",
    )
    if trace is not None:
        trace["reads"] = [len(events)]
        if needs_scan or paged or draft.mode == "count":
            trace["available"] = available
    if needs_scan and available > read_limit:
        return "structured", search_plan, {"operation": "unresolved", "reason": "range_too_large"}, [], 0, eff_roles

    blocked = 0
    if count_blocked:
        _, total_all, _ = index.query_records(
            domains=scope_domains, event_type=scope_kind, roles=eff_roles,
            time_windows=tuple(windows), evidence=eff_evidence, tags=tags,
            archive_version=version, limit=0,
        )
        blocked = max(0, total_all - available)

    results: list[dict[str, Any]] = []
    contributors: list[dict[str, Any]] = []
    matched = unverified = redacted_fields = skipped_offset = 0
    total_sum = Decimal("0")
    all_int = True

    for ev in events:
        obj, r_cnt = serialize(ev)
        if has_filters:
            verdicts = [_eval_filter(f, obj) for f in draft.filters]
            if False in verdicts:
                continue
            if None in verdicts:
                unverified += 1
                continue
            if skipped_offset < draft.offset:
                skipped_offset += 1
                continue

        if measure_field is not None:
            raw_val = _record_payload(obj).get(measure_field)
            if type(raw_val) not in (int, float) or not isfinite(raw_val):
                unverified += 1
                continue
            if type(raw_val) is float:
                all_int = False
            total_sum += Decimal(str(raw_val))
            ptr = _pointer_prefix(obj) + measure_field.replace("~", "~0").replace("/", "~1")
            obj["measure"] = {"value": raw_val, "pointers": (ptr,)}
            contributors.append({"event_id": obj["event_id"], "entity_id": obj["entity_id"], **obj["measure"]})

        matched += 1
        if len(results) < limit:
            results.append(obj)
            redacted_fields += r_cnt
        if draft.order != "all" and matched >= eff_take:
            break

    if unverified and (measure_field is not None or draft.order != "all"):
        return (
            "structured", search_plan,
            {"operation": "unresolved", "reason": "missing_evidence", "unverified_records": unverified},
            [], blocked, eff_roles,
        )
    if draft.mode == "sum" and draft.order != "all" and eff_take > 1 and matched < eff_take:
        return (
            "structured", search_plan,
            {"operation": "unresolved", "reason": "insufficient_records", "matched_records": matched},
            [], blocked, eff_roles,
        )

    matched_records = matched
    if paged and not has_filters:
        matched_records = available if draft.order == "all" else min(eff_take, max(0, available - draft.offset))

    structured: dict[str, Any] = {
        "operation": draft.mode,
        "matched_records": matched_records,
        "unverified_records": unverified,
        "filters": [
            {"field": f.field, "op": f.op, "value": f.value, "negated": f.negated}
            for f in draft.filters
        ],
    }
    if draft.mode == "count":
        structured.update(value=available if not has_filters else matched, unit="条")
    elif draft.mode == "sum":
        val_out: int | float | None = None
        if matched:
            val_out = int(total_sum) if all_int and total_sum == int(total_sum) else float(total_sum)
        structured.update(value=val_out, unit=measure_unit, label=measure_label, contributors=contributors)

    return "structured", search_plan, structured, results, blocked + redacted_fields, eff_roles
