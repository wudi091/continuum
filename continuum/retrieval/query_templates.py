"""Stage 1: Preset query templates (explicit invocation & lightweight high-confidence matching)."""

from __future__ import annotations

import re
from datetime import datetime
from functools import partial
from typing import Any
from unicodedata import normalize
from zoneinfo import ZoneInfo

from continuum.domain.table_schema import QueryTemplate, RegisteredTable
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar
from continuum.retrieval.query_planner import (
    DayOperandDraft,
    FilterDraft,
    ReportDraft,
    TableCatalog,
    UnifiedPlanDraft,
    table_label,
)

# Phrases that indicate complex logic best delegated to Step 2 (model-generated plan)
_COMPLEX_RE = re.compile(
    r"除了|排除|不要|不是|不含|对比|相比|比较|平均|中位数|比例|占比|同比|环比|"
    r"按.+分|各个|分别|排名|最高|最低|最多|最少|超过|大于|小于|低于|高于|或者|还是"
)
_SUM_HINT_RE = re.compile(r"总额|总计|合计|总和|一共多少|总共多少")
_DAYS_BETWEEN_RE = re.compile(r"最近[两2][次回条笔场趟].*(?:相隔|间隔|相差|隔了)[几多少]+天")
_DAYS_SINCE_RE = re.compile(r"(?:距今|距离?上次|离上次|多久没).*(?:[几多少]+天|多久)|多久没")
_COUNT_RE = re.compile(r"(?:一共|总共|合计)?.*(?:几|多少)[次回条笔场趟]|次数|总数")
_EARLIEST_RE = re.compile(r"第一次|最早一?[次回条笔场趟]|首次")
_LATEST_N_RE = re.compile(r"(?:最近|最后|最新)的?(?P<n>[一二两三四五六七八九十\d]+)[次回条笔场趟]")
_LATEST_ONE_RE = re.compile(r"(?:最近|最新|最后)的?一?[次回条笔场趟]|上次|上回")
_PREV_TWO_RE = re.compile(r"上上次|倒数第[二2][次回条笔场趟]")
_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _norm(text: str) -> str:
    return re.sub(r"[\s,，。?？!！、]+", "", normalize("NFKC", text).casefold())


def _parse_small_int(raw: str) -> int | None:
    if raw.isdigit():
        val = int(raw)
        return val if 1 <= val <= 50 else None
    return _CN_NUM.get(raw)


def _extract_dates(
    question: str, zone: ZoneInfo, now: datetime | None,
) -> tuple[dict[int, tuple[datetime | None, datetime | None, str]], str]:
    current = now.astimezone(zone) if now else datetime.now(zone)
    mentions = calendar_mentions(question, partial(resolve_calendar, zone=zone, now=current))[:12]
    date_map = {
        i: (m.start, m.end, question[m.offset:m.end_offset])
        for i, m in enumerate(mentions, 1)
    }
    stripped = question
    for m in reversed(mentions):
        stripped = stripped[:m.offset] + stripped[m.end_offset:]
    return date_map, stripped


def list_preset_templates(catalog: TableCatalog) -> list[dict[str, Any]]:
    """Return built-in generic templates plus all App-declared preset templates for authorized tables."""
    items: list[dict[str, Any]] = [
        {
            "id": "latest", "kind": "builtin", "title": "最近记录",
            "params": ["table", "take", "offset", "summary_contains"],
        },
        {
            "id": "earliest", "kind": "builtin", "title": "最早记录",
            "params": ["table", "take", "offset", "summary_contains"],
        },
        {
            "id": "count", "kind": "builtin", "title": "记录次数统计",
            "params": ["table", "summary_contains"],
        },
        {
            "id": "sum", "kind": "builtin", "title": "数值字段合计",
            "params": ["table", "field", "order", "take"],
        },
        {
            "id": "days_since_latest", "kind": "builtin", "title": "距上次记录天数",
            "params": ["table", "summary_contains"],
        },
        {
            "id": "days_between_recent", "kind": "builtin", "title": "最近两次记录间隔天数",
            "params": ["table", "summary_contains"],
        },
    ]
    for tid, tbl in sorted(catalog.tables.items()):
        for name, tpl in sorted(tbl.definition.search_templates.items()):
            items.append({
                "id": f"{tid}/{name}",
                "kind": "table",
                "table": tid,
                "title": tpl.title,
                "mode": tpl.mode,
                "triggers": list(tpl.triggers),
            })
    return items


def _compile_declared_template(
    tid: str, tpl: QueryTemplate, date_ids: list[int], params: dict[str, Any] | None = None,
) -> UnifiedPlanDraft:
    p = params or {}
    take = int(p.get("take", tpl.take))
    offset = int(p.get("offset", tpl.offset))
    summary = str(p.get("summary_contains", tpl.summary_contains))
    filters = [FilterDraft.model_validate(f) for f in (p.get("filters") or tpl.filters)]
    if tpl.mode == "days":
        operands = [DayOperandDraft(table=tid, order=tpl.order if tpl.order != "all" else "latest",
                                    offset=offset, dates=date_ids, summary_contains=summary)]
        return UnifiedPlanDraft(mode="days", operands=operands, evidence=tpl.evidence)
    if tpl.mode == "report" and tpl.report is not None:
        return UnifiedPlanDraft(
            mode="report", dates=date_ids, report=ReportDraft.model_validate(tpl.report),
        )
    return UnifiedPlanDraft(
        mode=tpl.mode, table=tid, dates=date_ids, order=tpl.order, take=max(1, min(take, 50)),
        offset=max(0, min(offset, 50)), evidence=tpl.evidence, summary_contains=summary,
        filters=filters, measure=str(p.get("field", tpl.measure)),
    )


def resolve_explicit_template(
    template_id: str,
    params: dict[str, Any],
    catalog: TableCatalog,
    zone: ZoneInfo,
    *,
    question: str = "",
    now: datetime | None = None,
) -> tuple[UnifiedPlanDraft, dict[int, tuple[datetime | None, datetime | None, str]], str] | None:
    """Compile an explicitly requested preset template (built-in or App-declared)."""
    date_map, _ = _extract_dates(question, zone, now)
    date_ids = list(date_map)

    # 1. App-declared template: "<domain>/<kind>/<template_name>"
    parts = template_id.strip().split("/")
    if len(parts) == 3:
        tid = f"{parts[0]}/{parts[1]}"
        tbl = catalog.tables.get(tid)
        if tbl and parts[2] in tbl.definition.search_templates:
            draft = _compile_declared_template(tid, tbl.definition.search_templates[parts[2]], date_ids, params)
            return draft, date_map, template_id

    # 2. Built-in generic templates
    tid = str(params.get("table", "")).strip()
    known_domains = {t.domain for t in catalog.tables.values()}
    if not tid and len(catalog.tables) == 1:
        tid = next(iter(catalog.tables))
    scope_allowed = tid in catalog.tables or (
        template_id in ("latest", "earliest", "count") and (tid == "" or tid in known_domains)
    )
    if not scope_allowed:
        return None
    take = max(1, min(int(params.get("take", 1)), 50))
    offset = max(0, min(int(params.get("offset", 0)), 50))
    summary = str(params.get("summary_contains", "")).strip()

    if template_id == "latest":
        return UnifiedPlanDraft(mode="list", table=tid, dates=date_ids, order="latest", take=take, offset=offset, summary_contains=summary), date_map, "builtin:latest"
    if template_id == "earliest":
        return UnifiedPlanDraft(mode="list", table=tid, dates=date_ids, order="earliest", take=take, offset=offset, summary_contains=summary), date_map, "builtin:earliest"
    if template_id == "count":
        return UnifiedPlanDraft(mode="count", table=tid, dates=date_ids, summary_contains=summary), date_map, "builtin:count"
    if template_id == "sum":
        field = str(params.get("field", "")).strip()
        if not field:
            numeric_fields = [k for k, sf in catalog.tables[tid].definition.search_fields.items() if sf.sum_unit]
            if len(numeric_fields) == 1:
                field = numeric_fields[0]
        if not field:
            return None
        order = params.get("order", "all")
        if order not in ("all", "latest", "earliest"):
            order = "all"
        return UnifiedPlanDraft(mode="sum", table=tid, dates=date_ids, order=order, take=take, offset=offset, measure=field, summary_contains=summary), date_map, "builtin:sum"
    if template_id == "days_since_latest":
        return UnifiedPlanDraft(
            mode="days", operands=[DayOperandDraft(table=tid, order="latest", offset=0, dates=date_ids, summary_contains=summary)],
        ), date_map, "builtin:days_since_latest"
    if template_id == "days_between_recent":
        return UnifiedPlanDraft(
            mode="days", operands=[
                DayOperandDraft(table=tid, order="latest", offset=0, dates=date_ids, summary_contains=summary),
                DayOperandDraft(table=tid, order="latest", offset=1, dates=date_ids, summary_contains=summary),
            ],
        ), date_map, "builtin:days_between_recent"
    return None


def _table_hits(norm_text: str, catalog: TableCatalog) -> list[tuple[int, str, RegisteredTable]]:
    hits: list[tuple[int, str, RegisteredTable]] = []
    for tid, tbl in catalog.tables.items():
        names = [table_label(tbl), *tbl.definition.search_aliases, tbl.kind]
        best = max((len(_norm(n)) for n in names if _norm(n) and _norm(n) in norm_text), default=0)
        if best > 0:
            hits.append((best, tid, tbl))
    return hits


def _match_single_table(norm_text: str, catalog: TableCatalog) -> tuple[str, RegisteredTable] | None:
    hits = _table_hits(norm_text, catalog)
    # Never hijack cross-table questions (e.g. "从上次A到上次B隔几天")
    if len(hits) != 1:
        return None
    _, tid, tbl = hits[0]
    return tid, tbl


_SCOPE_ONLY_FILLER_RE = re.compile(
    r"倒数第[一二两三四五六七八九十\d]+|最近[一二两三四五六七八九十\d]*|最新[一二两三四五六七八九十\d]*|"
    r"最后[一二两三四五六七八九十\d]*|最早[一二两三四五六七八九十\d]*|第一次|首次|上次|上回|上上次|"
    r"一共|总共|合计|总计|总数|次数|多少|几个|几次|几条|几笔|几回|几场|几趟|"
    r"[一二两三四五六七八九十\d]+[条笔次回场趟个]|条|笔|次|回|场|趟|个|"
    r"全部|所有|全局|档案|记录|数据|什么时候|哪天|什么|内容|查询|查看|查一下|看一下|找一下|帮我|请问|查|看|找|"
    r"的|了|有|在|是|呢|啊|吗|吧|么|我"
)
_GENERIC_RECORD_NOUN_RE = re.compile(r"记录|档案|数据|[一二两三四五六七八九十\d]+条")


def _match_scope_only_template(
    norm_stripped: str,
    catalog: TableCatalog,
    date_ids: list[int],
) -> tuple[UnifiedPlanDraft, str] | None:
    """Match pure generic timeline/count queries scoped to a whole domain or the whole authorized archive."""
    if _SUM_HINT_RE.search(norm_stripped) or _DAYS_BETWEEN_RE.search(norm_stripped) or _DAYS_SINCE_RE.search(norm_stripped):
        return None
    # Never hijack questions that matched multiple tables (cross-table intent)
    if _table_hits(norm_stripped, catalog):
        return None

    domains = sorted({t.domain for t in catalog.tables.values()})
    domain_hits = [d for d in domains if _norm(d) and _norm(d) in norm_stripped]
    if len(domain_hits) > 1:
        return None

    scope = domain_hits[0] if len(domain_hits) == 1 else ""
    rem = norm_stripped.replace(_norm(scope), "") if scope else norm_stripped
    if not scope and not _GENERIC_RECORD_NOUN_RE.search(norm_stripped):
        return None
    rem = _SCOPE_ONLY_FILLER_RE.sub("", rem)
    if rem:
        return None

    if _COUNT_RE.search(norm_stripped):
        return UnifiedPlanDraft(mode="count", table=scope, dates=date_ids), "builtin:count"
    if _PREV_TWO_RE.search(norm_stripped):
        return UnifiedPlanDraft(mode="list", table=scope, dates=date_ids, order="latest", take=1, offset=1), "builtin:latest"
    if m := _LATEST_N_RE.search(norm_stripped):
        n = _parse_small_int(m.group("n"))
        if n:
            return UnifiedPlanDraft(mode="list", table=scope, dates=date_ids, order="latest", take=n, offset=0), "builtin:latest"
    if _EARLIEST_RE.search(norm_stripped):
        return UnifiedPlanDraft(mode="list", table=scope, dates=date_ids, order="earliest", take=1, offset=0), "builtin:earliest"
    if _LATEST_ONE_RE.search(norm_stripped):
        return UnifiedPlanDraft(mode="list", table=scope, dates=date_ids, order="latest", take=1, offset=0), "builtin:latest"
    return None


_FILLER_RE = re.compile(
    r"一共|总共|合计|总计|总数|次数|记录|多少|几个|几次|几条|几笔|几回|几场|几趟|"
    r"最近|最后|最新|最早|第一次|首次|上次|上回|上上次|倒数第[一二两三\d]+|"
    r"一?[次回条笔场趟个]|的|了|有|在|是|呢|啊|吗|吧|么|我|过|花|用|跑|飞|看|睡|吃|做|买"
)


def _has_unhandled_filter_cue(norm_stripped: str, tbl: RegisteredTable, matched_words: list[str]) -> bool:
    """Return True if the question likely contains an enum/boolean/qualifier filter that Stage 1 cannot bind."""
    props = tbl.definition.data_schema.get("properties", {})
    table_names = {_norm(n) for n in (table_label(tbl), *tbl.definition.search_aliases, tbl.kind) if _norm(n)}
    has_filterable = False
    for prop in props.values():
        if not isinstance(prop, dict):
            continue
        if prop.get("type") == "boolean":
            has_filterable = True
        enums = prop.get("enum")
        if isinstance(enums, list) and enums:
            has_filterable = True
            for val in enums:
                nv = _norm(str(val))
                if nv and len(nv) >= 2 and nv not in table_names and nv in norm_stripped:
                    return True
    if not has_filterable:
        return False
    rem = norm_stripped
    for w in sorted(set(table_names) | {_norm(x) for x in matched_words if _norm(x)}, key=len, reverse=True):
        rem = rem.replace(w, "")
    rem = _FILLER_RE.sub("", rem)
    return len(rem) >= 2


def match_preset_template(
    question: str,
    catalog: TableCatalog,
    zone: ZoneInfo,
    *,
    now: datetime | None = None,
) -> tuple[UnifiedPlanDraft, dict[int, tuple[datetime | None, datetime | None, str]], str] | None:
    """Conservative Stage-1 matcher: hits only unambiguous preset templates; everything else goes to Step 2."""
    if not question.strip() or not catalog.tables:
        return None
    date_map, stripped = _extract_dates(question, zone, now)
    date_ids = list(date_map)
    norm_full = _norm(question)
    norm_stripped = _norm(stripped)

    # 1. Exact/phrase match against App-declared search_templates
    declared_hits: list[tuple[int, str, str, QueryTemplate]] = []
    for tid, tbl in catalog.tables.items():
        for name, tpl in tbl.definition.search_templates.items():
            for trig in (tpl.title, *tpl.triggers):
                nt = _norm(trig)
                if nt and (nt in norm_full or nt in norm_stripped):
                    declared_hits.append((len(nt), tid, name, tpl))
    if declared_hits:
        top_len = max(h[0] for h in declared_hits)
        top = {(tid, name): tpl for length, tid, name, tpl in declared_hits if length == top_len}
        if len(top) == 1:
            (tid, name), tpl = next(iter(top.items()))
            return _compile_declared_template(tid, tpl, date_ids), date_map, f"{tid}/{name}"
        return None  # Ambiguous declared templates -> let Step 2 model decide

    # 2. If question contains complex filters/exclusions/comparisons/grouping, skip built-ins -> Step 2
    if _COMPLEX_RE.search(norm_stripped) or len(date_ids) > 1:
        return None

    matched = _match_single_table(norm_stripped, catalog)
    if matched is None:
        scoped = _match_scope_only_template(norm_stripped, catalog, date_ids)
        if scoped is not None:
            draft, tpl_id = scoped
            return draft, date_map, tpl_id
        return None
    tid, tbl = matched

    # Optional single summary term match
    summary_terms = [t for t in tbl.definition.search_summary_terms if _norm(t) and _norm(t) in norm_stripped]
    if len(summary_terms) > 1:
        return None
    summary_contains = summary_terms[0] if summary_terms else ""

    # Built-in: days between recent two records
    if _DAYS_BETWEEN_RE.search(norm_stripped):
        return UnifiedPlanDraft(
            mode="days",
            operands=[
                DayOperandDraft(table=tid, order="latest", offset=0, dates=date_ids, summary_contains=summary_contains),
                DayOperandDraft(table=tid, order="latest", offset=1, dates=date_ids, summary_contains=summary_contains),
            ],
        ), date_map, "builtin:days_between_recent"

    # Built-in: days since record (latest or earliest)
    if _DAYS_SINCE_RE.search(norm_stripped):
        day_order: str = "earliest" if _EARLIEST_RE.search(norm_stripped) else "latest"
        return UnifiedPlanDraft(
            mode="days",
            operands=[DayOperandDraft(table=tid, order=day_order, offset=0, dates=date_ids, summary_contains=summary_contains)],
        ), date_map, "builtin:days_since_latest"

    # Built-in: sum of a declared numeric field with unit
    sum_matches = []
    for fname, sf in tbl.definition.search_fields.items():
        if not sf.sum_unit:
            continue
        unit = _norm(sf.sum_unit)
        desc = _norm(sf.description)
        has_desc = bool(desc and desc in norm_stripped)
        has_unit_q = bool(unit and re.search(rf"(?:多少|几){re.escape(unit)}", norm_stripped))
        if has_desc or has_unit_q:
            sum_matches.append((fname, sf, has_desc))
    if sum_matches:
        preferred = [m for m in sum_matches if m[2]] or sum_matches
        if len(preferred) != 1:
            return None  # Ambiguous metric -> let Step 2 model handle
        fname, sf, _ = preferred[0]
        order: str = "all"
        take = 1
        offset = 0
        if _PREV_TWO_RE.search(norm_stripped):
            order, take, offset = "latest", 1, 1
        elif m := _LATEST_N_RE.search(norm_stripped):
            n = _parse_small_int(m.group("n"))
            if n:
                order, take = "latest", n
        elif _LATEST_ONE_RE.search(norm_stripped):
            order, take = "latest", 1
        elif _EARLIEST_RE.search(norm_stripped):
            order, take = "earliest", 1
        if sf.single_record and not (order in ("latest", "earliest") and take == 1):
            return None
        if _has_unhandled_filter_cue(norm_stripped, tbl, [sf.description, sf.sum_unit or "", summary_contains]):
            return None
        return UnifiedPlanDraft(
            mode="sum", table=tid, dates=date_ids, order=order, take=take, offset=offset,
            measure=fname, summary_contains=summary_contains,
        ), date_map, "builtin:sum"

    # If user asked for a sum/total but no declared field matched above, let Step 2 model plan it
    if _SUM_HINT_RE.search(norm_stripped):
        return None

    # Built-in: count records
    if _COUNT_RE.search(norm_stripped):
        if _has_unhandled_filter_cue(norm_stripped, tbl, [summary_contains]):
            return None
        return UnifiedPlanDraft(
            mode="count", table=tid, dates=date_ids, summary_contains=summary_contains,
        ), date_map, "builtin:count"

    # Built-in: ordered latest / earliest record(s)
    if _PREV_TWO_RE.search(norm_stripped):
        return UnifiedPlanDraft(
            mode="list", table=tid, dates=date_ids, order="latest", take=1, offset=1, summary_contains=summary_contains,
        ), date_map, "builtin:latest"
    if m := _LATEST_N_RE.search(norm_stripped):
        n = _parse_small_int(m.group("n"))
        if n:
            return UnifiedPlanDraft(
                mode="list", table=tid, dates=date_ids, order="latest", take=n, offset=0, summary_contains=summary_contains,
            ), date_map, "builtin:latest"
    if _EARLIEST_RE.search(norm_stripped):
        return UnifiedPlanDraft(
            mode="list", table=tid, dates=date_ids, order="earliest", take=1, offset=0, summary_contains=summary_contains,
        ), date_map, "builtin:earliest"
    if _LATEST_ONE_RE.search(norm_stripped):
        return UnifiedPlanDraft(
            mode="list", table=tid, dates=date_ids, order="latest", take=1, offset=0, summary_contains=summary_contains,
        ), date_map, "builtin:latest"

    return None
