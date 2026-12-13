"""Bind event-order questions to installed tables before semantic ranking."""

import re
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from functools import lru_cache, partial
from typing import Any
from unicodedata import normalize

from continuum.domain.table_schema import RegisteredTable
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar, search_timezone
from continuum.retrieval.event_interval import DAY_MEASURE, DayDifference, interval_operands
from continuum.retrieval.opengym_evidence import opengym_view
from continuum.retrieval.structured_evidence import _integer
from continuum.retrieval.structured_query import StructuredQuery
from continuum.retrieval.table_fields import TableView


_ADAPTERS = {"workout": opengym_view}
_NUMBER = r"(?:[1-9]\d{0,2}|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
_UNIT = r"[次回条笔场份篇项个趟]"
_ORDER = re.compile(
    rf"(?P<rank>倒数第|第)(?P<position>{_NUMBER}){_UNIT}|(?P<previous>上上?[一1]?[次回条笔])"
    rf"|(?P<batch>最近|最后|最新|最早|近)的?(?P<size>{_NUMBER}){_UNIT}"
    rf"|(?P<single>首次|最新|最早)|(?P<list>(?:最近|近)几{_UNIT}|全部|所有)"
    rf"|(?P<count>(?<!哪)(?:多少|几){_UNIT}|次数|总数)"
)
_UNSUPPORTED = re.compile("没|不是|除了|排除|不要|比较|相比|对比|分别按|还是|或者|是否|之前的|之后的|取消|计划")
_REQUEST_VERB = re.compile(
    r"(?:能不能|能否|能|可以|可否)?(?:帮忙|帮我|给我|替我)?"
    r"(?:[找翻调查列]出来?|[找翻调查看算]一下|看一眼|看看|查查|算算)(?:吗|么|吧)?"
)
_PREFACE = re.compile(r"^(?:请问|请|麻烦|我?想知道)?(?:(?:能不能|能否|能|可以|可否)?把|" + _REQUEST_VERB.pattern + ")?")
_REQUEST = re.compile(
    r"请问|请|麻烦|帮我|给我|我想知道|我想|告诉我|查询|查|查看|看|显示|"
    r"什么时候|啥时候|什么时间|哪个时间|哪一天|哪天|哪日|几月几号|几号|几点钟?|何时|日期|时间|"
    r"哪些|哪个|什么|啥|内容|明细|详情|情况|记录|日志|档案|动作|我|的|在|是|了|过|都|呢|啊|呀|和|以及|还有"
)


def _compact(text: str) -> str:
    return re.sub(r"[\s,，。?？!！、]+", "", normalize("NFKC", text).casefold())


def table_view(table: RegisteredTable) -> TableView:
    adapter = _ADAPTERS.get(table.domain)
    native = adapter(table) if adapter else None
    return native or TableView()


def table_label(table: RegisteredTable) -> str:
    definition = table.definition
    names = definition.search_aliases or table_view(table).aliases
    return definition.data_schema.get("title") or (names[0] if names else "")


@lru_cache(maxsize=512)
def _words(names: tuple[str, ...]) -> re.Pattern:
    words = sorted(set(map(_compact, names)) - {""}, key=lambda word: (-len(word), word))
    return re.compile("|".join(map(re.escape, words)) or "(?!)")


def _join_verbs(text: str, names: tuple[str, ...]) -> str:
    """Bind separable verbs with a quantity between the verb and its object."""
    for name in names:
        if len(name) == 2 and name[0] in text and name[1] in text:
            between = rf"[过了]?((?:几|多少|{_NUMBER}){_UNIT})"
            text = re.sub(re.escape(name[0]) + between + re.escape(name[1]), lambda m: name + m[1], text)
    return text


def _operation(match: re.Match) -> tuple[str, int, int]:
    """Return operation, number of requested rows and zero-based ordinal offset."""
    if match["rank"]:
        return ("latest" if match["rank"] == "倒数第" else "earliest", 1, _integer(match["position"]) - 1)
    if match["previous"]:
        return "latest", 1, int(match[0].startswith("上上"))
    if match["batch"]:
        return ("earliest" if match["batch"] == "最早" else "latest", _integer(match["size"]), 0)
    if match["single"]:
        return ("latest" if match["single"] == "最新" else "earliest", 1, 0)
    return ("count" if match["count"] else "list", 1, 0)


def _compile(
    text: str, windows: tuple[tuple[datetime | None, datetime | None], ...],
    table: RegisteredTable, view: TableView, classify: Callable[[str], str | None] | None,
) -> StructuredQuery | None:
    domain, kind = table.domain, table.kind
    terms = set()
    topics = (*view.summary_terms, *table.definition.search_summary_terms)
    if topics:
        pattern = _words(topics)
        literals = {_compact(topic): topic for topic in topics}
        terms = {literals[word] for word in pattern.findall(text)}
        text = pattern.sub("", text)
    text = re.sub("(?:打卡)+", "打卡", text)
    orders = list(_ORDER.finditer(text))
    if not windows and text == "打卡":
        return None
    # A count of records cannot answer a question about days or items within each record.
    item_count = any(order["count"] and order[0].endswith(("个", "项")) and
                     not text.startswith(("打卡", "记录", "日志", "档案"), order.end()) for order in orders)
    if (len(windows) > 1 or len(terms) > 1 or len(orders) > 1 or _UNSUPPORTED.search(text)
            or DAY_MEASURE.search(text) or item_count):
        return StructuredQuery("clarify", domain, kind, windows, "all", (), view=view, source="schema")

    explicit, take, offset = _operation(orders[0]) if orders else (None, 1, 0)
    residual = _ORDER.sub("", text).replace("去打卡", "").replace("打卡", "")
    if explicit == "count":
        residual = re.sub(r"总共|一共|总计|合计|共|有|是多少", "", residual)
    residual = _REQUEST.sub("", _REQUEST_VERB.sub("", residual))
    operation = explicit or ("list" if windows or "记录" in text else None)
    source = "schema"
    if residual or not operation:
        if not classify:
            return None
        # Canonicalize ordinals and limits, which are already bound by the compiler.
        canonical = {"latest": "上次", "earliest": "第一次", "list": "全部", "count": "多少次"}
        predicted = classify(_ORDER.sub(canonical[explicit], text) if explicit else text)
        if predicted in (None, "other") and table.definition.search_fields:
            # A registered field planner can express conditions beyond the event operators.
            return None
        if predicted is not None:
            source = "offline"
        operation = predicted if predicted and (not explicit or explicit == predicted) else "other"
    if operation == "other" or take > 50:
        return StructuredQuery("clarify", domain, kind, windows, "all", (), view=view, source=source)
    return StructuredQuery("count" if operation == "count" else "list", domain, kind, windows,
                           operation if operation in ("latest", "earliest") else "all", (), view=view,
                           source=source, take=take, offset=offset, summary_contains=next(iter(terms), None))


def table_query_candidates(
    index: SQLiteReadIndex, question: str, domains: list[str] | None, kind: str | None, timezone_name: str,
    get_models: Callable[[], tuple[Any, Any]] | None = None, *, now: datetime | None = None,
) -> list[StructuredQuery] | DayDifference:
    text = _compact(question)
    if len(text) < 4 and not _ORDER.search(text):
        return []
    tables = index.list_table_schemas(domains, kind=kind)
    if not tables:
        return []
    zone = search_timezone(timezone_name)
    now = now.astimezone(zone) if now else datetime.now(zone)
    resolve = partial(resolve_calendar, zone=zone, now=now)
    select = partial(_candidates, tables=tables, scoped=bool(domains or kind), resolve=resolve, get_models=get_models)
    text = _PREFACE.sub("", text)
    text = re.sub(r"(?:离|距离?)(?:今天|现在)(?=最近)", "", text)
    interval = interval_operands(text, _ORDER)
    if interval is None:
        return select(text)

    # Each endpoint must bind independently to exactly one authorized, ordered selection.
    relation, operands = interval
    choices = [select(operand) for operand in operands]
    plans = [group[0] for group in choices if len(group) == 1]
    if len(plans) == len(operands) and all(p.mode == "list" and p.order != "all" for p in plans):
        first = plans[0]
        if relation == "gap" and len(plans) == 1 and first.take == 2:
            plans = [replace(first, take=1, offset=i) for i in range(2)]
        # "本月几天没打卡" can mean a count of missed days, not time since the last event.
        if relation == "absence" and first.windows:
            return [replace(first, mode="clarify")]
        if len(plans) == (2 if relation == "gap" else 1) and all(p.take == 1 for p in plans):
            return DayDifference(tuple(plans), now)
    # Never answer just one half of a comparison, even if only one table is visible.
    return [replace(plan, mode="clarify") for plan in select(text)]


def _candidates(
    text: str, *, tables: list[RegisteredTable], scoped: bool, resolve: Callable, get_models: Callable | None,
) -> list[StructuredQuery]:
    bindings = []
    longest = 0
    implicit = len(tables) == 1 and scoped and _ORDER.search(text)
    for table in tables:
        view = table_view(table)
        definition = table.definition
        names = (table.kind, definition.data_schema.get("title", ""), *definition.search_aliases, *view.aliases)
        pattern = _words(names)
        joined = _join_verbs(text, names)
        matched = pattern.findall(joined)
        size = max(map(len, matched), default=0)
        if size < longest or (not size and not implicit):
            continue
        if size > longest:
            longest = size
            bindings.clear()
        bindings.append((table, view, pattern, names))
    if not bindings:
        return []
    mentions = calendar_mentions(text, resolve)
    windows = tuple((date.start, date.end) for date in mentions)
    for date in reversed(mentions):
        text = text[:date.offset] + text[date.end_offset:]

    @lru_cache(maxsize=16)
    def classify(masked: str) -> str | None:
        try:
            encoder, _ = get_models()
            predict = getattr(encoder, "classify_event", None)
            return predict(masked) if predict else None
        except (OSError, RuntimeError, ValueError, MemoryError):
            return "other"

    plans = []
    for table, view, pattern, names in bindings:
        masked = pattern.sub("打卡", _join_verbs(text, names))
        plan = _compile(masked, windows, table, view, classify if get_models and longest else None)
        if plan:
            plans.append(plan)
    return plans


def table_choices(candidates: list[StructuredQuery]) -> list[dict[str, str]]:
    return [{"domain": plan.domain, "kind": plan.kind} for plan in candidates]
