"""Bind event-order questions to installed tables before semantic ranking."""

import re
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache, partial
from typing import Any
from unicodedata import normalize

from continuum.domain.table_schema import RegisteredTable
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar, search_timezone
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
_REQUEST = re.compile(
    r"请问|请|帮我|给我|我想知道|我想|告诉我|查一下|查查|查询|查|看一下|看看|查看|看|列出|显示|"
    r"什么时候|啥时候|什么时间|哪个时间|哪一天|哪天|哪日|几月几号|几号|几点钟?|何时|日期|时间|"
    r"哪些|哪个|什么|啥|内容|明细|详情|记录|日志|档案|动作|我|的|在|是|了|过|都|呢|啊|呀|和|以及|还有"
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
    if len(windows) > 1 or len(terms) > 1 or len(orders) > 1 or _UNSUPPORTED.search(text):
        return StructuredQuery("clarify", domain, kind, windows, "all", (), view=view, source="schema")

    explicit, take, offset = _operation(orders[0]) if orders else (None, 1, 0)
    residual = _REQUEST.sub("", _ORDER.sub("", text).replace("打卡", ""))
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
    get_models: Callable[[], tuple[Any, Any]] | None = None,
) -> list[StructuredQuery]:
    text = _compact(question)
    if len(text) < 4 and not _ORDER.search(text):
        return []
    tables = index.list_table_schemas(domains, kind=kind)
    bindings = []
    longest = 0
    implicit = len(tables) == 1 and (domains or kind) and _ORDER.search(text)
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
    mentions = calendar_mentions(text, partial(resolve_calendar, zone=search_timezone(timezone_name)))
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
