"""Bind event-order questions to installed tables before semantic ranking."""

import re
from functools import partial
from unicodedata import normalize

from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import calendar_mentions, resolve_calendar, search_timezone
from continuum.retrieval.opengym_evidence import opengym_view
from continuum.retrieval.structured_query import StructuredQuery
from continuum.retrieval.table_fields import TableView


_ADAPTERS = {"workout": opengym_view}
_ONE = r"[一1][次回条笔场份篇项个]"
_ORDER = re.compile(
    rf"(?P<latest>(?:最近|最后)的?{_ONE}|上[一1]?[次回条笔]|最新(?:的?{_ONE})?)"
    rf"|(?P<earliest>第{_ONE}|首次|最早(?:的?{_ONE})?)"
)
_REQUEST = re.compile(
    r"请问|请|帮我|给我|我想知道|我想|告诉我|查一下|查查|查询|查|看一下|看看|查看|看|列出|显示|"
    r"什么时候|什么时间|哪个时间|哪一天|哪天|哪日|几月几号|几号|几点钟?|何时|日期|时间|"
    r"哪些|哪个|什么|啥|内容|明细|详情|记录|日志|档案|我|的|在|是|了|过|都|呢|啊|呀|和|以及|还有"
)


def _compact(text: str) -> str:
    return re.sub(r"[\s,，。?？!！、]+", "", normalize("NFKC", text).casefold())


def _matches(text: str, names: set[str], *, implicit: bool) -> bool:
    """Consume the whole request. Unknown words may be filters, never discard them."""
    aliases = tuple(sorted(filter(None, names), key=len, reverse=True))
    named = False
    while text:
        if alias := next((word for word in aliases if text.startswith(word)), None):
            named = True
            text = text[len(alias):]
        elif token := _REQUEST.match(text):
            text = text[token.end():]
        else:
            return False
    return named or implicit


def table_query_candidates(
    index: SQLiteReadIndex, question: str, domains: list[str] | None, kind: str | None, timezone_name: str,
) -> list[StructuredQuery]:
    text = _compact(question)
    orders = list(_ORDER.finditer(text))
    if len(orders) != 1:
        return []
    order, = orders
    text = text[:order.start()] + text[order.end():]
    windows = ()
    mentions = calendar_mentions(text, partial(resolve_calendar, zone=search_timezone(timezone_name)))
    if len(mentions) > 1:
        return []
    if mentions:
        date, = mentions
        windows = ((date.start, date.end),)
        text = text[:date.offset] + text[date.end_offset:]

    tables = index.list_table_schemas(domains, kind=kind)
    implicit = len(tables) == 1 and bool(domains or kind)
    plans = []
    for table in tables:
        adapter = _ADAPTERS.get(table.domain)
        view = (adapter(table) if adapter else None) or TableView()
        definition = table.definition
        names = (table.kind, definition.data_schema.get("title", ""), *definition.search_aliases, *view.aliases)
        if _matches(text, {_compact(name) for name in names}, implicit=implicit):
            plans.append(StructuredQuery("list", table.domain, table.kind, windows,
                                         "latest" if order["latest"] else "earliest", (), view=view))
    return plans


def table_choices(candidates: list[StructuredQuery]) -> list[dict[str, str]]:
    return [{"domain": plan.domain, "kind": plan.kind} for plan in candidates]
