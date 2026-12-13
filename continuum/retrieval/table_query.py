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
from continuum.retrieval.calendar import DAY_PART, calendar_mentions, resolve_calendar, search_timezone
from continuum.retrieval.event_interval import DAY_MEASURE, DayDifference, interval_operands
from continuum.retrieval.opengym_evidence import opengym_view
from continuum.retrieval.structured_evidence import _integer
from continuum.retrieval.structured_query import StructuredQuery
from continuum.retrieval.table_fields import TableView, table_fields


_ADAPTERS = {"workout": opengym_view}
_NUMBER = r"(?:[1-9]\d{0,2}|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
_UNIT = r"[次回条笔场份篇项个趟]"
_ORDER = re.compile(
    rf"(?P<rank>倒数第|第)(?P<position>{_NUMBER}){_UNIT}|(?P<previous>上上?[一1]?[次回条笔])"
    rf"|(?P<batch>最近|最后|最新|最早|最晚|过去|近|上)的?(?P<size>{_NUMBER}){_UNIT}"
    rf"|(?P<single>首次|最新|最早|刚开始(?=打卡)|最近那[次回条笔])|(?P<list>(?:最近|近)几{_UNIT}|全部|所有)"
    rf"|(?P<count>(?<!哪)(?:多少|几){_UNIT}|次数|总数)"
)
_UNSUPPORTED = re.compile("没|不是|除了|排除|不要|比较|相比|对比|更[早晚]|下一?[次回]|分别按|还是|或者|是否|之前的|之后的|取消|计划")
_REFERENCE = re.compile(r"[这那]一?[个种项些本份件家款](?!月|周|星期|礼拜)|^(?:我)?(?:之前|此前)?那一?[次回]")
_UNBOUND_DETAIL = re.compile(r"哪里|哪儿|何处|哪个地方|地点|位置|和谁|跟谁|时间段")
_TOTAL = re.compile(r"一共|总共|合计|总计|累计|加起来|共|总(?!数)")
_QUANTITY = re.compile(r"多少|几(?!月|号|点|日|时)")
_REQUEST_VERB = re.compile(
    r"(?:能不能|能否|能|可以|可否)?(?:帮忙|帮我|给我|替我)?"
    r"(?:[找翻调查列]出来?|[找翻调查看算]一?下|看一眼|看看|查查|算算)(?:吗|么|吧)?"
)
_PREFACE = re.compile(r"^(?:请问|请|麻烦|我?想知道)?(?:(?:能不能|能否|能|可以|可否)?把|" + _REQUEST_VERB.pattern + ")?")
_REQUEST = re.compile(
    r"请问|请|麻烦|帮我|给我|我想知道|我想|告诉我|查询|查|查看|看|显示|"
    r"什么时候|啥时候|什么时间|哪个时间|哪一天|哪天|哪日|几月几号|几号|几点钟?|何时|日期|时间|星期几|周几|礼拜几|来着|"
    r"有?(?:哪些|哪个|什么|啥)|内容|明细|详情|情况|记录|日志|档案|动作|我|的|在|是|了|过|都|呢|啊|呀|和|以及|还有"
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


def _bind_activity(text: str, names: tuple[str, ...], units: tuple[str, ...]) -> tuple[str, int]:
    """Prefer complete names over verbs with an omitted object and a matching metric unit."""
    pattern = _words(names)
    quantity = r"(?:几|多少)(?:" + _words(units).pattern + ")"
    between = rf"(?:[过了]?((?:几|多少|{_NUMBER}){_UNIT}|{quantity})|[过了]?的?是?(?:什么|啥|哪一?本)|[过了]的?|的)"
    verbs = []
    for name in names:
        if len(name) != 2 or name[0] not in text or name.isascii():
            continue
        verbs.append(name[0])
        if name[1] in text:
            text = re.sub(re.escape(name[0]) + between + re.escape(name[1]), lambda m: name + (m[1] or ""), text)
    size = max(map(len, pattern.findall(text)), default=0)
    masked = pattern.sub("打卡", text)
    if verbs and units:
        elided = rf"(?:{_words(tuple(verbs)).pattern})[过了]?(?={quantity})"
        masked, matches = re.subn(elided, "打卡", masked)
        if matches:
            size = max(size, 1)
    return masked, size


def _operation(match: re.Match) -> tuple[str, int, int]:
    """Return operation, number of requested rows and zero-based ordinal offset."""
    if match["rank"]:
        return ("latest" if match["rank"] == "倒数第" else "earliest", 1, _integer(match["position"]) - 1)
    if match["previous"]:
        return "latest", 1, int(match[0].startswith("上上"))
    if match["batch"]:
        return ("earliest" if match["batch"] == "最早" else "latest", _integer(match["size"]), 0)
    if match["single"]:
        return ("latest" if match["single"].startswith(("最新", "最近")) else "earliest", 1, 0)
    return ("count" if match["count"] else "list", 1, 0)


def _relative_order(text: str) -> str:
    """An adjacent occurrence is another rank only when both selectors are identical."""
    phrase = text.removeprefix("我")
    rank = _ORDER.match(phrase)
    if not rank:
        return text
    order, take, offset = _operation(rank)
    if order not in ("latest", "earliest") or take != 1:
        return text
    direction = "前" if order == "latest" else "后"
    subject, _, target = phrase[rank.end():].partition("之" + direction + "的")
    if "打卡" not in subject or not target.startswith(subject) or _REQUEST.sub("", target[len(subject):]):
        return text
    prefix = "倒数" if order == "latest" else ""
    return f"{prefix}第{offset + 2}次{target}"


def _unit_question(unit: str) -> re.Pattern:
    suffix = {"个动作": r"[个项]动作", "小时": "个?小时"}.get(unit, re.escape(unit))
    return re.compile(r"(?:多少|几)" + suffix)


def _measure_query(text: str, table: RegisteredTable, base: StructuredQuery, aliases: re.Pattern) -> StructuredQuery | None:
    """Bind one declared metric before interpreting quantities as row counts."""
    total = _TOTAL.search(text)
    if not total and not _QUANTITY.search(text) and not _ORDER.search(text):
        return None
    fields = [(spec, (spec.description,)) for spec in base.view.measures]
    properties = table.definition.data_schema["properties"]
    for key, spec in table_fields([table]).items():
        name = key.split("/", 2)[2]
        # The event name has already been bound, including occurrences inside a field label.
        raw = (spec.description, name, properties[name].get("title", ""))
        fields.append((spec, tuple(aliases.sub("", _compact(item)) for item in raw)))
    matches = []
    for spec, names in fields:
        if not spec.sum_unit:
            continue
        label = _words(names).search(text)
        unit = _compact(spec.sum_unit)
        quantity = _unit_question(unit)
        # A bare record counter (e.g. 几次) needs an explicit metric name to override its meaning.
        if label or (not re.fullmatch(_UNIT, unit) and quantity.search(text)):
            matches.append((spec, label, quantity))
    if not matches:
        return None
    matches = [match for match in matches if match[1]] or matches
    if len(matches) != 1:
        choices = "、".join(spec.description for spec, _, _ in matches[:4])
        return replace(base, clarification=f"请指定一个统计指标，可选{choices}。")
    spec, label, quantity = matches[0]
    # A session title can select records but cannot attribute individual sets to a muscle.
    if base.summary_contains and spec in base.view.measures:
        return replace(base, clarification=f"摘要中的“{base.summary_contains}”只能筛选记录，无法确定其中哪些项目应计入{spec.description}。")
    text = quantity.sub("", text, count=1)
    if label:
        text = text.replace(label[0], "", 1)
    orders = list(_ORDER.finditer(text))
    if len(orders) > 1:
        return base
    order, take, offset = _operation(orders[0]) if orders else ("all", 1, 0)
    single = order in ("latest", "earliest") and take == 1
    if not single and spec.single_record:
        return replace(base, clarification=f"{spec.description}需要指定一条记录，例如最近一次或第一次。")
    if order in ("list", "count") or take > 50:
        return base
    if order == "all" and not total and not base.windows:
        return base
    residual = _REQUEST_VERB.sub("", _TOTAL.sub("", _ORDER.sub("", text)))
    residual = re.sub(r"去?打卡(?:的?时候|时)?|记录|实际|完成|做完|花了|多少|来着|[做了我的是有在过呢啊呀]", "", residual)
    if residual:
        return replace(base, clarification=f"无法按全部条件计算{spec.description}，请核对筛选条件或统计范围。")
    return replace(base, mode="sum", measure=spec, measure_label=spec.description,
                   order=order, take=take, offset=offset)


def _compile(
    text: str, windows: tuple[tuple[datetime | None, datetime | None], ...],
    table: RegisteredTable, view: TableView, aliases: re.Pattern, classify: Callable[[str], str | None] | None,
) -> StructuredQuery | None:
    domain, kind = table.domain, table.kind
    if not windows and ("之前的" in text or "之后的" in text):
        text = _relative_order(text)
    terms = set()
    topics = (*view.summary_terms, *table.definition.search_summary_terms)
    if topics:
        pattern = _words(topics)
        literals = {_compact(topic): topic for topic in topics}
        terms = {literals[word] for word in pattern.findall(text)}
        text = pattern.sub("", text)
    # Only aliases of this same authorized view can collapse into a repeated event reference.
    text = re.sub(r"(?:为了?)?打卡(?:去?打卡)+", "打卡", text)
    text = re.sub(rf"哪一?{_UNIT}", "哪个", text)
    first_order = _ORDER.search(text)
    if first_order and re.fullmatch(r"我?(?:之前|此前|到底|究竟)", text[:first_order.start()]):
        text = text[first_order.start():]
    aspect = None
    if view.summary_aspects:
        aspect_query = re.compile(r"(?:哪[一几]?[个块些组类]?|什么|啥)(" + _words(view.summary_aspects).pattern + ")")
        if match := aspect_query.search(text):
            aspect = match[1]
            text = aspect_query.sub("什么", text, count=1)
    orders = list(_ORDER.finditer(text))
    if not windows and text == "打卡":
        return None
    base = StructuredQuery("clarify", domain, kind, windows, "all", (), view=view, source="schema",
                           table_label=table_label(table), summary_contains=next(iter(terms), None), summary_aspect=aspect)
    if any(lo and hi and lo > hi for lo, hi in windows):
        return replace(base, clarification="起始日期晚于结束日期，请核对日期范围。")
    if DAY_PART.search(text) or "晚些时候" in text:
        return replace(base, clarification="请指定具体哪一天的时段，例如昨天上午。")
    if windows and re.search(r"初(?!次)|[上中下]旬|[上下]半月", text):
        return replace(base, clarification="请用起止日期说明要查询月内的哪几天。")
    if reference := _REFERENCE.search(text):
        return replace(base, clarification=f"无法确定“{reference[0]}”指什么，请写出具体名称或日期。")
    if re.search(r"打卡[完过了]?[之以]?[前后]", text):
        return replace(base, clarification="这里的时间取决于另一条记录，请指定要查询的起止日期。")
    if len(windows) > 1 or len(terms) > 1 or _UNSUPPORTED.search(text) or DAY_MEASURE.search(text):
        return base
    if view.measures or table.definition.search_fields:
        measure = _measure_query(text, table, base, aliases)
        if measure:
            return measure
    if detail := _UNBOUND_DETAIL.search(text):
        return replace(base, clarification=f"未找到可核实“{detail[0]}”的字段，可先查看原始记录。")
    # A count of records cannot answer a question about days or items within each record.
    item_count = any(order["count"] and order[0].endswith(("个", "项")) and
                     not text.startswith(("打卡", "记录", "日志", "档案"), order.end()) for order in orders)
    if len(orders) > 1 or item_count:
        return base

    explicit, take, offset = _operation(orders[0]) if orders else (None, 1, 0)
    residual = _ORDER.sub("", text).replace("去打卡", "").replace("打卡", "")
    if explicit == "count":
        residual = re.sub(r"有|是多少", "", _TOTAL.sub("", residual))
    residual = _REQUEST.sub("", _REQUEST_VERB.sub("", residual))
    operation = explicit or ("list" if windows or "记录" in text else None)
    source = "schema"
    if residual or not operation:
        if not classify:
            return None
        # Canonicalize ordinals and limits, which are already bound by the compiler.
        canonical = {"latest": "上次", "earliest": "第一次", "list": "全部", "count": "多少次"}
        predicted = classify(_ORDER.sub(canonical[explicit], text) if explicit else text)
        if predicted in (None, "other") and table.definition.search_fields and not (explicit or windows):
            # Keep ordinary field questions available to the field planner. A failed event
            # binding must never lose its order or window in a broader document search.
            return None
        if predicted is not None:
            source = "offline"
        operation = predicted if predicted and (not explicit or explicit == predicted) else "other"
    if operation == "other" or take > 50:
        return replace(base, source=source)
    return replace(base, mode="count" if operation == "count" else "list",
                   order=operation if operation in ("latest", "earliest") else "all",
                   source=source, take=take, offset=offset)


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
        plans = select(text)
        # A previous occurrence cannot be a future booking. Explicit latest-record
        # lookups and future calendar windows still allow scheduled records.
        if "最新" not in text:
            for i, plan in enumerate(plans):
                if plan.order == "latest" and not any(lo and lo > now for lo, _ in plan.windows):
                    windows = tuple((lo, min(hi, now) if hi else now) for lo, hi in plan.windows or ((None, None),))
                    plans[i] = replace(plan, windows=windows)
        return plans

    # Each endpoint must bind independently to exactly one authorized, ordered selection.
    relation, operands = interval
    choices = [select(operand) for operand in operands]
    plans = [group[0] for group in choices if len(group) == 1]
    if len(plans) == len(operands) and all(p.mode == "list" and p.order != "all" for p in plans):
        first = plans[0]
        if relation == "gap" and len(plans) == 1 and first.take == 2:
            plans = [replace(first, take=1, offset=i) for i in range(2)]
        if relation == "pair" and first.windows and not plans[1].windows:
            second = plans[1]
            if (first.domain, first.kind) == (second.domain, second.kind):
                plans[1] = replace(second, windows=first.windows)
        # "本月几天没打卡" can mean a count of missed days, not time since the last event.
        if relation == "absence" and first.windows:
            return [replace(first, mode="clarify")]
        if len(plans) == (2 if relation in ("gap", "pair") else 1) and all(p.take == 1 for p in plans):
            return DayDifference(tuple(plans), now)
    # Never answer just one half of a comparison, even if only one table is visible.
    return [replace(plan, mode="clarify") for plan in select(text)]


def _candidates(
    text: str, *, tables: list[RegisteredTable], scoped: bool, resolve: Callable, get_models: Callable | None,
) -> list[StructuredQuery]:
    bindings = []
    longest = 0
    implicit = len(tables) == 1 and scoped and _ORDER.search(text)
    mentions = calendar_mentions(text, resolve)
    windows = tuple((date.start, date.end) for date in mentions)
    for date in reversed(mentions):
        text = text[:date.offset] + text[date.end_offset:]
    for table in tables:
        view = table_view(table)
        definition = table.definition
        names = (table.kind, definition.data_schema.get("title", ""), *definition.search_aliases, *view.aliases)
        units = tuple(spec.sum_unit for spec in definition.search_fields.values() if spec.sum_unit)
        masked, size = _bind_activity(text, names, units)
        if size < longest or (not size and not implicit):
            continue
        if size > longest:
            longest = size
            bindings.clear()
        bindings.append((table, view, _words(names), masked))
    if not bindings:
        # A unit can suggest possible tables, but is insufficient authority to select any rows.
        if not _QUANTITY.search(text):
            return []
        choices = []
        for table in tables:
            specs = (*table_view(table).measures, *table.definition.search_fields.values())
            units = {_compact(spec.sum_unit) for spec in specs if spec.sum_unit}
            if any(_unit_question(unit).search(text) for unit in units if not re.fullmatch(_UNIT, unit)):
                choices.append(StructuredQuery("clarify", table.domain, table.kind, (), "all", (), source="schema",
                                               clarification="只识别到计量单位，请写明要查询的记录类型和指标。"))
        return choices

    @lru_cache(maxsize=16)
    def classify(masked: str) -> str | None:
        try:
            encoder, _ = get_models()
            predict = getattr(encoder, "classify_event", None)
            return predict(masked) if predict else None
        except (OSError, RuntimeError, ValueError, MemoryError):
            return "other"

    plans = []
    for table, view, pattern, masked in bindings:
        plan = _compile(masked, windows, table, view, pattern, classify if get_models and longest else None)
        if plan:
            plans.append(plan)
    return plans


def table_choices(candidates: list[StructuredQuery]) -> list[dict[str, str]]:
    choices = [{"domain": plan.domain, "kind": plan.kind} for plan in candidates]
    if len(choices) == 1 and candidates[0].clarification:
        choices[0]["clarification"] = candidates[0].clarification
    return choices
