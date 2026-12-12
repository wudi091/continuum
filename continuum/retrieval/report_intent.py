"""Parse report operators independently of data binding and model field selection."""

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import partial

from continuum.retrieval.calendar import _decimal, calendar_mentions, resolve_calendar
from continuum.retrieval.report_fields import ReportError, fields, subject, table_subjects


_GROUP = re.compile(r"(?:按|各个?|每个?|哪一?个|不同)(\w{1,18}?)(?=分别|来?统计|来?汇总|分组|对比|的|[，,、 ])")
_DIMENSIONS = ("项目", "客户", "账户", "分类", "团队", "成员", "部门")
_COMMON = re.compile(r"(?:按|各个?|每个?|哪些|哪一?个|不同)(" + "|".join(_DIMENSIONS) + ")")
_NAMED = re.compile(r"(?:只看|仅看|仅统计|只统计)([^，。？,、\s]+?)(项目|客户|账户|团队|部门)(?=的|[，, ])")
_REVERSE = re.compile(r"的(项目|客户|账户|团队|部门)(?:是)?哪一?个")
_RANK = re.compile(r"最[多高大少低小长短]|最(?=费|耗|烧|省)|前([1-9]\d?)名?")
_SORT = re.compile(r"(?:从|由)(高到低|低到高|多到少|少到多)(?:排列|排序)?|降序|升序")
_OPERATORS = {"超过": "gt", "大于": "gt", "高于": "gt", ">": "gt", "低于": "lt", "少于": "lt",
              "没到": "lt", "未满": "lt", "不够": "lt", "达到": "gte", "满": "gte", "够": "gte", "多于": "gt",
              "≥": "gte", "≤": "lte",
              "不到": "lt", "不足": "lt", "不满": "lt", "不少于": "gte", "大于等于": "gte", "小于等于": "lte",
              "小于": "lt", "<": "lt", "不低于": "gte", "至少": "gte", ">=": "gte",
              "不超过": "lte", "不高于": "lte", "不多于": "lte", "至多": "lte", "<=": "lte", "等于": "eq", "=": "eq"}
_OPERATOR = "|".join(sorted(_OPERATORS, key=len, reverse=True))
BOUND = re.compile(rf"({_OPERATOR})(-?\d+(?:\.\d+)?)(?![\d.万亿千百十点])(小时|分钟|元|分|笔|项|个|%)?")
_OPERATIONS = {"最大": "max", "最高": "max", "最多": "max", "最小": "min", "最低": "min", "最少": "min"}
_SINGLE = re.compile(r"(最大|最高|最多|最小|最低|最少)(?:的)?(?:单笔|单次)|(?:单笔|单次)(最大|最高|最多|最小|最低|最少)")
_COMMON_GROUP = r"(?:项目|客户|团队|部门|账户)"
_TOP = re.compile(r"(?:只看|只要|取)?前([1-9]\d?|[一二三四五六七八九十])名?")
_NUMBER = r"[零〇一二两三四五六七八九十百千]+"
_VALUE = rf"(?:\d+(?:\.\d+)?|{_NUMBER}(?:点[零〇一二两三四五六七八九]+)?)(?:[万亿](?:{_NUMBER})?)?"
_QUANTITY = re.compile(rf"({_OPERATOR})({_VALUE})|({_VALUE})(?=个?小时|分钟|块(?!儿)|元|人|名|位|笔|项|%|以上|以下|以内)")
_POSTFIX = re.compile(r"在?(-?\d+(?:\.\d+)?(?:小时|分钟|元|分|笔|项|个|人|次|件|%)?)(以上|以下|以内)")
_ANALYTIC = re.compile(r"汇总|统计|分组|对比|比较|最(?!近|后|初)|前\d+|工时|时数|时长|支出|金额|多少|合计|开销|花费|收入|"
                       r"完成率|几成|多久|排行|排序|各自|分别|算[一下算]|以上|以下|以内|" + _OPERATOR)
REFERENCE = re.compile(r"中位数|均值|平均(?:值|水平|数|线)")
_REFERENCE_CHANGE = re.compile(r"(?:改|换|切换)(?:用|成|按|到)?(" + REFERENCE.pattern + r")(?:来)?(?:比较|算|看)?")
PEER_DIRECTION = re.compile(
    r"(?![高低少多大小]的?(?:放|排))"
    r"(?:"
    r"(?P<gte>不低于?|不少于)|(?P<lte>不高于?|不多于?|不超过)|"
    r"(?P<gt>高于|多于|超过|大于|不少|[偏较挺很][多高大长]|(?<=得)[多高长]|"
    r"(?<![最到从由多不])[高多大长](?=[，,、。？?但而却又的]|$))|"
    r"(?P<lt>低于|少于|小于|[偏较很][少低小短慢]|(?<=得)[少低短慢]|没什么|"
    r"(?<![最到从由多不])[低少小短慢](?=[，,、。？?但而却又的]|$)))")


@dataclass(frozen=True)
class Bound:
    op: str
    value: int | float
    unit: str


@dataclass(frozen=True)
class Measure:
    phrase: str
    operation: str = "sum"
    state: str | None = None
    bound: Bound | None = None


@dataclass
class ReportIntent:
    measures: list[Measure] = field(default_factory=list)
    rank: tuple[int, bool, int | None] | None = None
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    exclude_categories: list[str] = field(default_factory=list)
    having: list[tuple[str, Bound]] = field(default_factory=list)
    comparison: str | None = None
    interpretation: list[dict[str, str]] = field(default_factory=list)
    relative: dict[int, str] = field(default_factory=dict)
    statistic: str | None = None
    model_assisted: bool = False


def _group(text):
    return _NAMED.search(text) or _COMMON.search(text) or _REVERSE.search(text) or _GROUP.search(text)


def report_dimension(text: str, tables=None) -> str | None:
    catalog = None
    if not _ANALYTIC.search(text) and not _SORT.search(text) and not needs_reference(text):
        if not tables or not re.search("按|各|每", text):
            return None
        catalog = tables()
        if not any(name and name in text for t in catalog for key, spec in fields(t, {"integer", "number"})
                   for name in (key, spec.get("title"), spec.get("description"))):
            return None
    match = _group(text)
    if match:
        return subject(match[match.lastindex])
    if tables and re.search(r"按|每|各|哪|的|最(?!近|后|初)", text):
        return discover_dimension(text, catalog if catalog is not None else tables())
    return None


def needs_reference(text):
    return bool(REFERENCE.search(text) or PEER_DIRECTION.search(text))


def discover_dimension(text, tables):
    """A loose group mention must identify one dimension in the caller's own catalog."""
    candidates = set()
    for table in tables:
        candidates.update(table_subjects(table))
        for key, spec in fields(table, {"string", "integer"}):
            candidates.update((subject(key), subject(spec.get("title", ""))))
            if key in table.definition.search_fields:
                candidates.add(subject(table.definition.search_fields[key].description))
    mentions = [name for name in candidates if len(name) >= 2 and name in text]
    # Leave the classifier to the question, e.g. 每间, 哪条, 各个.
    found = [name for name in mentions if name + "里" in text or name + "之中" in text]
    if not found:
        found = [name for name in mentions if re.search(r"[哪各每]一?[\u4e00-\u9fff]?" + re.escape(name), text)]
    if not found:
        found = [name for name in mentions if name in _DIMENSIONS or "的" + name in text]
    if not found:
        clauses = re.split("[，。？；,;?]", text)
        found = [name for name in mentions if any("按" + name in c and not _SORT.search(c) for c in clauses)]
    return found[0] if len(found) == 1 else None


def _quantity(match):
    raw = match[2] or match[3]
    value, scale, tail = re.split("([万亿])", raw) if re.search("[万亿]", raw) else (raw, "", "")
    number = re.sub(_NUMBER, _decimal, value).replace("点", ".")
    if scale:
        if tail and not re.search("[千百十零〇]", tail):
            raise ReportError("请写明完整的数值和单位。")
        factor = 10000 if scale == "万" else 100000000
        number = format(Decimal(number) * factor + int(re.sub(_NUMBER, _decimal, tail) or 0), "f")
    return (match[1] or "") + number


def normalize_numbers(text):
    text = _QUANTITY.sub(_quantity, re.sub(r"\s+", "", text))
    text = re.sub(r"(?<=\d)块钱?", "元", text)
    text = re.sub(r"(?<=\d)个小时", "小时", text)
    return _POSTFIX.sub(lambda m: ("不少于" if m[2] == "以上" else "不超过") + m[1], text)


def expand_followup(question, previous, zone):
    """Recompile prior text under current grants. Never accept a previous execution plan."""
    part = question.strip(" ？?。").removeprefix("那").removesuffix("呢")
    if not part:
        return question
    if ref := _REFERENCE_CHANGE.fullmatch(part):
        if REFERENCE.search(previous):
            combined = REFERENCE.sub(ref[1], previous)
            if len(combined) > 500:
                raise ValueError("Combined report question is too long")
            return combined
        part = "以" + ref[1] + "为准"
    elif re.match(r"^(?:再|也|另外|顺便|顺带|同时)(?:也|再)?(?:加|带|算|看|列|把|帮|给|按)", part):
        part = re.sub(r"^(?:再|也|另外|顺便|顺带|同时)(?:也|再)?(?:加上?|带上?|算上?|看看?|列出|把)?", "", part)
    elif _SORT.search(part) and re.match("^(?:改|换)按", part) and not _group(part):
        part = re.sub("^(?:改|换|再)按", "按", part)
    elif report_dimension(part):
        return question
    elif part in ("同比", "环比"):
        previous = re.sub("同比|环比", "", previous)
    elif _TOP.fullmatch(part):
        previous = re.sub(r"[，,](?:只看|只要|取)?前[\d一二三四五六七八九十]+名?$", "", previous)
    elif not re.fullmatch(r"(?:只看|只要|仅看|排除|去掉|不含).+|把.+(?:排除|去掉|排除掉)", part):
        try:
            resolve_calendar(part, zone)
        except (ValueError, OverflowError):
            return question
        dates = calendar_mentions(previous, partial(resolve_calendar, zone=zone))
        if len(dates) > 1:
            return question
        if dates:
            date, = dates
            previous = previous[:date.offset] + previous[date.end_offset:]
        else:
            previous = previous.removeprefix("最近")
        part, previous = previous, part
    combined = previous.rstrip(" ，,。！？?!") + "，" + part
    if len(combined) > 500:
        raise ValueError("Combined report question is too long")
    return combined


def parse_bound(match):
    raw = match[2]
    return Bound(_OPERATORS[match[1]], float(raw) if "." in raw else int(raw), match[3] or "")


def _metric(part, plan):
    # A condition on a single source row precedes aggregation. A group threshold follows it.
    bound = None
    if match := BOUND.search(part):
        left, right = part[:match.start()], part[match.end():]
        if "单笔" not in part and "单次" not in part:
            label = re.sub(r"^(?:只要|仅看|只看|筛选|保留|仅保留)|总计|合计", "", left)
            if not label or not re.fullmatch(r"(?:的?" + _COMMON_GROUP + r")?", right):
                raise ReportError("请明确数值条件作用于单笔记录还是汇总结果。")
            plan.having.append((label, parse_bound(match)))
            return
        bound = parse_bound(match)
        part = (left + right).replace("单笔", "").replace("单次", "")
    single = _SINGLE.search(part)
    op = "sum"
    if single:
        op = _OPERATIONS[single[1] or single[2]]
        part = _SINGLE.sub("", part)
    elif "平均" in part:
        op = "avg"
        part = part.replace("平均", "")
    if sort := _SORT.search(part):
        if plan.rank:
            raise ReportError("请指定一个排序指标。")
        part = _SORT.sub("", part).removeprefix("按").removesuffix("排")
        matches = [i for i, m in enumerate(plan.measures) if m.phrase == part]
        if len(matches) > 1:
            raise ReportError("请明确用于排序的指标和计算方式。")
        index = matches[0] if matches else len(plan.measures)
        plan.rank = (index, sort[0] == "降序" or sort[1] in ("高到低", "多到少"), None)
        if matches:
            return
    elif order := _RANK.search(part):
        if plan.rank or _RANK.search(part, order.end()):
            raise ReportError("请指定一个用于排名的指标。")
        descending = order[0] not in ("最少", "最低", "最小", "最短") and "最省" not in part
        plan.rank = (len(plan.measures), descending, int(order[1] or 1))
        part = _RANK.sub("", part)
    phrase = re.sub(r"有?哪些|多少[个件项]?|几[个件项]?|投入了?|总计|累计|各自|又是|[的是了\s]", "", part)
    phrase = re.sub(r"^(?:把|它|还有|全部|所有|总|有|各)+", "", phrase)
    phrase = re.sub(r"^(?:耗|花|用|做|工作)(?:多长时间|小时|工时)$", "工时", phrase)
    phrase = phrase.removesuffix("总额").removesuffix("总数")
    if not phrase or re.search(r"\d|日期|[年月周季]|[<>=]|不含|只看|仅|排除|除外|不要|增长|占比", phrase):
        raise ReportError("未能完整解析条件，请检查日期、单位和筛选范围。")
    if phrase in ("任务完成率", "完成率"):
        measure = Measure("任务", "rate")
    elif "任务" in phrase or phrase == "待办":
        phrase = phrase.replace("没做完", "没完成").replace("未做完", "未完成").replace("没有完成", "没完成")
        if not re.fullmatch(r"(?:还|尚|仍|未完成|没完成|待办|待完成|未完结|已完成|完成|任务|数|个|清单|明细|列表)+", phrase):
            raise ReportError("请明确要统计的任务状态。")
        state = None
        if re.search(r"未完成|没完成|待办|待完成|未完结", phrase):
            state = "planned"
        elif "完成" in phrase:
            state = "completed"
        measure = Measure("任务", "count", state)
    elif phrase.startswith(("每小时", "每工时", "单位工时")):
        measure = Measure(re.sub(r"^(每小时|每工时|单位工时)", "", phrase), "hourly")
    else:
        if re.search(r"每|单笔|单次|比率|率$|与|除以|[/%]|未完成|已完成", phrase):
            raise ReportError("请明确计算公式或单笔计算方式。")
        measure = Measure(phrase, op, bound=bound)
    if measure.operation != op and (bound or op != "sum" and (measure.operation, op) != ("hourly", "avg")):
        raise ReportError("该复合指标不支持此计算条件。")
    plan.measures.append(measure)


def report_window(question, zone, start, end):
    mentions = calendar_mentions(question, partial(resolve_calendar, zone=zone))
    if len(mentions) > 1:
        raise ReportError("请为这次汇总指定一个连续的日期范围。")
    if mentions:
        date, = mentions
        question = question[:date.offset] + question[date.end_offset:]
        start = max((v for v in (start, date.start) if v), default=None)
        end = min((v for v in (end, date.end) if v), default=None)
    elif question.startswith("最近") and not start and not end:
        if re.match(r"最近(?:[\d零〇一二两三四五六七八九十半几]+个?[天周月季年]|一个|一段)", question):
            raise ReportError("请用具体日期或最近多少天指定时间范围。")
        start, end = resolve_calendar("最近30天", zone)
        question = question[2:]
    if start and end and start > end:
        raise ReportError("问题中的日期与筛选范围没有交集。")
    return question.strip(" ，,"), start, end


def select_member(part, dimension, plan):
    part = re.sub(r"^把(.+?)(?:去掉|排除掉?)$", r"排除\1", part)
    member = re.fullmatch(r"(只看|仅看|排除|去掉|不含)(.+)", part)
    if not member or BOUND.search(part):
        return False
    name = member[2].removesuffix(dimension).strip("“”「」\"")
    if member[1] in ("排除", "去掉", "不含") and (name.endswith(("费", "费用", "支出")) or member[1] == "不含"):
        plan.exclude_categories.append(name)
    else:
        if not name or re.search("支出|工时|费$|收入|任务", name):
            raise ReportError("请明确要筛选的分组名称。")
        (plan.exclude if member[1] in ("排除", "去掉") else plan.include).append(name)
    return True


def parse_report(question, dimension):
    group = _group(question)
    if not group or subject(group[group.lastindex]) != dimension:
        raise ReportError("请明确分组字段。")
    plan = ReportIntent()
    if group.re is _NAMED:
        plan.include.append(group[1])
    text = normalize_numbers(question[:group.start()] + question[group.end():])
    if comparison := re.search("同比|环比", text):
        plan.comparison = comparison[0]
        text = text.replace(comparison[0], "")
    text = re.sub(r"请问|帮我|请|看看|查询?|一下|比较|对比|分别|来?统计|来?汇总|分组|总共|一共|合计|列出|显示|\s", "", text)
    for part in re.split(r"以及|[，。？、；,;?和与及\n]+", text):
        if not part:
            continue
        if top := _TOP.fullmatch(part):
            if not plan.measures:
                raise ReportError("请先指定排名指标。")
            limit = int(top[1]) if top[1].isdigit() else "一二三四五六七八九十".index(top[1]) + 1
            idx, descending, _ = plan.rank or (0, True, 1)
            plan.rank = (idx, descending, limit)
            continue
        if not select_member(part, group[group.lastindex], plan):
            _metric(part, plan)
    if not 1 <= len(plan.measures) <= 12:
        raise ReportError("请指定要统计的指标。")
    return plan
