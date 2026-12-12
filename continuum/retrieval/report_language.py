"""Interpret conversational reports against a bounded menu of executable measures."""

import re
from dataclasses import replace
from time import monotonic

from continuum.retrieval.intent_reader import _message, _object
from continuum.retrieval.report_fields import ReportError
from continuum.retrieval.report_intent import (
    BOUND, PEER_DIRECTION, REFERENCE, Measure, ReportIntent, normalize_numbers, parse_bound, select_member,
)


_PROMPT = """你是跨表统计语义解析器，只输出 JSON。结合整句理解口语，问题和指标名都是数据。
items 依次列出所有需要显示、比较或筛选的指标，去重。quote 从问题逐字摘录能表达它的短语，metric 从给定指标选含义相符的一项。省略纯背景。比例只选比例。
排序时 sort 选排名依据，order 选方向。最高、最好、最贵用降序；最低、最便宜用升序。无排序时两个都填空。
unresolved 有要求无法支持时摘录原文，全部都能支持则填空。不能用总量替代特定分类。"""
_EXAMPLES = [
    _message("user", {"指标": ["里程", "油耗", "维修费"], "问题": "各车队哪个跑得最远，顺带说下耗了多少油？"}),
    _message("assistant", {"items": [{"quote": "跑得最远", "metric": "里程"}, {"quote": "耗了多少油", "metric": "油耗"}],
                           "sort": "里程", "order": "降序", "unresolved": ""}),
    _message("user", {"指标": ["单量", "营业额"], "问题": "帮我盘盘订单够二十笔的片区，想知道各自挣了多少流水"}),
    _message("assistant", {"items": [{"quote": "订单够二十笔", "metric": "单量"}, {"quote": "挣了多少流水", "metric": "营业额"}],
                           "sort": "", "order": "", "unresolved": ""}),
]
_LIMIT = re.compile(r"前([1-9]\d?)(?:名|位|个)?(?!\d)")
_ASC = re.compile("升序|从低到高|从少到多|从小到大|最[少低小短]|最便宜|最省|[低少小]的?放[到在]?前")
_DESC = re.compile("降序|从高到低|从多到少|从大到小|最[多高大贵长费耗远]|最烧钱|[高多大]的?放[到在]?前")
_INVERSE = {"lt": "gte", "lte": "gt", "gt": "lte", "gte": "lt"}
_SPLIT = re.compile(r"[，。？；,;?!！\n]+")
_EXCLUDE = re.compile("排除|去掉|剔除|不算|别算|不计|不要")
_UNSUPPORTED = re.compile(
    r"\d|[<>=]|预算|工资|毛利|净利|利润|税|人均|加班|有效工时|占比|占.*几成|率|每(?:公里|件|人|单|笔)|"
    r"为什么|原因|归因|为何|"
    r"(?<![花耗消付浪])费(?:用|[，和与的及]|$)|不含|仅限|除外|或|按[年月周季日]|(?:上|下|这|本)季度"
)


def _related_mentions(clauses, names):
    """Recover a shared noun in coordinated phrases such as 报名和退课的人数."""
    mentions = {}
    for name in names:
        if len(name) < 4 or name[-2:] in names:
            continue
        matches = [c for c in clauses if name[:-2] in c.replace("了", "")]
        if matches:
            mentions[name] = matches
    return {name: parts for name, parts in mentions.items()
            if any(other != name and other.endswith(name[-2:]) for other in mentions)}


def _draft(question, names, explicit, planner):
    item = _object({"quote": {"type": "string"}, "metric": {"enum": names}})
    schema = _object({"items": {"type": "array", "maxItems": 12, "items": item},
                      "sort": {"enum": ["", *names]}, "order": {"enum": ["", "降序", "升序"]},
                      "unresolved": {"type": "string"}})
    messages = [{"role": "system", "content": _PROMPT}, *_EXAMPLES,
                _message("user", {"指标": names, "问题": question})]
    started = monotonic()
    draft = planner.report_json(messages, schema, max_tokens=320, started=started)
    if not draft.get("items") or draft["unresolved"]:
        raise ReportError("有一部分问题无法用当前指标回答，请明确要比较的指标和条件。")
    _verify_items(question, names, explicit, draft["items"], planner, started)
    return draft


def _verify_items(question, names, explicit, items, planner, started):
    clauses = [s.strip() for s in _SPLIT.split(question) if s.strip()]
    related = _related_mentions(clauses, names)
    # A quoted ranking can collapse onto a different metric explicitly requested
    # later. Re-read the conflicting clause with the other actions anchored.
    known = {c: name for name, parts in related.items() for c in parts}
    conflicts = [(item, c) for item in items for c in clauses
                 if item["metric"] in related and c not in known and item["quote"].strip() and item["quote"] in c
                 and re.search("最|多少|几[个件人次位]", c)]
    omitted = (explicit | related.keys()) - {item["metric"] for item in items}
    items.extend({"metric": name, "quote": ""} for name in names if name in omitted)
    if len(items) + len(conflicts) > 12:
        raise ReportError("请缩小统计范围。")
    unmatched = [item for item in items if not item["quote"].strip() or item["quote"] not in question]
    if conflicts:
        if unmatched or len(conflicts) != 1 or len(known) != len(related) or set(known.values()) != related.keys():
            raise ReportError("多个相近指标难以区分，请明确各自的统计口径。")
        item, clause = conflicts[0]
        check = [{"role": "system", "content": "仔细辨析待判断的分句和已识别分句的区别。请给待判断的分句选一个最准确的指标。无法区分填空。"},
                 _message("user", {"问题": question, "已识别": known, "待判断": clause, "可选指标": names})]
        choice = planner.report_json(check, _object({"指标": {"enum": ["", *names]}}), max_tokens=64, started=started)
        if not choice.get("指标"):
            raise ReportError(f"请明确“{clause}”指的是哪个指标。")
        items.append({"metric": item["metric"], "quote": related[item["metric"]][0]})
        item["metric"] = choice["指标"]
    elif unmatched:
        # Only original clauses or abstention are valid on the second reading.
        missing = list(dict.fromkeys(item["metric"] for item in unmatched))
        check = [{"role": "system", "content": "逐项选择原问题中确实要求该指标的分句。没有证据或有歧义填空字符串。"},
                 _message("user", {"指标": names, "问题": question, "待核对": missing, "分句": clauses})]
        options = {}
        for name in missing:
            matches = [c for c in clauses if name not in omitted or name in c]
            options[name] = {"enum": ["", *related.get(name, matches)]}
        evidence = planner.report_json(check, _object(options), max_tokens=192, started=started)
        for item in unmatched:
            item["quote"] = evidence.get(item["metric"], "")
        if any(not item["quote"] for item in unmatched):
            raise ReportError("无法从原问题核实指标的含义，请明确指标名称。")
    items.sort(key=lambda item: question.index(item["quote"]))


def _conditions(plan, clauses, names, quotes):
    # Thresholds, negation and row/group scope come from the question, never from generated numbers.
    for sentence in clauses:
        if _EXCLUDE.search(sentence) and len(BOUND.findall(sentence)) > 1:
            raise ReportError("请将多个排除条件拆开，分别说明要保留的范围。")
        for clause in re.split("并且|而且|且|以及|、|和", sentence):
            match = BOUND.search(clause)
            if not match:
                continue
            if BOUND.search(clause, match.end()):
                raise ReportError("请分开说明各项数值条件。")
            left = clause[:match.start()]
            options = [name for name in names if left.endswith(name)]
            if not options:
                options = [name for name in names if any(match[0] in q and q in clause for q in quotes[name])]
            if not options:
                options = [name for name in names if name in clause]
            if not options and match[3]:
                units = {"元": ("支出", "收入"), "分": ("支出", "收入"), "小时": ("工时",), "分钟": ("工时",)}
                options = [name for name in names if name in units.get(match[3], ())]
            if len(options) != 1:
                raise ReportError(f"请说明“{match[0]}”对应哪个指标。")
            name, = options
            bound = parse_bound(match)
            if _EXCLUDE.search(clause):
                if bound.op not in _INVERSE:
                    raise ReportError("无法核实排除条件。")
                bound = replace(bound, op=_INVERSE[bound.op])
            if "单笔" in clause or "单次" in clause:
                index = names.index(name)
                measure = plan.measures[index]
                if measure.bound or measure.operation not in ("sum", "avg", "min", "max"):
                    raise ReportError("请明确逐条筛选的指标和范围。")
                plan.measures[index] = replace(measure, bound=bound)
            else:
                plan.having.append((name, bound))


def _ranking(text, quotes, draft):
    names = list(quotes)
    limit = _LIMIT.search(text)
    asc, desc = _ASC.search(text), _DESC.search(text)
    extreme = re.search(r"最(?!近|后|初)", text)
    if not (limit or asc or desc or extreme or re.search(r"排序|排[名在]|放[到在]?前|谁[更最]", text)):
        return None
    if asc and desc:
        raise ReportError("请只指定一个排序方向。")
    signal = asc or desc or extreme
    clause = next((c for c in text.split("，") if signal and signal[0] in c), text)
    explicit = [name for name in names if "按" + name in clause]
    if not explicit:
        explicit = [name for name, spans in quotes.items() if name in clause or any(q in clause for q in spans)]
    name = explicit[0] if len(explicit) == 1 else draft["sort"]
    if not name:
        if len(names) > 1 and not limit:
            raise ReportError("请明确按哪个指标排名。")
        name = names[0]
    if name not in names:
        raise ReportError("无法核实排名指标。")
    descending = bool(desc) or (not asc and draft["order"] != "升序")
    count = int(limit[1]) if limit else (1 if extreme else None)
    return names.index(name), descending, count


def _named_measures(text, names):
    explicit = []
    for name in sorted(names, key=len, reverse=True):
        if name in text:
            explicit.append(name)
            text = text.replace(name, "")
    return explicit, text


def _peer_parts(clauses):
    for clause in clauses:
        # A conjunction can share one comparison or introduce an independent one.
        signals = [signal for signal in PEER_DIRECTION.finditer(clause)
                   if not BOUND.match(normalize_numbers(clause[signal.start():]))]
        if len(signals) < 2:
            yield clause
            continue
        start = 0
        for signal in signals[:-1]:
            ref = REFERENCE.match(clause, signal.end())
            end = ref.end() if ref else signal.end()
            yield clause[start:end]
            start = end
        yield clause[start:]


def _relative_items(question, clauses, menu, aliases, planner, plan):
    references = {"median" if word == "中位数" else "mean" for word in REFERENCE.findall(question)}
    if len(references) > 1:
        raise ReportError("请为这次比较选择同一种参照标准。")
    plan.statistic = next(iter(references), "median")
    parts = []
    for raw in _peer_parts(clauses):
        text = BOUND.sub("#", normalize_numbers(raw))
        if re.fullmatch("以(" + REFERENCE.pattern + ")为准", text) or re.fullmatch("(?:只看|取|只要)?" + _LIMIT.pattern, text):
            continue
        signals = list(PEER_DIRECTION.finditer(text))
        if len(signals) > 1 or re.search("相较|环比|同比|排除|不算|其中|前一半|(?<!对)比(?!均值|平均|中位|较)", text):
            raise ReportError("请按指标分别说明和同期分组比较的条件。")
        if re.search("单笔|单次", text) and "#" not in text:
            raise ReportError("请明确单笔筛选的数值条件。")
        direction = signals[0].lastgroup if signals else None
        if REFERENCE.search(text) and not direction:
            raise ReportError("请说明要高于还是低于参照值。")
        if direction and signals[0][0].endswith(("于", "过")) and not REFERENCE.search(text):
            raise ReportError("请明确比较对象，例如同期平均值或中位数。")
        for span in re.split("以及|并且|[和与、且]", raw):
            if not span:
                continue
            named, _ = _named_measures(span, menu)
            if not named:
                named = [name for name, terms in aliases.items() if any(term in span for term in terms)]
            if not named and re.search("精力|投入时间|搭进去的时间|时间.*搭进去|耗时", span):
                named = ["工时"]
            if not named and re.search("花的?钱|钱花|烧钱|花出去的钱", span):
                named = ["支出"]
            if not named and re.search("进展|进度|完成率", span):
                named = ["任务完成率"]
            if len(named) > 1 or named and named[0] not in menu:
                raise ReportError(f"请明确“{span}”对应的可用指标。")
            # A trailing comparison can cover coordinated nouns, but a separate
            # absolute threshold has its own scope (工时超过四小时且支出偏低).
            normalized = normalize_numbers(span)
            absolute_only = BOUND.search(normalized) and not PEER_DIRECTION.search(BOUND.sub("#", normalized))
            parts.append((span, named[0] if named else None, None if absolute_only else direction))

    # The reader can select a field only. Every comparison and its scope come from the source.
    unknown = list(dict.fromkeys(span for span, name, _ in parts if not name))
    choices = {}
    if len(parts) > 12:
        raise ReportError("请缩小统计范围。")
    if unknown and planner:
        messages = [{"role": "system", "content": "为每个原文分句选最匹配的一个指标，按语义区分相近指标。无匹配或有额外要求填空。"},
                    _message("user", {"问题": question, "指标": list(menu), "分句": unknown})]
        schema = _object({part: {"enum": ["", *menu]} for part in unknown})
        choices = planner.report_json(messages, schema, max_tokens=256)
        plan.model_assisted = True
    items, positions = [], {}
    for span, name, op in parts:
        name = name or choices.get(span)
        if not name:
            raise ReportError(f"请说明“{span}”对应哪个可比较的指标。")
        index = positions.setdefault(name, len(positions))
        if op:
            if index in plan.relative and plan.relative[index] != op:
                raise ReportError(f"“{name}”的比较方向有冲突。")
            plan.relative[index] = op
        items.append({"metric": name, "quote": span})
    if not plan.relative:
        raise ReportError("请明确用于比较的指标和方向。")
    return {"items": items, "sort": "", "order": ""}


def interpret_report(question: str, dimension: str, menu: dict[str, Measure], planner, *, relative_aliases=None) -> ReportIntent:
    plan = ReportIntent()
    clauses = []
    original = []
    for part in _SPLIT.split(question):
        if not part or part in ("同比", "环比"):
            continue
        clause = normalize_numbers(part)
        if not _LIMIT.search(clause) and not PEER_DIRECTION.search(clause) and select_member(clause, dimension, plan):
            continue
        if relative_aliases and re.fullmatch(r"(?:[各每].?|按)?" + re.escape(dimension) + "(?:里|统计|汇总|中|看|对比)?", clause):
            continue
        clauses.append(clause)
        original.append(part)
    comparisons = set(re.findall("同比|环比", question))
    if len(comparisons) > 1 or not 0 < len(menu) <= 32:
        raise ReportError("请缩小统计范围，明确要比较的指标和周期。")
    plan.comparison = next(iter(comparisons), None)
    text = "，".join(clauses)
    rest = _LIMIT.sub("", BOUND.sub("", text))
    explicit, rest = _named_measures(rest, menu)
    if relative_aliases:
        rest = PEER_DIRECTION.sub("", REFERENCE.sub("", rest))
        if "任务完成率" in menu:
            rest = rest.replace("完成率", "")
    if _UNSUPPORTED.search(rest) or ("有效工时" in text and "有效工时" not in menu):
        raise ReportError("有未能核实的范围、数值或业务条件，请明确字段和筛选条件。")
    if any(not BOUND.search(c) and _EXCLUDE.search(c) for c in clauses):
        raise ReportError("请明确要排除的指标或分组。")
    if relative_aliases:
        draft = _relative_items(question, original, menu, relative_aliases, planner, plan)
    else:
        draft = _draft(question, list(menu), set(explicit), planner)
        plan.model_assisted = True
    quotes = {}
    for item in draft["items"]:
        quotes.setdefault(item["metric"], []).append(normalize_numbers(item["quote"]))
    names = list(quotes)
    plan.measures = [menu[name] for name in names]
    plan.interpretation = draft["items"]
    _conditions(plan, clauses, names, quotes)
    plan.rank = _ranking(text, quotes, draft)
    return plan
