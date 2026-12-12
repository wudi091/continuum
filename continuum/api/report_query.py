"""Compile grouped natural-language questions into the same requests as the report editor."""

import re
from calendar import monthrange
from collections import defaultdict
from datetime import time, timedelta
from decimal import Decimal
from fractions import Fraction
from math import isfinite

from pydantic import BaseModel, ValidationError

from continuum.api.aggregation import AggregateRequest, DetailPage, Metric, PeerFilter, Ratio, aggregate
from continuum.retrieval.calendar import search_bound, search_timezone
from continuum.retrieval.relations import GroupSelectionError
from continuum.retrieval.report_fields import ReportError, Route, fields, routes, table_subjects
from continuum.retrieval.report_intent import (
    BOUND, REFERENCE, Measure, discover_dimension, needs_reference, normalize_numbers, parse_report, report_window,
)
from continuum.retrieval.report_language import interpret_report
from continuum.retrieval.structured_runtime import PlanningUnavailable


_TERMS = {
    "支出": {"支出", "支出金额", "花销", "花费", "花钱", "费用", "开销", "开支", "成本", "费钱", "烧钱", "省钱", "经费开销",
           "金额", "expense", "expenses", "amount", "cost", "spend", "spent", "amount_fen", "cost_fen"},
    "收入": {"收入", "进账", "收入金额", "income", "revenue"},
    "工时": {"耗时间", "费时", "工时", "用时", "耗时", "工作时长", "工时数", "小时", "hours", "minutes", "duration",
           "duration_minutes", "duration_hours", "work_hours", "work_minutes", "duration_min"},
}
_UNITS = {"hours": "小时", "minutes": "分钟", "duration_hours": "小时", "duration_minutes": "分钟",
          "work_hours": "小时", "work_minutes": "分钟", "duration_min": "分钟", "amount_fen": "分", "cost_fen": "分"}
_INCOMING = {"in", "income", "credit", "收入"}
_OUTGOING = {"out", "expense", "debit", "支出"}


class ReportSource(BaseModel, extra="forbid"):
    domain: str
    kind: str
    field: str | None = None


class AmbiguousMetric(ReportError):
    def __init__(self, phrase, options, confirmed):
        self.phrase = phrase
        self.sources = [ReportSource(domain=domain, kind=kind, field=key) for (domain, kind), key in options]
        self.confirmed = confirmed
        super().__init__(f"“{phrase}”有多个来源，请选择用于本次统计的字段。")


def _saved_routes(entries, tables, dimension):
    preferred = defaultdict(set)
    for entry in entries:
        try:
            definition = AggregateRequest.model_validate({"metrics": entry.value["metrics"]})
        except (ValidationError, TypeError, KeyError):
            continue
        for metric in definition.metrics.values():
            source = metric.domain, metric.kind
            if source not in tables or not metric.links:
                continue
            if not all((step.domain, step.kind) in tables for step in metric.links):
                continue
            target = metric.links[-1]
            if dimension in table_subjects(tables[target.domain, target.kind]):
                preferred[source].add(Route(metric.group_by, tuple(metric.links)))
    return preferred


def _task_filter(table, state):
    if not state:
        return {}
    definition = table.definition
    if definition.search_evidence:
        if state not in definition.search_evidence:
            raise ReportError("任务表没有声明所需的状态。")
        return definition.search_evidence[state]
    props = definition.data_schema["properties"]
    for key in ("done", "completed", "is_completed"):
        if key in props:
            return {key: state == "completed"}
    for key in ("status", "state", "状态"):
        if key in props:
            active = ["planned", "scheduled", "pending", "todo", "open", "in_progress", "未完成", "进行中", "待办"]
            finished = ["done", "completed", "finished", "已完成"]
            return {key: {"in": active if state == "planned" else finished}}
    raise ReportError("找不到可验证的任务状态字段。")


def _direction(table, income, *, strict=True):
    expected = _INCOMING if income else _OUTGOING
    for name in ("direction", "type", "flow", "收支"):
        spec = table.definition.data_schema["properties"].get(name)
        if not isinstance(spec, dict):
            continue
        matches = [v for v in spec.get("enum", []) if str(v).lower() in expected]
        if matches:
            return {name: {"in": matches}}
        if name in ("direction", "收支") or any(str(v).lower() in _INCOMING | _OUTGOING for v in spec.get("enum", [])):
            if strict:
                raise ReportError("收支字段未声明所需的方向，请在跨表统计中指定条件。")
            return {}
    return {}


def _category(table, phrase):
    matches = []
    for key, spec in fields(table, {"string"}):
        for item in spec.get("enum", []):
            if isinstance(item, str) and item and phrase in (item, item + "费", item + "支出", item + "费用"):
                matches.append((key, item))
    if len(matches) > 1:
        raise ReportError(f"“{phrase}”对应多个分类，请明确指定。")
    return dict(matches)


def _concept(phrase):
    return next((name for name, words in _TERMS.items() if phrase in words), phrase)


def _predicate(bound, unit):
    value = bound.value
    if bound.unit and bound.unit != unit:
        factor = {("元", "分"): 100, ("分", "元"): Fraction(1, 100), ("小时", "分钟"): 60,
                  ("分钟", "小时"): Fraction(1, 60), ("个", "项"): 1}.get((bound.unit, unit))
        if factor is None:
            raise ReportError(f"无法将“{bound.unit}”换算为“{unit or '未知单位'}”。")
        # Keep exact thresholds such as 0.29 yuan = 29 fen through the unit conversion.
        scaled = Fraction(str(value)) * factor
        value = scaled.numerator if scaled.denominator == 1 else float(scaled)
    return {bound.op: value}


def _shortlist(phrases, descriptions, planner, dimension=""):
    # Reduce large catalogs before inference without silently truncating tied candidates.
    if len(descriptions) <= 32:
        return descriptions
    fragments = [s.replace(dimension, "") for s in phrases if s and s != dimension]
    similarity = planner.report_similarity(fragments, descriptions.values()) if planner and fragments else None
    relevant = {i: text for i, text in descriptions.items() if any(text in phrase for phrase in phrases)}
    for row, fragment in enumerate(fragments):
        if similarity is None:
            scores = {i: len(set(fragment) & set(text)) for i, text in descriptions.items()}
        else:
            scores = dict(zip(descriptions, similarity[row], strict=True))
        ordered = sorted(scores, key=scores.get, reverse=True)
        threshold = scores[ordered[3]]
        relevant.update((i, descriptions[i]) for i in ordered if scores[i] > 0 and scores[i] >= threshold)
    return relevant


def _infer(phrases, numeric, model):
    descriptions = {}
    for (source, field), (labels, unit) in numeric.items():
        concept = next((name for name, terms in _TERMS.items() if terms & labels), "")
        description = {"工时": "工时（工作投入的时间长度）", "支出": "支出（花费金额）"}.get(concept, "")
        descriptions[source, field] = " / ".join((description, *source, *sorted(labels), unit))[:120]
    descriptions = _shortlist(phrases, descriptions, model)
    if not model or not 0 < len(descriptions) <= 32:
        raise ReportError("无法确定指标来源，请使用表中声明的字段名称或缩小范围。")
    choices = {f"f{i}": key for i, key in enumerate(descriptions)}
    selected = model.report_fields(phrases, {i: descriptions[key] for i, key in choices.items()})
    candidates = {}
    for phrase in phrases:
        if selected.get(phrase) not in choices:
            raise ReportError(f"无法确认“{phrase}”的统计口径。")
        labels, _ = numeric[choices[selected[phrase]]]
        aliases = next((terms for terms in _TERMS.values() if labels & terms), set())
        if _concept(phrase) in _TERMS and aliases:
            # A known matching concept would already have been bound without the model.
            raise ReportError(f"模型建议的字段与“{phrase}”的含义不一致。")
        # A synonym suggests a concept, not which of several Apps should supply it.
        equivalents = labels | aliases
        candidates[phrase] = [key for key, (names, _) in numeric.items() if names & equivalents]
    return candidates


def _numeric_fields(catalog, paths):
    numeric = {}
    for source, table in catalog.items():
        if source not in paths:
            continue
        for key, spec in fields(table, {"integer", "number"}):
            if not key.strip() or key.endswith(("_id", "_code")) or key == "id" or any(key == path.key for path in paths[source]):
                continue
            field = table.definition.search_fields.get(key)
            labels = {key.casefold(), spec.get("title", ""), spec.get("description", "")}
            if field:
                labels.add(field.description)
            labels.discard("")
            unit = field.sum_unit if field and field.sum_unit else _UNITS.get(key, "")
            numeric[source, key] = (labels, unit)
    return numeric


def _measure_menu(question, dimension, catalog, paths, numeric, planner):
    """Expose concepts, not table identifiers or row contents, to the sentence reader."""
    menu = {}
    for (source, key), (labels, _) in numeric.items():
        declared = labels - {key.casefold()}
        name = _concept(min(declared, key=lambda s: (len(s), s)) if declared else key.casefold())
        menu[name] = Measure(name)
        if name == "支出":
            if _direction(catalog[source], True, strict=False):
                menu["收入"] = Measure("收入")
            for _, spec in fields(catalog[source], {"string"}):
                for category in spec.get("enum", []):
                    if isinstance(category, str) and category and category in question:
                        for suffix in ("费用", "费", "支出"):
                            label = category + suffix
                            if label in question:
                                menu[label] = Measure(label)
                                break
    if "工时" in menu and "支出" in menu:
        menu["每小时支出"] = Measure("支出", "hourly")
    task_context = re.search("任务|待办|完成|进度|进展|收尾|办完|做完|件事|交付|完工|搞定|待处理|几成", question)
    if task_context and any("任务" in table_subjects(catalog[source]) for source in paths):
        menu.update({"任务数": Measure("任务", "count"), "已完成任务": Measure("任务", "count", "completed"),
                     "未完成任务": Measure("任务", "count", "planned"), "任务完成率": Measure("任务", "rate")})
    for prefix, op in (("平均", "avg"), ("最大单笔", "max"), ("最小单笔", "min")):
        if prefix in question:
            menu.update({prefix + name: Measure(name, op) for name, m in menu.items() if m.operation == "sum"})
    names = _shortlist(re.split(r"[。！？，,和与、]", question), {name: name for name in menu}, planner, dimension)
    return {name: menu[name] for name in names}


def _interpret(question, dimension, catalog, paths, numeric, planner):
    if needs_reference(BOUND.sub("#", normalize_numbers(question))):
        menu = _measure_menu(REFERENCE.sub("", question), dimension, catalog, paths, numeric, planner)
        return interpret_report(question, dimension, menu, planner, relative_aliases=_TERMS)
    try:
        intent = parse_report(question, dimension)
    except ReportError:
        if not planner:
            raise
    else:
        # Keep a simple unfamiliar field on the cheaper synonym path. Sentence fragments
        # need the entire question to distinguish context, ranking and requested values.
        unknown = [m.phrase for m in intent.measures if m.phrase != "任务" and _concept(m.phrase) not in _TERMS
                   and not any(m.phrase in labels for labels, _ in numeric.values())]
        sentence = len(unknown) > 1 or any(len(p) > 4 or re.search("最|多久|几成|排序|几笔", p) for p in unknown)
        if not planner or not sentence:
            return intent
    menu = _measure_menu(question, dimension, catalog, paths, numeric, planner)
    return interpret_report(question, dimension, menu, planner)


def _resolve_fields(intent, catalog, paths, numeric, model, selections):
    phrases = list(dict.fromkeys(m.phrase for m in intent.measures))
    if any(m.operation == "hourly" for m in intent.measures) and "工时" not in phrases:
        phrases.append("工时")
    if selections.keys() - set(phrases):
        raise ReportError("所选来源与当前问题的指标不一致，请重新查询。")
    bound, categories, methods, unknown = {}, {}, {}, []

    def choose(phrase, options, method):
        if choice := selections.get(phrase):
            key = ((choice.domain, choice.kind), choice.field)
            if key not in options:
                raise ReportError(f"“{phrase}”所选来源在当前范围内不可用，请重新查询。")
            method = "model_selected" if method == "model" else "selected"
        elif len(options) > 1:
            raise AmbiguousMetric(phrase, options, {k: v for k, v in selections.items() if k in bound})
        else:
            key, = options
            if method == "synonym" and phrase in numeric[key][0]:
                method = "field"
        bound[phrase] = key
        methods[phrase] = method
        return key

    for phrase in phrases:
        concept = _concept(phrase)
        filters = {}
        if phrase == "任务":
            options = [(source, None) for source in paths if "任务" in table_subjects(catalog[source])]
            method = "table"
        else:
            options = [key for key, (labels, _) in numeric.items() if phrase in labels]
            method = "field"
            if concept in _TERMS and (not options or phrase == concept):
                options = [key for key, (labels, _) in numeric.items() if labels & _TERMS[concept]]
                method = "synonym"
                if concept == "收入" and not options:
                    method = "direction"
                    options = [key for key, (labels, _) in numeric.items() if labels & _TERMS["支出"]
                               and _direction(catalog[key[0]], True, strict=False)]
            if not options and concept not in _TERMS:
                method = "category"
                for key, (labels, _) in numeric.items():
                    if labels & _TERMS["支出"] and (category := _category(catalog[key[0]], phrase)):
                        filters[key] = category
                        options.append(key)
                if not options and re.search(r"费$|费用|支出|开支|工资|预算|利润|税|净额|成本|收入|开销$|工时|加班|计费", phrase):
                    raise ReportError(f"找不到“{phrase}”对应的专用字段或明确分类，无法核实计算范围。")
        if options:
            key = choose(phrase, options, method)
            if key in filters:
                categories[phrase] = filters[key]
        elif concept in ("任务", "收入") or not paths:
            raise ReportError(f"找不到“{phrase}”可用的分组路径，请检查可见表和关联字段。")
        else:
            unknown.append(phrase)
    if unknown:
        for phrase, options in _infer(unknown, numeric, model).items():
            choose(phrase, options, "model")

    return bound, categories, methods


def _bind(intent, catalog, paths, preferred, numeric, model, selections):
    bound, categories, methods = _resolve_fields(intent, catalog, paths, numeric, model, selections)
    metrics, ratios, columns, bindings = {}, {}, {}, {}
    excluded = set()

    def bind_base(name, measure):
        phrase = measure.phrase
        source, field = bound[phrase]
        if len(paths[source]) != 1:
            raise ReportError(f"{'/'.join(source)} 存在多条关联路径，请在跨表统计中明确指定。")
        route, = paths[source]
        table = catalog[source]
        unit = numeric[source, field][1] if field else "项"
        where = {}
        if measure.operation == "count":
            where = _task_filter(table, measure.state)
        elif _concept(phrase) == "收入":
            where = _direction(table, True)
        elif phrase != "金额" and numeric[source, field][0] & _TERMS["支出"]:
            where = _direction(table, False) | categories.get(phrase, {})
            for category in intent.exclude_categories:
                matches = _category(table, category)
                if not matches:
                    raise ReportError(f"该表缺少可核实的“{category}”分类。")
                key, value = next(iter(matches.items()))
                if key in where and not isinstance(where[key], dict):
                    raise ReportError("同一个分类不能同时选入和排除。")
                where.setdefault(key, {"nin": []})["nin"].append(value)
                excluded.add(category)
        if measure.bound:
            where[field] = _predicate(measure.bound, unit)
        metrics[name] = Metric(domain=table.domain, kind=table.kind, group_by=route.key, links=list(route.links),
                               op=measure.operation, field=field, where=where)
        bindings[name] = {"phrase": phrase, "match": methods[phrase], "unit": unit,
                          "schema_version": table.schema_version, "saved_route": route in preferred.get(source, ())}
        return unit

    for index, measure in enumerate(intent.measures):
        name = f"m{index}"
        title = measure.phrase
        if measure.operation in ("hourly", "rate"):
            top, bottom = name + "_top", name + "_bottom"
            if measure.operation == "hourly":
                unit = bind_base(top, Measure(title))
                time_unit = bind_base(bottom, Measure("工时"))
                factor = {"分钟": 60, "小时": 1, "秒": 3600, "h": 1, "min": 60}.get(time_unit)
                if factor is None or metrics[top] == metrics[bottom]:
                    raise ReportError("请明确每小时指标的分子以及工时单位。")
                title, unit = "每小时" + title, (unit + "/小时" if unit else "")
            else:
                bind_base(top, Measure("任务", "count", "completed"))
                bind_base(bottom, Measure("任务", "count"))
                title, unit, factor = "任务完成率", "%", 100
            ratios[name] = Ratio(numerator=top, denominator=bottom, factor=factor)
        else:
            unit = bind_base(name, measure)
            if measure.operation == "count":
                title = {"planned": "未完成任务", "completed": "已完成任务"}.get(measure.state, "任务")
            elif _concept(title) in ("工时", "支出") and title != "金额":
                title = _concept(title)
            prefix = {"avg": "平均", "max": "最大单笔", "min": "最小单笔"}.get(measure.operation, "")
            title = prefix + title
        columns[name] = {"title": title, "unit": unit}

    if excluded != set(intent.exclude_categories):
        raise ReportError("请确认要排除的分类属于哪个支出指标。")
    having = {}
    for phrase, condition in intent.having:
        matches = [k for k, col in columns.items() if _concept(phrase) == _concept(col["title"])]
        if len(matches) != 1:
            raise ReportError(f"请在汇总指标中明确指定“{phrase}”。")
        key, = matches
        if condition.op in having.setdefault(key, {}):
            raise ReportError(f"请合并重复的“{phrase}”条件。")
        having[key].update(_predicate(condition, columns[key]["unit"]))
    return metrics, ratios, having, columns, bindings


def _previous_window(start, end, comparison, zone):
    if not start or not end:
        raise ReportError("请指定要比较的日期范围。")
    start, end = start.astimezone(zone), end.astimezone(zone)
    if start.time() != time.min or end.time() != time.max:
        raise ReportError("同比和环比请使用完整的自然日。")
    full_months = start.day == 1 and end.day == monthrange(end.year, end.month)[1]
    if comparison == "同比":
        def last_year(value, month_end=False):
            last = monthrange(value.year - 1, value.month)[1]
            return value.replace(year=value.year - 1, day=last if month_end else min(value.day, last))
        return last_year(start), last_year(end, month_end=full_months)
    previous_end = start - timedelta(microseconds=1)
    if full_months:
        months = 12 * (end.year - start.year) + end.month - start.month + 1
        year, month = divmod(start.year * 12 + start.month - 1 - months, 12)
        return start.replace(year=year, month=month + 1), previous_end
    return start - timedelta(days=(end.date() - start.date()).days + 1), previous_end


def _compare(index, client, project, query, answer, window, comparison):
    start, end = window
    previous = query.model_copy(update={"start": start.isoformat(), "end": end.isoformat(), "having": {}, "relative": None})
    result = aggregate(index, previous, client, project)
    baseline = {(type(g["key"]), g["key"]): g["metrics"] for g in result["groups"]}
    for group in answer["groups"]:
        prior = baseline.get((type(group["key"]), group["key"]), {})
        for name, cell in group["metrics"].items():
            base = prior.get(name, {})
            old, current = base.get("value"), cell["value"]
            cell["previous"] = old
            cell["change_percent"] = None
            if "reason" in cell:
                cell["change_reason"] = "current_incomplete"
            elif base.get("missing"):
                cell["change_reason"] = "previous_incomplete"
            elif old is None:
                cell["change_reason"] = "no_previous"
            elif old == 0:
                cell["change_reason"] = "zero_previous"
            else:
                before = Decimal(str(old))
                change = float(100 * (Decimal(str(current)) - before) / abs(before))
                if isfinite(change):
                    cell["change_percent"] = round(change, 2)
                else:
                    cell["change_reason"] = "out_of_range"
    answer["comparison"] = {"mode": comparison, "start": previous.start, "end": previous.end, "issues": result["issues"]}


def _execute(index, client, project, req, dimension, model, saved, domains, version):
    zone = search_timezone(req.timezone)
    start, end = search_bound(req.start, zone, upper=False), search_bound(req.end, zone, upper=True)
    if start and end and start > end:
        raise ValueError("Invalid time range")
    question, start, end = report_window(req.query, zone, start, end)
    tables = index.list_table_schemas(domains)
    catalog = {(t.domain, t.kind): t for t in tables}
    preferred = _saved_routes(saved, catalog, dimension)
    paths, label = routes(tables, dimension, preferred)
    alternative = discover_dimension(question, tables) if not paths else None
    if alternative and alternative != dimension:
        dimension = alternative
        preferred = _saved_routes(saved, catalog, dimension)
        paths, label = routes(tables, dimension, preferred)
    numeric = _numeric_fields(catalog, paths)
    intent = _interpret(question, dimension, catalog, paths, numeric, model)
    field_picker = None if intent.interpretation else model
    metrics, ratios, having, columns, bindings = _bind(
        intent, catalog, paths, preferred, numeric, field_picker, req.report_sources)
    relative = None
    if intent.relative:
        relative = PeerFilter(statistic=intent.statistic, conditions={f"m{i}": op for i, op in intent.relative.items()})
    query = AggregateRequest(metrics=metrics, ratios=ratios, having=having, relative=relative, version=version,
                             include_groups=intent.include, exclude_groups=intent.exclude,
                             timezone=req.timezone, entity_label=label,
                             start=start.isoformat() if start else None, end=end.isoformat() if end else None)
    report = aggregate(index, query, client, project)
    groups = report["groups"]
    total = len(groups)
    ranking = None
    if intent.rank:
        idx, descending, limit = intent.rank
        key = f"m{idx}"
        groups = [g for g in groups if "reason" not in g["metrics"][key]]
        ranking = {"metric": key, "descending": descending, "limit": limit, "incomplete": total - len(groups)}
        groups.sort(key=lambda g: g["metrics"][key]["value"], reverse=descending)
        if limit is not None and len(groups) > limit:
            cutoff = groups[limit - 1]["metrics"][key]["value"]
            groups = groups[:limit] + [g for g in groups[limit:] if g["metrics"][key]["value"] == cutoff]
    visible = groups[:req.top_k]
    for group in visible:
        group["metrics"] = {key: group["metrics"][key] for key in columns}
    answer = {"operation": "report", "dimension": dimension, "columns": columns, "ranking": ranking,
              "groups": visible, "matched_groups": len(groups), "total_groups": total,
              "issues": report["issues"], "ungrouped": report["ungrouped"],
              "coverage": report["coverage"], "group_filter": report["group_filter"], "bindings": bindings,
              "query": query.model_dump(mode="json", exclude_none=True),
              "interpretation": intent.interpretation,
              "model_assisted": intent.model_assisted or any(b["match"].startswith("model") for b in bindings.values())}
    if relative:
        answer["benchmark"] = {**report["benchmark"], "defaulted": not bool(REFERENCE.search(question))}
    if intent.comparison:
        window = _previous_window(start, end, intent.comparison, zone)
        _compare(index, client, project, query, answer, window, intent.comparison)
    results = []
    tasks = {key: metric for key, metric in metrics.items() if key in columns and metric.op == "count"}
    if tasks and visible:
        keys = [g["key"] for g in visible]
        labels = {(type(g["key"]), g["key"]): g.get("label") for g in visible}
        page = query.model_copy(update={"metrics": tasks, "ratios": {}, "having": {}, "relative": None,
                                        "details": DetailPage(keys=keys, limit=req.top_k)})
        for row in aggregate(index, page, client, project)["records"]:
            key = next(iter(row["group_keys"].values()))
            results.append({**row, "group_key": key, "group_label": labels[type(key), key]})
    return answer, results


def search_report(index, client, project, req, dimension, model, domains, version, *, allow_saved):
    saved = index.kv_list(client.app_id, prefix="report:") if allow_saved else []
    plan = {"topic": req.query, "timezone": req.timezone, "evidence": None}
    try:
        answer, results = _execute(index, client, project, req, dimension, model, saved, domains, version)
        plan.update(start=answer["query"].get("start"), end=answer["query"].get("end"))
        # Follow-ups may narrow the recompiled catalog, never switch to a different source silently.
        plan["report_sources"] = {}
        for name, binding in answer["bindings"].items():
            metric = answer["query"]["metrics"][name]
            plan["report_sources"][binding["phrase"]] = ReportSource(
                domain=metric["domain"], kind=metric["kind"], field=metric.get("field"))
    except (ReportError, GroupSelectionError) as exc:
        answer, results = {"operation": "unresolved", "reason": "report", "message": str(exc)}, []
        if isinstance(exc, AmbiguousMetric):
            plan["report_sources"] = exc.confirmed
            answer["clarification"] = {"phrase": exc.phrase, "sources": exc.sources}
    except PlanningUnavailable as exc:
        answer, results = {"operation": "unresolved", "reason": exc.reason}, []
    return {"archive_version": version, "privacy_floor": int(client.max_privacy_level), "mode": "report",
            "roles": ["fact", "entity"], "search_plan": plan, "structured": answer, "count": len(results), "results": results}
