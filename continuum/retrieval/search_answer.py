"""Stage 3: Unified model-grounded answer synthesis with deterministic fallback."""

import json
import os
from calendar import monthrange
from collections.abc import Callable
from datetime import date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

from continuum.retrieval.intent_reader import _object


_REASONS = {
    "ambiguous_table": "有几类记录都符合这个说法。你想查哪一类？",
    "uncertain_conditions": "有些条件还不够明确。你想查哪段时间、哪些记录？",
    "ambiguous_filter": "我无法确认要排除哪条记录，请给出完整标题。",
    "missing_evidence": "有记录缺少必要字段，暂时无法给出可靠的结果。",
    "insufficient_records": "符合条件的记录不够，无法按你要求的次数计算。",
    "imprecise_date": "有记录只精确到月份，无法算出相隔几天。",
    "range_too_large": "这次要核对的记录太多，请缩小日期范围。",
    "busy": "模型正在处理其他问题，请稍后再试。",
    "warming": "模型还在准备，请稍后再试。",
    "timeout": "解析问题超时了，请重试或缩小查询范围。",
    "unavailable": "查询模型暂时无法使用，可以先按关键词查找记录。",
}


def _date(day: date, precision: str = "day") -> str:
    month = f"{day.year}年{day.month}月"
    return month if precision == "month" else f"{month}{day.day}日"


def _period(plan: dict) -> str:
    windows = plan.get("date_windows", [plan])
    if len(windows) != 1 or not windows[0].get("start") or not windows[0].get("end"):
        return ""
    start, end = (datetime.fromisoformat(windows[0][key]) for key in ("start", "end"))
    if start.date() == end.date():
        if start.time() != time.min or end.time() != time.max:
            return f"{_date(start)} {start:%H:%M} 至 {end:%H:%M}，"
        return _date(start) + "，"
    if start.time() != time.min or end.time() != time.max:
        return ""
    same_month = (start.year, start.month) == (end.year, end.month)
    if same_month and start.day == 1 and end.day == monthrange(end.year, end.month)[1]:
        return _date(start, "month") + "，"
    return f"{_date(start)}至{_date(end)}，"


def _when(row: dict, zone: ZoneInfo, weekday: bool = False) -> str:
    precision = row.get("time_precision")
    if not precision:
        return ""
    instant = datetime.fromisoformat(row.get("occurred_at") or row["event_time_start"]).astimezone(zone)
    clock = instant.strftime(" %H:%M") if precision in ("minute", "second") else ""
    day = "（星期" + "一二三四五六日"[instant.weekday()] + "）" if weekday and precision != "month" else ""
    return _date(instant, precision) + day + clock


def _quote(row: dict) -> str:
    title = row.get("data", row.get("payload", {})).get("title")
    text = row.get("match_quote") or row.get("summary") or row.get("text_summary") or title
    if not isinstance(text, str) or not text.strip():
        return ""
    text = " ".join(text.split())
    if len(text) > 64:
        text = text[:64] + "…"
    return text if text.startswith("《") and text.endswith("》") else f"「{text}」"


def _record_type(plan: dict) -> str:
    label = plan.get("table_label", "")
    if plan.get("summary_contains"):
        label = f"提到“{plan['summary_contains']}”的{label}"
    return label if label.endswith(("记录", "笔记", "日志")) else label + "记录"


def _subject(plan: dict) -> str:
    label = plan.get("table_label") or "记录"
    if plan.get("summary_contains"):
        label = _record_type(plan)
    order = plan.get("order")
    if order not in ("latest", "earliest"):
        return label
    latest = order == "latest"
    unit = "条" if label.endswith(("记录", "笔记", "日志")) else "次"
    if offset := plan.get("offset"):
        return f"{'倒数' if latest else ''}第 {offset + 1} {unit}{label}"
    number = {1: "一", 2: "两"}.get(plan["take"], f" {plan['take']} ")
    return f"{'最近' if latest else '最早'}{number}{unit}{label}"


def _interval(plan: dict, facts: dict) -> str:
    # Contributors retain operand order even when the preview only includes one row.
    dates = [_date(date.fromisoformat(item["date"])) for item in facts["contributors"]]
    days = facts["value"]
    first = f"{_subject(plan)}是在 {dates[0]}"
    if plan.get("as_of"):
        today = _date(date.fromisoformat(plan["as_of"]))
        if not days:
            return f"{first}，就是今天。"
        return f"{first}，到 {today} 已经过了 {days} 天。"
    other = _subject(plan["compare_with"])
    gap = f"两次相隔 {days} 天" if days else "两次发生在同一天"
    return f"{first}，{other}是在 {dates[1]}，{gap}。"


def _relation_excerpt(row: dict, limit: int = 5) -> str:
    rels = row.get("resolved_relations")
    if not isinstance(rels, dict) or not rels:
        return ""
    matched_labels: list[str] = []
    all_labels: list[str] = []
    for items in rels.values():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            label = (
                data.get("name_zh")
                or data.get("name")
                or data.get("title")
                or item.get("summary")
                or item.get("key")
            )
            if not isinstance(label, str) or not label.strip():
                continue
            clean = " ".join(label.split())[:40]
            if item.get("matched") and clean not in matched_labels:
                matched_labels.append(clean)
            if clean not in all_labels:
                all_labels.append(clean)
    chosen = matched_labels or all_labels
    if not chosen:
        return ""
    shown = "、".join(chosen[:limit])
    suffix = f" 等 {len(chosen)} 项" if len(chosen) > limit else ""
    prefix = "命中关联：" if matched_labels else "包含关联："
    return f"（{prefix}{shown}{suffix}）"


def _events(plan: dict, rows: list[dict], count: int) -> str:
    zone = ZoneInfo(plan["timezone"])
    weekday = any(word in plan["topic"] for word in ("星期几", "周几", "礼拜几"))
    if count > 1:
        examples = [f"{_when(row, zone, weekday)}{_quote(row)}{_relation_excerpt(row, limit=3)}" for row in rows[:3]]
        lead = f"找到了 {count} 条符合条件的记录"
        if all(examples):
            lead += ("，分别是" if count == len(examples) else "，其中包括") + "、".join(examples)
        return lead + "。"
    row = rows[0]
    when, title = _when(row, zone, weekday), _quote(row)
    if not when and not title:
        return "找到了一条符合条件的记录。"
    subject = _subject(plan) if plan.get("take") == 1 else "这条记录"
    first = subject + (f"是在 {when}" if when else "")
    if title:
        first += ("，摘要写的是" if plan.get("summary_aspect") else "，内容是") + title
    rel_text = _relation_excerpt(row, limit=6)
    if rel_text:
        first += rel_text
    return first + "。"


def _sum(plan: dict, facts: dict, rows: list[dict]) -> str:
    value, unit, metric = facts["value"], facts["unit"], facts["label"]
    subject = _subject(plan) if plan.get("take") else f"{facts['matched_records']} 条{_record_type(plan)}"
    when = _when(rows[0], ZoneInfo(plan["timezone"])) if plan.get("take") == 1 else ""
    if when:
        subject += f"是在 {when}，"
    if when:
        return f"{subject}{metric}为 {value} {unit}。"
    if metric == unit + "数":
        return f"{subject}合计 {value} {unit}。"
    return f"{subject}的{metric}合计为 {value} {unit}。"


def _report(facts: dict, rows: list[dict]) -> str:
    if "benchmark" in facts and facts["benchmark"]["population"] < 2:
        return "可比较的完整分组不足两个，暂时无法判断哪些组符合条件。"
    groups, columns, ranking = facts["groups"], facts["columns"], facts["ranking"]
    if not groups:
        return "在这个范围内，没有找到数据完整且符合条件的分组。"
    sentences = []
    for group in groups[:3]:
        name = group.get("label") or str(group["key"])
        parts = []
        for key, column in columns.items():
            cell, title = group["metrics"][key], column["title"]
            if cell.get("reason") or cell["value"] is None:
                parts.append(f"{title}暂时无法确定")
                continue
            verb = "为"
            if ranking and key == ranking["metric"] and ranking["limit"] == 1:
                tie = "并列" if facts["matched_groups"] > 1 else ""
                verb = tie + ("最高" if ranking["descending"] else "最低") + "，为"
            unit = column["unit"]
            suffix = unit if unit in ("", "%") else " " + unit
            part = f"{title}{verb} {cell['value']}{suffix}"
            tasks = [_quote(row) for row in rows if key in row["group_keys"] and row["group_keys"][key] == group["key"]]
            if tasks and all(tasks):
                prefix = "即" if len(tasks) == cell["value"] <= 3 else "包括"
                part += f"（{prefix}{'、'.join(tasks[:3])}）"
            if (change := cell.get("change_percent")) is not None:
                delta = f"{'增长' if change > 0 else '下降'} {abs(change)}%" if change else "持平"
                part += f"（{facts['comparison']['mode']}{delta}）"
            parts.append(part)
        sentences.append(f"{name} 的" + "，".join(parts) + "。")
    if facts["matched_groups"] > len(sentences):
        sentences.append(f"另有 {facts['matched_groups'] - len(sentences)} 组符合条件。")
    if ranking and ranking["incomplete"]:
        sentences.append(f"有 {ranking['incomplete']} 组数据不完整，未参与排名。")
    if facts["issues"]:
        sentences.append("有些记录无法归组，未计入统计。")
    return "".join(sentences)


def search_answer(plan: dict[str, Any], rows: list[dict], facts: dict | None, *, fallback: str | None = None) -> str:
    if not facts:
        if fallback:
            detail = f"找到 {len(rows)} 条可能相关的记录，供你核对。" if rows else "本次检索没有找到可供核对的记录。"
            return "暂时无法核实答案。" + detail
        if not rows:
            return "在当前范围内没找到相关记录。"
        if len(rows) > 1 and any(row.get("resolved_relations") for row in rows[:3]):
            zone = ZoneInfo(plan.get("timezone") or "UTC")
            examples = [f"{_when(row, zone)}{_quote(row)}{_relation_excerpt(row, limit=3)}" for row in rows[:3]]
            if all(examples):
                lead = f"找到了 {len(rows)} 条相关记录"
                lead += ("，分别是" if len(rows) == len(examples) else "，其中包括") + "、".join(examples)
                return lead + "。"
        quote = _quote(rows[0])
        rel_text = _relation_excerpt(rows[0], limit=6)
        if quote:
            return f"有一条相关记录写着{quote}{rel_text}。"
        return f"找到了相关记录{rel_text}。" if rel_text else "找到了可能相关的记录，请查看原文。"
    if reason := facts.get("reason"):
        if facts["operation"] == "days" and reason == "insufficient_records":
            return ("只找到一条记录，需要两条不同的记录才能算出间隔。" if facts["matched_records"]
                    else "没有找到能用来计算间隔的记录。")
        choices = plan.get("table_choices", [])
        if len(choices) == 1 and choices[0].get("clarification"):
            return choices[0]["clarification"]
        return facts.get("message") or _REASONS.get(reason, "我还无法按这些条件回答，请换个说法。")
    operation = facts["operation"]
    if operation == "days":
        return _interval(plan, facts)
    period = _period(plan)
    if operation == "report":
        return period + _report(facts, rows)
    if operation == "count":
        return f"{period}共有 {facts['value']} 条{_record_type(plan)}。"
    if not rows:
        if facts.get("unverified_records"):
            return "记录缺少核对条件所需的字段，暂时无法确认是否有匹配项。"
        return period + f"没找到符合条件的{_record_type(plan)}。"
    if operation == "sum":
        return period + _sum(plan, facts, rows)
    return _events(plan, rows, facts["matched_records"])


_ANSWER_PROMPT = (
    "你是 Continuum 个人数据助手。严格依据 facts（已核实的本地时区结果与真实记录），用简洁自然的中文回答 question。\n"
    "要求：\n"
    "1. 只输出紧凑单行 JSON {\"answer\":\"...\"}；\n"
    "2. 数值、日期、条数、名称必须与 facts 完全一致，严禁编造或自己重算；\n"
    "3. 若 facts 中包含 selection_note，严格遵守其说明（返回的记录或分组已是筛选定位后的结果，切勿误以为全库只有这几条或自己重算中位数/平均值）；\n"
    "4. 若 facts 标注 unresolved/unsupported，直接说明不支持该统计或缺少对应字段，不要说“没有记录”；\n"
    "5. 120字以内，不暴露内部字段名。"
)


def _format_local_time(raw: str | None, precision: str | None, zone: ZoneInfo) -> str | None:
    if not raw or not isinstance(raw, str):
        return raw
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(zone)
    except ValueError:
        return raw
    if precision == "month":
        return dt.strftime("%Y-%m")
    if precision == "day":
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%d %H:%M")


def build_answer_facts(
    question: str,
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    structured: dict[str, Any] | None,
    *,
    fallback: str | None = None,
) -> dict[str, Any]:
    """Assemble a compact, caller-sanitized, local-timezone facts package for Stage-3 model synthesis."""
    zone = ZoneInfo(plan.get("timezone") or "UTC")
    local_windows = []
    for win in plan.get("date_windows", []):
        if not isinstance(win, dict):
            continue
        local_windows.append({
            "start": _format_local_time(win.get("start"), "day", zone),
            "end": _format_local_time(win.get("end"), "day", zone),
        })

    if structured and structured.get("operation") == "unresolved":
        reason = structured.get("reason", "unsupported")
        detail = structured.get("message") or _REASONS.get(reason, "当前表结构不支持该查询条件。")
        return {
            "task": "answer",
            "question": question,
            "facts": {
                "status": "unresolved",
                "reason": reason,
                "reason_detail": detail,
                "note": "本次未执行记录扫描，请直接向用户说明上述无法执行的原因，不要说档案里没有记录。",
            },
        }

    compact_rows = []
    for row in rows[:12]:
        prec = row.get("time_precision")
        local_time = _format_local_time(row.get("occurred_at") or row.get("event_time_start"), prec, zone)
        compact_rows.append({
            "entity_id": row.get("entity_id"),
            "domain": row.get("domain"),
            "kind": row.get("kind") or row.get("event_type"),
            "local_time": local_time,
            "summary": row.get("summary") or row.get("text_summary") or "",
            "data": row.get("data", row.get("payload", {})),
            **({"measure": row["measure"]} if "measure" in row else {}),
        })
    facts: dict[str, Any] = {
        "timezone": zone.key,
        "date_windows": local_windows,
    }
    if not (structured and structured.get("operation") == "report"):
        facts["record_count"] = len(rows)
        facts["records"] = compact_rows
    if plan.get("table_label"):
        facts["table_label"] = plan["table_label"]
    if plan.get("order") in ("latest", "earliest"):
        facts["selection_note"] = f"已按时间定位到目标记录：{_subject(plan)}（返回的记录即目标本身）。"
    if structured and structured.get("operation") == "report" and "benchmark" in structured:
        bm = structured["benchmark"]
        cols = structured.get("columns") or {}
        stat_zh = "中位数" if bm.get("statistic") == "median" else "平均值"
        readable = {
            (cols.get(k, {}).get("title") or k): f"{v}{cols.get(k, {}).get('unit', '')}"
            for k, v in (bm.get("thresholds") or {}).items()
        }
        facts["selection_note"] = (
            f"系统已基于全部 {bm.get('population', '')} 个分组算出{stat_zh}阈值（{readable}）并完成筛选，"
            "groups 中的每一项都已经符合筛选条件；直接列举这些分组并引用上述阈值，切勿自己用剩余分组重算。"
        )
    if fallback:
        facts["fallback_reason"] = fallback
    if structured:
        facts["structured"] = {k: v for k, v in structured.items() if k != "query"}
    return {"task": "answer", "question": question, "facts": facts}


def should_synthesize_answer(reader: Any, *, override: bool | None = None) -> bool:
    """Decide whether Stage 3 should call the model for answer prose or use deterministic search_answer().

    Dedicated small planner-only GGUFs (filenames containing 'planner') default to deterministic
    Stage-3 synthesis for zero latency and zero numerical hallucination, unless overridden via
    CONTINUUM_SYNTHESIZE_ANSWER=1.
    """
    if reader is None:
        return False
    if override is not None:
        return override
    env = os.environ.get("CONTINUUM_SYNTHESIZE_ANSWER", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    fname = (getattr(reader, "file_name", None) or "").lower()
    if "planner" in fname:
        return False
    return True


def synthesize_answer(
    question: str,
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    structured: dict[str, Any] | None,
    complete_json: Callable[..., str | dict[str, Any] | None] | None,
    *,
    fallback: str | None = None,
) -> tuple[str, str]:
    """Stage 3: Feed verified query output uniformly to the model for natural-language response.

    Returns (answer_text, source) where source is 'model' or 'fallback'.
    """
    if complete_json is not None and fallback is None:
        payload = build_answer_facts(question, plan, rows, structured)
        messages = [
            {"role": "system", "content": _ANSWER_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ]
        schema = _object({"answer": {"type": "string"}})
        try:
            raw = complete_json(messages, schema, max_tokens=220)
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict):
                text = parsed.get("answer")
                if isinstance(text, str) and text.strip():
                    return text.strip(), "model"
        except Exception:
            pass
    return search_answer(plan, rows, structured, fallback=fallback), "fallback"
