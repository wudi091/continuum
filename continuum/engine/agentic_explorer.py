from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from continuum.domain.models import EventRecord, PrivacyLevel
from continuum.engine.generic_pipeline import aggregate_generic_metrics
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider


_EV_TAG_RE = re.compile(r"\[ev:([A-Za-z0-9_\-]+)\]")
_EXPLICIT_VERSION_RE = re.compile(r"\bv(\d+)\b", re.IGNORECASE)


class ExplorerAction(BaseModel):
    action: str  # browse_timeline | search_text | read_record | finish
    start_date: str | None = None
    end_date: str | None = None
    keyword: str | None = None
    event_id: str | None = None
    answer: str | None = None


# Compact action schema (no unbounded `thought` field -> avoids JSON truncation & cuts CPU tokens 4x)
EXPLORER_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["browse_timeline", "search_text", "read_record", "finish"],
        },
        "start_date": {"type": ["string", "null"]},
        "end_date": {"type": ["string", "null"]},
        "keyword": {"type": ["string", "null"]},
        "event_id": {"type": ["string", "null"]},
        "answer": {"type": ["string", "null"]},
    },
    "required": ["action", "start_date", "end_date", "keyword", "event_id", "answer"],
    "additionalProperties": False,
}


@dataclass
class StepTrace:
    step: int
    action: str
    args: dict[str, Any]
    observation_preview: str


@dataclass
class ExplorationResult:
    question: str
    archive_version: int
    model_id: str
    answer: str
    steps: list[StepTrace] = field(default_factory=list)
    viewed_event_ids: list[str] = field(default_factory=list)
    citation_guard_passed: bool = True
    rejected_citations: list[str] = field(default_factory=list)


def _parse_date_bound(raw: str | None, fallback: datetime, *, end_of_day: bool) -> datetime:
    if not raw:
        return fallback
    try:
        dt = datetime.strptime(raw.strip()[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if end_of_day:
            return dt.replace(hour=23, minute=59, second=59)
        return dt.replace(hour=0, minute=0, second=0)
    except ValueError:
        return fallback


def _compact_event_line(ev: EventRecord) -> str:
    """Progressive disclosure: ultra-compact 1-line catalog entry (keeps prompt fast on pure CPU)."""
    d = ev.event_time_start.strftime("%Y-%m-%d")
    hints: list[str] = []
    for k in ("status", "due_date", "processing_status", "conclusion"):
        if k in ev.payload and ev.payload[k] is not None:
            hints.append(f"{k}={ev.payload[k]}")
    hint_str = f" ({', '.join(hints)})" if hints else ""
    return f"- [{d}] {ev.text_summary}{hint_str} [ev:{ev.event_id}]"


def run_agentic_exploration(
    *,
    question: str,
    index: SQLiteReadIndex,
    provider: LlamaCppGGUFProvider,
    today: str = "2026-12-03",
    archive_version: int | None = None,
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    max_steps: int = 4,
) -> ExplorationResult:
    """Zero-RAG progressive timeline exploration (Claude Code style):
    The local model iteratively decides what to browse/search/inspect and when to stop.
    Every tool enforces hard SQL bi-temporal version + tombstone + privacy boundaries.
    """
    m_ver = _EXPLICIT_VERSION_RE.search(question)
    target_ver = (
        archive_version
        if archive_version is not None
        else (int(m_ver.group(1)) if m_ver else index.get_active_version())
    )

    default_start = datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    default_end = datetime(2035, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

    system_prompt = (
        f"你是 Continuum 本机个人档案调查助手（零 RAG 渐进式翻阅模式）。今天是 {today}。\n"
        "每一步只输出一个紧凑 JSON，从以下 4 个动作选 1 个（其余无关字段填 null）：\n"
        "1. browse_timeline(start_date, end_date)：列出该时间段所有记录摘要（'最近两周'=2026-11-20~2026-12-03；不限时间可用 2026-01-01~2026-12-31）。\n"
        "2. search_text(keyword, start_date, end_date)：用 2~4 字短关键词精确搜（搜不到可换短词或直接改 browse_timeline）。\n"
        "3. read_record(event_id)：查看单条记录的完整附加数据。\n"
        "4. finish(answer)：证据足够或确认查无记录时立刻结束，给出简洁中文回答（保留 [ev:ID]）。\n"
        "硬性规则：\n"
        "- 一旦工具返回结果里已经包含答案所需信息，下一步必须立刻 action='finish'，不要重复查询；\n"
        "- 若问题问某事件前后几天的情况，先查到该事件日期，再 browse_timeline 精确查看对应几天区间；\n"
        "- 绝不编造工具未返回的任何数字/日期；若某指标仅有 1 条观测（insufficient_data）必须明确说资料不足无法判断趋势；\n"
        "- 严格抄准记录中的年份、日期和数字，不得改动；区分 proposed（未确认提议）与 pending/fulfilled/closed；\n"
        "- 若确认查不到相关记录，直接 finish 答「当前档案中未查到相关记录」。"
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"问题：{question}"},
    ]

    evidence_pool: dict[str, EventRecord] = {}
    seen_calls: set[str] = set()
    traces: list[StepTrace] = []
    final_answer = ""

    for step_idx in range(1, max_steps + 1):
        if step_idx == max_steps:
            messages.append(
                {
                    "role": "user",
                    "content": "这是最后一步：请立即用 action='finish' 基于已查到的记录给出简洁中文回答（不要再调用查询工具）。",
                }
            )

        resp = provider._llama.create_chat_completion(
            messages=messages,
            response_format={"type": "json_object", "schema": EXPLORER_ACTION_SCHEMA},
            temperature=0.0,
            repeat_penalty=1.12,
            max_tokens=360,
        )
        raw_json = str(resp["choices"][0]["message"]["content"]).strip()
        try:
            act = ExplorerAction.model_validate_json(raw_json)
        except Exception as exc:
            final_answer = f"解析决策失败: {exc}"
            break

        messages.append({"role": "assistant", "content": raw_json})

        if act.action == "finish":
            final_answer = (act.answer or "").strip() or "未生成有效回答。"
            traces.append(StepTrace(step=step_idx, action="finish", args={}, observation_preview="DONE"))
            break

        call_sig = json.dumps(
            {
                "action": act.action,
                "start_date": act.start_date,
                "end_date": act.end_date,
                "keyword": act.keyword,
                "event_id": act.event_id,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        if call_sig in seen_calls:
            obs = "【系统提示】你已经查过完全相同的条件。请换其他日期/短关键词，或直接用 action='finish' 根据已有结果回答。"
            traces.append(StepTrace(step=step_idx, action=act.action, args={"dup": True}, observation_preview=obs))
            messages.append({"role": "user", "content": obs})
            continue
        seen_calls.add(call_sig)

        obs_lines: list[str] = []
        args_used: dict[str, Any] = {}

        if act.action == "browse_timeline":
            dt_s = _parse_date_bound(act.start_date, default_start, end_of_day=False)
            dt_e = _parse_date_bound(act.end_date, default_end, end_of_day=True)
            args_used = {"start": dt_s.strftime("%Y-%m-%d"), "end": dt_e.strftime("%Y-%m-%d")}
            evs = index.query_events(
                dt_s,
                dt_e,
                domains=None,
                archive_version=target_ver,
                max_privacy_level=max_privacy_level,
            )
            for ev in evs:
                evidence_pool[ev.event_id] = ev
            if not evs:
                obs_lines.append(f"[{args_used['start']}~{args_used['end']}] 共 0 条记录。")
            else:
                obs_lines.append(f"[{args_used['start']}~{args_used['end']}] 共 {len(evs)} 条记录：")
                for ev in evs[:25]:
                    obs_lines.append(_compact_event_line(ev))
                stats = aggregate_generic_metrics(evs)
                if stats:
                    obs_lines.append("【本窗口自动统计】")
                    for st in stats:
                        obs_lines.append(f"* [{st.status}] {st.statement}")

        elif act.action == "search_text":
            dt_s = _parse_date_bound(act.start_date, default_start, end_of_day=False)
            dt_e = _parse_date_bound(act.end_date, default_end, end_of_day=True)
            kw = (act.keyword or "").strip()
            args_used = {"kw": kw, "start": dt_s.strftime("%Y-%m-%d"), "end": dt_e.strftime("%Y-%m-%d")}
            evs = index.query_events(
                dt_s,
                dt_e,
                domains=None,
                archive_version=target_ver,
                max_privacy_level=max_privacy_level,
                keywords=[kw] if kw else None,
            )
            for ev in evs:
                evidence_pool[ev.event_id] = ev
            if not evs:
                obs_lines.append(f"关键词 '{kw}' 命中 0 条（可换更短词、用 browse_timeline 或直接 finish 拒答）。")
            else:
                obs_lines.append(f"关键词 '{kw}' 命中 {len(evs)} 条：")
                for ev in evs[:20]:
                    obs_lines.append(_compact_event_line(ev))
                stats = aggregate_generic_metrics(evs)
                if stats:
                    obs_lines.append("【命中自动统计】")
                    for st in stats:
                        obs_lines.append(f"* [{st.status}] {st.statement}")

        elif act.action == "read_record":
            eid = (act.event_id or "").strip()
            args_used = {"event_id": eid}
            ev = evidence_pool.get(eid)
            if ev is None:
                all_allowed = index.query_events(
                    default_start,
                    default_end,
                    archive_version=target_ver,
                    max_privacy_level=max_privacy_level,
                )
                ev = next((x for x in all_allowed if x.event_id == eid), None)
                if ev is not None:
                    evidence_pool[ev.event_id] = ev
            if ev is None:
                obs_lines.append(f"记录 '{eid}' 不存在或受隐私/版本限制不可见。")
            else:
                obs_lines.append(
                    f"[ev:{ev.event_id}] {ev.event_time_start.isoformat()} | {ev.text_summary} | "
                    f"数据={json.dumps(ev.payload, ensure_ascii=False)}"
                )

        obs_text = "\n".join(obs_lines)
        traces.append(
            StepTrace(
                step=step_idx,
                action=act.action,
                args=args_used,
                observation_preview=obs_text[:160].replace("\n", " "),
            )
        )
        messages.append(
            {
                "role": "user",
                "content": f"【工具返回】\n{obs_text}\n\n若信息已足够请立刻 action='finish' 回答；若还缺线索请继续调用工具。",
            }
        )

    if not final_answer:
        final_answer = "达到最大探索步数，未能完成作答。"

    valid_ids = set(evidence_pool.keys())
    cited = set(_EV_TAG_RE.findall(final_answer))
    bad_refs = sorted(cited - valid_ids)
    if bad_refs:
        final_answer += f"\n[CitationGuard 拦截] 无效引用: {bad_refs}"

    return ExplorationResult(
        question=question,
        archive_version=target_ver,
        model_id=provider.model_id,
        answer=final_answer,
        steps=traces,
        viewed_event_ids=sorted(valid_ids),
        citation_guard_passed=(len(bad_refs) == 0),
        rejected_citations=bad_refs,
    )
