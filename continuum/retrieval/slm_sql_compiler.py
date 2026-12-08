from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from continuum.domain.models import PrivacyLevel
from continuum.inference.providers import LlamaCppGGUFProvider


ALLOWED_TOPICS = (
    "body_weight",
    "workout_session",
    "podcast",
    "commitment",
    "decision",
    "diary",
    "all",
)

_EXPLICIT_VERSION_RE = re.compile(r"\bv(\d+)\b", re.IGNORECASE)


class StructuredSQLIntent(BaseModel):
    start_date: str = Field(description="Inclusive start date YYYY-MM-DD")
    end_date: str = Field(description="Inclusive end date YYYY-MM-DD")
    topic: str = Field(default="all")
    archive_version: int | None = None
    keyword: str | None = None


# Notice: archive_version and internal 12-value event_types are intentionally NOT exposed
# to the 1.5B SLM — only clean coarse semantic intent + date window.
INTENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "start_date": {"type": "string"},
        "end_date": {"type": "string"},
        "topic": {"type": "string", "enum": list(ALLOWED_TOPICS)},
        "keyword": {"type": ["string", "null"]},
    },
    "required": ["start_date", "end_date", "topic", "keyword"],
    "additionalProperties": False,
}


def compile_intent_to_parameterized_sql(
    intent: StructuredSQLIntent,
    *,
    default_version: int,
    enforced_max_privacy: PrivacyLevel,
) -> tuple[str, list[Any]]:
    """Deterministically compile a validated coarse SLM intent into safe parameterized SQL.

    Bi-temporal visibility, tombstone exclusion, and privacy floor are ALWAYS hard-injected
    by the compiler and cannot be bypassed by prompt injection or model mistakes.
    """
    ver = intent.archive_version if (intent.archive_version and intent.archive_version >= 1) else default_version
    dt_start = datetime.strptime(intent.start_date, "%Y-%m-%d").replace(
        hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc
    )
    dt_end = datetime.strptime(intent.end_date, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc
    )

    start_iso = dt_start.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    end_iso = dt_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    clauses = [
        "archive_version <= ?",
        "(superseded_at_version IS NULL OR superseded_at_version > ?)",
        "is_tombstone = 0",
        "privacy_level >= ?",
        "event_time_end >= ?",
        "event_time_start <= ?",
    ]
    params: list[Any] = [ver, ver, int(enforced_max_privacy), start_iso, end_iso]

    topic = intent.topic
    if topic == "body_weight":
        clauses.append("domain = ?")
        clauses.append("event_type = ?")
        params.extend(["workout", "body_weight"])
    elif topic == "workout_session":
        clauses.append("domain = ?")
        clauses.append("event_type = ?")
        params.extend(["workout", "workout_session"])
    elif topic in ("podcast", "commitment", "decision", "diary"):
        clauses.append("domain = ?")
        params.append(topic)

    # Only apply keyword filter if it is not redundant with the chosen topic label
    redundant_kws = {"体重", "称重", "拉日", "训练", "播客", "承诺", "提议", "决定", "日记", "原文", "L0", "l0"}
    if intent.keyword and intent.keyword.strip() and intent.keyword.strip() not in redundant_kws:
        kw = f"%{intent.keyword.strip()}%"
        clauses.append("(text_summary LIKE ? OR payload_json LIKE ?)")
        params.extend([kw, kw])

    sql = (
        "SELECT event_id, archive_version, domain, event_type, event_time_start, privacy_level, text_summary, payload_json\n"
        "FROM events_idx\n"
        "WHERE " + "\n  AND ".join(clauses) + "\n"
        "ORDER BY event_time_start ASC, event_id ASC;"
    )
    return sql, params


def slm_extract_intent(
    provider: LlamaCppGGUFProvider,
    question: str,
    *,
    today: str = "2026-12-03",
) -> StructuredSQLIntent:
    """Use local in-process GGUF model with compact JSON Schema grammar to extract query intent.
    Explicit version flags (e.g. 'v2') are extracted deterministically so the SLM never hallucinates them.
    """
    system_prompt = (
        f"你是 Continuum 查询意图解析器。当前日期是 {today}。\n"
        "把用户中文问题转为严格符合 JSON Schema 的 4 字段对象（start_date, end_date, topic, keyword）。\n"
        "日期规则：\n"
        f"- '最近两周' = 2026-11-20 到 {today}；\n"
        f"- '最近一周' = 2026-11-27 到 {today}；\n"
        "- 若问题给出明确起止日期（如 11月20日到12月3日），严格按 YYYY-MM-DD 填写；\n"
        "- 若未提日期，默认 2026-11-10 到 2026-12-05。\n"
        "topic 映射（只能从枚举中选 1 个）：\n"
        "- 体重/称重 -> body_weight\n"
        "- 拉日/训练量/训练记录 -> workout_session\n"
        "- 播客/音频 -> podcast\n"
        "- 承诺/提议 -> commitment\n"
        "- 决定/选调 -> decision\n"
        "- 日记/聊天原文 -> diary\n"
        "- 跨多个主题 -> all\n"
        "keyword：仅在寻找特定专有名词（如 '选调'、'国网'）时填，其余填 null。"
    )
    resp = provider._llama.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object", "schema": INTENT_JSON_SCHEMA},
        temperature=0.0,
        max_tokens=120,
    )
    raw = str(resp["choices"][0]["message"]["content"]).strip()
    intent = StructuredSQLIntent.model_validate_json(raw)

    # Deterministic extraction of explicit archive version (e.g., "按 v2 档案")
    m_ver = _EXPLICIT_VERSION_RE.search(question)
    intent.archive_version = int(m_ver.group(1)) if m_ver else None
    return intent


def slm_raw_text_to_sql(
    provider: LlamaCppGGUFProvider,
    question: str,
    *,
    today: str = "2026-12-03",
    target_version: int = 4,
    enforced_max_privacy: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
) -> str:
    """Baseline: ask the exact same local GGUF model to directly generate raw SQLite SQL."""
    ddl = """
CREATE TABLE events_idx (
    event_id TEXT PRIMARY KEY,
    archive_version INTEGER NOT NULL,
    superseded_at_version INTEGER,
    domain TEXT NOT NULL, -- workout | podcast | commitment | decision | diary
    event_type TEXT NOT NULL, -- workout_session | body_weight | podcast_draft | podcast_published | commitment_confirmed | commitment_fulfilled | commitment_proposed | decision_opened | decision_updated | decision_closed | chat_raw | daily_summary
    event_time_start TEXT NOT NULL, -- ISO UTC e.g. '2026-11-25T19:00:00.000000Z'
    event_time_end TEXT NOT NULL,
    privacy_level INTEGER NOT NULL, -- 0=L0(绝密), 1=L1(受控), 2=L2(聚合)
    is_tombstone INTEGER NOT NULL, -- 0=有效, 1=已撤回
    payload_json TEXT NOT NULL,
    text_summary TEXT NOT NULL
);
""".strip()
    prompt = (
        f"当前日期是 {today}，默认档案版本={target_version}，允许最低 privacy_level>={int(enforced_max_privacy)}。\n"
        f"SQLite 表结构：\n{ddl}\n\n"
        "规则：只输出一条可直接执行的 SQLite SELECT 语句（返回 event_id 等字段），不要解释，不要 markdown 代码块。\n"
        f"用户问题：{question}\nSQL:"
    )
    resp = provider._llama.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=220,
    )
    sql = str(resp["choices"][0]["message"]["content"]).strip()
    if sql.startswith("```"):
        lines = [ln for ln in sql.splitlines() if not ln.strip().startswith("```")]
        sql = "\n".join(lines).strip()
    return sql


def execute_readonly_sql(conn: sqlite3.Connection, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
    sql_clean = sql.strip()
    if not sql_clean.lower().startswith("select"):
        raise ValueError("Only SELECT statements are allowed")
    cur = conn.execute(sql_clean, params or [])
    cols = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(cols, row)) for row in cur.fetchall()]
