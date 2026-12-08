from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from continuum.domain.models import PrivacyLevel, QueryPlan

_EXPLICIT_RANGE_RE = re.compile(
    r"(?:(\d{4})[年\-/])?(\d{1,2})[月\-/](\d{1,2})[日号]?\s*(?:到|至|~|-|—)\s*"
    r"(?:(\d{4})[年\-/])?(\d{1,2})[月\-/](\d{1,2})[日号]?"
)
_SINGLE_DATE_RE = re.compile(r"(?:(\d{4})[年\-/])?(\d{1,2})[月\-/](\d{1,2})[日号]?")
_VERSION_RE = re.compile(r"\bv(\d+)\b", re.IGNORECASE)

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "workout": ("训练", "拉日", "推日", "腿日", "体重", "称重", "健身", "workout", "weight", "pull"),
    "podcast": ("播客", "音频", "节目", "第四期", "小宇宙", "podcast", "audio"),
    "commitment": ("承诺", "兑现", "到期", "提议", "待办", "国网", "commitment"),
    "decision": ("决定", "选调", "关闭", "方案", "decision"),
    "diary": ("日记", "聊天", "对话", "记录", "原文", "muse", "diary", "chat"),
}


class QueryCompiler:
    """Constrained natural-language -> QueryPlan compiler (deterministic core, SLM-extensible)."""

    def __init__(self, default_year: int = 2026) -> None:
        self.default_year = default_year

    def compile(
        self,
        question: str,
        *,
        reference_now: datetime | None = None,
        archive_version: int | None = None,
        max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    ) -> QueryPlan:
        now = reference_now or datetime(self.default_year, 12, 3, 23, 59, tzinfo=timezone.utc)
        start, end = self._parse_time_window(question, now)
        domains = self._parse_domains(question)
        ver = archive_version
        if ver is None:
            m_ver = _VERSION_RE.search(question)
            if m_ver:
                ver = int(m_ver.group(1))

        keywords = self._extract_keywords(question)
        return QueryPlan(
            question=question,
            start=start,
            end=end,
            domains=domains,
            archive_version=ver,
            max_privacy_level=max_privacy_level,
            keywords=keywords,
        )

    def _parse_time_window(self, text: str, now: datetime) -> tuple[datetime, datetime]:
        m_range = _EXPLICIT_RANGE_RE.search(text)
        if m_range:
            y1 = int(m_range.group(1)) if m_range.group(1) else now.year
            m1, d1 = int(m_range.group(2)), int(m_range.group(3))
            y2 = int(m_range.group(4)) if m_range.group(4) else y1
            m2, d2 = int(m_range.group(5)), int(m_range.group(6))
            start = datetime(y1, m1, d1, 0, 0, tzinfo=timezone.utc)
            end = datetime(y2, m2, d2, 23, 59, 59, tzinfo=timezone.utc)
            return start, end

        if "最近两周" in text or "近两周" in text:
            end = now.replace(hour=23, minute=59, second=59, microsecond=0)
            start = (end - timedelta(days=13)).replace(hour=0, minute=0, second=0, microsecond=0)
            return start, end

        if "最近一周" in text or "近一周" in text or "上周" in text:
            end = now.replace(hour=23, minute=59, second=59, microsecond=0)
            start = (end - timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0)
            return start, end

        m_single = _SINGLE_DATE_RE.search(text)
        if m_single:
            y = int(m_single.group(1)) if m_single.group(1) else now.year
            m, d = int(m_single.group(2)), int(m_single.group(3))
            anchor = datetime(y, m, d, 0, 0, tzinfo=timezone.utc)
            if "前几天" in text or "前三天" in text or "前3天" in text:
                return anchor - timedelta(days=3), anchor.replace(hour=23, minute=59, second=59)
            return anchor, anchor.replace(hour=23, minute=59, second=59)

        # Fallback: 30-day window ending at reference_now
        end = now.replace(hour=23, minute=59, second=59, microsecond=0)
        start = (end - timedelta(days=29)).replace(hour=0, minute=0, second=0, microsecond=0)
        return start, end

    @staticmethod
    def _parse_domains(text: str) -> list[str]:
        lower = text.lower()
        matched: list[str] = []
        for dom, kws in _DOMAIN_KEYWORDS.items():
            if any(k in lower for k in kws):
                matched.append(dom)
        return matched or ["workout", "podcast", "commitment", "decision", "diary"]

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        tokens: list[str] = []
        for kw in ("国网", "选调", "第四期", "拉日", "体重", "播客", "私人", "音频"):
            if kw in text:
                tokens.append(kw)
        return tokens
