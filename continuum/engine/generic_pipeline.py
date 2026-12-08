from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from continuum.domain.models import EventRecord, PrivacyLevel, ReviewClaim, ReviewResult
from continuum.engine.review_pipeline import _compute_uncovered_intervals
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider
from continuum.retrieval.embedder import LocalONNXEmbedder


_EXPLICIT_RANGE_RE = re.compile(
    r"(?:(\d{4})[年\-/])?(\d{1,2})[月\-/](\d{1,2})[日号]?\s*(?:到|至|~|-|—)\s*"
    r"(?:(\d{4})[年\-/])?(\d{1,2})[月\-/](\d{1,2})[日号]?"
)
_EXPLICIT_VERSION_RE = re.compile(r"\bv(\d+)\b", re.IGNORECASE)
_EV_TAG_RE = re.compile(r"\[ev:([A-Za-z0-9_\-]+)\]")
_IGNORED_METRIC_KEYS = {"episode", "start_sec", "end_sec", "start", "end", "id"}
_TEMPORAL_NOISE_RE = re.compile(
    r"(?:最近两周|近两周|这两周|最近一周|近一周|上周|最近|近期|之前|以前|请问|一下|帮我查|有没有|是不是|了吗|了没|吗|呢|\?|？)"
)


@dataclass
class GenericPipelineTrace:
    """Live stage-by-stage observability trace for the Advanced RAG pipeline."""

    start_date: str
    end_date: str
    search_query: str
    archive_version: int
    sql_candidate_count: int = 0
    recall_candidates: list[dict[str, Any]] = field(default_factory=list)
    rerank_kept: list[dict[str, Any]] = field(default_factory=list)
    rerank_dropped: list[dict[str, Any]] = field(default_factory=list)
    expanded_event_ids: list[str] = field(default_factory=list)
    deterministic_stats: list[str] = field(default_factory=list)
    coverage_gaps: list[str] = field(default_factory=list)
    stage_ms: dict[str, float] = field(default_factory=dict)
    skipped_llm_reason: str | None = None
    citation_guard_passed: bool = True
    rejected_citations: list[str] = field(default_factory=list)


def run_generic_review_with_trace(
    *,
    question: str,
    index: SQLiteReadIndex,
    embedder: LocalONNXEmbedder,
    provider: LlamaCppGGUFProvider,
    reranker: Any | None = None,
    today: str = "2026-12-03",
    archive_version: int | None = None,
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    top_k: int = 4,
    min_cosine: float = 0.30,
    min_rerank_prob: float = 0.008,
    on_stage: Any | None = None,
) -> tuple[ReviewResult, GenericPipelineTrace]:
    """Run the full Advanced RAG pipeline and capture every intermediate stage & timing."""
    t_total = time.perf_counter()

    def _emit(msg: str) -> None:
        if on_stage is not None:
            on_stage(msg)

    # Stage 1: Temporal parsing & hard bounds
    t0 = time.perf_counter()
    intent = parse_generic_intent_fast(question, today=today)
    target_ver = (
        archive_version
        if archive_version is not None
        else (intent.archive_version if intent.archive_version is not None else index.get_active_version())
    )
    dt_start = datetime.strptime(intent.start_date, "%Y-%m-%d").replace(
        hour=0, minute=0, second=0, tzinfo=timezone.utc
    )
    dt_end = datetime.strptime(intent.end_date, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc
    )
    trace = GenericPipelineTrace(
        start_date=intent.start_date,
        end_date=intent.end_date,
        search_query=intent.search_query,
        archive_version=target_ver,
    )
    trace.stage_ms["1_parse"] = round((time.perf_counter() - t0) * 1000, 1)
    _emit(f"[Step 1] 时间窗解析完成: {intent.start_date} ~ {intent.end_date} (版本 v{target_ver})")

    # Stage 2: SQL hard filter + Bi-Encoder broad recall
    t1 = time.perf_counter()
    sql_cands = index.query_events(
        dt_start,
        dt_end,
        domains=None,
        archive_version=target_ver,
        max_privacy_level=max_privacy_level,
    )
    trace.sql_candidate_count = len(sql_cands)
    recall_hits = index.hybrid_search(
        question if reranker is not None else intent.search_query,
        dt_start,
        dt_end,
        embedder=embedder,
        reranker=None,
        archive_version=target_ver,
        max_privacy_level=max_privacy_level,
        top_k=10,
        min_cosine=min_cosine,
    )
    enr_map = index.get_enrichment_map()
    for ev, rrf, cos in recall_hits:
        trace.recall_candidates.append(
            {
                "event_id": ev.event_id,
                "date": ev.event_time_start.strftime("%Y-%m-%d"),
                "summary": ev.text_summary,
                "tags": enr_map.get(ev.event_id, ""),
                "cosine": round(cos, 3),
            }
        )
    trace.stage_ms["2_recall"] = round((time.perf_counter() - t1) * 1000, 1)
    _emit(f"[Step 2] SQL硬过滤剩 {len(sql_cands)} 条 -> 向量粗召回 {len(recall_hits)} 条 ({trace.stage_ms['2_recall']} ms)")

    # Stage 3: Cross-Encoder Reranking & cliff cut
    t2 = time.perf_counter()
    kept_events: list[EventRecord] = []
    if reranker is not None and recall_hits:
        shortlist = [ev for ev, _, _ in recall_hits]
        cos_lookup = {ev.event_id: cos for ev, _, cos in recall_hits}
        docs = [
            f"{ev.event_time_start.strftime('%Y-%m-%d')} {ev.text_summary} {enr_map.get(ev.event_id, '')}".strip()
            for ev in shortlist
        ]
        probs = reranker.score(question, docs)
        paired = sorted(
            [(ev, prob, cos_lookup[ev.event_id]) for ev, prob in zip(shortlist, probs)],
            key=lambda x: x[1],
            reverse=True,
        )
        top_prob = paired[0][1] if paired else 0.0
        rel_floor = max(min_rerank_prob, top_prob * 0.12)

        for ev, prob, cos in paired:
            item = {
                "event_id": ev.event_id,
                "date": ev.event_time_start.strftime("%Y-%m-%d"),
                "summary": ev.text_summary,
                "prob": round(prob, 4),
                "cosine": round(cos, 3),
            }
            if top_prob >= min_rerank_prob and len(kept_events) < top_k and (
                prob >= rel_floor or (prob >= min_rerank_prob and cos >= 0.55)
            ):
                kept_events.append(ev)
                trace.rerank_kept.append(item)
            else:
                trace.rerank_dropped.append(item)
    else:
        for ev, rrf, cos in recall_hits[:top_k]:
            kept_events.append(ev)
            trace.rerank_kept.append(
                {
                    "event_id": ev.event_id,
                    "date": ev.event_time_start.strftime("%Y-%m-%d"),
                    "summary": ev.text_summary,
                    "prob": round(cos, 4),
                    "cosine": round(cos, 3),
                }
            )
    trace.stage_ms["3_rerank"] = round((time.perf_counter() - t2) * 1000, 1)
    _emit(
        f"[Step 3] Cross-Encoder精排保留 {len(kept_events)} 条 / 过滤噪声 {len(trace.rerank_dropped)} 条 ({trace.stage_ms['3_rerank']} ms)"
    )

    if not kept_events:
        trace.skipped_llm_reason = "精排后无达标相关证据，直接由系统拒答（跳过大模型调用）"
        trace.stage_ms["total"] = round((time.perf_counter() - t_total) * 1000, 1)
        empty_result = ReviewResult(
            archive_version=target_ver,
            window_start=dt_start,
            window_end=dt_end,
            model_id=provider.model_id,
            coverage_gaps=[],
            claims=[],
            narrative="当前时间范围内未查到相关记录。",
            citation_guard_passed=True,
            rejected_ungrounded_claims=0,
        )
        return empty_result, trace

    # Stage 4: Thread expansion + generic deterministic metrics + coverage check
    t3 = time.perf_counter()
    seed_ids = {e.event_id for e in kept_events}
    expanded_events = expand_correlated_threads(
        kept_events,
        index,
        dt_start=dt_start,
        dt_end=dt_end,
        archive_version=target_ver,
        max_privacy_level=max_privacy_level,
    )
    trace.expanded_event_ids = sorted({e.event_id for e in expanded_events} - seed_ids)
    retrieved_ordered = sorted(expanded_events, key=lambda e: (e.event_time_start, e.event_id))

    hit_domains = sorted({e.domain for e in retrieved_ordered})
    coverage_gaps: list[str] = []
    if hit_domains and dt_start.year >= 2025:
        cov_windows = index.get_coverage(dt_start, dt_end, domains=hit_domains, archive_version=target_ver)
        by_dom: dict[str, list] = {}
        for w in cov_windows:
            by_dom.setdefault(w.domain, []).append(w)
        for dom in hit_domains:
            if dom in by_dom:
                for gs, ge in _compute_uncovered_intervals(dt_start, dt_end, by_dom[dom]):
                    if gs.date() < ge.date():
                        coverage_gaps.append(f"在 [{gs.date()} ~ {ge.date()}] 存在部分数据导入缺口")
    trace.coverage_gaps = coverage_gaps

    generic_claims = aggregate_generic_metrics(retrieved_ordered)
    trace.deterministic_stats = [f"[{c.status}] {c.statement}" for c in generic_claims]
    trace.stage_ms["4_aggregate"] = round((time.perf_counter() - t3) * 1000, 1)
    _emit(
        f"[Step 4] 关联展开 +{len(trace.expanded_event_ids)} 条 | 确定性算子产出 {len(generic_claims)} 项统计，正在调用 Qwen2.5-3B..."
    )

    # Stage 5: Local Qwen2.5-3B synthesis
    t4 = time.perf_counter()
    ev_lines: list[str] = []
    for ev in retrieved_ordered:
        tags = enr_map.get(ev.event_id, "")
        tag_part = f" | 语义标签={tags}" if tags else ""
        ev_lines.append(
            f"- [{ev.event_time_start.strftime('%Y-%m-%d')}] {ev.text_summary}{tag_part} "
            f"| 附加数据={json.dumps(ev.payload, ensure_ascii=False)} [ev:{ev.event_id}]"
        )
    stat_lines = [f"- [{c.status}] {c.statement}" for c in generic_claims]
    gap_lines = [f"- {g}" for g in coverage_gaps]

    system_msg = (
        "你是 Continuum 本机离线个人记忆助手。以下「检索证据」与「自动统计」已经过精排核实与用户问题高度相关。\n"
        "请直接基于这些记录和统计用简洁自然的中文作答：\n"
        "1. 充分结合记录内容与语义标签回应用户的口语提问，不要轻易拒答；仅当记录与所问对象完全无关时才回答「当前时间范围内未查到相关记录」；\n"
        "2. 数值、年份和升降方向必须严格抄准「检索证据」与「自动统计」，禁止迎合用户问题中的错误前提；\n"
        "3. 若「自动统计」中标明 insufficient_data（如仅有 1 条观测无法判断趋势，或异步处理尚未完成），必须明确说明资料不足或尚未完成；\n"
        "4. 区分 status='proposed'（未确认提议）与 status='pending'/'fulfilled'/'closed'（已确认/已关闭状态）；\n"
        "5. 如需引用证据，必须严格抄准输入中的 [ev:事件ID]（带 ev_ 前缀），回答控制在 120 字以内。"
    )
    user_msg = (
        f"用户问题：{question}\n"
        f"检索窗口：{intent.start_date} ~ {intent.end_date}\n\n"
        f"检索证据（共 {len(retrieved_ordered)} 条）：\n"
        + "\n".join(ev_lines)
        + "\n\n自动数值与状态统计：\n"
        + ("\n".join(stat_lines) if stat_lines else "无数值统计项")
        + "\n\n数据缺口提示：\n"
        + ("\n".join(gap_lines) if gap_lines else "无")
        + "\n\n请直接作答："
    )
    resp = provider._llama.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.05,
        max_tokens=220,
    )
    narrative = str(resp["choices"][0]["message"]["content"]).strip()
    trace.stage_ms["5_llm"] = round((time.perf_counter() - t4) * 1000, 1)

    # Stage 6: CitationGuard
    valid_ids = {e.event_id for e in retrieved_ordered}
    cited = set(_EV_TAG_RE.findall(narrative))
    bad_refs = sorted(cited - valid_ids)
    rejected = len(bad_refs)
    if bad_refs:
        narrative += f"\n[CitationGuard 拦截] 无效引用: {bad_refs}"
    trace.citation_guard_passed = (rejected == 0)
    trace.rejected_citations = bad_refs
    trace.stage_ms["total"] = round((time.perf_counter() - t_total) * 1000, 1)

    result = ReviewResult(
        archive_version=target_ver,
        window_start=dt_start,
        window_end=dt_end,
        model_id=provider.model_id,
        coverage_gaps=coverage_gaps,
        claims=generic_claims,
        narrative=narrative,
        citation_guard_passed=(rejected == 0),
        rejected_ungrounded_claims=rejected,
    )
    return result, trace


class GenericQueryIntent(BaseModel):
    start_date: str = Field(description="Inclusive start date YYYY-MM-DD")
    end_date: str = Field(description="Inclusive end date YYYY-MM-DD")
    search_query: str = Field(description="Semantic search query")
    archive_version: int | None = None


def parse_generic_intent_fast(
    question: str,
    *,
    today: str = "2026-12-03",
) -> GenericQueryIntent:
    """Fast, domain-free temporal parser + raw semantic query extraction.

    Avoids wasting an extra 4s SLM call just to compute calendar dates or rewrite keywords,
    and avoids truncating '最近' into an overly narrow 7-day window.
    """
    ref = datetime.strptime(today, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    m_range = _EXPLICIT_RANGE_RE.search(question)
    if m_range:
        y1 = int(m_range.group(1)) if m_range.group(1) else ref.year
        m1, d1 = int(m_range.group(2)), int(m_range.group(3))
        y2 = int(m_range.group(4)) if m_range.group(4) else y1
        m2, d2 = int(m_range.group(5)), int(m_range.group(6))
        start_s = f"{y1:04d}-{m1:02d}-{d1:02d}"
        end_s = f"{y2:04d}-{m2:02d}-{d2:02d}"
    elif any(k in question for k in ("最近一周", "近一周", "上周", "这周")):
        start_s = (ref - timedelta(days=6)).strftime("%Y-%m-%d")
        end_s = today
    elif any(k in question for k in ("最近两周", "近两周", "这两周", "最近", "近期")):
        start_s = (ref - timedelta(days=13)).strftime("%Y-%m-%d")
        end_s = today
    elif any(k in question for k in ("最近一个月", "近一个月", "上个月")):
        start_s = (ref - timedelta(days=29)).strftime("%Y-%m-%d")
        end_s = today
    else:
        # Open-ended / historical query ("之前", "以前", or no explicit time anchor) -> full archive
        start_s = "2020-01-01"
        end_s = "2035-12-31"

    m_ver = _EXPLICIT_VERSION_RE.search(question)
    ver = int(m_ver.group(1)) if m_ver else None

    cleaned = _TEMPORAL_NOISE_RE.sub(" ", question)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    search_q = cleaned if len(cleaned) >= 2 else question.strip()

    return GenericQueryIntent(
        start_date=start_s,
        end_date=end_s,
        search_query=search_q,
        archive_version=ver,
    )


def expand_correlated_threads(
    seed_events: list[EventRecord],
    index: SQLiteReadIndex,
    *,
    dt_start: datetime,
    dt_end: datetime,
    archive_version: int,
    max_privacy_level: PrivacyLevel,
) -> list[EventRecord]:
    """Domain-agnostic thread expansion: if any retrieved event carries a correlation key
    ending in `_id` (e.g., decision_id, commitment_id, project_id), pull all sibling events
    in the same snapshot/window/privacy boundary so state chains are never truncated."""
    corr_pairs: set[tuple[str, Any]] = set()
    for ev in seed_events:
        for k, v in ev.payload.items():
            if k.endswith("_id") and v is not None:
                corr_pairs.add((k, v))

    if not corr_pairs:
        return seed_events

    all_in_window = index.query_events(
        dt_start,
        dt_end,
        domains=None,
        archive_version=archive_version,
        max_privacy_level=max_privacy_level,
    )
    by_id = {e.event_id: e for e in seed_events}
    for cand in all_in_window:
        if cand.event_id in by_id:
            continue
        for k, v in corr_pairs:
            if cand.payload.get(k) == v:
                by_id[cand.event_id] = cand
                break
    return list(by_id.values())


def aggregate_generic_metrics(events: list[EventRecord]) -> list[ReviewClaim]:
    """Domain-agnostic numeric & async-status aggregator over retrieved events.

    Works on ANY numeric payload key (weight_kg, volume_kg, cost_cny, sleep_hours, etc.)
    with ZERO hardcoded domain rules.
    """
    ordered = sorted(events, key=lambda e: (e.event_time_start, e.event_id))
    series: dict[str, list[tuple[EventRecord, float]]] = {}

    for ev in ordered:
        for k, v in ev.payload.items():
            if k in _IGNORED_METRIC_KEYS:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                series.setdefault(k, []).append((ev, float(v)))

    claims: list[ReviewClaim] = []
    for key, pts in sorted(series.items()):
        eids = [ev.event_id for ev, _ in pts]
        blobs = [r.blob_id for ev, _ in pts for r in ev.evidence_refs]
        if len(pts) == 1:
            ev0, val0 = pts[0]
            claims.append(
                ReviewClaim(
                    claim_id=f"metric_{key}",
                    topic=key,
                    statement=(
                        f"数值指标 {key} 在窗口内仅有 1 条观测"
                        f"（{ev0.event_time_start.strftime('%Y-%m-%d')}: {val0:g}），"
                        "资料不足以判断升降变化趋势。"
                    ),
                    status="insufficient_data",
                    evidence_event_ids=eids,
                    evidence_blob_ids=blobs,
                    numeric_value=None,
                )
            )
        else:
            vals = [val for _, val in pts]
            first_v, last_v = vals[0], vals[-1]
            delta = last_v - first_v
            total = sum(vals)
            avg = total / len(vals)
            if delta > 0:
                trend = f"上升 +{delta:g}（未下降）"
            elif delta < 0:
                trend = f"下降 {delta:g}"
            else:
                trend = "持平（0）"
            claims.append(
                ReviewClaim(
                    claim_id=f"metric_{key}",
                    topic=key,
                    statement=(
                        f"数值指标 {key} 共 {len(vals)} 条记录：合计 {total:g}，均值 {avg:.2f}，"
                        f"从 {first_v:g} 变为 {last_v:g}，呈{trend}。"
                    ),
                    status="supported",
                    evidence_event_ids=eids,
                    evidence_blob_ids=blobs,
                    numeric_value=delta,
                )
            )

    # Generic async media notice (domain-free)
    for ev in ordered:
        pstat = ev.payload.get("processing_status")
        if isinstance(pstat, str) and pstat.startswith("pending_"):
            claims.append(
                ReviewClaim(
                    claim_id=f"async_{ev.event_id}",
                    topic="async_media",
                    statement=f"记录 {ev.event_id}（{ev.text_summary}）原件已归档，但异步处理尚未完成（状态={pstat}）。",
                    status="insufficient_data",
                    evidence_event_ids=[ev.event_id],
                    evidence_blob_ids=[r.blob_id for r in ev.evidence_refs],
                )
            )
    return claims


def run_generic_review(
    *,
    question: str,
    index: SQLiteReadIndex,
    embedder: LocalONNXEmbedder,
    provider: LlamaCppGGUFProvider,
    reranker: Any | None = None,
    today: str = "2026-12-03",
    archive_version: int | None = None,
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
    top_k: int = 4,
    min_cosine: float = 0.30,
    min_rerank_prob: float = 0.008,
) -> tuple[ReviewResult, GenericQueryIntent, list[tuple[EventRecord, float, float]]]:
    """End-to-end rule-free review (1 SLM call max; 0 calls when Reranker rejects all candidates):
    Fast Temporal Parser -> Hard bi-temporal SQL + ONNX Recall + Cross-Encoder Rerank
    -> Thread Expansion -> Generic Aggregator -> Grounded 3B SLM -> Generic CitationGuard.
    """
    intent = parse_generic_intent_fast(question, today=today)
    target_ver = (
        archive_version
        if archive_version is not None
        else (intent.archive_version if intent.archive_version is not None else index.get_active_version())
    )

    dt_start = datetime.strptime(intent.start_date, "%Y-%m-%d").replace(
        hour=0, minute=0, second=0, tzinfo=timezone.utc
    )
    dt_end = datetime.strptime(intent.end_date, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc
    )

    hits = index.hybrid_search(
        question if reranker is not None else intent.search_query,
        dt_start,
        dt_end,
        embedder=embedder,
        reranker=reranker,
        archive_version=target_ver,
        max_privacy_level=max_privacy_level,
        top_k=top_k,
        min_cosine=min_cosine,
        min_rerank_prob=min_rerank_prob,
    )

    # Code-owned empty abstention: when no evidence clears semantic/lexical threshold,
    # return immediately (<30 ms) without invoking SLM (eliminates empty-context hallucination).
    if not hits:
        empty_result = ReviewResult(
            archive_version=target_ver,
            window_start=dt_start,
            window_end=dt_end,
            model_id=provider.model_id,
            coverage_gaps=[],
            claims=[],
            narrative="当前时间范围内未查到相关记录。",
            citation_guard_passed=True,
            rejected_ungrounded_claims=0,
        )
        return empty_result, intent, []

    seed_events = [ev for ev, _, _ in hits]
    expanded_events = expand_correlated_threads(
        seed_events,
        index,
        dt_start=dt_start,
        dt_end=dt_end,
        archive_version=target_ver,
        max_privacy_level=max_privacy_level,
    )
    retrieved_ordered = sorted(expanded_events, key=lambda e: (e.event_time_start, e.event_id))

    # Generic coverage gap check for domains represented in retrieved hits
    hit_domains = sorted({e.domain for e in retrieved_ordered})
    coverage_gaps: list[str] = []
    if hit_domains and dt_start.year >= 2025:
        cov_windows = index.get_coverage(dt_start, dt_end, domains=hit_domains, archive_version=target_ver)
        by_dom: dict[str, list] = {}
        for w in cov_windows:
            by_dom.setdefault(w.domain, []).append(w)
        for dom in hit_domains:
            if dom in by_dom:
                for gs, ge in _compute_uncovered_intervals(dt_start, dt_end, by_dom[dom]):
                    if gs.date() < ge.date():
                        coverage_gaps.append(f"在 [{gs.date()} ~ {ge.date()}] 存在部分数据导入缺口")

    generic_claims = aggregate_generic_metrics(retrieved_ordered)

    enr_map = index.get_enrichment_map()
    ev_lines: list[str] = []
    for ev in retrieved_ordered:
        tags = enr_map.get(ev.event_id, "")
        tag_part = f" | 语义标签={tags}" if tags else ""
        ev_lines.append(
            f"- [{ev.event_time_start.strftime('%Y-%m-%d')}] {ev.text_summary}{tag_part} "
            f"| 附加数据={json.dumps(ev.payload, ensure_ascii=False)} [ev:{ev.event_id}]"
        )
    stat_lines = [f"- [{c.status}] {c.statement}" for c in generic_claims]
    gap_lines = [f"- {g}" for g in coverage_gaps]

    system_msg = (
        "你是 Continuum 本机离线个人记忆助手。以下「检索证据」与「自动统计」已经过精排核实与用户问题高度相关。\n"
        "请直接基于这些记录和统计用简洁自然的中文作答：\n"
        "1. 充分结合记录内容与语义标签回应用户的口语提问，不要轻易拒答；仅当记录与所问对象完全无关时才回答「当前时间范围内未查到相关记录」；\n"
        "2. 数值、年份和升降方向必须严格抄准「检索证据」与「自动统计」，禁止迎合用户问题中的错误前提；\n"
        "3. 若「自动统计」中标明 insufficient_data（如仅有 1 条观测无法判断趋势，或异步处理尚未完成），必须明确说明资料不足或尚未完成；\n"
        "4. 区分 status='proposed'（未确认提议）与 status='pending'/'fulfilled'/'closed'（已确认/已关闭状态）；\n"
        "5. 如需引用证据，必须严格抄准输入中的 [ev:事件ID]（带 ev_ 前缀），回答控制在 120 字以内。"
    )
    user_msg = (
        f"用户问题：{question}\n"
        f"检索窗口：{intent.start_date} ~ {intent.end_date}\n\n"
        f"检索证据（共 {len(retrieved_ordered)} 条）：\n"
        + "\n".join(ev_lines)
        + "\n\n自动数值与状态统计：\n"
        + ("\n".join(stat_lines) if stat_lines else "无数值统计项")
        + "\n\n数据缺口提示：\n"
        + ("\n".join(gap_lines) if gap_lines else "无")
        + "\n\n请直接作答："
    )
    resp = provider._llama.create_chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.05,
        max_tokens=220,
    )
    narrative = str(resp["choices"][0]["message"]["content"]).strip()

    # Generic CitationGuard: validate every cited [ev:...] belongs to retrieved_ordered
    valid_ids = {e.event_id for e in retrieved_ordered}
    cited = set(_EV_TAG_RE.findall(narrative))
    bad_refs = sorted(cited - valid_ids)
    rejected = len(bad_refs)
    if bad_refs:
        narrative += f"\n[CitationGuard 拦截] 无效引用: {bad_refs}"

    result = ReviewResult(
        archive_version=target_ver,
        window_start=dt_start,
        window_end=dt_end,
        model_id=provider.model_id,
        coverage_gaps=coverage_gaps,
        claims=generic_claims,
        narrative=narrative,
        citation_guard_passed=(rejected == 0),
        rejected_ungrounded_claims=rejected,
    )
    return result, intent, hits
