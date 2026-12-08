from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from continuum.domain.models import (
    CoverageWindow,
    EventRecord,
    PrivacyLevel,
    ReviewClaim,
    ReviewDiff,
    ReviewResult,
)
from continuum.engine.dag import DAGExecutor, DAGWorkflow, ExecutionTrace, NodeCache, NodeRef, NodeRegistry, NodeSpec
from continuum.engine.model_manager import ModelManager
from continuum.index.base import ReadIndex
from continuum.inference.providers import InferenceProvider
from continuum.retrieval.query_compiler import QueryCompiler


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _compute_uncovered_intervals(
    query_start: datetime,
    query_end: datetime,
    windows: list[CoverageWindow],
) -> list[tuple[datetime, datetime]]:
    """Subtract union of covered intervals from [query_start, query_end]."""
    q_start = _as_utc(query_start)
    q_end = _as_utc(query_end)
    if q_end <= q_start:
        return []

    clipped: list[tuple[datetime, datetime]] = []
    for w in windows:
        ws = max(_as_utc(w.start), q_start)
        we = min(_as_utc(w.end), q_end)
        if we > ws:
            clipped.append((ws, we))

    if not clipped:
        return [(q_start, q_end)]

    clipped.sort(key=lambda pair: pair[0])
    merged: list[tuple[datetime, datetime]] = [clipped[0]]
    for s, e in clipped[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))

    gaps: list[tuple[datetime, datetime]] = []
    cursor = q_start
    for s, e in merged:
        if s > cursor:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < q_end:
        gaps.append((cursor, q_end))
    return gaps


_EV_TAG_RE = re.compile(r"\[ev:([A-Za-z0-9_\-]+)\]")


def build_default_registry() -> NodeRegistry:
    registry = NodeRegistry()

    @registry.register("CoverageCheck")
    def _coverage_check(
        inputs: dict[str, Any],
        archive_version: int,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        index: ReadIndex = context["index"]
        start = datetime.fromisoformat(inputs["start"])
        end = datetime.fromisoformat(inputs["end"])
        domains: list[str] = inputs.get("domains") or []

        windows: list[CoverageWindow] = index.get_coverage(
            start, end, domains=domains or None, archive_version=archive_version
        )
        by_domain: dict[str, list[CoverageWindow]] = {}
        for w in windows:
            by_domain.setdefault(w.domain, []).append(w)

        gaps: list[str] = []
        for dom in domains:
            dom_windows = by_domain.get(dom, [])
            if not dom_windows:
                gaps.append(f"域 '{dom}' 在 [{start.date()} ~ {end.date()}] 无已导入覆盖记录")
                continue
            uncovered = _compute_uncovered_intervals(start, end, dom_windows)
            for gs, ge in uncovered:
                gaps.append(
                    f"域 '{dom}' 在 [{gs.date()} ~ {ge.date()}] 存在部分覆盖缺口"
                )
        return {
            "coverage_windows": [w.model_dump(mode="json") for w in windows],
            "coverage_gaps": gaps,
        }

    @registry.register("EventRetrieval")
    def _event_retrieval(
        inputs: dict[str, Any],
        archive_version: int,
        context: dict[str, Any],
    ) -> list[EventRecord]:
        index: ReadIndex = context["index"]
        start = datetime.fromisoformat(inputs["start"])
        end = datetime.fromisoformat(inputs["end"])
        domains: list[str] = inputs.get("domains") or []
        max_priv = PrivacyLevel(inputs.get("max_privacy_level", PrivacyLevel.L0_LOCAL_ONLY))
        keywords: list[str] = inputs.get("keywords") or []

        return index.query_events(
            start,
            end,
            domains=domains or None,
            archive_version=archive_version,
            max_privacy_level=max_priv,
            keywords=keywords or None,
        )

    @registry.register("DeterministicMetrics")
    def _deterministic_metrics(
        inputs: dict[str, Any],
        archive_version: int,
        context: dict[str, Any],
    ) -> list[ReviewClaim]:
        events: list[EventRecord] = inputs["events"]
        claims: list[ReviewClaim] = []

        # 1. Workout volume (pull day)
        pull_events = [
            e
            for e in events
            if e.domain == "workout"
            and e.event_type == "workout_session"
            and e.payload.get("split") == "pull"
        ]
        if len(pull_events) >= 2:
            vols = [float(e.payload.get("volume_kg", 0.0)) for e in pull_events]
            delta = vols[-1] - vols[0]
            if delta > 0:
                trend_word = f"上升 +{delta:.1f} kg（未下降）"
            elif delta < 0:
                trend_word = f"下降 {delta:.1f} kg"
            else:
                trend_word = "持平（0.0 kg）"
            claims.append(
                ReviewClaim(
                    claim_id="workout_pull_volume",
                    topic="workout",
                    statement=f"拉日训练共 {len(pull_events)} 次，训练量从 {vols[0]:.1f} kg 变为 {vols[-1]:.1f} kg，呈{trend_word}。",
                    status="supported",
                    evidence_event_ids=[e.event_id for e in pull_events],
                    evidence_blob_ids=[r.blob_id for e in pull_events for r in e.evidence_refs],
                    numeric_value=delta,
                )
            )
        elif len(pull_events) == 1:
            e = pull_events[0]
            vol = float(e.payload.get("volume_kg", 0.0))
            claims.append(
                ReviewClaim(
                    claim_id="workout_pull_volume",
                    topic="workout",
                    statement=f"窗口内仅观测到 1 次拉日训练（{vol:.1f} kg），资料不足以判断训练量升降趋势。",
                    status="insufficient_data",
                    evidence_event_ids=[e.event_id],
                    evidence_blob_ids=[r.blob_id for r in e.evidence_refs],
                    numeric_value=None,
                )
            )

        # 2. Body weight trend
        weight_events = [
            e for e in events if e.domain == "workout" and e.event_type == "body_weight"
        ]
        if len(weight_events) >= 2:
            w0 = float(weight_events[0].payload["weight_kg"])
            w1 = float(weight_events[-1].payload["weight_kg"])
            delta = w1 - w0
            claims.append(
                ReviewClaim(
                    claim_id="body_weight_trend",
                    topic="weight",
                    statement=f"窗口内有 {len(weight_events)} 次称重，体重从 {w0:.1f} kg 变化至 {w1:.1f} kg（{delta:+.1f} kg）。",
                    status="supported",
                    evidence_event_ids=[e.event_id for e in weight_events],
                    evidence_blob_ids=[r.blob_id for e in weight_events for r in e.evidence_refs],
                    numeric_value=delta,
                )
            )
        elif len(weight_events) == 1:
            e = weight_events[0]
            w0 = float(e.payload["weight_kg"])
            claims.append(
                ReviewClaim(
                    claim_id="body_weight_trend",
                    topic="weight",
                    statement=f"窗口内仅有 1 次称重记录（{w0:.1f} kg），无法判断体重变化趋势。",
                    status="insufficient_data",
                    evidence_event_ids=[e.event_id],
                    evidence_blob_ids=[r.blob_id for r in e.evidence_refs],
                    numeric_value=None,
                )
            )

        # 3. Podcast publications & linked raw media
        pod_events = [
            e for e in events if e.domain == "podcast" and e.event_type == "podcast_published"
        ]
        if pod_events:
            titles = [str(e.payload.get("title", e.event_id)) for e in pod_events]
            claims.append(
                ReviewClaim(
                    claim_id="podcast_published",
                    topic="podcast",
                    statement=f"窗口内发布 {len(pod_events)} 期播客：{'、'.join(titles)}。",
                    status="supported",
                    evidence_event_ids=[e.event_id for e in pod_events],
                    evidence_blob_ids=[r.blob_id for e in pod_events for r in e.evidence_refs],
                    numeric_value=float(len(pod_events)),
                )
            )

        # 4. Commitment state-machine ledger (strictly separates confirmed vs unconfirmed proposals)
        commit_events = [e for e in events if e.domain == "commitment"]
        if commit_events:
            by_cid: dict[str, list[EventRecord]] = {}
            for ev in commit_events:
                cid = str(ev.payload.get("commitment_id", ev.event_id))
                by_cid.setdefault(cid, []).append(ev)

            pending_cids: list[str] = []
            pending_eids: list[str] = []
            fulfilled_cids: list[str] = []
            fulfilled_eids: list[str] = []
            proposed_cids: list[str] = []
            proposed_eids: list[str] = []

            for cid, seq in sorted(by_cid.items()):
                latest = seq[-1]
                st = str(latest.payload.get("status", "proposed"))
                title = str(latest.payload.get("title", cid))
                eids = [x.event_id for x in seq]
                if st == "pending":
                    due = latest.payload.get("due_date")
                    label = f"{title}(截止 {due})" if due else title
                    pending_cids.append(label)
                    pending_eids.extend(eids)
                elif st == "fulfilled":
                    fulfilled_cids.append(title)
                    fulfilled_eids.extend(eids)
                else:
                    proposed_cids.append(title)
                    proposed_eids.extend(eids)

            if pending_cids:
                claims.append(
                    ReviewClaim(
                        claim_id="commitment_confirmed_pending",
                        topic="commitment",
                        statement=f"已确认待兑现承诺 {len(pending_cids)} 项：{'；'.join(pending_cids)}。",
                        status="supported",
                        evidence_event_ids=pending_eids,
                        numeric_value=float(len(pending_cids)),
                    )
                )
            if fulfilled_cids:
                claims.append(
                    ReviewClaim(
                        claim_id="commitment_fulfilled",
                        topic="commitment",
                        statement=f"已兑现承诺 {len(fulfilled_cids)} 项：{'；'.join(fulfilled_cids)}。",
                        status="supported",
                        evidence_event_ids=fulfilled_eids,
                        numeric_value=float(len(fulfilled_cids)),
                    )
                )
            if proposed_cids:
                claims.append(
                    ReviewClaim(
                        claim_id="commitment_excluded_proposals",
                        topic="commitment",
                        statement=f"排除未确认提议 {len(proposed_cids)} 项（未计入正式承诺）：{'；'.join(proposed_cids)}。",
                        status="supported",
                        evidence_event_ids=proposed_eids,
                        numeric_value=float(len(proposed_cids)),
                    )
                )

        # 5. Decision state-machine ledger (full evolution chain)
        decision_events = [e for e in events if e.domain == "decision"]
        if decision_events:
            by_did: dict[str, list[EventRecord]] = {}
            for ev in decision_events:
                did = str(ev.payload.get("decision_id", ev.event_id))
                by_did.setdefault(did, []).append(ev)

            for did, seq in sorted(by_did.items()):
                latest = seq[-1]
                title = str(latest.payload.get("title", did))
                st = str(latest.payload.get("status", "open"))
                conclusion = str(latest.payload.get("conclusion", ""))
                trail = " -> ".join(str(x.payload.get("stage", x.event_type)) for x in seq)
                claims.append(
                    ReviewClaim(
                        claim_id=f"decision_{did}",
                        topic="decision",
                        statement=f"决定「{title}」当前状态={st}（轨迹：{trail}）{f'，结论：{conclusion}' if conclusion else ''}。",
                        status="supported",
                        evidence_event_ids=[x.event_id for x in seq],
                        evidence_blob_ids=[r.blob_id for x in seq for r in x.evidence_refs],
                    )
                )

        # 6. Diary / general notes (already privacy-filtered by EventRetrieval)
        diary_events = [e for e in events if e.domain == "diary"]
        if diary_events:
            snippets = [
                f"{e.event_time_start.strftime('%m/%d')}: {e.text_summary or e.payload.get('summary') or e.payload.get('note', '')}"
                for e in diary_events
            ]
            claims.append(
                ReviewClaim(
                    claim_id="diary_records",
                    topic="diary",
                    statement=f"窗口内可见 {len(diary_events)} 条日记/摘要：{'；'.join(snippets)}。",
                    status="supported",
                    evidence_event_ids=[e.event_id for e in diary_events],
                    evidence_blob_ids=[r.blob_id for e in diary_events for r in e.evidence_refs],
                    numeric_value=float(len(diary_events)),
                )
            )

        # 7. Async media processing status (pending_asr / pending_ocr)
        pending_media = [
            e
            for e in events
            if e.payload.get("processing_status") in ("pending_asr", "pending_ocr", "pending_embed")
        ]
        if pending_media:
            items = [
                f"{e.payload.get('title', e.event_id)}({e.payload['processing_status']})"
                for e in pending_media
            ]
            claims.append(
                ReviewClaim(
                    claim_id="async_media_pending",
                    topic="media",
                    statement=f"以下媒体原件已归档，但异步转写/识别尚未完成（处理中）：{'、'.join(items)}。",
                    status="insufficient_data",
                    evidence_event_ids=[e.event_id for e in pending_media],
                    evidence_blob_ids=[r.blob_id for e in pending_media for r in e.evidence_refs],
                )
            )

        return claims

    @registry.register("SynthesizeReview")
    def _synthesize_review(
        inputs: dict[str, Any],
        archive_version: int,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        model_manager: ModelManager = context["model_manager"]
        model_id: str = inputs["model_id"]
        provider: InferenceProvider = model_manager.acquire(model_id)
        narrative = provider.synthesize_narrative(
            question=inputs["question"],
            claims=inputs["claims"],
            coverage_gaps=inputs["coverage_gaps"],
            events=inputs["events"],
        )
        return {
            "model_id": provider.model_id,
            "narrative": narrative,
        }

    @registry.register("CitationGuard")
    def _citation_guard(
        inputs: dict[str, Any],
        archive_version: int,
        context: dict[str, Any],
    ) -> ReviewResult:
        events: list[EventRecord] = inputs["events"]
        valid_ids = {e.event_id for e in events}
        raw_claims: list[ReviewClaim] = inputs["claims"]
        verified_claims: list[ReviewClaim] = []
        rejected = 0

        for claim in raw_claims:
            if claim.status == "supported":
                if not claim.evidence_event_ids or not set(claim.evidence_event_ids).issubset(valid_ids):
                    rejected += 1
                    continue
            verified_claims.append(claim)

        narrative = str(inputs["synthesis"]["narrative"])
        cited_in_narrative = set(_EV_TAG_RE.findall(narrative))
        hallucinated_refs = sorted(cited_in_narrative - valid_ids)
        if hallucinated_refs:
            rejected += len(hallucinated_refs)
            narrative = (
                narrative
                + f"\n[CitationGuard 拦截] 检测到未在当前档案版本检索结果中的无效引用: {hallucinated_refs}"
            )

        # Surface any pending asynchronous media jobs (e.g., pending_asr / pending_ocr) as explicit notices
        all_gaps = list(inputs["coverage_gaps"])
        for ev in events:
            proc_status = ev.payload.get("processing_status")
            if proc_status in ("pending_asr", "pending_ocr", "pending_embed"):
                all_gaps.append(
                    f"事件 '{ev.event_id}' 原件已归档，但异步处理尚未完成 ({proc_status})"
                )

        return ReviewResult(
            archive_version=archive_version,
            window_start=datetime.fromisoformat(inputs["start"]),
            window_end=datetime.fromisoformat(inputs["end"]),
            model_id=inputs["synthesis"]["model_id"],
            coverage_gaps=all_gaps,
            claims=verified_claims,
            narrative=narrative,
            citation_guard_passed=(rejected == 0),
            rejected_ungrounded_claims=rejected,
        )

    return registry


def build_review_workflow(
    *,
    question: str,
    start: datetime,
    end: datetime,
    domains: list[str],
    archive_version: int,
    model_id: str = "rule_only",
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
) -> DAGWorkflow:
    start_iso = start.isoformat()
    end_iso = end.isoformat()
    return DAGWorkflow(
        workflow_id=f"review_v{archive_version}",
        archive_version=archive_version,
        nodes=[
            NodeSpec(
                node_id="coverage",
                node_type="CoverageCheck",
                inputs={"start": start_iso, "end": end_iso, "domains": domains},
            ),
            NodeSpec(
                node_id="retrieval",
                node_type="EventRetrieval",
                inputs={
                    "start": start_iso,
                    "end": end_iso,
                    "domains": domains,
                    "max_privacy_level": int(max_privacy_level),
                },
            ),
            NodeSpec(
                node_id="metrics",
                node_type="DeterministicMetrics",
                inputs={"events": NodeRef(from_node="retrieval")},
            ),
            NodeSpec(
                node_id="synthesis",
                node_type="SynthesizeReview",
                inputs={
                    "question": question,
                    "model_id": model_id,
                    "claims": NodeRef(from_node="metrics"),
                    "coverage_gaps": NodeRef(from_node="coverage", output_key="coverage_gaps"),
                    "events": NodeRef(from_node="retrieval"),
                },
            ),
            NodeSpec(
                node_id="guard",
                node_type="CitationGuard",
                inputs={
                    "start": start_iso,
                    "end": end_iso,
                    "events": NodeRef(from_node="retrieval"),
                    "claims": NodeRef(from_node="metrics"),
                    "coverage_gaps": NodeRef(from_node="coverage", output_key="coverage_gaps"),
                    "synthesis": NodeRef(from_node="synthesis"),
                },
            ),
        ],
    )


def diff_reviews(v1: ReviewResult, v2: ReviewResult) -> ReviewDiff:
    c1 = {c.claim_id: c for c in v1.claims}
    c2 = {c.claim_id: c for c in v2.claims}
    all_claim_ids = sorted(set(c1.keys()) | set(c2.keys()))

    changed: list[dict[str, Any]] = []
    for cid in all_claim_ids:
        old = c1.get(cid)
        new = c2.get(cid)
        if old is None and new is not None:
            changed.append({"claim_id": cid, "change": "added", "after": new.model_dump(mode="json")})
        elif old is not None and new is None:
            changed.append({"claim_id": cid, "change": "removed", "before": old.model_dump(mode="json")})
        elif old is not None and new is not None and (
            old.status != new.status
            or old.statement != new.statement
            or old.evidence_event_ids != new.evidence_event_ids
        ):
            changed.append(
                {
                    "claim_id": cid,
                    "change": "modified",
                    "before_status": old.status,
                    "after_status": new.status,
                    "before_statement": old.statement,
                    "after_statement": new.statement,
                    "added_evidence": sorted(set(new.evidence_event_ids) - set(old.evidence_event_ids)),
                }
            )

    ev1 = {eid for c in v1.claims for eid in c.evidence_event_ids}
    ev2 = {eid for c in v2.claims for eid in c.evidence_event_ids}

    return ReviewDiff(
        from_version=v1.archive_version,
        to_version=v2.archive_version,
        changed_claims=changed,
        added_evidence_event_ids=sorted(ev2 - ev1),
        removed_evidence_event_ids=sorted(ev1 - ev2),
        coverage_changes={
            "resolved_gaps": sorted(set(v1.coverage_gaps) - set(v2.coverage_gaps)),
            "new_gaps": sorted(set(v2.coverage_gaps) - set(v1.coverage_gaps)),
        },
    )


def run_nl_review(
    *,
    question: str,
    index: ReadIndex,
    executor: DAGExecutor,
    model_manager: ModelManager,
    compiler: QueryCompiler | None = None,
    reference_now: datetime | None = None,
    archive_version: int | None = None,
    model_id: str = "rule_only",
    max_privacy_level: PrivacyLevel = PrivacyLevel.L0_LOCAL_ONLY,
) -> tuple[ReviewResult, ExecutionTrace]:
    """End-to-end chain: Natural Language -> QueryCompiler -> DAGWorkflow -> ReviewResult."""
    qc = compiler or QueryCompiler()
    plan = qc.compile(
        question,
        reference_now=reference_now,
        archive_version=archive_version,
        max_privacy_level=max_privacy_level,
    )
    target_ver = plan.archive_version if plan.archive_version is not None else index.get_active_version()
    wf = build_review_workflow(
        question=plan.question,
        start=plan.start,
        end=plan.end,
        domains=plan.domains,
        archive_version=target_ver,
        model_id=model_id,
        max_privacy_level=plan.max_privacy_level,
    )
    trace = executor.run(wf, {"index": index, "model_manager": model_manager})
    return trace.outputs["guard"], trace


__all__ = [
    "DAGExecutor",
    "NodeCache",
    "build_default_registry",
    "build_review_workflow",
    "diff_reviews",
    "run_nl_review",
]
