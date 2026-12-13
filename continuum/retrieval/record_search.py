from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import lru_cache, partial
from math import exp
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, PrivateAttr

from continuum.domain.models import EventRecord, PrivacyLevel, RecordRole
from continuum.domain.table_schema import EvidenceState
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.retrieval.calendar import (
    UnrecognizedCalendarDate, calendar_alternatives, calendar_mentions, quoted_calendar_spans,
    resolve_calendar, search_bound, search_timezone,
)
from continuum.retrieval.intent_reader import SearchIntent, SearchIntentReader
from continuum.retrieval.record_keys import matching_keys, validated_keys


_MIN_RELEVANCE = 0.10
_TERM = re.compile(r"[A-Za-z]{2,24}|[\u4e00-\u9fff]{2,6}")
_QUALIFIER = re.compile(r"哪|谁|几|什么|怎么|是否|多少|没有|还没|尚未|已|未|取消|计划|安排|预约|完成|原文|办法|规定|标准|待|最近|刚才")
_OVERVIEW = re.compile(r"提到过|(?:记录|资料|信息|档案|明细|历史)[？?。]*$")
_PENDING = re.compile(r"计划|安排|预[约订定计]|待|未|还[没要需得]|等我|即将|将要|准备|打算|排期|要去|需要")
_INTERACTIONS = re.compile(r"(?:和|跟|与)([^，。？、\s]{1,16}?)有过?(?:哪些|什么)([^，。？、\s]{0,12}?)(?:往来|来往|互动|交集)")


class _KeyBinding(NamedTuple):
    keys: frozenset[str]
    matches: Callable[[EventRecord], frozenset[str]]


class SearchDateWindow(BaseModel):
    start: datetime | None
    end: datetime | None
    expression: str | None


class RecordSearchPlan(BaseModel):
    topic: str
    start: datetime | None
    end: datetime | None
    timezone: str
    evidence: EvidenceState | None
    intent_source: Literal["model", "literal"] | None = None
    evidence_phrase: str | None = None
    evidence_source: Literal["request", "phrase", "model"] | None = None
    date_expression: str | None = None
    date_windows: list[SearchDateWindow] | None = None
    unresolved_time: bool = False
    _question: str = PrivateAttr(default="")
    _keys: frozenset[str] = PrivateAttr(default=frozenset())
    _document: bool = PrivateAttr(default=False)
    _subject: str = PrivateAttr(default="")


def _resolve_windows(
    question: str, quotes: Sequence[str], resolve: Callable[[str], tuple[datetime | None, datetime | None]],
) -> tuple[list[SearchDateWindow], bool]:
    resolved = {}
    unresolved = False
    for quote in dict.fromkeys(value.strip() for value in quotes):
        if not quote or quote not in question:
            unresolved = True
            continue
        for expression in quoted_calendar_spans(question, quote):
            try:
                start, end = resolve(expression)
            except UnrecognizedCalendarDate:
                continue
            except (ValueError, OverflowError):
                unresolved = True
                break
            resolved.setdefault((start, end), SearchDateWindow(start=start, end=end, expression=expression))
            break
        else:
            unresolved = True
    return list(resolved.values()), unresolved


def plan_record_search(
    query: str, *, start: str | None = None, end: str | None = None,
    timezone_name: str = "UTC", evidence: EvidenceState | Literal["any"] | None = None,
    now: datetime | None = None,
    intent_reader: Callable[[str, Sequence[Sequence[str]], Callable[[str], list[str]]], SearchIntent | None] | None = None,
) -> RecordSearchPlan:
    zone = search_timezone(timezone_name)
    lower, upper = search_bound(start, zone, upper=False), search_bound(end, zone, upper=True)
    resolve = partial(resolve_calendar, zone=zone, now=now)
    question = query.strip()
    intent = None
    if question and intent_reader is not None:
        candidates = []
        expressions = {}
        for primary in calendar_mentions(question, resolve)[:12]:
            group = []
            for item in calendar_alternatives(question, resolve, primary):
                phrase = question[item.offset:item.end_offset]
                group.append(phrase)
                expressions.setdefault((item.start, item.end), phrase)
            candidates.append(group)

        def read_dates(rewrite: str) -> list[str]:
            selected = []
            for item in calendar_mentions(rewrite, resolve):
                phrase = expressions.get((item.start, item.end), rewrite[item.offset:item.end_offset])
                if phrase in question:
                    selected.append(phrase)
            return list(dict.fromkeys(selected))[:12]

        intent = intent_reader(question, candidates, read_dates)
        if intent and not intent.dates and len(candidates) == 1:
            # In a direct question the leading date scopes the interrogative.
            # Intervening verbs can put it on a different event ("上周订的…").
            span = candidates[0][0]
            if question.startswith(span) and re.match(r"\s*有?(?:哪|什么|多少|几)", question[len(span):]):
                intent = intent.model_copy(update={"dates": [span]})

    windows, unresolved = _resolve_windows(question, intent.dates if intent else (), resolve)
    source = "request" if evidence not in (None, "any") else None
    phrase = None
    if evidence is None and intent and intent.kind in ("planned", "completed", "cancelled"):
        evidence, source = intent.kind, "model"
        phrase = intent.evidence_phrase
        # Asking for a topic's history is not itself evidence of a pending action.
        past_overview = (windows and all(w.end and w.end < (now or datetime.now(zone)) for w in windows)
                         and re.search("什么|哪些|做了|发生过", question))
        if evidence == "planned" and (_OVERVIEW.search(question) or past_overview) and not _PENDING.search(question):
            evidence = source = phrase = None
        # Small models sometimes quote only the verb and drop the preceding negation.
        if evidence == "completed" and phrase and question.count(phrase) == 1:
            for prefix in ("还没有", "还没", "尚未", "仍未"):
                if prefix + phrase in question or phrase.startswith(prefix):
                    evidence, source = "planned", "phrase"
                    phrase = phrase if phrase.startswith(prefix) else prefix + phrase
                    break
    keys = validated_keys(question, intent.keys) if intent else frozenset()
    document = intent is not None and intent.kind == "document"
    topic = intent.topic.strip() if intent and not (document or unresolved) else question
    if not topic and not (keys or windows or evidence not in (None, "any")):
        topic = question

    scoped = [
        SearchDateWindow(
            start=max(lower, window.start) if lower is not None and window.start is not None else lower or window.start,
            end=min(upper, window.end) if upper is not None and window.end is not None else upper or window.end,
            expression=window.expression,
        )
        for window in windows or [SearchDateWindow(start=None, end=None, expression=None)]
    ]
    valid = [w for w in scoped if w.start is None or w.end is None or w.start <= w.end]
    if len(valid) > 1:
        first = min(w.start for w in valid) if all(w.start is not None for w in valid) else None
        last = max(w.end for w in valid) if all(w.end is not None for w in valid) else None
        expression = None
    else:
        window = valid[0] if valid else scoped[0]
        first, last, expression = window.start, window.end, window.expression
    plan = RecordSearchPlan(
        topic=topic, start=first, end=last, timezone=timezone_name,
        intent_source="model" if intent else None,
        evidence=None if evidence == "any" else evidence, evidence_source=source,
        evidence_phrase=phrase,
        date_expression=expression, date_windows=valid if len(valid) > 1 else None, unresolved_time=unresolved,
    )
    plan._question, plan._keys, plan._document = question, keys, document
    plan._subject = intent.subject if intent else ""
    return plan


def _relevance_band(hits, reranker):
    if hits and reranker is not None:
        # The scores are sigmoid outputs. Keep matches within two logits of the top hit.
        top_score = hits[0][1]
        floor = top_score / (top_score + exp(2.0) * (1.0 - top_score))
        return [hit for hit in hits if hit[1] >= floor]
    return hits


def _rank_subject(index, hits, subject: str, question: str, topic: str, reranker, project):
    if not hits:
        return hits
    views = [project(event) if project else {"text_summary": event.text_summary, "payload": event.payload}
             for event, _, _ in hits]
    if not any("text_summary" in view for view in views):
        return hits
    @lru_cache(maxsize=64)
    def state_fields(domain, kind, version):
        tables = index.list_table_schemas([domain], kind=kind, schema_version=version)
        return {name for table in tables for rule in table.definition.search_evidence.values() for name in rule}

    documents = []
    for (event, _, _), view in zip(hits, views, strict=True):
        payload = view.get("payload", {})
        entity = view.get("entity_id", "")
        summary = view.get("text_summary", "")
        if event.schema_version and summary:
            # State codes already participate in the SQL predicate. They are not topical evidence.
            codes = state_fields(event.domain, event.event_type, event.schema_version)
            if codes:
                payload = {key: value for key, value in payload.items() if key not in codes}
                entity = entity if entity in question else ""
        fields = json.dumps(payload, ensure_ascii=False) if payload else ""
        documents.append(" ".join(filter(None, (entity, summary, *view.get("tags", ()), fields))))
    fits = reranker.score(subject, documents)
    relevance = reranker.score(question, documents)
    matches = [(event, score, cosine) for (event, _, cosine), fit, score in zip(hits, fits, relevance, strict=True)
               if min(fit, score) >= _MIN_RELEVANCE]
    if not matches and topic != question:
        # The shorter query can bridge paraphrases when the full question has little lexical overlap.
        topical = reranker.score(topic, documents)
        matches = [(event, fit * score, cosine) for (event, _, cosine), fit, score in zip(hits, fits, topical, strict=True)
                   if fit * score >= _MIN_RELEVANCE]
    return sorted(matches, key=lambda hit: hit[1], reverse=True)


def _record_key_binding(
    keys: frozenset[str], project: Callable[[EventRecord], dict[str, Any]] | None,
) -> _KeyBinding | None:
    if not keys:
        return None
    cache: dict[str, frozenset[str]] = {}

    def matches(event: EventRecord) -> frozenset[str]:
        if event.event_id not in cache:
            visible = project(event) if project else {"entity_id": event.entity_id or event.event_id}
            source = " ".join((visible["entity_id"], visible.get("text_summary", ""), *visible.get("tags", ()),
                               json.dumps(visible.get("payload", {}), ensure_ascii=False)))
            cache[event.event_id] = matching_keys(source, keys)
        return cache[event.event_id]

    return _KeyBinding(keys, matches)


def _document_filter(
    plan: RecordSearchPlan, reader: SearchIntentReader | None,
    project: Callable[[EventRecord], dict[str, Any]] | None,
    match_quotes: dict[str, str] | None,
) -> Callable[[list[EventRecord]], list[bool] | None] | None:
    if not plan._document or reader is None or project is None:
        return None

    def filter_candidates(events: list[EventRecord]) -> list[bool] | None:
        visible = [project(event) for event in events]
        sources = [{"summary": view.get("text_summary", ""), "has_attachment": bool(view.get("evidence_refs"))}
                   for view in visible]
        if not any(source["summary"] or source["has_attachment"] for source in sources):
            return None
        read_quotes = getattr(reader, "document_quotes", None)
        if match_quotes is None or read_quotes is None:
            return reader.select_documents(plan._question, sources)
        quotes = read_quotes(plan._question, sources)
        if quotes is not None:
            match_quotes.update((event.event_id, quote) for event, quote in zip(events, quotes, strict=True) if quote)
            return [quote is not None for quote in quotes]
        return None

    return filter_candidates


def _verified_hits(hits, verify):
    if not hits:
        return []
    selected = verify([event for event, _, _ in hits])
    return None if selected is None else [hit for hit, keep in zip(hits, selected, strict=True) if keep]


def _search_hybrid(
    index: SQLiteReadIndex, plan: RecordSearchPlan, scopes: dict[str, Any],
    embedder: Any, reranker: Any, limit: int, binding: _KeyBinding | None,
    document_filter: Callable[[list[EventRecord]], list[bool] | None] | None,
    project: Callable[[EventRecord], dict[str, Any]] | None, trace: dict | None,
) -> list[tuple[EventRecord, float]]:
    windows = plan.date_windows or [SearchDateWindow(start=plan.start, end=plan.end, expression=plan.date_expression)]
    subject = plan._subject if reranker is not None and scopes["max_privacy_level"] < PrivacyLevel.L2_AGGREGATE else ""
    topic = plan.topic if not subject or subject in plan.topic else f"{subject} {plan.topic}"
    interactions = _INTERACTIONS.search(plan._question) if reranker and project and not document_filter else None
    if interactions and scopes["max_privacy_level"] < PrivacyLevel.L2_AGGREGATE:
        # Match both directions of an exchange. The stronger direction must not
        # push another relevant event involving the same person out of the band.
        subject = ""
        topic = " ".join(interactions.groups()).strip()
    else:
        interactions = None
    ranking = dict(embedder=embedder, reranker=None if subject else reranker,
                   top_k=max(10, limit) if document_filter or subject else limit, min_rerank_prob=_MIN_RELEVANCE)
    if trace is not None:
        ranking["trace"] = trace
        trace.update(reads=[], recalled=0, reranked=0)
    scoped = {key: value for key, value in scopes.items() if key != "time_windows"}
    combined = []
    for window in windows:
        candidates, _, _ = index.query_records(**{**scoped, "start": window.start, "end": window.end},
                                               sort="occurred_at", limit=-1)
        if trace is not None:
            trace["reads"].append(len(candidates))
        groups = (candidates,)
        if binding and len(binding.keys) > 1:
            by_key = {key: [] for key in sorted(binding.keys)}
            for event in candidates:
                for key in binding.matches(event):
                    by_key[key].append(event)
            groups = tuple(by_key.values())
        for group in groups:
            ranked = index.rank_events(topic, group, **ranking)
            if not ranked and plan._question and plan._question != topic:
                if trace is not None:
                    trace["retried_question"] = True
                ranked = index.rank_events(plan._question, group, **ranking)
            if subject:
                if trace is not None:
                    trace["reranked"] += len(ranked)
                ranked = _rank_subject(index, ranked, subject, plan._question or topic, topic, reranker, project)
            if interactions:
                combined.extend(hit for hit in ranked if interactions[1] in project(hit[0]).get("text_summary", ""))
                continue
            band = _relevance_band(ranked, reranker)
            if document_filter:
                selected = _verified_hits(band, document_filter)
                if selected is not None:
                    if trace is not None:
                        trace["verified_documents"] = True
                    combined.extend(selected or _verified_hits(ranked[len(band):], document_filter) or [])
                    continue
            combined.extend(band)
    deduplicated = {}
    for event, score, _ in sorted(combined, key=lambda hit: hit[1], reverse=True):
        deduplicated.setdefault(event.event_id, (event, round(score, 4)))
    if trace is not None:
        trace["distinct_hits"] = len(deduplicated)
    return list(deduplicated.values())[:limit]


def lookup_records(
    index: SQLiteReadIndex, query: str, *, start: str | None, end: str | None, timezone_name: str,
    evidence: EvidenceState | Literal["any"] | None, reader: SearchIntentReader | None,
    get_models: Callable[[], tuple[Any, Any]] | None, project: Callable[[EventRecord], dict[str, Any]],
    prefer_literal: bool = False, trace: dict | None = None, **scope: Any,
):
    """Resolve short literal lookups against the same snapshot and grants as semantic retrieval."""
    question = query.strip()
    simple = get_models and reader and _TERM.fullmatch(question) and not _QUALIFIER.search(question)
    if simple:
        resolve = partial(resolve_calendar, zone=search_timezone(timezone_name))
        simple = not calendar_mentions(question, resolve)
    filters = dict(start=start, end=end, timezone_name=timezone_name, evidence=evidence)
    if get_models and reader and (simple or prefer_literal):
        if trace is not None:
            trace["literal_probe"] = True
        direct = plan_record_search(query, **filters)
        result = search_records(index, direct, project_record=project, **scope)
        if question and any(question.lower() in project(row).get("text_summary", "").lower()
                            for row, _ in result[1]):
            direct.intent_source = "literal"
            return direct, result
    plan = plan_record_search(query, **filters, intent_reader=reader)
    embedder, reranker = get_models() if get_models else (None, None)
    return plan, search_records(index, plan, project_record=project, intent_reader=reader,
                                embedder=embedder, reranker=reranker, trace=trace, **scope)


def search_records(
    index: SQLiteReadIndex, plan: RecordSearchPlan, *, domains: list[str] | None,
    roles: list[RecordRole], archive_version: int, max_privacy_level: PrivacyLevel, limit: int,
    embedder: Any = None, reranker: Any = None, kind: str | None = None, tags: list[str] | None = None,
    count_redactions: bool = False, project_record: Callable[[EventRecord], dict[str, Any]] | None = None,
    intent_reader: SearchIntentReader | None = None,
    match_quotes: dict[str, str] | None = None, trace: dict | None = None,
) -> tuple[str, list[tuple[EventRecord, float | None]], int]:
    mode = "hybrid" if plan.topic and embedder is not None else "lexical" if plan.topic else "filter"
    if plan.start and plan.end and plan.start > plan.end:
        return mode, [], 0
    scopes = dict(start=plan.start, end=plan.end, domains=domains, roles=roles, event_type=kind,
                  tags=tags, evidence=plan.evidence, archive_version=archive_version,
                  max_privacy_level=max_privacy_level)
    if plan.date_windows:
        scopes["time_windows"] = tuple((w.start, w.end) for w in plan.date_windows)
    binding = _record_key_binding(plan._keys, project_record)
    if binding:
        scopes["record_filter"] = lambda event: bool(binding.matches(event))
        if trace is not None:
            trace["keys"] = sorted(binding.keys)

    blocked = 0
    if count_redactions and max_privacy_level > PrivacyLevel.L0_LOCAL_ONLY:
        counting = dict(scopes, q=plan.topic, limit=0)
        _, visible, _ = index.query_records(**counting)
        counting["max_privacy_level"] = PrivacyLevel.L0_LOCAL_ONLY
        _, total, _ = index.query_records(**counting)
        blocked = total - visible
    if mode == "hybrid":
        verifier = _document_filter(plan, intent_reader, project_record, match_quotes)
        return mode, _search_hybrid(index, plan, scopes, embedder, reranker, limit, binding, verifier,
                                    project_record, trace), blocked

    rows, _, _ = index.query_records(**scopes, q=plan.topic, limit=limit, count_total=False)
    words = tuple(plan.topic.split())
    if not rows and len(words) > 1:
        if trace is not None:
            trace["required_terms"] = words
        rows, _, _ = index.query_records(**scopes, required_terms=words, limit=limit, count_total=False)
    return mode, [(event, 1.0 if plan.topic else None) for event in rows], blocked
