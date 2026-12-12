from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from datetime import date as CalendarDate
from functools import partial
from threading import Lock
from typing import Any, Literal
from zoneinfo import ZoneInfo

from continuum.retrieval.calendar import calendar_mentions, resolve_calendar
from continuum.retrieval.intent_reader import SearchModel, _object
from continuum.retrieval.record_keys import key_candidates, matching_keys, validated_keys


EvidenceMode = Literal["answer", "confirmed-list", "schedule"]
Verdict = Literal["yes", "no", "unknown", "conflict"]
_BREAK = re.compile(r"(?<=[。！？!?；;])|(?<=\.)[ \t]+|\r?\n+")
_STATES = {"support": "yes", "refute": "no"}
_JUDGE = (
    "核验档案。target 先把原问题写成一条要核验的肯定陈述，保留所问的对象和动作。"
    "对列表问题，target 写单个对象需要满足的条件。basis 用一句话对照 target 和来源实际肯定或否定的事实。"
    "support 列出明确说目标成立的片段编号，refute 列出明确说同一目标不成立的编号。"
    "若片段只说了另一件事或没有明确表态，两个列表都不放它。证据需符合所问对象、方向、动作和数量。"
    "例如原文 [1]‘投票已结束’，[2]‘开票确认单还没交’。问开票做了吗："
    "{\"target\":\"已开票\",\"basis\":\"原文未说明是否开票\",\"support\":[],\"refute\":[]}。问开票确认单交了吗："
    "{\"target\":\"已交开票确认单\",\"basis\":\"确认单还没交\",\"support\":[],\"refute\":[2]}。"
    "分别保留各来源的有效证据。列表也是核验每个对象是否满足同一条件，两侧证据都保留。仅输出 JSON。"
)
_LIST_TARGET = (
    "提取一个候选项需要满足的条件。object 写执行动作的物品或事项，保留能区分对象的专名和地点。target 只写肯定动作及目的地。"
    "quantity: all 表示一个候选项内所有成员都须符合，some 表示至少一个符合，stated 表示未加这两种量词。"
    "例如‘列出全部检验样品送到中心的批次’→object=检验样品，target=已送到中心，quantity=all。"
    "输出字段里的单号、批次等不改变物品的事实条件。只输出 JSON。"
)
_SCHEDULE = (
    "从档案原文定位问题所问事项的正式排期。按来源分别判断，选该来源当前仍有效的排期。"
    "忽略提议、被取消或改掉的日期和其他事项的日期。保留不同来源各自的有效日期。"
    "dates 里只返回日期编号，日期表每行依次为日期编号、所在片段编号、原文日期、当地日历日期。无有效日期则返回空列表。"
)
_VERIFY_REFUTATION = (
    "核验标记的片段。basis 先写原文直接否定、限制或观察到的那个事项，再与命题对照，勿把原文的事项改写成命题。"
    "relation 取 direct 表示同一动作本身被明确否定，opposite_state 表示同一对象的同一状态被直接观察为相反值。"
    "如果原文与命题仍然可能并存，或只交代相关工序、条件、计划、记录等另一事实，relation 是 other。"
    "例如‘底座的喷漆尚未做’直接否定‘底座已喷漆’；它只是‘设备已装好’的相关工序，不能直接否定设备装好。"
    "以本来源同一时点为准。问档案里有没有某记录时，当前来源明确缺项或查不到可否定其在该档案内可查。"
    "refute 只保留直接反证的编号；other 返回空列表。只输出 JSON。"
)
_REFUTATION_RELATIONS = ("direct", "opposite_state", "other")
_ALIGN_REFUTATION = (
    "检查标记片段是否在说另一项动作。basis 写出目标的动作和原文直接否定的动作，比较动作名称本身。"
    "例如目标‘已获得许可’，原文‘尚未递交申请’是在说递交申请，属于不同动作。"
    "目标‘门关好了’和原文‘门没关’都在说关门，否定词与完成状态不改变动作的身份。"
    "different 只列原文明确在说另一项动作的编号。动作相同或无法确定是否不同就不要加入。只在待排查编号里选。只输出 JSON。"
)
_CLAUSE_PROOF = (
    "从分句中选择直接反证原命题的编号。先在 basis 中写分句明说的动作和对象。"
    "入选分句必须明确否定目标动作，或直接观察到同一对象的相反状态。别用前置工序或另一个动作推断整体。"
    "命题要求所有成员都做了同一动作时，分句明确说其中一员没做这个动作就可以反驳命题。"
    "refute 只返回直接反证编号。只输出 JSON。"
)
_QUANTIFIER = (
    "只判断命题的量词。quantity=all 仅表示命题明确说一组中的每个成员都做了同一个动作。"
    "例如‘每扇窗都关上了’选 all。说‘把门装好了’只是说一个动作完成，不表示所有成员，选 other。"
    "命题没明确说各成员都符合时选 other。只输出 JSON。"
)
_CLAUSE_BREAK = re.compile(r"[，,；;：:]+")
_STATE_SCOPE = (
    "分别分类命题和待排查片段。target_scope 表示命题考察的状态，source_scope 表示片段实际写到的状态。"
    "event 表示事件发生或物品实际状态，record 表示手续、台账或文件自身状态，plan 表示计划或条件。"
    "例如问人是否进场是 event，签到格空着是 record，保安看到人仍在门外是 event。只输出 JSON。"
)
_EVIDENCE_SCOPES = ("event", "record", "plan")


@dataclass(frozen=True)
class EvidenceSource:
    event_id: str
    entity_id: str
    subject: str
    source_id: str
    text: str
    recorded_at: datetime


@dataclass(frozen=True)
class SourceCitation:
    event_id: str
    entity_id: str
    subject: str
    source_id: str
    start: int
    end: int
    quote: str
    state: Literal["yes", "no"] = "yes"
    date: CalendarDate | None = None


def select_subjects(question: str, sources: Sequence[EvidenceSource]) -> list[EvidenceSource]:
    keys = validated_keys(question, key_candidates(question))
    if not keys:
        return list(sources)
    subjects = {s.subject for s in sources if matching_keys(f"{s.subject} {s.entity_id} {s.text}", keys)}
    return [s for s in sources if s.subject in subjects]


def verdict(citations: Iterable[SourceCitation]) -> Verdict:
    sides = {cite.state for cite in citations}
    if len(sides) == 2:
        return "conflict"
    return next(iter(sides), "unknown")


def recap(citations: Iterable[SourceCitation]) -> dict[str, Verdict]:
    subjects: dict[str, list[SourceCitation]] = {}
    for citation in citations:
        subjects.setdefault(citation.subject, []).append(citation)
    return {subject: verdict(proofs) for subject, proofs in sorted(subjects.items())}


def _spans(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for end, next_start in [*(match.span() for match in _BREAK.finditer(text)), (len(text), len(text))]:
        quote = text[start:end].strip()
        if quote:
            offset = text.index(quote, start, end)
            yield offset, offset + len(quote)
        start = next_start


def _batches(sources: Iterable[EvidenceSource]) -> Iterator[list[EvidenceSource]]:
    batch: list[EvidenceSource] = []
    size = 0
    for source in sources:
        if not source.text.strip():
            continue
        if batch and (len(batch) == 8 or size + len(source.text) > 720):
            yield batch
            batch, size = [], 0
        batch.append(source)
        size += len(source.text)
    if batch:
        yield batch


class SourceEvidenceReader:
    """Bind query-specific judgments to immutable visible source spans."""

    def __init__(self, model: SearchModel) -> None:
        self.model = model
        self._lock = Lock()

    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int,
    ) -> str | dict[str, Any]:
        with self._lock:
            return self.model.complete_json(messages, schema, max_tokens=max_tokens)

    def read(
        self, question: str, sources: Iterable[EvidenceSource], *, mode: EvidenceMode, zone: ZoneInfo,
    ) -> list[SourceCitation]:
        visible = list(sources)
        if not visible:
            return []
        if mode == "confirmed-list":
            return self._read_list(question, visible, zone)
        citations = []
        for batch in _batches(visible):
            citations.extend(self._read_batch(question, batch, mode, zone))
        if mode != "schedule":
            outcomes = recap(citations)
            cited = {cite.event_id for cite in citations}
            # Check uncited sources before treating a subject's evidence as one-sided.
            for source in visible:
                if outcomes.get(source.subject) in ("yes", "no") and source.event_id not in cited and source.text.strip():
                    citations.extend(self._read_batch(question, [source], mode, zone))
        return citations

    def _read_list(self, question: str, sources: list[EvidenceSource], zone: ZoneInfo) -> list[SourceCitation]:
        plan, _ = self._select(
            _LIST_TARGET, {"来源集": [], "列表问题": question}, {}, fields=("object", "target"),
            enums={"quantity": ("all", "some", "stated")},
        )
        if not plan["object"].strip() or not plan["target"].strip():
            raise ValueError("No proposition for the evidence list")
        quantity = {"all": "都", "some": "至少有一个", "stated": ""}[plan["quantity"]]
        groups: dict[str, list[EvidenceSource]] = {}
        for source in sources:
            groups.setdefault(source.subject, []).append(source)
        return [citation for group in groups.values() for citation in self.read(
            f"就这些来源而言，这一项的{plan['object']}{quantity}{plan['target']}吗？", group, mode="answer", zone=zone,
        )]

    def _read_batch(
        self, question: str, sources: list[EvidenceSource], mode: EvidenceMode, zone: ZoneInfo,
    ) -> list[SourceCitation]:
        by_span: dict[int, SourceCitation] = {}
        by_date: dict[int, SourceCitation] = {}
        documents = []
        for source in sources:
            fragments = []
            dates = []
            resolve = partial(resolve_calendar, zone=zone, now=source.recorded_at)
            for start, end in _spans(source.text):
                fragment = source.text[start:end]
                span_id = len(by_span) + 1
                by_span[span_id] = SourceCitation(source.event_id, source.entity_id, source.subject,
                                                 source.source_id, start, end, fragment)
                fragments.append([span_id, fragment])
                if mode == "schedule":
                    for mention in calendar_mentions(fragment, resolve):
                        if mention.start and mention.end and mention.start.date() == mention.end.date():
                            date_id = len(by_date) + 1
                            day = mention.start.date()
                            by_date[date_id] = replace(by_span[span_id], date=day)
                            dates.append([date_id, span_id, fragment[mention.offset:mention.end_offset], day.isoformat()])
            document = {"来源": source.source_id, "片段": fragments}
            if dates:
                document["日期"] = dates
            documents.append(document)

        if mode == "schedule":
            if not by_date:
                return []
            prompt, indices = _SCHEDULE, {"dates": by_date}
        else:
            prompt, indices = _JUDGE, dict.fromkeys(_STATES, by_span)

        payload = {"来源集": documents, "问题": question}
        fields = () if mode == "schedule" else ("target", "basis")
        output, selections = self._select(prompt, payload, indices, fields=fields)
        if selections.get("refute"):
            eligible = {i: by_span[i] for i in selections["refute"]}
            selections["refute"] = self._verify_refutations(output["target"], documents, eligible)
        return [replace(indices[field][i], state=_STATES.get(field, "yes"))
                for field, selected in selections.items() for i in selected]

    def _verify_refutations(
        self, target: str, documents: list[dict], eligible: dict[int, SourceCitation],
    ) -> list[int]:
        confirmed = []
        for doc in documents:
            candidates = {i: eligible[i] for i, _ in doc["片段"] if i in eligible}
            if candidates:
                payload = {"来源集": [doc], "命题": target, "待核反证": list(candidates)}
                output, selections = self._select(
                    _VERIFY_REFUTATION, payload, {"refute": candidates}, fields=("basis",),
                    enums={"relation": _REFUTATION_RELATIONS},
                )
                refuted = selections["refute"]
                if not refuted:
                    continue
                if output["relation"] == "direct":
                    alignment = {"来源集": [doc], "目标": target, "待排查": refuted}
                    _, aligned = self._select(
                        _ALIGN_REFUTATION, alignment, {"different": {i: candidates[i] for i in refuted}},
                        fields=("basis",),
                    )
                    confirmed.extend(i for i in refuted if i not in aligned["different"])
                    for i in aligned["different"]:
                        if self._clause_refutes(target, doc, candidates[i]):
                            confirmed.append(i)
                elif output["relation"] == "opposite_state":
                    comparison, _ = self._select(
                        _STATE_SCOPE, {"来源集": [doc], "目标": target, "待核状态": refuted}, {}, fields=(),
                        enums={"target_scope": _EVIDENCE_SCOPES, "source_scope": _EVIDENCE_SCOPES},
                    )
                    if comparison["target_scope"] == comparison["source_scope"]:
                        confirmed.extend(refuted)
        return confirmed

    def _clause_refutes(self, target: str, document: dict, citation: SourceCitation) -> bool:
        parts = [part.strip() for part in _CLAUSE_BREAK.split(citation.quote) if part.strip()]
        if len(parts) < 2:
            return False
        quantifier, _ = self._select(_QUANTIFIER, {"来源集": [], "量词命题": target}, {}, fields=(),
                                     enums={"quantity": ("all", "other")})
        if quantifier["quantity"] != "all":
            return False
        fragments = list(enumerate(parts, 1))
        _, selection = self._select(
            _CLAUSE_PROOF, {"来源集": [document], "命题": target, "分句": fragments},
            {"refute": dict.fromkeys(range(1, len(parts) + 1), citation)}, fields=("basis",),
        )
        return bool(selection["refute"])

    def _select(
        self, prompt: str, payload: dict, indices: dict[str, dict[int, SourceCitation]], *, fields: tuple[str, ...],
        enums: dict[str, tuple[str, ...]] | None = None,
    ) -> tuple[dict, dict[str, list[int]]]:
        clauses = enums or {}
        properties = {name: {"type": "string", "maxLength": 100} for name in fields}
        properties.update({name: {"enum": list(values)} for name, values in clauses.items()})
        properties.update({field: {"type": "array", "items": {"enum": list(index)}} for field, index in indices.items()})
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ]
        answer = self.complete_json(messages, _object(properties), max_tokens=200 if fields else 96)
        output = json.loads(answer) if isinstance(answer, str) else answer
        if (not isinstance(output, dict) or output.keys() != properties.keys()
                or any(not isinstance(output[name], str) for name in fields)
                or any(output[name] not in pool for name, pool in clauses.items())):
            raise ValueError("Invalid source evidence response")
        selections = {}
        for field, index in indices.items():
            values = output[field]
            if not isinstance(values, list) or any(type(i) is not int or i not in index for i in values):
                raise ValueError("Source evidence response cites an unavailable span")
            selections[field] = list(dict.fromkeys(values))
        return output, selections
