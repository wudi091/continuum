from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from math import isfinite
from typing import Any, Literal

from continuum.domain.models import RecordRole
from continuum.domain.table_schema import RegisteredTable
from continuum.retrieval.structured_evidence import EvidenceField, FieldObservation, read_field_observation
from continuum.retrieval.table_fields import TableView


def _data(record: Mapping[str, Any]) -> dict[str, Any]:
    value = record.get("data", record.get("payload", {})).get("value")
    return value if isinstance(value, dict) else {}


def _title(record: Mapping[str, Any], _member: str) -> FieldObservation | None:
    title = record.get("summary")
    return FieldObservation(title, ("/summary",)) if isinstance(title, str) and title.strip() else None


def _timestamp(key: str, record: Mapping[str, Any], _member: str) -> FieldObservation | None:
    value = _data(record).get(key)
    return FieldObservation(True, (f"/data/value/{key}",)) if type(value) is int and value > 0 else None


def _length(key: str, record: Mapping[str, Any], _member: str) -> FieldObservation | None:
    value = _data(record).get(key)
    return FieldObservation(len(value), (f"/data/value/{key}",)) if isinstance(value, list) else None


def _weighing(record: Mapping[str, Any], member: str) -> FieldObservation | None:
    weight = _data(record).get("w")
    timestamp = _timestamp("t", record, member)
    if timestamp is None or type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
        return None
    return FieldObservation(True, (*timestamp.pointers, "/data/value/w"))


def _done_sets(entry: dict[str, Any]) -> int | None:
    sets = entry.get("sets")
    if not isinstance(sets, list) or any(not isinstance(row, dict) or type(row.get("done")) is not bool for row in sets):
        return None
    return sum(item["done"] for item in sets)


def _exercise(
    measure: Literal["logged", "performed", "sets"], record: Mapping[str, Any], member: str,
) -> FieldObservation | None:
    entries = _data(record).get("entries")
    if not isinstance(entries, list) or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in entries):
        return None
    found = [(i, row) for i, row in enumerate(entries) if row["id"] == member]
    if measure == "logged":
        return FieldObservation(bool(found), ("/data/value/entries",))
    if not found:
        return None
    paths = []
    completed = 0
    for i, entry in found:
        count = _done_sets(entry)
        if count is None:
            return None
        completed += count
        paths.extend((f"/data/value/entries/{i}/id", f"/data/value/entries/{i}/sets"))
    return FieldObservation(bool(completed) if measure == "performed" else completed, tuple(paths))


def opengym_evidence_fields(exercises: Mapping[str, str]) -> dict[str, EvidenceField]:
    """Describe OpenGym's native event payload for an opt-in evidence reader."""
    counts = ("eq", "gte", "gt", "lte", "lt")
    return {
        "session.title": EvidenceField("workout", "session", "训练日志标题或训练类型，如推日和腿日", ("contains",), _title),
        "session.started": EvidenceField("workout", "session", "训练事件是否有开始记录、该时间是否有实际训练记录", ("exists",), partial(_timestamp, "start")),
        "session.ended": EvidenceField("workout", "session", "训练记录是否有结束时间、训练是否结束", ("exists",), partial(_timestamp, "end")),
        "session.performed": EvidenceField("workout", "session", "询问某个动作做过或练过没有，依据实际完成组，member 为动作编号", ("exists",), partial(_exercise, "performed"), exercises, False),
        "session.logged": EvidenceField("workout", "session", "仅查日志清单是否收录某动作，未完成的条目也可收录，member 为动作编号", ("exists",), partial(_exercise, "logged"), exercises),
        "session.sets": EvidenceField("workout", "session", "某个动作实际完成的组数，member 为动作编号",
                                      counts, partial(_exercise, "sets"), exercises, sum_unit="组",
                                      sum_presence=partial(_exercise, "logged"),
                                      project=_session_detail),
        "session.entries": EvidenceField("workout", "session", "一次训练日志记了多少项动作", counts, partial(_length, "entries")),
        "session.prs": EvidenceField("workout", "session", "本次训练刷新个人纪录 PR 的项数，问有无刷新用 exists", ("exists", *counts), partial(_length, "prs")),
        "weighing.recorded": EvidenceField("workout", "weigh_in", "称重记录，档案里是否有实测体重的记录", ("exists",), _weighing),
        "routine.title": EvidenceField("workout", "routine", "训练模板的名称，适用于问有没有某个模板", ("contains",), _title),
    }


def _session_detail(record: Mapping[str, Any], spec: EvidenceField) -> dict[str, Any]:
    entries = _data(record).get("entries")
    if not isinstance(entries, list):
        return {}
    ids = [entry["id"] for entry in entries
           if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"].strip()]
    result = []
    verified = bool(ids) and len(ids) == len(entries)
    for member in dict.fromkeys(ids):
        observed = read_field_observation(spec, record, member)
        if observed is None or type(observed.value) is not int:
            verified = False
        elif observed.value > 0:
            result.append({"name": spec.members.get(member, f"动作编号 {member}"), "sets": observed.value,
                           "pointers": observed.pointers})
    detail = {"exercises": result}
    if verified:
        detail["completed_sets"] = sum(item["sets"] for item in result)
    return detail


_SESSION_SETS = opengym_evidence_fields({})["session.sets"]


def _completed(metric: Literal["sets", "exercises"], record: Mapping[str, Any], _member: str) -> FieldObservation | None:
    # A total over many sessions only needs a single pass per record, without rendering each exercise.
    entries = _data(record).get("entries")
    if not isinstance(entries, list) or not entries:
        return None
    exercises = set()
    total = 0
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"].strip():
            return None
        count = _done_sets(entry)
        if count is None:
            return None
        if count:
            exercises.add(entry["id"])
            total += count
    value = total if metric == "sets" else len(exercises)
    return FieldObservation(value, ("/data/value/entries",))


_VIEWS = {
    "session": TableView(
        ("训练", "锻炼", "健身", "健身房", "练", "练习", "撸铁", "运动", "workout"), RecordRole.FACT,
        _SESSION_SETS,
        summary_terms=("推日", "拉日", "腿日", "全身", "上肢", "下肢", "胸", "肩", "背", "腿", "腹", "臀", "二头", "三头"),
        summary_aspects=("部位", "肌肉", "肌群"),
        measures=(
            EvidenceField("workout", "session", "组数", (), partial(_completed, "sets"), sum_unit="组"),
            EvidenceField("workout", "session", "动作数", (), partial(_completed, "exercises"),
                          sum_unit="个动作", single_record=True),
        ),
    ),
    "weigh_in": TableView(("称重", "称体重", "体重"), RecordRole.FACT),
    "routine": TableView(("训练模板", "模板"), RecordRole.ENTITY),
}


def opengym_view(table: RegisteredTable) -> TableView | None:
    properties = table.definition.data_schema["properties"]
    if all(
        isinstance(properties.get(key), dict) and properties[key].get("type") == expected
        for key, expected in (("key", "string"), ("value", "object"))
    ):
        return _VIEWS.get(table.kind)
    return None
