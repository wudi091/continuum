"""Resolve declared lookup paths over a caller's visible snapshot."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from continuum.domain.models import AppClientRecord, EventRecord
from continuum.index.sqlite_index import SQLiteReadIndex


class Link(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, frozen=True)
    domain: str = Field(min_length=1, max_length=64)
    kind: str = Field(min_length=1, max_length=64)
    match: tuple[str, ...] = Field(default=("$id",), min_length=1,
                                  description="Match the source key against $id or any listed data field or alias array.")
    value: str = Field(default="$id", min_length=1, description="Forward this field to the next table.")

    @field_validator("match")
    @classmethod
    def distinct_fields(cls, fields: tuple[str, ...]) -> tuple[str, ...]:
        if not all(fields) or len(set(fields)) != len(fields):
            raise ValueError("Match fields must be nonempty and unique")
        return fields


Issue = Literal["missing_key", "unmatched", "ambiguous"]
Scalar = str | int | bool


class GroupSelectionError(ValueError):
    """A named group could not be uniquely resolved within the visible snapshot."""


def record_value(row: dict, path: str):
    if path == "$id":
        return row["entity_id"]
    data = row["data"]
    return data[path] if path in data else SQLiteReadIndex._extract_nested(data, path)[1]


def valid_key(value) -> bool:
    return type(value) in (int, bool) or isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Target:
    value: Scalar | None
    entity_id: str
    event_id: str
    label: str
    matched_by: str


class Relations:
    """Each lookup table is read once per report. No cached rows cross authorization boundaries."""

    def __init__(self, index: SQLiteReadIndex, links: Iterable[Link], version: int, client: AppClientRecord,
                 project: Callable[[EventRecord, AppClientRecord], tuple[dict, int]], label: str | None):
        tables = defaultdict(set)
        self.targets: dict[Link, dict[tuple[type, Scalar], Target | None]] = {}
        self.redactions = 0
        for link in links:
            tables[link.domain, link.kind].add(link)
            self.targets[link] = {}
        for (domain, kind), paths in tables.items():
            # Date bounds apply to the facts. An older project can still own this month's expenses.
            for event in index.iter_metric_records(domain, kind, version, client.max_privacy_level,
                                                   None, None, include_catalog=True):
                row, hidden = project(event, client)
                self.redactions += hidden
                for link in paths:
                    name = record_value(row, label) if label and link.value == "$id" else None
                    forward = record_value(row, link.value)
                    target_map = self.targets[link]
                    for field in link.match:
                        raw = record_value(row, field)
                        for alias in raw if isinstance(raw, list) else [raw]:
                            if not valid_key(alias):
                                continue
                            key = type(alias), alias
                            if key not in target_map:
                                target_map[key] = Target(forward if valid_key(forward) else None, row["entity_id"],
                                                         event.event_id, str(name) if valid_key(name) else "", field)
                            elif target_map[key] is not None and target_map[key].event_id != event.event_id:
                                target_map[key] = None  # Ambiguous keys never fan out into duplicate facts.

    def select_groups(self, names: list[str], destinations: set[Link]) -> set[str]:
        if not destinations:
            return set(names)
        selected = set()
        for name in names:
            matches = set()
            for link in destinations:
                lookup = self.targets[link]
                if (str, name) in lookup:
                    target = lookup[str, name]
                    matches.add(target.entity_id if target else None)
                matches.update(t.entity_id for t in lookup.values() if t and name in (t.label, t.entity_id))
            if len(matches) != 1 or None in matches:
                raise GroupSelectionError(f"无法唯一确定分组“{name}”，请使用主表中的唯一编号。")
            selected.update(matches)
        return selected

    def resolve(self, value: Scalar | None, links: list[Link]) -> tuple[Scalar | None, list[Target], Issue | None]:
        path = []
        if not valid_key(value):
            return None, path, "missing_key"
        for link in links:
            targets = self.targets[link]
            key = type(value), value
            if key not in targets:
                return None, path, "unmatched"
            target = targets[key]
            if target is None:
                return None, path, "ambiguous"
            path.append(target)
            if target.value is None:
                return None, path, "missing_key"
            value = target.value
        return value, path, None
