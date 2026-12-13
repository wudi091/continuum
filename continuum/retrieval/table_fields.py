"""Translate installed table contracts into structured retrieval fields and views."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from continuum.domain.models import RecordRole
from continuum.domain.table_schema import RegisteredTable
from continuum.retrieval.structured_evidence import EvidenceField, FieldObservation


_OPERATIONS = {
    "string": ("contains",),
    "integer": ("eq", "gte", "gt", "lte", "lt"),
    "boolean": ("exists",),
}


@dataclass(frozen=True)
class TableView:
    """Declarative search semantics derived from a registered table definition."""

    aliases: tuple[str, ...] = ()
    role: RecordRole | None = None
    summary_terms: tuple[str, ...] = ()
    summary_aspects: tuple[str, ...] = ()

    @classmethod
    def from_table(cls, table: RegisteredTable) -> "TableView":
        definition = table.definition
        return cls(
            aliases=tuple(definition.search_aliases),
            role=definition.search_role,
            summary_terms=tuple(definition.search_summary_terms),
            summary_aspects=tuple(definition.search_summary_aspects),
        )


def _observe(name: str, record: Mapping[str, Any], member: str) -> FieldObservation | None:
    # Use the caller's projected record, including redactions, for both filtering and sums.
    value = record["data"].get(name)
    if type(value) not in (str, int, bool):
        return None
    pointer = name.replace("~", "~0").replace("/", "~1")
    return FieldObservation(value, (f"/data/{pointer}",))


def table_fields(tables: Iterable[RegisteredTable]) -> dict[str, EvidenceField]:
    fields = {}
    for table in tables:
        properties = table.definition.data_schema["properties"]
        for name, spec in table.definition.search_fields.items():
            key = f"{table.domain}/{table.kind}/{name}"
            fields[key] = EvidenceField(
                table.domain, table.kind, spec.description, _OPERATIONS[properties[name]["type"]],
                partial(_observe, name), sum_unit=spec.sum_unit, single_record=spec.single_record,
            )
    return fields
