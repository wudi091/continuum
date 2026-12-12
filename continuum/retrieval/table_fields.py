"""Translate installed table contracts into the same fields as native data adapters."""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any

from continuum.domain.table_schema import RegisteredTable
from continuum.retrieval.structured_evidence import EvidenceField, FieldObservation


_OPERATIONS = {
    "string": ("contains",),
    "integer": ("eq", "gte", "gt", "lte", "lt"),
    "boolean": ("exists",),
}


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
                partial(_observe, name), sum_unit=spec.sum_unit,
            )
    return fields
