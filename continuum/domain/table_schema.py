from __future__ import annotations

import json
from itertools import combinations
from typing import Annotated, Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from referencing import Registry
from referencing.jsonschema import DRAFT202012

from continuum.domain.models import RecordRole


EvidenceState = Literal["planned", "completed", "cancelled"]
SearchTerm = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class InvalidRecord(ValueError):
    """A record does not conform to its registered table."""


class RecordConflict(ValueError):
    """An existing record prevents a data mutation."""


class InstallationConflict(ValueError):
    """An installation conflicts with existing data, a schema, or an App grant."""


class SearchField(BaseModel):
    """Expose a scalar property to structured queries. Integer sums require an explicit unit."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    description: str = Field(min_length=1, max_length=160)
    sum_unit: str | None = Field(default=None, min_length=1, max_length=24)
    single_record: bool = False


class QueryTemplate(BaseModel):
    """App-declared preset query template executed without LLM planning."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: SearchTerm
    triggers: list[SearchTerm] = Field(default_factory=list, max_length=16)
    mode: Literal["list", "count", "sum", "days", "report"]
    order: Literal["all", "latest", "earliest"] = "all"
    take: int = Field(default=1, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=50)
    measure: str = ""
    summary_contains: str = ""
    evidence: Literal["", "planned", "completed", "cancelled"] = ""
    filters: list[dict[str, Any]] = Field(default_factory=list, max_length=6)
    report: dict[str, Any] | None = None


class TableRelation(BaseModel):
    """Declarative cross-table link from a payload path to a target table key."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_path: str = Field(
        min_length=1, max_length=128,
        description="Dot path into this table's data; use '[]' to traverse arrays (e.g. 'category_id' or 'value.entries[].id').",
    )
    target_table: str = Field(
        min_length=1, max_length=128,
        description="Target table as 'kind' (same domain) or 'domain/kind'.",
    )
    target_field: str = Field(
        default="entity_id", min_length=1, max_length=128,
        description="Target match key: 'entity_id' or a dot path into target data (e.g. 'id', 'key').",
    )
    display_fields: list[str] = Field(
        default_factory=list, max_length=16,
        description="Optional subset of target payload dot paths returned when expanding.",
    )
    fallback_tables: list[str] = Field(
        default_factory=list, max_length=4,
        description="Optional fallback target tables checked when primary target has no match.",
    )
    fallback_field: str | None = Field(
        default=None, min_length=1, max_length=128,
        description="Optional match key for fallback_tables (defaults to target_field).",
    )


class TableDefinition(BaseModel):
    """App-independent contract for the JSON payload of one logical table."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    data_schema: dict[str, Any]
    description: str | None = Field(default=None, min_length=1, max_length=240)
    references: dict[str, str] = Field(default_factory=dict)
    relations: dict[str, TableRelation] = Field(
        default_factory=dict,
        description="Declarative cross-table links supporting nested array paths, expansion, and reverse filtering.",
    )
    reference_only: bool = Field(
        default=False,
        description="Mark static reference catalogs or config tables to skip in default archive-wide searches.",
    )
    search_aliases: list[SearchTerm] = Field(
        default_factory=list, max_length=32, description="Names and verbs referring to records of this table.",
    )
    search_summary_terms: list[SearchTerm] = Field(
        default_factory=list, max_length=128, description="Literal topics that can filter the visible record summary.",
    )
    search_summary_aspects: list[SearchTerm] = Field(
        default_factory=list, max_length=32, description="Aspect nouns referring to the visible record summary.",
    )
    search_fields: dict[str, SearchField] = Field(default_factory=dict)
    search_templates: dict[str, QueryTemplate] = Field(default_factory=dict)
    search_evidence: dict[EvidenceState, dict[str, str | int | float | bool | None]] = Field(
        default_factory=dict,
        description="Payload field equalities for records written under this schema. An empty predicate covers all of them.",
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_search_role(cls, raw: Any) -> Any:
        if isinstance(raw, dict) and "search_role" in raw:
            data = dict(raw)
            legacy_role = data.pop("search_role")
            if "reference_only" not in data and str(legacy_role or "").strip().lower() == "catalog":
                data["reference_only"] = True
            return data
        return raw

    @model_validator(mode="after")
    def normalize(self) -> TableDefinition:
        if self.description is not None:
            cleaned_desc = self.description.strip()
            if not cleaned_desc:
                raise ValueError("Table description must not be blank")
            self.description = cleaned_desc
        schema = {"additionalProperties": False, "required": [], **self.data_schema}
        properties = schema.get("properties")
        if (
            schema.get("type") != "object"
            or not isinstance(properties, dict)
            or schema["additionalProperties"] is not False
            or "patternProperties" in schema
        ):
            raise ValueError("Table data_schema must be a closed object with declared properties")

        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ValueError(exc.message) from exc

        unknown = set(schema["required"]) - properties.keys()
        if unknown:
            raise ValueError(f"Required fields must be declared: {sorted(unknown)}")
        if self.references.keys() - properties.keys():
            raise ValueError("Reference fields must be declared properties")
        for rname, rel in self.relations.items():
            if not rname.strip():
                raise ValueError("Relation name must not be blank")
            if not rel.source_path.strip() or ".." in rel.source_path:
                raise ValueError(f"Relation '{rname}' has invalid source_path: {rel.source_path!r}")
            for tref in [rel.target_table, *rel.fallback_tables]:
                parts = tref.split("/")
                if len(parts) > 2 or any(not p.strip() for p in parts):
                    raise ValueError(f"Relation '{rname}' has invalid target table '{tref}'")
        for name, spec in self.search_fields.items():
            rule = properties.get(name)
            field_type = rule.get("type") if isinstance(rule, dict) else None
            if not name.strip() or field_type not in ("string", "integer", "boolean"):
                raise ValueError(f"Search field '{name}' must be a declared string, integer or boolean")
            if spec.sum_unit and field_type != "integer":
                raise ValueError(f"Only integer fields can be summed: {name}")
            if spec.single_record and not spec.sum_unit:
                raise ValueError(f"single_record requires sum_unit: {name}")
        for tname, tpl in self.search_templates.items():
            if not tname.strip():
                raise ValueError("Template name must not be blank")
            if tpl.mode == "sum":
                rule = properties.get(tpl.measure)
                ftype = rule.get("type") if isinstance(rule, dict) else None
                if ftype not in ("integer", "number"):
                    raise ValueError(f"Template '{tname}' sum measure '{tpl.measure}' must be a numeric property")
        for field in self.references:
            rule = properties[field]
            field_type = rule.get("type") if isinstance(rule, dict) else None
            if field_type != "string" and not (
                isinstance(field_type, list) and set(field_type) == {"string", "null"}
            ):
                raise ValueError(f"Reference field '{field}' must have type string or nullable string")

        # Keep validation local and deterministic. Cross-table references are checked separately.
        pending = [DRAFT202012.create_resource(schema)]
        while pending:
            resource = pending.pop()
            node = resource.contents
            if isinstance(node, dict):
                if {"$ref", "$dynamicRef"} & node.keys():
                    raise ValueError("Use inline JSON Schema rules and the references map for table links")
                if "$schema" in node and node["$schema"] != Draft202012Validator.META_SCHEMA["$id"]:
                    raise ValueError("Table definitions use JSON Schema Draft 2020-12")
            pending.extend(resource.subresources())
        for state, predicate in self.search_evidence.items():
            for field, value in predicate.items():
                if field not in properties or not Draft202012Validator(properties[field]).is_valid(value):
                    raise ValueError(f"Evidence for {state} must use valid values for declared properties: {field}")
        for a, b in combinations(self.search_evidence.values(), 2):
            if all(Draft202012Validator({"const": a[k]}).is_valid(b[k]) for k in a.keys() & b.keys()):
                raise ValueError("Search evidence predicates for different action states must be disjoint")
        schema["required"] = sorted(schema["required"])
        json.dumps(schema, allow_nan=False)
        self.data_schema = schema
        return self

    def accepts_upgrade_from(self, previous: TableDefinition) -> bool:
        """Allow additional optional properties while retaining existing field and link rules."""
        fields = previous.data_schema["properties"]
        restricted = {
            **self.data_schema,
            "properties": {name: rule for name, rule in self.data_schema["properties"].items() if name in fields},
        }
        return (
            json.dumps(previous.data_schema, sort_keys=True) == json.dumps(restricted, sort_keys=True)
            and {key: value for key, value in self.references.items() if key in fields} == previous.references
            and all(self.relations.get(key) == value for key, value in previous.relations.items())
            and previous.description in (None, self.description)
            and (not previous.reference_only or self.reference_only)
            and set(previous.search_aliases).issubset(self.search_aliases)
            and set(previous.search_summary_terms).issubset(self.search_summary_terms)
            and set(previous.search_summary_aspects).issubset(self.search_summary_aspects)
            and all(self.search_fields.get(key) == value for key, value in previous.search_fields.items())
            and all(self.search_templates.get(key) == value for key, value in previous.search_templates.items())
            and Draft202012Validator({"const": previous.search_evidence}).is_valid({
                key: self.search_evidence[key] for key in previous.search_evidence.keys() & self.search_evidence.keys()
            })
        )

    def validate_data(self, data: dict[str, Any]) -> None:
        try:
            json.dumps(data, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InvalidRecord("data: expected valid JSON") from exc
        validator = Draft202012Validator(
            self.data_schema, registry=Registry(), format_checker=Draft202012Validator.FORMAT_CHECKER
        )
        error = next(validator.iter_errors(data), None)
        if error is not None:
            path = ".".join(["data", *(str(part) for part in error.absolute_path)])
            expected = error.validator_value
            if error.validator in {"required", "additionalProperties"}:
                detail = error.message
            elif error.validator == "type":
                types = " or ".join(expected) if isinstance(expected, list) else expected
                detail = f"expected type {types}"
            elif error.validator == "format":
                detail = f"expected format {expected}"
            elif isinstance(expected, (str, int, float)):
                detail = f"failed {error.validator} constraint {expected!r}"
            else:
                detail = f"failed {error.validator} validation"
            raise InvalidRecord(f"{path}: {detail}")


class RegisteredTable(BaseModel):
    domain: str
    kind: str
    schema_version: int = Field(ge=1)
    definition: TableDefinition
