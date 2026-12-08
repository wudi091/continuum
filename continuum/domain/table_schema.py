from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, model_validator
from referencing import Registry
from referencing.jsonschema import DRAFT202012


class InvalidRecord(ValueError):
    """A record does not conform to its registered table."""


class RecordConflict(ValueError):
    """An existing record prevents a data mutation."""


class InstallationConflict(ValueError):
    """An installation conflicts with existing data, a schema, or an App grant."""


class TableDefinition(BaseModel):
    """App-independent contract for the JSON payload of one logical table."""

    model_config = ConfigDict(extra="forbid")

    data_schema: dict[str, Any]
    references: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def normalize(self) -> TableDefinition:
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
