"""Validate declared column schemas and candidate scalar values."""

from __future__ import annotations

import math
from datetime import datetime
from numbers import Real
from typing import Any, Sequence

from ._data import _key
from .verification import validate_verification_spec

TYPES = {"string", "number", "integer", "boolean", "datetime"}


def invalid_value(value: Any, spec: dict) -> str:
    if value is None:
        return "" if spec.get("nullable", True) else "Column does not allow missing values"
    kind = spec["type"]
    valid = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "datetime": isinstance(value, str),
    }[kind]
    if not valid:
        return "Proposed value does not match schema type"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return "Nonfinite number"
        if value < spec.get("minimum", -math.inf) or value > spec.get("maximum", math.inf):
            return "Proposed value violates numeric bounds"
    if kind == "datetime":
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return "Datetime must be ISO 8601"
    if "categories" in spec and _key(value) not in {_key(v) for v in spec["categories"]}:
        return "Proposed value is outside allowed categories"
    return ""


def validate_schema(schema: dict, visible_columns: Sequence[str]) -> None:
    """Reject unsupported rules before fitting or sending cleaning requests."""
    for column, spec in schema.items():
        if column not in visible_columns:
            raise ValueError("Schema columns must exist and cannot be excluded")
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("type"), str)
            or spec["type"] not in TYPES
        ):
            raise ValueError("Each column needs a supported schema type")
        if set(spec) - {
            "type",
            "description",
            "categories",
            "unit",
            "minimum",
            "maximum",
            "nullable",
            "missing_policy",
            "aliases",
            "source_columns",
            "date_formats",
            "decimal",
            "thousands",
            "numeric_formats",
            "role",
            "missing_values",
        }:
            raise ValueError("Unsupported column schema option")
        for bound in ("minimum", "maximum"):
            if bound in spec and (
                isinstance(spec[bound], bool)
                or not isinstance(spec[bound], Real)
                or not math.isfinite(spec[bound])
                or spec["type"] not in {"integer", "number"}
            ):
                raise ValueError("Bounds must be finite numbers on numeric columns")
        if spec.get("minimum", -math.inf) > spec.get("maximum", math.inf):
            raise ValueError("minimum must not exceed maximum")
        if spec.get("missing_policy", "report") not in ("report", "ignore"):
            raise ValueError("Column missing_policy must be report or ignore")
        if "nullable" in spec and not isinstance(spec["nullable"], bool):
            raise ValueError("nullable must be boolean")
        if "categories" in spec:
            if not isinstance(spec["categories"], list) or not spec["categories"]:
                raise ValueError("categories must be a nonempty list")
            for value in spec["categories"]:
                if invalid_value(value, {k: v for k, v in spec.items() if k != "categories"}):
                    raise ValueError("Category does not match its column schema")
        validate_verification_spec(spec, visible_columns)
