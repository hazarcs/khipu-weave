"""Build local candidates from declarative rules; never execute generated code."""

from __future__ import annotations

import math
from typing import Any, Optional

from .verification import _ISO, _parse


def _value(parsed: Any, spec: dict) -> Any:
    if parsed is None:
        return None
    if spec.get("categories"):
        return parsed
    kind = spec["type"]
    if kind in {"integer", "number"}:
        if parsed.denominator == 1:
            return int(parsed)
        if kind == "integer":
            return None
        try:
            result = float(parsed)
        except OverflowError:
            return None
        # Preserve large fractional quantities that cannot survive float conversion.
        if not math.isfinite(result) or abs(result) >= 2**53 or (result == 0 and parsed != 0):
            return None
        return result
    if kind == "datetime":
        return parsed.isoformat()
    return parsed


def local_candidate(original: Any, spec: dict, row: dict, operation: str) -> Optional[tuple]:
    """Return candidate/evidence/reason, or None when rules cannot establish one.

    Final verification, schema checks and row transactions remain the cleaner's
    responsibility. Repairs inspect only explicitly configured same-row sources.
    """
    if operation in {"formats", "categories"}:
        if spec["type"] == "datetime" and isinstance(original, str) and _ISO.fullmatch(original):
            return None  # Already a valid representation; do not add a midnight time.
        candidate = _value(_parse(original, spec), spec)
        if candidate is not None:
            return candidate, [], "Executed declared representation rule locally"
    if operation == "repair":
        sources = [
            (column, row.get(column))
            for column in spec.get("source_columns", [])
            if row.get(column) is not None
            and not (isinstance(row.get(column), str) and not row[column].strip())
        ]
        if sources:
            candidate = _value(_parse(sources[0][1], spec, extract=True), spec)
            if candidate is not None:
                return (
                    candidate,
                    [{"column": column, "value": value} for column, value in sources],
                    "Recovered value from declared same-row sources locally",
                )
    return None
