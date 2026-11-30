"""Check that model citations quote actual cells in a visible source row."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ._data import _key


def matches_row_evidence(evidence: Any, record: dict) -> bool:
    """Validate references only; a correct quote does not prove an interpretation."""
    if not isinstance(evidence, list) or not evidence:
        return False
    try:
        return all(
            isinstance(item, dict)
            and set(item) == {"column", "value"}
            and isinstance(item["column"], str)
            and item["column"] in record
            and _key(item["value"]) == _key(record[item["column"]])
            for item in evidence
        )
    except (TypeError, ValueError):
        return False


def valid_issue(
    issue: Any, records: list[dict], schema: dict, row_ids: Optional[Sequence[str]] = None
) -> bool:
    """Accept a scoped issue, requiring exact source references in verified mode."""
    fields = {"row", "column", "reason"}
    if row_ids is not None:
        fields |= {"row_id", "original", "evidence"}
    if not isinstance(issue, dict) or set(issue) != fields:
        return False
    row, column, reason = issue["row"], issue["column"], issue["reason"]
    if (
        not isinstance(row, int)
        or isinstance(row, bool)
        or not 0 <= row < len(records)
        or not isinstance(column, str)
        or column not in schema
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        return False
    if row_ids is None:
        return True  # Retain the legacy protocol when issue verification is disabled.
    try:
        return (
            issue["row_id"] == row_ids[row]
            and _key(issue["original"]) == _key(records[row][column])
            and matches_row_evidence(issue["evidence"], records[row])
            and any(item["column"] == column for item in issue["evidence"])
        )
    except (TypeError, ValueError):
        return False
