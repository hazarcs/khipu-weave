"""Independent cell-level scoring against externally supplied cleaning labels.

This module never calls a model. Ground truth must be separate from the input
sent to a cleaner. A schema-valid output is not sufficient: repairs must equal
an explicit expected value. Metrics are micro averages over labeled cells.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from typing import Any, Iterable, Optional, Sequence, Tuple

import pandas as pd

Cell = Tuple[int, str]


def _numeric_same(left: Any, right: Any, integer: bool) -> Optional[bool]:
    """Compare plain numeric CSV strings only when external labels opt in."""
    values = []
    for value in (left, right):
        value = value.item() if hasattr(value, "item") else value
        if isinstance(value, bool) or not isinstance(value, (str, Real)):
            return None
        text = str(value).strip()
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
            return None
        try:
            number = Decimal(text)
            if not number.is_finite() or (integer and number != number.to_integral_value()):
                return None
        except InvalidOperation:
            return None
        values.append(number)
    return values[0] == values[1]


COUNT_NAMES = (
    "total_cells",
    "error_cells",
    "valid_cells",
    "repairable_cells",
    "detection_only_cells",
    "expected_abstention_cells",
    "detected_cells",
    "detection_tp",
    "detection_fp",
    "detection_fn",
    "detection_tn",
    "edited_cells",
    "dirty_edits",
    "correct_repairs",
    "incorrect_repairs",
    "missed_repairs",
    "unsupported_dirty_edits",
    "false_edits",
    "expected_abstentions_preserved",
    "expected_abstentions_violated",
    "expected_abstentions_reported",
    "abstained_cells",
    "review_cells",
    "unresolved_cells",
    "proposed_cells",
    "rejected_cells",
    "reported_applied_cells",
    "invalid_report_rows",
)
ISSUE_STATUSES = {"flagged", "unresolved", "review_required"}
PROPOSAL_STATUSES = {"applied", "proposed", "rejected"}


def _same(left: Any, right: Any, *, datetime_values: bool = False) -> bool:
    """Preserve scalar semantics while allowing pandas int/float coercion."""
    left = left.item() if hasattr(left, "item") else left
    right = right.item() if hasattr(right, "item") else right
    if bool(pd.isna(left)):
        return bool(pd.isna(right))
    if bool(pd.isna(right)):
        return False
    if datetime_values and isinstance(left, str) and isinstance(right, str):
        try:
            left_date = datetime.fromisoformat(left.replace("Z", "+00:00"))
            right_date = datetime.fromisoformat(right.replace("Z", "+00:00"))
        except ValueError:
            pass  # Invalid dates keep exact equality; no rollover or guessing.
        else:
            return left_date == right_date
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, Real) and isinstance(right, Real):
        return bool(left == right)
    return type(left) is type(right) and bool(left == right)


def _labels(values: Iterable[Cell], universe: set, name: str) -> set:
    result = set()
    for value in values:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(f"{name} must contain (row_position, column) pairs")
        row, column = value
        if isinstance(row, bool) or not isinstance(row, Integral) or (row, column) not in universe:
            raise ValueError(f"{name} contains an invalid or unscored cell")
        result.add((int(row), column))
    return result


def _metrics(counts: dict) -> dict:
    def ratio(numerator: str, denominator: str) -> Optional[float]:
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    return {
        "detection_precision": ratio("detection_tp", "detected_cells"),
        "detection_recall": ratio("detection_tp", "error_cells"),
        "repair_accuracy": ratio("correct_repairs", "dirty_edits"),
        "correct_repair_rate": ratio("correct_repairs", "repairable_cells"),
        "false_edit_rate": ratio("false_edits", "valid_cells"),
        "abstention_preservation_rate": ratio(
            "expected_abstentions_preserved", "expected_abstention_cells"
        ),
    }


def evaluate_cleaning(
    source: pd.DataFrame,
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    report: pd.DataFrame,
    *,
    errors: Iterable[Cell],
    abstain_cells: Iterable[Cell] = (),
    columns: Optional[Sequence[str]] = None,
    schema: Optional[dict] = None,
    numeric_text_equivalence: bool = False,
) -> dict:
    """Score one operation against explicit labels; return JSON-safe counts/metrics.

    ``errors`` identifies originally dirty cells by zero-based row position, not
    index label. Every other scored cell is a valid negative. ``columns`` defaults
    to all columns; use editable schema keys to exclude contextual fields from
    denominators. All three frames must retain identical shape, columns and index.

    Expected changes must be labeled errors. Dirty cells with unchanged expected
    values are detection-only; ``abstain_cells`` marks the subset whose information
    is explicitly insufficient to repair, and must also preserve source values.
    They never enter the correct-repair-rate denominator.

    Detection is a distinct-cell report finding: flagged, unresolved, or
    review_required; applied/proposed/rejected count only when their proposed value
    differs from the original source cell. Invalid report positions are counted
    and ignored. Duplicate findings count once. Report rows outside ``columns``
    are ignored. Report-only proposals never count as actual edits.

    Repair accuracy is correct repairs / all actual edits to dirty cells; correct
    repair rate is correct repairs / repairable cells. False edit rate is actual
    edits to originally valid cells / valid cells. Zero denominators return None.
    Scalar missing values compare equal; strings and booleans keep their types,
    while equal int/float quantities compare equal after pandas dtype coercion.
    Optional ``schema`` enables ISO datetime equality only for columns declared
    type=datetime: dates equal naive midnight datetimes, and aware timestamps
    compare by instant. Naive and aware timestamps differ. Invalid dates retain
    exact equality. General strings and identifiers are never parsed as dates.
    With numeric_text_equivalence=True and an externally supplied numeric schema,
    plain numeric CSV strings compare equally to equivalent numbers. This is
    opt-in so CSV parsing does not inflate repairs in controlled-corruption tests;
    grouped/malformed strings still need correction. It never uses the LLM plan.
    """
    if not isinstance(numeric_text_equivalence, bool):
        raise ValueError("numeric_text_equivalence must be boolean")
    for name, frame in (("source", source), ("expected", expected), ("actual", actual)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame")
        if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame.columns):
            raise ValueError("Frame columns must be unique strings")
        if frame.shape != source.shape:
            raise ValueError(f"{name} shape must match source")
        if not frame.columns.equals(source.columns):
            raise ValueError(f"{name} columns and order must match source")
        if not frame.index.equals(source.index):
            raise ValueError(f"{name} index and order must match source")
    selected = list(source.columns if columns is None else columns)
    if len(set(selected)) != len(selected) or any(c not in source for c in selected):
        raise ValueError("Scored columns must be unique source columns")
    universe = {(row, column) for row in range(len(source)) for column in selected}
    dirty = _labels(errors, universe, "errors")
    abstain = _labels(abstain_cells, universe, "abstain_cells")
    if not abstain <= dirty:
        raise ValueError("abstain_cells must be labeled errors")

    def value(frame: pd.DataFrame, cell: Cell) -> Any:
        return frame.iat[cell[0], frame.columns.get_loc(cell[1])]

    def same(cell: Cell, left: Any, right: Any) -> bool:
        kind = (schema or {}).get(cell[1], {}).get("type")
        if numeric_text_equivalence and kind in {"integer", "number"}:
            comparison = _numeric_same(left, right, integer=kind == "integer")
            if comparison is not None:
                return comparison
        return _same(left, right, datetime_values=kind == "datetime")

    repairable = {
        cell for cell in universe if not same(cell, value(source, cell), value(expected, cell))
    }
    if not repairable <= dirty:
        raise ValueError("Expected corrections must be labeled errors")
    if repairable & abstain:
        raise ValueError("Expected abstentions must preserve the source value")
    edited = {cell for cell in universe if not same(cell, value(source, cell), value(actual, cell))}
    correct = {
        cell
        for cell in edited & repairable
        if same(cell, value(actual, cell), value(expected, cell))
    }
    valid = universe - dirty
    detected, statuses, invalid_report_rows = set(), {}, 0
    if not isinstance(report, pd.DataFrame):
        raise TypeError("report must be a pandas DataFrame")
    required = {"row_position", "column", "status"}
    if not report.empty and not required <= set(report.columns):
        raise ValueError("Report needs row_position, column, and status columns")
    for entry in report.to_dict("records"):
        row, column, status = entry["row_position"], entry["column"], entry["status"]
        # Nullable row_position columns commonly become float64 in a report.
        valid_row = (
            isinstance(row, Real)
            and not isinstance(row, bool)
            and not pd.isna(row)
            and 0 <= row < len(source)
            and int(row) == row
        )
        if not valid_row or not isinstance(column, str) or column not in source:
            invalid_report_rows += 1
            continue
        cell = (int(row), column)
        if cell not in universe:
            continue
        statuses.setdefault(status, set()).add(cell)
        if status in ISSUE_STATUSES:
            detected.add(cell)
        elif status in PROPOSAL_STATUSES and "proposed" in entry:
            if not same(cell, entry["proposed"], value(source, cell)):
                detected.add(cell)

    def status_cells(status: str) -> set:
        return statuses.get(status, set())

    abstained = (
        status_cells("unresolved") | status_cells("review_required") | status_cells("rejected")
    ) - edited
    counts = {
        "total_cells": len(universe),
        "error_cells": len(dirty),
        "valid_cells": len(valid),
        "repairable_cells": len(repairable),
        "detection_only_cells": len(dirty - repairable - abstain),
        "expected_abstention_cells": len(abstain),
        "detected_cells": len(detected),
        "detection_tp": len(detected & dirty),
        "detection_fp": len(detected & valid),
        "detection_fn": len(dirty - detected),
        "detection_tn": len(valid - detected),
        "edited_cells": len(edited),
        "dirty_edits": len(edited & dirty),
        "correct_repairs": len(correct),
        "incorrect_repairs": len((edited & repairable) - correct),
        "missed_repairs": len(repairable - correct),
        "unsupported_dirty_edits": len((edited & dirty) - repairable),
        "false_edits": len(edited & valid),
        "expected_abstentions_preserved": len(abstain - edited),
        "expected_abstentions_violated": len(abstain & edited),
        "expected_abstentions_reported": len(abstain & detected),
        "abstained_cells": len(abstained),
        "review_cells": len(status_cells("review_required")),
        "unresolved_cells": len(status_cells("unresolved")),
        "proposed_cells": len(status_cells("proposed")),
        "rejected_cells": len(status_cells("rejected")),
        "reported_applied_cells": len(status_cells("applied")),
        "invalid_report_rows": invalid_report_rows,
    }
    return {"counts": counts, "metrics": _metrics(counts)}


def aggregate_evaluations(results: Iterable[dict]) -> dict:
    """Sum independent run counts, then recompute metrics with pooled denominators."""
    totals = dict.fromkeys(COUNT_NAMES, 0)
    for result in results:
        for name in COUNT_NAMES:
            count = result["counts"][name]
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
                raise ValueError("Evaluation counts must be nonnegative integers")
            totals[name] += int(count)
    return {"counts": totals, "metrics": _metrics(totals)}
