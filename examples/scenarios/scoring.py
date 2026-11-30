"""Independent task-specific scores; no provider or environment access."""

from __future__ import annotations

import math
from itertools import combinations
from numbers import Real

import pandas as pd

from khipu_weave.evaluation import _numeric_same, _same


def pair_metrics(expected: set, predicted: set) -> dict:
    tp, fp, fn = len(expected & predicted), len(predicted - expected), len(expected - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def group_pairs(groups: list, kind=None) -> set:
    return {
        tuple(sorted(pair))
        for group in groups
        if kind is None or group["kind"] == kind
        for pair in combinations(group["rows"], 2)
    }


def attention_cells(report: pd.DataFrame) -> set:
    cells = set()
    for row in report.to_dict("records"):
        position = row.get("row_position")
        if (
            position is not None
            and not pd.isna(position)
            and row.get("column") is not None
            and row.get("status")
            in {"flagged", "unresolved", "review_required", "applied", "proposed"}
        ):
            cells.add((int(position), row["column"]))
    return cells


def values_equal(left, right, column: str, schema: dict) -> bool:
    kind = schema.get(column, {}).get("type")
    if kind in {"integer", "number"}:
        numeric = _numeric_same(left, right, kind == "integer")
        if numeric is not None:
            return numeric
    return _same(left, right, datetime_values=kind == "datetime")


def mismatched_cells(expected: pd.DataFrame, actual: pd.DataFrame, schema: dict) -> list:
    if list(expected.columns) != list(actual.columns) or len(expected) != len(actual):
        return [{"error": "Output shape/columns do not match expected output"}]
    return [
        {"row": r, "column": c}
        for r in range(len(expected))
        for c in expected
        if not values_equal(expected[c].iloc[r], actual[c].iloc[r], c, schema)
    ]


def imputation_metrics(actual: pd.DataFrame, hidden: list) -> dict:
    exact, errors, unresolved = 0, [], 0
    for entry in hidden:
        predicted, truth = actual[entry["column"]].iloc[entry["row"]], entry["truth"]
        if pd.isna(predicted):
            unresolved += 1
            continue
        exact += int(_same(predicted, truth))
        if (
            isinstance(truth, (int, float))
            and not isinstance(truth, bool)
            and isinstance(predicted, Real)
            and not isinstance(predicted, bool)
        ):
            difference = abs(float(predicted) - float(truth))
            if math.isfinite(difference):
                errors.append(difference)
    return {
        "hidden_cells": len(hidden),
        "unresolved": unresolved,
        "exact_rate": exact / len(hidden) if hidden else None,
        "mae": sum(errors) / len(errors) if errors else None,
        "numeric_cells_scored": len(errors),
    }


def output_checks(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    source: pd.DataFrame,
    schema: dict,
    protected: list,
    csv_source=None,
) -> tuple:
    # Protected CSV fields are compared literally to their serialized originals,
    # never through numeric coercion that could erase a leading-zero identifier.
    baseline = source if csv_source is None else csv_source
    protected_ok = all(actual[c].equals(baseline[c]) for c in protected)
    compared = [c for c in expected if c not in protected]
    mismatches = mismatched_cells(expected[compared], actual[compared], schema)
    return {"protected_columns": bool(protected_ok), "expected_output": not mismatches}, mismatches


def near_duplicate_metrics(report: pd.DataFrame, relations: list) -> dict:
    labels = {(r["left"], r["right"]): r["relation"] for r in relations}
    expected = {pair for pair, label in labels.items() if label == "same_entity"}
    retrieved, confirmed, correct, unverified = set(), set(), 0, 0
    for entry in report.to_dict("records"):
        pair = tuple(sorted((int(entry["left_row"]), int(entry["right_row"]))))
        if pair not in labels or pair in retrieved:
            raise ValueError("Unknown or repeated reviewed pair")
        retrieved.add(pair)
        if entry["decision"] == "same_entity":
            confirmed.add(pair)
        correct += int(entry["decision"] == labels[pair])
        unverified += int(entry["decision"] == "unverified")
    return {
        "same_entity": pair_metrics(expected, confirmed),
        "candidate_positive_recall": len(expected & retrieved) / len(expected)
        if expected
        else None,
        "reviewed_pair_accuracy": correct / len(retrieved) if retrieved else None,
        "reviewed_pairs": len(retrieved),
        "unverified_responses": unverified,
        "missed_same_entity_pairs": [list(pair) for pair in sorted(expected - confirmed)],
    }
