"""Bounded training-data profiling and declarative LLM plan discovery."""

from __future__ import annotations

import copy
import re
from typing import Any, Callable

import pandas as pd

from ._prompts import DISCOVERY_SYSTEM, REVIEW_SYSTEM
from .execution import local_candidate
from .verification import _parse, validate_sum_rules, validate_verification_spec


class DiscoveryPlanError(ValueError):
    """Safe local explanation of an invalid inferred plan; no provider text."""


def _uncovered_formats(frame: pd.DataFrame, column: str, spec: dict) -> list[dict]:
    """Find bounded examples a simple alternate decimal convention can parse."""
    examples = []
    sources = spec.get("source_columns", [])
    columns = [(column, False)]
    if isinstance(sources, (list, tuple)):
        columns.extend(
            (source, True)
            for source in sources
            if isinstance(source, str) and source in frame and source != column
        )
    for name, extract in columns:
        for value in frame[name].dropna().drop_duplicates():
            if not isinstance(value, str) or _parse(value, spec, extract=extract) is not None:
                continue
            if any(
                _parse(
                    value,
                    {**spec, "numeric_formats": [], "decimal": decimal, "thousands": None},
                    extract=extract,
                )
                is not None
                for decimal in (".", ",")
            ):
                examples.append({"column": name, "value": value[:500], "evidence_source": extract})
                if len(examples) == 3:
                    return examples
    return examples


def discover_plan(
    frame: pd.DataFrame, backend: Any, scalar: Callable[[Any], Any], operations: tuple
) -> dict:
    """Request one plan using at most 50 rows and 20 examples per column."""
    if frame.empty or not len(frame.columns):
        raise ValueError("Automatic discovery needs nonempty visible training data")

    def bounded(value: Any) -> Any:
        value = scalar(value)
        return value[:500] if isinstance(value, str) else value

    positions = (
        sorted(
            {i * (len(frame) - 1) // min(len(frame) - 1, 49) for i in range(min(len(frame), 50))}
        )
        if len(frame) > 1
        else [0]
    )
    columns = {}
    for column in frame:
        values = frame[column]
        examples = [bounded(v) for v in values.drop_duplicates().iloc[:20]]
        patterns = {
            "comma_grouped_examples": r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?",
            "dot_grouped_examples": r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?",
            "comma_decimal_examples": r"[+-]?\d+,\d+",
            "dot_decimal_examples": r"[+-]?\d+\.\d+",
        }
        format_observations = {key: [] for key in patterns}
        format_observations["contextual_quantity_examples"] = []
        # Scan the visible training column but send at most three examples per
        # pattern, so rare formats outside the first 20 uniques are still visible.
        for value in values.drop_duplicates():
            if not isinstance(value, str):
                continue
            text = bounded(value).strip()
            for key, pattern in patterns.items():
                if len(format_observations[key]) < 3 and re.fullmatch(pattern, text):
                    format_observations[key].append(text)
            if (
                len(format_observations["contextual_quantity_examples"]) < 3
                and re.search(r"[A-Za-z]", text)
                and re.search(r"\d", text)
            ):
                format_observations["contextual_quantity_examples"].append(text)
        columns[column] = {
            "dtype": str(values.dtype),
            "missing_count": int(values.isna().sum()),
            "unique_count": int(values.nunique()),
            "examples": examples,
            "format_observations": format_observations,
        }
    payload = {
        "operation": "discover",
        "operations": list(operations),
        "row_count": len(frame),
        "columns": columns,
        "sample_records": [
            {c: bounded(v) for c, v in zip(frame.columns, row)}
            for row in frame.iloc[positions].itertuples(index=False, name=None)
        ],
        "limits": {"sample_rows": 50, "unique_examples": 20, "string_characters": 500},
    }
    plan = _normalize_plan(backend.complete(system=DISCOVERY_SYSTEM, payload=payload))
    focus = []
    for column, spec in plan["schema"].items():
        if column not in columns:
            continue
        if spec.get("type") in {"number", "integer"}:
            uncovered = _uncovered_formats(frame, column, spec)
            if uncovered:
                focus.append(
                    {
                        "column": column,
                        "fields": ["decimal", "thousands", "numeric_formats"],
                        "decision": "Preserve supported existing numeric representations and explicit evidence-source formats; leave competing quantities for review.",
                        "unparsed_examples": uncovered,
                    }
                )
        observed = columns[column]["format_observations"]
        separator_examples = [
            value
            for name in ("comma_grouped_examples", "dot_grouped_examples", "comma_decimal_examples")
            for value in observed[name]
        ]
        if spec.get("type") in {"number", "integer"} and any(
            local_candidate(value, spec, {}, "formats") is None for value in separator_examples
        ):
            focus.append(
                {
                    "column": column,
                    "fields": ["decimal", "thousands"],
                    "decision": "Resolve numeric separators from evidence, or leave ambiguous values for review.",
                }
            )
        candidates = [
            c
            for c, profile in columns.items()
            if c != column and profile["format_observations"]["contextual_quantity_examples"]
        ]
        if (
            columns[column]["missing_count"]
            and not spec.get("source_columns")
            and candidates
            and spec.get("missing_policy", "report") != "ignore"
        ):
            focus.append(
                {
                    "column": column,
                    "fields": ["source_columns", "decimal", "thousands", "numeric_formats"]
                    if spec.get("type") in {"number", "integer"}
                    else ["source_columns"],
                    "decision": "Identify explicit same-row repair sources if the context establishes this attribute; otherwise abstain.",
                    "context_columns_to_inspect": candidates,
                }
            )
    decisions = []
    if focus:
        review = backend.complete(
            system=REVIEW_SYSTEM,
            payload={**payload, "stage": "review", "proposed_plan": plan, "review_focus": focus},
        )
        if (
            not isinstance(review, dict)
            or set(review) != {"decisions"}
            or not isinstance(review["decisions"], list)
        ):
            raise DiscoveryPlanError("Expected a decisions array from the plan review")
        decisions = review["decisions"]
        requested = {item["column"] for item in focus}
        seen = set()
        for decision in decisions:
            if (
                not isinstance(decision, dict)
                or set(decision)
                - {"column", "decimal", "thousands", "numeric_formats", "source_columns", "reason"}
                or not isinstance(decision.get("column"), str)
                or decision["column"] not in requested
                or decision["column"] in seen
                or not isinstance(decision.get("reason"), str)
            ):
                raise DiscoveryPlanError("Invalid or duplicate plan-review decision")
            column = decision["column"]
            seen.add(column)
            allowed = {
                field for item in focus if item["column"] == column for field in item["fields"]
            }
            for field in allowed:
                if field not in decision:
                    raise DiscoveryPlanError(
                        "Plan review must explicitly decide every requested field"
                    )
                value = decision[field]
                if field == "numeric_formats" and value == []:
                    plan["schema"][column].pop(field, None)
                    continue
                if field in {"decimal", "thousands"} and value in (None, ""):
                    if field == "thousands":
                        plan["schema"][column].pop(field, None)
                    continue
                plan["schema"][column][field] = value
        if seen != requested:
            raise DiscoveryPlanError("Plan review omitted a requested column")
        plan = _normalize_plan(plan)
    try:
        plan["sum_rules"] = validate_sum_rules(plan.get("sum_rules", []), list(frame.columns))
    except ValueError as exc:
        raise DiscoveryPlanError("Invalid inferred component-sum rules") from exc
    remaining = {
        column: gaps
        for column, spec in plan["schema"].items()
        if column in frame
        and spec["type"] in {"number", "integer"}
        and (gaps := _uncovered_formats(frame, column, spec))
    }
    plan["discovery_review"] = {
        "performed": bool(focus),
        "focus": focus,
        "decisions": decisions,
        "unresolved_numeric_formats": remaining,
    }
    return plan


def _normalize_plan(response: dict) -> dict:
    """Validate the discovery envelope and normalize only unambiguous key aliases."""
    if (
        not isinstance(response, dict)
        or not {"schema", "constraints", "reason"}
        <= set(response)
        <= {"schema", "constraints", "reason", "sum_rules"}
        or not isinstance(response["schema"], dict)
        or not response["schema"]
        or not isinstance(response["constraints"], list)
        or any(not isinstance(rule, dict) for rule in response["constraints"])
        or not isinstance(response["reason"], str)
        or not response["reason"].strip()
    ):
        raise DiscoveryPlanError(
            "Expected a declarative discovery plan with schema, constraints and reason"
        )
    plan = copy.deepcopy(response)
    for spec in plan["schema"].values():
        if not isinstance(spec, dict):
            raise DiscoveryPlanError("Each inferred column needs a specification object")
        if spec.get("thousands") == "":
            spec.pop("thousands")  # Empty grouping means no grouping, not an empty delimiter.
        if spec.get("numeric_formats") == []:
            spec.pop("numeric_formats")
        if "dtype" in spec:
            if "type" in spec and spec["type"] != spec["dtype"]:
                raise DiscoveryPlanError("Conflicting type and dtype in the inferred cleaning plan")
            spec["type"] = spec.pop("dtype")
        if spec.get("type") not in ("string", "integer", "number", "boolean", "datetime"):
            raise DiscoveryPlanError("Each inferred column needs a supported schema type")
        try:
            validate_verification_spec(
                {
                    key: value
                    for key, value in spec.items()
                    if key
                    in {
                        "type",
                        "decimal",
                        "thousands",
                        "numeric_formats",
                        "unit",
                        "role",
                        "missing_values",
                    }
                },
                [],
            )
        except ValueError as exc:
            raise DiscoveryPlanError(
                "Invalid numeric format settings in the inferred plan"
            ) from exc
    return plan
