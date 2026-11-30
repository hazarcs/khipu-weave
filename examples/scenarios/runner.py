"""Execute labeled public-API scenarios, with inference only under explicit live mode."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import khipu_weave as api
from khipu_weave.cleaning_pipeline import run_pipeline
from khipu_weave.evaluation import evaluate_cleaning

from .report import render
from .scoring import (
    attention_cells,
    group_pairs,
    imputation_metrics,
    near_duplicate_metrics,
    output_checks,
    pair_metrics,
)

FIXTURES = Path(__file__).with_name("fixtures.json")
ROOT = Path(__file__).resolve().parents[2]
KINDS = {
    "cleaner",
    "text",
    "missing",
    "profile",
    "outliers",
    "consistency",
    "imputation",
    "duplicates",
    "near_duplicates",
    "drop_duplicates",
    "pipeline",
}
CELL_CLASSES = {
    name: getattr(api, name)
    for name in (
        "LLMDataCleaner",
        "LLMCategoryNormalizer",
        "LLMFormatNormalizer",
        "LLMErrorDetector",
        "LLMValueRepairer",
    )
}


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def records(frame: pd.DataFrame) -> list:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def load_cases(path: Path = FIXTURES) -> list:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format_version") != 1 or not isinstance(document.get("cases"), list):
        raise ValueError("Invalid scenario fixture document")
    seen = set()
    for case in document["cases"]:
        ident = case["id"]
        if not re.fullmatch(r"[a-z0-9_]+", ident) or ident in seen or case["kind"] not in KINDS:
            raise ValueError("Invalid or duplicate case ID/kind")
        seen.add(ident)
        if not case["covers"] or set(case["covers"]) - set(api.__all__):
            raise ValueError("Unknown public API coverage")
        source, expected = (
            pd.DataFrame(case["source"], dtype=object),
            pd.DataFrame(case["expected"], dtype=object),
        )
        if list(source.columns) != list(expected.columns) or (
            case.get("preserve_rows", True) and len(source) != len(expected)
        ):
            raise ValueError("Fixture shape mismatch")
        if "train" in case and list(pd.DataFrame(case["train"]).columns) != list(source.columns):
            raise ValueError("Training columns must match test columns")
        if case["kind"] == "cleaner":
            if case["class_name"] not in CELL_CLASSES:
                raise ValueError("Unknown cleaner class")
            evaluate_cleaning(
                source,
                expected,
                source,
                pd.DataFrame(),
                errors=case["errors"],
                abstain_cells=case.get("abstain_cells", []),
                columns=list(case["schema"]),
                schema=case["schema"],
                numeric_text_equivalence=True,
            )
    return copy.deepcopy(document["cases"])


class OfflineBackend:
    def complete(self, **kwargs):
        raise RuntimeError("Offline case unexpectedly requires inference; no .env was loaded")


class RequestBudgetExceeded(RuntimeError):
    pass


class BudgetBackend:
    def __init__(self, backend, limit: int):
        self.backend, self.limit = backend, limit

    @property
    def request_log(self):
        return self.backend.request_log

    @property
    def switches(self):
        return self.backend.switches

    def complete(self, *, system: str, payload: dict) -> dict:
        # Retries are disabled by the live runner. Reserve one primary attempt
        # plus one possible same-key fallback attempt, never exceed the cap.
        reserve = 2 if self.backend.fallback_model else 1
        if len(self.request_log) + reserve > self.limit:
            raise RequestBudgetExceeded("Request budget exhausted")
        if "PRIVATE_TARGET" in json.dumps(payload) or "expected_records" in payload:
            raise ValueError("Protected value/label accidentally entered inference")
        return self.backend.complete(system=system, payload=payload)


def state_signature(estimator) -> str:
    names = (
        "cleaning_plan_",
        "category_mappings_",
        "bounds_",
        "values_",
        "roles_",
        "schema_",
        "rules_",
        "markers_",
    )
    state = {name: getattr(estimator, name) for name in names if hasattr(estimator, name)}
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()


def execute(case: dict, folder: Path, live: bool, backend) -> tuple:
    source = pd.DataFrame(case["source"], dtype=object)
    train = pd.DataFrame(case.get("train", case["source"]), dtype=object)
    original, original_train = source.copy(deep=True), train.copy(deep=True)
    expected = pd.DataFrame(case["expected"], dtype=object)
    kind, params = case["kind"], copy.deepcopy(case.get("params", {}))
    checks, metrics = {}, {}
    estimator = None
    if kind == "pipeline":
        labels = {
            "expected_records": records(expected),
            "errors": case["errors"],
            "abstain_cells": case.get("abstain_cells", []),
            "columns": case["scored_columns"],
            "schema": case["score_schema"],
            "numeric_text_equivalence": True,
        }
        write_json(folder / "pipeline_labels.json", labels)
        pipeline = run_pipeline(
            folder / "input.csv",
            folder / "pipeline",
            backend=backend,
            ground_truth=folder / "pipeline_labels.json",
            target=case["target_column"],
            exclude_columns=case.get("exclude_columns", []),
            delay_seconds=0,
            max_rpm=15,
        )
        actual = pd.read_csv(
            folder / "pipeline/cleaned.csv", dtype=object, keep_default_na=False, na_values=[""]
        )
        report = pd.read_csv(
            folder / "pipeline/findings.csv", keep_default_na=False, na_values=[""]
        )
        metrics["cells"] = pipeline["accuracy"]["evaluation"]
        metrics["quality_flags"] = pipeline["quality"]
        # Blanks represent optional CSV context and compare as missing on both sides.
        expected = expected.replace("", None)
        schema = case["score_schema"]
    elif kind == "drop_duplicates":
        actual, target, mask = api.drop_duplicate_rows(source, case["target"])
        report = pd.DataFrame()
        checks["target_alignment"] = target == case["expected_target"]
        checks["keep_mask"] = mask.tolist() == case["expected_keep_mask"]
        write_json(folder / "retained_rows.json", {"target": target, "keep_mask": mask.tolist()})
        schema = {}
    else:
        constructors = {
            "text": api.TextCleaner,
            "missing": api.MissingValueNormalizer,
            "profile": api.ColumnProfiler,
            "outliers": api.StatisticalOutlierDetector,
            "consistency": api.ConsistencyChecker,
            "imputation": api.OptionalImputer,
            "duplicates": api.DuplicateDetector,
            "near_duplicates": api.LLMDuplicateReviewer,
        }
        if kind == "cleaner":
            params.update(
                backend=backend if live else OfflineBackend(),
                schema=case["schema"],
                exclude_columns=case.get("exclude_columns"),
                deterministic=not live,
                verify_issues=True,
            )
            if case["class_name"] == "LLMDataCleaner":
                params["operations"] = tuple(case["operations"])
            estimator = CELL_CLASSES[case["class_name"]](**params)
        else:
            if kind == "near_duplicates":
                params["backend"] = backend
            estimator = constructors[kind](**params)
        estimator.fit(train)
        before = state_signature(estimator)
        actual = estimator.transform(source)
        checks["fitted_state_frozen"] = before == state_signature(estimator)
        report = estimator.report_
        schema = case.get("schema", {})
        if kind == "cleaner":
            metrics["cells"] = evaluate_cleaning(
                source,
                expected,
                actual,
                report,
                errors=case["errors"],
                abstain_cells=case.get("abstain_cells", []),
                columns=list(schema),
                schema=schema,
                numeric_text_equivalence=True,
            )
        if kind == "profile":
            profile = estimator.profile_
            checks["roles"] = all(
                estimator.roles_.get(c) == role for c, role in case["expected_roles"].items()
            )
            checks["empty_columns"] = sorted(
                c for c, s in profile["columns"].items() if s["empty"]
            ) == sorted(case["empty_columns"])
            checks["constant_columns"] = sorted(
                c for c, s in profile["columns"].items() if s["constant"]
            ) == sorted(case["constant_columns"])
            checks["duplicate_columns"] = profile["duplicate_columns"] == case["duplicate_columns"]
            write_json(folder / "profile.json", profile)
        if kind in {"outliers", "missing", "consistency"}:
            metrics["attention"] = pair_metrics(
                {tuple(c) for c in case["attention_errors"]}, attention_cells(report)
            )
        if kind == "outliers":
            checks["statistical_rule"] = attention_cells(report) == {
                tuple(c) for c in case["expected_statistical_flags"]
            }
            write_json(folder / "fitted_bounds.json", estimator.bounds_)
        if kind == "consistency":
            checks["finding_statuses"] = all(
                any(
                    r.row_position == e["row"]
                    and r.column == e["column"]
                    and r.status == e["status"]
                    for r in report.itertuples()
                )
                for e in case["expected_statuses"]
            )
        if kind == "duplicates":
            metrics["exact_pairs"] = pair_metrics(
                {tuple(p) for p in case["exact_pairs"]}, group_pairs(estimator.groups_, "exact")
            )
            metrics["normalized_pairs"] = pair_metrics(
                {tuple(p) for p in case["normalized_pairs"]}, group_pairs(estimator.groups_)
            )
            write_json(folder / "groups.json", {"groups": estimator.groups_})
        if kind == "near_duplicates":
            metrics["identity_pairs"] = near_duplicate_metrics(report, case["relations"])
            checks["report_only"] = report.empty or report.action.eq("report_only").all()
        if kind == "imputation":
            metrics["hidden_value_reconstruction"] = imputation_metrics(
                actual, case["hidden_values"]
            )
            checks["estimates_labeled"] = report.verification.eq("estimated").all()
            write_json(folder / "fitted_estimates.json", estimator.values_)
    pd.testing.assert_frame_equal(source, original)
    pd.testing.assert_frame_equal(train, original_train)
    checks["input_unchanged"] = True
    checks["row_alignment"] = (
        (len(actual) == len(source) and actual.index.equals(source.index))
        if case.get("preserve_rows", True)
        else True
    )
    protected = (
        case.get("protected_columns", [])
        + case.get("exclude_columns", [])
        + ([case["target_column"]] if "target_column" in case else [])
    )
    serialized = (
        pd.read_csv(folder / "input.csv", dtype=object, keep_default_na=False, na_values=[""])
        if kind == "pipeline"
        else None
    )
    output_check, mismatches = output_checks(
        expected, actual, source, schema, protected, serialized
    )
    checks.update(output_check)
    actual.to_csv(folder / "actual.csv", index=False)
    if report.empty and not len(report.columns):
        report = pd.DataFrame(columns=["operation", "row_position", "column", "status", "reason"])
    report.to_csv(folder / "findings.csv", index=False)
    preview = [
        {
            "row": r,
            "column": c,
            "input": source[c].iloc[r],
            "expected": expected[c].iloc[r] if r < len(expected) else None,
            "actual": actual[c].iloc[r] if r < len(actual) else None,
        }
        for r in range(min(5, len(source)))
        for c in source
    ]
    # Pandas serialization turns missing scalars into valid JSON nulls.
    preview = records(pd.DataFrame(preview))
    return {
        "checks": {k: bool(v) for k, v in checks.items()},
        "mismatches": mismatches,
        "metrics": metrics,
        "preview": preview,
    }


def quality_status(metrics: dict) -> str:
    needs_review = False
    for name, score in metrics.items():
        if name == "cells":
            c = score["counts"]
            needs_review |= bool(
                c["incorrect_repairs"]
                or c["missed_repairs"]
                or c["false_edits"]
                or c["detection_fp"]
                or c["detection_fn"]
                or c["expected_abstentions_violated"]
            )
        elif name in {"attention", "exact_pairs", "normalized_pairs"}:
            needs_review |= bool(score["fp"] or score["fn"])
        elif name == "hidden_value_reconstruction":
            needs_review |= score["exact_rate"] != 1
        elif name == "identity_pairs":
            needs_review |= bool(
                score["same_entity"]["fp"]
                or score["same_entity"]["fn"]
                or score["unverified_responses"]
            )
    return "needs_review" if needs_review else "met" if metrics else "not_applicable"


def run_suite(
    output_dir: Path,
    *,
    live: bool = False,
    run_unit_tests: bool = True,
    max_requests: int = 40,
    max_rpm: int = 15,
    fixtures: Path = FIXTURES,
) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Select a fresh output directory")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (max_requests, max_rpm)):
        raise ValueError("Request budget and RPM must be positive integers")
    cases = load_cases(fixtures)
    output_dir.mkdir(parents=True)

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    paths = [
        *ROOT.glob("src/khipu_weave/*.py"),
        *ROOT.glob("tests/*.py"),
        *Path(__file__).parent.glob("*.py"),
        ROOT / "examples/run_full_scenario.py",
        fixtures,
    ]
    write_json(
        output_dir / "manifest.json",
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
            "live": live,
            "max_http_attempts": max_requests,
            "max_rpm": min(max_rpm, 15),
            "scope": "Synthetic development cases with predeclared ground truth; no broad generalization claim",
        },
    )
    units = {"status": "not_run"}
    if run_unit_tests and (ROOT / "tests").exists():
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (output_dir / "unit-tests.txt").write_text(proc.stdout + proc.stderr)
        matched = re.search(r"(\d+) passed", proc.stdout)
        units = {
            "status": "passed" if proc.returncode == 0 else "failed",
            "exit_code": proc.returncode,
            "passed": int(matched.group(1)) if matched else None,
        }
    else:
        (output_dir / "unit-tests.txt").write_text("Automated infrastructure suite not run.\n")
    backend, initialization_error = None, None
    if live:
        try:
            configured = api.FallbackBackend.from_env()
            primary = replace(
                configured.primary,
                max_retries=0,
                requests_per_minute=min(max_rpm, 15, configured.primary.requests_per_minute or 15),
            )
            backend = BudgetBackend(
                api.FallbackBackend(primary, configured.fallback_model), max_requests
            )
        except (ValueError, OSError, TypeError) as exc:
            initialization_error = type(exc).__name__
    runs = []
    for case in cases:
        folder = output_dir / "cases" / case["id"]
        folder.mkdir(parents=True)
        pd.DataFrame(case["source"], dtype=object).to_csv(folder / "input.csv", index=False)
        pd.DataFrame(case["expected"], dtype=object).to_csv(folder / "expected.csv", index=False)
        if "train" in case:
            pd.DataFrame(case["train"], dtype=object).to_csv(folder / "train.csv", index=False)
        write_json(folder / "labels.json", case)
        row = {
            "id": case["id"],
            "covers": case["covers"],
            "note": case.get("note", ""),
            "status": "running",
            "functional_status": "not_run",
            "quality_status": "not_measured",
            "http_attempts": 0,
            "metrics": {},
        }
        before = len(backend.request_log) if backend else 0
        if not live and case.get("live_only"):
            row.update(status="skipped", reason="Requires real LLM inference; not simulated")
        elif initialization_error and (case.get("live_only") or case["kind"] == "cleaner"):
            row.update(
                status="error",
                error={"type": initialization_error, "stage": "backend_configuration"},
            )
        else:
            try:
                result = execute(case, folder, live, backend)
                row.update(result)
                row.update(
                    status="completed",
                    functional_status="passed" if all(result["checks"].values()) else "failed",
                    quality_status=quality_status(result["metrics"]),
                )
            except Exception as exc:
                row.update(
                    status="error",
                    error={
                        "type": type(exc).__name__,
                        "reason_code": getattr(exc, "reason_code", None),
                        "status_code": getattr(exc, "status_code", None),
                    },
                )
        row["http_attempts"] = len(backend.request_log) - before if backend else 0
        row["model_quality_measured"] = bool(
            live and row["http_attempts"] and row["status"] == "completed"
        )
        row["artifacts"] = sorted(p.name for p in folder.iterdir() if p.is_file()) + ["result.json"]
        write_json(folder / "result.json", row)
        runs.append(row)
    coverage = {}
    for name in api.__all__:
        associated = [r for r in runs if name in r["covers"]]
        executed = [r for r in associated if r["status"] != "skipped"]
        status = "skipped" if associated and not executed else "not_applicable"
        if executed:
            status = (
                "passed" if all(r["functional_status"] == "passed" for r in executed) else "failed"
            )
        coverage[name] = {
            "scenario_status": status,
            "unit_test_status": units["status"],
            "cases": ", ".join(r["id"] for r in associated)
            or "Transport/fallback/error contracts in automated suite",
        }
    summary = {
        "live": live,
        "unit_tests": units,
        "cases": runs,
        "coverage": coverage,
        "completed_cases": sum(r["status"] == "completed" for r in runs),
        "skipped_cases": sum(r["status"] == "skipped" for r in runs),
        "error_cases": sum(r["status"] == "error" for r in runs),
        "functional_failures": sum(r["functional_status"] == "failed" for r in runs),
        "model_quality_measured": any(r["model_quality_measured"] for r in runs),
        "all_scenarios_completed": all(r["status"] == "completed" for r in runs),
        "http_attempts": len(backend.request_log) if backend else 0,
    }
    write_json(output_dir / "requests.json", backend.request_log if backend else [])
    write_json(output_dir / "summary.json", summary)
    pd.DataFrame(
        [
            {
                k: r[k]
                for k in ("id", "status", "functional_status", "quality_status", "http_attempts")
            }
            for r in runs
        ]
    ).to_csv(output_dir / "results.csv", index=False)
    (output_dir / "report.html").write_text(render(summary), encoding="utf-8")
    return summary
