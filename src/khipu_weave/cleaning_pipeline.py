"""Run schema-free tabular cleaning and save an auditable result directory."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import pandas as pd

from ._data import _scalar
from .backend import BackendError, ChatBackend, FallbackBackend
from .cleaning import LLMDataCleaner
from .discovery import DiscoveryPlanError
from .evaluation import _same, evaluate_cleaning
from .quality_pipeline import QualityStages
from .reporting import render_report


class _PacedBackend:
    def __init__(self, backend: Any, delay: float):
        self.backend = backend
        self.delay = delay
        self.calls = 0
        self.last_start = None

    def complete(self, *, system: str, payload: dict) -> dict:
        if self.last_start is not None:
            remaining = self.delay - (time.monotonic() - self.last_start)
            if remaining > 0:
                time.sleep(remaining)
        self.last_start = time.monotonic()
        self.calls += 1
        return self.backend.complete(system=system, payload=payload)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _profile(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "dtypes": {c: str(frame[c].dtype) for c in frame},
        "missing": {c: int(frame[c].isna().sum()) for c in frame},
    }


def _load_truth(path: Path, source: pd.DataFrame, excluded: Sequence[str]) -> tuple:
    truth = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(truth, dict)
        or not isinstance(truth.get("expected_records"), list)
        or not isinstance(truth.get("errors"), list)
    ):
        raise ValueError("Ground truth needs expected_records and errors arrays")
    records = truth["expected_records"]
    if len(records) != len(source) or any(
        not isinstance(row, dict) or set(row) != set(source.columns) for row in records
    ):
        raise ValueError("Expected records must match every input row and column")
    expected = pd.DataFrame(records, columns=source.columns, index=source.index, dtype=object)
    columns = truth.get("columns", [c for c in source if c not in excluded])
    if not isinstance(columns, list) or set(columns) & set(excluded):
        raise ValueError("Evaluation columns cannot include excluded fields")
    # Validate labels before creating an output directory or sending any requests.
    evaluate_cleaning(
        source,
        expected,
        source,
        pd.DataFrame(),
        errors=truth["errors"],
        abstain_cells=truth.get("abstain_cells", []),
        columns=columns,
        schema=truth.get("schema"),
        numeric_text_equivalence=truth.get("numeric_text_equivalence", False),
    )
    return truth, expected, columns


def run_pipeline(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    backend: Any = None,
    schema: Optional[dict] = None,
    operations: Sequence[str] = ("categories", "formats", "detect", "repair"),
    mode: str = "apply",
    target: Optional[str] = None,
    exclude_columns: Sequence[str] = (),
    batch_size: int = 20,
    limit: Optional[int] = None,
    ground_truth: Optional[Union[str, Path]] = None,
    delay_seconds: float = 5,
    max_rpm: int = 15,
    sep: Optional[str] = None,
    encoding: str = "utf-8",
    deterministic: Optional[bool] = None,
    missing_policy: str = "report",
    quality: Union[bool, dict] = True,
    verify_issues: bool = True,
) -> dict:
    """Clean a CSV/TSV once; never overwrite sources or existing result folders.

    Labels are optional local JSON, never sent to inference. No ground truth
    means accuracy is unmeasured, not inferred from validation success. All rows
    are used by default; --limit is an explicit preview, not a random sample.
    """
    source_path, destination = Path(input_path), Path(output_dir)
    if destination.exists():
        raise FileExistsError("Choose a new output directory")
    if isinstance(max_rpm, bool) or not isinstance(max_rpm, int) or max_rpm < 1:
        raise ValueError("max_rpm must be a positive integer")
    if not math.isfinite(delay_seconds) or not 0 <= delay_seconds <= 60:
        raise ValueError("delay_seconds must be between 0 and 60")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    separator = sep if sep is not None else ("\t" if source_path.suffix.lower() == ".tsv" else ",")
    if len(separator) != 1:
        raise ValueError("sep must be a single character")
    with source_path.open(encoding=encoding, newline="") as handle:
        header = next(csv.reader(handle, delimiter=separator), [])
    if not header or any(not c for c in header) or len(set(header)) != len(header):
        raise ValueError("Input needs unique, nonempty column names")
    source = pd.read_csv(
        source_path,
        sep=separator,
        encoding=encoding,
        nrows=limit,
        dtype=object,
        keep_default_na=False,
        na_values=[""],
    )
    if source.empty:
        raise ValueError("Input dataset has no rows")
    excluded = list(dict.fromkeys(list(exclude_columns) + ([target] if target else [])))
    if any(column not in source for column in excluded):
        raise ValueError("Excluded or target column is absent")
    if len(excluded) == len(source.columns):
        raise ValueError("At least one visible column is required")
    if mode not in {"apply", "propose"}:
        raise ValueError("mode must be apply or propose")
    if not operations or any(
        op not in {"categories", "formats", "detect", "repair"} for op in operations
    ):
        raise ValueError("Unsupported operation")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    labels = _load_truth(Path(ground_truth), source, excluded) if ground_truth is not None else None
    quality_stages = QualityStages(source, excluded, quality, mode)
    if backend is None:
        backend = FallbackBackend.from_env()
    if isinstance(backend, FallbackBackend):
        rpm = min(max_rpm, backend.primary.requests_per_minute or max_rpm)
        backend = FallbackBackend(
            replace(backend.primary, requests_per_minute=rpm), backend.fallback_model
        )
    elif isinstance(backend, ChatBackend):
        rpm = min(max_rpm, backend.requests_per_minute or max_rpm)
        backend = replace(backend, requests_per_minute=rpm)
    else:
        rpm = None  # Custom backends control their own internal HTTP attempts.
    meter = _PacedBackend(backend, delay_seconds)
    log_start = len(getattr(backend, "request_log", []))
    switch_start = len(getattr(backend, "switches", []))
    destination.mkdir(parents=True, exist_ok=False)
    summary = {
        "status": "running",
        "stage": "fit",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "input_file": str(source_path),
        "backend_type": type(backend).__name__,
        "input": _profile(source),
        "mode": mode,
        "operations": list(operations),
        "batch_size": batch_size,
        "row_limit": limit,
        "excluded_columns": excluded,
        "delay_seconds": delay_seconds,
        "missing_policy": missing_policy,
        "max_requests_per_minute": rpm,
        "accuracy": {"status": "not_measured", "reason": "No external ground truth supplied"},
    }
    _write_json(destination / "summary.json", summary)
    started = time.monotonic()

    def save_usage() -> None:
        events = getattr(backend, "request_log", None)
        events = events[log_start:] if events is not None else None
        safe_fields = (
            "model",
            "operation",
            "attempt",
            "status_code",
            "outcome",
            "input_tokens",
            "output_tokens",
            "rate_limit_wait_seconds",
            "finish_reason",
        )
        safe_events = (
            [{key: entry.get(key) for key in safe_fields} for entry in events]
            if events is not None
            else []
        )
        _write_json(destination / "requests.json", safe_events)
        summary["usage"] = {
            "logical_calls": meter.calls,
            "http_attempts": len(safe_events) if events is not None else None,
            "attempts_by_model": dict(Counter(e["model"] for e in safe_events)),
            "input_tokens_reported": sum(e["input_tokens"] or 0 for e in safe_events),
            "output_tokens_reported": sum(e["output_tokens"] or 0 for e in safe_events),
            "attempts_with_token_counts": sum(e["input_tokens"] is not None for e in safe_events),
            "switches": getattr(backend, "switches", [])[switch_start:],
        }
        summary["elapsed_seconds"] = round(time.monotonic() - started, 3)

    try:
        cleaner = LLMDataCleaner(
            backend=meter,
            schema=schema,
            operations=tuple(operations),
            exclude_columns=excluded,
            mode=mode,
            batch_size=batch_size,
            deterministic=deterministic,
            missing_policy=missing_policy,
            verify_issues=verify_issues,
        )
        cleaner.fit(source)
        _write_json(destination / "cleaning_plan.json", cleaner.cleaning_plan_)
        summary["stage"] = "transform"
        _write_json(destination / "summary.json", summary)
        prepared = quality_stages.normalize_missing(source, cleaner.schema_)
        cleaned = cleaner.transform(prepared)
        cleaned = quality_stages.prepare(cleaned, cleaner.schema_)
        cleaned = quality_stages.finish(
            cleaned, cleaner.schema_, meter, cleaner.cleaning_plan_.get("sum_rules")
        )
        findings = pd.DataFrame(
            [
                record
                for report in [cleaner.report_, *quality_stages.cell_reports]
                for record in report.to_dict("records")
            ],
            columns=cleaner.report_.columns,
        )
        differences = []
        for position in range(len(source)):
            for column in source:
                before, after = (
                    _scalar(source[column].iloc[position]),
                    _scalar(cleaned[column].iloc[position]),
                )
                if not _same(before, after):
                    differences.append(
                        {
                            "row_position": position,
                            "column": column,
                            "original": before,
                            "cleaned": after,
                        }
                    )
        changes = pd.DataFrame(
            differences, columns=["row_position", "column", "original", "cleaned"]
        )
        summary.update(
            status="complete",
            stage="complete",
            deterministic_execution=cleaner._local_enabled,
            findings_by_engine={
                str(k): int(v) for k, v in findings["engine"].value_counts().items()
            },
            effective_batch_sizes=cleaner.effective_batch_sizes_,
            output=_profile(cleaned),
            final_changed_cells=len(changes),
            finding_statuses={str(k): int(v) for k, v in findings["status"].value_counts().items()},
            quality=quality_stages.summary,
            verified_issue_protocol=verify_issues,
        )
        if labels is not None:
            truth, expected, columns = labels
            evaluation = evaluate_cleaning(
                source,
                expected,
                cleaned,
                findings,
                errors=truth["errors"],
                abstain_cells=truth.get("abstain_cells", []),
                columns=columns,
                schema=truth.get("schema"),
                numeric_text_equivalence=truth.get("numeric_text_equivalence", False),
            )
            summary["accuracy"] = {
                "status": "measured",
                "evaluation": evaluation,
                "scope": "Externally labeled cells; labels were not sent to the LLM",
            }
        # Save audit first, final dataset last. Failure never leaves a successful cleaned.csv.
        _write_json(destination / "cleaning_plan.json", cleaner.cleaning_plan_)
        changes.to_csv(destination / "changes.csv", index=False)
        findings.to_csv(destination / "findings.csv", index=False)
        quality_stages.save(destination)
        cleaner.fit_report_.to_csv(destination / "fit_findings.csv", index=False)
        findings[
            findings["status"].isin(["flagged", "unresolved", "review_required", "rejected"])
        ].to_csv(destination / "unresolved.csv", index=False)
        save_usage()
        (destination / "report.html").write_text(
            render_report(summary, cleaner.cleaning_plan_, source, cleaned, changes, findings),
            encoding="utf-8",
        )
        cleaned.to_csv(destination / "cleaned.csv.partial", index=False)
        (destination / "cleaned.csv.partial").replace(destination / "cleaned.csv")
    except (Exception, KeyboardInterrupt) as exc:
        # These files can only have been created by this run in its new directory.
        (destination / "cleaned.csv.partial").unlink(missing_ok=True)
        (destination / "report.html").unlink(missing_ok=True)
        summary.update(
            status="failed",
            error={"type": type(exc).__name__, "status_code": getattr(exc, "status_code", None)},
        )
        if getattr(cleaner, "discovery_plan_", None) is not None:
            _write_json(destination / "discovery_plan.json", cleaner.discovery_plan_)
        if isinstance(exc, DiscoveryPlanError):
            summary["error"]["message"] = str(exc)
        if isinstance(exc, BackendError):
            summary["error"]["reason_code"] = exc.reason_code
            if exc.reason_code == "output_limit":
                summary["error"]["message"] = (
                    "Output token limit exceeded, even after any applicable batch splitting."
                )
        save_usage()
        _write_json(destination / "summary.json", summary)
        raise
    _write_json(destination / "summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV or TSV dataset")
    parser.add_argument("--output-dir", type=Path, help="New directory; never overwritten")
    parser.add_argument("--schema", type=Path, help="Optional explicit column schema JSON")
    parser.add_argument("--ground-truth", type=Path, help="Optional local evaluation labels JSON")
    parser.add_argument("--target", help="Retained in output, excluded from all model requests")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--mode", choices=["apply", "propose"], default="apply")
    parser.add_argument("--operations", default="categories,formats,detect,repair")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument(
        "--local-rules",
        choices=["auto", "on", "off"],
        default="auto",
        help="Execute supported rules in Python; auto enables this for discovered plans",
    )
    parser.add_argument(
        "--missing-policy",
        choices=["report", "ignore"],
        default="report",
        help="Report remaining missing values without imputing; column rules can override",
    )
    parser.add_argument(
        "--max-rpm",
        type=int,
        default=15,
        help="Upper bound on actual HTTP attempts per minute, including retries and fallback",
    )
    parser.add_argument("--limit", type=int, help="Preview only the first N rows; default all rows")
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=5,
        help="Minimum spacing between logical calls (0–60)",
    )
    parser.add_argument("--sep", help="One-character delimiter; .tsv defaults to tab, others comma")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--quality-config", type=Path, help="Optional quality settings JSON")
    parser.add_argument(
        "--no-quality", action="store_true", help="Disable additional quality stages"
    )
    parser.add_argument(
        "--near-duplicates", action="store_true", help="Enable bounded additional LLM pair review"
    )
    args = parser.parse_args(argv)
    destination = args.output_dir or Path(".cache/cleaning") / (
        args.input.stem + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    try:
        schema = json.loads(args.schema.read_text(encoding="utf-8")) if args.schema else None
        quality = (
            json.loads(args.quality_config.read_text(encoding="utf-8"))
            if args.quality_config
            else {}
        )
        if not isinstance(quality, dict):
            raise ValueError("Quality configuration must be an object")
        if args.near_duplicates:
            quality["near_duplicates"] = True
        summary = run_pipeline(
            args.input,
            destination,
            schema=schema,
            ground_truth=args.ground_truth,
            target=args.target,
            exclude_columns=args.exclude,
            mode=args.mode,
            operations=tuple(op.strip() for op in args.operations.split(",")),
            batch_size=args.batch_size,
            deterministic={"auto": None, "on": True, "off": False}[args.local_rules],
            missing_policy=args.missing_policy,
            max_rpm=args.max_rpm,
            limit=args.limit,
            delay_seconds=args.delay_seconds,
            sep=args.sep,
            encoding=args.encoding,
            quality=False if args.no_quality else quality,
        )
    except (OSError, ValueError, TypeError, BackendError) as exc:
        print(f"Run failed ({type(exc).__name__}). Existing files were not overwritten.")
        if isinstance(exc, DiscoveryPlanError):
            print(str(exc))
        if isinstance(exc, BackendError):
            if exc.reason_code == "output_limit":
                print(
                    "Model output exceeded the token limit. Inspect the recorded failure; a single row or discovery plan may need a larger LLM_MAX_TOKENS."
                )
            elif exc.reason_code == "invalid_output":
                print(
                    "The model returned invalid or incomplete JSON. See the request finish status in requests.json."
                )
        print(f"If the run started, inspect {destination / 'summary.json'} for the failure record.")
        return 1
    print(
        f"Processed {summary['input']['rows']} rows; final changed cells: {summary['final_changed_cells']}."
    )
    print(f"Accuracy: {summary['accuracy']['status']}. Report: {destination / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
