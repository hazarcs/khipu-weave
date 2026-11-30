"""Score a small synthetic benchmark, offline by default.

Offline invocation is a no-op baseline and fixture/evaluator check, never model
validation. ``--live`` explicitly loads environment configuration and makes
bounded provider calls with no automatic retries. Labels stay local to scoring.

Examples (from the repository root):
    .venv/bin/python benchmarks/benchmark_cleaning.py --max-cases 9
    .venv/bin/python benchmarks/benchmark_cleaning.py --live --max-cases 4
    .venv/bin/python benchmarks/benchmark_cleaning.py --live --domain books \
        --operations formats --repeats 2 --output

The optional bare --output writes .cache/cleaning-benchmark.json. Existing files
are never overwritten; select a new path for another run. No credentials or full
prompts are written to results. Saved reports include scored outputs and bounded
findings for audit. This is illustrative validation on 36 handcrafted
cells, not a measured result on actual book/laptop datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

# Permit direct execution from an uninstalled source checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khipu_weave.evaluation import aggregate_evaluations, evaluate_cleaning

FIXTURES = Path(__file__).with_name("cleaning_benchmark.json")
OPERATIONS = ("categories", "formats", "detect", "repair")


def case_frames(case: dict) -> tuple:
    """Build frames without inferring float dtypes for missing integer labels."""
    source = pd.DataFrame(case["source"], index=case.get("index"), dtype=object)
    expected = pd.DataFrame(case["expected"], index=case.get("index"), dtype=object)
    errors = {tuple(cell) for cell in case["errors"]}
    abstain = {tuple(cell) for cell in case.get("abstain_cells", [])}
    return source, expected, errors, abstain


def load_fixtures(path: Path = FIXTURES) -> list:
    """Validate explicit ground truth without importing a provider or loading .env."""
    document = json.loads(Path(path).read_text())
    if document.get("format_version") != 1 or not isinstance(document.get("cases"), list):
        raise ValueError("Expected benchmark format_version 1 and a cases array")
    cases, identifiers = document["cases"], set()
    for case in cases:
        if case["id"] in identifiers or case["operation"] not in OPERATIONS:
            raise ValueError("Fixture IDs must be unique and operations supported")
        identifiers.add(case["id"])
        source, expected, errors, abstain = case_frames(case)
        evaluate_cleaning(
            source,
            expected,
            source.copy(),
            pd.DataFrame(),
            errors=errors,
            abstain_cells=abstain,
            columns=list(case["schema"]),
            schema=case["schema"],
        )
        if any(column not in source for column in case.get("exclude_columns", [])):
            raise ValueError("Excluded fixture columns must exist")
        if set(case.get("exclude_columns", [])) & set(case["schema"]):
            raise ValueError("Excluded columns cannot be editable")
    return cases


class _CountedBackend:
    def __init__(self, backend):
        self.backend = backend
        self.requests = 0

    def complete(self, *, system: str, payload: dict) -> dict:
        self.requests += 1
        return self.backend.complete(system=system, payload=payload)


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return result


def _signature(actual: pd.DataFrame, report: pd.DataFrame, columns: list) -> tuple:
    # Internal repeat comparison only; cell contents are never included in results.
    fields = [c for c in ("row_position", "column", "status", "proposed") if c in report]
    report_records = report[fields].to_dict("records") if fields else []
    return (
        actual[columns].to_json(orient="split", date_format="iso"),
        json.dumps(report_records, sort_keys=True, default=str),
    )


def _group(runs: list, field: str) -> dict:
    grouped = defaultdict(list)
    for run in runs:
        if "evaluation" in run:
            grouped[run[field]].append(run["evaluation"])
    return {name: aggregate_evaluations(results) for name, results in grouped.items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Explicitly enable paid/network inference"
    )
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--domain", nargs="+", help="Restrict to fixture domains")
    parser.add_argument("--operations", nargs="+", help="Operations, separated by spaces or commas")
    parser.add_argument(
        "--max-cases",
        type=_positive,
        default=4,
        help="Maximum fixtures per repeat (default 4; all methods represented)",
    )
    parser.add_argument("--repeats", type=_positive, default=1)
    parser.add_argument("--timeout", type=_positive, default=45, help="Seconds per live request")
    parser.add_argument("--max-tokens", type=_positive, default=4096)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0,
        help="Live-only delay between fixtures, from 0 to 60 seconds",
    )
    parser.add_argument(
        "--output",
        type=Path,
        nargs="?",
        const=Path(".cache/cleaning-benchmark.json"),
        help="Optionally write JSON, refusing to overwrite an existing file",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.delay_seconds <= 60:
        parser.error("--delay-seconds must be between 0 and 60")
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new output path")
    try:
        cases = load_fixtures(args.fixtures)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(f"Invalid fixtures ({type(exc).__name__})")
    domains = {case["domain"] for case in cases}
    if args.domain and set(args.domain) - domains:
        parser.error("Unknown domain")
    operations = {op for item in (args.operations or OPERATIONS) for op in item.split(",")}
    if operations - set(OPERATIONS):
        parser.error("Unknown operation")
    cases = [
        case
        for case in cases
        if case["operation"] in operations and (not args.domain or case["domain"] in args.domain)
    ][: args.max_cases]
    if not cases:
        parser.error("No fixtures match the requested filters")

    backend = None
    if args.live:
        from khipu_weave import ChatBackend

        # Environment/.env access is confined to this explicitly enabled branch.
        backend = replace(
            ChatBackend.from_env(), timeout=args.timeout, max_retries=0, max_tokens=args.max_tokens
        )
    runs, signatures, stopped_reason = [], defaultdict(list), None
    for repeat in range(1, args.repeats + 1):
        for case in cases:
            if args.live and runs and args.delay_seconds:
                time.sleep(args.delay_seconds)
            source, expected, errors, abstain = case_frames(case)
            columns = list(case["schema"])
            record = {
                "case": case["id"],
                "domain": case["domain"],
                "operation": case["operation"],
                "repeat": repeat,
                "requests": 0,
            }
            counted = _CountedBackend(backend) if args.live else None
            try:
                if args.live:
                    from khipu_weave import LLMDataCleaner

                    cleaner = LLMDataCleaner(
                        backend=counted,
                        schema=case["schema"],
                        operations=(case["operation"],),
                        constraints=case.get("constraints"),
                        exclude_columns=case.get("exclude_columns"),
                        batch_size=len(source),
                        cache=False,
                    )
                    # Only input records/config enter inference; expected/errors never do.
                    actual = cleaner.fit_transform(source)
                    report = cleaner.report_
                else:
                    actual, report = source.copy(deep=True), pd.DataFrame()
                record["evaluation"] = evaluate_cleaning(
                    source,
                    expected,
                    actual,
                    report,
                    errors=errors,
                    abstain_cells=abstain,
                    columns=columns,
                    schema=case["schema"],
                )
                signatures[case["id"]].append(_signature(actual, report, columns))
                if args.output:
                    record["scored_columns"] = columns
                    record["cleaned_records"] = json.loads(
                        actual[columns].to_json(orient="records", date_format="iso")
                    )
                    # Audit only selected cells, with no raw prompts, contextual
                    # records, excluded targets, evidence text or credentials.
                    fields = [
                        field
                        for field in ("row_position", "column", "status", "proposed", "reason")
                        if field in report
                    ]
                    selected = (
                        report.loc[report["column"].isin(columns), fields]
                        if "column" in report
                        else pd.DataFrame()
                    )
                    findings = json.loads(selected.head(200).to_json(orient="records"))
                    for finding in findings:
                        if isinstance(finding.get("reason"), str):
                            finding["reason"] = finding["reason"][:240]
                    record["findings"] = findings
                    record["omitted_findings"] = max(0, len(selected) - len(findings))
            except (ValueError, TypeError, RuntimeError) as exc:
                # Provider exception messages are intentionally not logged: configuration
                # and arbitrary third-party exceptions may include sensitive content.
                record["error_type"] = type(exc).__name__
                if "HTTP 429" in str(exc):
                    stopped_reason = "provider_rate_limit"
            finally:
                record["requests"] = counted.requests if counted else 0
            runs.append(record)
            if stopped_reason:
                break
        if stopped_reason:
            break
    scored = [run["evaluation"] for run in runs if "evaluation" in run]
    by_pair = defaultdict(list)
    for run in runs:
        if "evaluation" in run:
            by_pair[f"{run['domain']}/{run['operation']}"].append(run["evaluation"])
    result = {
        "mode": "live_model_validation" if args.live else "offline_no_op_baseline",
        "model_validation": bool(args.live),
        "backend": (
            {
                "model": backend.model,
                "timeout_seconds": backend.timeout,
                "max_retries": backend.max_retries,
                "max_tokens": backend.max_tokens,
                "temperature": backend.temperature,
                "json_mode": backend.json_mode,
            }
            if backend is not None
            else None
        ),
        "provenance": "Handcrafted synthetic illustrative fixtures; not verified actual datasets.",
        "scope": "Each fixture runs one operation; only editable schema cells enter denominators.",
        "planned_runs": len(cases) * args.repeats,
        "attempted_runs": len(runs),
        "successful_runs": len(scored),
        "failed_runs": len(runs) - len(scored),
        "requests": sum(run["requests"] for run in runs),
        "stopped_reason": stopped_reason,
        "runs": runs,
        "aggregate": aggregate_evaluations(scored),
        "by_domain": _group(runs, "domain"),
        "by_operation": _group(runs, "operation"),
        "by_domain_operation": {
            key: aggregate_evaluations(values) for key, values in by_pair.items()
        },
        "consistency": [
            {
                "case": case["id"],
                "completed_repeats": len(signatures[case["id"]]),
                "identical_outputs_and_findings": (
                    len(set(signatures[case["id"]])) == 1
                    if len(signatures[case["id"]]) > 1
                    else None
                ),
            }
            for case in cases
        ],
    }
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.output.open("x") as destination:
                destination.write(output)
        except FileExistsError:
            parser.error("Output already exists; choose a new output path")
    print(output, end="")
    return 1 if result["failed_runs"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
