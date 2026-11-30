"""Run all-feature scenarios and produce a dashboard; offline unless --live is given."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scenarios.runner import run_suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use configured API for LLM scenarios")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--max-requests", type=int, default=40, help="Hard cap on HTTP attempts; retries disabled"
    )
    parser.add_argument("--max-rpm", type=int, default=15)
    parser.add_argument("--skip-unit-tests", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or Path(".cache/full-scenario") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    try:
        result = run_suite(
            output,
            live=args.live,
            run_unit_tests=not args.skip_unit_tests,
            max_requests=args.max_requests,
            max_rpm=args.max_rpm,
        )
    except (ValueError, OSError) as exc:
        print(
            f"Scenario setup failed ({type(exc).__name__}); existing results were not overwritten."
        )
        return 1
    for case in result["cases"]:
        print(
            f"{case['id']}: {case['status']}; functional={case['functional_status']}; quality={case['quality_status']}"
        )
    print(f"HTTP attempts: {result['http_attempts']}. Report: {output / 'report.html'}")
    return int(
        bool(
            result["error_cases"]
            or result["functional_failures"]
            or result["unit_tests"]["status"] == "failed"
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
