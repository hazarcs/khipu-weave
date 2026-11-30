"""Explicit live runner; never invoked by the offline test suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from khipu_weave import ChatBackend, LLMDataCleaner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--target", help="Target column: retained in output but never sent to LLM")
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--operations", default="categories,formats,detect,repair")
    parser.add_argument("--mode", choices=["apply", "propose"], default="propose")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=5)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    sources = {args.csv.resolve(), args.schema.resolve()}
    destinations = {args.output.resolve(), args.report.resolve()}
    if sources & destinations or len(destinations) != 2:
        parser.error("Output/report paths must be distinct from each other and source files")
    if args.output.exists() or args.report.exists():
        parser.error("Output/report already exists; choose new paths")
    data = pd.read_csv(args.csv, nrows=args.limit)
    if args.target and args.target not in data:
        parser.error("Target column is absent")
    with args.schema.open(encoding="utf-8") as handle:
        schema = json.load(handle)
    excluded = list(dict.fromkeys(args.exclude + ([args.target] if args.target else [])))
    cleaner = LLMDataCleaner(
        backend=ChatBackend.from_env(),
        schema=schema,
        operations=tuple(args.operations.split(",")),
        exclude_columns=excluded,
        mode=args.mode,
        batch_size=args.batch_size,
    )
    # This runner previews cleaning only; it is not a train/test evaluation.
    result = cleaner.fit_transform(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    cleaner.report_.to_csv(args.report, index=False)
    print(f"Processed {len(result)} rows; findings: {len(cleaner.report_)}")
    print(f"Data: {args.output}; report: {args.report}")


if __name__ == "__main__":
    main()
