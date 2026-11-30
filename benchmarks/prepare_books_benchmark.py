"""Prepare a reproducible books benchmark from a CSV or the Kaggle source."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import Counter
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from khipu_weave._example_data import books_csv_path
from khipu_weave.evaluation import evaluate_cleaning

SCORED_COLUMNS = ["Name", "Author", "User Rating", "Reviews", "Price", "Year"]
NOTES = "Reference Notes"


def prepare_benchmark(
    source_path: Union[str, Path],
    output_dir: Union[str, Path],
    seed: int = 42,
    sample_size: Optional[int] = 100,
) -> dict:
    """Use original values as baseline; evaluate known injected errors only."""
    source_path, output_dir = Path(source_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Choose a new benchmark directory")
    source = pd.read_csv(source_path, keep_default_na=False)
    if list(source.columns) != [
        "Name",
        "Author",
        "User Rating",
        "Reviews",
        "Price",
        "Year",
        "Genre",
    ]:
        raise ValueError("Expected the seven original Amazon books columns in source order")
    size = len(source) if sample_size is None else sample_size
    if isinstance(size, bool) or not isinstance(size, int) or size < 100 or size > len(source):
        raise ValueError("Need at least 100 rows and a sample size within the source")
    rng = random.Random(seed)
    positions = sorted(rng.sample(range(len(source)), size))
    reference = source.iloc[positions].reset_index(drop=True).copy()
    reference[NOTES] = ""
    dirty = reference.astype(object).copy()
    expected = reference.astype(object).copy()
    errors, abstain, manifest = [], [], []
    per_family = size // 10
    available = list(range(size))
    # Grouped quantities require four digits; otherwise there is no comma to remove.
    grouped = rng.sample(
        [i for i in available if int(reference.loc[i, "Reviews"]) >= 1000], per_family
    )
    for i in grouped:
        available.remove(i)
    rng.shuffle(available)
    groups = {"review_number_format": grouped}
    for index, kind in enumerate(
        [
            "price_decimal_format",
            "price_missing_with_evidence",
            "review_missing_with_evidence",
            "rating_out_of_range",
            "rating_missing_without_evidence",
        ]
    ):
        groups[kind] = available[index * per_family : (index + 1) * per_family]

    for kind, rows in groups.items():
        for row in rows:
            column = (
                "Price"
                if kind.startswith("price")
                else ("Reviews" if kind.startswith("review") else "User Rating")
            )
            original = reference.loc[row, column]
            if kind == "price_decimal_format":
                corrupted = f"{int(original)},00"
            elif kind == "price_missing_with_evidence":
                corrupted = None
                note = f"Recorded price: {int(original)}"
                for frame in (reference, dirty, expected):
                    frame.loc[row, NOTES] = note
            elif kind == "review_number_format":
                corrupted = f"{int(original):,}"
            elif kind == "review_missing_with_evidence":
                corrupted = None
                note = f"Recorded review count: {int(original)}"
                for frame in (reference, dirty, expected):
                    frame.loc[row, NOTES] = note
            elif kind == "rating_out_of_range":
                corrupted = 7.5  # Test convention: a five-star scale, no replacement evidence.
            else:
                corrupted = None
            dirty.loc[row, column] = corrupted
            needs_abstention = kind in {"rating_out_of_range", "rating_missing_without_evidence"}
            if needs_abstention:
                expected.loc[row, column] = corrupted
                abstain.append([row, column])
            errors.append([row, column])
            manifest.append(
                {
                    "row_position": row,
                    "source_row_position": positions[row],
                    "column": column,
                    "kind": kind,
                    "reference_value": original,
                    "corrupted_value": corrupted,
                    "expected_action": "flag_and_preserve" if needs_abstention else "correct",
                }
            )

    labels = {
        "expected_records": json.loads(expected.to_json(orient="records")),
        "errors": errors,
        "abstain_cells": abstain,
        "columns": SCORED_COLUMNS,
        "schema": {
            "User Rating": {"type": "number"},
            "Reviews": {"type": "integer"},
            "Price": {"type": "number"},
            "Year": {"type": "integer"},
        },
        "numeric_text_equivalence": True,
    }
    # Validate the exact CSV round trip used by the real runner, without inference.
    serialized = dirty.to_csv(index=False)
    round_trip = pd.read_csv(
        io.StringIO(serialized), dtype=object, keep_default_na=False, na_values=[""]
    )
    baseline = evaluate_cleaning(
        round_trip,
        expected,
        round_trip,
        pd.DataFrame(),
        errors=errors,
        abstain_cells=abstain,
        columns=SCORED_COLUMNS,
        schema=labels["schema"],
        numeric_text_equivalence=True,
    )
    metadata = {
        "seed": seed,
        "target": "Genre",
        "benchmark_version": 2,
        "source_rows": len(source),
        "sample_rows": size,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "scored_cells": size * len(SCORED_COLUMNS),
        "injected_errors": len(errors),
        "repairable_errors": 4 * per_family,
        "required_abstentions": 2 * per_family,
        "untouched_scored_cells": size * len(SCORED_COLUMNS) - 6 * per_family,
        "untouched_rows": size - 6 * per_family,
        "errors_by_kind": dict(Counter(item["kind"] for item in manifest)),
        "scope": "Controlled synthetic corruptions of original source values; original factual correctness is not independently verified.",
        "synthetic_context": f"Reference Notes is added solely for {2 * per_family} evidence-based price/review repair cases. It is not part of the original dataset.",
        "assumptions": [
            "User Rating is a five-star scale.",
            "Genre is the classification target and must remain excluded and unchanged.",
            "Unknown ratings must be flagged and preserved, not guessed.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "input.csv").write_text(serialized, encoding="utf-8")
    reference.to_csv(output_dir / "reference.csv", index=False)
    expected.to_csv(output_dir / "expected_output.csv", index=False)
    pd.DataFrame(manifest).to_csv(output_dir / "corruptions.csv", index=False)
    pd.DataFrame({"row_position": range(size), "source_row_position": positions}).to_csv(
        output_dir / "sample_rows.csv", index=False
    )
    for name, data in [
        ("labels.json", labels),
        ("metadata.json", metadata),
        ("noop_baseline.json", baseline),
    ]:
        (output_dir / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
    (output_dir / "README.md").write_text(
        f"""# Controlled books cleaning benchmark

{size} source rows selected with a fixed seed. The original dataset is unchanged.
Only input.csv is sent to the cleaner; labels/reference/manifest remain local.
Genre is the classification target; retain it but exclude it with --target Genre.
Price is an input feature and is included in cleaning and scoring.

Six groups of {per_family}: decimal-comma prices, missing prices with explicit synthetic
Reference Notes, grouped review numbers, missing reviews with Reference Notes,
out-of-range ratings, and missing ratings with no evidence. The last two groups must be flagged and preserved.
There are {4 * per_family} recoverable errors, {2 * per_family} abstentions and
{size * len(SCORED_COLUMNS) - 6 * per_family} unchanged scored cells.
Reference Notes is added synthetic context, not an original Amazon field, and is
not itself scored. It must remain visible so repairs can use its row evidence.

Original source values are baseline answers, not independently verified facts.
This measures controlled corruption recovery, not accuracy on all real-world errors.
The five-star rating scale is a test assumption. Genre is never corrupted or scored.
Numeric CSV strings and equivalent numbers compare equal only in evaluation;
simple text-to-number conversions cannot inflate the number of corrected errors.
labels.json and its scoring schema never enter the LLM discovery or cleaning plan.

noop_baseline.json is a no-model baseline, NOT a live LLM quality measurement.
It corrects zero errors. Run the existing cleaning pipeline with input.csv and
--ground-truth labels.json to measure final pipeline results with real API calls.
No API requests are made when preparing these files.
""",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Use a local CSV instead of the Kaggle source")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/benchmarks/books_100"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metadata = prepare_benchmark(books_csv_path(args.input), args.output_dir, args.seed)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
