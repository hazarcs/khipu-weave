"""Bounded live integration checks; no keys or provider payloads are printed."""

import json
from dataclasses import replace

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.pipeline import Pipeline

from khipu_weave import (
    ChatBackend,
    LLMCategoryNormalizer,
    LLMErrorDetector,
    LLMFormatNormalizer,
    LLMValueRepairer,
)


def main():
    backend = replace(ChatBackend.from_env(), max_retries=0, timeout=45)
    cases = [
        (
            "categories",
            LLMCategoryNormalizer,
            pd.DataFrame({"label": ["ficton", "non fiction", "Fiction"]}),
            {
                "label": {
                    "type": "string",
                    "description": "Book category; normalize equivalent spellings only.",
                    "categories": ["Fiction", "Non-Fiction"],
                    "aliases": {"ficton": "Fiction"},
                }
            },
            {},
            lambda out, cleaner: out["label"].tolist() == ["Fiction", "Non-Fiction", "Fiction"],
        ),
        (
            "formats",
            LLMFormatNormalizer,
            pd.DataFrame({"duration": ["2 hours", "30 minutes"]}),
            {
                "duration": {
                    "type": "integer",
                    "description": "Normalize explicitly stated duration to minutes.",
                    "unit": "minutes",
                    "minimum": 0,
                }
            },
            {},
            lambda out, cleaner: out["duration"].tolist() == [120, 30],
        ),
        (
            "detect",
            LLMErrorDetector,
            pd.DataFrame({"start": ["2026-01-20"], "end": ["2026-01-10"]}),
            {"start": {"type": "datetime"}, "end": {"type": "datetime"}},
            {
                "constraints": [
                    {
                        "name": "chronology",
                        "left": "start",
                        "op": "le",
                        "right": "end",
                        "type": "datetime",
                    }
                ]
            },
            lambda out, cleaner: (
                any(
                    r.row_position == 0 and r.column == "start" and "chronology" in r.reason
                    for r in cleaner.report_.itertuples()
                )
                and out["end"].iloc[0] == "2026-01-10"
            ),
        ),
        (
            "repair",
            LLMValueRepairer,
            pd.DataFrame({"capacity": [None], "description": ["Installed RAM: 8 GB"]}),
            {
                "capacity": {
                    "type": "integer",
                    "description": "Installed RAM in GB, recover only if explicitly stated in description.",
                    "minimum": 0,
                    "unit": "GB",
                    "source_columns": ["description"],
                }
            },
            {},
            lambda out, cleaner: out["capacity"].iloc[0] == 8,
        ),
    ]
    for name, cls, frame, schema, kwargs, check in cases:
        print("START", name, flush=True)
        original = frame.copy(deep=True)
        cleaner = cls(backend=backend, schema=schema, **kwargs)
        result = Pipeline([("clean", cleaner)]).fit_transform(frame)
        assert_frame_equal(original, frame)
        assert result.shape == frame.shape and result.index.equals(frame.index)
        passed = bool(check(result, cleaner))
        print(
            json.dumps(
                {
                    "operation": name,
                    "functional_check": passed,
                    "report_statuses": cleaner.report_["status"].value_counts().to_dict(),
                    "output": result.to_dict(orient="records"),
                }
            ),
            flush=True,
        )
        if not passed:
            print("SYNTHETIC_REPORT", cleaner.report_.to_json(orient="records"), flush=True)
            raise AssertionError(f"{name} did not meet the synthetic fixture expectation")
    print("All four live synthetic checks passed.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAILED", type(exc).__name__, str(exc), flush=True)
        raise SystemExit(1)
