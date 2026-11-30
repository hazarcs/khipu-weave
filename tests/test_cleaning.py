import json
import unittest
from numbers import Integral

import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from khipu_weave import (
    LLMCategoryNormalizer,
    LLMDataCleaner,
    LLMErrorDetector,
    LLMFormatNormalizer,
    LLMValueRepairer,
)


class ScriptedBackend:
    """Replace only external inference; exercise actual cleaning/validation."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, *, system, payload):
        self.requests.append(json.loads(json.dumps(payload)))
        if not self.responses:
            raise AssertionError("Unexpected inference request")
        return self.responses.pop(0)


def change(row, column, value, source_column, source_value):
    return {
        "row": row,
        "column": column,
        "value": value,
        "reason": "Supported normalization",
        "evidence": [{"column": source_column, "value": source_value}],
    }


class CleaningTests(unittest.TestCase):
    def test_omitted_invalid_values_are_reported_instead_of_silently_accepted(self):
        frame = pd.DataFrame({"duration": ["2 hours", "30 minutes"]})
        cleaner = LLMFormatNormalizer(
            backend=ScriptedBackend(
                [
                    {
                        "changes": [change(0, "duration", 120, "duration", "2 hours")],
                        "issues": [],
                    }
                ]
            ),
            schema={"duration": {"type": "integer", "unit": "minutes"}},
        )
        result = cleaner.fit_transform(frame)
        self.assertEqual(result["duration"].tolist(), [120, "30 minutes"])
        remaining = cleaner.report_[cleaner.report_["row_position"] == 1]
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining.iloc[0]["status"], "unresolved")

    def test_category_mapping_fits_training_only_and_preserves_unseen_values(self):
        backend = ScriptedBackend(
            [{"changes": [change(0, "kind", "Fiction", "kind", "ficton")], "issues": []}]
        )
        cleaner = LLMCategoryNormalizer(
            backend=backend,
            schema={
                "kind": {
                    "type": "string",
                    "categories": ["Fiction", "Non-Fiction"],
                    "aliases": {"ficton": "Fiction"},
                }
            },
        )
        train = pd.DataFrame({"kind": ["ficton", "Fiction"], "id": [2, 3]})
        cleaner.fit(train, pd.Series([100, 999]))
        before = json.dumps(cleaner.category_mappings_, sort_keys=True)
        result = cleaner.transform(pd.DataFrame({"kind": ["ficton", "new"], "id": [4, 5]}))
        self.assertEqual(result["kind"].tolist(), ["Fiction", "new"])
        self.assertEqual(before, json.dumps(cleaner.category_mappings_, sort_keys=True))
        self.assertNotIn("999", json.dumps(backend.requests))
        self.assertEqual(len(backend.requests), 1)
        self.assertIn("unresolved", cleaner.report_["status"].tolist())

    def test_repair_preserves_index_input_and_excluded_columns(self):
        frame = pd.DataFrame(
            {"capacity": [None], "description": ["8 GB"], "secret": ["never send this"]}, index=[42]
        )
        original = frame.copy(deep=True)
        backend = ScriptedBackend(
            [{"changes": [change(0, "capacity", 8, "description", "8 GB")], "issues": []}]
        )
        cleaner = LLMValueRepairer(
            backend=backend,
            schema={
                "capacity": {
                    "type": "integer",
                    "minimum": 0,
                    "unit": "GB",
                    "source_columns": ["description"],
                }
            },
            exclude_columns=["secret"],
        )
        result = cleaner.fit_transform(frame)
        self.assertEqual(result.loc[42, "capacity"], 8)
        self.assertEqual(result.index.tolist(), [42])
        assert_frame_equal(frame, original)
        self.assertNotIn("never send this", json.dumps(backend.requests))
        self.assertEqual(cleaner.report_.iloc[0]["status"], "applied")

    def test_detect_and_propose_do_not_modify_values(self):
        issue = {"row": 0, "column": "amount", "reason": "Negative amount"}
        frame = pd.DataFrame({"amount": [-3]})
        detector = LLMErrorDetector(
            backend=ScriptedBackend([{"changes": [], "issues": [issue]}]),
            schema={"amount": {"type": "number"}},
        )
        assert_frame_equal(detector.fit_transform(frame), frame)
        self.assertEqual(detector.report_.iloc[0]["status"], "flagged")
        proposer = LLMFormatNormalizer(
            backend=ScriptedBackend(
                [{"changes": [change(0, "amount", 3, "amount", "3")], "issues": []}]
            ),
            schema={"amount": {"type": "number"}},
            mode="propose",
        )
        proposal_frame = pd.DataFrame({"amount": ["3"]})
        assert_frame_equal(proposer.fit_transform(proposal_frame), proposal_frame)
        self.assertEqual(proposer.report_.iloc[0]["status"], "proposed")

    def test_invalid_or_unsupported_repairs_are_rejected(self):
        for proposal in [
            change(0, "amount", -1, "source", 5),
            change(0, "amount", 5, "source", 999),
            {**change(0, "amount", 5, "source", 5), "evidence": []},
            change(0, "source", 5, "source", 5),
            change(3, "amount", 5, "source", 5),
            change(0, "amount", True, "source", 5),
        ]:
            with self.subTest(proposal=proposal):
                frame = pd.DataFrame({"amount": [None], "source": [5]})
                cleaner = LLMValueRepairer(
                    backend=ScriptedBackend([{"changes": [proposal], "issues": []}]),
                    schema={"amount": {"type": "integer", "minimum": 0}},
                )
                assert_frame_equal(cleaner.fit_transform(frame), frame)
                self.assertEqual(cleaner.report_.iloc[0]["status"], "rejected")

    def test_conflicting_proposals_do_not_apply(self):
        frame = pd.DataFrame({"value": ["5"], "source": [5]})
        cleaner = LLMValueRepairer(
            backend=ScriptedBackend(
                [
                    {
                        "changes": [
                            change(0, "value", 5, "source", 5),
                            change(0, "value", 6, "source", 5),
                        ],
                        "issues": [],
                    }
                ]
            ),
            schema={"value": {"type": "integer"}},
        )
        assert_frame_equal(cleaner.fit_transform(frame), frame)

    def test_formats_batches_and_pipeline(self):
        backend = ScriptedBackend(
            [
                {"changes": [change(0, "ram", 8, "ram", "8GB")], "issues": []},
                {"changes": [change(0, "ram", 16, "ram", "16 GB")], "issues": []},
            ]
        )
        cleaner = LLMFormatNormalizer(
            backend=backend, schema={"ram": {"type": "integer", "unit": "GB"}}, batch_size=1
        )
        pipeline = Pipeline([("clean", cleaner)])
        result = pipeline.fit_transform(pd.DataFrame({"ram": ["8GB", "16 GB"]}))
        self.assertEqual(result["ram"].tolist(), [8, 16])
        self.assertEqual(cleaner.report_["row_position"].tolist(), [0, 1])
        self.assertEqual(clone(cleaner).get_params()["batch_size"], 1)

    def test_errors_do_not_silently_disappear(self):
        frame = pd.DataFrame({"x": ["bad"]})
        for response in [{}, {"changes": "oops", "issues": []}]:
            cleaner = LLMDataCleaner(
                backend=ScriptedBackend([response]),
                schema={"x": {"type": "string"}},
                operations=("detect",),
            )
            with self.assertRaises(ValueError):
                cleaner.fit_transform(frame)

    def test_schema_fit_checks_and_empty_input(self):
        cleaner = LLMErrorDetector(backend=ScriptedBackend([]), schema={"x": {"type": "string"}})
        with self.assertRaises(NotFittedError):
            cleaner.transform(pd.DataFrame({"x": [1]}))
        cleaner.fit(pd.DataFrame({"x": [1]}))
        with self.assertRaises(ValueError):
            cleaner.transform(pd.DataFrame({"other": [1]}))
        self.assertTrue(cleaner.transform(pd.DataFrame({"x": []})).empty)
        with self.assertRaises(ValueError):
            LLMErrorDetector(schema={"x": {"type": "typo"}}).fit(pd.DataFrame({"x": [1]}))

    def test_cache_avoids_repeated_inference_and_report_does_not_accumulate(self):
        frame = pd.DataFrame({"x": ["bad"]})
        cleaner = LLMErrorDetector(
            backend=ScriptedBackend(
                [{"changes": [], "issues": [{"row": 0, "column": "x", "reason": "Check value"}]}]
            ),
            schema={"x": {"type": "string"}},
        ).fit(frame)
        first = cleaner.transform(frame)
        second = cleaner.transform(frame)
        assert_frame_equal(first, second)
        self.assertEqual(len(cleaner.report_), 1)

    def test_bad_types_and_structured_evidence_cannot_mutate_data(self):
        for proposal in [
            change(0, "x", [1, 2], "x", "text"),
            change(0, "x", "value", "x", [1, 2]),
            change(0, ["x"], "value", "x", "text"),
            change(True, "x", "value", "x", "text"),
        ]:
            frame = pd.DataFrame({"x": ["text"]})
            cleaner = LLMValueRepairer(
                backend=ScriptedBackend([{"changes": [proposal], "issues": []}]),
                schema={"x": {"type": "string"}},
            )
            assert_frame_equal(cleaner.fit_transform(frame), frame)
            self.assertEqual(cleaner.report_.iloc[0]["status"], "rejected")

    def test_date_schema_rejects_impossible_calendar_dates(self):
        frame = pd.DataFrame({"date": ["Feb 30"]})
        cleaner = LLMFormatNormalizer(
            backend=ScriptedBackend(
                [{"changes": [change(0, "date", "2026-02-30", "date", "Feb 30")], "issues": []}]
            ),
            schema={"date": {"type": "datetime"}},
        )
        assert_frame_equal(cleaner.fit_transform(frame), frame)
        self.assertEqual(cleaner.report_.iloc[0]["status"], "rejected")

    def test_numeric_row_does_not_coerce_original_evidence_types(self):
        frame = pd.DataFrame({"count": [2], "measurement": [1.5]})
        cleaner = LLMValueRepairer(
            backend=ScriptedBackend(
                [{"changes": [change(0, "count", 3, "measurement", 1.5)], "issues": []}]
            ),
            schema={"count": {"type": "integer"}},
        )
        cleaner.fit_transform(frame)
        self.assertIsInstance(cleaner.report_.iloc[0]["original"], Integral)

    def test_combined_operations_use_cleaned_context_and_preserve_duplicate_indices(self):
        frame = pd.DataFrame({"kind": ["ficton", "Fiction"], "ram": ["8GB", "16 GB"]}, index=[7, 7])
        backend = ScriptedBackend(
            [
                {"changes": [change(0, "kind", "Fiction", "kind", "ficton")], "issues": []},
                {
                    "changes": [
                        change(0, "ram", 8, "ram", "8GB"),
                        change(1, "ram", 16, "ram", "16 GB"),
                    ],
                    "issues": [],
                },
                {"changes": [], "issues": []},
                {"changes": [], "issues": []},
            ]
        )
        cleaner = LLMDataCleaner(
            backend=backend,
            schema={
                "kind": {
                    "type": "string",
                    "categories": ["Fiction", "Non-Fiction"],
                    "aliases": {"ficton": "Fiction"},
                },
                "ram": {"type": "integer", "unit": "GB"},
            },
        )
        result = cleaner.fit_transform(frame)
        self.assertEqual(result["kind"].tolist(), ["Fiction", "Fiction"])
        self.assertEqual(result["ram"].tolist(), [8, 16])
        self.assertEqual(result.index.tolist(), [7, 7])
        self.assertEqual(backend.requests[2]["records"][0], {"kind": "Fiction", "ram": 8})
        self.assertEqual(cleaner.get_feature_names_out().tolist(), ["kind", "ram"])

    def test_numeric_conversion_preserves_large_integers(self):
        for kind, large in [("number", 9007199254740993), ("integer", 2**63)]:
            with self.subTest(kind=kind):
                frame = pd.DataFrame({"value": pd.Series([large, "2"], dtype=object)})
                cleaner = LLMFormatNormalizer(
                    backend=ScriptedBackend(
                        [{"changes": [change(1, "value", 2, "value", "2")], "issues": []}]
                    ),
                    schema={"value": {"type": kind}},
                )
                result = cleaner.fit_transform(frame)
                self.assertEqual(int(result.iloc[0]["value"]), large)
                self.assertEqual(result.iloc[1]["value"], 2)

    def test_failed_transform_preserves_previous_successful_report(self):
        frame = pd.DataFrame({"x": ["bad"]})
        backend = ScriptedBackend(
            [
                {"changes": [], "issues": [{"row": 0, "column": "x", "reason": "Check"}]},
                {},
            ]
        )
        cleaner = LLMErrorDetector(backend=backend, schema={"x": {"type": "string"}}, cache=False)
        cleaner.fit_transform(frame)
        report = cleaner.report_.copy(deep=True)
        with self.assertRaises(ValueError):
            cleaner.transform(frame)
        assert_frame_equal(cleaner.report_, report)


if __name__ == "__main__":
    unittest.main()
