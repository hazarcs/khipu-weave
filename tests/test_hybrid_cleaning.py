import copy

import pandas as pd
import pytest
from sklearn.base import clone

from khipu_weave import LLMDataCleaner, LLMErrorDetector, LLMFormatNormalizer, LLMValueRepairer


class Planner:
    def __init__(self, schema, reviewed=None):
        self.schema = schema
        self.reviewed = reviewed
        self.calls = []

    def complete(self, *, system, payload):
        self.calls.append(copy.deepcopy(payload))
        if payload["operation"] == "discover":
            if payload.get("stage") == "review":
                return {
                    "decisions": [
                        {
                            "column": column,
                            "decimal": spec.get("decimal"),
                            "thousands": spec.get("thousands"),
                            "numeric_formats": spec.get("numeric_formats", []),
                            "source_columns": spec.get("source_columns", []),
                            "reason": "Training evidence",
                        }
                        for column, spec in self.reviewed.items()
                        if column in {focus["column"] for focus in payload["review_focus"]}
                    ]
                }
            spec = self.schema
            return {"schema": copy.deepcopy(spec), "constraints": [], "reason": "Training evidence"}
        return {"changes": [], "issues": []}


def test_numeric_separator_omission_gets_one_review_then_python_conversion():
    backend = Planner(
        {"quantity": {"type": "integer"}}, {"quantity": {"type": "integer", "thousands": ","}}
    )
    cleaner = LLMFormatNormalizer(backend=backend)
    result = cleaner.fit_transform(pd.DataFrame({"quantity": ["1,234", "56"]}))
    assert result.quantity.tolist() == [1234, 56]
    assert [c["operation"] for c in backend.calls] == ["discover", "discover"]
    assert backend.calls[1]["stage"] == "review"
    assert cleaner.report_.engine.eq("python").all()
    assert cleaner.report_.verification.eq("verified").all()


def test_inferred_source_is_reviewed_and_missing_value_recovered_without_model_proposal():
    initial = {"capacity": {"type": "integer", "unit": "GB", "nullable": True}}
    reviewed = {"capacity": {**initial["capacity"], "source_columns": ["details"]}}
    backend = Planner(initial, reviewed)
    cleaner = LLMValueRepairer(backend=backend)
    result = cleaner.fit_transform(
        pd.DataFrame({"capacity": [None], "details": ["Capacity: 8 GB"]})
    )
    assert result.capacity.iloc[0] == 8
    assert cleaner.report_.iloc[0].engine == "python"
    assert cleaner.report_.iloc[0].verification == "inferred"
    assert len(backend.calls) == 2


def test_ambiguous_unconfigured_separator_is_preserved_and_reviews_are_bounded():
    backend = Planner({"amount": {"type": "number"}}, {"amount": {"type": "number"}})
    cleaner = LLMFormatNormalizer(backend=backend)
    result = cleaner.fit_transform(pd.DataFrame({"amount": ["1,234"]}))
    assert result.amount.iloc[0] == "1,234"
    assert sum(c["operation"] == "discover" for c in backend.calls) == 2
    assert (
        "review_required" in cleaner.report_.status.tolist()
        or "unresolved" in cleaner.report_.status.tolist()
    )


def test_missing_nullable_value_is_reported_without_imputation():
    cleaner = LLMErrorDetector(
        backend=Planner({}), schema={"x": {"type": "number", "nullable": True}}
    )
    result = cleaner.fit_transform(pd.DataFrame({"x": [None]}))
    assert pd.isna(result.x.iloc[0])
    assert any(
        r.operation == "missing" and r.status == "flagged" for r in cleaner.report_.itertuples()
    )


def test_missingness_can_be_ignored_globally_or_per_column():
    frame = pd.DataFrame({"x": [None], "comment": [None]})
    cleaner = LLMErrorDetector(
        backend=Planner({}),
        missing_policy="ignore",
        schema={"x": {"type": "number", "missing_policy": "report"}, "comment": {"type": "string"}},
    )
    cleaner.fit_transform(frame)
    assert cleaner.report_.column.tolist() == ["x"]
    assert clone(cleaner).missing_policy == "ignore"


def test_local_propose_mode_does_not_edit_input_or_make_format_requests():
    backend = Planner({"duration": {"type": "integer", "unit": "minutes"}})
    cleaner = LLMFormatNormalizer(backend=backend, mode="propose")
    frame = pd.DataFrame({"duration": ["2 hours"]})
    pd.testing.assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0].proposed == 120
    assert cleaner.report_.iloc[0].status == "proposed"
    assert len(backend.calls) == 1


def test_explicit_local_execution_retains_row_constraints_and_checks_sources():
    schema = {
        "low": {"type": "integer", "unit": "minutes"},
        "high": {"type": "integer", "unit": "minutes"},
    }
    cleaner = LLMFormatNormalizer(
        backend=Planner({}),
        schema=schema,
        deterministic=True,
        constraints=[{"name": "order", "left": "low", "op": "le", "right": "high"}],
    )
    output = cleaner.fit_transform(pd.DataFrame({"low": ["1 hour"], "high": ["2 hours"]}))
    assert output.iloc[0].tolist() == [60, 120]
    assert cleaner.report_.status.eq("applied").all()


def test_hidden_columns_and_y_never_enter_plan_review():
    backend = Planner(
        {"mass": {"type": "integer"}}, {"mass": {"type": "integer", "thousands": ","}}
    )
    cleaner = LLMFormatNormalizer(backend=backend, exclude_columns=["private"])
    cleaner.fit(pd.DataFrame({"mass": ["2,000"], "private": ["HIDDEN"]}), y=["ANSWER"])
    assert "HIDDEN" not in str(backend.calls)
    assert "ANSWER" not in str(backend.calls)


@pytest.mark.parametrize("option", [42, "sometimes"])
def test_invalid_missing_policy_is_rejected(option):
    with pytest.raises(ValueError):
        LLMDataCleaner(missing_policy=option).fit(pd.DataFrame({"x": [1]}))


def test_separator_review_catches_missing_grouping_even_with_explicit_decimal():
    backend = Planner(
        {"n": {"type": "integer", "decimal": "."}},
        {"n": {"type": "integer", "decimal": ".", "thousands": ","}},
    )
    result = LLMFormatNormalizer(backend=backend).fit_transform(pd.DataFrame({"n": ["3,456"]}))
    assert result.n.iloc[0] == 3456


def test_rare_separator_after_first_twenty_uniques_is_profiled():
    backend = Planner({"n": {"type": "integer"}}, {"n": {"type": "integer", "thousands": ","}})
    frame = pd.DataFrame({"n": [str(i) for i in range(30)] + ["2,345"]})
    cleaner = LLMFormatNormalizer(backend=backend)
    result = cleaner.fit_transform(frame)
    assert result.n.iloc[-1] == 2345
    assert backend.calls[0]["columns"]["n"]["format_observations"]["comma_grouped_examples"] == [
        "2,345"
    ]


def test_conflicting_authorized_sources_are_not_locally_applied():
    cleaner = LLMValueRepairer(
        backend=Planner({}),
        deterministic=True,
        schema={"capacity": {"type": "integer", "unit": "GB", "source_columns": ["a", "b"]}},
    )
    result = cleaner.fit_transform(
        pd.DataFrame({"capacity": [None], "a": ["8 GB"], "b": ["16 GB"]})
    )
    assert pd.isna(result.capacity.iloc[0])
    assert "applied" not in cleaner.report_.status.tolist()


def test_failed_local_row_transaction_never_leaves_invalid_partial_edits():
    cleaner = LLMFormatNormalizer(
        backend=Planner({}),
        deterministic=True,
        schema={"low": {"type": "integer"}, "high": {"type": "integer"}},
        constraints=[{"name": "order", "left": "low", "op": "le", "right": "high"}],
    )
    frame = pd.DataFrame({"low": ["20"], "high": ["10"]})
    pd.testing.assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert "applied" not in cleaner.report_.status.tolist()


def test_valid_iso_date_keeps_its_original_representation():
    cleaner = LLMFormatNormalizer(
        backend=Planner({}), schema={"date": {"type": "datetime"}}, deterministic=True
    )
    frame = pd.DataFrame({"date": ["2026-11-01"]})
    pd.testing.assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.empty


def test_transform_never_reviews_plan_or_changes_its_rules():
    backend = Planner({"n": {"type": "integer", "thousands": ","}})
    cleaner = LLMFormatNormalizer(backend=backend).fit(pd.DataFrame({"n": ["1,234"]}))
    before = copy.deepcopy(cleaner.cleaning_plan_)
    assert cleaner.transform(pd.DataFrame({"n": ["5,678"]})).n.iloc[0] == 5678
    assert cleaner.cleaning_plan_ == before
    assert len(backend.calls) == 1


def test_full_pipeline_uses_inferred_rules_without_any_model_change_proposals():
    initial = {
        "quantity": {"type": "integer"},
        "label": {"type": "string", "categories": ["green", "blue"], "aliases": {"grren": "green"}},
        "score": {"type": "number", "nullable": True, "maximum": 5},
    }
    reviewed = copy.deepcopy(initial)
    reviewed["quantity"].update(thousands=",", source_columns=["details"])
    backend = Planner(initial, reviewed)
    cleaner = LLMDataCleaner(backend=backend)
    frame = pd.DataFrame(
        {
            "quantity": ["1,200", None, "300", "400"],
            "label": ["grren", "green", "blue", "blue"],
            "score": ["4.5", None, "7.5", "4.0"],
            "details": [None, "Quantity: 200", None, None],
        }
    )
    original = frame.copy(deep=True)
    result = cleaner.fit_transform(frame)
    assert result.quantity.tolist() == [1200, 200, 300, 400]
    assert result.label.tolist() == ["green", "green", "blue", "blue"]
    assert pd.isna(result.score.iloc[1])
    assert result.score.iloc[2] == "7.5"
    pd.testing.assert_frame_equal(frame, original)
    assert any(
        r.row_position == 1 and r.column == "score" and r.operation == "missing"
        for r in cleaner.report_.itertuples()
    )
    assert cleaner.report_.query('status == "applied"').engine.eq("python").all()
    assert not any(c["operation"] == "categories" for c in backend.calls)


def test_inferred_empty_grouping_separator_means_no_grouping():
    cleaner = LLMFormatNormalizer(backend=Planner({"n": {"type": "number", "thousands": ""}}))
    result = cleaner.fit_transform(pd.DataFrame({"n": ["4.5"]}))
    assert result.n.iloc[0] == 4.5
    assert "thousands" not in cleaner.schema_["n"]


@pytest.mark.parametrize("fault", ["unknown_column", "missing_decision", "missing_field"])
def test_plan_review_cannot_silently_omit_or_redirect_decisions(fault):
    class BadReview(Planner):
        def complete(self, *, system, payload):
            response = super().complete(system=system, payload=payload)
            if payload.get("stage") == "review":
                if fault == "unknown_column":
                    response["decisions"][0]["column"] = "unknown"
                elif fault == "missing_decision":
                    response["decisions"] = []
                else:
                    response["decisions"][0].pop("thousands")
            return response

    backend = BadReview({"n": {"type": "integer"}}, {"n": {"type": "integer", "thousands": ","}})
    frame = pd.DataFrame({"n": ["1,234"]})
    original = frame.copy(deep=True)
    with pytest.raises(ValueError):
        LLMFormatNormalizer(backend=backend).fit(frame)
    pd.testing.assert_frame_equal(frame, original)
