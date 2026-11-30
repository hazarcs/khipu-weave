import copy

import pandas as pd
import pytest

from khipu_weave import LLMDataCleaner, LLMFormatNormalizer
from khipu_weave.verification import validate_verification_spec, verify_change

MIXED = [{"decimal": "."}, {"decimal": ","}]


@pytest.mark.parametrize("original", ["15.6", "15,6", "15.6 in", "15,6 in"])
def test_declared_mixed_formats_verify_the_same_quantity(original):
    spec = {"type": "number", "unit": "in", "decimal": ",", "numeric_formats": MIXED}
    supported, _ = verify_change(original, 15.6, spec, {}, [], "formats")
    assert supported is True


@pytest.mark.parametrize("proposed", [1234, 1.234])
def test_disagreeing_accepted_numeric_interpretations_are_not_auto_applied(proposed):
    spec = {
        "type": "number",
        "thousands": ",",
        "numeric_formats": [{"decimal": ","}],
    }
    supported, _ = verify_change("1,234", proposed, spec, {}, [], "formats")
    assert supported is None


def test_source_evidence_can_use_another_declared_decimal_format():
    note = "Recorded measurement in inches: 15.6"
    spec = {
        "type": "number",
        "unit": "in",
        "decimal": ",",
        "numeric_formats": MIXED,
        "source_columns": ["notes"],
    }
    supported, _ = verify_change(
        None, 15.6, spec, {"notes": note}, [{"column": "notes", "value": note}], "repair"
    )
    assert supported is True


def test_conflicting_sources_still_block_repairs_with_mixed_formats():
    spec = {"type": "number", "numeric_formats": MIXED, "source_columns": ["a", "b"]}
    row = {"a": "Measurement: 2.5", "b": "Measurement: 3,5"}
    supported, _ = verify_change(
        None,
        2.5,
        spec,
        row,
        [{"column": column, "value": value} for column, value in row.items()],
        "repair",
    )
    assert supported is None


@pytest.mark.parametrize(
    "formats",
    [
        None,
        "auto",
        [],
        [{}],
        [{"decimal": ":"}],
        [{"decimal": ".", "thousands": "."}],
        [{"decimal": ".", "code": "run()"}],
    ],
)
def test_invalid_numeric_format_declarations_are_rejected(formats):
    with pytest.raises(ValueError, match="numeric_formats"):
        validate_verification_spec({"type": "number", "numeric_formats": formats}, ["x"])


def test_numeric_formats_are_rejected_on_non_numeric_columns():
    with pytest.raises(ValueError, match="numeric_formats"):
        validate_verification_spec({"type": "string", "numeric_formats": MIXED}, ["x"])


class MixedPlanner:
    def __init__(self, sources=False):
        self.sources = sources
        self.calls = []

    def complete(self, *, system, payload):
        self.calls.append(copy.deepcopy(payload))
        if payload.get("stage") == "review":
            return {
                "decisions": [
                    {
                        "column": "measurement",
                        "decimal": ",",
                        "thousands": None,
                        "numeric_formats": MIXED,
                        "source_columns": ["notes"],
                        "reason": "Both decimal forms are explicitly present in measurements or notes.",
                    }
                ]
            }
        if payload["operation"] == "discover":
            spec = {"type": "number", "decimal": ",", "unit": "in", "nullable": True}
            if self.sources:
                spec["source_columns"] = ["notes"]
            return {"schema": {"measurement": spec}, "constraints": [], "reason": "Measurements"}
        return {"changes": [], "issues": []}


def test_incompatible_inferred_rule_is_reviewed_before_cleaning_valid_dot_values():
    backend = MixedPlanner(sources=True)
    cleaner = LLMDataCleaner(backend=backend)
    frame = pd.DataFrame(
        {
            "measurement": ["15.6", "15,6", None],
            "notes": [None, None, "Recorded measurement in inches: 13.3"],
        }
    )
    result = cleaner.fit_transform(frame)
    assert result.measurement.tolist() == [15.6, 15.6, 13.3]
    assert not cleaner.report_.status.isin(["flagged", "unresolved", "review_required"]).any()
    assert cleaner.cleaning_plan_["discovery_review"]["performed"] is True
    assert sum(c["operation"] == "discover" for c in backend.calls) == 2


def test_source_format_mismatch_is_reviewed_even_when_target_values_all_parse():
    backend = MixedPlanner(sources=True)
    cleaner = LLMDataCleaner(backend=backend)
    result = cleaner.fit_transform(
        pd.DataFrame(
            {
                "measurement": ["15,6", None],
                "notes": [None, "Recorded measurement in inches: 13.3"],
            }
        )
    )
    assert result.measurement.tolist() == [15.6, 13.3]
    assert cleaner.cleaning_plan_["discovery_review"]["performed"] is True


def test_source_discovery_reviews_its_decimal_format_in_the_same_request():
    cleaner = LLMDataCleaner(backend=MixedPlanner())
    result = cleaner.fit_transform(
        pd.DataFrame(
            {
                "measurement": ["15,6", None],
                "notes": [None, "Recorded measurement in inches: 13.3"],
            }
        )
    )
    assert result.measurement.tolist() == [15.6, 13.3]


def test_explicit_mixed_formats_work_locally_without_discovery_or_model_proposals():
    backend = MixedPlanner()
    cleaner = LLMFormatNormalizer(
        backend=backend,
        deterministic=True,
        schema={"measurement": {"type": "number", "numeric_formats": MIXED}},
    )
    result = cleaner.fit_transform(pd.DataFrame({"measurement": ["2.5", "3,5"]}))
    assert result.measurement.tolist() == [2.5, 3.5]
    assert backend.calls == []
