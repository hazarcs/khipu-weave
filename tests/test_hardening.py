import copy
import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.base import clone

from khipu_weave import (
    LLMCategoryNormalizer,
    LLMErrorDetector,
    LLMFormatNormalizer,
    LLMValueRepairer,
)


class Replies:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete(self, *, system, payload):
        return copy.deepcopy(self.responses.pop(0))


def proposal(column, value, original, source=None):
    return {
        "changes": [
            {
                "row": 0,
                "column": column,
                "value": value,
                "reason": "Candidate correction",
                "evidence": [{"column": source or column, "value": original}],
            }
        ],
        "issues": [],
    }


EMPTY = {"changes": [], "issues": []}


def test_wrong_conversion_is_rejected_even_with_real_evidence():
    frame = pd.DataFrame({"duration": ["2 hours"]})
    cleaner = LLMFormatNormalizer(
        backend=Replies([proposal("duration", 999, "2 hours")]),
        schema={"duration": {"type": "integer", "unit": "minutes"}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "rejected"


def test_supported_conversion_is_independently_verified():
    cleaner = LLMFormatNormalizer(
        backend=Replies([proposal("duration", 120, "2 hours")]),
        schema={"duration": {"type": "integer", "unit": "minutes"}},
    )
    result = cleaner.fit_transform(pd.DataFrame({"duration": ["2 hours"]}))
    assert result.iat[0, 0] == 120
    assert cleaner.report_.iloc[0]["verification"] == "verified"


def test_unverified_semantic_category_is_reviewed_without_automatic_edit():
    frame = pd.DataFrame({"label": ["historical narrative"]})
    cleaner = LLMCategoryNormalizer(
        backend=Replies([proposal("label", "Fiction", "historical narrative")]),
        schema={"label": {"type": "string", "categories": ["Fiction", "Non-Fiction"]}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "review_required"
    assert cleaner.report_.iloc[0]["proposed"] == "Fiction"


def test_approved_alias_can_be_applied():
    cleaner = LLMCategoryNormalizer(
        backend=Replies([proposal("label", "Fiction", "ficton")]),
        schema={
            "label": {
                "type": "string",
                "categories": ["Fiction", "Non-Fiction"],
                "aliases": {"ficton": "Fiction"},
            }
        },
    )
    result = cleaner.fit_transform(pd.DataFrame({"label": ["ficton"]}))
    assert result.iat[0, 0] == "Fiction"


def test_new_categories_can_be_suggested_without_refitting_mapping():
    cleaner = LLMCategoryNormalizer(
        backend=Replies([EMPTY, proposal("label", "Non-Fiction", "non fiction")]),
        schema={"label": {"type": "string", "categories": ["Fiction", "Non-Fiction"]}},
        unseen_categories="suggest",
    ).fit(pd.DataFrame({"label": ["Fiction"]}))
    before = json.dumps(cleaner.category_mappings_, sort_keys=True)
    result = cleaner.transform(pd.DataFrame({"label": ["non fiction"]}))
    assert result.iat[0, 0] == "Non-Fiction"
    assert json.dumps(cleaner.category_mappings_, sort_keys=True) == before
    assert clone(cleaner).unseen_categories == "suggest"


def test_structured_date_rule_catches_omission_and_has_no_false_positive():
    frame = pd.DataFrame(
        {"start": ["2026-01-20", "2026-01-01"], "end": ["2026-01-10", "2026-01-02"]}
    )
    cleaner = LLMErrorDetector(
        backend=Replies([EMPTY]),
        schema={"start": {"type": "datetime"}, "end": {"type": "datetime"}},
        constraints=[
            {"name": "chronology", "left": "start", "op": "le", "right": "end", "type": "datetime"}
        ],
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_["row_position"].tolist() == [0]
    assert "chronology" in cleaner.report_.iloc[0]["reason"]


def test_numeric_rules_compare_numbers_not_lexical_strings():
    cleaner = LLMErrorDetector(
        backend=Replies([EMPTY]),
        schema={"small": {"type": "string"}, "large": {"type": "string"}},
        constraints=[
            {"name": "order", "left": "small", "op": "lt", "right": "large", "type": "numeric"}
        ],
    )
    cleaner.fit_transform(pd.DataFrame({"small": ["2"], "large": ["10"]}))
    assert cleaner.report_.empty


def test_repairs_need_explicit_source_authorization():
    frame = pd.DataFrame({"capacity": [None], "description": ["Installed RAM: 8 GB"]})
    cleaner = LLMValueRepairer(
        backend=Replies([proposal("capacity", 8, "Installed RAM: 8 GB", "description")]),
        schema={"capacity": {"type": "integer", "unit": "GB"}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "review_required"


def test_authorized_explicit_source_can_repair_a_missing_value():
    cleaner = LLMValueRepairer(
        backend=Replies([proposal("capacity", 8, "Installed RAM: 8 GB", "description")]),
        schema={"capacity": {"type": "integer", "unit": "GB", "source_columns": ["description"]}},
    )
    out = cleaner.fit_transform(
        pd.DataFrame({"capacity": [None], "description": ["Installed RAM: 8 GB"]})
    )
    assert out["capacity"].iloc[0] == 8
    assert cleaner.report_.iloc[0]["verification"] == "verified"


def test_format_edit_cannot_change_known_canonical_category():
    frame = pd.DataFrame({"label": ["Fiction"]})
    cleaner = LLMFormatNormalizer(
        backend=Replies([proposal("label", "Non-Fiction", "Fiction")]),
        schema={"label": {"type": "string", "categories": ["Fiction", "Non-Fiction"]}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "rejected"


def test_excluded_source_is_rejected_at_configuration_boundary():
    with pytest.raises(ValueError):
        LLMValueRepairer(
            schema={"x": {"type": "integer", "source_columns": ["secret"]}},
            exclude_columns=["secret"],
        ).fit(pd.DataFrame({"x": [None], "secret": [4]}))


def test_conflicting_authorized_sources_require_review():
    frame = pd.DataFrame({"value": [None], "first": [8], "second": [16]})
    cleaner = LLMValueRepairer(
        backend=Replies([proposal("value", 8, 8, "first")]),
        schema={"value": {"type": "integer", "source_columns": ["first", "second"]}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "review_required"


def test_verified_repair_cannot_introduce_structured_rule_violation():
    frame = pd.DataFrame({"low": [1], "high": [5], "source": [9]})
    cleaner = LLMValueRepairer(
        backend=Replies([proposal("low", 9, 9, "source")]),
        schema={
            "low": {"type": "integer", "source_columns": ["source"]},
            "high": {"type": "integer"},
        },
        constraints=[{"name": "range", "left": "low", "op": "le", "right": "high"}],
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "rejected"


def test_category_only_transform_reports_required_missing_value():
    frame = pd.DataFrame({"kind": [None]})
    cleaner = LLMCategoryNormalizer(
        backend=Replies([EMPTY]),
        schema={"kind": {"type": "string", "categories": ["Fiction"], "nullable": False}},
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert cleaner.report_.iloc[0]["status"] == "unresolved"


def test_joint_format_conversions_are_checked_as_one_row_transaction():
    frame = pd.DataFrame({"low": ["1 kg"], "high": ["2 kg"]})
    response = proposal("low", 1, "1 kg")
    response["changes"] += proposal("high", 2, "2 kg")["changes"]
    cleaner = LLMFormatNormalizer(
        backend=Replies([response]),
        schema={"low": {"type": "number", "unit": "kg"}, "high": {"type": "number", "unit": "kg"}},
        constraints=[{"name": "range", "left": "low", "op": "le", "right": "high"}],
    )
    result = cleaner.fit_transform(frame)
    assert result["low"].iloc[0] == 1
    assert result["high"].iloc[0] == 2


def test_failed_row_transaction_cannot_leave_a_partially_invalid_chain():
    frame = pd.DataFrame({"a": [1], "b": [2], "c": [5], "a_source": [9], "b_source": [10]})
    response = proposal("a", 9, 9, "a_source")
    response["changes"] += proposal("b", 10, 10, "b_source")["changes"]
    cleaner = LLMValueRepairer(
        backend=Replies([response]),
        schema={
            "a": {"type": "integer", "source_columns": ["a_source"]},
            "b": {"type": "integer", "source_columns": ["b_source"]},
            "c": {"type": "integer"},
        },
        constraints=[
            {"name": "ab", "left": "a", "op": "le", "right": "b"},
            {"name": "bc", "left": "b", "op": "le", "right": "c"},
        ],
    )
    assert_frame_equal(cleaner.fit_transform(frame), frame)


def test_category_mappings_are_checked_as_a_joint_row_transaction():
    cleaner = LLMCategoryNormalizer(
        backend=Replies([proposal("left", "A", "a"), proposal("right", "A", "a")]),
        schema={
            "left": {"type": "string", "categories": ["A"]},
            "right": {"type": "string", "categories": ["A"]},
        },
        constraints=[{"name": "same", "left": "left", "op": "eq", "right": "right"}],
    )
    result = cleaner.fit_transform(pd.DataFrame({"left": ["a"], "right": ["a"]}))
    assert result.iloc[0].tolist() == ["A", "A"]


def test_malformed_issue_does_not_discard_valid_independently_verified_edit():
    response = proposal("x", 2, "2")
    response["issues"] = [{"row": 0, "column": "x", "value": "bad issue schema"}]
    cleaner = LLMFormatNormalizer(backend=Replies([response]), schema={"x": {"type": "integer"}})
    result = cleaner.fit_transform(pd.DataFrame({"x": ["2"]}))
    assert result.iat[0, 0] == 2
    assert "rejected" in cleaner.report_["status"].tolist()


def test_context_field_issue_does_not_prevent_structured_detection():
    cleaner = LLMErrorDetector(
        backend=Replies(
            [
                {
                    "changes": [],
                    "issues": [{"row": 0, "column": "used", "reason": "Usage exceeds capacity"}],
                }
            ]
        ),
        schema={"capacity": {"type": "integer"}},
        constraints=[{"name": "fits", "left": "capacity", "op": "ge", "right": "used"}],
    )
    frame = pd.DataFrame({"capacity": [128], "used": [256]})
    assert_frame_equal(cleaner.fit_transform(frame), frame)
    assert any(
        r.column == "capacity" and "fits" in r.reason and r.status == "flagged"
        for r in cleaner.report_.itertuples()
    )
