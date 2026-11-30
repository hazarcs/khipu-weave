import pandas as pd
import pytest
from sklearn.base import clone

from khipu_weave import quality as q


def test_roles_and_structural_profile_preserve_codes_zeros_and_exclusions():
    frame = pd.DataFrame(
        {
            "code": ["020", "030", "040"],
            "mass": ["2", "3", "4"],
            "empty": [None] * 3,
            "constant": [0] * 3,
            "copy": [0] * 3,
            "target": [9] * 3,
        }
    )
    profiler = q.ColumnProfiler(exclude_columns=["target"]).fit(frame)
    assert profiler.roles_["code"] == "identifier"
    assert profiler.roles_["mass"] == "quantity"
    assert profiler.profile_["columns"]["empty"]["empty"] is True
    assert ["constant", "copy"] in profiler.profile_["duplicate_columns"]
    assert "target" not in str(profiler.profile_)
    assert clone(profiler).exclude_columns == ["target"]


def test_text_cleaning_is_configurable_protects_identifiers_and_propose_preserves_dtypes():
    frame = pd.DataFrame(
        {"name": ["  Cafe\u0301\u200b  shop "], "id": [" 001 "], "target": [" x "]}
    )
    cleaner = q.TextCleaner(
        collapse_spaces=True, roles={"id": "identifier"}, exclude_columns=["target"]
    )
    result = cleaner.fit_transform(frame)
    assert result.iloc[0].tolist() == ["Café shop", " 001 ", " x "]
    assert cleaner.report_.status.tolist() == ["applied"]
    propose = q.TextCleaner(mode="propose")
    pd.testing.assert_frame_equal(propose.fit_transform(frame), frame)


def test_missing_markers_are_column_specific_never_globally_erase_na_or_zero():
    frame = pd.DataFrame({"amount": ["?", "0", "NA"], "region": ["NA", "EU", "?"]})
    cleaner = q.MissingValueNormalizer(markers={"amount": ["?"]})
    result = cleaner.fit_transform(frame)
    assert pd.isna(result.amount.iloc[0])
    assert result.amount.iloc[1:].tolist() == ["0", "NA"]
    assert result.region.tolist() == frame.region.tolist()
    assert "region" in cleaner.report_.query('status == "flagged"').column.tolist()


def test_outlier_thresholds_are_frozen_and_do_not_delete_or_replace_values():
    detector = q.StatisticalOutlierDetector(columns=["mass"])
    detector.fit(pd.DataFrame({"mass": [10, 11, 12, 13, 14, 15]}))
    bounds = dict(detector.bounds_)
    frame = pd.DataFrame({"mass": [12, 1000]}, index=[4, 4])
    pd.testing.assert_frame_equal(detector.transform(frame), frame)
    assert detector.report_.row_position.tolist() == [1]
    assert detector.bounds_ == bounds
    assert detector.report_.verification.tolist() == ["statistical"]


@pytest.mark.parametrize("method", ["iqr", "mad"])
def test_outliers_handle_constant_and_all_missing_columns(method):
    frame = pd.DataFrame({"a": [1] * 10 + [20], "b": [None] * 11})
    d = q.StatisticalOutlierDetector(columns=["a", "b"], method=method)
    pd.testing.assert_frame_equal(d.fit_transform(frame), frame)
    assert d.report_.row_position.tolist() == [10]


def test_optional_imputation_uses_training_statistics_and_marks_estimates():
    imputer = q.OptionalImputer(strategies={"x": "median", "kind": "most_frequent"})
    imputer.fit(pd.DataFrame({"x": [1, 3, 5], "kind": ["A", "A", "B"]}))
    result = imputer.transform(pd.DataFrame({"x": [None, 100], "kind": [None, "B"]}))
    assert result.x.tolist() == [3, 100]
    assert result.kind.tolist() == ["A", "B"]
    assert imputer.report_.verification.eq("estimated").all()


def test_imputation_does_not_invent_statistics_for_empty_columns():
    imputer = q.OptionalImputer(strategies={"x": "median"})
    result = imputer.fit_transform(pd.DataFrame({"x": [None, None]}))
    assert result.x.isna().all()
    assert imputer.report_.status.eq("unresolved").all()


def test_sum_consistency_has_tolerance_and_reports_missing_operands_without_changes():
    checker = q.ConsistencyChecker(
        rules=[{"name": "sum", "total": "total", "parts": ["a", "b"], "tolerance": 0.01}]
    )
    frame = pd.DataFrame({"total": [3.001, 8, 3], "a": [1, 1, None], "b": [2, 2, 2]})
    pd.testing.assert_frame_equal(checker.fit_transform(frame), frame)
    assert checker.report_.row_position.tolist() == [1, 2]
    assert checker.report_.status.tolist() == ["flagged", "unresolved"]


def test_bad_quality_configuration_fails_before_transforming():
    with pytest.raises(ValueError):
        q.TextCleaner(mode="sometimes").fit(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError):
        q.StatisticalOutlierDetector(threshold=-1).fit(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError):
        q.OptionalImputer(strategies={"x": "guess"}).fit(pd.DataFrame({"x": [1]}))


def test_estimates_cannot_violate_declared_integer_bounds_or_identifiers():
    imputer = q.OptionalImputer(strategies={"x": "median"}, schema={"x": {"type": "integer"}})
    result = imputer.fit_transform(pd.DataFrame({"x": [1, 2, None]}))
    assert pd.isna(result.x.iloc[2])
    assert imputer.report_.status.tolist() == ["unresolved"]
    with pytest.raises(ValueError):
        q.OptionalImputer(strategies={"id": "most_frequent"}).fit(
            pd.DataFrame({"id": ["001", None]})
        )


def test_sum_rules_use_frozen_schema_and_do_not_lose_large_integer_differences():
    schema = {"a": {"type": "number"}, "b": {"type": "number"}, "total": {"type": "number"}}
    checker = q.ConsistencyChecker(
        rules=[{"name": "sum", "total": "total", "parts": ["a", "b"]}], schema=schema
    )
    frame = pd.DataFrame({"a": [9007199254740993], "b": [0.0], "total": [9007199254740992]})
    checker.fit_transform(frame)
    assert checker.report_.status.tolist() == ["flagged"]


@pytest.mark.parametrize("option", [False, 0, "bad", {"unknown": "identifier"}])
def test_invalid_roles_are_rejected_cleanly(option):
    with pytest.raises(ValueError):
        q.ColumnProfiler(roles=option).fit(pd.DataFrame({"x": [1]}))


def test_nested_fitted_formats_are_independent_of_caller_schema_mutation():
    schema = {"x": {"type": "number", "numeric_formats": [{"decimal": ","}]}}
    detector = q.StatisticalOutlierDetector(columns=["x"], schema=schema)
    detector.fit(pd.DataFrame({"x": ["1,0", "2,0", "3,0", "4,0", "5,0", "6,0"]}))
    schema["x"]["numeric_formats"][0]["decimal"] = "."
    detector.transform(pd.DataFrame({"x": ["1000,0"]}))
    assert detector.report_.row_position.tolist() == [0]
    schema = {
        c: {"type": "number", "numeric_formats": [{"decimal": ","}]} for c in ["total", "a", "b"]
    }
    checker = q.ConsistencyChecker(
        rules=[{"name": "sum", "total": "total", "parts": ["a", "b"]}], schema=schema
    )
    frame = pd.DataFrame({"total": ["3,0"], "a": ["1,0"], "b": ["2,0"]})
    checker.fit(frame)
    for spec in schema.values():
        spec["numeric_formats"][0]["decimal"] = "."
    checker.transform(frame)
    assert checker.report_.empty
