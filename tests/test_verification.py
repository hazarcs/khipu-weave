"""Checks that supported conversions are distinguished from model guesses."""

import copy

import pytest

from khipu_weave.verification import (
    check_rules,
    validate_rules,
    validate_verification_spec,
    verify_change,
)


@pytest.mark.parametrize(
    "original,proposed,spec,expected",
    [
        (" non  fiction ", "Non-Fiction", {"categories": ["Fiction", "Non-Fiction"]}, True),
        ("ficton", "Fiction", {"categories": ["Fiction"]}, None),
        ("ficton", "Fiction", {"categories": ["Fiction"], "aliases": {"ficton": "Fiction"}}, True),
        ("Fiction", "Non-Fiction", {"categories": ["Fiction", "Non-Fiction"]}, False),
        ("A+B", "AB", {"categories": ["AB"]}, None),
        ("Foo", "FOO", {"categories": ["foo", "FOO"]}, None),
        ("blue", "red", {"categories": ["Blue", "red"]}, False),
    ],
)
def test_categories_require_normalization_or_explicit_aliases(original, proposed, spec, expected):
    spec = {"type": "string", **spec}
    result, reason = verify_change(original, proposed, spec, {}, [], "categories")
    assert result is expected
    assert reason


@pytest.mark.parametrize("other", ["not 8 GB", "possibly 8 GB", "8 GB/s", "8 or 16 GB"])
def test_repair_cannot_ignore_ambiguous_or_negated_authorized_source(other):
    spec = {"type": "integer", "unit": "GB", "source_columns": ["primary", "secondary"]}
    row = {"primary": "8 GB", "secondary": other}
    result, _ = verify_change(
        None, 8, spec, row, [{"column": "primary", "value": "8 GB"}], "repair"
    )
    assert result is None


@pytest.mark.parametrize(
    "original,proposed,spec,expected",
    [
        ("2 hours", 120, {"type": "integer", "unit": "minutes"}, True),
        ("2 hours", 999, {"type": "integer", "unit": "minutes"}, False),
        ("8GB", 8, {"type": "integer", "unit": "GB"}, True),
        ("1 GiB", 1.073741824, {"type": "number", "unit": "GB"}, True),
        ("1 GB", 1, {"type": "number", "unit": "GiB"}, False),
        ("1 lb", 453.59237, {"type": "number", "unit": "g"}, True),
        ("2.54 cm", 1, {"type": "integer", "unit": "in"}, True),
        ("1,234.50", 1234.5, {"type": "number", "thousands": ","}, True),
        ("1.234,50", 1234.5, {"type": "number", "decimal": ",", "thousands": "."}, True),
        ("1,23", 123, {"type": "number", "thousands": ","}, None),
        ("1,234", 1234, {"type": "number"}, None),
        ("9007199254740993", 9007199254740993, {"type": "integer"}, True),
        ("9007199254740993", 9007199254740992, {"type": "integer"}, False),
        (
            "123456789012345678901234567890123456789",
            123456789012345678901234567890123456789,
            {"type": "integer"},
            True,
        ),
        ("2-4 hours", 120, {"type": "integer", "unit": "minutes"}, None),
        ("about 2 hours", 120, {"type": "integer", "unit": "minutes"}, None),
        ("2 hours and 3 minutes", 123, {"type": "integer", "unit": "minutes"}, None),
        ("2 widgets", 2, {"type": "integer", "unit": "widgets"}, None),
        ("2", 2, {"type": "integer", "unit": "widgets"}, None),
        ("8 gb", 8, {"type": "integer", "unit": "GB"}, None),
        ("2 hours", 2, {"type": "integer"}, None),
        ("true", True, {"type": "boolean"}, True),
        ("yes", True, {"type": "boolean"}, None),
        ("yes", True, {"type": "boolean", "aliases": {"yes": True}}, True),
        ("true", False, {"type": "boolean"}, False),
        ("2026-10-30", "2026-10-30T00:00:00", {"type": "datetime"}, True),
        ("03/04/2026", "2026-04-03", {"type": "datetime"}, None),
        ("03/04/2026", "2026-04-03", {"type": "datetime", "date_formats": ["%d/%m/%Y"]}, True),
        (
            "03/04/2026",
            "2026-04-03",
            {"type": "datetime", "date_formats": ["%d/%m/%Y", "%m/%d/%Y"]},
            None,
        ),
        ("2026-10-30T10:00:00+02:00", "2026-10-30T08:00:00Z", {"type": "datetime"}, True),
        ("2026-10-30T10:00:00+02:00", "2026-10-30T10:00:00", {"type": "datetime"}, None),
        ("10:30", "1900-01-01T10:30:00", {"type": "datetime", "date_formats": ["%H:%M"]}, None),
        ("10/30", "1900-10-30", {"type": "datetime", "date_formats": ["%m/%d"]}, None),
        ("2025 366", "2026-01-01", {"type": "datetime", "date_formats": ["%Y %j"]}, None),
        (
            "2026-01-01 002",
            "2026-01-02",
            {"type": "datetime", "date_formats": ["%Y-%m-%d %j"]},
            None,
        ),
        ("2026-W01-1", "2025-12-29", {"type": "datetime", "date_formats": ["%G-W%V-%u"]}, None),
    ],
)
def test_formats_verify_quantities_and_dates_independently(original, proposed, spec, expected):
    result, reason = verify_change(original, proposed, spec, {}, [], "formats")
    assert result is expected
    assert reason


@pytest.mark.parametrize(
    "row,sources,evidence,proposed,expected",
    [
        (
            {"description": "Installed RAM: 8 GB"},
            ["description"],
            [{"column": "description", "value": "Installed RAM: 8 GB"}],
            8,
            True,
        ),
        (
            {"description": "Installed RAM: 8 GB"},
            ["description"],
            [{"column": "description", "value": "Installed RAM: 8 GB"}],
            999,
            False,
        ),
        ({"description": "8 GB", "other": 8}, [], [{"column": "other", "value": 8}], 8, None),
        (
            {"description": "8 GB", "other": 8},
            ["description"],
            [{"column": "other", "value": 8}],
            8,
            None,
        ),
        ({"description": "8 GB"}, ["description"], [], 8, None),
        (
            {"description": "8 GB"},
            ["description"],
            [{"column": "description", "value": "16 GB"}],
            8,
            None,
        ),
        (
            {"description": "8 GB", "backup": "16 GB"},
            ["description", "backup"],
            [{"column": "description", "value": "8 GB"}],
            8,
            None,
        ),
        (
            {"description": "8 GB", "backup": "8192 MB"},
            ["description", "backup"],
            [{"column": "description", "value": "8 GB"}],
            8,
            None,
        ),
        (
            {"description": "8 GB", "backup": "8000 MB"},
            ["description", "backup"],
            [{"column": "description", "value": "8 GB"}],
            8,
            True,
        ),
        (
            {"description": "8 GB", "backup": None},
            ["description", "backup"],
            [{"column": "description", "value": "8 GB"}],
            8,
            True,
        ),
        (
            {"description": "8 GB and 16 GB"},
            ["description"],
            [{"column": "description", "value": "8 GB and 16 GB"}],
            8,
            None,
        ),
        (
            {"description": "8-16 GB"},
            ["description"],
            [{"column": "description", "value": "8-16 GB"}],
            8,
            None,
        ),
        (
            {"description": "roughly 8 GB"},
            ["description"],
            [{"column": "description", "value": "roughly 8 GB"}],
            8,
            None,
        ),
    ],
)
def test_repair_requires_authorized_quoted_agreeing_sources(
    row, sources, evidence, proposed, expected
):
    spec = {"type": "integer", "unit": "GB", "source_columns": sources}
    result, reason = verify_change(None, proposed, spec, row, evidence, "repair")
    assert result is expected
    assert reason


def test_category_repair_uses_explicit_aliases_without_inventing_source_values():
    spec = {"type": "string", "categories": ["Fiction"], "aliases": {"ficton": "Fiction"}}
    assert verify_change("ficton", "Fiction", spec, {}, [], "repair")[0] is True
    assert verify_change(None, "Fiction", spec, {}, [], "repair")[0] is None


@pytest.mark.parametrize(
    "source",
    [
        "RAM is not 8 GB",
        "possibly 8 GB",
        "8 GB (unconfirmed)",
        "8 GB?",
        "8 GB maximum",
        "maybe 8 GB",
        "no 8 GB installed",
    ],
)
def test_repair_never_treats_uncertain_or_negated_quantity_prose_as_a_fact(source):
    spec = {"type": "integer", "unit": "GB", "source_columns": ["description"]}
    assert (
        verify_change(
            None,
            8,
            spec,
            {"description": source},
            [{"column": "description", "value": source}],
            "repair",
        )[0]
        is None
    )


@pytest.mark.parametrize(
    "source,unit",
    [
        ("5 kg/s", "kg"),
        ("5 kg per second", "kg"),
        ("5GB/s", "GB"),
        ("5 kg per item", "kg"),
        ("5 kg/m3", "kg"),
        ("5 kg squared", "kg"),
        ("5 kg cubed", "kg"),
        ("5 cm²", "cm"),
        ("5 kg·s", "kg"),
        ("5 kg s", "kg"),
        ("5 kg each", "kg"),
    ],
)
def test_repair_never_truncates_rates_or_compound_units_to_a_simple_quantity(source, unit):
    spec = {"type": "number", "unit": unit, "source_columns": ["description"]}
    assert (
        verify_change(
            None,
            5,
            spec,
            {"description": source},
            [{"column": "description", "value": source}],
            "repair",
        )[0]
        is None
    )


@pytest.mark.parametrize(
    "source", ["Installed RAM: 8 GB", "Installed RAM: 8 GB.", "Installed RAM: 8 GB RAM"]
)
def test_repair_accepts_an_isolated_quantity_in_source_prose(source):
    spec = {"type": "integer", "unit": "GB", "source_columns": ["description"]}
    assert (
        verify_change(
            None,
            8,
            spec,
            {"description": source},
            [{"column": "description", "value": source}],
            "repair",
        )[0]
        is True
    )


@pytest.mark.parametrize(
    "source",
    [
        "−5",
        "Net change −5 kg",
        "－5 kg",
        "− 5 kg",
        "- 5 kg",
        "＋5 kg",
        "+ 5 kg",
        "–5 kg",
        "—5 kg",
        "‐5 kg",
        "‑5 kg",
        "‒5 kg",
        "﹣5 kg",
    ],
)
def test_repair_never_discards_unicode_or_separated_signs(source):
    spec = {"type": "number", "unit": "kg", "source_columns": ["description"]}
    assert (
        verify_change(
            None,
            5,
            spec,
            {"description": source},
            [{"column": "description", "value": source}],
            "repair",
        )[0]
        is None
    )


def test_repair_preserves_an_ascii_negative_quantity():
    source = "Net change: -5 kg"
    spec = {"type": "number", "unit": "kg", "source_columns": ["description"]}
    row, evidence = {"description": source}, [{"column": "description", "value": source}]
    assert verify_change(None, -5, spec, row, evidence, "repair")[0] is True
    assert verify_change(None, 5, spec, row, evidence, "repair")[0] is False


@pytest.mark.parametrize(
    "extra",
    [
        {"aliases": []},
        {"aliases": {1: "x"}},
        {"aliases": {"x": []}},
        {"aliases": {"x": 1}},
        {"source_columns": "source"},
        {"source_columns": ["hidden"]},
        {"source_columns": ["source", "source"]},
        {"date_formats": "%Y-%m-%d"},
        {"date_formats": []},
        {"date_formats": ["%Q"]},
        {"date_formats": ["%Y-%m-%d%"]},
        {"decimal": ":"},
        {"decimal": []},
        {"thousands": ".."},
        {"decimal": ",", "thousands": ","},
        {"unit": 1},
        {"unit": []},
        {"unit": ""},
    ],
)
def test_verification_spec_rejects_unusable_or_inaccessible_configuration(extra):
    with pytest.raises(ValueError):
        validate_verification_spec({"type": "string", **extra}, ["source"])


def test_verification_spec_checks_alias_categories_and_accepts_valid_configuration():
    with pytest.raises(ValueError):
        validate_verification_spec(
            {"type": "string", "categories": ["a"], "aliases": {"x": "b"}}, ["source"]
        )
    validate_verification_spec(
        {
            "type": "number",
            "aliases": {"one": 1},
            "source_columns": ["source"],
            "date_formats": ["%d/%m/%Y"],
            "decimal": ",",
            "thousands": ".",
        },
        ["source"],
    )


def test_numeric_alias_validation_preserves_arbitrarily_large_integers():
    validate_verification_spec({"type": "number", "aliases": {"large": 10**400}}, [])


def test_invalid_date_format_configuration_is_rejected_before_alias_parsing():
    with pytest.raises(ValueError):
        validate_verification_spec(
            {"type": "datetime", "aliases": {"x": "bad"}, "date_formats": [[]]}, []
        )


def test_structured_rules_are_copied_and_natural_language_is_not_executed():
    raw = [{"name": "ordered", "left": "low", "op": "le", "right": "high"}, "low <= high"]
    before = copy.deepcopy(raw)
    rules = validate_rules(raw, ["low", "high"], {"low": {"type": "number"}})
    assert raw == before
    assert len(rules) == 1
    rules[0]["name"] = "changed"
    assert raw == before


@pytest.mark.parametrize(
    "rule",
    [
        {"name": "x", "left": "low", "op": "__import__", "right": "high"},
        {"name": "x", "left": "low", "op": "le", "right": "hidden"},
        {"name": "x", "left": "low", "op": "le", "right": "high", "code": "pass"},
        {"name": "x", "left": "low", "op": "le"},
        {"name": "", "left": "low", "op": "le", "right": "high"},
        {"name": "x", "left": "low", "op": "le", "right": "high", "type": "python"},
        {"name": "x", "left": "low", "op": "le", "right": "high", "type": None},
    ],
)
def test_invalid_structured_rules_fail_at_validation(rule):
    with pytest.raises(ValueError):
        validate_rules([rule], ["low", "high"], {"low": {"type": "number"}})


def test_rules_require_editable_operand_unambiguous_type_and_unique_names():
    rule = {"name": "ordered", "left": "low", "op": "le", "right": "high"}
    with pytest.raises(ValueError):
        validate_rules([rule], ["low", "high"], {})
    with pytest.raises(ValueError):
        validate_rules([rule, rule], ["low", "high"], {"low": {"type": "number"}})
    with pytest.raises(ValueError):
        validate_rules(
            [rule], ["low", "high"], {"low": {"type": "number"}, "high": {"type": "datetime"}}
        )


def test_numeric_rules_use_numeric_order_and_report_missing_or_unparseable_operands():
    schema = {"low": {"type": "number"}}
    rules = validate_rules(
        [{"name": "ordered", "left": "low", "op": "le", "right": "high"}], ["low", "high"], schema
    )
    assert check_rules({"low": "2", "high": "10"}, schema, rules) == []
    assert check_rules({"low": "10", "high": "2"}, schema, rules)[0][:2] == ("ordered", "low")
    for row in [{"low": None, "high": 2}, {"low": "bad", "high": 2}]:
        failures = check_rules(row, schema, rules)
        assert len(failures) == 1
        assert "unable" in failures[0][2].lower()


def test_rule_failures_report_the_editable_right_operand_and_keep_exact_large_integers():
    schema = {"high": {"type": "integer"}}
    rules = validate_rules(
        [{"name": "ordered", "left": "low", "op": "lt", "right": "high"}], ["low", "high"], schema
    )
    assert check_rules({"low": 9007199254740992, "high": 9007199254740993}, schema, rules) == []
    assert check_rules({"low": 9007199254740993, "high": 9007199254740992}, schema, rules)[0][
        :2
    ] == ("ordered", "high")


def test_datetime_rules_compare_instants_and_fail_on_missing_timezone_information():
    schema = {"start": {"type": "datetime"}, "end": {"type": "datetime"}}
    rules = validate_rules(
        [{"name": "ordered", "left": "start", "op": "le", "right": "end"}], ["start", "end"], schema
    )
    assert (
        check_rules(
            {"start": "2026-10-30T10:00:00+02:00", "end": "2026-10-30T08:01:00Z"}, schema, rules
        )
        == []
    )
    failures = check_rules(
        {"start": "2026-10-30T10:00:00+02:00", "end": "2026-10-30T10:00:00"}, schema, rules
    )
    assert len(failures) == 1
    assert "unable" in failures[0][2].lower()


@pytest.mark.parametrize(
    "op,left,right",
    [
        ("eq", "a", "a"),
        ("ne", "a", "b"),
        ("lt", "a", "b"),
        ("le", "a", "a"),
        ("gt", "b", "a"),
        ("ge", "a", "a"),
    ],
)
def test_explicit_string_rule_operators(op, left, right):
    schema = {"left": {"type": "string"}}
    rules = validate_rules(
        [{"name": "text", "left": "left", "op": op, "right": "right", "type": "string"}],
        ["left", "right"],
        schema,
    )
    assert check_rules({"left": left, "right": right}, schema, rules) == []
