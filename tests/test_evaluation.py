"""Hand-labeled outcomes, independent of a cleaner or a provider response."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from khipu_weave.evaluation import aggregate_evaluations, evaluate_cleaning


def report(*entries):
    return pd.DataFrame(entries, columns=["row_position", "column", "status", "proposed"])


def test_wrong_diagnosis_cannot_pass_and_proposals_are_not_repairs():
    source = pd.DataFrame({"value": ["2 hours", "rare", "bad"]})
    expected = pd.DataFrame({"value": [120, "rare", "bad"]})
    result = evaluate_cleaning(
        source,
        expected,
        source.copy(),
        report((1, "value", "flagged", None), (0, "value", "proposed", 120)),
        errors={(0, "value"), (2, "value")},
        abstain_cells={(2, "value")},
    )
    assert result["counts"]["detection_tp"] == 1
    assert result["counts"]["detection_fp"] == 1
    assert result["counts"]["detection_fn"] == 1
    assert result["counts"]["edited_cells"] == 0
    assert result["counts"]["correct_repairs"] == 0
    assert result["counts"]["expected_abstentions_preserved"] == 1
    assert result["metrics"]["detection_precision"] == 0.5
    assert result["metrics"]["detection_recall"] == 0.5
    assert result["metrics"]["repair_accuracy"] is None
    assert result["metrics"]["correct_repair_rate"] == 0


def test_blanket_flagging_pays_for_false_positives_and_deduplicates():
    source = pd.DataFrame({"brand": ["Lenvo", "Framework", "ASUS"]})
    expected = pd.DataFrame({"brand": ["Lenovo", "Framework", "ASUS"]})
    result = evaluate_cleaning(
        source,
        expected,
        source.copy(),
        report(
            (0, "brand", "flagged", None),
            (0, "brand", "flagged", None),
            (1, "brand", "flagged", None),
            (2, "brand", "flagged", None),
        ),
        errors={(0, "brand")},
    )
    assert result["counts"]["detected_cells"] == 3
    assert result["counts"]["detection_fp"] == 2
    assert result["metrics"]["detection_precision"] == pytest.approx(1 / 3)
    assert result["metrics"]["detection_recall"] == 1


def test_schema_valid_but_wrong_unit_conversion_is_wrong_repair():
    source = pd.DataFrame({"weight": ["1500 g", 1.25, "lightweight"]}, dtype=object)
    expected = pd.DataFrame({"weight": [1.5, 1.25, "lightweight"]}, dtype=object)
    actual = pd.DataFrame({"weight": [1500, 2, 1]}, dtype=object)
    result = evaluate_cleaning(
        source,
        expected,
        actual,
        report(
            (0, "weight", "applied", 1500), (1, "weight", "applied", 2), (2, "weight", "applied", 1)
        ),
        errors={(0, "weight"), (2, "weight")},
        abstain_cells={(2, "weight")},
    )
    assert result["counts"]["correct_repairs"] == 0
    assert result["counts"]["incorrect_repairs"] == 1
    assert result["counts"]["false_edits"] == 1
    assert result["counts"]["expected_abstentions_violated"] == 1
    assert result["metrics"]["repair_accuracy"] == 0
    assert result["metrics"]["false_edit_rate"] == 1


def test_actual_changes_are_scored_even_without_matching_report():
    source = pd.DataFrame({"value": ["8 GB", "rare"]})
    expected = pd.DataFrame({"value": [8, "rare"]})
    actual = pd.DataFrame({"value": [8, "common"]})
    result = evaluate_cleaning(source, expected, actual, report(), errors={(0, "value")})
    assert result["counts"]["correct_repairs"] == 1
    assert result["counts"]["false_edits"] == 1
    assert result["counts"]["detection_fn"] == 1
    assert result["metrics"]["repair_accuracy"] == 1
    assert result["metrics"]["correct_repair_rate"] == 1


def test_detection_only_labels_do_not_become_repair_failures():
    source = pd.DataFrame({"date": ["2024-01-01"]})
    result = evaluate_cleaning(
        source,
        source.copy(),
        source.copy(),
        report((0, "date", "review_required", None)),
        errors={(0, "date")},
    )
    assert result["counts"]["detection_only_cells"] == 1
    assert result["counts"]["repairable_cells"] == 0
    assert result["counts"]["review_cells"] == 1
    assert result["metrics"]["correct_repair_rate"] is None
    assert result["metrics"]["false_edit_rate"] is None


def test_missing_values_equivalent_but_bool_and_numeric_text_are_not():
    source = pd.DataFrame({"value": [None, "1", "true"]}, dtype=object)
    expected = pd.DataFrame({"value": [None, 1, True]}, dtype=object)
    actual = pd.DataFrame({"value": [float("nan"), 1.0, 1]}, dtype=object)
    result = evaluate_cleaning(
        source, expected, actual, report(), errors={(1, "value"), (2, "value")}
    )
    assert result["counts"]["edited_cells"] == 2
    assert result["counts"]["correct_repairs"] == 1
    assert result["counts"]["incorrect_repairs"] == 1
    assert result["metrics"]["repair_accuracy"] == 0.5


def test_identity_or_invalid_report_proposals_do_not_create_detections():
    source = pd.DataFrame({"value": [5]})
    result = evaluate_cleaning(
        source,
        source.copy(),
        source.copy(),
        report(
            (0, "value", "rejected", 5),
            (None, "value", "rejected", 6),
            (99, "value", "applied", 6),
            (0, "absent", "flagged", None),
        ),
        errors=set(),
    )
    assert result["counts"]["detected_cells"] == 0
    assert result["counts"]["invalid_report_rows"] == 3
    assert result["metrics"]["detection_precision"] is None
    assert result["metrics"]["detection_recall"] is None


@pytest.mark.parametrize("bad", ["index", "columns", "length"])
def test_changed_frame_structure_raises(bad):
    source = pd.DataFrame({"value": [1]}, index=[42])
    actual = source.copy()
    if bad == "index":
        actual.index = [0]
    elif bad == "columns":
        actual.columns = ["other"]
    else:
        actual = pd.DataFrame({"value": [1, 2]}, index=[42, 43])
    with pytest.raises(ValueError, match="index|columns|shape"):
        evaluate_cleaning(source, source.copy(), actual, report(), errors=set())


@pytest.mark.parametrize(
    "errors,abstain,expected",
    [
        ({(2, "value")}, set(), [1]),
        ({(0, "other")}, set(), [1]),
        (set(), {(0, "value")}, [1]),
        (set(), set(), [2]),
        ({(0, "value")}, {(0, "value")}, [2]),
    ],
)
def test_inconsistent_labels_raise(errors, abstain, expected):
    source = pd.DataFrame({"value": [1]})
    with pytest.raises(ValueError):
        evaluate_cleaning(
            source,
            pd.DataFrame({"value": expected}),
            source.copy(),
            report(),
            errors=errors,
            abstain_cells=abstain,
        )


def test_aggregation_uses_raw_denominators_instead_of_mean_percentages():
    source = pd.DataFrame({"value": ["bad", "good", "good", "good"]})
    expected = pd.DataFrame({"value": ["fixed", "good", "good", "good"]})
    first = evaluate_cleaning(
        source,
        expected,
        expected.copy(),
        report((0, "value", "applied", "fixed")),
        errors={(0, "value")},
    )
    second = evaluate_cleaning(
        source,
        expected,
        source.copy(),
        report(
            (1, "value", "flagged", None),
            (2, "value", "flagged", None),
            (3, "value", "flagged", None),
        ),
        errors={(0, "value")},
    )
    result = aggregate_evaluations([first, second])
    assert result["counts"]["detection_tp"] == 1
    assert result["counts"]["detection_fp"] == 3
    assert result["metrics"]["detection_precision"] == 0.25
    assert result["metrics"]["detection_recall"] == 0.5
    assert result["metrics"]["correct_repair_rate"] == 0.5


def load_runner():
    path = Path(__file__).parents[1] / "benchmarks" / "benchmark_cleaning.py"
    spec = importlib.util.spec_from_file_location("benchmark_cleaning", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_runner_is_no_op_baseline_not_model_validation(monkeypatch, capsys):
    import khipu_weave.backend

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline benchmark must not load environment credentials")

    monkeypatch.setattr(khipu_weave.backend.ChatBackend, "from_env", forbidden)
    runner = load_runner()
    assert runner.main(["--max-cases", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "offline_no_op_baseline"
    assert result["model_validation"] is False
    assert len(result["runs"]) == 2
    assert result["aggregate"]["counts"]["edited_cells"] == 0
    assert result["aggregate"]["metrics"]["correct_repair_rate"] == 0


def test_fixture_labels_cover_each_method_and_both_domains():
    runner = load_runner()
    fixtures = runner.load_fixtures()
    assert {case["domain"] for case in fixtures} == {"books", "laptops"}
    assert {case["operation"] for case in fixtures} == {"categories", "formats", "detect", "repair"}
    total = 0
    for case in fixtures:
        source, expected, errors, abstain = runner.case_frames(case)
        result = evaluate_cleaning(
            source,
            expected,
            source.copy(),
            report(),
            errors=errors,
            abstain_cells=abstain,
            columns=list(case["schema"]),
        )
        total += result["counts"]["total_cells"]
    assert 24 <= total <= 40


def test_cli_filters_and_refuses_output_overwrite(tmp_path, capsys):
    runner = load_runner()
    destination = tmp_path / "result.json"
    args = ["--domain", "books", "--operations", "detect", "--output", str(destination)]
    assert runner.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["runs"]) == 1
    assert result["runs"][0]["domain"] == "books"
    assert result["runs"][0]["operation"] == "detect"
    original = destination.read_text()
    with pytest.raises(SystemExit):
        runner.main(args)
    assert destination.read_text() == original


def test_numpy_scalars_preserve_exact_large_integer_and_boolean_semantics():
    source = pd.DataFrame({"quantity": ["9007199254740993"]})
    expected = pd.DataFrame({"quantity": [9007199254740993]})
    actual = pd.DataFrame({"quantity": [9007199254740992.0]})
    result = evaluate_cleaning(source, expected, actual, report(), errors={(0, "quantity")})
    assert result["counts"]["correct_repairs"] == 0
    assert result["counts"]["incorrect_repairs"] == 1

    source = pd.DataFrame({"enabled": ["true"]})
    expected = pd.DataFrame({"enabled": [True]}, dtype=object)
    actual = pd.DataFrame({"enabled": [True]})
    result = evaluate_cleaning(source, expected, actual, report(), errors={(0, "enabled")})
    assert result["counts"]["correct_repairs"] == 1


def test_offline_repeat_consistency_does_not_wait_or_call_provider(monkeypatch, capsys):
    runner = load_runner()
    monkeypatch.setattr(runner.time, "sleep", lambda _: pytest.fail("Offline runs must not wait"))
    assert runner.main(["--max-cases", "1", "--repeats", "2", "--delay-seconds", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["requests"] == 0
    assert result["consistency"] == [
        {"case": "books_categories", "completed_repeats": 2, "identical_outputs_and_findings": True}
    ]


def test_datetime_schema_accepts_equivalent_iso_outputs_without_parsing_other_strings():
    source = pd.DataFrame({"published": ["31/12/2024"], "identifier": ["raw"]})
    expected = pd.DataFrame({"published": ["2024-12-31"], "identifier": ["2024-12-31"]})
    actual = pd.DataFrame(
        {"published": ["2024-12-31T00:00:00"], "identifier": ["2024-12-31T00:00:00"]}
    )
    result = evaluate_cleaning(
        source,
        expected,
        actual,
        report(),
        errors={(0, "published"), (0, "identifier")},
        schema={"published": {"type": "datetime"}, "identifier": {"type": "string"}},
    )
    assert result["counts"]["correct_repairs"] == 1
    assert result["counts"]["incorrect_repairs"] == 1
    exact_result = evaluate_cleaning(
        source, expected, actual, report(), errors={(0, "published"), (0, "identifier")}
    )
    assert exact_result["counts"]["correct_repairs"] == 0


@pytest.mark.parametrize(
    "expected_value,actual_value,correct",
    [
        ("2024-12-31T00:00:00Z", "2024-12-31T01:00:00+01:00", True),
        ("2024-12-31T00:00:00+00:00", "2024-12-31T00:00:00+01:00", False),
        ("2024-12-31", "2024-12-31T00:00:01", False),
        ("2024-12-31", "2024-12-30T23:59:59", False),
        ("2024-12-31", "2024-12-31T00:00:00Z", False),
    ],
)
def test_datetime_equality_requires_same_instant_and_compatible_timezone(
    expected_value, actual_value, correct
):
    source = pd.DataFrame({"published": ["unformatted"]})
    result = evaluate_cleaning(
        source,
        pd.DataFrame({"published": [expected_value]}),
        pd.DataFrame({"published": [actual_value]}),
        report(),
        errors={(0, "published")},
        schema={"published": {"type": "datetime"}},
    )
    assert result["counts"]["correct_repairs"] == int(correct)
    assert result["counts"]["incorrect_repairs"] == int(not correct)


def test_invalid_date_rollover_is_not_equivalent_and_valid_date_flags_still_count():
    source = pd.DataFrame({"published": ["2024-02-30", "2024-02-29"]})
    actual = pd.DataFrame({"published": ["2024-03-01", "2024-02-29T00:00:00"]})
    result = evaluate_cleaning(
        source,
        source.copy(),
        actual,
        report((0, "published", "applied", "2024-03-01"), (1, "published", "flagged", None)),
        errors={(0, "published")},
        abstain_cells={(0, "published")},
        schema={"published": {"type": "datetime"}},
    )
    assert result["counts"]["expected_abstentions_violated"] == 1
    assert result["counts"]["unsupported_dirty_edits"] == 1
    assert result["counts"]["correct_repairs"] == 0
    assert result["counts"]["detection_fp"] == 1
    assert result["counts"]["false_edits"] == 0
    preserved = evaluate_cleaning(
        source,
        source.copy(),
        source.copy(),
        report(),
        errors={(0, "published")},
        abstain_cells={(0, "published")},
        schema={"published": {"type": "datetime"}},
    )
    assert preserved["counts"]["edited_cells"] == 0
    assert preserved["counts"]["expected_abstentions_preserved"] == 1


def test_live_report_audits_scored_cells_and_safe_settings_without_targets(
    monkeypatch, tmp_path, capsys
):
    from khipu_weave import ChatBackend

    runner = load_runner()
    case = next(case for case in runner.load_fixtures() if case["id"] == "books_date_formats")
    case["exclude_columns"] = ["target"]
    for records in (case["source"], case["expected"]):
        for row in records:
            row["target"] = "excluded-target-must-not-appear"
    fixture_path = tmp_path / "fixture.json"
    fixture_path.write_text(json.dumps({"format_version": 1, "cases": [case]}))
    monkeypatch.setattr(
        ChatBackend,
        "from_env",
        lambda: ChatBackend(
            base_url="http://localhost", model="test-model", api_key_env="DO_NOT_LOG_KEY_ENV"
        ),
    )

    def infer(self, *, system, payload):
        assert "target" not in payload["records"][0]
        assert "expected" not in payload and "errors" not in payload
        return {
            "changes": [
                {
                    "row": 0,
                    "column": "published",
                    "value": "2024-12-31T00:00:00",
                    "reason": "Declared date format",
                    "evidence": [{"column": "published", "value": "31/12/2024"}],
                }
            ],
            "issues": [
                {"row": 2, "column": "published", "reason": "Impossible date"},
                {"row": 3, "column": "published", "reason": "Missing year"},
            ],
        }

    monkeypatch.setattr(ChatBackend, "complete", infer)
    output_path = tmp_path / "result.json"
    assert (
        runner.main(["--live", "--fixtures", str(fixture_path), "--output", str(output_path)]) == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["backend"]["model"] == "test-model"
    assert result["backend"]["max_retries"] == 0
    assert result["backend"]["timeout_seconds"] == 45
    assert "api_key_env" not in result["backend"]
    assert "base_url" not in result["backend"]
    assert result["runs"][0]["evaluation"]["counts"]["correct_repairs"] == 1
    assert result["runs"][0]["scored_columns"] == ["published"]
    assert result["runs"][0]["cleaned_records"][0] == {"published": "2024-12-31T00:00:00"}
    assert result["runs"][0]["findings"][0]["status"] == "applied"
    assert "excluded-target-must-not-appear" not in output_path.read_text()
    assert "DO_NOT_LOG_KEY_ENV" not in output_path.read_text()
