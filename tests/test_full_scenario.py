import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))


def test_pair_scoring_includes_missed_candidates_and_false_matches():
    score = importlib.import_module("scenarios.scoring").pair_metrics
    result = score({(0, 1), (0, 2)}, {(0, 1), (1, 3)})
    assert result == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5}


def test_imputation_policy_success_is_separate_from_hidden_value_accuracy():
    score = importlib.import_module("scenarios.scoring").imputation_metrics
    result = score(
        pd.DataFrame({"x": [3, 3]}),
        [{"row": 0, "column": "x", "truth": 7}, {"row": 1, "column": "x", "truth": 3}],
    )
    assert result["mae"] == 2
    assert result["exact_rate"] == 0.5


def test_fixture_manifest_covers_every_public_transformer_and_preserves_negative_cases():
    runner = importlib.import_module("scenarios.runner")
    cases = runner.load_cases()
    functions = {name for case in cases for name in case["covers"]}
    import khipu_weave

    # The scenario fixtures compare row-preserving transformations. Synthetic
    # row augmentation changes the row count and is covered by
    # tests/test_augmentation.py instead. make_pipeline is a factory, not a
    # transformer covered by scenario fixtures.
    assert set(khipu_weave.__all__) - functions == {
        "ChatBackend",
        "FallbackBackend",
        "BackendError",
        "make_pipeline",
        "LLMSyntheticExampleAugmenter",
        "LLMFeatureAdder",
    }
    assert any(case.get("hidden_values") for case in cases)
    assert any(case["kind"] == "near_duplicates" for case in cases)


def test_offline_runner_does_not_load_environment_or_claim_model_quality(tmp_path, monkeypatch):
    runner = importlib.import_module("scenarios.runner")
    monkeypatch.setattr(
        "khipu_weave.FallbackBackend.from_env", lambda: pytest.fail("Offline must not load .env")
    )
    result = runner.run_suite(tmp_path / "scenario", run_unit_tests=False)
    assert result["live"] is False
    assert result["error_cases"] == 0
    assert result["functional_failures"] == 0
    assert result["coverage"]["LLMDuplicateReviewer"]["scenario_status"] == "skipped"
    assert result["coverage"]["LLMErrorDetector"]["scenario_status"] == "skipped"
    assert all(r["http_attempts"] == 0 for r in result["cases"])
    assert any(r["quality_status"] == "needs_review" for r in result["cases"])
    assert (tmp_path / "scenario/report.html").exists()
    with pytest.raises(FileExistsError):
        runner.run_suite(tmp_path / "scenario", run_unit_tests=False)


def test_actual_http_budget_is_checked_before_another_provider_call():
    runner = importlib.import_module("scenarios.runner")

    class Transport:
        fallback_model = None

        def __init__(self):
            self.request_log = []

        def complete(self, **kwargs):
            self.request_log.append({"status_code": 200})
            return {}

    transport = Transport()
    backend = runner.BudgetBackend(transport, 1)
    backend.complete(system="", payload={})
    with pytest.raises(runner.RequestBudgetExceeded):
        backend.complete(system="", payload={})
    assert len(transport.request_log) == 1


def test_failed_live_configuration_is_reported_without_claiming_model_measurement(
    tmp_path, monkeypatch
):
    runner = importlib.import_module("scenarios.runner")

    def fail():
        raise ValueError("SECRET_BACKEND_DETAIL")

    monkeypatch.setattr("khipu_weave.FallbackBackend.from_env", fail)
    result = runner.run_suite(tmp_path / "scenario", live=True, run_unit_tests=False)
    assert result["model_quality_measured"] is False
    assert result["all_scenarios_completed"] is False
    assert result["error_cases"] > 0
    assert "SECRET_BACKEND_DETAIL" not in (tmp_path / "scenario/summary.json").read_text(
        encoding="utf-8"
    )


def test_csv_protected_fields_compare_to_original_serialization_without_weakening_id_checks():
    score = importlib.import_module("scenarios.scoring").output_checks
    source = pd.DataFrame({"ID": ["001"], "Price": [1000], "x": [2]}, dtype=object)
    actual = pd.DataFrame({"ID": ["001"], "Price": ["1000"], "x": [2]}, dtype=object)
    serialized = pd.DataFrame({"ID": ["001"], "Price": ["1000"], "x": ["2"]}, dtype=object)
    checks, mismatches = score(source, actual, source, {}, ["ID", "Price"], serialized)
    assert checks["expected_output"] and checks["protected_columns"] and not mismatches
    actual.loc[0, "ID"] = "1"
    checks, _ = score(source, actual, source, {}, ["ID", "Price"], serialized)
    assert checks["protected_columns"] is False
