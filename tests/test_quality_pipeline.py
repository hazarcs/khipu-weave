import json

import pandas as pd
import pytest

from khipu_weave.cleaning_pipeline import run_pipeline
from khipu_weave.quality_pipeline import QualityStages


class NoCalls:
    def complete(self, **kwargs):
        raise AssertionError("No inference needed for these declared rules")


def test_configured_identifier_imputation_fails_before_inference_or_output(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"SKU": ["A", None], "value": [1, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Identifiers"):
        run_pipeline(
            path,
            tmp_path / "run",
            backend=NoCalls(),
            quality={"roles": {"SKU": "identifier"}, "imputation": {"SKU": "most_frequent"}},
        )
    assert not (tmp_path / "run").exists()


def test_imputation_respects_explicit_role_override_over_schema_role():
    source = pd.DataFrame({"value": [1, None, 3]})
    schema = {"value": {"type": "number", "role": "identifier"}}
    stages = QualityStages(
        source,
        [],
        {"roles": {"value": "quantity"}, "imputation": {"value": "median"}},
        "apply",
    )
    result = stages.finish(source, schema, NoCalls())
    assert result.value.tolist() == [1, 2, 3]
    assert schema["value"]["role"] == "identifier"


def test_runner_integrates_quality_reports_preserves_rows_and_exclusions(tmp_path):
    path = tmp_path / "input.csv"
    out = tmp_path / "run"
    pd.DataFrame(
        {
            "name": [" A ", "A", "B", "C", "D", "E"],
            "value": ["10", "10", "11", "12", "13", "999"],
            "target": ["PRIVATE"] * 6,
        }
    ).to_csv(path, index=False)
    summary = run_pipeline(
        path,
        out,
        schema={"value": {"type": "integer"}},
        backend=NoCalls(),
        deterministic=True,
        operations=("formats",),
        target="target",
        delay_seconds=0,
        quality={"duplicate_columns": ["name", "value"], "outlier_columns": ["value"]},
    )
    result = pd.read_csv(out / "cleaned.csv")
    assert len(result) == 6 and result.name.tolist() == ["A", "A", "B", "C", "D", "E"]
    assert result.target.eq("PRIVATE").all()
    assert summary["quality"]["duplicate_groups"] >= 1
    assert summary["quality"]["outlier_candidates"] == 1
    for name in [
        "quality_profile.json",
        "quality_findings.csv",
        "duplicates.csv",
        "near_duplicates.csv",
    ]:
        assert (out / name).exists()
    assert "PRIVATE" not in (out / "quality_profile.json").read_text(encoding="utf-8")
    assert "Data quality" in (out / "report.html").read_text(encoding="utf-8")


def test_runner_optional_imputation_is_labeled_and_propose_remains_unchanged(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"value": ["1", "3", None]}).to_csv(path, index=False)
    settings = {"imputation": {"value": "median"}}
    summary = run_pipeline(
        path,
        tmp_path / "apply",
        backend=NoCalls(),
        schema={"value": {"type": "integer"}},
        deterministic=True,
        operations=("formats",),
        delay_seconds=0,
        quality=settings,
    )
    assert pd.read_csv(tmp_path / "apply/cleaned.csv").value.tolist() == [1, 3, 2]
    findings = pd.read_csv(tmp_path / "apply/findings.csv")
    assert findings.query('operation == "imputation"').verification.tolist() == ["estimated"]
    run_pipeline(
        path,
        tmp_path / "propose",
        backend=NoCalls(),
        schema={"value": {"type": "integer"}},
        deterministic=True,
        operations=("formats",),
        delay_seconds=0,
        quality=settings,
        mode="propose",
    )
    pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(tmp_path / "propose/cleaned.csv"))
    assert summary["quality"]["imputed_cells"] == 1


def test_invalid_quality_settings_fail_before_api_or_output_directory(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        run_pipeline(path, tmp_path / "bad", backend=NoCalls(), quality={"delete_everything": True})
    assert not (tmp_path / "bad").exists()


def test_quality_can_be_disabled_for_legacy_runner_behavior(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"x": [" A "]}).to_csv(path, index=False)
    summary = run_pipeline(
        path,
        tmp_path / "run",
        backend=NoCalls(),
        schema={"x": {"type": "string"}},
        deterministic=True,
        operations=("formats",),
        delay_seconds=0,
        quality=False,
    )
    assert pd.read_csv(tmp_path / "run/cleaned.csv").x.tolist() == [" A "]
    assert summary["quality"]["enabled"] is False


def test_schema_identifier_roles_protect_initial_text_before_any_cleanup(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"SKU": [" A ", "B"]}).to_csv(path, index=False)
    run_pipeline(
        path,
        tmp_path / "run",
        schema={"SKU": {"type": "string", "role": "identifier"}},
        operations=("formats",),
        deterministic=True,
        backend=NoCalls(),
        delay_seconds=0,
    )
    assert pd.read_csv(tmp_path / "run/cleaned.csv").SKU.tolist() == [" A ", "B"]


def test_final_profiles_and_consistency_include_the_effect_of_imputation(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame({"total": [7, 5], "a": [4, 4], "b": [3, None]}).to_csv(path, index=False)
    settings = {
        "imputation": {"b": "median"},
        "sum_rules": [{"name": "sum", "total": "total", "parts": ["a", "b"]}],
    }
    run_pipeline(
        path,
        tmp_path / "run",
        schema={c: {"type": "number"} for c in ["total", "a", "b"]},
        operations=("formats",),
        deterministic=True,
        backend=NoCalls(),
        delay_seconds=0,
        quality=settings,
    )
    profile = json.loads((tmp_path / "run/quality_profile.json").read_text())
    assert profile["after"]["columns"]["b"]["missing"] == 0
    findings = pd.read_csv(tmp_path / "run/quality_findings.csv")
    assert findings.query('operation == "consistency" and row_position == 1').status.tolist() == [
        "flagged"
    ]
