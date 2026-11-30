import pandas as pd
import pytest

from khipu_weave.cleaning_pipeline import run_pipeline


class Planner:
    def complete(self, *, system, payload):
        if payload["operation"] == "discover":
            return {
                "schema": {
                    "code": {"type": "string", "role": "identifier"},
                    "count": {
                        "type": "integer",
                        "role": "quantity",
                        "missing_values": ["?"],
                        "nullable": True,
                    },
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "total": {"type": "number"},
                },
                "sum_rules": [{"name": "components", "total": "total", "parts": ["a", "b"]}],
                "constraints": [],
                "reason": "Explicit counts and components",
            }
        return {"changes": [], "issues": []}


def test_inferred_roles_markers_and_sum_rules_reach_the_generic_runner(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame(
        {"code": ["001", "002"], "count": ["?", "0"], "a": [1, 1], "b": [2, 2], "total": [3, 8]}
    ).to_csv(path, index=False)
    summary = run_pipeline(
        path, tmp_path / "run", backend=Planner(), operations=("formats",), delay_seconds=0
    )
    result = pd.read_csv(tmp_path / "run/cleaned.csv", dtype=object, keep_default_na=False)
    assert result.code.tolist() == ["001", "002"]
    assert result["count"].tolist() == ["", "0"]
    findings = pd.read_csv(tmp_path / "run/quality_findings.csv")
    assert findings.query('operation == "consistency"').row_position.tolist() == [1]
    assert findings.query('operation == "consistency"').verification.tolist() == ["inferred_rule"]
    assert summary["status"] == "complete"


@pytest.mark.parametrize(
    "spec",
    [{"role": "invented"}, {"missing_values": "auto"}, {"role": "identifier", "type": "number"}],
)
def test_invalid_semantic_plan_metadata_is_rejected(spec, tmp_path):
    class Bad(Planner):
        def complete(self, *, system, payload):
            result = super().complete(system=system, payload=payload)
            if payload["operation"] == "discover":
                result["schema"]["code"].update(spec)
            return result

    path = tmp_path / "input.csv"
    pd.DataFrame({"code": ["001"], "count": ["1"], "a": [1], "b": [2], "total": [3]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError):
        run_pipeline(
            path, tmp_path / "run", backend=Bad(), operations=("formats",), delay_seconds=0
        )
