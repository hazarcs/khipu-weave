import copy
import json

import pandas as pd
import pytest

from khipu_weave.backend import BackendError
from khipu_weave.cleaning_pipeline import main, run_pipeline


class ToyBackend:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def complete(self, *, system, payload):
        self.calls.append(copy.deepcopy(payload))
        if self.fail:
            raise BackendError("Provider error with private details", status_code=429)
        if payload["operation"] == "discover":
            return {
                "schema": {
                    "genre": {
                        "type": "string",
                        "categories": ["Fiction", "Poetry"],
                        "aliases": {"ficton": "Fiction"},
                    },
                    "duration": {"type": "integer", "unit": "minutes"},
                },
                "constraints": [],
                "reason": "Canonical genres and minutes",
            }
        changes = []
        for i, row in enumerate(payload["records"]):
            for col, original in row.items():
                value = None
                if payload["operation"] == "categories" and original == "ficton":
                    value = "Fiction"
                if (
                    payload["operation"] == "formats"
                    and col == "duration"
                    and isinstance(original, str)
                ):
                    value = int(original.split()[0]) * (60 if "hour" in original else 1)
                if value is not None:
                    changes.append(
                        {
                            "row": i,
                            "column": col,
                            "value": value,
                            "reason": "Normalize",
                            "evidence": [{"column": col, "value": original}],
                        }
                    )
        return {"changes": changes, "issues": []}


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "genre": ["ficton", "Poetry", "Fiction"],
            "duration": ["2 hours", "30 minutes", "1 hour"],
            "target": ["PRIVATE"] * 3,
        }
    ).to_csv(path, index=False)
    return path


def test_pipeline_writes_all_outputs_and_runs_every_operation(source, tmp_path):
    before = source.read_bytes()
    backend = ToyBackend()
    out = tmp_path / "results"
    summary = run_pipeline(source, out, backend=backend, target="target", delay_seconds=0)
    assert summary["status"] == "complete"
    assert summary["accuracy"]["status"] == "not_measured"
    assert summary["final_changed_cells"] == 4
    assert source.read_bytes() == before
    assert "PRIVATE" not in str(backend.calls)
    assert summary["operations"] == ["categories", "formats", "detect", "repair"]
    # Rules learned during discovery cover the toy's categories/formats. Repair
    # has nothing left to do; only contextual detection needs a model request.
    assert {call["operation"] for call in backend.calls} == {"discover", "detect"}
    for name in [
        "cleaned.csv",
        "cleaning_plan.json",
        "changes.csv",
        "findings.csv",
        "fit_findings.csv",
        "unresolved.csv",
        "summary.json",
        "requests.json",
        "report.html",
    ]:
        assert (out / name).exists()
    assert "<details>" in (out / "report.html").read_text(encoding="utf-8")
    assert "Final changed cells" in (out / "report.html").read_text(encoding="utf-8")
    result = pd.read_csv(out / "cleaned.csv")
    assert result.duration.tolist() == [120, 30, 60]
    assert result.target.tolist() == ["PRIVATE"] * 3
    assert len(pd.read_csv(out / "changes.csv")) == 4


def test_labels_measure_actual_accuracy_and_are_not_sent_to_llm(source, tmp_path):
    truth = {
        "expected_records": [
            {"genre": "Fiction", "duration": 120, "target": "PRIVATE"},
            {"genre": "Poetry", "duration": 30, "target": "PRIVATE"},
            {"genre": "Fiction", "duration": 60, "target": "PRIVATE"},
        ],
        "errors": [[0, "genre"], [0, "duration"], [1, "duration"], [2, "duration"]],
        "columns": ["genre", "duration"],
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(truth))
    backend = ToyBackend()
    summary = run_pipeline(
        source,
        tmp_path / "results",
        backend=backend,
        ground_truth=path,
        target="target",
        delay_seconds=0,
    )
    assert summary["accuracy"]["status"] == "measured"
    assert summary["accuracy"]["evaluation"]["counts"]["correct_repairs"] == 4
    assert summary["accuracy"]["evaluation"]["metrics"]["repair_accuracy"] == 1
    assert "expected_records" not in str(backend.calls)


def test_invalid_labels_and_existing_output_fail_before_any_calls(source, tmp_path):
    backend = ToyBackend()
    out = tmp_path / "existing"
    out.mkdir()
    with pytest.raises(FileExistsError):
        run_pipeline(source, out, backend=backend)
    labels = tmp_path / "bad.json"
    labels.write_text(json.dumps({"expected_records": [], "errors": []}))
    with pytest.raises(ValueError):
        run_pipeline(source, tmp_path / "new", backend=backend, ground_truth=labels)
    assert not backend.calls
    assert not (tmp_path / "new").exists()


def test_failure_is_documented_without_a_successful_cleaned_file(source, tmp_path):
    out = tmp_path / "failed"
    with pytest.raises(BackendError):
        run_pipeline(source, out, backend=ToyBackend(fail=True), delay_seconds=0)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["error"]["status_code"] == 429
    assert not (out / "cleaned.csv").exists()
    assert "private details" not in (out / "summary.json").read_text()


def test_propose_preserves_original_and_html_escapes_data(source, tmp_path):
    frame = pd.read_csv(source)
    frame.loc[0, "genre"] = "<script>alert(1)</script>"
    frame.to_csv(source, index=False)
    out = tmp_path / "review"
    summary = run_pipeline(source, out, backend=ToyBackend(), mode="propose", delay_seconds=0)
    assert summary["final_changed_cells"] == 0
    pd.testing.assert_frame_equal(pd.read_csv(out / "cleaned.csv"), frame)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_cli_exposes_generic_runner_without_import_api_calls(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    assert "--ground-truth" in capsys.readouterr().out


def test_cli_runs_all_steps_with_configured_backend(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "khipu_weave.cleaning_pipeline.FallbackBackend.from_env", lambda: ToyBackend()
    )
    out = tmp_path / "cli"
    assert (
        main(
            [
                "--input",
                str(source),
                "--output-dir",
                str(out),
                "--target",
                "target",
                "--delay-seconds",
                "0",
            ]
        )
        == 0
    )
    assert (out / "report.html").exists()
    assert "Accuracy: not_measured" in capsys.readouterr().out


def test_tsv_keeps_literal_na_and_identifier_zeroes(tmp_path):
    source = tmp_path / "data.tsv"
    source.write_text("genre\tid\nPoetry\t001\nNA\t002\n")
    out = tmp_path / "out"
    run_pipeline(
        source,
        out,
        backend=ToyBackend(),
        schema={"genre": {"type": "string"}},
        exclude_columns=["id"],
        delay_seconds=0,
    )
    result = pd.read_csv(out / "cleaned.csv", dtype=object, keep_default_na=False)
    assert result.id.tolist() == ["001", "002"]
    assert result.genre.tolist() == ["Poetry", "NA"]


def test_duplicate_headers_are_rejected_before_any_requests(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("genre,genre\nFiction,Poetry\n")
    backend = ToyBackend()
    with pytest.raises(ValueError):
        run_pipeline(source, tmp_path / "out", backend=backend)
    assert not backend.calls


def test_failed_final_csv_write_never_leaves_a_successful_dataset(source, tmp_path, monkeypatch):
    original = pd.DataFrame.to_csv

    def fail_final(frame, path, *args, **kwargs):
        if path.name.startswith("cleaned.csv"):
            path.write_text("partial")
            raise OSError("disk write failed")
        return original(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_final)
    out = tmp_path / "failed-write"
    with pytest.raises(OSError):
        run_pipeline(source, out, backend=ToyBackend(), delay_seconds=0)
    assert not (out / "cleaned.csv").exists()
    assert not (out / "report.html").exists()
    assert json.loads((out / "summary.json").read_text())["status"] == "failed"


def test_invalid_plan_logs_safe_local_explanation(source, tmp_path):
    class InvalidPlanBackend:
        def complete(self, *, system, payload):
            return {
                "schema": {"genre": {"type": "string", "dtype": "integer"}},
                "constraints": [],
                "reason": "Untrusted model rationale",
            }

    out = tmp_path / "invalid-plan"
    with pytest.raises(ValueError, match="Conflicting"):
        run_pipeline(source, out, backend=InvalidPlanBackend(), delay_seconds=0)
    error = json.loads((out / "summary.json").read_text())["error"]
    assert "Conflicting type and dtype" in error["message"]
    assert "Untrusted model rationale" not in str(error)


@pytest.mark.parametrize("configured_rpm,expected_rpm", [(30, 15), (10, 10)])
def test_runner_caps_actual_attempts_at_the_stricter_limit(
    source, tmp_path, monkeypatch, configured_rpm, expected_rpm
):
    import io
    from unittest.mock import patch

    from khipu_weave import ChatBackend, FallbackBackend

    now = [0.0]
    starts = []
    monkeypatch.setattr("khipu_weave.rate_limit.monotonic", lambda: now[0])
    monkeypatch.setattr(
        "khipu_weave.rate_limit.sleep", lambda seconds: now.__setitem__(0, now[0] + seconds)
    )
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "test", requests_per_minute=configured_rpm)
    )

    def send(request, timeout):
        starts.append(now[0])
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"changes": [], "issues": []}'},
                        }
                    ]
                }
            ).encode()
        )

    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = send
        summary = run_pipeline(
            source,
            tmp_path / "limited",
            backend=backend,
            schema={"genre": {"type": "string"}},
            delay_seconds=0,
            max_rpm=15,
        )
    assert len(starts) == 3
    assert summary["max_requests_per_minute"] == expected_rpm
    assert all(b - a >= 60 / expected_rpm for a, b in zip(starts, starts[1:]))
