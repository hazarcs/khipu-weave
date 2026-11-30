"""Execute the notebook cells with real transformers and controlled model replies."""

import json
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from khipu_weave import _example_data

pytest.importorskip("IPython")
nbformat = pytest.importorskip("nbformat")

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / "benchmarks" / "notebooks" / "01_books_full_benchmark.ipynb",
    ROOT / "notebooks" / "02_clean_any_csv.ipynb",
]
QUICKSTART = ROOT / "notebooks" / "00_quickstart.ipynb"


@pytest.mark.parametrize("case", ["shared-features", "target-suggestion", "missing-value"])
def test_quickstart_runs_a_controlled_augmentation_comparison(
    capsys, monkeypatch, case, books_dataset
):
    pytest.importorskip("imblearn")
    from khipu_weave import ChatBackend

    class Backend:
        discoveries = 0
        cleaning_plans = 0
        featured_rows = 0
        synthetic_rows = 0

        def complete(self, *, system, payload):
            if payload.get("operation") == "discover":
                self.cleaning_plans += 1
                return {
                    "schema": {"Name": {"type": "string"}},
                    "constraints": [],
                    "reason": "Preserve the book title",
                }

            if payload.get("operation") == "augment":
                records = []
                for _ in range(payload["n_requested"]):
                    self.synthetic_rows += 1
                    records.append(
                        {**payload["examples"][0], "Name": f"Synthetic {self.synthetic_rows}"}
                    )
                return {"records": records}

            if "existing_columns" in payload:
                self.discoveries += 1
                names = ["Subgenre"] if case != "target-suggestion" else [" gEnRe ", "Subgenre"]
                return {"features": [{"name": name, "reason": "Test feature"} for name in names]}

            if "requested_features" in payload:
                assert payload["requested_features"] == ["Subgenre"]
                self.featured_rows += len(payload["rows"])
                return {
                    "features": [
                        {
                            "row": row["row"],
                            "Subgenre": None
                            if case == "missing-value" and row["row"] % 2 == 0
                            else "Historical Fiction",
                        }
                        for row in payload["rows"]
                    ]
                }

            return {"changes": [], "issues": []}

    backend = Backend()
    notebook_root = books_dataset.parent.parent
    (notebook_root / "pyproject.toml").touch()
    notebook_directory = notebook_root / "notebooks"
    notebook_directory.mkdir()
    monkeypatch.chdir(notebook_directory)
    monkeypatch.setattr(ChatBackend, "from_env", lambda **kwargs: backend)
    monkeypatch.setattr("IPython.display.display", lambda value: None)
    requested_paths = []

    def load_books(path):
        requested_paths.append(path)
        return books_dataset

    monkeypatch.setattr(_example_data, "books_csv_path", load_books)
    notebook = nbformat.read(QUICKSTART, as_version=4)
    nbformat.validate(notebook)
    run = {}
    for number, cell in enumerate(notebook.cells, 1):
        if cell.cell_type == "code":
            assert cell.outputs == [] and cell.execution_count is None
            exec(compile(cell.source, f"{QUICKSTART} cell {number}", "exec"), run)

    assert requested_paths == [None]
    assert backend.discoveries == backend.cleaning_plans == 1
    assert backend.featured_rows == 550
    assert len(run["raw_predictions"]) == 138
    assert set(run["raw_predictions"]) == {"Fiction", "Non Fiction"}
    assert list(run["raw_baseline"].feature_names_in_) == list(run["X_train"].columns)
    assert isinstance(run["raw_baseline"].steps[-1][1], run["RandomForestClassifier"])
    assert len(run["predictions_without_augmentation"]) == 138
    assert len(run["predictions_with_augmentation"]) == 138
    sampler = run["pipeline_with_augmentation"].named_steps["llm_synthetic_example_augmenter"]
    assert sampler.n_synthetic_ == backend.synthetic_rows == 20
    assert "Raw-data Random Forest accuracy:" in capsys.readouterr().out


@pytest.fixture
def notebook_code():
    module = ModuleType("books_notebook")
    document = nbformat.read(NOTEBOOKS[0], as_version=4)
    exec(document.cells[1].source, vars(module))
    for cell in document.cells:
        if (
            "utilities" in cell.metadata.get("tags", [])
            and "def duplicate_probe" not in cell.source
        ):
            exec(cell.source, vars(module))
    return module


def books(path, rows=120):
    frame = pd.DataFrame(
        {
            "Name": [f"Book {i // 2}" for i in range(rows)],
            "Author": [f"Author {i // 2}" for i in range(rows)],
            "User Rating": [4.5] * rows,
            "Reviews": [1000 + i * 10 for i in range(rows)],
            "Price": [99] * rows,
            "Year": [2010 + i % 2 for i in range(rows)],
            "Genre": ["Fiction", "Non Fiction"] * (rows // 2),
        }
    )
    frame.to_csv(path, index=False)
    return frame


class Model:
    model = "controlled-test-double"
    max_retries = 0

    def __init__(self):
        self.request_log = []

    def complete(self, *, system, payload):
        serialized = json.dumps(payload)
        assert "PRIVATE_TARGET" not in serialized
        if payload["operation"] == "discover":
            assert "Price" in serialized
        assert "expected_records" not in serialized and "abstain_cells" not in serialized
        self.request_log.append(
            {"model": self.model, "outcome": "success", "operation": payload["operation"]}
        )
        if payload.get("stage") == "review":
            decisions = []
            for item in payload["review_focus"]:
                spec = payload["proposed_plan"]["schema"][item["column"]]
                decision = {
                    "column": item["column"],
                    "reason": "Retain the controlled test rule",
                }
                for field in item["fields"]:
                    default = (
                        []
                        if field in {"source_columns", "numeric_formats"}
                        else ("." if field == "decimal" else None)
                    )
                    decision[field] = spec.get(field, default)
                decisions.append(decision)
            return {"decisions": decisions}
        if payload["operation"] == "discover":
            return {
                "schema": {
                    "Name": {"type": "string"},
                    "Author": {"type": "string"},
                    "User Rating": {"type": "number", "minimum": 0, "maximum": 5},
                    "Reviews": {
                        "type": "integer",
                        "minimum": 0,
                        "decimal": ".",
                        "thousands": ",",
                        "source_columns": ["Reference Notes"],
                    },
                    "Year": {"type": "integer"},
                    "Price": {
                        "type": "integer",
                        "minimum": 0,
                        "numeric_formats": [{"decimal": ","}],
                        "source_columns": ["Reference Notes"],
                    },
                    "Reference Notes": {"type": "string", "missing_policy": "ignore"},
                },
                "constraints": [],
                "reason": "Controlled test reply, not a real model",
            }
        return {"changes": [], "issues": []}


def execute(path, root, source, *, backend=None, preview=False):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.outputs == [] and cell.execution_count is None
        exec(compile(cell.source, str(path), "exec"), namespace)
        if "MAX_REQUESTS = " in cell.source:
            namespace.update(ROOT=root, RUN_LIVE=backend is not None, SHOW_EDIT_PREVIEW=preview)
            if source is not None:
                namespace["DATASET"] = source
        if "backend = None" in cell.source and backend is not None:
            namespace["backend"] = backend
    return namespace


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
@pytest.mark.parametrize("use_upstream", [False, True], ids=["local-csv", "upstream"])
def test_offline_notebook_runs_each_cell_without_provider_access(
    tmp_path, monkeypatch, path, use_upstream
):
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    from khipu_weave import ChatBackend

    def forbidden(*args, **kwargs):
        pytest.fail("Offline execution accessed the provider")

    monkeypatch.setattr(ChatBackend, "from_env", forbidden)
    source = tmp_path / "books.csv"
    frame = books(source)
    frame["Name"] = "ROW_SECRET"
    frame["Genre"] = "PRIVATE_TARGET"
    frame.to_csv(source, index=False)

    def load_books(path_override):
        assert path_override is None
        return source

    if use_upstream:
        monkeypatch.setattr(_example_data, "books_csv_path", load_books)

    run = execute(path, tmp_path, None if use_upstream else source)
    assert run["current"].Genre.tolist() == frame.Genre.tolist()
    assert (run["run_dir"] / "cleaned.csv").exists()
    assert (run["run_dir"] / "shareable_summary.html").exists()
    if path == NOTEBOOKS[0]:
        assert len(run["errors"]) == 72
        assert run["flag_scores"]["Sum checks"]["precision"] == 1
        assert run["estimates"]["most_frequent"]["Unresolved"] == 0
    rendered = " ".join(str(output) for output in shown)
    assert not any(secret in rendered for secret in ["ROW_SECRET", "PRIVATE_TARGET", str(tmp_path)])


def test_live_benchmark_composes_semantic_stages_and_compares_scores(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    source = tmp_path / "books.csv"
    frame = books(source)
    frame["Genre"] = "PRIVATE_TARGET"
    frame.to_csv(source, index=False)

    run = execute(NOTEBOOKS[0], tmp_path, source, backend=Model(), preview=True)
    assert run["current"].Genre.tolist() == frame.Genre.tolist()
    assert run["scores"].loc["Correct repairs"].tolist() == [0, 48]
    assert "Changed feature values" in " ".join(str(item) for item in shown)
    previews = [item for item in shown if isinstance(item, pd.DataFrame) and "Row position" in item]
    assert len(previews) == 1
    assert len(previews[0]) == 10
    assert "Genre" not in previews[0]["Column"].values


def test_budget_stops_before_an_extra_request(notebook_code):
    BudgetBackend = notebook_code.BudgetBackend

    class Inner:
        max_retries = 0
        request_log = []

        def complete(self, **kwargs):
            self.request_log.append({"outcome": "success"})
            return {}

    inner = Inner()
    backend = BudgetBackend(inner, max_requests=1)
    backend.complete(system="", payload={})
    with pytest.raises(RuntimeError):
        backend.complete(system="", payload={})
    assert len(inner.request_log) == 1


def test_request_budget_survives_backend_recreation(tmp_path, notebook_code):
    BudgetBackend = notebook_code.BudgetBackend

    class Inner:
        max_retries = 0

        def __init__(self):
            self.request_log = []

        def complete(self, **kwargs):
            self.request_log.append({"outcome": "success"})
            return {}

    ledger = tmp_path / "requests.json"
    first = BudgetBackend(Inner(), max_requests=1, ledger_path=ledger)
    first.complete(system="", payload={})
    second = BudgetBackend(Inner(), max_requests=1, ledger_path=ledger)
    with pytest.raises(RuntimeError):
        second.complete(system="", payload={})
    assert len(second.request_log) == 1
