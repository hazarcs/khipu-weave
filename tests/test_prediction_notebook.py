from pathlib import Path

import pandas as pd
import pytest

from khipu_weave import _example_data, experiment_backends

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "benchmarks" / "notebooks" / "04_tabular_prediction.ipynb"


@pytest.fixture
def notebook_directory(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    directory = tmp_path / "notebooks"
    directory.mkdir()
    return directory


def run_notebook(monkeypatch, notebook_directory, settings):
    nbformat = pytest.importorskip("nbformat")
    monkeypatch.chdir(notebook_directory)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    namespace = {}
    for number, cell in enumerate(notebook.cells, 1):
        if cell.cell_type != "code":
            continue
        assert cell.outputs == [] and cell.execution_count is None
        exec(compile(cell.source, f"{NOTEBOOK} cell {number}", "exec"), namespace)
        if "parameters" in cell.metadata.get("tags", []):
            namespace.update(
                CLEANING={"enabled": False},
                FEATURES={"enabled": False},
                AUGMENTATION={"enabled": False},
                USE_CACHE=False,
                ALLOW_LIVE=False,
            )
            namespace.update(settings)
    return namespace


@pytest.mark.parametrize(
    ("dataset", "target", "metrics", "classes"),
    [
        ("books", "Genre", {"Accuracy", "Macro F1"}, {"Fiction", "Non Fiction"}),
        ("auto_mpg", "mpg", {"MAE", "R²"}, None),
        ("iris", "species", {"Accuracy", "Macro F1"}, {"setosa", "versicolor", "virginica"}),
    ],
)
def test_switching_datasets_runs_a_local_baseline(
    monkeypatch, notebook_directory, books_dataset, dataset, target, metrics, classes
):
    loaded = []

    def no_backend(*args, **kwargs):
        pytest.fail("The baseline must run without loading an LLM backend")

    def load_books(path):
        assert path is None
        loaded.append("books")
        return books_dataset

    def load_auto_mpg(path, **read_csv_options):
        assert path is None
        assert not read_csv_options
        loaded.append("auto_mpg")
        return pd.DataFrame(
            {
                "weight": [1800 + 100 * i for i in range(24)],
                "mpg": [42 - 0.8 * i for i in range(24)],
            }
        )

    monkeypatch.setattr(experiment_backends, "load_experiment_backend", no_backend)
    monkeypatch.setattr(_example_data, "books_csv_path", load_books)
    monkeypatch.setattr(_example_data, "read_auto_mpg", load_auto_mpg)
    run = run_notebook(monkeypatch, notebook_directory, {"DATASET": dataset})

    assert loaded == ([] if dataset == "iris" else [dataset])
    assert run["y_test"].name == target
    assert target not in run["X_test"].columns
    assert list(run["results"].index) == ["Baseline"]
    assert metrics <= set(run["results"].columns)
    assert len(run["predictions"]["Baseline"]) == len(run["y_test"])
    if classes is not None:
        assert set(run["y_train"]) == set(run["y_test"]) == classes


def test_custom_csv_needs_only_dataset_settings(monkeypatch, tmp_path, notebook_directory):
    source = tmp_path / "measurements.csv"
    source.write_text(
        "material,thickness,strength\n"
        + "\n".join(f"sample-{index % 2},{index},{index * 2}" for index in range(12)),
        encoding="utf-8",
    )
    run = run_notebook(
        monkeypatch,
        notebook_directory,
        {
            "DATASET": "custom",
            "CSV_PATH": source,
            "TARGET": "strength",
            "TASK": "regression",
        },
    )

    assert list(run["X_test"].columns) == ["material", "thickness"]
    assert run["y_test"].name == "strength"
    assert {"MAE", "R²"} <= set(run["results"].columns)


@pytest.mark.parametrize("sample", [False, True], ids=["features", "features-and-sampling"])
def test_notebook_feature_experiment_uses_the_same_real_test_rows(
    monkeypatch, notebook_directory, books_dataset, sample
):
    if sample:
        pytest.importorskip("imblearn")

    class ScriptedBackend:
        augmentation_calls = 0

        def complete(self, *, system, payload):
            if payload.get("operation") == "augment":
                self.augmentation_calls += 1
                assert payload["target"] == "Genre"
                assert "Demo Score" in payload["schema"]
                assert "Name" not in payload["schema"]
                assert "Author" not in payload["schema"]
                return {
                    "records": [
                        {
                            "User Rating": 4.4,
                            "Reviews": 98765,
                            "Price": 16,
                            "Year": 2015,
                            "Demo Score": 42,
                            "Genre": "Fiction",
                        }
                    ]
                }
            if "existing_columns" in payload:
                assert "Genre" not in payload["existing_columns"]
                assert payload["n_features"] == 1
                assert payload["dataset_description"] == "A collection of bestselling books"
                return {"features": [{"name": "Demo Score", "reason": "Mock feature"}]}

            assert payload["requested_features"] == ["Demo Score"]
            assert all("Genre" not in row for row in payload["rows"])
            return {
                "features": [
                    {"row": row["row"], "Demo Score": row["Year"] - 2000} for row in payload["rows"]
                ]
            }

    backend = ScriptedBackend()
    monkeypatch.setattr(
        experiment_backends, "load_experiment_backend", lambda *args, **kwargs: backend
    )
    run = run_notebook(
        monkeypatch,
        notebook_directory,
        {
            "DATASET": "books",
            "CSV_PATH": books_dataset.relative_to(notebook_directory.parent),
            "ALLOW_LIVE": True,
            "FEATURES": {
                "enabled": True,
                "n_features": 1,
                "dataset_description": "A collection of bestselling books",
            },
            "AUGMENTATION": {"enabled": sample, "n_synthetic": 1},
        },
    )

    expected_variants = ["Baseline", "1 added feature"]
    if sample:
        expected_variants.append("With synthetic examples")
    assert list(run["results"].index) == expected_variants
    assert all(len(values) == len(run["y_test"]) for values in run["predictions"].values())
    assert run["results"].loc["1 added feature", "Added feature"] == "Demo Score"
    assert run["results"].loc[expected_variants[-1], "Synthetic rows"] == int(sample)
    assert backend.augmentation_calls == int(sample)


def test_notebook_reuses_previous_feature_when_extending_cached_experiment(
    monkeypatch, tmp_path, notebook_directory, books_dataset
):
    class ScriptedBackend:
        requested = []

        def complete(self, *, system, payload):
            (feature,) = payload["requested_features"]
            self.requested.append(feature)
            return {
                "features": [
                    {"row": row["row"], feature: row["Year"] - 2000} for row in payload["rows"]
                ]
            }

    backend = ScriptedBackend()
    monkeypatch.setattr(experiment_backends, "load_experiment_backend", lambda *a, **kw: backend)
    settings = {
        "DATASET": "books",
        "CSV_PATH": books_dataset,
        "CACHE_DIR": tmp_path,
        "USE_CACHE": True,
    }

    def run(features, *, allow_live):
        return run_notebook(
            monkeypatch,
            notebook_directory,
            {
                **settings,
                "ALLOW_LIVE": allow_live,
                "FEATURES": {"enabled": True, "requested_features": features, "batch_size": 100},
            },
        )["results"]

    first = run(["Page Count"], allow_live=True)
    assert first.loc["1 added feature", "API requests"] == len(backend.requested) > 0
    assert set(backend.requested) == {"Page Count"}

    backend.requested.clear()
    extended = run(["Page Count", "Publication Year"], allow_live=True)
    assert list(extended.index) == ["Baseline", "1 added feature", "2 added features"]
    assert extended.loc["1 added feature", "API requests"] == 0
    assert extended.loc["2 added features", "API requests"] == len(backend.requested) > 0
    assert set(backend.requested) == {"Publication Year"}

    backend.requested.clear()
    replay = run(["Page Count", "Publication Year"], allow_live=False)
    assert backend.requested == []
    assert replay["API requests"].sum() == 0
    metrics = ["Accuracy", "Macro F1"]
    pd.testing.assert_frame_equal(extended[metrics], replay[metrics])
