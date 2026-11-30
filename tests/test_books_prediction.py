"""Exercise the five prediction variants and cached replay with real transformers."""

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from khipu_weave import BackendError, ChatBackend, _example_data

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["Baseline", "Cleaning only", "Examples only", "Features only", "All combined"]


class Model:
    def __init__(self):
        self.calls = Counter()
        self.synthetic_feature_rows = 0

    def complete(self, *, system, payload):
        operation = payload.get("operation")
        if operation == "augment":
            self.calls["augment"] += 1
            assert len(payload["examples"]) <= 30
            assert all("Name" not in row and "Author" not in row for row in payload["examples"])
            batch_key = sum(row["Reviews"] for row in payload["examples"])
            return {
                "records": [
                    {
                        "User Rating": 4.25,
                        "Reviews": 900_000 + batch_key * 10 + i,
                        "Price": 25,
                        "Year": 2017,
                        "Genre": ("Fiction", "Non Fiction")[i % 2],
                    }
                    for i in range(payload["n_requested"])
                ]
            }
        if operation == "discover":
            self.calls["discover cleaning"] += 1
            assert payload["row_count"] == 368
            assert "Genre" not in payload["columns"]
            return {
                "schema": {"Name": {"type": "string"}, "Author": {"type": "string"}},
                "constraints": [],
                "reason": "Controlled rules for books",
            }
        if operation:
            assert all("Genre" not in row for row in payload["records"])
            return {"changes": [], "issues": []}
        if "existing_columns" in payload:
            self.calls["discover features"] += 1
            assert "Genre" not in payload["existing_columns"]
            return {"features": [{"name": "Rating band", "reason": "Test categorical encoding"}]}
        self.calls["generate features"] += 1
        rows = payload["rows"]
        assert all("Genre" not in row for row in rows)
        requested = payload["requested_features"]
        if requested in (["First Publication Year"], ["First Author Birth Year"]):
            feature = requested[0]
            call = {
                "First Publication Year": "generate extra feature",
                "First Author Birth Year": "generate author birth year",
            }[feature]
            self.calls[call] += 1
            assert all(set(row) == {"row", "Name", "Author"} for row in rows)
            return {
                "features": [{"row": row["row"], feature: 1930 + row["row"] % 25} for row in rows]
            }
        self.synthetic_feature_rows += sum(row["Name"] is None for row in rows)
        return {
            "features": [
                {"row": row["row"], "Rating band": "high" if row["User Rating"] >= 4.5 else "low"}
                for row in rows
            ]
        }


def test_books_baseline_scores_separable_holdout_without_a_backend(
    tmp_path, monkeypatch, books_dataset
):
    from benchmarks.books_prediction import run_books_prediction

    def forbidden(*args, **kwargs):
        pytest.fail("Scoring attempted to configure a live provider")

    monkeypatch.setattr(ChatBackend, "from_env", forbidden)
    result = run_books_prediction(books_dataset, tmp_path, dotenv_path=tmp_path / ".env")

    assert result.scores.index.tolist() == VARIANTS
    baseline = result.scores.loc["Baseline"]
    assert baseline["Accuracy"] == 1.0
    assert baseline["Fiction F1"] == 1.0
    assert baseline["Training rows"] == 368
    source = pd.read_csv(books_dataset)
    _, test_ids = train_test_split(
        source.index, test_size=0.33, stratify=source["Genre"], random_state=42
    )
    pd.testing.assert_series_equal(
        result.predictions["Actual"],
        source.loc[test_ids, "Genre"].rename("Actual").rename_axis("Source row"),
    )
    assert result.predictions.columns.tolist() == ["Actual", "Baseline"]
    assert result.scores.loc[VARIANTS[1:], "Accuracy"].isna().all()


def test_variants_keep_the_test_rows_and_reuse_completed_stages(
    tmp_path, monkeypatch, books_dataset
):
    from benchmarks.books_prediction import run_books_prediction

    data = tmp_path / "prepared"
    settings = {"dotenv_path": tmp_path / ".env"}
    model = Model()
    live = run_books_prediction(books_dataset, data, allow_live=True, backend=model, **settings)

    assert live.scores["Training rows"].tolist() == [368, 368, 388, 368, 388]
    assert live.scores["Test rows"].tolist() == [182] * 5
    assert live.predictions.columns.tolist() == ["Actual", *VARIANTS]
    assert not live.predictions.isna().any().any()
    assert model.calls["discover cleaning"] == 1
    assert model.calls["augment"] == 8
    assert model.synthetic_feature_rows == 20

    def forbidden(*args, **kwargs):
        pytest.fail("A cache hit configured a live provider")

    monkeypatch.setattr(ChatBackend, "from_env", forbidden)
    replay_model = Model()
    replay = run_books_prediction(
        books_dataset, data, allow_live=True, backend=replay_model, **settings
    )
    pd.testing.assert_frame_equal(live.scores, replay.scores)
    pd.testing.assert_frame_equal(live.predictions, replay.predictions)
    assert not replay_model.calls
    implicit = run_books_prediction(books_dataset, data, **settings)
    assert implicit.predictions.columns.tolist() == ["Actual", "Baseline"]

    partial = run_books_prediction(
        books_dataset, data, backend=Model(), **{**settings, "n_synthetic": 4}
    )
    assert partial.predictions.columns.tolist() == [
        "Actual",
        "Baseline",
        "Cleaning only",
        "Features only",
    ]
    changed_model = Model()
    changed = run_books_prediction(
        books_dataset,
        data,
        allow_live=True,
        backend=changed_model,
        **{**settings, "n_synthetic": 4},
    )
    assert changed_model.calls["discover cleaning"] == 0
    assert changed_model.calls["discover features"] == 1
    assert changed.scores["Training rows"].tolist() == [368, 368, 372, 368, 372]


@pytest.mark.parametrize("live", [False, True], ids=["offline", "all-variants"])
def test_prediction_notebook_run_all(tmp_path, monkeypatch, live, books_dataset):
    from benchmarks import books_prediction

    nbformat = pytest.importorskip("nbformat")
    display_module = pytest.importorskip("IPython.display")
    shown = []
    monkeypatch.setattr(display_module, "display", shown.append)
    monkeypatch.chdir(ROOT)

    def forbidden(*args, **kwargs):
        pytest.fail("Prediction notebook accessed a live provider by default")

    monkeypatch.setattr(ChatBackend, "from_env", forbidden)

    def load_books(path):
        assert path is None
        return books_dataset

    monkeypatch.setattr(_example_data, "books_csv_path", load_books)
    backend = Model()
    run_class = books_prediction.BooksPredictionRun
    monkeypatch.setattr(
        books_prediction,
        "BooksPredictionRun",
        lambda *a, **kw: run_class(*a, backend=backend, **kw),
    )
    path = ROOT / "benchmarks" / "notebooks" / "03_books_genre_prediction.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        assert cell.outputs == [] and cell.execution_count is None
        exec(compile(cell.source, str(path), "exec"), namespace)
        if "ALLOW_LIVE = " in cell.source:
            namespace.update(
                CACHE_DIR=tmp_path / "prepared",
                DOTENV_PATH=tmp_path / ".env",
                ALLOW_LIVE=live,
            )
    scores = namespace["result"].scores
    extended_variants = [
        "Features + publication year",
        "Features + publication year + author birth year",
    ]
    expected = [*VARIANTS, *extended_variants] if live else VARIANTS
    assert scores.index.tolist() == expected
    if live:
        assert scores["Status"].eq("Scored").all()
        assert backend.calls["generate extra feature"] == 29
        assert backend.calls["generate author birth year"] == 29
    else:
        assert not backend.calls
    assert any(isinstance(table, pd.DataFrame) and table.equals(scores.round(3)) for table in shown)
    assert len(namespace["result"].predictions) == 182
    assert len(shown) >= 3


def test_extra_feature_reuses_existing_features_and_compares_the_same_rows(tmp_path, books_dataset):
    from benchmarks.books_prediction import BooksPredictionRun

    backend = Model()
    run = BooksPredictionRun(books_dataset, tmp_path, allow_live=True, backend=backend)
    with pytest.raises(ValueError, match="cached Features only"):
        run.compare_extra_feature()
    assert not backend.calls

    run.prepare("Features only")
    original = run.score()
    backend.calls.clear()
    comparison = run.compare_extra_feature()

    assert backend.calls["generate extra feature"] == 29
    assert backend.calls["generate features"] == 29
    assert len(backend.calls) == 2
    assert comparison.scores.index.tolist() == ["Features only", "Features + publication year"]
    pd.testing.assert_series_equal(
        comparison.predictions["Features only"], original.predictions["Features only"]
    )
    for cached, extended in zip(
        run._variant("Features only", allow_live=False),
        run._extra_feature(run._variant("Features only", allow_live=False)),
    ):
        assert extended.columns.difference(cached.columns).tolist() == ["First Publication Year"]
        pd.testing.assert_frame_equal(extended[cached.columns], cached)

    backend.calls.clear()
    pd.testing.assert_frame_equal(run.compare_extra_feature().scores, comparison.scores)
    assert "Features + publication year" in run.score().scores.index
    assert not backend.calls


def test_third_feature_extends_cached_publication_year_variant(tmp_path, books_dataset):
    from benchmarks.books_prediction import EXTRA_VARIANT, BooksPredictionRun

    third_variant = "Features + publication year + author birth year"
    backend = Model()
    run = BooksPredictionRun(books_dataset, tmp_path, allow_live=True, backend=backend)
    run.prepare("Features only")
    run.prepare(EXTRA_VARIANT)
    previous = run._variant(EXTRA_VARIANT, allow_live=False)
    earlier_scores = run.score()
    backend.calls.clear()

    assert run.prepare(third_variant).endswith("Ready")
    assert backend.calls == {"generate features": 29, "generate author birth year": 29}
    extended = run._variant(third_variant, allow_live=False)
    for cached, current in zip(previous, extended):
        assert current.columns.difference(cached.columns).tolist() == ["First Author Birth Year"]
        pd.testing.assert_frame_equal(current[cached.columns], cached)

    backend.calls.clear()
    cached_run = BooksPredictionRun(books_dataset, tmp_path, backend=backend)
    scores = cached_run.score()
    assert scores.scores.loc[third_variant, "Status"] == "Scored"
    pd.testing.assert_frame_equal(
        scores.predictions[earlier_scores.predictions.columns], earlier_scores.predictions
    )
    assert not backend.calls


def test_budget_exhaustion_keeps_completed_preparation(tmp_path, books_dataset):
    from benchmarks.books_prediction import run_books_prediction

    settings = {"dotenv_path": tmp_path / ".env", "n_synthetic": 3, "batch_size": 100}
    interrupted = Model()
    with pytest.raises(RuntimeError, match="request budget exhausted"):
        run_books_prediction(
            books_dataset,
            tmp_path,
            allow_live=True,
            backend=interrupted,
            max_requests=8,
            **settings,
        )

    offline = run_books_prediction(books_dataset, tmp_path, backend=Model(), **settings)
    assert offline.predictions.columns.tolist() == ["Actual", *VARIANTS[:3]]
    resumed = Model()
    result = run_books_prediction(
        books_dataset, tmp_path, allow_live=True, backend=resumed, **settings
    )

    assert resumed.calls["discover cleaning"] == 0
    assert resumed.calls["augment"] == 1
    assert result.scores["Status"].eq("Scored").all()


def test_rate_limited_cleaning_resumes_from_successful_requests(
    tmp_path, monkeypatch, books_dataset
):
    from benchmarks.books_prediction import BooksPredictionRun

    delays = []
    monkeypatch.setattr("benchmarks.books_prediction.sleep", delays.append)

    class RateLimitedModel(Model):
        blocked = True

        def complete(self, *, system, payload):
            if payload.get("operation") == "detect":
                if self.calls["detect"] == 1 and self.blocked:
                    raise BackendError("LLM request failed (HTTP 429)", status_code=429)
                self.calls["detect"] += 1
            return super().complete(system=system, payload=payload)

    backend = RateLimitedModel()
    options = dict(allow_live=True, backend=backend, dotenv_path=tmp_path / ".env", batch_size=100)
    run = BooksPredictionRun(books_dataset, tmp_path, **options)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        run.prepare("Cleaning only")
    assert delays == [30, 60]
    assert backend.calls["discover cleaning"] == 1
    assert run.score().predictions.columns.tolist() == ["Actual", "Baseline"]

    backend.blocked = False
    resumed = BooksPredictionRun(books_dataset, tmp_path, **options)
    resumed.prepare("Cleaning only")
    assert backend.calls["discover cleaning"] == 1
    assert backend.calls["detect"] == 6
    assert not backend.calls["augment"]
    assert resumed.score().predictions.columns.tolist() == ["Actual", *VARIANTS[:2]]


def test_extra_feature_retries_a_transient_rate_limit(tmp_path, monkeypatch, books_dataset):
    from benchmarks.books_prediction import EXTRA_VARIANT, BooksPredictionRun

    class RateLimitedModel(Model):
        def complete(self, *, system, payload):
            if payload.get("requested_features") == ["First Publication Year"]:
                self.calls["extra attempts"] += 1
                if self.calls["extra attempts"] == 1:
                    raise BackendError("HTTP 429", status_code=429, retry_after=45)
            return super().complete(system=system, payload=payload)

    delays = []
    backend = RateLimitedModel()
    monkeypatch.setattr("benchmarks.books_prediction.sleep", delays.append)
    run = BooksPredictionRun(
        books_dataset, tmp_path, allow_live=True, backend=backend, max_requests=60
    )
    run.prepare("Features only")
    assert run.prepare(EXTRA_VARIANT).endswith("Ready")
    assert delays == [45]
    assert backend.calls["extra attempts"] == 30
    assert run.cache.requests == 60
    assert run.score().scores.loc[EXTRA_VARIANT, "Status"] == "Scored"


def test_rate_limit_retry_stops_when_request_budget_is_exhausted(
    tmp_path, monkeypatch, books_dataset
):
    from benchmarks.books_prediction import BooksPredictionRun

    class RateLimitedModel(Model):
        def complete(self, **kwargs):
            self.calls["attempts"] += 1
            raise BackendError("HTTP 429", status_code=429)

    delays = []
    backend = RateLimitedModel()
    monkeypatch.setattr("benchmarks.books_prediction.sleep", delays.append)
    run = BooksPredictionRun(
        books_dataset, tmp_path, allow_live=True, backend=backend, max_requests=2
    )
    with pytest.raises(RuntimeError, match="HTTP 429"):
        run.prepare("Cleaning only")
    assert delays == [30]
    assert backend.calls["attempts"] == 2
