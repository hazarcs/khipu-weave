"""Exercise cumulative experiments without live model requests."""

import numpy as np
import pandas as pd
import pytest

from khipu_weave import LLMDataCleaner, LLMFeatureAdder, LLMSyntheticExampleAugmenter
from khipu_weave.backend import BackendError
from khipu_weave.prediction_cache import PredictionCache
from khipu_weave.prediction_experiments import _estimator_settings, run_prediction_experiments


class Backend:
    def __init__(self):
        self.calls = []

    def complete(self, *, system, payload):
        if "existing_columns" in payload:
            self.calls.append(("discover", [row["duration"] for row in payload["rows"]]))
            assert payload["existing_columns"] == ["duration"]
            return {
                "features": [
                    {"name": "length", "reason": "first"},
                    {"name": "duration", "reason": "already present"},
                    {"name": "length", "reason": "duplicate"},
                    {"name": "doubled", "reason": "second"},
                ]
            }
        if payload.get("operation") == "augment":
            assert payload["target"] == "score"
            assert set(payload["schema"]) == {"duration", "length", "doubled", "score"}
            examples = payload["examples"]
            assert {row["duration"] for row in examples} == {60, 120, 150}
            assert {row["score"] for row in examples} == {1, 3, 4}
            assert all(row["length"] == row["duration"] + 5 for row in examples)
            assert all(row["doubled"] == row["duration"] * 2 for row in examples)
            self.calls.append(("augment", [row["duration"] for row in examples]))
            return {"records": [{"duration": 180, "length": 185, "doubled": 360, "score": 5.0}]}

        (name,) = payload["requested_features"]
        rows = payload["rows"]
        assert all(set(row) == {"row", "duration"} for row in rows)
        self.calls.append((name, [row["duration"] for row in rows]))
        return {
            "features": [
                {
                    "row": row["row"],
                    name: row["duration"] + 5 if name == "length" else row["duration"] * 2,
                }
                for row in rows
            ]
        }


def test_cached_discovery_skips_the_target_column(tmp_path):
    class BackendWithTargetSuggestion(Backend):
        def complete(self, *, system, payload):
            response = super().complete(system=system, payload=payload)
            if "existing_columns" in payload:
                response["features"].insert(0, {"name": " gEnRe ", "reason": "target label"})
            return response

    backend = BackendWithTargetSuggestion()
    train = pd.DataFrame({"duration": [60, 120]})
    test = pd.DataFrame({"duration": [180]})
    labels = pd.Series(["Fiction", "Non Fiction"], name="Genre")

    def run(*, allow_live):
        return run_prediction_experiments(
            train,
            test,
            labels,
            task="classification",
            feature_adder=LLMFeatureAdder(backend=backend),
            cache=PredictionCache(tmp_path, allow_live=allow_live),
        )

    result = run(allow_live=True)
    assert result.runs["Added feature"].dropna().tolist() == ["length", "doubled"]
    assert all(name.casefold() != "genre" for name, _ in backend.calls)
    assert run(allow_live=False).runs["API requests"].sum() == 0


def test_explicit_feature_list_cannot_include_the_target():
    backend = Backend()
    train = pd.DataFrame({"duration": [60, 120]})
    test = pd.DataFrame({"duration": [180]})
    labels = pd.Series(["Fiction", "Non Fiction"], name="Genre")

    with pytest.raises(ValueError, match="prediction target.*Genre"):
        run_prediction_experiments(
            train,
            test,
            labels,
            task="classification",
            feature_adder=LLMFeatureAdder(backend=backend, requested_features=["Genre"]),
        )
    assert backend.calls == []


def test_each_score_uses_the_cumulative_features_of_the_same_split(tmp_path):
    pytest.importorskip("imblearn")
    backend = Backend()
    train = pd.DataFrame({"duration": ["1 hour", "2 hours", "2.5 hours"]}, index=[7, 7, 3])
    holdout = pd.DataFrame({"duration": ["3.5 hours", "4 hours"]}, index=[8, 8])
    y = pd.Series([1.0, 3.0, 4.0], index=train.index, name="score")

    cleaner = LLMDataCleaner(
        schema={"duration": {"type": "integer", "unit": "minutes"}},
        deterministic=True,
        operations=("formats",),
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend, n_synthetic=1, random_state=np.random.RandomState(1)
    )

    def run(*, allow_live=True):
        return run_prediction_experiments(
            train,
            holdout,
            y,
            task="regression",
            cleaner=cleaner,
            feature_adder=LLMFeatureAdder(backend=backend),
            augmenter=augmenter,
            cache=PredictionCache(tmp_path, allow_live=allow_live),
        )

    results = run()
    replay = run(allow_live=False)

    assert list(results.runs.index) == [
        "Baseline",
        "Cleaned",
        "1 added feature",
        "2 added features",
        "With synthetic examples",
    ]
    assert results.runs.index.name == "Variant"
    assert results.runs["Added feature"].dropna().tolist() == ["length", "doubled"]
    assert results.runs["Feature count"].tolist() == [0, 0, 1, 2, 2]
    assert results.runs["Synthetic rows"].tolist() == [0, 0, 0, 0, 1]
    assert results.runs["API requests"].tolist() == [0, 0, 3, 2, 1]
    assert results.runs["Response cache hits"].tolist() == [0, 0, 0, 0, 0]
    assert not results.runs["Prepared cache hit"].any()
    assert list(results.predictions) == list(results.runs.index)
    assert all(len(prediction) == len(holdout) for prediction in results.predictions.values())
    assert [model.feature_names_in_.tolist() for model in results.pipelines.values()] == [
        ["duration"],
        ["duration"],
        ["duration", "length"],
        ["duration", "length", "doubled"],
        ["duration", "length", "doubled"],
    ]
    assert backend.calls[:5] == [
        ("discover", [60, 120, 150]),
        ("length", [60, 120, 150]),
        ("length", [210, 240]),
        ("doubled", [60, 120, 150]),
        ("doubled", [210, 240]),
    ]
    assert [name for name, _ in backend.calls[5:]] == ["augment"]
    assert replay.runs["API requests"].tolist() == [0, 0, 0, 0, 0]
    assert replay.runs["Response cache hits"].tolist() == [0, 0, 1, 0, 0]
    assert replay.runs["Prepared cache hit"].tolist() == [False, True, True, True, True]
    for name in results.predictions:
        np.testing.assert_array_equal(results.predictions[name], replay.predictions[name])
    assert list(train["duration"]) == ["1 hour", "2 hours", "2.5 hours"]
    assert list(holdout["duration"]) == ["3.5 hours", "4 hours"]


def test_appending_a_fixed_feature_only_requests_its_new_values(tmp_path):
    backend = Backend()
    train = pd.DataFrame({"duration": [60, 120]})
    holdout = pd.DataFrame({"duration": [180]})
    y = ["short", "long"]

    def run(features, *, allow_live=True):
        return run_prediction_experiments(
            train,
            holdout,
            y,
            task="classification",
            feature_adder=LLMFeatureAdder(backend=backend, requested_features=features),
            cache=PredictionCache(tmp_path, allow_live=allow_live),
        )

    run(["length"])
    expanded = run(["length", "doubled"])
    replayed = run(["length", "doubled"], allow_live=False)

    assert backend.calls == [
        ("length", [60, 120]),
        ("length", [180]),
        ("doubled", [60, 120]),
        ("doubled", [180]),
    ]
    assert expanded.runs["API requests"].tolist() == [0, 0, 2]
    assert expanded.runs["Prepared cache hit"].tolist() == [False, True, False]
    assert replayed.runs["API requests"].tolist() == [0, 0, 0]
    assert replayed.runs["Prepared cache hit"].tolist() == [False, True, True]


@pytest.mark.parametrize("failure", ["incomplete", "output_limit"])
def test_a_failed_feature_batch_is_retried_in_smaller_batches(tmp_path, failure):
    class IncompleteBackend(Backend):
        fail = True

        def complete(self, *, system, payload):
            if self.fail:
                self.fail = False
                if failure == "output_limit":
                    raise BackendError("Response was truncated", reason_code="output_limit")
                return {"features": []}
            return super().complete(system=system, payload=payload)

    backend = IncompleteBackend()
    train = pd.DataFrame({"duration": [60, 120]})
    holdout = pd.DataFrame({"duration": [180]})

    def run(*, allow_live=True):
        return run_prediction_experiments(
            train,
            holdout,
            [1, 2],
            task="regression",
            feature_adder=LLMFeatureAdder(backend=backend, requested_features=["length"]),
            cache=PredictionCache(tmp_path, allow_live=allow_live),
        ).runs.loc["1 added feature"]

    assert run()["API requests"] == 4
    assert backend.calls == [("length", [60]), ("length", [120]), ("length", [180])]
    assert run(allow_live=False)["Prepared cache hit"]


def test_feature_generation_reports_provider_quota_errors(tmp_path):
    class QuotaBackend:
        calls = 0

        def complete(self, *, system, payload):
            self.calls += 1
            raise BackendError("LLM request failed (HTTP 429)", status_code=429)

    backend = QuotaBackend()
    train = pd.DataFrame({"duration": [60, 120]})
    holdout = pd.DataFrame({"duration": [180]})
    with pytest.raises(RuntimeError, match="length.*HTTP 429"):
        run_prediction_experiments(
            train,
            holdout,
            [1, 2],
            task="regression",
            feature_adder=LLMFeatureAdder(backend=backend, requested_features=["length"]),
            cache=PredictionCache(tmp_path),
        )
    assert backend.calls == 1


@pytest.mark.parametrize("old_cache", [False, True])
def test_feature_batches_preserve_a_source_column_named_row(tmp_path, old_cache):
    class RowFeatureBackend:
        requests = 0

        def complete(self, *, system, payload):
            self.requests += 1
            rows = payload["rows"]
            assert [row["row"] for row in rows] == list(range(len(rows)))
            if self.requests == 1:
                return {"features": []}  # A smaller retry must preserve the source column too.
            (source,) = set(rows[0]) - {"row", "Input column: row"}
            assert source in system
            return {"features": [{"row": row["row"], "twice row": row[source] * 2} for row in rows]}

    class CapturingCache(PredictionCache):
        def prepare(self, name, inputs, settings, build, **kwargs):
            prepared, hit = super().prepare(name, inputs, settings, build, **kwargs)
            self.values = prepared["train"]["twice row"].tolist()
            return prepared, hit

    backend = RowFeatureBackend()
    train = pd.DataFrame({"row": [101, 102], "Input column: row": [1, 2]})
    holdout = pd.DataFrame({"row": [103], "Input column: row": [3]})
    adder = LLMFeatureAdder(backend=backend, requested_features=["twice row"])
    cache = CapturingCache(tmp_path)
    if old_cache:
        params = {"batch_size": 20, "exclude_columns": None, "requested_features": ["twice row"]}
        cache.prepare(
            "feature",
            {"train": train, "test": holdout},
            _estimator_settings(adder, params),
            lambda: {
                "train": pd.DataFrame({"twice row": [0, 0]}),
                "test": pd.DataFrame({"twice row": [0]}),
            },
            backend=backend,
        )

    run_prediction_experiments(
        train, holdout, [1, 2], task="regression", cache=cache, feature_adder=adder
    )
    assert cache.values == [202, 204]
    assert backend.requests == 4


def test_repeated_augmentation_prompts_can_produce_distinct_rows(tmp_path):
    pytest.importorskip("imblearn")

    class RepeatedPromptBackend:
        def __init__(self):
            self.requests = []

        def complete(self, *, system, payload):
            self.requests.append(payload)
            return {"records": [{"duration": 20 + len(self.requests), "score": 6.5}]}

    backend = RepeatedPromptBackend()
    train = pd.DataFrame({"duration": [1, 2]})
    holdout = pd.DataFrame({"duration": [3]})
    labels = pd.Series([2.0, 3.0], name="score")
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend, n_synthetic=2, samples_per_request=1, max_attempts=2
    )

    def run(cache):
        return run_prediction_experiments(
            train, holdout, labels, task="regression", augmenter=augmenter, cache=cache
        ).runs.loc["With synthetic examples"]

    live = run(PredictionCache(tmp_path))
    assert live["Synthetic rows"] == live["API requests"] == 2
    assert len(backend.requests) == 2
    assert backend.requests[0] == backend.requests[1]

    for prepared_file in (tmp_path / "prepared").glob("*.json"):
        prepared_file.unlink()
    replay = run(PredictionCache(tmp_path, allow_live=False))
    assert replay["Synthetic rows"] == replay["Response cache hits"] == 2
    assert replay["API requests"] == 0


def test_augmentation_resumes_after_provider_unavailability(tmp_path):
    pytest.importorskip("imblearn")

    class TemporarilyUnavailableBackend:
        requests = 0

        def complete(self, *, system, payload):
            self.requests += 1
            if self.requests == 2:
                raise BackendError("LLM request failed (HTTP 503)", status_code=503)
            return {"records": [{"duration": 20 + self.requests, "score": 6.5}]}

    backend = TemporarilyUnavailableBackend()
    train = pd.DataFrame({"duration": [1, 2]})
    holdout = pd.DataFrame({"duration": [3]})
    labels = pd.Series([2.0, 3.0], name="score")
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend, n_synthetic=2, samples_per_request=1, allow_partial=True
    )

    def run():
        return run_prediction_experiments(
            train,
            holdout,
            labels,
            task="regression",
            augmenter=augmenter,
            synthetic_score_step=1,
            cache=PredictionCache(tmp_path),
        )

    with pytest.warns(RuntimeWarning, match="HTTP 503.*1 of 2"):
        partial = run()
    assert partial.runs["Synthetic rows"].tolist() == [0, 1]
    assert backend.requests == 2

    resumed = run()
    assert resumed.runs["Synthetic rows"].tolist() == [0, 1, 2]
    assert resumed.runs["API requests"].sum() == 1
    assert resumed.runs["Response cache hits"].sum() == 1
    assert backend.requests == 3


@pytest.mark.parametrize(("total", "checkpoints"), [(40, [20, 40]), (90, [20, 40, 60, 80, 90])])
def test_augmentation_checkpoints_reuse_one_generation(tmp_path, total, checkpoints):
    pytest.importorskip("imblearn")

    class BatchBackend:
        def __init__(self):
            self.requests = []
            self.next_duration = 10

        def complete(self, *, system, payload):
            count = payload["n_requested"]
            self.requests.append(count)
            rows = [
                {"duration": duration, "score": 2.0 * duration}
                for duration in range(self.next_duration, self.next_duration + count)
            ]
            self.next_duration += count
            return {"records": rows}

    backend = BatchBackend()
    train = pd.DataFrame({"duration": [1, 2]})
    holdout = pd.DataFrame({"duration": [3]})
    labels = pd.Series([2.0, 4.0], name="score")
    augmenter = LLMSyntheticExampleAugmenter(backend=backend, n_synthetic=total)

    def run(*, allow_live):
        return run_prediction_experiments(
            train,
            holdout,
            labels,
            task="regression",
            augmenter=augmenter,
            synthetic_score_step=20,
            cache=PredictionCache(tmp_path, allow_live=allow_live),
        )

    live = run(allow_live=True)
    assert live.runs["Synthetic rows"].tolist() == [0, *checkpoints]
    assert backend.requests == [5] * (total // 5)
    assert live.runs["API requests"].tolist() == [0, total // 5, *([0] * (len(checkpoints) - 1))]
    assert all(len(values) == len(holdout) for values in live.predictions.values())

    replay = run(allow_live=False)
    assert replay.runs["API requests"].sum() == 0
    assert replay.runs["Prepared cache hit"].tolist() == [False, *([True] * len(checkpoints))]
    for variant, values in live.predictions.items():
        np.testing.assert_array_equal(replay.predictions[variant], values)
