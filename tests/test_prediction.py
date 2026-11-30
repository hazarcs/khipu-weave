"""Test the shared prediction pipeline without live provider requests."""

import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

from khipu_weave import LLMDataCleaner, LLMFeatureAdder, LLMSyntheticExampleAugmenter


def test_regression_encodes_mixed_columns_with_training_statistics():
    from khipu_weave.prediction import make_prediction_pipeline

    train = pd.DataFrame(
        {
            "amount": pd.Series([1, 3, None, 5], dtype=object),
            "binding": pd.Categorical(["paper", "hardcover", None, "paper"]),
            "translated": pd.Series([True, False, pd.NA, True], dtype="boolean"),
            "edition": [1, "special", "", None],
            "empty numeric": [np.nan] * 4,
            "empty text": pd.Series([pd.NA] * 4, dtype="string"),
        }
    )
    holdout = pd.DataFrame(
        {
            "amount": [None, 21],
            "binding": ["unknown", None],
            "translated": [pd.NA, False],
            "edition": ["unknown", ""],
            "empty numeric": [None, 500],
            "empty text": ["unseen", None],
        }
    )
    pipeline = make_prediction_pipeline(task="regression").fit(train, [14, 17, 15, 20])

    assert type(pipeline) is Pipeline
    assert isinstance(pipeline.named_steps["model"], RandomForestRegressor)
    assert pipeline.feature_names_in_.tolist() == train.columns.tolist()
    preprocess = pipeline[:-1]
    names = list(preprocess.get_feature_names_out())
    assert "numeric__amount" in names
    assert "numeric__empty numeric" in names
    assert "categorical__translated_True" in names
    assert "categorical__edition_1" in names
    assert "categorical__binding_unknown" not in names
    transformed = preprocess.transform(holdout)
    amount = names.index("numeric__amount")
    np.testing.assert_allclose([transformed[0, amount], transformed[1, amount]], [3, 21])
    assert np.isfinite(pipeline.predict(holdout)).all()


class Model:
    def __init__(self, task, target):
        self.task = task
        self.target = target
        self.augmentation_calls = 0
        self.feature_rows = []

    def complete(self, *, system, payload):
        if payload.get("operation") == "augment":
            self.augmentation_calls += 1
            assert payload["target"] == self.target
            assert set(payload["schema"]) == {"duration", "Measurement", self.target}
            assert all(row["duration"] in (60, 120) for row in payload["examples"])
            assert all(row["Measurement"] == 2 * row["duration"] for row in payload["examples"])
            return {
                "records": [
                    {
                        "duration": 150,
                        "Measurement": 300,
                        self.target: "Fiction" if self.task == "classification" else 32.5,
                    }
                ]
            }

        assert payload["requested_features"] == ["Measurement"]
        assert all(set(row) == {"row", "duration"} for row in payload["rows"])
        self.feature_rows.extend(row["duration"] for row in payload["rows"])
        return {
            "features": [
                {"row": row["row"], "Measurement": 2 * row["duration"]} for row in payload["rows"]
            ]
        }


@pytest.mark.parametrize(
    ("task", "target", "labels", "estimator"),
    [
        ("classification", "Genre", ["Fiction", "Non Fiction"], RandomForestClassifier),
        ("regression", "mpg", [22.5, 38.2], RandomForestRegressor),
    ],
)
def test_pipeline_transforms_holdout_without_augmenting_it(task, target, labels, estimator):
    from khipu_weave.prediction import make_prediction_pipeline

    pytest.importorskip("imblearn")
    backend = Model(task, target)
    cleaner = LLMDataCleaner(
        schema={"duration": {"type": "integer", "unit": "minutes"}},
        deterministic=True,
        operations=("formats",),
    )
    feature_adder = LLMFeatureAdder(
        backend=backend, requested_features=["Measurement"], exclude_columns=["source"]
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend, n_synthetic=1, exclude_columns=["source"], random_state=4
    )
    train = pd.DataFrame({"duration": ["1 hour", "2 hours"], "source": ["data A", "data B"]})
    holdout = pd.DataFrame({"duration": ["3 hours"], "source": ["fresh"]})
    y = pd.Series(labels, name=target)

    pipeline = make_prediction_pipeline(
        task=task, cleaner=cleaner, feature_adder=feature_adder, augmenter=augmenter
    )
    assert clone(pipeline).named_steps["augment"].augmenter.n_synthetic == 1
    pipeline.fit(train, y)

    assert pipeline.named_steps["clean"] is cleaner
    assert pipeline.named_steps["add_features"] is feature_adder
    assert isinstance(pipeline.named_steps["model"], estimator)
    assert augmenter.n_synthetic_ == 1
    assert augmenter.synthetic_records_["source"].isna().all()
    assert augmenter.synthetic_targets_.name == target
    assert "numeric__Measurement" in pipeline[:-1].get_feature_names_out()
    assert len(pipeline.predict(holdout)) == 1
    if task == "classification":
        assert pipeline.predict_proba(holdout).shape == (1, 2)
    assert backend.augmentation_calls == 1
    assert backend.feature_rows[:2] == [60, 120]
    assert set(backend.feature_rows[2:]) == {180}


def test_sampling_dependency_is_only_required_for_augmentation(monkeypatch):
    from khipu_weave.prediction import make_prediction_pipeline

    monkeypatch.setitem(sys.modules, "imblearn.pipeline", None)

    make_prediction_pipeline(task="classification")
    with pytest.raises(ImportError, match=r"khipu-weave\[sampling\]"):
        make_prediction_pipeline(task="classification", augmenter=LLMSyntheticExampleAugmenter())


def test_pipeline_rejects_unsupported_tasks():
    from khipu_weave.prediction import make_prediction_pipeline

    with pytest.raises(ValueError, match="classification.*regression"):
        make_prediction_pipeline(task="ranking")
