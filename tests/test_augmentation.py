import json

import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from khipu_weave import LLMSyntheticExampleAugmenter
from khipu_weave.backend import BackendError


class ScriptedBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, *, system, payload):
        self.requests.append(json.loads(json.dumps(payload)))
        if not self.responses:
            raise AssertionError("Unexpected inference request")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def record(**values):
    return values


def frame():
    return pd.DataFrame(
        {
            "kind": ["A", "B", "A"],
            "value": [1, 2, 3],
            "note": ["first", "second", "third"],
            "secret": ["s1", "s2", "s3"],
        }
    )


class CallableBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return json.dumps(self.responses.pop(0))


class TwoArgumentCallable:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, system, payload):
        self.calls.append((system, payload))
        return self.response


class NoCalls:
    def complete(self, **kwargs):
        raise AssertionError("No inference request was expected")


def test_fit_is_offline_and_transform_appends_only_validated_rows():
    original = frame()
    backend = ScriptedBackend(
        [
            {
                "records": [
                    record(kind="A", value=7, note="new"),
                    record(kind="C", value=8, note="bad category"),
                    record(kind="B", value=9, note="newer"),
                    record(kind="A", value=1, note="first"),
                ]
            }
        ]
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=2,
        samples_per_request=10,
        exclude_columns=["secret"],
        random_state=0,
    )
    augmenter.fit(original)
    assert backend.requests == []

    result = augmenter.transform(original)

    assert len(result) == 5
    assert list(result.columns) == list(original.columns)
    assert result.index.tolist() == [0, 1, 2, 3, 4]
    assert result.loc[3, "kind"] == "A"
    assert result.loc[4, "kind"] == "B"
    assert pd.isna(result.loc[3, "secret"])
    assert augmenter.n_synthetic_ == 2
    assert augmenter.synthetic_row_index_.tolist() == [3, 4]
    assert augmenter.report_["status"].tolist() == [
        "accepted",
        "rejected",
        "accepted",
        "rejected",
    ]
    assert "secret" not in json.dumps(backend.requests)
    assert backend.requests[0]["operation"] == "augment"
    assert backend.requests[0]["n_requested"] == 2
    assert backend.requests[0]["schema"]["kind"]["categories"] == ["A", "B"]
    assert original.loc[0, "secret"] == "s1"
    assert len(original) == 3


def test_plain_callable_is_supported_and_may_return_json_text():
    backend = CallableBackend([{"records": [record(kind="A", value=4, note="generated")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        exclude_columns=["secret"],
        random_state=0,
    )
    result = augmenter.fit_transform(frame())
    assert len(result) == 4
    assert result.loc[3, "value"] == 4
    assert "Input JSON" in backend.prompts[0]


def test_two_argument_callable_receives_system_and_payload():
    backend = TwoArgumentCallable({"records": [record(kind="A", value=4, note="generated")]})
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        exclude_columns=["secret"],
        random_state=0,
    )
    result = augmenter.fit_transform(frame())
    assert len(result) == 4
    assert backend.calls[0][0].startswith("You create synthetic training rows")
    assert backend.calls[0][1]["operation"] == "augment"


def test_fit_transform_rejects_separate_y_but_fit_resample_augments_it():
    X = pd.DataFrame({"height": [1.0, 2.0, 3.0], "weight": [10.0, 20.0, 30.0]})
    y = pd.Series(["low", "high", "low"], name="bucket")
    backend = ScriptedBackend([{"records": [record(height=4.0, weight=40.0, bucket="high")]}])
    augmenter = LLMSyntheticExampleAugmenter(backend=backend, n_synthetic=1, random_state=0)
    with pytest.raises(ValueError, match="fit_resample"):
        augmenter.fit_transform(X, y)

    X_aug, y_aug = augmenter.fit_resample(X, y)

    assert len(X_aug) == 4
    assert "bucket" not in X_aug.columns
    assert list(X_aug.columns) == ["height", "weight"]
    assert len(y_aug) == 4
    assert y_aug.iloc[-1] == "high"
    assert y_aug.name == "bucket"
    assert y_aug.index.tolist() == [0, 1, 2, 3]
    assert augmenter.target_name_ == "bucket"
    assert augmenter.target_schema_["categories"] == ["low", "high"]
    assert augmenter.synthetic_targets_.tolist() == ["high"]
    assert backend.requests[0]["target"] == "bucket"
    assert backend.requests[0]["schema"]["bucket"]["categories"] == ["low", "high"]
    assert backend.requests[0]["examples"][0]["bucket"] in {"low", "high"}


def test_external_target_values_must_stay_inside_target_schema():
    X = pd.DataFrame({"x": [1.0, 2.0]})
    y = pd.Series(["yes", "no"], name="label")
    backend = ScriptedBackend([{"records": [record(x=3.0, label="maybe")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        max_attempts=1,
        random_state=0,
        allow_partial=True,
    )
    X_aug, y_aug = augmenter.fit_resample(X, y)
    assert len(X_aug) == 2
    assert len(y_aug) == 2
    assert augmenter.report_.iloc[0]["status"] == "rejected"
    assert augmenter.report_.iloc[0]["reason"].startswith("label:")


def test_external_target_duplicate_features_are_rejected_even_with_new_label():
    X = pd.DataFrame({"x": [1.0, 2.0]})
    y = pd.Series(["yes", "no"], name="label")
    backend = ScriptedBackend([{"records": [record(x=1.0, label="no")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        max_attempts=1,
        random_state=0,
        allow_partial=True,
    )
    X_aug, y_aug = augmenter.fit_resample(X, y)
    assert len(X_aug) == 2
    assert len(y_aug) == 2
    assert augmenter.report_.iloc[0]["status"] == "rejected"
    assert "Duplicate" in augmenter.report_.iloc[0]["reason"]


def test_invalid_fields_and_types_are_rejected_then_retried():
    backend = ScriptedBackend(
        [
            {
                "records": [
                    record(kind="A", value="not-an-integer", note="bad"),
                    {**record(kind="A", value=5, note="extra"), "surprise": True},
                ]
            },
            {"records": [record(kind="B", value=6, note="valid")]},
        ]
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        samples_per_request=2,
        max_attempts=2,
        exclude_columns=["secret"],
        random_state=0,
    )
    result = augmenter.fit_transform(frame())
    assert len(result) == 4
    assert result.loc[3, "kind"] == "B"
    assert augmenter.report_["status"].tolist() == ["rejected", "rejected", "accepted"]


def test_explicit_schema_bounds_and_categories_are_enforced():
    data = pd.DataFrame({"kind": ["A", "A"], "value": [1, 2]})
    backend = ScriptedBackend(
        [
            {
                "records": [
                    record(kind="A", value=99),
                    record(kind="B", value=3),
                    record(kind="A", value=3),
                ]
            }
        ]
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        schema={
            "kind": {"type": "string", "categories": ["A"]},
            "value": {"type": "integer", "minimum": 0, "maximum": 10},
        },
        n_synthetic=1,
        samples_per_request=3,
        random_state=0,
    )
    result = augmenter.fit_transform(data)
    assert result["value"].tolist() == [1, 2, 3]
    assert augmenter.report_["status"].tolist() == ["rejected", "rejected", "accepted"]


def test_partial_generation_raises_by_default_but_can_be_allowed():
    backend = ScriptedBackend([{"records": [record(kind="A", value=1, note="only one")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=2,
        samples_per_request=2,
        max_attempts=1,
        exclude_columns=["secret"],
        random_state=0,
    )
    with pytest.raises(ValueError, match="allow_partial"):
        augmenter.fit_transform(frame())
    assert augmenter.n_synthetic_ == 1
    assert len(augmenter.synthetic_records_) == 1

    backend = ScriptedBackend([{"records": [record(kind="A", value=1, note="only one")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=2,
        samples_per_request=2,
        max_attempts=1,
        exclude_columns=["secret"],
        random_state=0,
        allow_partial=True,
    )
    assert len(augmenter.fit_transform(frame())) == 4


def test_output_limit_retries_with_a_smaller_request():
    valid = [record(kind="A", value=10, note="a"), record(kind="B", value=11, note="b")]
    backend = ScriptedBackend(
        [
            BackendError("too long", reason_code="output_limit"),
            {"records": valid[:1]},
            {"records": valid[1:]},
        ]
    )
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=2,
        samples_per_request=4,
        max_attempts=3,
        exclude_columns=["secret"],
        random_state=0,
    )
    result = augmenter.fit_transform(frame())
    assert len(result) == 5
    assert augmenter.n_synthetic_ == 2


def test_clone_checks_and_input_contract():
    augmenter = LLMSyntheticExampleAugmenter(
        backend=ScriptedBackend([{"records": [record(kind="A", value=4, note="new")]}]),
        n_synthetic=1,
        exclude_columns=["secret"],
        random_state=0,
    )
    cloned = clone(augmenter)
    assert cloned.get_params()["n_synthetic"] == 1
    assert cloned.get_params()["random_state"] == 0

    with pytest.raises(NotFittedError):
        augmenter.transform(frame())

    augmenter.fit(frame())
    with pytest.raises(ValueError, match="columns and order"):
        augmenter.transform(frame().rename(columns={"note": "notes"}))

    empty = LLMSyntheticExampleAugmenter(backend=NoCalls(), n_synthetic=0)
    result = empty.fit_transform(frame())
    assert result.equals(frame())
    assert empty.n_synthetic_ == 0


def test_schema_inferred_from_training_and_target_column_generation():
    data = pd.DataFrame(
        {
            "sensor": ["north", "south", "north"],
            "reading": [1.5, 2.5, 1.0],
            "label": ["ok", "bad", "ok"],
        }
    )
    backend = ScriptedBackend([{"records": [record(sensor="south", reading=2.0, label="bad")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        n_synthetic=1,
        target_column="label",
        random_state=0,
    )
    result = augmenter.fit_transform(data)
    assert result.loc[3].to_dict() == {"sensor": "south", "reading": 2.0, "label": "bad"}
    assert backend.requests[0]["target"] == "label"
    assert backend.requests[0]["schema"]["label"]["categories"] == ["ok", "bad"]
    assert backend.requests[0]["schema"]["sensor"]["categories"] == ["north", "south"]
    assert backend.requests[0]["examples"][0]["label"] in {"ok", "bad"}


def test_supplied_schema_skips_inference_for_a_mixed_column():
    data = pd.DataFrame(
        {
            "rating": [4.5, "unknown", 3.0],
            "note": ["a", "b", "c"],
        }
    )
    backend = ScriptedBackend([{"records": [record(rating=4.0, note="generated")]}])
    augmenter = LLMSyntheticExampleAugmenter(
        backend=backend,
        schema={"rating": {"type": "number", "minimum": 0, "maximum": 5}},
        n_synthetic=1,
        random_state=0,
    )
    result = augmenter.fit_transform(data)
    assert len(result) == 4
    assert augmenter.schema_["rating"] == {"type": "number", "minimum": 0, "maximum": 5}
    assert augmenter.schema_["note"]["type"] == "string"
