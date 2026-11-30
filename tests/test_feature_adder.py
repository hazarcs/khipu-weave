import json

import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from khipu_weave import LLMFeatureAdder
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


def frame():
    return pd.DataFrame(
        {
            "Title": ["Amélie", "Parasite", "The Dark Knight"],
            "Director": ["Jean-Pierre Jeunet", "Bong Joon-ho", "Christopher Nolan"],
            "Year": [2001, 2019, 2008],
            "secret": ["s1", "s2", "s3"],
        }
    )


DISCOVERY_RESPONSE = {
    "features": [
        {"name": "Country_of_Origin", "reason": "Inferable from director nationality"},
        {"name": "Is_Sequel", "reason": "Known from movie history"},
    ]
}

TRANSFORM_RESPONSE = {
    "features": [
        {"row": 0, "Country_of_Origin": "France", "Is_Sequel": False},
        {"row": 1, "Country_of_Origin": "South Korea", "Is_Sequel": False},
        {"row": 2, "Country_of_Origin": "USA", "Is_Sequel": True},
    ]
}


def test_fit_transform_adds_columns_and_fills_values():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)

    result = adder.fit_transform(frame())

    assert adder.features_to_add_ == ["Country_of_Origin", "Is_Sequel"]
    assert "Country_of_Origin" in result.columns
    assert "Is_Sequel" in result.columns
    assert result.loc[0, "Country_of_Origin"] == "France"
    assert result.loc[2, "Country_of_Origin"] == "USA"
    assert result.loc[2, "Is_Sequel"] is True
    assert len(result) == 3
    assert list(result.columns[:4]) == ["Title", "Director", "Year", "secret"]


def test_transform_writes_features_to_original_row_positions_on_a_split():
    original = frame().set_axis([1, 30, 12])
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    result = LLMFeatureAdder(backend=backend).fit_transform(original)

    pd.testing.assert_frame_equal(result[original.columns], original)
    assert result["Country_of_Origin"].tolist() == ["France", "South Korea", "USA"]


def test_report_records_status_for_every_row_and_feature():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    adder.fit_transform(frame())

    assert set(adder.report_["status"].unique()) == {"added"}
    assert len(adder.report_) == 6  # 3 rows × 2 features
    assert set(adder.report_["feature"].unique()) == {"Country_of_Origin", "Is_Sequel"}


def test_null_values_from_llm_are_kept_and_marked_in_report():
    transform_with_null = {
        "features": [
            {"row": 0, "Country_of_Origin": "France", "Is_Sequel": False},
            {"row": 1, "Country_of_Origin": None, "Is_Sequel": None},
            {"row": 2, "Country_of_Origin": "USA", "Is_Sequel": True},
        ]
    }
    backend = ScriptedBackend([DISCOVERY_RESPONSE, transform_with_null])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    result = adder.fit_transform(frame())

    assert result.loc[1, "Country_of_Origin"] is None
    assert "null" in adder.report_["status"].values


def test_backend_error_per_batch_is_logged_not_raised():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, BackendError("quota exceeded")])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    result = adder.fit_transform(frame())

    assert "Country_of_Origin" in result.columns
    assert set(adder.report_["status"].unique()) == {"error"}


def test_exclude_columns_are_not_sent_to_llm():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(
        backend=backend, batch_size=10, discovery_sample=3, exclude_columns=["secret"]
    )
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert "secret" not in discovery_payload["existing_columns"]
    transform_payload = backend.requests[1]
    assert all("secret" not in row for row in transform_payload["rows"])


def test_existing_columns_passed_to_discovery_prompt():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert "existing_columns" in discovery_payload
    assert "Title" in discovery_payload["existing_columns"]


def test_not_fitted_error_before_transform():
    adder = LLMFeatureAdder(backend=ScriptedBackend([]))
    with pytest.raises(NotFittedError):
        adder.transform(frame())


def test_get_feature_names_out_includes_new_columns():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    adder.fit_transform(frame())

    names = list(adder.get_feature_names_out())
    assert "Title" in names
    assert "Country_of_Origin" in names
    assert "Is_Sequel" in names


def test_clone_preserves_params():
    adder = LLMFeatureAdder(batch_size=5, discovery_sample=20)
    cloned = clone(adder)
    assert cloned.get_params()["batch_size"] == 5
    assert cloned.get_params()["discovery_sample"] == 20


def test_empty_dataframe_raises():
    adder = LLMFeatureAdder(backend=ScriptedBackend([]))
    with pytest.raises(ValueError, match="non-empty"):
        adder.fit(pd.DataFrame({"a": []}))


def test_discovery_sample_capped_at_dataframe_size():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=100)
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert len(discovery_payload["rows"]) == 3  # df only has 3 rows


def test_n_features_sent_in_discovery_payload():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3, n_features=5)
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert discovery_payload["n_features"] == 5


def test_dataset_description_included_in_discovery_payload():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(
        backend=backend,
        batch_size=10,
        discovery_sample=3,
        dataset_description="Classic films dataset with director and release year",
    )
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert (
        discovery_payload["dataset_description"]
        == "Classic films dataset with director and release year"
    )


def test_empty_dataset_description_not_included_in_payload():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3)
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert "dataset_description" not in discovery_payload


def test_interactive_false_uses_all_llm_candidates():
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3, interactive=False)
    adder.fit_transform(frame())

    assert adder.feature_candidates_ == ["Country_of_Origin", "Is_Sequel"]
    assert adder.features_to_add_ == adder.feature_candidates_


def test_interactive_true_uses_user_selection(monkeypatch):
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3, interactive=True)

    monkeypatch.setattr("builtins.input", lambda _: "1")  # user picks only feature 1
    adder.fit(frame())

    assert adder.feature_candidates_ == ["Country_of_Origin", "Is_Sequel"]
    assert adder.features_to_add_ == ["Country_of_Origin"]


def test_interactive_true_empty_input_selects_all(monkeypatch):
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(backend=backend, batch_size=10, discovery_sample=3, interactive=True)

    monkeypatch.setattr("builtins.input", lambda _: "")  # user presses Enter → keep all
    adder.fit(frame())

    assert adder.features_to_add_ == ["Country_of_Origin", "Is_Sequel"]


def test_ask_description_prompts_user_and_includes_in_payload(monkeypatch):
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(
        backend=backend, batch_size=10, discovery_sample=3, ask_description=True
    )

    monkeypatch.setattr("builtins.input", lambda _: "Classic films with director and year")
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert discovery_payload["dataset_description"] == "Classic films with director and year"


def test_ask_description_empty_input_skips_description(monkeypatch):
    backend = ScriptedBackend([DISCOVERY_RESPONSE, TRANSFORM_RESPONSE])
    adder = LLMFeatureAdder(
        backend=backend, batch_size=10, discovery_sample=3, ask_description=True
    )

    monkeypatch.setattr("builtins.input", lambda _: "")  # user presses Enter → skip
    adder.fit_transform(frame())

    discovery_payload = backend.requests[0]
    assert "dataset_description" not in discovery_payload
