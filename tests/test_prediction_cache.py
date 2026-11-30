import copy
import io
import json
from dataclasses import replace
from unittest.mock import patch
from urllib.error import URLError

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from khipu_weave.backend import BackendError, ChatBackend


class _Model:
    def __init__(self, model="example"):
        self.model = model
        self.fail = False

    def complete(self, *, system, payload):
        if self.fail:
            raise BackendError("fake transport failure")
        return {"model": self.model, "system": system, "payload": payload}


def test_responses_are_reused_for_the_exact_request(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    online = PredictionCache(tmp_path)
    model = _Model()
    response = online.wrap(model).complete(system="Request", payload={"a": 1, "b": 2})
    assert online.api_requests == 1
    assert online.response_hits == 0

    offline = PredictionCache(tmp_path, allow_live=False)
    model.fail = True
    wrapper = offline.wrap(model)
    assert wrapper.complete(system="Request", payload={"a": 1, "b": 2}) == response
    for system, payload in [("Changed", {"a": 1, "b": 2}), ("Request", {"b": 2, "a": 1})]:
        with pytest.raises(RuntimeError, match="cache miss"):
            wrapper.complete(system=system, payload=payload)
    with pytest.raises(RuntimeError, match="cache miss"):
        offline.wrap(_Model("other")).complete(system="Request", payload={"a": 1, "b": 2})
    assert offline.api_requests == 0
    assert offline.response_hits == 1


def test_chat_backend_counts_transport_attempts_and_caches_only_success(tmp_path, monkeypatch):
    from khipu_weave.prediction_cache import PredictionCache

    monkeypatch.setenv("LLM_API_KEY", "test-transport-credential")
    monkeypatch.setenv("CACHE_TEST_HEADERS", '{"X-Test": "private-test-header"}')
    backend = ChatBackend(
        "http://localhost:8000/v1", "test", max_retries=1, extra_headers_env="CACHE_TEST_HEADERS"
    )
    cache = PredictionCache(tmp_path)
    wrapped = cache.wrap(backend)
    with (
        patch("khipu_weave.backend.build_opener") as opener,
        patch("khipu_weave.backend.time.sleep"),
    ):
        request = opener.return_value.open
        request.side_effect = URLError("network")
        with pytest.raises(BackendError):
            wrapped.complete(system="JSON", payload={})
        assert cache.api_requests == 2

        result = io.BytesIO(
            json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}]}
            ).encode()
        )
        request.side_effect = [URLError("network"), result]
        assert wrapped.complete(system="JSON", payload={}) == {"ok": True}
        assert cache.api_requests == 4
        assert wrapped.complete(system="JSON", payload={}) == {"ok": True}
        assert cache.api_requests == 4
        assert cache.response_hits == 1

    offline = PredictionCache(tmp_path, allow_live=False)
    monkeypatch.setenv("LLM_API_KEY", "rotated-test-transport-credential")
    assert offline.wrap(backend).complete(system="JSON", payload={}) == {"ok": True}
    for changed in (
        replace(backend, temperature=0.8),
        replace(backend, max_tokens=100),
        replace(backend, base_url="http://localhost:8001/v1"),
        replace(backend, api_key_env="OTHER_ENV"),
    ):
        with pytest.raises(RuntimeError, match="cache miss"):
            offline.wrap(changed).complete(system="JSON", payload={})
    contents = "".join(path.read_text() for path in tmp_path.rglob("*.json"))
    assert "test-transport-credential" not in contents
    assert "private-test-header" not in contents


def test_disabled_disk_cache_counts_calls_on_copied_estimators():
    from khipu_weave.prediction_cache import PredictionCache

    cache = PredictionCache()
    wrapped = cache.wrap(_Model())
    copy.deepcopy(wrapped).complete(system="Request", payload={})
    wrapped.complete(system="Request", payload={})
    assert cache.api_requests == 2
    assert cache.response_hits == 0

    disabled = PredictionCache(allow_live=False)
    with pytest.raises(RuntimeError, match="cache miss"):
        disabled.wrap(_Model()).complete(system="Request", payload={})
    assert disabled.api_requests == 0


def test_prepared_cache_round_trips_values_and_tabular_dtypes(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    train = pd.DataFrame(
        {
            "amount": pd.array([2**54 + 1, pd.NA, 2], dtype="Int64"),
            "rate": [0.12345678901234567, float("nan"), float("inf")],
            "enabled": pd.array([True, pd.NA, False], dtype="boolean"),
            "label": pd.Categorical(["01", "02", "01"], categories=["02", "01"], ordered=True),
            "text": pd.array(["001", pd.NA, ""], dtype="string"),
            "mixed": pd.array([None, pd.NA, {"items": ("x", True)}], dtype=object),
            "timestamp": pd.to_datetime(["2024-01-10", None, "2024-04-14"], utc=True),
        },
        index=pd.Index([12, 9, 13], name="original_row"),
    )
    holdout = train.iloc[:0].copy()
    inputs = {"source": train}
    result, hit = PredictionCache(tmp_path).prepare(
        "features",
        inputs,
        {"batch_size": 2},
        lambda: {"train": train, "test": holdout},
        backend=_Model(),
    )
    assert not hit
    assert_frame_equal(result["train"], train)

    def unexpected_build():
        pytest.fail("prepared cache hit should skip recomputing the stage")

    second, hit = PredictionCache(tmp_path, allow_live=False).prepare(
        "features", inputs, {"batch_size": 2}, unexpected_build, backend=_Model()
    )
    assert hit
    assert_frame_equal(second["train"], train)
    assert_frame_equal(second["test"], holdout)


def test_prepared_cache_keys_track_every_input_settings_and_backend(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    train = pd.DataFrame({"value": [1]}, index=[2])
    holdout = pd.DataFrame({"value": [3]}, index=[4])
    inputs = {"train": train, "test": holdout}
    settings = {"target": "label", "batch_size": 2}
    cache = PredictionCache(tmp_path)

    def build():
        return {"train": train, "test": holdout}

    assert not cache.prepare("clean", inputs, settings, build, backend=_Model())[1]
    assert cache.prepare("clean", inputs, settings, build, backend=cache.wrap(_Model()))[1]
    variants = [
        ("features", inputs, settings, _Model()),
        ("clean", {**inputs, "test": holdout * 2}, settings, _Model()),
        ("clean", {**inputs, "train": train.astype(float)}, settings, _Model()),
        ("clean", {**inputs, "train": train.reset_index(drop=True)}, settings, _Model()),
        ("clean", inputs, {**settings, "batch_size": 3}, _Model()),
        ("clean", inputs, settings, _Model("different")),
    ]
    for stage, stage_inputs, stage_settings, backend in variants:
        assert not cache.prepare(stage, stage_inputs, stage_settings, build, backend=backend)[1]


def test_preparation_failure_keeps_an_exact_response_for_a_later_run(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    cache = PredictionCache(tmp_path)
    inputs = {"source": pd.DataFrame({"value": [1]})}
    backend = _Model()

    def fail_after_response():
        cache.wrap(backend).complete(system="Request", payload={})
        raise ValueError("failed stage")

    with pytest.raises(ValueError, match="failed stage"):
        cache.prepare("clean", inputs, {}, fail_after_response, backend=backend)

    offline = PredictionCache(tmp_path, allow_live=False)

    def rebuild():
        offline.wrap(backend).complete(system="Request", payload={})
        return inputs

    assert not offline.prepare("clean", inputs, {}, rebuild, backend=backend)[1]
    assert offline.api_requests == 0
    assert offline.response_hits == 1
    assert offline.prepare("clean", inputs, {}, fail_after_response, backend=backend)[1]


def test_prepared_result_can_be_used_without_saving_it(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    inputs = {"source": pd.DataFrame({"value": [1]})}
    cache = PredictionCache(tmp_path)
    result, hit = cache.prepare("clean", inputs, {}, lambda: inputs, cache_when=lambda _: False)
    assert not hit
    assert_frame_equal(result["source"], inputs["source"])
    assert not cache.prepare("clean", inputs, {}, lambda: inputs)[1]
    assert cache.prepare("clean", inputs, {}, lambda: inputs)[1]


def test_augmentation_prompt_callable_can_reuse_a_response(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    def generate(prompt):
        assert prompt == 'Sample\n\nInput JSON:\n{"amount": 2}'
        return '```json\n{"rows": [{"amount": 3}]}\n```'

    response = (
        PredictionCache(tmp_path).wrap(generate).complete(system="Sample", payload={"amount": 2})
    )
    offline = PredictionCache(tmp_path, allow_live=False)
    assert offline.wrap(generate).complete(system="Sample", payload={"amount": 2}) == response
    assert offline.api_requests == 0
    assert offline.response_hits == 1


def test_stage_response_validation_prevents_invalid_cache_hits_and_writes(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    class _FeatureModel:
        def __init__(self, response):
            self.response = response

        def complete(self, *, system, payload):
            return self.response

    def has_all_rows(payload, response):
        return len(response.get("rows", [])) == payload["expected_rows"]

    payload = {"expected_rows": 1}
    online = PredictionCache(tmp_path)
    incomplete = _FeatureModel({"rows": []})
    online.wrap(incomplete).complete(system="Feature", payload=payload)

    offline = PredictionCache(tmp_path, allow_live=False)
    with pytest.raises(RuntimeError, match="cache miss"):
        offline.wrap(incomplete, validate_response=has_all_rows).complete(
            system="Feature", payload=payload
        )

    invalid_payload = {"expected_rows": 2}
    assert online.wrap(incomplete, validate_response=has_all_rows).complete(
        system="Feature", payload=invalid_payload
    ) == {"rows": []}
    with pytest.raises(RuntimeError, match="cache miss"):
        offline.wrap(incomplete).complete(system="Feature", payload=invalid_payload)

    complete = _FeatureModel({"rows": [{"amount": 2}]})
    online.wrap(complete, validate_response=has_all_rows).complete(
        system="Feature", payload=payload
    )
    assert offline.wrap(incomplete, validate_response=has_all_rows).complete(
        system="Feature", payload=payload
    ) == {"rows": [{"amount": 2}]}
    assert online.api_requests == 3
    assert offline.api_requests == 0


def test_unsupported_table_or_settings_leave_preparation_usable(tmp_path):
    from khipu_weave.prediction_cache import PredictionCache

    cache = PredictionCache(tmp_path)
    table = pd.DataFrame({"value": [1]})
    unsupported = pd.DataFrame({"value": [object()]})
    for settings, inputs, result in (
        ({"custom": object()}, table, table),
        ({}, unsupported, table),
        ({}, table, unsupported),
    ):
        tables, hit = cache.prepare("custom", {"input": inputs}, settings, lambda: {"out": result})
        assert tables["out"] is result
        assert not hit
    assert not list(tmp_path.rglob("*.json"))
