import io
import json
import os
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from khipu_weave.backend import BackendError, ChatBackend, FallbackBackend


def response(native=False):
    body = (
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [{"thought": True, "text": "private thoughts"}, {"text": "{}"}]
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2},
        }
        if native
        else {
            "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
    )
    return io.BytesIO(json.dumps(body).encode())


def test_429_switches_same_key_to_native_gemma_and_stays_there():
    primary = ChatBackend(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-3.5-flash-lite",
        max_retries=0,
    )
    backend = FallbackBackend(primary, "gemma-4-31b-it")
    with (
        patch.dict(os.environ, {"LLM_API_KEY": "secret"}),
        patch("khipu_weave.backend.build_opener") as opener,
    ):
        opener.return_value.open.side_effect = [
            HTTPError("url", 429, "private provider message", {}, io.BytesIO()),
            response(True),
            response(True),
        ]
        assert backend.complete(system="instructions", payload={"operation": "detect"}) == {}
        assert backend.complete(system="instructions", payload={"operation": "repair"}) == {}
        requests = [call.args[0] for call in opener.return_value.open.call_args_list]
    assert len(requests) == 3
    assert requests[1].full_url.endswith("/models/gemma-4-31b-it:generateContent")
    assert requests[1].get_header("X-goog-api-key") == "secret"
    assert "instructions" in json.loads(requests[1].data)["contents"][0]["parts"][0]["text"]
    assert backend.active_model == "gemma-4-31b-it"
    assert len(backend.request_log) == 3
    assert backend.request_log[1]["input_tokens"] == 10
    assert "secret" not in str(backend.request_log)
    assert len(backend.switches) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 500])
def test_non_429_errors_never_switch(status):
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "primary", max_retries=0), "backup"
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = HTTPError("url", status, "secret", {}, io.BytesIO())
        with pytest.raises(BackendError) as caught:
            backend.complete(system="", payload={})
    assert caught.value.status_code == status
    assert backend.active_model == "primary"
    assert not backend.switches


def test_missing_backup_does_not_repeat_exhausted_requests():
    backend = FallbackBackend(ChatBackend("http://localhost:8000/v1", "primary", max_retries=0))
    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = HTTPError("url", 429, "private", {}, io.BytesIO())
        with pytest.raises(BackendError):
            backend.complete(system="", payload={})
        assert opener.return_value.open.call_count == 1


def test_backup_exhaustion_stops_without_looping():
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "primary", max_retries=0), "backup"
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = HTTPError("url", 429, "private", {}, io.BytesIO())
        with pytest.raises(BackendError):
            backend.complete(system="", payload={})
        assert opener.return_value.open.call_count == 2


def test_env_loads_backup_without_changing_raw_backend(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "LLM_BASE_URL=http://localhost:8000/v1\nLLM_MODEL=primary\nLLM_FALLBACK_MODEL=backup\n"
    )
    with patch.dict(os.environ, {}, clear=True):
        backend = FallbackBackend.from_env(str(path))
    assert backend.active_model == "primary"
    assert backend.fallback_model == "backup"


def test_successful_primary_retry_does_not_switch():
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "primary", max_retries=1), "backup"
    )
    with (
        patch("khipu_weave.backend.build_opener") as opener,
        patch("khipu_weave.backend.time.sleep"),
    ):
        opener.return_value.open.side_effect = [
            HTTPError("url", 429, "private", {}, io.BytesIO()),
            response(),
        ]
        assert backend.complete(system="", payload={}) == {}
    assert backend.active_model == "primary"
    assert not backend.switches
    assert len(backend.request_log) == 2
