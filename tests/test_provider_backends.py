"""Protocol boundary tests: real request building/parsing, stubbed HTTP only."""

import io
import json
import os
import pickle
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd
import pytest

from khipu_weave import BackendError, ChatBackend, FallbackBackend
from khipu_weave.cleaning_pipeline import run_pipeline


def completion(api_format, text='{"changes": [], "issues": []}', finish=None):
    if api_format == "anthropic":
        return {
            "type": "message",
            "role": "assistant",
            "model": "test",
            "content": [
                {"type": "thinking", "thinking": "PRIVATE"},
                {"type": "text", "text": text},
            ],
            "stop_reason": finish or "end_turn",
            "stop_sequence": None,
            "stop_details": None,
            "usage": {"input_tokens": 11, "output_tokens": 7},
        }
    if api_format == "gemini":
        return {
            "candidates": [
                {
                    "finishReason": finish or "STOP",
                    "content": {
                        "role": "model",
                        "parts": [{"thought": True, "text": "PRIVATE"}, {"text": text}],
                    },
                }
            ],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 7},
        }
    if api_format == "ollama":
        return {
            "model": "test",
            "message": {"role": "assistant", "content": text, "thinking": "PRIVATE"},
            "done": True,
            "done_reason": finish or "stop",
            "prompt_eval_count": 11,
            "eval_count": 7,
        }
    return {
        "choices": [
            {"finish_reason": finish or "stop", "message": {"role": "assistant", "content": text}}
        ],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def wire(opener, envelope):
    opener.return_value.open.return_value = io.BytesIO(json.dumps(envelope).encode())


@pytest.mark.parametrize(
    "api_format,url,header",
    [
        ("openai", "https://provider.test/v1/chat/completions", "Authorization"),
        ("anthropic", "https://provider.test/v1/messages", "Authorization"),
        ("gemini", "https://provider.test/v1/models/test:generateContent", "X-goog-api-key"),
        ("ollama", "https://provider.test/v1/api/chat", "Authorization"),
    ],
)
def test_protocol_request_response_usage_and_secret_handling(api_format, url, header, monkeypatch):
    monkeypatch.setenv("MY_PROVIDER_CREDENTIAL", "test-secret")
    backend = ChatBackend(
        "https://provider.test/v1",
        "test",
        api_key_env="MY_PROVIDER_CREDENTIAL",
        api_format=api_format,
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion(api_format))
        assert backend.complete(
            system="Instructions", payload={"operation": "detect", "records": []}
        ) == {"changes": [], "issues": []}
        request = opener.return_value.open.call_args.args[0]
    assert request.full_url == url
    assert request.get_header(header) == (
        "test-secret" if api_format == "gemini" else "Bearer test-secret"
    )
    body = json.loads(request.data)
    if api_format == "anthropic":
        assert body["system"] == "Instructions" and "temperature" not in body
        assert request.get_header("Anthropic-version") == "2026-10-21"
    elif api_format == "gemini":
        assert "Instructions" in body["contents"][0]["parts"][0]["text"]
        assert body["generationConfig"]["maxOutputTokens"] == 4096
    else:
        assert body["messages"][0] == {"role": "system", "content": "Instructions"}
        assert body["stream"] is False
        if api_format == "ollama":
            assert body["options"]["num_predict"] == 4096
    assert backend.request_log[0]["input_tokens"] == 11
    assert backend.request_log[0]["output_tokens"] == 7
    assert "test-secret" not in repr(backend) + json.dumps(backend.request_log)
    assert b"test-secret" not in pickle.dumps(backend)
    assert "PRIVATE" not in json.dumps(backend.request_log)


@pytest.mark.parametrize(
    "api_format,finish",
    [
        ("anthropic", "max_tokens"),
        ("gemini", "MAX_TOKENS"),
        ("ollama", "length"),
        ("openai", "length"),
    ],
)
def test_all_protocols_signal_truncation_for_batch_recovery(api_format, finish):
    backend = ChatBackend("http://localhost:8000/v1", "test", api_format=api_format)
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion(api_format, "{", finish))
        with pytest.raises(BackendError) as caught:
            backend.complete(system="", payload={})
    assert caught.value.reason_code == "output_limit"
    assert backend.request_log[0]["outcome"] == "output_limit"


@pytest.mark.parametrize(
    "api_format,envelope",
    [
        ("anthropic", {"content": [{"type": "text", "text": "{}"}], "stop_reason": "tool_use"}),
        (
            "anthropic",
            {
                "content": [{"type": "text", "text": "{}"}],
                "stop_reason": "end_turn",
                "stop_details": {"type": "refusal"},
            },
        ),
        (
            "gemini",
            {"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "{}"}]}}]},
        ),
        ("ollama", {"done": False, "done_reason": "stop", "message": {"content": "{}"}}),
        (
            "ollama",
            {"done": True, "done_reason": "stop", "message": {"content": "private invalid text"}},
        ),
        (
            "openai",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "{}", "refusal": "private refusal"},
                    }
                ]
            },
        ),
    ],
)
def test_refused_incomplete_or_invalid_outputs_never_become_success(api_format, envelope):
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, envelope)
        backend = ChatBackend("http://localhost:8000/v1", "test", api_format=api_format)
        with pytest.raises(BackendError) as caught:
            backend.complete(system="", payload={})
    assert caught.value.reason_code == "invalid_output"
    assert "private" not in str(caught.value) + json.dumps(backend.request_log)


def test_openai_gateway_header_token_parameter_and_omitted_temperature(monkeypatch):
    monkeypatch.setenv("ORG_KEY", "gateway-secret")
    monkeypatch.setenv("ORG_HEADERS", '{"X-Workspace": "workspace-secret"}')
    backend = ChatBackend(
        "https://gateway.test/openai/v1",
        "deployment",
        api_key_env="ORG_KEY",
        auth_header="api-key",
        auth_scheme="",
        token_parameter="max_completion_tokens",
        temperature=None,
        system_role="developer",
        extra_headers_env="ORG_HEADERS",
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion("openai"))
        backend.complete(system="Rules", payload={})
        request = opener.return_value.open.call_args.args[0]
    assert request.get_header("Api-key") == "gateway-secret"
    assert request.get_header("Authorization") is None
    assert request.get_header("X-workspace") == "workspace-secret"
    body = json.loads(request.data)
    assert body["max_completion_tokens"] == 4096 and "max_tokens" not in body
    assert "temperature" not in body and body["messages"][0]["role"] == "developer"
    assert b"gateway-secret" not in pickle.dumps(
        backend
    ) and b"workspace-secret" not in pickle.dumps(backend)


def test_user_only_chat_template_keeps_instructions_and_original_payload():
    backend = ChatBackend("http://localhost:8000/v1", "local", system_role="user")
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion("openai"))
        backend.complete(system="Instructions", payload={"records": [{"x": "original"}]})
        body = json.loads(opener.return_value.open.call_args.args[0].data)
    assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"
    assert (
        "Instructions" in body["messages"][0]["content"]
        and '"original"' in body["messages"][0]["content"]
    )


@pytest.mark.parametrize("api_format", ["openai", "anthropic", "gemini", "ollama"])
def test_local_endpoint_needs_no_key_and_sends_no_ambient_provider_key(api_format, monkeypatch):
    monkeypatch.setenv("UNUSED_OTHER_PROVIDER_KEY", "do-not-send")
    monkeypatch.delenv("LOCAL_TEST_KEY", raising=False)
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion(api_format))
        backend = ChatBackend(
            "http://localhost:8000/v1", "local", api_format=api_format, api_key_env="LOCAL_TEST_KEY"
        )
        backend.complete(system="", payload={})
        request = opener.return_value.open.call_args.args[0]
    assert not any("do-not-send" in value for value in request.headers.values())
    assert (
        request.get_header("Authorization") is None and request.get_header("X-goog-api-key") is None
    )


def test_protocol_settings_load_from_dotenv_without_changing_process_key(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "LLM_BASE_URL=http://localhost:11434\nLLM_MODEL=my-model\nLLM_API_FORMAT=ollama\n"
        "LLM_TEMPERATURE=\nLLM_SYSTEM_ROLE=user\nLLM_AUTH_HEADER=x-api-key\nLLM_AUTH_SCHEME=\n"
        "LLM_API_KEY_ENV=OTHER_KEY\nLLM_EXTRA_HEADERS_ENV=OTHER_HEADERS\nLLM_TOKEN_PARAMETER=max_completion_tokens\n"
        "LLM_API_VERSION=2023-06-01\n"
    )
    with patch.dict(os.environ, {"OTHER_KEY": "existing-secret"}, clear=True):
        backend = ChatBackend.from_env(str(path))
        assert os.environ["OTHER_KEY"] == "existing-secret"
    assert backend.api_format == "ollama" and backend.temperature is None
    assert backend.auth_header == "x-api-key" and backend.auth_scheme == ""
    assert backend.system_role == "user" and backend.extra_headers_env == "OTHER_HEADERS"
    assert (
        backend.token_parameter == "max_completion_tokens" and backend.api_version == "2023-06-01"
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"api_format": "unknown"},
        {"auth_header": "Bad\nHeader"},
        {"auth_scheme": "Bearer\rInjected"},
        {"token_parameter": "messages"},
        {"system_role": "tool"},
        {"temperature": float("nan")},
    ],
)
def test_invalid_portability_settings_fail_before_network(settings):
    with patch("khipu_weave.backend.build_opener") as opener:
        with pytest.raises(ValueError):
            ChatBackend("http://localhost:8000/v1", "local", **settings).complete(
                system="", payload={}
            )
        assert not opener.called


def test_extra_header_validation_does_not_echo_private_configuration(monkeypatch):
    monkeypatch.setenv("PRIVATE_HEADERS", '{"bad header": "secret-value"}')
    with patch("khipu_weave.backend.build_opener") as opener:
        with pytest.raises(ValueError) as caught:
            ChatBackend(
                "http://localhost:8000/v1", "local", extra_headers_env="PRIVATE_HEADERS"
            ).complete(system="", payload={})
        assert not opener.called
    assert "secret-value" not in str(caught.value)


@pytest.mark.parametrize("api_format", ["anthropic", "gemini", "ollama"])
def test_429_fallback_preserves_selected_protocol_and_auth(api_format):
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "primary", api_format=api_format, max_retries=0),
        "backup",
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = [
            HTTPError("url", 429, "quota", {}, io.BytesIO()),
            io.BytesIO(json.dumps(completion(api_format)).encode()),
        ]
        assert backend.complete(system="", payload={}) == {"changes": [], "issues": []}
        requests = [c.args[0] for c in opener.return_value.open.call_args_list]
    assert len(requests) == 2 and backend.active_model == "backup"
    if api_format == "gemini":
        assert requests[1].full_url.endswith("/models/backup:generateContent")
    else:
        assert json.loads(requests[1].data)["model"] == "backup"


@pytest.mark.parametrize("api_format", ["openai", "anthropic", "gemini", "ollama"])
def test_real_cleaner_and_csv_pipeline_use_selected_protocol(tmp_path, api_format):
    path = tmp_path / "input.csv"
    pd.DataFrame({"duration": ["2 hours"], "target": ["PRIVATE_TARGET"]}).to_csv(path, index=False)
    backend = ChatBackend("http://localhost:8000/v1", "test", api_format=api_format)
    proposal = {
        "changes": [
            {
                "row": 0,
                "column": "duration",
                "value": 120,
                "reason": "Explicit quantity",
                "evidence": [{"column": "duration", "value": "2 hours"}],
            }
        ],
        "issues": [],
    }
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion(api_format, json.dumps(proposal)))
        summary = run_pipeline(
            path,
            tmp_path / "run",
            backend=backend,
            schema={"duration": {"type": "integer", "unit": "minutes"}},
            operations=("formats",),
            deterministic=False,
            target="target",
            quality=False,
            delay_seconds=0,
        )
        request = opener.return_value.open.call_args.args[0]
    assert "PRIVATE_TARGET" not in request.data.decode()
    assert pd.read_csv(tmp_path / "run/cleaned.csv").duration.tolist() == [120]
    assert summary["status"] == "complete"


@pytest.mark.parametrize(
    "api_format,field",
    [("openai", "response_format"), ("gemini", "generationConfig"), ("ollama", "format")],
)
def test_opt_in_json_mode_uses_each_protocols_native_shape(api_format, field):
    backend = ChatBackend("http://localhost:8000/v1", "test", api_format=api_format, json_mode=True)
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion(api_format))
        backend.complete(system="JSON", payload={})
        body = json.loads(opener.return_value.open.call_args.args[0].data)
    if api_format == "openai":
        assert body[field] == {"type": "json_object"}
    elif api_format == "gemini":
        assert body[field]["responseMimeType"] == "application/json"
    else:
        assert body[field] == "json"


def test_legacy_anthropic_version_and_raw_key_header_are_configurable(monkeypatch):
    monkeypatch.setenv("CLAUDE_TEST_KEY", "legacy-key")
    backend = ChatBackend(
        "https://provider.test/v1",
        "test",
        api_format="anthropic",
        api_version="2023-06-01",
        auth_header="x-api-key",
        api_key_env="CLAUDE_TEST_KEY",
    )
    with patch("khipu_weave.backend.build_opener") as opener:
        wire(opener, completion("anthropic"))
        backend.complete(system="Rules", payload={})
        request = opener.return_value.open.call_args.args[0]
    assert request.get_header("X-api-key") == "legacy-key"
    assert request.get_header("Authorization") is None
    assert request.get_header("Anthropic-version") == "2023-06-01"
    assert json.loads(request.data)["temperature"] == 0


def test_custom_in_process_backend_needs_no_provider_configuration(monkeypatch):
    def no_configuration(*args, **kwargs):
        raise AssertionError("An injected local backend must not read .env or use HTTP")

    monkeypatch.setattr(ChatBackend, "from_env", no_configuration)
    monkeypatch.setattr("khipu_weave.backend.build_opener", no_configuration)

    class InProcessBackend:
        def complete(self, *, system, payload):
            assert payload["operation"] == "formats"
            assert payload["records"] == [{"duration": "2 hours"}]
            return {
                "changes": [
                    {
                        "row": 0,
                        "column": "duration",
                        "value": 120,
                        "reason": "Same quantity in minutes",
                        "evidence": [{"column": "duration", "value": "2 hours"}],
                    }
                ],
                "issues": [],
            }

    from khipu_weave import LLMFormatNormalizer

    result = LLMFormatNormalizer(
        backend=InProcessBackend(), schema={"duration": {"type": "integer", "unit": "minutes"}}
    ).fit_transform(pd.DataFrame({"duration": ["2 hours"]}))
    assert result.duration.tolist() == [120]
