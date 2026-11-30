import os
from unittest.mock import patch

import pytest

from khipu_weave.experiment_backends import load_experiment_backend


@pytest.fixture
def env_path(tmp_path):
    with patch.dict(os.environ, clear=True):
        yield tmp_path / ".env"


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            "OPENAI_MODEL=openai-test\nOPENAI_API_KEY=test-openai-key\n"
            "GEMINI_MODEL=gemini-test\nGEMINI_API_KEY=test-gemini-key\n",
            ("openai", "openai-test", "OPENAI_API_KEY", "https://api.openai.com/v1"),
        ),
        (
            "OPENAI_MODEL=openai-test\n"
            "GEMINI_MODEL=gemini-test\nGEMINI_API_KEY=test-gemini-key\n"
            "ANTHROPIC_MODEL=claude-test\nANTHROPIC_API_KEY=test-anthropic-key\n",
            (
                "gemini",
                "gemini-test",
                "GEMINI_API_KEY",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
        ),
        (
            "GEMINI_API_KEY=test-gemini-key\n"
            "ANTHROPIC_MODEL=claude-test\nANTHROPIC_API_KEY=test-anthropic-key\n"
            "OLLAMA_MODEL=local-test\n",
            ("anthropic", "claude-test", "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1"),
        ),
        (
            "ANTHROPIC_MODEL=claude-test\nANTHROPIC_API_KEY=' '\nOLLAMA_MODEL=local-test\n",
            ("ollama", "local-test", "OLLAMA_API_KEY", "http://localhost:11434"),
        ),
    ],
)
def test_uses_first_fully_configured_provider(env_path, settings, expected):
    env_path.write_text(settings, encoding="utf-8")

    backend = load_experiment_backend(env_path)

    assert (backend.api_format, backend.model, backend.api_key_env, backend.base_url) == expected
    assert "test-openai-key" not in repr(backend)


def test_explicit_stage_provider_and_model_override(env_path):
    env_path.write_text(
        "OPENAI_MODEL=openai-test\nOPENAI_API_KEY=test-openai-key\n"
        "ANTHROPIC_API_KEY=test-anthropic-key\n",
        encoding="utf-8",
    )

    backend = load_experiment_backend(
        env_path,
        provider="anthropic",
        model="claude-stage",
        temperature=0.25,
        timeout=25,
        requests_per_minute=3,
    )

    assert backend.model == "claude-stage"
    assert backend.api_key_env == "ANTHROPIC_API_KEY"
    assert backend.auth_header == "x-api-key"
    assert backend.temperature == 0.25
    assert backend.timeout == 25
    assert backend.requests_per_minute == 3


def test_model_only_override_uses_default_provider_and_process_settings(env_path, monkeypatch):
    env_path.write_text(
        "OLLAMA_MODEL=local-test\nOLLAMA_BASE_URL=http://localhost:11434\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:8765")

    backend = load_experiment_backend(env_path, model="local-stage")

    assert backend.model == "local-stage"
    assert backend.base_url == "http://127.0.0.1:8765"


def test_preserves_legacy_google_route_and_key_name(env_path):
    env_path.write_text(
        "LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai\n"
        "LLM_MODEL=gemma-legacy\nLLM_API_FORMAT=auto\n"
        "LLM_API_KEY_ENV=GOOGLE_EXPERIMENT_KEY\nGOOGLE_EXPERIMENT_KEY=test-legacy-key\n"
        "LLM_SYSTEM_ROLE=user\nLLM_MAX_TOKENS=8192\n",
        encoding="utf-8",
    )

    backend = load_experiment_backend(env_path)

    assert backend.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert backend.api_format == "auto"
    assert backend.model == "gemma-legacy"
    assert backend.api_key_env == "GOOGLE_EXPERIMENT_KEY"
    assert backend.system_role == "user"
    assert backend.max_tokens == 8192
    assert "test-legacy-key" not in repr(backend)


def test_explicit_gemini_stage_can_reuse_legacy_google_key(env_path):
    env_path.write_text(
        "LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai\n"
        "LLM_MODEL=gemma-legacy\nLLM_API_FORMAT=auto\nLLM_API_KEY=test-legacy-key\n",
        encoding="utf-8",
    )

    backend = load_experiment_backend(env_path, provider="gemini", model="gemini-stage")

    assert backend.model == "gemini-stage"
    assert backend.api_key_env == "LLM_API_KEY"


def test_explicit_provider_requires_its_own_configuration(env_path):
    env_path.write_text(
        "GEMINI_MODEL=gemini-test\nGEMINI_API_KEY=test-gemini-key\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="OPENAI_API_KEY") as error:
        load_experiment_backend(env_path, provider="openai")

    assert "test-gemini-key" not in str(error.value)


def test_incomplete_defaults_name_configuration_variables(env_path):
    env_path.write_text("OPENAI_API_KEY=test-unpaired-key\n", encoding="utf-8")

    with pytest.raises(ValueError, match="OPENAI_MODEL") as error:
        load_experiment_backend(env_path, model="stage-model")

    assert "test-unpaired-key" not in str(error.value)
