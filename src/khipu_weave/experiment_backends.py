"""Resolve the LLM backend for a supervised experiment or one of its stages."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlparse

from dotenv import load_dotenv

from ._protocols import resolve_format
from .backend import ChatBackend

_PROVIDER_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "ollama": "http://localhost:11434",
}


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def load_experiment_backend(
    dotenv_path: Union[str, Path] = ".env",
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout: float = 120,
    requests_per_minute: int = 15,
) -> ChatBackend:
    """Select a configured backend without connecting to the provider.

    A model override alone uses the default provider. Specifying a provider
    and a model together supplies the model normally read from the environment.
    """
    if provider is not None:
        provider = provider.strip().lower()
        if provider not in _PROVIDER_URLS:
            raise ValueError("provider must be openai, gemini, anthropic or ollama")
    if model is not None:
        model = model.strip()
        if not model:
            raise ValueError("model must be a nonempty string")

    load_dotenv(dotenv_path=dotenv_path, override=False)
    choices = (provider,) if provider is not None else _PROVIDER_URLS
    explicit_model = model if provider is not None else None
    for choice in choices:
        prefix = choice.upper()
        configured_model = explicit_model or _env(f"{prefix}_MODEL")
        key_env = f"{prefix}_API_KEY"
        if not configured_model or (choice != "ollama" and not _env(key_env)):
            continue
        base_url = _PROVIDER_URLS[choice]
        if choice == "ollama":
            base_url = _env("OLLAMA_BASE_URL") or base_url
        return ChatBackend(
            base_url=base_url,
            model=model or configured_model,
            api_key_env=key_env,
            temperature=temperature,
            timeout=timeout,
            requests_per_minute=requests_per_minute,
            api_format=choice,
            auth_header="x-api-key" if choice == "anthropic" else None,
            token_parameter="max_completion_tokens" if choice == "openai" else "max_tokens",
            json_mode=choice in {"openai", "gemini", "ollama"},
        )

    if _env("LLM_BASE_URL") and _env("LLM_MODEL"):
        legacy = ChatBackend.from_env(str(dotenv_path))
        host = urlparse(legacy.base_url).hostname
        legacy_provider, _ = resolve_format(legacy.api_format, legacy.base_url, legacy.model)
        if host == "generativelanguage.googleapis.com":
            legacy_provider = "gemini"
        if (provider is None or provider == legacy_provider) and (
            host in {"localhost", "127.0.0.1", "::1"} or _env(legacy.api_key_env)
        ):
            return replace(
                legacy,
                model=model or legacy.model,
                temperature=temperature,
                timeout=timeout,
                requests_per_minute=requests_per_minute,
            )

    if provider is not None:
        prefix = provider.upper()
        if provider == "ollama":
            raise ValueError("Set OLLAMA_MODEL or pass a model for Ollama")
        raise ValueError(f"Set {prefix}_API_KEY and supply a model with {prefix}_MODEL or model")
    raise ValueError(
        "Set OPENAI_MODEL and OPENAI_API_KEY, GEMINI_MODEL and GEMINI_API_KEY, "
        "ANTHROPIC_MODEL and ANTHROPIC_API_KEY, or OLLAMA_MODEL. "
        "A working legacy LLM_BASE_URL and LLM_MODEL configuration also works."
    )
