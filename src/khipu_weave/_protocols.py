"""HTTP wire formats; transport, credentials and cleaning policy live elsewhere."""

from __future__ import annotations

import json
from typing import Optional
from urllib.parse import quote, urlparse

API_FORMATS = {"auto", "openai", "anthropic", "gemini", "ollama"}


class OutputLimitError(ValueError):
    """A provider explicitly reported incomplete output due to its token limit."""


def resolve_format(configured: str, base_url: str, model: str) -> tuple[str, str]:
    """Keep legacy Google/Gemma behavior; other protocols are selected explicitly."""
    if configured not in API_FORMATS:
        raise ValueError("api_format must be auto, openai, anthropic, gemini or ollama")
    if configured == "auto":
        parsed = urlparse(base_url)
        if (
            parsed.hostname == "generativelanguage.googleapis.com"
            and model.startswith("gemma-")
            and parsed.path.rstrip("/") == "/v1beta/openai"
        ):
            return "gemini", base_url.rstrip("/").removesuffix("/openai")
        return "openai", base_url
    return configured, base_url


def build_request(
    api_format: str,
    base_url: str,
    model: str,
    system: str,
    payload: dict,
    *,
    max_tokens: int,
    temperature: Optional[float],
    json_mode: bool,
    system_role: str,
    token_parameter: str,
    api_version: str,
) -> tuple[str, dict, dict]:
    """Build non-streaming requests without ever receiving a credential."""
    text = json.dumps(payload, allow_nan=False)
    combined = system + "\n\nInput JSON:\n" + text
    messages = [{"role": "user", "content": text}]
    if system_role == "user":
        messages[0]["content"] = combined
    else:
        messages.insert(0, {"role": system_role, "content": system})
    headers = {}
    root = base_url.rstrip("/")
    if api_format == "openai":
        body = {"model": model, "stream": False, "messages": messages, token_parameter: max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return root + "/chat/completions", body, headers
    if api_format == "anthropic":
        body = {
            "model": model,
            "stream": False,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": text}],
        }
        if system_role == "user":
            body["messages"][0]["content"] = combined
        else:
            body["system"] = system
        # This API version removed all sampling parameters, on every model.
        if temperature is not None and api_version < "2026-10-21":
            body["temperature"] = temperature
        headers["anthropic-version"] = api_version
        return root + "/messages", body, headers
    if api_format == "gemini":
        generation = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            generation["temperature"] = temperature
        # Gemma keeps the legacy native route without assuming JSON-mode support.
        if json_mode and not model.startswith("gemma-"):
            generation["responseMimeType"] = "application/json"
        model_id = quote(model.removeprefix("models/"), safe="")
        body = {
            "contents": [{"role": "user", "parts": [{"text": combined}]}],
            "generationConfig": generation,
        }
        return root + "/models/" + model_id + ":generateContent", body, headers
    if api_format == "ollama":
        if system_role == "developer":
            raise ValueError("Ollama requires system_role=system or user")
        options = {"num_predict": max_tokens}
        if temperature is not None:
            options["temperature"] = temperature
        body = {"model": model, "stream": False, "messages": messages, "options": options}
        if json_mode:
            body["format"] = "json"
        return root + "/api/chat", body, headers
    raise ValueError("Unsupported API format")


def _text_blocks(blocks: list, *, gemini: bool = False) -> str:
    text = []
    if not isinstance(blocks, list):
        raise ValueError("Invalid content blocks")
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Invalid content block")
        if gemini and block.get("thought") is True:
            continue
        if not gemini and block.get("type") in {"thinking", "redacted_thinking"}:
            continue
        if (not gemini and block.get("type") != "text") or not isinstance(block.get("text"), str):
            raise ValueError("Expected text output")
        text.append(block["text"])
    return "".join(text)


def read_response(api_format: str, envelope: dict, entry: dict) -> str:
    """Extract final text and safe usage metadata; reject incomplete/refused output."""
    if not isinstance(envelope, dict):
        raise ValueError("Expected response object")
    usage = envelope.get("usage", {})
    input_name, output_name = "prompt_tokens", "completion_tokens"
    if api_format == "gemini":
        usage = envelope.get("usageMetadata", {})
        input_name, output_name = "promptTokenCount", "candidatesTokenCount"
        choice = envelope["candidates"][0]
        finish = choice.get("finishReason")
    elif api_format == "anthropic":
        input_name, output_name = "input_tokens", "output_tokens"
        finish = envelope.get("stop_reason")
    elif api_format == "ollama":
        usage = envelope
        input_name, output_name = "prompt_eval_count", "eval_count"
        finish = envelope.get("done_reason")
    else:
        choice = envelope["choices"][0]
        finish = choice.get("finish_reason")
    if isinstance(usage, dict):
        for field, key in (("input_tokens", input_name), ("output_tokens", output_name)):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                entry[field] = value
    allowed = (
        "STOP",
        "MAX_TOKENS",
        "SAFETY",
        "stop",
        "length",
        "content_filter",
        "end_turn",
        "max_tokens",
        "stop_sequence",
        "tool_use",
        "pause_turn",
        "refusal",
        "model_context_window_exceeded",
    )
    entry["finish_reason"] = finish if finish in allowed else "other"
    if finish in ("length", "MAX_TOKENS", "max_tokens"):
        raise OutputLimitError()
    if api_format == "gemini":
        if finish != "STOP":
            raise ValueError("Incomplete output")
        content = _text_blocks(choice["content"]["parts"], gemini=True)
    elif api_format == "anthropic":
        details = envelope.get("stop_details") or {}
        if finish != "end_turn" or details.get("type") == "refusal":
            raise ValueError("Incomplete or refused output")
        content = _text_blocks(envelope["content"])
    elif api_format == "ollama":
        if envelope.get("done") is not True or finish != "stop":
            raise ValueError("Incomplete output")
        content = envelope["message"]["content"]
    else:
        message = choice["message"]
        if finish != "stop" or message.get("refusal") or message.get("tool_calls"):
            raise ValueError("Incomplete or refused output")
        content = message["content"]
        if isinstance(content, list):
            content = _text_blocks(content)
    if not isinstance(content, str):
        raise ValueError("No text output")
    return content
